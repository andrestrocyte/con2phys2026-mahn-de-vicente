"""Compact inspectable visualizations used in the private notebook suite."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import signal

from cnsplot_style import CNSPLOTS_COMMIT, cns_rcparams
from decode import feature_matrix
from fields import FS, filt
from spike_metrics import acf, count_matrix, estimate_waveforms, load, standardized
from cohort import OUT, ROOT

COLORS = ['#3C5488', '#DC5B3B', '#008A72']
plt.rcParams.update(cns_rcparams())
plt.rcParams.update({'figure.dpi':140,'savefig.transparent':False,'axes.labelsize':9,
                     'xtick.labelsize':8,'ytick.labelsize':8,'axes.titlesize':9})


def plot_label(text):
    return text.replace('→',r'$\rightarrow$').replace('↔',r'$\leftrightarrow$')


def load_json(path):
    return json.loads(path.read_text())


def evidence(q):
    result = load_json(OUT/'summary.json')[q-1]
    old = load_json(ROOT/'results/summary.json')['questions'][q-1]
    p = result['variants'][result['primary']]
    table = pd.DataFrame(p['estimates'],index=result['labels'],columns=['Mean','95% low','95% high','Mice'])
    table['Mice'] = table['Mice'].astype(int)
    contrasts = pd.DataFrame(
        [(result['labels'][int(k[0])]+' − '+result['labels'][int(k[-1])],*v) for k,v in p['contrasts'].items()],
        columns=['First minus second','Difference','98.33% low','98.33% high','Paired mice'])
    if q == 4:
        from scipy.stats import ttest_rel
        x = pd.read_csv(OUT/'per_mouse.csv')
        x = x[(x.question==4)&(x.analysis==result['primary'])]
        y = x.pivot(index='mouse',columns='group',values='estimate').reindex(columns=result['labels']).to_numpy()
        pvalues = [ttest_rel(y[:,int(k[0])],y[:,int(k[-1])]).pvalue for k in p['contrasts']]
        contrasts['Paired t p'] = pvalues
        contrasts['Bonferroni p'] = np.minimum(1,3*np.asarray(pvalues))
    old_choice = old['labels'][old['choice']] if old['choice']<3 else 'Not enough data / no differences'
    return result, table, contrasts, old_choice


def inference(q):
    """Connected mouse-level values and matched bootstrap intervals."""
    result,_,_,_ = evidence(q)
    rows = pd.read_csv(OUT/'per_mouse.csv')
    rows = rows[(rows.question==q)&(rows.analysis==result['primary'])]
    labels = result['labels']
    x = rows.pivot(index='mouse',columns='group',values='estimate').reindex(columns=labels)
    fig,ax = plt.subplots(1,2,figsize=(8.1,2.75),layout='constrained',gridspec_kw={'width_ratios':[1.1,1]})
    for y in x.to_numpy():
        ax[0].plot(range(3),y,'-',lw=.65,color='#89949E',alpha=.55)
        for j,v in enumerate(y):
            ax[0].scatter(j,v,s=12,alpha=.52,color=COLORS[j],zorder=3)
    r = result['variants'][result['primary']]
    for j,(mean,lo,hi,n) in enumerate(r['estimates']):
        ax[0].errorbar(j+.08,mean,yerr=[[mean-lo],[hi-mean]],c=COLORS[j],fmt='D',ms=5,capsize=3,zorder=4)
    ax[0].set_xticks(range(3),[plot_label(v) for v in labels],rotation=12 if q==12 else 0,ha='right' if q==12 else 'center')
    ax[0].set(ylabel=result['units'], title='Individual mice and cohort means')
    if q==2:
        ax[0].set_yscale('log')
    contrast_labels = []
    ax[1].axvline(0,color='#88949B',lw=.8)
    for j,(key,(mean,lo,hi,n)) in enumerate(r['contrasts'].items()):
        a,b=map(int,key.split('-'))
        if mean is not None:
            ax[1].errorbar(mean,j,xerr=[[mean-lo],[hi-mean]],fmt='o',ms=4,c='black',capsize=3)
        label = f'{a+1} − {b+1}' if q==12 else f'{labels[a]} − {labels[b]}'
        contrast_labels.append(plot_label(f'{label}  (n={n})'))
    ax[1].set_yticks(range(3),contrast_labels)
    ax[1].invert_yaxis()
    ax[1].set(xlabel=result['units'],title='Paired differences and 98.33% intervals')
    return fig


def workflow(steps):
    fig,ax = plt.subplots(figsize=(8.1,.88),layout='constrained')
    ax.set(xlim=(0,1),ylim=(0,1))
    ax.axis('off')
    positions = np.linspace(.12,.88,len(steps))
    width = .20
    for i,(x,step) in enumerate(zip(positions,steps)):
        ax.add_patch(plt.Rectangle((x-width/2,.18),width,.64,facecolor='#EDF2F8',edgecolor='#A2B2C7',lw=.7))
        ax.text(x,.50,step,va='center',ha='center',fontsize=8)
        if i>0:
            ax.annotate('',xy=(x-width/2-.008,.50),xytext=(positions[i-1]+width/2+.008,.50),
                        arrowprops={'arrowstyle':'->','lw':.8,'color':'#3C5488'})
    return fig


def raw_excerpt(mouse=1):
    u,T,trains,groups,clock,good=load(mouse)
    l,_,_,r=clock[np.flatnonzero(good)[15]]
    lo,hi=l-.25,r+.25
    fig,ax=plt.subplots(2,1,figsize=(8.1,3.2),sharex=True,layout='constrained')
    amplitude = []
    with np.load(ROOT/f'source/derived_inputs/m{mouse:02d}_lfp.npz') as f:
        tt=np.arange(int(lo*500),int(hi*500)+1)
        for j in range(3):
            trace=f[f'a{j+1}c1'][tt]*1e6
            scale=1+np.max(abs(trace))
            amplitude.append(f'Area {j+1} · {scale:.0f} µV/unit')
            ax[1].plot(tt/500,trace/scale+j*2.4,color=COLORS[j],lw=.75)
    offset=0
    for j,idx in enumerate(groups):
        for i,cell in enumerate(idx):
            t=trains[cell]
            ax[0].vlines(t[(t>=lo)&(t<hi)],offset+i,offset+i+.8,lw=.55,color=COLORS[j])
        offset+=len(idx)
    for a in ax:
        for v in clock[np.flatnonzero(good)[15]]:
            if lo<=v<=hi:
                a.axvline(v,color='#758494',lw=.7,ls='--')
    names=['Trial start','Stimulus','Outcome','Trial end']
    for value,cue in zip(clock[np.flatnonzero(good)[15]],names):
        ax[0].annotate(cue,(value,1.02),xycoords=('data','axes fraction'),ha='center',va='bottom',fontsize=7)
    fig.suptitle(f'Mouse {mouse:02d} · One complete trial, all released spikes',fontsize=10,fontweight='bold')
    ax[0].set(ylabel='Released unit')
    ax[1].set(xlabel='Recording clock (s)',xlim=(lo,hi))
    ax[1].set_yticks(np.arange(3)*2.4,amplitude)
    for tick,color in zip(ax[1].get_yticklabels(),COLORS):
        tick.set_color(color)
    return fig


def example(q,mouse=1):
    u,T,trains,groups,clock,good=load(mouse)
    s=load_json(OUT/'spike_metrics'/f'm{mouse:02d}.json')
    f=load_json(OUT/'lfp_full'/f'm{mouse:02d}.json')
    d=load_json(OUT/'decode'/f'm{mouse:02d}.json')
    g=load_json(OUT/'directed'/f'm{mouse:02d}.json')
    fig,ax=plt.subplots(1,2,figsize=(8.1,2.65),layout='constrained')
    if q in (2,5,8,15):
        with np.load(ROOT/f'source/derived_inputs/m{mouse:02d}_lfp.npz') as lfp:
            raw=[lfp[f'a{i}c1'] for i in [1,2,3]]
    if q==1:
        left=np.arange(int(T//60))*60
        rates=count_matrix(trains,left,left+60)/60
        for i,ids in enumerate(groups):
            ax[0].plot(left/60,rates[:,ids].mean(1),color=COLORS[i],lw=1,label=f'Area {i+1}')
            values=np.sort(s['areas'][i]['unit_rates'])
            ax[1].step(values,np.arange(1,len(values)+1)/len(values),where='post',color=COLORS[i])
        ax[0].set(xlabel='Recording time (min)',ylabel='Hz/unit',title='Rates over consecutive 60 s windows')
        ax[1].set(xlabel='Whole-recording unit rate (Hz)',ylabel='Cumulative unit fraction',title='Distribution of released unit rates')
    elif q==2:
        for i in range(3):
            a=np.asarray(f['power'][i])[:,0]*1e12
            ax[0].plot(np.arange(len(a)),a,'.-',color=COLORS[i],ms=3,label=f'Area {i+1}')
            fq=np.asarray(f['frequency_hz'])
            ax[1].loglog(fq[1:],np.asarray(f['spectrum'][i])[1:]*1e12,color=COLORS[i])
        ax[0].set(xlabel='Released channel index',ylabel='1–100 Hz power (µV²)',yscale='log',title='Power varies across channels')
        ax[1].set(xlabel='Frequency (Hz)',ylabel='PSD (µV²/Hz)',xlim=(1,140),title='Mean Welch spectra across channels')
    elif q==4:
        left=61+np.arange(250)*.1
        idx=groups[1][:2]
        counts=count_matrix([trains[i] for i in idx],left,left+.1).astype(float)
        resid=(counts.reshape(-1,50,2)-counts.reshape(-1,50,2).mean(1,keepdims=True)).reshape(-1,2)
        ax[0].step(left,counts[:,0],where='post',lw=.8,label='First released unit')
        ax[0].step(left,-counts[:,1],where='post',lw=.8,label='Second unit, inverted')
        ax[0].set(xlabel='Recording clock (s)',ylabel='Spikes per 100 ms',title='Two Area 2 spike-count series')
        ax[1].scatter(resid[:,0],resid[:,1],s=9,alpha=.45,c=COLORS[1])
        ax[1].set(xlabel='Unit 1 residual count',ylabel='Unit 2 residual count',
                  title=f'After subtracting 5 s means, r = {np.corrcoef(resid.T)[0,1]:.2f}')
    elif q==5:
        x=np.arange(500)*.002
        for i,a in enumerate(raw):
            v=filt(a[25000:27500],4,15)[1000:1500]*1e6
            ax[0].plot(x,(v-v.mean())/(np.std(v)+1e-8)+i*4,lw=.8,color=COLORS[i],label=f'Area {i+1}')
        fq=np.arange(len(f['connectivity'][0]['profile'][0]))/2
        for i,b in enumerate(f['connectivity']):
            ax[1].plot(fq,np.array(b['profile'][0]),lw=1,c=COLORS[i],label=plot_label(['1 ↔ 2','1 ↔ 3','2 ↔ 3'][i]))
        ax[0].set(xlabel='Time from excerpt start (s)',ylabel='4–15 Hz z-score + offset',title='Concurrent band-filtered LFP')
        ax[1].set(xlim=(2,35),xlabel='Frequency (Hz)',ylabel='Debiased wPLI²',title='Across depth-group pairs')
        ax[1].legend()
    elif q==6:
        reduced,full,actual=np.asarray(g['example'][0])
        tt=(np.arange(len(actual))+12)*g['bin_seconds']
        ax[0].step(tt,actual,where='post',color='#AAB1B8',lw=.8,label='Observed target counts')
        ax[0].plot(tt,full,c=COLORS[0],lw=.9,label='Full conditional prediction')
        ax[0].plot(tt,reduced,c=COLORS[1],lw=.9,label='Without source history')
        ax[0].set(xlabel='Recording clock (s)',ylabel='Spikes per bin',title=plot_label('Example held-out forecast, 1 → 2'))
        draws=np.asarray(g['matched'])[:,:,0]
        ax[1].axhline(0,color='.7',lw=.6)
        ax[1].plot(draws.T,marker='o',ms=3,ls='-',color='#8795A0',alpha=.5)
        ax[1].set(xticks=range(6),xticklabels=[plot_label(l) for l in ['1→2','3→2','3→1','2→1','2→3','1→3']],
                  ylabel='Bits per 1,000 bins',title='Matched-population draws')
    elif q==7:
        waves,widths=estimate_waveforms(u['waveform_mean'])
        time=np.arange(waves.shape[1])/30
        for i,ids in enumerate(groups):
            eligible=ids[np.isfinite(widths[ids])]
            for cell in eligible[:4]:
                wave=waves[cell]/max(abs(waves[cell]))
                t0=np.argmin(wave)/30
                ax[0].plot(time-t0,wave,c=COLORS[i],lw=.8,alpha=.7)
            values=np.sort(widths[eligible])
            ax[1].step(values,np.arange(1,len(values)+1)/len(values),where='post',color=COLORS[i],label=f'Area {i+1}')
        ax[0].set(xlim=(-.7,1.4),xlabel='Time from trough (ms)',ylabel='Normalized waveform',title='Supplied unit-average waveforms')
        ax[1].axvline(.35,color='k',ls='--',lw=.7)
        ax[1].set(xlabel='Trough to positive peak (ms)',ylabel='Cumulative fraction',title='Waveform width and 0.35 ms cut')
        ax[1].legend()
    elif q==8:
        ix=50000+np.arange(550)
        for i,a in enumerate(raw):
            analytic=signal.hilbert(filt(a,4,10))
            amp=analytic[ix].real
            ax[0].plot(ix/FS,amp/(np.std(amp)+1e-9)+i*4,lw=.9,c=COLORS[i],label=f'Area {i+1}')
            ts=trains[groups[i][0]]
            hits=ts[(ts>=ix[0]/FS)&(ts<=ix[-1]/FS)]
            ax[0].vlines(hits,i*4+1.7,i*4+2.45,lw=.75,color=COLORS[i])
            phases=np.angle(analytic[np.rint(ts[(ts>=1)&(ts<T-1)]*FS).astype(int)])
            freq,edges=np.histogram(phases,bins=np.linspace(-np.pi,np.pi,25),density=True)
            ax[1].stairs(freq,edges,color=COLORS[i],lw=1,label=f'Area {i+1}')
        ax[0].set(xlabel='Recording clock (s)',ylabel='Theta z-score + offset',title='Theta and one unit per area')
        ax[1].set(xlabel='LFP phase at spike (radians)',ylabel='Density',title='Full-session narrowband phase')
    elif q==9:
        for i,a in enumerate(s['areas']):
            widths=np.asarray(a['widths_ms'],float)
            ax[0].scatter(widths,a['unit_rates'],s=10,color=COLORS[i],alpha=.62,label=f'Area {i+1}')
            ax[1].plot(np.arange(len(f['slope'][i])),f['slope'][i],'.-',c=COLORS[i],ms=3,lw=.8)
        ax[0].axvline(.35,color='k',ls='--',lw=.7)
        ax[0].set(xlabel='Waveform width (ms)',ylabel='Spikes/s',title='Output rates and putative waveform class')
        ax[1].set(xlabel='Released channel index',ylabel='Log–log PSD slope',title='Per-channel slopes from 30–70 Hz')
    elif q==10:
        previous,starts=clock[:-1,3],clock[1:,0]
        ends=starts[(starts-previous>=1)&(previous>=0)&(starts<=T)]
        unit=trains[groups[2][0]]
        for n,t in enumerate(ends[:55]):
            z=unit[(unit>=t-1)&(unit<t)]-t
            ax[0].vlines(z,n,n+.85,color=COLORS[2],lw=.65)
        ax[0].set(xlabel='Time to next trial (s)',ylabel='Qualifying intervals',title='Area 3 example unit in trial-free baseline')
        for i,a in enumerate(s['timescale']['iti']['areas']):
            y=a['acf']
            lag=np.arange(1,len(y)+1)*50
            ax[1].plot(lag,y,'o',ms=3,c=COLORS[i],label=f'Area {i+1}')
            tau,raw_tau,_,amp=a['fit']
            if raw_tau is not None:
                z=amp*np.exp(-lag[1:]/raw_tau)
                ax[1].plot(lag[1:],z+(np.asarray(y)[1:]-z).mean(),ls='-' if tau is not None else '--',
                           c=COLORS[i],lw=.85)
        ax[1].axhline(0,color='.7',lw=.6)
        ax[1].set(xlabel='Lag (ms)',ylabel='Mean spike-count correlation',title='Across-trial autocorrelation by lag')
        ax[1].legend()
    elif q==11:
        y=np.asarray(d['A'])
        k=np.arange(len(y))
        ax[0].step(k,y,where='post',color='#3C5488',lw=.85)
        for fold in np.unique(d['folds']):
            select=k[np.asarray(d['folds'])==fold]
            if fold%2==0:
                ax[0].axvspan(select.min(),select.max(),color='#E8EEF5',zorder=-1)
        ax[0].set(xlabel='Eligible trial in acquisition order',ylabel='Variable A',yticks=[0,1],title='Original trial order and held-out blocks')
        for i,a in enumerate(d['a']):
            running=np.cumsum(a['per_trial'])/(k+1)
            ax[1].plot(k,running,c=COLORS[i],lw=1,label=f'Area {i+1}')
        ax[1].axhline(0,color='.7',lw=.6)
        ax[1].set(xlabel='Eligible trial in acquisition order',ylabel='Mean gain accumulated (bits/trial)',title='Held-out prediction over the prior')
        ax[1].legend()
    elif q==12:
        duration=np.asarray(d['durations'])
        ax[0].boxplot([duration[:,i] for i in range(3)],tick_labels=['Pre-stimulus','Stimulus to outcome','Post-outcome'],
                      showfliers=False)
        ax[0].set(yscale='log',ylabel='Epoch duration (s, log scale)',title='The three windows provide unequal exposure')
        ax[0].set_yticks([.2,.5,1,2],['0.2','0.5','1','2'])
        y=np.asarray(d['C'])
        pred=np.asarray(d['c'][1]['prediction'])
        classes=d['C_codes']
        k=len(classes)
        counts=np.bincount(k*y+pred,minlength=k*k).reshape(k,k)
        ax[1].imshow(counts/counts.sum(1,keepdims=True),cmap='Blues',vmin=0,vmax=1)
        for (i,j),v in np.ndenumerate(counts):
            ax[1].text(j,i,str(v),ha='center',va='center',color='white' if v/counts[i].sum()>.55 else 'black')
        ax[1].set(xticks=range(k),yticks=range(k),xticklabels=classes,yticklabels=classes,
                  xlabel='Predicted C',ylabel='Observed C',title='Stimulus to outcome · held-out counts')
    elif q==13:
        left=np.concatenate([l+np.arange(int((r-l)/.1))*.1 for l,r in clock[good,1:3]])
        stim=count_matrix(trains,left,left+.1).astype(float)
        n=min(map(len,groups))
        ax[0].imshow(stim[:70,groups[0][:n]].T,aspect='auto',cmap='Blues',interpolation='nearest')
        ax[0].set(xlabel='Successive eligible 100 ms bins',ylabel='Unit',title='Area 1 stimulus-to-outcome count matrix')
        for i,ids in enumerate(groups):
            z=standardized(stim[:,ids[:n]])
            eigen=np.linalg.eigvalsh(z.T@z/len(z))[::-1]
            ax[1].plot(np.arange(1,n+1),eigen/eigen.sum(),'o-',ms=3,c=COLORS[i],label=f'Area {i+1}')
        ax[1].set(xlabel='Eigenvalue rank',ylabel='Fraction of total variance',title='Matched example covariance spectra')
        ax[1].legend()
    elif q==14:
        import networkx as nx
        t=np.arange(int(T/.1))*.1
        z=standardized(count_matrix(trains,t,t+.1).astype(float))
        ns=min(map(len,groups))
        ids=groups[2][:ns]
        w=np.maximum(0,z[:,ids].T@z[:,ids]/len(z))
        np.fill_diagonal(w,0)
        gr=nx.from_numpy_array(w)
        sets=nx.community.louvain_communities(gr,seed=2)
        order=[j for group in sets for j in sorted(group)]
        heat=ax[0].imshow(w[np.ix_(order,order)],cmap='Blues',interpolation='nearest')
        fig.colorbar(heat,ax=ax[0],label='Positive r',shrink=.8)
        ax[0].set(xlabel='Unit ordered by community',ylabel='Unit',title='Area 3 example adjacency matrix')
        for i,a in enumerate(s['modularity']):
            vals=np.asarray(a['draws'])
            ax[1].plot([.75,1,1.25],vals[:,:3].mean(0),'o-',c=COLORS[i],label=f'Area {i+1}')
        ax[1].set(xlabel='Resolution',ylabel='Modularity Q',title='Changes with partition scale')
        ax[1].legend()
    elif q==15:
        n=np.arange(50000,50000+200)
        for i,a in enumerate(raw):
            v=a[n]*1e6
            ax[0].plot(n/FS,v/(np.std(v)+1e-9)+i*5,color=COLORS[i],lw=.9,label=f'Area {i+1}')
            if i==0:
                pattern=n[80:90:2]
                ax[0].scatter(pattern/FS,a[pattern]*1e6/(np.std(v)+1e-9),c='black',s=13,zorder=3)
        for i,a in enumerate(f['entropy']):
            ax[1].plot([2,4,8,16],np.asarray(a)[:,:,0].mean(0),'o-',c=COLORS[i],label=f'Area {i+1}')
        ax[0].set(xlabel='Recording clock (s)',ylabel='Scaled LFP + offset',title='Five samples of one ordinal pattern')
        ax[1].set(xlabel='Spacing within a pattern (ms)',ylabel='Normalized entropy',title='Channel-mean entropy across delays')
        ax[1].legend()
    if q in {1,2,4,5,6,8,9,11,15}:
        ax[0].legend(ncol=2,fontsize=7)
    fig.suptitle(f'Mouse {mouse:02d} · Example from the released recording',fontsize=10,fontweight='bold')
    return fig


def publish_figure(fig, stem):
    """Save the figure plus exact plotted arrays indexed by panel and artist."""
    import hashlib
    from matplotlib.collections import LineCollection, PathCollection
    from matplotlib.patches import StepPatch
    from IPython.display import display

    path = ROOT/'output/jupyter-notebook/rigorous/figures'
    path.mkdir(exist_ok=True)
    stem = path/stem
    arrays = {}
    metadata = {}
    for j,ax in enumerate(fig.axes):
        p = f'panel{j+1}'
        metadata[p] = dict(title=ax.get_title(),x=ax.get_xlabel(),y=ax.get_ylabel())
        for k,line in enumerate(ax.lines):
            arrays[f'{p}_line{k+1}'] = line.get_xydata()
        for k,artist in enumerate(ax.collections):
            if isinstance(artist,LineCollection):
                segments = artist.get_segments()
                if segments and len({v.shape for v in segments})==1:
                    arrays[f'{p}_segments{k+1}'] = np.stack(segments)
            elif isinstance(artist,PathCollection):
                arrays[f'{p}_scatter{k+1}'] = np.asarray(artist.get_offsets())
        for k,img in enumerate(ax.images):
            arrays[f'{p}_image{k+1}'] = np.asarray(img.get_array())
        for k,patch in enumerate(ax.patches):
            if isinstance(patch,StepPatch):
                values,edges,_ = patch.get_data()
                arrays[f'{p}_step{k+1}_edges'] = edges
                arrays[f'{p}_step{k+1}_values'] = values
    np.savez_compressed(stem.with_name(stem.name+'_plot_data.npz'),**arrays)
    for ext in ['png','pdf','svg']:
        fig.savefig(stem.with_suffix('.'+ext))
    def sha256(p):
        with p.open('rb') as stream:
            return hashlib.file_digest(stream,'sha256').hexdigest()
    provenance = OUT/'provenance.json'
    manifest = dict(panels=metadata,figure_inches=fig.get_size_inches().tolist(),style_commit=CNSPLOTS_COMMIT,
                    plotting_source_sha256=sha256(Path(__file__)),
                    cohort_provenance_sha256=sha256(provenance) if provenance.exists() else None,
                    outputs={p.name:sha256(p) for p in sorted(path.glob(stem.name+'*'))
                             if p.suffix!='.json'})
    stem.with_name(stem.name+'_manifest.json').write_text(json.dumps(manifest,indent=2))
    display(fig)
    plt.close(fig)


def variant_table(q):
    result,_,_,_ = evidence(q)
    rows=[]
    for name,v in result['variants'].items():
        means=[x[0] for x in v['estimates']]
        nominal=result['labels'][v['lead']] if v['lead'] is not None else '—'
        rows.append([name,*means,nominal,'yes' if v['supported'] else '—'])
    return pd.DataFrame(rows,columns=['Definition',*result['labels'],'Nominal lead','Both paired intervals support lead'])


def ripple_depth_example(mouse):
    data=load_json(OUT/'ripple_spatial'/f'm{mouse:02}.json')['areas']
    candidates=[(i,d['example']) for i,d in enumerate(data) if d['example'] is not None]
    fig,ax=plt.subplots(1,2,figsize=(8.1,2.65),layout='constrained')
    if candidates:
        i,e=max(candidates,key=lambda p:p[1]['support'])
        y=np.asarray(e['waveform_all_sites'])
        scale=np.quantile(abs(y),.99)
        im=ax[0].imshow(y,aspect='auto',cmap='RdBu_r',vmin=-scale,vmax=scale,
                        extent=(-101,101,-.5,len(y)-.5),origin='lower',interpolation='nearest')
        fig.colorbar(im,ax=ax[0],label='Released voltage (µV)',shrink=.85)
        ax[0].axvline(0,color='k',lw=.6)
        ax[0].set(xlabel='Time from grouped peak (ms)',ylabel='Released channel index',
                  title=f'Area {i+1} · Raw LFP, {e["support"]} co-detecting sites')
    else:
        ax[0].text(.5,.5,'No candidate co-detections for this mouse',ha='center',va='center')
        ax[0].axis('off')
    for i,a in enumerate(data):
        rate=np.asarray(a['individual_candidates'])/a['exposure']
        ax[1].plot(np.asarray(a['channel_index'])/(a['sites']-1),rate,'o-',ms=3,c=COLORS[i],label=f'Area {i+1}')
    ax[1].set(xlabel='Relative depth index (0 deepest, 1 superficial)',ylabel='Candidates/min/site',
              title='Site-by-site detection rates')
    ax[1].legend()
    return fig
