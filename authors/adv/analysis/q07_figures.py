"""Reconstruct Q7 exactly and visualize its waveform proxy and cutoff sensitivity.

All processing is local. No biological cell identity, anatomical density, or
sorting-quality label is inferred from the supplied mean waveforms alone.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle
import numpy as np
from scipy import stats

from ripple_plot_style import cns_rcparams, CNSPLOTS_COMMIT
from summarize import interval

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'output/q07-waveforms'
COLORS=['#3C5488','#007563','#B54129']
INK='#111111'
EXAMPLES=[1,9,18]
CUTOFFS=np.unique(np.r_[np.round(np.arange(.20,.65001,.01),2),np.arange(6,20)/30])


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''):h.update(block)
    return h.hexdigest()


def write_table(name,rows):
    path=OUT/f'{name}.csv'
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    return path


def export(fig,stem,caption,tables,sources):
    paths=[]
    for suffix in ['png','pdf','svg']:
        p=OUT/f'{stem}.{suffix}';fig.savefig(p,dpi=300,bbox_inches='tight',pad_inches=.07,
                                              facecolor='white',transparent=False);paths.append(p)
    plt.close(fig)
    manifest=dict(figure=stem,caption=caption,size_inches=fig.get_size_inches().tolist(),
        style_commit=CNSPLOTS_COMMIT,font='Helvetica Neue, black text',
        script_sha256=sha(__file__),inputs_sha256=sources,
        tables_sha256={p.name:sha(p) for p in tables},outputs_sha256={p.name:sha(p) for p in paths},
        inference='Mouse receives 1/18 weight; 95% mouse-bootstrap intervals for means and 98.33% paired intervals for three regional contrasts at each cutoff.',
        class_label='Narrow-waveform proxy; transmitter identity unvalidated.')
    (OUT/f'{stem}_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')


def waveform_features(waves):
    centered=waves.astype(float)-np.median(waves[:,:15],axis=1)[:,None]
    trough=centered.argmin(1)
    peak=np.array([j+np.argmax(w[j:min(j+46,len(w))]) for j,w in zip(trough,centered)])
    samples=peak-trough
    valid=(trough>0)&(trough<centered.shape[1]-15)&(peak>trough)&(centered.min(1)<0)
    return centered,trough,peak,samples,valid


def load():
    units=[];mice={};sources={};reconstruction=[]
    for mouse in range(1,19):
        path=ROOT/'source/derived_inputs'/f'm{mouse:02d}.npz'
        with np.load(path) as z:
            areas=z['brain_area'];cluster=z['cluster_id'];waves=z['waveform_mean']
            duration=z['n_samples'].item()/500
            trains=np.split(z['spike_times'],z['spike_times_index'][:-1])
        trains=[s[(s>=0)&(s<duration)] for s in trains]
        centered,trough,peak,samples,valid=waveform_features(waves)
        saved=json.loads((ROOT/'results'/f'm{mouse:02d}.json').read_text())
        indices=[]
        for i in range(len(areas)):
            isi=np.diff(trains[i]);cv2=2*abs(np.diff(isi))/np.maximum(isi[:-1]+isi[1:],1e-20)
            reason='eligible' if valid[i] else ('trough_at_or_near_boundary' if not (0<trough[i]<113) else 'no_following_peak_or_negative_trough')
            row=dict(mouse=mouse,area=int(areas[i]),cluster_id=int(cluster[i]),
                released_unit_index=i,classifiable=bool(valid[i]),eligibility_reason=reason,
                trough_sample=int(trough[i]),peak_sample=int(peak[i]),width_samples=int(samples[i]),
                trough_to_peak_ms=float(samples[i]/30),narrow_035=bool(valid[i] and samples[i]/30<=.35),
                narrow_045=bool(valid[i] and samples[i]/30<=.45),
                trough_uv=float(centered[i,trough[i]]*1e6),peak_uv=float(centered[i,peak[i]]*1e6),
                post_trough_search_samples=int(min(46,128-trough[i])),
                recording_rate_hz=len(trains[i])/duration,spikes=len(trains[i]),
                isi_below_2ms_fraction=float(np.mean(isi<.002)) if len(isi) else np.nan,
                cv2=float(cv2.mean()) if len(cv2) else np.nan,
                quality_label='not supplied',biological_class='unvalidated')
            indices.append(len(units));units.append(row)
        mice[mouse]=dict(areas=areas,cluster=cluster,waves=centered*1e6,trough=trough,peak=peak,
                         width=samples/30,valid=valid,duration=duration,indices=indices)
        for a in [1,2,3]:
            group=(areas==a)&valid
            np.testing.assert_equal(group.sum(),saved['diagnostics']['classified'][a-1])
            for cut,key in [(.35,'primary'),(.45,'sensitivity')]:
                result=100*np.mean(samples[group]/30<=cut)
                reference=saved['q']['7'][a-1] if key=='primary' else saved['diagnostics']['narrow_045'][a-1]
                np.testing.assert_allclose(result,reference,rtol=0,atol=1e-12)
                reconstruction.append(dict(mouse=mouse,area=a,cutoff_ms=cut,reconstructed_percent=result,
                                           original_percent=reference,absolute_difference=abs(result-reference)))
            np.testing.assert_allclose(np.mean([len(t)/duration for t in np.array(trains,dtype=object)[areas==a]]),saved['q']['1'][a-1],rtol=0,atol=1e-12)
        sources[str(path.relative_to(ROOT))]=sha(path)
        print(f'Reconstructed Q7 and recording rates: mouse {mouse:02d}',flush=True)
    for p in [ROOT/'analysis/spikes.py',ROOT/'analysis/summarize.py',ROOT/'results/summary.json']:
        sources[str(p.relative_to(ROOT))]=sha(p)
    table=write_table('unit_features',units);checks=write_table('reconstruction_checks',reconstruction)
    return units,mice,sources,table,checks


def percentages(mice,cut):
    return np.array([[100*np.mean(d['width'][(d['areas']==a)&d['valid']]<=cut)
                      for a in [1,2,3]] for d in mice.values()])


def summarize(mice):
    per_mouse=[];cohort=[];contrasts=[]
    for cut in CUTOFFS:
        x=percentages(mice,cut)
        for m,d in mice.items():
            for a in [1,2,3]:
                group=(d['areas']==a)&d['valid'];num=int(np.sum(d['width'][group]<=cut))
                per_mouse.append(dict(mouse=m,area=a,cutoff_ms=cut,narrow_units=num,classifiable_units=int(group.sum()),
                    released_units=int((d['areas']==a).sum()),percent=x[m-1,a-1],mouse_weight=1/18))
        for a in [1,2,3]:
            lo,hi=interval(x[:,a-1],17007)
            cohort.append(dict(cutoff_ms=cut,area=a,mean_percent=x[:,a-1].mean(),ci95_low=lo,ci95_high=hi,mice=18))
        for a,b in [(3,2),(3,1),(2,1)]:
            delta=x[:,a-1]-x[:,b-1];lo,hi=interval(delta,32007,1-.05/3)
            p=stats.ttest_rel(x[:,a-1],x[:,b-1]).pvalue
            contrasts.append(dict(cutoff_ms=cut,first=a,second=b,mean_difference_pp=delta.mean(),
                 ci98_33_low=lo,ci98_33_high=hi,mice_first_higher=int((delta>0).sum()),ties=int((delta==0).sum()),
                 paired_t_p=p,bonferroni_t_p=min(1,3*p)))
    reference=json.loads((ROOT/'results/summary.json').read_text())['questions'][6]
    primary=[r for r in cohort if r['cutoff_ms']==.35]
    np.testing.assert_allclose([r['mean_percent'] for r in primary],reference['means'],rtol=0,atol=1e-12)
    np.testing.assert_allclose([[r['ci95_low'],r['ci95_high']] for r in primary],reference['ci'],rtol=0,atol=1e-12)
    return (per_mouse,cohort,contrasts,
            write_table('fractions_by_mouse_and_cutoff',per_mouse),
            write_table('cohort_cutoff_estimates',cohort),write_table('paired_comparisons',contrasts))


def header(fig,title,subtitle):
    fig.text(.045,.956,title,fontsize=14,weight='medium',va='top')
    fig.text(.045,.904,subtitle,fontsize=8.4,va='top')


def acg(train,duration):
    # Exclude self-spikes by index; retain distinct coincident spikes if supplied.
    bins=np.arange(-50.5,51.5,1)/1000
    counts=np.zeros(len(bins)-1)
    eligible=(train>=.051)&(train<duration-.051);n=eligible.sum()
    for shift in range(1,len(train)):
        lag=train[shift:]-train[:-shift]
        near=lag<=.0505
        if not near.any():break
        pos=near&eligible[:-shift];neg=near&eligible[shift:]
        counts+=np.histogram(lag[pos],bins)[0]
        counts+=np.histogram(-lag[neg],bins)[0]
    return (bins[:-1]+bins[1:])/2*1000,counts/max(n,1)/.001,int(n)


def example_figure(units,mice,sources,table):
    # Fixed mouse; each example is nearest its group's median width, no label validation implied.
    available=[r for r in units if r['mouse']==1 and r['classifiable']]
    groups=[('Narrow proxy',[r for r in available if r['trough_to_peak_ms']<=.35]),
            ('Cutoff-sensitive',[r for r in available if .35<r['trough_to_peak_ms']<=.45]),
            ('Broad waveform',[r for r in available if r['trough_to_peak_ms']>.45])]
    examples=[]
    for label,group in groups:
        median=np.median([r['trough_to_peak_ms'] for r in group])
        selected=min(group,key=lambda r:(abs(r['trough_to_peak_ms']-median),r['cluster_id']))
        examples.append((label,selected))
    with np.load(ROOT/'source/derived_inputs/m01.npz') as z:trains=np.split(z['spike_times'],z['spike_times_index'][:-1])
    fig=plt.figure(figsize=(7.6,5.7));header(fig,'What the waveform cutoff measures','Real mean spike waveforms sampled at 30 kHz. The timing feature is a proxy for cell class.')
    grid=fig.add_gridspec(2,3,left=.085,right=.98,top=.77,bottom=.14,hspace=.68,wspace=.38)
    wave_rows=[];acg_rows=[];selection=[]
    for col,(label,row) in enumerate(examples):
        ax=fig.add_subplot(grid[0,col]);i=row['released_unit_index'];d=mice[1]
        time=(np.arange(128)-d['trough'][i])/30;wave=d['waves'][i]
        mask=(time>=-.4)&(time<=1.65)
        ax.plot(time[mask],wave[mask],c=COLORS[row['area']-1],lw=1.2)
        tp=row['trough_to_peak_ms'];trough=d['trough'][i];peak=d['peak'][i]
        ax.scatter([0,tp],[wave[trough],wave[peak]],c='black',s=13,zorder=4)
        ax.axhline(0,c='#bfc4c1',lw=.5)
        ymin,ymax=min(wave[mask]),max(wave[mask]);height=ymax-ymin
        level=ymax+height*.14
        ax.annotate('',xy=(0,level),xytext=(tp,level),arrowprops=dict(arrowstyle='<->',lw=.85,color='black',shrinkA=0,shrinkB=0))
        ax.text(tp/2,level+height*.05,f'{tp:.3f} ms',ha='center',va='bottom',fontsize=8)
        ax.set_ylim(ymin-height*.10,ymax+height*.48)
        ax.set(xlim=(-.4,1.65),xlabel='Time from trough (ms)',ylabel='Voltage (µV)',title=f'{label}\nArea {row["area"]} · cluster {row["cluster_id"]}')
        for t,v in zip(time,wave):wave_rows.append(dict(example=label,mouse=1,area=row['area'],cluster_id=row['cluster_id'],relative_ms=t,voltage_uv=v))
        train=trains[i];train=train[(train>=0)&(train<d['duration'])]
        lag,rate,nref=acg(train,d['duration'])
        ax=fig.add_subplot(grid[1,col]);ax.plot(lag,rate,c=COLORS[row['area']-1],lw=.8)
        ax.axhline(row['recording_rate_hz'],c='gray',ls='--',lw=.65)
        ax.axvline(0,c='#bfc4c1',lw=.5)
        ax.set(xlim=(-50,50),xlabel='Lag from own spike (ms)',ylabel='Conditional spike rate (Hz)',
            title=f'Autocorrelogram · {row["recording_rate_hz"]:.1f} Hz overall')
        acg_rows.extend(dict(example=label,cluster_id=row['cluster_id'],lag_ms=l,conditional_rate_hz=v,reference_spikes=nref) for l,v in zip(lag,rate))
        selection.append(dict(example=label,**row))
    fig.text(.045,.035,'Width describes spike shape. An autocorrelogram describes spike timing; neither establishes transmitter identity alone.',fontsize=8)
    w=write_table('example_waveforms',wave_rows);a=write_table('example_autocorrelograms',acg_rows)
    (OUT/'example_selection.json').write_text(json.dumps(selection,indent=2)+'\n')
    export(fig,'waveform_measurement_and_spike_trains',
       'Mouse 1 examples nearest the median width in the ≤0.35 ms, 0.35–0.45 ms, and >0.45 ms groups, with lowest cluster ID breaking ties. Top: supplied best-channel mean AP templates, baseline-centered using the first 15 samples, trough and following-peak markers, and original sample-based trough-to-peak timing. These are 30 kHz AP templates, not 500 Hz LFP. Bottom: all-session own-unit autocorrelograms, excluding self-spikes by index; 1 ms lag bins normalized by the number of reference spikes with full ±51 ms exposure. Dashed lines show whole-record firing rate. No train feature changes Q7 classification.',[table,w,a],sources)
    return selection


def heatmap_figure(mice,sources,table):
    fig=plt.figure(figsize=(7.6,7.3));header(fig,'Waveform shape across units and recordings','Mice 01, 09 and 18; every classifiable unit, ordered by trough-to-peak width within its panel.')
    grid=fig.add_gridspec(3,3,left=.085,right=.89,top=.815,bottom=.15,hspace=.46,wspace=.29)
    rel=np.arange(-12,49);time=rel/30;rows=[]
    cmap=plt.get_cmap('RdBu_r').copy();cmap.set_bad('#ecefee')
    for row,mouse in enumerate(EXAMPLES):
        d=mice[mouse]
        for col,a in enumerate([1,2,3]):
            ids=np.flatnonzero((d['areas']==a)&d['valid']);ids=ids[np.argsort(d['width'][ids],kind='stable')]
            matrix=np.full((len(ids),len(rel)),np.nan)
            for j,i in enumerate(ids):
                index=d['trough'][i]+rel;valid=(index>=0)&(index<128)
                matrix[j,valid]=d['waves'][i,index[valid]]/abs(d['waves'][i,d['trough'][i]])
                for tm,v in zip(time,matrix[j]):rows.append(dict(mouse=mouse,area=a,row=j,cluster_id=int(d['cluster'][i]),relative_ms=tm,trough_normalized_voltage=v))
            ax=fig.add_subplot(grid[row,col]);image=ax.imshow(matrix,cmap=cmap,vmin=-1,vmax=1,aspect='auto',origin='lower',interpolation='nearest',
                extent=[time[0]-1/60,time[-1]+1/60,-.5,len(ids)-.5],rasterized=True)
            narrow=int(np.sum(d['width'][ids]<=.35))
            ax.axhline(narrow-.5,c='black',lw=.7,ls='--')
            ax.set_title(f'Mouse {mouse:02d} · Area {a}\n{narrow}/{len(ids)} narrow ({100*narrow/len(ids):.1f}%)',fontsize=8.2)
            ax.set_xticks([0,.5,1,1.5]);ax.set_yticks([0,len(ids)-1],[1,len(ids)])
            if col==0:ax.set_ylabel('Units, sorted by width')
            if row==2:ax.set_xlabel('Time from trough (ms)')
    cax=fig.add_axes([.916,.31,.014,.32]);fig.colorbar(image,cax=cax,label='Trough-normalized voltage',ticks=[-1,0,1])
    fig.text(.045,.073,'Dashed lines separate units at the 0.35 ms cutoff. Colors saturate beyond ±1; grey marks unavailable samples.',fontsize=7.8)
    fig.text(.045,.032,'Sorting by width makes the transition visible by construction; it is not independent evidence for two biological classes.',fontsize=7.8)
    p=write_table('example_mouse_waveform_heatmaps',rows)
    export(fig,'waveforms_in_three_mice','All classifiable units in fixed example mice 1, 9 and 18. Waveforms are trough-aligned, baseline-centered and divided by the absolute trough amplitude. Rows are sorted by the same width feature used for classification; sorting is not evidence of a natural two-class partition. Dashed boundaries mark the ≤0.35 ms proxy. Each panel displays narrow/classifiable counts; pooled unit displays do not set cohort weights.',[table,p],sources)


def paired_figure(mice,cohort,contrasts,sources,table,cohort_table,contrast_table):
    x=percentages(mice,.35)
    fig=plt.figure(figsize=(7.3,5.6));header(fig,'Which area has more narrow-waveform units?','Primary cutoff: trough-to-peak ≤0.35 ms. Every mouse contributes exactly 1/18 of each area mean.')
    fig.text(.065,.808,'Percent within each mouse',fontsize=10,weight='medium')
    fig.text(.49,.808,'Paired regional differences',fontsize=10,weight='medium')
    ax=fig.add_axes([.10,.11,.28,.635]);ax.imshow(x,cmap='Blues',vmin=0,vmax=65,aspect='auto',interpolation='nearest')
    ax.set_xticks(range(3),['Area 1','Area 2','Area 3']);ax.xaxis.tick_top();ax.set_yticks(range(18),[f'{m:02d}' for m in range(1,19)])
    ax.tick_params(length=0,pad=3);ax.spines[:].set_visible(False);ax.set_ylabel('Mouse')
    for m,row in enumerate(x):
        for a,v in enumerate(row):ax.text(a,m,f'{v:.1f}',ha='center',va='center',fontsize=7,color='white' if v>40 else 'black')
        for a in np.flatnonzero(row==row.max()):ax.add_patch(Rectangle((a-.48,m-.47),.96,.94,fill=False,ec='black',lw=.7))
    forest=fig.add_axes([.51,.37,.445,.34]);forest.axvline(0,c='#7e8581',lw=.75,ls='--')
    for k,(a,b) in enumerate([(3,2),(3,1),(2,1)]):
        r=next(r for r in contrasts if r['cutoff_ms']==.35 and r['first']==a and r['second']==b)
        delta=x[:,a-1]-x[:,b-1];jitter=np.resize([-.13,-.04,.06,.14],len(delta));order=np.argsort(delta)
        forest.scatter(delta[order],2-k+jitter,s=11,c='#aeb7b1')
        mean,lo,hi=r['mean_difference_pp'],r['ci98_33_low'],r['ci98_33_high']
        forest.errorbar(mean,2-k,xerr=[[mean-lo],[hi-mean]],fmt='D',c='black',ms=4,capsize=3,lw=1.3)
        forest.text(.02,2-k+.29,f'Area {a} − Area {b}',transform=forest.get_yaxis_transform(),fontsize=8)
    forest.set(yticks=[],ylim=(-.5,2.65),xlabel='Difference (percentage points)');forest.spines['left'].set_visible(False)
    fig.text(.49,.24,'Diamonds: mean paired differences.',fontsize=8)
    fig.text(.49,.20,'Whiskers: 98.33% mouse-bootstrap intervals.',fontsize=8)
    fig.text(.49,.14,'Area 3 exceeds Area 1 under this rule.',fontsize=8.5)
    fig.text(.49,.10,'Its lead over Area 2 remains uncertain.',fontsize=8.5)
    fig.text(.065,.054,'Boxes mark the largest fraction in each mouse, including ties.',fontsize=7.5)
    export(fig,'paired_mouse_evidence','Primary Q7 reconstruction. Left: all 18 mouse-area percentages, with tied maxima all boxed. Right: mouse-level paired differences, equal-mouse means and 98.33% intervals correcting for three regional contrasts. Area 3 − Area 2 is 6.73 percentage points with interval −1.17 to 15.04; Area 3 exceeds Area 1 but is not separated from Area 2 by the original decision rule. These are fractions of classifiable released units, not anatomical densities.',[table,cohort_table,contrast_table],sources)


def sensitivity_figure(mice,cohort,contrasts,sources,table,cohort_table,contrast_table):
    fig,axs=plt.subplots(1,2,figsize=(7.6,4.35));fig.subplots_adjust(left=.09,right=.98,top=.75,bottom=.24,wspace=.32)
    header(fig,'The cell-class proxy depends on the width cutoff','The same waveforms and mouse weights are retained throughout; only the timing cutoff changes.')
    for a in [1,2,3]:
        group=[r for r in cohort if r['area']==a]
        xx=np.array([r['cutoff_ms'] for r in group]);mean=np.array([r['mean_percent'] for r in group])
        axs[0].step(xx,mean,where='post',c=COLORS[a-1],lw=1.2,label=f'Area {a}')
        axs[0].fill_between(xx,[r['ci95_low'] for r in group],[r['ci95_high'] for r in group],step='post',color=COLORS[a-1],alpha=.10,lw=0)
    axs[0].set(xlabel='Trough-to-peak cutoff (ms)',ylabel='Narrow-waveform units (%)',title='Equal-mouse cohort fractions',xlim=(.20,.65),ylim=(0,100))
    axs[0].legend(loc='upper left',fontsize=7)
    group=[r for r in contrasts if r['first']==3 and r['second']==2]
    xx=np.array([r['cutoff_ms'] for r in group]);mean=np.array([r['mean_difference_pp'] for r in group])
    axs[1].step(xx,mean,where='post',c='black',lw=1.2)
    axs[1].fill_between(xx,[r['ci98_33_low'] for r in group],[r['ci98_33_high'] for r in group],step='post',color='#9ca9a2',alpha=.25,lw=0)
    axs[1].axhline(0,c='#7e8581',ls='--',lw=.7)
    axs[1].set(xlabel='Trough-to-peak cutoff (ms)',ylabel='Area 3 − Area 2 (percentage points)',title='The closest regional comparison',xlim=(.20,.65))
    for ax in axs:
        for cut in [.35,.45]:ax.axvline(cut,c='#7b837e',lw=.8,ls=':')
        ax.set_xticks([.2,.35,.45,.6])
    for cut in [.35,.45]:
        r=next(r for r in group if r['cutoff_ms']==cut)
        axs[1].scatter([cut],[r['mean_difference_pp']],s=22,c='black',zorder=4)
    fig.text(.045,.115,'At 0.35 ms: Area 3 − Area 2 = +6.7 pp; interval includes zero.',fontsize=8)
    fig.text(.045,.068,'At 0.45 ms: the difference is +15.2 pp; interval is +5.0 to +25.4 pp.',fontsize=8)
    fig.text(.045,.023,'Bands are pointwise intervals, not simultaneous confidence bands over the cutoff search.',fontsize=7.5)
    export(fig,'cutoff_sensitivity','Cutoff sensitivity on the identical 1,448 classifiable units. Left: equal-mouse means with pointwise 95% mouse-bootstrap intervals. Right: the paired Area 3 − Area 2 difference with pointwise 98.33% intervals, correcting three regional comparisons at each fixed cutoff but not the cutoff grid. The original 0.35 ms rule and pre-existing 0.45 ms sensitivity cutoff are marked. Cutoff changes are exploratory and do not validate interneuron identity or justify selecting a cutoff for a desired winner. Sample spacing is 1/30 ms, so the curves are stepwise.',[table,cohort_table,contrast_table],sources)


def distributions_figure(units,sources,table):
    fig,axs=plt.subplots(2,3,figsize=(7.6,5.8));fig.subplots_adjust(left=.085,right=.98,top=.79,bottom=.15,hspace=.55,wspace=.32)
    header(fig,'Waveform widths form distributions, not known cell identities','All classifiable released units. Pooled unit displays below are descriptive; Q7 inference gives mice equal weights.')
    rows=[]
    bins=(np.arange(0,33)-.5)/30
    for col,a in enumerate([1,2,3]):
        group=[r for r in units if r['area']==a and r['classifiable']]
        width=np.array([r['trough_to_peak_ms'] for r in group]);rates=np.array([r['recording_rate_hz'] for r in group])
        axs[0,col].hist(width,bins=bins,weights=np.ones(len(width))*100/len(width),histtype='step',lw=1.2,color=COLORS[col])
        axs[0,col].set(xlim=(0,1),xlabel='Trough-to-peak width (ms)',ylabel='Recorded units per bin (%)',title=f'Area {a} · {len(group)} units')
        axs[1,col].scatter(width,rates,s=7,c=COLORS[col],alpha=.45,edgecolors='none',rasterized=True)
        axs[1,col].set(xlim=(0,1),yscale='log',ylim=(.03,100),xlabel='Trough-to-peak width (ms)',ylabel='Whole-record firing rate (Hz)')
        for ax in axs[:,col]:
            ax.axvline(.35,c='black',ls='--',lw=.7);ax.axvline(.45,c='gray',ls=':',lw=.8)
            ax.set_xticks([0,.35,.45,1],['0','.35','.45','1'])
        hist=np.histogram(width,bins=bins)[0]
        rows.extend(dict(area=a,bin_left_ms=bins[i],bin_right_ms=bins[i+1],units=int(n),fraction_percent=n/len(width)*100) for i,n in enumerate(hist))
    top=max(ax.get_ylim()[1] for ax in axs[0])
    for ax in axs[0]:ax.set_ylim(0,top)
    fig.text(.045,.055,'Dashed: 0.35 ms. Dotted: 0.45 ms. Narrow shape and high ongoing firing rate are different measurements.',fontsize=8)
    fig.text(.045,.018,'Values beyond 1 ms remain in the source tables and the interactive inspector.',fontsize=7.5)
    h=write_table('pooled_width_histograms',rows)
    export(fig,'width_distributions_and_firing_rates','Pooled classifiable unit widths and whole-record firing rates, retaining all units for the denominator even if a width exceeds the displayed 0–1 ms range. Histogram bin width is one 30 kHz sample (0.0333 ms), with each area normalized separately. Scatter plots use exact spike counts on the common LFP clock; rate is not used as a cell-type classifier. A narrow waveform does not by itself establish inhibitory identity or the intrinsic fast-spiking phenotype, and ongoing rate depends on behavioral/network state.',[table,h],sources)


def make_gallery(units,mice,cohort,contrasts,selection):
    info=[]
    for r in units:
        d=mice[r['mouse']];wave=d['waves'][r['released_unit_index']]
        info.append(dict(m=r['mouse'],a=r['area'],id=r['cluster_id'],ok=r['classifiable'],
                         tr=r['trough_sample'],pk=r['peak_sample'],samples=r['width_samples'],
                         hz=round(r['recording_rate_hz'],4),v=np.round(wave,3).tolist()))
    slides=[('waveform_measurement_and_spike_trains','The waveform feature and spike timing'),
            ('waveforms_in_three_mice','All units in three example mice'),
            ('paired_mouse_evidence','Every mouse and paired regional comparisons'),
            ('cutoff_sensitivity','Sensitivity to the classification cutoff'),
            ('width_distributions_and_firing_rates','Width distributions and firing rates')]
    data=dict(units=info,cohort=cohort,contrasts=contrasts)
    # Author the standalone gallery from a task-owned literal HTML template.
    template=(ROOT/'analysis/q07_gallery.html').read_text()
    cards=''.join(f'<figure><h2>{label}</h2><a href="{stem}.pdf"><img src="{stem}.png" alt="{label}" loading="lazy"></a><figcaption>{json.loads((OUT/(stem+"_manifest.json")).read_text())["caption"]}</figcaption><p><a href="{stem}.pdf">PDF</a> · <a href="{stem}.svg">SVG</a></p></figure>' for stem,label in slides)
    html=template.replace('<!-- Q7_DATA -->',json.dumps(data,separators=(',',':'),allow_nan=False)).replace('<!-- Q7_FIGURES -->',cards)
    (OUT/'index.html').write_text(html)


def report(units,cohort,contrasts,sources):
    prim=[r for r in cohort if r['cutoff_ms']==.35];alt=[r for r in cohort if r['cutoff_ms']==.45]
    selected=[r for r in contrasts if r['cutoff_ms'] in [.35,.45]]
    conclusion=dict(primary=prim,sensitivity=alt,paired_comparisons=selected,
        released_units=len(units),classifiable_units=sum(r['classifiable'] for r in units),
        exclusions=[r for r in units if not r['classifiable']],
        conclusion='Area 3 has the highest mean narrow-waveform fraction. At 0.35 ms it exceeds Area 1 but is not separated from Area 2 by the original paired decision rule. Results depend on the cutoff; this is not a measurement of anatomical interneuron density.',
        biological_identity='Unvalidated. Extracellular waveform width supports a putative class proxy only.',
        quality='No extra sorting-QC filter. One supplied waveform fails the original boundary criterion.')
    (OUT/'conclusion.json').write_text(json.dumps(conclusion,indent=2)+'\n')
    lines=['# Q7: narrow-waveform fractions and putative fast-spiking units','',
      'Everything is local; no original questionnaire choice or analysis definition was changed. This supplement reproduces Q7 and makes its assumptions visible.','',
      'The metric is the fraction of classifiable recorded units with a trough-to-peak interval ≤0.35 ms. It is not cells/mm³ or an unbiased count of all neurons in the tissue. We do not know recording volume or cell-type-specific sampling probabilities.','',
      'For each supplied 128-sample best-channel mean AP waveform at 30 kHz, subtract the median of the first 15 samples, find the global negative trough, then find the largest following sample within up to 1.5 ms (46 samples including the trough). Width is (peak index − trough index)/30 milliseconds. These AP templates are distinct from the 500 Hz LFP. The original eligibility rule requires the trough inside samples 1–112, a subsequent peak, and a negative centered trough.','',
      f'Of {len(units)} released units, {sum(r["classifiable"] for r in units)} are classifiable. The excluded waveform is mouse 14, Area 1, cluster 250, with its trough at sample 126 near the end of the template. This waveform-shape eligibility is not a sorting-quality or biological-identity filter. No additional QC exclusion is applied.','',
      'Within each mouse and area, compute 100 × narrow/classifiable. Average the 18 mouse percentages; do not pool all units to determine the cohort estimate. Bootstrap means use 20,000 draws and seed 17007, exactly reproducing the original values. Paired differences use seed 32007 and 98.33% intervals, correcting three regional comparisons at each fixed cutoff. Unadjusted and Bonferroni-adjusted paired t-tests are supplied only as supplementary analyses.','',
      '| Cutoff | Area 1 | Area 2 | Area 3 |','|---|---|---|---|']
    for cut,group in [(.35,prim),(.45,alt)]:lines.append(f'| {cut:.2f} ms | '+ ' | '.join(f'{r["mean_percent"]:.2f}% [{r["ci95_low"]:.2f}, {r["ci95_high"]:.2f}]' for r in group)+' |')
    lines+=['','At 0.35 ms, Area 3 − Area 2 is +6.73 percentage points [−1.17, +15.04]; 14 mice favor Area 3, three favor Area 2 and one ties. Area 3 − Area 1 is +17.60 [5.42, 26.77]. A highest mean is therefore present without a unique leader under the original rule.','',
      'At 0.45 ms, Area 3 − Area 2 is +15.23 [4.97, 25.38], and Area 3 − Area 1 is +16.59 [4.57, 28.30]. Both adjusted intervals are positive at this cutoff. This sensitivity analysis changes which units receive the proxy label; it does not validate one cutoff or establish true inhibitory-cell density. The cutoff grid is exploratory; its confidence bands are pointwise, not simultaneous across thresholds.','',
      'Sampling is 33.3 microseconds per waveform point. The 0.35 ms rule includes intervals up to 10 samples (0.3333 ms); the 0.45 ms rule includes up to 13 samples (0.4333 ms). No interpolation was used for classification, preserving the original calculation.','',
      'The example spike-train autocorrelograms exclude self-spikes by index and use 1 ms lag bins; reference spikes have full ±51 ms exposure. Conditional rates need not approach the whole-record average within this short lag range: bursting, longer correlations and time-varying firing rates can elevate the ACG baseline. Ongoing firing rates and interval summaries are descriptive only. They do not change Q7 assignments. Intrinsic fast-spiking capacity, narrow extracellular waveform, inhibitory transmitter identity and high average firing rate are distinct properties.','',
      'Waveform heatmaps use mice 01, 09 and 18 to match the other question figures. Rows are sorted by width for display; this makes an apparent shape transition by construction and does not prove bimodality. All classifiable unit distributions and rate scatters are pooled displays with that scope explicitly labeled.','',
      'Biological limitations: known pyramidal cells can have thin spikes, and interneurons need not share one width across regions. Geometry, compartment, filtering and cell subtype affect extracellular shape. The same criterion across three anonymized regions is a working proxy, not a validated classifier for each region. [Vigneswaran et al., 2011](https://pmc.ncbi.nlm.nih.gov/articles/PMC3199219/) provides directly identified counterexamples; [CellExplorer documentation](https://cellexplorer.org/pipeline/cell-type-classification/) illustrates that other workflows use different thresholds and additional autocorrelogram features.','',
      'Reproduce: OPENBLAS_NUM_THREADS=1 /Users/deviandr/miniforge3/bin/python3 analysis/q07_figures.py. The standalone local gallery contains an adjustable cutoff and a supplied-waveform inspector. No remote resources or uploads are used.']
    (OUT/'README.md').write_text('\n'.join(lines)+'\n')
    (OUT/'analysis_manifest.json').write_text(json.dumps(dict(
        script_sha256=sha(__file__),template_sha256=sha(ROOT/'analysis/q07_gallery.html'),inputs_sha256=sources,
        classifiable_units=conclusion['classifiable_units'],released_units=len(units),
        original_reconstruction='108 mouse-area-cutoff estimates match original outputs; primary cohort means and CIs match exactly.',
        visual_qa='Pending final inspection.'),indent=2)+'\n')


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    units,mice,sources,table,checks=load()
    per_mouse,cohort,contrasts,mouse_table,cohort_table,contrast_table=summarize(mice)
    style=cns_rcparams();style.update({'font.sans-serif':['Helvetica Neue','Helvetica','Arial','DejaVu Sans'],
        'text.color':'black','axes.labelcolor':'black','xtick.color':'black','ytick.color':'black',
        'figure.facecolor':'white','savefig.facecolor':'white','savefig.transparent':False,'axes.titleweight':'regular'})
    with plt.rc_context(style):
        selection=example_figure(units,mice,sources,table)
        heatmap_figure(mice,sources,table)
        paired_figure(mice,cohort,contrasts,sources,table,cohort_table,contrast_table)
        sensitivity_figure(mice,cohort,contrasts,sources,mouse_table,cohort_table,contrast_table)
        distributions_figure(units,sources,table)
    make_gallery(units,mice,cohort,contrasts,selection)
    report(units,cohort,contrasts,sources)
    print('Q7 figures, exact source tables, and local inspector complete.',flush=True)


if __name__=='__main__':main()
