"""Cohort inference and inspectable, publication-style Q3 reanalysis figures."""
from __future__ import annotations
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy import signal
from q3_reanalysis import ROOT, OUT, CONFIG, FS, FREQ, count, write_rows, sha, native
from ripple_plot_style import cns_rcparams, CNSPLOTS_COMMIT

COLORS=['#3C5488','#00A087','#E64B35']
MARKERS=['o','s','^']


def read(path):
    with Path(path).open() as f:return list(csv.DictReader(f))


def value(row,key):
    try:return float(row[key])
    except (TypeError,ValueError,KeyError):return np.nan


def estimate(x,level=.95):
    x=np.asarray(x,float);x=x[np.isfinite(x)]
    if not len(x):return [np.nan,np.nan,np.nan,0]
    rng=np.random.default_rng(CONFIG['seed'])
    means=x[rng.integers(0,len(x),(10000,len(x)))].mean(1)
    lo,hi=np.quantile(means,[(1-level)/2,(1+level)/2])
    return [x.mean(),lo,hi,len(x)]


def save(fig,stem,caption,tables):
    paths=[]
    for suffix in ['png','pdf','svg']:
        path=OUT/f'{stem}.{suffix}'
        fig.savefig(path,dpi=270,bbox_inches='tight',pad_inches=.07)
        paths.append(path)
    plt.close(fig)
    manifest=dict(figure=stem,caption=caption,style_commit=CNSPLOTS_COMMIT,
      font='Helvetica Neue, black text',width_in=fig.get_figwidth(),height_in=fig.get_figheight(),
      plot_script_sha256=sha(__file__),analysis_script_sha256=sha(ROOT/'analysis/q3_reanalysis.py'),
      configuration_sha256=sha(OUT/'config.json'),tables_sha256={str(p.relative_to(OUT)):sha(p) for p in tables},
      outputs_sha256={p.name:sha(p) for p in paths})
    (OUT/f'{stem}_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')


def assemble():
    summaries=[];thresholds=[];units=[];recruitment=[];active_rows=[]
    for mouse in range(1,19):
        folder=OUT/'per_mouse'/f'm{mouse:02d}'
        records=json.loads((folder/'summary.json').read_text());summaries.extend(records)
        event_rows=read(folder/'events.csv');units.extend(read(folder/'units.csv'))
        with np.load(ROOT/'source/derived_inputs'/f'm{mouse:02d}.npz') as source:
            area_labels=source['brain_area'];trains=np.split(source['spike_times'],source['spike_times_index'][:-1])
        for area in [1,2,3]:
            group=[r for r in event_rows if int(r['area'])==area and r['band']=='80-200']
            exposure=next(r['exposure_min'] for r in records if r['area']==area and r['band']=='80-200')
            for z in [5,6,7]:
                for cycles in [3,4,5]:
                    for prominence in [2,3,4]:
                        n=sum(value(r,'envelope_z')>=z and value(r,'full_cycles')>=cycles and
                            value(r,'period_cv')<=CONFIG['maximum_cycle_period_cv'] and
                            abs(value(r,'cycle_hz')-value(r,'peak_hz'))/value(r,'peak_hz')<=CONFIG['cycle_frequency_tolerance_fraction'] and
                            value(r,'prominence_db')>=prominence and value(r,'width_hz')<=CONFIG['raw_peak_max_width_hz'] and
                            value(r,'background_ratio')>=CONFIG['raw_peak_local_background_ratio'] for r in group)
                        thresholds.append(dict(mouse=mouse,area=area,envelope_z=z,cycles=cycles,prominence_db=prominence,rate_per_min=n/exposure))
            accepted=[r for r in group if r['accepted']=='True']
            matched=[r for r in accepted if r['matched']=='True']
            controls=read(folder/f'area{area}_matched_controls.csv') if (folder/f'area{area}_matched_controls.csv').stat().st_size else []
            local=[trains[i] for i in np.flatnonzero(area_labels==area)]
            control_by_event={}
            for row in controls:control_by_event.setdefault(float(row['event_time_s']),[]).append(float(row['control_time_s']))
            active_delta=[]
            for row in matched:
                t=float(row['time_s']);reference=np.array(control_by_event[t])
                actual=sum(count(s,np.array([t]))[0]>0 for s in local)
                expected=sum(np.mean(count(s,reference)>0) for s in local)
                active_delta.append((actual-expected)/len(local))
                active_rows.append(dict(mouse=mouse,area=area,event_time_s=t,active_units=int(actual),
                    control_mean_active_units=expected,local_units=len(local),fraction_change=(actual-expected)/len(local),
                    pre_event_spikes=value(row,'pre_event_spikes'),control_pre_spikes=value(row,'control_pre_spikes'),
                    controls=value(row,'n_controls'),mean_control_distance_s=value(row,'mean_distance_s')))
            summary=next(r for r in records if r['area']==area and r['band']=='80-200')
            recruitment.append(dict(mouse=mouse,area=area,accepted=len(accepted),matched=len(matched),
                matching_fraction=len(matched)/len(accepted) if accepted else np.nan,
                spike_increase_fraction=summary['spike_increase_fraction'],mean_unit_change_hz=summary['mean_unit_change_hz'],
                active_fraction_change=np.mean(active_delta) if active_delta else np.nan,
                excess_ppc=summary['mean_unit_excess_ppc'],estimable_phase_units=summary['estimable_phase_units']))
            check=[value(r,'change_hz') for r in units if int(r['mouse'])==mouse and int(r['area'])==area]
            if matched:
                np.testing.assert_allclose(np.nanmean(check),summary['mean_unit_change_hz'],rtol=1e-10,atol=1e-10)
    write_rows(OUT/'threshold_sensitivity_per_mouse.csv',thresholds)
    write_rows(OUT/'unit_responses.csv',units)
    write_rows(OUT/'recruitment_per_mouse.csv',recruitment)
    write_rows(OUT/'matched_event_recruitment.csv',active_rows)
    estimates=[];contrasts=[]
    for band in ['80-200','80-150','100-180','120-200']:
        matrix=np.array([[next(r['rate_per_min'] for r in summaries if r['mouse']==m and r['area']==a and r['band']==band) for a in [1,2,3]] for m in range(1,19)])
        for a in [1,2,3]:
            mean,lo,hi,n=estimate(matrix[:,a-1])
            estimates.append(dict(band=band,area=a,mean=mean,ci_low=lo,ci_high=hi,mice=n))
        for a,b in [(1,2),(1,3),(2,3)]:
            mean,lo,hi,n=estimate(matrix[:,a-1]-matrix[:,b-1],1-.05/3)
            contrasts.append(dict(band=band,area_a=a,area_b=b,mean_difference=mean,ci_low=lo,ci_high=hi,mice=n,confidence=1-.05/3))
    write_rows(OUT/'cohort_rate_estimates.csv',estimates);write_rows(OUT/'paired_rate_contrasts.csv',contrasts)
    return summaries,thresholds,recruitment,estimates,contrasts


def cohort_figure(summaries,thresholds,estimates):
    fig,axs=plt.subplots(2,2,figsize=(6.75,6.2),layout='constrained')
    primary=[r for r in summaries if r['band']=='80-200']
    stages=['amplitude_candidates','spectral_pass','accepted'];stage_table=[]
    for a in [1,2,3]:
        for stage in stages:
            values=[r[stage]/r['exposure_min'] for r in primary if r['area']==a]
            mean,lo,hi,n=estimate(values);stage_table.append(dict(area=a,stage=stage,mean=mean,ci_low=lo,ci_high=hi))
        ys=[r['mean'] for r in stage_table if r['area']==a]
        axs[0,0].plot(range(3),ys,c=COLORS[a-1],marker=MARKERS[a-1],ms=4,lw=1,label=f'Area {a}')
    axs[0,0].set(xticks=[0,1,2],xticklabels=['Amplitude','Raw spectrum','+ cycles'],ylabel='Events / min (mouse mean)',title='a  LFP-only screen; spikes do not select events')
    axs[0,0].legend(fontsize=6.5)
    for a in [1,2,3]:
        group=[r for r in primary if r['area']==a]
        values=np.array([[r['old_lfp_rate'],r['old_lfp_plus_spike_rate'],r['rate_per_min']] for r in group])
        axs[0,1].plot(range(3),values.mean(0),c=COLORS[a-1],marker=MARKERS[a-1],ms=4,lw=1)
        for j in range(3):
            mean,lo,hi,_=estimate(values[:,j]);axs[0,1].plot([j,j],[lo,hi],c=COLORS[a-1],lw=.8)
    axs[0,1].set(xticks=[0,1,2],xticklabels=['Old LFP','Old + spikes','Revised LFP'],ylabel='Events / min (mouse mean)',title='b  Definitions yield different rates')
    bands=['80-200','80-150','100-180','120-200']
    for a in [1,2,3]:
        group=[next(r for r in estimates if r['area']==a and r['band']==b) for b in bands]
        axs[1,0].errorbar(np.arange(4)+(a-2)*.10,[r['mean'] for r in group],
            yerr=np.array([[r['mean']-r['ci_low'] for r in group],[r['ci_high']-r['mean'] for r in group]]),
            c=COLORS[a-1],marker=MARKERS[a-1],ms=4,lw=.9,capsize=1.5)
    axs[1,0].set(xticks=range(4),xticklabels=bands,xlabel='Detection band (Hz)',ylabel='Screen-passing candidates / min',title='c  Frequency-band sensitivity')
    cells=[]
    for i,cycles in enumerate([3,4,5]):
        for j,prominence in enumerate([2,3,4]):
            values=[np.mean([r['rate_per_min'] for r in thresholds if r['area']==a and r['envelope_z']==5 and r['cycles']==cycles and r['prominence_db']==prominence]) for a in [1,2,3]]
            winner=int(np.argmax(values))+1
            axs[1,1].add_patch(plt.Rectangle((j-.5,i-.5),1,1,facecolor=COLORS[winner-1],alpha=.20,edgecolor='white'))
            axs[1,1].text(j,i,f'Area {winner}\n'+ '/'.join(f'{v:.1f}' for v in values),ha='center',va='center',fontsize=6.5)
            cells.append(dict(cycles=cycles,prominence_db=prominence,highest_mean_area=winner,area1_rate=values[0],area2_rate=values[1],area3_rate=values[2]))
    axs[1,1].set(xlim=(-.5,2.5),ylim=(2.5,-.5),xticks=range(3),xticklabels=[2,3,4],yticks=range(3),yticklabels=[3,4,5],
        xlabel='Required raw peak prominence (dB)',ylabel='Required full cycles',title='d  Highest mean under threshold variants')
    write_rows(OUT/'screen_stages.csv',stage_table);write_rows(OUT/'threshold_grid.csv',cells)
    save(fig,'lfp_screen_and_cohort_rates',
      'Eighteen mice, one middle-depth channel per area, common 2 s edge guards for the revised analysis. A: amplitude candidate rate, raw-spectrum pass rate, and joint spectrum/cycle pass rate, averaged equally over mice. B: original LFP, original LFP plus spike-count gate, and revised LFP-only definitions. Revised criteria also broaden the primary band and omit mandatory sharp-wave/flanking-site gates, so differences are not attributable to a single criterion. C: the entire detector is rerun in each band with identical other thresholds. Lines are equal-mouse means; intervals are 95% mouse-bootstrap intervals. D: primary-band variants; each cell gives the highest mean area and the three rates in Area 1/2/3 order. Highest mean is not a significance claim. These remain operational candidates, not validated physiological ripples.',
      [OUT/'per_mouse_summary.csv',OUT/'cohort_rate_estimates.csv',OUT/'screen_stages.csv',OUT/'threshold_grid.csv'])


def recruitment_figure(recruitment):
    fig,axs=plt.subplots(2,2,figsize=(6.75,5.6),layout='constrained')
    metrics=[('matching_fraction','Matched accepted events (%)','a  Context matching coverage',100),
             ('mean_unit_change_hz','Event − matched control (Hz / unit)','b  Independent spike-count recruitment',1),
             ('active_fraction_change','Change in active units (percentage points)','c  Recruitment breadth',100),
             ('excess_ppc','PPC − within-event jitter PPC','d  Exploratory spike–LFP phase consistency',1)]
    table=[]
    for ax,(key,label,title,scale) in zip(axs.flat,metrics):
        for a in [1,2,3]:
            values=np.array([value(r,key) for r in recruitment if r['area']==a])*scale
            good=values[np.isfinite(values)]
            jitter=np.linspace(-.12,.12,len(good))
            ax.scatter(a+jitter,good,s=11,color=COLORS[a-1],marker=MARKERS[a-1],alpha=.7)
            mean,lo,hi,n=estimate(good)
            if n:
                ax.errorbar(a,mean,yerr=[[mean-lo],[hi-mean]],color='black',fmt='D',ms=4,capsize=2,lw=1,zorder=4)
                ax.text(a,.97,f'n={n}',transform=ax.get_xaxis_transform(),ha='center',va='top',fontsize=6.5)
            table.append(dict(metric=key,area=a,mean=mean,ci_low=lo,ci_high=hi,mice=n,scale=scale))
        ax.axhline(0,c='#939b97',ls='--',lw=.6)
        ax.set(xticks=[1,2,3],xticklabels=['Area 1','Area 2','Area 3'],ylabel=label,title=title,xlim=(.5,3.5))
    axs[0,0].set_ylim(-5,112)
    write_rows(OUT/'recruitment_estimates.csv',table)
    save(fig,'independent_spike_recruitment',
      'Primary 80–200 Hz screen; dots are mice, diamonds equal-mouse means with 95% mouse-bootstrap intervals. A: fraction of accepted LFP events having at least eight controls exactly matched on task labels A/B/C, epoch, within-epoch position tercile, and pre-event activity quartile, within ±300 s and at least 1 s away. B: 50 ms spike-count difference, divided by window width and local unit yield; events and units receive equal weights within mouse. C: difference in the fraction of units firing at least once in that 50 ms interval. D: mean per-unit PPC minus 100 within-event circular-time-shift surrogates; units require at least 20 event spikes, then units and mice receive equal weight. Phase values are exploratory because LFP is sampled at 500 Hz. Unmatched events and unestimable units are missing, never zero; n is the number of contributing mice.',
      [OUT/'recruitment_per_mouse.csv',OUT/'recruitment_estimates.csv',OUT/'matched_event_recruitment.csv',OUT/'unit_responses.csv'])


def choose_examples():
    rows=read(OUT/'per_mouse/m01/events.csv')
    group=[r for r in rows if int(r['area'])==1 and r['band']=='80-200']
    categories=[('Accepted',lambda r:r['accepted']=='True' and r['matched']=='True'),
                ('Rejected: raw spectrum',lambda r:r['spectral_ok']=='False' and r['cycle_ok']=='True'),
                ('Rejected: cycles',lambda r:r['spectral_ok']=='True' and r['cycle_ok']=='False')]
    chosen=[]
    for label,rule in categories:
        eligible=[(i,r) for i,r in enumerate(group) if rule(r)]
        assert eligible,label
        i,row=eligible[0];chosen.append((label,i,row))
    return chosen


def examples_figure():
    choices=choose_examples();fig,axs=plt.subplots(5,3,figsize=(8.8,8.5),layout='constrained',sharex='row',
      gridspec_kw={'height_ratios':[1,1,1.15,1.5,1]})
    with np.load(ROOT/'source/derived_inputs/m01.npz') as z:
        local_ids=np.flatnonzero(z['brain_area']==1);cluster=z['cluster_id'][local_ids]
        alltrains=np.split(z['spike_times'],z['spike_times_index'][:-1]);trains=[alltrains[i] for i in local_ids]
    with np.load(OUT/'per_mouse/m01/profiles.npz') as z:profile=dict(z)
    pooled=np.sort(np.concatenate(trains));trace_rows=[];raster_rows=[];spec_rows=[];infos=[]
    for col,(label,i,row) in enumerate(choices):
        time=float(row['time_s']);ms=np.arange(-125,126)/FS*1000
        raw=profile['a1_raw'][i];raw=raw-np.median(raw)
        bp=profile['a1_band'][i]
        bounds=(np.array([float(row['start_s']),float(row['end_s'])])-time)*1000
        axs[0,col].plot(ms,raw,c='black',lw=.7)
        axs[0,col].set_title(f'{chr(97+col)}  {label}\nMouse 1 · Area 1 · {time:.3f} s',loc='left',fontsize=8)
        axs[1,col].plot(ms,bp,c=COLORS[1],lw=.7)
        for ax in axs[:2,col]:
            ax.axvspan(*bounds,color=COLORS[1],alpha=.12,lw=0);ax.axvline(0,c='gray',ls=':',lw=.6)
        axs[2,col].semilogy(FREQ[1:],profile['a1_psd'][i,1:],c='black',lw=.9,label='Event')
        axs[2,col].semilogy(FREQ[1:],profile['a1_background'][i,1:],c='#7d8581',ls='--',lw=.8,label='Local background')
        axs[2,col].axvspan(80,200,color=COLORS[1],alpha=.1,lw=0)
        if col==0:axs[2,col].legend(fontsize=6,loc='lower left')
        axs[2,col].set(xlim=(0,250),xlabel='Frequency (Hz)',xticks=[0,80,140,200,250])
        axs[2,col].text(.98,.97,f'Peak: {value(row,"peak_hz"):.0f} Hz; cycles: {int(row["full_cycles"])}\nProm.: {value(row,"prominence_db"):.1f} dB\nWidth: {value(row,"width_hz"):.1f} Hz\nEvent / background: {value(row,"background_ratio"):.2f}×',transform=axs[2,col].transAxes,ha='right',va='top',fontsize=6.5)
        peak_index=np.argmin(abs(FREQ-value(row,'peak_hz')))
        axs[2,col].scatter([FREQ[peak_index]],[profile['a1_psd'][i,peak_index]],s=9,c=COLORS[1],zorder=4)
        raster=[]
        for unit,train in zip(cluster,trains):
            spikes=(train[(train>=time-.25)&(train<time+.25)]-time)*1000
            raster.append(spikes)
            raster_rows.extend(dict(example=label,cluster_id=int(unit),relative_ms=t) for t in spikes)
        axs[3,col].eventplot(raster,lineoffsets=np.arange(len(raster)),linelengths=.8,linewidths=.5,colors='black')
        axs[3,col].set_ylim(-1,len(raster));tick=np.arange(0,len(raster),20);axs[3,col].set_yticks(tick,cluster[tick])
        ct=np.arange(-.25,.25001,.002);counts=count(pooled,time+ct)
        axs[4,col].plot(ct*1000,counts,c='black',lw=.8)
        if row['matched']=='True':
            axs[4,col].axhline(value(row,'control_mean'),c=COLORS[2],ls='--',lw=.9)
            axs[4,col].text(.98,.95,'Dashed: matched-control mean',transform=axs[4,col].transAxes,ha='right',va='top',fontsize=6)
        for k in [0,1,3,4]:
            axs[k,col].set_xlim(-250,250);axs[k,col].set_xticks([-200,0,200])
            if k>=3:axs[k,col].axvspan(*bounds,color=COLORS[1],alpha=.1,lw=0);axs[k,col].axvline(0,c='gray',ls=':',lw=.6)
        axs[4,col].set_xlabel('Time from LFP peak (ms)')
        for tm,rv,bv in zip(ms,raw,bp):trace_rows.append(dict(example=label,relative_ms=tm,raw_centered_uv=rv,band_uv=bv))
        for freq,ev,bg in zip(FREQ,profile['a1_psd'][i],profile['a1_background'][i]):spec_rows.append(dict(example=label,frequency_hz=freq,event_psd=ev,background_psd=bg))
        infos.append(dict(label=label,**row))
    for ax,label in zip(axs[:,0],['Supplied LFP\n(µV, centered)','80–200 Hz\nLFP (µV)','Raw PSD\n(µV²/Hz)','Unit cluster ID','Spikes / 50 ms']):ax.set_ylabel(label)
    write_rows(OUT/'example_traces.csv',trace_rows);write_rows(OUT/'example_spikes.csv',raster_rows);write_rows(OUT/'example_raw_spectra.csv',spec_rows)
    (OUT/'example_selection.json').write_text(json.dumps(infos,indent=2)+'\n')
    save(fig,'accepted_and_rejected_raw_examples',
      'Earliest Mouse 1 Area 1 accepted event with sufficient matched controls, earliest raw-spectrum rejection that passes the cycle check, and earliest cycle rejection that passes the spectrum check. Selection uses no spike-count response. Rows show median-centered supplied preprocessed LFP, separately filtered LFP, unfiltered two-DPSS event spectra and median spectra from ten nearby windows, all 59 released unit spike trains, and rolling 50 ms population counts. Green shading marks the envelope event. Dashed rust line is the task/pre-activity-matched population control mean. Vertical alignment applies within time-domain rows; the spectral row has its own frequency axis. Acceptance means passing operational criteria, not confirmed physiological ripple identity.',
      [OUT/'example_traces.csv',OUT/'example_spikes.csv',OUT/'example_raw_spectra.csv',OUT/'example_selection.json'])


def neuron_figure():
    fig,axs=plt.subplots(2,3,figsize=(6.75,5.6),layout='constrained',gridspec_kw={'height_ratios':[1.5,1]})
    with np.load(OUT/'per_mouse/m01/profiles.npz') as z:profiles=dict(z)
    rows=[];vmax=0
    for a in [1,2,3]:
        heat=profiles[f'a{a}_peth_hz']-profiles[f'a{a}_baseline_hz'][:,None]
        if np.isfinite(heat).any():vmax=max(vmax,np.nanquantile(abs(heat),.98))
    for a in [1,2,3]:
        p=profiles[f'a{a}_peth_hz'];baseline=profiles[f'a{a}_baseline_hz'];times=profiles[f'a{a}_time_ms'];ids=profiles[f'a{a}_cluster_ids']
        heat=p-baseline[:,None]
        im=axs[0,a-1].imshow(heat,aspect='auto',origin='lower',extent=[-500,500,-.5,len(ids)-.5],
           cmap='RdBu_r',vmin=-vmax,vmax=vmax,interpolation='nearest',rasterized=True)
        tick=np.arange(0,len(ids),max(1,len(ids)//4));axs[0,a-1].set_yticks(tick,ids[tick])
        summary=next(r for r in json.loads((OUT/'per_mouse/m01/summary.json').read_text()) if r['area']==a and r['band']=='80-200')
        axs[0,a-1].set_title(f'{chr(96+a)}  Area {a}\n{summary["matched_accepted"]} matched events; {len(ids)} units')
        axs[0,a-1].set(xlabel='Time from LFP peak (ms)',ylabel='Unit cluster ID')
        axs[0,a-1].axvline(0,c='black',ls=':',lw=.6)
        axs[1,a-1].plot(times,np.nanmean(heat,axis=0),c=COLORS[a-1],lw=1)
        axs[1,a-1].axhline(0,c='gray',ls='--',lw=.6);axs[1,a-1].axvline(0,c='gray',ls=':',lw=.6)
        axs[1,a-1].axvspan(-25,25,color=COLORS[a-1],alpha=.10,lw=0)
        axs[1,a-1].set(xlabel='Time from LFP peak (ms)',ylabel='Mean rate change (Hz)',xlim=(-500,500))
        for unit,values,base in zip(ids,p,baseline):
            for t,rate in zip(times,values):rows.append(dict(area=a,cluster_id=int(unit),relative_ms=t,rate_hz=rate,control_rate_hz=base))
    fig.colorbar(im,ax=axs[0,:],label='Rate − matched control (Hz)',shrink=.8,pad=.02)
    write_rows(OUT/'mouse01_unit_peth.csv',rows)
    save(fig,'matched_single_neuron_responses',
      'Mouse 1, all released units in cluster-ID order, LFP-accepted primary-band events with adequate task/pre-activity matches. Top: mean 20 ms-bin rate minus each unit’s event-weighted 50 ms control rate; common symmetric color scale saturates at the largest within-area 98th percentile. Bottom: equal-unit mean change in Hz. Cells are not sorted by their response. Responses are descriptive, not classifications of significant modulation or cell type. An LFP event can be accepted even if many neurons are silent or decrease their firing.',
      [OUT/'mouse01_unit_peth.csv',OUT/'per_mouse/m01/summary.json'])


def paired_mouse_figure(summaries):
    matrix=np.array([[next(r['rate_per_min'] for r in summaries if r['mouse']==m and r['area']==a and r['band']=='80-200') for a in [1,2,3]] for m in range(1,19)])
    fig,axs=plt.subplots(1,3,figsize=(6.75,3.1),layout='constrained',gridspec_kw={'width_ratios':[1.25,1,1]})
    for m,line in enumerate(matrix):
        axs[0].plot([1,2,3],line,c='#c6ccc8',lw=.55,zorder=1)
    for a in [1,2,3]:
        axs[0].scatter(np.full(18,a),matrix[:,a-1],s=13,c=COLORS[a-1],marker=MARKERS[a-1],zorder=3)
        mean,lo,hi,_=estimate(matrix[:,a-1])
        axs[0].errorbar(a,mean,yerr=[[mean-lo],[hi-mean]],fmt='D',c='black',ms=4,capsize=2,zorder=4)
    for m in [1,13,14]:axs[0].text(.93,matrix[m,0],f'm{m+1:02d}',ha='right',va='center',fontsize=6)
    axs[0].set(xticks=[1,2,3],xticklabels=['Area 1','Area 2','Area 3'],ylabel='Candidates / min',title='a  Mice vary substantially',xlim=(.5,3.4))
    rows=[]
    for ax,(a,b),label in zip(axs[1:],[(1,2),(1,3)],['b','c']):
        differences=matrix[:,a-1]-matrix[:,b-1]
        positions=np.linspace(-.13,.13,18)
        ax.scatter(positions,differences,c=COLORS[a-1],s=13)
        mean,lo,hi,_=estimate(differences,1-.05/3)
        ax.errorbar(.38,mean,yerr=[[mean-lo],[hi-mean]],fmt='D',c='black',ms=4,capsize=3)
        ax.axhline(0,c='gray',ls='--',lw=.7)
        ax.set(xlim=(-.3,.65),xticks=[0,.38],xticklabels=['Mice','Mean + CI'],ylabel='Paired difference (events / min)',title=f'{label}  Area {a} − Area {b}')
        for m,d in enumerate(differences):rows.append(dict(mouse=m+1,area_a=a,area_b=b,difference=d,mean=mean,ci_low=lo,ci_high=hi))
    write_rows(OUT/'paired_mouse_plot_data.csv',rows)
    save(fig,'mouse_variability_and_paired_differences',
      'All 18 mice, primary-band LFP-only screen. A: within-mouse paired area rates, black diamonds equal-mouse means with 95% mouse-bootstrap intervals; high Area 1 recordings are labeled. B–C: each mouse’s paired difference and the cohort mean with 98.33% interval, correcting for three possible regional comparisons. Both intervals cross zero. A consistent highest mean under parameter changes does not establish a regional winner or physiological event identity.',
      [OUT/'per_mouse_summary.csv',OUT/'paired_mouse_plot_data.csv'])


def frequency_figure():
    fig,axs=plt.subplots(2,3,figsize=(6.75,5.0),layout='constrained')
    source_rows=[];hist_rows=[];quality=[];harmonics=[100,120,150,180,200]
    all_events={m:read(OUT/'per_mouse'/f'm{m:02d}'/'events.csv') for m in range(1,19)}
    bins=np.arange(80,208,8)
    for a in [1,2,3]:
        curves=[];histograms=[]
        for m in range(1,19):
            original=json.loads((ROOT/'results'/f'm{m:02d}.json').read_text())['diagnostics']
            f=np.array(original['psd_frequency']);p=np.array(original['psd'][a-1])*1e12
            curves.append(p)
            attenuation=10*np.log10(p[np.argmin(abs(f-200))]/p[np.argmin(abs(f-40))])
            quality.append(dict(mouse=m,area=a,psd_200_to_40_hz_db=attenuation,
                strong_attenuation_flag=bool(attenuation < -60)))
            axs[0,a-1].semilogy(f,p,c='#afb7b2',lw=.4,alpha=.7)
            source_rows.extend(dict(mouse=m,area=a,frequency_hz=freq,psd_uv2_hz=power) for freq,power in zip(f,p))
            peaks=[value(r,'peak_hz') for r in all_events[m] if int(r['area'])==a and r['band']=='80-200' and r['accepted']=='True']
            h=np.histogram(peaks,bins)[0]/len(peaks) if peaks else np.full(len(bins)-1,np.nan)
            histograms.append(h)
            hist_rows.extend(dict(mouse=m,area=a,bin_left_hz=bins[j],bin_right_hz=bins[j+1],fraction=h[j],events=len(peaks)) for j in range(len(h)))
        axs[0,a-1].semilogy(f,np.median(curves,axis=0),c='black',lw=1)
        axs[0,a-1].set(xlim=(40,240),xlabel='Frequency (Hz)',ylabel='Whole-record PSD (µV²/Hz)',title=f'{chr(96+a)}  Area {a}',xticks=[50,100,150,200])
        axs[1,a-1].bar((bins[:-1]+bins[1:])/2,np.nanmean(histograms,axis=0)*100,width=7.3,color=COLORS[a-1],alpha=.8)
        axs[1,a-1].set(xlim=(80,200),xlabel='Candidate raw peak (Hz)',ylabel='Mean within-mouse fraction (%)',xticks=[80,120,160,200])
        for ax in axs[:,a-1]:
            for frequency in harmonics:ax.axvline(frequency,c='#8b938e',lw=.5,ls=':',zorder=0)
    write_rows(OUT/'whole_record_spectra.csv',source_rows);write_rows(OUT/'accepted_peak_histograms.csv',hist_rows)
    write_rows(OUT/'frequency_quality_flags.csv',quality)
    (OUT/'frequency_quality_scope.json').write_text(json.dumps(dict(
        interpretation='A descriptive, post hoc flag for a whole-record 200 Hz/40 Hz power ratio below −60 dB. This does not identify the cause or prove corruption. No recording is excluded from the primary analysis.',
        flagged=[r for r in quality if r['strong_attenuation_flag']],
        possible_causes='Acquisition/preprocessing transfer functions, recording differences or true signal differences cannot be resolved from these spectra alone.'),indent=2)+'\n')
    save(fig,'frequency_structure_and_possible_harmonics',
      'Top: original whole-record Welch PSD averaged across the three retained depth channels within each mouse; thin curves are mice and black is their pointwise median. Frequency points are 2 Hz apart in the retained overview (underlying Welch grid 0.5 Hz). Bottom: raw-event spectral peak frequencies for revised, middle-channel accepted primary-band candidates; each mouse histogram is normalized before the equal-mouse average. Dashed guides mark possible 50/60 Hz mains harmonics at 100/120/150/180/200 Hz. Proximity to a guide is not proof of contamination, and no harmonic veto is imposed. These diagnostics show why band-limited power and a local spectral peak alone cannot establish a physiological ripple source.',
      [OUT/'whole_record_spectra.csv',OUT/'accepted_peak_histograms.csv',OUT/'frequency_quality_flags.csv'])


def validation_figure():
    cases=read(OUT/'injection_cases.csv');table=[]
    fig=plt.figure(figsize=(6.75,6.3),layout='constrained')
    gs=fig.add_gridspec(3,3,height_ratios=[1.1,1,1])
    for col,freq in enumerate([100,140,180]):
        ax=fig.add_subplot(gs[0,col]);matrix=np.zeros((3,3))
        for i,cycles in enumerate([4,6,8]):
            for j,snr in enumerate([4,8,12]):
                select=[r for r in cases if r['signal']=='oscillation' and value(r,'frequency_hz')==freq and value(r,'nominal_cycles')==cycles and value(r,'amplitude_over_band_MAD_sigma')==snr]
                rate=np.mean([r['accepted_at_target']=='True' for r in select]);matrix[i,j]=rate*100
                table.append(dict(signal='oscillation',frequency_hz=freq,cycles=cycles,snr=snr,cases=len(select),accepted=sum(r['accepted_at_target']=='True' for r in select),fraction=rate))
        ax.imshow(matrix,cmap='Greys',vmin=0,vmax=100,origin='lower',aspect='auto')
        for i in range(3):
            for j in range(3):ax.text(j,i,f'{matrix[i,j]:.0f}%',ha='center',va='center',fontsize=7,color='white' if matrix[i,j]>60 else 'black')
        ax.set(xticks=range(3),xticklabels=[4,8,12],yticks=range(3),yticklabels=[4,6,8],xlabel='Peak amplitude / band noise SD',ylabel='Injected cycles',title=f'{chr(97+col)}  {freq} Hz recovery')
    ax=fig.add_subplot(gs[1,:]);types=['sham','sharp_gaussian','sharp_biphasic','brief_step','broadband_noise_burst']
    labels=['Sham (selected)','Sharp Gaussian','Biphasic transient','Brief step','Noise burst']
    for j,name in enumerate(types):
        select=[r for r in cases if r['signal']==name]
        rate=np.mean([r['accepted_at_target']=='True' for r in select])
        ax.bar(j,rate*100,color='#b6bdb9',width=.6)
        ax.text(j,rate*100+2,f'{sum(r["accepted_at_target"]=="True" for r in select)}/{len(select)}',ha='center',fontsize=7)
        table.append(dict(signal=name,frequency_hz=0,cycles=0,snr='pooled',cases=len(select),accepted=sum(r['accepted_at_target']=='True' for r in select),fraction=rate))
    ax.set(xticks=range(5),xticklabels=labels,ylabel='Accepted at target (%)',ylim=(0,40),title='d  Non-oscillatory injections challenge specificity')
    with np.load(OUT/'injection_examples.npz') as z:examples=dict(z)
    for col,name in enumerate(['oscillation','sharp_biphasic']):
        ax=fig.add_subplot(gs[2,:2] if col==0 else gs[2,2])
        times=examples['time_ms'];mask=abs(times)<=150
        raw=examples[name+'_raw'][mask];raw-=np.median(raw)
        gain=max(abs(raw).max(),1e-12)
        ax.plot(times[mask],raw/gain,c='black',lw=.7,label='Raw')
        ax.plot(times[mask],examples[name+'_band'][mask]/gain-1.6,c=COLORS[1],lw=.7,label='Filtered (offset)')
        ax.set(xlabel='Time from injection (ms)',ylabel='Normalized voltage',title=('e  Injected 140 Hz, 8 cycles' if col==0 else 'f  Injected biphasic transient'))
        ax.set_yticks([])
        if col==0:ax.legend(fontsize=6,ncols=2,loc='upper right')
    write_rows(OUT/'injection_summary.csv',table)
    save(fig,'injected_signal_benchmark',
      'Synthetic waveforms added after acquisition/preprocessing to eight real 5 s backgrounds per area in Mouse 1 (24 backgrounds, 960 cases). Backgrounds were selected to lack pre-existing accepted events within ±150 ms of the target; sham acceptance is therefore zero by construction, not a false-positive estimate. A–C: detected primary-band screen-passing event within ±150 ms of injected Hann-windowed sinusoids; 24 cases per cell. D: sham and non-oscillatory injections; counts pool amplitudes. E–F: explicitly simulated example additions on real backgrounds. These are conditional benchmarks, not ground-truth precision, false-positive rate, or neural-source sensitivity for the cohort. The conservative cycle criterion misses many short/weak injected oscillations, while noise bursts can pass; those limitations remain part of the interpretation.',
      [OUT/'injection_cases.csv',OUT/'injection_summary.csv',OUT/'injection_examples.npz',OUT/'injection_scope.json'])


def write_report(estimates,contrasts,recruitment):
    primary=[r for r in estimates if r['band']=='80-200']
    ci=lambda r:f'{r["mean"]:.2f} [{r["ci_low"]:.2f}, {r["ci_high"]:.2f}]'
    lines=['# Q3 reanalysis: separate oscillation screening from neuronal recruitment','',
      'All work is local. Original report/questionnaire values are retained for comparison. No submission or publication occurred. This supplement supersedes any unqualified interpretation of the original Q3 detector as a physiological-ripple classifier.','',
      '## Cohort result','',
      'Primary band 80–200 Hz; middle retained channel in each area; 18 mice, equal mouse weights. Mean screen-passing candidate rates with 95% mouse-bootstrap intervals:','',
      '| Area | Events/min [95% CI] |','|---|---|']
    lines += [f'| {r["area"]} | {ci(r)} |' for r in primary]
    lines += ['','Paired differences use 98.33% intervals (Bonferroni for three regional contrasts):','']
    for r in contrasts:
        if r['band']=='80-200':lines.append(f'- Area {r["area_a"]} − Area {r["area_b"]}: {ci(dict(r,mean=r["mean_difference"]))} events/min.')
    lines += ['','All three primary-band paired intervals include zero. The primary analysis therefore establishes no clear regional winner, even though Area 1 has the highest mean in all four frequency-band analyses and all displayed threshold variants. A few high-rate mice materially influence the mean; the individual-mouse figure makes that heterogeneity visible.']
    lines += ['','## What changed','',
      'LFP acceptance uses no spikes. A smoothed robust-z envelope identifies 20–150 ms amplitude candidates; raw 256 ms two-DPSS spectra must show a local peak in the detection band with ≥3 dB prominence, ≤60 Hz width, and ≥2× nearby-background power around the peak. At least four full bandpass cycles must have period CV ≤0.35 and agree within 25% with the raw spectral peak. These are explicit working rules, not universal biological thresholds or a formal significance test. The primary band is shared across all areas; the whole detector is rerun at 80–150, 100–180 and 120–200 Hz. Primary-band threshold variants are also reported.','',
      'The original detector required a low-frequency deflection and flanking-channel support. Those are no longer mandatory in the revised screen because anonymous areas need not share hippocampal sharp-wave geometry. This and the wider band change the estimand; old/new rate differences cannot be attributed solely to the spectral check. Both analyses still use the existing middle-depth subsample, not all available channels.','',
      'Spike recruitment is measured independently. Controls match trial epoch, within-epoch position tercile, A/B/C labels, and pre-event population-activity quartile; centers are within ±300 s, at least 1 s from the event, and avoid accepted-event peaks by 150 ms. The tested window is 50 ms; pre-event activity is counted from −250 to −50 ms. Up to 32 controls are selected, with at least eight required and no fallback to a looser match. Trial clocks that are missing, disordered, overlapping, or outside the LFP clock are unavailable for matching.','',
      'The analysis reports mean-unit rate change, active-unit fraction change, and the descriptive proportion exceeding matched-control q90. The latter is not a p-value or an acceptance gate. Event/area recruitment estimates use only matched accepted events, with their coverage reported. All released same-area units enter rate/recruitment summaries. Unit PPC requires ≥20 spikes within accepted LFP event boundaries and is compared with 100 within-event circular-time shifts, using the same per-event shifts across units. Unit and mouse means are unweighted within their level. These phase measurements are exploratory at 500 Hz.','',
      '## Validation changes the interpretation','',
      'The injection benchmark contains 648 tapered oscillations plus 312 sham/non-oscillatory cases on 24 real backgrounds. Its full results are in injection_summary.csv and the benchmark figure. The screen rejects the tested sharp/step transients, but misses many short/weak injected oscillations and accepts some broadband noise bursts. It therefore has not earned a claim of reliable physiological ripple detection. The benchmark injects after the acquisition/preprocessing chain and cannot establish sensitivity to neural sources before unknown filtering. Strong parameter consistency in area ordering does not repair imperfect event specificity.','',
      'Of the 648 oscillation injections, 137 (21.1%) pass this conservative screen. Recovery is 3.7%, 14.8%, and 44.9% for 4, 6, and 8 nominal cycles, pooled across tested frequencies and amplitudes. None of the 216 Gaussian, biphasic, or brief-step injections pass, but 16/72 broadband-noise bursts do. Backgrounds were selected to have no pre-existing accepted event at the target, so 0/24 sham detections are zero by construction and are not an estimate of baseline false-positive rate. These results argue for treating the screen as an exploratory operational definition and its failures as material evidence, not tuning thresholds to obtain a favored area.','',
      'Sampling is 500 Hz (Nyquist 250 Hz), giving 2.5 samples/cycle at 200 Hz. Continuous high-sampling-rate AP voltage, behavioral-state labels such as NREM sleep, exact anatomical/layer identities, and all channel traces are not retained here. Complex interpolation of spike phases adds no missing sampling information. Replay is not inferred.','',
      'The frequency diagnostic also marks possible 50/60 Hz mains harmonics. No automatic line-harmonic veto is imposed: genuine biological frequencies can overlap those values, and proximity is not proof of contamination. Unresolved line/reference effects are a further limit on physiological interpretation.','',
      'Many accepted raw spectral peaks occur near the lower end of the 80–200 Hz band; a high-gamma/ripple boundary is therefore still an analytical assumption. Two Area 2 recordings (mice 6 and 17) have whole-record 200 Hz/40 Hz PSD ratios around −89 and −85 dB, markedly steeper than the other Area 2 recordings. A post hoc descriptive ratio flag is saved in frequency_quality_flags.csv. Its cause is unknown and no mouse is removed; acquisition/preprocessing comparability remains unresolved.','',
      '## Figures','',
      '- lfp_screen_and_cohort_rates: gating, old/new rates, frequency-band and threshold sensitivity.',
      '- mouse_variability_and_paired_differences: all mice and corrected paired regional comparisons.',
      '- accepted_and_rejected_raw_examples: supplied LFP, filtered LFP, raw spectra, all local unit spikes, and population counts.',
      '- independent_spike_recruitment: context-match coverage, rate and participation changes, exploratory phase consistency.',
      '- matched_single_neuron_responses: all Mouse 1 units, sorted by cluster ID, with matched-control baselines.',
      '- frequency_structure_and_possible_harmonics: whole-record spectra and equal-mouse candidate frequency distributions.',
      '- injected_signal_benchmark: explicitly simulated positive and negative controls.','',
      'Each figure has editable PDF/SVG, PNG, plotting tables, a caption, and a hash manifest. The frozen rule set is config.json. The 54 mouse-area results and four-band comparisons are inspectable under per_mouse/.','',
      'Methods are motivated by the [ripple detection consensus](https://pmc.ncbi.nlm.nih.gov/articles/PMC9556539/) and the need to distinguish periodic from aperiodic activity described by [Seymour et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC9828710/). This implementation is a custom screen, not an implementation of fBOSC or a validated consensus classifier.','',
      'Reproduce: run analysis/q3_reanalysis.py, analysis/q3_injection_validation.py, then analysis/q3_figures.py with the reference Miniforge interpreter. The cohort run used two local workers and no cluster or external uploads.']
    (OUT/'README.md').write_text('\n'.join(lines)+'\n')
    conclusion=dict(primary_band_hz=CONFIG['primary_band_hz'],rates=primary,
      paired_contrasts=[r for r in contrasts if r['band']=='80-200'],
      scientific_conclusion='No clear regional winner under the revised primary analysis; physiological ripple identity remains unvalidated.',
      interpretation='A consistent highest mean across parameter variants is not proof of a population difference or event identity.',
      original_questionnaire='Retained as the original draft; this supplement records the revised interpretation.')
    (OUT/'conclusion.json').write_text(json.dumps(native(conclusion),indent=2)+'\n')
    gallery=[('lfp_screen_and_cohort_rates','Screening and sensitivity'),
       ('mouse_variability_and_paired_differences','Every mouse and paired contrasts'),
       ('accepted_and_rejected_raw_examples','Accepted and rejected raw examples'),
       ('independent_spike_recruitment','Spike recruitment measured independently'),
       ('matched_single_neuron_responses','Individual-neuron responses'),
       ('frequency_structure_and_possible_harmonics','Frequency structure and possible line harmonics'),
       ('injected_signal_benchmark','Injected-signal benchmark and limitations')]
    body=''.join(f'<figure><h2>{label}</h2><a href="{stem}.pdf"><img src="{stem}.png" alt="{label}"></a><figcaption>{json.loads((OUT/(stem+"_manifest.json")).read_text())["caption"]}</figcaption><p><a href="{stem}.pdf">PDF</a> · <a href="{stem}.svg">SVG</a></p></figure>' for stem,label in gallery)
    table=''.join(f'<tr><td>Area {r["area"]}</td><td>{r["mean"]:.2f}</td><td>{r["ci_low"]:.2f}–{r["ci_high"]:.2f}</td></tr>' for r in primary)
    html='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Q3 · LFP events and neuronal recruitment</title><style>body{font-family:"Helvetica Neue",Helvetica,Arial,sans-serif;color:#000;background:#fff;max-width:1080px;margin:60px auto;padding:0 28px;line-height:1.6}h1{font-size:42px;line-height:1.15;font-weight:500;max-width:800px}h2{font-size:23px;font-weight:500}header{border-top:2px solid #000;padding-top:24px}p{max-width:850px}small{letter-spacing:.1em}figure{margin:70px 0 0;border-top:1px solid #ccc;padding-top:24px}img{width:100%;height:auto}figcaption{font-size:14px;max-width:1000px}table{border-collapse:collapse;margin:24px 0}td,th{border-bottom:1px solid #ccc;text-align:left;padding:9px 32px 9px 0}a{color:#000;text-underline-offset:3px}.note{border-left:3px solid #111;padding-left:20px}@media print{body{margin:0}figure{break-before:page}a{color:#000}}</style><header><small>CON²PHYS / PRIVATE LOCAL REANALYSIS</small><h1>LFP events and neuronal recruitment</h1><p>The revised primary analysis finds <strong>no clear regional winner</strong>. Area 1 has the highest mean candidate rate, but all paired regional intervals include zero after correction for three comparisons.</p><table><tr><th>Area</th><th>Candidates/min</th><th>95% mouse-bootstrap CI</th></tr>'''+table+'''</table><p>18 mice · shared 80–200 Hz rules · LFP-only acceptance · spike recruitment measured against task- and pre-activity-matched controls.</p><p class="note">Passing the screen is not a confirmed physiological ripple. Injection checks reject the tested sharp/step transients, but recover only 137/648 tested oscillations and accept 16/72 broadband-noise bursts. The 500 Hz LFP also limits phase and fast-ripple interpretation.</p><p><a href="README.md">Detailed methods and interpretation</a> · <a href="config.json">Frozen rules</a> · <a href="conclusion.json">Quantitative conclusion</a> · <a href="cohort_rate_estimates.csv">Rate estimates</a></p></header>'''+body+'</html>'
    (OUT/'index.html').write_text(html)


def main():
    style=cns_rcparams();style.update({'font.sans-serif':['Helvetica Neue','Helvetica','Arial','DejaVu Sans'],
       'text.color':'black','axes.labelcolor':'black','xtick.color':'black','ytick.color':'black',
       'figure.facecolor':'white','savefig.facecolor':'white','savefig.transparent':False,'axes.titleweight':'regular'})
    summaries,thresholds,recruitment,estimates,contrasts=assemble()
    with plt.rc_context(style):
        cohort_figure(summaries,thresholds,estimates)
        paired_mouse_figure(summaries)
        recruitment_figure(recruitment)
        examples_figure()
        neuron_figure()
        frequency_figure()
        validation_figure()
    write_report(estimates,contrasts,recruitment)
    source={}
    for mouse in range(1,19):
        for suffix in ['', '_lfp']:
            p=ROOT/'source/derived_inputs'/f'm{mouse:02d}{suffix}.npz';source[p.name]=sha(p)
    manifest=dict(configuration=CONFIG,input_sha256=source,analysis_script_sha256=sha(ROOT/'analysis/q3_reanalysis.py'),
       injection_script_sha256=sha(ROOT/'analysis/q3_injection_validation.py'),plot_script_sha256=sha(__file__),
       inference='Equal mouse means; 10,000 seeded mouse bootstrap samples; paired differences use 98.33% intervals.',
       result_scope='Operational screen-passing ripple-band candidates; physiological identity unverified.',
       visual_qa='Pending final PNG inspection.')
    (OUT/'analysis_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('Figures, source tables and report complete.',flush=True)


if __name__=='__main__':main()
