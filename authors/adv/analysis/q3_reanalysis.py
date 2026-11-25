"""LFP-only oscillation screening and independent, context-matched unit analysis.

These explicit operational rules are not a validated physiological ripple
classifier. Config is frozen before cohort results; injected-signal checks are
benchmarks, not estimates of ground-truth specificity in the released data.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from scipy import ndimage, signal

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'output/q3-reanalysis'
FS = 500
CONFIG = {
    'version': 'q3-lfp-independent-v1', 'seed': 1162026,
    'primary_band_hz': [80, 200],
    'sensitivity_bands_hz': [[80, 150], [100, 180], [120, 200]],
    'envelope_smoothing_ms': 4, 'envelope_boundary_robust_z': 2,
    'envelope_peak_robust_z': 5, 'merge_gap_ms': 8,
    'duration_ms': [20, 150], 'clock_guard_s': 2,
    'raw_spectrum_window_ms': 256, 'dpss_NW': 1.5, 'dpss_tapers': 2,
    'raw_peak_prominence_db': 3, 'raw_peak_max_width_hz': 60,
    'raw_peak_local_background_ratio': 2,
    'lfp_control_lags_s': [-1.5,-1.25,-1,-.75,-.5,.5,.75,1,1.25,1.5],
    'minimum_full_cycles': 4, 'maximum_cycle_period_cv': .35,
    'cycle_frequency_tolerance_fraction': .25,
    'spike_window_ms': 50, 'control_grid_ms': 50,
    'match_task_labels': ['A','B','C'], 'match_phase': True,
    'match_phase_position_bins': 3, 'match_pre_activity_quartile': True,
    'pre_activity_interval_ms': [-250,-50], 'maximum_control_distance_s': 300,
    'maximum_controls': 32, 'minimum_controls': 8,
    'control_exclusion_around_accepted_event_s': .15,
    'spike_increase_quantile': .9, 'peth_bin_ms': 20,
    'phase_jitters': 100, 'minimum_spikes_for_unit_PPC': 20,
    'phase_caveat': 'Phase interpolation cannot recover information lost by 500 Hz LFP sampling.',
    'interpretation': 'Oscillatory ripple-band candidates; no anatomical or physiological identity is established.',
}


def write_rows(path, rows):
    rows = list(rows)
    if not rows:
        path.write_text('')
        return
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def native(value):
    if isinstance(value, dict): return {k:native(v) for k,v in value.items()}
    if isinstance(value, (list,tuple)): return [native(v) for v in value]
    if isinstance(value, np.ndarray): return native(value.tolist())
    if isinstance(value, np.integer): return int(value)
    if isinstance(value, np.bool_): return bool(value)
    if isinstance(value, (float,np.floating)): return float(value) if np.isfinite(value) else None
    return value


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(2**20), b''): h.update(block)
    return h.hexdigest()


def robust_z(x):
    med = np.median(x)
    return (x-med)/max(1.4826*np.median(np.abs(x-med)), 1e-20)


def bandpass(x, band):
    return signal.sosfiltfilt(signal.butter(3, band, fs=FS, btype='bandpass', output='sos'), x)


TAPERS = signal.windows.dpss(128, CONFIG['dpss_NW'], Kmax=CONFIG['dpss_tapers'])
FREQ = np.fft.rfftfreq(128, 1/FS)


def raw_psd(segments):
    """Two-taper density in uV²/Hz, calculated on the supplied unfiltered LFP."""
    segments = np.asarray(segments, float)
    segments = segments-segments.mean(axis=-1, keepdims=True)
    values = segments[...,None,:]*TAPERS
    psd = np.abs(np.fft.rfft(values, axis=-1))**2 / (FS*(TAPERS**2).sum(axis=-1)[:,None])
    psd[...,1:-1] *= 2
    return psd.mean(axis=-2)


def spectral_features(x, centers, band):
    if not len(centers): return [], np.empty((0,len(FREQ))), np.empty((0,len(FREQ)))
    offsets = np.arange(-64,64)
    event_psd = raw_psd(x[centers[:,None]+offsets])
    lag = np.rint(np.array(CONFIG['lfp_control_lags_s'])*FS).astype(int)
    background = np.median(raw_psd(x[centers[:,None,None]+lag[None,:,None]+offsets]),axis=1)
    features = []
    scan = (FREQ>=40)&(FREQ<=230)
    scan_indices = np.flatnonzero(scan)
    for psd, control in zip(event_psd,background):
        log = 10*np.log10(np.maximum(psd[scan],1e-20))
        peaks, properties = signal.find_peaks(log,prominence=0)
        choices = [(j,p) for j,p in enumerate(peaks) if band[0]<=FREQ[scan_indices[p]]<=band[1]]
        if not choices:
            features.append(dict(peak_hz=np.nan,prominence_db=0.,width_hz=np.nan,background_ratio=0.,spectral_ok=False))
            continue
        j,p = max(choices,key=lambda item:properties['prominences'][item[0]])
        index = scan_indices[p]
        width = signal.peak_widths(log,[p],rel_height=.5)[0][0]*(FS/128)
        near = np.abs(FREQ-FREQ[index])<=8
        ratio = psd[near].sum()/max(control[near].sum(),1e-20)
        prominence = properties['prominences'][j]
        ok = (prominence>=CONFIG['raw_peak_prominence_db'] and
              width<=CONFIG['raw_peak_max_width_hz'] and ratio>=CONFIG['raw_peak_local_background_ratio'])
        features.append(dict(peak_hz=FREQ[index],prominence_db=prominence,width_hz=width,
                             background_ratio=ratio,spectral_ok=bool(ok)))
    return features,event_psd,background


def detect(x, band):
    bp = bandpass(x,band)
    analytic = signal.hilbert(bp)
    envelope = ndimage.gaussian_filter1d(np.abs(analytic),CONFIG['envelope_smoothing_ms']/1000*FS)
    z = robust_z(envelope)
    edges = np.flatnonzero(np.diff((z>CONFIG['envelope_boundary_robust_z']).astype(np.int8),prepend=0,append=0)).reshape(-1,2)
    if len(edges):
        split = np.flatnonzero(edges[1:,0]-edges[:-1,1]>CONFIG['merge_gap_ms']/1000*FS)+1
        left = np.r_[edges[0,0],edges[split,0]]
        right = np.r_[edges[split-1,1],edges[-1,1]]
    else: left = right = np.array([],int)
    lo,hi = np.array(CONFIG['duration_ms'])/1000*FS
    valid = (right-left>=lo)&(right-left<=hi)&(left>=FS*CONFIG['clock_guard_s'])&(right<len(x)-FS*CONFIG['clock_guard_s'])
    preliminary = []
    for l,r in zip(left[valid],right[valid]):
        k = l+np.argmax(z[l:r])
        if z[k]>=CONFIG['envelope_peak_robust_z']:
            preliminary.append((int(l),int(r),int(k)))
    centers = np.array([p[2] for p in preliminary],int)
    spec,psds,background = spectral_features(x,centers,band)
    rows = []
    for (l,r,k),features in zip(preliminary,spec):
        up = np.flatnonzero((bp[l:r-1]<=0)&(bp[l+1:r]>0))+l
        # Linear zero-crossing interpolation reduces 2 ms sampling quantization.
        cross = up-bp[up]/(bp[up+1]-bp[up]) if len(up) else np.array([])
        periods = np.diff(cross)/FS
        cycles = len(periods)
        cv = periods.std()/periods.mean() if cycles else np.inf
        cycle_hz = 1/periods.mean() if cycles else np.nan
        agree = abs(cycle_hz-features['peak_hz'])/features['peak_hz'] if np.isfinite(features['peak_hz']) else np.inf
        cycle_ok = (cycles>=CONFIG['minimum_full_cycles'] and cv<=CONFIG['maximum_cycle_period_cv'] and
                    agree<=CONFIG['cycle_frequency_tolerance_fraction'])
        accepted = features['spectral_ok'] and cycle_ok
        reasons = []
        if not features['spectral_ok']: reasons.append('raw_spectrum')
        if not cycle_ok: reasons.append('cycles')
        rows.append(dict(sample=k,time_s=k/FS,start_s=l/FS,end_s=r/FS,duration_ms=(r-l)/FS*1000,
                         envelope_z=z[k],**features,full_cycles=cycles,period_cv=cv,cycle_hz=cycle_hz,
                         cycle_ok=bool(cycle_ok),accepted=bool(accepted),rejection=';'.join(reasons) or 'accepted'))
    return rows,dict(bp=bp,analytic=analytic,envelope_z=z,psds=psds,background=background)


def trial_context(u,T):
    intervals=[]
    columns=np.column_stack([u[k] for k in ['start_time','stim_start','outcome','stop_time']])
    valid=np.isfinite(columns).all(1)&(np.diff(columns,axis=1)>0).all(1)&(columns[:,0]>=0)&(columns[:,-1]<=T)
    for trial in np.flatnonzero(valid):
        times=columns[trial]
        labels=tuple(int(u[k][trial]) for k in ['is_variable_A','is_variable_B','variable_C'])
        for phase in range(3): intervals.append((times[phase],times[phase+1],phase,trial,*labels))
    # Do not label gaps around invalid/overlapping trials as known inter-trial intervals.
    for trial in range(len(columns)-1):
        if valid[trial] and valid[trial+1] and columns[trial,3]<columns[trial+1,0]:
            labels=tuple(int(u[k][trial]) for k in ['is_variable_A','is_variable_B','variable_C'])
            intervals.append((columns[trial,3],columns[trial+1,0],3,trial,*labels))
    intervals=np.array(sorted(intervals),float)
    if len(intervals)>1:
        # Ambiguous overlaps are marked unavailable for matching, never silently assigned.
        overlap=intervals[:-1,1]>intervals[1:,0]
        bad=np.r_[overlap,False]|np.r_[False,overlap]
        intervals=intervals[~bad]
    return intervals


def context_at(times,intervals):
    times=np.asarray(times)
    ix=np.searchsorted(intervals[:,0],times,side='right')-1
    clipped=np.clip(ix,0,len(intervals)-1)
    valid=(ix>=0)&(times-.025>=intervals[clipped,0])&(times+.025<intervals[clipped,1])
    relative=(times-intervals[clipped,0])/(intervals[clipped,1]-intervals[clipped,0])
    position=np.minimum(2,np.maximum(0,(relative*3).astype(int)))
    keys=np.column_stack([intervals[clipped,2],position,intervals[clipped,4:7]]).astype(int)
    return valid,keys


def count(spikes,times,width=.05):
    return np.searchsorted(spikes,times+width/2)-np.searchsorted(spikes,times-width/2)


def matched_controls(times,pooled,u,T,accepted_times):
    intervals=trial_context(u,T)
    grid=np.arange(2,T-2,.05)
    valid,keys=context_at(grid,intervals)
    ev_valid,ev_keys=context_at(times,intervals)
    # Match pre-event activity, without using the count in the event's test window.
    pre=np.searchsorted(pooled,grid-.05)-np.searchsorted(pooled,grid-.25)
    event_pre=np.searchsorted(pooled,times-.05)-np.searchsorted(pooled,times-.25)
    quartile=np.full(len(grid),-1,int);event_quartile=np.full(len(times),-1,int)
    for phase in range(4):
        eligible=valid&(keys[:,0]==phase)
        if eligible.any():
            cuts=np.quantile(pre[eligible],[.25,.5,.75])
            quartile[eligible]=np.searchsorted(cuts,pre[eligible],side='right')
            select=ev_valid&(ev_keys[:,0]==phase)
            event_quartile[select]=np.searchsorted(cuts,event_pre[select],side='right')
    if len(accepted_times):
        nearest=np.searchsorted(accepted_times,grid)
        distance=np.minimum(abs(grid-accepted_times[np.minimum(nearest,len(accepted_times)-1)]),
                            abs(grid-accepted_times[np.maximum(nearest-1,0)]))
        valid &= distance>CONFIG['control_exclusion_around_accepted_event_s']
    # A reusable index keeps matching bounded even for long recordings.
    groups={}
    for i in np.flatnonzero(valid): groups.setdefault(tuple(keys[i])+ (int(quartile[i]),),[]).append(i)
    result=[];quality=[]
    for j,t in enumerate(times):
        eligible=np.array(groups.get(tuple(ev_keys[j])+(int(event_quartile[j]),),[]),int) if ev_valid[j] else np.array([],int)
        if len(eligible):
            distance=abs(grid[eligible]-t)
            eligible=eligible[(distance<=CONFIG['maximum_control_distance_s'])&(distance>=1)]
        if len(eligible)>=CONFIG['minimum_controls']:
            # Exact stratum match; prioritize nearby times, then pre-rate agreement.
            order=np.lexsort((abs(pre[eligible]-event_pre[j]),abs(grid[eligible]-t)))
            selected=eligible[order[:CONFIG['maximum_controls']]]
            chosen=grid[selected]
            quality.append(dict(context_eligible=True,matched=True,n_controls=len(chosen),phase=int(ev_keys[j,0]),
               mean_distance_s=float(abs(chosen-t).mean()),pre_event_spikes=int(event_pre[j]),
               control_pre_spikes=float(pre[selected].mean())))
            # Context and pre-activity strata must be exactly equal, without fallback.
            assert np.all(keys[selected]==ev_keys[j]) and np.all(quartile[selected]==event_quartile[j])
        else:
            chosen=np.array([])
            quality.append(dict(context_eligible=bool(ev_valid[j]),matched=False,n_controls=0,
               phase=int(ev_keys[j,0]) if ev_valid[j] else -1,mean_distance_s=np.nan,
               pre_event_spikes=int(event_pre[j]),control_pre_spikes=np.nan))
        result.append(chosen)
    return result,quality


def unit_analysis(trains,cluster,times,bounds,analytic,controls,mouse,area):
    edges=np.arange(-.5,.50001,.02);mid=(edges[:-1]+edges[1:])/2
    rows=[];peth=[];base=[];phase_hist=[]
    matched=np.array([len(c)>0 for c in controls])
    event_times=times[matched]
    control_times=np.concatenate([c for c in controls if len(c)]) if matched.any() else np.array([])
    n=len(times);rng=np.random.default_rng(CONFIG['seed']+mouse*100+area)
    durations=bounds[:,1]-bounds[:,0] if len(bounds) else np.array([])
    jitters=rng.random((CONFIG['phase_jitters'],n))*durations if n else np.empty((CONFIG['phase_jitters'],0))
    def sample_phase(t):
        coords=t*FS
        a=np.clip(coords.astype(int),0,len(analytic)-2);frac=coords-a
        v=analytic[a]*(1-frac)+analytic[a+1]*frac
        return np.angle(v)
    for unit,spikes in zip(cluster,trains):
        if len(event_times):
            counts=np.searchsorted(spikes,event_times[:,None]+edges[1:])-np.searchsorted(spikes,event_times[:,None]+edges[:-1])
            rate=counts.mean(0)/.02
            # Equal event weight, even if events have different numbers of controls.
            reference=np.mean([count(spikes,c).mean()/.05 for c in controls if len(c)])
            observed=count(spikes,event_times).mean()/.05
            control_rate=reference
        else:
            rate=np.full(len(mid),np.nan);reference=observed=control_rate=np.nan
        spike_times=[];event_ids=[]
        for j,(start,end) in enumerate(bounds):
            ts=spikes[np.searchsorted(spikes,start):np.searchsorted(spikes,end)]
            spike_times.extend(ts);event_ids.extend([j]*len(ts))
        ts=np.array(spike_times);ids=np.array(event_ids,int)
        phases=sample_phase(ts) if len(ts) else np.array([])
        ppc=surrogate=np.nan
        if len(ts)>=CONFIG['minimum_spikes_for_unit_PPC']:
            vector=np.exp(1j*phases).sum();number=len(ts)
            ppc=(abs(vector)**2-number)/(number*(number-1))
            shifted=bounds[ids,0]+((ts-bounds[ids,0]+jitters[:,ids])%durations[ids])
            vectors=np.exp(1j*sample_phase(shifted)).sum(1)
            surrogate=np.mean((abs(vectors)**2-number)/(number*(number-1)))
        rows.append(dict(mouse=mouse,area=area,cluster_id=int(unit),matched_events=int(matched.sum()),
           central_rate_hz=observed,matched_control_rate_hz=control_rate,change_hz=observed-control_rate,
           event_spikes_for_phase=len(ts),ppc=ppc,jitter_ppc=surrogate,excess_ppc=ppc-surrogate))
        peth.append(rate);base.append(reference)
        phase_hist.append(np.histogram(phases,bins=np.linspace(-np.pi,np.pi,13))[0])
    return rows,dict(time_ms=mid*1000,peth_hz=np.array(peth),baseline_hz=np.array(base),phase_hist=np.array(phase_hist))


def run_mouse(mouse):
    dest=OUT/'per_mouse'/f'm{mouse:02d}'
    dest.mkdir(parents=True,exist_ok=True)
    with np.load(ROOT/'source/derived_inputs'/f'm{mouse:02d}.npz') as z: u=dict(z)
    T=u['n_samples'].item()/FS
    trains=np.split(u['spike_times'],u['spike_times_index'][:-1])
    trains=[s[(s>=0)&(s<T)] for s in trains]
    previous=json.loads((ROOT/'results'/f'm{mouse:02d}.json').read_text())
    all_events=[];all_units=[];summaries=[];arrays={}
    with np.load(ROOT/'source/derived_inputs'/f'm{mouse:02d}_lfp.npz') as z:
        for area in [1,2,3]:
            x=z[f'a{area}c1'].astype(float)*1e6
            local=[trains[i] for i in np.flatnonzero(u['brain_area']==area)]
            cluster=u['cluster_id'][u['brain_area']==area]
            pooled=np.sort(np.concatenate(local))
            for band in [CONFIG['primary_band_hz']]+CONFIG['sensitivity_bands_hz']:
                events,detail=detect(x,band)
                key=f'{band[0]}-{band[1]}'
                accepted=np.array([r['accepted'] for r in events],bool)
                times=np.array([r['time_s'] for r in events])
                primary=band==CONFIG['primary_band_hz']
                summary=dict(mouse=mouse,area=area,band=key,exposure_min=(T-4)/60,
                    amplitude_candidates=len(events),spectral_pass=sum(r['spectral_ok'] for r in events),
                    cycle_pass=sum(r['cycle_ok'] for r in events),accepted=int(accepted.sum()),
                    rate_per_min=accepted.sum()/((T-4)/60),old_lfp_rate=previous['q']['3'][area-1],
                    old_lfp_plus_spike_rate=previous['diagnostics']['ripple_with_spike_burst'][area-1])
                if primary:
                    matched,quality=matched_controls(times,pooled,u,T,times[accepted])
                    for row,ctrl,q in zip(events,matched,quality):
                        observed=int(count(pooled,np.array([row['time_s']]))[0])
                        reference=count(pooled,ctrl) if len(ctrl) else np.array([])
                        row.update(q)
                        row.update(central_spikes=observed,control_mean=float(reference.mean()) if len(reference) else np.nan,
                           control_q90=float(np.quantile(reference,.9)) if len(reference) else np.nan,
                           spike_increase=bool(observed>np.quantile(reference,.9)) if len(reference) else None,
                           change_mean_unit_hz=(observed-reference.mean())/.05/len(local) if len(reference) else np.nan)
                    selected=np.flatnonzero(accepted)
                    unit_rows,unit_arrays=unit_analysis(local,cluster,times[accepted],
                        np.array([[events[j]['start_s'],events[j]['end_s']] for j in selected]).reshape(-1,2),
                        detail['analytic'],[matched[j] for j in selected],mouse,area)
                    all_units.extend(unit_rows)
                    for name,value in unit_arrays.items(): arrays[f'a{area}_{name}']=value
                    arrays[f'a{area}_cluster_ids']=cluster
                    nmatched=sum(bool(r.get('matched')) for r in events if r['accepted'])
                    enriched=sum(bool(r.get('spike_increase')) for r in events if r['accepted'] and r.get('matched'))
                    deltas=[r['change_mean_unit_hz'] for r in events if r['accepted'] and r.get('matched')]
                    summary.update(matched_accepted=nmatched,spike_increase_events=enriched,
                       spike_increase_fraction=enriched/nmatched if nmatched else np.nan,
                       mean_unit_change_hz=np.mean(deltas) if deltas else np.nan,
                       estimable_phase_units=sum(np.isfinite(r['ppc']) for r in unit_rows),
                       mean_unit_excess_ppc=np.nanmean([r['excess_ppc'] for r in unit_rows]) if any(np.isfinite(r['ppc']) for r in unit_rows) else np.nan,
                       local_units=len(local))
                    # Retain the exact raw spectra and LFP profiles for every candidate.
                    centers=np.array([r['sample'] for r in events],int)
                    arrays[f'a{area}_centers']=centers
                    arrays[f'a{area}_raw']=x[centers[:,None]+np.arange(-125,126)]
                    arrays[f'a{area}_band']=detail['bp'][centers[:,None]+np.arange(-125,126)]
                    arrays[f'a{area}_env']=detail['envelope_z'][centers[:,None]+np.arange(-125,126)]
                    arrays[f'a{area}_psd']=detail['psds'];arrays[f'a{area}_background']=detail['background']
                    control_rows=[]
                    for j,ctrl in enumerate(matched):
                        if accepted[j]:
                            for c in ctrl:control_rows.append(dict(event_time_s=times[j],control_time_s=c,
                                control_spikes=int(count(pooled,np.array([c]))[0])))
                    write_rows(dest/f'area{area}_matched_controls.csv',control_rows)
                for row in events:row.update(mouse=mouse,area=area,band=key)
                all_events.extend(events);summaries.append(summary)
                print(f'm{mouse:02d} a{area} {key}: {len(events)} amplitude → {accepted.sum()} oscillatory candidates',flush=True)
                del detail
    # CSV columns must accommodate the independent spike diagnostics present only for primary band.
    keys=list(dict.fromkeys(k for row in all_events for k in row))
    all_events=[{k:row.get(k,None) for k in keys} for row in all_events]
    write_rows(dest/'events.csv',all_events);write_rows(dest/'units.csv',all_units)
    (dest/'summary.json').write_text(json.dumps(native(summaries),indent=2)+'\n')
    np.savez_compressed(dest/'profiles.npz',frequency_hz=FREQ,**arrays)
    return summaries


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--mice',type=int,nargs='*',default=list(range(1,19)))
    parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    config_path=OUT/'config.json'
    if config_path.exists():
        assert json.loads(config_path.read_text())==CONFIG, 'Refuse to silently change a frozen configuration.'
    else: config_path.write_text(json.dumps(CONFIG,indent=2)+'\n')
    if args.workers==1:
        for mouse in args.mice:run_mouse(mouse)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:list(pool.map(run_mouse,args.mice))
    records=[]
    for path in sorted((OUT/'per_mouse').glob('m*/summary.json')):records.extend(json.loads(path.read_text()))
    keys=list(dict.fromkeys(k for row in records for k in row))
    write_rows(OUT/'per_mouse_summary.csv',[{k:row.get(k,None) for k in keys} for row in records])
    print('Completed requested mice.',flush=True)


if __name__=='__main__':main()
