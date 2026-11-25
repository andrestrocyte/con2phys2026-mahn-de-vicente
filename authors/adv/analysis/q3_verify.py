"""Independent PSD scaling and native-CSV/spike checks for the Q3 supplement."""
import csv
import json
from pathlib import Path
import numpy as np
from scipy import signal
from q3_reanalysis import ROOT, OUT, CONFIG, TAPERS, raw_psd, sha


def read(path):
    with Path(path).open() as f:return list(csv.DictReader(f))


def native_intervals(mouse,T):
    rows=read(ROOT/'source/trials'/f'm{mouse:02d}.csv')
    raw=np.array([[float(row[k]) if row[k].strip() else np.nan for k in ['trial_start','stim_start','outcome','trial_end']] for row in rows])
    good=np.isfinite(raw).all(1)&(np.diff(raw,axis=1)>0).all(1)&(raw[:,0]>=0)&(raw[:,3]<=T)
    intervals=[]
    for i,row in enumerate(rows):
        if not good[i]:continue
        labels=[int(float(row[k])) for k in ['variable_A','variable_B','variable_C']]
        for p in range(3):intervals.append([raw[i,p],raw[i,p+1],p,*labels])
        if i+1<len(rows) and good[i+1] and raw[i,3]<raw[i+1,0]:intervals.append([raw[i,3],raw[i+1,0],3,*labels])
    return np.array(sorted(intervals))


def context(times,intervals):
    ix=np.searchsorted(intervals[:,0],times-.025,side='right')-1
    assert np.all(ix>=0)
    rows=intervals[ix]
    assert np.all(times-.025>=rows[:,0]) and np.all(times+.025<rows[:,1])
    position=np.minimum(2,((times-rows[:,0])/(rows[:,1]-rows[:,0])*3).astype(int))
    return np.column_stack([rows[:,2],position,rows[:,3:]])


def main():
    with np.load(OUT/'per_mouse/m01/profiles.npz') as z:
        segments=z['a1_raw'][:12,:128]
    direct=raw_psd(segments)
    scipy=[]
    for taper in TAPERS:
        f,p=signal.periodogram(segments,fs=500,window=taper,detrend='constant',axis=-1,scaling='density')
        scipy.append(p)
    np.testing.assert_allclose(direct,np.mean(scipy,axis=0),rtol=2e-12,atol=2e-12)
    checked_events=checked_controls=0
    for mouse in range(1,19):
        folder=OUT/'per_mouse'/f'm{mouse:02d}'
        rows=read(folder/'events.csv')
        summaries=json.loads((folder/'summary.json').read_text())
        with np.load(ROOT/'source/derived_inputs'/f'm{mouse:02d}.npz') as z:
            T=z['n_samples'].item()/500
            trains=np.split(z['spike_times'],z['spike_times_index'][:-1]);areas=z['brain_area']
        intervals=native_intervals(mouse,T)
        for a in [1,2,3]:
            spikes=np.sort(np.concatenate([s[(s>=0)&(s<T)] for s in np.array(trains,dtype=object)[areas==a]]))
            group=[r for r in rows if r['band']=='80-200' and int(r['area'])==a]
            accepted=np.array([float(r['time_s']) for r in group if r['accepted']=='True'])
            summary=next(r for r in summaries if r['area']==a and r['band']=='80-200')
            assert len(accepted)==summary['accepted']
            np.testing.assert_allclose(summary['rate_per_min'],len(accepted)/((T-4)/60))
            path=folder/f'area{a}_matched_controls.csv'
            controls=read(path) if path.stat().st_size else []
            byevent={}
            for row in controls:byevent.setdefault(float(row['event_time_s']),[]).append(row)
            for event in group:
                t=float(event['time_s'])
                if event['accepted']!='True' or event['matched']!='True':continue
                selected=byevent[t];ct=np.array([float(row['control_time_s']) for row in selected])
                assert 8<=len(ct)<=32 and np.all(abs(ct-t)>=1) and np.all(abs(ct-t)<=300)
                keys=context(np.r_[t,ct],intervals)
                assert np.all(keys==keys[0]),(mouse,a,t)
                observed=np.searchsorted(spikes,t+.025)-np.searchsorted(spikes,t-.025)
                reference=np.searchsorted(spikes,ct+.025)-np.searchsorted(spikes,ct-.025)
                assert observed==int(event['central_spikes'])
                np.testing.assert_array_equal(reference,[int(row['control_spikes']) for row in selected])
                np.testing.assert_allclose(reference.mean(),float(event['control_mean']))
                np.testing.assert_allclose(np.quantile(reference,.9),float(event['control_q90']))
                assert bool(observed>np.quantile(reference,.9))==(event['spike_increase']=='True')
                pre=np.searchsorted(spikes,ct-.05)-np.searchsorted(spikes,ct-.25)
                np.testing.assert_allclose(pre.mean(),float(event['control_pre_spikes']))
                ev_pre=np.searchsorted(spikes,t-.05)-np.searchsorted(spikes,t-.25)
                assert ev_pre==int(event['pre_event_spikes'])
                distance=np.min(abs(ct[:,None]-accepted[None,:]),axis=1)
                assert np.all(distance>.15)
                checked_events+=1;checked_controls+=len(ct)
        print(f'Independently checked native trial contexts and spike counts: mouse {mouse:02d}',flush=True)
    for path in OUT.glob('*_manifest.json'):
        manifest=json.loads(path.read_text())
        if 'outputs_sha256' not in manifest:continue
        assert manifest['plot_script_sha256']==sha(ROOT/'analysis/q3_figures.py')
        assert manifest['analysis_script_sha256']==sha(ROOT/'analysis/q3_reanalysis.py')
        assert manifest['configuration_sha256']==sha(OUT/'config.json')
        for section in ['tables_sha256','outputs_sha256']:
            for name,digest in manifest[section].items():assert sha(OUT/name)==digest,(path,name)
    report=dict(psd='Direct two-taper FFT scaling matches independent SciPy periodograms to numerical precision.',
       native_context='All saved matched accepted-event controls independently checked against original trial CSVs for epoch, within-epoch tercile and A/B/C labels.',
       spikes='All saved matched accepted-event and control spike counts, pre-event counts, and increase tags recomputed from retained spike times.',
       exclusion='Control distance, sample size, accepted-event exclusion and rate denominators checked.',
       matched_events=checked_events,control_windows=checked_controls,
       figure_hashes='All figure, table, plot-script, analysis-script and frozen-configuration hashes verified.',
       script_sha256=sha(__file__))
    (OUT/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
