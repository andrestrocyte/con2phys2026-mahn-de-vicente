"""Compute per-mouse outcomes, with resumable atomic output and clocks/IDs checked."""
import json
import sys
import os
from pathlib import Path
import csv
import numpy as np
from baseline import baseline
import fields
import spikes
ROOT=Path(__file__).resolve().parents[1]
def native(v):
    if isinstance(v,dict):return {str(k):native(x) for k,x in v.items()}
    if isinstance(v,(list,tuple,np.ndarray)):return [native(x) for x in v]
    if isinstance(v,(np.integer,int)):return int(v)
    if isinstance(v,(float,np.floating)):return float(v) if np.isfinite(v) else None
    return v

def compute_mouse(mouse):
    """Compute the complete recording in memory from the retained input arrays."""
    cache=ROOT/'source/derived_inputs'
    with np.load(cache/f'm{mouse:02d}.npz') as f:
        u=dict(f)
    # Compare trial labels and event clocks against the independent official CSV.
    native_csv=ROOT/'source/trials'/f'm{mouse:02d}.csv'
    with native_csv.open(encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    pairs={'start_time':'trial_start','stim_start':'stim_start','outcome':'outcome','stop_time':'trial_end','is_variable_A':'variable_A','is_variable_B':'variable_B','variable_C':'variable_C'}
    for key,col in pairs.items():
        raw=np.array([float(row[col]) if row[col].strip() else np.nan for row in rows])
        assert np.allclose(raw,u[key],rtol=0,atol=1e-6,equal_nan=True),(mouse,col)
    area=u['brain_area'];idx=u['spike_times_index']; times=u.pop('spike_times')
    assert idx[-1]==len(times) and len(np.unique(u['cluster_id']))==len(area)==len(idx)
    assert u['waveform_mean'].shape==(len(area),128) and set(area)=={1,2,3}
    T=u['n_samples'].item()/500
    trains=np.split(times,idx[:-1])
    assert all(np.isfinite(t).all() and (np.diff(t)>=0).all() for t in trains)
    outside=sum(np.sum((t<0)|(t>=T)) for t in trains)
    trains=[t[(t>=0)&(t<T)] for t in trains]
    meta={'mouse':mouse,'T':T,'units':[sum(area==a) for a in (1,2,3)],'channels':u['channels'].tolist(),'spikes':len(times),'outside_spikes':outside}
    q,diag=spikes.analyze(u,trains,T,meta)
    with np.load(cache/f'm{mouse:02d}_lfp.npz') as lfp:
        fields_q,fields_diag=fields.analyze(u,lfp,trains,T,meta)
    q.update(fields_q);diag.update(fields_diag)
    num,fits=baseline(u,trains,T)
    diag['anticipatory_tau']=q[10];diag['iti_fits']=fits
    q[10]=[fit['tau'] for fit in fits];meta['iti_baselines']=num
    assert set(q)==set(range(1,16)) and all(len(v)==3 for v in q.values())
    return native(dict(meta=meta, q=q, diagnostics=diag, analysis_version='final-1'))

def run(mouse):
    result=compute_mouse(mouse)
    out=ROOT/'results'/f'm{mouse:02d}.json'
    tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(result,allow_nan=False))
    os.replace(tmp,out);print('analyzed',mouse,flush=True)
if __name__=='__main__':
    for i in (map(int,sys.argv[1:]) if len(sys.argv)>1 else range(1,19)):run(i)
