"""Check source clocks, all-channel computations and synthetic estimator behavior."""
import csv
import hashlib
import importlib.metadata
import json
import os
import platform
from pathlib import Path

import numpy as np
from scipy import signal

from decode import class_score
from directed import evaluate
from fields import ordinal
from lfp import fourier_blocks, pair_spectra, phase_scores
from spike_metrics import ROOT, load
from cohort import OUT, read_stage

CLOCK_MAP = {'start_time':'trial_start','stim_start':'stim_start','outcome':'outcome',
             'stop_time':'trial_end','is_variable_A':'variable_A',
             'is_variable_B':'variable_B','variable_C':'variable_C'}


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def synthetic():
    assert class_score(np.eye(2),np.array([0,2]))==1.0
    rng=np.random.default_rng(512)
    flat=np.arange(1000.)
    random=rng.normal(size=100000)
    h0,_=ordinal(flat,np.array([0]),np.array([2]),2)
    h1,_=ordinal(random,np.array([0]),np.array([200]),2)
    assert abs(h0)<1e-10 and h1>.995
    t=np.arange(0,160,.002)
    x=np.sin(2*np.pi*7*t)
    y=np.sin(2*np.pi*7*t+.65)
    i=14
    lag=pair_spectra(fourier_blocks(x),fourier_blocks(y))[0,i]
    zero=pair_spectra(fourier_blocks(x),fourier_blocks(x))[0,i]
    ppc=phase_scores(x,[np.arange(2.,158.,1/7)],len(t)/500)
    assert lag>.99 and abs(zero)<1e-7 and min(ppc)>.98
    n=18000
    src=rng.poisson(.3,n)
    effect=rng.poisson(np.r_[.15,.15+1.25*src[:-1]])
    other=rng.poisson(.45,n)
    score,_=evaluate(np.column_stack([src,effect,other]),np.zeros((n,0)))
    scores=np.array(score)[:,0]
    assert scores[0]>100 and np.max(np.abs(scores[1:]))<5
    return dict(nonconsecutive_label_balanced_recall=class_score(np.eye(2),np.array([0,2])),
                monotonic_entropy=h0,random_entropy=h1,phase_lag_wpli2=lag,
                zero_lag_wpli2=zero,periodic_spike_ppc=ppc,poisson_control_gain=scores.tolist())


def main():
    spikes,decoded,fields,ripples = [read_stage(s) for s in ['spike_metrics','decode','lfp_full','ripple_spatial']]
    clocks=[]
    for m in range(1,19):
        u,T,trains,groups,t,good=load(m)
        with (ROOT/f'source/trials/m{m:02d}.csv').open(encoding='utf-8-sig') as f:
            rows=list(csv.DictReader(f))
        for key,column in CLOCK_MAP.items():
            independent=np.asarray([float(r[column]) if r[column].strip() else np.nan for r in rows])
            assert np.allclose(independent,u[key],atol=1e-6,rtol=0,equal_nan=True),(m,key)
        assert all(np.all(np.diff(s)>=0) for s in trains)
        assert len(trains)==len(np.unique(u['cluster_id']))
        assert np.all(np.diff(t[good].ravel())>=0),(m,'overlapping valid trial timestamps')
        s,f,d=spikes[m-1],fields[m-1],decoded[m-1]
        assert f['samples']==u['n_samples'].item()
        nch=[len(a) for a in f['power']]
        assert nch==u['channels'][:,0].tolist()
        for key in ('phase','entropy','slope'):
            assert [len(a) for a in f[key]]==nch
        assert len(d['A'])==len(d['C'])==len(d['folds'])==d['n_trials']
        assert all(np.all(np.asarray(v['prediction'])<len(d['C_codes'])) for v in d['c'])
        assert s['complete_trials']==int(good.sum())
        for stage in ('lfp_full','ripple_spatial'):
            archive=OUT/f'{stage}/m{m:02d}.json'
            assert archive.with_suffix('.sha256').read_text().split()[0]==digest(archive)
        assert [v['sites'] for v in ripples[m-1]['areas']]==nch
        with np.load(ROOT/f'source/derived_inputs/m{m:02d}_lfp.npz') as cache:
            for a in range(3):
                for k in range(3):
                    col=int(u['channels'][a,k+1])
                    fx,psd=signal.welch(cache[f'a{a+1}c{k}'],fs=500,nperseg=2000,noverlap=1000)
                    band=(fx>=1)&(fx<=100)
                    v=np.trapz(psd[band],fx[band])
                    expected=f['power'][a][col][0]
                    assert abs(v-expected)<=max(1e-14,abs(expected)*2e-6),(m,a,k,v,expected)
        finite=np.isfinite(t).all(1)
        ordered=(np.diff(t,axis=1)>0).all(1)
        clocks.append(dict(mouse=m,minutes=T/60,units=len(trains),lfp_sites=sum(nch),
                           supplied_trials=len(t),eligible_trials=int(good.sum()),
                           missing_event=int((~finite).sum()),
                           disordered_event=int((finite & ~ordered).sum()),
                           clock_outside=int((finite & ordered & ~good).sum())))
    with (OUT/'recording_audit.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(clocks[0]))
        writer.writeheader()
        writer.writerows(clocks)
    packages=['numpy','scipy','networkx','h5py','scikit-learn','matplotlib','pandas','nbclient','nbformat']
    linked=[ROOT/'source/assets.json',ROOT/'source/questionnaire.pdf',ROOT/'output/q3-reanalysis/per_mouse_summary.csv',
            ROOT/'output/q3-reanalysis/conclusion.json',ROOT/'results/summary.json',
            ROOT/'analysis/q3_reanalysis.py',ROOT/'analysis/fields.py',ROOT/'analysis/spikes.py']
    linked+=sorted((ROOT/'analysis/rigorous').glob('*.py'))+sorted((ROOT/'analysis/rigorous').glob('*.slurm'))
    linked+=sorted((ROOT/'source/derived_inputs').glob('*.npz'))+sorted((ROOT/'source/trials').glob('*.csv'))
    linked+=sorted(OUT.glob('*/*.json'))+sorted(OUT.glob('*/*.sha256'))+[OUT/n for n in ('summary.json','per_mouse.csv','paired_contrasts.csv','recording_audit.csv','fmi_accounting.csv') if (OUT/n).exists()]
    checks=synthetic()
    record=dict(
        coverage={k:sum(row[k] for row in clocks) for k in ('units','lfp_sites','supplied_trials','eligible_trials','missing_event','disordered_event','clock_outside')},
        lfp_validation='All 162 previously retained channel powers independently recomputed and verified against full NWB output',
        synthetic=checks,
        local_python=platform.python_version(),
        local_packages={p:importlib.metadata.version(p) for p in packages},
        fmi_environment=dict(array_id=int(os.environ.get('CON2PHYS_LFP_ARRAY','686066')),acquisition_array_id=int(os.environ.get('CON2PHYS_INPUT_ARRAY','686018')),python='/opt/miniforge3/envs/fmi_luthi/bin/python',
                             ripple_array_id=int(os.environ.get('CON2PHYS_RIPPLE_ARRAY','686105')),
                             container='dj_fmi_luthi_conda_20260511.sif', numpy='1.26.4',scipy='1.15.2',h5py='3.13.0'),
        sha256={p.relative_to(ROOT).as_posix():digest(p) for p in linked},
    )
    (OUT/'provenance.json').write_text(json.dumps(record,indent=2,allow_nan=False))
    print(json.dumps({k:record[k] for k in ('coverage','lfp_validation','synthetic')},indent=2))


if __name__=='__main__':
    main()
