"""Independent numerical checks, and a local manifest of all evidence files."""
from pathlib import Path
import csv
import hashlib
import json
import numpy as np
from run import ROOT
def verify():
    paths=ROOT/'source/derived_inputs'
    assets=json.loads((ROOT/'source/assets.json').read_text())
    assert len(assets)==18 and any('mouse-12/' in a['path'] and a['modified'].startswith('2026-07-15') for a in assets)
    docs=[json.loads((ROOT/'results'/f'm{i:02d}.json').read_text()) for i in range(1,19)]
    assert sum(sum(d['meta']['units']) for d in docs)==1449
    checks=[]
    for i,d in enumerate(docs,1):
        assert d['analysis_version']=='final-1' and len(d['q'])==15
        with np.load(paths/f'm{i:02d}.npz') as u:
            counts=np.diff(np.r_[0,u['spike_times_index']]);T=u['n_samples'].item()/500
            m=np.array([np.mean(counts[u['brain_area']==a])/T for a in (1,2,3)])
            if d['meta']['outside_spikes']:
                times=u['spike_times']
                offsets=np.r_[0,u['spike_times_index'][:-1]]
                counts=np.array([np.count_nonzero((times[l:r]>=0)&(times[l:r]<T)) for l,r in zip(offsets,u['spike_times_index'])])
                m=np.array([np.mean(counts[u['brain_area']==a])/T for a in (1,2,3)])
            assert np.allclose(m,d['q']['1'])
            assert np.isclose(T,d['meta']['T'])
            # Independent direct DFT of the first 40 Hann epochs vs Welch.
            with np.load(paths/f'm{i:02d}_lfp.npz') as v:
                a=v['a1c1'].astype(float); n=1000;w=np.hanning(n+1)[:-1]
                from scipy.signal import welch
                first=a[:20500];frames=np.lib.stride_tricks.sliding_window_view(first,n)[::500]
                spec=(abs(np.fft.rfft((frames-frames.mean(1,keepdims=True))*w))**2).mean(0)/(500*np.dot(w,w))
                spec[1:-1]*=2
                f,p=welch(first,fs=500,nperseg=1000,noverlap=500)
                assert np.allclose(p,spec,rtol=1e-7,atol=1e-30)
                # Full-session manual field power for the middle site (V^2).
                blocks=np.lib.stride_tricks.sliding_window_view(a,n)[::500]
                summed=0.
                for ix in range(0,len(blocks),128):
                    b=blocks[ix:ix+128];fourier=np.fft.rfft((b-b.mean(1,keepdims=True))*w,axis=1)
                    part=2*np.abs(fourier[:,2:201])**2/(500*np.dot(w,w))
                    summed+=np.trapezoid(part,dx=.5,axis=1).sum()
                actual=d['diagnostics']['depth_power'][0][1]
                manual=summed/len(blocks)
                assert np.isclose(manual,actual,rtol=2e-5,atol=0)
            checks.append(dict(mouse=i,units=int(len(counts)),trials=int(len(u['start_time'])),full_middle_power_relative_error=float(abs(manual/actual-1))))
    results=ROOT/'results'
    with (results/'per_mouse.csv').open() as f:assert len(list(csv.DictReader(f)))==810
    with (results/'paired_contrasts.csv').open() as f:assert len(list(csv.DictReader(f)))==45
    (results/'verification.json').write_text(json.dumps(checks,indent=2))
    manifest=results/'sha256.txt'
    files=[p for sub in ('analysis','source','results','output') for p in (ROOT/sub).rglob('*')
           if p.is_file() and p!=manifest and '__pycache__' not in p.parts and not p.name.endswith('.log')]
    with manifest.open('w') as f:
        for p in sorted(files+[ROOT/'README.md', ROOT/'open-notebooks.command', ROOT/'.jupyter/share/jupyter/kernels/con2phys-local/kernel.json']):
            h=hashlib.sha256()
            with p.open('rb') as inp:
                for block in iter(lambda:inp.read(4*1024**2),b''):h.update(block)
            f.write(f'{h.hexdigest()}  {p.relative_to(ROOT)}\n')
    print('Verified',len(docs),'mice;',len(manifest.read_text().splitlines()),'hashed files')
if __name__=='__main__':verify()
