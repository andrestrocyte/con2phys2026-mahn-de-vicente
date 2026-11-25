"""Repeat the same ripple screen at seven fixed depths and inspect spatial support."""
import json
from pathlib import Path
import sys

import h5py
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from q3_reanalysis import CONFIG, detect, FS


def coalesce(event_lists, tolerance=8):
    """Group different-site peaks within 16 ms of the earliest peak in a group."""
    points = sorted((sample,site) for site,train in enumerate(event_lists) for sample in train)
    clusters = []
    for sample,site in points:
        if not clusters or sample-clusters[-1][0][0] > tolerance:
            clusters.append([])
        clusters[-1].append((sample,site))
    return [(int(np.median([p[0] for p in event])),len({p[1] for p in event}))
            for event in clusters]


def analyze(path, mouse):
    result = []
    with h5py.File(path) as h:
        for area in range(1,4):
            ds = h[f'processing/ecephys/LFP/lfp_area_{area}/data']
            n,nch = ds.shape
            columns = np.rint((nch-1)*np.array([5,20,35,50,65,80,95])/100).astype(int)
            assert len(np.unique(columns))==7
            peaks = []
            for col in columns:
                x = ds[:,col].astype(float)*1e6
                rows,_ = detect(x,CONFIG['primary_band_hz'])
                peaks.append(np.array([r['sample'] for r in rows if r['accepted']],dtype=int))
            events = coalesce(peaks)
            pad = 2*FS
            null = []
            for j in range(1,9):
                # Independent fixed offsets retain each channel's rate.
                shifted = [(v-pad + int(.37*FS*j*i)) % (n-2*pad) + pad
                           for i,v in enumerate(peaks)]
                null.append(sum(k>=2 for _,k in coalesce(shifted)))
            nearby = [(time,k) for time,k in events if k>=2]
            example = None
            if nearby:
                strongest=max(k for _,k in nearby)
                center=next(t for t,k in nearby if k==strongest)
                window=ds[center-50:center+51,:].astype(float)*1e6
                example=dict(center_sample=center,support=strongest,
                             waveform_all_sites=window.T.tolist())
            exposure=(n-2*pad)/FS/60
            result.append(dict(channel_index=columns.tolist(),sites=nch,exposure=exposure,
                               individual_candidates=[len(x) for x in peaks],
                               events=len(events),support_two=len(nearby),support_null=null,
                               support_counts=np.bincount([k for _,k in events],minlength=8).tolist(),
                               example=example))
    return dict(mouse=mouse,areas=result)


if __name__=='__main__':
    mouse,source,destination = int(sys.argv[1]),Path(sys.argv[2]),Path(sys.argv[3])
    doc = analyze(source,mouse)
    tmp=destination.with_suffix('.tmp')
    tmp.write_text(json.dumps(doc,allow_nan=False))
    tmp.replace(destination)
    print(mouse,[a['sites'] for a in doc['areas']],[a['support_two'] for a in doc['areas']],flush=True)
