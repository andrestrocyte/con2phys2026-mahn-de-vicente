"""Fixed-depth sensitivity for the prior raw-spectrum ripple candidate detector."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from q3_reanalysis import CONFIG, detect
from spike_metrics import ROOT


def analyze(mouse):
    findings=[]
    with np.load(ROOT/f'source/derived_inputs/m{mouse:02d}_lfp.npz') as data:
        for area in (1,2,3):
            rates=[]
            for c in (0,1,2):
                x=data[f'a{area}c{c}'].astype(float)*1e6
                events,_=detect(x,CONFIG['primary_band_hz'])
                rates.append(sum(r['accepted'] for r in events)/((len(x)/500-4)/60))
            findings.append(rates)
    return dict(mouse=mouse,candidate_rate_by_depth=findings)
