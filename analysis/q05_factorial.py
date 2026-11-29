"""Cross frequency range with contact grouping on the same cleaned LFP."""
import argparse
import csv
from itertools import combinations
from pathlib import Path
import sys

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MM = ROOT / 'authors/mm'
sys.path.insert(0, str(MM/'src'))
from con2phys.connectivity import WPLIAccumulator, epoch_spectra, epoch_starts
from con2phys.lfp_clean import notch, plan

BANDS = {'1-100 Hz': (1, 100), '4-30 Hz': (4, 30)}
FIELDS = ['mouse', 'pair', 'grouping', 'band', 'metric', 'score', 'n_pairs']


def read_clean_lfp(path, mouse):
    channels, lines = plan(mouse)
    lfp = {}
    with h5py.File(path) as f:
        for area, ids in channels.items():
            series = f[f'processing/ecephys/LFP/lfp_area_{area}']
            assert series['starting_time'].attrs['rate'] == 500
            raw = series['data']
            assert raw.attrs['unit'] == 'volts' and raw.attrs['conversion'] == 1 and raw.attrs['offset'] == 0
            out = np.empty((len(ids), raw.shape[0]), dtype=np.float32)
            for i in range(0, len(ids), 8):
                out[i:i+8] = notch(raw[:, ids[i:i+8]].T, lines)
            lfp[area] = out
    return lfp


def run(path, mouse):
    lfp = read_clean_lfp(path, mouse)
    areas = sorted(lfp)
    pairs = tuple(combinations(areas, 2))
    if not pairs:
        raise ValueError(f'No eligible area pairs in mouse {mouse}')
    epochs = epoch_starts(len(lfp[areas[0]][0]), 1000)
    freq = np.fft.rfftfreq(1000, 1/500)
    mask = (freq >= 1) & (freq <= 100)
    frequencies = freq[mask]
    per_contact = {(i,j):WPLIAccumulator(len(lfp[i]),len(lfp[j]),mask) for i,j in pairs}
    per_depth = {pair:WPLIAccumulator(3,3,mask) for pair in pairs}
    shape = (3,3,len(frequencies))
    cross = {pair: np.zeros(shape,dtype=complex) for pair in pairs}
    power = {a: np.zeros((3,len(frequencies))) for a in areas}
    groups = {a: np.array_split(np.arange(len(lfp[a])),3) for a in areas}
    for k in range(0,len(epochs),16):
        starts = epochs[k:k+16]
        transforms = {a: epoch_spectra(lfp[a][:,starts[0]:starts[-1]+1000],
                                       starts-starts[0],1000) for a in areas}
        depth = {a: np.stack([transforms[a][:,g].mean(1) for g in groups[a]],axis=1) for a in areas}
        for a in areas:
            power[a] += (abs(depth[a][...,mask])**2).sum(0)
        for i,j in pairs:
            per_contact[i,j].add(transforms[i],transforms[j])
            per_depth[i,j].add(depth[i],depth[j])
            cross[i,j] += np.einsum('exf,eyf->xyf', depth[i][...,mask], depth[j][...,mask].conj())
    rows = []
    for pair in pairs:
        i,j=pair
        norm = power[i][:,None,:]*power[j][None,:,:]
        coh = np.divide(abs(cross[pair])**2,norm,out=np.full_like(norm,np.nan),where=norm>0)
        for grouping, metric, spectrum in [
            ('Individual contacts','wPLI²',per_contact[pair].result()),
            ('Three depth means','wPLI²',per_depth[pair].result()),
            ('Three depth means','Coherence',coh),
        ]:
            for band,(lo,hi) in BANDS.items():
                valid = (frequencies>=lo)&(frequencies<=hi)
                scores = np.nanmean(spectrum[...,valid],axis=-1)
                rows.append((mouse,f'{i}-{j}',grouping,band,metric,np.nanmean(scores),scores.size))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mouse',type=int)
    parser.add_argument('nwb',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    rows=run(args.nwb,args.mouse)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    part=args.output.with_suffix('.partial')
    with part.open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(FIELDS)
        writer.writerows(rows)
    part.replace(args.output)
    print(f'Mouse {args.mouse}: {len(rows)} estimates')
