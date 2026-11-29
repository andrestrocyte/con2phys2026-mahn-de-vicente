"""Use the same mice throughout the Q5 crossed comparison."""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
KEY = ['metric', 'grouping', 'band']
PAIRS = ['1-2', '1-3', '2-3']


def summarize(paths):
    rows = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    original = pd.read_csv(ROOT/'authors/mm/results/q05_data.csv')
    original['pair'] = original.pair.str.replace('<->','-',regex=False)
    original = original.groupby(['mouse','pair']).wpli.mean().sort_index()
    baseline = rows.query('metric == "wPLI²" and grouping == "Individual contacts" and band == "1-100 Hz"')
    current = baseline.set_index(['mouse','pair']).score.sort_index()
    assert original.index.equals(current.index)
    np.testing.assert_allclose(current, original, atol=2e-6, rtol=0)
    print(f'Reproduced {len(original)} mouse/pair means. Maximum absolute difference {(current-original).abs().max():.2g}.')

    cells = rows.pivot(index='mouse',columns=KEY+['pair'],values='score').dropna()
    assert len(cells) == 16 and set(range(1,19))-set(cells.index) == {2,13}
    draw = np.random.default_rng(292026).integers(len(cells),size=(50_000,len(cells)))
    alpha = .05 / (2*3)
    contrasts, effects = [], []
    for series, group in cells.T.groupby(level=KEY):
        values = group.T.droplevel(KEY,axis=1)[PAIRS]
        means = values.mean()
        for a,b in combinations(PAIRS,2):
            d = (values[a]-values[b]).to_numpy()
            lo,hi = np.quantile(d[draw].mean(1),[alpha,1-alpha])
            contrasts.append((*series,a,b,means[a],means[b],d.mean(),lo,hi))
    for a,b in combinations(PAIRS,2):
        def gap(group, band):
            return (cells['wPLI²',group,band,a]-cells['wPLI²',group,band,b]).to_numpy()
        contact = 'Individual contacts'
        depth = 'Three depth means'
        wide = '1-100 Hz'
        narrow = '4-30 Hz'
        for factor, label, diff in [
            ('Band','Individual contacts',gap(contact,narrow)-gap(contact,wide)),
            ('Band','Three depth means',gap(depth,narrow)-gap(depth,wide)),
            ('Grouping','1-100 Hz',gap(depth,wide)-gap(contact,wide)),
            ('Grouping','4-30 Hz',gap(depth,narrow)-gap(contact,narrow)),
        ]:
            lo,hi = np.quantile(diff[draw].mean(1), [.025,.975])
            effects.append((factor,label,a,b,diff.mean(),lo,hi))
    return rows, pd.DataFrame(contrasts,columns=KEY+['pair_a','pair_b','mean_a','mean_b','difference','low98_33','high98_33']), pd.DataFrame(effects,columns=['changed_factor','held_fixed','pair_a','pair_b','change_in_difference','low95','high95'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    rows,contrasts,effects=summarize(sorted(args.source.glob('m*.csv')))
    args.output.mkdir(parents=True,exist_ok=True)
    for suffix,data in [('mice',rows),('contrasts',contrasts),('effects',effects)]:
        data.to_csv(args.output/f'q05_factorial_{suffix}.csv',index=False)
    print(contrasts.round(4).to_string(index=False))
