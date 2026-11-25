"""Plot the measurements from the released cohort tables."""
import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from publication import ROOT, AREAS

QUESTIONS = json.loads((ROOT/'data/questions.json').read_text())
COHORT = pd.read_csv(ROOT/'data/cohort.csv')


def estimates(item):
    rows = COHORT[(COHORT.q == item['q']) & (COHORT.kind == 'reported estimate')].copy()
    names = {method['source']: method['name'] for method in item['methods']}
    rows['method'] = rows.author.map(names)
    return rows.dropna(subset=['method'])[['method','group','value','lower','upper','unit']]


def cohort_plot(item):
    methods = item['methods']
    fig, axes = plt.subplots(1, len(methods), figsize=(3.8 * len(methods), 2.9),
                             layout='constrained', squeeze=False)
    for ax, method in zip(axes[0], methods):
        rows = COHORT[(COHORT.q == item['q']) & (COHORT.author == method['source'])]
        means = rows[rows.kind == 'reported estimate']
        groups = means.group.tolist()
        mice = rows[rows.kind == 'mouse']
        if not mice.empty:
            wide = mice.pivot(index='mouse', columns='group', values='value').reindex(columns=groups)
            ax.plot(range(3), wide.to_numpy().T, '.-', color='#a4aaaf', alpha=.55, lw=.6, ms=2)
        for i, row in enumerate(means.itertuples()):
            ax.vlines(i+.04, row.lower, row.upper, color=AREAS[0], lw=2)
            ax.plot(i+.04, row.value, 'o', color=AREAS[0], ms=4)
        if item['q'] == 2:
            ax.set_yscale('log')
        ticks = ['Before stimulus','Stim. to outcome','After outcome'] if item['q']==12 else groups
        ax.set(xticks=range(3),xticklabels=ticks,ylabel=means.unit.iloc[0],title=method['name'])
        ax.tick_params(axis='x', labelsize=8)
        ax.margins(x=.14)
    return fig
