"""Compare time-resolved 200 ms decoding of variable C using the Q12 decoder."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import file_digest
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from publication import AREAS, GRAY, OUT, ROOT, export, use_style
from decode import class_score, count_matrix, folds, held

ARCHIVE = ROOT / 'authors/adv/results/rigorous/decode'
DATA = ROOT / 'data'
FIGURE = OUT / 'questions/q12_rolling'
OUTCOME_FIGURE = OUT / 'questions/q12_outcome_rolling'
EPOCHS = ('Trial start to stimulus', 'Stimulus to outcome', 'Outcome to trial end')
WINDOW = .2
FRACTIONS = np.linspace(0, 1, 11)
OFFSETS_MS = np.arange(0, 601, 50)
OUTCOME_CENTERS_MS = np.arange(-100, 101, 25)
MIN_COMMON_TRIALS = 10
MIN_MICE = 9


def prepare(path, mouse):
    """Reconstruct the Q12 sample and verify it against the archived decoder input."""
    with path.open('rb') as stream:
        sha256 = file_digest(stream, 'sha256').hexdigest()
    before = json.loads((ARCHIVE / f'm{mouse:02}.json').read_text())
    with np.load(path) as u:
        end = u['n_samples'].item() / 500
        trains = np.split(u['spike_times'], u['spike_times_index'][:-1])
        trains = [t[(t >= 0) & (t < end)] for t in trains]
        clock = np.column_stack([u[k] for k in ('start_time', 'stim_start', 'outcome', 'stop_time')])
        durations = np.diff(clock, axis=1)
        valid = (np.isfinite(clock).all(1) & (durations > 0).all(1)
                 & (clock[:, 0] >= 0) & (clock[:, -1] <= end))
        a, c = u['is_variable_A'], u['variable_C']
        rows = np.flatnonzero(valid & np.isfinite(a) & np.isfinite(c))
        labels = c[rows].astype(int)
    np.testing.assert_array_equal(rows, before['row_index'])
    np.testing.assert_array_equal(labels, np.asarray(before['C_codes'])[before['C']])
    np.testing.assert_array_equal(durations[rows], before['durations'])
    keep = (durations[rows] >= WINDOW).all(1)
    assert keep.sum() == before['fixed_exposure_trials']
    return trains, rows[keep], clock[rows[keep]], labels[keep], before, sha256


def classify(features, labels, rows):
    pred, _, fold = held(features, labels, rows, lda=True)
    return 100 * class_score(pred, labels), fold


def score_windows(trains, rows, clock, labels, starts):
    # Bound the last window at the exact epoch end to avoid crossing the event
    # by a floating-point rounding error. Counts use [start, end).
    ends = np.minimum(starts + WINDOW, clock[:, 1:])
    features = np.log1p(count_matrix(trains, starts, ends) / WINDOW)
    scores, fold_ids = zip(*(classify(features[:, j], labels, rows) for j in range(3)))
    for fold in fold_ids[1:]:
        np.testing.assert_array_equal(fold, fold_ids[0])
    return scores, fold_ids[0]


def record(mouse, axis, position, starts, clock, labels, scores):
    return [dict(mouse=mouse, axis=axis, position=position, epoch=name, recall_pct=score,
                 trials=len(labels), c0=int((labels == 0).sum()), c1=int((labels == 1).sum()),
                 c2=int((labels == 2).sum()),
                 median_start_ms=float(1000 * np.median(starts[:, i] - clock[:, i])))
            for i, (name, score) in enumerate(zip(EPOCHS, scores))]


def analyze_mouse(args):
    inputs, mouse = args
    path = inputs / f'm{mouse:02}.npz'
    trains, rows, clock, labels, before, sha256 = prepare(path, mouse)
    duration = np.diff(clock, axis=1)
    base_classes = np.unique(labels)
    comparison = []
    onset_score, onset_folds = score_windows(trains, rows, clock, labels, clock[:, :-1])
    np.testing.assert_allclose(onset_score, [100 * e['fixed_200ms'] for e in before['c']],
                               rtol=0, atol=1e-10, err_msg=f'mouse {mouse:02}, Q12 onset reproduction')

    # Each trial supports all positions in this scan. The first and last windows
    # start at the epoch onset and 200 ms before its end, respectively.
    end_starts = np.maximum(clock[:, :-1], clock[:, 1:] - WINDOW)
    for j, fraction in enumerate(FRACTIONS):
        starts = clock[:, :-1] + fraction * (end_starts - clock[:, :-1])
        scores, used_folds = (onset_score, onset_folds) if j == 0 else score_windows(
            trains, rows, clock, labels, starts)
        np.testing.assert_array_equal(used_folds, onset_folds)
        comparison.extend(record(mouse, 'relative', int(round(100 * fraction)), starts,
                                 clock, labels, scores))

    for offset in OFFSETS_MS:
        lag = offset / 1000
        accepted = (duration >= WINDOW + lag).all(1)
        c = labels[accepted]
        # Retain the mouse's baseline set of classes. Require at least 10 trials
        # for each common label; class C=1 is rare even in the original sample.
        usable = (np.array_equal(np.unique(c), base_classes)
                  and min((c == 0).sum(), (c == 2).sum()) >= MIN_COMMON_TRIALS)
        if usable:
            usable = all(len(np.unique(c[train])) >= 2 for train, _ in folds(rows[accepted]))
        if not usable:
            continue
        valid_clock = clock[accepted]
        starts = valid_clock[:, :-1] + lag
        scores = onset_score if offset == 0 else score_windows(
            trains, rows[accepted], valid_clock, c, starts)[0]
        comparison.extend(record(mouse, 'elapsed', int(offset), starts, valid_clock, c, scores))
    # Move the center past the outcome itself on those same trials. Intermediate
    # windows contain activity on both sides. The two endpoints stay in one epoch.
    outcome = clock[:, 2]
    for center in OUTCOME_CENTERS_MS:
        start = np.maximum(outcome + (center - 100) / 1000, clock[:, 1])
        end = np.minimum(outcome + (center + 100) / 1000, clock[:, 3])
        score, used_folds = classify(np.log1p(count_matrix(trains, start, end) / WINDOW),
                                     labels, rows)
        np.testing.assert_array_equal(used_folds, onset_folds)
        if abs(center) == 100:
            epoch, position = (EPOCHS[1], 100) if center < 0 else (EPOCHS[2], 0)
            expected = next(r['recall_pct'] for r in comparison if r['axis'] == 'relative'
                            and r['position'] == position and r['epoch'] == epoch)
            np.testing.assert_allclose(score, expected, rtol=0, atol=1e-10)
        comparison.append(dict(mouse=mouse, axis='outcome', position=int(center),
                               epoch='Across outcome', recall_pct=score, trials=len(labels),
                               c0=int((labels == 0).sum()), c1=int((labels == 1).sum()),
                               c2=int((labels == 2).sum()), median_start_ms=float(center - 100)))
    return comparison, {'name': path.name, 'sha256': sha256, 'mouse': mouse,
                        'eligible_200ms_trials': len(rows), 'labels': base_classes.tolist()}


def intervals(frame):
    rng = np.random.default_rng(20261212)
    rows = []
    for (axis, position), sub in frame.groupby(['axis', 'position'], sort=True):
        columns = ['Across outcome'] if axis == 'outcome' else list(EPOCHS)
        values = sub.pivot(index='mouse', columns='epoch', values='recall_pct')[columns]
        assert np.isfinite(values.to_numpy()).all()
        if axis != 'outcome':
            values['Outcome minus stimulus'] = values[EPOCHS[2]] - values[EPOCHS[1]]
        n = len(values)
        bootstrap = rng.integers(n, size=(15000, n))
        trials = int(sub.drop_duplicates('mouse').trials.sum())
        for label in values:
            vector = values[label].to_numpy()
            lo, hi = np.quantile(vector[bootstrap].mean(1), [.025, .975])
            rows.append(dict(axis=axis, position=position, label=label, n_mice=n, n_trials=trials,
                             mean=vector.mean(), low95=lo, high95=hi))
    return pd.DataFrame(rows)


def plot(summary):
    use_style()
    figure, axes = plt.subplots(2, 2, figsize=(7.65, 5.8), layout='constrained',
                                gridspec_kw={'height_ratios': [2.2, 1.1]})
    for col, (axis, xlabel, title) in enumerate([
        ('relative', 'Position of the 200 ms window (%)', 'a   Same trials across positions'),
        ('elapsed', 'Window start after segment onset (ms)', 'b   Same elapsed time after onset'),
    ]):
        top, bottom = axes[:, col]
        sub = summary[summary.axis == axis]
        styles = ('-', '--', '-.')
        for epoch, color, line in zip(EPOCHS, AREAS, styles):
            v = sub[sub.label == epoch]
            supported = v[v.n_mice >= MIN_MICE]
            top.plot(supported.position, supported['mean'], color=color, ls=line, lw=1.25,
                     label=epoch)
            top.fill_between(supported.position, supported.low95, supported.high95,
                             color=color, alpha=.14, lw=0)
        top.set_title(title, loc='left')
        top.set(ylabel='Balanced recall (%)' if col == 0 else None, ylim=(35, 90))
        if col == 0:
            top.legend(loc='upper left', fontsize=7, frameon=False)

        d = sub[sub.label == 'Outcome minus stimulus']
        if axis == 'relative':
            bottom.axhline(0, ls=':', lw=.6, color=GRAY)
            bottom.plot(d.position, d['mean'], 'o-', ms=2.4, lw=1.0, color=GRAY)
            bottom.fill_between(d.position, d.low95, d.high95, color=GRAY, alpha=.16, lw=0)
            bottom.set(ylabel='Outcome minus stimulus\n(percentage points)', xlabel=xlabel,
                       xlim=(-3, 103))
            top.set(xlim=bottom.get_xlim(), xticks=[0, 25, 50, 75, 100])
            bottom.set(xticks=[0, 25, 50, 75, 100])
        else:
            bottom.plot(d.position, d.n_mice, 'o-', ms=2.4, lw=.9, color=GRAY)
            bottom.axhline(MIN_MICE, color=GRAY, lw=.6, ls=':')
            bottom.set(ylim=(0, 19), ylabel='Mice with trial support', xlabel=xlabel,
                       xlim=(-17, OFFSETS_MS[-1]+17), yticks=[0, 9, 18])
            top.set(xlim=bottom.get_xlim())
        top.tick_params(labelbottom=False)
    export(figure, FIGURE)
    plt.close(figure)


def plot_outcome(summary):
    use_style()
    figure, ax = plt.subplots(figsize=(5.85, 3.3), layout='constrained')
    d = summary[summary.axis == 'outcome']
    ax.axvspan(-100, 100, color='#ebedf1', alpha=.65, lw=0, zorder=0)
    ax.axvline(0, color=GRAY, lw=.65, ls=':')
    ax.fill_between(d.position, d.low95, d.high95, color=AREAS[0], alpha=.15, lw=0)
    ax.plot(d.position, d['mean'], 'o-', ms=3.3, lw=1.2, color=AREAS[0])
    ax.scatter([-100, 100], d['mean'].iloc[[0,-1]], s=22, color=[AREAS[1], AREAS[2]], zorder=4)
    ax.text(0, .04, 'Intermediate windows include time on both sides of outcome',
            ha='center', transform=ax.get_xaxis_transform(), fontsize=7)
    ax.set(title='Decoding C as a 200 ms window moves across outcome',
           xlabel='Window center relative to outcome (ms)', ylabel='Balanced recall (%)',
           ylim=(47,82), xlim=(-110,110), xticks=[-100,-50,0,50,100])
    export(figure, OUTCOME_FIGURE)
    plt.close(figure)


def outcome_endpoints(points):
    values = points[points.axis == 'outcome'].pivot(index='mouse', columns='position',
                                                    values='recall_pct')
    before, after = np.array(values[-100]), np.array(values[100])
    difference = before - after
    rng = np.random.default_rng(20261213)
    draws = difference[rng.integers(len(difference), size=(15000, len(difference)))].mean(1)
    lo, hi = np.quantile(draws, [.025, .975])
    return {'before_pct': float(before.mean()), 'after_pct': float(after.mean()),
            'before_minus_after_pp': float(difference.mean()),
            'low95_pp': float(lo), 'high95_pp': float(hi)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True,
                        help='Directory containing the same m01.npz through m18.npz used by original Q12.')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(analyze_mouse, [(args.inputs, m) for m in range(1, 19)]))
    points = pd.DataFrame([row for records, _ in results for row in records])
    relative = points[points.axis == 'relative']
    assert np.all(relative.groupby(['mouse', 'epoch']).trials.nunique() == 1)
    summary = intervals(points)
    points.to_csv(DATA / 'q12_rolling_mice.csv', index=False)
    summary.to_csv(DATA / 'q12_rolling_summary.csv', index=False)
    provenance = {'input_cache_files': [item for _, item in results], 'window_ms': 200,
                  'relative_window_starts_pct': [int(round(100 * p)) for p in FRACTIONS],
                  'elapsed_window_starts_ms': OFFSETS_MS.tolist(), 'elapsed_min_mice': MIN_MICE,
                  'outcome_window_centers_ms': OUTCOME_CENTERS_MS.tolist(),
                  'before_vs_after_outcome': outcome_endpoints(points),
                  'elapsed_min_trials_per_common_label': MIN_COMMON_TRIALS,
                  'interval': 'pointwise 95% mouse bootstrap; 15000 draws; seed 20261212',
                  'control': '0% reproduces every archived matched 200 ms score within 1e-10 percentage points'}
    (DATA / 'q12_rolling_provenance.json').write_text(json.dumps(provenance, indent=2)+'\n')
    plot(summary)
    plot_outcome(summary)
    print(provenance['before_vs_after_outcome'])
    print('Reproduced all 54 archived onset scores.')
    print(summary.query('axis == "relative"').pivot(index='position', columns='label', values='mean').round(2).to_string())
    print(summary.query('axis == "elapsed" and label == "Outcome minus stimulus"')
          [['position','n_mice','n_trials','mean','low95','high95']].round(2).to_string(index=False))


if __name__ == '__main__':
    main()
