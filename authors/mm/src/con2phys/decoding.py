"""Pseudo-population decoding (Q11, Q12).

Units from different mice are combined into one population. Trials are split into folds
*within each mouse and class* before pseudo-trials are built, so a trial never contributes
to both training and test data. Pseudo-trials have equal numbers per class, so accuracy
equals balanced accuracy (chance 50% for two classes).
"""

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from con2phys.spikes import window_counts


@dataclass
class MouseData:
    counts: np.ndarray  # (n_trials, n_units, n_windows), NaN where the window is invalid
    labels: np.ndarray  # (n_trials,)


def window_count_tensor(spikes, unit_ids, trials, windows):
    """windows: list of (anchor column, offset start s, offset end s). A window is valid for a
    trial only if it lies within [trial_start, trial_end] (excludes inter-trial intervals)."""
    out = np.full((len(trials), len(unit_ids), len(windows)), np.nan, dtype=np.float32)
    ts, te = trials.trial_start.to_numpy(), trials.trial_end.to_numpy()
    for w, (anchor, o0, o1) in enumerate(windows):
        s = trials[anchor].to_numpy() + o0
        e = trials[anchor].to_numpy() + o1
        valid = (s >= ts) & (e <= te)
        for u, uid in enumerate(unit_ids):
            out[valid, u, w] = window_counts(spikes[uid], s[valid], e[valid])
    return out


def _fold_ids(labels, n_folds, rng):
    folds = np.empty(len(labels), dtype=int)
    for c in np.unique(labels):
        idx = rng.permutation(np.flatnonzero(labels == c))
        folds[idx] = np.arange(len(idx)) % n_folds
    return folds


def _pseudo(data, pool, trial_mask, window, classes, n_per_class, rng):
    """Pseudo-trials (n_classes * n_per_class, n_units) for one window."""
    X = np.empty((len(classes) * n_per_class, len(pool)))
    y = np.repeat(classes, n_per_class)
    for u, (m, col) in enumerate(pool):
        d = data[m]
        valid = trial_mask[m] & ~np.isnan(d.counts[:, col, window])
        for k, c in enumerate(classes):
            cand = np.flatnonzero(valid & (d.labels == c))
            if len(cand) == 0:
                return None, None
            X[k * n_per_class:(k + 1) * n_per_class, u] = d.counts[rng.choice(cand, n_per_class), col, window]
    return X, y


def _fit_score(Xtr, ytr, Xte, yte, C=1.0):
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))
    clf.fit(Xtr, ytr)
    return clf.score(Xte, yte)


def decode(data, pool, n_units, windows, classes, rng, n_folds=5, n_train=200, n_test=100, select_window=True):
    """One resample: draw n_units from pool, cross-validate over trial folds.

    select_window=True: the best of `windows` is chosen on an inner split of the training
    trials only, then trained on all training trials and scored on the test fold
    (returns mean test accuracy and the chosen windows). Otherwise every window in
    `windows` is scored (returns accuracy per window)."""
    units = [pool[k] for k in rng.choice(len(pool), n_units, replace=False)]
    folds = {m: _fold_ids(d.labels, n_folds, rng) for m, d in data.items()}
    scores, chosen = [], []
    for f in range(n_folds):
        train = {m: folds[m] != f for m in data}
        test = {m: folds[m] == f for m in data}
        if select_window:
            inner = {m: rng.random(len(data[m].labels)) < 0.5 for m in data}
            fit_mask = {m: train[m] & inner[m] for m in data}
            val_mask = {m: train[m] & ~inner[m] for m in data}
            val = []
            for w in windows:
                Xa, ya = _pseudo(data, units, fit_mask, w, classes, n_train // 2, rng)
                Xb, yb = _pseudo(data, units, val_mask, w, classes, n_test, rng)
                val.append(np.nan if Xa is None or Xb is None else _fit_score(Xa, ya, Xb, yb))
            best = windows[int(np.nanargmax(val))]
            Xtr, ytr = _pseudo(data, units, train, best, classes, n_train, rng)
            Xte, yte = _pseudo(data, units, test, best, classes, n_test, rng)
            scores.append(_fit_score(Xtr, ytr, Xte, yte))
            chosen.append(best)
        else:
            per_w = []
            for w in windows:
                Xtr, ytr = _pseudo(data, units, train, w, classes, n_train, rng)
                Xte, yte = _pseudo(data, units, test, w, classes, n_test, rng)
                per_w.append(np.nan if Xtr is None or Xte is None else _fit_score(Xtr, ytr, Xte, yte))
            scores.append(per_w)
    if select_window:
        return float(np.mean(scores)), chosen
    return np.nanmean(np.array(scores), axis=0)
