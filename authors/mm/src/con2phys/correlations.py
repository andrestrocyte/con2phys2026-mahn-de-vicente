"""Spike-count correlations (Q4, Q5 check, Q14 networks)."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d

from con2phys.lfp import CACHE_DIR


def binned_counts(spikes_by_unit, unit_ids, duration, bin_s):
    """(n_units, n_bins) spike counts over [0, duration)."""
    edges = np.arange(0, duration + bin_s, bin_s)
    return np.vstack([np.histogram(spikes_by_unit[u], edges)[0] for u in unit_ids]).astype(np.float32)


def remove_drift(counts, bin_s, window_s=10.0):
    """Subtract a centred moving average (window_s) from each unit's counts."""
    size = max(1, int(round(window_s / bin_s)))
    return counts - uniform_filter1d(counts, size=size, axis=1, mode="nearest")


def count_correlation_matrix(mouse, bin_s=0.1, drift_window_s=10.0, cache_dir=CACHE_DIR, refresh=False):
    """Pearson correlations of drift-corrected spike counts between all units of a mouse.
    Returns (corr, units table with rate_hz). Cached in cache/corr/."""
    path = Path(cache_dir) / "corr" / f"mouse_{mouse.id:02d}_bin{int(bin_s * 1000)}ms.npz"
    units = mouse.units.copy()
    spikes = mouse.spikes_by_unit()
    units["rate_hz"] = [len(spikes[u]) / mouse.duration for u in units.cluster_id]
    if path.exists() and not refresh:
        with np.load(path, allow_pickle=False) as f:
            return f["corr"], units
    c = remove_drift(binned_counts(spikes, units.cluster_id, mouse.duration, bin_s), bin_s, drift_window_s)
    corr = np.corrcoef(c).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, corr=corr)
    return corr, units


def pair_table(corr, units, mouse_id):
    """Long table of unit pairs (i < j) with areas, r, Fisher z and geometric-mean rate."""
    i, j = np.triu_indices(len(units), k=1)
    a = units.area.to_numpy()
    rate = units.rate_hz.to_numpy()
    r = corr[i, j].astype(float)
    return pd.DataFrame(
        {
            "mouse": mouse_id,
            "area_i": a[i],
            "area_j": a[j],
            "r": r,
            "z": np.arctanh(np.clip(r, -0.999, 0.999)),
            "gm_rate": np.sqrt(rate[i] * rate[j]),
        }
    )


def rate_matched(pairs, group="area", bins=np.arange(-2, 2.01, 0.2), seed=0):
    """Subsample pairs so every group has the same number of pairs in each
    log10 geometric-mean-rate bin (removes the rate confound of count correlations)."""
    rng = np.random.default_rng(seed)
    b = np.digitize(np.log10(pairs.gm_rate.clip(lower=1e-3)), bins)
    pairs = pairs.assign(_bin=b)
    keep = []
    for _, sub in pairs.groupby("_bin"):
        counts = sub.groupby(group).size()
        if len(counts) < pairs[group].nunique():
            continue
        n = counts.min()
        for _, g in sub.groupby(group):
            keep.append(g.iloc[rng.choice(len(g), n, replace=False)])
    return pd.concat(keep).drop(columns="_bin")
