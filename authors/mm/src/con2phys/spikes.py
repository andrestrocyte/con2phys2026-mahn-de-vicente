"""Single-unit measures."""

import numpy as np
import pandas as pd


def window_counts(spike_times, starts, stops):
    """Spike counts of one unit (sorted times) in each [start, stop) window."""
    st = np.asarray(spike_times)
    return np.searchsorted(st, stops) - np.searchsorted(st, starts)


def duplicate_units(corr, units, spikes, r_max=0.8):
    """cluster_ids to drop so no within-area pair has count correlation > r_max
    (keeps the unit with more spikes; likely one neuron split into two units)."""
    drop = set()
    area = units.area.to_numpy()
    ids = units.cluster_id.to_numpy()
    i, j = np.where(np.triu(corr, k=1) > r_max)
    for a, b in zip(i, j):
        if area[a] != area[b] or ids[a] in drop or ids[b] in drop:
            continue
        drop.add(ids[a] if len(spikes[ids[a]]) < len(spikes[ids[b]]) else ids[b])
    return drop


def firing_rates(mouse):
    """Mean firing rate of every unit over the full recording (spikes / LFP duration).

    Returns the mouse's unit table with columns n_spikes and rate_hz added.
    """
    ids = mouse.units.cluster_id.to_numpy()
    index = pd.Series(np.arange(len(ids)), index=ids)
    counts = np.bincount(index.loc[np.asarray(mouse.spike_clusters)].to_numpy(), minlength=len(ids))
    out = mouse.units.copy()
    out["n_spikes"] = counts
    out["rate_hz"] = counts / mouse.duration
    return out
