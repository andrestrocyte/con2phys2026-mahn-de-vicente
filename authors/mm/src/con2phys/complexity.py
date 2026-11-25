"""Q15: Lempel-Ziv complexity of LFP amplitude and of binary spike matrices, per trial
(stimulus -> trial end). One function per mouse so mice can run in parallel."""

import numpy as np
from scipy.signal import hilbert

from con2phys.io import AREAS, LFP_FS
from con2phys.population import lz_complexity


def normalized_lz(binary, rng):
    """LZc of a (channels x time) binary matrix divided by the LZc of its symbols shuffled."""
    shuffled = rng.permutation(binary.ravel()).reshape(binary.shape)
    return lz_complexity(binary) / lz_complexity(shuffled)


def segment_amplitude(lfp, channels, i0, i1, pad):
    """Hilbert amplitude of lfp[channels, i0:i1], computed on the segment padded by `pad`
    samples on each side (clipped to the recording) to keep edge effects out."""
    lo, hi = max(i0 - pad, 0), min(i1 + pad, lfp.shape[1])
    x = np.asarray(lfp[channels, lo:hi], dtype=np.float64)
    x = x - x.mean(axis=1, keepdims=True)
    return np.abs(hilbert(x, axis=1))[:, i0 - lo:i1 - lo]


def binarize_median(seg):
    return seg > np.median(seg, axis=1, keepdims=True)


def mouse_lzc(i, n_ch=10, n_draws=10, n_units=10, spike_bin=0.005, pad_s=1.0, max_len_s=3.0, long_trials="exclude", parts=("lfp", "spikes"), lfp="clean"):
    """Per-area mean normalized LZc for one mouse: LFP (n_draws random sets of n_ch
    channels) and spikes (n_units units, 5 ms bins, analysis units only). Trials whose
    stimulus -> trial end lasts longer than max_len_s (slow / disengaged responses; some run for
    minutes) are excluded (long_trials='exclude') or cut at stimulus + max_len_s ('cap').
    LFP: clean LFP by default; areas without LFP are skipped; areas with fewer than n_ch clean
    channels use all their channels (decision 2026-11-10; recorded as n_channels_used).
    Returns (lfp_rows, spike_rows) as lists of dicts."""
    from con2phys.io import load_mouse
    from con2phys.quality import keep_ids

    m = load_mouse(i, lfp=lfp)
    t = m.valid_trials
    if long_trials == "exclude":
        t = t[(t.trial_end - t.stim_start) <= max_len_s]
    starts = t.stim_start.to_numpy()
    ends = np.minimum(t.trial_end.to_numpy(), starts + max_len_s)
    i0 = np.round(starts * LFP_FS).astype(int)
    i1 = np.round(ends * LFP_FS).astype(int)
    pad = int(pad_s * LFP_FS)
    rng = np.random.default_rng(i)
    rows, spike_rows = [], []
    for a in ([a for a in AREAS if a in m.lfp] if "lfp" in parts else ()):
        lfp = m.lfp[a]
        k_ch = min(n_ch, lfp.shape[0])
        draws = [np.sort(rng.choice(lfp.shape[0], k_ch, replace=False)) for _ in range(n_draws)]
        used = np.unique(np.concatenate(draws))
        pos = {c: k for k, c in enumerate(used)}
        draws_local = [np.array([pos[c] for c in d]) for d in draws]
        vals = []
        for s, e in zip(i0, i1):
            binary = binarize_median(segment_amplitude(lfp, used, s, e, pad))
            vals.append(np.mean([normalized_lz(binary[d], rng) for d in draws_local]))
        rows.append({"mouse": i, "area": a, "lzc": float(np.mean(vals)), "n_trials": len(vals), "n_channels_used": k_ch})

    spikes = m.spikes_by_unit()
    keep = keep_ids(i)
    for a in (AREAS if "spikes" in parts else ()):
        ids = [u for u in m.units.cluster_id[m.units.area == a] if u in keep]
        if len(ids) < n_units:
            continue
        vals = []
        for s, e in zip(starts, ends):
            edges = np.arange(s, e + spike_bin / 2, spike_bin)
            sel = rng.choice(len(ids), n_units, replace=False)
            mat = np.vstack([np.histogram(spikes[ids[k]], edges)[0] > 0 for k in sel])
            if mat.any():
                vals.append(normalized_lz(mat, rng))
        spike_rows.append({"mouse": i, "area": a, "lzc_spikes": float(np.mean(vals)), "n_units": len(ids)})
    return rows, spike_rows


def mouse_lzc_channel(i, n_ch=20, pad_s=1.0, max_len_s=3.0):
    """Per-channel (temporal only) LZc check for Q15: for up to n_ch random channels per area, the
    binarized Hilbert amplitude of each channel alone, LZc / LZc of the same sequence shuffled,
    averaged over channels and trials. Unlike the channels x time matrix, this is not lowered
    by redundancy between channels. Same trials as mouse_lzc (stim -> end <= max_len_s)."""
    from con2phys.io import load_mouse

    m = load_mouse(i, lfp="clean")
    t = m.valid_trials
    t = t[(t.trial_end - t.stim_start) <= max_len_s]
    i0 = np.round(t.stim_start.to_numpy() * LFP_FS).astype(int)
    i1 = np.round(t.trial_end.to_numpy() * LFP_FS).astype(int)
    pad = int(pad_s * LFP_FS)
    rng = np.random.default_rng(1000 + i)
    rows = []
    for a in m.lfp:
        lfp = m.lfp[a]
        chans = np.sort(rng.choice(lfp.shape[0], min(n_ch, lfp.shape[0]), replace=False))
        vals = []
        for s, e in zip(i0, i1):
            binary = binarize_median(segment_amplitude(lfp, chans, s, e, pad))
            vals.append(np.mean([normalized_lz(b[None, :], rng) for b in binary]))
        rows.append({"mouse": i, "area": a, "lzc_channel": float(np.mean(vals)), "n_trials": len(vals),
                     "n_channels": len(chans)})
    return rows
