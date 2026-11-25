"""Ripple detection with superlets, plus validation (spectral peak, sharp wave)."""

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

from con2phys.io import LFP_FS
from con2phys.superlets import superlet_power

RIPPLE_FREQS = np.arange(150.0, 201.0, 10.0)
LOW_FREQS = np.array([100.0, 110.0, 120.0, 130.0])  # neighbouring band for the spectral-peak test


def _runs(mask):
    """(start, stop) index pairs of True runs, stop exclusive."""
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def detect_ripples(
    x,
    fs=LFP_FS,
    edge_sd=2.0,
    peak_sd=5.0,
    min_dur_s=0.015,
    max_dur_s=0.5,
    merge_gap_s=0.015,
    narrowband_ratio=3.0,
    ripple_freqs=RIPPLE_FREQS,
    low_freqs=LOW_FREQS,
    whiten=False,
):
    """Candidate ripples on one channel.

    Ripple amplitude = sqrt of superlet power averaged over 150–200 Hz, z-scored over the
    recording. Events span the run above edge_sd, need a peak above peak_sd and a duration
    within [min_dur_s, max_dur_s]; runs closer than merge_gap_s are merged.
    Spectral-peak test: during the event, 150–200 Hz power relative to its recording median
    must exceed narrowband_ratio x the same for 100–130 Hz (broadband transients such as
    spikes or artifacts raise both).
    whiten=True averages power normalized by each frequency's median instead of raw power,
    so frequencies attenuated by a filter count as much as the others.
    """
    n_low = len(low_freqs)
    freqs = np.concatenate([low_freqs, ripple_freqs])
    p = superlet_power(x, freqs, fs)
    p_norm = p / np.median(p, axis=1, keepdims=True)
    amp = np.sqrt((p_norm if whiten else p)[n_low:].mean(axis=0))
    z = (amp - amp.mean()) / amp.std()

    starts, stops = _runs(z > edge_sd)
    if len(starts) == 0:
        return pd.DataFrame(columns=["start_s", "stop_s", "peak_s", "peak_z", "dur_s", "narrowband", "ratio"])
    gap = int(merge_gap_s * fs)
    keep = np.concatenate([[True], starts[1:] - stops[:-1] > gap])
    starts, stops = starts[keep], np.concatenate([stops[np.flatnonzero(keep)[1:] - 1], [stops[-1]]])

    rows = []
    for s0, s1 in zip(starts, stops):
        dur = (s1 - s0) / fs
        seg = z[s0:s1]
        if seg.max() < peak_sd or not (min_dur_s <= dur <= max_dur_s):
            continue
        ripple_rel = p_norm[n_low:, s0:s1].mean()
        low_rel = p_norm[:n_low, s0:s1].mean()
        ratio = ripple_rel / low_rel
        pk = s0 + int(np.argmax(seg))
        rows.append(
            {
                "start_s": s0 / fs,
                "stop_s": s1 / fs,
                "peak_s": pk / fs,
                "peak_z": float(seg.max()),
                "dur_s": dur,
                "ratio": float(ratio),
                "narrowband": bool(ratio > narrowband_ratio),
            }
        )
    return pd.DataFrame(rows)


def sharp_wave_z(lfp_area, ripple_channel, peak_times, fs=LFP_FS, offsets=(5, 10), band=(1, 30), win_s=0.025):
    """Largest |z| of the low-pass (1–30 Hz) LFP within ±win_s of each ripple peak, over
    channels 100 and 200 µm (5 and 10 channels) above and below the ripple channel."""
    sos = butter(2, band, btype="bandpass", fs=fs, output="sos")
    n_ch = lfp_area.shape[0]
    chans = sorted({ripple_channel + s * o for o in offsets for s in (-1, 1)} & set(range(n_ch)))
    if not chans or len(peak_times) == 0:
        return np.full(len(peak_times), np.nan)
    idx = np.round(np.asarray(peak_times) * fs).astype(int)
    w = int(win_s * fs)
    best = np.zeros(len(idx))
    for c in chans:
        lf = sosfiltfilt(sos, np.asarray(lfp_area[c], dtype=float))
        zc = (lf - lf.mean()) / lf.std()
        win = np.lib.stride_tricks.sliding_window_view(np.pad(zc, w), 2 * w + 1)[idx]
        best = np.maximum(best, np.abs(win).max(axis=1))
    return best


def coincident_in_all_areas(peaks_by_area, tol_s=0.01):
    """For each area, flag events with an event in *both* other areas within tol_s
    (likely a common-reference artifact rather than a local ripple)."""
    flags = {}
    for a, pk in peaks_by_area.items():
        others = [np.sort(v) for b, v in peaks_by_area.items() if b != a]
        f = np.ones(len(pk), dtype=bool)
        for o in others:
            if len(o) == 0:
                f[:] = False
                continue
            j = np.clip(np.searchsorted(o, pk), 1, len(o) - 1) if len(o) > 1 else np.zeros(len(pk), int)
            near = np.minimum(np.abs(o[j] - pk), np.abs(o[np.maximum(j - 1, 0)] - pk))
            f &= near <= tol_s
        flags[a] = f
    return flags
