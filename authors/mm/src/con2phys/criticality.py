"""DFA and functional E/I (fE/I, Bruining et al. 2020, Sci Rep 10:9195) on amplitude envelopes.

fE/I idea: in a critical network, windows with higher mean amplitude have
proportionally larger (amplitude-normalized) fluctuations when excitation dominates
and smaller ones when inhibition dominates. fE/I = 1 - corr(window amplitude,
window normalized fluctuation); > 1 excitation-dominated, < 1 inhibition-dominated.
Only meaningful when the envelope shows long-range temporal correlations (DFA > 0.6).
"""

import numpy as np
from scipy.signal import butter, hilbert, sosfiltfilt


def amplitude_envelope(x, fs, band, order=4):
    sos = butter(order, band, btype="bandpass", fs=fs, output="sos")
    return np.abs(hilbert(sosfiltfilt(sos, np.asarray(x, dtype=float))))


def _window_starts(n, win, overlap):
    step = max(1, int(round(win * (1 - overlap))))
    return np.arange(0, n - win + 1, step)


def _detrended_std(segments):
    """Std of each row after removing its least-squares linear trend."""
    t = np.arange(segments.shape[1])
    A = np.vstack([t, np.ones_like(t)]).T
    coef, *_ = np.linalg.lstsq(A, segments.T, rcond=None)
    return (segments - (A @ coef).T).std(axis=1)


def dfa(signal, fs, window_s, overlap=0.5):
    """Detrended fluctuation analysis. Returns (window sizes in s, F(n), exponent)."""
    x = np.asarray(signal, dtype=float)
    profile = np.cumsum(x - x.mean())
    sizes, fluct = [], []
    for w_s in window_s:
        win = int(round(w_s * fs))
        starts = _window_starts(len(profile), win, overlap)
        if len(starts) < 2:
            continue
        segs = np.lib.stride_tricks.sliding_window_view(profile, win)[starts]
        sizes.append(win / fs)
        fluct.append(np.mean(_detrended_std(segs)))
    sizes, fluct = np.array(sizes), np.array(fluct)
    exponent = np.polyfit(np.log10(sizes), np.log10(fluct), 1)[0]
    return sizes, fluct, exponent


def fei(envelope, fs, window_s=5.0, overlap=0.8):
    """Functional E/I of one amplitude envelope (Bruining et al. 2020)."""
    a = np.asarray(envelope, dtype=float)
    profile = np.cumsum(a - a.mean())
    win = int(round(window_s * fs))
    starts = _window_starts(len(a), win, overlap)
    amp = np.lib.stride_tricks.sliding_window_view(a, win)[starts].mean(axis=1)
    segs = np.lib.stride_tricks.sliding_window_view(profile, win)[starts] / amp[:, None]
    nf = _detrended_std(segs)
    return 1 - np.corrcoef(amp, nf)[0, 1]
