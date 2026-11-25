"""Between-area LFP connectivity: debiased wPLI (Q5) and time-reversed Granger (Q6)."""

import numpy as np
from scipy.signal.windows import hann

from con2phys.io import LFP_FS


def epoch_starts(n_samples, epoch_len):
    return np.arange(0, n_samples - epoch_len + 1, epoch_len)


class WPLIAccumulator:
    """Debiased squared wPLI (Vinck et al. 2011) between every channel of x and every
    channel of y, accumulated over epochs so long recordings never sit in memory.

    wPLI_deb = (S^2 - sum x^2) / ((sum |x|)^2 - sum x^2), x = Im(cross-spectrum per epoch).
    """

    def __init__(self, n_x, n_y, freqs_mask):
        n_f = int(freqs_mask.sum())
        self.mask = freqs_mask
        self.s = np.zeros((n_x, n_y, n_f))
        self.s_abs = np.zeros_like(self.s)
        self.s_sq = np.zeros_like(self.s)
        self.n = 0

    def add(self, fx, fy):
        """fx: (n_epochs, n_x, n_freqs) complex spectra, fy: (n_epochs, n_y, n_freqs)."""
        im = np.einsum("exf,eyf->exyf", fx[..., self.mask], np.conj(fy[..., self.mask])).imag
        self.s += im.sum(axis=0)
        self.s_abs += np.abs(im).sum(axis=0)
        self.s_sq += (im**2).sum(axis=0)
        self.n += im.shape[0]

    def result(self):
        """(n_x, n_y, n_freqs) debiased wPLI."""
        with np.errstate(invalid="ignore", divide="ignore"):
            return (self.s**2 - self.s_sq) / (self.s_abs**2 - self.s_sq)


def epoch_spectra(data, starts, epoch_len):
    """Hann-windowed FFT of epochs: data (n_ch, n_samples) -> (n_epochs, n_ch, n_freqs)."""
    win = hann(epoch_len, sym=False)
    idx = starts[:, None] + np.arange(epoch_len)[None, :]
    seg = np.asarray(data, dtype=np.float64)[:, idx]  # (n_ch, n_epochs, epoch_len)
    seg = seg - seg.mean(axis=-1, keepdims=True)
    return np.fft.rfft(seg * win, axis=-1).transpose(1, 0, 2)


def pca_project(lfp, n_components, step=200_000):
    """Project (channels, samples) onto the top principal components of the channel
    covariance; returns (min(n_components, channels), samples) float64, mean removed.
    Works in chunks, so a memory-mapped array is never loaded at once."""
    n_ch, n = lfp.shape
    chunks = range(0, n, step)
    mean = sum(np.asarray(lfp[:, s:s + step], dtype=np.float64).sum(axis=1) for s in chunks) / n
    if n_components >= n_ch:
        proj = np.eye(n_ch)
    else:
        cov = np.zeros((n_ch, n_ch))
        for s in chunks:
            seg = np.asarray(lfp[:, s:s + step], dtype=np.float64) - mean[:, None]
            cov += seg @ seg.T
        w, v = np.linalg.eigh(cov)
        proj = v[:, np.argsort(w)[::-1][:n_components]].T
    out = np.empty((proj.shape[0], n))
    for s in chunks:
        out[:, s:s + step] = proj @ (np.asarray(lfp[:, s:s + step], dtype=np.float64) - mean[:, None])
    return out


def trgc_between(lfp_by_area, directions, fs=LFP_FS, epoch_s=5.0, fmin=1.0, fmax=100.0, rank=10, n_lags=40, max_epochs=None, seed=0, bands=None):
    """Time-reversed multivariate spectral Granger causality (Winkler et al. 2016),
    all channels of each area as one multivariate signal reduced to `rank` components.

    mne-connectivity's 'gc_tr' is the GC of the time-reversed data (not the difference),
    so TRGC(src->dst) = gc - gc_tr, averaged over fmin–fmax. Positive = src drives dst
    beyond what zero-lag mixing (shared reference, volume conduction) explains.
    Returns ({direction: TRGC}, {direction: plain GC}); with bands = {name: (lo, hi)} also
    {direction: {name: TRGC averaged over lo-hi Hz}}."""
    from mne_connectivity import spectral_connectivity_epochs

    areas = sorted({a for d in directions for a in d})
    # Reduce each area to its top `rank` principal components (whole-recording covariance)
    # before the spectral estimate; equivalent to rank reduction, but much cheaper.
    comps = [pca_project(lfp_by_area[a], rank) for a in areas]
    data = np.vstack(comps)
    offsets = np.cumsum([0] + [c.shape[0] for c in comps])
    chans = {a: list(range(offsets[k], offsets[k + 1])) for k, a in enumerate(areas)}
    epoch_len = int(epoch_s * fs)
    starts = epoch_starts(data.shape[1], epoch_len)
    if max_epochs is not None and len(starts) > max_epochs:
        starts = np.sort(np.random.default_rng(seed).choice(starts, max_epochs, replace=False))
    epochs = np.stack([data[:, s:s + epoch_len] for s in starts])
    seeds = [chans[s] for s, _ in directions]
    targets = [chans[t] for _, t in directions]
    con = spectral_connectivity_epochs(
        epochs,
        method=["gc", "gc_tr"],
        indices=(seeds, targets),
        sfreq=fs,
        mode="fourier",
        fmin=fmin,
        fmax=fmax,
        gc_n_lags=n_lags,
        verbose=False,
    )
    gc_f, gc_tr_f = (np.asarray(c.get_data()) for c in con)
    gc, gc_tr = gc_f.mean(axis=-1), gc_tr_f.mean(axis=-1)
    trgc = {d: float(g - r) for d, g, r in zip(directions, gc, gc_tr)}
    out = (trgc, {d: float(g) for d, g in zip(directions, gc)})
    if bands is None:
        return out
    freqs = np.asarray(con[0].freqs)
    per_band = {d: {name: float((gc_f[k] - gc_tr_f[k])[(freqs >= lo) & (freqs <= hi)].mean())
                    for name, (lo, hi) in bands.items()} for k, d in enumerate(directions)}
    return (*out, per_band)


def wpli_between(lfp_x, lfp_y, fs=LFP_FS, epoch_s=2.0, fmin=1.0, fmax=100.0, chunk_epochs=200):
    """Debiased wPLI for all channel pairs between two areas, whole recording.
    Returns (freqs, (n_x, n_y, n_freqs))."""
    epoch_len = int(epoch_s * fs)
    freqs = np.fft.rfftfreq(epoch_len, 1 / fs)
    mask = (freqs >= fmin) & (freqs <= fmax)
    starts = epoch_starts(lfp_x.shape[1], epoch_len)
    acc = WPLIAccumulator(lfp_x.shape[0], lfp_y.shape[0], mask)
    for k in range(0, len(starts), chunk_epochs):
        st = starts[k:k + chunk_epochs]
        lo, hi = st[0], st[-1] + epoch_len
        acc.add(epoch_spectra(lfp_x[:, lo:hi], st - lo, epoch_len), epoch_spectra(lfp_y[:, lo:hi], st - lo, epoch_len))
    return freqs[mask], acc.result()
