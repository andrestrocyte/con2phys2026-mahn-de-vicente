"""LFP spectra. Raw LFP is in volts; powers are returned in µV² (PSD in µV²/Hz)."""

from pathlib import Path

import numpy as np
from scipy.signal import welch

from con2phys.io import AREAS, LFP_FS

V2_TO_UV2 = 1e12
CACHE_DIR = Path(__file__).resolve().parents[2] / "cache"


def welch_psd(lfp, fs=LFP_FS, win_s=2.0, average="median", chunk=8):
    """Welch PSD per channel of a (channels, samples) array, read in channel chunks
    so memory-mapped data never has to be loaded at once. Returns (freqs, psd µV²/Hz)."""
    nperseg = int(win_s * fs)
    out = []
    for c0 in range(0, lfp.shape[0], chunk):
        x = np.asarray(lfp[c0:c0 + chunk], dtype=np.float64)
        freqs, p = welch(x, fs=fs, nperseg=nperseg, average=average, axis=-1)
        out.append(p)
    return freqs, np.concatenate(out) * V2_TO_UV2


def bipolar_psd(lfp, fs=LFP_FS, win_s=2.0, average="median", chunk=8):
    """Welch PSD of differences between neighbouring channels (local signal)."""
    nperseg = int(win_s * fs)
    out = []
    for c0 in range(0, lfp.shape[0] - 1, chunk):
        x = np.diff(np.asarray(lfp[c0:c0 + chunk + 1], dtype=np.float64), axis=0)
        freqs, p = welch(x, fs=fs, nperseg=nperseg, average=average, axis=-1)
        out.append(p)
    return freqs, np.concatenate(out) * V2_TO_UV2


def band_power(freqs, psd, lo, hi):
    """Integrate a PSD (…, freqs) between lo and hi Hz (inclusive), trapezoid rule."""
    sel = (freqs >= lo) & (freqs <= hi)
    return np.trapezoid(psd[..., sel], freqs[sel], axis=-1)


def mouse_psds(mouse, cache_dir=CACHE_DIR, refresh=False):
    """Whole-recording Welch PSDs (2 s windows, median) for every channel of every area,
    unipolar and bipolar. Cached to cache/psd/mouse_XX.npz because it takes a while."""
    kind = getattr(mouse, "lfp_kind", "raw")
    path = Path(cache_dir) / ("psd" if kind == "raw" else f"psd_{kind}") / f"mouse_{mouse.id:02d}.npz"
    if path.exists() and not refresh:
        with np.load(path, allow_pickle=False) as f:
            return {k: f[k] for k in f.files}
    res = {}
    freqs = None
    for a in AREAS:
        if a not in mouse.lfp:
            continue
        freqs, p = welch_psd(mouse.lfp[a])
        _, pb = bipolar_psd(mouse.lfp[a])
        res[f"psd_{a}"], res[f"bipolar_{a}"] = p, pb
    res["freqs"] = freqs if freqs is not None else np.fft.rfftfreq(int(2.0 * LFP_FS), 1 / LFP_FS)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **res)
    return res
