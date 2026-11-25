"""Clean LFP (decision 2026-11-10, after the LFP screen in notebooks/q00_lfp_quality.py).

- Mouse 2 excluded from all LFP questions (neighbour correlation 0.57-0.77 in every area vs >= 0.93
  in all other mice) and area 1 of mouse 13 (median 0.78, one channel anticorrelated).
- Channels flagged by the screen (results/lfp_channel_qc.csv, column 'bad') removed.
- Mains noise notched per mouse at its own detected peaks only (results/lfp_line_noise.csv;
  50/100 Hz in the European, 60/120 Hz in the US recordings): zero-phase IIR notch, Q = 30.
Written once per mouse to cache/lfp_clean/mouse_XX/ (float32, channels deep -> superficial,
meta.json with the kept original channel indices and notch frequencies).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import filtfilt, iirnotch

from con2phys.io import AREAS, LFP_FS, MICE, load_mouse

CACHE = Path(__file__).resolve().parents[2] / "cache" / "lfp_clean"
RESULTS = Path(__file__).resolve().parents[2] / "results"
EXCLUDE_MICE = {2}
EXCLUDE_AREAS = {(13, 1)}
NOTCH_Q = 30.0
LFP_MICE = tuple(i for i in MICE if i not in EXCLUDE_MICE)
CLEAN_METHOD = (
    "LFP after a quality screen: channels whose spectrum deviates from their probe neighbours or that correlate "
    "poorly with them were removed (robust z beyond 5), mouse 2 (all areas) and area 1 of mouse 13 were excluded "
    "(poor neighbour correlation throughout), and each mouse's own mains peaks (50/100 Hz or 60/120 Hz) were removed "
    "with a zero-phase notch (Q = 30)."
)


def clean_dir(mouse):
    return CACHE / f"mouse_{mouse:02d}"


def notch(x, freqs, fs=LFP_FS, q=NOTCH_Q):
    """Zero-phase IIR notch at each frequency in freqs, along the last axis."""
    y = np.asarray(x, dtype=np.float64)
    for f0 in freqs:
        b, a = iirnotch(f0, q, fs)
        y = filtfilt(b, a, y, axis=-1)
    return y


def plan(mouse, qc_csv=None, peaks_csv=None):
    """Channels kept per area (original indices) and notch frequencies for one mouse."""
    qc = pd.read_csv(qc_csv or RESULTS / "lfp_channel_qc.csv")
    pk = pd.read_csv(peaks_csv or RESULTS / "lfp_line_noise.csv")
    freqs = sorted(float(f) for f in pk.freq_hz[pk.mouse == mouse])
    channels = {}
    if mouse not in EXCLUDE_MICE:
        for a in AREAS:
            if (mouse, a) in EXCLUDE_AREAS:
                continue
            q = qc[(qc.mouse == mouse) & (qc.area == a)]
            channels[a] = q.channel[~q.bad.astype(bool)].astype(int).tolist()
    return channels, freqs


def write_clean(mouse, chunk=8, overwrite=False):
    out = clean_dir(mouse)
    if (out / "meta.json").exists() and not overwrite:
        return out
    out.mkdir(parents=True, exist_ok=True)
    channels, freqs = plan(mouse)
    m = load_mouse(mouse)
    for a, keep in channels.items():
        n = m.lfp[a].shape[1]
        dst = np.lib.format.open_memmap(out / f"lfp_{a}.npy", mode="w+", dtype=np.float32, shape=(len(keep), n))
        for k in range(0, len(keep), chunk):
            idx = keep[k:k + chunk]
            dst[k:k + len(idx)] = notch(m.lfp[a][idx], freqs).astype(np.float32)
        dst.flush()
        del dst
    (out / "meta.json").write_text(json.dumps({"mouse": mouse, "line_freqs": freqs, "notch_q": NOTCH_Q,
                                               "channels": {str(a): c for a, c in channels.items()}}))
    return out


def near_line(freqs, line_freqs, width_hz=2.0):
    """Boolean mask of frequency bins within width_hz of a notched mains peak (to leave them out
    of spectral fits)."""
    freqs = np.asarray(freqs)
    mask = np.zeros(len(freqs), dtype=bool)
    for f0 in line_freqs:
        mask |= np.abs(freqs - f0) <= width_hz
    return mask


if __name__ == "__main__":
    from joblib import Parallel, delayed

    Parallel(n_jobs=6, verbose=5)(delayed(write_clean)(i) for i in MICE)
