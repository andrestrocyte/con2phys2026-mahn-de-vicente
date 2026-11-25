"""LFP quality screen: bad channels, line-noise peaks, artefact epochs.

Everything is compared within a mouse and within an area, so real depth profiles (e.g. the
strong gradient in area 3) are not mistaken for bad channels: a channel is compared with its
neighbours on the probe, not with the area mean.
"""

import numpy as np

from con2phys.io import LFP_FS


def robust_z(v):
    """(v - median) / (1.4826 * MAD); NaN-safe. MAD of 0 gives NaN."""
    v = np.asarray(v, dtype=float)
    med = np.nanmedian(v)
    mad = 1.4826 * np.nanmedian(np.abs(v - med))
    with np.errstate(invalid="ignore", divide="ignore"):
        return (v - med) / mad if mad > 0 else np.full_like(v, np.nan)


def _neighbours(n, c, k, exclude=()):
    """Up to k channels on each side of c, skipping excluded (already flagged) channels."""
    ok = [j for j in range(n) if j != c and j not in set(exclude)]
    below = [j for j in ok if j < c][-k:]
    above = [j for j in ok if j > c][:k]
    return below + above


def neighbour_psd_deviation(log_psd, k=2, exclude=()):
    """For each channel (rows of log10 PSD, channels x freqs, ordered along the probe): median over
    frequencies of |log10 P_c(f) - median of the k neighbours on each side|; at the probe ends,
    where neighbours lie on one side only, their linear depth trend is extrapolated instead. In
    log10 units (0.1 = 1 dB)."""
    log_psd = np.asarray(log_psd, dtype=float)
    n = len(log_psd)
    out = np.full(n, np.nan)
    for c in range(n):
        nb = _neighbours(n, c, k, exclude)
        if len(nb) < 2:
            continue
        if min(nb) < c < max(nb):  # interior: median of the neighbours on both sides
            ref = np.median(log_psd[nb], axis=0)
        else:  # probe edge: neighbours on one side only, extrapolate the linear depth trend of 2k of them
            nb = _neighbours(n, c, 2 * k, exclude)
            slope, icpt = np.polyfit(np.array(nb, dtype=float), log_psd[nb], 1)
            ref = slope * c + icpt
        out[c] = np.median(np.abs(log_psd[c] - ref))
    return out


def neighbour_correlation(x, k=2, exclude=()):
    """Pearson correlation of each channel (rows of x, channels x samples) with the median of
    its k neighbours on each side."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    out = np.full(n, np.nan)
    for c in range(n):
        nb = _neighbours(n, c, k, exclude)
        if nb:
            ref = np.median(x[nb], axis=0)
            if x[c].std() > 0 and ref.std() > 0:
                out[c] = np.corrcoef(x[c], ref)[0, 1]
    return out


def parity_offset(log_psd):
    """Mean log10 power of even minus odd channels after removing the smooth depth profile
    (difference from the mean of the two neighbours); a large value means alternating channels
    differ (striped heatmaps)."""
    p = np.asarray(log_psd, dtype=float).mean(axis=1)
    if len(p) < 4:
        return np.nan
    resid = p[1:-1] - 0.5 * (p[:-2] + p[2:])
    idx = np.arange(1, len(p) - 1)
    return float(resid[idx % 2 == 0].mean() - resid[idx % 2 == 1].mean())


def line_peaks(freqs, psd, f_lo=10.0, f_hi=None, win_hz=5.0, excl_hz=1.0, thresh_db=3.0):
    """Narrow spectral peaks: power at f relative to the median power within +-win_hz (bins within
    +-excl_hz excluded), in dB. Returns a list of (freq, dB) local maxima above thresh_db."""
    freqs, psd = np.asarray(freqs), np.asarray(psd, dtype=float)
    f_hi = f_hi or freqs[-1] - win_hz
    db = np.full(len(freqs), np.nan)
    for i, f in enumerate(freqs):
        if f < f_lo or f > f_hi:
            continue
        sel = (np.abs(freqs - f) <= win_hz) & (np.abs(freqs - f) > excl_hz)
        db[i] = 10 * np.log10(psd[i] / np.median(psd[sel]))
    peaks = []
    for i in range(1, len(freqs) - 1):
        if db[i] > thresh_db and db[i] >= np.nanmax(db[max(0, i - 2):i + 3]):
            peaks.append((float(freqs[i]), float(db[i])))
    return peaks


def epoch_rms(lfp, fs=LFP_FS, epoch_s=1.0, chunk=8):
    """RMS per channel per epoch (channels x epochs), mean removed per epoch; read in channel
    chunks so memory-mapped arrays are never loaded at once."""
    n = int(round(epoch_s * fs))
    n_ep = lfp.shape[1] // n
    out = []
    for c0 in range(0, lfp.shape[0], chunk):
        x = np.asarray(lfp[c0:c0 + chunk, :n_ep * n], dtype=np.float64).reshape(-1, n_ep, n)
        out.append(x.std(axis=2))
    return np.concatenate(out)


def artefact_epochs(rms, z_thresh=6.0):
    """Epochs whose median-over-channels log RMS is a robust outlier (z > z_thresh) across epochs.
    rms: channels x epochs. Returns (boolean mask over epochs, z)."""
    z = robust_z(np.log10(np.median(rms, axis=0)))
    return z > z_thresh, z


def flag_channels(log_psd, z_thresh=5.0, k=2, n_iter=3):
    """Bad channels by neighbour PSD deviation, iterated: channels flagged in one pass are left out
    of the neighbour references in the next, so one bad channel does not make its neighbours look
    bad. Returns (deviation, robust z, boolean flags)."""
    flagged = np.zeros(len(log_psd), dtype=bool)
    for _ in range(n_iter):
        d = neighbour_psd_deviation(log_psd, k, exclude=np.flatnonzero(flagged))
        z = robust_z(d)
        new = z > z_thresh
        if np.array_equal(new, flagged):
            break
        flagged = new
    return d, z, flagged
