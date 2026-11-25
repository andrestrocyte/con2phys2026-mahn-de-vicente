"""Spike–LFP phase locking."""

import numpy as np
from scipy.signal import firwin, filtfilt, hilbert

from con2phys.io import LFP_FS


def band_phase(x, band, fs=LFP_FS, cycles=3):
    """Zero-phase FIR band-pass + Hilbert phase (radians). Filter length = `cycles`
    periods of the lowest frequency."""
    numtaps = int(cycles * fs / band[0]) | 1
    taps = firwin(numtaps, band, pass_zero=False, fs=fs)
    return np.angle(hilbert(filtfilt(taps, 1.0, np.asarray(x, dtype=float))))


def ppc(phases):
    """Pairwise phase consistency (Vinck et al. 2010), unbiased by spike count:
    (|sum e^{i phi}|^2 - N) / (N (N - 1))."""
    n = len(phases)
    if n < 2:
        return np.nan
    s = np.abs(np.exp(1j * np.asarray(phases)).sum()) ** 2
    return (s - n) / (n * (n - 1))


def spike_phases(spike_times, phase, fs=LFP_FS):
    """Phase at each spike (nearest LFP sample); spikes outside the LFP are dropped."""
    idx = np.round(np.asarray(spike_times) * fs).astype(int)
    idx = idx[(idx >= 0) & (idx < len(phase))]
    return phase[idx]
