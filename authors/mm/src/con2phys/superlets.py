"""Superlet transform (Moca et al. 2021, Nat Commun 12:337), own implementation.

A superlet of order o at frequency f is a set of o Morlet wavelets with c1, 2*c1, ..., o*c1
cycles (multiplicative superlet); its response is the geometric mean of the wavelets'
magnitudes. Short wavelets give time precision, long ones frequency precision; the
geometric mean keeps both. Power is returned (magnitude squared).
"""

import numpy as np
from scipy.signal import fftconvolve


def morlet(freq, cycles, fs):
    """Complex Morlet wavelet with `cycles` cycles; Gaussian sd = cycles / (5 f) as in
    Moca et al. Scaled so that a sine of amplitude A gives a response magnitude of ~A."""
    sd = cycles / (5 * freq)
    t = np.arange(-3 * sd, 3 * sd + 1 / fs, 1 / fs)
    w = np.exp(2j * np.pi * freq * t) * np.exp(-(t**2) / (2 * sd**2))
    return w / (np.abs(w).sum() / 2)  # sine of amplitude A -> |response| ~ A


def superlet_power(x, freqs, fs, c1=3, order=5):
    """(len(freqs), len(x)) superlet power of signal x."""
    x = np.asarray(x, dtype=float)
    out = np.empty((len(freqs), len(x)))
    for i, f in enumerate(freqs):
        log_mag = np.zeros(len(x))
        for k in range(1, order + 1):
            r = fftconvolve(x, morlet(f, c1 * k, fs), mode="same")
            log_mag += np.log(np.abs(r) + 1e-30)
        out[i] = np.exp(2 * log_mag / order)
    return out
