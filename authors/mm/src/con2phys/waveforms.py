"""Waveform features and fast-spiking classification."""

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from sklearn.mixture import GaussianMixture

from con2phys.io import WAVEFORM_FS

FEATURES = ("trough_to_peak_ms", "half_width_ms")


def waveform_features(waveforms, fs=WAVEFORM_FS, upsample=10, n_baseline=10):
    """Trough-to-peak duration, trough half-width and polarity of mean waveforms.

    waveforms: (n_units, n_samples). Each waveform is baseline-corrected (median of
    the first n_baseline samples) and spline-upsampled for sub-sample timing.
    A waveform is 'inverted' if its largest deflection is positive.
    """
    n = waveforms.shape[1]
    t = np.arange(n) / fs * 1e3  # ms
    tf = np.linspace(t[0], t[-1], (n - 1) * upsample + 1)
    rows = []
    for w in np.asarray(waveforms, dtype=float):
        w = w - np.median(w[:n_baseline])
        wf = CubicSpline(t, w)(tf)
        i_tr = int(np.argmin(wf))
        trough = wf[i_tr]
        inverted = wf.max() > -trough
        i_pk = i_tr + int(np.argmax(wf[i_tr:]))
        half = trough / 2
        left = i_tr - np.argmax(wf[i_tr::-1] > half)  # last sample above half before trough
        right = i_tr + np.argmax(wf[i_tr:] > half)
        rows.append(
            {
                "trough_to_peak_ms": tf[i_pk] - tf[i_tr],
                "half_width_ms": tf[right] - tf[left],
                "peak_trough_ratio": wf[i_pk] / -trough if trough < 0 else np.nan,
                "inverted": bool(inverted),
            }
        )
    return pd.DataFrame(rows)


def classify_fast_spiking(features, n_components=range(2, 7), seed=0):
    """Gaussian mixture on standardized waveform features (FEATURES) of non-inverted units.

    n_components: an int, or a range from which the number is chosen by BIC (the pooled
    feature distribution has more than two modes, e.g. one area's units cluster at ~0.5 ms).
    Returns a boolean Series (True = putative fast-spiking: the component with the
    shortest mean trough-to-peak), NaN for inverted units, the fitted model and (mu, sd).
    """
    ok = ~features["inverted"]
    X = features.loc[ok, list(FEATURES)].to_numpy()
    mu, sd = X.mean(axis=0), X.std(axis=0)
    Z = (X - mu) / sd
    ks = [n_components] if isinstance(n_components, int) else list(n_components)
    fits = [GaussianMixture(k, n_init=10, random_state=seed).fit(Z) for k in ks]
    gmm = min(fits, key=lambda g: g.bic(Z))
    labels = gmm.predict(Z)
    narrow = int(np.argmin(gmm.means_[:, 0]))
    out = pd.Series(np.nan, index=features.index, dtype=object)
    out[ok] = labels == narrow
    return out, gmm, (mu, sd)
