import numpy as np
import pytest

from con2phys.connectivity import wpli_between

FS = 500.0


def make_pair(n_s=400, lag_s=0.01, seed=0):
    """x drives y with a lag (non-zero phase) at 10 Hz; plus independent noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(n_s * FS)) / FS
    phase_noise = np.cumsum(rng.standard_normal(len(t))) * 0.02
    s = np.sin(2 * np.pi * 10 * t + phase_noise)
    s_lag = np.sin(2 * np.pi * 10 * (t - lag_s) + phase_noise)
    x = np.vstack([s + rng.standard_normal(len(t)), rng.standard_normal(len(t))])
    y = np.vstack([s_lag + rng.standard_normal(len(t))])
    return x, y


def test_wpli_detects_lagged_coupling_only_where_present():
    x, y = make_pair()
    f, w = wpli_between(x, y)
    i10 = np.argmin(np.abs(f - 10))
    assert w[0, 0, i10] > 0.5  # coupled pair
    assert abs(w[1, 0, i10]) < 0.05  # independent channel
    assert np.nanmean(np.abs(w[0, 0, (f > 30)])) < 0.05


def test_wpli_ignores_zero_lag_mixing():
    """A shared zero-lag source (common reference / volume conduction) gives wPLI ~ 0."""
    rng = np.random.default_rng(1)
    n = int(400 * FS)
    common = rng.standard_normal(n)
    x = (common + 0.5 * rng.standard_normal(n))[None]
    y = (common + 0.5 * rng.standard_normal(n))[None]
    _, w = wpli_between(x, y)
    assert np.nanmean(np.abs(w)) < 0.02


def test_matches_mne_connectivity():
    mne_conn = pytest.importorskip("mne_connectivity")
    x, y = make_pair(n_s=200, seed=2)
    f, w = wpli_between(x[:1], y)
    epochs = np.stack([np.vstack([x[0, s:s + 1000], y[0, s:s + 1000]]) for s in range(0, x.shape[1] - 999, 1000)])
    con = mne_conn.spectral_connectivity_epochs(
        epochs, method="wpli2_debiased", mode="fourier", sfreq=FS, fmin=1, fmax=100, indices=([0], [1]), verbose=False
    )
    ref = np.asarray(con.get_data())[0]
    fr = np.asarray(con.freqs)
    common = np.isin(np.round(f, 3), np.round(fr, 3))
    i10 = np.argmin(np.abs(f[common] - 10))
    assert w[0, 0, common][i10] == pytest.approx(ref[np.argmin(np.abs(fr - 10))], abs=0.05)
