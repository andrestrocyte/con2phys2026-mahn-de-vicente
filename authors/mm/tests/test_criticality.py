import numpy as np
import pytest

from con2phys.criticality import amplitude_envelope, dfa, fei

FS = 100.0
WINDOWS = np.logspace(np.log10(1), np.log10(50), 12)


def test_dfa_white_noise_is_half():
    x = np.random.default_rng(0).standard_normal(int(3000 * FS))
    _, _, alpha = dfa(x, FS, WINDOWS)
    assert alpha == pytest.approx(0.5, abs=0.05)


def test_dfa_random_walk_is_one_and_a_half():
    x = np.cumsum(np.random.default_rng(1).standard_normal(int(3000 * FS)))
    _, _, alpha = dfa(x, FS, WINDOWS)
    assert alpha == pytest.approx(1.5, abs=0.1)


def test_dfa_fluctuation_grows_with_window():
    x = np.random.default_rng(2).standard_normal(int(500 * FS))
    sizes, f, _ = dfa(x, FS, WINDOWS)
    assert np.all(np.diff(f) > 0)
    assert np.all(np.diff(sizes) > 0)


def test_envelope_of_sine_is_flat():
    t = np.arange(0, 20, 1 / 500)
    env = amplitude_envelope(3 * np.sin(2 * np.pi * 7 * t), 500, (4, 10))
    assert np.median(env[1000:-1000]) == pytest.approx(3, rel=0.02)


def test_fei_white_noise_envelope_near_one():
    """Without amplitude-fluctuation coupling, corr ~ 0 -> fE/I ~ 1."""
    rng = np.random.default_rng(3)
    env = np.abs(rng.standard_normal(int(2000 * FS))) + 1
    assert fei(env, FS) == pytest.approx(1.0, abs=0.15)


def test_fei_direction():
    """Additive noise: absolute fluctuations are the same in every window, so the
    amplitude-normalized fluctuation falls as 1/amplitude -> corr(amp, nF) < 0 -> fE/I > 1."""
    rng = np.random.default_rng(4)
    n_win, win = 400, int(5 * FS)
    level = np.repeat(rng.uniform(1, 5, n_win), win)
    additive = level + rng.standard_normal(n_win * win)  # fluctuation fixed -> normalized nF ~ 1/amp
    assert fei(additive, FS, overlap=0) > 1.3  # corr(amp, nF) strongly negative
