import numpy as np
import pytest

from con2phys.superlets import superlet_power

FS = 500.0


def test_sine_power_matches_amplitude():
    t = np.arange(0, 4, 1 / FS)
    x = 2.0 * np.sin(2 * np.pi * 175 * t)
    p = superlet_power(x, [175.0], FS)[0]
    assert np.median(p[500:-500]) == pytest.approx(4.0, rel=0.1)


def test_burst_is_localized_in_time_and_frequency():
    t = np.arange(0, 2, 1 / FS)
    burst = (np.abs(t - 1.0) < 0.03) * np.sin(2 * np.pi * 170 * t)  # 60 ms ripple-like burst
    x = burst + 0.05 * np.random.default_rng(0).standard_normal(len(t))
    freqs = np.arange(100, 241, 10.0)
    p = superlet_power(x, freqs, FS)
    f_peak, t_peak = np.unravel_index(np.argmax(p), p.shape)
    assert abs(freqs[f_peak] - 170) <= 10
    assert abs(t[t_peak] - 1.0) < 0.03
    # power falls off quickly outside the burst
    assert p[f_peak, int(1.15 * FS)] < 0.1 * p[f_peak, t_peak]
