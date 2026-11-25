import numpy as np

import pandas as pd

from con2phys.quality import (autocorrelogram, crosscorrelogram, duplicate_groups, isi_violations, pair_verdict,
                              presence_ratio, refractory_dip, shared_spike_fraction)


def refractory_train(rate, duration, refractory, rng):
    isi = refractory + rng.exponential(1 / rate, int(rate * duration * 1.2))
    t = np.cumsum(isi)
    return t[t < duration]


def test_clean_unit_has_no_violations_and_a_dip():
    rng = np.random.default_rng(0)
    t = refractory_train(10, 600, 0.002, rng)
    frac, fp = isi_violations(t, 600)
    assert frac == 0 and fp == 0
    lags, c = autocorrelogram(t)
    assert refractory_dip(lags, c) < 0.05


def test_poisson_unit_has_no_dip_and_fp_about_one():
    rng = np.random.default_rng(1)
    t = np.sort(rng.uniform(0, 600, 6000))
    lags, c = autocorrelogram(t)
    assert 0.7 < refractory_dip(lags, c) < 1.3
    _, fp = isi_violations(t, 600)
    assert 0.3 < fp < 0.7  # Hill estimate for pure Poisson is ~0.5 of the rate (fp is rate fraction / 2 at max)


def test_ccg_and_shared_spikes_of_duplicate_train():
    rng = np.random.default_rng(2)
    a = refractory_train(10, 300, 0.002, rng)
    b = np.sort(a + rng.normal(0, 3e-5, a.size))
    assert shared_spike_fraction(a, b)[0] > 0.95
    frac, off = shared_spike_fraction(a, a + 0.0004)  # constant offset of 12 samples
    assert frac > 0.95 and abs(off - 0.0004) < 0.0002
    other = refractory_train(10, 300, 0.002, np.random.default_rng(3))
    assert shared_spike_fraction(a, other)[0] < 0.05
    lags, c = crosscorrelogram(a, b, window_s=0.01, bin_s=0.0005)
    centre = np.abs(lags) < 0.0005  # zero lag sits on a bin edge: two centre bins
    assert c[centre].sum() > 0.9 * a.size


def test_presence_ratio():
    assert presence_ratio(np.array([1.0, 70.0]), 180.0) == 2 / 3


def test_pair_verdict():
    assert pair_verdict(0.6, 0.01, 0.0, 0.0) == "duplicate"
    assert pair_verdict(0.3, 0.01, 0.0, 0.0) == "partial"
    assert pair_verdict(0.01, 0.0005, 0.0004, 0.0003) == "split"
    assert pair_verdict(0.01, 0.05, 0.0004, 0.0003) == "distinct"
    assert pair_verdict(0.01, 0.034, 0.0, 0.034) == "distinct"  # one contaminated unit is not a split


def test_duplicate_groups_keeps_largest_of_each_group():
    pairs = pd.DataFrame({"unit_a": [1, 2, 5, 7], "unit_b": [2, 3, 6, 8],
                          "verdict": ["duplicate", "duplicate", "duplicate", "distinct"]})
    n = {1: 10, 2: 30, 3: 20, 5: 5, 6: 4, 7: 1, 8: 1}
    assert duplicate_groups(pairs, n) == {1, 3, 6}
