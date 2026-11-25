import numpy as np
import pandas as pd
import pytest

from con2phys.correlations import binned_counts, pair_table, rate_matched, remove_drift


def test_binned_counts():
    spikes = {1: np.array([0.05, 0.15, 0.16, 0.95]), 2: np.array([])}
    c = binned_counts(spikes, [1, 2], duration=1.0, bin_s=0.1)
    assert c.shape == (2, 10)
    assert c[0].tolist() == [1, 2, 0, 0, 0, 0, 0, 0, 0, 1]
    assert c[1].sum() == 0


def test_drift_removal_kills_shared_slow_trend():
    rng = np.random.default_rng(0)
    n = 20000
    t = np.arange(n) * 0.1
    slow = 5 + 4 * np.sin(2 * np.pi * t / 120) + 2 * np.sin(2 * np.pi * t / 300)  # smooth shared drift
    a = rng.poisson(1 + slow).astype(np.float32)
    b = rng.poisson(1 + slow).astype(np.float32)
    raw = np.corrcoef(a, b)[0, 1]
    det = np.corrcoef(remove_drift(np.vstack([a, b]), 0.1, 10.0))[0, 1]
    assert raw > 0.5
    assert abs(det) < 0.1 * raw


def test_pair_table_and_rate_matching():
    units = pd.DataFrame({"area": [1, 1, 2, 2], "rate_hz": [1.0, 4.0, 1.0, 4.0]})
    corr = np.eye(4)
    corr[0, 1] = corr[1, 0] = 0.2
    pt = pair_table(corr, units, mouse_id=3)
    assert len(pt) == 6
    row = pt[(pt.area_i == 1) & (pt.area_j == 1)].iloc[0]
    assert row.r == pytest.approx(0.2)
    assert row.gm_rate == pytest.approx(2.0)
    rng = np.random.default_rng(1)
    big = pd.DataFrame({"area": np.repeat([1, 2], 500), "gm_rate": np.r_[rng.lognormal(0, 0.5, 500), rng.lognormal(1, 0.5, 500)]})
    m = rate_matched(big)
    assert m.groupby("area").size().nunique() == 1
    med = m.groupby("area").gm_rate.median()
    assert med[1] == pytest.approx(med[2], rel=0.25)
