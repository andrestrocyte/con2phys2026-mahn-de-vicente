import numpy as np
import pytest

mne_conn = pytest.importorskip("mne_connectivity")

from con2phys.connectivity import trgc_between  # noqa: E402

FS = 500.0


def coupled_areas(n_s=300, seed=0):
    """Area A (3 channels) drives area B (3 channels) with a 10 ms lag; both see a
    shared zero-lag 'reference' signal."""
    rng = np.random.default_rng(seed)
    n = int(n_s * FS)
    src = np.convolve(rng.standard_normal(n), np.ones(5) / 5, mode="same")
    ref = rng.standard_normal(n)
    lag = 5
    a = np.vstack([src + 0.5 * rng.standard_normal(n) + ref for _ in range(3)])
    b = np.vstack([np.roll(src, lag) + 0.5 * rng.standard_normal(n) + ref for _ in range(3)])
    return a, b


def test_trgc_direction():
    a, b = coupled_areas()
    res, gc = trgc_between({1: a, 2: b}, [(1, 2), (2, 1)], rank=3, epoch_s=5.0)
    assert res[(1, 2)] > 0.05
    assert res[(2, 1)] < 0
    assert gc[(1, 2)] > gc[(2, 1)]


def test_trgc_independent_near_zero():
    rng = np.random.default_rng(5)
    x, y = rng.standard_normal((3, 150000)), rng.standard_normal((3, 150000))
    res, _ = trgc_between({1: x, 2: y}, [(1, 2), (2, 1)], rank=3, epoch_s=5.0)
    assert abs(res[(1, 2)]) < 0.01 and abs(res[(2, 1)]) < 0.01
