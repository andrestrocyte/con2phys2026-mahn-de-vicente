import numpy as np
import pandas as pd
import pytest

from con2phys.population import lz_complexity, max_signed_modularity, participation_ratio, set_partitions
from con2phys.spikes import duplicate_units, window_counts


def test_window_counts():
    st = np.array([0.1, 0.2, 0.25, 1.0])
    # half-open windows [start, stop): 0.2 counts in the second window, 1.0 in neither
    assert window_counts(st, np.array([0.0, 0.2]), np.array([0.21, 1.0])).tolist() == [2, 2]


def test_duplicate_units_keeps_more_active():
    units = pd.DataFrame({"cluster_id": [1, 2, 3], "area": [1, 1, 2]})
    corr = np.array([[1, 0.95, 0.9], [0.95, 1, 0.1], [0.9, 0.1, 1]])
    spikes = {1: np.zeros(10), 2: np.zeros(50), 3: np.zeros(5)}
    assert duplicate_units(corr, units, spikes) == {1}  # 1-3 differ in area -> ignored


def test_participation_ratio_bounds():
    rng = np.random.default_rng(0)
    indep = rng.standard_normal((5000, 10))
    one_factor = rng.standard_normal((5000, 1)) @ np.ones((1, 10)) + 0.05 * rng.standard_normal((5000, 10))
    assert participation_ratio(indep) == pytest.approx(10, rel=0.05)
    assert participation_ratio(one_factor) == pytest.approx(1, abs=0.1)


def test_bell_numbers():
    assert [len(set_partitions(n)) for n in (1, 2, 3, 4, 5, 10)] == [1, 2, 5, 15, 52, 115975]


def test_signed_modularity_finds_two_blocks():
    w = np.full((10, 10), -0.2)
    w[:5, :5] = w[5:, 5:] = 0.5
    q, labels = max_signed_modularity(w)
    assert len(set(labels[:5])) == 1 and len(set(labels[5:])) == 1 and labels[0] != labels[5]
    assert q > 0.5
    rng = np.random.default_rng(1)
    noise = rng.normal(0, 0.05, (10, 10))
    q_noise, _ = max_signed_modularity((noise + noise.T) / 2)
    assert q_noise < q


def test_lz_regular_vs_random():
    rng = np.random.default_rng(2)
    regular = np.tile([[0, 1]], (4, 200))
    random = rng.integers(0, 2, (4, 400))
    assert lz_complexity(regular) < 0.2 * lz_complexity(random)


def test_louvain_matches_exact_on_small_networks():
    from con2phys.population import louvain_signed

    rng = np.random.default_rng(3)
    for k in range(5):
        x = rng.standard_normal((9, 400))
        x[:4] += rng.standard_normal(400)
        x[4:7] += rng.standard_normal(400)
        w = np.corrcoef(x)
        q_exact, _ = max_signed_modularity(w)
        q_l, _ = louvain_signed(w, n_runs=30, seed=k)
        assert abs(q_l - q_exact) < 1e-9


def test_hqs_null_matches_mean_and_variance():
    from con2phys.population import hqs_null

    rng = np.random.default_rng(0)
    x = rng.standard_normal((40, 2000)) + 0.4 * rng.standard_normal(2000)
    x[:20] += 0.6 * rng.standard_normal(2000)
    c = np.corrcoef(x)
    off = ~np.eye(40, dtype=bool)
    nulls = [hqs_null(c, seed=s)[off] for s in range(200)]
    assert abs(np.mean([n.mean() for n in nulls]) - c[off].mean()) < 0.03
    assert 0.5 < np.mean([n.var() for n in nulls]) / c[off].var() < 2
