import numpy as np
import pandas as pd

from con2phys.decoding import MouseData, decode, window_count_tensor


def synthetic(n_mice=3, n_units=20, n_trials=120, n_windows=6, info_window=3, effect=2.0, seed=0):
    rng = np.random.default_rng(seed)
    data, pool = {}, []
    for m in range(n_mice):
        labels = rng.integers(0, 2, n_trials)
        counts = rng.poisson(3, (n_trials, n_units, n_windows)).astype(np.float32)
        counts[:, : n_units // 2, info_window] += effect * labels[:, None]
        data[m] = MouseData(counts, labels)
        pool += [(m, u) for u in range(n_units)]
    return data, pool


def test_window_count_tensor_validity():
    trials = pd.DataFrame({"trial_start": [0.0, 10.0], "stim_start": [0.5, 10.2], "outcome": [1.0, 10.6], "trial_end": [2.0, 11.0]})
    spikes = {7: np.array([0.55, 0.6, 10.25])}
    t = window_count_tensor(spikes, [7], trials, [("stim_start", 0.0, 0.2), ("stim_start", -0.4, 0.0)])
    assert t[0, 0, 0] == 2 and t[1, 0, 0] == 1
    assert t[0, 0, 1] == 0  # [0.1, 0.5) inside trial 0
    assert np.isnan(t[1, 0, 1])  # [9.8, 10.2) starts before trial_start -> invalid


def test_decoder_finds_informative_window_and_is_unbiased_elsewhere():
    data, pool = synthetic()
    rng = np.random.default_rng(1)
    per_window = decode(data, pool, 30, list(range(6)), np.array([0, 1]), rng, select_window=False)
    assert per_window[3] > 0.8
    assert np.all(np.abs(np.delete(per_window, 3) - 0.5) < 0.1)
    acc, chosen = decode(data, pool, 30, list(range(6)), np.array([0, 1]), rng, select_window=True)
    assert acc > 0.8 and chosen.count(3) >= 4


def test_nested_selection_has_no_max_bias_on_null_data():
    data, pool = synthetic(effect=0.0)
    accs = [decode(data, pool, 30, list(range(6)), np.array([0, 1]), np.random.default_rng(s))[0] for s in range(5)]
    assert abs(np.mean(accs) - 0.5) < 0.05
