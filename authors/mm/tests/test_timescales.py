import numpy as np
import pandas as pd

from con2phys.timescales import iti_starts, post_task_starts, segment_counts


def test_iti_and_post_task_segments():
    trials = pd.DataFrame({"trial_start": [0.0, 3.0, 4.5], "trial_end": [2.0, 4.0, 6.0]})
    assert iti_starts(trials, 1.0).tolist() == [2.0]  # 2->3 is 1.0 s, 4->4.5 is 0.5 s


def test_post_task_count():
    trials = pd.DataFrame({"trial_start": [0.0], "trial_end": [10.0]})
    s = post_task_starts(trials, duration=50.0, length_s=10.0)  # from 15 s: 15, 25, 35 (45+10 > 50)
    assert s.tolist() == [15.0, 25.0, 35.0]


def test_segment_counts():
    spikes = np.array([0.001, 0.004, 0.006, 1.0005])
    c = segment_counts(spikes, [0.0, 1.0], length_s=0.01, bin_s=0.005)
    assert c.tolist() == [[2, 1], [1, 0]]


def test_fit_timescale_abc_runs_and_stays_in_prior():
    from con2phys.timescales import _abctau, fit_timescale_abc, ou_gamma_counts

    _, basic, *_ = _abctau()
    np.random.seed(0)
    counts = ou_gamma_counts(10.0, 0.8, 60, 100, 0.05, 0.06, basic)  # tau = 10 bins = 50 ms, sub-Poisson
    r = fit_timescale_abc(counts, 0.005, 0.2, min_samples=10, steps=3, min_acc_rate=0.0)
    assert 0.01 <= r["tau_s"] <= 1.0 and 0.05 <= r["disp"] and r["final_step"] == 3


def test_ou_gamma_counts_matches_mean_and_variance():
    from con2phys.timescales import _abctau, ou_gamma_counts

    _, basic, *_ = _abctau()
    np.random.seed(1)
    # regime where the OU rate is rarely clipped at 0 (rate SD 0.22 vs mean 0.5)
    c = ou_gamma_counts(20.0, 0.8, 400, 200, 0.5, 0.45, basic)
    assert abs(c.mean() - 0.5) < 0.03 and abs(c.var() - 0.45) < 0.05


def test_fit_timescale_abc_skips_silent_unit():
    from con2phys.timescales import fit_timescale_abc

    assert np.isnan(fit_timescale_abc(np.zeros((60, 100)), 0.005, 0.2, min_samples=5, steps=2)["tau_s"])


def test_q10_jobs_interleave_mice(tmp_path):
    from con2phys.timescales import q10_jobs

    q = pd.DataFrame({"mouse": [1, 1, 1, 2], "cluster_id": [5, 6, 7, 9], "duplicate_drop": [False, True, False, False]})
    q.to_csv(tmp_path / "q.csv", index=False)
    jobs = q10_jobs(tmp_path / "q.csv")
    assert jobs[:3] == [(1, 5, "iti"), (2, 9, "iti"), (1, 7, "iti")] and len(jobs) == 6


def test_mouse_data_from_export(tmp_path):
    from con2phys.timescales import _mouse_data

    np.savez(tmp_path / "mouse_03.npz", unit_ids=np.array([7, 9]), unit_areas=np.array([1, 3]),
             spike_times=np.array([0.1, 0.2, 5.0, 6.0, 7.0]), offsets=np.array([0, 2, 5]),
             trial_start=np.array([0.0, 3.0]), trial_end=np.array([2.0, 4.0]), duration=np.float64(100.0))
    trials, duration, spikes, area = _mouse_data(3, 9, tmp_path)
    assert spikes.tolist() == [5.0, 6.0, 7.0] and area == 3 and duration == 100.0
    assert trials.trial_end.tolist() == [2.0, 4.0]


def test_lag1_ac_test_detects_positive_and_negative_structure():
    from con2phys.timescales import lag1_ac_test

    rng = np.random.default_rng(0)
    slow = np.repeat(rng.poisson(2, (300, 5)), 4, axis=1)  # blocks of 4 equal bins -> positive AC
    alternating = np.tile([3, 0], (300, 10)) + rng.poisson(0.2, (300, 20))  # negative AC
    noise = rng.poisson(1, (300, 20))
    assert lag1_ac_test(slow)[1] > 5
    assert lag1_ac_test(alternating)[1] < -5
    assert abs(lag1_ac_test(noise)[1]) < 3


def test_binned_ou_counts_have_target_mean():
    from con2phys.timescales import _abctau, ou_gamma_counts

    _, basic, *_ = _abctau()
    np.random.seed(2)
    c = ou_gamma_counts(20.0, 0.8, 300, 20, 2.0, 2.5, basic, bin_size=10)  # 20 bins of 10 steps
    assert c.shape == (300, 20) and abs(c.mean() - 2.0) < 0.15


def test_murray_autocorrelation_and_exponential_fit():
    from con2phys.timescales import fit_exp_decay, murray_autocorrelation

    rng = np.random.default_rng(3)
    n, bins, tau_bins = 4000, 20, 3.0
    x = np.zeros((n, bins))
    x[:, 0] = rng.normal(size=n)
    a = np.exp(-1 / tau_bins)
    for k in range(1, bins):
        x[:, k] = a * x[:, k - 1] + np.sqrt(1 - a**2) * rng.normal(size=n)
    lags, ac = murray_autocorrelation(x)
    assert abs(ac[0] - a) < 0.03
    tau = fit_exp_decay(lags * 0.05, ac)
    assert abs(tau - tau_bins * 0.05) < 0.03
