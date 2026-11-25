"""Data preparation for intrinsic timescales (Q10). abcTau (Zeraati et al. 2022) expects
equal-length segments: a (n_segments, n_bins) spike-count matrix per unit."""

import numpy as np


def iti_starts(trials, length_s):
    """Start times of inter-trial intervals (trial_end -> next trial_start) lasting at
    least length_s; the segment used is the first length_s of each."""
    end = trials.trial_end.to_numpy()[:-1]
    nxt = trials.trial_start.to_numpy()[1:]
    return end[(nxt - end) >= length_s]


def post_task_starts(trials, duration, length_s, margin_s=5.0):
    """Non-overlapping segment starts in the post-task period (from margin_s after the last
    trial end to the end of the recording)."""
    t0 = trials.trial_end.max() + margin_s
    n = int((duration - t0) // length_s)
    return t0 + length_s * np.arange(max(n, 0))


def segment_counts(spike_times, starts, length_s, bin_s):
    """(len(starts), n_bins) spike counts of one unit in [start, start + length_s)."""
    n_bins = int(round(length_s / bin_s))
    edges = np.asarray(starts)[:, None] + bin_s * np.arange(n_bins + 1)[None, :]
    idx = np.searchsorted(np.asarray(spike_times), edges)
    return np.diff(idx, axis=1)


def _abctau():
    """Import abcTau's modules. The package uses bare sibling imports
    (`from basic_functions import *`), so its folder has to be on sys.path."""
    import importlib.util
    import os
    import sys

    spec = importlib.util.find_spec("abcTau")
    if spec is None:
        raise ImportError("abcTau is not installed (pip install git+https://github.com/roxana-zeraati/abcTau.git)")
    folder = os.path.dirname(spec.origin)
    if folder not in sys.path:
        sys.path.insert(0, folder)
    import abcTau_general
    import basic_functions
    import generative_models
    import preprocessing
    import simple_abc_general
    import summary_stats

    return abcTau_general, basic_functions, generative_models, preprocessing, simple_abc_general, summary_stats


def ou_gamma_counts(tau, disp, n_trials, n_bins, data_mean, data_var, basic, bin_size=1):
    """Synthetic spike counts: one-timescale OU rate with gamma-distributed counts of Fano factor
    `disp` (abcTau's 'oneTauOU_gammaSpikes' with the dispersion as a free parameter; abcTau's own
    '..._withDispersion' version references an undefined variable). The rate is generated at the
    fine resolution (time unit = 1 step; tau in steps) and summed into bins of `bin_size` steps, as
    in abcTau's models; data_mean / data_var are those of the binned counts and set the OU mean and
    variance by the law of total variance, var(rate) = var(counts) - disp * mean(counts)."""
    rate_var = data_var - disp * data_mean
    if not rate_var > 0:
        return np.zeros((n_trials, n_bins))
    ou = basic.OU_gen(tau, 1.0 / tau, 1, n_bins * bin_size, n_trials)
    if not np.all(np.isfinite(ou)):
        return np.zeros((n_trials, n_bins))
    rate = (np.sqrt(rate_var) * ou + data_mean) / bin_size
    rate[rate < 0] = 0
    rate_sum = rate.reshape(n_trials, n_bins, bin_size).sum(axis=2)
    with np.errstate(divide="ignore", invalid="ignore"):
        return basic.gamma_sp(rate_sum, disp)


def lag1_ac_test(binned, n_shuffles=200, seed=0):
    """Lag-1 autocorrelation of binned counts (n_segments, n_bins), each segment mean-removed,
    normalized by the lag-0 value, and its z-score against the same statistic after shuffling
    bins within each segment (removes all temporal structure, keeps the segment-mean bias)."""

    def ac1(c):
        x = c - c.mean(axis=1, keepdims=True)
        v = (x * x).mean()
        return float((x[:, :-1] * x[:, 1:]).mean() / v) if v > 0 else np.nan

    c = np.asarray(binned, dtype=float)
    obs = ac1(c)
    rng = np.random.default_rng(seed)
    null = np.array([ac1(rng.permuted(c, axis=1)) for _ in range(n_shuffles)])
    sd = null.std()
    return obs, float((obs - null.mean()) / sd) if sd > 0 else np.nan


def fit_timescale_abc(counts, step_s, max_lag_s, bin_s=None, tau_range_s=(0.01, 1.0), disp_range=(0.05, None),
                      min_samples=100, steps=40, min_acc_rate=0.01, epsilon_0=1.0, seed=0, work_dir=None):
    """Intrinsic timescale of one unit with adaptive ABC (Zeraati et al. 2022, abcTau).

    counts: (n_segments, n_steps) spike counts at resolution step_s; the autocorrelation is computed
    on bins of bin_s (default = step_s), the OU rate is generated at step_s. Generative model:
    one-timescale OU rate with gamma-distributed counts whose dispersion (Fano factor) is fitted
    jointly with tau. Summary statistic: normalized autocorrelation of the binned counts up to
    max_lag_s ('comp_ac_fft'), linear distance; population Monte Carlo ABC (abcTau's pmc_abc).
    Time is in units of one step (deltaT = 1, binSize = bin_s / step_s). Priors: tau uniform in
    tau_range_s; dispersion uniform from disp_range[0] to var/mean of the binned counts. Returns
    tau_s (MAP of the 2-D posterior), its 2.5-97.5% posterior percentiles, the MAP dispersion and
    the number of ABC steps."""
    import contextlib
    import io
    import os
    import tempfile

    from scipy import stats

    _, basic, _, prep, simple_abc, summ = _abctau()
    np.random.seed(seed)  # abcTau draws from the global numpy RNG
    data = np.asarray(counts, dtype=float)
    deltaT = 1
    bin_size = int(round((bin_s or step_s) / step_s))
    max_lag = int(round(max_lag_s / step_s))
    sum_stat, data_mean, data_var, T, n_trials = prep.extract_stats(data, deltaT, bin_size, "comp_ac_fft", True, max_lag)
    n_bins = int(round(T / bin_size))
    out = {"tau_s": np.nan, "ci_low_s": np.nan, "ci_high_s": np.nan, "disp": np.nan, "final_step": 0,
           "n_trials": int(n_trials), "mean_count": float(data_mean), "var_count": float(data_var)}
    d_hi = disp_range[1] if disp_range[1] is not None else data_var / data_mean
    if not (data_mean > 0 and d_hi > disp_range[0]):
        return out
    lo, hi = (t / step_s for t in tau_range_s)
    prior = [stats.uniform(loc=lo, scale=hi - lo), stats.uniform(loc=disp_range[0], scale=d_hi - disp_range[0])]

    class UnitModel(simple_abc.Model):
        def __init__(self):
            pass

        def draw_theta(self):
            return [p.rvs() for p in self.prior]

        def generate_data(self, theta):
            tau, disp = float(theta[0]), float(theta[1])
            if not (lo <= tau <= hi and disp_range[0] <= disp <= d_hi):
                return np.zeros((n_trials, n_bins))  # outside the prior -> rejected
            return ou_gamma_counts(tau, disp, n_trials, n_bins, data_mean, data_var, basic, bin_size)

        def summary_stats(self, d):
            d = np.asarray(d)
            if d.ndim == 1:  # already the autocorrelation of the real data
                return d
            return summ.comp_sumStat(d, "comp_ac_fft", True, deltaT, bin_size, T, n_bins, max_lag)

        def distance_function(self, data_ss, synth_ss):
            if not np.all(np.isfinite(synth_ss)) or not np.nansum(np.abs(synth_ss)) > 0:
                return 1e4
            return float(np.nanmean((data_ss - synth_ss) ** 2))

    model = UnitModel()
    model.set_prior(prior)
    model.set_data(sum_stat)
    # abcTau saves every step to disk; keep that in a temporary folder that is removed afterwards
    with tempfile.TemporaryDirectory(prefix="abctau_", dir=work_dir) as tmp:
        with contextlib.redirect_stdout(io.StringIO()), np.errstate(all="ignore"):
            rec = simple_abc.pmc_abc(model, sum_stat, tmp + os.sep, f"unit_{seed}", epsilon_0=epsilon_0,
                                     min_samples=min_samples, steps=steps, minAccRate=min_acc_rate)
    final = next((k for k in range(len(rec)) if rec[k][-1] is None), len(rec))
    theta = np.asarray(rec[final - 1]["theta accepted"], dtype=float)
    tau_map, disp_map = basic.find_MAP(theta, 10_000)
    out.update(tau_s=float(tau_map * step_s), ci_low_s=float(np.percentile(theta[0], 2.5) * step_s),
               ci_high_s=float(np.percentile(theta[0], 97.5) * step_s), disp=float(disp_map), final_step=int(final))
    return out


def murray_autocorrelation(binned):
    """Murray et al. (2014): Pearson correlation across segments between the counts in bin i and
    bin j, averaged over all pairs with the same lag |i - j|. binned: (n_segments, n_bins).
    Returns (lags in bins 1..n_bins-1, mean correlation per lag); NaN where undefined."""
    c = np.asarray(binned, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.corrcoef(c.T)
    n = c.shape[1]
    lags = np.arange(1, n)
    return lags, np.array([np.nanmean(np.diagonal(r, offset=k)) for k in lags])


def fit_exp_decay(lag_s, ac):
    """Fit A * (exp(-lag / tau) + B) from the first lag at which the autocorrelation starts to
    decrease (Murray et al. 2014). Returns tau in s (NaN if the fit fails)."""
    from scipy.optimize import curve_fit

    ok = np.isfinite(ac)
    lag_s, ac = np.asarray(lag_s)[ok], np.asarray(ac)[ok]
    if len(ac) < 4:
        return np.nan
    k0 = int(np.argmax(ac[: max(len(ac) // 2, 1)]))
    x, y = lag_s[k0:], ac[k0:]
    try:
        (a, tau, b), _ = curve_fit(lambda t, a, tau, b: a * (np.exp(-t / tau) + b), x, y,
                                   p0=(max(y[0], 1e-3), 0.2, 0.0), bounds=([0, 0.005, -1], [10, 10, 1]), maxfev=20_000)
    except (RuntimeError, ValueError):
        return np.nan
    return float(tau)


# ---------------------------------------------------------------------------
# Q10 job runner: one ABC fit per (mouse, unit, condition), cached as JSON so runs can be
# stopped, resumed, or split across machines (e.g. HPC array jobs: scripts/q10_fit.py).

PROFILES = {
    # local: lighter stopping rule (fit stops when < 3% of proposals are accepted)
    "local": {"min_samples": 50, "min_acc_rate": 0.03, "steps": 30},
    # full: settings of the abcTau examples (Zeraati et al. 2022)
    "full": {"min_samples": 100, "min_acc_rate": 0.01, "steps": 60},
}
SEGMENT_S, STEP_S, BIN_S, MAX_LAG_S, MIN_RATE_HZ, MAX_SEGMENTS, AC_Z_MIN = 1.0, 0.005, 0.05, 0.5, 1.0, 500, 1.96


def q10_jobs(quality_csv):
    """Deterministic job list [(mouse, cluster_id, condition)] for the analysis units (good,
    duplicates removed), interleaved across mice so partial runs cover every mouse."""
    import pandas as pd

    q = pd.read_csv(quality_csv)
    keep = q.duplicate_drop.astype(bool) == False  # noqa: E712
    if "good" in q:
        keep &= q.good.astype(bool)
    q = q[keep].sort_values(["mouse", "cluster_id"])
    by_mouse = [list(g.cluster_id) for _, g in q.groupby("mouse")]
    mice = sorted(q.mouse.unique())
    jobs = []
    for cond in ("iti", "post"):
        k = 0
        while any(k < len(u) for u in by_mouse):
            jobs += [(int(m), int(u[k]), cond) for m, u in zip(mice, by_mouse) if k < len(u)]
            k += 1
    return jobs


def _mouse_data(mouse, unit, export_dir=None):
    """(trials with trial_start / trial_end, duration in s, spike times of `unit`, area of `unit`),
    from the raw data or from an export written by export_q10 (used on the HPC)."""
    import pandas as pd

    if export_dir is None:
        from con2phys.io import load_mouse

        m = load_mouse(mouse)
        area = int(m.units.area[m.units.cluster_id == unit].iloc[0])
        return m.valid_trials, m.duration, m.spikes_by_unit()[unit], area
    from pathlib import Path

    with np.load(Path(export_dir) / f"mouse_{mouse:02d}.npz", allow_pickle=False) as f:
        k = int(np.flatnonzero(f["unit_ids"] == unit)[0])
        spikes = f["spike_times"][f["offsets"][k]:f["offsets"][k + 1]].copy()
        trials = pd.DataFrame({"trial_start": f["trial_start"], "trial_end": f["trial_end"]})
        return trials, float(f["duration"]), spikes, int(f["unit_areas"][k])


def export_q10(out_dir, quality_csv=None):
    """Write what the Q10 fits need (no LFP): per mouse an .npz with the analysis units' spike
    times, their areas, valid trial start/end times and the recording duration, plus jobs.csv.
    ~300 MB instead of the 29 GB raw data; loaded without pickle."""
    from pathlib import Path

    import pandas as pd

    from con2phys.io import MICE, load_mouse
    from con2phys.quality import analysis_units
    from con2phys.report import RESULTS_DIR

    quality_csv = quality_csv or RESULTS_DIR / "unit_quality.csv"
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    units = analysis_units(quality_csv)
    for i in MICE:
        m = load_mouse(i)
        t = m.valid_trials
        sp = m.spikes_by_unit()
        u = units[units.mouse == i]
        trains = [np.asarray(sp[int(c)], dtype=np.float64) for c in u.cluster_id]
        np.savez(out / f"mouse_{i:02d}.npz", unit_ids=u.cluster_id.to_numpy(np.int64), unit_areas=u.area.to_numpy(np.int64),
                 spike_times=np.concatenate(trains), offsets=np.cumsum([0] + [len(x) for x in trains]).astype(np.int64),
                 trial_start=t.trial_start.to_numpy(np.float64), trial_end=t.trial_end.to_numpy(np.float64),
                 duration=np.float64(m.duration))
    jobs = pd.DataFrame(q10_jobs(quality_csv), columns=["mouse", "cluster_id", "condition"])
    jobs.to_csv(out / "jobs.csv", index=False)
    return len(jobs)


def run_q10_job(job, profile="local", cache_dir="cache/q10", export_dir=None):
    """Fit one unit in one condition ('iti': first 1 s of every ITI >= 1 s; 'post': consecutive
    1 s segments of the post-task period, from 5 s after the last trial). At most 500 segments
    (random subset). Autocorrelation on 50 ms bins (OU rate generated at 5 ms). Units below 1 Hz,
    or without a significantly positive lag-1 autocorrelation (z <= 1.96 vs within-segment
    shuffles; a one-timescale OU process cannot produce zero or negative autocorrelation), are
    not fitted. Result cached as JSON."""
    import json
    from pathlib import Path

    mouse, unit, cond = (int(job[0]), int(job[1]), str(job[2]))
    out_path = Path(cache_dir) / profile / f"m{mouse:02d}_u{unit}_{cond}.json"
    if out_path.exists():
        return json.loads(out_path.read_text())
    t, duration, spikes, area = _mouse_data(mouse, unit, export_dir)
    starts = iti_starts(t, SEGMENT_S) if cond == "iti" else post_task_starts(t, duration, SEGMENT_S)
    rec = {"mouse": mouse, "cluster_id": unit, "condition": cond, "profile": profile,
           "area": area, "n_segments_available": int(len(starts))}
    rng = np.random.default_rng(mouse * 100_000 + unit)
    if len(starts) > MAX_SEGMENTS:
        starts = np.sort(rng.choice(starts, MAX_SEGMENTS, replace=False))
    if len(starts) < 50:
        rec.update(status="too_few_segments")
    else:
        counts = segment_counts(spikes, starts, SEGMENT_S, STEP_S)
        rate = counts.sum() / (len(starts) * SEGMENT_S)
        rec["rate_hz"] = float(rate)
        binned = counts.reshape(len(starts), -1, int(round(BIN_S / STEP_S))).sum(axis=2)
        ac1, z = lag1_ac_test(binned, seed=mouse * 100_000 + unit)
        rec.update(ac1=ac1, ac1_z=z)
        if rate < MIN_RATE_HZ:
            rec.update(status="low_rate")
        elif not z > AC_Z_MIN:
            rec.update(status="no_positive_ac")
        else:
            fit = fit_timescale_abc(counts, STEP_S, MAX_LAG_S, bin_s=BIN_S, seed=int(rng.integers(2**31)), **PROFILES[profile])
            rec.update(fit, status="ok" if np.isfinite(fit["tau_s"]) else "no_fit")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rec))
    return rec
