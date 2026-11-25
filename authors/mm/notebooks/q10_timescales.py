# %% [markdown]
# # Q10 — Which brain area has the shortest intrinsic timescale at baseline?
# Decisions: abcTau (Zeraati et al. 2022) per unit on spike counts in the inter-trial intervals
# (first 1 s of every ITI >= 1 s); check with the post-task period (12 mice); report both.
# 2026-11-10 (user, after the 5 ms pilot was uninformative): autocorrelation on 50 ms bins
# (OU rate generated at 5 ms); fit only units whose lag-1 autocorrelation is significantly positive
# against within-segment shuffles (z > 1.96), and report the fraction excluded per area; check:
# area-level autocorrelation fit of Murray et al. (2014), computed locally below.
# Other settings: one-timescale OU rate + gamma counts (dispersion fitted), normalized
# autocorrelation up to 0.5 s, prior tau uniform 10 ms - 1 s, MAP estimate; analysis units only;
# <= 500 segments per unit. abcTau fits run on the FMI HPC (scripts/q10_fit.py, hpc/); copy the
# JSONs into cache/q10/<profile>/.

# %%
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from con2phys.io import AREAS, MICE, load_mouse
from con2phys.quality import keep_ids
from con2phys.report import save_figure, save_result
from con2phys.stats import compare_groups, decide, summarize
from con2phys.timescales import (AC_Z_MIN, BIN_S, MAX_LAG_S, MIN_RATE_HZ, PROFILES, SEGMENT_S, fit_exp_decay,
                                 iti_starts, murray_autocorrelation, post_task_starts, q10_jobs, segment_counts)

PROFILE = os.environ.get("Q10_PROFILE", "full")


def to_ms(summary):
    """Summaries are computed on log10(tau in ms); report geometric means in ms."""
    out = summary.copy()
    for c in ("mean", "ci_low", "ci_high"):
        out[c] = 10 ** out[c]
    return out


# %% abcTau fits (cached JSONs)
jobs = q10_jobs("results/unit_quality.csv")
recs = [json.loads(p.read_text()) for p in Path(f"cache/q10/{PROFILE}").glob("*.json")]
res = pd.DataFrame(recs)
print(f"{len(res)} of {len(jobs)} fits done")
print(res.groupby(["condition", "area", "status"]).size().unstack(fill_value=0))
res.to_csv("results/q10_units.csv", index=False)
tested = res[res.status.isin(["ok", "no_positive_ac", "no_fit"])]
excluded = (tested.status != "ok").groupby([tested.condition, tested.area]).mean().unstack().round(3)
print("fraction of tested units without a positive autocorrelation (not fitted):\n", excluded)
ok = res[res.status == "ok"].copy()
ok["log10_tau_ms"] = np.log10(1000 * ok.tau_s)

# %% Main: ITI baseline
iti = ok[ok.condition == "iti"]
summary_log, boots = summarize(iti, value="log10_tau_ms")
decision = decide(summary_log, boots, highest=False)
summary = to_ms(summary_log)
print(summary.round(1))
print(compare_groups(boots).round(3))
print(decision)

# %% Check 1: post-task period (abcTau)
post = ok[ok.condition == "post"]
s_post, b_post = summarize(post, value="log10_tau_ms")
d_post = decide(s_post, b_post, highest=False)
print("post-task:\n", to_ms(s_post).round(1), d_post["answer"])

# %% Check 2: Murray et al. (2014) area-level autocorrelation, per mouse and area
n_per = int(round(SEGMENT_S / BIN_S))
murray_rows, murray_curves = [], {}
for i in MICE:
    m = load_mouse(i)
    t = m.valid_trials
    spikes = m.spikes_by_unit()
    keep = keep_ids(i)
    for cond, starts in (("iti", iti_starts(t, SEGMENT_S)), ("post", post_task_starts(t, m.duration, SEGMENT_S))):
        if len(starts) < 50:
            continue
        for a in AREAS:
            acs = []
            for u in m.units.cluster_id[m.units.area == a]:
                if u not in keep:
                    continue
                c = segment_counts(spikes[u], starts, SEGMENT_S, BIN_S)
                if c.sum() / (len(starts) * SEGMENT_S) >= MIN_RATE_HZ:
                    acs.append(murray_autocorrelation(c)[1])
            if len(acs) < 3:
                continue
            mean_ac = np.nanmean(acs, axis=0)
            lags = np.arange(1, n_per) * BIN_S
            murray_curves[(cond, i, a)] = mean_ac
            murray_rows.append({"mouse": i, "area": a, "condition": cond, "n_units": len(acs),
                                "tau_s": fit_exp_decay(lags, mean_ac)})
    print("mouse", i, flush=True)
murray = pd.DataFrame(murray_rows)
murray.to_csv("results/q10_murray_per_mouse.csv", index=False)
mur_ok = murray[np.isfinite(murray.tau_s)].assign(log10_tau_ms=lambda d: np.log10(1000 * d.tau_s))
s_mur, b_mur = summarize(mur_ok[mur_ok.condition == "iti"], value="log10_tau_ms")
d_mur = decide(s_mur, b_mur, highest=False)
print("Murray ITI:\n", to_ms(s_mur).round(1), d_mur["answer"])
s_mur_p, b_mur_p = summarize(mur_ok[mur_ok.condition == "post"], value="log10_tau_ms")
d_mur_p = decide(s_mur_p, b_mur_p, highest=False)
print("Murray post-task:\n", to_ms(s_mur_p).round(1), d_mur_p["answer"])

# %%
fig, axes = plt.subplots(1, 3, figsize=(14, 3.6))
for a in AREAS:
    axes[0].hist(iti[iti.area == a].log10_tau_ms, bins=np.linspace(1, 3, 31), histtype="step", density=True, label=f"Area {a}")
    curves = [v for (c, _, aa), v in murray_curves.items() if c == "iti" and aa == a]
    if curves:
        axes[1].plot(np.arange(1, n_per) * BIN_S * 1000, np.nanmean(curves, axis=0), "o-", ms=3, label=f"Area {a}")
for ax in axes[:2]:
    ax.legend(frameon=False, fontsize=8)
axes[0].set(xlabel="log10 tau (ms), abcTau, ITI", ylabel="density", title="unit timescales (fitted units)")
axes[1].set(xlabel="lag (ms)", ylabel="across-trial correlation", title="Murray autocorrelation, ITI (mean over mice)")
frac = excluded.loc["iti"] if "iti" in excluded.index else pd.Series(dtype=float)
axes[2].bar([f"Area {a}" for a in frac.index], 100 * frac.values, color="0.6")
axes[2].set(ylabel="% of tested units", title="not fitted: no positive lag-1 AC (ITI)")
fig.tight_layout()
save_figure(fig, "q10_timescales")

# %%
p = PROFILES[PROFILE]
method = (
    "Intrinsic timescale per single unit with adaptive approximate Bayesian computation (abcTau, Zeraati et al. "
    f"2022), which corrects the bias of autocorrelation fits on short segments. Baseline = first {SEGMENT_S:g} s of "
    f"every inter-trial interval >= {SEGMENT_S:g} s (<= 500 per unit). Spike counts in {1000 * BIN_S:g} ms bins; "
    "generative model: one-timescale Ornstein-Uhlenbeck rate (5 ms resolution) with gamma-distributed counts "
    f"(dispersion fitted); summary statistic: normalized autocorrelation up to {1000 * MAX_LAG_S:g} ms; prior tau "
    f"uniform 10-1000 ms; population Monte Carlo ABC ({p['min_samples']} accepted samples per step, stopped below "
    f"{100 * p['min_acc_rate']:g}% acceptance); MAP estimate. Well-isolated units (>= {MIN_RATE_HZ:g} Hz) whose lag-1 "
    f"autocorrelation is significantly positive (z > {AC_Z_MIN} vs within-segment shuffles; an OU process cannot "
    "produce zero or negative autocorrelation) were fitted; "
    + ", ".join(f"area {a}: {100 * v:.0f}%" for a, v in frac.items())
    + " of tested units were excluded. Mean of mouse means of log10 tau (geometric mean in ms), bootstrap 95% CI over "
    "mice and units. Checks: the same on 1 s post-task segments (12 mice); area-level autocorrelation (across-trial "
    "correlation of 50 ms counts, averaged over units per mouse and area) fitted with an exponential from the first "
    "decaying lag (Murray et al. 2014)."
)
save_result(
    10,
    summary,
    decision,
    units="ms (geometric mean of unit timescales)",
    method=method,
    checks={
        "profile": PROFILE,
        "abc_settings": p,
        "n_fits_ok": {f"{c}/{a}": int(n) for (c, a), n in ok.groupby(["condition", "area"]).size().items()},
        "fraction_not_fitted_no_positive_ac": {f"{c}/{a}": float(v) for (c, a), v in excluded.stack().items()},
        "post_task_answer": d_post["answer"],
        "post_task_ms": dict(zip(s_post.area.astype(int), (10 ** s_post["mean"]).round(1))),
        "murray_iti_answer": d_mur["answer"],
        "murray_iti_ms": dict(zip(s_mur.area.astype(int), (10 ** s_mur["mean"]).round(1))),
        "murray_post_answer": d_mur_p["answer"],
        "murray_post_ms": dict(zip(s_mur_p.area.astype(int), (10 ** s_mur_p["mean"]).round(1))),
        "pairwise_log10": compare_groups(boots).round(4).to_dict("records"),
    },
)
