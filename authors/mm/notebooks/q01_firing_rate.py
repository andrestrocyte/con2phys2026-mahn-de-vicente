# %% [markdown]
# # Q1 — Which brain area has the lowest firing rate over the entire recording?
# Decisions (DECISIONS.md): analysis units (see below); rate = spikes / full recording duration;
# mean of per-mouse means in Hz with hierarchical bootstrap CI; log10-rate check.
# Run as a script or cell by cell in VS Code (con2phys kernel).

# Units (decisions 2026-11-10): Hill contamination <= 0.1, duplicates removed (cross-correlogram
# test), but NO presence criterion for Q1: it removes units that are silent for parts of the
# recording, i.e. low-rate units, which biases a firing-rate comparison upward. Check: the
# 'good' units used in every other spike question (with the presence criterion).
# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from con2phys.io import MICE, load_mouse
from con2phys.quality import analysis_units
from con2phys.report import save_figure, save_result
from con2phys.spikes import firing_rates
from con2phys.stats import compare_groups, decide, summarize

# %%
all_rates = pd.concat([firing_rates(load_mouse(i)).assign(mouse=i) for i in MICE], ignore_index=True)
all_rates["log10_rate"] = np.log10(all_rates.rate_hz.clip(lower=1e-3))
rates = all_rates.merge(analysis_units(presence=False)[["mouse", "cluster_id"]], on=["mouse", "cluster_id"])
good = all_rates.merge(analysis_units()[["mouse", "cluster_id"]], on=["mouse", "cluster_id"])
print(len(rates), "units (contamination + duplicates);", len(good), "good units")
print(rates.groupby("area").rate_hz.describe().round(2))

# %%
summary, boots = summarize(rates, value="rate_hz")
decision = decide(summary, boots, highest=False)
print(summary.round(3))
print(compare_groups(boots).round(3))
print(decision)

# %% Check: log10 rates (geometric mean) give the same ranking?
summary_log, boots_log = summarize(rates, value="log10_rate")
decision_log = decide(summary_log, boots_log, highest=False)
summary_log["geo_mean_hz"] = 10 ** summary_log["mean"]
print(summary_log.round(3))
print(decision_log)

# %% Check: good units only (with the presence criterion, as in every other spike question)
summary_good, boots_good = summarize(good, value="rate_hz")
decision_good = decide(summary_good, boots_good, highest=False)
print(summary_good.round(3))
print(decision_good)

# %%
fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
for a, color in zip((1, 2, 3), ("C0", "C1", "C2")):
    r = rates[rates.area == a]
    axes[0].hist(r.log10_rate, bins=40, alpha=0.5, color=color, label=f"Area {a}")
    per_mouse = r.groupby("mouse").rate_hz.mean()
    axes[1].scatter(np.full(len(per_mouse), a) + np.random.default_rng(a).uniform(-0.15, 0.15, len(per_mouse)), per_mouse, s=12, color=color)
    row = summary[summary.area == a].iloc[0]
    axes[1].errorbar(a + 0.3, row["mean"], yerr=[[row["mean"] - row.ci_low], [row.ci_high - row["mean"]]], fmt="o", color="k")
axes[0].set(xlabel="log10 firing rate (Hz)", ylabel="units", title="All units")
axes[0].legend()
axes[1].set(xticks=[1, 2, 3], xticklabels=["Area 1", "Area 2", "Area 3"], ylabel="mean rate per mouse (Hz)", title="Mouse means + bootstrap 95% CI")
save_figure(fig, "q01_firing_rates")

# %%
method = (
    f"{len(rates):,} single units: Hill et al. (2011) contamination <= 0.1 and duplicates removed (cross-correlogram "
    "shared-spike test). No presence criterion for this question: it removes units that are silent for parts of the "
    "recording (mostly low-rate units) and so biases a firing-rate comparison upward. Firing rate per unit = spike "
    "count / full recording duration (LFP length). Mean = mean of per-mouse area means (each mouse weighted equally); "
    "95% CI from a hierarchical bootstrap (10,000 resamples of mice, then units within mice; same mouse draw for all "
    "areas). Answer only if the CI of the difference between the lowest and second-lowest area excludes 0. Checks: "
    f"log10 rates; 'good' units only ({len(good):,}; also present in >= 90% of minutes)."
)
save_result(
    1,
    summary,
    decision,
    units="Hz",
    method=method,
    checks={
        "log10_rate_answer": decision_log["answer"],
        "geometric_mean_hz": dict(zip(summary_log.area.astype(int), summary_log.geo_mean_hz.round(3))),
        "good_units_answer": decision_good["answer"],
        "good_units_means_hz": dict(zip(summary_good.area.astype(int), summary_good["mean"].round(3))),
        "pairwise": compare_groups(boots).round(4).to_dict("records"),
    },
)
