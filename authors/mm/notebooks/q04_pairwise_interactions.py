# %% [markdown]
# # Q4 — In which brain area are pairwise spike train interactions strongest at 100 ms?
# Decisions: Pearson correlation of spike counts in 100 ms bins after subtracting a 10 s
# moving average; whole recording; Fisher-z mean over within-area pairs (reported back as r);
# checks: rate-matched pairs, mean |r|.

# Units (decision 2026-11-10): only 'good' units (Hill contamination <= 0.1, present in >= 90% of
# minutes) without duplicates (cross-correlogram test), via con2phys.quality.analysis_units.
# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from con2phys.correlations import count_correlation_matrix, pair_table, rate_matched
from con2phys.io import AREAS, MICE, load_mouse
from con2phys.quality import keep_ids
from con2phys.report import save_figure, save_result
from con2phys.stats import compare_groups, decide, summarize

# %%
pairs = []
for i in MICE:
    corr, units = count_correlation_matrix(load_mouse(i))
    ok = units.cluster_id.isin(keep_ids(i)).to_numpy()
    pairs.append(pair_table(corr[np.ix_(ok, ok)], units[ok].reset_index(drop=True), i))
    print("mouse", i, flush=True)
pairs = pd.concat(pairs, ignore_index=True)
within = pairs[pairs.area_i == pairs.area_j].assign(area=lambda d: d.area_i)
within["abs_r"] = within.r.abs()
print(within.groupby("area").r.describe().round(4))

# %% Main: Fisher-z mean, back-transformed to r for the table
summary, boots = summarize(within, value="z")
decision = decide(summary, boots, highest=True)
summary_r = summary.copy()
for c in ("mean", "ci_low", "ci_high"):
    summary_r[c] = np.tanh(summary[c])
print(summary_r.round(4))
print(compare_groups(boots).round(4))
print(decision)

# %% Checks
rm = rate_matched(within)
s_rm, b_rm = summarize(rm, value="z")
d_rm = decide(s_rm, b_rm, highest=True)
print("rate-matched pairs per area:", rm.groupby("area").size().to_dict())
print("rate-matched:\n", s_rm.assign(r=np.tanh(s_rm["mean"])).round(4), d_rm["answer"])
no_dup = within[within.r <= 0.8]  # r > 0.8: likely the same neuron split into two units
s_nd, b_nd = summarize(no_dup, value="z")
d_nd = decide(s_nd, b_nd, highest=True)
print("excluding r > 0.8 pairs:", (within.r > 0.8).groupby(within.area).sum().to_dict(), d_nd["answer"])
s_abs, b_abs = summarize(within, value="abs_r")
d_abs = decide(s_abs, b_abs, highest=True)
print("mean |r|:\n", s_abs.round(4), d_abs["answer"])

# %%
fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4))
for a in AREAS:
    w = within[within.area == a]
    axes[0].hist(w.r.clip(-0.1, 0.3), bins=80, alpha=0.5, density=True, label=f"Area {a}")
    lg = np.log10(w.gm_rate.clip(lower=1e-2))
    bins = np.arange(-1.5, 1.6, 0.25)
    idx = np.digitize(lg, bins)
    axes[1].plot(bins[1:] - 0.125, [w.r[idx == k].mean() if (idx == k).sum() > 20 else np.nan for k in range(1, len(bins))], "o-", label=f"Area {a}")
axes[0].set(xlabel="spike-count r (100 ms, drift removed)", ylabel="density")
axes[1].set(xlabel="log10 geometric-mean rate (Hz)", ylabel="mean r", title="rate dependence")
axes[0].legend()
save_figure(fig, "q04_count_correlations")

# %%
method = (
    "All units; spike counts in 100 ms bins over the whole recording, minus a centred 10 s moving average "
    "per unit (removes slow drift/arousal). Pearson r for every within-area unit pair; Fisher z averaged "
    "(mean of mouse means), hierarchical bootstrap 95% CI (mice, pairs); table back-transformed to r. "
    "Checks: pairs subsampled to equal firing-rate distributions across areas; mean |r|."
)
save_result(
    4,
    summary_r,
    decision,
    units="Pearson r (Fisher-z averaged)",
    method=method,
    checks={
        "n_pairs": within.groupby("area").size().to_dict(),
        "rate_matched_answer": d_rm["answer"],
        "rate_matched_r": dict(zip(s_rm.area.astype(int), np.tanh(s_rm["mean"]).round(4))),
        "n_pairs_r_gt_0.8": (within.r > 0.8).groupby(within.area).sum().to_dict(),
        "excl_r_gt_0.8_answer": d_nd["answer"],
        "excl_r_gt_0.8_r": dict(zip(s_nd.area.astype(int), np.tanh(s_nd["mean"]).round(4))),
        "abs_r_answer": d_abs["answer"],
        "abs_r_means": dict(zip(s_abs.area.astype(int), s_abs["mean"].round(4))),
        "pairwise_z": compare_groups(boots).round(5).to_dict("records"),
    },
)
pairs[pairs.area_i != pairs.area_j].to_csv("cache/q05_spike_pairs_between_areas.csv", index=False)
