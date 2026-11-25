# %% [markdown]
# # Q13 — In which brain area is the dimensionality of neural activity highest (stim -> outcome)?
# Decisions: within mouse; trials x units spike counts in stim -> outcome; participation ratio;
# N = 10 units per area, repeated random draws; skip mouse-area combinations with < 10 units;
# analysis units only (good, duplicates removed).
# Provisional (QUESTIONS.md): counts converted to rates (window lengths differ per trial);
# PR of the correlation matrix (z-scored units), 100 draws.

# Units (decision 2026-11-10): only 'good' units (Hill contamination <= 0.1, present in >= 90% of
# minutes) without duplicates (cross-correlogram test), via con2phys.quality.analysis_units.
# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from con2phys.correlations import count_correlation_matrix
from con2phys.io import AREAS, MICE, load_mouse
from con2phys.population import participation_ratio
from con2phys.report import save_figure, save_result
from con2phys.spikes import window_counts
from con2phys.quality import keep_ids
from con2phys.stats import compare_groups, decide, summarize

N_UNITS, N_DRAWS = 10, 100

# %%
rows, skipped, dropped = [], [], {}
for i in MICE:
    m = load_mouse(i)
    t = m.valid_trials
    spikes = m.spikes_by_unit()
    keep = keep_ids(i)
    dropped[i] = int((m.units.cluster_id.isin(keep) == False).sum())  # noqa: E712
    dur = (t.outcome - t.stim_start).to_numpy()
    rng = np.random.default_rng(i)
    for a in AREAS:
        ids = [u for u in m.units.cluster_id[m.units.area == a] if u in keep]
        if len(ids) < N_UNITS:
            skipped.append((i, a, len(ids)))
            continue
        rates = np.column_stack([window_counts(spikes[u], t.stim_start.to_numpy(), t.outcome.to_numpy()) / dur for u in ids])
        prs = [participation_ratio(rates[:, rng.choice(len(ids), N_UNITS, replace=False)]) for _ in range(N_DRAWS)]
        rows.append({"mouse": i, "area": a, "pr": np.nanmean(prs), "n_units": len(ids), "n_trials": len(t)})
res = pd.DataFrame(rows)
print("skipped (mouse, area, n_units):", skipped)
print("duplicate units dropped per mouse:", dropped)

# %%
summary, boots = summarize(res, value="pr")
decision = decide(summary, boots, highest=True)
print(summary.round(3))
print(compare_groups(boots).round(3))
print(decision)

# %% Check: spike counts (not rates), and covariance-based PR
rows2 = []
for i in MICE:
    m = load_mouse(i)
    t = m.valid_trials
    spikes = m.spikes_by_unit()
    keep = keep_ids(i)
    rng = np.random.default_rng(100 + i)
    for a in AREAS:
        ids = [u for u in m.units.cluster_id[m.units.area == a] if u in keep]
        if len(ids) < N_UNITS:
            continue
        counts = np.column_stack([window_counts(spikes[u], t.stim_start.to_numpy(), t.outcome.to_numpy()) for u in ids]).astype(float)
        prs = []
        for _ in range(N_DRAWS):
            x = counts[:, rng.choice(len(ids), N_UNITS, replace=False)]
            lam = np.linalg.eigvalsh(np.cov(x, rowvar=False))
            prs.append(lam.sum() ** 2 / (lam**2).sum())
        rows2.append({"mouse": i, "area": a, "pr_cov_counts": np.mean(prs)})
res2 = pd.DataFrame(rows2)
s2, b2 = summarize(res2, value="pr_cov_counts")
d2 = decide(s2, b2, highest=True)
print("covariance PR on counts:\n", s2.round(3), d2["answer"])

# %%
fig, ax = plt.subplots(figsize=(4.5, 3.5))
wide = res.pivot(index="mouse", columns="area", values="pr")
for _, row in wide.iterrows():
    ax.plot(row.index, row.values, color="0.75", lw=0.8)
ax.errorbar(summary.area, summary["mean"], yerr=[summary["mean"] - summary.ci_low, summary.ci_high - summary["mean"]], fmt="o-", color="k")
ax.set(xticks=list(AREAS), xticklabels=[f"Area {a}" for a in AREAS], ylabel=f"participation ratio (N={N_UNITS})", title="stim -> outcome, per mouse")
save_figure(fig, "q13_dimensionality")

# %%
method = (
    "Within each mouse: firing rate of each unit in every valid trial's stimulus -> outcome window (count / "
    "window length). One unit dropped from every within-area pair with 100 ms count correlation r > 0.8 "
    f"(likely duplicates). {N_DRAWS} random draws of {N_UNITS} units per area; participation ratio "
    "(sum l)^2 / sum l^2 of the units' correlation matrix across trials, averaged over draws. Mouse-area "
    "combinations with < 10 units skipped. Mean over mice, bootstrap 95% CI over mice. Check: covariance PR on raw counts."
)
save_result(
    13,
    summary,
    decision,
    units=f"participation ratio (of {N_UNITS} units)",
    method=method,
    checks={
        "skipped_mouse_area_n": [list(map(int, s)) for s in skipped],
        "duplicates_dropped_per_mouse": dropped,
        "cov_counts_answer": d2["answer"],
        "cov_counts_means": dict(zip(s2.area.astype(int), s2["mean"].round(3))),
        "pairwise": compare_groups(boots).round(4).to_dict("records"),
    },
)
