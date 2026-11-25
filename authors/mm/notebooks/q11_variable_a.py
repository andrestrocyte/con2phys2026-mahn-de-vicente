# %% [markdown]
# # Q11 — Which brain area contains most information about Variable A? (no inter-trial intervals)
# Decisions: pseudo-populations pooled across mice with the same N units per area; L2 logistic
# regression; balanced accuracy (equal pseudo-trials per class); time-resolved windows aligned to
# stimulus and outcome, only inside trials; best window chosen on an inner split of the training
# trials, accuracy on held-out trials (nested). CIs from resampling units and trials.
# Provisional (QUESTIONS.md): N = 100 units per area, 100 ms windows in 100 ms steps
# (stim -0.6..+0.4 s, outcome -0.3..+1.0 s), 5 folds, 20 resamples, likely duplicates removed.

# Units (decision 2026-11-10): only 'good' units (Hill contamination <= 0.1, present in >= 90% of
# minutes) without duplicates (cross-correlogram test), via con2phys.quality.analysis_units.
# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from con2phys.correlations import count_correlation_matrix
from con2phys.decoding import MouseData, decode, window_count_tensor
from con2phys.io import AREAS, MICE, load_mouse
from con2phys.report import save_figure, save_result
from con2phys.quality import keep_ids
from con2phys.stats import compare_groups, decide

N_UNITS, N_RESAMPLES, WIDTH = 100, 20, 0.1
WINDOWS = [("stim_start", o, o + WIDTH) for o in np.round(np.arange(-0.6, 0.31, 0.1), 2)] + [
    ("outcome", o, o + WIDTH) for o in np.round(np.arange(-0.3, 0.91, 0.1), 2)
]
WLABEL = [f"{a.split('_')[0]}{o0:+.1f}" for a, o0, _ in WINDOWS]
CLASSES = np.array([0, 1])

# %%
data = {a: {} for a in AREAS}
pools = {a: [] for a in AREAS}
for i in MICE:
    m = load_mouse(i)
    t = m.valid_trials
    spikes = m.spikes_by_unit()
    keep = keep_ids(i)
    for a in AREAS:
        ids = [u for u in m.units.cluster_id[m.units.area == a] if u in keep]
        data[a][i] = MouseData(window_count_tensor(spikes, ids, t, WINDOWS), t.variable_a.to_numpy())
        pools[a] += [(i, c) for c in range(len(ids))]
print({a: len(p) for a, p in pools.items()})

# %% Nested decoding per area
acc, chosen = {a: [] for a in AREAS}, {a: [] for a in AREAS}
for a in AREAS:
    for r in range(N_RESAMPLES):
        s, ch = decode(data[a], pools[a], N_UNITS, list(range(len(WINDOWS))), CLASSES, np.random.default_rng(1000 * a + r))
        acc[a].append(s)
        chosen[a] += ch
    print("area", a, np.mean(acc[a]).round(3), flush=True)
boots = pd.DataFrame(acc)
summary = pd.DataFrame(
    {
        "area": AREAS,
        "mean": [boots[a].mean() for a in AREAS],
        "ci_low": [np.percentile(boots[a], 2.5) for a in AREAS],
        "ci_high": [np.percentile(boots[a], 97.5) for a in AREAS],
        "n_resamples": N_RESAMPLES,
    }
)
summary[["mean", "ci_low", "ci_high"]] *= 100
decision = decide(summary, boots * 100, highest=True)
print(summary.round(2))
print(decision)
chosen_counts = {a: pd.Series([WLABEL[w] for w in chosen[a]]).value_counts().head(5).to_dict() for a in AREAS}
print("most often chosen windows:", chosen_counts)

# %% Time course (not nested; descriptive only): accuracy in every window
curves = {}
for a in AREAS:
    curves[a] = np.nanmean([decode(data[a], pools[a], N_UNITS, list(range(len(WINDOWS))), CLASSES, np.random.default_rng(5000 + 10 * a + r), select_window=False) for r in range(5)], axis=0)
fig, ax = plt.subplots(figsize=(10, 3.5))
for a in AREAS:
    ax.plot(range(len(WINDOWS)), 100 * curves[a], "o-", label=f"Area {a}")
ax.axhline(50, color="k", lw=0.8)
ax.set(xticks=range(len(WINDOWS)), xticklabels=WLABEL, ylabel="balanced accuracy (%)", title=f"Variable A, {N_UNITS}-unit pseudo-populations")
ax.tick_params(axis="x", rotation=60)
ax.legend()
save_figure(fig, "q11_variable_a_timecourse")

# %%
method = (
    f"Pseudo-populations of {N_UNITS} units per area pooled across mice (likely duplicate units removed). Spike "
    "counts in 100 ms windows aligned to stimulus (-0.6 to +0.4 s) and outcome (-0.3 to +1.0 s), only windows fully "
    "inside a trial (no inter-trial intervals). Trials split into 5 folds within each mouse and class; pseudo-trials "
    "built separately for train/test (equal numbers per class, so accuracy = balanced accuracy, chance 50%). L2 "
    "logistic regression on z-scored counts. The best window was chosen on an inner split of the training trials "
    f"only, then scored on held-out trials. {N_RESAMPLES} resamples of units and folds; mean and 2.5–97.5 percentiles."
)
save_result(
    11,
    summary,
    decision,
    units="balanced accuracy (%)",
    method=method,
    checks={"most_chosen_windows": chosen_counts, "timecourse_pct": {a: dict(zip(WLABEL, (100 * curves[a]).round(1))) for a in AREAS}},
)
