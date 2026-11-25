# %% [markdown]
# # Q12 — During which trial segment is Variable C best decoded?
# Decisions: Variable C decoded as 0 vs 2 (C = 1 trials dropped); pseudo-population pooled from
# all three areas; equal-length window from the start of each segment; trials whose segment is
# shorter than the window are dropped for that segment; L2 logistic regression, balanced accuracy.
# Provisional (QUESTIONS.md): window length = 10th percentile of the shortest segment
# (stim -> outcome) rounded down to 50 ms; N = 150 units; 5 folds; 20 resamples.

# Units (decision 2026-11-10): only 'good' units (Hill contamination <= 0.1, present in >= 90% of
# minutes) without duplicates (cross-correlogram test), via con2phys.quality.analysis_units.
# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from con2phys.correlations import count_correlation_matrix
from con2phys.decoding import MouseData, decode, window_count_tensor
from con2phys.io import MICE, load_mouse
from con2phys.report import save_figure, save_result
from con2phys.quality import keep_ids
from con2phys.stats import compare_groups, decide

N_UNITS, N_RESAMPLES = 150, 20
SEGMENTS = [("trial_start", "stim_start", "Trial start => Stim start"), ("stim_start", "outcome", "Stim start => Outcome"), ("outcome", "trial_end", "Outcome => Trial end")]
CLASSES = np.array([0, 2])

# %% Window length from the data
mice = {i: load_mouse(i) for i in MICE}
durs = pd.concat([m.valid_trials.assign(d=lambda t: t.outcome - t.stim_start).d for m in mice.values()])
L = max(0.05, np.floor(np.percentile(durs, 10) / 0.05) * 0.05)
print(f"stim->outcome duration 10th percentile {np.percentile(durs, 10):.3f} s -> window L = {L:.2f} s")

# %%
data, pool, n_dropped = {}, [], {}
for i, m in mice.items():
    t = m.valid_trials
    t = t[t.variable_c != 1]
    spikes = m.spikes_by_unit()
    keep = keep_ids(i)
    ids = [u for u in m.units.cluster_id if u in keep]
    counts = window_count_tensor(spikes, ids, t, [(s0, 0.0, L) for s0, _, _ in SEGMENTS])
    for k, (s0, s1, _) in enumerate(SEGMENTS):
        short = (t[s1] - t[s0]).to_numpy() < L
        counts[short, :, k] = np.nan
        n_dropped[(i, k)] = int(short.sum())
    data[i] = MouseData(counts, t.variable_c.to_numpy())
    pool += [(i, c) for c in range(len(ids))]
print("units in pool:", len(pool))
print("trials dropped per segment (all mice):", {SEGMENTS[k][2]: sum(v for (i, kk), v in n_dropped.items() if kk == k) for k in range(3)})

# %%
res = np.array([decode(data, pool, N_UNITS, [0, 1, 2], CLASSES, np.random.default_rng(r), select_window=False) for r in range(N_RESAMPLES)])
boots = pd.DataFrame(100 * res, columns=[s[2] for s in SEGMENTS])
summary = pd.DataFrame(
    {
        "segment": boots.columns,
        "mean": boots.mean().values,
        "ci_low": boots.quantile(0.025).values,
        "ci_high": boots.quantile(0.975).values,
        "n_resamples": N_RESAMPLES,
    }
)
decision = decide(summary, boots, by="segment", highest=True)
print(summary.round(2))
print(compare_groups(boots).round(2))
print(decision)

# %%
fig, ax = plt.subplots(figsize=(5.5, 3.5))
ax.boxplot([boots[c] for c in boots.columns], tick_labels=["start=>stim", "stim=>outcome", "outcome=>end"])
ax.axhline(50, color="k", lw=0.8)
ax.set(ylabel="balanced accuracy (%)", title=f"Variable C (0 vs 2), {N_UNITS} units, {L:.2f} s windows")
save_figure(fig, "q12_variable_c")

# %%
method = (
    f"Variable C decoded as 0 vs 2 (the rare C = 1 trials dropped). Pseudo-population of {N_UNITS} units drawn from all "
    f"three areas and all mice (likely duplicates removed). Spike counts in a {L:.2f} s window from the start of each "
    "segment (equal length so segments are comparable; trials with a shorter segment dropped for that segment). "
    "Trials split into 5 folds within each mouse and class; pseudo-trials built separately for train and test with "
    "equal class numbers (accuracy = balanced accuracy, chance 50%); L2 logistic regression on z-scored counts. "
    f"{N_RESAMPLES} resamples of units and folds; mean and 2.5–97.5 percentiles."
)
save_result(
    12,
    summary,
    decision,
    units="balanced accuracy (%)",
    method=method,
    by="segment",
    checks={"window_s": float(L), "trials_dropped_short_segment": {SEGMENTS[k][2]: sum(v for (i, kk), v in n_dropped.items() if kk == k) for k in range(3)}},
)
