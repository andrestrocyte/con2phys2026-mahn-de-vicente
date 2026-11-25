# %% [markdown]
# # Q5 — Which brain area pair has the strongest undirected functional connectivity?
# Decisions: debiased wPLI (Vinck et al. 2011) on LFP, all channel pairs between two areas,
# averaged over 1–100 Hz, whole recording in non-overlapping 2 s Hann epochs.
# Check: inter-area spike-count correlations (100 ms, drift removed; from the Q4 run).

# Clean LFP (decision 2026-11-10, con2phys.lfp_clean): mouse 2 and area 1 of mouse 13 excluded,
# channels flagged by the LFP screen removed, each mouse's mains peaks notched.
# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from con2phys.connectivity import wpli_between
from con2phys.io import load_mouse
from con2phys.lfp_clean import CLEAN_METHOD, LFP_MICE
from con2phys.report import save_figure, save_result
from con2phys.stats import compare_groups, decide, summarize

PAIRS = [(1, 2), (1, 3), (2, 3)]
LABEL = {p: f"{p[0]}<->{p[1]}" for p in PAIRS}

# %%
rows, spectra = [], []
for i in LFP_MICE:
    m = load_mouse(i, lfp="clean")
    for a, b in PAIRS:
        if a not in m.lfp or b not in m.lfp:
            continue
        f, w = wpli_between(m.lfp[a], m.lfp[b], chunk_epochs=20)
        per_pair = np.nanmean(w, axis=-1)  # (n_a, n_b) mean over 1–100 Hz
        rows += [{"mouse": i, "pair": LABEL[(a, b)], "wpli": v} for v in per_pair.ravel()]
        spectra.append({"mouse": i, "pair": LABEL[(a, b)], "spectrum": np.nanmean(w, axis=(0, 1))})
    print("mouse", i, flush=True)
res = pd.DataFrame(rows)
freqs = f

# %%
summary, boots = summarize(res, value="wpli", by="pair")
decision = decide(summary, boots, by="pair", highest=True)
print(summary.round(4))
print(compare_groups(boots).round(4))
print(decision)

# %% Check: inter-area spike-count correlations
sp = pd.read_csv("cache/q05_spike_pairs_between_areas.csv")
lo, hi = np.minimum(sp.area_i, sp.area_j), np.maximum(sp.area_i, sp.area_j)
sp["pair"] = [f"{a}<->{b}" for a, b in zip(lo, hi)]
s_sp, b_sp = summarize(sp, value="z", by="pair")
d_sp = decide(s_sp, b_sp, by="pair", highest=True)
print("spike-count r between areas:\n", s_sp.assign(r=np.tanh(s_sp["mean"])).round(4), d_sp["answer"])

# %%
fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
for p in LABEL.values():
    spec = np.mean([s["spectrum"] for s in spectra if s["pair"] == p], axis=0)
    axes[0].plot(freqs, spec, label=p)
    axes[1].hist(res[res.pair == p].wpli, bins=60, alpha=0.5, label=p)
axes[0].set(xlabel="Hz", ylabel="debiased wPLI", title="mean over mice and channel pairs")
axes[1].set(xlabel="wPLI (1–100 Hz mean) per channel pair", ylabel="channel pairs")
for ax in axes:
    ax.legend(fontsize=8)
save_figure(fig, "q05_wpli")

# %%
method = (
    CLEAN_METHOD + " Whole recording cut into non-overlapping 2 s Hann-windowed epochs. Debiased squared "
    "weighted phase-lag index (Vinck et al. 2011) for every channel pair between the two areas, averaged over "
    "1–100 Hz; wPLI ignores zero-lag coupling from the shared reference and volume conduction. Mean of mouse "
    "means over channel pairs, hierarchical bootstrap 95% CI (mice, channel pairs). Check: Fisher-z mean of "
    "spike-count correlations (100 ms, drift-removed) between units of the two areas."
)
save_result(
    5,
    summary.rename(columns={"pair": "pair"}),
    decision,
    units="debiased wPLI (dimensionless)",
    method=method,
    by="pair",
    checks={
        "spike_count_r_answer": d_sp["answer"],
        "spike_count_r": dict(zip(s_sp.pair, np.tanh(s_sp["mean"]).round(4))),
        "pairwise": compare_groups(boots).round(5).to_dict("records"),
    },
)
