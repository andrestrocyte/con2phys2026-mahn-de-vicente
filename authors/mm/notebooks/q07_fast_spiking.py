# %% [markdown]
# # Q7 — Which brain area has the highest density of putative fast-spiking interneurons?
# Decisions: density = % of an area's units; Gaussian mixture on waveform features
# (trough-to-peak, half-width) of non-inverted units, number of components by BIC (2-6),
# fast-spiking = component with the shortest trough-to-peak; firing rate only as a check;
# per-area histograms; area-1 caveat in the answer box (user, 2026-11-10). A 2-component model was tried first and rejected: it split area 1's
# unimodal 0.5 ms peak instead of finding the narrow-spike population (see QUESTIONS.md).

# Units (decision 2026-11-10): only 'good' units (Hill contamination <= 0.1, present in >= 90% of
# minutes) without duplicates (cross-correlogram test), via con2phys.quality.analysis_units.
# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from con2phys.io import AREAS, MICE, load_mouse
from con2phys.quality import analysis_units
from con2phys.report import save_figure, save_result
from con2phys.spikes import firing_rates
from con2phys.stats import compare_groups, decide, summarize
from con2phys.waveforms import FEATURES, classify_fast_spiking, waveform_features

# %%
parts = []
for i in MICE:
    m = load_mouse(i)
    f = waveform_features(m.waveforms)
    parts.append(pd.concat([firing_rates(m).reset_index(drop=True), f], axis=1).assign(mouse=i))
units = pd.concat(parts, ignore_index=True)
units = units.merge(analysis_units()[["mouse", "cluster_id"]], on=["mouse", "cluster_id"])
print("inverted units:", units.inverted.sum(), "of", len(units))
print(units.groupby("area").inverted.mean().round(3))

# %%
fs_label, gmm, (mu, sd) = classify_fast_spiking(units)
units["fast_spiking"] = fs_label
units_ok = units[~units.inverted].copy()
units_ok["fast_spiking"] = units_ok.fast_spiking.astype(bool)
print("BIC-selected components:", gmm.n_components)
print("GMM means (ttp ms, half-width ms):", (gmm.means_ * sd + mu).round(3))
print("weights:", gmm.weights_.round(3))
cut = units_ok.groupby("fast_spiking").trough_to_peak_ms.agg(["min", "max", "count"])
print(cut)

# %% Density = % fast-spiking among non-inverted units, per mouse and area
units_ok["fs_pct"] = 100 * units_ok.fast_spiking.astype(float)
summary, boots = summarize(units_ok, value="fs_pct")
decision = decide(summary, boots, highest=True)
print(summary.round(2))
print(compare_groups(boots).round(2))
print(decision)

# %% Checks: firing rate of narrow vs broad units; fixed 0.4 ms cut-off
fr_check = units_ok.groupby(["area", "fast_spiking"]).rate_hz.median().unstack().round(2)
print("median firing rate (Hz):\n", fr_check)
units_ok["fs_fixed_pct"] = 100 * (units_ok.trough_to_peak_ms < 0.4).astype(float)
summary_fixed, boots_fixed = summarize(units_ok, value="fs_fixed_pct")
decision_fixed = decide(summary_fixed, boots_fixed, highest=True)
print("fixed 0.4 ms:\n", summary_fixed.round(2), decision_fixed["answer"])

# %% Figures: feature space and per-area trough-to-peak histograms
fig, axes = plt.subplots(1, 4, figsize=(15, 3.4))
c = np.where(units_ok.fast_spiking, "C3", "C0")
axes[0].scatter(units_ok.trough_to_peak_ms, units_ok.half_width_ms, s=5, c=c, alpha=0.6)
axes[0].set(xlabel="trough-to-peak (ms)", ylabel="half-width (ms)", title="GMM: red = fast-spiking")
bins = np.linspace(0, units_ok.trough_to_peak_ms.max(), 40)
for ax, a in zip(axes[1:], AREAS):
    u = units_ok[units_ok.area == a]
    ax.hist([u[u.fast_spiking].trough_to_peak_ms, u[~u.fast_spiking].trough_to_peak_ms], bins=bins, stacked=True, color=["C3", "C0"])
    ax.axvline(0.4, color="k", ls="--", lw=0.8)
    ax.set(xlabel="trough-to-peak (ms)", title=f"Area {a} (n={len(u)})")
save_figure(fig, "q07_waveform_classification")

# %%
method = (
    "Mean waveforms (best channel, 30 kHz) baseline-corrected and spline-upsampled 10x; features "
    "trough-to-peak duration and trough half-width. Units with positive (inverted) waveforms excluded. "
    "Gaussian mixture on standardized features of all units pooled, number of components chosen by BIC "
    f"(2-6; best = {gmm.n_components}); the component with the shortest trough-to-peak = putative fast-spiking. "
    "Units: well-isolated units only (Hill contamination <= 0.1, present >= 90% of the recording, duplicates "
    "removed). Density = % of an area's units, mean of per-mouse percentages, hierarchical bootstrap 95% CI. "
    "Checks: firing rates of the two classes; fixed 0.4 ms cut-off. Caveat: in area 1 the few narrow-spiking "
    f"units fire slower than its broad-spiking units (median {fr_check.loc[1, True]:.1f} vs "
    f"{fr_check.loc[1, False]:.1f} Hz), unlike areas 2 and 3, so narrow spikes in area 1 may not all be "
    "fast-spiking interneurons."
)
save_result(
    7,
    summary,
    decision,
    units="% of units",
    method=method,
    checks={
        "n_inverted_excluded": int(units.inverted.sum()),
        "n_components_bic": int(gmm.n_components),
        "gmm_means_ttp_hw_ms": (gmm.means_ * sd + mu).round(3).tolist(),
        "median_rate_hz_by_class": {str(k): v for k, v in fr_check.to_dict().items()},
        "fixed_0.4ms_answer": decision_fixed["answer"],
        "fixed_0.4ms_means": dict(zip(summary_fixed.area.astype(int), summary_fixed["mean"].round(2))),
        "pairwise": compare_groups(boots).round(3).to_dict("records"),
    },
)
units.to_csv("results/q07_units.csv", index=False)
