# %% [markdown]
# # Q2 — Which brain area has the highest broadband LFP power (1–100 Hz) over the entire recording?
# Decisions: all channels per area; external reference as given (bipolar as check);
# Welch 2 s windows, median across windows; integrate 1–100 Hz in µV²; whole recording.
# Also produces the QC spectrum figure (filter cut-off check for Q3).

# Clean LFP (decision 2026-11-10, con2phys.lfp_clean): mouse 2 and area 1 of mouse 13 excluded,
# channels flagged by the LFP screen removed, each mouse's mains peaks notched.
# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from con2phys.io import AREAS, load_mouse
from con2phys.lfp_clean import CLEAN_METHOD, LFP_MICE
from con2phys.lfp import band_power, mouse_psds
from con2phys.report import save_figure, save_result
from con2phys.stats import compare_groups, decide, summarize

# %% Whole-recording PSDs per channel (cached in cache/psd/)
psds = {}
for i in LFP_MICE:
    psds[i] = mouse_psds(load_mouse(i, lfp="clean"))
    print("mouse", i, "done", flush=True)
freqs = psds[LFP_MICE[0]]["freqs"]

# %%
rows = []
for i in LFP_MICE:
    for a in AREAS:
        if f"psd_{a}" not in psds[i]:
            continue
        for kind in ("psd", "bipolar"):
            p = band_power(freqs, psds[i][f"{kind}_{a}"], 1, 100)
            rows += [{"mouse": i, "area": a, "kind": kind, "channel": c, "power_uv2": v} for c, v in enumerate(p)]
power = pd.DataFrame(rows)
power["log10_power"] = np.log10(power.power_uv2)
uni = power[power.kind == "psd"]
bip = power[power.kind == "bipolar"]

# %%
summary, boots = summarize(uni, value="power_uv2")
decision = decide(summary, boots, highest=True)
print(summary.round(1))
print(compare_groups(boots).round(1))
print(decision)

summary_bip, boots_bip = summarize(bip, value="power_uv2")
decision_bip = decide(summary_bip, boots_bip, highest=True)
print("bipolar:\n", summary_bip.round(1), decision_bip)

summary_log, boots_log = summarize(uni, value="log10_power")
decision_log = decide(summary_log, boots_log, highest=True)
print("log10:", decision_log)

# %% QC: mean spectrum per area (log-log) up to Nyquist; shows filter cut-offs
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
for a in AREAS:
    mean_psd = np.mean([psds[i][f"psd_{a}"].mean(axis=0) for i in LFP_MICE if f"psd_{a}" in psds[i]], axis=0)
    mean_bip = np.mean([psds[i][f"bipolar_{a}"].mean(axis=0) for i in LFP_MICE if f"bipolar_{a}" in psds[i]], axis=0)
    axes[0].loglog(freqs[1:], mean_psd[1:], label=f"Area {a}")
    axes[1].loglog(freqs[1:], mean_bip[1:], label=f"Area {a}")
for ax, title in zip(axes, ("Unipolar (as provided)", "Bipolar (neighbour difference)")):
    ax.axvspan(1, 100, color="0.9", zorder=0)
    ax.axvspan(150, 250, color="mistyrose", zorder=0)
    ax.set(xlabel="Hz", ylabel="PSD (µV²/Hz)", title=title)
    ax.legend()
save_figure(fig, "q02_mean_spectra")

# %% Per-mouse area means
fig, ax = plt.subplots(figsize=(4.5, 3.5))
per_mouse = uni.groupby(["mouse", "area"]).power_uv2.mean().unstack()
for i, row in per_mouse.iterrows():
    ax.plot(AREAS, row.values, color="0.7", lw=0.8)
ax.errorbar(summary.area, summary["mean"], yerr=[summary["mean"] - summary.ci_low, summary.ci_high - summary["mean"]], fmt="o-", color="k")
ax.set(yscale="log", xticks=AREAS, xticklabels=[f"Area {a}" for a in AREAS], ylabel="1–100 Hz power (µV²)", title="Per mouse (grey) and mean ± 95% CI")
save_figure(fig, "q02_power_per_mouse")

# %%
method = (
    CLEAN_METHOD + " External reference, 500 Hz. Welch PSD per channel over the whole recording "
    "(2 s Hann windows, 50% overlap, median across windows to resist artifacts), integrated over "
    "1–100 Hz (µV²). Channels averaged within mouse and area; mean of mouse means with hierarchical "
    "bootstrap 95% CI (mice, then channels). Checks: bipolar (neighbour-difference) signal and log10 power."
)
save_result(
    2,
    summary,
    decision,
    units="µV²",
    method=method,
    checks={
        "bipolar_answer": decision_bip["answer"],
        "bipolar_means": dict(zip(summary_bip.area.astype(int), summary_bip["mean"].round(1))),
        "log10_answer": decision_log["answer"],
        "pairwise": compare_groups(boots).round(2).to_dict("records"),
    },
)
