# %% [markdown]
# # Q9 — Which brain area has the highest excitation-inhibition ratio?
# Decision 2026-11-10 (user): main measure = 30–50 Hz aperiodic slope of the LFP PSD
# (Gao et al. 2017: flatter = more excitation), from the Q2 PSD cache. fE/I (Bruining et al. 2020)
# on the 4–10 Hz envelope (channels with DFA > 0.6) is reported as a check: the envelopes sit at
# the DFA threshold, so 50–60% of channels are excluded.
# Provisional parameters (QUESTIONS.md): fE/I windows 5 s with 80% overlap (Bruining default),
# DFA fitted over 2–60 s; envelope downsampled to 50 Hz for speed.

# Clean LFP (decision 2026-11-10, con2phys.lfp_clean): mouse 2 and area 1 of mouse 13 excluded,
# channels flagged by the LFP screen removed, each mouse's mains peaks notched.
# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from con2phys.criticality import amplitude_envelope, dfa, fei
from con2phys.io import AREAS, LFP_FS, load_mouse
from con2phys.lfp_clean import CLEAN_METHOD, LFP_MICE, near_line
from con2phys.lfp import mouse_psds
from con2phys.report import save_figure, save_result
from con2phys.stats import compare_groups, decide, summarize

BAND = (4, 10)
DECIM = 10  # envelope 500 Hz -> 50 Hz
DFA_WINDOWS = np.logspace(np.log10(2), np.log10(60), 15)

# %% fE/I per channel (cached in results/q09_channels.csv; delete it to recompute, ~1 h)
from pathlib import Path

CHANNELS = Path("results/q09_channels_clean.csv")
rows = []
for i in (LFP_MICE if not CHANNELS.exists() else []):
    m = load_mouse(i, lfp="clean")
    for a in m.lfp:
        for ch in range(m.lfp[a].shape[0]):
            env = amplitude_envelope(m.lfp[a][ch], LFP_FS, BAND)[::DECIM]
            fs_env = LFP_FS / DECIM
            _, _, alpha = dfa(env, fs_env, DFA_WINDOWS)
            rows.append({"mouse": i, "area": a, "channel": ch, "dfa": alpha, "fei": fei(env, fs_env)})
    print("mouse", i, flush=True)
if CHANNELS.exists():
    res = pd.read_csv(CHANNELS)
else:
    res = pd.DataFrame(rows)
    res.to_csv(CHANNELS, index=False)

# %%
print(res.groupby("area")[["dfa", "fei"]].describe().round(3).T)
critical = res[res.dfa > 0.6]
excluded = (1 - res.assign(ok=res.dfa > 0.6).groupby("area").ok.mean()).round(3)
print("fraction of channels excluded (DFA <= 0.6):\n", excluded)
s_fei, b_fei = summarize(critical, value="fei")
d_fei = decide(s_fei, b_fei, highest=True)
print("fE/I (check):\n", s_fei.round(3), d_fei["answer"])
print(compare_groups(b_fei).round(3))

# %% Main: aperiodic slope 30–50 Hz (log-log linear fit, Gao 2017); E/I high = flatter = less negative slope
slope_rows = []
for i in LFP_MICE:
    m = load_mouse(i, lfp="clean")
    p = mouse_psds(m)
    f = p["freqs"]
    sel = (f >= 30) & (f <= 50) & ~near_line(f, m.line_freqs)  # notched mains bins (50 Hz) left out
    for a in AREAS:
        if f"psd_{a}" not in p:
            continue
        for ch, spec in enumerate(p[f"psd_{a}"]):
            slope = np.polyfit(np.log10(f[sel]), np.log10(spec[sel]), 1)[0]
            slope_rows.append({"mouse": i, "area": a, "channel": ch, "slope": slope})
slopes = pd.DataFrame(slope_rows)
slopes.to_csv("results/q09_slopes.csv", index=False)
summary, boots = summarize(slopes, value="slope")
decision = decide(summary, boots, highest=True)  # highest (least negative) slope = flattest = most excitation
print("1/f slope 30-50 Hz (main):\n", summary.round(3))
print(compare_groups(boots).round(3))
print(decision)

# %%
fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
for a in AREAS:
    r = res[res.area == a]
    axes[0].hist(r.dfa, bins=30, alpha=0.5, label=f"Area {a}")
    axes[1].hist(r[r.dfa > 0.6].fei, bins=30, alpha=0.5, label=f"Area {a}")
    axes[2].hist(slopes[slopes.area == a].slope, bins=30, alpha=0.5, label=f"Area {a}")
axes[0].axvline(0.6, color="k", ls="--")
axes[0].set(xlabel="DFA exponent (4–10 Hz envelope)", ylabel="channels")
axes[1].axvline(1, color="k", ls="--")
axes[1].set(xlabel="fE/I (channels with DFA > 0.6)")
axes[2].set(xlabel="aperiodic slope 30–50 Hz")
for ax in axes:
    ax.legend(fontsize=8)
save_figure(fig, "q09_fei_dfa_slope")

# %%
fei_rank = " > ".join(f"area {int(a)} ({v:.2f})" for a, v in s_fei.sort_values("mean", ascending=False)[["area", "mean"]].itertuples(index=False))
method = (
    "Aperiodic (1/f) slope of the LFP power spectrum as an E/I proxy (Gao et al. 2017: more excitation -> flatter "
    "spectrum): Welch PSD over the whole recording (2 s Hann windows, median), linear fit of log10 power vs "
    "log10 frequency at 30-50 Hz per channel (bins within 2 Hz of a notched mains peak left out); mean of mouse means, hierarchical bootstrap 95% CI (mice, "
    "channels). Highest = least negative slope. Check: functional E/I (fE/I, Bruining et al. 2020) on the 4-10 Hz "
    "amplitude envelope, 5 s windows, channels with DFA exponent > 0.6 only. fE/I requires long-range temporal "
    f"correlations; here the envelopes sit at the DFA threshold (median DFA {res.dfa.median():.2f}), so "
    f"{100 * (res.dfa <= 0.6).mean():.0f}% of channels were excluded; fE/I ranked {fei_rank} ({d_fei['answer']}). "
    + CLEAN_METHOD
)
save_result(
    9,
    summary,
    decision,
    units="aperiodic slope 30-50 Hz (log-log; flatter = more excitation)",
    method=method,
    checks={
        "fei_answer": d_fei["answer"],
        "fei_means": dict(zip(s_fei.area.astype(int), s_fei["mean"].round(3))),
        "fei_ci": {int(r.area): [round(r.ci_low, 3), round(r.ci_high, 3)] for r in s_fei.itertuples()},
        "fraction_channels_excluded_dfa": excluded.to_dict(),
        "median_dfa_by_area": res.groupby("area").dfa.median().round(3).to_dict(),
        "pairwise": compare_groups(boots).round(4).to_dict("records"),
        "fei_pairwise": compare_groups(b_fei).round(4).to_dict("records"),
    },
)
