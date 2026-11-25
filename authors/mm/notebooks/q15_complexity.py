# %% [markdown]
# # Q15 — In which brain area is the neural signal most complex (stim -> trial end)?
# Decisions: LFP Lempel-Ziv complexity (Schartner et al. 2015): each channel's Hilbert amplitude
# binarized at its median, per trial over stim -> trial end, LZc of the channels x time matrix
# divided by the LZc of the same binary sequence shuffled, averaged over trials;
# 10 channels per area (repeated draws). Check: same on binary population spikes (N = 10 units).
# Provisional (QUESTIONS.md): Hilbert amplitude of the broadband (as provided) LFP computed per trial
# segment (padded by 1 s); trials with stim -> trial end > 3 s excluded (slow / disengaged responses;
# some last minutes); check: those trials cut at stim + 3 s instead; median threshold per channel within each trial; 10 channel draws; spikes in 5 ms bins.
# Clean LFP (decision 2026-11-10, con2phys.lfp_clean): mouse 2 and area 1 of mouse 13 excluded,
# channels flagged by the LFP screen removed, each mouse's mains peaks notched; mouse-areas with
# fewer than 10 clean channels (mouse 13 area 2: 5, mice 15 and 18 area 1: 9) use all their
# channels (decision 2026-11-10, user).

# %%
import pandas as pd
import matplotlib.pyplot as plt
from joblib import Parallel, delayed

from con2phys.complexity import mouse_lzc, mouse_lzc_channel
from con2phys.io import AREAS, MICE
from con2phys.lfp_clean import CLEAN_METHOD, LFP_MICE
from con2phys.report import save_figure, save_result
from con2phys.stats import compare_groups, decide, summarize

N_CH, N_DRAWS, N_UNITS, SPIKE_BIN, MAX_LEN, N_JOBS = 10, 10, 10, 0.005, 3.0, 9

# %%
# LFP part: one process per mouse (LZ76 cost grows ~quadratically with trial length; ~1.5 h),
# cached in results/q15_lfp_per_mouse.csv (delete to recompute). Spike part is fast and always rerun.
from pathlib import Path

LFP_CACHE = Path("results/q15_lfp_per_mouse_clean.csv")
CAP_CACHE = Path("results/q15_per_mouse_cap3s_clean.csv")
kw = dict(n_ch=N_CH, n_draws=N_DRAWS, n_units=N_UNITS, spike_bin=SPIKE_BIN, max_len_s=MAX_LEN, long_trials="exclude")
if LFP_CACHE.exists():
    res = pd.read_csv(LFP_CACHE)
else:
    out = Parallel(n_jobs=N_JOBS, verbose=10)(delayed(mouse_lzc)(i, parts=("lfp",), **kw) for i in LFP_MICE)
    res = pd.DataFrame([r for rows, _ in out for r in rows])
    res.to_csv(LFP_CACHE, index=False)
out_sp = Parallel(n_jobs=N_JOBS, verbose=5)(delayed(mouse_lzc)(i, parts=("spikes",), lfp="raw", **kw) for i in MICE)
res_sp = pd.DataFrame([r for _, rows in out_sp for r in rows])
res.merge(res_sp, how="left").to_csv("results/q15_per_mouse.csv", index=False)

# %%
summary, boots = summarize(res, value="lzc")
decision = decide(summary, boots, highest=True)
print(summary.round(4))
print(compare_groups(boots).round(4))
print(decision)
s_sp, b_sp = summarize(res_sp, value="lzc_spikes")
d_sp = decide(s_sp, b_sp, highest=True)
print("spikes:\n", s_sp.round(4), d_sp["answer"])
# check: long trials cut at stim + 3 s instead of excluded (computed earlier with long_trials="cap")
if CAP_CACHE.exists():
    cap = pd.read_csv(CAP_CACHE)
else:
    kw_cap = {**kw, "long_trials": "cap"}
    out_cap = Parallel(n_jobs=N_JOBS, verbose=10)(delayed(mouse_lzc)(i, parts=("lfp",), **kw_cap) for i in LFP_MICE)
    cap = pd.DataFrame([r for rows, _ in out_cap for r in rows])
    cap.to_csv(CAP_CACHE, index=False)
s_cap, b_cap = summarize(cap, value="lzc")
d_cap = decide(s_cap, b_cap, highest=True)
print("cap 3 s:\n", s_cap.round(4), d_cap["answer"])
# check (decision 2026-11-10): per-channel LZc (temporal complexity only, not lowered by redundancy
# between channels); cached in results/q15_channel_per_mouse.csv
CH_CACHE = Path("results/q15_channel_per_mouse_clean.csv")
if CH_CACHE.exists():
    res_ch = pd.read_csv(CH_CACHE)
else:
    res_ch = pd.DataFrame([r for rows in Parallel(n_jobs=N_JOBS, verbose=5)(delayed(mouse_lzc_channel)(i) for i in LFP_MICE)
                           for r in rows])
    res_ch.to_csv(CH_CACHE, index=False)
s_ch, b_ch = summarize(res_ch, value="lzc_channel")
d_ch = decide(s_ch, b_ch, highest=True)
print("per channel:", s_ch.round(4), d_ch["answer"], sep="\n")
print(compare_groups(b_ch).round(4))
trials_kept = res.groupby("mouse").n_trials.first()
print("trials kept per mouse:", trials_kept.to_dict())

# %%
fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
for ax, df, col, title in ((axes[0], res, "lzc", "LFP (10 channels)"), (axes[1], res_sp, "lzc_spikes", "spikes (10 units, 5 ms)")):
    wide = df.pivot(index="mouse", columns="area", values=col)
    for _, row in wide.iterrows():
        ax.plot(row.index, row.values, color="0.75", lw=0.8)
    ax.plot(wide.columns, wide.mean(), "ko-")
    ax.set(xticks=list(AREAS), xticklabels=[f"Area {a}" for a in AREAS], ylabel="LZc / shuffled LZc", title=title)
save_figure(fig, "q15_complexity")

# %%
method = (
    "Hilbert amplitude of each LFP channel, computed per trial on the stimulus -> trial-end segment "
    f"padded by 1 s; trials longer than {MAX_LEN:g} s (slow / disengaged responses: the stimulus -> outcome time "
    f"is long, outcome -> end is ~1-2 s in every trial) were excluded ({trials_kept.min()}-{trials_kept.max()} "
    "trials per mouse kept); the segment was binarized per channel at its median. Lempel-Ziv (LZ76) complexity of the channels x time "
    f"binary matrix (time-major, Schartner et al. 2015) for {N_DRAWS} random sets of {N_CH} channels, each divided by "
    "the LZc of the same symbols randomly shuffled; averaged over draws and trials. Mean over mice, bootstrap 95% CI "
    f"over mice. Checks: long trials cut at 3 s instead of excluded; per-channel LZc (each channel's binary "
    "sequence alone, up to 20 channels per area; not lowered by redundancy between channels); same on binary spike matrices of "
    f"{N_UNITS} well-isolated units (5 ms bins, duplicates removed)."
    + " " + CLEAN_METHOD
    + " Three mouse-areas with fewer than 10 clean channels (5, 9 and 9) used all their channels."
)
save_result(
    15,
    summary,
    decision,
    units="normalized LZc (LZc / shuffled LZc)",
    method=method,
    checks={
        "cap3s_answer": d_cap["answer"],
        "cap3s_means": dict(zip(s_cap.area.astype(int), s_cap["mean"].round(4))),
        "trials_kept_per_mouse": {int(k): int(v) for k, v in trials_kept.items()},
        "per_channel_answer": d_ch["answer"],
        "per_channel_means": dict(zip(s_ch.area.astype(int), s_ch["mean"].round(4))),
        "spikes_answer": d_sp["answer"],
        "spikes_means": dict(zip(s_sp.area.astype(int), s_sp["mean"].round(4))),
        "pairwise": compare_groups(boots).round(5).to_dict("records"),
    },
)
