# %% [markdown]
# # Q6 — Which brain area pair has the strongest directed functional connectivity?
# Offered: 1 => 2, 3 => 2, 3 => 1.
# Decisions: time-reversed multivariate spectral Granger causality (TRGC, Winkler et al. 2016),
# 1–100 Hz, whole recording. Decision 2026-11-10 (user): the main measure is the net TRGC
# (A->B minus B->A, Winkler et al. 2016 / mne-connectivity convention); one-way TRGC and plain GC
# are reported as checks.
# Implementation (provisional, QUESTIONS.md): each area reduced to its top 10 principal
# components; 5 s Hann epochs (mne needs >= 5 cycles at 1 Hz); 40 lags (80 ms);
# TRGC = gc - gc_tr (mne's gc_tr is GC of the reversed data).
# Clean LFP (decision 2026-11-10, con2phys.lfp_clean): mouse 2 and area 1 of mouse 13 excluded,
# channels flagged by the LFP screen removed, each mouse's mains peaks notched.
# Check (decision 2026-11-10): net TRGC per band (theta 4-10, beta 13-30, gamma 30-80 Hz) from the
# same spectral estimate; the main answer stays the 1-100 Hz mean.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from con2phys.connectivity import trgc_between
from joblib import Parallel, delayed

from con2phys.io import load_mouse
from con2phys.lfp_clean import CLEAN_METHOD, LFP_MICE
from con2phys.report import save_figure, save_result
from con2phys.stats import compare_groups, decide, summarize

OFFERED = [(1, 2), (3, 2), (3, 1)]
ALL = OFFERED + [(b, a) for a, b in OFFERED]
LABEL = {d: f"{d[0]}=>{d[1]}" for d in ALL}
BANDS = {"theta": (4, 10), "beta": (13, 30), "gamma": (30, 80)}

# %% (per-mouse values cached in results/q06_per_mouse.csv; delete it to recompute, ~6 h)
from pathlib import Path

PER_MOUSE = Path("results/q06_per_mouse_clean.csv")


def one_mouse(i):
    m = load_mouse(i, lfp="clean")
    dirs = [d for d in ALL if d[0] in m.lfp and d[1] in m.lfp]
    trgc, gc, band = trgc_between(m.lfp, dirs, rank=10, bands=BANDS)
    print("mouse", i, {LABEL[d]: round(trgc[d], 4) for d in OFFERED if d in trgc}, flush=True)
    return [{"mouse": i, "direction": LABEL[d], "trgc": trgc[d], "gc": gc[d],
             **{f"trgc_{b}": band[d][b] for b in BANDS}} for d in dirs]


if PER_MOUSE.exists():
    res = pd.read_csv(PER_MOUSE)
else:
    res = pd.DataFrame([r for rows in Parallel(n_jobs=4, verbose=5)(delayed(one_mouse)(i) for i in LFP_MICE) for r in rows])
    res.to_csv(PER_MOUSE, index=False)

# %%
offered = res[res.direction.isin([LABEL[d] for d in OFFERED])]
s_one, b_one = summarize(offered, value="trgc", by="direction")
d_one = decide(s_one, b_one, by="direction", highest=True)
print("one-way TRGC:\n", s_one.round(4), d_one["answer"])

# %% Net direction: A->B minus B->A per mouse
def net_of(col):
    wide = res.pivot(index="mouse", columns="direction", values=col)
    return pd.concat(
        [pd.DataFrame({"mouse": wide.index, "direction": LABEL[d], "net": wide[LABEL[d]] - wide[LABEL[(d[1], d[0])]]})
         for d in OFFERED if LABEL[d] in wide],
        ignore_index=True,
    ).dropna()


net = net_of("trgc")
net.to_csv("results/q06_net_per_mouse.csv", index=False)
summary, boots = summarize(net, value="net", by="direction")
decision = decide(summary, boots, by="direction", highest=True)
print("net TRGC (main):\n", summary.round(4))
print(compare_groups(boots).round(4))
print(decision)
s_gc, b_gc = summarize(offered, value="gc", by="direction")
print("plain GC:\n", s_gc.round(4), decide(s_gc, b_gc, by="direction")["answer"])
band_checks = {}
for b in BANDS:
    s_b, b_b = summarize(net_of(f"trgc_{b}"), value="net", by="direction")
    d_b = decide(s_b, b_b, by="direction", highest=True)
    band_checks[b] = {"answer": d_b["answer"], "means": dict(zip(s_b.direction, s_b["mean"].round(4))),
                      "ci": {r.direction: [round(r.ci_low, 4), round(r.ci_high, 4)] for r in s_b.itertuples()}}
    print(f"net TRGC {b} {BANDS[b]}:\n", s_b.round(4), d_b["answer"])

# %%
fig, ax = plt.subplots(figsize=(6, 3.5))
for k, d in enumerate(ALL):
    v = res[res.direction == LABEL[d]].trgc
    ax.scatter(np.full(len(v), k) + np.random.default_rng(k).uniform(-0.15, 0.15, len(v)), v, s=12)
ax.axhline(0, color="k", lw=0.8)
ax.set(xticks=range(len(ALL)), xticklabels=[LABEL[d] for d in ALL], ylabel="one-way TRGC (1–100 Hz mean)", title="per mouse; first three are the offered options")
save_figure(fig, "q06_trgc")

fig, ax = plt.subplots(figsize=(4.5, 3.5))
for k, d in enumerate(OFFERED):
    v = net[net.direction == LABEL[d]].net
    ax.scatter(np.full(len(v), k) + np.random.default_rng(k).uniform(-0.15, 0.15, len(v)), v, s=12)
    ax.plot([k - 0.25, k + 0.25], [v.mean()] * 2, color="k")
ax.axhline(0, color="k", lw=0.8)
ax.set(xticks=range(len(OFFERED)), xticklabels=[LABEL[d] for d in OFFERED], ylabel="net TRGC (A->B minus B->A)", title="net TRGC per mouse (main)")
save_figure(fig, "q06_net_trgc")

# %%
method = (
    "LFP of each area reduced to its top 10 principal components (whole-recording covariance). Multivariate "
    "spectral Granger causality between areas (mne-connectivity, 5 s Hann epochs, whole recording, 40 lags = "
    "80 ms), averaged over 1-100 Hz. Net time-reversed GC (Winkler et al. 2016): [GC(A->B) - GC(B->A)] minus the "
    "same on time-reversed data. Time reversal removes the contribution of zero-lag mixing (shared reference, "
    "volume conduction), which is symmetric in time, and the net difference removes direction-unspecific bias. "
    "Positive = A drives B. One value per mouse and direction; mean over mice, bootstrap 95% CI over mice. "
    "Checks: one-way TRGC (GC minus GC of reversed data; negative in nearly all directions, so not interpretable "
    f"on its own: {d_one['answer']}), plain GC, and net TRGC per band (theta 4-10, beta 13-30, gamma 30-80 Hz). "
    + CLEAN_METHOD
)
save_result(
    6,
    summary,
    decision,
    units="net TRGC (dimensionless, 1–100 Hz mean)",
    method=method,
    by="direction",
    checks={
        "one_way_trgc_answer": d_one["answer"],
        "one_way_trgc_means": dict(zip(s_one.direction, s_one["mean"].round(4))),
        "reverse_directions_trgc": res[~res.direction.isin(offered.direction)].groupby("direction").trgc.mean().round(4).to_dict(),
        "plain_gc_answer": decide(s_gc, b_gc, by="direction")["answer"],
        "plain_gc_means": dict(zip(s_gc.direction, s_gc["mean"].round(4))),
        "net_trgc_per_band": band_checks,
        "pairwise": compare_groups(boots).round(5).to_dict("records"),
    },
)
