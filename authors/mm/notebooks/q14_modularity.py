# %% [markdown]
# # Q14 — In which brain area is modularity the lowest (entire recording)?
# Decisions: units as nodes, spike-count correlations (100 ms, 10 s drift removed, as Q4) as
# edges, whole recording; signed modularity Q* (Rubinov & Sporns 2011).
# Decision 2026-11-10 (user, after the N = 10 null simulation showed that Q* there is mostly a
# size effect and tracks shared positive correlation): ALL analysis units of an area form one
# network (areas with < 10 units skipped); Q* maximized by generalized Louvain (best of 50 random
# node orders); null = Hirschberger-Qi-Steuer random correlation matrices with the same mean and
# variance of the correlations (Zalesky et al. 2012), same size, 20 per network; measure =
# Q* - mean null Q*. Checks: raw Q*; the earlier N = 10 exact-Q* / circular-shift result
# (results/q14_per_mouse_n10.csv).
# Units (decision 2026-11-10): only 'good' units without duplicates (con2phys.quality.analysis_units).

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from con2phys.correlations import binned_counts, remove_drift
from con2phys.io import AREAS, MICE, load_mouse
from con2phys.population import hqs_null, louvain_signed
from con2phys.quality import keep_ids
from con2phys.report import save_figure, save_result
from con2phys.stats import compare_groups, decide, summarize

MIN_UNITS, N_RUNS, N_NULL, N_RUNS_NULL, BIN = 10, 50, 20, 20, 0.1


def one_mouse(i):
    m = load_mouse(i)
    spikes = m.spikes_by_unit()
    keep = keep_ids(i)
    rows = []
    for a in AREAS:
        ids = [u for u in m.units.cluster_id[m.units.area == a] if u in keep]
        if len(ids) < MIN_UNITS:
            continue
        resid = remove_drift(binned_counts(spikes, ids, m.duration, BIN), BIN)
        resid = resid[resid.std(axis=1) > 0]
        c = np.corrcoef(resid)
        q, labels = louvain_signed(c, n_runs=N_RUNS, seed=i * 10 + a)
        q_null = [louvain_signed(hqs_null(c, seed=1000 * i + 100 * a + k), n_runs=N_RUNS_NULL, seed=k)[0]
                  for k in range(N_NULL)]
        off = c[~np.eye(len(c), dtype=bool)]
        rows.append({"mouse": i, "area": a, "n_units": len(c), "q": q, "q_null": float(np.mean(q_null)),
                     "q_minus_null": q - float(np.mean(q_null)), "n_modules": int(labels.max() + 1),
                     "mean_r": float(off.mean()), "sd_r": float(off.std())})
    print("mouse", i, flush=True)
    return rows


res = pd.DataFrame([r for rows in Parallel(n_jobs=6, verbose=5)(delayed(one_mouse)(i) for i in MICE) for r in rows])
res.to_csv("results/q14_per_mouse.csv", index=False)
print(res.groupby("area")[["n_units", "q", "q_null", "q_minus_null", "n_modules", "mean_r"]].mean().round(4))

# %%
summary, boots = summarize(res, value="q_minus_null")
decision = decide(summary, boots, highest=False)
print(summary.round(4))
print(compare_groups(boots).round(4))
print(decision)
s_raw, b_raw = summarize(res, value="q")
d_raw = decide(s_raw, b_raw, highest=False)
print("raw Q*:\n", s_raw.round(4), d_raw["answer"])
old = pd.read_csv("results/q14_per_mouse_n10.csv")
s_old, b_old = summarize(old, value="q_minus_null")
d_old = decide(s_old, b_old, highest=False)
print("N = 10, exact Q*, circular-shift null:\n", s_old.round(4), d_old["answer"])

# %%
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
for a in AREAS:
    r = res[res.area == a]
    axes[0].scatter(r.q_null, r.q, s=15, label=f"Area {a}")
    axes[1].scatter(r.n_units, r.q_minus_null, s=15, label=f"Area {a}")
lim = [res[["q", "q_null"]].min().min(), res[["q", "q_null"]].max().max()]
axes[0].plot(lim, lim, "k--", lw=0.8)
axes[0].set(xlabel="Q* of matched random networks (HQS)", ylabel="Q* observed", title="per mouse and area (all units)")
axes[1].axhline(0, color="k", lw=0.8)
axes[1].set(xlabel="units in the network", ylabel="Q* - null Q*", title="no size dependence expected")
axes[0].legend(fontsize=8)
save_figure(fig, "q14_modularity")

# %%
method = (
    "Per mouse and area, all well-isolated units without duplicates (areas with < 10 units skipped) form one network: "
    "Pearson correlations of 100 ms spike counts over the whole recording after subtracting a 10 s moving average. "
    f"Signed modularity Q* (Rubinov & Sporns 2011) maximized with generalized Louvain (best of {N_RUNS} random node "
    f"orders; matches the exact maximum on 10-node networks). Null: {N_NULL} random correlation matrices of the same "
    "size with the same mean and variance of the correlations (Hirschberger-Qi-Steuer, Zalesky et al. 2012), Q* "
    "maximized the same way; measure = Q* - mean null Q*, which removes the dependence of Q* on network size and on "
    "the overall correlation level. Mean over mice, bootstrap 95% CI over mice. Checks: raw Q*; the earlier "
    "estimate on random 10-unit networks (exact Q*, circular-shift null)."
)
save_result(
    14,
    summary,
    decision,
    units="Q* - null Q* (dimensionless)",
    method=method,
    checks={
        "raw_q_answer": d_raw["answer"],
        "raw_q_means": dict(zip(s_raw.area.astype(int), s_raw["mean"].round(4))),
        "null_q_means": res.groupby("area").q_null.mean().round(4).to_dict(),
        "n_units_mean": res.groupby("area").n_units.mean().round(1).to_dict(),
        "n10_exact_answer": d_old["answer"],
        "n10_exact_means": dict(zip(s_old.area.astype(int), s_old["mean"].round(4))),
        "pairwise": compare_groups(boots).round(5).to_dict("records"),
    },
)
