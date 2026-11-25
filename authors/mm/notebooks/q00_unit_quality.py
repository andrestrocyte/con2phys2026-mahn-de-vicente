# %% [markdown]
# # Q0 — Sanity checks on the units
# Are the released units good single units? Refractory-period violations (ISI < 1.5 ms,
# Hill et al. 2011 contamination estimate), autocorrelograms, presence over the recording,
# rasters per mouse, and a test of what the highly correlated unit pairs are
# (same spikes detected twice -> drop one; one neuron split in two -> merge; two neurons -> keep).

# %%
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from con2phys.correlations import count_correlation_matrix
from con2phys.io import AREAS, MICE, load_mouse
from con2phys.quality import (autocorrelogram, crosscorrelogram, duplicate_groups, isi_violations, pair_verdict,
                              presence_ratio, refractory_dip, shared_spike_fraction)
from con2phys.report import RESULTS_DIR, save_figure

FP_MAX, PRESENCE_MIN, R_HIGH = 0.1, 0.9, 0.8
AREA_COLORS = {1: "tab:blue", 2: "tab:orange", 3: "tab:green"}

# %% Per-unit metrics, ACGs and high-correlation pairs
rows, acgs, pairs, ccgs = [], {}, [], {}
for i in MICE:
    m = load_mouse(i)
    spikes = m.spikes_by_unit()
    for k, (u, a) in enumerate(zip(m.units.cluster_id, m.units.area)):
        t = spikes.get(int(u), np.empty(0))
        frac, fp = isi_violations(t, m.duration)
        lags, acg = autocorrelogram(t)
        acgs[(i, int(u))] = acg
        rows.append({"mouse": i, "cluster_id": int(u), "area": int(a), "n_spikes": len(t),
                     "rate_hz": len(t) / m.duration, "isi_viol_frac": frac, "fp_hill": fp,
                     "refractory_dip": refractory_dip(lags, acg),
                     "presence_ratio": presence_ratio(t, m.duration)})
    corr, _ = count_correlation_matrix(m)
    ids, area = m.units.cluster_id.to_numpy(), m.units.area.to_numpy()
    wf = m.waveforms - np.median(m.waveforms[:, :20], axis=1, keepdims=True)
    # every pair is tested: duplicates can have count correlations well below 0.8
    for p, q in zip(*np.triu_indices(len(ids), k=1)):
        a_t, b_t = spikes[int(ids[p])], spikes[int(ids[q])]
        shared, offset = shared_spike_fraction(a_t, b_t)
        if shared < 0.05 and corr[p, q] <= 0.4:
            continue  # nothing to report
        merged = np.sort(np.concatenate([a_t, b_t]))
        va, vb, vm = (isi_violations(x, m.duration)[0] for x in (a_t, b_t, merged))
        clags, ccg = crosscorrelogram(a_t, b_t, window_s=0.02, bin_s=0.0002)
        ccgs[(i, int(ids[p]), int(ids[q]))] = ccg
        pairs.append({"mouse": i, "unit_a": int(ids[p]), "unit_b": int(ids[q]), "area_a": int(area[p]),
                      "area_b": int(area[q]), "r": float(corr[p, q]), "n_a": len(a_t), "n_b": len(b_t),
                      "shared_0.2ms": shared, "offset_ms": 1000 * offset, "isi_viol_a": va, "isi_viol_b": vb, "isi_viol_merged": vm,
                      "waveform_r": float(np.corrcoef(wf[p], wf[q])[0, 1]),
                      "verdict": pair_verdict(shared, vm, va, vb)})
    print("mouse", i, flush=True)
q = pd.DataFrame(rows)
q["good"] = (q.fp_hill <= FP_MAX) & (q.presence_ratio >= PRESENCE_MIN)
pr = pd.DataFrame(pairs)
q["duplicate_drop"] = False
for i, g in pr.groupby("mouse"):
    n_sp = dict(zip(q[q.mouse == i].cluster_id, q[q.mouse == i].n_spikes))
    q.loc[(q.mouse == i) & q.cluster_id.isin(duplicate_groups(g, n_sp)), "duplicate_drop"] = True
q.to_csv(RESULTS_DIR / "unit_quality.csv", index=False)
pr.to_csv(RESULTS_DIR / "unit_pairs_high_corr.csv", index=False)

# %% Summary per area
summary = q.groupby("area").agg(
    n_units=("cluster_id", "size"),
    median_rate_hz=("rate_hz", "median"),
    median_isi_viol_pct=("isi_viol_frac", lambda x: 100 * np.nanmedian(x)),
    pct_fp_over_10=("fp_hill", lambda x: 100 * np.mean(x > FP_MAX)),
    median_dip=("refractory_dip", "median"),
    pct_presence_under_90=("presence_ratio", lambda x: 100 * np.mean(x < PRESENCE_MIN)),
    pct_good=("good", lambda x: 100 * x.mean()),
    n_duplicate_drop=("duplicate_drop", "sum"),
).round(2)
print(summary)
print(pr.round(3).to_string())
print(pr.verdict.value_counts())
print(pd.crosstab(pd.cut(pr.r, [-1, 0.2, 0.4, 0.6, 0.8, 1]), pr.verdict))
with open(RESULTS_DIR / "unit_quality_summary.json", "w") as f:
    json.dump({"thresholds": {"fp_hill_max": FP_MAX, "presence_min": PRESENCE_MIN, "refractory_s": 0.0015},
               "per_area": summary.reset_index().to_dict("records"),
               "n_units": int(len(q)), "n_good": int(q.good.sum()),
               "pairs_reported": "shared >= 5% or r > 0.4", "n_duplicate_drop": int(q.duplicate_drop.sum()), "high_corr_pairs": pr.verdict.value_counts().to_dict(),
               "pairs_r_over_0.8": pr[pr.r > R_HIGH].verdict.value_counts().to_dict()}, f, indent=2)

# %% Figure: distributions
fig, axes = plt.subplots(1, 4, figsize=(15, 3.2))
for a in AREAS:
    d = q[q.area == a]
    kw = dict(histtype="step", color=AREA_COLORS[a], label=f"Area {a}", density=True)
    axes[0].hist(np.log10(d.rate_hz.clip(lower=1e-3)), bins=30, **kw)
    axes[1].hist(100 * d.isi_viol_frac, bins=np.linspace(0, 3, 31), **kw)
    axes[2].hist(d.refractory_dip.clip(upper=1.5), bins=np.linspace(0, 1.5, 31), **kw)
    axes[3].hist(d.presence_ratio, bins=np.linspace(0, 1, 21), **kw)
axes[0].set(xlabel="log10 firing rate (Hz)")
axes[1].set(xlabel="ISIs < 1.5 ms (%)")
axes[2].set(xlabel="ACG |lag| < 1.5 ms / ACG 10-50 ms")
axes[3].set(xlabel="presence ratio (1-min bins)")
axes[0].legend(frameon=False)
save_figure(fig, "q00_unit_quality")

# %% Figure: ACG gallery — per area, units at quantiles of the refractory dip
quantiles = [0.0, 0.25, 0.5, 0.75, 0.9, 0.97, 1.0]
fig, axes = plt.subplots(len(AREAS), len(quantiles), figsize=(15, 6), sharex=True)
for r, a in enumerate(AREAS):
    d = q[(q.area == a) & (q.n_spikes > 500)].sort_values("refractory_dip").reset_index(drop=True)
    for c, qq in enumerate(quantiles):
        row = d.iloc[int(round(qq * (len(d) - 1)))]
        ax = axes[r, c]
        ax.bar(lags * 1000, acgs[(row.mouse, row.cluster_id)], width=0.5, color=AREA_COLORS[a])
        ax.axvspan(-1.5, 1.5, color="0.9", zorder=-1)
        ax.set_title(f"A{a} m{row.mouse} u{row.cluster_id}\ndip {row.refractory_dip:.2f}, {row.rate_hz:.1f} Hz", fontsize=8)
        ax.tick_params(labelsize=7)
for ax in axes[-1]:
    ax.set_xlabel("lag (ms)")
fig.suptitle("Autocorrelograms at quantiles of the refractory dip (0 = clean, 1 = no refractory period)", fontsize=10)
fig.tight_layout()
save_figure(fig, "q00_acg_gallery")

# %% Figure: CCGs of the high-correlation pairs (r > 0.8 or duplicate)
show = pr[pr.verdict.isin(["duplicate", "partial", "split"])]
n = len(show)
cols = 6
fig, axes = plt.subplots(int(np.ceil(n / cols)), cols, figsize=(15, 2.2 * np.ceil(n / cols)), squeeze=False)
for ax, (_, p) in zip(axes.ravel(), show.iterrows()):
    ax.bar(clags * 1000, ccgs[(p.mouse, p.unit_a, p.unit_b)], width=0.2, color="0.3")
    ax.set_title(f"m{p.mouse} {p.unit_a}-{p.unit_b} (A{p.area_a}/A{p.area_b}) r={p.r:.2f}\n"
                 f"shared {100 * p['shared_0.2ms']:.0f}% at {p.offset_ms:+.2f} ms, {p.verdict}", fontsize=7)
    ax.tick_params(labelsize=6)
for ax in axes.ravel()[n:]:
    ax.axis("off")
fig.suptitle(f"Cross-correlograms (±20 ms, 0.2 ms bins) of all pairs classified duplicate / partial / split", fontsize=10)
fig.tight_layout()
save_figure(fig, "q00_high_corr_ccgs")

# %% Figure: rasters per mouse — 30 s of task (units sorted by area) and stimulus-aligned PSTH per area
for i in MICE:
    m = load_mouse(i)
    spikes = m.spikes_by_unit()
    t = m.valid_trials
    t0 = float(t.trial_start.iloc[len(t) // 2])
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(12, 7), height_ratios=[3, 1.2])
    y = 0
    for a in AREAS:
        for u in m.units.cluster_id[m.units.area == a]:
            s = spikes[int(u)]
            s = s[(s >= t0) & (s < t0 + 30)]
            ax.vlines(s - t0, y, y + 0.8, color=AREA_COLORS[a], lw=0.4)
            y += 1
    for col, c in (("stim_start", "k"), ("outcome", "r")):
        for x in t[col][(t[col] >= t0) & (t[col] < t0 + 30)]:
            ax.axvline(x - t0, color=c, lw=0.6, alpha=0.6)
    ax.set(xlim=(0, 30), ylim=(0, y), ylabel="unit (sorted by area)", xlabel="time (s)",
           title=f"Mouse {i}: 30 s of task (black = stimulus, red = outcome)")
    edges = np.arange(-1, 2.0001, 0.02)
    for a in AREAS:
        ids = m.units.cluster_id[m.units.area == a]
        if len(ids) == 0:
            continue
        allsp = np.concatenate([spikes[int(u)] for u in ids])
        allsp.sort()
        h = np.diff(np.searchsorted(allsp, t.stim_start.to_numpy()[:, None] + edges[None, :]), axis=1).sum(axis=0)
        ax2.plot(edges[:-1] + 0.01, h / (len(t) * len(ids) * 0.02), color=AREA_COLORS[a], label=f"Area {a} ({len(ids)})")
    ax2.axvline(0, color="k", lw=0.6)
    ax2.set(xlabel="time from stimulus (s)", ylabel="rate per unit (Hz)")
    ax2.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    save_figure(fig, f"rasters/mouse_{i:02d}")
