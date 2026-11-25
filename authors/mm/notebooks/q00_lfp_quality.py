# %% [markdown]
# # LFP quality screen: bad channels, line noise, artefact epochs (exploratory)
# Requested 2026-11-10 after the channel x frequency heatmaps showed striped channels (mice 2, 16),
# single odd channels (e.g. mouse 13 area 1) and vertical stripes (narrow peaks) in most mice.
# 1. Channels, per mouse and area, each compared with its neighbours on the probe (so real depth
#    profiles are not flagged): (a) deviation of the log10 PSD (1-140 Hz; above ~150 Hz the anti-aliasing roll-off dominates) from the neighbour
#    median (probe ends: extrapolated neighbour trend), robust z within the mouse, iterated so a
#    bad channel does not taint its neighbours; (b) correlation with the neighbour median on 300 s
#    from the middle of the recording, robust z (low tail); (c) alternation of even / odd channels.
#    Thresholds: (a) z > 5 within the mouse and area, or z > 5 pooled over all mice (per area);
#    (b) z < -5 pooled over all mice (per area), so a recording that is bad throughout is flagged.
# 2. Narrow spectral peaks (line noise) in the median PSD over all channels of each mouse,
#    >= 3 dB above the median within +-5 Hz.
# 3. Artefact epochs: 1 s epochs whose median-over-channels RMS is a robust outlier (z > 6).
# Nothing is excluded here; this only shows what is there.

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from con2phys.io import AREAS, LFP_FS, MICE, load_mouse
from con2phys.lfp import mouse_psds
from con2phys.lfp_quality import (artefact_epochs, epoch_rms, flag_channels, line_peaks, neighbour_correlation,
                                  parity_offset, robust_z)
from con2phys.report import save_figure

Z_PSD, Z_CORR, Z_EPOCH, CORR_S = 5.0, -5.0, 6.0, 300.0


def screen(i):
    m = load_mouse(i)
    p = mouse_psds(m)
    f = p["freqs"]
    sel = (f >= 1) & (f <= 140)
    rows, epochs = [], {}
    n = m.lfp[1].shape[1]
    c0 = max(0, n // 2 - int(CORR_S * LFP_FS / 2))
    for a in AREAS:
        logp = np.log10(p[f"psd_{a}"][:, sel])
        d, z, flag = flag_channels(logp, z_thresh=Z_PSD)
        x = np.asarray(m.lfp[a][:, c0:c0 + int(CORR_S * LFP_FS)], dtype=float)
        r = neighbour_correlation(x, exclude=np.flatnonzero(flag))
        rms = epoch_rms(m.lfp[a])
        bad_ep, z_ep = artefact_epochs(rms, Z_EPOCH)
        epochs[a] = z_ep
        par = parity_offset(logp)
        for ch in range(len(logp)):
            rows.append({"mouse": i, "area": a, "channel": ch, "n_channels": len(logp), "psd_dev": d[ch],
                         "psd_z": z[ch], "psd_flag": bool(flag[ch]), "neighbour_r": r[ch], "parity_offset": par,
                         "log10_power": float(logp[ch].mean())})
    med = np.median(np.vstack([p[f"psd_{a}"] for a in AREAS]), axis=0)
    peaks = [{"mouse": i, "freq_hz": fr, "db": db} for fr, db in line_peaks(f, med)]
    return rows, peaks, epochs


out = Parallel(n_jobs=6, verbose=5)(delayed(screen)(i) for i in MICE)
ch = pd.DataFrame([r for rows, _, _ in out for r in rows])
# pooled over all mice (per area), so a recording that is bad throughout is not hidden by its own
# spread: neighbour correlation (low tail) and neighbour PSD deviation (high tail)
ch["corr_z"] = ch.groupby("area").neighbour_r.transform(lambda v: robust_z(v.to_numpy()))
ch["psd_z_pooled"] = ch.groupby("area").psd_dev.transform(lambda v: robust_z(v.to_numpy()))
ch["corr_flag"] = ch.corr_z < Z_CORR
ch["psd_flag"] = ch.psd_flag | (ch.psd_z_pooled > Z_PSD)
ch["bad"] = ch.psd_flag | ch.corr_flag
ch.to_csv("results/lfp_channel_qc.csv", index=False)
peaks = pd.DataFrame([r for _, pk, _ in out for r in pk])
peaks.to_csv("results/lfp_line_noise.csv", index=False)
ep_rows = []
for i, (_, _, ep) in zip(MICE, out):
    for a, z in ep.items():
        bad = z > Z_EPOCH
        ep_rows.append({"mouse": i, "area": a, "n_epochs": len(z), "n_artefact": int(bad.sum()),
                        "pct_artefact": round(100 * bad.mean(), 2)})
eps = pd.DataFrame(ep_rows)
eps.to_csv("results/lfp_artefact_epochs.csv", index=False)

# %% Summaries
summ = ch.groupby(["mouse", "area"]).agg(n=("channel", "size"), psd_flag=("psd_flag", "sum"),
                                         corr_flag=("corr_flag", "sum"), bad=("bad", "sum"),
                                         median_r=("neighbour_r", "median"), median_psd_dev=("psd_dev", "median"),
                                         parity=("parity_offset", "first")).reset_index()
summ.to_csv("results/lfp_qc_summary.csv", index=False)
print(summ.to_string())
print("\nflagged channels:\n", ch[ch.bad][["mouse", "area", "channel", "psd_dev", "psd_z", "neighbour_r", "corr_z"]].round(3).to_string())
print("\nline-noise peaks (>= 3 dB):\n", peaks.round(1).groupby("mouse").apply(
    lambda d: ", ".join(f"{r.freq_hz:g} Hz ({r.db:.0f} dB)" for r in d.itertuples()), include_groups=False).to_string())
print("\nartefact epochs:\n", eps.pivot(index="mouse", columns="area", values="pct_artefact").to_string())

# %% Figure 1: relative channel x frequency heatmaps with flagged channels marked
fig, axes = plt.subplots(3, 6, figsize=(18, 10))
for ax, i in zip(axes.ravel(), MICE):
    p = mouse_psds(load_mouse(i))
    f = p["freqs"]
    sel = (f >= 1) & (f <= 140)
    logp = np.log10(np.vstack([p[f"psd_{a}"][:, sel] for a in AREAS]))
    rel = 10 * (logp - logp.mean(axis=0, keepdims=True))
    ax.imshow(rel, aspect="auto", extent=(f[sel][0], f[sel][-1], len(rel), 0), cmap="RdBu_r", vmin=-10, vmax=10,
              interpolation="nearest")
    d = ch[ch.mouse == i].reset_index(drop=True)
    for k, r in d.iterrows():
        if r.psd_flag:
            ax.plot(1.0, k + 0.5, ">", color="k", ms=5, clip_on=False, transform=ax.get_yaxis_transform())
        if r.corr_flag:
            ax.plot(1.04, k + 0.5, ">", color="m", ms=5, clip_on=False, transform=ax.get_yaxis_transform())
    bounds = np.cumsum(d.groupby("area").size().to_numpy())
    for b in bounds[:-1]:
        ax.axhline(b, color="k", lw=1)
    ax.set_xscale("log")
    nb = int(d.bad.sum())
    ax.set_title(f"mouse {i}: {nb} flagged", fontsize=9)
    ax.set_yticks([(np.r_[0, bounds][k] + bounds[k]) / 2 for k in range(3)], [f"A{a}" for a in AREAS])
    ax.tick_params(labelsize=7)
fig.suptitle("PSD relative to the mouse mean (dB, 1-140 Hz); black > = PSD deviates from neighbours, "
             "magenta > = low correlation with neighbours (robust z beyond 5)")
fig.tight_layout()
save_figure(fig, "lfp_qc_channels")

# %% Figure 2: line-noise peaks, mouse x frequency
fig, ax = plt.subplots(figsize=(12, 4.5))
for r in peaks.itertuples():
    ax.scatter(r.freq_hz, r.mouse, s=8 * min(r.db, 30), c="C3", alpha=0.7)
    ax.annotate(f"{r.freq_hz:g}", (r.freq_hz, r.mouse), fontsize=6, xytext=(3, 3), textcoords="offset points")
ax.set(xlabel="Hz", ylabel="mouse", yticks=list(MICE), xlim=(10, 245),
       title="narrow spectral peaks in the median PSD (>= 3 dB above +-5 Hz; marker size ~ dB)")
ax.invert_yaxis()
save_figure(fig, "lfp_qc_line_noise")

# %% Figure 3: artefact epochs over time
fig, axes = plt.subplots(6, 3, figsize=(15, 12), sharey=True)
for ax, i, (_, _, ep) in zip(axes.ravel(), MICE, out):
    for a, z in ep.items():
        ax.plot(np.arange(len(z)) / 60, z, lw=0.5, label=f"A{a}")
    ax.axhline(Z_EPOCH, color="k", ls="--", lw=0.8)
    ax.set_title(f"mouse {i}", fontsize=9)
    ax.set_ylim(-6, 30)
axes[0, 0].legend(fontsize=7, frameon=False)
for ax in axes[-1]:
    ax.set_xlabel("min")
fig.suptitle("robust z of median-over-channels log RMS per 1 s epoch (dashed: z = 6)")
fig.tight_layout()
save_figure(fig, "lfp_qc_artefacts")
