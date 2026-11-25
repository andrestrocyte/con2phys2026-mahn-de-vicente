# %% [markdown]
# # LFP power heatmaps (overview for Q2, Q3, Q8, Q9)
# 1. Channel x frequency: whole-recording Welch PSD (cache from Q2) of every channel, channels
#    ordered deep -> superficial within each area, per mouse. Shown as log10 power and as power
#    relative to the mouse's mean over all channels (dB), which shows depth profiles per band.
# 2. Time x frequency around task events: Morlet power (5 cycles, 2–100 Hz) of the middle channel
#    of each area, -1 to +2 s around stimulus and outcome, in dB relative to the pre-stimulus
#    baseline (-0.5 to 0 s), averaged over trials, then over mice. Trials with stim -> end > 3 s
#    excluded (as in Q15).

# %%
import matplotlib.pyplot as plt
import numpy as np

from con2phys.io import AREAS, LFP_FS, MICE, load_mouse
from con2phys.lfp import mouse_psds
from con2phys.report import save_figure
from con2phys.superlets import superlet_power

FMAX = 100
TF_FREQS = np.geomspace(2, 100, 36)
PRE, POST, BASE = 1.0, 2.0, (-0.5, 0.0)

# %% 1. Channel x frequency, per mouse
fig, axes = plt.subplots(3, 6, figsize=(18, 10), sharey=False)
fig_rel, axes_rel = plt.subplots(3, 6, figsize=(18, 10), sharey=False)
area_profiles = {a: [] for a in AREAS}
for ax, ax_rel, i in zip(axes.ravel(), axes_rel.ravel(), MICE):
    p = mouse_psds(load_mouse(i))
    f = p["freqs"]
    sel = (f >= 1) & (f <= FMAX)
    stack, bounds = [], [0]
    for a in AREAS:
        x = p[f"psd_{a}"][:, sel]
        stack.append(x)
        bounds.append(bounds[-1] + len(x))
        area_profiles[a].append(np.log10(x).mean(axis=0))
    psd = np.vstack(stack)
    logp = np.log10(psd)
    rel = 10 * (logp - logp.mean(axis=0, keepdims=True))
    extent = (f[sel][0], f[sel][-1], psd.shape[0], 0)
    ax.imshow(logp, aspect="auto", extent=extent, cmap="viridis", interpolation="nearest")
    ax_rel.imshow(rel, aspect="auto", extent=extent, cmap="RdBu_r", vmin=-10, vmax=10, interpolation="nearest")
    for axx in (ax, ax_rel):
        axx.set_xscale("log")
        for b in bounds[1:-1]:
            axx.axhline(b, color="w" if axx is ax else "k", lw=1)
        axx.set_yticks([(bounds[k] + bounds[k + 1]) / 2 for k in range(3)], [f"A{a}" for a in AREAS])
        axx.set_title(f"mouse {i}", fontsize=9)
        axx.tick_params(labelsize=7)
for axx in (*axes[-1], *axes_rel[-1]):
    axx.set_xlabel("Hz")
fig.suptitle("log10 PSD (µV²/Hz) per channel; within each area deep (top) -> superficial (bottom)")
fig_rel.suptitle("PSD relative to the mouse's mean over all channels (dB); within each area deep (top) -> superficial (bottom)")
fig.tight_layout()
fig_rel.tight_layout()
save_figure(fig, "lfp_heatmap_channels_log_power")
save_figure(fig_rel, "lfp_heatmap_channels_relative")

# %% 2. Event-aligned time x frequency per area
n_pre, n_post = int(PRE * LFP_FS), int(POST * LFP_FS)
pad = int(1.0 * LFP_FS)
t_axis = np.arange(-n_pre, n_post) / LFP_FS
base = (t_axis >= BASE[0]) & (t_axis < BASE[1])
tf = {(ev, a): [] for ev in ("stim_start", "outcome") for a in AREAS}
for i in MICE:
    m = load_mouse(i)
    t = m.valid_trials
    t = t[(t.trial_end - t.stim_start) <= 3.0]
    for a in AREAS:
        ch = m.lfp[a].shape[0] // 2
        x_all = m.lfp[a][ch]
        stim_idx = np.round(t.stim_start.to_numpy() * LFP_FS).astype(int)
        for ev in ("stim_start", "outcome"):
            idx = np.round(t[ev].to_numpy() * LFP_FS).astype(int)
            ok = (idx - n_pre - pad >= 0) & (idx + n_post + pad < len(x_all))
            pw = []
            for k, s0 in zip(idx[ok], stim_idx[ok]):
                seg = np.asarray(x_all[k - n_pre - pad:k + n_post + pad], dtype=float) * 1e6
                pw.append(superlet_power(seg - seg.mean(), TF_FREQS, LFP_FS, c1=5, order=1)[:, pad:-pad])
            pw = np.mean(pw, axis=0)
            # baseline from the pre-stimulus window of the stimulus-aligned average
            if ev == "stim_start":
                b = pw[:, base].mean(axis=1, keepdims=True)
            tf[(ev, a)].append(10 * np.log10(pw / b))
    print("mouse", i, flush=True)

fig, axes = plt.subplots(2, 3, figsize=(15, 7), sharex=True, sharey=True)
for r, ev in enumerate(("stim_start", "outcome")):
    for c, a in enumerate(AREAS):
        mean = np.mean(tf[(ev, a)], axis=0)
        im = axes[r, c].pcolormesh(t_axis, TF_FREQS, mean, cmap="RdBu_r", vmin=-3, vmax=3, shading="auto")
        axes[r, c].axvline(0, color="k", lw=0.8)
        axes[r, c].set(yscale="log", title=f"Area {a}, aligned to {ev.replace('_', ' ')}")
for ax in axes[:, 0]:
    ax.set_ylabel("Hz")
for ax in axes[-1]:
    ax.set_xlabel("time from event (s)")
fig.colorbar(im, ax=axes, label="dB vs pre-stimulus baseline (-0.5 to 0 s)", shrink=0.8)
fig.suptitle("Event-aligned LFP power (middle channel of each area; mean over trials, then over 18 mice)")
save_figure(fig, "lfp_heatmap_event_aligned")

# %% Area-average spectra (mean over mice of the channel-mean log PSD), for reference
fig, ax = plt.subplots(figsize=(5, 3.5))
f_sel = mouse_psds(load_mouse(1))["freqs"]
f_sel = f_sel[(f_sel >= 1) & (f_sel <= FMAX)]
for a in AREAS:
    ax.plot(f_sel, np.mean(area_profiles[a], axis=0), label=f"Area {a}")
ax.set(xscale="log", xlabel="Hz", ylabel="log10 PSD (µV²/Hz)", title="mean over channels and mice")
ax.legend(frameon=False)
save_figure(fig, "lfp_area_spectra")
