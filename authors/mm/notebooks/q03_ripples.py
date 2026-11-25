# %% [markdown]
# # Q3 — Which brain area (if any) has the highest density of ripples?
# Decisions: superlet detection of 150–200 Hz bursts on the channel with the highest
# 150–200 Hz power per mouse and area; validation by spectral peak and a concurrent sharp
# wave 100–200 µm away; **"Not enough data" if the preprocessing removed power above ~150 Hz**.
#
# Finding (Q2 spectra): the LFP was low-pass filtered around 100 Hz before release. Above
# ~150 Hz all three areas sit on the same flat noise floor, so the classic ripple band holds no
# neural signal.
# Decision 2026-11-10 (user): answer from the same detector run in the attenuated 110–140 Hz band
# (power whitened per frequency, narrowband test against 70–90 Hz, sharp-wave validation) and
# describe the filtering problem in the answer. The 150–200 Hz gate is kept as a check.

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
from con2phys.ripples import coincident_in_all_areas, detect_ripples, sharp_wave_z
from con2phys.stats import compare_groups, decide, summarize

SW_Z = 3.0

# %% Gate: is there neural signal at 150–200 Hz?
rows = []
for i in LFP_MICE:
    p = mouse_psds(load_mouse(i, lfp="clean"))
    f = p["freqs"]
    for a in AREAS:
        if f"psd_{a}" not in p:
            continue
        for ch, spec in enumerate(p[f"psd_{a}"]):
            rows.append(
                {
                    "mouse": i,
                    "area": a,
                    "channel": ch,
                    "psd_150_200": spec[(f >= 150) & (f <= 200)].mean(),
                    "psd_60_90": spec[(f >= 60) & (f <= 90)].mean(),
                    "psd_100_130": spec[(f >= 100) & (f <= 130)].mean(),
                }
            )
gate = pd.DataFrame(rows)
by_area = gate.groupby("area")[["psd_60_90", "psd_100_130", "psd_150_200"]].median()
print(by_area)
spread_high = by_area.psd_150_200.max() / by_area.psd_150_200.min()
spread_mid = by_area.psd_60_90.max() / by_area.psd_60_90.min()
print(f"area spread (max/min): 60-90 Hz {spread_mid:.1f}x, 150-200 Hz {spread_high:.2f}x")
no_signal = spread_high < 1.5 and spread_mid > 3
print("150-200 Hz gate: no neural signal =", no_signal)

# %% Main: detector in the attenuated 110–140 Hz band (events cached in cache/; delete to recompute)
from pathlib import Path

EVENTS = Path("cache/q03_events_110_140_clean.csv")
events, rates = [], []
for i in (LFP_MICE if not EVENTS.exists() else []):
    m = load_mouse(i, lfp="clean")
    p = mouse_psds(m)
    per_area = {}
    for a in m.lfp:
        ch = int(np.argmax(band_power(p["freqs"], p[f"psd_{a}"], 110, 140)))
        ev = detect_ripples(
            np.asarray(m.lfp[a][ch], dtype=float),
            ripple_freqs=np.arange(110.0, 141.0, 10.0),
            low_freqs=np.array([70.0, 80.0, 90.0]),
            whiten=True,
        )
        ev["sw_z"] = sharp_wave_z(m.lfp[a], ch, ev.peak_s.to_numpy()) if len(ev) else []
        per_area[a] = ev.assign(mouse=i, area=a, channel=ch)
    flags = coincident_in_all_areas({a: e.peak_s.to_numpy(dtype=float) for a, e in per_area.items()})
    for a, ev in per_area.items():
        ev["coincident_all"] = flags[a]
        ev["valid"] = ev.narrowband.astype(bool) & (ev.sw_z > SW_Z)
        events.append(ev)
        minutes = m.duration / 60
        rates.append({"mouse": i, "area": a, "candidates_per_min": len(ev) / minutes, "valid_per_min": ev.valid.sum() / minutes})
    print("mouse", i, flush=True)
if EVENTS.exists():
    events = pd.read_csv(EVENTS)
    for i in LFP_MICE:
        m = load_mouse(i, lfp="clean")
        minutes = m.duration / 60
        for a in m.lfp:
            ev = events[(events.mouse == i) & (events.area == a)]
            rates.append({"mouse": i, "area": a, "candidates_per_min": len(ev) / minutes, "valid_per_min": ev.valid.sum() / minutes})
else:
    events = pd.concat(events, ignore_index=True)
    events.to_csv(EVENTS, index=False)
rates = pd.DataFrame(rates)
rates.to_csv("results/q03_per_mouse.csv", index=False)
print(rates.groupby("area").mean(numeric_only=True).round(3))
summary, boots = summarize(rates, value="valid_per_min")
decision = decide(summary, boots, highest=True)
print("110-140 Hz events:", summary.round(3), decision)
print(compare_groups(boots).round(4))
s_cand, b_cand = summarize(rates, value="candidates_per_min")
d_cand = decide(s_cand, b_cand, highest=True)
v = events[events.valid.astype(bool)]
coinc = v.groupby("area").coincident_all.mean().round(3).to_dict()
print("candidates (no validation):", s_cand.round(3), d_cand["answer"], "| valid events coincident in all areas:", coinc)

# %%
fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
for a in AREAS:
    g = gate[gate.area == a]
    axes[0].hist(np.log10(g.psd_150_200), bins=30, alpha=0.5, label=f"Area {a}")
    axes[1].scatter(rates[rates.area == a].mouse, rates[rates.area == a].valid_per_min, s=15, label=f"Area {a}")
axes[0].set(xlabel="log10 mean PSD 150–200 Hz (µV²/Hz) per channel", ylabel="channels", title="same noise floor in all areas")
axes[1].set(xlabel="mouse", ylabel="valid events / min", title="110–140 Hz detector (answer)")
for ax in axes:
    ax.legend(fontsize=8)
save_figure(fig, "q03_ripple_band")

# %%
method = (
    "FILTERING PROBLEM: the provided LFP (500 Hz) was low-pass filtered near 100 Hz before release. Above ~150 Hz "
    "the Welch spectra are a flat noise floor identical in all three areas (median 150-200 Hz PSD differs only "
    f"{spread_high:.2f}x between areas vs {spread_mid:.0f}x at 60-90 Hz), so the classic 150-250 Hz ripple band "
    "cannot be analysed. We therefore detected ripple-like events in the attenuated but still neural 110-140 Hz "
    "band: superlet transform (Moca et al. 2021; c1 = 3, order 5) of the channel with the highest 110-140 Hz power "
    "per mouse and area, power whitened per frequency (z-score); candidate = mean 110-140 Hz power > 3 SD for >= "
    "15 ms; valid if narrowband (110-140 Hz power > 3x the 70-90 Hz power) and with a concurrent sharp wave "
    f"(low-pass LFP 100-200 um away, |z| > {SW_Z:g}). Density = valid events per minute over the whole recording. "
    "Mean of mouse means, bootstrap 95% CI over mice. " + CLEAN_METHOD + " The answer thus rests on fast ripple-band activity below "
    "the canonical ripple frequency and should be read with this caveat."
)
save_result(
    3,
    summary,
    decision,
    units="valid 110-140 Hz events per min",
    method=method,
    checks={
        "gate_150_200_no_neural_signal": bool(no_signal),
        "gate_median_psd_by_area": by_area.round(5).to_dict(),
        "gate_area_spread_60_90": round(float(spread_mid), 2),
        "gate_area_spread_150_200": round(float(spread_high), 3),
        "candidates_answer": d_cand["answer"],
        "candidates_per_min": dict(zip(s_cand.area.astype(int), s_cand["mean"].round(3))),
        "valid_coincident_all_areas_fraction": coinc,
        "pairwise": compare_groups(boots).round(5).to_dict("records"),
    },
)
