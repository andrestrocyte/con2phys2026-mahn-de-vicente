# %% [markdown]
# # Q8 — In which brain area are spikes most strongly phase-locked to its own LFP (4–10 Hz)?
# Decisions: PPC (Vinck 2010) per unit; reference = the area's channel with the highest
# 4–10 Hz power (from the Q2 PSD cache); zero-phase FIR band-pass + Hilbert; whole recording.
# Provisional: units need >= 50 spikes (QUESTIONS.md).

# Units (decision 2026-11-10): only 'good' units (Hill contamination <= 0.1, present in >= 90% of
# minutes) without duplicates (cross-correlogram test), via con2phys.quality.analysis_units.
# Clean LFP (decision 2026-11-10, con2phys.lfp_clean): mouse 2 and area 1 of mouse 13 excluded,
# channels flagged by the LFP screen removed, each mouse's mains peaks notched.
# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from con2phys.quality import keep_ids
from con2phys.io import AREAS, MICE, load_mouse
from con2phys.lfp_clean import CLEAN_METHOD, LFP_MICE
from con2phys.lfp import band_power, mouse_psds
from con2phys.phase import band_phase, ppc, spike_phases
from con2phys.report import save_figure, save_result
from con2phys.stats import compare_groups, decide, summarize

BAND = (4, 10)
MIN_SPIKES = 50

# %%
rows, ref_channels = [], []
for i in LFP_MICE:
    m = load_mouse(i, lfp="clean")
    p = mouse_psds(m)
    spikes = m.spikes_by_unit()
    keep = keep_ids(i)
    for a in m.lfp:
        ch = int(np.argmax(band_power(p["freqs"], p[f"psd_{a}"], *BAND)))
        ref_channels.append({"mouse": i, "area": a, "channel": ch, "n_channels": m.lfp[a].shape[0]})
        phase = band_phase(m.lfp[a][ch], BAND)
        for cid in [u for u in m.units.cluster_id[m.units.area == a] if u in keep]:
            ph = spike_phases(spikes[cid], phase)
            rows.append(
                {
                    "mouse": i,
                    "area": a,
                    "cluster_id": cid,
                    "n_spikes": len(ph),
                    "ppc": ppc(ph) if len(ph) >= MIN_SPIKES else np.nan,
                    "pref_phase": np.angle(np.exp(1j * ph).mean()) if len(ph) else np.nan,
                }
            )
    print("mouse", i, flush=True)
res = pd.DataFrame(rows)
res.to_csv("results/q08_units.csv", index=False)
print(pd.DataFrame(ref_channels).groupby("area").channel.describe())
print("units excluded (< 50 spikes):", res.ppc.isna().sum())

# %%
summary, boots = summarize(res, value="ppc")
decision = decide(summary, boots, highest=True)
print(summary.round(4))
print(compare_groups(boots).round(4))
print(decision)

# %% Check: fraction of units with PPC clearly above 0 (Rayleigh-like z = N * PPC + 1 > ~3 is rough; use PPC > 0.005)
res["locked"] = 100 * (res.ppc > 0.005).astype(float)
summary_f, boots_f = summarize(res.dropna(subset=["ppc"]), value="locked")
print("% units with PPC > 0.005:\n", summary_f.round(1))

# %%
fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
for a in AREAS:
    r = res[(res.area == a) & res.ppc.notna()]
    axes[0].hist(np.log10(r.ppc.clip(lower=1e-5)), bins=40, alpha=0.5, label=f"Area {a}")
    axes[1].hist(r.pref_phase[r.ppc > 0.005], bins=24, alpha=0.5, label=f"Area {a}")
axes[0].set(xlabel="log10 PPC (clipped at 1e-5)", ylabel="units")
axes[1].set(xlabel="preferred phase (rad; 0 = peak)", title="units with PPC > 0.005")
axes[0].legend()
save_figure(fig, "q08_ppc")

# %%
method = (
    "Per mouse and area, reference LFP = channel with the highest 4–10 Hz Welch power. "
    "4–10 Hz zero-phase FIR band-pass (3 cycles of 4 Hz) + Hilbert phase over the whole recording; "
    "phase at each spike; pairwise phase consistency (PPC, Vinck et al. 2010, unbiased by spike count) "
    "per unit with >= 50 spikes. Mean of mouse means, hierarchical bootstrap 95% CI (mice, units). " + CLEAN_METHOD
)
save_result(
    8,
    summary,
    decision,
    units="PPC (dimensionless)",
    method=method,
    checks={
        "units_excluded_lt50_spikes": int(res.ppc.isna().sum()),
        "pct_units_ppc_gt_0.005": dict(zip(summary_f.area.astype(int), summary_f["mean"].round(1))),
        "pairwise": compare_groups(boots).round(5).to_dict("records"),
    },
)
