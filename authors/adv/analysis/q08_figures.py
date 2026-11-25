"""Reconstruct Q8 spike--LFP PPC and visualize its mouse, unit and depth evidence.

Only this figure script and output/q08-phase-locking are written. The original
questionnaire, results and retained source arrays are read without modification.
"""

import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle
from matplotlib.transforms import Bbox
import numpy as np
from scipy import signal

from fields import FS, filt
from ripple_plot_style import CNSPLOTS_COMMIT, cns_style
from summarize import ROOT, interval


OUT = ROOT / "output/q08-phase-locking"
EXAMPLES = (1, 9, 18)
COLORS = ("#3C5488", "#B54129", "#007563")
INK = "#223348"
SCALE = 1000
CONTRASTS = ((2, 1), (2, 0), (1, 0))


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def table(name, rows):
    path = OUT / f"{name}.csv"
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def export(fig, stem, tables, sources):
    outputs = {}
    for ext in ("png", "pdf", "svg"):
        path = OUT / f"{stem}.{ext}"
        fig.savefig(path, dpi=300, facecolor="white", transparent=False,
                    bbox_inches=Bbox.from_bounds(0, 0, *fig.get_size_inches()))
        outputs[path.name] = sha256(path)
    manifest = dict(
        size_inches=fig.get_size_inches().tolist(), style_commit=CNSPLOTS_COMMIT,
        script_sha256=sha256(Path(__file__)), inputs_sha256=sources,
        tables_sha256={p.name: sha256(p) for p in tables}, outputs_sha256=outputs,
        metric="1000 * (abs(sum(exp(1j * phase)))**2 - n) / (n * (n - 1))",
        population="18 mice; eligible units have >=50 spikes inside [1 s, T-1 s)",
        aggregation="Equal units within channel; equal three channel ranks within area; equal mice",
        phase_histograms="18 fixed 20-degree bins; one unit per area and mouse, nearest median middle-channel PPC; ties broken by cluster ID",
        examples_selected_by_mouse_id=list(EXAMPLES),
    )
    (OUT / f"{stem}_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    plt.close(fig)


def reconstruct():
    unit_rows, depth_rows, checks, hist_rows, representative_rows = [], [], [], [], []
    sources = {}
    values, depths = [], []
    for mouse in range(1, 19):
        record_path = ROOT / f"results/m{mouse:02d}.json"
        unit_path = ROOT / f"source/derived_inputs/m{mouse:02d}.npz"
        field_path = ROOT / f"source/derived_inputs/m{mouse:02d}_lfp.npz"
        record = json.loads(record_path.read_text())
        with np.load(unit_path) as z:
            area = z["brain_area"]
            clusters = z["cluster_id"]
            trains = np.split(z["spike_times"], z["spike_times_index"][:-1])
            duration = z["n_samples"].item() / FS
        assert mouse == record["meta"]["mouse"]
        np.testing.assert_allclose(duration, record["meta"]["T"])
        mouse_depths = np.empty((3, 3))
        with np.load(field_path) as lfp:
            for a in range(3):
                ids = np.flatnonzero(area == a + 1)
                indices = [np.rint(t[(t >= 1) & (t < duration - 1)] * FS).astype(int)
                           for t in (trains[i] for i in ids)]
                eligible = [k for k, ix in enumerate(indices) if len(ix) >= 50]
                assert eligible
                cell_values = np.empty((len(eligible), 3))
                for c in range(3):
                    analytic = signal.hilbert(filt(lfp[f"a{a+1}c{c}"], 4, 10))
                    phase = analytic / np.maximum(np.abs(analytic), np.finfo(np.float32).tiny)
                    for row, k in enumerate(eligible):
                        ix = indices[k]
                        n = len(ix)
                        v = phase[ix].sum(dtype=np.complex128)
                        ppc = (abs(v)**2 - n) / (n * (n - 1))
                        cell_values[row, c] = ppc
                        unit_rows.append(dict(mouse=mouse, area=a+1, cluster_id=int(clusters[ids[k]]),
                                              channel_rank=c, spikes_used=n, ppc_x1000=ppc*SCALE))
                    mouse_depths[a, c] = cell_values[:, c].mean() * SCALE
                    depth_rows.append(dict(mouse=mouse, area=a+1, channel_rank=c,
                                           eligible_units=len(eligible), released_units=len(ids),
                                           mean_ppc_x1000=mouse_depths[a, c]))
                    if c == 1 and mouse in EXAMPLES:
                        # Illustrative units are selected by a fixed, non-extreme rule.
                        med = np.median(cell_values[:, c])
                        chosen = min(range(len(eligible)), key=lambda k: (
                            abs(cell_values[k, c] - med), int(clusters[ids[eligible[k]]])))
                        k = eligible[chosen]
                        angles = np.angle(phase[indices[k]])
                        counts, edges = np.histogram(angles, np.linspace(-np.pi, np.pi, 19))
                        assert counts.sum() == len(angles)
                        base = dict(mouse=mouse, area=a+1, cluster_id=int(clusters[ids[k]]),
                                    spikes_used=len(angles), ppc_x1000=cell_values[chosen, c]*SCALE)
                        representative_rows.append(base)
                        for b, count in enumerate(counts):
                            hist_rows.append(dict(**base, bin_left_degrees=np.rad2deg(edges[b]),
                                                  bin_right_degrees=np.rad2deg(edges[b+1]),
                                                  spike_count=int(count), fraction=count/len(angles)))
                    del analytic, phase
        expected = np.asarray(record["diagnostics"]["depth_PPC"]) * SCALE
        np.testing.assert_allclose(mouse_depths, expected, rtol=1e-10, atol=1e-8)
        actual = mouse_depths.mean(1)
        np.testing.assert_allclose(actual, np.asarray(record["q"]["8"])*SCALE, rtol=1e-10, atol=1e-8)
        for a in range(3):
            for c in range(3):
                checks.append(dict(mouse=mouse, area=a+1, channel_rank=c,
                                   stored=expected[a, c], reconstructed=mouse_depths[a, c],
                                   absolute_difference=abs(expected[a, c]-mouse_depths[a, c])))
        values.append(actual)
        depths.append(mouse_depths)
        for path in (record_path, unit_path, field_path):
            sources[str(path.relative_to(ROOT))] = sha256(path)
        print(f"Reconstructed mouse {mouse:02d}", flush=True)
    for name in ("analysis/fields.py", "analysis/summarize.py", "analysis/ripple_plot_style.py",
                 "results/summary.json", "results/paired_contrasts.csv"):
        sources[name] = sha256(ROOT / name)
    paths = [table("unit_channel_ppc", unit_rows), table("mouse_channel_ppc", depth_rows),
             table("reconstruction_checks", checks), table("example_phase_histograms", hist_rows),
             table("representative_units", representative_rows)]
    return np.array(values), np.array(depths), unit_rows, hist_rows, representative_rows, paths, sources


def summarize(values, depths, unit_rows):
    q = json.loads((ROOT / "results/summary.json").read_text())["questions"][7]
    np.testing.assert_allclose(values, q["values"], rtol=1e-10, atol=1e-8)
    means, comparisons, unit_means = [], [], []
    for a in range(3):
        lo, hi = interval(values[:, a], 17008)
        np.testing.assert_allclose([values[:, a].mean(), lo, hi], [q["means"][a], *q["ci"][a]])
        means.append(dict(area=a+1, mice=18, mean=values[:, a].mean(), ci95_low=lo, ci95_high=hi))
    for a, b in CONTRASTS:
        d = values[:, a] - values[:, b]
        lo, hi = interval(d, 32008, 1-.05/3)
        comparisons.append(dict(first_area=a+1, second_area=b+1, mean_difference=d.mean(),
                                ci98_33_low=lo, ci98_33_high=hi, mice_first_higher=int((d>0).sum())))
    for a, row in zip((1, 0), comparisons[:2]):
        stored = next(c for c in q["contrasts"] if c["other"] == a)
        np.testing.assert_allclose([row["mean_difference"], row["ci98_33_low"], row["ci98_33_high"]],
                                   [stored["gap"], *stored["ci"]])
    grouped = {}
    for r in unit_rows:
        key = (r["mouse"], r["area"], r["cluster_id"])
        grouped.setdefault(key, []).append(r)
    for (mouse, area, cluster), rows in sorted(grouped.items()):
        assert len(rows) == 3 and len({r["spikes_used"] for r in rows}) == 1
        unit_means.append(dict(mouse=mouse, area=area, cluster_id=cluster,
                               spikes_used=rows[0]["spikes_used"],
                               mean_depth_ppc_x1000=np.mean([r["ppc_x1000"] for r in rows])))
    # Exact pairing, rather than independent regional uncertainty, determines Q8.
    assert (values[:, 2] > values[:, 1]).sum() == 18
    assert (values[:, 2] > values[:, 0]).sum() == 17
    depth_summaries = []
    for a in range(3):
        for c in range(3):
            lo, hi = interval(depths[:, a, c], 17008)
            depth_summaries.append(dict(area=a+1, channel_rank=c, mean=depths[:, a, c].mean(),
                                        ci95_low=lo, ci95_high=hi))
    summary = dict(eligible_units=len(unit_means), unit_counts_by_area=[sum(r["area"]==a for r in unit_means) for a in (1,2,3)],
                   cohort=means, paired_comparisons=comparisons, depth_summaries=depth_summaries,
                   leave_one_mouse_out_area3_leads=all(np.delete(values, k, 0).mean(0).argmax()==2 for k in range(18)),
                   units_ppc_range=[min(r["mean_depth_ppc_x1000"] for r in unit_means),max(r["mean_depth_ppc_x1000"] for r in unit_means)])
    (OUT / "analysis_summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    paths = [table("cohort_estimates", means), table("paired_comparisons", comparisons),
             table("unit_mean_ppc", unit_means), table("depth_estimates", depth_summaries)]
    print(json.dumps(summary), flush=True)
    return means, comparisons, unit_means, paths


def mouse_figure(values, comparisons):
    fig = plt.figure(figsize=(7.6, 5.95))
    fig.text(.045, .948, "Area 3 shows the strongest 4–10 Hz spike–LFP locking", fontsize=13, weight="bold")
    fig.text(.045, .904, "Each value averages eligible units and three local LFP channels. Every mouse receives equal weight.", fontsize=8.1)
    fig.text(.072, .842, "a  All 18 mice", fontsize=10, weight="bold")
    ax = fig.add_axes([.09, .16, .28, .62])
    ax.imshow(values, cmap="YlGnBu", norm=Normalize(0, 120), aspect="auto", interpolation="nearest")
    ax.set_xticks(range(3), ["Area 1", "Area 2", "Area 3"])
    ax.xaxis.tick_top()
    ax.set_yticks(range(18), [f"{i:02d}" for i in range(1,19)])
    ax.set_ylabel("Mouse")
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    for m, row in enumerate(values):
        top = row.argmax()
        ax.add_patch(Rectangle((top-.48,m-.47), .96,.94, fill=False, edgecolor=INK, lw=.7))
        for a, v in enumerate(row):
            ax.text(a,m,f"{v:.2f}",ha="center",va="center",fontsize=7,
                    color="white" if v>65 else INK, weight="bold" if a==top else "normal")
    fig.text(.075, .09, "Values are 1,000 × PPC.", fontsize=8)
    fig.text(.075, .053, "Boxes mark the largest value per mouse.", fontsize=7.6)
    fig.text(.46, .842, "b  Paired differences", fontsize=10, weight="bold")
    forest = fig.add_axes([.47,.39,.47,.34])
    forest.axvline(0,color="#7b858f",lw=.7,ls="--")
    for k, ((a,b), row) in enumerate(zip(CONTRASTS, comparisons)):
        delta = values[:,a]-values[:,b]
        y = 2-k
        forest.scatter(np.sort(delta),y+np.resize([-.12,-.04,.04,.12],18),
                       s=12,color="#b3bdc8",edgecolors="none",zorder=2)
        mid,lo,hi=(row[t] for t in ("mean_difference","ci98_33_low","ci98_33_high"))
        forest.errorbar(mid,y,xerr=[[mid-lo],[hi-mid]],fmt="D",ms=4.5,
                        color=INK,lw=1.5,capsize=3,zorder=3)
        forest.text(.02,y+.29,f"Area {a+1} − Area {b+1}  ·  {row['mice_first_higher']}/18 higher",
                    transform=forest.get_yaxis_transform(),fontsize=8)
    forest.set(yticks=[],ylim=(-.35,2.6),xlim=(-5,120),xticks=[0,30,60,90,120],
               xlabel="Difference (1,000 × PPC)")
    forest.spines["left"].set_visible(False)
    fig.text(.46,.265,"Diamonds: mean paired difference",fontsize=8)
    fig.text(.46,.225,"Whiskers: 98.33% paired mouse-bootstrap intervals",fontsize=8)
    fig.text(.46,.185,"Grey points: individual mouse differences",fontsize=8)
    fig.text(.46,.09,"Area 3 exceeds Area 2 in all 18 mice.",fontsize=9,weight="bold")
    fig.text(.46,.052,"Its closest mean lead is +35.57 [21.05, 52.17].",fontsize=8)
    return fig


def phase_figure(hist_rows, representative_rows):
    fig, axes = plt.subplots(3,3,figsize=(7.6,6.6),sharex=True,sharey=True)
    fig.subplots_adjust(left=.105,right=.977,top=.79,bottom=.14,hspace=.69,wspace=.20)
    fig.text(.045,.948,"What phase-locking looks like in individual neurons",fontsize=13,weight="bold")
    fig.text(.045,.908,"Measured spike phases from the full recording; the dashed line marks equal occupancy of 18 phase bins.",fontsize=8.1)
    fig.text(.045,.869,"Each panel uses the unit nearest its area's median PPC on the middle LFP channel.",fontsize=8.1)
    ymax=max(r["fraction"] for r in hist_rows)*1.18
    representatives={(r["mouse"],r["area"]):r for r in representative_rows}
    for i, mouse in enumerate(EXAMPLES):
        for a in range(3):
            ax=axes[i,a]
            rows=[r for r in hist_rows if r["mouse"]==mouse and r["area"]==a+1]
            r=representatives[mouse,a+1]
            edges=[row["bin_left_degrees"] for row in rows]+[rows[-1]["bin_right_degrees"]]
            ax.stairs([row["fraction"] for row in rows],edges,color=COLORS[a],lw=1.3,fill=True,alpha=.48)
            ax.axhline(1/18,color="#6f7a83",ls="--",lw=.65,zorder=0)
            ax.set(xlim=(-180,180),ylim=(0,ymax),xticks=[-180,0,180])
            ppc_label = f"{r['ppc_x1000']:.3f}" if abs(r['ppc_x1000']) < .01 else f"{r['ppc_x1000']:.2f}"
            ax.set_title(f"Mouse {mouse:02d} · Area {a+1}\nUnit {r['cluster_id']} · PPC {ppc_label}",
                         loc="left",fontsize=8,pad=5)
            ax.text(.98,.95,f"{r['spikes_used']:,} spikes",transform=ax.transAxes,ha="right",va="top",fontsize=6.6)
            if a==0:
                ax.set_ylabel("Fraction of spikes")
            if i==2:
                ax.set_xlabel("4–10 Hz LFP phase (°)")
    fig.text(.045,.067,"PPC values are shown ×1,000. Histograms are descriptive examples, rather than cohort estimates.",fontsize=8)
    fig.text(.045,.028,"Phase zero depends on the selected channel. Preferred phases can differ across units and areas.",fontsize=8)
    return fig


def depth_unit_figure(depths, unit_means):
    fig, axes=plt.subplots(2,3,figsize=(7.6,6.6))
    fig.subplots_adjust(left=.1,right=.974,top=.79,bottom=.16,wspace=.24,hspace=.72)
    fig.text(.045,.948,"Area 3 leads at all three sampled LFP depths",fontsize=13,weight="bold")
    fig.text(.045,.906,"Top: equal-unit means at each LFP channel rank. Bottom: every eligible unit, averaged over the three ranks.",fontsize=8.0)
    fig.text(.045,.864,"a  Same mouse across the three LFP channels",fontsize=9,weight="bold")
    for a in range(3):
        ax=axes[0,a]
        for mouse in range(18):
            ax.plot(range(3),depths[mouse,a],color="#bdc5ce",lw=.6,alpha=.75,zorder=1)
        for c in range(3):
            data=depths[:,a,c]
            ax.scatter(c+np.linspace(-.055,.055,18),data,s=10,color=COLORS[a],alpha=.65,zorder=2)
            lo,hi=interval(data,17008)
            mid=data.mean()
            ax.errorbar(c,mid,yerr=[[mid-lo],[hi-mid]],fmt="D",ms=4.5,color=INK,
                        capsize=3,lw=1.2,zorder=3)
        ax.set(xticks=[0,1,2],xticklabels=["Lower rank","Middle","Upper rank"],
               ylim=(-5,160),yticks=[0,50,100,150],xlim=(-.2,2.2))
        ax.tick_params(axis="x",labelrotation=23)
        ax.set_title(f"Area {a+1}",fontsize=9,color=INK,pad=7)
        if a==0:
            ax.set_ylabel("Mean PPC (×1,000)")
        else:
            ax.set_yticklabels([])
    fig.text(.045,.461,"b  Eligible units by mouse",fontsize=9,weight="bold")
    maximum=max(r["mean_depth_ppc_x1000"] for r in unit_means)
    for a in range(3):
        ax=axes[1,a]
        rows=[r for r in unit_means if r["area"]==a+1]
        offsets=np.random.default_rng(81000+a).uniform(-.28,.28,len(rows))
        ax.scatter(np.array([r["mouse"] for r in rows])+offsets,
                   [r["mean_depth_ppc_x1000"] for r in rows],s=5.5,color=COLORS[a],
                   alpha=.5,edgecolor="none",rasterized=False)
        ax.plot(range(1,19),depths[:,a].mean(1),ls="none",marker="D",ms=3.0,color=INK)
        ax.set(xlim=(.4,18.6),xticks=[1,6,12,18],xlabel="Mouse",ylim=(-3,maximum*1.08))
        ax.set_title(f"Area {a+1} · {len(rows)} units",fontsize=8,pad=5)
        if a==0:
            ax.set_ylabel("Unit PPC (×1,000)")
        else:
            ax.set_yticklabels([])
    fig.text(.045,.074,"Top diamonds: cohort means with 95% mouse-bootstrap intervals. Bottom diamonds: per-mouse unit means.",fontsize=7.8)
    fig.text(.045,.030,"Units require ≥50 spikes after 1 s edge guards. Channel ranks are within-area sampling positions, not named layers.",fontsize=7.8)
    return fig


if __name__=="__main__":
    OUT.mkdir(parents=True,exist_ok=True)
    values,depths,unit_rows,hist_rows,representatives,paths,sources=reconstruct()
    means,comparisons,unit_means,summary_paths=summarize(values,depths,unit_rows)
    with cns_style():
        export(mouse_figure(values,comparisons),"paired_mouse_evidence",paths[:3]+summary_paths[:2],sources)
        export(phase_figure(hist_rows,representatives),"example_phase_distributions",paths[3:],sources)
        export(depth_unit_figure(depths,unit_means),"depth_and_unit_evidence",paths[:2]+summary_paths[2:],sources)
    print("Wrote Q8 figures and source tables",flush=True)
