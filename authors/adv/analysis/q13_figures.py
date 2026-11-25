"""Reconstruct and illustrate Q13 participation-ratio dimensionality.

Preserves the original trials, 100 ms bins, standardization, seeded matched
ensembles and equal-mouse aggregation. Writes only output/q13-dimensionality.
"""

import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox
import numpy as np

from ripple_plot_style import CNSPLOTS_COMMIT, cns_style

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output/q13-dimensionality"
COLORS = ("#3C5488", "#B54129", "#007563")
MARKERS = ("o", "s", "^")
INK = "#223348"
EXAMPLE = 9


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def table(name, rows):
    path = OUT / f"{name}.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return path


def interval(values, seed, level=.95):
    v = np.asarray(values, float)
    samples = v[np.random.default_rng(seed).integers(len(v), size=(20000, len(v)))].mean(1)
    return np.quantile(samples, [(1-level)/2, (1+level)/2])


def export(fig, stem, tables, sources, caption):
    outputs = {}
    for suffix in ("png", "pdf", "svg"):
        p = OUT / f"{stem}.{suffix}"
        fig.savefig(p, dpi=300, facecolor="white", transparent=False,
                    bbox_inches=Bbox.from_bounds(0, 0, *fig.get_size_inches()))
        outputs[p.name] = sha256(p)
    manifest = dict(
        size_inches=fig.get_size_inches().tolist(), style_commit=CNSPLOTS_COMMIT,
        script_sha256=sha256(Path(__file__)), inputs_sha256=sources,
        tables_sha256={p.name: sha256(p) for p in tables}, outputs_sha256=outputs,
        caption=caption, independent_observations="18 mice; 16 draws are within-mouse subsamples",
        estimator="trace(C)^2/sum(C*C), independently cross-checked with eigenvalues",
        preprocessing="100 ms full bins inside complete-trial stimulus-to-outcome windows; per-neuron global z score",
        ensembles="16 seeded draws per area, min(12, minimum recorded unit count in mouse); original RNG order",
        intervals="20,000 mouse bootstrap resamples: regional 95%, seed 17013; paired 98.33%, seed 32013",
        examples="Mouse 09, first seeded matched draw for each area; displayed D belongs to that single draw",
        interpretation="Observed linear variance dimensionality, including trial variability and spiking noise; no denoising or task-information inference",
    )
    (OUT / f"{stem}_manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    plt.close(fig)


def reconstruct():
    values, spectra, draws, cells, covariance_rows, coverage, checks = [], [], [], [], [], [], []
    example = {}
    sources = {}
    for mouse in range(1, 19):
        p = ROOT / f"source/derived_inputs/m{mouse:02d}.npz"
        result_path = ROOT / f"results/m{mouse:02d}.json"
        saved = json.loads(result_path.read_text())
        with np.load(p) as z:
            u = dict(z)
        duration = float(u["n_samples"])/500
        trains = np.split(u["spike_times"], u["spike_times_index"][:-1])
        trains = [t[(t >= 0) & (t < duration)] for t in trains]
        area = u["brain_area"]
        groups = [np.flatnonzero(area == a) for a in (1, 2, 3)]
        times = np.column_stack([u[k] for k in ("start_time", "stim_start", "outcome", "stop_time")])
        complete = (np.isfinite(times).all(1) & (np.diff(times, axis=1) > .00001).all(1)
                    & (times[:, 0] >= 0) & (times[:, -1] <= duration))
        trials = times[complete]
        starts = np.concatenate([l+np.arange(int(np.floor((r-l)/.1)))*.1 for l, r in trials[:, 1:3]])
        ends = starts+.1
        counts = np.stack([np.searchsorted(t, ends)-np.searchsorted(t, starts) for t in trains], axis=-1).astype(float)
        m = min(12, *map(len, groups))
        assert m == saved["meta"]["matched_units"]
        assert len(trials) == saved["meta"]["complete_trials"]
        rng = np.random.default_rng(4100+mouse)
        mouse_values = []
        for a, group in enumerate(groups, 1):
            dimensions = []
            coverage.append(dict(mouse=mouse, area=a, recorded_units=len(group), matched_units=m,
                                 complete_trials=len(trials), full_stimulus_to_outcome_bins=len(starts)))
            for rep in range(16):
                chosen = np.sort(rng.choice(group, m, replace=False))
                raw = counts[:, chosen]
                sd = raw.std(0)
                standardized = (raw-raw.mean(0))/np.where(sd > 1e-12, sd, 1)
                cov = standardized.T@standardized/len(standardized)
                eig = np.linalg.eigvalsh(cov)[::-1]
                d = np.trace(cov)**2/np.sum(cov*cov)
                de = eig.sum()**2/np.sum(eig*eig)
                np.testing.assert_allclose(d, de, rtol=1e-12, atol=1e-12)
                assert eig.min() > -1e-10 and 1-1e-10 <= d <= m+1e-10
                fractions = eig/eig.sum()
                dimensions.append(d)
                off = cov[np.triu_indices(m, 1)]
                draws.append(dict(mouse=mouse, area=a, draw=rep+1, units=m,
                                  active_units=int((sd > 1e-12).sum()), participation_ratio=d,
                                  eigenvalue_formula=de, offdiagonal_rms=np.sqrt(np.mean(off**2))))
                for rank, (ev, frac) in enumerate(zip(eig, fractions), 1):
                    spectra.append(dict(mouse=mouse, area=a, draw=rep+1, rank=rank,
                                        eigenvalue=ev, fraction_variance=frac))
                for rank, unit in enumerate(chosen, 1):
                    cells.append(dict(mouse=mouse, area=a, draw=rep+1, matrix_index=rank,
                                      cluster_id=int(u["cluster_id"][unit])))
                if mouse == EXAMPLE and rep == 0:
                    example[a] = dict(cov=cov, fractions=fractions, dimension=d, units=m,
                                      raw_units=len(group), offdiagonal_rms=np.sqrt(np.mean(off**2)))
                    for i in range(m):
                        for j in range(m):
                            covariance_rows.append(dict(mouse=mouse, area=a, draw=1,
                                                        row=i+1, column=j+1, correlation=cov[i, j]))
            value = float(np.mean(dimensions))
            expected = saved["q"]["13"][a-1]
            np.testing.assert_allclose(value, expected, rtol=1e-12, atol=1e-12)
            checks.append(dict(mouse=mouse, area=a, stored_dimension=expected,
                               reconstructed_dimension=value, absolute_difference=abs(value-expected)))
            mouse_values.append(value)
        values.append(mouse_values)
        for path in (p, result_path):
            sources[str(path.relative_to(ROOT))] = sha256(path)
        print(f"Reconstructed Q13 Mouse {mouse:02d}: {m} units per area, {len(starts)} full bins", flush=True)
    for name in ("analysis/spikes.py", "analysis/summarize.py", "analysis/run.py",
                 "analysis/ripple_plot_style.py", "results/summary.json", "results/paired_contrasts.csv"):
        sources[name] = sha256(ROOT/name)
    tables = [table("ensemble_draws", draws), table("eigenvalue_spectra", spectra),
              table("ensemble_units", cells), table("example_correlations", covariance_rows),
              table("sampling_coverage", coverage), table("reconstruction_checks", checks)]
    return np.array(values), example, tables, sources, checks


def summarize(values):
    q = next(r for r in json.loads((ROOT/"results/summary.json").read_text())["questions"] if r["q"] == 13)
    np.testing.assert_allclose(values, q["values"], rtol=1e-12, atol=1e-12)
    means = values.mean(0)
    ci = np.array([interval(values[:, a], 17013) for a in range(3)])
    np.testing.assert_allclose(means, q["means"])
    np.testing.assert_allclose(ci, q["ci"])
    regional = [dict(area=a+1, mice=18, mean_dimension=means[a], ci95_low=ci[a, 0], ci95_high=ci[a, 1]) for a in range(3)]
    contrasts = []
    stored = list(csv.DictReader((ROOT/"results/paired_contrasts.csv").open()))
    for a, b in ((0, 1), (0, 2), (1, 2)):
        delta = values[:, a]-values[:, b]
        bounds = interval(delta, 32013, 1-.05/3)
        ref = next(r for r in stored if r["q"] == "13" and r["first"] == f"Area {a+1}" and r["second"] == f"Area {b+1}")
        np.testing.assert_allclose([delta.mean(), *bounds], [float(ref[k]) for k in ("delta", "lower", "upper")])
        contrasts.append(dict(first_area=a+1, second_area=b+1, mice=18, mean_difference=delta.mean(),
                              ci98_33_low=bounds[0], ci98_33_high=bounds[1], mice_first_higher=int((delta>0).sum())))
    mouse_rows = [dict(mouse=m+1, area1_dimension=r[0], area2_dimension=r[1], area3_dimension=r[2],
                       area1_minus_area2=r[0]-r[1], area1_minus_area3=r[0]-r[2]) for m, r in enumerate(values)]
    return means, ci, contrasts, [table("cohort_estimates", regional), table("paired_comparisons", contrasts), table("mouse_estimates", mouse_rows)]


def conceptual_data():
    line = np.repeat(np.linspace(-1, 1, 75)[:, None], 3, axis=1)
    grid = np.linspace(-1, 1, 5)
    uu,vv=np.meshgrid(grid,grid);uu=uu.ravel();vv=vv.ravel()
    plane=np.column_stack([uu,-.5*uu+np.sqrt(3)/2*vv,-.5*uu-np.sqrt(3)/2*vv])
    volume = np.array(np.meshgrid(grid, grid, grid)).reshape(3, -1).T
    output=[]; point_rows=[]; eigen_rows=[]
    for name, raw in zip(("Line", "Plane", "Volume"), (line, plane, volume)):
        z=(raw-raw.mean(0))/raw.std(0)
        cov=z.T@z/len(z); eig=np.linalg.eigvalsh(cov)[::-1]
        d=eig.sum()**2/np.sum(eig**2)
        output.append((name, z, eig, d))
        for i,p in enumerate(z):point_rows.append(dict(example=name, point=i+1, neuron1=p[0], neuron2=p[1], neuron3=p[2]))
        for i,v in enumerate(eig):eigen_rows.append(dict(example=name, rank=i+1, eigenvalue=v, fraction_variance=v/eig.sum(), dimension=d))
    np.testing.assert_allclose([r[3] for r in output], [1,2,3], atol=1e-12)
    return output, [table("illustrative_activity", point_rows), table("illustrative_eigenvalues", eigen_rows)]


def concept_figure(data):
    fig=plt.figure(figsize=(6.75,4.4))
    fig.suptitle("Dimensionality counts the effective directions in which activity varies",x=.065,y=.98,ha="left",fontsize=9)
    labels=("One shared direction", "Two directions", "Three directions")
    for k, ((name,z,eig,d),label) in enumerate(zip(data,labels)):
        ax=fig.add_axes([.045+k*.325,.43,.26,.39],projection="3d")
        ax.set_title(f"{chr(97+k)}  |  {label}",loc="center",pad=3)
        ax.scatter(*z.T,s=7,color=INK,alpha=.65,edgecolors="none",depthshade=False)
        if k==0:ax.plot(*z.T,color=INK,lw=.8)
        if k==1:
            uu,vv=np.meshgrid([-np.sqrt(2),np.sqrt(2)],[-np.sqrt(2),np.sqrt(2)])
            ax.plot_surface(uu,-.5*uu+np.sqrt(3)/2*vv,-.5*uu-np.sqrt(3)/2*vv,
                            color=INK,alpha=.08,linewidth=0)
        ax.set(xlim=(-2.1,2.1),ylim=(-2.1,2.1),zlim=(-2.1,2.1))
        ax.view_init(elev=25 if k==1 else 21,azim=20 if k==1 else -56)
        for axis,name_axis in zip((ax.xaxis,ax.yaxis,ax.zaxis),("Neuron 1","Neuron 2","Neuron 3")):
            axis.set_ticks([]);axis.set_label_text(name_axis,fontsize=6.7);axis.labelpad=-9
            axis.pane.fill=False;axis.pane.set_edgecolor(".85")
        ax.grid(False)
        bar=fig.add_axes([.085+k*.325,.21,.23,.14])
        bar.bar([1,2,3],np.maximum(0,eig)/eig.sum()*100,color=INK,width=.55)
        bar.set(xlim=(.5,3.5),ylim=(0,110),xticks=[1,2,3],xlabel="Component rank")
        if k==0:bar.set_ylabel("Variance (%)")
        else:bar.set_yticklabels([])
        bar.set_yticks([0,50,100]);bar.set_title(f"Effective dimension D = {d:.0f}",loc="center",fontsize=8,pad=8)
    fig.text(.085,.075,"Illustrative examples, each with three standardized neurons. A point represents one population activity pattern.\nA line uses one direction; a plane uses two; a volume uses three. These are schematic examples, not brain-area data.",fontsize=6.9,va="center",linespacing=1.5)
    return fig


def cohort_figure(values,means,ci,contrasts):
    fig=plt.figure(figsize=(6.75,3.9))
    fig.suptitle("Area 1 has higher effective dimensionality in paired mouse comparisons",x=.075,y=.98,ha="left",fontsize=9)
    left=fig.add_axes([.085,.26,.37,.56]); right=fig.add_axes([.60,.26,.35,.56])
    left.set_title("a  |  Paired mice and regional means",loc="left",pad=12)
    right.set_title("b  |  Differences favor Area 1",loc="left",pad=12)
    for row in values:left.plot([0,1,2],row,color=".72",lw=.55,alpha=.6,zorder=1)
    for a in range(3):
        left.scatter(np.full(18,a),values[:,a],s=17,color=COLORS[a],marker=MARKERS[a],lw=.3,zorder=3)
        left.errorbar(a+.23,means[a],yerr=[[means[a]-ci[a,0]],[ci[a,1]-means[a]]],color=INK,
                      marker="D",ms=3.5,lw=1.4,capsize=2,zorder=4)
        left.text(a,12.55,f"Mean {means[a]:.2f}",ha="center",fontsize=7,color=INK)
    left.set(xlim=(-.4,2.5),ylim=(0,13.3),ylabel="Participation ratio (effective dimensions)")
    left.set_xticks([0,1,2],["Area 1","Area 2","Area 3"]);left.set_yticks([0,3,6,9,12])
    right.axvline(0,color=".45",lw=.7,linestyle=":")
    for k,c in enumerate(contrasts[:2]):
        y=1-k;mean=c["mean_difference"];lo=c["ci98_33_low"];hi=c["ci98_33_high"]
        right.errorbar(mean,y,xerr=[[mean-lo],[hi-mean]],color=INK,marker="D",ms=4,lw=1.5,capsize=3)
        right.text(.04,y+.30,f"Area 1 − Area {c['second_area']}",fontsize=7.5,color=INK)
        right.text(.04,y+.16,f"+{mean:.2f}  [{lo:.2f}, {hi:.2f}];  {c['mice_first_higher']}/18 mice",fontsize=7,color=INK)
    right.set(xlim=(-.12,2.65),ylim=(-.35,1.55),yticks=[],xlabel="Paired difference (effective dimensions)")
    right.set_xticks([0,.5,1,1.5,2,2.5]);right.spines["left"].set_visible(False)
    fig.text(.085,.105,"a: Colored symbols are 18 mouse estimates; lines connect the same mouse. Diamonds show means and 95% intervals.\nb: Intervals are paired mouse-bootstrap 98.33% intervals, adjusted for three comparisons within Q13.\nBoth Area 1 contrasts remain above zero, despite overlap between the separate regional 95% intervals.",fontsize=6.9,va="center",linespacing=1.5)
    return fig


def spectra_figure(example):
    fig=plt.figure(figsize=(6.75,5.8))
    fig.suptitle("Matched ensembles reveal how variance is distributed across components",x=.065,y=.98,ha="left",fontsize=9)
    for k,a in enumerate((1,2,3)):
        ex=example[a];x=.085+k*.305
        top=fig.add_axes([x,.64,.235,.21])
        top.bar(np.arange(1,13),ex["fractions"]*100,color=COLORS[k],width=.75)
        top.set(xlim=(.25,12.75),ylim=(0,30),xticks=[1,4,8,12],xlabel="Component rank")
        if k==0:top.set_ylabel("Variance explained (%)")
        else:top.set_yticklabels([])
        top.set_yticks([0,10,20,30])
        top.set_title(f"{chr(97+k)}  |  Area {a}: D = {ex['dimension']:.2f}",loc="left",pad=9)
        top.text(.04,.94,f"12 sampled from {ex['raw_units']} recorded",transform=top.transAxes,fontsize=6.7,va="top")
        bottom=fig.add_axes([x,.255,.235,.235*6.75/5.8])
        image=bottom.imshow(ex["cov"],vmin=-1,vmax=1,cmap="RdBu_r",interpolation="nearest",origin="lower",extent=(.5,12.5,.5,12.5))
        bottom.set(xticks=[1,6,12],yticks=[1,6,12],xlabel="Sampled neuron")
        if k==0:bottom.set_ylabel("Sampled neuron")
        else:bottom.set_yticklabels([])
        bottom.set_title(f"Correlation: RMS {ex['offdiagonal_rms']:.3f}",loc="left",fontsize=7,pad=6)
    color_ax=fig.add_axes([.35,.13,.32,.014])
    colorbar=fig.colorbar(image,cax=color_ax,orientation="horizontal",ticks=[-1,0,1])
    colorbar.set_label("Correlation (RMS above excludes diagonal)",fontsize=6.7,labelpad=1)
    colorbar.outline.set_visible(False)
    fig.text(.085,.028,"Measured Mouse 09 example: first of 16 seeded draws, 12 neurons per area; D labels describe that single draw.\nFlatter spectra indicate variance spread across more directions. All 16 draws, rather than this one example, set each mouse’s estimate.",fontsize=6.7,va="center",linespacing=1.4)
    return fig


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    values,example,tables,sources,checks=reconstruct()
    means,ci,contrasts,summary_tables=summarize(values)
    conceptual,concept_tables=conceptual_data();tables+=summary_tables+concept_tables
    with cns_style():
        export(concept_figure(conceptual),"what_neural_dimensionality_means",tables,sources,
               "Schematic line, plane and volume of activity from three standardized neurons; spectra have participation ratios 1, 2 and 3.")
        export(cohort_figure(values,means,ci,contrasts),"cohort_and_paired_evidence",tables,sources,
               "All 18 mouse estimates and paired contrasts; original preprocessing, subsampling and bootstrap levels preserved.")
        export(spectra_figure(example),"matched_ensemble_spectra",tables,sources,
               "Measured first seeded Mouse 09 draws, all 12 neurons: individual spectra, single-draw participation ratios and correlation matrices. Ensemble-average PR is not inferred from an averaged spectrum.")
    qa=dict(reconstructed_mouse_area_estimates=len(checks),
            maximum_absolute_reconstruction_error=max(r["absolute_difference"] for r in checks),
            ensemble_draws=18*3*16,eigenvalue_and_trace_formulas_agree=True,
            cohort_means_and_intervals_match=True,all_three_adjusted_contrasts_match=True,
            matched_units_range=[5,12],area1_exceeds_area2_mice=int(np.sum(values[:,0]>values[:,1])),
            area1_exceeds_area3_mice=int(np.sum(values[:,0]>values[:,2])),
            example={str(a):{k:v for k,v in ex.items() if k not in ("cov","fractions")} for a,ex in example.items()},
            scope="Q13 recomputed from retained spike times, trial clocks and original seeded ensembles; other questions not recomputed")
    (OUT/"numerical_checks.json").write_text(json.dumps(qa,indent=2)+"\n")
    print(json.dumps(qa,indent=2)); print("Saved three figures and source tables in",OUT)


if __name__=="__main__":
    main()
