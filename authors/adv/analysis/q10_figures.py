"""Illustrate Q10 from retained mouse estimates and baseline autocovariances.

Writes only output/q10-timescales. Cohort estimates and the questionnaire are
read without modification. Illustrative exponentials are labeled as models.
"""

import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.transforms import Bbox
import numpy as np

from ripple_plot_style import CNSPLOTS_COMMIT, cns_style

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output/q10-timescales"
COLORS = ("#3C5488", "#B54129", "#007563")
MARKERS = ("o", "s", "^")
STYLES = ("-", "--", "-.")
INK = "#223348"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table(name, rows):
    path = OUT / f"{name}.csv"
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def bootstrap(values, seed, level):
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    means = values[np.random.default_rng(seed).integers(
        len(values), size=(20000, len(values)))].mean(axis=1)
    return np.quantile(means, [(1-level)/2, (1+level)/2])


def export(fig, name, tables, sources, caption):
    outputs = {}
    for ext in ("png", "pdf", "svg"):
        path = OUT / f"{name}.{ext}"
        fig.savefig(path, dpi=300, facecolor="white", transparent=False,
                    bbox_inches=Bbox.from_bounds(0, 0, *fig.get_size_inches()))
        outputs[path.name] = sha256(path)
    manifest = dict(
        size_inches=fig.get_size_inches().tolist(),
        style_commit=CNSPLOTS_COMMIT, script_sha256=sha256(Path(__file__)),
        inputs_sha256=sources,
        tables_sha256={p.name: sha256(p) for p in tables},
        outputs_sha256=outputs, caption=caption,
        independent_observations="Mice; neurons and baseline windows are not independent cohort replicates",
        bootstrap="20,000 percentile mouse resamples; regional seed 17010; paired seed 32010",
        interval_levels="Regional 95%; paired 98.3333% for the decision; unadjusted paired 95% explicitly labeled",
        selection="Original fit exclusions retained; no mouse is removed from the main estimate",
        raw_data_limit="Plots use saved autocovariances and mouse estimates; spike binning is not recomputed",
    )
    (OUT / f"{name}_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    plt.close(fig)


def prepare():
    summary = json.loads((ROOT / "results/summary.json").read_text())
    q = next(r for r in summary["questions"] if r["q"] == 10)
    docs = [json.loads((ROOT / f"results/m{m:02d}.json").read_text())
            for m in range(1, 19)]
    x = np.array([d["q"]["10"] for d in docs], float)
    np.testing.assert_allclose(x, np.array(q["values"], float))
    means = np.nanmean(x, axis=0)
    intervals = np.array([bootstrap(x[:, a], 17010, .95) for a in range(3)])
    np.testing.assert_allclose(means, q["means"])
    np.testing.assert_allclose(intervals, q["ci"])
    np.testing.assert_equal(np.isfinite(x).sum(0), q["n"])

    estimates, fit_rows, acf_rows, curve_rows, comparisons = [], [], [], [], []
    max_r2_error = 0.
    lags = np.arange(1, 16) * 50.
    for a in range(3):
        estimates.append(dict(area=a+1, mice=int(np.isfinite(x[:, a]).sum()),
                              mean_ms=means[a], ci95_low_ms=intervals[a, 0],
                              ci95_high_ms=intervals[a, 1]))
    for m, doc in enumerate(docs, 1):
        for a, fit in enumerate(doc["diagnostics"]["iti_fits"]):
            acf = np.array(fit["acf"], float)
            tau, offset = fit["raw_tau"], fit["offset"]
            mask = lags >= fit["first_lag_ms"]
            exponential = np.exp(-lags[mask]/tau)
            # The original model is linear in amplitude conditional on saved tau
            # and offset. Recover that amplitude without changing either fit parameter.
            amp = np.dot(exponential, acf[mask]-offset)/np.dot(exponential, exponential)
            pred = amp*exponential+offset
            r2 = 1-np.sum((acf[mask]-pred)**2)/np.sum((acf[mask]-acf[mask].mean())**2)
            max_r2_error = max(max_r2_error, abs(r2-fit["r2"]))
            np.testing.assert_allclose(r2, fit["r2"], atol=1e-7)
            assert (fit["reason"] == "kept") == np.isfinite(x[m-1, a])
            fit_rows.append(dict(mouse=m, area=a+1,
                                 baseline_windows=doc["meta"]["iti_baselines"],
                                 accepted_tau_ms=fit["tau"] if fit["tau"] is not None else "",
                                 raw_tau_ms=tau, amplitude=amp, offset=offset,
                                 r_squared=fit["r2"], first_lag_ms=fit["first_lag_ms"],
                                 reason=fit["reason"]))
            for lag, value, used in zip(lags, acf, mask):
                acf_rows.append(dict(mouse=m, area=a+1, lag_ms=lag,
                                     autocovariance=value, used_in_fit=bool(used)))
            for lag in np.linspace(fit["first_lag_ms"], 750, 151):
                curve_rows.append(dict(mouse=m, area=a+1, lag_ms=lag,
                                       fitted_autocovariance=amp*np.exp(-lag/tau)+offset))

    stored = list(csv.DictReader((ROOT / "results/paired_contrasts.csv").open()))
    for a, b in ((0, 2), (1, 2), (0, 1)):
        diffs = x[:, a]-x[:, b]
        valid = np.isfinite(diffs)
        ci95 = bootstrap(diffs, 32010, .95)
        adjusted = bootstrap(diffs, 32010, 1-.05/3)
        row = dict(first_area=a+1, second_area=b+1, mice=int(valid.sum()),
                   mean_difference_ms=np.nanmean(diffs),
                   ci95_low_ms=ci95[0], ci95_high_ms=ci95[1],
                   ci98_33_low_ms=adjusted[0], ci98_33_high_ms=adjusted[1],
                   mice_first_longer=int((diffs[valid]>0).sum()))
        ref = next(r for r in stored if r["q"] == "10" and
                   r["first"] == f"Area {a+1}" and r["second"] == f"Area {b+1}")
        np.testing.assert_allclose([row["mean_difference_ms"], *adjusted],
                                   [float(ref[k]) for k in ("delta", "lower", "upper")])
        comparisons.append(row)

    paired_rows = [dict(mouse=m+1, area1_tau_ms=r[0],
                        area2_tau_ms=r[1] if np.isfinite(r[1]) else "",
                        area3_tau_ms=r[2], area1_minus_area3_ms=r[0]-r[2])
                   for m, r in enumerate(x)]
    model_rows = [dict(area=a+1, illustrative_tau_ms=means[a], lag_ms=t,
                       normalized_decaying_component=np.exp(-t/means[a]))
                  for a in range(3) for t in np.arange(0, 751, 5)]
    tables = [table("cohort_estimates", estimates), table("paired_comparisons", comparisons),
              table("mouse_estimates", paired_rows), table("fit_diagnostics", fit_rows),
              table("measured_autocovariances", acf_rows), table("reconstructed_fit_curves", curve_rows),
              table("illustrative_exponentials", model_rows)]
    inputs = [ROOT / f"results/m{m:02d}.json" for m in range(1, 19)]
    inputs += [ROOT / p for p in ("results/summary.json", "results/paired_contrasts.csv",
                                 "analysis/baseline.py", "analysis/summarize.py", "analysis/ripple_plot_style.py")]
    sources = {str(p.relative_to(ROOT)): sha256(p) for p in inputs}
    checks = dict(mice=18, accepted_fits=np.isfinite(x).sum(0).tolist(),
                  total_baseline_windows=sum(d["meta"]["iti_baselines"] for d in docs),
                  reconstructed_r2_max_error=max_r2_error,
                  regional_estimates_and_intervals_match=True, paired_estimates_and_intervals_match=True,
                  area3_shorter_than_area1_mice=int((x[:, 0]>x[:, 2]).sum()),
                  area3_shorter_than_area2_mice=int(np.sum(x[:, 1]>x[:, 2])),
                  paired_median_area1_minus_area3_ms=float(np.median(x[:, 0]-x[:, 2])),
                  leave_mouse14_out_mean_difference_ms=float(np.delete(x[:, 0]-x[:, 2], 13).mean()),
                  area2_excluded_mice=[m+1 for m in range(18) if not np.isfinite(x[m, 1])],
                  exclusions_are_all_upper_bound_fits=all(r["raw_tau_ms"]>1499 for r in fit_rows if r["reason"]!="kept"),
                  scope="Recomputed cohort statistics from saved mouse fits; reconstructed saved fit amplitudes and R2; no fresh spike-level estimation")
    (OUT / "numerical_checks.json").write_text(json.dumps(checks, indent=2)+"\n")
    return x, means, intervals, fit_rows, acf_rows, comparisons, tables, sources


def concept_figure(means, fits, acf):
    fig = plt.figure(figsize=(6.75, 4.25))
    fig.suptitle("A shorter timescale means baseline fluctuations lose persistence faster", x=.065, y=.98, ha="left", fontsize=9)
    timeline = fig.add_axes([.085, .69, .855, .17])
    timeline.set_xlim(-1350, 300); timeline.set_ylim(0, 1)
    timeline.axis("off")
    timeline.text(-1350, 1.06, "a  |  Baseline window before the next trial", fontweight="bold")
    timeline.add_patch(Rectangle((-1330, .35), 280, .30, facecolor=".86", edgecolor="none"))
    timeline.add_patch(Rectangle((0, .35), 260, .30, facecolor=".86", edgecolor="none"))
    timeline.text(-1190, .82, "Previous trial", ha="center", fontsize=7)
    timeline.text(130, .82, "Next trial", ha="center", fontsize=7)
    for k in range(20):
        timeline.add_patch(Rectangle((-1000+k*50, .35), 47, .30, facecolor=COLORS[0], alpha=.28, edgecolor="none"))
    timeline.text(-500, .82, "Last full second: 20 bins of 50 ms", ha="center", fontsize=7)
    for t in (-1000, -500, 0):
        timeline.text(t, .06, f"{t:,} ms", ha="center", fontsize=7)
    left = fig.add_axes([.085, .22, .36, .36])
    right = fig.add_axes([.59, .22, .35, .36])
    left.set_title("b  |  Decay illustrated using cohort means", loc="left", pad=9)
    right.set_title("c  |  Measured autocovariance: Mouse 09", loc="left", pad=9)
    t = np.linspace(0, 750, 300)
    for a in range(3):
        left.plot(t, np.exp(-t/means[a]), color=COLORS[a], linestyle=STYLES[a], lw=1.3,
                  label=f"Area {a+1}: {means[a]:.0f} ms")
        left.scatter([means[a]], [np.exp(-1)], s=17, marker=MARKERS[a], color=COLORS[a], zorder=4)
        row = next(r for r in fits if r["mouse"]==9 and r["area"]==a+1)
        points = [r for r in acf if r["mouse"]==9 and r["area"]==a+1]
        right.scatter([r["lag_ms"] for r in points], [r["autocovariance"] for r in points],
                       color=COLORS[a], s=13, marker=MARKERS[a], lw=.3,
                       label=f"Area {a+1}: {row['accepted_tau_ms']:.0f} ms")
        tt=np.linspace(row["first_lag_ms"], 750, 250)
        right.plot(tt, row["amplitude"]*np.exp(-tt/row["raw_tau_ms"])+row["offset"],
                   color=COLORS[a], linestyle=STYLES[a], lw=1)
    left.axhline(np.exp(-1), color=".65", lw=.6, linestyle=":")
    left.text(745, .40, "37%", ha="right", color=".35", fontsize=7)
    left.set(xlim=(0, 750), ylim=(0, 1.04), xlabel="Time lag (ms)", ylabel="Decaying component / initial amplitude")
    left.set_xticks([0, 250, 500, 750]); left.legend(loc="upper right", fontsize=6.7, handlelength=2)
    right.set(xlim=(0, 750), ylim=(0, .36), xlabel="Time lag (ms)", ylabel="Normalized autocovariance")
    right.set_xticks([0, 250, 500, 750]); right.legend(loc="upper right", fontsize=6.5, handlelength=1.2)
    fig.text(.085, .08, "b: Illustrative exponentials, with offset removed and amplitude rescaled. Dots mark one timescale (37% remaining).\nc: Saved measurements (symbols) and reconstructed exponential-plus-offset fits (lines); all three fits accepted.", fontsize=6.9, va="center", linespacing=1.5)
    return fig


def cohort_figure(x, means, ci, contrasts):
    fig=plt.figure(figsize=(6.75, 3.65))
    fig.suptitle("Area 3 has the smallest mean, but its advantage over Area 1 is uncertain", x=.075, y=.98, ha="left", fontsize=9)
    left=fig.add_axes([.085, .25, .37, .58])
    right=fig.add_axes([.60, .25, .35, .58])
    left.set_title("a  |  Individual mice and regional means", loc="left", pad=12)
    right.set_title("b  |  Paired differences and adjusted intervals", loc="left", pad=12)
    for a in range(3):
        vals=x[:, a]; valid=np.isfinite(vals)
        jitter=np.linspace(-.14, .12, valid.sum())
        left.scatter(a+jitter, vals[valid], marker=MARKERS[a], s=16, color=COLORS[a], alpha=.70, lw=.3)
        left.errorbar(a+.24, means[a], yerr=np.array([[means[a]-ci[a, 0]], [ci[a, 1]-means[a]]]),
                      color=INK, marker="D", ms=3.8, lw=1.4, capsize=2, zorder=5)
        left.text(a, 985, f"Mean {means[a]:.0f}", ha="center", fontsize=7, color=INK)
    left.set(xlim=(-.45, 2.55), ylim=(0, 1030), ylabel="Intrinsic timescale (ms)")
    left.set_xticks([0, 1, 2], [f"Area {a+1}\nn = {np.isfinite(x[:,a]).sum()}" for a in range(3)])
    left.set_yticks([0, 250, 500, 750, 1000])
    right.axvline(0, color=".45", lw=.7, linestyle=":")
    for k, c in enumerate(contrasts[:2]):
        y=1-k
        mean=c["mean_difference_ms"]; lo=c["ci98_33_low_ms"]; hi=c["ci98_33_high_ms"]
        right.errorbar(mean, y, xerr=[[mean-lo], [hi-mean]], color=INK, marker="D", ms=4,
                       lw=1.5, capsize=3)
        right.text(-65, y+.32, f"Area {c['first_area']} − Area 3", fontsize=7.5, color=INK)
        right.text(-65, y+.18, f"{mean:.0f} ms  [{lo:.0f}, {hi:.0f}],  n = {c['mice']}", fontsize=7, color=INK)
    right.text(0, 1.58, "Zero: equal timescales", fontsize=6.7, color=".35", ha="left")
    right.set(xlim=(-75, 555), ylim=(-.35, 1.75), yticks=[], xlabel="Difference (ms)\nPositive values favor Area 3 as shorter")
    right.spines["left"].set_visible(False)
    right.set_xticks([0, 200, 400])
    fig.text(.085, .085, "a: Colored points are accepted mouse fits; diamonds and whiskers are equal-mouse means and 95% intervals.\nb: Differences are calculated within each mouse; whiskers are 98.33% bootstrap intervals (three comparisons).\nThe Area 1 − Area 3 interval includes zero. The Area 2 − Area 3 interval stays positive.", fontsize=6.9, va="center", linespacing=1.5)
    return fig


def sensitivity_figure(x, comparison):
    fig=plt.figure(figsize=(6.75, 4.1))
    fig.suptitle("Mouse-to-mouse variation and the confidence rule determine the final choice", x=.075, y=.98, ha="left", fontsize=9)
    left=fig.add_axes([.085, .32, .34, .50])
    right=fig.add_axes([.60, .32, .35, .50])
    left.set_title("a  |  Area 1 and Area 3 in the same mice", loc="left", pad=12)
    right.set_title("b  |  Same paired data, two interval levels", loc="left", pad=12)
    for m, row in enumerate(x, 1):
        left.plot([0,1], [row[0], row[2]], color=".66", lw=.65, alpha=.7, zorder=1)
    for j,a in enumerate((0,2)):
        left.scatter(np.full(18,j), x[:,a], s=17, color=COLORS[a], marker=MARKERS[a], zorder=3, lw=.3)
    left.text(.04, x[13,0]+30, "Mouse 14", fontsize=7, color=INK)
    left.text(.57, 285, "Mouse 18", fontsize=7, color=INK)
    left.annotate("", xy=(1, x[17,2]), xytext=(.86, 280), arrowprops=dict(arrowstyle="-", lw=.5, color=INK))
    left.set(xlim=(-.2,1.3), ylim=(0,900), ylabel="Intrinsic timescale (ms)")
    left.set_xticks([0,1], ["Area 1", "Area 3"]); left.set_yticks([0,200,400,600,800])
    mean=comparison["mean_difference_ms"]
    right.axvline(0, color=".5", lw=.7, linestyle=":")
    for y, level, low, high in (
        (1,"95%",comparison["ci95_low_ms"],comparison["ci95_high_ms"]),
        (0,"98.33%",comparison["ci98_33_low_ms"],comparison["ci98_33_high_ms"])):
        right.errorbar(mean,y,xerr=[[mean-low],[high-mean]], color=INK,
                       marker="D", ms=4, lw=1.5, capsize=3)
        right.text(mean,y+.22,f"[{low:.1f}, {high:.1f}] ms",ha="center",fontsize=7)
    right.set(xlim=(-30,215),ylim=(-.55,1.6),xlabel="Area 1 − Area 3 (ms)")
    right.set_yticks([1,0],["95%", "98.33%"])
    right.set_xticks([0,50,100,150,200]); right.spines["left"].set_visible(False)
    right.text(mean,-.42,f"Both estimates: +{mean:.1f} ms",ha="center",fontsize=7)
    median=np.median(x[:,0]-x[:,2]); sensitivity=np.delete(x[:,0]-x[:,2],13).mean()
    fig.text(.085,.205,"Area 3 is shorter in 13/18 mice. The mean paired gap is 70.7 ms; the median is 34.1 ms.",fontsize=7.3,color=INK)
    fig.text(.085,.105,f"Mouse 14: 793 versus 66 ms (gap 727 ms). Omitting it gives a mean gap of {sensitivity:.0f} ms (sensitivity only).\nAll 18 mice remain in the main result. The adjusted 98.33% interval accounts for three comparisons within Q10.\nThe 95% interval barely excludes zero; the adjusted interval crosses zero, so the decision rule finds no clear winner.",fontsize=6.9,va="center",linespacing=1.5)
    return fig


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    x,means,ci,fits,acf,contrasts,tables,sources=prepare()
    with cns_style():
        export(concept_figure(means,fits,acf),"what_a_timescale_means",tables,sources,
               "Baseline selection, illustrative normalized decays and measured Mouse 09 autocovariances. Illustrative curves are not cohort-averaged empirical autocovariances.")
        export(cohort_figure(x,means,ci,contrasts),"cohort_and_paired_evidence",tables,sources,
               "Retained mouse estimates, regional 95% intervals and paired 98.33% intervals. All fit exclusions and confidence levels match the original analysis.")
        export(sensitivity_figure(x,contrasts[0]),"why_the_choice_is_conservative",tables,sources,
               "All 18 Area 1/Area 3 pairs; adjusted versus unadjusted intervals; labeled leave-one-mouse sensitivity without modifying the main analysis.")
    print(json.dumps(json.loads((OUT/"numerical_checks.json").read_text()),indent=2))
    print("Saved three figures as PNG/PDF/SVG and seven source tables in",OUT)


if __name__ == "__main__":
    main()
