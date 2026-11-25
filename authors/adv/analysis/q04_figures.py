"""Plot Q04 neuron-pair correlations and the mouse-level observations used for inference."""

import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors
from matplotlib.lines import Line2D

from ripple_plot_style import CNSPLOTS_COMMIT, cns_style
from spikes import count_matrix, standardized
from summarize import interval


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output/q04-correlations"
EXAMPLES = (1, 9, 18)
METHODS = ("block_5s", "whole_recording")
BLUE, ORANGE = "#254e80", "#ab471c"


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(fig, stem, sources, description):
    paths = []
    for suffix in ("png", "pdf", "svg"):
        path = OUT / f"{stem}.{suffix}"
        fig.savefig(path, dpi=300, facecolor="white", transparent=False,
                    bbox_inches=matplotlib.transforms.Bbox.from_bounds(0, 0, *fig.get_size_inches()))
        paths.append(path)
    manifest = {
        "description": description,
        "size_inches": fig.get_size_inches().tolist(),
        "style_commit": CNSPLOTS_COMMIT,
        "inputs_sha256": {str(p.relative_to(ROOT)): digest(p) for p in sources},
        "script_sha256": digest(Path(__file__)),
        "outputs_sha256": {p.name: digest(p) for p in paths},
    }
    (OUT / f"{stem}_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    plt.close(fig)


def example_correlations(path, mouse, record):
    with np.load(path) as f:
        areas, clusters = f["brain_area"], f["cluster_id"]
        recording_end = f["n_samples"].item() / 500
        trains = np.split(f["spike_times"], f["spike_times_index"][:-1])
    trains = [t[(t >= 0) & (t < recording_end)] for t in trains]
    edges = np.arange(int(np.floor(recording_end / .1)) + 1) * .1
    counts = count_matrix(trains, edges[:-1], edges[1:]).astype(np.float32)
    blocks = counts[:len(counts) // 50 * 50].reshape(-1, 50, len(trains))
    residuals = (blocks - blocks.mean(1, keepdims=True)).reshape(-1, len(trains))
    matrices = {}
    for method, data in zip(METHODS, (residuals, counts)):
        matrices[method] = (standardized(data).T @ standardized(data)) / len(data)
    pair_rows, panels = [], []
    for area in (1, 2, 3):
        ids = np.flatnonzero(areas == area)
        ids = ids[np.argsort(clusters[ids])]
        n = len(ids)
        i, j = np.triu_indices(n, 1)
        block, whole = [matrices[m][np.ix_(ids, ids)][i, j] for m in METHODS]
        expected = [record["q"]["4"][area-1], record["diagnostics"]["raw_abs_r"][area-1]]
        np.testing.assert_allclose([np.abs(block).mean(), np.abs(whole).mean()],
                                   expected, atol=1e-6, rtol=0)
        panel = np.full((n, n), np.nan)
        panel[i, j], panel[j, i] = block, whole
        panels.append(panel)
        for ix, jx, b, w in zip(i, j, block, whole):
            pair_rows.append(dict(mouse=mouse, area=area, row_index=int(ix)+1,
                                  column_index=int(jx)+1, cluster_i=clusters[ids[ix]],
                                  cluster_j=clusters[ids[jx]], r_block_5s=float(b),
                                  r_whole_recording=float(w)))
    return panels, pair_rows


def draw_matrices(records):
    fig = plt.figure(figsize=(6.75, 7.0))
    fig.text(.055, .963, "Local spike-count correlations", fontsize=14, weight="bold")
    fig.text(.055, .929, "Upper right of diagonal   5 s block mean     /     Lower left   Whole-recording mean", fontsize=8)
    fig.text(.055, .903, "Both axes follow neuron ID within each area. The grey diagonal marks self-pairs.", fontsize=8)
    grid = fig.add_gridspec(3, 3, left=.118, right=.973, bottom=.13, top=.835,
                            wspace=.17, hspace=.38)
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#ababab")
    norm = colors.Normalize(-.4, .4)
    all_pairs, sources = [], []
    for row, mouse in enumerate(EXAMPLES):
        path = ROOT / f"source/derived_inputs/m{mouse:02d}.npz"
        panels, pair_rows = example_correlations(path, mouse, records[mouse-1])
        all_pairs.extend(pair_rows)
        sources.extend([path, ROOT / f"results/m{mouse:02d}.json"])
        for col, panel in enumerate(panels):
            ax = fig.add_subplot(grid[row, col])
            n = len(panel)
            ax.pcolormesh(np.arange(n+1), np.arange(n+1), panel, cmap=cmap, norm=norm,
                          linewidth=0, antialiased=False, edgecolors="face")
            ax.set(xlim=(0, n), ylim=(n, 0), aspect="equal", xticks=[], yticks=[])
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_color("#9a9a9a")
                spine.set_linewidth(.45)
            if row == 0:
                ax.set_title(f"Area {col+1}", fontsize=10, pad=7)
            if col == 0:
                ax.set_ylabel(f"Mouse {mouse:02d}", weight="bold", fontsize=9, labelpad=9)
            ax.set_xlabel(f"{n} units  ·  {n*(n-1)//2:,} pairs", labelpad=4)
    bar_ax = fig.add_axes([.28, .056, .46, .013])
    bar = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), cax=bar_ax,
                       orientation="horizontal", extend="both", ticks=[-.4, -.2, 0, .2, .4])
    bar_ax.set_title("Signed Pearson correlation (r)", fontweight="normal", pad=4)
    bar.outline.set_linewidth(.4)
    pairs_path = OUT / "example_neuron_pairs.csv"
    write_csv(pairs_path, all_pairs)
    save(fig, "example_matrices", sources + [pairs_path, ROOT / "analysis/spikes.py",
         ROOT / "analysis/ripple_plot_style.py"],
         "Signed 100 ms spike-count correlations. Upper triangle uses 5 s blocks, "
         "lower triangle the full recording. Colours saturate at ±0.4. "
         "Examples selected by mouse ID (01, 09, 18).")


def draw_cohort(records):
    rows, stats = [], []
    x = np.array([[r["q"]["4"], r["diagnostics"]["raw_abs_r"]] for r in records])
    assert x.shape == (18, 2, 3) and np.isfinite(x).all()
    for i, r in enumerate(records):
        for a, n in enumerate(r["meta"]["units"]):
            rows.append(dict(mouse=i+1, area=a+1, units=n, unique_pairs=n*(n-1)//2,
                             mean_abs_r_block_5s=x[i, 0, a], mean_abs_r_whole_recording=x[i, 1, a],
                             weight_in_area_mean=1/len(records)))
    cohort_path = OUT / "all_mice.csv"
    write_csv(cohort_path, rows)
    reported = json.loads((ROOT / "results/summary.json").read_text())["questions"][3]
    np.testing.assert_allclose(x[:, 0, :], reported["values"])
    np.testing.assert_allclose(x.mean(axis=0)[0], reported["means"])

    fig, axes = plt.subplots(1, 3, figsize=(6.75, 5.65), sharey=True, sharex=True)
    fig.subplots_adjust(left=.13, right=.976, top=.817, bottom=.145, wspace=.13)
    fig.text(.055, .944, "How each mouse contributes to the area mean", fontsize=14, weight="bold")
    style = [dict(marker="o", color=BLUE, markerfacecolor=BLUE),
             dict(marker="s", color=ORANGE, markerfacecolor="white")]
    handles = [Line2D([], [], linestyle="none", markersize=4, **s) for s in style]
    fig.legend(handles, ["5 s block mean", "Whole-recording mean"],
               loc="center left", bbox_to_anchor=(.05, .899), ncol=2, handlelength=1)
    mice = np.arange(1, 19)
    for a, ax in enumerate(axes):
        ax.set_title(f"Area {a+1}", fontsize=10, pad=5)
        ax.hlines(mice, 0, .225, colors="#efefef", linewidth=.45, zorder=0)
        ax.hlines(mice, x[:, 0, a], x[:, 1, a], color="#747474", lw=.85)
        for m, s in enumerate(style):
            ax.plot(x[:, m, a], mice, ls="none", ms=3.6, markeredgewidth=.8, **s)
            values = x[:, m, a]
            mean = values.mean()
            lo, hi = interval(values, seed=17004)
            stats.append(dict(area=a+1, centering=METHODS[m], mice=len(values), mean_abs_r=mean,
                              mouse_bootstrap_95_low=lo, mouse_bootstrap_95_high=hi))
            ax.errorbar(mean, 19.65 + .46*m, xerr=[[mean-lo], [hi-mean]], fmt="none",
                        ecolor=s["color"], linewidth=1, capsize=2)
            ax.plot(mean, 19.65 + .46*m, ls="none", ms=4, **s)
        ax.axhline(18.88, color="#bdbdbd", lw=.6)
        ax.set(xlim=(-.005, .23), ylim=(20.85, .35), xticks=[0, .05, .10, .15, .20])
        ax.set_xticklabels(["0", ".05", ".10", ".15", ".20"])
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks([*mice, 19.88], [f"{i:02d}" for i in mice] + ["Mean"])
    axes[0].set_ylabel("Mouse", labelpad=6)
    fig.text(.55, .072, "Within-area mean absolute correlation (|r|)", ha="center", fontsize=9)
    fig.text(.055, .021, "Each mouse has equal weight in the mean. Whiskers show 95% mouse-bootstrap intervals.", fontsize=8)
    stats_path = OUT / "area_means.csv"
    write_csv(stats_path, stats)
    sources = [ROOT / f"results/m{i:02d}.json" for i in mice]
    save(fig, "all_mice", sources + [cohort_path, stats_path, ROOT / "results/summary.json",
         ROOT / "analysis/summarize.py", ROOT / "analysis/ripple_plot_style.py"],
         "Each of 18 mice contributes one mean absolute correlation per area and method. "
         "The cohort mean gives each mouse a weight of 1/18. Intervals use 20,000 bootstrap draws.")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    records = [json.loads((ROOT / f"results/m{i:02d}.json").read_text()) for i in range(1, 19)]
    assert [r["meta"]["mouse"] for r in records] == list(range(1, 19))
    with cns_style():
        draw_matrices(records)
        draw_cohort(records)
