"""Plot Q6 directed spike-count prediction scores and reproduce their controls."""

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
from scipy import stats

from ripple_plot_style import CNSPLOTS_COMMIT, cns_style
from spikes import directed
from summarize import ROOT, interval


OUT = ROOT / "output/q06-directed-connectivity"
DIRECTIONS = ((0, 1), (2, 1), (2, 0), (1, 0), (1, 2), (0, 2))
LABELS = tuple(f"{a+1} → {b+1}" for a, b in DIRECTIONS)
CONDITIONS = ("all_units", "matched_units", "time_reversed")
CONDITION_LABELS = ("All units", "Matched units", "Time reversed")
EXAMPLES = (1, 9, 18)
COLORS = ("#3C5488", "#007563", "#B54129")
INK = "#223348"
SCALE = 1000
CONTRASTS = ((0, 2), (0, 1), (2, 1))


def write_table(stem, rows):
    path = OUT / f"{stem}.csv"
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    return path


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def export(fig, stem, tables, sources):
    # Math text supplies the arrow glyph missing from the installed Helvetica font.
    for text in fig.findobj(matplotlib.text.Text):
        text.set_text(text.get_text().replace("→", r"$\rightarrow$"))
    outputs = {}
    for suffix in ("png", "pdf", "svg"):
        path = OUT / f"{stem}.{suffix}"
        fig.savefig(path, dpi=300, facecolor="white", transparent=False,
                    bbox_inches=Bbox.from_bounds(0, 0, *fig.get_size_inches()))
        outputs[path.name] = sha256(path)
    manifest = dict(size_inches=fig.get_size_inches().tolist(), style_commit=CNSPLOTS_COMMIT,
                    script_sha256=sha256(Path(__file__)), inputs_sha256=sources,
                    tables_sha256={p.name: sha256(p) for p in tables}, outputs_sha256=outputs,
                    score_definition="1000 * natural log(held-out SSE without source / with source)",
                    examples_selected_by_mouse_id=list(EXAMPLES))
    (OUT / f"{stem}_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    plt.close(fig)


def population(trains, indices, length):
    return np.stack([
        sum(np.bincount((trains[j] / .02).astype(int), minlength=length)[:length] for j in ids)
        for ids in indices
    ], axis=1)


def verify_from_inputs(mouse, record):
    path = ROOT / f"source/derived_inputs/m{mouse:02d}.npz"
    with np.load(path) as f:
        area = f["brain_area"]
        duration = f["n_samples"].item() / 500
        trains = np.split(f["spike_times"], f["spike_times_index"][:-1])
    trains = [t[(t >= 0) & (t < duration)] for t in trains]
    indices = [np.flatnonzero(area == a) for a in (1, 2, 3)]
    np.testing.assert_array_equal([len(i) for i in indices], record["meta"]["units"])
    length = int(duration / .02)
    pop = population(trains, indices, length)
    reconstructed = {"all_units": directed(pop),
                     "time_reversed": directed(pop[::-1])[:3]}
    n_match = min(12, *map(len, indices))
    rng = np.random.default_rng(7200 + mouse)
    draws = []
    for _ in range(4):
        groups = [rng.choice(i, n_match, replace=False) for i in indices]
        draws.append(directed(population(trains, groups, length))[:3])
    reconstructed["matched_units"] = np.mean(draws, axis=0)
    rows = []
    for condition, key in zip(CONDITIONS, ("six_directions", "yield_matched_flow", "time_reversed")):
        saved = np.array(record["diagnostics"][key])
        calculated = reconstructed[condition]
        np.testing.assert_allclose(calculated, saved, atol=1e-9, rtol=1e-6)
        for label, expected, actual in zip(LABELS, saved, calculated):
            rows.append(dict(mouse=mouse, condition=condition, direction=label,
                             saved_score=expected*SCALE, reconstructed_score=actual*SCALE,
                             absolute_difference=abs(actual-expected)*SCALE))
    print(f"Verified mouse {mouse:02d}", flush=True)
    return rows, path


def load_data():
    six, values, rows, checks, sources = [], [], [], [], {}
    for mouse in range(1, 19):
        path = ROOT / f"results/m{mouse:02d}.json"
        record = json.loads(path.read_text())
        assert record["meta"]["mouse"] == mouse
        np.testing.assert_allclose(record["q"]["6"], record["diagnostics"]["six_directions"][:3])
        flow = np.array(record["diagnostics"]["six_directions"]) * SCALE
        six.append(flow)
        matrix = np.array([flow[:3], np.array(record["diagnostics"]["yield_matched_flow"])*SCALE,
                           np.array(record["diagnostics"]["time_reversed"])*SCALE])
        values.append(matrix)
        for condition, scores in zip(CONDITIONS, [flow, *matrix[1:]]):
            for direction, score in zip(LABELS, scores):
                rows.append(dict(mouse=mouse, condition=condition, direction=direction, score=score,
                                 mouse_weight=1/18, matched_units_per_area=min(12, *record["meta"]["units"])))
        verified, input_path = verify_from_inputs(mouse, record)
        checks.extend(verified)
        for source in (path, input_path):
            sources[str(source.relative_to(ROOT))] = sha256(source)
    for name in ("analysis/spikes.py", "analysis/summarize.py", "analysis/ripple_plot_style.py",
                 "results/summary.json", "results/paired_contrasts.csv"):
        sources[name] = sha256(ROOT / name)
    return np.array(six), np.array(values), write_table("scores_by_mouse", rows), write_table("reconstruction_checks", checks), sources


def summarize(six, values):
    q6 = json.loads((ROOT / "results/summary.json").read_text())["questions"][5]
    np.testing.assert_allclose(values[:, 0], q6["values"])
    assert values.shape == (18, 3, 3) and np.isfinite(values).all()
    with (ROOT / "results/paired_contrasts.csv").open() as f:
        original = {(r["first"], r["second"]): [float(r[k]) for k in ("delta", "lower", "upper")]
                    for r in csv.DictReader(f) if r["q"] == "6"}
    rows, comparisons = [], []
    for c, condition in enumerate(CONDITIONS):
        data = six if c == 0 else values[:, c]
        for p, column in enumerate(data.T):
            lo, hi = interval(column, 17006)
            rows.append(dict(condition=condition, direction=LABELS[p], mice=18,
                             mean_score=column.mean(), ci95_low=lo, ci95_high=hi))
            if c == 0 and p < 3:
                np.testing.assert_allclose([column.mean(), lo, hi], [q6["means"][p], *q6["ci"][p]])
        for a, b in CONTRASTS:
            diff = values[:, c, a]-values[:, c, b]
            lo, hi = interval(diff, 32006, 1-.05/3)
            pvalue = stats.ttest_1samp(diff, 0).pvalue
            comparisons.append(dict(condition=condition, first=LABELS[a], second=LABELS[b],
                                    mean_difference=diff.mean(), ci98_33_low=lo, ci98_33_high=hi,
                                    mice_first_higher=int((diff > 0).sum()), paired_t_p=pvalue,
                                    bonferroni_t_p=min(1, 3*pvalue)))
            if c == 0:
                if a < b:
                    expected = original[LABELS[a], LABELS[b]]
                else:
                    mean, lower, upper = original[LABELS[b], LABELS[a]]
                    expected = [-mean, -upper, -lower]
                np.testing.assert_allclose([diff.mean(), lo, hi], expected)
    return write_table("cohort_estimates", rows), write_table("paired_comparisons", comparisons), comparisons[:3]


def matrix_figure(six):
    fig = plt.figure(figsize=(7.6, 3.65))
    fig.text(.045, .902, "Directed prediction between the three areas", fontsize=14, weight="bold")
    fig.text(.045, .825, "Rows give the source area. Columns give the target. Positive scores favor adding the source history.", fontsize=8.3)
    grid = fig.add_gridspec(1, 4, left=.088, right=.977, top=.695, bottom=.35, wspace=.29)
    norm = Normalize(-36, 36)
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#ebebeb")
    groups = [*(six[m-1] for m in EXAMPLES), six.mean(axis=0)]
    for col, scores in enumerate(groups):
        ax = fig.add_subplot(grid[col])
        panel = np.full((3, 3), np.nan)
        for (a, b), score in zip(DIRECTIONS, scores):
            panel[a, b] = score
        ax.imshow(panel, cmap=cmap, norm=norm, interpolation="nearest")
        for (a, b), score in np.ndenumerate(panel):
            if a != b:
                ax.text(b, a, f"{score:.2f}", ha="center", va="center", fontsize=7.5,
                        color="white" if abs(score) > 24 else "#1e2a36")
        ax.set_xticks(range(3), ["1", "2", "3"])
        ax.set_yticks(range(3), ["1", "2", "3"])
        ax.set_xlabel("Target area", labelpad=3)
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
        ax.set_title(f"Mouse {EXAMPLES[col]:02d}" if col < 3 else "18-mouse mean", fontsize=8.5, pad=6)
        if col == 0:
            ax.set_ylabel("Source area", labelpad=4)
    cax = fig.add_axes([.34, .155, .39, .024])
    bar = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax,
                       orientation="horizontal", ticks=[-30, 0, 30])
    bar.outline.set_linewidth(.4)
    fig.text(.535, .213, "1,000 × ln(SSE without source / SSE with source)", fontsize=8, ha="center")
    fig.text(.045, .025, "All six directions are shown. Q6 compares 1 → 2, 3 → 2, and 3 → 1.", fontsize=8)
    return fig


def mouse_figure(values, comparisons):
    fig = plt.figure(figsize=(7.3, 5.6))
    fig.text(.045, .943, "Which direction leads across mice?", fontsize=14, weight="bold")
    fig.text(.045, .891, "Held-out prediction scores use five 20 ms history bins. Each mouse contributes equally.", fontsize=8.5)
    fig.text(.065, .808, "Scores by mouse", fontsize=10, weight="bold")
    fig.text(.49, .808, "Within-mouse comparisons", fontsize=10, weight="bold")
    ax = fig.add_axes([.096, .110, .283, .635])
    x = values[:, 0]
    ax.imshow(x, cmap="RdBu_r", norm=Normalize(-36, 36), aspect="auto", interpolation="nearest")
    ax.set_xticks(range(3), [label.replace("→", r"$\rightarrow$") for label in LABELS[:3]])
    ax.xaxis.tick_top()
    ax.set_yticks(range(18), [f"{i:02d}" for i in range(1, 19)])
    ax.tick_params(length=0, pad=3)
    ax.spines[:].set_visible(False)
    ax.set_ylabel("Mouse", labelpad=3)
    for mouse, row in enumerate(x):
        top = row.argmax()
        ax.add_patch(Rectangle((top-.48, mouse-.47), .96, .94, fill=False, edgecolor=INK, linewidth=.8))
        for p, score in enumerate(row):
            ax.text(p, mouse, f"{score:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(score) > 24 else "#142531", weight="bold" if p == top else "normal")
    fig.text(.064, .060, "Boxes mark the largest of the three offered scores.", fontsize=7.2)
    forest = fig.add_axes([.50, .360, .454, .337])
    forest.axvline(0, color="#687380", lw=.8, ls="--", zorder=1)
    for k, ((a, b), row) in enumerate(zip(CONTRASTS, comparisons)):
        diff = x[:, a]-x[:, b]
        order = np.argsort(diff)
        y = 2-k
        offsets = np.resize(np.array([-.13, -.035, .06, .15]), len(diff))
        forest.scatter(diff[order], y+offsets, s=10, c="#b1bdc9", edgecolor="none", zorder=2)
        mid, low, high = row["mean_difference"], row["ci98_33_low"], row["ci98_33_high"]
        forest.errorbar(mid, y, xerr=[[mid-low], [high-mid]], fmt="D", markersize=4,
                        color=INK, lw=1.5, capsize=3, zorder=3)
        forest.text(.01, y+.29, f"({LABELS[a]}) − ({LABELS[b]})",
                    transform=forest.get_yaxis_transform(), fontsize=7.8)
    forest.set(ylim=(-.47, 2.6), yticks=[], xlabel="Difference in score (1,000 × log ratio)")
    forest.spines["left"].set_visible(False)
    fig.text(.49, .209, "Grey points show individual mice.", fontsize=8)
    fig.text(.49, .166, "Diamonds show mean differences. Whiskers give", fontsize=8)
    fig.text(.49, .128, "98.33% paired mouse-bootstrap intervals.", fontsize=8)
    fig.text(.49, .067, "The lead of 1 → 2 over 3 → 1 remains uncertain.", fontsize=8.7, weight="bold")
    return fig


def control_figure(values):
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 4.55), sharey=True)
    fig.subplots_adjust(left=.105, right=.974, top=.765, bottom=.25, wspace=.19)
    fig.text(.045, .931, "Neuron-count matching and time reversal", fontsize=14, weight="bold")
    fig.text(.045, .873, "Each line follows the same mouse. Large diamonds show the equally weighted cohort means.", fontsize=8.4)
    offsets = np.linspace(-.075, .075, 18)
    for direction, ax in enumerate(axes):
        data = values[:, :, direction]
        for mouse, row in enumerate(data):
            ax.plot(np.arange(3)+offsets[mouse], row, lw=.65, color="#b8c2ca", alpha=.65, zorder=1)
        for condition, marker in enumerate(("o", "s", "^")):
            color = COLORS[condition]
            ax.scatter(condition+offsets, data[:, condition], s=10, marker=marker, color=color, alpha=.75, zorder=2)
            mid = data[:, condition].mean()
            lo, hi = interval(data[:, condition], 17006)
            ax.errorbar(condition, mid, yerr=[[mid-lo], [hi-mid]], fmt="D", ms=5,
                        color=color, markeredgecolor="white", markeredgewidth=.6, lw=1.6, capsize=3, zorder=3)
        ax.axhline(0, color="#6f7a83", ls="--", lw=.7, zorder=0)
        ax.set(xlim=(-.26, 2.25), ylim=(-20, 42), xticks=[0, 1, 2], yticks=[-20, 0, 20, 40])
        ax.set_xticklabels(CONDITION_LABELS, rotation=28, ha="right")
        ax.set_title(LABELS[direction], fontsize=11, pad=8)
    axes[0].set_ylabel("Score (1,000 × log error ratio)", labelpad=5)
    fig.text(.045, .078, "Matched estimates average four draws with 5–12 units per area, using the same count within each mouse.", fontsize=8)
    fig.text(.045, .028, "Time reversal flips the population traces before fitting. Whiskers show 95% mouse-bootstrap intervals.", fontsize=8)
    return fig


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    six, values, table, checks, sources = load_data()
    cohort, contrasts, comparisons = summarize(six, values)
    with cns_style():
        export(matrix_figure(six), "directed_matrices", [table, cohort, checks], sources)
        export(mouse_figure(values, comparisons), "paired_mouse_evidence", [table, contrasts], sources)
        export(control_figure(values), "sensitivity_controls", [table, cohort], sources)
