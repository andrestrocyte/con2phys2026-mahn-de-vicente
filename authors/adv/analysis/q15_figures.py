"""Reconstruct trial-window permutation entropy and visualize the Q15 evidence."""

import csv
import hashlib
import itertools
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle
from matplotlib.transforms import Bbox
import numpy as np
from pypdf import PdfReader, PdfWriter

from ripple_plot_style import CNSPLOTS_COMMIT, cns_style
from summarize import ROOT, interval


OUT = ROOT / "output/q15-complexity"
COLORS = ("#3C5488", "#B54129", "#007563")
PAIRS = ((0, 2), (0, 1), (2, 1))
PATTERNS = np.array(list(itertools.permutations(range(5))))
BASE5 = 5 ** np.arange(4, -1, -1)
PATTERN_CODES = PATTERNS @ BASE5
INK = "#223348"
FS = 500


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
        for part in iter(lambda: f.read(1 << 20), b""):
            h.update(part)
    return h.hexdigest()


def export(fig, stem, tables, inputs):
    outputs = {}
    for suffix in ("png", "pdf", "svg"):
        path = OUT / f"{stem}.{suffix}"
        fig.savefig(path, dpi=300, transparent=False, facecolor="white",
                    bbox_inches=Bbox.from_bounds(0, 0, *fig.get_size_inches()))
        outputs[path.name] = sha256(path)
    manifest = dict(size_inches=fig.get_size_inches().tolist(), style_commit=CNSPLOTS_COMMIT,
                    script_sha256=sha256(Path(__file__)), inputs_sha256=inputs,
                    tables_sha256={p.name: sha256(p) for p in tables}, outputs_sha256=outputs)
    (OUT / f"{stem}_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    plt.close(fig)


def ordinal_histogram(x, starts, ends, delay):
    """Count rank orders directly, independently of fields.ordinal's Lehmer code."""
    count = len(x)-4*delay
    timeline = np.zeros(count+1, dtype=np.int32)
    left = np.clip(np.ceil(starts*FS).astype(int), 0, count)
    right = np.maximum(left, np.minimum(count, np.ceil(ends*FS).astype(int)-4*delay))
    np.add.at(timeline, left, 1)
    np.add.at(timeline, right, -1)
    inside = timeline[:-1].cumsum() > 0
    frames = np.lib.stride_tricks.sliding_window_view(x, 4*delay+1)[:, ::delay][inside]
    assert frames.shape[1] == 5 and len(frames) > 0
    orders = frames.argsort(axis=1, kind="stable")
    ordered_values = np.take_along_axis(frames, orders, axis=1)
    valid = np.all(np.diff(ordered_values, axis=1) > 0, axis=1)
    codes = orders[valid] @ BASE5
    hist = np.bincount(codes, minlength=5**5)[PATTERN_CODES]
    assert hist.sum() == valid.sum()
    probability = hist[hist > 0]/hist.sum()
    entropy = -(probability*np.log2(probability)).sum()/np.log2(120)
    return hist, entropy, len(frames)


def reconstruct():
    site_rows, pattern_rows, snippet_rows, inputs = [], [], [], {}
    values, histograms, snippets = [], {}, {}
    for mouse in range(1, 19):
        spike_path = ROOT / f"source/derived_inputs/m{mouse:02d}.npz"
        lfp_path = ROOT / f"source/derived_inputs/m{mouse:02d}_lfp.npz"
        result_path = ROOT / f"results/m{mouse:02d}.json"
        result = json.loads(result_path.read_text())
        assert result["meta"]["mouse"] == mouse
        with np.load(spike_path) as f:
            starts, ends = f["stim_start"], f["stop_time"]
            duration = f["n_samples"].item()/FS
        eligible = np.isfinite(starts) & np.isfinite(ends) & (starts >= 0) & (ends <= duration) & (ends > starts)
        starts, ends = starts[eligible], ends[eligible]
        mouse_entropy = np.empty((2, 3, 3))
        keep = np.empty((3, 3))
        with np.load(lfp_path) as f:
            for area in range(1, 4):
                for depth in range(3):
                    x = f[f"a{area}c{depth}"]
                    assert np.isfinite(x).all()
                    for spacing, delay in enumerate((2, 8)):
                        hist, entropy, candidates = ordinal_histogram(x, starts, ends, delay)
                        histograms[mouse, area, depth, delay] = hist
                        mouse_entropy[spacing, area-1, depth] = entropy
                        if spacing == 0:
                            keep[area-1, depth] = hist.sum()/candidates
                        site_rows.append(dict(mouse=mouse, area=area, depth_rank=depth, spacing_ms=delay*2,
                                              pattern_span_ms=delay*8, eligible_frames=candidates,
                                              untied_frames=int(hist.sum()), normalized_entropy=entropy))
                        for order, number in zip(PATTERNS, hist):
                            pattern_rows.append(dict(mouse=mouse, area=area, depth_rank=depth, spacing_ms=delay*2,
                                                     sample_indices_in_ascending_voltage=" ".join(map(str, order+1)),
                                                     count=int(number), probability=float(number/hist.sum())))
                    if mouse == 1 and depth == 1:
                        # Use the first trial with at least 300 ms after stimulus onset.
                        trial = np.flatnonzero(ends-starts >= .3)[0]
                        origin = int(np.ceil(starts[trial]*FS))
                        ix = np.arange(origin+90, origin+131)
                        snippets[area] = ((ix-origin)/FS*1000, x[ix]*1e6)
                        for j in ix:
                            snippet_rows.append(dict(mouse=1, area=area, depth_rank=1,
                                                     time_after_stimulus_ms=(j-origin)/FS*1000,
                                                     voltage_uv=float(x[j]*1e6),
                                                     selected_pattern_sample=bool(j in origin+np.arange(100, 109, 2))))
        means = mouse_entropy.mean(axis=2)
        np.testing.assert_allclose(means[0], result["q"]["15"], atol=1e-12, rtol=0)
        np.testing.assert_allclose(means[1], result["diagnostics"]["slow_entropy"], atol=1e-12, rtol=0)
        np.testing.assert_allclose(keep.mean(axis=1), result["diagnostics"]["untied_fraction"], atol=1e-12, rtol=0)
        values.append(means)
        for path in (spike_path, lfp_path, result_path):
            inputs[str(path.relative_to(ROOT))] = sha256(path)
        print(f"Reconstructed Q15 mouse {mouse:02d}", flush=True)
    for name in ("analysis/fields.py", "analysis/summarize.py", "analysis/ripple_plot_style.py",
                 "results/summary.json", "results/paired_contrasts.csv"):
        inputs[name] = sha256(ROOT / name)
    tables = [write_table("site_entropy", site_rows), write_table("ordinal_pattern_counts", pattern_rows),
              write_table("example_lfp_trace", snippet_rows)]
    return np.array(values), histograms, snippets, tables, inputs


def summarize(values):
    q15 = json.loads((ROOT / "results/summary.json").read_text())["questions"][14]
    np.testing.assert_allclose(values[:, 0], q15["values"], atol=1e-12, rtol=0)
    estimates, contrasts, mice = [], [], []
    with (ROOT / "results/paired_contrasts.csv").open() as f:
        original = {(r["first"], r["second"]): [float(r[k]) for k in ("delta", "lower", "upper")]
                    for r in csv.DictReader(f) if r["q"] == "15"}
    for spacing, ms in enumerate((4, 16)):
        for area in range(3):
            x = values[:, spacing, area]
            lo, hi = interval(x, 17015)
            estimates.append(dict(spacing_ms=ms, area=area+1, mice=18, mean_entropy=x.mean(),
                                  ci95_low=lo, ci95_high=hi))
            if spacing == 0:
                np.testing.assert_allclose([x.mean(), lo, hi], [q15["means"][area], *q15["ci"][area]],
                                           atol=1e-12, rtol=0)
            for mouse, value in enumerate(x, 1):
                mice.append(dict(mouse=mouse, area=area+1, spacing_ms=ms, normalized_entropy=value,
                                 mouse_weight=1/18))
        for a, b in PAIRS:
            diff = values[:, spacing, a]-values[:, spacing, b]
            lo, hi = interval(diff, 32015, 1-.05/3)
            contrasts.append(dict(spacing_ms=ms, first_area=a+1, second_area=b+1, mean_difference=diff.mean(),
                                  ci98_33_low=lo, ci98_33_high=hi, mice_first_higher=int((diff > 0).sum())))
            if spacing == 0:
                if a < b:
                    expected = original[f"Area {a+1}", f"Area {b+1}"]
                else:
                    mid, low, high = original[f"Area {b+1}", f"Area {a+1}"]
                    expected = [-mid, -high, -low]
                np.testing.assert_allclose([diff.mean(), lo, hi], expected, atol=1e-12, rtol=0)
    return [write_table("mouse_area_entropy", mice), write_table("cohort_estimates", estimates),
            write_table("paired_comparisons", contrasts)], contrasts[:3]


def pattern_figure(histograms, snippets):
    fig, axes = plt.subplots(2, 3, figsize=(7.5, 5.4))
    fig.subplots_adjust(left=.105, right=.973, top=.775, bottom=.155, wspace=.28, hspace=.62)
    fig.text(.045, .94, "LFP traces and their temporal patterns", fontsize=14, weight="bold")
    fig.text(.045, .884, "Mouse 01, middle site in each area. Dots are five samples 4 ms apart, spanning 16 ms.", fontsize=8.5)
    fig.text(.045, .838, "The lower panels use all stimulus-to-trial-end windows in this recording.", fontsize=8)
    for area in (1, 2, 3):
        ax = axes[0, area-1]
        time, voltage = snippets[area]
        select = np.isclose(time[:, None], [200, 204, 208, 212, 216]).any(axis=1)
        assert select.sum() == 5
        ax.axvspan(200, 216, color="#edf1f5")
        ax.plot(time, voltage, color=COLORS[area-1], lw=1.15)
        ax.plot(time[select], voltage[select], "o", ms=3.6, c=INK)
        order = np.argsort(voltage[select])+1
        ax.text(.03, .97, "Ascending samples "+" ".join(map(str, order)), transform=ax.transAxes,
                ha="left", va="top", fontsize=6.5, bbox=dict(facecolor="white", edgecolor="none", alpha=.85, pad=1))
        ax.set(xlim=(180, 260), xticks=[180, 220, 260], xlabel="Time after stimulus (ms)")
        ax.set_title(f"Area {area}", fontsize=10, pad=6)
        if area == 1:
            ax.set_ylabel("LFP voltage (µV)")
        hist = histograms[1, area, 1, 2]
        p = np.sort(hist/hist.sum())[::-1]
        h = -(p[p>0]*np.log2(p[p>0])).sum()/np.log2(120)
        ax = axes[1, area-1]
        ax.plot(np.arange(1, 121), p*100, color=COLORS[area-1], lw=1.4)
        ax.axhline(100/120, color="#7e8993", ls="--", lw=.7)
        ax.set(xlim=(1, 120), yscale="log", ylim=(.01, 20), xticks=[1, 40, 80, 120],
               xlabel="Pattern rank by frequency")
        ax.set_yticks([.01, .1, 1, 10], ["0.01", "0.1", "1", "10"])
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_title(f"Site entropy {h:.3f}", fontsize=8.5, pad=5)
        if area == 1:
            ax.set_ylabel("Pattern frequency (%)")
    fig.text(.045, .07, "Patterns record voltage order across five samples. There are 5! = 120 possible orders.", fontsize=8)
    fig.text(.045, .025, "The dashed line marks uniform pattern frequencies. Q15 averages site entropies, then gives each mouse equal weight.", fontsize=8)
    return fig


def mouse_figure(values, comparisons):
    fig = plt.figure(figsize=(7.3, 5.6))
    fig.text(.045, .943, "Area 1 has the highest entropy in every mouse", fontsize=14, weight="bold")
    fig.text(.045, .891, "Five-sample patterns at 4 ms spacing. Each value averages three LFP sites within one mouse.", fontsize=8.4)
    fig.text(.065, .808, "Normalized entropy by mouse", fontsize=10, weight="bold")
    fig.text(.51, .808, "Within-mouse comparisons", fontsize=10, weight="bold")
    x = values[:, 0]
    ax = fig.add_axes([.096, .110, .283, .635])
    ax.imshow(x, cmap="Blues", norm=Normalize(.79, .93), aspect="auto", interpolation="nearest")
    ax.set_xticks(range(3), ["Area 1", "Area 2", "Area 3"])
    ax.xaxis.tick_top()
    ax.set_yticks(range(18), [f"{m:02d}" for m in range(1, 19)])
    ax.tick_params(length=0, pad=3)
    ax.spines[:].set_visible(False)
    ax.set_ylabel("Mouse", labelpad=3)
    for mouse, row in enumerate(x):
        top = row.argmax()
        ax.add_patch(Rectangle((top-.48, mouse-.47), .96, .94, fill=False, edgecolor=INK, linewidth=.8))
        for a, value in enumerate(row):
            ax.text(a, mouse, f"{value:.3f}", ha="center", va="center", fontsize=7,
                    weight="bold" if a == top else "normal", color="white" if value > .875 else "#142531")
    fig.text(.064, .058, "Boxes mark the highest entropy in each mouse.", fontsize=7.3)
    forest = fig.add_axes([.50, .360, .454, .337])
    forest.axvline(0, color="#687380", lw=.8, ls="--", zorder=1)
    for k, ((a, b), row) in enumerate(zip(PAIRS, comparisons)):
        diff = x[:, a]-x[:, b]
        order = np.argsort(diff)
        y = 2-k
        offsets = np.resize(np.array([-.13, -.035, .06, .15]), len(diff))
        forest.scatter(diff[order], y+offsets, s=10, c="#b1bdc9", edgecolor="none", zorder=2)
        mid, low, high = row["mean_difference"], row["ci98_33_low"], row["ci98_33_high"]
        forest.errorbar(mid, y, xerr=[[mid-low], [high-mid]], fmt="D", ms=4,
                        color=INK, lw=1.5, capsize=3, zorder=3)
        forest.text(.01, y+.29, f"Area {a+1} − Area {b+1}", transform=forest.get_yaxis_transform(), fontsize=7.8)
    forest.set(ylim=(-.47, 2.6), yticks=[], xlabel="Difference in normalized entropy")
    forest.spines["left"].set_visible(False)
    fig.text(.50, .209, "Grey points show individual mice.", fontsize=8)
    fig.text(.50, .166, "Diamonds show mean differences. Whiskers give", fontsize=8)
    fig.text(.50, .128, "98.33% paired mouse-bootstrap intervals.", fontsize=8)
    fig.text(.50, .067, "Both Area 1 comparisons lie above zero.", fontsize=8.8, weight="bold")
    return fig


def spacing_figure(values):
    fig, axes = plt.subplots(1, 3, figsize=(7.3, 4.4), sharey=True)
    fig.subplots_adjust(left=.105, right=.974, top=.745, bottom=.225, wspace=.22)
    fig.text(.045, .935, "Area 1 retains its lead at wider sample spacing", fontsize=14, weight="bold")
    fig.text(.045, .874, "Each line follows one mouse. Diamonds show the mean and 95% mouse-bootstrap interval.", fontsize=8.3)
    offsets = np.linspace(-.04, .04, 18)
    for area, ax in enumerate(axes):
        for mouse, row in enumerate(values[:, :, area]):
            ax.plot(np.arange(2)+offsets[mouse], row, color="#bac3cb", lw=.7, alpha=.8, zorder=1)
        for spacing, marker in enumerate(("o", "s")):
            points = values[:, spacing, area]
            ax.scatter(spacing+offsets, points, color=COLORS[area], marker=marker, s=12, alpha=.7, zorder=2)
            mid = points.mean()
            lo, hi = interval(points, 17015)
            ax.errorbar(spacing, mid, yerr=[[mid-lo], [hi-mid]], fmt="D", ms=5, color=COLORS[area],
                        markeredgecolor="white", markeredgewidth=.6, capsize=3, lw=1.4, zorder=3)
        ax.set(xlim=(-.15, 1.15), ylim=(.78, 1.005), xticks=[0, 1], yticks=[.8, .85, .9, .95, 1])
        ax.set_xticklabels(["4 ms spacing\n16 ms pattern", "16 ms spacing\n64 ms pattern"], fontsize=7)
        ax.set_title(f"Area {area+1}", fontsize=10, pad=8)
        ax.set_xlabel("Spacing between the five samples", labelpad=9, fontsize=7)
    axes[0].set_ylabel("Normalized permutation entropy", labelpad=5)
    fig.text(.045, .072, "Cohort means at 4 ms are 0.901 / 0.827 / 0.834. At 16 ms they are 0.967 / 0.941 / 0.949.", fontsize=8)
    fig.text(.045, .025, "Entropy is computed within stimulus-to-trial-end windows. The maximum normalized entropy is 1.", fontsize=8)
    return fig


def packet():
    source = ROOT / "output/pdf/con2phys-questionnaire.pdf"
    reader = PdfReader(source)
    widgets = [a.get_object() for a in reader.pages[14]["/Annots"][:4]]
    assert [w["/AS"] != "/Off" for w in widgets] == [True, False, False, False]
    writer = PdfWriter()
    writer.append(source, pages=[14], outline_item="Q15 - Area 1 selected")
    for name, title in [
        ("lfp_patterns", "LFP traces and ordinal pattern distributions"),
        ("paired_mouse_evidence", "All 18 mice and paired comparisons"),
        ("spacing_sensitivity", "Four and sixteen millisecond sample spacing"),
    ]:
        writer.append(OUT / f"{name}.pdf", outline_item=title)
    writer.add_metadata({"/Title": "Q15 - Area 1 answer and supporting evidence",
                         "/Subject": "Stimulus-to-trial-end LFP permutation entropy in 18 mice"})
    target = ROOT / "output/pdf/q15_area1_answer_and_evidence.pdf"
    writer.write(target)
    result = PdfReader(target)
    assert len(result.pages) == 4
    assert result.get_fields()["q15choice"]["/V"] == reader.get_fields()["q15choice"]["/V"]
    print(f"Saved {target}", flush=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    values, histograms, snippets, tables, inputs = reconstruct()
    cohort_tables, comparisons = summarize(values)
    with cns_style():
        export(pattern_figure(histograms, snippets), "lfp_patterns", tables, inputs)
        export(mouse_figure(values, comparisons), "paired_mouse_evidence", cohort_tables, inputs)
        export(spacing_figure(values), "spacing_sensitivity", cohort_tables[:2], inputs)
    packet()
