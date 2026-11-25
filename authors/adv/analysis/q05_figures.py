"""Reconstruct Q05 inter-area LFP coherency and plot its mouse-level evidence."""

import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.transforms import Bbox
import numpy as np
from scipy import signal, stats

from fields import FS
from ripple_plot_style import CNSPLOTS_COMMIT, cns_style
from summarize import ROOT, interval


OUT = ROOT / "output/q05-connectivity"
PAIRS = ((0, 1), (0, 2), (1, 2))
LABELS = ("1–2", "1–3", "2–3")
EXAMPLES = (1, 9, 18)
CONTRASTS = ((1, 2), (1, 0), (2, 0))
INK = "#223348"
COLORS = ("#3C5488", "#B54129", "#007563")
METRICS = ("absolute_imaginary_coherency", "magnitude_squared_coherence")


def write_table(stem, rows):
    path = OUT / f"{stem}.csv"
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return path


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(1 << 20), b""):
            h.update(part)
    return h.hexdigest()


def export(fig, name, tables, inputs):
    outputs = {}
    for ext in ("png", "pdf", "svg"):
        path = OUT / f"{name}.{ext}"
        fig.savefig(path, dpi=300, transparent=False, facecolor="white",
                    bbox_inches=Bbox.from_bounds(0, 0, *fig.get_size_inches()))
        outputs[path.name] = sha256(path)
    manifest = dict(size_inches=fig.get_size_inches().tolist(), style_commit=CNSPLOTS_COMMIT,
                    script_sha256=sha256(Path(__file__)), inputs_sha256=inputs,
                    tables_sha256={p.name: sha256(p) for p in tables}, outputs_sha256=outputs)
    (OUT / f"{name}_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    plt.close(fig)


def reconstruct():
    # Arrays have axes mouse, metric, area pair, frequency.
    spectra, spectral_rows, band_rows, inputs = [], [], [], {}
    for mouse in range(1, 19):
        lfp_path = ROOT / f"source/derived_inputs/m{mouse:02d}_lfp.npz"
        result_path = ROOT / f"results/m{mouse:02d}.json"
        result = json.loads(result_path.read_text())
        assert result["meta"]["mouse"] == mouse
        with np.load(lfp_path) as f:
            traces = [f[f"a{area}c1"] for area in (1, 2, 3)]
        assert len({len(t) for t in traces}) == 1 and all(np.isfinite(t).all() for t in traces)
        settings = dict(fs=FS, window="hann", nperseg=1000, noverlap=500)
        auto = [signal.welch(t, **settings)[1] for t in traces]
        pair_spectra = []
        for p, (a, b) in enumerate(PAIRS):
            frequency, cross = signal.csd(traces[a], traces[b], **settings)
            band = (frequency >= 4) & (frequency <= 30)
            bins = frequency[band]
            np.testing.assert_array_equal(bins, np.arange(4, 30.5, .5))
            coherency = cross[band] / np.sqrt(auto[a][band] * auto[b][band])
            measures = np.array([abs(coherency.imag), abs(coherency)**2])
            assert np.isfinite(measures).all() and measures.max() <= 1.00001
            saved = [result["q"]["5"][p], result["diagnostics"]["imag_control_msc"][p]]
            np.testing.assert_allclose(measures.mean(axis=-1, dtype=np.float64), saved, atol=1e-6, rtol=0)
            pair_spectra.append(measures)
            for hz, im, msc in zip(bins, *measures):
                spectral_rows.append(dict(mouse=mouse, pair=LABELS[p], frequency_hz=hz,
                                          absolute_imaginary_coherency=float(im),
                                          magnitude_squared_coherence=float(msc)))
            band_rows.append(dict(mouse=mouse, pair=LABELS[p], absolute_imaginary_coherency=saved[0],
                                  magnitude_squared_coherence=saved[1], weight=1/18))
        spectra.append(np.stack(pair_spectra, axis=1))
        for path in (lfp_path, result_path):
            inputs[str(path.relative_to(ROOT))] = sha256(path)
    for name in ("analysis/fields.py", "analysis/summarize.py", "analysis/ripple_plot_style.py",
                 "results/summary.json", "results/paired_contrasts.csv"):
        inputs[name] = sha256(ROOT / name)
    values = np.array([[r[k] for k in METRICS] for r in band_rows]).reshape(18, 3, 2).transpose(0, 2, 1)
    path_spectra = write_table("frequency_by_mouse", spectral_rows)
    path_values = write_table("band_means_by_mouse", band_rows)
    return bins, np.array(spectra), values, path_spectra, path_values, inputs


def summarize(values):
    rows, comparisons = [], []
    q5 = json.loads((ROOT / "results/summary.json").read_text())["questions"][4]
    np.testing.assert_allclose(values[:, 0], q5["values"])
    with (ROOT / "results/paired_contrasts.csv").open() as f:
        original = {(r["first"], r["second"]): np.array([float(r[k]) for k in ("delta", "lower", "upper")])
                    for r in csv.DictReader(f) if r["q"] == "5"}
    for m, metric in enumerate(METRICS):
        for p, label in enumerate(LABELS):
            x = values[:, m, p]
            lo, hi = interval(x, 17005)
            rows.append(dict(metric=metric, pair=label, n=18, mean=x.mean(), ci95_low=lo,
                             ci95_high=hi, mice_with_highest_value=int((values[:, m].argmax(1)==p).sum())))
            if m == 0:
                np.testing.assert_allclose([x.mean(), lo, hi], [q5["means"][p], *q5["ci"][p]])
        for a, b in CONTRASTS:
            d = values[:, m, a] - values[:, m, b]
            lo, hi = interval(d, 32005, 1-.05/3)
            p = float(stats.ttest_1samp(d, 0).pvalue)
            if m == 0:
                # CONTRASTS are oriented in descending mean order.
                if a < b:
                    expected = original[q5["labels"][a], q5["labels"][b]]
                else:
                    avg, low, high = original[q5["labels"][b], q5["labels"][a]]
                    expected = [-avg, -high, -low]
                np.testing.assert_allclose([d.mean(), lo, hi], expected)
            comparisons.append(dict(metric=metric, first_pair=LABELS[a], second_pair=LABELS[b], n=18,
                                    mean_difference=d.mean(), ci98_33_low=lo, ci98_33_high=hi,
                                    first_higher=int((d>0).sum()), paired_t_p=p, bonferroni_p=min(1,3*p)))
    return write_table("cohort_means", rows), write_table("paired_differences", comparisons), comparisons[:3]


def draw_matrices(values):
    fig = plt.figure(figsize=(7.6, 4.45))
    fig.text(.045, .935, "Connectivity between the three areas", fontsize=14, weight="bold")
    fig.text(.045, .878, "4–30 Hz band means from the middle LFP site in each area. Each cell gives one area pair.", fontsize=8.5)
    grid = fig.add_gridspec(2, 4, left=.083, right=.978, bottom=.105, top=.732, hspace=.94, wspace=.30)
    groups = [*(values[i-1] for i in EXAMPLES), values.mean(0)]
    for m, (name, limit) in enumerate([("Absolute imaginary coherency", .25), ("Magnitude-squared coherence", .65)]):
        cmap = plt.get_cmap(("Blues", "Purples")[m]).copy()
        cmap.set_bad("#eeeeee")
        norm = Normalize(0, limit)
        fig.text(.045, (.800, .392)[m], name, fontsize=9, weight="bold")
        for col, group in enumerate(groups):
            ax = fig.add_subplot(grid[m, col])
            data = np.full((3, 3), np.nan)
            for p, (a, b) in enumerate(PAIRS):
                data[a, b] = data[b, a] = group[m, p]
            ax.imshow(data, cmap=cmap, norm=norm, interpolation="nearest")
            for (i, j), score in np.ndenumerate(data):
                if i != j:
                    ax.text(j, i, f"{score:.3f}", ha="center", va="center", fontsize=7.6,
                            color="white" if norm(score) > .6 else "#192532")
            ax.set_xticks(range(3), ["1", "2", "3"])
            ax.set_yticks(range(3), ["1", "2", "3"])
            ax.tick_params(length=0, pad=2)
            ax.spines[:].set_visible(False)
            if m == 0:
                ax.set_title(f"Mouse {EXAMPLES[col]:02d}" if col < 3 else "18-mouse mean",
                             fontsize=8, pad=5)
            if col == 0:
                ax.set_ylabel("Area", labelpad=2)
    fig.text(.045, .027, "Axes index brain areas. Each matrix is symmetric. Grey cells mark self-pairs.", fontsize=8)
    return fig


def draw_spectra(bins, spectra):
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 4.85), sharex=True, sharey=True)
    fig.subplots_adjust(left=.105, right=.973, top=.775, bottom=.15, wspace=.19, hspace=.42)
    fig.text(.05, .938, "How connectivity varies across frequency", fontsize=14, weight="bold")
    styles = ("-", "--", "-.")
    handles = [Line2D([], [], color=c, ls=s, lw=1.6) for c, s in zip(COLORS, styles)]
    fig.legend(handles, [f"Areas {label}" for label in LABELS], ncol=3, loc="upper left",
               bbox_to_anchor=(.04, .905), frameon=False, fontsize=8)
    groups = [*(spectra[i-1, 0] for i in EXAMPLES), spectra[:, 0].mean(0)]
    upper = np.ceil(np.max(groups)*10)/10
    for ax, data, title in zip(axes.flat, groups, [*(f"Mouse {i:02d}" for i in EXAMPLES), "18-mouse mean"]):
        for series, color, style in zip(data, COLORS, styles):
            ax.plot(bins, series, color=color, ls=style, lw=1.35)
        ax.set(xlim=(4, 30), ylim=(0, upper), xticks=[4, 8, 12, 16, 20, 24, 30])
        ax.set_title(title, fontsize=9, loc="left", pad=4)
    fig.text(.031, .48, "Absolute imaginary coherency", ha="center", va="center", rotation=90, fontsize=8.5)
    fig.text(.539, .076, "Frequency (Hz)", ha="center", fontsize=8.5)
    fig.text(.05, .021, "Q5 averages the 53 frequency bins in each curve, from 4 to 30 Hz.", fontsize=8)
    return fig


def draw_mouse_evidence(values, comparisons):
    fig = plt.figure(figsize=(7.3, 5.6))
    fig.text(.045, .943, "Which area pair leads across mice?", fontsize=14, weight="bold")
    fig.text(.045, .891, "Each of the 18 mice contributes one 4–30 Hz estimate for every pair.", fontsize=8.5)
    fig.text(.065, .808, "Connectivity by mouse", fontsize=10, weight="bold")
    fig.text(.485, .808, "Within-mouse differences", fontsize=10, weight="bold")
    ax = fig.add_axes([.096, .110, .283, .635])
    x = values[:, 0]
    ax.imshow(x, cmap="Blues", vmin=0, vmax=.25, aspect="auto", interpolation="nearest")
    ax.set_xticks(range(3), LABELS)
    ax.xaxis.tick_top()
    ax.set_yticks(range(18), [f"{i:02d}" for i in range(1,19)])
    ax.tick_params(length=0, pad=3)
    ax.spines[:].set_visible(False)
    ax.set_ylabel("Mouse", labelpad=3)
    for mouse, row in enumerate(x):
        top_pair = row.argmax()
        ax.add_patch(Rectangle((top_pair-.48, mouse-.47), .96, .94, fill=False,
                               edgecolor="#192e46", linewidth=.8))
        for p, score in enumerate(row):
            ax.text(p, mouse, f"{score:.3f}", ha="center", va="center", fontsize=7,
                    color="white" if score>.15 else "#142531",
                    weight="bold" if p == top_pair else "normal")
    fig.text(.064, .060, "Boxes mark the highest pair in each mouse.", fontsize=7.5)
    forest = fig.add_axes([.50, .360, .454, .337])
    forest.axvline(0, color="#687380", lw=.8, ls="--", zorder=1)
    for k, ((a,b), r) in enumerate(zip(CONTRASTS, comparisons)):
        d = x[:, a] - x[:, b]
        y = 2-k
        order = np.argsort(d)
        # Alternate vertical positions to reveal overlapping mouse differences.
        offsets = np.resize(np.array([-.13, -.035, .06, .15]), len(d))
        forest.scatter(d[order], y + offsets, s=10, c="#b1bdc9", edgecolor="none", zorder=2)
        lo, hi, mid = r["ci98_33_low"], r["ci98_33_high"], r["mean_difference"]
        forest.errorbar(mid, y, xerr=[[mid-lo],[hi-mid]], fmt="D", markersize=4,
                        color=INK, lw=1.5, capsize=3, zorder=3)
        forest.text(.01, y+.29, f"({LABELS[a]}) − ({LABELS[b]})",
                    transform=forest.get_yaxis_transform(), fontsize=7.8, ha="left")
    forest.set(ylim=(-.47, 2.6), yticks=[], xlabel="Difference in absolute imaginary coherency")
    forest.spines["left"].set_visible(False)
    fig.text(.485, .209, "Grey points show individual mice.", fontsize=8)
    fig.text(.485, .166, "Diamonds show mean differences. Whiskers give", fontsize=8)
    fig.text(.485, .128, "98.33% paired mouse-bootstrap intervals.", fontsize=8)
    fig.text(.485, .067, "All three intervals include zero.", fontsize=9, weight="bold")
    return fig


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    bins, spectra, values, spectral_table, band_table, inputs = reconstruct()
    cohort_table, contrast_table, comparisons = summarize(values)
    with cns_style():
        export(draw_matrices(values), "area_matrices", [band_table, cohort_table], inputs)
        export(draw_spectra(bins, spectra), "frequency_profiles", [spectral_table], inputs)
        export(draw_mouse_evidence(values, comparisons), "paired_mouse_evidence",
               [band_table, cohort_table, contrast_table], inputs)
