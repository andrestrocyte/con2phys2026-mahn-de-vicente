"""Visualize Q9 firing-output proxies, sampled waveform classes and LFP slopes."""

import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.transforms import Bbox
import numpy as np
from scipy import signal

from ripple_plot_style import CNSPLOTS_COMMIT, cns_style
from summarize import ROOT, interval


OUT = ROOT / "output/q09-ei-proxies"
EXAMPLES = (1, 9, 18)
PAIRS = ((0, 1), (0, 2), (1, 2))
AREA_COLORS = ("#3C5488", "#B54129", "#007563")
STYLES = ("-", "--", "-.")
BROAD, NARROW = "#3C5488", "#B54129"
INK = "#223348"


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


def export(fig, stem, tables, inputs):
    outputs = {}
    for suffix in ("png", "pdf", "svg"):
        path = OUT / f"{stem}.{suffix}"
        fig.savefig(path, dpi=300, transparent=False, facecolor="white",
                    bbox_inches=Bbox.from_bounds(0, 0, *fig.get_size_inches()))
        outputs[path.name] = sha256(path)
    manifest = dict(size_inches=fig.get_size_inches().tolist(), style_commit=CNSPLOTS_COMMIT,
                    script_sha256=sha256(Path(__file__)), inputs_sha256=inputs,
                    tables_sha256={p.name: sha256(p) for p in tables}, outputs_sha256=outputs,
                    example_mouse_ids=list(EXAMPLES))
    (OUT / f"{stem}_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    plt.close(fig)


def reconstruct():
    units, populations, spectral_rows, inputs, spectra, slopes = [], [], [], {}, [], []
    for mouse in range(1, 19):
        result_path = ROOT / f"results/m{mouse:02d}.json"
        spike_path = ROOT / f"source/derived_inputs/m{mouse:02d}.npz"
        field_path = ROOT / f"source/derived_inputs/m{mouse:02d}_lfp.npz"
        record = json.loads(result_path.read_text())
        assert record["meta"]["mouse"] == mouse
        with np.load(spike_path) as f:
            area, clusters = f["brain_area"], f["cluster_id"]
            waves = f["waveform_mean"].astype(float)
            waves -= np.median(waves[:, :15], axis=1)[:, None]
            trough = waves.argmin(1)
            peak = np.array([j+np.argmax(w[j:min(j+46, len(w))]) for j, w in zip(trough, waves)])
            widths = (peak-trough)/30
            valid = (trough > 0) & (trough < waves.shape[1]-15) & (peak > trough) & (waves.min(1) < 0)
            narrow = valid & (widths <= .35)
            trains = np.split(f["spike_times"], f["spike_times_index"][:-1])
            duration = f["n_samples"].item()/500
            rates = np.array([np.count_nonzero((t >= 0) & (t < duration))/duration for t in trains])
        for i in range(len(area)):
            label = "unclassified"
            if valid[i]:
                label = "narrow" if narrow[i] else "broad"
            units.append(dict(mouse=mouse, area=int(area[i]), cluster_id=int(clusters[i]),
                              trough_to_peak_ms=widths[i], firing_rate_hz=rates[i], waveform_class=label))
        for a in range(1, 4):
            broad = (area == a) & valid & ~narrow
            thin = (area == a) & narrow
            broad_rate, narrow_rate = rates[broad].sum(), rates[thin].sum()
            score = np.log2((broad_rate+1)/(narrow_rate+1))
            np.testing.assert_allclose(score, record["q"]["9"][a-1], atol=1e-10)
            np.testing.assert_equal(int(broad.sum()+thin.sum()), record["diagnostics"]["classified"][a-1])
            populations.append(dict(mouse=mouse, area=a, broad_units=int(broad.sum()), narrow_units=int(thin.sum()),
                                    unclassified_units=int(((area == a) & ~valid).sum()),
                                    broad_rate_sum_hz=broad_rate, narrow_rate_sum_hz=narrow_rate,
                                    regularizer_hz=1, log2_rate_ratio=score, mouse_weight=1/18))
        mouse_spectra, mouse_slopes = [], []
        with np.load(field_path) as f:
            for a in range(1, 4):
                traces = np.stack([f[f"a{a}c{j}"] for j in range(3)])
                frequency, power = signal.welch(traces, fs=500, nperseg=1000, noverlap=500, axis=1)
                use = ((frequency >= 30) & (frequency <= 70) &
                       (abs(frequency-50) > 2) & (abs(frequency-60) > 2))
                fits = np.array([np.polyfit(np.log10(frequency[use]), np.log10(p[use]), 1) for p in power])
                slope = fits[:, 0].mean()
                np.testing.assert_allclose(slope, record["diagnostics"]["q9_psd_slope"][a-1], atol=1e-6)
                band = (frequency >= 30) & (frequency <= 70)
                hz = frequency[band]
                # The geometric mean preserves the mean of the three fitted log-log slopes.
                log_shape = np.log10(power[:, band])-np.log10(power[:, frequency == 30])
                shape = np.power(10, log_shape.mean(0))
                mouse_spectra.append(shape)
                mouse_slopes.append(slope)
                for j, power_site in enumerate(power):
                    for k, bin_index in enumerate(np.flatnonzero(band)):
                        spectral_rows.append(dict(mouse=mouse, area=a, depth_rank=j,
                                                  frequency_hz=float(frequency[bin_index]),
                                                  power_v2_per_hz=float(power_site[bin_index]),
                                                  used_for_slope=bool(use[bin_index]),
                                                  normalized_geometric_mean_three_sites=float(shape[k])))
        spectra.append(mouse_spectra)
        slopes.append(mouse_slopes)
        for path in (result_path, spike_path, field_path):
            inputs[str(path.relative_to(ROOT))] = sha256(path)
        print(f"Reconstructed Q9 mouse {mouse:02d}", flush=True)
    for name in ("analysis/spikes.py", "analysis/fields.py", "analysis/summarize.py",
                 "analysis/ripple_plot_style.py", "results/summary.json", "results/paired_contrasts.csv"):
        inputs[name] = sha256(ROOT / name)
    assert len(units) == 1449 and len(populations) == 54
    paths = [write_table("unit_classes_and_rates", units), write_table("mouse_area_proxies", populations),
             write_table("lfp_spectral_data", spectral_rows)]
    return populations, hz, np.array(spectra), np.array(slopes), paths, inputs


def summarize(populations, slopes):
    values = np.array([r["log2_rate_ratio"] for r in populations]).reshape(18, 3)
    q9 = json.loads((ROOT / "results/summary.json").read_text())["questions"][8]
    np.testing.assert_allclose(values, q9["values"])
    with (ROOT / "results/paired_contrasts.csv").open() as f:
        original = {(r["first"], r["second"]): [float(r[k]) for k in ("delta", "lower", "upper")]
                    for r in csv.DictReader(f) if r["q"] == "9"}
    estimates, contrasts = [], []
    for kind, data in (("log2_firing_output_proxy", values), ("lfp_spectral_slope", slopes)):
        for a in range(3):
            lo, hi = interval(data[:, a], 17009)
            estimates.append(dict(metric=kind, area=a+1, mice=18, mean=data[:, a].mean(),
                                  ci95_low=lo, ci95_high=hi))
            if kind == "log2_firing_output_proxy":
                np.testing.assert_allclose([data[:, a].mean(), lo, hi], [q9["means"][a], *q9["ci"][a]])
        for a, b in PAIRS:
            diff = data[:, a]-data[:, b]
            lo, hi = interval(diff, 32009, 1-.05/3)
            contrasts.append(dict(metric=kind, first_area=a+1, second_area=b+1, mean_difference=diff.mean(),
                                  ci98_33_low=lo, ci98_33_high=hi, mice_first_higher=int((diff>0).sum())))
            if kind == "log2_firing_output_proxy":
                np.testing.assert_allclose([diff.mean(), lo, hi], original[f"Area {a+1}", f"Area {b+1}"])
    return values, write_table("cohort_estimates", estimates), write_table("paired_comparisons", contrasts), contrasts[:3]


def proxy_figure(values, populations, comparisons):
    fig = plt.figure(figsize=(7.3, 5.8))
    fig.text(.045, .943, "Area 1 has the highest firing-output proxy", fontsize=14, weight="bold")
    fig.text(.045, .892, "Proxy = log₂[(summed broad-unit rate + 1 Hz) / (summed narrow-unit rate + 1 Hz)].", fontsize=8.5)
    fig.text(.065, .809, "Proxy by mouse", fontsize=10, weight="bold")
    fig.text(.49, .809, "Within-mouse comparisons", fontsize=10, weight="bold")
    ax = fig.add_axes([.096, .144, .283, .60])
    ax.imshow(values, cmap="RdBu_r", norm=Normalize(-10, 10), aspect="auto", interpolation="nearest")
    ax.set_xticks(range(3), ["Area 1", "Area 2", "Area 3"])
    ax.xaxis.tick_top()
    ax.set_yticks(range(18), [f"{m:02d}" for m in range(1, 19)])
    ax.tick_params(length=0, pad=3)
    ax.spines[:].set_visible(False)
    ax.set_ylabel("Mouse", labelpad=3)
    for mouse, row in enumerate(values):
        top = row.argmax()
        ax.add_patch(Rectangle((top-.48, mouse-.47), .96, .94, fill=False, edgecolor=INK, linewidth=.8))
        for a, value in enumerate(row):
            star = "*" if populations[mouse*3+a]["narrow_units"] == 0 else ""
            ax.text(a, mouse, f"{value:.2f}{star}", ha="center", va="center", fontsize=7,
                    weight="bold" if a == top else "normal", color="white" if abs(value)>6.8 else "#142531")
    fig.text(.064, .092, "Boxes mark the highest proxy in each mouse.", fontsize=7.3)
    fig.text(.064, .052, "* Zero recorded units classified as narrow-spiking.", fontsize=7.1)
    forest = fig.add_axes([.50, .378, .454, .32])
    forest.axvline(0, color="#687380", lw=.8, ls="--", zorder=1)
    for k, ((a, b), row) in enumerate(zip(PAIRS, comparisons)):
        diff = values[:, a]-values[:, b]
        order = np.argsort(diff)
        y = 2-k
        offsets = np.resize(np.array([-.13, -.035, .06, .15]), len(diff))
        forest.scatter(diff[order], y+offsets, s=10, c="#b1bdc9", edgecolor="none", zorder=2)
        mid, low, high = row["mean_difference"], row["ci98_33_low"], row["ci98_33_high"]
        forest.errorbar(mid, y, xerr=[[mid-low], [high-mid]], fmt="D", ms=4, color=INK, lw=1.5, capsize=3, zorder=3)
        forest.text(.01, y+.29, f"Area {a+1} − Area {b+1}", transform=forest.get_yaxis_transform(), fontsize=7.8)
    forest.set(ylim=(-.47, 2.6), yticks=[], xlabel="Difference in proxy (log₂ rate ratio)")
    forest.spines["left"].set_visible(False)
    fig.text(.49, .222, "Grey points show individual mice.", fontsize=8)
    fig.text(.49, .18, "Diamonds show mean differences. Whiskers give", fontsize=8)
    fig.text(.49, .14, "98.33% paired mouse-bootstrap intervals.", fontsize=8)
    fig.text(.49, .07, "Area 1 exceeds Areas 2 and 3 on this proxy.", fontsize=8.5, weight="bold")
    return fig


def sample_figure(populations):
    fig, axes = plt.subplots(1, 3, figsize=(7.3, 5.6), sharey=True, sharex=True)
    fig.subplots_adjust(left=.10, right=.974, top=.77, bottom=.17, wspace=.19)
    fig.text(.045, .943, "Which waveform classes were recorded?", fontsize=14, weight="bold")
    fig.legend([Patch(color=BROAD), Patch(color=NARROW)],
               ["Broad-spiking (>0.35 ms)", "Narrow-spiking (≤0.35 ms)"],
               loc="upper left", bbox_to_anchor=(.035, .90), ncol=2, frameon=False, fontsize=8)
    for a, ax in enumerate(axes):
        rows = [r for r in populations if r["area"] == a+1]
        broad = np.array([r["broad_units"] for r in rows])
        narrow = np.array([r["narrow_units"] for r in rows])
        ax.barh(range(1, 19), broad, height=.70, color=BROAD, label="Broad")
        ax.barh(range(1, 19), narrow, left=broad, height=.70, color=NARROW, label="Narrow")
        for m, b, n in zip(range(1, 19), broad, narrow):
            ax.text(b+n+1.3, m, str(n), fontsize=6.8, color=NARROW, va="center")
        ax.set_title(f"Area {a+1}", fontsize=10, pad=7)
        ax.set(xlim=(0, 79), ylim=(18.75, .3), xticks=[0, 25, 50, 75])
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("Number of classified units", labelpad=4)
    axes[0].set_yticks(range(1, 19), [f"{i:02d}" for i in range(1, 19)])
    axes[0].set_ylabel("Mouse", labelpad=3)
    fig.text(.045, .064, "Numbers at bar ends give narrow-unit counts. Area 1 has zero narrow units in 11 of 18 mice.", fontsize=8)
    fig.text(.045, .024, "The proxy sums firing rates within each class. One unclassified Area 1 waveform is excluded.", fontsize=8)
    return fig


def spectral_figure(hz, spectra, slopes):
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 5.0), sharex=True, sharey=True)
    fig.subplots_adjust(left=.105, right=.973, top=.765, bottom=.16, wspace=.19, hspace=.41)
    fig.text(.05, .941, "Area 1 also has a flatter LFP spectrum", fontsize=14, weight="bold")
    handles = [Line2D([], [], color=c, ls=s, lw=1.4) for c, s in zip(AREA_COLORS, STYLES)]
    fig.legend(handles, [f"Area {a}" for a in range(1, 4)], ncol=3, loc="upper left",
               bbox_to_anchor=(.04, .909), frameon=False, fontsize=8)
    fig.text(.05, .825, "The slope is fitted in log–log space over 30–70 Hz. Shaded frequency bins are excluded.", fontsize=8)
    groups = [*(spectra[m-1] for m in EXAMPLES), np.exp(np.log(spectra).mean(axis=0))]
    slope_groups = [*(slopes[m-1] for m in EXAMPLES), slopes.mean(axis=0)]
    fit = (abs(hz-50)>2) & (abs(hz-60)>2)
    for ax, profiles, ss, title in zip(axes.flat, groups, slope_groups,
                                     [*(f"Mouse {m:02d}" for m in EXAMPLES), "18-mouse geometric mean"]):
        ax.axvspan(48, 52, color="#e9e9e9", zorder=0)
        ax.axvspan(58, 62, color="#e9e9e9", zorder=0)
        for a, (p, color, style) in enumerate(zip(profiles, AREA_COLORS, STYLES)):
            ax.plot(hz, p, c=color, ls=style, lw=1.3)
            np.testing.assert_allclose(np.polyfit(np.log10(hz[fit]), np.log10(p[fit]), 1)[0], ss[a], atol=1e-6)
        ax.set(xscale="log", yscale="log", xlim=(30, 70), xticks=[30, 40, 50, 60, 70])
        ax.set_xticklabels(["30", "40", "50", "60", "70"])
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_ylim(.1, 2)
        ax.set_yticks([.1, .2, .5, 1, 2], ["0.1", "0.2", "0.5", "1", "2"])
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_title(title, fontsize=8.5, loc="left", pad=4)
    fig.text(.031, .47, "LFP power / power at 30 Hz", rotation=90, ha="center", va="center", fontsize=8.5)
    fig.text(.539, .082, "Frequency (Hz)", ha="center", fontsize=8.5)
    fig.text(.05, .025, "Mean fitted slopes in Areas 1–3 are −0.96, −1.85 and −1.94. Curves average three sites geometrically.", fontsize=8)
    return fig


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    populations, hz, spectra, slopes, tables, inputs = reconstruct()
    values, cohort, contrasts, comparisons = summarize(populations, slopes)
    with cns_style():
        export(proxy_figure(values, populations, comparisons), "paired_mouse_evidence", [tables[1], cohort, contrasts], inputs)
        export(sample_figure(populations), "waveform_class_sampling", tables[:2], inputs)
        export(spectral_figure(hz, spectra, slopes), "lfp_spectral_slopes", [tables[2], cohort], inputs)
