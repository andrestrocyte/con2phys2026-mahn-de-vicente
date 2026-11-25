"""Build results/results.html: one self-contained page with every answer, its main measure,
all checks, figures, the data sanity checks and discussion notes.

    PYTHONPATH=src python -m con2phys.results_html
"""

import base64
import html
import json
from datetime import date

import pandas as pd

from con2phys.report import RESULTS_DIR

NO_DIFF = "Not enough data / no differences"

TITLES = {
    1: "Lowest firing rate (whole recording)",
    2: "Highest broadband LFP power (1–100 Hz)",
    3: "Highest ripple density",
    4: "Strongest pairwise spike interactions at 100 ms (within area)",
    5: "Strongest undirected functional connectivity between areas",
    6: "Strongest directed functional connectivity between areas",
    7: "Most fast-spiking interneurons",
    8: "Strongest spike–LFP phase locking (4–10 Hz)",
    9: "Highest excitation / inhibition ratio",
    10: "Shortest intrinsic timescale at baseline",
    11: "Most information about variable A",
    12: "Trial segment with most information about variable C",
    13: "Highest dimensionality (stim → outcome)",
    14: "Lowest modularity (whole recording)",
    15: "Highest complexity (stim → trial end)",
}

FIGURES = {
    1: ["q01_firing_rates"], 2: ["q02_mean_spectra", "q02_power_per_mouse"], 3: ["q03_ripple_band"],
    4: ["q04_count_correlations"], 5: ["q05_wpli"], 6: ["q06_net_trgc", "q06_trgc"],
    7: ["q07_waveform_classification"], 8: ["q08_ppc"], 9: ["q09_fei_dfa_slope"], 10: ["q10_timescales"],
    11: ["q11_variable_a_timecourse"], 12: ["q12_variable_c"], 13: ["q13_dimensionality"],
    14: ["q14_modularity", "q14_null_simulation"], 15: ["q15_complexity"],
}

STRICT_RULE = """
<p>Every measure is computed per mouse (or per unit / channel within a mouse) and averaged as a
<b>mean of mouse means</b>. Uncertainty comes from a hierarchical bootstrap: 10,000 times we resample
mice with replacement and, inside each drawn mouse, its units / channels / pairs; the same mice are
drawn for all areas, so area differences are paired within mice.</p>
<p><b>Strict rule.</b> We answer with the top-ranked area (or segment / pair) <i>only if the 95% CI of the
difference between the top and the runner-up excludes zero</i>. Otherwise the answer is
“Not enough data / no differences”, because the data cannot tell which of the two is highest.
“p(top first)” is the fraction of bootstrap samples in which the top group ranks first.</p>
<p>What it does in practice: if one area is clearly the <i>lowest</i> but the two highest are tied, the
rule still says “no differences”, since the question asks for the highest. The alternative would be
to always name the top area and express doubt only through the confidence rating in Section 2. We
keep the strict rule because the form offers “no differences” as a legitimate answer and a forced
ranking would claim more than the data show.</p>
<h4>Is the hierarchical bootstrap standard?</h4>
<p>Every question uses it (src/con2phys/stats.py). Where a measure gives one value per mouse (e.g. Q6, Q13,
Q14, Q15 LFP), the lower level is empty and it reduces to an ordinary bootstrap over mice.</p>
<p>It is an established, recommended approach for nested data, not the only one: Saravanan, Berman &amp;
Sober (2020, <i>Neurons, Behavior, Data analysis and Theory</i>) introduced it to neuroscience and showed it
avoids the false positives of pooling units across animals. The most common alternative recommended for
the same problem is a linear mixed-effects model with mouse as a random effect (Aarts et al. 2014,
<i>Nat Neurosci</i>; Yu et al. 2022, <i>Neuron</i>). In practice many papers still pool all units and use a
t-test or rank test, which treats units as independent (pseudoreplication) and gives too-narrow
intervals. Known caveats of ours: percentile intervals from 18 mice can be slightly too narrow, and the
hierarchical bootstrap is conservative when the within-mouse level has few observations.</p>
<h4>Mixed-model check (added 2026-11-10)</h4>
<p>Every answer is also tested with a linear mixed model (statsmodels MixedLM, REML): value ~ group with a
random intercept per mouse and, where there are several units / channels per mouse and group, a random
intercept per mouse × group (observations nested in mouse × group, Aarts et al. 2014). The contrast top −
runner-up (as ranked by the bootstrap) gives the same rule: answer only if p &lt; 0.05. It is reported next
to each answer and in the summary (“LMM”); it does not change the answers.</p>
"""

NOTES = {
    1: """
<h4>Unit filter for Q1 (decision 2026-11-10)</h4>
<p>Q1 uses duplicates removed + contamination ≤ 0.1, <i>without</i> the presence filter used in the other
spike questions. The presence filter removes units that are silent for parts of the recording, i.e. low-rate
units, and area 2 has most of them (97 units, median 1.2 Hz); for a question about firing rate over the
entire recording that biases rates upward. With the full good-units filter (check) area 2 is still lowest
but not significantly. The LMM check agrees with the main answer (p = 0.047).</p>
<table><tr><th>Units</th><th>n</th><th>Area 1</th><th>Area 2</th><th>Area 3</th><th>Answer (p top first)</th></tr>
<tr><td>all units</td><td>1449</td><td>7.99</td><td>5.31</td><td>6.99</td><td>Area 2 (0.99)</td></tr>
<tr><td>duplicates removed</td><td>1388</td><td>8.15</td><td>5.41</td><td>7.14</td><td>Area 2 (0.99)</td></tr>
<tr><td><b>main:</b> duplicates removed + contamination ≤ 0.1</td><td>1247</td><td>8.22</td><td>5.48</td><td>7.35</td><td>Area 2 (0.99)</td></tr>
<tr><td>good units (check: + present ≥ 90% of minutes)</td><td>1153</td><td>8.32</td><td>6.32</td><td>7.53</td><td>no differences (0.93)</td></tr></table>""",
    3: """
<h4>Filtering problem</h4>
<p>The released LFP (500 Hz) was low-pass filtered near 100 Hz before release. Above ~150 Hz all three
areas sit on the same flat noise floor (median 150–200 Hz PSD within 4% across areas, against an 19-fold
difference at 60–90 Hz; see the Q2 spectra). The canonical ripple band therefore contains no neural signal.
As decided, the answer uses the same superlet detector in the attenuated but still neural 110–140 Hz band,
with whitening per frequency and two validations: narrowband (110–140 Hz power > 3× the 70–90 Hz power)
and a concurrent sharp wave on a channel 100–200 µm away. The answer box states the problem explicitly.</p>
<p>Note: raw candidate counts are the same in all areas (~9–10/min); the area difference comes from the
validation step. Area 3 also holds the theta-locked units (Q8) and the highest LFP power (Q2), consistent
with a hippocampal area.</p>""",
    6: """
<h4>Why net TRGC is now the main measure</h4>
<p>One-way TRGC (GC minus GC of the time-reversed data) came out <i>negative</i> for almost every direction
and mouse: the reversed signals contain more Granger-predictability than the forward ones. A single
direction's value is therefore hard to interpret. The net measure, [GC(A→B) − GC(B→A)] − [the same on
reversed data], is the form proposed by Winkler et al. (2016) and used by mne-connectivity; the
direction-unspecific offset cancels in the difference.</p>
<h4>Implementation choices — pros and cons</h4>
<table class="pc"><tr><th>Choice</th><th>Pros</th><th>Cons</th></tr>
<tr><td>Each area reduced to its top 10 principal components before GC</td>
<td>Multivariate GC on all 16–43 channels is ill-conditioned (neighbouring channels are almost identical);
rank reduction is what mne recommends; equal dimension makes GC values comparable across areas (GC grows
with the number of channels); much faster.</td>
<td>Components are chosen by variance, not by interaction: a weak but directed signal can be discarded.
10 is arbitrary; PCA over the whole recording assumes the spatial pattern is stable.</td></tr>
<tr><td>Time reversal (TRGC)</td>
<td>Zero-lag mixing (shared reference, volume conduction) creates spurious GC in both directions; it is
symmetric in time, so the reversed-data test removes it. This is the main threat in LFP data.</td>
<td>Also removes genuine interactions that are time-symmetric; strongly non-reversible waveforms
(e.g. sawtooth theta) can make reversed GC larger — the likely reason one-way TRGC is negative.</td></tr>
<tr><td>5 s epochs, 40 lags (80 ms), 1–100 Hz average</td>
<td>5 s is needed for ≥ 5 cycles at 1 Hz (mne requirement); 80 ms covers conduction delays between areas;
one broadband number per direction is easy to compare.</td>
<td>Model order fixed, not chosen by BIC; averaging 1–100 Hz dilutes band-specific effects (e.g. directed
theta).</td></tr></table>
<h4>Result on the cleaned LFP</h4>
<p>Net TRGC averaged over 1–100 Hz: 1⇒2 is the only clearly positive direction (0.066 [0.015, 0.121]) but not
significantly above 3⇒1 (−0.027), so the strict rule gives “no differences”. One-way TRGC gives 1⇒2, plain GC
3⇒2 (plain GC is inflated by zero-lag mixing, which TRGC removes).</p>
<h4>Band-limited check (decision 2026-11-10)</h4>
<p>Net TRGC from the same spectral estimate, averaged within bands:</p>
<table><tr><th>Band</th><th>1⇒2</th><th>3⇒1</th><th>3⇒2</th><th>Answer</th></tr>
<tr><td>theta 4–10 Hz</td><td>0.18</td><td>0.05</td><td>−0.26</td><td>no differences</td></tr>
<tr><td>beta 13–30 Hz</td><td>0.10</td><td>−0.12</td><td>−0.15</td><td>1⇒2</td></tr>
<tr><td>gamma 30–80 Hz</td><td>0.06</td><td>−0.07</td><td>−0.07</td><td>1⇒2</td></tr></table>
<p>In beta and gamma area 1 clearly drives area 2; averaged over 1–100 Hz (the main measure) the difference
does not reach the strict rule. Suggested answer text: “No differences under the broadband measure; in the
beta and gamma bands 1⇒2 is the strongest net direction.”</p>""",
    7: """
<h4>For your final call</h4>
<p>Area 3 has the most narrow-spiking units under every variant, area 1 the fewest. Whether area 3 is
<i>significantly</i> above area 2 depends on the classifier (second table above). Under the strict rule the BIC
mixture gives “no differences”; the fixed 0.4 ms trough-to-peak cut-off gives “Area 3”.</p>
<p>Caveat for area 1: its few narrow units fire <i>slower</i> than its broad units (5.4 vs 7.0 Hz), unlike
areas 2 and 3 (narrow faster: 5.3 vs 3.4 Hz and 8.9 vs 3.8 Hz). Narrow waveforms in area 1 may not be
fast-spiking interneurons.</p>""",
    9: """
<h4>fE/I (now the check)</h4>
<p>fE/I needs long-range temporal correlations in the amplitude envelope (DFA exponent > 0.6). Here the
4–10 Hz envelopes sit right at the threshold, so 50–60% of channels are excluded and only 9–12 mice per
area remain. Among the remaining channels fE/I ranks area 3 ≥ area 1 > area 2, not significantly. The
1/f slope uses all clean channels of all 17 LFP mice and clearly points to area 1. Both are indirect proxies of E/I;
the two disagree on area 3 vs area 1.</p>""",
    14: """
<h4>Method (decision 2026-11-10)</h4>
<p>All analysis units of an area form one network (mean 32, 24 and 16 units in areas 1, 2, 3; areas with
fewer than 10 units skipped). Q* is maximized with generalized Louvain on the signed modularity matrix (best
of 50 random node orders; it finds the exact maximum on 9–10-node test networks). The null is a set of 20
random correlation matrices of the same size with the same mean and variance of the correlations
(Hirschberger-Qi-Steuer, Zalesky et al. 2012). This null removes both problems of the earlier estimate: the
size dependence of Q* and its dependence on the shared positive correlation.</p>
<h4>Result</h4>
<p>Q* − null: area 1 0.059 [0.022, 0.096], area 2 0.000, area 3 0.004. Areas 2 and 3 are not above their
matched random networks; area 1 is (modules beyond what its correlation level explains). Lowest is area 2,
but it cannot be separated from area 3, so the answer is “no differences”. Raw Q* (area 2 lowest), the earlier
10-unit estimate and the LMM agree.</p>
<details><summary>Why the earlier 10-unit estimate was replaced (simulation, notebooks/q14_null_simulation.py)</summary>
<p>Signed modularity divides by the total positive and negative weight, so it does not depend on how large
the correlations are. Circularly shifted spike trains have correlations near zero (pure noise), and the best
of all 115,975 partitions of 10 noise nodes always reaches Q* ≈ 0.37, whatever the noise amplitude. Adding a
shared positive correlation of only 0.01–0.03 drops Q* to 0.27–0.13, and two genuine modules give no higher
Q* than noise alone. At N = 10 with a circular-shift null the estimator mostly measured how much correlation
is shared by the whole population, not modular structure.</p></details>""",
    15: """
<h4>Result (cleaned LFP)</h4>
<p>LFP complexity is highest in area 1 (0.56 [0.52, 0.59]), then area 3 (0.43) and area 2 (0.30), consistently
across mice. Long trials (stim → trial end > 3 s; slow or disengaged responses, the long part is always
stim → outcome) are excluded; cutting them at 3 s instead gives the same answer. Three mouse-areas with fewer
than 10 clean channels (mouse 13 area 2: 5; mice 15 and 18 area 1: 9) used all their channels (decision
2026-11-10).</p>
<h4>Per-channel check (decision 2026-11-10)</h4>
<p>The main measure reads the channels × time matrix time-major (Schartner et al. 2015), so it also drops when
channels are redundant. LZc of each channel alone (temporal complexity only) gives area 1 0.54, area 3 0.43,
area 2 0.41: area 1 is still clearly highest (difference to area 3: 0.11 [0.09, 0.12]), but the gap between
areas 2 and 3 shrinks from 0.13 to 0.02. Area 2's low multichannel value therefore mostly reflects spatially
uniform LFP; the answer (area 1) does not depend on it.</p>
<p><b>Spike check.</b> Uninformative: 10 units in 5 ms bins are so sparse that the binary matrix is almost
random (LZc ≈ 0.98 of shuffled in every area).</p>""",
    10: """
<p><b>Result.</b> Areas 1 and 3 tie for the shortest timescale: 155 ms [124, 195] and 150 ms [113, 200]
(geometric mean of fitted units, ITI); area 2 is clearly longest, 264 ms [213, 326]. Area 3 vs area 1 is not
significant (p = 0.90), so the strict rule gives <b>"not enough data / no differences"</b>. Area 2 is longer
than both (p &le; 0.002). The post-task check agrees: 121 / 260 / 147 ms, again no winner.</p>
<p><b>Murray et al. (2014) check</b> (area-level across-trial autocorrelation per mouse): 200 / 935 / 298 ms
(ITI) and 159 / 385 / 144 ms (post-task). It shows the same ordering: area 2 slowest by far, areas 1 and 3 not
separable.</p>
<p><b>Selection caveat.</b> We fitted only units with a significantly positive lag-1 autocorrelation at 50 ms
(z &gt; 1.96 against within-segment shuffles), because a one-timescale OU process cannot produce zero or
negative autocorrelation. Excluded fractions in the ITI were 7% (area 1), 62% (area 2) and 23% (area 3).
Area 2's τ therefore comes from a minority of its units. The Murray check uses all units, though, and it
also finds area 2 the slowest, so the selection does not create the ordering.</p>
<p><b>Method history.</b> At 5 ms bins abcTau's Poisson model fitted no unit (counts are sub-Poisson).
abcTau's dispersion model has a bug, so we use an OU rate + gamma counts model with the dispersion fitted.
A 5 ms HPC pilot (job 667861) gave prior-dominated fits, which led to the switch to 50 ms bins plus the
positive-AC test. Local validation at 50 ms: synthetic τ 100 / 200 / 400 ms gave 63 / 289 / 528 ms, with
wide posteriors, so single-unit τ is coarse and only the averages over units and mice are interpreted.
Full settings on the FMI HPC: array job 667865, 48 tasks × 16 CPUs, 16–34 min each.</p>""",
}


def _img(name):
    path = RESULTS_DIR / "figures" / f"{name}.png"
    if not path.exists():
        return ""
    data = base64.b64encode(path.read_bytes()).decode()
    return f'<figure><img loading="lazy" src="data:image/png;base64,{data}" alt="{html.escape(name)}"><figcaption>{html.escape(name)}.png</figcaption></figure>'


def _fmt(x):
    if isinstance(x, float):
        return f"{x:.3g}" if abs(x) < 1000 else f"{x:,.0f}"
    return html.escape(str(x))


def _label(res, row):
    key = "area" if "area" in row else next(k for k in row if k not in ("mean", "ci_low", "ci_high"))
    v = row[key]
    return f"Area {int(v)}" if key == "area" else str(v)


def _answer_text(res):
    a = res["answer"]
    if a == NO_DIFF or isinstance(a, str) and not a.replace(".", "").isdigit():
        return str(a)
    return f"Area {int(float(a))}"


def _checks_html(checks):
    rows = []
    for k, v in checks.items():
        if k.startswith("pairwise") or k.endswith("_pairwise") or k in ("timecourse_pct", "lmm"):
            continue
        if isinstance(v, (dict, list)):
            v = json.dumps(v, default=str)
            if len(v) > 400:
                v = v[:400] + " …"
        rows.append(f"<tr><td>{html.escape(k)}</td><td>{html.escape(str(v))}</td></tr>")
    return "<table class='kv'>" + "".join(rows) + "</table>" if rows else ""


def _lmm_html(checks, q=None):
    m = checks.get("lmm")
    if not isinstance(m, dict):
        if q in (11, 12):
            return ("<p class='small'><b>Mixed-model check:</b> not applicable — the decoder pools units of all mice "
                    "into pseudo-populations, so there are no per-mouse observations to model.</p>")
        return ""
    if "error" in m:
        return f"<p class='small'>Mixed-model check failed: {html.escape(m['error'])}</p>"
    means = ", ".join(f"{html.escape(str(k))}: {_fmt(v)}" for k, v in m["group_means"].items())
    return (f"<p class='small'><b>Mixed-model check</b> ({'random intercepts for mouse and mouse × group' if m['nested_mouse_x_group'] else 'random intercept for mouse'}"
            f"{'' if m['converged'] else ', not converged'}): {html.escape(m['contrast'])} = {_fmt(m['estimate'])} "
            f"[{_fmt(m['ci'][0])}, {_fmt(m['ci'][1])}], p = {m['p']:.3g} → {html.escape(str(m['answer']))}"
            f"{' (fit did not fully converge; treat the p-value with care)' if not m['converged'] else ''}. "
            f"Model means: {means}.</p>")


def _pairwise_html(checks):
    pw = checks.get("pairwise") or checks.get("pairwise_log10")
    if not pw:
        return ""
    head = "<tr><th>A</th><th>B</th><th>A − B</th><th>95% CI</th><th>p (boot)</th></tr>"
    body = "".join(
        f"<tr><td>{_fmt(r['a'])}</td><td>{_fmt(r['b'])}</td><td>{_fmt(r['diff'])}</td>"
        f"<td>[{_fmt(r['ci_low'])}, {_fmt(r['ci_high'])}]</td><td>{_fmt(r['p_boot'])}</td></tr>"
        for r in pw
    )
    return f"<details><summary>All pairwise differences</summary><table>{head}{body}</table></details>"


def _q7_variants(res):
    c = res["checks"]
    main = {_label(res, r): r["mean"] for r in res["table"]}
    fixed = {f"Area {k}": v for k, v in c.get("fixed_0.4ms_means", {}).items()}
    rates = c.get("median_rate_hz_by_class", {})
    rows = "".join(
        f"<tr><td>{a}</td><td>{_fmt(main.get(a, ''))}</td><td>{_fmt(fixed.get(a, ''))}</td>"
        f"<td>{_fmt(rates.get('True', {}).get(a[-1], ''))}</td><td>{_fmt(rates.get('False', {}).get(a[-1], ''))}</td></tr>"
        for a in main
    )
    d = res["diff_ci_top_vs_runner_up"]
    return (
        "<table><tr><th>Area</th><th>% narrow (BIC mixture, main)</th><th>% narrow (fixed 0.4 ms)</th>"
        "<th>median rate narrow (Hz)</th><th>median rate broad (Hz)</th></tr>" + rows + "</table>"
        f"<p>BIC mixture: top {_fmt(res['top'])} vs runner-up {_fmt(res['runner_up'])}: difference CI "
        f"[{d[0]:.1f}, {d[1]:.1f}] points, p(top first) = {res['p_top_ranked_first']:.2f} → {res['answer']}. "
        f"Fixed 0.4 ms: {c.get('fixed_0.4ms_answer')}. Mixture: {c.get('n_components_bic')} components "
        f"(BIC), {c.get('n_inverted_excluded')} inverted waveforms excluded.</p>"
    )


def _sanity_html():
    path = RESULTS_DIR / "unit_quality_summary.json"
    if not path.exists():
        return "<p>Unit quality not computed yet (notebooks/q00_unit_quality.py).</p>"
    s = json.loads(path.read_text())
    head = ("<tr><th>Area</th><th>units</th><th>median rate (Hz)</th><th>median % ISI &lt; 1.5 ms</th>"
            "<th>% Hill contamination &gt; 0.1</th><th>median ACG dip</th><th>% present &lt; 90% of minutes</th>"
            "<th>% good</th><th>duplicates dropped</th></tr>")
    body = "".join(
        f"<tr><td>{r['area']}</td><td>{r['n_units']}</td><td>{r['median_rate_hz']}</td><td>{r['median_isi_viol_pct']}</td>"
        f"<td>{r['pct_fp_over_10']}</td><td>{r['median_dip']}</td><td>{r['pct_presence_under_90']}</td>"
        f"<td>{r['pct_good']}</td><td>{r.get('n_duplicate_drop', '')}</td></tr>"
        for r in s["per_area"]
    )
    pairs = pd.read_csv(RESULTS_DIR / "unit_pairs_high_corr.csv")
    vc = pairs.verdict.value_counts().to_dict()
    dup = pairs[pairs.verdict == "duplicate"]
    rasters = "".join(_img(f"rasters/mouse_{i:02d}") for i in range(1, 19))
    return f"""
<p>{s['n_units']} units; {s['n_good']} ({100 * s['n_good'] / s['n_units']:.0f}%) pass both cut-offs
(Hill contamination ≤ {s['thresholds']['fp_hill_max']}, present in ≥ {100 * s['thresholds']['presence_min']:.0f}% of
1-min bins). Refractory period: {1000 * s['thresholds']['refractory_s']:g} ms.</p>
<table>{head}{body}</table>
<p><b>Verdict.</b> The units are mostly clean single units: the median unit has 0.02–0.04% of ISIs below
1.5 ms and a deep refractory dip in its autocorrelogram (ratio ~0.01–0.02). About 10% of units in each area
exceed a Hill contamination of 0.1 (multi-unit contamination), and 20% of area-2 units fire in fewer than
90% of the minutes (drift or units appearing / disappearing). One area-1 unit (mouse 14, unit 250) has a
strongly periodic autocorrelogram (~12 ms period), which looks like an artifact.</p>
<h4>Highly correlated units: merge or drop?</h4>
<p>Every pair with a count correlation &gt; 0.4 or ≥ 5% coincident spikes was tested with a
cross-correlogram. Verdicts: {', '.join(f'{v} {k}' for k, v in vc.items())}.</p>
<ul><li><b>duplicate</b> (≥ 50% of the smaller unit's spikes have a partner within 0.2 ms of the CCG peak;
offsets 0–0.4 ms): the same spikes detected twice, typically on neighbouring channels (the waveform
correlation is often near 0 because each unit's waveform comes from its own peak channel).
Merging would put two copies of every spike into one train — a merged train would have ~50% of ISIs below
1.5 ms (column isi_viol_merged). <b>Drop</b> the smaller unit of each group.</li>
<li><b>split</b> (one neuron split into two clusters; complementary spikes, merged train still refractory):
would be merged. None found once contaminated units are excluded from this verdict.</li>
<li><b>distinct</b>: two neurons that fire together; keep both.</li></ul>
<p>{len(dup)} duplicate pairs, only {int((dup.r > 0.8).sum())} of them with r &gt; 0.8 — the old r &gt; 0.8
rule missed most duplicates (r can be as low as 0.4 when one unit has many more spikes).</p>
{_img('q00_unit_quality')}{_img('q00_acg_gallery')}{_img('q00_high_corr_ccgs')}
<details><summary>Rasters per mouse (30 s of task, units sorted by area; stimulus-aligned rate per area)</summary>{rasters}</details>
<h4>LFP power heatmaps (notebooks/q02_lfp_heatmaps.py)</h4>
<p>Channel × frequency (whole-recording PSD; channels deep → superficial within each area): area 3 carries
most of the power at all frequencies, with a depth profile around 7 Hz that looks like the laminar pattern of
hippocampal theta. <b>Mice 2 and 16</b> show alternating striped channels (bad channels or a referencing problem); several mice
have thin lines at 50/100 Hz (European recordings) or 60/120 Hz (US recordings). These heatmaps show the raw
LFP: the LFP screen below excludes mouse 2, removes the striped channels of mouse 16 (15 of 50 in area 2, 12 of
45 in area 3), and the mains peaks are notched per mouse. Event-aligned power (middle channel
per area, dB vs pre-stimulus): after the stimulus, power above ~20 Hz rises and power below ~20 Hz falls in
every area, with 6–8 Hz staying near baseline (white rows: true 0 dB, not missing data); area 3 shows the
strongest low-frequency drop and a short broadband transient at the outcome.</p>
{_img('lfp_heatmap_channels_relative')}{_img('lfp_heatmap_channels_log_power')}{_img('lfp_heatmap_event_aligned')}{_img('lfp_area_spectra')}
{_lfp_qc_html()}
"""


def _lfp_qc_html():
    path = RESULTS_DIR / "lfp_qc_summary.csv"
    if not path.exists():
        return ""
    sm = pd.read_csv(path)
    pk = pd.read_csv(RESULTS_DIR / "lfp_line_noise.csv")
    bad = sm.pivot(index="mouse", columns="area", values="bad")
    n = sm.pivot(index="mouse", columns="area", values="n")
    r = sm.pivot(index="mouse", columns="area", values="median_r")
    rows = "".join(
        f"<tr><td>{i}</td>" + "".join(f"<td>{int(bad.loc[i, a])} / {int(n.loc[i, a])} (r {r.loc[i, a]:.2f})</td>" for a in bad.columns)
        + f"<td>{', '.join(f'{f:g}' for f in pk.freq_hz[pk.mouse == i]) or '–'}</td></tr>"
        for i in bad.index
    )
    return f"""
<h4>LFP quality screen and cleaning (notebooks/q00_lfp_quality.py, src/con2phys/lfp_clean.py)</h4>
<p>Each channel is compared with its probe neighbours (so real depth profiles are not flagged): deviation of its
log spectrum (1–140 Hz) from the neighbour median, and its correlation with the neighbour median (300 s);
robust z beyond 5, within the mouse and pooled over mice. Narrow spectral peaks ≥ 3 dB mark mains noise; 1 s
epochs whose RMS is a robust outlier (z &gt; 6) mark artefacts (at most 0.2% of epochs in any mouse; ignored).</p>
<p><b>Findings.</b> Mouse 2 is poor in every area (median neighbour correlation 0.57–0.77, ≥ 0.93 in all other
recordings) and area 1 of mouse 13 is poor (0.78; one channel anticorrelated with its neighbours, r = −0.14).
The vertical stripes in the heatmaps are mains noise: 50 / 100 Hz in the European and 60 / 120 Hz in the US
recordings. <b>Cleaning (used by Q2, Q3, Q5, Q6, Q8, Q9, Q15):</b> mouse 2 and area 1 of mouse 13 excluded, all
flagged channels removed, a zero-phase notch (Q = 30) at each mouse's own peaks only.</p>
<table><tr><th>mouse</th><th>area 1: flagged / channels (median r)</th><th>area 2</th><th>area 3</th><th>mains peaks (Hz)</th></tr>{rows}</table>
{_img('lfp_qc_channels')}{_img('lfp_qc_line_noise')}{_img('lfp_qc_artefacts')}
"""


def build(out_path=RESULTS_DIR / "results.html"):
    results = {}
    for q in TITLES:
        p = RESULTS_DIR / f"q{q:02d}.json"
        if p.exists():
            results[q] = json.loads(p.read_text())
    summary_rows = []
    for q, title in TITLES.items():
        r = results.get(q)
        if r is None:
            summary_rows.append(f"<tr><td><a href='#q{q}'>{q}</a></td><td>{title}</td><td colspan='3'><i>not run yet</i></td></tr>")
            continue
        checks = {k[:-7]: v for k, v in r["checks"].items() if k.endswith("_answer")}
        if isinstance(r["checks"].get("lmm"), dict) and "answer" in r["checks"]["lmm"]:
            checks["LMM"] = r["checks"]["lmm"]["answer"]
        agree = ", ".join(f"{html.escape(k)}: {_fmt(v)}" for k, v in checks.items())
        ans = _answer_text(r)
        cls = "nd" if ans == NO_DIFF else "yes"
        summary_rows.append(
            f"<tr><td><a href='#q{q}'>{q}</a></td><td>{title}</td><td class='{cls}'>{html.escape(ans)}</td>"
            f"<td>{html.escape(r['units'])}</td><td class='small'>{agree}</td></tr>"
        )
    sections = []
    for q, title in TITLES.items():
        r = results.get(q)
        if r is None:
            body = "<p><i>Not run yet.</i></p>" + NOTES.get(q, "")
        else:
            rows = "".join(
                f"<tr><td>{html.escape(_label(r, t))}</td><td>{_fmt(t['mean'])}</td><td>[{_fmt(t['ci_low'])}, {_fmt(t['ci_high'])}]</td></tr>"
                for t in r["table"]
            )
            d = r["diff_ci_top_vs_runner_up"]
            body = f"""
<p class="answer">Answer: <b>{html.escape(_answer_text(r))}</b>
<span class="small">— top {_fmt(r['top'])} vs runner-up {_fmt(r['runner_up'])}: difference 95% CI [{_fmt(d[0])}, {_fmt(d[1])}],
p(top first) = {r['p_top_ranked_first']:.2f}</span></p>
<table><tr><th></th><th>mean ({html.escape(r['units'])})</th><th>95% CI</th></tr>{rows}</table>
{_lmm_html(r['checks'], q)}
{_q7_variants(r) if q == 7 else ''}
<h4>Method (answer box text)</h4><p class="method">{html.escape(r['method'])}</p>
{NOTES.get(q, '')}
<h4>Checks</h4>{_checks_html(r['checks'])}{_pairwise_html(r['checks'])}
"""
        figs = "".join(_img(f) for f in FIGURES.get(q, []))
        sections.append(f"<section id='q{q}'><h2>Q{q} — {title}</h2>{body}{figs}</section>")

    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>CON²PHYS results</title>
<style>
:root {{ --bg:#fff; --fg:#1d1d1f; --muted:#666; --line:#ddd; --accent:#2457a6; --yes:#e6f2e6; --nd:#f6efe0; --code:#f4f4f6; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#16171a; --fg:#e8e8ea; --muted:#9a9aa2; --line:#33343a; --accent:#8ab4f8; --yes:#1f3324; --nd:#3a3220; --code:#202126; }} }}
body {{ background:var(--bg); color:var(--fg); font:15px/1.5 system-ui,-apple-system,Segoe UI,sans-serif; margin:0 auto; max-width:1100px; padding:16px; }}
h1 {{ font-size:1.6em; margin-bottom:0; }} h2 {{ border-bottom:1px solid var(--line); padding-bottom:4px; margin-top:2.2em; }}
h4 {{ margin-bottom:0.3em; }} a {{ color:var(--accent); }}
table {{ border-collapse:collapse; margin:0.6em 0; width:100%; font-size:0.92em; }}
td, th {{ border:1px solid var(--line); padding:4px 8px; text-align:left; vertical-align:top; }}
th {{ background:var(--code); }} td.yes {{ background:var(--yes); }} td.nd {{ background:var(--nd); }}
.small {{ color:var(--muted); font-size:0.88em; }} .answer {{ font-size:1.1em; }}
.method {{ background:var(--code); padding:8px 10px; border-radius:6px; font-size:0.92em; }}
table.kv td:first-child {{ width:30%; font-family:ui-monospace,Consolas,monospace; font-size:0.85em; }}
table.pc td:first-child {{ width:22%; font-weight:600; }}
figure {{ margin:1em 0; }} img {{ max-width:100%; height:auto; background:#fff; border-radius:4px; }}
figcaption {{ color:var(--muted); font-size:0.8em; }} details {{ margin:0.5em 0; }} summary {{ cursor:pointer; color:var(--accent); }}
nav {{ columns:3; font-size:0.9em; }} @media (max-width:700px) {{ nav {{ columns:1; }} table {{ display:block; overflow-x:auto; }} }}
</style></head><body>
<h1>CON²PHYS 2026 — results</h1>
<p class="small">Generated {date.today().isoformat()} from results/*.json by src/con2phys/results_html.py.
Green = an area / option is answered; amber = “{NO_DIFF}”. Decisions: DECISIONS.md; open points: QUESTIONS.md.</p>
<h2>Summary</h2>
<table><tr><th>Q</th><th>Question</th><th>Answer</th><th>Main measure</th><th>Checks</th></tr>{''.join(summary_rows)}</table>
<h2 id="rule">How answers are decided (the strict rule)</h2>{STRICT_RULE}
<h2 id="sanity">Data sanity checks: units and LFP</h2>{_sanity_html()}
{''.join(sections)}
</body></html>"""
    out_path.write_text(page, encoding="utf-8")
    return out_path


if __name__ == "__main__":
    print(build())
