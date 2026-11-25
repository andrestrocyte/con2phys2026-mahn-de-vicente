# Q3 reanalysis: separate oscillation screening from neuronal recruitment

All work is local. Original report/questionnaire values are retained for comparison. No submission or publication occurred. This supplement supersedes any unqualified interpretation of the original Q3 detector as a physiological-ripple classifier.

## Cohort result

Primary band 80–200 Hz; middle retained channel in each area; 18 mice, equal mouse weights. Mean screen-passing candidate rates with 95% mouse-bootstrap intervals:

| Area | Events/min [95% CI] |
|---|---|
| 1 | 2.76 [0.84, 5.26] |
| 2 | 1.30 [0.65, 2.46] |
| 3 | 1.04 [0.82, 1.33] |

Paired differences use 98.33% intervals (Bonferroni for three regional contrasts):

- Area 1 − Area 2: 1.47 [-0.02, 4.25] events/min.
- Area 1 − Area 3: 1.73 [-0.35, 4.75] events/min.
- Area 2 − Area 3: 0.26 [-0.56, 1.91] events/min.

All three primary-band paired intervals include zero. The primary analysis therefore establishes no clear regional winner, even though Area 1 has the highest mean in all four frequency-band analyses and all displayed threshold variants. A few high-rate mice materially influence the mean; the individual-mouse figure makes that heterogeneity visible.

## What changed

LFP acceptance uses no spikes. A smoothed robust-z envelope identifies 20–150 ms amplitude candidates; raw 256 ms two-DPSS spectra must show a local peak in the detection band with ≥3 dB prominence, ≤60 Hz width, and ≥2× nearby-background power around the peak. At least four full bandpass cycles must have period CV ≤0.35 and agree within 25% with the raw spectral peak. These are explicit working rules, not universal biological thresholds or a formal significance test. The primary band is shared across all areas; the whole detector is rerun at 80–150, 100–180 and 120–200 Hz. Primary-band threshold variants are also reported.

The original detector required a low-frequency deflection and flanking-channel support. Those are no longer mandatory in the revised screen because anonymous areas need not share hippocampal sharp-wave geometry. This and the wider band change the estimand; old/new rate differences cannot be attributed solely to the spectral check. Both analyses still use the existing middle-depth subsample, not all available channels.

Spike recruitment is measured independently. Controls match trial epoch, within-epoch position tercile, A/B/C labels, and pre-event population-activity quartile; centers are within ±300 s, at least 1 s from the event, and avoid accepted-event peaks by 150 ms. The tested window is 50 ms; pre-event activity is counted from −250 to −50 ms. Up to 32 controls are selected, with at least eight required and no fallback to a looser match. Trial clocks that are missing, disordered, overlapping, or outside the LFP clock are unavailable for matching.

The analysis reports mean-unit rate change, active-unit fraction change, and the descriptive proportion exceeding matched-control q90. The latter is not a p-value or an acceptance gate. Event/area recruitment estimates use only matched accepted events, with their coverage reported. All released same-area units enter rate/recruitment summaries. Unit PPC requires ≥20 spikes within accepted LFP event boundaries and is compared with 100 within-event circular-time shifts, using the same per-event shifts across units. Unit and mouse means are unweighted within their level. These phase measurements are exploratory at 500 Hz.

## Validation changes the interpretation

The injection benchmark contains 648 tapered oscillations plus 312 sham/non-oscillatory cases on 24 real backgrounds. Its full results are in injection_summary.csv and the benchmark figure. The screen rejects the tested sharp/step transients, but misses many short/weak injected oscillations and accepts some broadband noise bursts. It therefore has not earned a claim of reliable physiological ripple detection. The benchmark injects after the acquisition/preprocessing chain and cannot establish sensitivity to neural sources before unknown filtering. Strong parameter consistency in area ordering does not repair imperfect event specificity.

Of the 648 oscillation injections, 137 (21.1%) pass this conservative screen. Recovery is 3.7%, 14.8%, and 44.9% for 4, 6, and 8 nominal cycles, pooled across tested frequencies and amplitudes. None of the 216 Gaussian, biphasic, or brief-step injections pass, but 16/72 broadband-noise bursts do. Backgrounds were selected to have no pre-existing accepted event at the target, so 0/24 sham detections are zero by construction and are not an estimate of baseline false-positive rate. These results argue for treating the screen as an exploratory operational definition and its failures as material evidence, not tuning thresholds to obtain a favored area.

Sampling is 500 Hz (Nyquist 250 Hz), giving 2.5 samples/cycle at 200 Hz. Continuous high-sampling-rate AP voltage, behavioral-state labels such as NREM sleep, exact anatomical/layer identities, and all channel traces are not retained here. Complex interpolation of spike phases adds no missing sampling information. Replay is not inferred.

The frequency diagnostic also marks possible 50/60 Hz mains harmonics. No automatic line-harmonic veto is imposed: genuine biological frequencies can overlap those values, and proximity is not proof of contamination. Unresolved line/reference effects are a further limit on physiological interpretation.

Many accepted raw spectral peaks occur near the lower end of the 80–200 Hz band; a high-gamma/ripple boundary is therefore still an analytical assumption. Two Area 2 recordings (mice 6 and 17) have whole-record 200 Hz/40 Hz PSD ratios around −89 and −85 dB, markedly steeper than the other Area 2 recordings. A post hoc descriptive ratio flag is saved in frequency_quality_flags.csv. Its cause is unknown and no mouse is removed; acquisition/preprocessing comparability remains unresolved.

## Figures

- lfp_screen_and_cohort_rates: gating, old/new rates, frequency-band and threshold sensitivity.
- mouse_variability_and_paired_differences: all mice and corrected paired regional comparisons.
- accepted_and_rejected_raw_examples: supplied LFP, filtered LFP, raw spectra, all local unit spikes, and population counts.
- independent_spike_recruitment: context-match coverage, rate and participation changes, exploratory phase consistency.
- matched_single_neuron_responses: all Mouse 1 units, sorted by cluster ID, with matched-control baselines.
- frequency_structure_and_possible_harmonics: whole-record spectra and equal-mouse candidate frequency distributions.
- injected_signal_benchmark: explicitly simulated positive and negative controls.

Each figure has editable PDF/SVG, PNG, plotting tables, a caption, and a hash manifest. The frozen rule set is config.json. The 54 mouse-area results and four-band comparisons are inspectable under per_mouse/.

Methods are motivated by the [ripple detection consensus](https://pmc.ncbi.nlm.nih.gov/articles/PMC9556539/) and the need to distinguish periodic from aperiodic activity described by [Seymour et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC9828710/). This implementation is a custom screen, not an implementation of fBOSC or a validated consensus classifier.

Reproduce: run analysis/q3_reanalysis.py, analysis/q3_injection_validation.py, then analysis/q3_figures.py with the reference Miniforge interpreter. The cohort run used two local workers and no cluster or external uploads.
