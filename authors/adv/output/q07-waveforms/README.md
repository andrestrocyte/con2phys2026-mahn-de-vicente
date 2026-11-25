# Q7: narrow-waveform fractions and putative fast-spiking units

Everything is local; no original questionnaire choice or analysis definition was changed. This supplement reproduces Q7 and makes its assumptions visible.

The metric is the fraction of classifiable recorded units with a trough-to-peak interval ≤0.35 ms. It is not cells/mm³ or an unbiased count of all neurons in the tissue. We do not know recording volume or cell-type-specific sampling probabilities.

For each supplied 128-sample best-channel mean AP waveform at 30 kHz, subtract the median of the first 15 samples, find the global negative trough, then find the largest following sample within up to 1.5 ms (46 samples including the trough). Width is (peak index − trough index)/30 milliseconds. These AP templates are distinct from the 500 Hz LFP. The original eligibility rule requires the trough inside samples 1–112, a subsequent peak, and a negative centered trough.

Of 1449 released units, 1448 are classifiable. The excluded waveform is mouse 14, Area 1, cluster 250, with its trough at sample 126 near the end of the template. This waveform-shape eligibility is not a sorting-quality or biological-identity filter. No additional QC exclusion is applied.

Within each mouse and area, compute 100 × narrow/classifiable. Average the 18 mouse percentages; do not pool all units to determine the cohort estimate. Bootstrap means use 20,000 draws and seed 17007, exactly reproducing the original values. Paired differences use seed 32007 and 98.33% intervals, correcting three regional comparisons at each fixed cutoff. Unadjusted and Bonferroni-adjusted paired t-tests are supplied only as supplementary analyses.

| Cutoff | Area 1 | Area 2 | Area 3 |
|---|---|---|---|
| 0.35 ms | 7.79% [2.18, 15.80] | 18.65% [14.90, 22.95] | 25.39% [20.70, 30.48] |
| 0.45 ms | 24.30% [15.71, 34.42] | 25.66% [19.98, 31.46] | 40.89% [35.09, 46.99] |

At 0.35 ms, Area 3 − Area 2 is +6.73 percentage points [−1.17, +15.04]; 14 mice favor Area 3, three favor Area 2 and one ties. Area 3 − Area 1 is +17.60 [5.42, 26.77]. A highest mean is therefore present without a unique leader under the original rule.

At 0.45 ms, Area 3 − Area 2 is +15.23 [4.97, 25.38], and Area 3 − Area 1 is +16.59 [4.57, 28.30]. Both adjusted intervals are positive at this cutoff. This sensitivity analysis changes which units receive the proxy label; it does not validate one cutoff or establish true inhibitory-cell density. The cutoff grid is exploratory; its confidence bands are pointwise, not simultaneous across thresholds.

Sampling is 33.3 microseconds per waveform point. The 0.35 ms rule includes intervals up to 10 samples (0.3333 ms); the 0.45 ms rule includes up to 13 samples (0.4333 ms). No interpolation was used for classification, preserving the original calculation.

The example spike-train autocorrelograms exclude self-spikes by index and use 1 ms lag bins; reference spikes have full ±51 ms exposure. Conditional rates need not approach the whole-record average within this short lag range: bursting, longer correlations and time-varying firing rates can elevate the ACG baseline. Ongoing firing rates and interval summaries are descriptive only. They do not change Q7 assignments. Intrinsic fast-spiking capacity, narrow extracellular waveform, inhibitory transmitter identity and high average firing rate are distinct properties.

Waveform heatmaps use mice 01, 09 and 18 to match the other question figures. Rows are sorted by width for display; this makes an apparent shape transition by construction and does not prove bimodality. All classifiable unit distributions and rate scatters are pooled displays with that scope explicitly labeled.

Biological limitations: known pyramidal cells can have thin spikes, and interneurons need not share one width across regions. Geometry, compartment, filtering and cell subtype affect extracellular shape. The same criterion across three anonymized regions is a working proxy, not a validated classifier for each region. [Vigneswaran et al., 2011](https://pmc.ncbi.nlm.nih.gov/articles/PMC3199219/) provides directly identified counterexamples; [CellExplorer documentation](https://cellexplorer.org/pipeline/cell-type-classification/) illustrates that other workflows use different thresholds and additional autocorrelogram features.

Reproduce: OPENBLAS_NUM_THREADS=1 /Users/deviandr/miniforge3/bin/python3 analysis/q07_figures.py. The standalone local gallery contains an adjustable cutoff and a supplied-waveform inspector. No remote resources or uploads are used.
