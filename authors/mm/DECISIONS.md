# Decision log

Every analytical choice (inclusion criteria, bin sizes, baselines, frequency bands, statistics)
goes here with a one-line reason. This is what we paraphrase in the questionnaire's method boxes.

| Date | Question | Decision | Reason |
|---|---|---|---|
| 2026-10-15 | all | Use the .npy version of the dataset with Python | Code snippets provided by organizers are for .npy |
| 2026-11-09 | all | Dedicated conda env `con2phys` (Python 3.12, conda-forge) instead of uv | Anaconda is the existing Python setup here; separate env keeps other projects untouched |
| 2026-10-15 | all | 95% CIs via hierarchical bootstrap (mice → units/channels) | Units are nested in mice; treating them as independent inflates confidence |
| 2026-11-09 | all | Bootstrap shares the mouse draw across areas (paired); 10,000 iterations; percentile CIs | Areas are recorded in the same mice. Simulation (18 mice, mouse offset sd 2, unit sd 3): hierarchical CI coverage 0.96 vs naive 0.53 |
| 2026-11-09 | all | Mean = mean of per-mouse means (`weighting="mouse"`), not pooled over units (confirmed) | Every mouse counts equally; pooling would let mice with many units dominate |
| 2026-11-09 | all | "Not enough data / no differences" when the bootstrap CI of the difference between the top two groups includes 0 | Uses `compare_groups`; keeps the threshold the same across questions |
| 2026-11-09 | Q1 | Include all units (no firing-rate exclusion) | Excluding quiet units would bias the quantity Q1 asks about |
| 2026-11-09 | Q1 | Rate = spike count / full recording duration (LFP samples / 500 Hz) | First-to-last-spike duration inflates rates of units that drift out |
| 2026-11-09 | Q1 | Table: arithmetic mean in Hz; check that log10 rates give the same ranking | Matches "Mean, Units" columns; rates are skewed, so the log check guards against a few fast units driving the result |
| 2026-11-09 | Q2 | Average PSD over all channels of an area within each mouse | Stable; avoids picking a channel |
| 2026-11-09 | Q2 | External reference as provided; bipolar (neighbour-difference) as robustness check | Question asks for LFP power; bipolar shows how much is volume-conducted |
| 2026-11-09 | Q2 | Welch, 2 s windows, median across windows; integrate 1–100 Hz in µV² | Median is robust to noise bursts. Superlets considered and rejected for Q2: whole-recording average has no transients to resolve; kept as candidate for Q3 ripples |
| 2026-11-09 | Q7 | "Density" = % of an area's units classified fast-spiking | Volume density not computable without probe-to-area geometry |
| 2026-11-09 | Q7 | Classify by clustering (Gaussian mixture) on waveform features only (trough-to-peak, half-width, ...) | Data-driven; firing rate kept out of the clustering so it can serve as an independent check |
| 2026-11-09 | Q7 | Exclude units with positive (inverted) waveforms | Often axonal or poorly isolated |
| 2026-11-09 | Q7 | Check: narrow cluster should have higher firing rates; inspect duration histograms per area | Per-area check catches areas where excitatory cells are also narrow (e.g. thalamus-like) |
| 2026-11-09 | Q3 | Detect ripples with superlets (Moca et al. 2021): bursts with a time-frequency peak in ~150–200 Hz | Ripples are short transients, the case superlets are built for; band capped below the 250 Hz Nyquist limit |
| 2026-11-09 | Q3 | Per mouse and area, use the channel with the highest 150–200 Hz power | Analogous to choosing the pyramidal layer in hippocampus |
| 2026-11-09 | Q3 | Validate events: spectral peak in ripple band (not broadband) + concurrent sharp wave on neighbouring channels | Relative thresholds find "events" in any area; validation separates ripples from spikes/artifacts |
| 2026-11-09 | Q3 | Answer "Not enough data" if the spectrum shows the preprocessing removed power above ~150 Hz | 500 Hz sampling already cuts the upper ripple band |
| 2026-11-09 | Q8 | Measure: pairwise phase consistency (PPC, Vinck et al. 2010) per unit | Unbiased by spike count, so units with different rates are comparable |
| 2026-11-09 | Q8 | Reference LFP: per mouse and area, the channel with the highest 4–10 Hz power | Unit-to-channel mapping is not provided; theta can reverse phase with depth, so no channel averaging |
| 2026-11-09 | Q8 | Phase: zero-phase FIR band-pass 4–10 Hz + Hilbert transform | Standard, fast, comparable to other participants |
| 2026-11-09 | Q9 | E/I measure: fE/I (Bruining et al. 2020) on the 4–10 Hz amplitude envelope | Same band for all areas, matches Q8; original method used EEG alpha, theta is the dominant rodent rhythm |
| 2026-11-09 | Q9 | Only use data where DFA exponent > 0.6; report how many are excluded | fE/I is defined only for signals with long-range temporal correlations |
| 2026-11-09 | Q9 | Check: area ranking with 30–50 Hz aperiodic exponent (Gao et al. 2017, specparam) | Independent LFP-based E/I proxy |
| 2026-11-09 | Q10 | Baseline = inter-trial intervals (trial_end → next trial_start) | Furthest from task events |
| 2026-11-09 | Q10 | Timescale with abcTau (Zeraati et al. 2022); units: ms | ITIs are short segments, which bias simple autocorrelation fits; abcTau corrects for finite data length. Runtime to be checked on real data; fallback per-unit ACG exponential fit, only after asking |

| 2026-11-09 | Q4 | Pearson correlation of spike counts in 100 ms bins, Fisher-z averaged over pairs | Most common measure at this timescale; comparable across participants |
| 2026-11-09 | Q4 | Whole recording; subtract slow moving average (~10 s) from counts first | Question doesn't restrict the period; drift/arousal would otherwise correlate all pairs |
| 2026-11-09 | Q4 | Checks: rate-matched pairs across areas; also report mean absolute r | Count correlations scale with firing rate (de la Rocha 2007); negative interactions count too |

| 2026-11-09 | all | Drop the 12 broken trial rows (times missing or out of order) via `Mouse.valid_trials` | 0–5 rows per mouse out of 400–1000; mostly last trials that "end" ~20 min later (docs/data_notes.md) |
| 2026-11-09 | Q1, Q2, Q14 | "Entire recording" = all data from 0 s to the end, including the ~22 min post-task period (12/18 mice) | Matches the wording of the questions |
| 2026-11-09 | Q10 | Answer from ITI baseline; check with the post-task period (12 mice) and report both | ITIs are short (median 1.1 s); the long post-task stretch is a better-suited but not task-matched baseline |
| 2026-11-09 | Q12 | Decode Variable C as 0 vs 2, dropping the few C = 1 trials (chance 50%) | C = 1 occurs in only 6 mice, ≤ 13 trials each |
| 2026-11-09 | Q11, Q12 | Balance classes (Variable A ~80% ones) | Otherwise accuracy reflects class imbalance |

| 2026-11-09 | Q5 | Debiased wPLI (Vinck et al. 2011) on LFP, averaged over all channel pairs between two areas and over 1–100 Hz | Shared external reference and volume conduction inflate zero-lag measures like coherence; wPLI ignores zero-lag coupling; all pairs avoids channel selection |
| 2026-11-09 | Q5 | Check: inter-area spike-count correlations (100 ms bins, as Q4) | Independent of the LFP reference |
| 2026-11-09 | Q6 | Multivariate spectral Granger, time-reversed (mne-connectivity `gc_tr`, Winkler et al. 2016), 1–100 Hz | Robust to zero-lag mixing from the shared reference |
| 2026-11-09 | Q6 | Answer by A→B strength for the 3 offered directions; report net (A→B − B→A) as a check | Options list one direction per pair; net shows which direction dominates |
| 2026-11-09 | Q5, Q6 | Whole recording in non-overlapping 2 s epochs | Questions don't restrict the period |

| 2026-11-09 | Q11, Q12 | Pseudo-populations pooled across mice, same N units per area, trials resampled per class; CIs by resampling units and trials | Some mouse–area combinations have only 5 units; pooling is standard for decoding (not usable for Q13/Q14, which need simultaneous units) |
| 2026-11-09 | Q11 | Information = cross-validated balanced accuracy of L2 logistic regression (chance 50%) | Interpretable; balanced accuracy handles Variable A's 80/20 split |
| 2026-11-09 | Q11 | Time-resolved decoding in sliding windows aligned to stim and outcome (ITIs excluded); best window chosen on training folds only, accuracy reported on held-out folds | Segment not given a priori; nested selection avoids the upward bias of taking the max |
| 2026-11-09 | Q12 | Same-length window in each segment (≤ shortest segment, e.g. 0.3 s from segment start) | Segments differ (0.7 / 0.4 / 1.1 s); longer windows would be easier to decode |
| 2026-11-09 | Q12 | One pseudo-population pooled from all three areas | Question compares segments, not areas |
| 2026-11-09 | Q13 | Within mouse: trials × units spike counts in stim → outcome | Needs simultaneously recorded units; window (median 0.38 s) too short for within-trial dynamics |
| 2026-11-09 | Q13 | Participation ratio of the covariance eigenvalues | Continuous, threshold-free, widely used |
| 2026-11-09 | Q13, Q14 | N = 10 units per area, repeated random draws; skip mouse–area combinations with < 10 units (area 2 in mice 4, 10; area 3 in mice 1, 16) | Both measures grow with N |
| 2026-11-09 | Q14 | Network: units as nodes, spike-count correlations (100 ms, drift removed, as Q4) as edges, whole recording | Reuses Q4; LFP channels would trivially form depth modules |
| 2026-11-09 | Q14 | Signed modularity (Rubinov & Sporns 2011), Louvain consensus over 100 runs, minus mean Q of spike-time-shuffled networks | Keeps negative correlations; null removes the effect of network size and noise. Needs `bctpy` or own code |
| 2026-11-09 | Q15 | LFP Lempel-Ziv complexity (Schartner et al. 2015): channel amplitude binarized at its median, per trial over stim → trial end, divided by the time-shuffled value, averaged over trials | Widely used; shuffle normalization removes length and spectrum effects |
| 2026-11-09 | Q15 | 10 LFP channels per area, repeated draws | LZc across channels depends on channel count (10–55) |
| 2026-11-09 | Q15 | Check: same LZc on binary population spike matrix (N = 10 units, as Q13) | Spikes as an independent signal |

| 2026-11-09 | Q7 | (provisional) Number of mixture components chosen by BIC (2–6, best 3); fast-spiking = component with shortest trough-to-peak | 2-component model split area 1's unimodal 0.5 ms peak (42% "FS", no rate difference); see QUESTIONS.md #1 |
| 2026-11-09 | Q2 | Welch median averaging is bias-corrected for noise-like signals (verified on white noise); a pure sine would be overestimated ~1.44x, irrelevant for LFP | Test `test_median_welch_band_power_of_noise` |

| 2026-11-09 | Q13, Q14 | (provisional) Drop one unit of every within-mouse pair with 100 ms count correlation r > 0.8 | Likely the same neuron split into two units; would create fake dimensions/modules. QUESTIONS.md #5 |
| 2026-11-09 | Q3 | (provisional) Narrowband ratio threshold 3 (not 2) | Synthetic test: sharp broadband transients can reach ~2; real ripple bursts ≥ 9 |

| 2026-11-09 | Q3 | Answer "Not enough data / no differences": released LFP is low-pass filtered near 100 Hz; 150–200 Hz is an identical noise floor in all areas (spread 1.04x vs 18.9x at 60–90 Hz) | Pre-registered rule; exploratory 110–140 Hz detector reported as check (QUESTIONS.md #7) |
| 2026-11-09 | Q6 | (provisional) 5 s epochs (not 2 s); each area reduced to top 10 PCs; TRGC = gc − gc_tr | mne needs ≥ 5 cycles at 1 Hz; mne's gc_tr is GC of reversed data (verified on synthetic data) |
| 2026-11-09 | Q8 | (provisional) Units need ≥ 50 spikes for PPC (none excluded in practice) | PPC is unbiased but very noisy for few spikes |
| 2026-11-09 | Q9 | (provisional) fE/I windows 5 s, 80% overlap (Bruining default); DFA fitted 2–60 s; envelope downsampled to 50 Hz | Defaults from the original paper adapted to a ~6 Hz-bandwidth envelope |
| 2026-11-09 | Q11 | (provisional) N = 100 units per area, 100 ms windows (stim −0.6..+0.4 s, outcome −0.3..+1.0 s), 5 folds, 20 resamples; window chosen on inner split of training trials | Area 3 has 307 units after duplicate removal; nested choice avoids max bias (tested on null data) |
| 2026-11-09 | Q12 | (provisional) Window = 10th percentile of stim→outcome duration, rounded down to 50 ms; N = 150 units from all areas | Equal-length windows that fit in ≥ 90% of trials |
| 2026-11-09 | Q13 | (provisional) Rates (count / window length) and PR of the correlation matrix (z-scored units); 100 draws. Covariance PR on raw counts reported as check | Window length varies per trial; covariance PR is dominated by the highest-rate unit |
| 2026-11-09 | Q14 | (provisional) Exact Q* maximization over all 115,975 partitions of 10 nodes instead of Louvain; null = circular shifts ≥ 60 s; 20 draws × 10 nulls | Exact optimum is better than a heuristic and needs no extra package |
| 2026-11-09 | Q15 | (provisional) Hilbert amplitude of the broadband LFP over the whole recording, median-binarized per channel and trial; 10 channel draws; spike check with 5 ms bins | Follows Schartner et al. 2015 |
| 2026-11-10 | Q15 | (provisional) Segment = stim → min(trial end, stim + 3 s); Hilbert amplitude per trial segment padded by 1 s; mice run in parallel | Some trials last minutes and LZ76 cost is quadratic in length (QUESTIONS.md #13) |
| 2026-11-10 | Q15 | Exclude trials with stim → trial end > 3 s (user); cap at 3 s reported as check | Long trials are slow / disengaged responses (long stim → outcome; outcome → end is always ~1–2 s), so they are behaviourally different |
| 2026-11-10 | Q3 | Answer from the 110–140 Hz detector (user); describe the low-pass filtering problem in the answer box; 150–200 Hz gate kept as check | Classic ripple band holds no neural signal in the released LFP |
| 2026-11-10 | Q6 | Main measure = net TRGC (user); one-way TRGC and plain GC as checks, all shown in the results page | One-way TRGC is negative in almost every direction and not interpretable on its own; net TRGC is the Winkler / mne-connectivity convention |
| 2026-11-10 | Q9 | Main measure = 30–50 Hz aperiodic slope (user); fE/I kept as check and mentioned in the answer box | fE/I needs DFA > 0.6; 50–60% of channels fail, only 11–14 mice remain |
| 2026-11-10 | Q10 | abcTau installed (user approved). Time in units of one 5 ms bin (deltaT = binSize = 1), OU + Poisson model, normalized AC to 0.5 s, prior 10–1000 ms, MAP; local profile 50 samples/step, stop < 3% acceptance; full profile (abcTau examples) 100 / 1% for the HPC | Full settings take ~50 min per unit (~2,000 CPU-h for all fits) |
| 2026-11-10 | Q10 | (provisional) Post-task check uses consecutive 1 s segments (not 10 s) | Same segment length as the ITI fits, so the finite-length bias is matched; 10 s segments would be ~5× slower per fit |
| 2026-11-10 | all | Unit sanity checks added (Q0): ISI < 1.5 ms (Hill contamination), ACG refractory dip, presence ratio, rasters | User request |
| 2026-11-10 | all | Highly correlated unit pairs: tested by cross-correlogram; same spikes within 0.2 ms of the CCG peak in ≥ 50% of the smaller unit's spikes = duplicate → **drop** the smaller unit (merging would double-count spikes) | 55 pairs are duplicates, none is a split neuron (QUESTIONS.md #15) |
| 2026-11-10 | all spike Qs | Use only **good** units (Hill contamination ≤ 0.1, present in ≥ 90% of 1-min bins) and drop the smaller unit of every duplicate group (user) → 1,153 of 1,449 units (area 1: 567, 2: 337, 3: 249); one shared filter, `con2phys.quality.analysis_units` | Well-isolated, stable single units; duplicates would double-count spikes |
| 2026-11-10 | Q7 | BIC-selected mixture confirmed (user); area-1 caveat (narrow units fire slower than broad ones) in the answer box | |
| 2026-11-10 | all | Keep the strict answer rule (user) | |
| 2026-11-10 | Q10 | Run abcTau with the full settings (100 samples/step, stop < 1% acceptance) on the FMI HPC (user): array job over chunks of the job list, cebra image (numpy/scipy/pandas/joblib), abcTau + our code shipped as source, spike-time export instead of raw data (`scripts/make_q10_bundle.py`, `hpc/q10_abctau.slurm`) | ~2,000 CPU-h |
| 2026-11-10 | Q10 | After the HPC pilot (job 667861; 12 of 17 fits prior-dominated at 5 ms bins): autocorrelation on **50 ms bins** (OU rate still generated at 5 ms), fit only units with a significantly **positive lag-1 autocorrelation** (z > 1.96 vs within-segment shuffles) and report the fraction excluded per area; **check: Murray et al. (2014)** area-level autocorrelation per mouse and area (user) | At 5 ms the counts are 0/1 and the autocorrelation is noise; at 50 ms half the units show positive, the other half negative autocorrelation, which a one-timescale OU process cannot fit |
| 2026-11-10 | Q10 | Full run: HPC array job 667865 (48 tasks, 16 CPUs, all completed, 16–34 min, ≤ 1.9 GB); 2,306 fits copied to `cache/q10/full/`; answer per the strict rule (see QUESTIONS #22) | Reproducibility |
| 2026-11-10 | Q10 | Answer "Not enough data / no differences" (areas 1 and 3 tie; user) | Strict rule |
| 2026-11-10 | Q7 | Answer "Not enough data / no differences" (BIC mixture; user); fixed 0.4 ms cut (→ Area 3) and the area-1 caveat in the answer box | Strict rule |
| 2026-11-10 | Q1 | No presence criterion for Q1 (contamination ≤ 0.1 + duplicates removed, 1,247 units); good units as check (user) | The presence criterion removes units silent for parts of the recording, i.e. low-rate units (mostly area 2), which biases a firing-rate comparison upward |
| 2026-11-10 | Q15 | Keep LFP LZc as main; add per-channel LZc (each channel alone, up to 20 per area) as check (user) | Separates temporal complexity from spatial redundancy |
| 2026-11-10 | Q6 | Keep the implementation; add net TRGC per band (theta 4–10, beta 13–30, gamma 30–80 Hz) as check (user) | |
| 2026-11-10 | Q14 | All units of an area as one network (≥ 10 units), Q* by generalized Louvain (best of 50 node orders), null = Hirschberger-Qi-Steuer random correlation matrices matched in mean and variance of the correlations (Zalesky et al. 2012), measure Q* − null; N = 10 exact result kept as check (user) | The N = 10 null simulation showed Q* there is a size effect and tracks shared correlation |
| 2026-11-10 | all | Linear mixed model check on every answer: value ~ group, random intercept per mouse (+ mouse × group when several observations per mouse and group), REML; top − runner-up contrast, same rule (user) | Reviewers who expect LMMs (Aarts et al. 2014) |
| 2026-11-10 | LFP | LFP quality screen (`notebooks/q00_lfp_quality.py`): neighbour PSD deviation (1–140 Hz) and neighbour correlation, robust z beyond 5 (within mouse and pooled over mice), line-noise peaks, artefact epochs. Exclude mouse 2 (all areas), area 1 of mouse 13 and all flagged channels from Q2, Q3, Q5, Q6, Q8, Q9, Q15 (user) | Mouse 2: neighbour correlation 0.57–0.77 vs ≥ 0.93 elsewhere; mouse 13 area 1: median 0.78, one channel anticorrelated |
| 2026-11-10 | LFP | Notch (zero-phase IIR, Q = 30) only at each mouse's own detected mains peaks (50/100 Hz: European recordings; 60/120 Hz: US recordings, per the user); Q9 slope fit leaves out bins within 2 Hz of a notched peak (user) | 120 Hz lies in the Q3 band, 50 Hz at the edge of the Q9 fit |
| 2026-11-10 | Q15 | Mouse-areas with < 10 clean channels (mouse 13 area 2: 5, mice 15 and 18 area 1: 9) use all their channels; mentioned in the answer box (user) | Keeps all mice in the main measure |

## Prior experience (Section 2 of the questionnaire)

| Q | Rating (1–10) |
|---|---|
| Q1 | 7–8 |
| Q2 | 4–6 |
| Q7 | 4–6 |
| Q3 | 4–6 |
| Q8 | 4–6 |
| Q9 | 4–6 |
| Q10 | 4–6 |
| Q4 | 4–6 |
| Q5 | 4–6 |
| Q6 | 4–6 |
| Q11 | 4–6 |
| Q12 | 4–6 |
| Q13 | 4–6 |
| Q14 | 4–6 |
| Q15 | 4–6 |
