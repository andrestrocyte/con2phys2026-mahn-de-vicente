# Q12: decoding variable C across trial segments

All outputs are local. The original questionnaire and its primary answer remain a full-epoch result. This supplement independently reconstructs the feature arrays, decoder, held-out predictions and controls from the retained spikes and native trial CSVs.

## What Q12 compares

The three entries are trial segments, not brain areas: trial start to stimulus, stimulus to outcome, and outcome to trial end. All released units from all three areas are combined within each mouse. A separate model is fit in each segment and each mouse.

For each complete trial, count each neuron’s spikes in the segment, divide by its duration in seconds, and apply log(1 + rate). Five contiguous test folds have two retained-trial guard bands. Scaling uses training-fold means/SDs only; z-scores are clipped to ±5. Class-mean population patterns and a shared within-class covariance are estimated on training trials. The covariance is 0.8 empirical covariance + 0.2 identity; equal-prior linear discriminant scores select the class. This custom implementation is reproduced exactly rather than replaced by a library implementation with potentially different shrinkage normalization.

Balanced accuracy is the arithmetic mean of held-out recall across the C codes present in that mouse. Correct predictions for a rare class therefore receive the same class-level weight as those for a common class. We then average the 18 mouse scores equally. Chance is 1/K: 50% for 13 mice and 33.3% for five mice, averaging 45.37% across mice. Circular label shifts yield empirical averages near that value.

| Segment | Mean balanced accuracy | 95% mouse-bootstrap CI |
|---|---|---|
| Before stimulus | 47.12% | 42.98–50.96% |
| Stimulus to outcome | 67.82% | 61.65–73.53% |
| After outcome | 61.44% | 55.59–66.87% |

**Full epochs:** before/during/after means 47.12/67.82/61.44%. During − after = 6.37 percentage points, adjusted paired interval [1.95, 11.27].

**Within-trial matched:** before/during/after means 47.61/63.25/66.36%. During − after = -3.11 percentage points, adjusted paired interval [-7.24, 0.96].

**Duration only:** before/during/after means 45.41/55.78/49.17%. During − after = 6.62 percentage points, adjusted paired interval [0.27, 14.23].

**Shifted labels:** before/during/after means 45.14/44.79/45.01%. During − after = -0.22 percentage points, adjusted paired interval [-0.88, 0.48].

**Common C codes:** before/during/after means 52.14/72.94/66.98%. During − after = 5.96 percentage points, adjusted paired interval [2.14, 9.46].

**Full, same eligible trials:** before/during/after means 47.59/66.86/61.10%. During − after = 5.76 percentage points, adjusted paired interval [1.77, 9.98].

**Fixed 200 ms prefixes:** before/during/after means 46.25/55.20/67.13%. During − after = -11.93 percentage points, adjusted paired interval [-17.55, -6.83].

## Interpretation of the controls

The original matched-prefix condition uses the first min(0.5 s, shortest segment in that trial) seconds in each segment. It equalizes exposure among the three segments within a trial, but not across trials. The highest mean changes to after-outcome, while the paired during-versus-after interval includes zero. Prefix matching changes both duration and the sampled time within each segment, so the reversal cannot be attributed solely to unequal spike counts. Window duration can still covary with C across trials in this original control.

An additional exploratory analysis therefore fixes every analyzed segment window at 200 ms. Only trials with all three segments at least 200 ms are eligible. The analysis also fits full-epoch decoders on that identical eligible subset, using identical folds and labels, to expose effects of trial selection. Full segments on this subset still favor stimulus-to-outcome (66.86% versus 61.10%); fixed prefixes favor after-outcome (67.13% versus 55.20%), with after higher in 17 of 18 mice. The after-minus-during paired 98.33% interval is [6.83, 17.55] percentage points. This condition supplements the original analysis and does not replace its estimand. The 200 ms window was chosen as a constant-duration diagnostic before its scores were computed, not as an optimized window.

The duration-only decoder uses one feature, log segment length, with the same classifier and folds. It reveals association between task timing and C; its accuracy must not be subtracted from neural accuracy and interpreted as an information decomposition. The shifted-label control averages seven deterministic circular shifts and is not a proof that all temporal/task confounding has been removed.

The two common C codes are 0 and 2 as stored in the supplied arrays/CSV. Thirteen mice contain only those codes; five also contain code 1, with 7, 13, 3, 5 and 1 complete trials. Code meanings remain unknown. In a fold with no training example of a test label, the decoder cannot predict that unseen label. This is especially consequential for mouse 17’s single code-1 trial. All fold-level supports and every held-out prediction are saved, without silently removing the sparse class from the primary score. Restricting to common labels changes both target classes and the filtered sequence’s fold boundaries.

Bootstrap estimates use 20,000 seeded mouse resamples, reproducing the original 95% intervals; paired regional/segment differences use 98.33% intervals for three comparisons per condition. Controls and the fixed-window extension are exploratory; no global familywise guarantee is made across all alternative models. Model predictions show readout feasibility under these conditions, not causal or exclusive neural representation of C.

## Files and reproduction

Six figure sets have PNG, editable PDF/SVG, exact plotting tables and manifests. Each mouse’s compact NPZ retains feature arrays, trial clocks, C labels and predictions. heldout_predictions.csv, confusion_counts.csv and fold_label_support.csv expose score calculation and training support. All original trial labels/clocks are checked against independent CSVs.

Reproduce with the reference Miniforge interpreter: OPENBLAS_NUM_THREADS=1 /Users/deviandr/miniforge3/bin/python3 analysis/q12_decode_visuals.py.

The definition of balanced accuracy is documented in the [scikit-learn metric reference](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.balanced_accuracy_score.html). The original custom decoder is in analysis/spikes.py.
