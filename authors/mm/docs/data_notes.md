# Data notes (dataset v1.1, .npy version)

What we found when we first looked at the data (9 Nov 2026). Load everything through
`con2phys.io.load_mouse(i)`.

## Files (per mouse, `data/raw/<i>/<i>/`)

| File | Content |
|---|---|
| `brain_area.npy` | pickled dict `{cluster_id, brain_area}`, one entry per unit; loaded with a numpy-only unpickler |
| `spikes.npy`, `clusters.npy` | spike times (s, float64) and cluster id per spike |
| `waveforms.npy` | (n_units, 128) float32 at 30 kHz, **in volts**; row order = `brain_area` order |
| `lfp_1/2/3.npy` | (channels, samples) float64 at 500 Hz, **in volts**; same length for all 3 areas |
| `trial_data.csv` | one row per trial; first column is a pandas index (dropped/ignored) |

## Sanity checks passed

- 18 mice, **1,449 units** (matches the website); recordings 54.6–100.8 min
- every unit has spikes; every spike's cluster id is in `brain_area`
- LFP: 10–55 channels per area, no flat channels, last spike ≈ end of LFP
- typical LFP std per channel: area 1 ≈ 20–50 µV, area 2 ≈ 60–150 µV, area 3 ≈ 250–380 µV

## Things that affect the analysis

1. **Broken trial rows (12 rows in 8 mice).** In 7 mice the *last* trial has `outcome` and
   `trial_end` ~20 min after `trial_start`, with `outcome > trial_end`. Mouse 3 has 5 trailing
   rows with NaNs, mouse 17 one row with NaN `outcome`.
2. **Post-task period.** In 12 of 18 mice the recording continues ~18–30 min (median 22 min)
   after the last trial, with no trial data. Mice 2, 9, 11, 14, 15 have < 1 min after the task.
   Pre-task periods are short (median 0.5 min).
3. **Trial segments are short** (medians): trial start → stim 0.69 s, stim → outcome 0.38 s,
   outcome → trial end 1.07 s, inter-trial interval 1.13 s (90th percentile 1.37 s).
4. **Variable A** is binary and imbalanced: ~80% of trials are 1.
5. **Variable B** is binary and roughly balanced.
6. **Variable C** takes values 0, 1, 2 (website says 1–3), but **1 is rare**: 0 trials in 12 mice,
   1–13 trials in the other 6. In practice C is binary (0 vs 2).
7. **Unit counts per area are small in places**: down to 5 units (mouse 10, area 2), 6 (mouse 4,
   area 2), 7 (mice 1 and 16, area 3). Population measures (Q11–Q15) must subsample to a common
   number of units.

## Not checked

- The organizers' `code-snippets.zip` was not downloaded or run; our own checks above replace it.
- Whether mouse 12 is the corrected v1.1 version cannot be told from the files themselves;
  the download was made after the 15 July 2026 fix.
