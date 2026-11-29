# Q5 · Separate frequency range from contact grouping

The original 1–100 Hz estimate used all pairs of quality-screened contacts. The original 4–30 Hz estimate used three depth averages per area and a different contact screen. We crossed the two frequency ranges and two ways of grouping contacts to find out how each choice affects the ranking.

We started from the same full recordings and applied Mathias’s existing contact mask and mouse-specific mains notches in every run. We split the remaining contacts in each area into three contiguous depth groups. Averaging their Fourier coefficients is equivalent to averaging the traces before the transform. For both groupings we calculated the debiased squared weighted phase-lag index (wPLI²) on non-overlapping 2 s Hann windows. We averaged the 0.5 Hz frequency bins in each range, including both endpoints, and then averaged pair scores within each mouse. The 16 mice with all three areas contributed to every comparison. Mouse 2 failed the field screen and mouse 13 lacked a clean Area 1.

Ordinary magnitude-squared coherence on the same depth averages checks whether the answer changes when the measure also counts shared fluctuations at zero lag. The PDF table reports the original individual-contact estimate and its original 95% hierarchical intervals. The new comparisons use 50,000 paired mouse bootstrap draws, with 98.33% intervals for the three pairwise comparisons within each setting. The band and grouping contrasts are exploratory 95% intervals on changes in the gap between two regional pairs.

[Mouse scores](../data/q05_factorial_mice.csv) · [Pairwise contrasts](../data/q05_factorial_contrasts.csv) · [One-factor contrasts](../data/q05_factorial_effects.csv)

## What changes the answer?

| Measure | Contacts | Band | 1–2 | 1–3 | 2–3 | Pair above both alternatives |
|---|---|---|---:|---:|---:|---|
| wPLI² | Individual | 1–100 Hz | 0.1463 | 0.1451 | 0.1184 | None |
| wPLI² | Individual | 4–30 Hz | 0.1323 | 0.1792 | 0.1652 | None |
| wPLI² | Depth means | 1–100 Hz | 0.0661 | 0.1335 | 0.0978 | 1–3 |
| wPLI² | Depth means | 4–30 Hz | 0.1044 | 0.1684 | 0.1618 | None |
| Coherence | Depth means | 1–100 Hz | 0.2761 | 0.2003 | 0.2740 | None |
| Coherence | Depth means | 4–30 Hz | 0.4459 | 0.2628 | 0.3639 | 1–2 |

With individual contacts held fixed, narrowing the band shifted the wPLI² gap between 1–2 and 1–3 by −0.048 (95% interval −0.066 to −0.029) in favor of 1–3. With 1–100 Hz held fixed, grouping the contacts shifted that same gap by −0.069 (−0.094 to −0.044), again in favor of 1–3. Both analytical choices affected the comparison.

## Reproduce the comparison

Run `python analysis/q05_factorial.py MOUSE /path/to/mXX.nwb /path/to/mice/mXX.csv` for mice 1 and 3–18 using Python with NumPy, SciPy, pandas and h5py. Then run `python analysis/q05_factorial_summary.py /path/to/mice data`. We used the pinned release inputs listed in [the input manifest](../authors/adv/source/assets.json) in FMI SLURM array 688917. The summary checks the recomputed 1–100 Hz individual-contact means against the original archived mouse/pair values before restricting the comparison to mice with all three areas.
