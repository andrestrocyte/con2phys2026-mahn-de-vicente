# Con2Phys 2026 · Joint answers

Mathias Mahn and Andrés de Vicente · Working draft for joint review

[Completed questionnaire](docs/questionnaire.pdf) · [How we ran the analyses](docs/methods.md)

## Q1 · Whole-session firing rate

Which brain area has the lowest firing rate over the entire recording?

**Area 2 · confidence 8/10**

We counted spikes over the entire recording, including quiet minutes. After removing duplicates and poorly isolated units, mean rates were 8.22, 5.48 and 7.35 Hz in Areas 1, 2 and 3. We chose this screen because counting one cell twice would give it extra weight.

We kept 1,247 units after screening for contamination and duplicates. For each unit we divided its spike count by the full recording time, averaged within mouse and area, then gave each mouse equal weight. Resampling mice and their units put Area 2 below the next lowest area by 0.47 to 3.35 Hz (95% interval). As a check, we counted every released unit on the field recording’s clock. The means were 7.99, 5.31 and 6.99 Hz. Taking the median cell also put Area 2 lowest.

Requiring a unit to fire in at least 90% of minutes raised its Area 2 mean to 6.32 Hz and made the separation uncertain. That rule favors cells that fire more consistently.

[Recording, equations and estimates](notebooks/q01.ipynb)

## Q2 · Broadband LFP power

Which brain area has the highest broadband LFP power (1–100 Hz) over the entire recording?

**Area 3 · confidence 10/10**

We integrated each usable contact’s spectrum from 1 to 100 Hz, then compared areas across mice. Area 3 had about 52,792 µV², versus 8,632 in Area 2 and 1,156 in Area 1. Screening contacts matters because one noisy electrode can contribute a great deal of power.

For the table we removed contacts with unusual spectra or poor agreement with their neighbors and suppressed each mouse’s mains peaks. We estimated power in overlapping 2 s windows, took the median spectrum across windows and summed its power from 1 to 100 Hz. To see how much those choices mattered, we used 4 s windows and averaged all released contacts. Power then rose to 58,537 µV² in Area 3, but Area 2 was still well below it at 11,383 µV². We averaged contacts within each mouse before comparing mice.

Area 3 stayed highest when we subtracted neighboring contacts, used the middle contact alone or excluded frequencies near the mains supply. Absolute power depends on the reference.

[Recording, equations and estimates](notebooks/q02.ipynb)

## Q3 · Hippocampal-type ripples

Which brain area (if any) has the highest density of ripples (i.e. ”hippocampal” ripples traditionally occurring during sharp wave-ripples)?

**Area 3 · confidence 1/10**

We counted a burst only when a narrow 110–140 Hz oscillation coincided with a sharp deflection on another contact 100–200 µm away. We chose this detector because the question specifically asks about ripples associated with sharp waves. It gave 1.84 events/min in Area 3, 1.10 in Area 1 and 0.48 in Area 2.

We first checked the usable bandwidth. At 150–200 Hz, the largest and smallest regional median power densities differed by only a factor of 1.03 and all three spectra had reached a common noise floor. We therefore screened the usable contact with the strongest 110–140 Hz power in each mouse and area. A candidate had to exceed three standard deviations for at least 15 ms, carry over three times as much power as at 70–90 Hz, and coincide with a slow deflection exceeding three standard deviations on the second contact. We counted accepted events per recording minute.

On the 16 mice shared by Areas 3 and 1, the excess was 0.75 events/min (paired 95% interval 0.24 to 1.24). We have very low confidence in identifying hippocampal ripples here. Much of the usual rodent ripple band (roughly 150–250 Hz) was filtered out before release. The slower events we could measure co-occurred with sharp waves, but their frequency and anatomical origin leave their identity uncertain.

[Recording, equations and estimates](notebooks/q03.ipynb)

## Q4 · Spike-count interactions at 100 ms

In which brain area are pairwise spike train interactions strongest at the 100 ms timescale?

**Not enough data / no differences · confidence 6/10**

We counted spikes in 100 ms bins. After removing slow rate changes, the mean signed correlation was 0.026 in Area 1, 0.078 in Area 2 and 0.082 in Area 3. Oppositely signed pairs can cancel in this average.

The signed analysis asks whether two units tend to fire more, or less, together than their recent rates would predict. We subtracted a 10 s moving mean from each unit and averaged correlations on the Fisher z scale before converting back to r. For a different question, how strongly the cells were related in either direction, we centered counts within 5 s blocks and used the absolute correlation. Shifting counts within each block gave a baseline for the apparent strength that occurs by chance. Above that baseline the means were 0.027, 0.074 and 0.089 in Areas 1, 2 and 3.

Areas 2 and 3 both showed stronger coupling than Area 1 descriptively. We could not separate the two leaders.

[Recording, equations and estimates](notebooks/q04.ipynb)

## Q5 · Undirected functional connectivity

Which brain area pair has the strongest undirected functional connectivity?

**Not enough data / no differences · confidence 2/10**

We measured whether one area’s field consistently led or lagged another. The 1–100 Hz contact-pair analysis gave very similar scores for 1–2 and 1–3 (0.146 and 0.145). A consistent lag counts in either direction, so this measure compares pairs.

We cut the fields into 2 s stretches. At each frequency we asked whether the lag kept the same sign across stretches, giving more weight to stretches with a larger out-of-phase component. The squared index has the same value whichever area we name first. For the broadband estimate we scored each clean contact pair before averaging. The depth-based analysis instead averaged nearby contacts into three traces per area and compared the nine cross-area combinations. Ordinary coherence, which also counts simultaneous fluctuations, put 1–2 first.

When we averaged contacts by depth and focused on 4–30 Hz, 1–3 and 2–3 were almost tied (0.1605 and 0.1607). Band and contact grouping changed together. We could not identify a strongest pair across these choices.

[Recording, equations and estimates](notebooks/q05.ipynb)

## Q6 · Directed functional connectivity

Which brain area pair has the strongest directed functional connectivity?

**Not enough data / no differences · confidence 1/10**

We asked whether knowing one area’s recent activity helps predict another area a moment later. The questionnaire offers three directions. We tested those directions in the local field and in the spikes recorded from the same three areas.

For the field analysis we kept ten components per area and used 80 ms of field history. We compared the forward and backward predictive scores, repeated this in reversed time and averaged the net difference over 1–100 Hz. For the spike analysis we counted activity in 40 ms bins and predicted the next count from the target, the source, the third area and task timing. Removing only source history told us what that area added on held-out blocks. Among the three questionnaire directions, the matched spike model gave its highest mean to 3 → 1 (1.68 bits per 1,000 bins).

The field favored 1 → 2 on average, but the 95% interval for its advantage over 3 → 1 ran from −0.020 to +0.207. In the spike analysis the leading direction changed when we matched the number of units across areas. Neither recording gave us a clear strongest direction. These measurements describe prediction. Establishing a causal connection would require additional evidence.

[Recording, equations and estimates](notebooks/q06.ipynb)

## Q7 · Putative fast-spiking cells

Which brain area has the highest density of putative fast-spiking interneurons based on spike waveform and/or spike train features?

**Not enough data / no differences · confidence 5/10**

We measured the time from trough to peak and the width of the trough. The shortest-waveform mixture accounted for about 8%, 18% and 24% of sampled units in Areas 1, 2 and 3. Area 3 led on average, but its difference from Area 2 included zero.

We measured each isolated unit on its best channel. A mixture fitted to trough-to-peak time and trough half-width identified three waveform groups. We counted the shortest group, averaged the resulting percentages across mice, then repeated the count with a simple 0.35 ms cutoff. The cutoff gave 7.8%, 18.8% and 26.0%. We checked firing because narrow units in Area 1 actually fired more slowly than broad units there (median 5.5 versus 7.2 Hz). Waveform width alone is a particularly uncertain label in that area.

On 1,132 shared units, the mixture and the fixed-width rule agreed on 1,123 classifications. Adding a minimum firing rate strengthened the Area 3 lead for that narrower cell definition. Our denominator counts sampled units. Converting it to cells per tissue volume would require a measure of sampling yield.

[Recording, equations and estimates](notebooks/q07.ipynb)

## Q8 · Theta phase locking

In which brain area are spikes most strongly phase-locked to its own LFP in the 4–10 Hz range?

**Area 3 · confidence 9/10**

We assigned each spike a position in the local 4–10 Hz cycle. If spikes repeatedly arrived at similar positions, their pairwise phase consistency was high. Using the clean contact with the strongest theta rhythm, Area 3 scored 0.0576 compared with 0.0005 in Area 2.

We filtered the local field at 4–10 Hz, used the Hilbert phase to locate each spike on the cycle and compared pairs of spike phases within a unit. A pair at the same phase contributes +1, and a pair half a cycle apart contributes −1. For the strongest-contact estimate we required at least 50 spikes per unit. In the second analysis we used several contacts so that finding a single channel with unusually strong theta could not determine the ranking. Across contacts, mean phase consistency was 0.042 in Area 3 and about 0.001–0.002 in the other areas.

Area 3 also led when we averaged over contacts and required the two spikes in each pair to come from different two-second blocks. This checks whether one brief burst drives the apparent locking.

[Recording, equations and estimates](notebooks/q08.ipynb)

## Q9 · Excitation relative to inhibition

Which brain area has the highest excitation-inhibition ratio (i.e., the strongest relative excitation)?

**Area 1 · confidence 3/10**

We selected Area 1 using the spectral proxy for relative excitation. Its 30–50 Hz slope was the flattest (−0.92 versus −1.60 and −1.39), and the ordering held over 30–70 Hz on the same mice. This answer depends on the link between a flatter spectrum and greater relative excitation.

We fitted log power against log frequency on each clean contact, leaving out bins near the removed mains peaks, then averaged within each mouse. On the same 16 mice the Area 1 slope exceeded Area 3 by 0.46 over 30–50 Hz and by 0.84 over 30–70 Hz. We also added the firing rates of broad units and narrow units separately and divided the totals after adding 1 Hz to each. If a mouse yielded no narrow unit, the denominator was exactly 1 Hz. This makes it possible to get a large ratio even when inhibitory cells elsewhere in that area are active.

The broad-to-narrow spike-output ratio also ranked Area 1 first, but 11 of 18 mice yielded no narrow unit there. A small denominator can inflate the ratio. A theta-envelope estimate was inconclusive. Neither field nor spike recordings give us excitatory and inhibitory synaptic currents directly.

[Recording, equations and estimates](notebooks/q09.ipynb)

## Q10 · Baseline neuronal timescale

Which brain area has the shortest intrinsic neuronal timescale during baseline activity?

**Not enough data / no differences · confidence 5/10**

We estimated how long a cell’s firing fluctuations persisted during baseline. Among cells with measurable positive autocorrelation, the estimated decay times were about 150 ms in Area 3 and 155 ms in Area 1. About 62% of tested Area 2 cells failed the fitting criterion, versus 7% in Area 1.

For the cell-level estimate we used 50 ms spike counts in the first second of long inter-trial gaps. We fitted a simulated decay only to units with a measurable positive correlation at the first lag. That gives a timescale for cells that passed the screen. To include the population more broadly we used the final second of eligible gaps, averaged the correlations within each mouse and area, then fitted a decay. The means were 383, 561 and 227 ms. The methods differ in which cells and part of baseline they sample, as well as in when they average.

We also averaged correlations within each mouse and area before fitting a decay. Allowing an offset put Area 3 first, while fixing the offset at zero put Area 1 first. We could not identify a shortest area robustly.

[Recording, equations and estimates](notebooks/q10.ipynb)

## Q11 · Information about variable A

Which brain area contains most information about variable A? Exclude inter-trial intervals. The specific trial segment on which to base the analysis is not given because it cannot be determined a priori for variable A.

**Not enough data / no differences · confidence 4/10**

We asked how well spikes predicted A on held-out trials. A decoder pooling units across mice and selecting the time window on training trials reached its highest mean accuracy in Area 2. Uncertainty across resamples left the lead unresolved.

We built the pooled decoder from 100 units per area, chose the best 100 ms window using training trials alone, then scored the two A labels equally on held-out pseudo-trials. Accuracy averaged 92.4% in Area 2 and about 85% in the other areas. For the within-mouse decoder we joined the rates from the three trial segments, held out contiguous trial blocks and scored how much probability the spikes added for the correct label over its frequency in training. This keeps the correlations among cells that were recorded together. The table reports this gain in bits per trial.

When we kept simultaneously recorded units together and matched their numbers, Area 3 gave the largest gain over the training-set prior. Its advantage over Area 2 was 0.052 bits/trial (paired 98.33% interval −0.016 to +0.123). Both approaches leave the winning area uncertain.

[Recording, equations and estimates](notebooks/q11.ipynb)

## Q12 · Where variable C is best decoded

During which trial segment is variable C best decoded?

**Stimulus → outcome · confidence 3/10**

We selected stimulus to outcome because the question asks about whole trial segments. On 9,840 trials from 18 mice that could support either comparison, full-segment recall favored stimulus to outcome by 6.32 percentage points. Using only the first 200 ms of each segment reversed the order and favored outcome to trial end by 11.67 points. The pooled decoder also favored post-outcome activity at segment onset.

The pooled decoder combined 150 units and used C=0 and C=2, with each label contributing equally. Its first-window accuracies were 57.2%, 69.5% and 83.5% in trial order. The within-mouse decoder kept each mouse’s recorded population and observed labels, trained on separate trial blocks and scored each label equally. With complete segments its recalls were 47.1%, 68.1% and 61.0%. To isolate the effect of window placement we then kept the same units, trials, labels and folds and moved only the 200 ms counting window.

Sliding the window on those same trials showed recall rising from 55.2% to 69.2% through stimulus to outcome and falling from 66.8% to 49.2% after outcome. The adjacent pre- and post-outcome windows differed by 2.3 points (paired 95% interval −0.4 to +4.9). Timing within each segment accounts for much of the apparent disagreement.

[Recording, equations and estimates](notebooks/q12.ipynb)

## Q13 · Population dimensionality

In which brain area is the dimensionality of neural activity highest? Use the segments from stimulus presentation to outcome to answer this question.

**Area 1 · confidence 9/10**

We asked how many independent patterns were needed to describe activity between stimulus and outcome. With ten cells per area and one firing rate per trial, Area 1 used 8.68 effective dimensions, compared with 7.78 and 7.74 in Areas 2 and 3.

For the trial-level estimate we repeatedly drew ten cells from each eligible area, standardized their rates and measured how the variation was distributed across the directions of their correlation matrix. Ten equally variable directions would give ten dimensions. In a second analysis each observation was a 100 ms count bin, so changes within a trial could also contribute. We matched cell numbers within each mouse and obtained 13.7, 11.6 and 10.1 dimensions. The absolute values depend on how many cells enter and what counts as an observation. We compared the ordering across methods.

Area 1 also led when we used 100 ms bins, matched cell counts and removed the average stimulus response. Standardizing each unit matters. A raw covariance analysis gives large-variance cells extra weight and lost the clear separation.

[Recording, equations and estimates](notebooks/q13.ipynb)

## Q14 · Whole-recording modularity

In which brain area is modularity the lowest? Use the entirety of the recording to answer this question.

**Not enough data / no differences · confidence 4/10**

We grouped units whose spike counts varied together. After accounting for the grouping expected in simulated correlation graphs, Area 2 had the lowest mean excess modularity, close to Area 3. Their difference was uncertain.

For the signed network we removed each cell’s 10 s moving average, correlated 100 ms spike counts and searched for groups with strong internal connections. Even random networks can appear modular after this search. We therefore ran the same search on 20 simulated correlation matrices with the same size, mean and variance, and subtracted their average score. In the positive-weight analysis we retained only positive connections and checked whether the groups reappeared in held-out blocks. That analysis gave mean modularities of 0.122, 0.150 and 0.185. The signed and positive scores have different baselines.

The positive-weight graph put Area 1 lowest. After removing slow fluctuations, Area 2 was lowest. Finding structure in one graph is easier than establishing that one area consistently has less of it than the others. We could not establish that ordering here.

[Recording, equations and estimates](notebooks/q14.ipynb)

## Q15 · Signal complexity during the task

In which brain area is the neural signal most complex? Use the segments from stimulus presentation to trial end to answer this question.

**Area 1 · confidence 8/10**

We counted the variety of patterns in the local field between stimulus and trial end. Area 1 had the highest normalized Lempel–Ziv complexity of the amplitude envelope (0.56 versus 0.30 and 0.43). It also had the greatest diversity of short voltage orderings.

For trials up to 3 s long we turned each channel’s amplitude envelope into a sequence of above- and below-median values. We counted new phrases across ten sampled channels and divided by the count after shuffling the symbols. For an independent description of local voltage patterns, we took five samples 4 ms apart and recorded their order from lowest to highest. Repeated use of the same order gives low entropy. The normalized entropies were 0.900, 0.825 and 0.836 in Areas 1, 2 and 3. Both measurements therefore place Area 1 first despite counting different features.

Scrambling phase while preserving the middle contact’s spectrum reproduced much of the ordinal result. The spectrum therefore accounts for much of what this measure detects. The spike-based control was inconclusive. We select Area 1 for the recorded field.

[Recording, equations and estimates](notebooks/q15.ipynb)

## Questionnaire ratings

All ratings use the form’s 1–10 scale. Expected consensus is our prediction of how often other teams would choose the same answer.

| Question | Confidence | Prior experience | Expected consensus |
|---|---:|---:|---:|
| Q1 · Whole-session firing rate | 8 | 10 | 9 |
| Q2 · Broadband LFP power | 10 | 5 | 9 |
| Q3 · Hippocampal-type ripples | 1 | 3 | 4 |
| Q4 · Spike-count interactions at 100 ms | 6 | 8 | 6 |
| Q5 · Undirected functional connectivity | 2 | 5 | 5 |
| Q6 · Directed functional connectivity | 1 | 4 | 5 |
| Q7 · Putative fast-spiking cells | 5 | 7 | 4 |
| Q8 · Theta phase locking | 9 | 5 | 8 |
| Q9 · Excitation relative to inhibition | 3 | 5 | 3 |
| Q10 · Baseline neuronal timescale | 5 | 6 | 5 |
| Q11 · Information about variable A | 4 | 8 | 4 |
| Q12 · Where variable C is best decoded | 3 | 8 | 3 |
| Q13 · Population dimensionality | 9 | 9 | 9 |
| Q14 · Whole-recording modularity | 4 | 6 | 4 |
| Q15 · Signal complexity during the task | 8 | 5 | 7 |
