# Con2Phys 2026 · Joint answers

Mathias Mahn and Andrés de Vicente · Working draft for joint review

We worked through the same recordings using field and spike measurements. Where the initial answers differed, we asked what changed when we held the cells or trials fixed. Each page gives our joint choice and the evidence behind it.

[Completed questionnaire](docs/questionnaire.pdf) · [How we ran the analyses](docs/methods.md)

## Q1 · Whole-session firing rate

Which brain area has the lowest firing rate over the entire recording?

**Area 2 · confidence 8/10**

For a whole-recording firing rate, a quiet minute counts just as much as an active one. We counted spikes over the full session for 1,247 units after removing likely duplicates and requiring a Hill contamination estimate of 0.10 or less. We kept cells that were silent for stretches of the recording because those cells are part of what the question asks us to describe.

We first averaged units within each mouse and area, then gave each mouse equal weight. The means were 8.22, 5.48 and 7.35 Hz in Areas 1, 2 and 3. Area 2 was 0.47 to 3.35 Hz below Area 3 in the 95% bootstrap interval. Counting every released unit within the field recording gave 7.99, 5.31 and 6.99 Hz. Taking the median recorded cell also put Area 2 lowest.

Requiring at least one spike in 90% of recording minutes raised the mean in Area 2 to 6.32 Hz. It still had the lowest mean, but we could no longer distinguish it from the runner-up under the screened-unit decision rule. Our choice of Area 2 applies to the whole recording, including intermittent cells.

[Recording, equations and estimates](notebooks/q01.ipynb)

## Q2 · Broadband LFP power

Which brain area has the highest broadband LFP power (1–100 Hz) over the entire recording?

**Area 3 · confidence 10/10**

A single noisy electrode can contribute substantial broadband power. For the estimates in the form we removed contacts with unusual spectra or poor agreement with their neighbors. This excluded mouse 2 and Area 1 of mouse 13. We filtered out each mouse’s mains peaks before estimating power.

We split each contact’s recording into 2 s Hann windows with 50% overlap, took the median Welch spectrum and integrated it from 1 to 100 Hz using the trapezoid rule. We averaged contacts within each mouse before comparing mice. Area 3 had 52,792 µV², Area 2 had 8,632 and Area 1 had 1,156. Using 4 s windows and averaging all released contacts gave higher absolute values, but Area 3 still had 58,537 µV² against 11,383 in Area 2.

Subtracting the voltage on neighboring contacts reduces the signal they share through the recording reference. Area 3 still led after that subtraction, when we used the middle contact alone, and when we excluded frequencies near the mains supply.

[Recording, equations and estimates](notebooks/q02.ipynb)

## Q3 · Hippocampal-type ripples

Which brain area (if any) has the highest density of ripples (i.e. ”hippocampal” ripples traditionally occurring during sharp wave-ripples)?

**Area 3 · confidence 1/10**

The first question for us was whether the released field recordings contained the frequencies needed to recognize a ripple. Around 150–200 Hz, the three areas had reached a similar noise floor. We therefore looked in the lower, still detectable 110–140 Hz band and required a sharp wave on a second contact.

We screened contacts against their neighbors, excluded mouse 2 and Area 1 of mouse 13, and notched each mouse’s mains peaks. On the contact with the strongest 110–140 Hz power, we estimated superlet power and divided each frequency’s power by its recording median. The band amplitude was the square root of the mean normalized power. A burst started and ended at 2 SD above the mean amplitude, needed a peak of at least 5 SD, and lasted 15–500 ms after merging gaps of 15 ms or less. We required normalized 110–140 Hz power to exceed three times the normalized 70–90 Hz power and a nearby contact’s 1–30 Hz deflection to exceed 3 SD in absolute value within 25 ms of the burst peak.

We counted 1.84 events/min in Area 3, 1.10 in Area 1 and 0.48 in Area 2. Across the 16 mice contributing to both Areas 3 and 1, the difference was 0.75 events/min (paired 95% interval 0.24 to 1.24). That is why we chose Area 3. Our confidence is 1/10 because the released signal was strongly attenuated across much of the usual rodent ripple band, roughly 150–250 Hz. A slower burst accompanied by a sharp wave is suggestive, but its hippocampal origin remains uncertain.

[Recording, equations and estimates](notebooks/q03.ipynb)

## Q4 · Spike-count interactions at 100 ms

In which brain area are pairwise spike train interactions strongest at the 100 ms timescale?

**Not enough data / no differences · confidence 6/10**

Two cells can have a strong relationship even when one fires less while the other fires more. We therefore asked both whether cells tended to fluctuate together and how strong their relationship was in either direction.

For the signed comparison we removed likely duplicate units, required estimated contamination of 0.10 or less and kept cells active in at least 90% of recording minutes. We counted spikes in 100 ms bins and subtracted each cell’s 10 s moving mean. After averaging pair correlations on the Fisher z scale, the mean correlations were 0.026, 0.078 and 0.082 in Areas 1, 2 and 3.

For the strength comparison we centered counts within 5 s blocks and took the absolute correlation. Shifting the counts in time within each block told us how much apparent strength to expect by chance. Subtracting that baseline gave 0.027, 0.074 and 0.089. Both measurements placed Area 1 lowest on average. Neither separated Areas 2 and 3 clearly enough for us to choose between them.

[Recording, equations and estimates](notebooks/q04.ipynb)

## Q5 · Undirected functional connectivity

Which brain area pair has the strongest undirected functional connectivity?

**Not enough data / no differences · confidence 2/10**

We used three measurements. First, we calculated debiased squared wPLI on individual LFP contact pairs to measure consistent nonzero phase lags. Second, we repeated wPLI after averaging neighboring contacts into three depth traces per area to see whether the ranking depended on contact grouping. Third, we used ordinary coherence on those depth traces to see what changed when we also counted fluctuations shared at zero lag.

We tested both 1–100 Hz and 4–30 Hz for both wPLI groupings on the same 16 mice, using 2 s Hann windows throughout. We removed contacts with poor neighbor agreement or unusual spectra, excluded mouse 2 and Area 1 of mouse 13, and notched each mouse’s mains peaks. With individual contacts, 1–2 and 1–3 were nearly tied at 1–100 Hz, and 1–3 led on average at 4–30 Hz. With depth averages, 1–3 led in both bands. It exceeded both alternatives only at 1–100 Hz (98.33% paired intervals). For ordinary coherence, 1–2 was higher than both alternatives at 4–30 Hz. At 1–100 Hz, it was close to 2–3.

We chose the fourth option. The original contact-level analysis had no clear winner, and the two checks with a clear lead favored different pairs. The table reports the original 1–100 Hz individual-contact wPLI.

[Recording, equations and estimates](notebooks/q05.ipynb) · [Frequency-by-grouping follow-up](docs/q05-followup.md)

## Q6 · Directed functional connectivity

Which brain area pair has the strongest directed functional connectivity?

**Not enough data / no differences · confidence 1/10**

We asked whether one area’s recent activity helped predict another area a moment later. For the field measurement we screened contacts against their neighbors, excluded mouse 2 and Area 1 of mouse 13, and notched the mains peaks. We summarized each area with ten field components and used 80 ms of history.

We compared prediction in both directions, repeated the comparison with time reversed to reduce the influence of shared voltage, and averaged the net score over 1–100 Hz. The field favored 1 → 2, but the 95% interval for its advantage over 3 → 1 ran from −0.020 to +0.207.

We asked the same predictive question of spikes in 40 ms bins. The model already knew the target’s recent activity, activity in the third area and task timing. We removed only the proposed source’s history and measured how much worse prediction became on held-out blocks. Among the offered directions, 3 → 1 had the highest mean gain with matched cell counts (1.68 bits per 1,000 bins). Changing which cells entered changed the leading direction. We could not choose a strongest connection from either signal.

[Recording, equations and estimates](notebooks/q06.ipynb)

## Q7 · Putative fast-spiking cells

Which brain area has the highest density of putative fast-spiking interneurons based on spike waveform and/or spike train features?

**Not enough data / no differences · confidence 5/10**

Area 3 had the largest fraction of narrow waveforms. To decide how much that tells us about fast-spiking cells, we first classified waveforms by shape and then checked the cells’ firing rates.

For the shape model we removed duplicates, required estimated contamination of 0.10 or less and activity in at least 90% of minutes, and excluded inverted waveforms. We measured trough-to-peak time and trough half-width on each unit’s best channel. Of three fitted groups, the shortest-waveform group accounted for 8%, 18% and 24% of sampled units in Areas 1, 2 and 3. A simple 0.35 ms cutoff gave 7.8%, 18.8% and 26.0%. On 1,132 units eligible for both rules, the classifications agreed for 1,123.

Width alone left the Area 3–Area 2 difference uncertain. Adding a minimum rate of 10 spikes/s strengthened the Area 3 lead, but it also changed which cells qualified. In Area 1 the narrow units actually fired more slowly than the broad ones (medians 5.5 and 7.2 Hz). We can rank the observed fractions under each definition. Choosing a highest interneuron density would require firmer cell identification and a measure of how much tissue we sampled.

[Recording, equations and estimates](notebooks/q07.ipynb)

## Q8 · Theta phase locking

In which brain area are spikes most strongly phase-locked to its own LFP in the 4–10 Hz range?

**Area 3 · confidence 9/10**

We asked where spikes landed most consistently in the local 4–10 Hz cycle. For the strongest-contact measurement we removed duplicates, required contamination of 0.10 or less, activity in at least 90% of minutes and at least 50 spikes per unit. We also screened field contacts against their neighbors, excluded mouse 2 and Area 1 of mouse 13, and notched the mains peaks.

Within each area we chose the clean contact with the strongest theta rhythm. We took the Hilbert phase at each spike and compared spike pairs from the same cell. Two spikes at the same phase contribute +1, while spikes half a cycle apart contribute −1. Area 3 had a mean pairwise phase consistency of 0.0576, compared with 0.0005 in Area 2.

Could one especially clear contact, or many spikes in one short burst, explain Area 3’s lead? Averaging over contacts still put Area 3 first (0.042 versus about 0.001–0.002 elsewhere). Requiring the two spikes to come from different 2 s blocks gave the same ordering.

[Recording, equations and estimates](notebooks/q08.ipynb)

## Q9 · Excitation relative to inhibition

Which brain area has the highest excitation-inhibition ratio (i.e., the strongest relative excitation)?

**Area 1 · confidence 3/10**

We chose Area 1 on the spectral evidence. For this estimate we screened contacts against their neighbors, excluded mouse 2 and Area 1 of mouse 13, and notched each mouse’s mains peaks. We fitted log power against log frequency from 30 to 50 Hz, leaving out bins within 2 Hz of the notched peaks. Area 1 had the flattest slope (−0.92, compared with −1.60 and −1.39). Under the spectral proxy, a flatter slope indicates greater relative excitation.

On the same 16 mice, the slope in Area 1 exceeded that in Area 3 by 0.46 over 30–50 Hz and by 0.84 over 30–70 Hz. We then asked whether the cells’ firing gave independent support. We classified widths up to 0.35 ms as narrow, summed firing rates in each class, added 1 Hz to each total and took the base-2 log of the broad-to-narrow ratio. Area 1 again ranked first, but 11 of 18 mice yielded no narrow unit there. In those mice, every ratio had a denominator of exactly 1 Hz regardless of how active the unsampled cells were.

The spike ratio therefore adds little evidence about synaptic inhibition. The theta-envelope check required long-range correlations (DFA exponent above 0.6). Only about 45% of contacts passed, and that estimate gave no clear winner. We are confident about the flatter recorded spectrum in Area 1 and much less confident about translating it into a ratio of excitatory and inhibitory synaptic currents.

[Recording, equations and estimates](notebooks/q09.ipynb)

## Q10 · Baseline neuronal timescale

Which brain area has the shortest intrinsic neuronal timescale during baseline activity?

**Not enough data / no differences · confidence 5/10**

For the table, we estimated a timescale for each neuron with abcTau. We counted spikes in 50 ms bins during the first second of each inter-trial gap of at least 1 s. After screening units for contamination, duplicates and presence, we fit cells firing at least 1 Hz with a first-lag autocorrelation above the shuffled baseline. We estimated each cell’s decay time by matching its autocorrelation to simulated spike counts. Area 3 had the shortest geometric mean (150 ms), close to Area 1 (155 ms). The fraction of tested cells that yielded no estimate was 7%, 62% and 23% in Areas 1, 2 and 3.

We checked whether the result depended on fitting cells one at a time. Using the first second of the gaps again, we calculated each cell’s correlation curve, averaged those curves within each mouse and area, and fit one exponential to that average. A cell could contribute correlations without passing the single-cell fit criterion. Area 1 had the shortest mean (200 ms versus 298 ms in Area 3), but the comparison was uncertain.

In a second pooled-curve check using the last second before the next trial, Area 3 was shortest when the curve could level off above or below zero, and Area 1 was shortest when it had to decay to zero. The ranking depended on how we estimated decay, so we could not choose a shortest area.

[Recording, equations and estimates](notebooks/q10.ipynb)

## Q11 · Information about variable A

Which brain area contains most information about variable A? Exclude inter-trial intervals. The specific trial segment on which to base the analysis is not given because it cannot be determined a priori for variable A.

**Not enough data / no differences · confidence 4/10**

We first asked how accurately 100 units from each area could decode A in a short window. For this pooled decoder we removed likely duplicates and required estimated contamination of 0.10 or less and activity in at least 90% of minutes. We kept windows inside trials, selected the best 100 ms window using training data alone and scored the two labels equally on held-out pseudo-trials. Each pseudo-trial draws a same-label trial separately for each cell.

Area 2 reached 92.4%, compared with about 85% in the other areas, but resampling the cells and trials left the lead uncertain. Pooling lets us compare equally large populations across areas. It also combines cells from different recordings. We therefore repeated the prediction within individual mice, matching cell counts across areas and using log-transformed firing rates from all three trial segments. We fit logistic regression with its regularization chosen within training folds, then tested on five contiguous held-out blocks. For each trial we took the base-2 log of the model probability of the true label divided by the training-fold label prior, then averaged the gain in bits.

With simultaneously recorded cells, Area 3 had the largest mean information gain. Its advantage over Area 2 was 0.052 bits/trial (paired 98.33% interval −0.016 to +0.123). A can be read out from the recordings, but neither comparison establishes where it is best represented.

[Recording, equations and estimates](notebooks/q11.ipynb)

## Q12 · Where variable C is best decoded

During which trial segment is variable C best decoded?

**Stimulus → outcome · confidence 3/10**

Using each complete trial segment, we decoded C best from stimulus to outcome. Within each mouse we kept the simultaneously recorded cells, fit shrinkage linear discriminant analysis to log(1 + spikes/s) in each segment, and tested on five contiguous trial blocks. We averaged recall equally across the observed C labels within each mouse, then averaged across mice. In trial order, mean recall was 47.1%, 68.1% and 61.0%. Yet using the first 200 ms of each segment gave a different answer. The pooled decoder used 150 units after duplicate removal, estimated contamination of 0.10 or less and activity in at least 90% of minutes. It compared C=0 with C=2, dropping a trial for a segment if 200 ms did not fit. It scored 57.2%, 69.5% and 83.5%.

Was that reversal due to pooling cells or to where we counted spikes? We kept the same cells, labels and held-out blocks within each mouse and restricted the comparison to the same 9,840 trials in 18 mice. Full segments favored stimulus to outcome by 6.32 percentage points. Taking just the first 200 ms on exactly those trials favored outcome to trial end by 11.67 points. Changing the window alone was enough to reverse the answer.

Sliding that window showed why. Recall rose from 55.2% to 69.2% as the window approached outcome and fell from 66.8% to 49.2% as it moved toward trial end. The 200 ms immediately before and after outcome were close (paired difference +2.3 points, 95% interval −0.4 to +4.9). We chose stimulus to outcome for the whole-segment question. For a window starting at each event, we would choose outcome to trial end.

[Recording, equations and estimates](notebooks/q12.ipynb)

## Q13 · Population dimensionality

In which brain area is the dimensionality of neural activity highest? Use the segments from stimulus presentation to outcome to answer this question.

**Area 1 · confidence 9/10**

Between stimulus and outcome, did the units vary together along a few shared patterns, or did their activity need more dimensions? For the trial-rate estimate we removed likely duplicates, required estimated contamination of 0.10 or less and activity in at least 90% of minutes, and kept mouse-area recordings with at least ten eligible units.

We repeatedly sampled ten cells, took one rate per cell per trial and calculated the participation ratio of their correlation matrix. Ten equally variable directions would give ten dimensions. We found 8.68 in Area 1, 7.78 in Area 2 and 7.74 in Area 3. Using 100 ms spike counts let us include fluctuations within a trial that a single rate would average away. With cell counts matched within each mouse, this gave 13.7, 11.6 and 10.1 dimensions. The two analyses used different population sizes, so we compared the regional order.

Area 1 also led after we subtracted the average response to the stimulus. The clear separation was lost when we used raw covariance, which gives more weight to high-variance cells. Our choice is strongest when each unit is put on the same scale.

[Recording, equations and estimates](notebooks/q13.ipynb)

## Q14 · Whole-recording modularity

In which brain area is modularity the lowest? Use the entirety of the recording to answer this question.

**Not enough data / no differences · confidence 4/10**

A search for groups of cells can find apparent communities even in a random network. We therefore asked how much grouping remained beyond that baseline. For the signed network we removed duplicate units, required estimated contamination of 0.10 or less and activity in at least 90% of minutes, and included only mouse-area recordings with at least ten eligible cells.

We subtracted a 10 s moving mean, correlated the cells’ 100 ms spike counts and searched for groups with strong internal connections. We ran the same search on 20 simulated correlation matrices matched in size, mean and variance and subtracted their mean score. Area 2 had the lowest average excess modularity, but it was close to Area 3.

Keeping only positive connections gave a different view of the groups. Here the uncorrected mean modularities were 0.122, 0.150 and 0.185 in Areas 1, 2 and 3. Area 1 had the lowest mean until we removed slow fluctuations, when Area 2 came out lowest. We could find communities, but their strength did not give us a reliable lowest area.

[Recording, equations and estimates](notebooks/q14.ipynb)

## Q15 · Signal complexity during the task

In which brain area is the neural signal most complex? Use the segments from stimulus presentation to trial end to answer this question.

**Area 1 · confidence 8/10**

We measured how varied the field activity was from stimulus to trial end. For the amplitude-envelope analysis we screened contacts against their neighbors, excluded mouse 2 and Area 1 of mouse 13, and notched each mouse’s mains peaks. We used trials lasting up to 3 s from stimulus to trial end and sampled ten contacts where available. Three mouse-area recordings had only five or nine clean contacts, so we used all that remained.

We marked each channel as above or below its median amplitude, counted new phrases in the resulting sequence and divided by the count after shuffling its symbols. Normalized complexity was 0.56, 0.30 and 0.43 in Areas 1, 2 and 3. We also took five voltage samples 4 ms apart and counted how often each possible ordering occurred. That measures the variety of local voltage shapes. Normalized entropy was 0.900, 0.825 and 0.836, again highest in Area 1.

At the middle contact, scrambling phase while preserving the spectrum reproduced much of the ordinal result. The spectrum can therefore explain much of the observed variety. A spike check using groups of ten duplicate-screened units with estimated contamination of 0.10 or less, active in at least 90% of minutes gave no clear winner. Our answer of Area 1 applies to the recorded field.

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
