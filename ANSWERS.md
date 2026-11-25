# Con2Phys 2026 · Joint answers

Mathias Mahn and Andrés de Vicente · Working draft for joint review

[Completed questionnaire](docs/questionnaire.pdf) · [How we ran the analyses](docs/methods.md)

## Q1 · Whole-session firing rate

Which brain area has the lowest firing rate over the entire recording?

**Area 2 · confidence 8/10**

We counted spikes over the entire recording, including quiet minutes. After removing duplicates and poorly isolated units, mean rates were 8.22, 5.48 and 7.35 Hz in Areas 1, 2 and 3. We chose this screen because counting one cell twice would give it extra weight.

Area 2 also had the lowest mean across all released units. Requiring a unit to fire in at least 90% of minutes raised its Area 2 mean to 6.32 Hz and made the separation uncertain. That rule favors cells that fire more consistently.

[Recording, equations and estimates](notebooks/q01.ipynb)

## Q2 · Broadband LFP power

Which brain area has the highest broadband LFP power (1–100 Hz) over the entire recording?

**Area 3 · confidence 10/10**

We integrated each usable contact’s spectrum from 1 to 100 Hz, then compared areas across mice. Area 3 had about 52,792 µV², versus 8,632 in Area 2 and 1,156 in Area 1. Screening contacts matters because one noisy electrode can contribute a great deal of power.

Area 3 stayed highest when we subtracted neighboring contacts, used the middle contact alone or excluded frequencies near the mains supply. Absolute power depends on the reference.

[Recording, equations and estimates](notebooks/q02.ipynb)

## Q3 · Hippocampal-type ripples

Which brain area (if any) has the highest density of ripples (i.e. ”hippocampal” ripples traditionally occurring during sharp wave-ripples)?

**Area 3 · confidence 1/10**

We counted a burst only when a narrow 110–140 Hz oscillation coincided with a sharp deflection on another contact 100–200 µm away. We chose this detector because the question specifically asks about ripples associated with sharp waves. It gave 1.84 events/min in Area 3, 1.10 in Area 1 and 0.48 in Area 2.

On the 16 mice shared by Areas 3 and 1, the excess was 0.75 events/min (paired 95% interval 0.24 to 1.24). We have very low confidence in identifying hippocampal ripples here. Much of the usual rodent ripple band (roughly 150–250 Hz) was filtered out before release. The slower events we could measure co-occurred with sharp waves, but their frequency and anatomical origin leave their identity uncertain.

[Recording, equations and estimates](notebooks/q03.ipynb)

## Q4 · Spike-count interactions at 100 ms

In which brain area are pairwise spike train interactions strongest at the 100 ms timescale?

**Not enough data / no differences · confidence 6/10**

We counted spikes in 100 ms bins. After removing slow rate changes, the mean signed correlation was 0.026 in Area 1, 0.078 in Area 2 and 0.082 in Area 3. Oppositely signed pairs can cancel in this average.

We also counted increases and decreases as equally strong relationships and subtracted the value obtained by shifting spike counts within short blocks. Areas 2 and 3 both showed stronger coupling than Area 1 descriptively. We could not separate the two leaders.

[Recording, equations and estimates](notebooks/q04.ipynb)

## Q5 · Undirected functional connectivity

Which brain area pair has the strongest undirected functional connectivity?

**Not enough data / no differences · confidence 2/10**

We measured whether one area’s field consistently led or lagged another. The 1–100 Hz contact-pair analysis gave very similar scores for 1–2 and 1–3 (0.146 and 0.145). A consistent lag counts in either direction, so this measure compares pairs.

When we averaged contacts by depth and focused on 4–30 Hz, 1–3 and 2–3 were almost tied (0.1605 and 0.1607). Band and contact grouping changed together. We could not identify a strongest pair across these choices.

[Recording, equations and estimates](notebooks/q05.ipynb)

## Q6 · Directed functional connectivity

Which brain area pair has the strongest directed functional connectivity?

**Not enough data / no differences · confidence 1/10**

We used the past field in one area to predict another and compared the two directions in forward and reversed time. The largest mean net score was for 1 → 2, but its contrast with the runner-up included zero.

We separately predicted spike counts from past activity and task events. We removed source-area history and measured the loss on held-out data. Matching cell counts changed the leading direction. The field and spike analyses do not establish a unique strongest connection.

[Recording, equations and estimates](notebooks/q06.ipynb)

## Q7 · Putative fast-spiking cells

Which brain area has the highest density of putative fast-spiking interneurons based on spike waveform and/or spike train features?

**Not enough data / no differences · confidence 5/10**

We measured the time from trough to peak and the width of the trough. The shortest-waveform mixture accounted for about 8%, 18% and 24% of sampled units in Areas 1, 2 and 3. Area 3 led on average, but its difference from Area 2 included zero.

On 1,132 shared units, the mixture and the fixed-width rule agreed on 1,123 classifications. Adding a minimum firing rate strengthened the Area 3 lead for that narrower cell definition. Our denominator counts sampled units. Converting it to cells per tissue volume would require a measure of sampling yield.

[Recording, equations and estimates](notebooks/q07.ipynb)

## Q8 · Theta phase locking

In which brain area are spikes most strongly phase-locked to its own LFP in the 4–10 Hz range?

**Area 3 · confidence 9/10**

We assigned each spike a position in the local 4–10 Hz cycle. If spikes repeatedly arrived at similar positions, their pairwise phase consistency was high. Using the clean contact with the strongest theta rhythm, Area 3 scored 0.0576 compared with 0.0005 in Area 2.

Area 3 also led when we averaged over contacts and required the two spikes in each pair to come from different two-second blocks. This checks whether one brief burst drives the apparent locking.

[Recording, equations and estimates](notebooks/q08.ipynb)

## Q9 · Excitation relative to inhibition

Which brain area has the highest excitation-inhibition ratio (i.e., the strongest relative excitation)?

**Area 1 · confidence 3/10**

We selected Area 1 using the spectral proxy for relative excitation. Its 30–50 Hz slope was the flattest (−0.92 versus −1.60 and −1.39), and the ordering held over 30–70 Hz on the same mice. This answer depends on the link between a flatter spectrum and greater relative excitation.

The broad-to-narrow spike-output ratio also ranked Area 1 first, but 11 of 18 mice yielded no narrow unit there. A small denominator can inflate the ratio. A theta-envelope estimate was inconclusive. Neither field nor spike recordings give us excitatory and inhibitory synaptic currents directly.

[Recording, equations and estimates](notebooks/q09.ipynb)

## Q10 · Baseline neuronal timescale

Which brain area has the shortest intrinsic neuronal timescale during baseline activity?

**Not enough data / no differences · confidence 5/10**

We estimated how long a cell’s firing fluctuations persisted during baseline. Among cells with measurable positive autocorrelation, the estimated decay times were about 150 ms in Area 3 and 155 ms in Area 1. About 62% of tested Area 2 cells failed the fitting criterion, versus 7% in Area 1.

We also averaged correlations within each mouse and area before fitting a decay. Allowing an offset put Area 3 first, while fixing the offset at zero put Area 1 first. We could not identify a shortest area robustly.

[Recording, equations and estimates](notebooks/q10.ipynb)

## Q11 · Information about variable A

Which brain area contains most information about variable A? Exclude inter-trial intervals. The specific trial segment on which to base the analysis is not given because it cannot be determined a priori for variable A.

**Not enough data / no differences · confidence 4/10**

We asked how well spikes predicted A on held-out trials. A decoder pooling units across mice and selecting the time window on training trials reached its highest mean accuracy in Area 2. Uncertainty across resamples left the lead unresolved.

When we kept simultaneously recorded units together and matched their numbers, Area 3 gave the largest gain over the training-set prior. Its advantage over Area 2 was 0.052 bits/trial (paired 98.33% interval −0.016 to +0.123). Both approaches leave the winning area uncertain.

[Recording, equations and estimates](notebooks/q11.ipynb)

## Q12 · Where variable C is best decoded

During which trial segment is variable C best decoded?

**Stimulus → outcome · confidence 3/10**

We selected stimulus to outcome because the question asks about whole trial segments. On 9,840 trials from 18 mice that could support either comparison, full-segment recall favored stimulus to outcome by 6.32 percentage points. Using only the first 200 ms of each segment reversed the order and favored outcome to trial end by 11.67 points. The pooled decoder also favored post-outcome activity at segment onset.

Sliding the window on those same trials showed recall rising from 55.2% to 69.2% through stimulus to outcome and falling from 66.8% to 49.2% after outcome. The adjacent pre- and post-outcome windows differed by 2.3 points (paired 95% interval −0.4 to +4.9). Timing within each segment accounts for much of the apparent disagreement.

[Recording, equations and estimates](notebooks/q12.ipynb)

## Q13 · Population dimensionality

In which brain area is the dimensionality of neural activity highest? Use the segments from stimulus presentation to outcome to answer this question.

**Area 1 · confidence 9/10**

We asked how many independent patterns were needed to describe activity between stimulus and outcome. With ten cells per area and one firing rate per trial, Area 1 used 8.68 effective dimensions, compared with 7.78 and 7.74 in Areas 2 and 3.

Area 1 also led when we used 100 ms bins, matched cell counts and removed the average stimulus response. Standardizing each unit matters. A raw covariance analysis gives large-variance cells extra weight and lost the clear separation.

[Recording, equations and estimates](notebooks/q13.ipynb)

## Q14 · Whole-recording modularity

In which brain area is modularity the lowest? Use the entirety of the recording to answer this question.

**Not enough data / no differences · confidence 4/10**

We grouped units whose spike counts varied together. After accounting for the grouping expected in simulated correlation graphs, Area 2 had the lowest mean excess modularity, close to Area 3. Their difference was uncertain.

Using only positive connections gave the lowest mean in Area 1. Removing slow rate fluctuations moved the lowest mean to Area 2. The graph definition affects the ordering, and neither analysis separated a lowest area.

[Recording, equations and estimates](notebooks/q14.ipynb)

## Q15 · Signal complexity during the task

In which brain area is the neural signal most complex? Use the segments from stimulus presentation to trial end to answer this question.

**Area 1 · confidence 8/10**

We counted the variety of patterns in the local field between stimulus and trial end. Area 1 had the highest normalized Lempel–Ziv complexity of the amplitude envelope (0.56 versus 0.30 and 0.43). It also had the greatest diversity of short voltage orderings.

Scrambling phase while preserving the middle contact’s spectrum reproduced much of the ordinal result. The spectrum therefore accounts for much of what this measure detects. The spike-based control was inconclusive. We select Area 1 for the recorded field.

[Recording, equations and estimates](notebooks/q15.ipynb)
