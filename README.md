# Con2Phys 2026 · Mahn & de Vicente

Mathias Mahn and Andrés de Vicente · Final CON²PHYS submission

We asked what the field recordings and spikes tell us about three brain areas across 18 mice. Each question has one joint answer. Each notebook follows that answer from a recording through the calculation to the comparison across animals.

**[Open the joint questionnaire (PDF)](docs/questionnaire.pdf)** · [Read the answers](ANSWERS.md) · [Methods and reproduction](docs/methods.md)

![One recorded trial with field potential and simultaneous spikes](docs/figures/recorded-trial.png)

The vertical lines mark trial events. The colored traces show the local field in each area. Each tick below them is a spike from a simultaneously recorded unit. Open any notebook to inspect another mouse.

## Watch how we measured it

Start with Q12. On the left, three 200 ms windows move through one recorded trial. On the right, each curve gives decoding performance at that position across the same 9,840 trials. The whiskers mark pointwise 95% intervals across mice.

```mermaid
flowchart LR
    A["Same trials and cells"] --> B["Count spikes in 200 ms"]
    B --> C["Decode C on held-out trials"]
    C --> D["Plot recall at this position"]
    D --> E["Move the window"]
    E --> B
```

![Sliding 200 ms windows through one trial with cohort decoding curves](docs/movies/q12-segments.gif)

[Browse all seven animated walkthroughs](docs/walkthroughs.md) · [Download the Q12 video](docs/movies/q12-segments.mp4)

For pause and single-frame controls, open `docs/movies/player.html` from your local copy. The player also covers firing rates, broadband power, waveform width, dimensionality and voltage patterns.

## Browse by question

| Notebook | Joint choice | Confidence / 10 |
|---|---|---:|
| [Q1 · Whole-session firing rate](notebooks/q01.ipynb) | Area 2 | 8 |
| [Q2 · Broadband LFP power](notebooks/q02.ipynb) | Area 3 | 10 |
| [Q3 · Hippocampal-type ripples](notebooks/q03.ipynb) | Area 3 | 1 |
| [Q4 · Spike-count interactions at 100 ms](notebooks/q04.ipynb) | Not enough data / no differences | 6 |
| [Q5 · Undirected functional connectivity](notebooks/q05.ipynb) | Not enough data / no differences | 2 |
| [Q6 · Directed functional connectivity](notebooks/q06.ipynb) | Not enough data / no differences | 1 |
| [Q7 · Putative fast-spiking cells](notebooks/q07.ipynb) | Not enough data / no differences | 5 |
| [Q8 · Theta phase locking](notebooks/q08.ipynb) | Area 3 | 9 |
| [Q9 · Excitation relative to inhibition](notebooks/q09.ipynb) | Area 1 | 3 |
| [Q10 · Baseline neuronal timescale](notebooks/q10.ipynb) | Not enough data / no differences | 5 |
| [Q11 · Information about variable A](notebooks/q11.ipynb) | Not enough data / no differences | 4 |
| [Q12 · Where variable C is best decoded](notebooks/q12.ipynb) | Stimulus → outcome | 3 |
| [Q13 · Population dimensionality](notebooks/q13.ipynb) | Area 1 | 9 |
| [Q14 · Whole-recording modularity](notebooks/q14.ipynb) | Not enough data / no differences | 4 |
| [Q15 · Signal complexity during the task](notebooks/q15.ipynb) | Area 1 | 8 |

For Q5, we crossed two frequency ranges with two contact groupings on the same mice. [See the connectivity follow-up](docs/q05-followup.md)

## When in the trial can we read out C?

We slid a 200 ms window across outcome using the same 9,840 trials. Each point marks the center of a window. The leftmost window ends at outcome and the rightmost begins there. The windows between them contain spikes from both sides.

![Window crossing outcome in 25 ms steps](docs/movies/q12-outcome.gif)

[Static figure with uncertainty band](docs/figures/questions/q12_outcome_rolling.png)

## Repository guide

```text
authors/      Original implementations, environments and released analyses
data/         Recorded excerpts, estimates, contrasts and joint choices
analysis/     Plotting, notebook build, form generation and checks
notebooks/    Fifteen executed question walkthroughs
docs/         Official questionnaire, methods and figures
provenance/   Source fingerprints
```
