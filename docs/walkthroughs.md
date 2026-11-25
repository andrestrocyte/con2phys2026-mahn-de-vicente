# Watch the measurements

On GitHub the GIFs loop automatically. For play, pause, a timeline and single-frame stepping, open `docs/movies/player.html` in your browser from a local copy of the repo. The player reads the MP4s in the same folder and works offline.

```mermaid
flowchart LR
    S["Spike timestamps"] --> R["Count / observation time · Q1"]
    S --> W["Counts in moving windows · Q12"]
    S --> D["Count matrix across cells · Q13"]
    T["Unit-average waveforms"] --> C["Width cutoff · Q7"]
    V["Recorded field voltage"] --> P["Frequency spectrum · Q2"]
    V --> O["Five-sample orderings · Q15"]
```

## Q12 · Move the window through each segment

We start with the first 200 ms of each segment and end with the last 200 ms. The raster shows one trial. The curves keep the same 9,840 trials across all 18 mice. Each whisker is a pointwise 95% mouse interval.

![Q12 · Move the window through each segment](movies/q12-segments.gif)

[Video](movies/q12-segments.mp4) · [Question notebook](../notebooks/q12.ipynb)

## Q12 · Cross the outcome boundary

Watch the shaded window move 25 ms at a time. Its center is the time on the horizontal axis. Only the first and last windows lie entirely on one side of outcome.

![Q12 · Cross the outcome boundary](movies/q12-outcome.gif)

[Video](movies/q12-outcome.mp4) · [Question notebook](../notebooks/q12.ipynb)

## Q1 · Count spikes and divide by time

Each tick is a spike from one recorded unit. Watch the estimated rate fall during quiet intervals even though the running count cannot fall. Q1 uses this calculation over the whole session.

![Q1 · Count spikes and divide by time](movies/q01-rate.gif)

[Video](movies/q01-rate.mp4) · [Question notebook](../notebooks/q01.ipynb)

## Q2 · Sum the spectrum

The cursor advances from 1 to 100 Hz. The bars add the power in the included bins of the released-contact spectra for mouse 1. The clean-contact result and its exclusions are in the notebook.

![Q2 · Sum the spectrum](movies/q02-power.gif)

[Video](movies/q02-power.mp4) · [Question notebook](../notebooks/q02.ipynb)

## Q7 · Change the definition of narrow

Compare the cutoff with the positive peak after each waveform trough. The bars update for every classifiable unit in mouse 1 as the cutoff moves. The main fixed cutoff is 0.35 ms.

![Q7 · Change the definition of narrow](movies/q07-width.gif)

[Video](movies/q07-width.mp4) · [Question notebook](../notebooks/q07.ipynb)

## Q13 · Count population dimensions

The heatmap shows the first 70 eligible 100 ms bins for seven cells in Area 1. The curves use all eligible bins of the seven-cell example in each area. Step through the ranks to see how quickly variation accumulates.

![Q13 · Count population dimensions](movies/q13-dimensions.gif)

[Video](movies/q13-dimensions.mp4) · [Question notebook](../notebooks/q13.ipynb)

## Q15 · Rank five voltage samples

Follow five samples along a recorded Area 1 field trace. The right panel replaces each voltage with its rank in that window. Q15 counts these orderings across the stimulus-to-trial-end period.

![Q15 · Rank five voltage samples](movies/q15-patterns.gif)

[Video](movies/q15-patterns.mp4) · [Question notebook](../notebooks/q15.ipynb)
