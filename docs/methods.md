# From a recording to an answer

We used extracellular field recordings, spike timestamps, unit-average waveforms and trial events from 18 mice. Area numbers and task variables follow the release. A mouse may contribute to some comparisons and fail the quality or trial requirements for others. The notebook for each question identifies the signal, the calculation, the comparison and its main limitation.

## Which recordings entered each measurement?

The filters below belong to the original screened-unit and clean-field analyses. Where an answer also gives a value for all released units, grouped contacts or a within-mouse decoder, we kept the sampling rule used for that value. Only comparisons explicitly described as matched use the same observations throughout.

**Spikes.** We used intervals shorter than 1.5 ms to estimate contamination and kept units with a Hill estimate of 0.10 or less. Presence is the fraction of one-minute bins containing at least one spike. The usual minimum was 90%. We removed likely duplicates using near-coincident spikes in the cross-correlogram and retained the larger unit of a duplicate group. The saved quality table identifies each unit. [Unit screen](../authors/mm/notebooks/q00_unit_quality.py) · [Selection function](../authors/mm/src/con2phys/quality.py) · [Unit decisions](../authors/mm/results/unit_quality.csv)

**Local field.** We compared each contact’s spectrum with its neighbors and measured how well their voltages correlated. A robust z-score above 5 for spectral deviation or below −5 for neighbor correlation flagged a contact. Pervasive poor agreement excluded all of mouse 2 and Area 1 of mouse 13. We applied a zero-phase notch (Q = 30) at the peaks detected for that mouse, typically 50/100 or 60/120 Hz. The screen also inspected high-amplitude epochs. The shared cleaning function selects channels and applies notches. [Contact screen](../authors/mm/notebooks/q00_lfp_quality.py) · [Cleaning function](../authors/mm/src/con2phys/lfp_clean.py) · [Contact decisions](../authors/mm/results/lfp_channel_qc.csv) · [Detected mains peaks](../authors/mm/results/lfp_line_noise.csv)

| Question | Where we used those filters |
|---|---|
| Q1 | Full-session rate uses the contamination and duplicate screens. We deliberately kept intermittent units. The 90% presence rule is a sensitivity check. |
| Q2, Q3 | Broadband power and the sharp-wave detector use the clean field. For Q3, the second contact and narrowband threshold determine which bursts count. |
| Q4, Q5 | Signed spike correlations use screened units. The same pair calculations feed the inter-area spike check in Q5. Q5’s broadband lag index uses the clean field. The [follow-up](q05-followup.md) holds the contact screen and mice fixed while crossing frequency range and contact grouping. |
| Q6 | Field prediction uses the clean field. The paired spike model has its own cell-count matching and held-out time blocks. |
| Q7 | The waveform mixture uses screened units with classifiable, non-inverted waveforms. The direct comparison of classifiers further restricts both to shared units. |
| Q8 | The strongest-theta measurement uses both screens and requires at least 50 spikes in a unit. |
| Q9 | The 30–50 Hz spectral fit uses clean contacts and excludes frequency bins within 2 Hz of a notch. The theta-envelope check also requires a DFA exponent above 0.6. |
| Q10 | The cell-level fit further requires at least 1 Hz and a positive first-lag correlation exceeding the shuffle threshold (z > 1.96). |
| Q11, Q12 | The pooled decoders draw screened units. Trial windows must fit inside the trial (Q11) or the corresponding segment (Q12). The within-mouse decoders have their own trial and population selection. |
| Q13, Q14 | The ten-cell trial-rate analysis and signed modularity analysis require at least ten eligible units per mouse and area. The implementations draw from the shared unit-quality list. |
| Q15 | Envelope complexity uses clean contacts and segments up to 3 s long, taking all available contacts when fewer than ten remain. The separate spike check requires ten screened units and draws from the spike recordings. |

## What the answer means

We chose the measurement that most directly addresses the question. When two measurements ask about different signals, we report both on their own scales. A field-based result can support a choice even when the spike check is inconclusive. Measures that encode different questions can also give opposite rankings. In Q12 the form asks about trial segments, so the table reports full segments and the text gives the fixed-duration result. In Q3 we chose the detector that requires the sharp wave specified in the question. In Q9 the choice explicitly depends on a spectral proxy for relative excitation.

We give one confidence rating per answer on the form’s 1–10 scale. These are proposed team judgments for review. They reflect agreement across measurements, uncertainty in the comparison and our familiarity with the method. They are distinct from the statistical intervals. Page 17 records our proposed prior experience with the particular analysis. We used 10 for firing rate, 7 for fast-spiking classification, 9 for dimensionality and 4 for directionality. Most field measures are around 5. Spike sorting, unit quality checks and population analyses are familiar from our other projects. The population-analysis tools include dimensionality and pairwise correlation as well as functional networks. [Open-CaBCI tools](https://github.com/andrestrocyte/Open-CaBCI_tools)

For the inferred experience ratings we also considered electrophysiological work on presynaptic inhibition and in vivo silencing. These papers document experience measuring neural activity and synaptic transmission. The numerical ratings are proposed team judgments and still need both participants’ review. [Mahn et al., 2016](https://www.nature.com/articles/nn.4266) · [Mahn et al., 2021](https://pubmed.ncbi.nlm.nih.gov/33979634/)

Page 18 asks how much agreement we expect among participants. When two familiar measurements agree, we tend to expect high consensus. When reasonable choices within a familiar method reverse the result, as in Q12, we expect lower consensus. When our uncertainty is partly due to limited experience, as in Q5 and Q6, we give a neutral rating. Q3 is slightly below neutral because the available bandwidth also constrains what any team could detect.

## Reading the intervals

We kept the sampling unit used in each analysis. Regional interval bars describe individual estimates. To choose a leader, we read the interval for its difference from another area or segment. A difference can be well resolved even when the two marginal intervals overlap.

- The cleaned-contact and isolated-unit analyses generally use mouse resampling and a 95% interval for the leading mean against the runner-up. The signed correlation comparison uses Fisher z. The single-cell timescale comparison uses log timescales.
- The matched within-mouse analyses compare the leading group against both alternatives, with 98.33% intervals for the three possible pairwise comparisons and at least nine paired mice per comparison.
- The pooled Q11 and Q12 decoders sample cells and held-out pseudo-trials, with 20 repetitions. Their intervals describe that resampling scheme. Within-mouse decoders keep simultaneously recorded cells together and summarize across mice.
- The extra Q12 rolling comparisons use pointwise 95% mouse bootstrap intervals. Adjacent windows overlap. A peak in a window spanning outcome cannot establish which side first carried the information.

## Read or rerun

Open the repository folder in VS Code with its Python and Jupyter extensions, then open a notebook. Saved outputs render immediately. To change the example, choose a mouse from 1–18 and one of the three stored excerpts (0–2). The excerpt shows timing and signal scale. The cohort plots use the full analyses.

Use Python 3.11 and a locally installed Helvetica font for a full figure rebuild.

```sh
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m ipykernel install --sys-prefix --name python3
python analysis/build.py
python analysis/questionnaire.py
python analysis/verify.py
```

Use `python analysis/build.py --question 12` to execute only Q12. The build reads the saved measurements. To refit Q12 from spikes, supply the 18 full-session caches and then rebuild the notebook.

```sh
OPENBLAS_NUM_THREADS=1 python analysis/q12_rolling.py --inputs /path/to/derived_inputs
python analysis/build.py --question 12
```

## Data and source

The 54 excerpts contain six seconds of nine LFP contacts at 500 Hz, simultaneous spike timestamps and trial events. The files also contain all 1,449 released unit-average waveforms at 30 kHz. Voltages are in volts and timestamps are in seconds. Each excerpt comes from an early, middle or late eligible trial. The short examples preserve the recorded samples. Full-session inputs can be restored using the authorized release following the original pipeline instructions.

- [Source data for cohort plots](../data/cohort.csv) and [form estimates](../data/estimates.csv) include source identifiers to trace the numbers. They identify implementations. The plots label each measurement by what it does.
- [Question definitions](../data/questions.json) connect the joint answer, confidence, formula and analysis scripts. The official form has space for one estimate per row. It uses within-mouse decoding for Q11 and Q12 and the first named measurement for the other questions.
- [Local and SLURM analyses](../authors/adv/README.md) and [QC and question scripts](../authors/mm/README.md) contain the original implementations, environments and results. Original response documents in those folders are historical records. The [joint form](questionnaire.pdf) is the working questionnaire.
- [Input fingerprints and settings](../data/q12_rolling_provenance.json) document the rolling analysis. [Source fingerprints](../provenance) identify the original pipelines.

## Rebuild the data walkthroughs

Run `python analysis/movies.py` with FFmpeg (including the libx264 encoder) on the path. To render just the outcome-aligned example, run `python analysis/movies.py q12-outcome`. The script produces GIFs and MP4s at two measurement positions per second. Playback speed is for reading the panels. Each axis gives the actual time, frequency or cutoff.

Q1, Q12 and Q15 read the recorded mouse 1 excerpts. Q2, Q7 and Q13 use the saved mouse 1 intermediate plot arrays under `authors/adv/output/jupyter-notebook/rigorous/figures`. The Q12 cohort curves read the saved rolling-decoder summary. The excerpt animations illustrate individual calculation steps. For example, the Q2 bars integrate the saved released-contact spectrum of one mouse. The questionnaire table summarizes the separately quality-screened contacts across mice. [Walkthroughs](walkthroughs.md) · [Rendering code](../analysis/movies.py)
