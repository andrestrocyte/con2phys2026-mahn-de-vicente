# From a recording to an answer

We used extracellular field recordings, spike timestamps, unit-average waveforms and trial events from 18 mice. Area numbers and task variables follow the release. A mouse may contribute to some comparisons and fail the quality or trial requirements for others. The notebook for each question identifies the signal, the calculation, the comparison and its main limitation.

## What the answer means

We chose the measurement that most directly addresses the question. When two measurements ask about different signals, we report both on their own scales. A field-based result can support a choice even when the spike check is inconclusive. Measures that encode different questions can also give opposite rankings. In Q12 the form asks about trial segments, so the table reports full segments and the text gives the fixed-duration result. In Q3 we chose the detector that requires the sharp wave specified in the question. In Q9 the choice explicitly depends on a spectral proxy for relative excitation.

We give one confidence rating per answer on the form’s 1–10 scale. These are proposed team judgments for review. They reflect agreement across measurements, uncertainty in the comparison and our familiarity with the method. They are distinct from the statistical intervals. The experience and expected-consensus pages are available for the participants to complete.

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
