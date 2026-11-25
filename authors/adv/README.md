# CON²PHYS · private analysis copy

## Literature-guided follow-up

Three private, executed notebooks compare the old and revised Q9/Q11 results and challenge all nine fourth-option answers with additional measurements on the original 18 mice.

- [Why Q9 and Q11 changed](output/jupyter-notebook/evidence-review/01_why_q09_and_q11_changed.ipynb)
- [Ripple identity and field connectivity](output/jupyter-notebook/evidence-review/02_ripples_and_field_connectivity.ipynb)
- [Spike interactions, cell classes, timescale and modularity](output/jupyter-notebook/evidence-review/03_spikes_timescales_and_modularity.ipynb)

Run `analysis/evidence_review/measure.py --workers 4`, `aggregate.py`, then `build.py` in the local `lfp` environment. Mouse-level exploratory outputs, estimates and paired contrasts are in `results/evidence_review/`. Follow-up figure sets include PDF, SVG, PNG, exact plot-data CSVs and SHA-256 manifests. Visual checks covered scale and interval labels in the old/new comparisons, paired connectors, and lag-sign orientation. These notebooks record a qualified Area 3 result for Q7 under the narrow-waveform and high-firing recorded-unit definition.

## Revised 15-question answer book

Start with [00 · Revised answer book](output/jupyter-notebook/rigorous/00_start_here.ipynb), or double-click `open-notebooks.command` to view it in local JupyterLab. The four linked, executed notebooks give the exact question, one workflow diagram per question, recording examples, per-mouse paired evidence, model controls and a quantitative answer. The setup cell lets you change the example mouse. The source is in `analysis/rigorous/`.

The revised pipeline uses all released units and all available LFP columns for power, field connectivity, theta phase locking and field entropy. The LFP calculations ran on FMI SLURM from the pinned NWB recordings. Spike, waveform, population and trial decoding analyses ran from retained arrays on the Mac. The earlier ripple detector, matched-spike analyses and injection controls are included, with the primary screen repeated on all three retained ranks and at seven fixed depths on the full recordings. The spatial check groups coincident candidates and shows their raw voltage footprint at all channels. Dataset anonymity limits identification of physiological hippocampal-type ripples and synaptic E/I. The new Q9 conclusion reports the highest extracellular proxy separately from the synaptic question. Previous answers are shown in the notebook index, including the earlier choice of Area 1 for the output proxy.

### Rebuild the revised answer book

Run the following from the project root with the existing local `lfp` environment. The final three commands also work offline with the saved output of the cohort stages.

```sh
conda activate lfp
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python analysis/rigorous/run_local.py spike_metrics --workers 4
python analysis/rigorous/run_local.py decode --workers 4
python analysis/rigorous/run_local.py directed --workers 4
python analysis/rigorous/run_local.py ripple_depth --workers 4
python analysis/rigorous/cohort.py
python analysis/rigorous/verify.py
python analysis/rigorous/build_notebooks.py
```

The local stages write one atomically renamed JSON per mouse. Use a fresh output directory for changes to an estimator, or move its previous stage folder aside before rebuilding. The pinned remote NWBs and outputs are under `/tachyon/scratch/gluthi/deviandr/con2phys-20261124`, within an owner-access directory. `fetch.slurm` takes that path as its argument and reads the pinned `source/assets.json` copied to its root. Stage `analysis/fields.py` at `code/fields.py` and `analysis/rigorous/lfp.py` at `code/rigorous/lfp.py`. `lfp.slurm` takes the work directory and an optional results subdirectory. It uses the existing FMI container and writes one output and SHA-256 file per mouse. Copy the 18 JSON and 18 SHA-256 files into `results/rigorous/lfp_full/`. The same directory also contains the `ripple_spatial.slurm` results. Stage `analysis/q3_reanalysis.py` at `code/q3_reanalysis.py` and `analysis/rigorous/ripple_spatial.py` at `code/rigorous/ripple_spatial.py`. Copy the 18 ripple JSON and checksum files to `results/rigorous/ripple_spatial/`. The final field, ripple and input arrays are recorded in `results/rigorous/fmi_accounting.csv`.

`results/rigorous/summary.json` holds all 15 choices and every sensitivity result. `per_mouse.csv`, `paired_contrasts.csv` and `recording_audit.csv` retain the underlying values and denominators. `provenance.json` records hashes, library versions, acquisition and analysis jobs, and synthetic checks. Each new scientific figure is exported in PDF, SVG and PNG with extracted plot arrays and a manifest. Visual review checked the time labels and voltage scales in the raw traces, the ripple heatmap and color scale, the cohort interval panels, and the decoder axes and confusion counts. All 31 export sets and the saved notebook executions passed file and checksum checks. Network access is used only when acquiring the original inputs and accessing the private FMI work directory. The revised artifacts are local.

### Earlier project work

The four earlier analysis chats covered the original micropaper and the explanations for Q1–3, Q4–5, Q7–10, Q12–13 and Q15. The analysis registry below points to the original questionnaire, notebooks and results. Supplementary local evidence is under `output/q04-correlations`, `output/q05-connectivity`, `output/q06-directed-connectivity`, `output/q07-waveforms`, `output/q08-phase-locking`, `output/q09-ei-proxies`, `output/q10-timescales`, `output/q12-decoding`, `output/q13-dimensionality`, `output/q15-complexity`, `output/q3-reanalysis`, and `output/unit-distributions`.

Open **output/con2phys-micropaper.html** for the offline article. The print edition and editable questionnaire are in **output/pdf/**. The article and print edition are generated from a single source. Pages 1–15 of the official form hold the scientific answers. Pages 16–18 are left for the participant.

## Inspect a result

- `results/summary.json` contains every choice, mean, interval and leading paired comparison.
- `results/per_mouse.csv` has one row per mouse, question and condition. Display units match the article. A missing timescale denotes a rejected fit.
- `results/paired_contrasts.csv` gives all 45 first-minus-second comparisons and 98.33% within-question intervals. For Q1, Q10 and Q14 a lower value is preferable. The paper reverses signs where needed so the reported closest margin always favors the nominal leader when positive.
- `results/m01.json` through `m18.json` retain trial counts, spike coverage, channel ranks, per-area metrics, decoder controls, ripple examples, spectra, model fits and alternative analyses. Q2, Q6 and Q8 here use V², unscaled natural-log error ratios and unscaled PPC, respectively.
- `results/verification.json` records independent, full-session middle-channel power checks. `results/sha256.txt` fingerprints source files, retained input arrays, per-mouse outputs and final artifacts.

## Reproduce locally

Use the workspace as the working directory. The retained arrays are sufficient for a fully offline analysis. The reference run used the local Miniforge Python 3.10 environment with NumPy 2.2.6, SciPy 1.15.3, NetworkX 3.3, h5py 3.11.0, requests and pypdf 6.6.0. Rendering used the bundled Node/Playwright runtime and local Chrome.

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python3 analysis/run.py              # all mice; pass mouse IDs for a subset
python3 analysis/summarize.py
python3 analysis/paper.py             # editable questionnaire and self-contained HTML
NODE_PATH="$HOME/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules" \
  "$HOME/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/bin/node" analysis/render.cjs
python3 analysis/verify.py
shasum -a 256 -c results/sha256.txt
```

To restore missing inputs, run `python3 analysis/native_trials.py` and `python3 analysis/acquire.py`. Both fetch source data. `source/assets.json` pins the 18 NWB asset IDs, sizes and upload dates. Mouse 12 uses the 15 July 2026 revision. The reader validates HTTP byte ranges and compares decoded samples against h5py. It retains spike times, units, waveforms, trial events and the full temporal extent of three channel ranks per area, stored as float32. Original NWB LFP is in volts at 500 Hz. All original trial CSVs were separately retrieved from IBL and compared with the NWB labels and clocks.

## Why these methods

- The local evil_ephys checkout at commit `ca28c0ad9869c5cee28e5bd11a8e2516501ea067` distinguishes provided clusters, automated classification, manual Phy review and histological alignment. CON²PHYS starts downstream of sorting. The analysis keeps the provided identities and anonymous regions.
- The FMI [session-wise decoder and PCA code](https://github.com/fmi-basel/gluthi-Analysis/blob/7db26d80ac7b88bf1960e98e688d66f13512e614/2Photon_LongDataset/BLA_CeA%20comparison/bc_decoder_pca_analysis.m) motivated separate train/test evaluation per mouse. Here the folds are contiguous to expose drift. The [block-only salience decoder](https://github.com/fmi-basel/gluthi-Analysis/blob/7db26d80ac7b88bf1960e98e688d66f13512e614/2Photon_LongDataset/Analysis_Valence/DecodeBehavioralSalience_BlockOnly.m) provided a precedent for defining a readout against a specific behavioral contrast.
- The older local TENSS `latenightephys/Untitled.ipynb` uses Open Ephys, sorted unit IDs and explicit recording clocks. The local `/Users/deviandr/Downloads/eigenDecay.ipynb` implements the eigenvalue participation ratio. The notebook sources were read as text.
- Analysis-specific choices include three representative depths, a Q3 spike-burst sensitivity check, an extracellular output proxy for Q9, baseline fit criteria, sensor-level entropy and a conservative rule for selecting winners. These are working interpretations for the participant to review.

## Privacy and input handling

The workspace has owner-only directory access and is ignored by the enclosing Git working tree. Scientific computation and report rendering ran on this Mac. The analysis made no submission, push, publication or cluster job. The HTML includes its scripts, plots and styles and can be opened from disk.

The public instructions, questionnaire text, organizer examples and relevant repository excerpts were inspected as source material. A targeted scan for instruction-override and credential-disclosure language found no matches in the inspected material. The source PDF had no JavaScript, launch or submission action; its opening action selects the first page. External code and notebook cells were read without executing them. This is a scoped inspection of the sources used.

The [organizers’ authorship policy](https://mchini.github.io/con2phys/contribution_and_manuscript.html) describes an opportunity for substantive contributions after submission and review. This private draft records analysis choices for the participant's scientific review.

## Earlier interactive notebooks

The previous notebook series is at `output/jupyter-notebook/`. Open its files from the JupyterLab sidebar. Use **Run All Cells** to activate Python callbacks. The executed notebooks retain static plots and tables for notebook viewers. Earlier notebook 01 shows the source-file map, spike and field clocks, independent CSV checks, trial exclusions and a spike raster. In notebooks 02 and 03, the held-out errors and confusion matrix expose how model scores are calculated. Notebook 04 recomputes all 18 mice in memory from the retained arrays using the reference interpreter, rebuilds all 45 contrasts and checks the 15 marked PDF choices. A full run of its cohort cell took about three minutes on this Mac.

| Notebook | Questions | What you can change |
| --- | --- | --- |
| 01 · Recordings and events | Q1–3, Q7 | Recording, waveform cutoff and ripple definition |
| 02 · Coupling and timescales | Q4–6, Q8–10 | Recording, unit-yield matching and time reversal |
| 03 · Decoding and population structure | Q11–15 | Recording, decoder exposure, class support and control features |
| 04 · Weigh the evidence | All 15 | Question, confidence level and leave-one-mouse-out comparison |

The notebooks are in `output/jupyter-notebook/`. The local notebook kernel uses Python 3.11, NumPy 1.26.4, SciPy 1.15.2, NetworkX 3.5 and ipywidgets 8.1.7. The executable report pipeline uses the versions listed above. The modularity tutorial prints both its local-kernel value and the retained cohort-run value so changes in the Louvain implementation remain visible.

## Unit distributions and waveform inspection

The fifth executed notebook, `05_unit_waveforms_and_firing_rates.ipynb`, shows the firing-rate distributions for all 18 mice and an interactive mouse/area/unit inspector. It displays the supplied unit-average waveform and a 60 s rate trace for the selected unit. All 1,449 released units enter these distribution plots, using the same recording clock as Q1. Unit-quality labels and the physical best-channel identities are unspecified in the supplied metadata.

`output/unit-distributions/` contains four figure sets in PNG/PDF/SVG, unit-level rates, summaries, the waveform plotting data, captions and figure manifests. The overview distinguishes pooled unit distributions from the equal-mouse means in Q1. Reproduce the figures with the local `lfp` interpreter and `analysis/unit_distributions.py`.
