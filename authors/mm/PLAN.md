# Step-by-step plan

Today: 15 Oct 2026 · Deadline: **30 Nov 2026** (~6.5 weeks) · Expected effort: 30–50 h.

Ground rules from the organizers that shape the plan:
- Answer with *our* pipeline and *our* choices. LLM help is allowed, but low-effort LLM answers
  can be rejected, so every analytical choice is ours and goes into `DECISIONS.md` with a reason.
- Only answer questions on concepts we have direct experience with. Skipping is allowed.
- Per question we need: the multiple-choice answer, a table (mean, 95% CI, units per area/pair/segment),
  2–5 sentences of method (with a code snippet if possible), and three 1–10 ratings
  (confidence, prior experience, expected consensus).
- Organizers may ask to inspect our code, so keep it clean and reproducible.

---

## Phase 0 — Setup (≈1 h)

| Tool | Why | Status on this PC |
|---|---|---|
| Git + GitHub CLI | version control, private repo | installed |
| Anaconda | Python + package manager | installed (`C:/anaconda3`, not on PATH) |
| conda env **`con2phys`** | dedicated env, Python 3.12 + core packages | **created** (`C:/Users/mahnmath/.conda/envs/con2phys`) |
| VS Code + Python & Jupyter extensions | editor, notebooks | VS Code installed; check extensions |

The env is described in two files:
- [environment.yml](environment.yml) — the packages we chose (edit this when adding packages)
- [environment.lock.yml](environment.lock.yml) — exact versions of everything, for reproducibility

Rebuild it on another machine:

```bash
C:/anaconda3/Scripts/conda.exe env create -f environment.yml
```

Run a script in it without activating:

```bash
C:/anaconda3/Scripts/conda.exe run -n con2phys --no-capture-output python <script.py>
```

In VS Code install the extensions **Python** and **Jupyter** (ms-python.python, ms-toolsai.jupyter),
open a notebook and pick the **con2phys** kernel (Select Kernel → Python Environments).

Question-specific packages are added later, only when needed (listed per question below):
add them to `environment.yml`, run `conda env update -n con2phys -f environment.yml`, then
re-export the lock file.

## Phase 1 — Get the data (≈1–3 h, mostly waiting)

1. Download the **.npy** version (v1.1, 15 July 2026) from the IBL quickshare link on the
   participate page; password is on that page behind "Reveal". ~29 GB, 18 files (one per mouse).
2. Put the archives in `data/raw/` and extract each mouse into `data/mouse_XX/`.
3. Download `code-snippets.zip` from the participate page into `data/snippets/` and run its
   check script to verify the download.
4. Make sure mouse 12 is the corrected v1.1 version.

## Phase 2 — Load & look (≈4 h)

Write `src/con2phys/io.py` with one function `load_mouse(i)` returning spikes, clusters,
cluster→area map, waveforms, `lfp1..3` (500 Hz), and the trials table. Then a QC notebook
`notebooks/q00_overview.ipynb` that shows, per mouse:

- recording length, units per area, LFP channels per area, number of trials
- trial segment durations (trial_start → stim_start → outcome → trial_end), Variable A/B/C counts
- an LFP power spectrum per area → **shows what the preprocessing filter did** (important for Q2, Q3)
- raster + LFP snippet to eyeball the data

## Phase 3 — Shared building blocks (≈3 h)

`src/con2phys/` gets:
- `binning.py` — spike counts in bins, per area, for whole recording or per trial segment
- `segments.py` — slice data into trial segments; define *baseline* = inter-trial interval (decide!)
- `stats.py` — **hierarchical stats**: units are nested in mice, so CIs come from a
  hierarchical bootstrap (resample mice, then units) or a mixed model (`statsmodels`).
  One helper returns `mean, ci_low, ci_high` per area → directly fills the questionnaire table.
- `subsample.py` — equalize number of units/channels across areas (needed for Q4, Q11–Q15,
  where measures depend on population size).

## Phase 4 — Answer the questions

Batched from easiest to hardest. Each question = one notebook + one `results/qXX.csv` + entry in `DECISIONS.md`.

### Batch A — basics (week 1–2)
| Q | Question | Suggested approach | Extra software |
|---|---|---|---|
| 1 | Lowest firing rate, whole recording | spike count / recording duration per unit; hierarchical bootstrap; units: Hz | — |
| 2 | Highest broadband LFP power 1–100 Hz | Welch PSD per channel (`scipy.signal.welch`), integrate 1–100 Hz, average channels per area; units µV²(check scaling) | — |
| 7 | Most fast-spiking interneurons | Gaussian-mixture clustering on waveform features (trough-to-peak, half-width); exclude inverted waveforms; firing rate as independent check; per-area histograms; report % of units per area | `scikit-learn` |

### Batch B — LFP & single-unit dynamics (week 2–3)
| Q | Question | Suggested approach | Extra software |
|---|---|---|---|
| 3 | Highest ripple density | superlet time-frequency detection of ~150–200 Hz bursts on the max-ripple-power channel; validate by spectral peak + sharp wave. **Catch:** LFP is 500 Hz → Nyquist 250 Hz; "Not enough data" if the spectrum shows power above ~150 Hz was removed. Units: events/min | superlets (`esi-syncopy` or own implementation) |
| 8 | Strongest spike–LFP phase locking 4–10 Hz | band-pass 4–10 Hz, Hilbert phase, **pairwise phase consistency (PPC)** per unit (unbiased by spike count), unit vs LFP channel of same area | — |
| 9 | Highest E/I ratio | fE/I (Bruining et al. 2020) on 4–10 Hz amplitude envelope, only where DFA > 0.6; check with 30–50 Hz aperiodic exponent (Gao et al. 2017) | own fE/I/DFA code, `specparam` |
| 10 | Shortest intrinsic timescale at baseline | abcTau (Zeraati et al. 2022) on spiking during inter-trial intervals; runtime to be checked, fallback per-unit ACG fit; units: ms | `abcTau` (from GitHub) |

### Batch C — interactions & connectivity (week 3–4)
| Q | Question | Suggested approach | Extra software |
|---|---|---|---|
| 4 | Strongest pairwise spike interactions @100 ms | Pearson spike-count correlation in 100 ms bins after removing slow drift, Fisher-z mean over pairs, whole recording; checks: rate-matched pairs, mean abs r | — |
| 5 | Strongest undirected FC between area pairs | debiased wPLI on LFP, all channel pairs, 1–100 Hz, whole recording in 2 s epochs; check with inter-area spike-count correlations | `mne-connectivity` |
| 6 | Strongest directed FC (1→2, 3→2, 3→1) | time-reversed multivariate spectral Granger (`gc_tr`), 1–100 Hz; answer by A→B strength, report net A→B − B→A | `mne-connectivity` |

### Batch D — task coding & population (week 4–5)
| Q | Question | Suggested approach | Extra software |
|---|---|---|---|
| 11 | Most info about Variable A (no ITIs) | pseudo-populations (same N per area), time-resolved L2 logistic regression, balanced accuracy, best window chosen in nested CV | `scikit-learn` |
| 12 | Segment where Variable C (0 vs 2) is best decoded | same decoder, equal-length window per segment, all areas pooled; chance = 50% | `scikit-learn` |
| 13 | Highest dimensionality, stim → outcome | within mouse, trials × units counts, participation ratio, N = 10 units per area (repeated draws) | `scikit-learn` |

### Batch E — network & complexity (week 5)
| Q | Question | Suggested approach | Extra software |
|---|---|---|---|
| 14 | Lowest modularity, whole recording | unit correlation network (as Q4), signed Louvain modularity minus shuffled null, N = 10 units per area | `bctpy` or own code |
| 15 | Most complex signal, stim → trial end | LFP Lempel-Ziv complexity per trial / shuffle, 10 channels per area; spike LZc as check | own LZc (or `antropy`) |

## Phase 5 — Fill in & check (week 6, ≈4 h)

1. Collect all `results/qXX.csv` into one summary.
2. Fill the PDF form fields (the blue boxes are fillable) — by hand in Acrobat/Edge, or scripted
   with `pypdf`. Method box: 2–5 sentences + short code snippet.
3. Fill Section 2 honestly (confidence, prior experience, expected consensus).
4. Re-read for consistency of units and CI definitions.

## Phase 6 — Submit (before 30 Nov 2026)

Upload the single PDF via the [form](https://forms.gle/kJb3FRELiZ5mYXRt9). Tag the repo
(`git tag submitted-v1`) so the exact code behind the answers is preserved for inspection.

---

## Suggested calendar

Revised 9 Nov 2026: only setup is done, so the remaining work is compressed into 3 weeks.
If time runs short, skip questions outside our experience (allowed) rather than rushing them.

| Week | Dates | Goal |
|---|---|---|
| 1 | 9–15 Nov | Phase 1–3: download, QC notebook, building blocks; Batch A (Q1, Q2, Q7) |
| 2 | 16–22 Nov | Batch B (Q3, Q8, Q9, Q10) + Batch C (Q4, Q5, Q6) |
| 3 | 23–28 Nov | Batch D + E (Q11–Q15), Phase 5 fill-in |
| — | 29–30 Nov | Final check and submit |
