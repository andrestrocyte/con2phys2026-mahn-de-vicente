# CON²PHYS 2026 — our analysis

Private working repo for our participation in
[CON²PHYS](https://mchini.github.io/con2phys/how_to_participate.html): one shared Neuropixels
dataset (18 mice, 3 anonymized brain areas, SUA + LFP), 15 multiple-choice questions, answered
with our own pipeline.

- **Deadline:** 30 November 2026
- **Deliverable:** filled [questionnaire.pdf](docs/questionnaire.pdf) (one PDF) + the
  [submission form](https://forms.gle/kJb3FRELiZ5mYXRt9)
- **Plan:** see [PLAN.md](PLAN.md)

## Environment

conda env `con2phys` (Python 3.12), defined in [environment.yml](environment.yml);
exact versions in [environment.lock.yml](environment.lock.yml).

## Layout

```
docs/          questionnaire and notes from the organizers
data/          raw dataset (git-ignored, ~29 GB)
src/con2phys/  shared loading / stats code
notebooks/     one script per question, "# %%" cells (q01_firing_rate.py, ...)
scripts/       long-running batch jobs (q10_fit.py)
results/       per-question tables (mean, 95% CI, units) and figures
DECISIONS.md   log of every analysis choice and why we made it
```

The data password is **not** stored in this repo.

## Running

Each question is a script with `# %%` cells in `notebooks/` (open in VS Code with the
`con2phys` kernel, or run as a script). From the repo root:

```bash
C:/anaconda3/Scripts/conda.exe run -n con2phys --no-capture-output python -m pytest -q
```

```bash
PYTHONPATH=src C:/anaconda3/Scripts/conda.exe run -n con2phys --no-capture-output python notebooks/q01_firing_rate.py
```

`notebooks/q00_unit_quality.py` runs the data sanity checks (refractory violations,
autocorrelograms, presence ratio, rasters, duplicate units) and writes `results/unit_quality.csv`,
which later analyses use to drop duplicate units. Each question notebook writes
`results/qXX.json` / `.csv` and figures in `results/figures/`. Then:

- `python -m con2phys.results_html` → `results/results.html`, one self-contained page with every
  answer, all checks, figures, sanity checks and discussion notes (open it in a browser);
- `python -m con2phys.questionnaire` → [RESULTS.md](RESULTS.md) and `results/questionnaire_filled.pdf`.

Q10 (abcTau, Zeraati et al. 2022) fits one model per unit and takes hours: run
`python scripts/q10_fit.py --profile local --n-jobs 10` (or split it with `--chunk i --n-chunks N`,
e.g. as an HPC array job), then `notebooks/q10_timescales.py` collects the cached fits.
abcTau is not on PyPI: `pip install git+https://github.com/roxana-zeraati/abcTau.git`. Expensive intermediates (spectra, correlation matrices)
are cached in `cache/` (git-ignored). Open questions: [QUESTIONS.md](QUESTIONS.md).
