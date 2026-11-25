"""Run Q10 abcTau fits (one per unit and condition), locally or as an HPC array job.

Locally (reads the raw data and results/unit_quality.csv):
    python scripts/q10_fit.py --profile local --n-jobs 10
On the HPC (reads an export made with con2phys.timescales.export_q10; see hpc/q10_abctau.slurm):
    python3 q10_fit.py --profile full --export-dir export --cache-dir results \
        --chunk $SLURM_ARRAY_TASK_ID --n-chunks 60 --n-jobs $SLURM_CPUS_PER_TASK

Each fit is cached as <cache-dir>/<profile>/m<mouse>_u<unit>_<condition>.json, so reruns skip
finished fits and chunks can run anywhere; copy the JSONs into cache/q10/ and run
notebooks/q10_timescales.py to collect them."""

import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for src in (HERE.parent / "src", HERE / "src"):  # repo layout, or the HPC bundle
    if src.exists():
        sys.path.insert(0, str(src))

from joblib import Parallel, delayed  # noqa: E402

from con2phys.timescales import q10_jobs, run_q10_job  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--profile", default="local", choices=["local", "full"])
ap.add_argument("--n-jobs", type=int, default=1)
ap.add_argument("--chunk", type=int, default=0, help="index of this chunk (e.g. $SLURM_ARRAY_TASK_ID)")
ap.add_argument("--n-chunks", type=int, default=1)
ap.add_argument("--export-dir", default=None, help="folder with mouse_XX.npz + jobs.csv (HPC); default: raw data")
ap.add_argument("--cache-dir", default=None, help="where the per-fit JSONs go (default cache/q10)")
args = ap.parse_args()

if args.export_dir:
    import pandas as pd

    jobs = [tuple(r) for r in pd.read_csv(Path(args.export_dir) / "jobs.csv").itertuples(index=False)]
    cache_dir = args.cache_dir or "results"
else:
    os.chdir(HERE.parent)
    jobs = q10_jobs("results/unit_quality.csv")
    cache_dir = args.cache_dir or "cache/q10"
jobs = jobs[args.chunk::args.n_chunks]
print(f"{len(jobs)} fits in chunk {args.chunk}/{args.n_chunks}, profile {args.profile}", flush=True)
results = Parallel(n_jobs=args.n_jobs, return_as="generator_unordered")(
    delayed(run_q10_job)(j, args.profile, cache_dir, args.export_dir) for j in jobs
)
for k, r in enumerate(results, 1):
    tau = r.get("tau_s")
    tau_txt = f"tau {1000 * tau:.0f} ms" if isinstance(tau, float) and tau == tau else r.get("status")
    print(f"PROGRESS {k}/{len(jobs)} m{r['mouse']} u{r['cluster_id']} {r['condition']}: {tau_txt}", flush=True)
