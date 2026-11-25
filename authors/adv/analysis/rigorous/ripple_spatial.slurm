#!/bin/bash
#SBATCH --job-name=con2phys-ripple
#SBATCH --partition=main
#SBATCH --account=luethi_dj
#SBATCH --array=1-18%8
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=5G
set -euo pipefail
umask 077
cd "$1"
printf -v mouse '%02d' "$SLURM_ARRAY_TASK_ID"
sif=/tachyon/scratch/gluthi/TeamDMVV/apptainer_images/dj_fmi_luthi_conda_20260511.sif
result_dir=${2:-ripple_spatial}
mkdir -p "$result_dir"
export APPTAINERENV_OPENBLAS_NUM_THREADS=1 APPTAINERENV_OMP_NUM_THREADS=1
apptainer exec --cleanenv --bind "$PWD:$PWD" --pwd "$PWD" "$sif" \
    /opt/miniforge3/envs/fmi_luthi/bin/python code/rigorous/ripple_spatial.py \
    "$SLURM_ARRAY_TASK_ID" "nwb/m$mouse.nwb" "$result_dir/m$mouse.json"
sha256sum "$result_dir/m$mouse.json" > "$result_dir/m$mouse.sha256"
