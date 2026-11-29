#!/bin/bash
#SBATCH --job-name=con2phys-q05
#SBATCH --partition=main
#SBATCH --account=luethi_dj
#SBATCH --array=1,3-18%12
#SBATCH --time=00:40:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
set -euo pipefail
umask 077
cd "$1"
asset_dir=$2
printf -v mouse '%02d' "$SLURM_ARRAY_TASK_ID"
sif=/tachyon/scratch/gluthi/TeamDMVV/apptainer_images/dj_fmi_luthi_conda_20260511.sif
test -s "$asset_dir/nwb/m$mouse.nwb"
export APPTAINERENV_OPENBLAS_NUM_THREADS=1 APPTAINERENV_OMP_NUM_THREADS=1
apptainer exec --cleanenv --bind "$PWD:$PWD,$asset_dir:$asset_dir" --pwd "$PWD" "$sif" \
    /opt/miniforge3/envs/fmi_luthi/bin/python analysis/q05_factorial.py "$SLURM_ARRAY_TASK_ID" "$asset_dir/nwb/m$mouse.nwb" "mice/m$mouse.csv"
sha256sum "mice/m$mouse.csv" > "mice/m$mouse.sha256"
