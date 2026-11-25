#!/bin/bash
#SBATCH --account=luethi_dj
#SBATCH --job-name=q10_abctau
#SBATCH --partition=main
#SBATCH --exclude=vcl1065
#SBATCH --array=0-59
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=11:59:59
#SBATCH -e error__Q10_%A_%a.txt
#SBATCH -o output__Q10_%A_%a.txt
#SBATCH --mail-type=FAIL,END

## CON2PHYS Q10: abcTau fits (full settings), one array task per chunk of the job list.
## Submit from the bundle folder:  cd ~/SLURM/con2phys_q10 && sbatch --mail-user=<you>@fmi.ch q10_abctau.slurm
## Each fit is cached in results/full/*.json; resubmitting skips finished fits.
## Changing the number of array tasks: keep N_CHUNKS equal to the array size.

N_CHUNKS=60
IMG=/tachyon/scratch/gluthi/TeamDMVV/apptainer_images/cebra_conda_20260217.sif

# one process per core; no BLAS threading on top
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

echo "task ${SLURM_ARRAY_TASK_ID}/${N_CHUNKS} on $(hostname), ${SLURM_CPUS_PER_TASK} cpus"
apptainer run --bind /tachyon:/tachyon "$IMG" python3 -c \
  "import sys, numpy, scipy, pandas, joblib, matplotlib; print(sys.version); print('numpy', numpy.__version__, 'scipy', scipy.__version__, 'pandas', pandas.__version__, 'joblib', joblib.__version__)"

apptainer run --bind /tachyon:/tachyon "$IMG" \
  python3 ./q10_fit.py --profile full --export-dir export --cache-dir results \
  --chunk "${SLURM_ARRAY_TASK_ID}" --n-chunks "${N_CHUNKS}" --n-jobs "${SLURM_CPUS_PER_TASK}"
