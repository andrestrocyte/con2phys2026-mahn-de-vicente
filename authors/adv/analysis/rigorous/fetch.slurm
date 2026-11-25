#!/bin/bash
#SBATCH --job-name=con2phys-input
#SBATCH --partition=main
#SBATCH --account=luethi_dj
#SBATCH --array=1-18%6
#SBATCH --time=02:00:00
#SBATCH --mem=1G
set -euo pipefail
umask 077
cd "$1"
read -r id size < <(python3 - "$SLURM_ARRAY_TASK_ID" <<'PY'
import json, sys
m = int(sys.argv[1])
asset = next(a for a in json.load(open('assets.json')) if a['path'].startswith(f'sub-mouse-{m}/'))
print(asset['asset_id'], asset['size'])
PY
)
printf -v file 'nwb/m%02d.nwb' "$SLURM_ARRAY_TASK_ID"
if [[ -f "$file" ]] && [[ $(stat -c %s "$file") == "$size" ]]; then exit 0; fi
curl --retry 4 --fail --silent --show-error --location \
    "https://api.sandbox.dandiarchive.org/api/assets/$id/download/" -o "$file.$SLURM_JOB_ID.partial"
test "$(stat -c %s "$file.$SLURM_JOB_ID.partial")" = "$size"
mv "$file.$SLURM_JOB_ID.partial" "$file"
stat -c '%n %s' "$file"
