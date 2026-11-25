"""Assemble the self-contained Q10 HPC bundle (code + abcTau + data export + job script).

    python scripts/make_q10_bundle.py H:/SLURM/con2phys_q10

Layout: q10_fit.py, q10_abctau.slurm, src/con2phys/{__init__,timescales}.py, src/abcTau/ (pure Python,
copied from the installed package), export/ (mouse_XX.npz + jobs.csv from export_q10)."""

import importlib.util
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from con2phys.timescales import export_q10  # noqa: E402

dest = Path(sys.argv[1])
(dest / "src" / "con2phys").mkdir(parents=True, exist_ok=True)
for f in ("__init__.py", "timescales.py"):
    shutil.copy2(ROOT / "src" / "con2phys" / f, dest / "src" / "con2phys" / f)
abc = Path(importlib.util.find_spec("abcTau").origin).parent
shutil.copytree(abc, dest / "src" / "abcTau", dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
shutil.copy2(ROOT / "scripts" / "q10_fit.py", dest / "q10_fit.py")
# Slurm needs LF line endings
(dest / "q10_abctau.slurm").write_bytes((ROOT / "hpc" / "q10_abctau.slurm").read_bytes().replace(b"\r\n", b"\n"))
export = ROOT / "cache" / "q10_export"
if not (export / "jobs.csv").exists():
    export_q10(export)
shutil.copytree(export, dest / "export", dirs_exist_ok=True)
(dest / "results").mkdir(exist_ok=True)
print("bundle ready:", dest)
