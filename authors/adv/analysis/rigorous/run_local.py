"""Run one local cohort stage by mouse, with atomic, resumable outputs."""
import argparse
import concurrent.futures
import importlib
import json
from pathlib import Path

import numpy as np
from spike_metrics import ROOT

OUT = ROOT / 'results/rigorous'

def native(value):
    if isinstance(value, dict):
        return {k: native(v) for k, v in value.items()}
    if isinstance(value, (np.ndarray, tuple, list)):
        return [native(v) for v in value]
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def run(stage, mouse):
    out = OUT / stage / f'm{mouse:02d}.json'
    if out.exists():
        return mouse
    if stage == 'lfp_retained':
        from lfp import extract
        cache = ROOT / 'source/derived_inputs'
        result = extract(cache/f'm{mouse:02d}_lfp.npz',mouse,cache/f'm{mouse:02d}.npz')
    else:
        result = importlib.import_module(stage).analyze(mouse)
    tmp = out.with_suffix('.tmp')
    tmp.write_text(json.dumps(native(result),allow_nan=False,separators=(',',':')))
    tmp.replace(out)
    return mouse


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['spike_metrics','decode','directed','lfp_retained','ripple_depth'])
    parser.add_argument('mouse', type=int, nargs='*')
    parser.add_argument('--workers',type=int,default=4)
    args = parser.parse_args()
    (OUT / args.stage).mkdir(exist_ok=True,parents=True)
    with concurrent.futures.ProcessPoolExecutor(args.workers) as pool:
        work = [pool.submit(run,args.stage,m) for m in (args.mouse or range(1,19))]
        for finished in concurrent.futures.as_completed(work):
            print(args.stage, finished.result(), flush=True)
