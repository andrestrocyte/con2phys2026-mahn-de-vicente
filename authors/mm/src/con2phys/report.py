"""Saving per-question results in one format, so the questionnaire can be filled from them."""

import json
from pathlib import Path

import matplotlib.pyplot as plt

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"


def save_result(q, summary, decision, units, method, checks=None, by="area"):
    """Write results/qXX.csv (mean, CI per group) and results/qXX.json (answer + method)."""
    RESULTS_DIR.mkdir(exist_ok=True)
    table = summary.copy()
    table["units"] = units
    table.to_csv(RESULTS_DIR / f"q{q:02d}.csv", index=False)
    checks = dict(checks or {})
    data = summary.attrs.get("data")
    if data is not None:
        data.to_csv(RESULTS_DIR / f"q{q:02d}_data.csv", index=False)
        if decision.get("runner_up") is not None:
            try:
                from con2phys.stats import lmm_contrast

                checks["lmm"] = lmm_contrast(data, summary.attrs["value"], summary.attrs["by"], summary.attrs["mouse"],
                                             decision["top"], decision["runner_up"])
            except Exception as e:  # the check must never block saving the main result
                checks["lmm"] = {"error": repr(e)}
    payload = {
        "question": q,
        "answer": _plain(decision["answer"]),
        "top": _plain(decision["top"]),
        "runner_up": _plain(decision["runner_up"]),
        "diff_ci_top_vs_runner_up": [float(x) for x in decision["diff_ci"]],
        "p_top_ranked_first": decision["p_top"],
        "units": units,
        "table": [
            {by: _plain(r[by]), "mean": r["mean"], "ci_low": r["ci_low"], "ci_high": r["ci_high"]}
            for _, r in summary.iterrows()
        ],
        "method": method,
        "checks": checks,
    }
    (RESULTS_DIR / f"q{q:02d}.json").write_text(json.dumps(payload, indent=2, default=_plain))
    return payload


def save_figure(fig, name):
    path = RESULTS_DIR / "figures" / f"{name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def _plain(x):
    if hasattr(x, "item"):
        return x.item()
    if isinstance(x, tuple):
        return [_plain(v) for v in x]
    return x
