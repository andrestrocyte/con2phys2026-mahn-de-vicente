"""Pinned cnsplots-derived Matplotlib defaults for publication figures."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import matplotlib as mpl


CNSPLOTS_COMMIT = "c14203a983e49e7926003b2dac9ffe45ec2e8ede"
NATURE = (
    "#E64B35",
    "#4DBBD5",
    "#00A087",
    "#3C5488",
    "#F39B7F",
    "#8491B4",
    "#91D1C2",
    "#DC0000",
    "#7E6148",
    "#B09C85",
)
SINGLE_COLUMN_IN = 3.25
DOUBLE_COLUMN_IN = 6.75


def cns_rcparams() -> dict[str, object]:
    return {
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 8,
        "axes.titlesize": 8,
        "axes.titleweight": "bold",
        "axes.labelsize": 8,
        "axes.linewidth": 0.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "axes.prop_cycle": mpl.cycler(color=NATURE),
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "xtick.major.size": 2,
        "ytick.major.size": 2,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "legend.fontsize": 7,
        "legend.title_fontsize": 8,
        "legend.frameon": False,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.01,
        "savefig.transparent": True,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    }


@contextmanager
def cns_style() -> Iterator[None]:
    with mpl.rc_context(cns_rcparams()):
        yield


def save_figure(
    figure: mpl.figure.Figure,
    output_stem: str | Path,
    *,
    png: bool = True,
) -> list[Path]:
    stem = Path(output_stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    suffixes = ("pdf", "svg", "png") if png else ("pdf", "svg")
    outputs = []
    for suffix in suffixes:
        path = stem.with_suffix(f".{suffix}")
        figure.savefig(path)
        outputs.append(path)
    return outputs
