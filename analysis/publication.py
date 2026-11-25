"""Shared print and screen settings for the comparison figures."""
from pathlib import Path
import sys
import logging

import matplotlib as mpl
from matplotlib import font_manager
from fontTools.ttLib import TTCollection

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'authors/adv/analysis/rigorous'))
from cnsplot_style import CNSPLOTS_COMMIT, NATURE, cns_rcparams

OUT = ROOT / 'docs/figures'
BLUE, RED, GREEN = NATURE[3], NATURE[0], NATURE[2]
AREAS = (BLUE, RED, GREEN)
INK, GRAY = '#26292c', '#64686c'
STYLE = {**cns_rcparams(), 'font.family':'Helvetica', 'font.sans-serif':['Helvetica'],
         'savefig.transparent':False, 'savefig.pad_inches':.035, 'svg.hashsalt':'con2phys',
         'figure.dpi':115, 'savefig.facecolor':'white', 'axes.labelcolor':INK}


def use_style():
    for name in ("_h_e_a_d","_p_o_s_t"):
        logging.getLogger("fontTools.ttLib.tables."+name).setLevel(logging.ERROR)
    path = Path(font_manager.findfont('Helvetica', fallback_to_default=False))
    if path.suffix.lower() == '.ttc':
        # Matplotlib reads the first face in a collection. Register its other weights locally.
        cache = Path(mpl.get_cachedir()) / 'con2phys-helvetica'
        cache.mkdir(exist_ok=True)
        with TTCollection(path) as collection:
            for font in collection.fonts:
                face = cache / (font['name'].getDebugName(6)+'.ttf')
                if not face.exists():
                    font.save(face)
                if not any(f.fname == str(face) for f in font_manager.fontManager.ttflist):
                    font_manager.fontManager.addfont(face)
    mpl.rcParams.update(STYLE)


def label(value):
    return str(value).replace('↔', '–').replace('→', ' to ').replace('  ', ' ').replace('  ', ' ')


def export(fig, stem):
    stem = Path(stem)
    stem.parent.mkdir(exist_ok=True, parents=True)
    for suffix in ('.png','.svg','.pdf'):
        fig.savefig(stem.with_suffix(suffix))
