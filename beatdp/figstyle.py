"""Shared matplotlib style for publication figures (saved to img/ as PDF + PNG).

Colours: categorical slots 1-3 in fixed order, neutral greys for
baselines/controls, text in text inks (never series colours)."""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

IMG_DIR = Path(__file__).resolve().parent.parent / "img"

SERIES = ["#257de0", "#f47230", "#00b894"]  # slot 1 blue, 2 orange, 3 aqua
NEUTRAL = "#9c9c9c"
NEUTRAL_DARK = "#666666"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"

# IEEE/Elsevier column widths (inches)
SINGLE_COL = 3.5
DOUBLE_COL = 7.16


def apply():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 8,
        "axes.titlesize": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "text.color": TEXT,
        "axes.labelcolor": TEXT,
        "axes.edgecolor": NEUTRAL,
        "xtick.color": TEXT_2,
        "ytick.color": TEXT_2,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "lines.linewidth": 1.5,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


METHOD = "BeatDP"  # beat-anchored features: RR timing + MORPH + DP (QRS-anchored) + DPp (P window), LightGBM
_METHOD_RE = re.compile(r"(?<![A-Za-z+])RR ?\+ ?MORPH ?\+ ?DP ?\+ ?DPp(?![A-Za-z0-9+])")


def display(label: str) -> str:
    """Show the full model (RR+MORPH+DP+DPp) under its paper name; data keys are unchanged."""
    return _METHOD_RE.sub(METHOD, label)


def _rename_method(fig):
    from matplotlib.text import Text
    from matplotlib.ticker import FixedFormatter, FuncFormatter
    from matplotlib.category import StrCategoryFormatter
    for t in fig.findobj(Text):
        txt = t.get_text()
        if txt and display(txt) != txt:
            t.set_text(display(txt))
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            f = axis.get_major_formatter()
            if isinstance(f, (FixedFormatter, FuncFormatter, StrCategoryFormatter)):
                axis.set_major_formatter(FuncFormatter(lambda x, pos, f=f: display(f(x, pos))))


def save(fig, name: str, rename: bool = True):
    if rename:  # off for beat-level figures, where RR+DP is a beat feature set, not BeatDP
        _rename_method(fig)
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(IMG_DIR / f"{name}.{ext}")
    plt.close(fig)
    return IMG_DIR / f"{name}.pdf"
