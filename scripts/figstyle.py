"""Shared figure style: chemparseplot's Ruhi theme set in the manuscript font.

Widths are the 3.37 in and 6.69 in for one and two columns. Lettering is Computer
Modern at 8 pt, the face of the manuscript, with mathtext in the same face.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from chemparseplot.plot.theme import RUHI_COLORS, get_theme, setup_publication_theme

SINGLE = 3.37
DOUBLE = 6.69
# A log axis labels at most LOG_TICKS decades, and an axis of the smaller
# table-of-contents graphic at most TOC_LOG_TICKS.
LOG_TICKS = 7
TOC_LOG_TICKS = 3
# Free text sits this fraction of the axes in from its edges.
EDGE = 0.03

TEAL = RUHI_COLORS["teal"]
SKY = RUHI_COLORS["sky"]
MAGENTA = RUHI_COLORS["magenta"]
CORAL = RUHI_COLORS["coral"]
SUNSHINE = RUHI_COLORS["sunshine"]
INK = "#1a1a1a"
GREY = "#8c8c8c"
BAND = "#e6e6e6"

METHOD = {
    "spectral": TEAL,
    "ipi": MAGENTA,
    "bead": SKY,
    "newton": CORAL,
    "nk": "#b39a00",
}


def apply():
    setup_publication_theme(get_theme("ruhi", font_family="cmr10", font_size=8))
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["cmr10"],
        "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True,
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
        "axes.linewidth": 0.6,
        "lines.linewidth": 1.2,
        "lines.markersize": 4.0,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.minor.width": 0.4,
        "ytick.minor.width": 0.4,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "xtick.minor.size": 1.6,
        "ytick.minor.size": 1.6,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "axes.titlelocation": "left",
        "savefig.bbox": "standard",
        "savefig.pad_inches": 0.02,
        "figure.dpi": 150,
    })


def panel_label(ax, text, x=-0.16, y=1.02):
    ax.text(x, y, text, transform=ax.transAxes, ha="left", va="bottom",
            fontsize=8.5, color=INK)
