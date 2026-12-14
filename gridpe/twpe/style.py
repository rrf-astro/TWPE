"""Figure style shared by every v2 figure.

Journal geometry (single column 3.4 in, double 7.0 in), 8 pt Courier text (SuperMongo
style of the v1 notebook: box, inward ticks on four sides, no grid), embedded TrueType fonts. Each entity keeps one color everywhere, always paired with
a marker and line style so no figure relies on color alone (Okabe-Ito hues, checked for
color-vision deficiency). The reference H_p is neutral gray, not a categorical hue.
"""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

SINGLE, DOUBLE = 3.4, 7.0
INK, MUTED, GRID = "#1a1a1a", "#6b6b6b", "#e6e6e6"

# estimators: (color, marker, linestyle, label)
EST = {
    "Hp":    ("#7f7f7f", "o", (0, (4, 2)), r"$H_p$ (irregular samples)"),
    "first": ("#E69F00", "s", "--", r"TWPE $w_1$, first interval (v1)"),
    "span":  ("#0072B2", "D", "-", r"TWPE $w_1$, window span"),
    "w2":    ("#D55E00", "^", ":", r"TWPE $w_2$, window span"),
}
# OGLE variability classes: (color, marker)
CLS = {"Mira": ("#0072B2", "o"), "SRV": ("#E69F00", "s"), "OSARG": ("#009E73", "^")}
# synthetic processes: (color, marker, linestyle)
PROC = {
    "OU fast": ("#0072B2", "o", "-"),
    "OU slow": ("#E69F00", "s", "--"),
    "Harmonic": ("#009E73", "D", "-."),
    "Lorenz": ("#CC79A7", "^", ":"),
}


def use():
    """SuperMongo-like style, as in the v1 notebook: Courier, box on four sides,
    ticks inside on all sides with minor ticks, no grid."""
    mpl.rcParams.update({
        "font.family": "monospace",
        "font.monospace": ["Courier New", "Courier", "DejaVu Sans Mono"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Courier New", "mathtext.it": "Courier New:italic",
        "mathtext.bf": "Courier New:bold", "mathtext.sf": "Courier New",
        "mathtext.tt": "Courier New", "mathtext.cal": "Courier New",
        "mathtext.fallback": "stix",
        "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
        "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK,
        "xtick.color": INK, "ytick.color": INK,
        "axes.linewidth": 1.0,
        "xtick.major.width": 1.0, "ytick.major.width": 1.0,
        "xtick.minor.width": 0.6, "ytick.minor.width": 0.6,
        "xtick.major.size": 3.5, "ytick.major.size": 3.5,
        "xtick.minor.size": 2.0, "ytick.minor.size": 2.0,
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": True, "ytick.right": True,
        "xtick.minor.visible": True, "ytick.minor.visible": True,
        "axes.grid": False,
        "lines.linewidth": 1.4, "lines.markersize": 4,
        "legend.frameon": False, "legend.handlelength": 2.4,
        "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02, "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def panel_label(ax, s, x=-0.02, y=1.02):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=9, fontweight="bold",
            ha="right", va="bottom", color=INK)


def save(fig, name, outdir):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(outdir / f"{name}.pdf")
    fig.savefig(outdir / f"{name}.png")
    plt.close(fig)
    print(f"  wrote {outdir / name}.(pdf|png)")
