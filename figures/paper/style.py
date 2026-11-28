"""Shared look for the paper figures.

Every make_fig*.py imports this, so the whole set reads as one system:
Helvetica, 7 pt text at print size, bold panel letters, thin marks, light grid,
and one validated categorical order (blue, orange, aqua) used by role, never cycled.

Sizes are print sizes. A figure built at DOUBLE wide is 183 mm, the two-column
width of most journals; SINGLE is 89 mm. Do not rescale in the layout program.
"""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(exist_ok=True)

MM = 1 / 25.4
SINGLE = 89 * MM
ONEHALF = 120 * MM
DOUBLE = 183 * MM

# categorical slots, fixed order (dataviz reference palette, validated all-pairs for 3)
BLUE = "#2a78d6"     # positive / MASH / student / main series
ORANGE = "#eb6834"   # negative control / NASH-diet contrast / the second series
AQUA = "#1baf7a"     # third series only
GREY = "#8a8a86"     # teacher / reference / de-emphasised
LIGHT = "#cfcfca"
INK = "#0b0b0b"
INK2 = "#52514e"
FAT = "#22b04b"      # pseudo-label overlay green, as in the grant figure

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 7,
    "axes.titlesize": 7,
    "axes.labelsize": 7,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "legend.fontsize": 6.5,
    "axes.linewidth": 0.6,
    "axes.edgecolor": INK2,
    "axes.labelcolor": INK,
    "axes.titleweight": "normal",
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "grid.color": "#e6e5e1",
    "grid.linewidth": 0.5,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "lines.linewidth": 1.2,
    "lines.markersize": 4,
    "legend.frameon": False,
    "legend.handlelength": 1.2,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    "figure.dpi": 150,
})


def letter(ax, s, x=-0.02, y=1.02, fig=None):
    """Bold panel letter at the top-left of an axes (axes-fraction coords)."""
    ax.text(x, y, s, transform=ax.transAxes, fontsize=9, fontweight="bold",
            va="bottom", ha="right", color=INK)


def fig_letter(fig, s, x, y):
    """Bold panel letter at figure-fraction coords, for image grids."""
    fig.text(x, y, s, fontsize=9, fontweight="bold", va="top", ha="left", color=INK)


def save(fig, name, dpi=300):
    """Write out/<name>.png (dpi) and out/<name>.pdf (live text)."""
    fig.savefig(OUT / f"{name}.png", dpi=dpi)
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)
    print("wrote", OUT / f"{name}.png")


def scalebar(ax, um, mpp, img_w_px, label=None, color="black", pad=0.04, lw=2.5):
    """Scale bar at bottom-right of an image axes; image drawn in pixel coords."""
    L = um / mpp
    x1 = img_w_px * (1 - pad)
    x0 = x1 - L
    y = img_w_px * (1 - pad)
    ax.plot([x0, x1], [y, y], color=color, lw=lw, solid_capstyle="butt")
    ax.text((x0 + x1) / 2, y - img_w_px * 0.02, label or f"{um:g} µm",
            ha="center", va="bottom", fontsize=6, color=color)


def image_axes(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_linewidth(0.5); s.set_edgecolor(INK2)
