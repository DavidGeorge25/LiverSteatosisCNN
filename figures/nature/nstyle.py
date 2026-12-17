"""One style for every manuscript figure (Nature artwork rules).

Print size is final size: 183 mm wide, at most 170 mm tall (leaves room for the
legend). Arial 5-7 pt, bold 8 pt lower-case panel letters, black text, 0.5 pt
axes, vector text. Colour is by ROLE and never changes meaning between figures.
"""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / "outputs/fig_nature"
OUT = HERE / "out"
MM = 1 / 25.4
SINGLE, DOUBLE, MAXH = 89 * MM, 183 * MM, 170 * MM
MPP = 0.4953                      # um per pixel, every 512 px field = 254 um

INK, MID, RULE, PALE = "#1a1a1a", "#6b6b6b", "#c9c9c9", "#efefef"
# methods
PATH = "#1a1a1a"                  # pathologist
UNET = "#1f5f99"                  # U-Net (this study)
UNET_L = "#9dbfdc"                # U-Net, earlier stage or single run
PSEUDO = "#9a9a9a"                # pseudo-labels
LQ = "#6f8a2f"                    # Liver-Quant
# mouse groups
CHOW, CCL4, NASH, MASH = "#7fa7a0", "#3f7f76", "#c9785d", "#93402f"
# pixel agreement with the pathologist, drawn on a greyscale H&E
HIT, MISS, WRONG = "#2a8fbd", "#f2b134", "#c8377f"

mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial"], "mathtext.fontset": "custom",
    "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
    "font.size": 6.5, "axes.titlesize": 6.5, "axes.labelsize": 6.5, "xtick.labelsize": 6,
    "ytick.labelsize": 6, "legend.fontsize": 6, "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": INK, "axes.linewidth": 0.5,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2,
    "axes.labelpad": 2, "xtick.major.pad": 1.5, "ytick.major.pad": 1.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
    "lines.linewidth": 0.8, "legend.frameon": False, "pdf.fonttype": 42, "svg.fonttype": "none",
})


def panel(fig, s, x_mm, y_mm):
    """Panel letter, position in mm from the top-left of the figure."""
    w, h = fig.get_size_inches()
    fig.text(x_mm * MM / w, 1 - y_mm * MM / h, s, fontsize=8, fontweight="bold", va="top", ha="left")


def axes_mm(fig, x, y, w, h, **k):
    """Axes placed in mm from the top-left corner, so panels share exact edges."""
    W, H = (v / MM for v in fig.get_size_inches())
    return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H], **k)


def image_axes(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def scalebar(ax, um, px, mpp=MPP, color="white", label=None, pad=0.05):
    """Plain bar, bottom right. Give the length in the legend, or pass label."""
    L, x1, y = um / mpp, px * (1 - pad), px * (1 - pad)
    ax.plot([x1 - L, x1], [y, y], color=color, lw=1.5, solid_capstyle="butt")
    if label:
        ax.text(x1 - L / 2, y - px * 0.025, label, ha="center", va="bottom", fontsize=5.5, color=color)


def save(fig, name):
    """Exact page size (no tight crop): PDF with live text, 450 dpi PNG."""
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", dpi=450)
    fig.savefig(OUT / f"{name}.png", dpi=450)
    plt.close(fig)
