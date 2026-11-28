"""Fig. 2 -- what the rule-based teacher labels, and how sure its ensemble is.

Reads the native 512 px panels that figures/make_figures.py exported from
outputs/dataset_v1 (the shipped label set), so the pixels are the labels the
pipeline ships. The ensemble-confidence panels were stored as viridis(k/9);
they are inverted back to the vote count k exactly (nine discrete levels) and
re-drawn on a single-hue ramp. Panel D re-runs the detector's own component
classifier on the moderate H&E tile (configs/tuned.yaml), which reproduces the
86 / 47 / 35 / 4 attribution in figures/README.md.

    .venv/bin/python figures/paper/make_fig2_pseudolabels.py
"""
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm, LinearSegmentedColormap

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT))
from style import *  # noqa: E402,F401
from mashpath.config import MashConfig  # noqa: E402
from mashpath.features.steatosis.detect import extract_components, classify  # noqa: E402

P = ROOT / "figures/panels"
MPP = 0.4953
COLS = [  # stem, column head, fat % (manifest fat_fraction), droplets (figures/README)
    ("steatotic_severe", "MASH, severe", 27.8, 46),
    ("steatotic_moderate", "MASH, moderate", 7.8, 34),
    ("fat-free_control_CCl4", "CCl$_4$ (fat-free control)", 0.0, 0),
]


def load(stem, kind):
    return np.asarray(Image.open(P / f"{stem}_{kind}.png").convert("RGB"))


def votes(stem):
    """viridis(k/9) -> k in 0..9 (0 = no member voted fat)."""
    rgb = load(stem, "confidence").reshape(-1, 3).astype(float)
    lut = plt.get_cmap("viridis")(np.arange(1, 10) / 9)[:, :3] * 255
    d = ((rgb[:, None, :] - lut[None]) ** 2).sum(-1)
    k = d.argmin(1) + 1
    k[np.all(rgb == 255, axis=1)] = 0
    assert d.min(1)[k > 0].max() < 150, "confidence panel is not viridis(k/9)"
    return k.reshape(512, 512)


# single-hue blue ramp for 1..9 votes (palette sequential steps 150 -> 700)
RAMP = ["#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7",
        "#3987e5", "#256abf", "#184f95", "#0d366b"]
CMAP = ListedColormap(["#ffffff"] + RAMP)
NORM = BoundaryNorm(np.arange(-0.5, 10.5, 1), CMAP.N)


def attribution():
    img = load("steatotic_moderate", "HE")
    cfg = MashConfig.from_yaml(ROOT / "configs/tuned.yaml").fat
    cs = extract_components(img, np.ones(img.shape[:2], bool), cfg, MPP ** 2)
    rows = [(c, *classify(c, cfg)) for c in cs.components]
    small = [r for r in rows if r[0].area_um2 < cfg.min_area_um2]
    big = [r for r in rows if r[0].area_um2 >= cfg.min_area_um2]
    acc = [r for r in big if r[1] == "macro"]
    rej = [r for r in big if r[1] != "macro"]
    vessel = [r for r in rej if r[0].area_um2 > 2000]
    return dict(total=len(rows), small=len(small), accepted=len(acc), rejected=len(rej),
                vessel=vessel[0][0].area_um2 if vessel else None,
                frag=sorted(r[0].area_um2 for r in rej if r[0].area_um2 <= 2000),
                floor=cfg.min_area_um2)


def main():
    W = DOUBLE
    left, right_cb, gap = 0.30, 0.55, 0.05            # inches
    s = (W - left - right_cb - 2 * gap) / 3            # image side, inches
    top_head, under_lab, bottom_d = 0.22, 0.20, 0.80
    H = top_head + 3 * s + 2 * gap + under_lab + bottom_d
    fig = plt.figure(figsize=(W, H))

    def ax_at(col, row):
        x = left + col * (s + gap)
        y_top = top_head + row * (s + gap) + (under_lab if row == 2 else 0)
        return fig.add_axes([x / W, 1 - (y_top + s) / H, s / W, s / H])

    for j, (stem, head, pct, n) in enumerate(COLS):
        a0, a1, a2 = ax_at(j, 0), ax_at(j, 1), ax_at(j, 2)
        a0.imshow(load(stem, "HE"), interpolation="lanczos")
        a1.imshow(load(stem, "pseudolabel"), interpolation="lanczos")
        k = votes(stem)
        a2.imshow(k, cmap=CMAP, norm=NORM, interpolation="nearest")
        for a in (a0, a1, a2):
            image_axes(a)
        a0.set_title(head, loc="center", fontsize=7, pad=3)
        note = f"{pct:.1f}% of tile area, {n} droplets"
        a1.text(0.5, -0.025, note, transform=a1.transAxes, ha="center", va="top",
                fontsize=6.5, color=INK if n else "#0a7a2f")
        if j == 0:
            scalebar(a0, 50, MPP, 512, color="black")
            a0.set_ylabel("H&E", fontsize=7)
            a1.set_ylabel("pseudo-label", fontsize=7)
            a2.set_ylabel("ensemble votes", fontsize=7)

    # panel letters: A = H&E row, B = pseudo-label row, C = confidence row
    for lab, row in (("A", 0), ("B", 1), ("C", 2)):
        y_top = top_head + row * (s + gap) + (under_lab if row == 2 else 0)
        fig_letter(fig, lab, 0.0, 1 - (y_top - 0.02) / H)

    # colourbar for the vote count
    y_top = top_head + 2 * (s + gap) + under_lab
    cax = fig.add_axes([(W - right_cb + 0.10) / W, 1 - (y_top + s * 0.92) / H,
                        0.09 / W, s * 0.84 / H])
    sm = plt.cm.ScalarMappable(cmap=ListedColormap(RAMP), norm=BoundaryNorm(np.arange(0.5, 10.5, 1), 9))
    cb = fig.colorbar(sm, cax=cax, ticks=[1, 3, 5, 7, 9])
    cb.ax.tick_params(labelsize=6, length=2, width=0.5)
    cb.outline.set_linewidth(0.5)
    cb.set_label("members voting fat (of 9)", fontsize=6.5, labelpad=2)

    # D: where the white goes in the moderate tile
    at = attribution()
    print("attribution", at)
    span = 3 * s + 2 * gap
    bar_w = span * 0.66
    bar_y, bar_h = 0.30, 0.20                       # inches from the bottom
    ax = fig.add_axes([left / W, bar_y / H, bar_w / W, bar_h / H])
    segs = [(at["accepted"], BLUE, f"{at['accepted']} accepted as macro droplets"),
            (at["small"], "#dddcd7", f"{at['small']} below the {at['floor']:.0f} µm² floor"),
            (at["rejected"], ORANGE, "")]
    x0 = 0
    for v, c, _ in segs:
        ax.barh(0, v, left=x0, color=c, height=1.0, edgecolor="white", linewidth=1.0)
        x0 += v
    ax.set_xlim(0, at["total"]); ax.set_ylim(-0.5, 0.5)
    ax.set_yticks([]); ax.spines["left"].set_visible(False)
    ax.set_xticks([0, 20, 40, 60, at["total"]])
    ax.set_xlabel(f"white components in the moderate tile (n = {at['total']})", fontsize=6.5, labelpad=1)
    ax.text(at["accepted"] / 2, 0, segs[0][2], ha="center", va="center", fontsize=6, color="white")
    ax.text(at["accepted"] + at["small"] / 2, 0, segs[1][2] + " (micro, excluded by design)",
            ha="center", va="center", fontsize=6, color=INK)
    frag = ", ".join(f"{a:.0f}" for a in at["frag"])
    ax.text(1.015, 0.5, f"{at['rejected']} rejected on shape (orange): one vessel lumen\n"
            f"({at['vessel']:,.0f} µm²) and three ragged fragments ({frag} µm²)",
            transform=ax.transAxes, ha="left", va="center", fontsize=6, color=INK2)
    fig.text(0.0, (bar_y + bar_h + 0.22) / H, "D", fontsize=9, fontweight="bold", va="top")
    save(fig, "fig2_pseudolabels", dpi=600)


if __name__ == "__main__":
    main()
