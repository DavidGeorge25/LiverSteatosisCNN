"""Fig. 9 -- an independent, published detector on the same tiles: Liver-Quant.

A: three 512 px level-0 tiles from the exported dataset (outputs/dataset_v4_local
images + tissue masks). Each detector is run here on the same pixels and the
same tissue mask, with the configs the quantitative comparison used:
our rule-based detector with configs/tuned.yaml, the same plus
configs/watershed.yaml, and Liver-Quant (Farzi et al. 2025, v0.0.4) at its
published defaults (mashpath/baselines/liverquant_fat.py). Tiles: the
R25-264-30 and CCl4 tiles of figures/Fig_liverquant_compare.png, and, for the
fused-droplet case, the R25-264-1 tile (>= 95% tissue, >= 10% fat) where the
watershed changes our label the most (12.4% -> 22.1%).

B, C: outputs/baseline_compare/all_runs.csv (docs/STEATOSIS_BASELINE_LIVERQUANT.md
section 2): 3 MASH + 3 CCl4 slides, 120 random tissue tiles each, slide value =
area-weighted fat over the sampled tiles.

    .venv/bin/python figures/paper/make_fig9_liverquant.py
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT))
from style import *  # noqa: E402,F401
from mashpath.config import Config  # noqa: E402
from mashpath.features.steatosis.detect import detect_fat  # noqa: E402
from mashpath.baselines import liverquant_fat as lq  # noqa: E402

DS = ROOT / "outputs/dataset_v4_local"
MPP = 0.4953
TILES = [
    ("R25-264-30__tile_x022016_y031744", "MASH: vessel with erythrocytes"),
    ("R25-264-1__tile_x007168_y025600", "MASH: touching droplets"),
    ("R26-122-10_HE_79__tile_x009216_y014336", "CCl$_4$: central vein lumen"),
]
C_OURS = np.array([0x2a, 0x78, 0xd6], float)
C_LQ = np.array([0xeb, 0x68, 0x34], float)
C_BOTH = np.array([0x1b, 0xaf, 0x7a], float)


def shade(rgb, mask, col, alpha=0.5):
    out = rgb.astype(float)
    out[mask] = out[mask] * (1 - alpha) + col * alpha
    return out.astype(np.uint8)


def agreement(rgb, a, b):
    g = rgb.mean(2)
    out = np.dstack([g, g, g]) * 0.55 + 255 * 0.45
    out = out.astype(np.uint8)
    out = shade(out, a & ~b, C_OURS, 0.85)
    out = shade(out, b & ~a, C_LQ, 0.85)
    out = shade(out, a & b, C_BOTH, 0.85)
    return out


def run_tile(tid, cfg, cfg_ws):
    rgb = np.asarray(Image.open(DS / "images" / f"{tid}.png").convert("RGB"))
    tm = np.asarray(Image.open(DS / "tissue" / f"{tid}.png").convert("L")) > 0
    u = MPP ** 2
    a = detect_fat(rgb, tm, cfg.fat, u).label_mask
    b = detect_fat(rgb, tm, cfg_ws.fat, u).label_mask
    c = lq.detect_fat(rgb, tm, MPP, lq.PUBLISHED)
    t = tm.sum()
    pct = lambda m: 100 * m.sum() / t
    dice = 2 * (b & c).sum() / max(1, b.sum() + c.sum())
    return rgb, a, b, c, pct(a), pct(b), pct(c), dice


def main():
    cfg = Config.from_yaml([ROOT / "configs/tuned.yaml"])
    cfg_ws = Config.from_yaml([ROOT / "configs/tuned.yaml", ROOT / "configs/watershed.yaml"])
    W = DOUBLE
    left, gap = 0.30, 0.035
    s = (W - left - 4 * gap - 0.02) / 5
    top = 0.20
    bottom_block = 2.25
    H = top + 3 * s + 2 * gap + 0.12 + bottom_block
    fig = plt.figure(figsize=(W, H))
    heads = ["H&E", "ours (tuned)", "ours + watershed", "Liver-Quant (published)", "agreement"]
    for i, (tid, rowlab) in enumerate(TILES):
        rgb, a, b, c, pa, pb, pc, dice = run_tile(tid, cfg, cfg_ws)
        print(f"{tid}: tuned {pa:.2f}%  +ws {pb:.2f}%  LQ {pc:.2f}%  Dice(ws,LQ) {dice:.2f}")
        cells = [rgb, shade(rgb, a, C_OURS), shade(rgb, b, C_OURS), shade(rgb, c, C_LQ), agreement(rgb, b, c)]
        notes = ["", f"{pa:.1f}%", f"{pb:.1f}%", f"{pc:.1f}%", f"Dice {dice:.2f}"]
        for j, im in enumerate(cells):
            ax = fig.add_axes([(left + j * (s + gap)) / W, 1 - (top + (i + 1) * s + i * gap) / H, s / W, s / H])
            ax.imshow(im, interpolation="lanczos")
            image_axes(ax)
            if i == 0:
                ax.set_title(heads[j], loc="center", fontsize=6.5, pad=2)
            if j == 0:
                ax.set_ylabel(rowlab, fontsize=6, labelpad=2)
                if i == 0:
                    scalebar(ax, 50, MPP, 512)
            if notes[j]:
                ax.text(0.97, 0.03, notes[j], transform=ax.transAxes, ha="right", va="bottom",
                        fontsize=6, color=INK, bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.2))
    fig_letter(fig, "A", 0.0, 1 - 0.03 / H)
    from matplotlib.patches import Patch
    fig.legend([Patch(color=C_OURS / 255), Patch(color=C_LQ / 255), Patch(color=C_BOTH / 255)],
               ["ours only", "Liver-Quant only", "both"], loc="upper right",
               bbox_to_anchor=(1 - 0.02 / W, 1 - (top + 3 * s + 2 * gap + 0.04) / H), ncol=3, fontsize=6,
               handlelength=1.0, handleheight=0.8, columnspacing=1.0, borderaxespad=0)

    # ---- B, C: per-slide fat for each detector setting -------------------------
    R = pd.read_csv(ROOT / "outputs/baseline_compare/all_runs.csv")
    rows = [  # label, run, column, colour, filled
        ("ours (tuned)", "{c}_published", "ours_fat_pct", BLUE, True),
        ("ours + watershed", "{c}_ws_published", "ours_fat_pct", BLUE, False),
        ("Liver-Quant (published)", "{c}_published", "theirs_fat_pct", ORANGE, True),
        ("Liver-Quant, our size band", "{c}_adapted", "theirs_fat_pct", ORANGE, False),
    ]
    hb = (bottom_block - 0.95) / H
    for k, (coh, xlab, title) in enumerate((("mash", "macro fat, % of tissue (3 MASH slides)", "MASH (R25-264)"),
                                            ("ccl4", "fat called on fat-free tissue, % (3 CCl$_4$ slides)",
                                             "CCl$_4$ negative control"))):
        ax = fig.add_axes([0.205 + k * 0.40, 0.085, 0.30, hb])
        for r_, (lab, run, col, colr, filled) in enumerate(rows):
            sub = R[R.run == run.format(c=coh)]
            v = sub[col].to_numpy()
            y = np.full(len(v), len(rows) - 1 - r_)
            ax.scatter(v, y, s=16, facecolor=colr if filled else "white", edgecolor=colr, lw=1.0, zorder=3)
            ax.plot([v.mean()] * 2, [y[0] - 0.28, y[0] + 0.28], color=INK, lw=1.0, zorder=2)
            ax.text(1.02, y[0], f"{v.mean():.2f}%" if coh == "ccl4" else f"{v.mean():.1f}%",
                    transform=ax.get_yaxis_transform(), va="center", fontsize=6, color=INK2)
            print(coh, lab, np.round(v, 3).tolist(), "mean", round(v.mean(), 3))
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([r[0] for r in rows][::-1] if k == 0 else [])
        ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.set_xlabel(xlab, labelpad=1)
        ax.set_title(title, fontsize=6.5, pad=2)
        ax.grid(axis="x")
        if coh == "mash":
            ax.set_xlim(12, 20)
        else:
            ax.set_xlim(0, 1.3)
        letter(ax, "BC"[k], x=-0.05 if k else -0.60, y=1.06)
    # Dice line under B: pixel agreement with Liver-Quant, MASH
    d = {r: R[R.run == r].pixel_dice.mean() for r in ("mash_published", "mash_ws_published", "mash_adapted")}
    print("mean pixel Dice vs LQ:", {k: round(v, 3) for k, v in d.items()})
    fig.text(0.205, 0.008, f"pixel Dice with Liver-Quant on MASH (slide mean): tuned {d['mash_published']:.2f}, "
             f"+ watershed {d['mash_ws_published']:.2f}; Liver-Quant with our size band vs tuned {d['mash_adapted']:.2f}",
             fontsize=6, color=INK2)
    save(fig, "fig9_liverquant", dpi=600)


if __name__ == "__main__":
    main()
