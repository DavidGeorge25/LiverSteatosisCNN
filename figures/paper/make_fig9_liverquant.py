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

B, C, D: outputs/lq_compare_fir/summary_<slide>.csv (cluster/lq_compare.sbatch,
mashpath.baselines.compare): our current teacher and Liver-Quant on the same
120 random tissue tiles of every R25-264 MASH, R26-122 CCl4 and R22-354 diet
slide; slide value = area-weighted fat over the sampled tiles.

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

    # ---- B, C, D: 85 slides, both detectors on the same 120 tiles per slide --------
    # Fir run (cluster/lq_compare.sbatch): our v4 teacher (tuned + vessel +
    # hepatocyte cap + watershed) vs Liver-Quant's published preset.
    import glob
    from scipy.stats import spearmanr
    D_ = pd.concat([pd.read_csv(f) for f in glob.glob(str(ROOT / "outputs/lq_compare_fir/summary_*.csv"))])
    D_["group"] = np.where(D_.slide.str.startswith("R26-122"), "CCl4",
                           np.where(D_.slide.str.startswith("R22-354"), "diet", "MASH"))
    D_["diet"] = np.where(D_.slide.str.contains("CHOW"), "chow", np.where(D_.slide.str.contains("NASH"), "NASH", ""))
    hb = (bottom_block - 1.0) / H
    yb = 0.085
    # B: MASH slides, ours vs theirs
    ax = fig.add_axes([0.075, yb, 0.24, hb])
    m = D_[D_.group == "MASH"]
    ax.plot([0, 22], [0, 22], color=INK2, lw=0.7, ls="--")
    ax.scatter(m.ours_fat_pct, m.theirs_fat_pct, s=10, color=BLUE, edgecolor="white", lw=0.4, zorder=3)
    rho = spearmanr(m.ours_fat_pct, m.theirs_fat_pct).statistic
    ax.text(0.04, 0.96, f"{len(m)} MASH slides\nρ = {rho:.3f}\npixel Dice {m.pixel_dice.mean():.2f}",
            transform=ax.transAxes, va="top", fontsize=6)
    ax.set_xlim(0, 22); ax.set_ylim(0, 22)
    ax.set_xlabel("ours, macro fat % of tissue"); ax.set_ylabel("Liver-Quant, %")
    ax.grid(lw=0.4, color="#e6e5e1")
    letter(ax, "B", x=-0.22, y=1.04)
    # C: CCl4 slides, paired
    ax = fig.add_axes([0.42, yb, 0.24, hb])
    c = D_[D_.group == "CCl4"].sort_values("ours_fat_pct")
    for _, r_ in c.iterrows():
        ax.plot([0, 1], [r_.ours_fat_pct, r_.theirs_fat_pct], color="#cfcfca", lw=0.6, zorder=1)
    ax.scatter(np.zeros(len(c)), c.ours_fat_pct, s=10, color=BLUE, zorder=3)
    ax.scatter(np.ones(len(c)), c.theirs_fat_pct, s=10, color=ORANGE, zorder=3)
    for x_, col in ((0, "ours_fat_pct"), (1, "theirs_fat_pct")):
        ax.plot([x_ - 0.18, x_ + 0.18], [c[col].mean()] * 2, color=INK, lw=1.2, zorder=4)
        ax.text(x_ + 0.22, c[col].mean(), f"{c[col].mean():.2f}%", fontsize=6, va="center", color=INK2)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["ours", "Liver-Quant"]); ax.set_xlim(-0.4, 1.6)
    ax.set_ylabel("false fat on CCl$_4$ tissue, %")
    ax.text(0.5, 0.97, f"{len(c)} CCl$_4$ slides; Liver-Quant higher\non {(c.theirs_fat_pct > c.ours_fat_pct).sum()} of {len(c)}",
            transform=ax.transAxes, ha="center", va="top", fontsize=6)
    ax.set_ylim(0, max(1.4, c.theirs_fat_pct.max() * 1.25))
    ax.grid(axis="y", lw=0.4, color="#e6e5e1")
    letter(ax, "C", x=-0.30, y=1.04)
    # D: diet mice, both detectors
    ax = fig.add_axes([0.75, yb, 0.235, hb])
    dd = D_[D_.group == "diet"]
    for k_, (col, name, colr) in enumerate((("ours_fat_pct", "ours", BLUE), ("theirs_fat_pct", "Liver-Quant", ORANGE))):
        ch, na = dd[dd.diet == "chow"][col], dd[dd.diet == "NASH"][col]
        sp = np.sqrt((ch.var() + na.var()) / 2); dval = (na.mean() - ch.mean()) / sp
        x0 = k_ * 1.0
        ax.scatter(np.full(len(ch), x0 - 0.15), ch.clip(lower=0.02), s=12, facecolor="white", edgecolor=colr, lw=1.0, zorder=3)
        ax.scatter(np.full(len(na), x0 + 0.15), na, s=12, color=colr, zorder=3)
        ax.text(x0, 30, f"d = {dval:.1f}", ha="center", fontsize=6, color=INK)
    ax.set_yscale("log"); ax.set_ylim(0.02, 60)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xticks([0, 1]); ax.set_xticklabels(["ours", "Liver-Quant"]); ax.set_xlim(-0.5, 1.5)
    ax.set_ylabel("fat per mouse, % (log)")
    ax.scatter([], [], s=12, facecolor="white", edgecolor=INK2, label="chow"); ax.scatter([], [], s=12, color=INK2, label="NASH diet")
    ax.legend(loc="lower right", fontsize=6, frameon=False, handletextpad=0.2)
    ax.grid(axis="y", lw=0.4, color="#e6e5e1")
    letter(ax, "D", x=-0.28, y=1.04)
    print("MASH", len(m), "rho", round(rho, 3), "Dice", round(m.pixel_dice.mean(), 3), "| CCl4", len(c),
          round(c.ours_fat_pct.mean(), 3), round(c.theirs_fat_pct.mean(), 3))
    save(fig, "fig9_liverquant", dpi=600)


if __name__ == "__main__":
    main()
