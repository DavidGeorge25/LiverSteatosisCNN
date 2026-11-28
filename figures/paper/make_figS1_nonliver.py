"""Supplementary Figure S1: the non-liver (lung) tile filter.

    .venv/bin/python figures/paper/make_figS1_nonliver.py

A  Every slide's macro-fat fraction over all tissue tiles and over the tiles
   the filter keeps, 259 slides in 9 staining batches
   (outputs/hitl/nonliver/cohort_corrected.csv; survey detector on every
   tissue tile, logistic image-only filter at t = 0.658).
B  One 2025-07-09 slide (R25-223-9) tile by tile: teacher macro fat per tile,
   and the tiles the filter flags (outputs/hitl/nonliver/wholeslide/R25-223-9_HE).
C  Tiles from the same slide: flagged (lung) and kept (liver).
'Non-liver' is a model-reviewed call, not a pathologist's.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "figures" / "paper"))

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from PIL import Image

from style import (BLUE, DOUBLE, INK, INK2, LIGHT, MM, ORANGE, fig_letter, image_axes, save,
                   scalebar)

NL = ROOT / "outputs" / "hitl" / "nonliver"
MPP = 0.4953
BATCHES = [  # repo batch name -> label (date, accession)
    ("2025-03-07_Jaya HE", "2025-03-07\nR25-079"),
    ("2025-03-28_Celina 656D H&E", "2025-03-28\nR22-354"),
    ("2025-04-29HE", "2025-04-29\nR25-151"),
    ("2025-07-09_Evelyn_HE", "2025-07-09\nR25-223"),
    ("2025-08-25HE", "2025-08-25\nR25-264"),
    ("2025-09-24HE", "2025-09-24\nR22-063"),
    ("2025-11-14HE", "2025-11-14\nR25-345"),
    ("P273-2026-02-13_Christina HE", "2026-02-13\nR26-041"),
    ("2026-04-20_CCl4_HE", "2026-04-20\nR26-122 (CCl$_4$)"),
]

c = pd.read_csv(NL / "cohort_corrected.csv")
c = c[c["run"] == True]  # noqa: E712  (R26-122-14 is the truncated file)

SLIDE = "R25-223-9_HE"
t = pd.read_csv(NL / "wholeslide" / SLIDE / "nonliver_tiles.csv",
                usecols=["id", "tile_x", "tile_y", "tile_size", "macro_fat_fraction", "p_nonliver", "flagged"])
srow = c.set_index("slide").loc[SLIDE]

fig = plt.figure(figsize=(DOUBLE, 140 * MM))

# A ------------------------------------------------------------------
a = fig.add_axes([0.065, 0.585, 0.93, 0.36])
fwd, inv = (lambda v: np.sqrt(np.clip(v, 0, None))), (lambda v: np.square(v))
a.set_yscale("function", functions=(fwd, inv))
rng = np.random.default_rng(0)
for i, (bn, lab) in enumerate(BATCHES):
    d = c[c.batch == bn]
    jit = rng.uniform(-0.06, 0.06, len(d))
    x0, x1 = i - 0.17 + jit, i + 0.17 + jit
    for xa, xb, ya, yb in zip(x0, x1, d.fat_all_pct, d.fat_kept_pct):
        a.plot([xa, xb], [ya, yb], color=LIGHT, lw=0.5, zorder=1)
    a.scatter(x0, d.fat_all_pct, s=7, color=BLUE, edgecolor="white", lw=0.3, zorder=2)
    a.scatter(x1, d.fat_kept_pct, s=7, color=ORANGE, edgecolor="white", lw=0.3, zorder=2)
    m0, m1 = d.fat_all_pct.mean(), d.fat_kept_pct.mean()
    a.plot([i - 0.3, i - 0.04], [m0, m0], color=BLUE, lw=1.4, zorder=3)
    a.plot([i + 0.04, i + 0.3], [m1, m1], color=ORANGE, lw=1.4, zorder=3)
    flagged = d.n_flagged.sum() / d.n_tiles.sum()
    a.text(i, 19.0, f"{flagged * 100:.2g}% flagged\n{m0:.2f} $\\rightarrow$ {m1:.2f}%",
           ha="center", va="bottom", fontsize=5.6, color=INK if bn.startswith("2025-07-09") else INK2,
           fontweight="bold" if bn.startswith("2025-07-09") else "normal")
a.set_xticks(range(len(BATCHES)))
a.set_xticklabels([f"{l}\nn = {(c.batch == bn).sum()}" for bn, l in BATCHES], fontsize=6)
a.tick_params(axis="x", length=0)
a.set_xlim(-0.55, len(BATCHES) - 0.45)
a.set_ylim(0, 18)
a.set_yticks([0, 0.25, 1, 2, 4, 8, 16])
a.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
a.yaxis.grid(True, zorder=0)
a.set_axisbelow(True)
a.set_ylabel("Macro fat, % of tissue (square-root scale)")
a.scatter([], [], s=9, color=BLUE, label="all tissue tiles")
a.scatter([], [], s=9, color=ORANGE, label="flagged tiles removed")
a.plot([], [], color=INK2, lw=1.4, label="batch mean")
a.legend(loc="upper left", bbox_to_anchor=(0.0, -0.17), ncol=3, fontsize=6)
fig_letter(fig, "A", 0.0, 0.995)

# B ------------------------------------------------------------------
ts = int(t.tile_size.iloc[0])
gx, gy = (t.tile_x // ts).astype(int), (t.tile_y // ts).astype(int)
gx, gy = gx - gx.min(), gy - gy.min()
H, W = gy.max() + 1, gx.max() + 1
fat = np.full((H, W), np.nan)
flag = np.full((H, W), np.nan)
fat[gy, gx] = t.macro_fat_fraction * 100
flag[gy, gx] = t.flagged.astype(float)
blues = LinearSegmentedColormap.from_list("b", ["#e8f1fc", "#86b6ef", BLUE, "#104281"])
blues.set_bad("white")
fl = ListedColormap(["#dcdcd7", ORANGE]); fl.set_bad("white")
ext = [0, W * ts * MPP / 1000, H * ts * MPP / 1000, 0]  # mm
b1 = fig.add_axes([0.0, 0.07, 0.29, 0.40])
b2 = fig.add_axes([0.295, 0.07, 0.29, 0.40])
im = b1.imshow(fat, cmap=blues, vmin=0, vmax=8, interpolation="nearest", extent=ext)
b2.imshow(flag, cmap=fl, vmin=0, vmax=1, interpolation="nearest", extent=ext)
for ax in (b1, b2):
    image_axes(ax)
    for s in ax.spines.values():
        s.set_visible(False)
b1.set_title("Detector macro fat per 512 px tile", fontsize=6.5, pad=3)
b2.set_title(f"Flagged non-liver ({int(t.flagged.sum())} of {len(t):,} tiles)", fontsize=6.5, pad=3)
b1.plot([ext[1] * 0.06, ext[1] * 0.06 + 2], [ext[2] * 0.96] * 2, color=INK, lw=1.5)
b1.text(ext[1] * 0.06 + 1, ext[2] * 0.94, "2 mm", ha="center", va="bottom", fontsize=5.8)
cax = fig.add_axes([0.03, 0.045, 0.2, 0.012])
cb = fig.colorbar(im, cax=cax, orientation="horizontal", extend="max")
cb.set_label("macro fat, % of tile", fontsize=5.8, labelpad=1)
cb.ax.tick_params(labelsize=5.6, length=1.5)
cb.outline.set_linewidth(0.4)
b2.text(0.5, -0.05, f"Slide fat {srow.fat_all_pct:.2f}% $\\rightarrow$ {srow.fat_kept_pct:.2f}% with flagged tiles removed",
        transform=b2.transAxes, ha="center", va="top", fontsize=6)
fig_letter(fig, "B", 0.0, 0.5)

# C ------------------------------------------------------------------
imgs = {p.stem for p in (ROOT / "outputs/dataset_v5_corrected/images").glob(f"{SLIDE}__*.png")}
have = t[t.id.isin(imgs)]
lung = have[have.flagged].sort_values("p_nonliver", ascending=False).head(3)
liver = have[(~have.flagged) & (have.p_nonliver < 0.01)].sort_values("macro_fat_fraction", ascending=False).head(1)
picks = [(r, "flagged: lung") for r in lung.itertuples()] + [(r, "kept: liver") for r in liver.itertuples()]
pos = [(0.635, 0.262), (0.82, 0.262), (0.635, 0.012), (0.82, 0.012)]
for (r, lab), (x, y) in zip(picks, pos):
    ax = fig.add_axes([x, y, 0.165, 0.165 * DOUBLE / (140 * MM)])
    rgb = np.array(Image.open(ROOT / f"outputs/dataset_v5_corrected/images/{r.id}.png").convert("RGB"))
    ax.imshow(rgb)
    image_axes(ax)
    for s in ax.spines.values():
        s.set_edgecolor(ORANGE if r.flagged else INK2); s.set_linewidth(1.2 if r.flagged else 0.5)
    ax.set_title(f"{lab}, p = {r.p_nonliver:.2f}, fat {r.macro_fat_fraction * 100:.1f}%", fontsize=5.6, pad=2)
    if lab.startswith("kept"):
        scalebar(ax, 50, MPP, rgb.shape[1])
fig_letter(fig, "C", 0.6, 0.5)

save(fig, "figS1_nonliver")
ev = c[c.batch == "2025-07-09_Evelyn_HE"]
oth = c[c.batch != "2025-07-09_Evelyn_HE"]
print("Evelyn mean", ev.fat_all_pct.mean(), "->", ev.fat_kept_pct.mean(), "flagged", ev.n_flagged.sum() / ev.n_tiles.sum())
print("others flagged", oth.n_flagged.sum() / oth.n_tiles.sum(), "max |delta| pp", oth.delta_pp.abs().max(),
      "n changed >0.1pp", (oth.delta_pp.abs() > 0.1).sum(), "all slides changed>0.1", (c.delta_pp.abs() > 0.1).sum())
print("slide", SLIDE, srow.fat_all_pct, srow.fat_kept_pct, int(t.flagged.sum()), len(t))
print([(r.id, round(r.p_nonliver, 3), lab) for r, lab in picks])
