"""Figure 6: the expert-in-the-loop machinery.

    .venv/bin/python figures/paper/make_fig6_review_loop.py

A  The review app (screenshot, reports/lab_meeting_2026-11-02/shots/app_main.png).
B  What the reviewers changed: objects BOTH readers flipped against the v4
   teacher on the 400 double-read REFERENCE tiles of round r1_model
   (outputs/hitl/corrector/taxonomy_reference.csv, `refeval taxonomy`),
   grouped into plain-language classes; the lighter part of each bar is the
   share touching the tile edge. Model reviewers (Claude vision), not ground truth.
C  Corrector flips propagated to tiles no reviewer saw: H&E | teacher label (v4)
   vs corrected label (v5) from outputs/dataset_v4_local and dataset_v5_corrected.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "figures" / "paper"))

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from PIL import Image

from style import (BLUE, DOUBLE, FAT, INK, INK2, MM, ORANGE, fig_letter, image_axes, save,
                   scalebar)

MPP = 0.4953

# ------------------------------------------------------------------ B data
tax = pd.read_csv(ROOT / "outputs/hitl/corrector/taxonomy_reference.csv")
tax["edge"] = tax["from"].str.contains(r"\[edge\]")
tax["cls"] = tax["from"].str.replace(" [edge]", "", regex=False)
tax["reason"] = tax["cls"].str.split(":").str[1]
tax["tclass"] = tax["cls"].str.split(":").str[0]


def plain(r) -> str | None:
    if r.to == "fat_macro":
        if r.tclass not in ("contested", "rejected"):
            return None
        return {"low_circularity": "Ragged outline", "low_solidity": "Ragged outline",
                "elongated": "Elongated (often cut by tile edge)",
                "minority_vote": "Split vote in the teacher ensemble",
                "part_outside_label": "Partly outside the label"}.get(r.reason)
    if r.tclass.startswith("macro"):
        return {"nonliver": "Not liver (lung)", "vessel": "Vessel or sinusoid lumen",
                "clearing": "Clearing / ballooning", "not_fat(mixed)": "Not fat (class disputed)",
                "artifact": "Artifact (tear, fold)"}.get(r.to)
    return None


tax["plain"] = [plain(r) for r in tax.itertuples()]
total = int(tax["n"].sum())
g = tax.dropna(subset=["plain"]).groupby(["plain", "to"]).apply(
    lambda d: pd.Series({"n": d["n"].sum(), "edge": d.loc[d.edge, "n"].sum()}),
    include_groups=False).reset_index()
g["dir"] = np.where(g["to"] == "fat_macro", "in", "out")
g = g.groupby(["plain", "dir"], as_index=False)[["n", "edge"]].sum()
g = pd.concat([g[g.dir == "in"].sort_values("n", ascending=False),
               g[g.dir == "out"].sort_values("n", ascending=False)])
n_in, n_out = int(tax.loc[tax.to == "fat_macro", "n"].sum()), int(tax.loc[tax.to != "fat_macro", "n"].sum())
left_out = total - int(g["n"].sum())

# ------------------------------------------------------------------ C data
EXAMPLES = [  # tile id, short label
    ("R25-264-1__tile_x019456_y032768", "Missed droplets added"),
    ("R25-223-16_HE__tile_x006144_y024064", "Lung alveoli removed"),
    ("R26-041-27__tile_x015872_y014848", "Portal-tract spaces removed"),
]


def load(tid):
    rgb = np.array(Image.open(ROOT / f"outputs/dataset_v5_corrected/images/{tid}.png").convert("RGB"))
    l4 = np.array(Image.open(ROOT / f"outputs/dataset_v4_local/labels/{tid}.png").convert("L")) > 0
    l5 = np.array(Image.open(ROOT / f"outputs/dataset_v5_corrected/labels/{tid}.png").convert("L")) > 0
    return rgb, l4, l5


def hexrgb(h):
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], np.float32)


def overlay(rgb, l4, l5):
    img = rgb.astype(np.float32)
    kept, added, removed = l4 & l5, l5 & ~l4, l4 & ~l5
    for m, col, a in ((kept, FAT, 0.45), (added, BLUE, 0.6)):
        img[m] = (1 - a) * img[m] + a * hexrgb(col)
    img = img.astype(np.uint8)
    for m, col in ((kept, FAT), (added, BLUE), (removed, ORANGE)):
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(img, cs, -1, tuple(int(v) for v in hexrgb(col)), 3)
    return img


# ------------------------------------------------------------------ figure
fig = plt.figure(figsize=(DOUBLE, 128 * MM))
top = fig.add_gridspec(1, 2, width_ratios=[1.12, 1], wspace=0.06,
                       left=0.0, right=0.985, top=0.985, bottom=0.47)
a = fig.add_subplot(top[0, 0])
b_gs = top[0, 1].subgridspec(1, 2, width_ratios=[0.78, 1], wspace=0.0)
b = fig.add_subplot(b_gs[0, 1])

# A
shot = np.array(Image.open(ROOT / "reports/lab_meeting_2026-11-02/shots/app_main.png").convert("RGB"))
shot = shot[:, 170:]  # drop the empty viewer margin left of the field
a.imshow(shot, interpolation="lanczos")
image_axes(a)
fig_letter(fig, "A", 0.0, 0.995)

# B
ys = np.arange(len(g))[::-1].astype(float)
ys[g["dir"].to_numpy() == "out"] -= 0.6  # a gap between the two directions
for y, r in zip(ys, g.itertuples()):
    col = BLUE if r.dir == "in" else ORANGE
    b.barh(y, r.n - r.edge, height=0.72, color=col, zorder=2)
    b.barh(y, r.edge, left=r.n - r.edge, height=0.72, color=col, alpha=0.4, zorder=2)
    b.text(r.n + 6, y, f"{int(r.n)}", va="center", fontsize=6, color=INK)
b.set_yticks(ys)
b.set_yticklabels(g["plain"], fontsize=6.3)
b.tick_params(axis="y", length=0)
b.set_xlim(0, g["n"].max() * 1.15)
b.xaxis.grid(True, zorder=0)
b.set_axisbelow(True)
b.set_xlabel("Objects flipped against the teacher by both readers")
yin, yout = ys[g["dir"].to_numpy() == "in"].max(), ys[g["dir"].to_numpy() == "out"].max()
b.text(-0.02, yin + 0.75, f"Teacher said no, readers said fat  ({n_in})", transform=b.get_yaxis_transform(),
       ha="right", va="center", fontsize=6.3, color=BLUE, fontweight="bold")
b.text(-0.02, yout + 0.75, f"Teacher said fat, readers said no  ({n_out})", transform=b.get_yaxis_transform(),
       ha="right", va="center", fontsize=6.3, color=ORANGE, fontweight="bold")
b.set_ylim(ys.min() - 0.6, yin + 1.3)
b.spines["left"].set_visible(False)
b.legend(handles=[Patch(color=INK2, label="interior"), Patch(color=INK2, alpha=0.4, label="touches tile edge")],
         loc="lower right", fontsize=6, handlelength=1.0)
fig_letter(fig, "B", 0.555, 0.995)

# C
bot = fig.add_gridspec(1, 6, wspace=0.03, left=0.0, right=0.985, top=0.33, bottom=0.085)
for k, (tid, lab) in enumerate(EXAMPLES):
    rgb, l4, l5 = load(tid)
    ax0, ax1 = fig.add_subplot(bot[0, 2 * k]), fig.add_subplot(bot[0, 2 * k + 1])
    ax0.imshow(rgb); image_axes(ax0)
    ax1.imshow(overlay(rgb, l4, l5)); image_axes(ax1)
    if k == 0:
        scalebar(ax0, 50, MPP, rgb.shape[1])
    p0, p1 = ax0.get_position(), ax1.get_position()
    fig.text((p0.x0 + p1.x1) / 2, p0.y1 + 0.008, f"{lab}:  fat {l4.mean() * 100:.1f}%  $\\rightarrow$  {l5.mean() * 100:.1f}%",
             ha="center", va="bottom", fontsize=6.5, color=INK)
fig_letter(fig, "C", 0.0, 0.395)
fig.legend(handles=[Patch(facecolor=FAT, alpha=0.6, edgecolor=FAT, label="teacher label kept"),
                    Patch(facecolor=BLUE, alpha=0.7, edgecolor=BLUE, label="added by the corrector"),
                    Patch(facecolor="none", edgecolor=ORANGE, lw=1.2, label="removed by the corrector")],
           loc="lower center", bbox_to_anchor=(0.5, 0.012), ncol=3, fontsize=6.3, handlelength=1.2)

save(fig, "fig6_review_loop")
print(g.to_string(), "\ntotal", total, "in", n_in, "out", n_out, "not shown", left_out)
for tid, _ in EXAMPLES:
    _, l4, l5 = load(tid)
    print(tid, f"{l4.mean():.4f} -> {l5.mean():.4f}")
