"""Figure 6: the web application.

a  how the two pages, their server, the stored files and the analysis connect
b  the review page on a real field, with the pathologist's saved corrections
c  the same field's label before and after the correction
d  the slide page: whole slide, fat share and fat map
e  one field of that slide, fat overlay on and off

Screenshots are in assets_fig6/ (taken by assets_fig6/capture.mjs, see there).
    .venv/bin/python figures/nature/make_fig6.py
"""
import json

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, Rectangle

from nstyle import (DATA, DOUBLE, HERE, INK, MID, MM, MPP, PALE, ROOT, RULE, UNET, axes_mm,
                    image_axes, panel, save, scalebar)

A = HERE / "assets_fig6"
H = 169.8
TILE = "R25-345-11__tile_x023552_y025088"     # field 15 of round 1, used for training
PX = 0.14                                     # mm per screen pixel, every screenshot
FAT = "#ffd400"                               # outline colour of the review page

fig = plt.figure(figsize=(DOUBLE, H * MM))
rgb = lambda p: cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)


def shot(name, x, y, crop=None, frame=True):
    """A screenshot at PX mm per screen pixel; crop = (x, y, w, h) in screen pixels."""
    im = rgb(A / name)
    if crop:
        cx, cy, cw, ch = (int(round(v * 4)) for v in crop)      # captured at 4x
        im = im[cy:cy + ch, cx:cx + cw]
    h, w = im.shape[0] / 4, im.shape[1] / 4
    ax = axes_mm(fig, x, y, w * PX, h * PX)
    ax.imshow(im, extent=(0, w, h, 0), interpolation="lanczos", aspect="auto")
    image_axes(ax)
    if frame:
        ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, fc="none", ec=RULE, lw=0.5, clip_on=False))
    return ax, w * PX, h * PX


# ---------------------------------------------------------------- a, architecture
AH = 38
d = axes_mm(fig, 0, 0, 183, AH + 1); d.set_xlim(0, 183); d.set_ylim(AH + 1, 0); d.axis("off")
panel(fig, "a", 0, 0)
BW, XS = 35.6, (3.6, 51.2, 99.1, 147.05)
for x, t in zip(XS, ("Browser", "Web server", "Files", "Analysis")):
    d.text(x, 1.5, t, fontsize=6.5, fontweight="bold", va="center")


def box(col, y, h, title, *lines, fc="white"):
    x = XS[col]
    d.add_patch(Rectangle((x, y), BW, h, fc=fc, ec=INK, lw=0.5))
    n = 1 + len(lines); step = 2.55; y0 = y + h / 2 - (n - 1) * step / 2
    d.text(x + 1.6, y0, title, fontsize=6.5, va="center")
    for i, s in enumerate(lines):
        d.text(x + 1.6, y0 + (i + 1) * step, s, fontsize=5.5, va="center", color=MID)


def arrow(p, q, label=None, dy=-1.0, two=False):
    d.add_patch(FancyArrowPatch(p, q, arrowstyle="<|-|>" if two else "-|>", mutation_scale=4.5, lw=0.6, color=INK,
                                shrinkA=0, shrinkB=0))
    if label:
        d.text((p[0] + q[0]) / 2, p[1] + dy, label, fontsize=5.5, ha="center",
               va="bottom" if dy < 0 else "top", color=INK, linespacing=1.0)


BH = 6.3; R = [4.4 + i * (BH + 2.6) for i in range(4)]     # four rows
tall = R[1] + BH - R[0]; tall2 = R[3] + BH - R[2]
box(0, R[0], tall, "Review page", "outlines to accept, reclass", "or draw, one field at a time", fc=PALE)
box(0, R[2], tall2, "Slide page", "pan, zoom, steatosis overlay,", "steatosis area and map", fc=PALE)
box(1, R[0], tall, "Review server", "checks and appends records;", "or a static host, records", "downloaded at the end")
box(1, R[2], tall2, "Tile server", "cuts image tiles on request;", "or a static host, tiles", "exported beforehand")
box(2, R[0], BH, "Review package", "images, program's outlines")
box(2, R[1], BH, "Correction records", "one line of JSON per field")
box(2, R[2], BH, "Whole-slide images", "0.495 µm per pixel")
box(2, R[3], BH, "Steatosis masks, summaries", "PNG, CSV and JSON")
box(3, R[0], BH, "Field selection", "by disagreement, plus a random part")
box(3, R[1], BH, "Label update, retraining", "U-Net on corrected labels")
box(3, R[2], tall2, "Whole-slide prediction", "U-Net on every tissue tile,", "full resolution, GPU cluster")
r = [x + BW for x in XS]; mid = [y + BH / 2 for y in R]
arrow((XS[1], mid[0]), (r[0], mid[0]), "fields"); arrow((r[0], mid[1]), (XS[1], mid[1]), "corrections")
arrow((XS[1], (mid[2] + mid[3]) / 2), (r[0], (mid[2] + mid[3]) / 2), "tiles,\nsummary")
arrow((XS[2], mid[0]), (r[1], mid[0])); arrow((r[1], mid[1]), (XS[2], mid[1]), two=True)
arrow((XS[2], mid[2]), (r[1], mid[2])); arrow((XS[2], mid[3]), (r[1], mid[3]))
arrow((XS[3], mid[0]), (r[2], mid[0])); arrow((r[2], mid[1]), (XS[3], mid[1]))
arrow((r[2], mid[2]), (XS[3], mid[2])); arrow((XS[3], mid[3]), (r[2], mid[3]))
cx = XS[3] + BW / 2
arrow((cx, R[1]), (cx, R[0] + BH)); arrow((cx, R[1] + BH), (cx, R[2]))

# ---------------------------------------------------------------- b, review page
YB = 41.8
panel(fig, "b", 0, YB - 1)
ax, w, h = shot("review.png", 3.5, YB, frame=False)
c = axes_mm(fig, 3.5 + w, YB, 36, h); c.set_xlim(0, 36); c.set_ylim(h, 0); c.axis("off")
for y, t in ((3.2, "Progress; each field\nis saved when finished"),
             (15, "Every outline has a\nclass, set by click\nor number key"),
             (52.6, "Lipid droplets with no\noutline can be drawn by hand")):
    c.plot([0.6, 3.0], [y, y], color=INK, lw=0.5)
    c.text(3.8, y, t, fontsize=6, va="center", linespacing=1.15)

# ---------------------------------------------------------------- c, label before and after
SH = 26.6; y0c = 72                           # panel height in mm, first row of the crop
SQ = SH * 512 / (512 - y0c); XC = 182.7 - SQ
panel(fig, "c", XC - 4.2, YB - 1)
he = rgb(ROOT / "outputs/dataset_v4_local/images" / f"{TILE}.png")
labels = {"Before": "outputs/dataset_v4_local", "After": "outputs/hitl/refined/r1_path"}
rows = []
for i, (head, root) in enumerate(labels.items()):
    m = cv2.imread(str(ROOT / root / "labels" / f"{TILE}.png"), 0) > 127
    y = YB + h - SH - (1 - i) * (SH + 3.6)
    ax = axes_mm(fig, XC, y, SQ, SH)
    ax.imshow(he, interpolation="lanczos"); ax.contour(m, [0.5], colors=[FAT], linewidths=0.6)
    ax.set_xlim(-0.5, 511.5); ax.set_ylim(511.5, y0c - 0.5); image_axes(ax)
    d2 = 100 * m.mean(); rows.append((head.lower(), int(m.sum()), m.size, round(d2, 2)))
    ax.text(0, 1.025, head, transform=ax.transAxes, va="bottom")
    ax.text(1, 1.025, f"{d2:.1f}% steatosis", transform=ax.transAxes, va="bottom", ha="right")
    if i:
        scalebar(ax, 50, 512, color="white")
DATA.mkdir(exist_ok=True)
pd.DataFrame(rows, columns=["label", "fat_px", "field_px", "fat_percent_of_field"]).to_csv(DATA / "source_fig6_c.csv", index=False)

# ---------------------------------------------------------------- d, slide page
YD = H - 0.3 - 443 * PX
panel(fig, "d", 0, YD - 1)
v = json.loads((A / "viewer.json").read_text())
ax, w, h = shot("viewer_map.png", 3.5, YD)
x0, y0, W0, _ = v["map"]["level0"]; k = 380 / W0                  # screen px per slide px
zx, zy, zw, zh = v["zoom"]["level0"]
ax.add_patch(Rectangle(((zx - x0) * k, (zy - y0) * k), zw * k, zh * k, fc="none", ec=INK, lw=0.7))
L = 2000 / MPP * k; ax.plot([16, 16 + L], [424, 424], color=INK, lw=1.5, solid_capstyle="butt")
XM = 3.5 + w + 1.0
shot("card_pct.png", XM, YD, crop=(4, 9, 355, 79))
shot("card_where.png", XM, YD + (443 - 354) * PX, crop=(4, 12, 355, 354))

# ---------------------------------------------------------------- e, one field
XE = 182.7 - 2 * 250 * PX - 1.0
panel(fig, "e", XE - 2.9, YD - 1)
for i, n in enumerate(("viewer_on.png", "viewer_off.png")):
    ax, w, _ = shot(n, XE + i * (250 * PX + 1.0), YD, frame=False)
    if i:
        L = 50 / MPP * 250 / zw; ax.plot([238 - L, 238], [431, 431], color=INK, lw=1.5, solid_capstyle="butt")

s = json.loads((ROOT / "outputs/viewer_final/R22-354_23_ACLY656 NASH4/meta.json").read_text())
pd.DataFrame([(round(s["fat_percent"], 3), s["fat_px"], s["tissue_px"], s["tissue_mm2"], s["tiles"],
               s["distribution"]["tile_fat_percent"]["p10"], s["distribution"]["tile_fat_percent"]["p90"])],
             columns=["fat_percent_of_tissue", "fat_px", "tissue_px", "tissue_mm2", "tiles", "tile_fat_p10", "tile_fat_p90"]
             ).to_csv(DATA / "source_fig6_d.csv", index=False)
print(rows, zw * MPP, zh * MPP)
save(fig, "fig6")
