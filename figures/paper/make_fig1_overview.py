"""Figure 1: the pipeline, top to bottom.

Row 1, training without annotation: a whole slide, its tissue tiles, the rule-based
teacher's label on one tile, the U-Net student's mask, and the whole-slide census.
Row 2, the expert loop that refines the labels. Row 3, the three checks that need
no dense annotation. Images come from the shipped artifacts: the viewer's deep-zoom
pyramid for R25-264-1 (slide + student mask) and the grant panels (teacher label).
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import (BLUE, DOUBLE, FAT, GREY, INK, INK2, LIGHT, MM, ORANGE, save)

ROOT = Path(__file__).resolve().parents[2]
VS = ROOT / "share/viewer_site/R25-264-1"
PANELS = ROOT / "figures/panels"
APP = ROOT / "reports/lab_meeting_2026-11-02/shots/app_main.png"
FAT_RGB = np.array([0x22, 0xb0, 0x4b]) / 255


def stitch(kind, level, full=(35856, 40087), maxlevel=16, ts=512):
    """Assemble one deep-zoom level; tiles the exporter skipped (no tissue) are blank."""
    f = 2 ** (maxlevel - level)
    W, H = -(-full[0] // f), -(-full[1] // f)
    ch = 4 if kind == "overlay" else 3
    out = np.zeros((H, W, ch), np.uint8)
    if ch == 3:
        out[:] = 255
    d = VS / f"{kind}_files" / str(level)
    for p in d.iterdir():
        c, r = map(int, p.stem.split("_"))
        t = np.asarray(Image.open(p).convert("RGBA" if ch == 4 else "RGB"))
        out[r * ts:r * ts + t.shape[0], c * ts:c * ts + t.shape[1]] = t
    return out


def region(kind, level, c0, r0, nc, nr, ts=512):
    d = VS / f"{kind}_files" / str(level)
    ch = 4 if kind == "overlay" else 3
    out = np.zeros((nr * ts, nc * ts, ch), np.uint8)
    if ch == 3:
        out[:] = 255
    for r in range(r0, r0 + nr):
        for c in range(c0, c0 + nc):
            hits = list(d.glob(f"{c}_{r}.*"))
            if hits:
                t = np.asarray(Image.open(hits[0]).convert("RGBA" if ch == 4 else "RGB"))
                out[(r - r0) * ts:(r - r0) * ts + t.shape[0], (c - c0) * ts:(c - c0) * ts + t.shape[1]] = t
    return out


def composite(rgb, rgba, alpha=0.55):
    a = (rgba[..., 3:4] / 255.0) > 0.2
    base = rgb[..., :3] / 255.0
    return np.where(a, base * (1 - alpha) + FAT_RGB * alpha, base)


def crop_to_tissue(img, pad=20):
    sat = img.max(-1).astype(int) - img.min(-1).astype(int)
    ys, xs = np.where(sat > 25)
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad, img.shape[0])
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad, img.shape[1])
    return (y0, y1, x0, x1)


# ---------- images ----------
thumb = stitch("slide", 11)                       # 1/32 of level 0
ov11 = stitch("overlay", 11)
y0, y1, x0, x1 = crop_to_tissue(thumb)
side = max(y1 - y0, x1 - x0)
cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
y0, x0 = max(cy - side // 2, 0), max(cx - side // 2, 0)
thumb_c = thumb[y0:y0 + side, x0:x0 + side]
ov_c = ov11[y0:y0 + side, x0:x0 + side]

# tissue tiles: a 512 px level-0 tile is 16 px at level 11
sat = thumb_c.max(-1).astype(int) - thumb_c.min(-1).astype(int)
tissue = sat > 25
tile_px = 16
h, w = tissue.shape
fatpx = (ov_c[..., 3] > 50)
tiles = []          # (gx, gy, fat fraction of tissue)
for gy in range(0, h - tile_px + 1, tile_px):
    for gx in range(0, w - tile_px + 1, tile_px):
        t = tissue[gy:gy + tile_px, gx:gx + tile_px]
        if t.mean() > 0.5:
            f = fatpx[gy:gy + tile_px, gx:gx + tile_px][t].mean()
            tiles.append((gx, gy, f))

pl = np.asarray(Image.open(PANELS / "steatotic_severe_pseudolabel.png").convert("RGB"))

# student: a level-15 window (1024 px = 2048 px of level 0, about 1 mm) of the same slide
s15 = region("slide", 15, 12, 14, 2, 2)
o15 = region("overlay", 15, 12, 14, 2, 2)
student = composite(s15, o15, alpha=0.6)

app = np.asarray(Image.open(APP).convert("RGB"))

# ---------- canvas in mm ----------
Wmm, Hmm = 183, 112
fig = plt.figure(figsize=(DOUBLE, Hmm * MM))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, Wmm); ax.set_ylim(0, Hmm); ax.axis("off")


def img(arr, x, y, w, h, border=True, **kw):
    a = fig.add_axes([x / Wmm, y / Hmm, w / Wmm, h / Hmm])
    if arr is not None:
        a.imshow(arr, interpolation="lanczos", **kw)
    a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values():
        s.set_visible(border); s.set_linewidth(0.5); s.set_edgecolor(INK2)
    return a


def arrow(x0, y0, x1, y1, color=INK2, rad=0.0, lw=0.9):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7,
                                 lw=lw, color=color, connectionstyle=f"arc3,rad={rad}",
                                 shrinkA=0, shrinkB=0))


def box(x, y, w, h, title, body):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2",
                                lw=0.6, ec=INK2, fc="white"))
    ax.text(x + 2, y + h - 2.2, title, fontsize=6.8, fontweight="bold", color=INK,
            va="top", ha="left")
    ax.text(x + 2, y + h - 6.0, body, fontsize=6, color=INK2, va="top", ha="left",
            linespacing=1.3)


def band(y, text):
    ax.text(3, y, text, fontsize=7.5, fontweight="bold", color=INK, va="center", ha="left")
    ax.plot([3, Wmm - 3], [y - 2.4, y - 2.4], color=LIGHT, lw=0.6)


# ---------- row 1 ----------
band(Hmm - 3.0, "1  Training without manual annotation")
S = 28.5; gap = 8.0; X0 = 5.5; Y = 77.0
xs = [X0 + i * (S + gap) for i in range(5)]

img(thumb_c, xs[0], Y, S, S)
a = img(thumb_c, xs[1], Y, S, S)
for gx, gy, _ in tiles:
    a.add_patch(Rectangle((gx, gy), tile_px, tile_px, fill=False, lw=0.15, ec=BLUE, alpha=0.8))
a.set_xlim(0, w); a.set_ylim(h, 0)
img(pl, xs[2], Y, S, S)
img(student, xs[3], Y, S, S)
a = img(np.full((h, w, 3), 255, np.uint8), xs[4], Y, S, S)
cmap = plt.get_cmap("Greens")
vmax = 0.35
for gx, gy, f in tiles:
    a.add_patch(Rectangle((gx, gy), tile_px, tile_px, lw=0, fc=cmap(0.12 + 0.88 * min(f / vmax, 1))))
a.set_xlim(0, w); a.set_ylim(h, 0)
# tiny colour key
kx, ky = xs[4] + 3.0, Y - 14.2
for k in range(40):
    ax.add_patch(Rectangle((kx + k * 0.3, ky), 0.3, 1.5, lw=0, fc=cmap(0.12 + 0.88 * k / 39)))
ax.text(kx - 1.0, ky + 0.75, "0", fontsize=5.5, color=INK2, ha="right", va="center")
ax.text(kx + 12.8, ky + 0.75, "≥35% fat", fontsize=5.5, color=INK2, ha="left", va="center")

for i in range(4):
    arrow(xs[i] + S + 1.2, Y + S / 2, xs[i + 1] - 1.2, Y + S / 2)

labels = [
    ("Whole-slide H&E", "259 slides, 9 staining runs\n20×, 0.495 µm/px"),
    ("Tissue tiles", "Otsu on saturation;\n512 px level-0 tiles"),
    ("Rule-based teacher", "white-region segmentation,\nshape filters in µm²,\n9-member ensemble"),
    ("U-Net student", "trained on teacher labels;\n8 leave-one-batch-out folds"),
    ("Whole-slide census", "every tissue tile at native\nresolution; fat % per tile"),
]
for x, (t, b) in zip(xs, labels):
    ax.text(x, Y - 2.0, t, fontsize=6.8, fontweight="bold", color=INK, va="top")
    ax.text(x, Y - 5.6, b, fontsize=6, color=INK2, va="top", linespacing=1.3)

# ---------- row 2 ----------
band(58.0, "2  Expert in the loop")
Hbox = 17.0
app_w = 44.0; app_h = app_w * app.shape[0] / app.shape[1]
app_top = 53.0
img(app, 5.5, app_top - app_h, app_w, app_h)
Ybox = app_top - app_h / 2 - Hbox / 2
ax.text(5.5, app_top - app_h - 1.2,
        "Review app: fields picked where the student is\nuncertain or disagrees with the teacher; 2.5–4 min each",
        fontsize=6, color=INK2, va="top", linespacing=1.25)

bw = 35.0; g2 = 7.0
bx = [5.5 + app_w + g2 + i * (bw + g2) for i in range(3)]
box(bx[0], Ybox, bw, Hbox, "Corrections",
    "the pathologist re-classes the\nteacher's outlines, paints what\nnone cover, makes field calls")
box(bx[1], Ybox, bw, Hbox, "Corrector",
    "learns which teacher calls the\nreviewer overturns; carries that\nto every unreviewed tile")
box(bx[2], Ybox, bw, Hbox, "Relabel and retrain",
    "corrected labels replace the\nteacher's; students retrained\nfold by fold, then re-graded")
arrow(5.5 + app_w + 1.2, Ybox + Hbox / 2, bx[0] - 1.2, Ybox + Hbox / 2)
arrow(bx[0] + bw + 1.2, Ybox + Hbox / 2, bx[1] - 1.2, Ybox + Hbox / 2)
arrow(bx[1] + bw + 1.2, Ybox + Hbox / 2, bx[2] - 1.2, Ybox + Hbox / 2)
# relabelled data goes back to the student
sx = xs[3] + S / 2
ax.add_patch(FancyArrowPatch((bx[2] + bw * 0.35, Ybox + Hbox + 0.8), (sx + 2, Y - 13.0),
                             arrowstyle="-|>", mutation_scale=7, lw=1.0, color=BLUE,
                             connectionstyle="arc3,rad=-0.2", shrinkA=0, shrinkB=0))
ax.text(bx[2] + bw * 0.35 + 4.5, Ybox + Hbox + 6.0, "new labels", fontsize=6, color=BLUE,
        va="center", ha="left")

# ---------- row 3 ----------
band(16.5, "3  Checks that need no dense annotation")
cw = (Wmm - 11 - 2 * 4) / 3
checks = [
    (ORANGE, "Fat-free negative control", "CCl$_4$ fibrosis model, 37 slides:\nany fat called is a false positive"),
    (BLUE, "Held-out diet cohort", "R22-354, 4 chow vs 4 NASH-diet mice;\nnever trained on, unseen staining run"),
    (GREY, "Held-back reference fields", "graded by the pathologist; never\ntrained on in any fold or round"),
]
for i, (c, t, b) in enumerate(checks):
    x = 5.5 + i * (cw + 4)
    ax.add_patch(Rectangle((x, 1.5), 1.1, 10.0, color=c, lw=0))
    ax.text(x + 2.8, 10.4, t, fontsize=6.8, fontweight="bold", color=INK, va="center")
    ax.text(x + 2.8, 5.2, b, fontsize=6, color=INK2, va="center", linespacing=1.3)

save(fig, "fig1_overview", dpi=400)
