"""Talk figure, 2400 x 1350 px: the pipeline (A) and the model against the pathologist (B).

Built for a recorded talk: every label at 28 px or more, no slide IDs or file names
in the image, one accent colour.

A  a real slide (R25-264-1, MASH) from the viewer pyramid in share/viewer_site, its
   tissue tiles, a rule-based pseudo-label (figures/panels, recoloured), and the
   student's fat mask on a ~0.5 mm window of the same slide. Only steatosis has a
   trained, graded output; ballooning and lobular inflammation are drawn as in
   development, because they are (rule-based candidate stages, no pathologist grades).
B  steatosis grade (NASH-CRN cut-offs 5 / 33 / 66% fat) of the pathologist's 36
   held-back reference fields against the final-recipe student (r8, seed 0), each
   field predicted by the fold that held its staining batch out
   (outputs/hitl/floorcal_fir3/r8.pkl, output >= 0.5, components < 150 px dropped).

    .venv/bin/python figures/paper/make_talk_pipeline_figure.py [out.png]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle, Polygon
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parents[2]
VS = ROOT / "share/viewer_site/R25-264-1"
PANELS = ROOT / "figures/panels"
F3 = ROOT / "outputs/hitl/floorcal_fir3"
OUT = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else Path("~/Downloads/mash_cnn_figure.png").expanduser()

W, H = 2400, 1350
INK, INK2, MUTED, LINE = "#2b2b2b", "#555555", "#9a9a9a", "#cfcfcf"
ACC = "#2a78d6"
ACC_RGB = np.array([0x2a, 0x78, 0xd6]) / 255
plt.rcParams.update({"font.family": "Helvetica", "text.color": INK})


# ---------- images ----------
def stitch(kind, level, full=(35856, 40087), maxlevel=16, ts=512):
    f = 2 ** (maxlevel - level)
    w, h = -(-full[0] // f), -(-full[1] // f)
    ch = 4 if kind == "overlay" else 3
    out = np.zeros((h, w, ch), np.uint8)
    if ch == 3:
        out[:] = 255
    for p in (VS / f"{kind}_files" / str(level)).iterdir():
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


def tint(rgb, mask, alpha=0.55):
    base = rgb[..., :3] / 255.0
    return np.where(mask[..., None], base * (1 - alpha) + ACC_RGB * alpha, base)


thumb = stitch("slide", 11)
sat = thumb.max(-1).astype(int) - thumb.min(-1).astype(int)
ys, xs = np.where(sat > 25)
y0, y1, x0, x1 = ys.min() - 20, ys.max() + 20, xs.min() - 20, xs.max() + 20
side = max(y1 - y0, x1 - x0)
cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
y0, x0 = max(cy - side // 2, 0), max(cx - side // 2, 0)
thumb = thumb[y0:y0 + side, x0:x0 + side].copy()
tissue = (thumb.max(-1).astype(int) - thumb.min(-1).astype(int)) > 25
from scipy import ndimage as ndi
body = ndi.binary_dilation(ndi.binary_fill_holes(ndi.binary_closing(tissue, iterations=3)), iterations=2)
keep = ndi.label(body)[0]
body = keep == (np.bincount(keep.ravel())[1:].argmax() + 1)   # the section, not dust on the glass
thumb[~body] = 255

# pseudo-label: the panel's label pixels are where it differs from its H&E, recoloured
he = np.asarray(Image.open(PANELS / "steatotic_severe_HE.png").convert("RGB")).astype(int)
pl = np.asarray(Image.open(PANELS / "steatotic_severe_pseudolabel.png").convert("RGB")).astype(int)
plmask = np.abs(pl - he).sum(-1) > 30
pseudo = tint(he.astype(np.uint8), plmask, alpha=0.6)

# student output: a level-15 window (512 px = 1024 px of level 0, ~0.5 mm)
s15 = region("slide", 15, 12, 14, 1, 1)
o15 = region("overlay", 15, 12, 14, 1, 1)
student = tint(s15, o15[..., 3] > 50 if o15.shape[-1] == 4 else o15[..., 0] > 0, alpha=0.6)[128:384, 128:384]

# ---------- B data ----------
e = pd.read_pickle(F3 / "r8.pkl")
e = e[e.set == "expert"]
her = 100 * e.ref_px / e.tissue_px
pred = 100 * e["fat_0.5_150"] / e.tissue_px
gh, gp = np.digitize(her, [5, 33, 66]), np.digitize(pred, [5, 33, 66])
n = len(e)
agree = int((gh == gp).sum())
kappa = cohen_kappa_score(gh, gp)
G = max(gh.max(), gp.max()) + 1          # grades present (no grade-3 field in this set)
cm = np.zeros((G, G), int)
for a, b in zip(gh, gp):
    cm[a, b] += 1
print(f"B: {n} fields, {agree} same grade ({100 * agree / n:.1f}%), kappa {kappa:.3f}\n{cm}")

# ---------- canvas: 1 data unit = 1 px, origin top-left ----------
fig = plt.figure(figsize=(W / 72, H / 72), dpi=72)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
fig.patch.set_facecolor("white")


def image(arr, x, y, w, h, border=LINE):
    a = fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])
    a.imshow(arr, interpolation="lanczos")
    a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values():
        s.set_edgecolor(border); s.set_linewidth(2)
    return a


def arrow(x0, y0, x1, y1, color=INK2):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=40,
                                 lw=4, color=color, shrinkA=0, shrinkB=0))


def label(x, y, s, size=32, color=INK, weight="normal", ha="center", va="top"):
    ax.text(x, y, s, fontsize=size, color=color, fontweight=weight, ha=ha, va=va, linespacing=1.2)


# ---- A ----
label(40, 28, "A", size=56, weight="bold", ha="left")
top, S = 110, 380            # image row top, image size
# 1. whole slide
image(thumb, 90, top, S, S)
label(90 + S / 2, top + S + 22, "H&E whole slide")
arrow(90 + S + 18, top + S / 2, 90 + S + 88, top + S / 2)
# 2. tiles
xt = 90 + S + 106
a = image(thumb, xt, top, S, S)
step = 16                     # a 512 px level-0 tile is 16 px at level 11
for gy in range(0, thumb.shape[0] - step + 1, step):
    for gx in range(0, thumb.shape[1] - step + 1, step):
        if tissue[gy:gy + step, gx:gx + step].mean() > 0.5:
            a.add_patch(Rectangle((gx - 0.5, gy - 0.5), step, step, fill=False, lw=0.6, ec=INK2))
label(xt + S / 2, top + S + 22, "Cut into tiles")
arrow(xt + S + 18, top + S / 2, xt + S + 88, top + S / 2)
# 3. CNN on pseudo-labels: label tile above a U-Net glyph
xc = xt + S + 106
cw = 430
image(pseudo, xc + (cw - 230) / 2, top, 230, 230)
label(xc + cw / 2, top + 236, "rule-based pseudo-label", size=28, color=INK2)
ux, uy, uw, uh = xc + 25, top + 290, cw - 50, 92
ax.add_patch(Polygon([(ux, uy), (ux + uw * 0.42, uy + uh * 0.32), (ux + uw * 0.42, uy + uh * 0.68),
                      (ux, uy + uh)], closed=True, fc=ACC, ec="none", alpha=0.9))
ax.add_patch(Polygon([(ux + uw, uy), (ux + uw * 0.58, uy + uh * 0.32), (ux + uw * 0.58, uy + uh * 0.68),
                      (ux + uw, uy + uh)], closed=True, fc=ACC, ec="none", alpha=0.9))
ax.add_patch(Rectangle((ux + uw * 0.42, uy + uh * 0.32), uw * 0.16, uh * 0.36, fc=ACC, ec="none", alpha=0.9))
label(xc + cw / 2, top + S + 22, "CNN trained on pseudo-labels\n(no hand annotation)")
# 4. three outputs: only steatosis comes out of the trained CNN today
xo = xc + cw + 150
ow = W - 60 - xo
heights, gap = [176, 92, 92], 20
oy = top + (S - (sum(heights) + 2 * gap)) / 2 - 10
rows = [("Steatosis", "graded", True), ("Ballooning", "in development", False),
        ("Lobular inflammation", "in development", False)]
y = oy
for (name, status, live), oh in zip(rows, heights):
    ax.add_patch(FancyBboxPatch((xo, y), ow, oh, boxstyle="round,pad=0,rounding_size=14",
                                fc="#eaf2fc" if live else "white", ec=ACC if live else MUTED,
                                lw=3, ls="-" if live else (0, (6, 5))))
    ax.add_patch(FancyArrowPatch((xc + cw + 18, top + S / 2), (xo - 10, y + oh / 2),
                                 arrowstyle="-|>", mutation_scale=36, lw=4 if live else 3,
                                 color=ACC if live else MUTED, ls="-" if live else (0, (5, 5)),
                                 shrinkA=0, shrinkB=0))
    if live:
        image(student, xo + 14, y + 14, oh - 28, oh - 28, border=ACC)
        label(xo + oh + 4, y + oh / 2 - 6, name, size=38, weight="bold", ha="left", va="bottom")
        label(xo + oh + 4, y + oh / 2 + 6, status, size=30, color=ACC, ha="left")
    else:
        label(xo + 24, y + 12, name, size=32, color=MUTED, weight="bold", ha="left")
        label(xo + 24, y + 54, status, size=28, color=MUTED, ha="left")
    y += oh + gap

# ---- B ----
yb = 700
ax.plot([40, W - 40], [yb - 30, yb - 30], color=LINE, lw=2)
label(40, yb - 6, "B", size=56, weight="bold", ha="left")
label(140, yb + 2, "Steatosis grade: model vs pathologist, on fields the model never trained on",
      size=36, weight="bold", ha="left")
cs = 150                      # cell size
mx, my = 470, yb + 150        # matrix top-left
for i in range(G):
    for j in range(G):
        v = cm[i, j]
        diag = i == j
        fc = ACC if (diag and v) else ("#d6e4f5" if v else "#f2f2f2")
        ax.add_patch(Rectangle((mx + j * cs + 4, my + i * cs + 4), cs - 8, cs - 8, fc=fc, ec="none"))
        ax.text(mx + j * cs + cs / 2, my + i * cs + cs / 2, str(v) if v else "–", ha="center", va="center",
                fontsize=56 if v else 40, fontweight="bold" if v else "normal",
                color="white" if (diag and v) else (INK if v else "#b0b0b0"))
names = ["0  (<5%)", "1  (5–33%)", "2  (33–66%)"][:G]
for k, nm in enumerate(names):
    ax.text(mx + k * cs + cs / 2, my - 16, nm.split("  ")[0], ha="center", va="bottom", fontsize=34, color=INK2)
    ax.text(mx - 20, my + k * cs + cs / 2, nm, ha="right", va="center", fontsize=30, color=INK2)
ax.text(mx + G * cs / 2, my - 62, "Model grade", ha="center", va="bottom", fontsize=32, color=INK)
ax.text(mx - 300, my + G * cs / 2, "Pathologist grade", ha="center", va="center", fontsize=32,
        color=INK, rotation=90)
# headline numbers
hx = mx + G * cs + 170
ax.text(hx, my + 20, f"{agree} of {n}", fontsize=96, fontweight="bold", color=ACC, va="top")
ax.text(hx, my + 140, f"fields given the same grade ({100 * agree / n:.0f}%)", fontsize=34, color=INK, va="top")
ax.text(hx, my + 230, f"Cohen's κ = {kappa:.2f}", fontsize=60, fontweight="bold", color=INK, va="top")
ax.text(hx, my + 312, "agreement beyond chance", fontsize=34, color=INK2, va="top")

OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, dpi=72, facecolor="white")
im = Image.open(OUT)
print("wrote", OUT, im.size)
