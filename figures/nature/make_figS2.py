"""Figure 1: from pseudo-labels to a corrected U-Net, and the slides behind it.

a  One slide (R25-264-1) and one 254 um field of it. The field's pseudo-label, the
   first U-Net, the pathologist's correction, the corrected label it was replaced
   by, the U-Net after two rounds, and the whole-slide fat map.
b  Two real edits to the pseudo-labels, full resolution.
c  Every slide and every pathologist field, by staining batch, with the
   leave-one-batch-out design on the same rows.

Both U-Nets shown on the field held its staining batch out. They are run once, on
that one field, and cached:

    .venv-metal/bin/python figures/nature/make_fig1.py --predict
    .venv/bin/python figures/nature/make_fig1.py
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SLIDE, FIELD, BATCH = "R25-264-1", "R25-264-1__tile_x007680_y016896", "2025-08-25HE"
V4 = ROOT / "outputs/dataset_v4_local"                  # pseudo-labels
R8 = ROOT / "outputs/dataset_r8corr"                    # labels after two rounds
WORK = ROOT / "outputs/hitl/reference/work_path"        # the pathologist's corrected fields
CACHE = ROOT / "outputs/fig_nature/fig1_masks"


def rgb(p):
    return cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)


def mask(p):
    m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    assert m is not None, p
    return m > 127


def predict():
    sys.path.insert(0, str(ROOT))
    import tensorflow as tf
    from mashpath.hitl.floorcal import _areas, _predict
    CACHE.mkdir(parents=True, exist_ok=True)
    x = rgb(WORK / "images" / f"{FIELD}.png")[None].astype("float32") / 255.0
    tis = mask(WORK / "tissue" / f"{FIELD}.png")
    for name, run in (("unet_first", "r1_v4_legacy"), ("unet_round2", "r8_corr_s0")):
        m = tf.keras.models.load_model(ROOT / "outputs/unet" / run / BATCH / "best.keras", compile=False)
        lab, area = _areas(np.asarray(_predict([m], x))[0].squeeze() >= 0.5)
        keep = area >= 150
        keep[0] = False
        cv2.imwrite(str(CACHE / f"{name}.png"), (keep[lab] & tis).astype("uint8") * 255)


if "--predict" in sys.argv:
    predict()
    raise SystemExit

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_rgb  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nstyle import (CCL4, CHOW, DATA, DOUBLE, INK, MASH, MID, MISS, MM, MPP, NASH, PATH, PSEUDO,  # noqa: E402
                    RULE, UNET, WRONG, axes_mm, image_axes, panel, save, scalebar)

H = 162.5
fig = plt.figure(figsize=(DOUBLE, H * MM))
bg = fig.add_axes([0, 0, 1, 1], zorder=5)               # connectors and words, in mm from the top left
bg.set_xlim(0, 183); bg.set_ylim(H, 0); bg.axis("off"); bg.patch.set_alpha(0)


def word(x, y, s, **k):
    k = {"fontsize": 6.5, "ha": "center", "va": "center", **k}
    return bg.text(x, y, s, **k)


def arrow(p, q):
    bg.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>,head_width=1.3,head_length=2.6", lw=0.7, color=INK,
                                 shrinkA=0, shrinkB=0, mutation_scale=1.2, joinstyle="miter"))


def paint(ax, m, color, alpha=0.5, lw=0.6, edge=None):
    """Fill and outline one mask, outline drawn as vector lines."""
    lay = np.zeros((*m.shape, 4)); lay[m] = (*to_rgb(color), alpha)
    ax.imshow(lay, interpolation="none")
    pad = np.pad(m, 1).astype(np.uint8)
    for c in cv2.findContours(pad, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)[0]:
        c = np.vstack([c[:, 0], c[:1, 0]]) - 1
        ax.plot(c[:, 0], c[:, 1], color=edge or color, lw=lw, solid_joinstyle="round")


def field(x, y, s, img, box=None):
    ax = axes_mm(fig, x, y, s, s)
    ax.imshow(img, interpolation="lanczos")
    image_axes(ax)
    x0, y0, w = box or (0, 0, img.shape[0])
    ax.set_xlim(x0 - 0.5, x0 + w - 0.5); ax.set_ylim(y0 + w - 0.5, y0 - 0.5)
    return ax


def objects(before, after):
    """Split two masks into kept, removed and added whole areas."""
    return before & after, before & ~after, after & ~before


# ------------------------------------------------------------------ a, images
VS = ROOT / "share/viewer_site" / SLIDE / "slide_files/12"     # 1/16 of full resolution
META = json.loads((ROOT / "outputs/viewer_final" / SLIDE / "meta.json").read_text())
W0, H0 = META["width"], META["height"]
slide = np.full((-(-H0 // 16), -(-W0 // 16), 3), 255, np.uint8)
for p in VS.iterdir():
    c, r = (512 * int(v) for v in p.stem.split("_"))
    t = rgb(p)
    slide[r:r + t.shape[0], c:c + t.shape[1]] = t
sat = cv2.GaussianBlur((slide.max(-1).astype(int) - slide.min(-1)).astype(np.float32), (0, 0), 3)
n, lab, st, _ = cv2.connectedComponentsWithStats((sat > 14).astype(np.uint8))
big = (lab == 1 + st[1:, cv2.CC_STAT_AREA].argmax()).astype(np.uint8)
edge = cv2.findContours(big, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
big = cv2.drawContours(np.zeros_like(big), edge, -1, 1, -1)
slide[cv2.dilate(big, np.ones((9, 9))) == 0] = 255       # glass and dust outside the section
ys, xs = np.where(big)
side = (max(np.ptp(ys), np.ptp(xs)) + 30) * 16
cx, cy = (xs.min() + xs.max()) * 8, (ys.min() + ys.max()) * 8
ext = (cx - side / 2, cx + side / 2, cy + side / 2, cy - side / 2)

tiles = pd.read_csv(ROOT / "outputs/viewer_final" / SLIDE / "tiles.csv")
non = pd.read_csv(ROOT / "outputs/hitl/nonliver/wholeslide" / SLIDE / "nonliver_tiles.csv", usecols=["tile_x", "tile_y", "flagged"])
tiles = tiles.merge(non, on=["tile_x", "tile_y"], how="left")
tiles = tiles[~tiles.flagged.fillna(False).astype(bool)]
grid = np.full((-(-H0 // 512), -(-W0 // 512)), np.nan)
grid[tiles.tile_y // 512, tiles.tile_x // 512] = 100 * tiles.fat_fraction
FATMAP = LinearSegmentedColormap.from_list("fat", ["#eef4f9", "#9dbfdc", UNET, "#0d2b47"])
VMAX = 40

img = rgb(WORK / "images" / f"{FIELD}.png")
pseudo = mask(V4 / "labels" / f"{FIELD}.png")
path = mask(WORK / "labels" / f"{FIELD}.png")
relab = mask(R8 / "labels" / f"{FIELD}.png")
assert (relab == path).mean() > 0.999                    # the corrected field is the training label
first, second = mask(CACHE / "unet_first.png"), mask(CACHE / "unet_round2.png")

S, G = 38.5, (183 - 4 * 38.5) / 3
X = [i * (S + G) for i in range(4)]
Y1, Y2 = 7.5, 7.5 + S + 9
heads = ["H&E field", "Pseudo-labels", "U-Net", "U-Net after correction"]
for k, (x, h) in enumerate(zip(X, heads)):
    ax = field(x, Y1, S, img)
    for m, c in {1: [(pseudo, PSEUDO)], 2: [(first, UNET)], 3: [(second, UNET)]}.get(k, []):
        paint(ax, m, c, edge="#5c5c5c" if c == PSEUDO else None)
    if k == 0:
        scalebar(ax, 50, 512, color="black")
    word(x + S / 2, Y1 - 2.2, h)
# bottom row: slide, corrected labels, pathologist, fat map
fx, fy = 7680, 16896


def wholeslide(x, arr, ec=INK, **k):
    ax = axes_mm(fig, x, Y2, S, S)
    full = (0, W0, H0, 0) if arr.ndim == 3 else (0, 512 * arr.shape[1], 512 * arr.shape[0], 0)
    ax.imshow(arr, extent=full, **k)
    ax.set_xlim(ext[:2]); ax.set_ylim(ext[2:])
    image_axes(ax)
    ax.add_patch(Rectangle((fx, fy), 512, 512, fill=False, ec=ec, lw=0.8))
    return ax


ax_s = wholeslide(X[0], slide, interpolation="lanczos")
L = 2000 / MPP
ax_s.plot([ext[1] - 900 - L, ext[1] - 900], [ext[2] - 900] * 2, color=INK, lw=1.5, solid_capstyle="butt")
ax_m = wholeslide(X[3], grid, cmap=FATMAP, vmin=0, vmax=VMAX, interpolation="none", ec="white")
ax = field(X[1], Y2, S, img); paint(ax, relab, PATH, alpha=0.32)
ax = field(X[2], Y2, S, img)
kept, gone, new = objects(pseudo, path)
paint(ax, kept, PSEUDO, edge="#5c5c5c"); paint(ax, new, MISS, alpha=0.6, edge="#b87900"); paint(ax, gone, WRONG)
yb = Y2 + S + 2.4
for x, h in zip(X, ["Whole slide", "Corrected labels", "Pathologist", "Whole-slide steatosis map"]):
    word(x + S / 2, yb, h)
for k in range(60):                                      # key to the fat map
    bg.add_patch(Rectangle((X[3] + 9.25 + k / 3, yb + 2.4), 0.36, 1.5, lw=0, fc=FATMAP(k / 59)))
word(X[3] + 8.4, yb + 3.2, "0", fontsize=5.5, ha="right")
word(X[3] + 30.1, yb + 3.2, f"{VMAX}%", fontsize=5.5, ha="left")


def key(x, y, items):
    for c, e, h, step in items:
        bg.add_patch(Rectangle((x, y - 0.8), 1.8, 1.6, fc=(*to_rgb(c), 0.5), ec=e, lw=0.6))
        word(x + 2.5, y, h, fontsize=6, ha="left")
        x += step


# connectors: one arrow style, the loop runs clockwise
g, ym1, ym2 = 1.2, Y1 + S / 2, Y2 + S / 2
for k in range(3):
    arrow((X[k] + S + g, ym1), (X[k + 1] - g, ym1))
arrow((X[2] - g, ym2), (X[1] + S + g, ym2))
for dx, x in ((0, X[0]), (512, X[0] + S)):                # the field's place on the slide
    bg.plot([X[0] + (fx + dx - ext[0]) / side * S, x], [Y2 + (fy - ext[3]) / side * S, Y1 + S], color=INK, lw=0.4)
arrow((X[1] + S / 2, Y2 - g), (X[1] + S / 2, Y1 + S + g))
arrow((X[2] + S / 2, Y1 + S + g), (X[2] + S / 2, Y2 - g))
arrow((X[3] + S / 2, Y1 + S + g), (X[3] + S / 2, Y2 - g))
word(X[1] + S + G / 2, ym1 - 2, "train", fontsize=6)
word(X[2] + S / 2 + 1.5, (Y1 + S + Y2) / 2, "46 + 23 fields", fontsize=6, ha="left")
word(X[1] + S / 2 + 1.5, (Y1 + S + Y2) / 2, "relabel\n37,250 tiles", fontsize=6, ha="left", linespacing=1.15)
key(X[2] + 2.6, yb + 3.2, [(PSEUDO, "#5c5c5c", "kept", 9), (MISS, "#b87900", "added", 11), (WRONG, WRONG, "removed", 0)])
word(X[2] - G / 2, (Y1 + S + Y2) / 2, "2 rounds", fontsize=6)
panel(fig, "a", 0, 0.6)
A = pd.DataFrame([dict(mask=k, fat_px=int(m.sum()), fat_percent=100 * m.mean(), dice_with_pathologist=2 * (m & path).sum() / (m.sum() + path.sum()))
                  for k, m in (("pseudo-labels", pseudo), ("U-Net, before correction", first), ("pathologist", path), ("U-Net, after two rounds", second))])
A.to_csv(DATA / "source_figS2_a_field.csv", index=False)
tiles[["tile_x", "tile_y", "tissue_px", "fat_px", "fat_fraction"]].to_csv(DATA / "source_figS2_a_map.csv", index=False)
print(A.round(3).to_string(), "\nslide", round(100 * tiles.fat_px.sum() / tiles.tissue_px.sum(), 2), "% of", len(tiles), "tiles")

# ------------------------------------------------------------------ b, two edits
YB = yb + 9
EX = [("R25-151_8_HE__tile_x017408_y009216", (6, 291, 180), "Vessel removed"),
      ("R26-041-6__tile_x017920_y006656", (276, 246, 180), "Droplet added")]
s, gg = 24, 1.5
x0 = 4.5
B = []
for j, (tid, box, head) in enumerate(EX):
    im, a, b = rgb(V4 / "images" / f"{tid}.png"), mask(V4 / "labels" / f"{tid}.png"), mask(WORK / "labels" / f"{tid}.png")
    kept, gone, new = objects(a, b)
    c = np.s_[box[1]:box[1] + box[2], box[0]:box[0] + box[2]]
    B.append(dict(example=head, x_px=box[0], y_px=box[1], size_px=box[2], kept_px=int(kept[c].sum()),
                  removed_px=int(gone[c].sum()), added_px=int(new[c].sum())))
    ax = field(x0 + j * (s + gg), YB + 5, s, im, box)
    paint(ax, a, PSEUDO, edge="#5c5c5c", lw=0.8)
    ax = field(x0 + j * (s + gg), YB + 5 + s + gg, s, im, box)
    paint(ax, kept, PSEUDO, edge="#5c5c5c", lw=0.8); paint(ax, gone, WRONG, lw=0.8); paint(ax, new, MISS, edge="#b87900", lw=0.8)
    if j == 0:
        x1, y1 = box[0] + box[2] * 0.95, box[1] + box[2] * 0.95
        ax.plot([x1 - 20 / MPP, x1], [y1, y1], color="white", lw=1.5, solid_capstyle="butt")
    word(x0 + j * (s + gg) + s / 2, YB + 2.8, head)
for i, h in enumerate(["Pseudo-labels", "Pathologist"]):
    word(1.8, YB + 5 + i * (s + gg) + s / 2, h, rotation=90)
pd.DataFrame(B).to_csv(DATA / "source_figS2_b.csv", index=False)
panel(fig, "b", 0, YB - 1)

# ------------------------------------------------------------------ c, slides and fields
man = pd.read_csv(ROOT / "outputs/hitl/manifests/v4_noref.csv", usecols=["slide", "batch"])
rounds = {r: pd.read_csv(ROOT / "outputs/hitl/rounds" / f"{r}_path/manifest.csv") for r in ("r1", "r2")}
held = pd.read_csv(DATA / "fields36.csv")
res = pd.read_csv(ROOT / "outputs/dataset_v4_local_reserved/manifest.csv")
res = res[res.slide.str.startswith("R22-354")]
order = sorted(b for b in man.batch.unique() if "CCl4" not in b and not b.startswith("P273"))
order += [b for b in man.batch.unique() if b.startswith("P273")] + [b for b in man.batch.unique() if "CCl4" in b]
work = {r: d[~d.role.str.startswith("reference")] for r, d in rounds.items()}
rows = [dict(row=i + 1, batch=b, group="CCl4" if "CCl4" in b else "MASH studies", slides=man[man.batch == b].slide.nunique(),
             training_tiles=int((man.batch == b).sum()), corrected_round1=int((work["r1"].batch == b).sum()),
             corrected_round2=int((work["r2"].batch == b).sum()), held_out_fields=int((held.batch == b).sum()))
        for i, b in enumerate(order)]
diet = res.drop_duplicates("slide").diet.str.lower().value_counts()
rows.append(dict(row=9, batch="2025-03-28", group="chow / NASH diet (unseen)", slides=int(diet.sum()), training_tiles=0,
                 corrected_round1=0, corrected_round2=0, held_out_fields=0))
T = pd.DataFrame(rows)
assert T.training_tiles.sum() == 37250
assert (T.slides.sum(), T.corrected_round1.sum(), T.corrected_round2.sum(), T.held_out_fields.sum()) == (259, 46, 23, 36), T
T.to_csv(DATA / "source_figS2_c.csv", index=False)
print(T.to_string()); print(diet.to_dict())

XC, u, q = 59.5, 1.2, 0.95                                 # left edge, pitch and size of one unit square
xs_, xm, xf = XC + 19, XC + 77, XC + 99
y0, dy = YB + 8.2, 4.45
HELD, R1, R2 = PATH, "#d9931a", "#f7d48f"


def units(x, y, n, c):
    for i in range(n):
        bg.add_patch(Rectangle((x + i * u, y - q / 2), q, q, lw=0, fc=c))


def ypos(i):
    return y0 + i * dy + (1.5 if i == 7 else 3 if i == 8 else 0)


def head(x, t, **k):
    word(x, YB + 2.8, t, ha="left", **k)


for i, r in T.iterrows():
    y = ypos(i)
    word(xs_ - 2, y, str(r.row), ha="right", fontsize=6)
    if i < 8:
        units(xs_, y, r.slides, CCL4 if r.group == "CCl4" else MASH)
        word(xs_ + r.slides * u + 0.9, y, str(r.slides), ha="left", fontsize=6)
    else:
        units(xs_, y, int(diet["chow"]), CHOW)
        word(xs_ + 4 * u + 0.9, y, "4 chow", ha="left", fontsize=6)
        units(xs_ + 14, y, int(diet["nash"]), NASH)
        word(xs_ + 14 + 4 * u + 0.9, y, "4 NASH diet", ha="left", fontsize=6)
    for j in range(9):                                   # eight leave-one-batch-out U-Nets and the final one
        out = i == 8 or i == j
        bg.add_patch(Rectangle((xm + j * 2 + (1 if j == 8 else 0), y - 0.85), 1.7, 1.7, lw=0.5,
                               fc="white" if out else UNET, ec=UNET))
    x = xf
    for n_, c in ((r.corrected_round1, R1), (r.corrected_round2, R2), (r.held_out_fields, HELD)):
        units(x, y, n_, c)
        x += n_ * u + (0.6 if c == R2 else 0)
for a, b, t in ((0, 6, "MASH\nstudies"), (7, 7, "CCl$_4$"), (8, 8, "Unseen")):
    word(XC, (ypos(a) + ypos(b)) / 2, t, ha="left", linespacing=1.15)
    bg.plot([XC + 12.5] * 2, [ypos(a) - 1.4, ypos(b) + 1.4], color=RULE, lw=0.8)
head(xs_, "Slides (n = 259), by staining batch")
head(xm, "U-Nets")
head(xf, "Pathologist fields")
yk = YB + 50.5                                           # keys, under the last row
for x, t in ((xm + 7 * 1 + 0.85, "1 to 8"), (xm + 17.85, "final")):
    word(x, YB + 5.6, t, fontsize=5.5)
for x, c, e, t in ((xm, UNET, UNET, "trained on"), (xm, "white", UNET, "held out")):
    yy = yk if c == UNET else yk + 2.6
    bg.add_patch(Rectangle((x, yy - 0.85), 1.7, 1.7, fc=c, ec=e, lw=0.5))
    word(x + 2.6, yy, t, ha="left", fontsize=6)
for k, (c, t) in enumerate(((R1, "corrected, round 1 (46)"), (R2, "corrected, round 2 (23)"), (HELD, "held out (36)"))):
    units(xf, yk + 2.6 * k, 1, c)
    word(xf + 1.8, yk + 2.6 * k, t, ha="left", fontsize=6)
panel(fig, "c", XC, YB - 1)
save(fig, "figS2")
