"""Figure 1: study design and a steatosis atlas of all 259 slides.

a  Study design: cohort, imaging, labels, U-Nets, test fields, and the four analyses
   (numbered as in the text) with their counts.
b  Every slide around a circle, grouped by steatosis phenotype: phenotype, whole-slide
   steatosis area, droplet-size composition, mouse model and staining batch. Centre:
   t-SNE of the slides on the same features.
c  The eight phenotypes: clustering tree, droplet-size, model and batch composition,
   and the features that define them (dot plot).

Slide features come from prep_overview.py (final U-Net, non-liver fields removed).
    .venv/bin/python figures/nature/prep_overview.py
    .venv/bin/python figures/nature/make_fig1.py
"""
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle, Wedge
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage, to_tree
from sklearn.manifold import TSNE

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nstyle import (CCL4, CHOW, DATA, DOUBLE, INK, MASH, MID, MM, NASH, PALE, PSEUDO, ROOT, RULE, UNET,  # noqa: E402
                    axes_mm, image_axes, panel, save)

H = 170
fig = plt.figure(figsize=(DOUBLE, H * MM))
bg = fig.add_axes([0, 0, 1, 1], zorder=5)
bg.set_xlim(0, 183); bg.set_ylim(H, 0); bg.axis("off"); bg.patch.set_alpha(0)


def word(x, y, s, **k):
    k = {"fontsize": 6.5, "ha": "center", "va": "center", **k}
    return bg.text(x, y, s, **k)


def arrow(p, q, color=INK, lw=0.7):
    bg.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>,head_width=1.2,head_length=2.4", lw=lw, color=color,
                                 shrinkA=0, shrinkB=0, mutation_scale=1.2, joinstyle="miter"))


def count(x, y, s, w=None):
    """A key number in a thin box."""
    t = word(x, y, s, fontsize=6.5)
    w = w or 1.22 * len(s) + 2.6
    bg.add_patch(Rectangle((x - w / 2, y - 2.3), w, 4.6, fill=False, lw=0.7, ec="#b2182b"))
    return t


def rgb(p):
    return cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)


def mask(p):
    return cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) > 127


def outline(ax, m, color, lw=0.35):
    pad = np.pad(m, 1).astype(np.uint8)
    for c in cv2.findContours(pad, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)[0]:
        c = np.vstack([c[:, 0], c[:1, 0]]) - 1
        ax.plot(c[:, 0], c[:, 1], color=color, lw=lw)


# ------------------------------------------------------------------ data
S = pd.read_csv(DATA / "slide_features.csv")
assert len(S) == 259
F = {  # clustering features: (column, label, transform)
    "steatosis_pct": ("Steatosis area", np.log10),
    "droplets_per_mm2": ("Droplet density", np.log10),
    "median_diam_um": ("Median droplet diameter", None),
    "p90_diam_um": ("90th-percentile diameter", None),
    "share_7_10": ("Small-droplet share (7-10 µm)", None),
    "share_20_99": ("Large-droplet share (>20 µm)", None),
    "tissue_ge5_pct": ("Tissue ≥5% local steatosis", None),
    "local_iqr_pp": ("Local heterogeneity (IQR)", None),
    "moran_i": ("Spatial autocorrelation (Moran's I)", None),
}
CLUST = ["steatosis_pct", "droplets_per_mm2", "median_diam_um", "share_20_99", "share_7_10", "tissue_ge5_pct", "local_iqr_pp", "moran_i"]
X = pd.DataFrame({c: (F[c][1](S[c]) if F[c][1] else S[c]) for c in F})
Z = (X - X.mean()) / X.std()
L = linkage(Z[CLUST], "ward")
S["cl"] = fcluster(L, 8, "maxclust")

# subclass names from what each cluster is, not from its number
med = S.groupby("cl")[["steatosis_pct", "median_diam_um", "share_7_10", "moran_i"]].median()


def name(r):
    st, d, sm, mo = r
    if st > 5 and mo >= 0.5:
        return "Diffuse, zonal"
    if st > 8:
        return "Diffuse, uniform"
    if st > 3:
        return "Moderate"
    if st > 1:
        return "Mild, small" if sm >= 0.25 else "Mild"
    if sm >= 0.3:
        return "Trace, small"
    return "Trace, large" if d >= 14 else "Minimal"


NAMES = {c: name(r) for c, r in med.iterrows()}
assert len(set(NAMES.values())) == 8, NAMES
S["sub"] = S.cl.map(NAMES)
CLASS = {"Diffuse, zonal": "Steatotic", "Diffuse, uniform": "Steatotic", "Moderate": "Steatotic", "Mild": "Steatotic",
         "Mild, small": "Small-droplet", "Trace, small": "Small-droplet",
         "Trace, large": "Minimal", "Minimal": "Minimal"}
S["cls"] = S["sub"].map(CLASS)

# leaf order of the top of the tree (8 clusters)
root, nodes = to_tree(L, rd=True)
D = dendrogram(L, truncate_mode="lastp", p=8, no_plot=True)
leaf_cl = [S.cl.iloc[nodes[i].pre_order()[0]] for i in D["leaves"]]
assert sorted(leaf_cl) == list(range(1, 9))
ORDER = [NAMES[c] for c in leaf_cl]
CODE = {n: f"P{k + 1}" for k, n in enumerate(ORDER)}
S["code"] = S["sub"].map(CODE)
SUBC = dict(zip(["Diffuse, zonal", "Diffuse, uniform", "Moderate", "Mild", "Mild, small", "Trace, small",
                 "Trace, large", "Minimal"],
                ["#67001f", "#b2182b", "#d6604d", "#f4a582", "#54278f", "#9e9ac8", "#6b6b6b", "#c4c4c4"]))
CLSC = {"Steatotic": "#b2182b", "Small-droplet": "#54278f", "Minimal": "#8c8c8c"}
GROUPC = {"Chow": CHOW, "NASH diet": NASH, "CCl4": CCL4, "MASH": MASH, "MASH study, group not given": "#dcc3b9"}
GROUPN = {"Chow": "Chow", "NASH diet": "NASH diet", "CCl4": "CCl$_4$", "MASH": "MASH", "MASH study, group not given": "MASH study, group not given"}
BATCHC = ["#4e79a7", "#a0cbe8", "#f28e2b", "#ffbe7d", "#59a14f", "#8cd17d", "#b6992d", "#499894", "#d37295"]
SIZEC = ["#deebf7", "#9ecae1", "#4292c6", "#08306b"]
SIZEN = ["7-10", "10-15", "15-20", ">20 µm"]
SHARE = ["share_7_10", "share_10_15", "share_15_20", "share_20_99"]

emb = TSNE(2, perplexity=30, init="pca", random_state=0).fit_transform(Z[CLUST].to_numpy())
S["tsne1"], S["tsne2"] = emb[:, 0], emb[:, 1]
S.drop(columns="cl").to_csv(DATA / "source_fig1_bc.csv", index=False)
print(S.groupby("sub").agg(n=("slide", "size"), steatosis=("steatosis_pct", "median"), batches=("batch", lambda b: sorted(set(b)))).loc[ORDER])

# ------------------------------------------------------------------ a, study design
panel(fig, "a", 0, 0)
YA = 30                                                         # centre line of the design row
TH = ROOT / "share/viewer_site"


def thumb(slide, level=10):
    d = TH / slide / "slide_files" / str(level)
    tiles = {tuple(int(v) for v in p.stem.split("_")): rgb(p) for p in d.iterdir()}
    C, R = max(k[0] for k in tiles) + 1, max(k[1] for k in tiles) + 1
    T = 512
    im = np.full((R * T + T, C * T + T, 3), 255, np.uint8)
    for (c, r), t in tiles.items():
        im[r * T:r * T + t.shape[0], c * T:c * T + t.shape[1]] = t
    m = im.min(-1) < 235
    ys, xs = np.where(m)
    return im[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def img_mm(x, y, w, im, h=None):
    h = h or w * im.shape[0] / im.shape[1]
    ax = axes_mm(fig, x, y, w, h)
    ax.imshow(im, interpolation="lanczos"); image_axes(ax)
    return ax


# 1 cohort
word(16, 4.5, "Mouse liver H&E\n4 models, 9 staining batches", fontsize=6.5)
for i, (s, dx) in enumerate([("R22-354_3_WT-CHOW3", 0), ("R22-354_23_ACLY656-NASH4", 4), ("R25-264-1", 8)]):
    im = thumb(s)
    img_mm(5 + dx, 11 + 1.6 * i, 14, im)
count(16, 34, "259 slides")
gx, gy = 5, 40
for k, (g, c) in enumerate([("Chow", CHOW), ("NASH diet", NASH), ("CCl$_4$", CCL4), ("MASH", MASH)]):
    bg.add_patch(Rectangle((gx + (k % 2) * 13, gy + (k // 2) * 4.2 - 1.2), 2.4, 2.4, color=c, lw=0))
    word(gx + 3.4 + (k % 2) * 13, gy + (k // 2) * 4.2, g, ha="left", fontsize=6)
arrow((30.5, YA - 6), (34.5, YA - 6))

# 2 imaging
word(47, 4.5, "Whole-slide imaging\n0.495 µm per pixel", fontsize=6.5)
im = thumb("R25-264-1")
ax = img_mm(37, 11, 20, im)
g = 512 / (2 ** (16 - 10)) * 8                                   # one grid line per 8 fields at this level (1/64 scale)
for v in np.arange(0, im.shape[1], g):
    ax.axvline(v, color="white", lw=0.2, alpha=0.8)
for v in np.arange(0, im.shape[0], g):
    ax.axhline(v, color="white", lw=0.2, alpha=0.8)
nf, mm2 = int(S.fields.sum()), S.tissue_mm2.sum()
count(47, 34, f"{nf:,} fields")
word(47, 39.5, "254 × 254 µm each", fontsize=6, color=MID)
word(47, 43.5, f"{mm2 / 100:,.0f} cm² of tissue", fontsize=6, color=MID)
arrow((57.5, YA - 6), (62, YA - 6))

# 3 labels, three stacked rows
WORK, V4 = ROOT / "outputs/hitl/reference/work_path", ROOT / "outputs/dataset_v4_local"
FIELD = "R25-264-1__tile_x007680_y016896"
fim, pseudo, path = rgb(WORK / "images" / f"{FIELD}.png"), mask(V4 / "labels" / f"{FIELD}.png"), mask(WORK / "labels" / f"{FIELD}.png")
crop = (slice(40, 296), slice(200, 456))
rows3 = [("Rule-based pseudo-labels", "37,250 fields", pseudo, PSEUDO),
         ("Pathologist corrections", "69 fields, 2 rounds", path & ~pseudo, "#e0a526"),
         ("Held-out test fields", "36 fields", path, INK)]
for i, (t, n, m, c) in enumerate(rows3):
    y = 5 + i * 16.5
    ax = img_mm(63, y, 11, fim[crop])
    if i == 1:
        outline(ax, (pseudo & path)[crop], PSEUDO, 0.3)
    outline(ax, m[crop], c, 0.35)
    word(76, y + 3, t, ha="left", fontsize=6.5)
    count(76 + (1.22 * len(n) + 2.6) / 2, y + 8.5, n)
bg.plot([61.5, 61.5], [10.5, 43.5], color=INK, lw=0.6)
bg.plot([61.5, 63], [10.5, 10.5], color=INK, lw=0.6); bg.plot([61.5, 63], [43.5, 43.5], color=INK, lw=0.6)
arrow((100.5, YA - 6), (104.5, YA - 6))

# 4 U-Nets, leave one batch out
word(118, 3.6, "U-Net, leave one\nstaining batch out", fontsize=6.5)
ax = axes_mm(fig, 105, 10, 26, 19)
ax.set_xlim(0, 9); ax.set_ylim(9.5, -0.5); image_axes(ax)
for r in range(9):
    for c in range(9):
        held = c == 8 or (c == r and r < 8)
        ax.add_patch(Rectangle((c + 0.08, r + 0.08), 0.84, 0.84, fc="white" if held else UNET, ec=UNET, lw=0.4))
word(118, 8.6, "staining batch 1-9", fontsize=5.2, color=MID)
word(104, 19.5, "network", fontsize=5.2, color=MID, rotation=90)
word(118, 31.5, "filled, trained on; open, held out", fontsize=5.2, color=MID)
count(118, 37, "8 + 1 U-Nets")
word(118, 42.5, "each test field scored by\nthe U-Net blind to its batch", fontsize=6, color=MID)
arrow((131.5, YA - 6), (136, YA - 6))

# 5 analyses
MOD = [("1", "Agreement with\nthe pathologist", "Figs 2, 3"), ("2", "Comparison with\nother software", "Fig. 3"),
       ("3", "Steatosis across\nmouse models", "Fig. 4"), ("4", "Web application", "Fig. 6")]
for i, (k, t, f) in enumerate(MOD):
    y = 1.5 + i * 11.6
    bg.add_patch(FancyBboxPatch((137, y), 46, 10.4, boxstyle="square,pad=0", fc=PALE, ec="none"))
    bg.add_patch(plt.Circle((140.6, y + 5.2), 2.2, fc="#9a9a9a", ec="none"))
    word(140.6, y + 5.25, k, color="white", fontsize=7, fontweight="bold")
    word(144.5, y + 4.2, t, ha="left", fontsize=6.5, linespacing=1.05)
    word(144.5, y + 8.6, f, ha="left", fontsize=5.5, color=MID)
# small glyphs, drawn from data where there is data
ig = axes_mm(fig, 170, 2.6, 8, 7.6, zorder=7); image_axes(ig)            # 1: identity scatter
f36 = pd.read_csv(DATA / "fields36.csv")
p, u = 100 * f36.pathologist / f36.tissue, 100 * f36.unet_fat / f36.tissue
ig.scatter(np.sqrt(p), np.sqrt(u), s=1.2, color=UNET, lw=0); ig.plot([0, 6], [0, 6], color=INK, lw=0.4, ls="--")
ig.set_xlim(-0.2, 6); ig.set_ylim(-0.2, 6); ig.patch.set_alpha(0)
ig = axes_mm(fig, 170, 14.2, 8, 7.6, zorder=7); image_axes(ig); ig.patch.set_alpha(0)  # 2: interval glyphs
for j, (v, c) in enumerate([(0.79, UNET), (0.66, "#6f8a2f"), (0.61, "#7b5ea7")]):
    ig.plot([v - 0.07, v + 0.07], [j, j], color=c, lw=0.7); ig.plot(v, j, "o", ms=2, color=c)
ig.set_xlim(0.4, 0.95); ig.set_ylim(2.6, -0.6)
ig = axes_mm(fig, 170, 25.4, 8, 8.4, zorder=7); image_axes(ig); ig.patch.set_alpha(0)  # 3: one slide's steatosis map
t = pd.read_csv(ROOT / "outputs/viewer_final/R25-264-1/tiles.csv")
x_, y_ = t.tile_x // 512, t.tile_y // 512
gmap = np.full((y_.max() - y_.min() + 1, x_.max() - x_.min() + 1), np.nan); gmap[y_ - y_.min(), x_ - x_.min()] = 100 * t.fat_px / t.tissue_px
ig.imshow(gmap, cmap=LinearSegmentedColormap.from_list("b", ["#eef3f9", UNET, "#08254a"]), vmin=0, vmax=30, interpolation="nearest")
ig = axes_mm(fig, 170, 37.0, 8, 7.0, zorder=7); image_axes(ig); ig.patch.set_alpha(0)  # 4: browser window
ig.set_xlim(0, 10); ig.set_ylim(8, 0)
ig.add_patch(Rectangle((0.3, 0.3), 9.4, 7.4, fc="white", ec=INK, lw=0.5)); ig.plot([0.3, 9.7], [2, 2], color=INK, lw=0.4)
for k in range(3):
    ig.add_patch(plt.Circle((1.2 + 0.9 * k, 1.15), 0.3, color=MID))
ig.imshow(gmap, extent=(2.5, 7.5, 7.2, 2.5), cmap=LinearSegmentedColormap.from_list("b", ["#eef3f9", UNET, "#08254a"]), vmin=0, vmax=30,
          interpolation="nearest", zorder=3)
ig.set_xlim(0, 10); ig.set_ylim(8, 0)

# ------------------------------------------------------------------ b, circular atlas
YB = 52
panel(fig, "b", 0, YB)
GAP = 3
TOPGAP = 9
slots, pos = [], 0
for sname in ORDER:
    d = S[S["sub"] == sname].sort_values("steatosis_pct", ascending=False)
    for i in d.index:
        slots.append((i, pos)); pos += 1
    pos += GAP
pos += TOPGAP - GAP
NS = pos
ang = {i: np.pi / 2 - 2 * np.pi * (p + 0.5) / NS for i, p in slots}    # clockwise from 12 o'clock
dth = 2 * np.pi / NS
CB = 44                                                              # circle centre, mm
cx, cy = 43, YB + 49
R_mm = 36                                                            # radius of r = 1 in mm
ax = axes_mm(fig, cx - 44, cy - 44, 88, 88)
ax.set_xlim(-44 / R_mm, 44 / R_mm); ax.set_ylim(-44 / R_mm, 44 / R_mm); ax.set_aspect("equal"); ax.axis("off")


def ring(i, r0, r1, color):
    a = np.degrees(ang[i]); w = np.degrees(dth)
    ax.add_patch(Wedge((0, 0), r1, a - w / 2, a + w / 2, width=r1 - r0, fc=color, ec="none", lw=0))


RB, RG, RS0, RS1, RT0, RT1, RP0, RP1 = (0.60, 0.645), (0.655, 0.70), 0.715, 0.80, 0.815, 0.985, 1.00, 1.05
smax = np.sqrt(25)
for i, _ in slots:
    r = S.loc[i]
    ring(i, *RB, BATCHC[int(r.batch) - 1])
    ring(i, *RG, GROUPC[r.group])
    acc = RS0
    for k, c in enumerate(SHARE):
        v = r[c] if np.isfinite(r[c]) else 0
        ring(i, acc, acc + v * (RS1 - RS0), SIZEC[k]); acc += v * (RS1 - RS0)
    ring(i, RT0, RT0 + (RT1 - RT0) * min(np.sqrt(r.steatosis_pct) / smax, 1), "#3d3d3d")
    ring(i, RP0, RP1, SUBC[r["sub"]])
for v in (1, 10, 25):                                                # reference circles for the bars
    rr = RT0 + (RT1 - RT0) * np.sqrt(v) / smax
    ax.add_patch(plt.Circle((0, 0), rr, fill=False, lw=0.25, ec=RULE, zorder=0))
# subclass labels outside, tangent
for sname in ORDER:
    idx = S.index[S["sub"] == sname]
    a = np.mean([ang[i] for i in idx]) if len(idx) else 0
    a = np.arctan2(np.mean([np.sin(ang[i]) for i in idx]), np.mean([np.cos(ang[i]) for i in idx]))
    rot = np.degrees(a) - 90
    if np.sin(a) < 0:
        rot += 180
    ax.text(1.1 * np.cos(a), 1.1 * np.sin(a), CODE[sname], rotation=rot, rotation_mode="anchor",
            ha="center", va="center", fontsize=6, fontweight="bold")
# scale for the bars, in the gap at 12 o'clock
a0 = np.pi / 2 + dth * TOPGAP / 2
for v in (1, 10, 25):
    rr = RT0 + (RT1 - RT0) * np.sqrt(v) / smax
    ax.text(rr * np.cos(a0), rr * np.sin(a0), f"{v}%", fontsize=4.8, ha="center", va="center", color=MID, rotation=-np.degrees(dth * TOPGAP / 2))
# centre: t-SNE of the slides
ins = axes_mm(fig, cx - 21, cy - 21, 42, 42)
e = S[["tsne1", "tsne2"]].to_numpy(); e = (e - e.mean(0)) / np.abs(e - e.mean(0)).max()
ins.scatter(e[:, 0], e[:, 1], s=2.2, c=[SUBC[s] for s in S["sub"]], lw=0)
for cl, c in CLSC.items():
    m = (S.cls == cl).to_numpy()
    x0 = np.median(e[m, 0])
    if cl == "Minimal":
        ins.text(x0, e[m, 1].min() - 0.1, cl, fontsize=5.5, ha="center", va="top", color=c, fontweight="bold")
    else:
        ins.text(x0, e[m, 1].max() + 0.1, cl, fontsize=5.5, ha="center", va="bottom", color=c, fontweight="bold")
ins.set_xlim(-1.08, 1.08); ins.set_ylim(-1.08, 1.08); image_axes(ins); ins.patch.set_alpha(0)

# keys under the circle
ky = YB + 99.5


def key(x, y, items, title, ncol=1, dx=14, sw=2.2):
    word(x, y, title, ha="left", fontsize=6)
    for k, (lab, c) in enumerate(items):
        xx, yy = x + (k % ncol) * dx, y + 3.6 + (k // ncol) * 3.3
        bg.add_patch(Rectangle((xx, yy - sw / 2), sw, sw, color=c, lw=0))
        word(xx + sw + 1, yy, lab, ha="left", fontsize=5.5)


key(2, ky - 1.5, [(SIZEN[k], SIZEC[k]) for k in range(4)], "Droplet diameter", ncol=2, dx=10)
key(25, ky - 1.5, [(GROUPN[g] if g != "MASH study, group not given" else "MASH, group\nnot given", c) for g, c in GROUPC.items()], "Mouse model",
    ncol=2, dx=13)
key(56, ky - 1.5, [(str(b + 1), BATCHC[b]) for b in range(9)], "Staining batch", ncol=5, dx=6)
word(2, ky + 11.6, "Rings, outside in: phenotype, steatosis area (%, square-root scale),\n"
     "droplet-size share of steatosis area, mouse model, staining batch.", ha="left", va="top", fontsize=5, color=MID)

# ------------------------------------------------------------------ c, phenotype dot plot
XC0, XC1 = 94, 143                                                   # column area
YC = YB
panel(fig, "c", 89, YC)
cw = (XC1 - XC0) / 8
colx = {s: XC0 + cw * (k + 0.5) for k, s in enumerate(ORDER)}
# tree
ic, dc = np.array(D["icoord"]), np.array(D["dcoord"])
dmax = dc.max()
for xs, ys in zip(ic, dc):
    xs = XC0 + (xs - 5) / 10 * cw + cw / 2
    ys = YC + 10 - (ys / dmax) * 8.5
    bg.plot(xs, ys, color=INK, lw=0.5)
# class bands and subclass names
for cl, c in CLSC.items():
    ks = [k for k, s in enumerate(ORDER) if CLASS[s] == cl]
    bg.add_patch(Rectangle((XC0 + cw * min(ks), YC + 11), cw * (max(ks) - min(ks) + 1), 2.6, fc=c, ec="white", lw=0.6))
    word(XC0 + cw * (min(ks) + max(ks) + 1) / 2, YC + 12.3, cl, fontsize=5.2, color="white", fontweight="bold")
for s in ORDER:
    bg.add_patch(Rectangle((colx[s] - 1.4, YC + 14.5), 2.8, 2.8, fc=SUBC[s], lw=0))
    word(colx[s], YC + 18.6, f"{CODE[s]}  {s}", rotation=90, ha="center", va="top", fontsize=5.5)
    word(colx[s], YC + 37.5, f"{(S['sub'] == s).sum()}", fontsize=5.5, color=MID)
word(XC1 + 1.5, YC + 37.5, "slides", ha="left", fontsize=5.5, color=MID)


def stacked(y0, h, fracs, colors):
    for s in ORDER:
        acc = 0
        for f, c in zip(fracs[s], colors):
            bg.add_patch(Rectangle((colx[s] - cw * 0.36, y0 + h * (1 - acc - f)), cw * 0.72, h * f, fc=c, ec="none"))
            acc += f
        bg.add_patch(Rectangle((colx[s] - cw * 0.36, y0), cw * 0.72, h, fill=False, ec=INK, lw=0.3))


def small_key(x, y, items, ncol=1, dx=11):
    for k, (lab, c) in enumerate(items):
        xx, yy = x + (k % ncol) * dx, y + (k // ncol) * 2.6
        bg.add_patch(Rectangle((xx, yy - 1), 2, 2, color=c, lw=0))
        word(xx + 2.8, yy, lab, ha="left", fontsize=5.2)


y = YC + 40
sz = {s: S.loc[S["sub"] == s, SHARE].fillna(0).mean().to_numpy() for s in ORDER}
sz = {s: v / v.sum() for s, v in sz.items()}
stacked(y, 11, sz, SIZEC)
word(XC0 - 2, y + 5.5, "Droplet\nsize", rotation=90, fontsize=5.5)
small_key(XC1 + 2, y + 1.5, list(zip(SIZEN, SIZEC)))
y += 13.5
gr = list(GROUPC)
gf = {s: np.array([(S.loc[S["sub"] == s, "group"] == g).mean() for g in gr]) for s in ORDER}
stacked(y, 11, gf, [GROUPC[g] for g in gr])
word(XC0 - 2, y + 5.5, "Mouse\nmodel", rotation=90, fontsize=5.5)
small_key(XC1 + 2, y + 0.6, [(GROUPN[g] if "not given" not in g else "MASH, not given", GROUPC[g]) for g in gr])
y += 13.5
bf = {s: np.array([(S.loc[S["sub"] == s, "batch"] == b).mean() for b in range(1, 10)]) for s in ORDER}
stacked(y, 11, bf, BATCHC)
word(XC0 - 2, y + 5.5, "Batch", rotation=90, fontsize=5.5)
small_key(XC1 + 2, y + 2.0, [(str(b + 1), BATCHC[b]) for b in range(9)], ncol=3, dx=6.5)
y += 14.5
# dot plot
feat = list(F) + ["mean_prob", "ambiguous_pct"]
lab = {**{k: v[0] for k, v in F.items()}, "mean_prob": "Mean probability, called pixels", "ambiguous_pct": "Uncertain pixels (% of tissue)"}
Zall = Z.copy(); Zall["mean_prob"] = (S.mean_prob - S.mean_prob.mean()) / S.mean_prob.std()
Zall["ambiguous_pct"] = (S.ambiguous_pct - S.ambiguous_pct.mean()) / S.ambiguous_pct.std()
above = {c: (S[c] > S[c].median()) for c in feat}
cmap = LinearSegmentedColormap.from_list("z", ["#2c5fa8", "#9bb8dc", "#f2f2f2", "#e8a28c", "#b2182b"])
rh = 3.15
dots = []
for j, c in enumerate(feat):
    yy = y + j * rh + (2.2 if j >= len(F) else 0)
    bg.plot([XC0, XC1], [yy, yy], color=PALE, lw=0.4, zorder=0)
    word(XC1 + 1.5, yy, lab[c], ha="left", fontsize=5.5)
    for s in ORDER:
        m = (S["sub"] == s).to_numpy()
        z, fr = Zall.loc[m, c].mean(), above[c][m].mean()
        dots.append(dict(phenotype=s, feature=lab[c], z=z, fraction_above_median=fr))
        bg.scatter(colx[s], yy, s=1.5 + 22 * fr, c=[cmap((np.clip(z, -1.5, 1.5) + 1.5) / 3)], lw=0.3, edgecolors=INK, zorder=6)
pd.DataFrame(dots).to_csv(DATA / "source_fig1_c_dots.csv", index=False)
word(XC0 - 2, y + rh * (len(F) - 1) / 2, "Phenotype features", rotation=90, fontsize=5.5)
word(XC0 - 2, y + rh * len(F) + 2.2 + rh / 2, "QC", rotation=90, fontsize=5.5)
# keys
yk = y + rh * len(feat) + 4.5
word(XC0 - 3, yk, "Slides above median", ha="left", fontsize=5.5)
for k, v in enumerate((0.25, 0.5, 1.0)):
    bg.scatter(XC0 + 24 + k * 6, yk, s=1.5 + 22 * v, c="white", edgecolors=INK, lw=0.3, zorder=6)
    word(XC0 + 24 + k * 6, yk + 3, f"{v:g}", fontsize=5)
cb = axes_mm(fig, XC0 + 47, yk - 1.1, 14, 2.2)
cb.imshow(np.linspace(0, 1, 100)[None], cmap=cmap, aspect="auto"); image_axes(cb)
word(XC0 + 47 + 7, yk + 3, "z-score  -1.5 to 1.5", fontsize=5)
save(fig, "fig1")
