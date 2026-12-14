"""Steatosis panels for the lab's joint AI-MASH manuscript layout (Dongdong's
AI-MASHpaperStructure_20261209.docx). One composite per layout figure, lettered
A, B, C... within our block:

  ai_mash_fig2  A pseudo-labels; B accuracy / missed / wrong fat over the
                training stages, and false fat on fat-free liver; C what the
                pathologist changed in the pseudo-labels (vessels).
  ai_mash_fig3  A field fat %, model vs pathologist; B steatosis grade;
                C our U-Net, our pseudo-labels and Liver-Quant scored against
                the same pathologist fields; D vessel examples;
                E, F our detector vs Liver-Quant on whole slides.
  ai_mash_fig4  A fat per slide by experiment (whole-slide census);
                B one fat map per group.
(Fig 1 of the layout uses fig1_overview.png as is.)

Scoring is the primary endpoint's rule throughout: a field's pixels inside the
pathologist's tissue mask; U-Net output >= 0.5 with predicted components under
150 px dropped; each held-back field predicted by the fold that held its
staining batch out. Pooled = summed over the pixels of all 36 fields.
  accuracy  pooled Dice with the pathologist's fat
  missed    share of the pathologist's fat pixels not called (1 - recall)
  wrong     share of called fat pixels the pathologist did not call (1 - precision)

Sources: outputs/hitl/floorcal_fir3/{v4,corr,r8}{,_s1}.pkl and report_all.json
(students, graded on Fir); answer key outputs/hitl/reference/r2_path; rule-based
labels outputs/dataset_v4_local{,_reserved}/labels; Liver-Quant re-run here
(mashpath.baselines.liverquant_fat, published preset); round-1 object verdicts
outputs/hitl/ingested/r1_path/objects_joined.pkl; whole-slide comparison
outputs/lq_compare_fir/summary_*.csv; census outputs/viewer_final/<slide>/
{meta.json,tiles.csv} with the non-liver flags.

    .venv/bin/python figures/paper/make_ai_mash_panels.py
"""
import glob
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from PIL import Image
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import cohen_kappa_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import AQUA, BLUE, DOUBLE, GREY, INK, INK2, LIGHT, MM, ORANGE, save, scalebar

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from mashpath.baselines.liverquant_fat import PUBLISHED, detect_fat  # noqa: E402

F3 = ROOT / "outputs/hitl/floorcal_fir3"
REF = ROOT / "outputs/hitl/reference/r2_path"
V4 = ROOT / "outputs/dataset_v4_local"
V4R = ROOT / "outputs/dataset_v4_local_reserved"
CENSUS = ROOT / "outputs/viewer_final"
NONLIVER = ROOT / "outputs/hitl/nonliver/wholeslide"
PANELS = ROOT / "figures/panels"
MPP = 0.4953
COL, INT = "fat_0.5_150", "int_0.5_150"
CUTS = [5, 33, 66]          # NASH-CRN steatosis grade cut-offs, % fat
GRID = "#e6e5e1"


def gray(p):
    return cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)


def rgb(p):
    return cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)


def letter(fig, s, x, y):
    fig.text(x, y, s, fontsize=10, fontweight="bold", va="bottom", ha="left", color=INK)


def image_axes(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.5)
        sp.set_color(INK2)


def shade(img, m, color, alpha=0.55):
    out = img.astype(float).copy()
    c = np.array(mcolors.to_rgb(color)) * 255
    out[m] = (1 - alpha) * out[m] + alpha * c
    return out.astype(np.uint8)


def tag(ax, s):
    ax.text(0.97, 0.03, s, transform=ax.transAxes, ha="right", va="bottom", fontsize=6.5, color=INK,
            bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.2))


# ================================================================ data
REPORT = json.loads((F3 / "report_all.json").read_text())
STAGES = [("v4", "U-Net"), ("corr", "After round 1"), ("r8", "After round 2")]


def pooled(fat, inter, ref):
    F, I, R = fat.sum(), inter.sum(), ref.sum()
    return {"dice": 2 * I / (F + R), "missed": 100 * (1 - I / R), "wrong": 100 * (1 - I / F)}


student = {}
for run, _ in STAGES:
    for s in ("", "_s1"):
        d = pd.read_pickle(F3 / f"{run}{s}.pkl")
        e = d[d.set == "expert"].set_index("tile_id")
        m = pooled(e[COL], e[INT], e.ref_px)
        rep = REPORT[run + s]["default"]
        m.update(ccl4_worst=rep["ccl4_worst"], chow_max=rep["chow_max"])
        student[run + s] = (m, e)
e8 = student["r8"][1]

# rule-based labels and Liver-Quant on the same 36 fields
cache = F3.parent / "ai_mash_ref36_teacher_lq.csv"
if cache.exists():
    other = pd.read_csv(cache)
else:
    rows = []
    for i in pd.read_csv(REF / "manifest.csv").id:
        tis = gray(REF / "tissue" / f"{i}.png") > 127
        ref = (gray(REF / "labels" / f"{i}.png") > 127) & tis
        t = (gray(V4 / "labels" / f"{i}.png") > 127) & tis
        lq = detect_fat(rgb(REF / "images" / f"{i}.png"), tis, MPP, PUBLISHED) & tis
        rows.append(dict(tile_id=i, tissue_px=int(tis.sum()), ref_px=int(ref.sum()),
                         teacher_fat=int(t.sum()), teacher_int=int((t & ref).sum()),
                         lq_fat=int(lq.sum()), lq_int=int((lq & ref).sum())))
    other = pd.DataFrame(rows)
    other.to_csv(cache, index=False)
other = other.set_index("tile_id").loc[e8.index]
assert (other.ref_px.values == e8.ref_px.values).all(), "answer key mismatch"
teacher = pooled(other.teacher_fat, other.teacher_int, other.ref_px)
lqm = pooled(other.lq_fat, other.lq_int, other.ref_px)

# the rule-based labels' false fat on the same fat-free tissue the students are checked on
d = pd.read_pickle(F3 / "v4.pkl")


def label_fat(root, ids):
    f = [int(((gray(root / "labels" / f"{t}.png") > 127) & (gray(root / "tissue" / f"{t}.png") > 127)).sum()) for t in ids]
    s = [int((gray(root / "tissue" / f"{t}.png") > 127).sum()) for t in ids]
    return np.array(f), np.array(s)


cc = d[d.set == "ccl4"][["tile_id", "slide"]].drop_duplicates()
cc["fat"], cc["tis"] = label_fat(V4, cc.tile_id)
g = cc.groupby("slide")[["fat", "tis"]].sum()
teacher["ccl4_worst"] = float((100 * g.fat / g.tis).max())
rv = d[(d.set == "reserved") & (d.diet == "chow")][["tile_id", "slide"]].drop_duplicates()
rv["fat"], rv["tis"] = label_fat(V4R, rv.tile_id)
g = rv.groupby("slide")[["fat", "tis"]].sum()
teacher["chow_max"] = float((100 * g.fat / g.tis).max())

print("rule-based labels", {k: round(v, 3) for k, v in teacher.items()})
print("Liver-Quant", {k: round(v, 3) for k, v in lqm.items()})
for k, (m, _) in student.items():
    print(k, {kk: round(v, 3) for kk, v in m.items()})


# ================================================================ Fig 2
def stage_axes(ax, key, title, fmt, ylim, below):
    xs = np.arange(len(STAGES) + 1)
    means = [teacher[key]]
    for j, (run, _) in enumerate(STAGES, start=1):
        v = [student[run][0][key], student[run + "_s1"][0][key]]
        ax.scatter([j - 0.08, j + 0.08], v, s=8, color=BLUE, alpha=0.4, lw=0, zorder=3)
        means.append(np.mean(v))
    ax.plot(xs[:2], means[:2], color=GREY, lw=0.9, ls=(0, (2, 1.5)), zorder=1)
    ax.plot(xs[1:], means[1:], color=BLUE, lw=1.2, zorder=2)
    ax.scatter([0], [means[0]], s=22, color=GREY, zorder=4)
    ax.scatter(xs[1:], means[1:], s=22, color=BLUE, zorder=4)
    for x, v in zip(xs, means):
        ax.annotate(fmt(v), (x, v), textcoords="offset points", xytext=(0, -11 if below else 7), ha="center",
                    fontsize=6, color=INK2 if x == 0 else BLUE, fontweight="bold")
    ax.set_xticks(xs, ["Pseudo-\nlabels"] + [s.replace("After ", "After\n") for _, s in STAGES], fontsize=5.8)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.45, len(STAGES) + 0.45)
    ax.set_ylim(*ylim)
    ax.set_title(title, fontsize=6.8, loc="center", pad=4)
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)


fig = plt.figure(figsize=(DOUBLE, 170 * MM))
H = fig.get_figheight()
# A: pseudo-labels
cols = [("steatotic_severe", "MASH, severe", 27.8), ("steatotic_moderate", "MASH, moderate", 7.8),
        ("fat-free_control_CCl4", "CCl$_4$ (no steatosis)", 0.0)]
w_img, gap, x0 = 0.265, 0.03, 0.075
for j, (stem, head, pct) in enumerate(cols):
    ax = fig.add_axes([x0 + j * (w_img + gap), 0.655, w_img, w_img * DOUBLE / H])
    ax.imshow(np.asarray(Image.open(PANELS / f"{stem}_pseudolabel.png").convert("RGB")), interpolation="lanczos")
    image_axes(ax)
    ax.set_title(head, fontsize=7, loc="center", pad=3)
    ax.text(0.5, -0.03, f"{pct:.1f}% fat area", transform=ax.transAxes, ha="center", va="top", fontsize=6.5)
    if j == 2:
        scalebar(ax, 50, MPP, 512, color="black")
letter(fig, "A", 0.0, 0.962)
fig.text(x0 + 3 * w_img + 2 * gap, 0.976, "Green outline = pseudo-label (fat)", ha="right", va="bottom",
         fontsize=6.3, color="#1a8a3a")
# B: the three numbers over training, plus false fat
bw, bg, by, bh = 0.175, 0.07, 0.395, 0.175
axs = [fig.add_axes([0.075 + k * (bw + bg), by, bw, bh]) for k in range(4)]
stage_axes(axs[0], "dice", "Accuracy (pooled Dice)\nhigher is better", lambda v: f"{v:.2f}", (0.62, 0.84), True)
stage_axes(axs[1], "missed", "Missed fat (%)\nlower is better", lambda v: f"{v:.0f}%", (0, 45), False)
stage_axes(axs[2], "wrong", "Wrong fat (%)\nlower is better", lambda v: f"{v:.0f}%", (0, 25), False)
stage_axes(axs[3], "ccl4_worst", "False fat on CCl$_4$ liver (%)\nworst of 37 slides", lambda v: f"{v:.2f}", (0, 0.45), True)
axs[3].axhline(0.35, color=ORANGE, lw=0.8, ls="--", zorder=1)
axs[3].text(-0.4, 0.36, "limit set before training", color=ORANGE, fontsize=5.6, ha="left", va="bottom")
from matplotlib.lines import Line2D
key = [Line2D([], [], ls="", marker="o", ms=4.6, color=GREY, label="pseudo-labels (no training)"),
       Line2D([], [], ls="-", lw=1.2, marker="o", ms=4.6, color=BLUE, label="U-Net, mean of 2 training runs"),
       Line2D([], [], ls="", marker="o", ms=3, color=BLUE, alpha=0.4, label="each training run")]
fig.legend(handles=key, loc="upper center", bbox_to_anchor=(0.5, by - 0.058), ncol=3, fontsize=6.2,
           frameon=False, handletextpad=0.3, columnspacing=2.0)
letter(fig, "B", 0.0, by + bh + 0.045)
# C: what the pathologist changed in the pseudo-labels (round 1 work fields)
o = pd.read_pickle(ROOT / "outputs/hitl/ingested/r1_path/objects_joined.pkl")
o["path_fat"] = (o.verdict == "fat_macro") | ((o.verdict == "UNCHANGED") & (o.tclass == "macro"))
o["label_fat"] = o.tclass == "macro"
w = o[o.role != "reference"]
A_path, A_lab = w[w.path_fat].area.sum(), w[w.label_fat].area.sum()
add = w[w.path_fat & ~w.label_fat].copy()
grp = {"irregular outline": ["low_circularity", "low_solidity"], "below 40 µm²": ["small_white_object"],
       "elongated / tile edge": ["elongated", "part_outside_label"], "low ensemble vote": ["minority_vote"]}
add["b"] = add.reason.map(lambda r: next((k for k, v in grp.items() if r in v), "other"))
adds = (100 * add.groupby("b").area.sum() / A_path).reindex(list(grp) + ["other"]).fillna(0)
rem = w[~w.path_fat & w.label_fat]
rem_map = {"vessel": "vessel / sinusoid", "fat_micro": "microvesicular", "clearing": "clearing / ballooning"}
rems = (100 * rem.groupby("verdict").area.sum() / A_lab).rename(index=rem_map).reindex(list(rem_map.values())).fillna(0)
print(f"Fig 2C: added {100 * add.area.sum() / A_path:.1f}% of pathologist fat, removed {100 * rem.area.sum() / A_lab:.1f}% of label fat")
print(adds.round(1).to_dict(), rems.round(1).to_dict())
cy, ch = 0.05, 0.15
for k, (vals, colr, title) in enumerate((
        (rems, ORANGE, f"Removed by the pathologist\n({100 * rem.area.sum() / A_lab:.0f}% of pseudo-label fat area)"),
        (adds, BLUE, f"Added by the pathologist\n({100 * add.area.sum() / A_path:.0f}% of pathologist fat area)"))):
    ax = fig.add_axes([0.2 + k * 0.5, cy, 0.27, ch])
    y = np.arange(len(vals))[::-1]
    ax.barh(y, vals.values, color=colr, height=0.62)
    for yy, v in zip(y, vals.values):
        ax.text(v + 0.6, yy, f"{v:.0f}%", va="center", fontsize=6)
    ax.set_yticks(y, vals.index, fontsize=6.2)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 34)
    ax.set_xlabel("% of area", fontsize=6.2)
    ax.set_title(title, fontsize=6.8, loc="center", pad=4)
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
letter(fig, "C", 0.0, cy + ch + 0.05)
save(fig, "ai_mash_fig2")

# ================================================================ Fig 3
her = 100 * e8.ref_px / e8.tissue_px
pred = 100 * e8[COL] / e8.tissue_px
gh, gp = np.digitize(her, CUTS), np.digitize(pred, CUTS)
kappa, agree = cohen_kappa_score(gh, gp), int((gh == gp).sum())
r, _ = pearsonr(her, pred)
print(f"Fig 3A/B: r {r:.3f}, grade {agree}/{len(gh)}, kappa {kappa:.3f}")

fig = plt.figure(figsize=(DOUBLE, 186 * MM))
H = fig.get_figheight()
# A: field fat %, model vs pathologist
ax = fig.add_axes([0.09, 0.69, 0.3, 0.3 * DOUBLE / H])
lim = 36
for c in CUTS[:2]:
    ax.axvline(c, color=LIGHT, lw=0.6)
    ax.axhline(c, color=LIGHT, lw=0.6)
ax.set_xscale("function", functions=(np.sqrt, np.square))
ax.set_yscale("function", functions=(np.sqrt, np.square))
ax.plot(np.linspace(0, lim, 200), np.linspace(0, lim, 200), color=INK2, lw=0.6, ls="--")
ax.scatter(her, pred, s=13, color=BLUE, edgecolor="white", lw=0.4, zorder=3)
ax.set_xlim(0, lim)
ax.set_ylim(0, lim)
for a_ in (ax.xaxis, ax.yaxis):
    a_.set_major_locator(plt.FixedLocator([0, 1, 5, 10, 20, 30]))
ax.set_xlabel("Pathologist (% fat area)")
ax.set_ylabel("Model (% fat area)")
ax.text(0.04, 0.96, f"36 fields, one dot each\nr = {r:.2f}", transform=ax.transAxes, va="top", fontsize=6.5)
ax.text(0.04, 0.84, "dashed: model = pathologist\ngrey lines: grade cut-offs (5%, 33%)", transform=ax.transAxes,
        va="top", ha="left", fontsize=5.6, color=INK2)
letter(fig, "A", 0.0, 0.965)
# B: grade agreement
ax = fig.add_axes([0.58, 0.69, 0.3, 0.3 * DOUBLE / H])
G = 3
cm = np.zeros((G, G), int)
for a, b in zip(gh, gp):
    cm[a, b] += 1
for i in range(G):
    for j in range(G):
        v = cm[i, j]
        fc = BLUE if (i == j and v) else ("#d6e4f5" if v else "#f2f2f0")
        ax.add_patch(plt.Rectangle((j, G - 1 - i), 0.95, 0.95, color=fc))
        ax.text(j + 0.475, G - 1 - i + 0.475, str(v), ha="center", va="center", fontsize=8.5,
                color="white" if (i == j and v) else (INK if v else GREY), fontweight="bold" if v else "normal")
ax.set_xlim(0, G)
ax.set_ylim(0, G)
ax.set_xticks(np.arange(G) + 0.475, ["0", "1", "2"])
ax.set_yticks(np.arange(G) + 0.475, ["2", "1", "0"])
ax.xaxis.set_ticks_position("top")
ax.xaxis.set_label_position("top")
ax.set_xlabel("Model grade")
ax.set_ylabel("Pathologist grade")
ax.tick_params(length=0)
for s_ in ax.spines.values():
    s_.set_visible(False)
ax.text(G / 2, -0.12, f"Numbers are fields. {agree} of {len(gh)} agree (dark blue), κ = {kappa:.2f}", ha="center", va="top", fontsize=6.5)
letter(fig, "B", 0.5, 0.965)
# C: three methods against the pathologist
methods = []
for name, colr in (("Our model", BLUE), ("Our pseudo-labels", GREY), ("Liver-Quant", ORANGE)):
    if name == "Our model":
        vals = []
        for s in ("", "_s1"):
            m, e = student["r8" + s]
            vals.append(dict(m, r=pearsonr(100 * e.ref_px / e.tissue_px, 100 * e[COL] / e.tissue_px)[0]))
        row = dict(name=name, color=colr, **{k: np.mean([v[k] for v in vals]) for k in ("dice", "missed", "wrong", "r")})
        fat = e8[COL]
    else:
        f, i = ("teacher_fat", "teacher_int") if name == "Our pseudo-labels" else ("lq_fat", "lq_int")
        row = dict(name=name, color=colr, r=pearsonr(100 * other.ref_px / other.tissue_px,
                                                     100 * other[f] / other.tissue_px)[0],
                   **pooled(other[f], other[i], other.ref_px))
        fat = other[f]
    row["grade"] = 100 * (np.digitize(100 * fat / other.tissue_px, CUTS) == gh).mean()
    methods.append(row)
S = pd.DataFrame(methods)
print(S.drop(columns="color").round(3).to_string())
cw, cg, cyy, chh = 0.165, 0.075, 0.425, 0.135
for k, (key, title, fmt, xmax) in enumerate((
        ("dice", "Accuracy (pooled Dice)\nhigher is better", "{:.2f}", 1.0), ("missed", "Missed fat (%)\nlower is better", "{:.0f}", 50),
        ("wrong", "Wrong fat (%)\nlower is better", "{:.0f}", 40), ("r", "Correlation with pathologist (r)\nhigher is better", "{:.2f}", 1.0))):
    ax = fig.add_axes([0.16 + k * (cw + cg), cyy, cw, chh])
    y = np.arange(len(S))[::-1]
    ax.barh(y, S[key], color=S.color, height=0.62)
    for yy, v in zip(y, S[key]):
        ax.text(v + xmax * 0.03, yy, fmt.format(v), va="center", fontsize=6)
    ax.set_xlim(0, xmax * 1.25)
    ax.set_yticks(y, S.name if k == 0 else [""] * len(S), fontsize=6.3)
    ax.tick_params(axis="y", length=0)
    ax.set_title(title, fontsize=6.8, loc="center", pad=4)
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
letter(fig, "C", 0.0, cyy + chh + 0.035)
# D: vessel examples, our pseudo-labels vs Liver-Quant
ex = [("R25-264-30__tile_x022016_y031744", "MASH, vessel"), ("R26-122-10_HE_79__tile_x009216_y014336", "CCl$_4$, central vein")]
s_im, g_im, dx0, dy0 = 0.137, 0.008, 0.075, 0.04
for i, (tid, rowlab) in enumerate(ex):
    img = rgb(V4 / "images" / f"{tid}.png")
    tis = gray(V4 / "tissue" / f"{tid}.png") > 127
    ours = (gray(V4 / "labels" / f"{tid}.png") > 127) & tis
    lq = detect_fat(img, tis, MPP, PUBLISHED) & tis
    pc = lambda m_: 100 * m_.sum() / tis.sum()
    print(f"Fig 3D {tid}: ours {pc(ours):.2f}%  Liver-Quant {pc(lq):.2f}%")
    yy = dy0 + (1 - i) * (s_im * DOUBLE / H + g_im)
    for j, (im, note, head) in enumerate(((img, "", "H&E"), (shade(img, ours, "#4d4d4a", 0.6), f"{pc(ours):.1f}%", "Our pseudo-labels"),
                                          (shade(img, lq, ORANGE), f"{pc(lq):.1f}%", "Liver-Quant"))):
        ax = fig.add_axes([dx0 + j * (s_im + g_im), yy, s_im, s_im * DOUBLE / H])
        ax.imshow(im, interpolation="lanczos")
        image_axes(ax)
        if note:
            tag(ax, note)
        if i == 0:
            ax.set_title(head, fontsize=6.8, loc="center", pad=3)
        if j == 0:
            ax.set_ylabel(rowlab, fontsize=6.3, labelpad=2)
            if i == 0:
                scalebar(ax, 50, MPP, 512, color="black")
letter(fig, "D", 0.0, dy0 + 2 * s_im * DOUBLE / H + g_im + 0.025)
# E, F: whole slides, our detector vs Liver-Quant (same 120 tiles per slide)
D_ = pd.concat([pd.read_csv(f) for f in glob.glob(str(ROOT / "outputs/lq_compare_fir/summary_*.csv"))])
m_ = D_[~D_.slide.str.startswith(("R26-122", "R22-354"))]
c_ = D_[D_.slide.str.startswith("R26-122")]
rho = spearmanr(m_.ours_fat_pct, m_.theirs_fat_pct).statistic
print(f"Fig 3E: {len(m_)} MASH slides rho {rho:.3f}; 3F: {len(c_)} CCl4 ours {c_.ours_fat_pct.mean():.2f} LQ {c_.theirs_fat_pct.mean():.2f}"
      f" LQ higher on {(c_.theirs_fat_pct > c_.ours_fat_pct).sum()}")
ey, eh = dy0 + 0.04, 2 * s_im * DOUBLE / H + g_im - 0.06
ax = fig.add_axes([0.6, ey, 0.17, eh])
ax.plot([0, 22], [0, 22], color=INK2, lw=0.6, ls="--")
ax.scatter(m_.ours_fat_pct, m_.theirs_fat_pct, s=9, color=GREY, edgecolor="white", lw=0.3, zorder=3)
ax.set_xlim(0, 22)
ax.set_ylim(0, 22)
ax.set_xlabel("Our pseudo-labels (% fat area)")
ax.set_ylabel("Liver-Quant (% fat area)")
ax.text(0.05, 0.96, f"{len(m_)} MASH slides, one dot each\nρ = {rho:.3f}\ndashed: equal values", transform=ax.transAxes, va="top", fontsize=6)
ax.grid(color=GRID, lw=0.5)
ax.set_axisbelow(True)
letter(fig, "E", 0.525, ey + eh + 0.02)
ax = fig.add_axes([0.85, ey, 0.13, eh])
for _, rr in c_.iterrows():
    ax.plot([0, 1], [rr.ours_fat_pct, rr.theirs_fat_pct], color=LIGHT, lw=0.5, zorder=1)
ax.scatter(np.zeros(len(c_)), c_.ours_fat_pct, s=8, color=GREY, zorder=3)
ax.scatter(np.ones(len(c_)), c_.theirs_fat_pct, s=8, color=ORANGE, zorder=3)
for x_, col in ((0, "ours_fat_pct"), (1, "theirs_fat_pct")):
    ax.plot([x_ - 0.2, x_ + 0.2], [c_[col].mean()] * 2, color=INK, lw=1.1, zorder=4)
    ax.text(x_ + 0.24, c_[col].mean(), f"{c_[col].mean():.2f}", fontsize=5.8, va="center", color=INK)
ax.set_xticks([0, 1], ["Pseudo-\nlabels", "Liver-\nQuant"])
ax.set_xlabel("line = one slide; bar = mean", fontsize=5.6, color=INK2)
ax.tick_params(axis="x", length=0)
ax.set_xlim(-0.45, 1.65)
ax.set_ylim(0, 1.3)
ax.set_ylabel("False fat, 37 CCl$_4$ slides (%)")
ax.grid(axis="y", color=GRID, lw=0.5)
ax.set_axisbelow(True)
letter(fig, "F", 0.79, ey + eh + 0.02)
save(fig, "ai_mash_fig3")

# ================================================================ Fig 4
ACC = re.compile(r"^(R\d{2}-{1,2}\d{3})")
rows, tiles = [], {}
for mpath in sorted(CENSUS.glob("*/meta.json")):
    d = json.loads(mpath.read_text())
    if d.get("coverage") != "complete":
        continue
    t = pd.read_csv(mpath.parent / "tiles.csv")
    nl = NONLIVER / d["slide"] / "nonliver_tiles.csv"
    if nl.exists():
        f = pd.read_csv(nl, usecols=["tile_x", "tile_y", "flagged"])
        t = t.merge(f, on=["tile_x", "tile_y"], how="left")
        t = t[~t.flagged.fillna(False).astype(bool)]
    tiles[d["slide"]] = t
    rows.append({"slide": d["slide"], "batch": Path(d.get("slide_path", "")).parent.name,
                 "fat": 100 * t.fat_px.sum() / max(t.tissue_px.sum(), 1)})
C = pd.DataFrame(rows)
C["acc"] = C.slide.map(lambda s: ACC.match(s).group(1).replace("--", "-") if ACC.match(s) else s)


def group(r):
    s = r.slide.upper()
    if "CHOW" in s:
        return "Chow"
    if "NASH" in s:
        return "NASH diet"
    if "CCl4" in r.batch:
        return "CCl$_4$"
    if r.acc == "R25-264":
        return "MASH"
    return r.acc


C["group"] = C.apply(group, axis=1)
KNOWN = [("Chow", BLUE), ("NASH diet", ORANGE), ("MASH", ORANGE), ("CCl$_4$", AQUA)]
rest = sorted(g for g in C.group.unique() if g not in dict(KNOWN))
order = [g for g, _ in KNOWN] + rest
fig = plt.figure(figsize=(DOUBLE, 74 * MM))
ax = fig.add_axes([0.075, 0.2, 0.54, 0.68])
rng = np.random.default_rng(0)
for i, g in enumerate(order):
    v = C[C.group == g].fat.clip(lower=0.02)
    ax.scatter(i + rng.uniform(-0.18, 0.18, len(v)), v, s=7, color=dict(KNOWN).get(g, GREY), alpha=0.85, lw=0, zorder=3)
    ax.plot([i - 0.3, i + 0.3], [v.median()] * 2, color=INK, lw=1.1, zorder=4)
ax.set_yscale("log")
ax.set_ylim(0.02, 60)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
ax.axhline(0.5, color=INK2, lw=0.6, ls=":")
ax.set_xticks(range(len(order)), [f"{g}\n(n={int((C.group == g).sum())})" for g in order], fontsize=5.8)
ax.tick_params(axis="x", length=0)
ax.axvline(3.5, color=LIGHT, lw=0.8)
ax.text(3.5 + (len(rest) + 1) / 2, 38, "Group labels needed", ha="center", va="center", fontsize=6.3, color=INK2)
ax.text(1.5, 38, "one dot = one slide, bar = median", ha="center", va="center", fontsize=6.3, color=INK2)
ax.text(len(order) - 0.45, 0.43, "0.5%", ha="right", va="top", fontsize=5.8, color=INK2)
ax.set_ylabel("Steatosis per slide (% fat area, log)")
ax.grid(axis="y", color=GRID, lw=0.5)
ax.set_axisbelow(True)
letter(fig, "A", 0.0, 0.93)
cmap = mcolors.LinearSegmentedColormap.from_list("fat", ["#f3faf3", "#a5d6a7", "#2e7d32", "#0b3d0b"])
norm = mcolors.PowerNorm(0.5, vmin=0, vmax=35)
for k, (g, _) in enumerate(KNOWN):
    gg = C[C.group == g]
    s = gg.iloc[(gg.fat - gg.fat.median()).abs().argsort().iloc[0]]
    t = tiles[s.slide]
    cx, cy = (t.tile_x // 512).astype(int), (t.tile_y // 512).astype(int)
    img = np.full((cy.max() - cy.min() + 1, cx.max() - cx.min() + 1), np.nan)
    img[cy - cy.min(), cx - cx.min()] = 100 * t.fat_fraction
    a = fig.add_axes([0.665 + (k % 2) * 0.165, 0.53 - (k // 2) * 0.4, 0.15, 0.34])
    a.imshow(np.ma.masked_invalid(img), cmap=cmap, norm=norm, interpolation="nearest")
    a.set_axis_off()
    fig.text(0.665 + (k % 2) * 0.165 + 0.075, 0.88 - (k // 2) * 0.4, f"{g} ({s.fat:.1f}%)", fontsize=6.5, ha="center", va="bottom")
letter(fig, "B", 0.64, 0.93)
cax = fig.add_axes([0.72, 0.08, 0.2, 0.025])
cb = plt.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
cb.set_ticks([0, 5, 15, 35])
cb.ax.tick_params(labelsize=5.5, length=2)
cb.outline.set_linewidth(0.5)
cb.set_label("% fat area per tile", fontsize=6)
save(fig, "ai_mash_fig4")
summ = C.groupby("group").fat.agg(["count", "median", "min", "max"]).round(2)
print(summ.to_string())
summ.to_csv(F3.parent / "ai_mash_census_groups.csv")
