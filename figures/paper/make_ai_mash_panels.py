"""Steatosis panels for the lab's joint AI-MASH manuscript layout (Dongdong's
AI-MASHpaperStructure_20261209.docx): the panels that layout asks for and the
existing figures do not already show.

  ai_mash_fig2_training   Fig 2 ask: accuracy, missed-fat % and wrong-fat %
                          over the training stages (rule-based pseudo-labels ->
                          U-Net on them -> + pathologist round 1 -> + round 2),
                          plus the steatosis-specific check (false fat on
                          fat-free liver, where vessel lumens are the error).
  ai_mash_fig3_pathologist  Fig 3 ask (1): field fat % and steatosis grade,
                          model vs the pathologist, 36 held-back fields.
  ai_mash_fig3_software   Fig 3 ask (2): our model, our rule-based detector and
                          Liver-Quant (published, open) scored against the same
                          36 fields of the pathologist.
  ai_mash_fig4_models     Fig 4 ask: fat per mouse by experiment from the
                          whole-slide census, and one whole-slide map per group.

Scoring is the primary endpoint's rule throughout: a field's pixels inside her
tissue mask; the U-Net output at >= 0.5 with predicted components under 150 px
dropped; each held-back field predicted by the fold that held its staining
batch out. Pooled = summed over the pixels of all 36 fields.
  accuracy  pooled Dice with her fat
  missed    share of her fat pixels the method does not call (1 - recall)
  wrong     share of the method's fat pixels she does not call (1 - precision)

Sources: outputs/hitl/floorcal_fir3/{v4,corr,r8}{,_s1}.pkl and report_all.json
(students, graded on Fir); her answer key outputs/hitl/reference/r2_path;
teacher labels outputs/dataset_v4_local{,_reserved}/labels; Liver-Quant re-run
here (mashpath.baselines.liverquant_fat, published preset); census
outputs/viewer_final/<slide>/{meta.json,tiles.csv} with the non-liver flags.

    .venv/bin/python figures/paper/make_ai_mash_panels.py
"""
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from scipy.stats import pearsonr
from sklearn.metrics import cohen_kappa_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import AQUA, BLUE, DOUBLE, GREY, INK, INK2, LIGHT, MM, ORANGE, save

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
F3 = ROOT / "outputs/hitl/floorcal_fir3"
REF = ROOT / "outputs/hitl/reference/r2_path"
V4 = ROOT / "outputs/dataset_v4_local"
V4R = ROOT / "outputs/dataset_v4_local_reserved"
CENSUS = ROOT / "outputs/viewer_final"
NONLIVER = ROOT / "outputs/hitl/nonliver/wholeslide"
COL = "fat_0.5_150"
INT = "int_0.5_150"
CUTS = [5, 33, 66]          # NASH-CRN steatosis grade cut-offs, % fat


def gray(p):
    return cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)


# ---------------------------------------------------------------- students
def load(run):
    return pd.read_pickle(F3 / f"{run}.pkl")


STAGES = [("v4", "U-Net"), ("corr", "Round\n1"), ("r8", "Round\n2")]
X0 = "Pseudo-\nlabels"
REPORT = json.loads((F3 / "report_all.json").read_text())


def pooled(fat, inter, ref):
    F, I, R = fat.sum(), inter.sum(), ref.sum()
    return {"dice": 2 * I / (F + R), "missed": 100 * (1 - I / R), "wrong": 100 * (1 - I / F)}


student = {}
for run, _ in STAGES:
    for s in ("", "_s1"):
        d = load(run + s)
        e = d[d.set == "expert"].set_index("tile_id")
        m = pooled(e[COL], e[INT], e.ref_px)
        rep = REPORT[run + s]["default"]
        m.update(ccl4_worst=rep["ccl4_worst"], chow_max=rep["chow_max"])
        student[run + s] = (m, e)

# ---------------------------------------------------------------- teacher + Liver-Quant on her 36 fields
cache = F3.parent / "ai_mash_ref36_teacher_lq.csv"
if cache.exists():
    other = pd.read_csv(cache)
else:
    from mashpath.baselines.liverquant_fat import PUBLISHED, detect_fat
    rows = []
    for i in pd.read_csv(REF / "manifest.csv").id:
        rgb = cv2.cvtColor(cv2.imread(str(REF / "images" / f"{i}.png")), cv2.COLOR_BGR2RGB)
        tis = gray(REF / "tissue" / f"{i}.png") > 127
        ref = (gray(REF / "labels" / f"{i}.png") > 127) & tis
        t = (gray(V4 / "labels" / f"{i}.png") > 127) & tis
        lq = detect_fat(rgb, tis, 0.4953, PUBLISHED) & tis
        rows.append(dict(tile_id=i, tissue_px=int(tis.sum()), ref_px=int(ref.sum()),
                         teacher_fat=int(t.sum()), teacher_int=int((t & ref).sum()),
                         lq_fat=int(lq.sum()), lq_int=int((lq & ref).sum())))
    other = pd.DataFrame(rows)
    other.to_csv(cache, index=False)
other = other.set_index("tile_id")
e0 = student["v4"][1]
assert (other.loc[e0.index, "ref_px"].values == e0.ref_px.values).all(), "answer key mismatch"

teacher = pooled(other.teacher_fat, other.teacher_int, other.ref_px)
lq = pooled(other.lq_fat, other.lq_int, other.ref_px)

# teacher's false fat on the same fat-free tissue the students are checked on
d = load("v4")
cc = d[d.set == "ccl4"][["tile_id", "slide"]].drop_duplicates()
cc["fat"] = [int(((gray(V4 / "labels" / f"{t}.png") > 127) & (gray(V4 / "tissue" / f"{t}.png") > 127)).sum())
             for t in cc.tile_id]
cc["tis"] = [int((gray(V4 / "tissue" / f"{t}.png") > 127).sum()) for t in cc.tile_id]
g = cc.groupby("slide")[["fat", "tis"]].sum()
teacher["ccl4_worst"] = float((100 * g.fat / g.tis).max())
rv = d[(d.set == "reserved") & (d.diet == "chow")][["tile_id", "slide"]].drop_duplicates()
rv["fat"] = [int(((gray(V4R / "labels" / f"{t}.png") > 127) & (gray(V4R / "tissue" / f"{t}.png") > 127)).sum())
             for t in rv.tile_id]
rv["tis"] = [int((gray(V4R / "tissue" / f"{t}.png") > 127).sum()) for t in rv.tile_id]
g = rv.groupby("slide")[["fat", "tis"]].sum()
teacher["chow_max"] = float((100 * g.fat / g.tis).max())

print("teacher", {k: round(v, 3) for k, v in teacher.items()})
print("liverquant", {k: round(v, 3) for k, v in lq.items()})
for k, (m, _) in student.items():
    print(k, {kk: round(v, 3) for kk, v in m.items()})


# ================================================================ Fig 2: training stages
def stage_axes(ax, key, ylabel, fmt, lower_better):
    xs = np.arange(len(STAGES) + 1)
    ax.scatter([0], [teacher[key]], s=22, color=GREY, zorder=3)
    means = [teacher[key]]
    for j, (run, _) in enumerate(STAGES, start=1):
        v = [student[run][0][key], student[run + "_s1"][0][key]]
        ax.scatter([j - 0.06, j + 0.06], v, s=9, color=BLUE, alpha=0.45, lw=0, zorder=3)
        means.append(np.mean(v))
    ax.plot(xs[1:], means[1:], color=BLUE, lw=1.2, zorder=2)
    ax.plot(xs[:2], means[:2], color=GREY, lw=0.9, ls=(0, (2, 1.5)), zorder=1)
    ax.scatter(xs[1:], means[1:], s=20, color=BLUE, zorder=4)
    for x, v in zip(xs, means):
        ax.annotate(fmt(v), (x, v), textcoords="offset points", xytext=(0, 7 if lower_better else -11),
                    ha="center", fontsize=6, color=INK2 if x == 0 else BLUE, fontweight="bold")
    ax.set_xticks(xs, [X0] + [s for _, s in STAGES], fontsize=5.8)
    ax.set_xlim(-0.45, len(STAGES) + 0.45)
    ax.set_title(ylabel + ("\n(lower is better)" if lower_better else "\n(higher is better)"),
                 fontsize=6.6, color=INK, pad=4, loc="center")
    ax.grid(axis="y")
    ax.set_axisbelow(True)


fig, axs = plt.subplots(1, 4, figsize=(DOUBLE, 56 * MM), gridspec_kw={"wspace": 0.38})
stage_axes(axs[0], "dice", "Accuracy: Dice with her fat", lambda v: f"{v:.2f}", False)
axs[0].set_ylim(0.62, 0.84)
fig.supxlabel("training stage  (Round 1, Round 2 = retrained after each pathologist correction round)",
              fontsize=6, color=INK2, y=-0.03)
stage_axes(axs[1], "missed", "Missed fat, % of hers", lambda v: f"{v:.0f}%", True)
axs[1].set_ylim(0, 45)
stage_axes(axs[2], "wrong", "Wrong fat, % of its own", lambda v: f"{v:.0f}%", True)
axs[2].set_ylim(0, 25)
ax = axs[3]
xs = np.arange(len(STAGES) + 1)
for key, mk, lab in (("ccl4_worst", "o", "worst CCl$_4$ slide"), ("chow_max", "s", "highest chow mouse")):
    ax.scatter([0], [teacher[key]], marker=mk, s=16, color=GREY, zorder=3)
    for j, (run, _) in enumerate(STAGES, start=1):
        v = [REPORT[run]["default"][key], REPORT[run + "_s1"]["default"][key]]
        ax.scatter([j - 0.07, j + 0.07], v, marker=mk, s=14, color=BLUE, alpha=0.75, lw=0, zorder=3,
                   label=lab if j == 1 else None)
ax.axhline(0.35, color=ORANGE, lw=0.8, ls="--")
ax.text(-0.4, 0.36, "CCl$_4$ gate 0.35%", color=ORANGE, fontsize=5.6, ha="left", va="bottom")
ax.set_ylim(0, 0.62)
ax.set_xticks(xs, [X0] + [s for _, s in STAGES], fontsize=5.8)
ax.set_xlim(-0.45, len(STAGES) + 0.45)
ax.set_title("False fat, fat-free liver %\n(lower is better)", fontsize=6.6, pad=4, loc="center")
ax.legend(loc="upper left", fontsize=5.6, handletextpad=0.2, borderaxespad=0.1, ncol=1)
ax.grid(axis="y")
ax.set_axisbelow(True)
for a in axs:
    a.tick_params(axis="x", length=0)
save(fig, "ai_mash_fig2_training")

# ================================================================ Fig 3 (1): model vs pathologist
m8, e8 = student["r8"]
her = 100 * e8.ref_px / e8.tissue_px
pred = 100 * e8[COL] / e8.tissue_px
gh, gp = np.digitize(her, CUTS), np.digitize(pred, CUTS)
kappa = cohen_kappa_score(gh, gp)
agree = int((gh == gp).sum())
r, _ = pearsonr(her, pred)
fig = plt.figure(figsize=(DOUBLE, 62 * MM))
gs = fig.add_gridspec(1, 2, width_ratios=[1, 1], wspace=0.55, left=0.06, right=0.9, top=0.86, bottom=0.17)
ax = fig.add_subplot(gs[0, 0])
lim = max(her.max(), pred.max()) * 1.08
for c in CUTS[:2]:
    ax.axvline(c, color=LIGHT, lw=0.6)
    ax.axhline(c, color=LIGHT, lw=0.6)
ax.set_xscale("function", functions=(np.sqrt, np.square))
ax.set_yscale("function", functions=(np.sqrt, np.square))
ax.plot(np.linspace(0, lim, 200), np.linspace(0, lim, 200), color=INK2, lw=0.6, ls="--")
ax.scatter(her, pred, s=14, color=BLUE, edgecolor="white", lw=0.4, zorder=3)
ax.set_xlim(0, lim)
ax.set_ylim(0, lim)
ax.set_aspect("equal")
for a_ in (ax.xaxis, ax.yaxis):
    a_.set_major_locator(plt.FixedLocator([0, 1, 5, 10, 20, 30]))
ax.set_xlabel("pathologist, fat % of field (square-root axis)")
ax.set_ylabel("model, fat % of field")
ax.text(0.04, 0.96, f"36 held-back fields\nPearson r = {r:.2f}", transform=ax.transAxes, va="top", ha="left", fontsize=6.5)
ax.set_title("Field fat fraction", fontsize=7)
ax = fig.add_subplot(gs[0, 1])
G = 3
cm = np.zeros((G, G), int)
for a, b in zip(gh, gp):
    cm[a, b] += 1
for i in range(G):
    for j in range(G):
        v = cm[i, j]
        fc = BLUE if (i == j and v) else ("#d6e4f5" if v else "#f2f2f0")
        ax.add_patch(plt.Rectangle((j, G - 1 - i), 0.96, 0.96, color=fc))
        ax.text(j + 0.48, G - 1 - i + 0.48, str(v) if v else "–", ha="center", va="center",
                fontsize=9 if v else 7, color="white" if (i == j and v) else (INK if v else GREY),
                fontweight="bold" if v else "normal")
ax.set_xlim(0, G)
ax.set_ylim(0, G)
ax.set_xticks(np.arange(G) + 0.48, ["0", "1", "2"])
ax.set_yticks(np.arange(G) + 0.48, ["2 (33–66%)", "1 (5–33%)", "0 (<5%)"])
ax.xaxis.set_ticks_position("top")
ax.xaxis.set_label_position("top")
ax.set_xlabel("model grade")
ax.set_ylabel("pathologist grade")
ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)
ax.text(G / 2, -0.28, f"{agree} of {len(gh)} fields same grade ({100 * agree / len(gh):.0f}%);  Cohen's κ = {kappa:.2f}",
        ha="center", va="top", fontsize=6.5)
save(fig, "ai_mash_fig3_pathologist")
print(f"fig3a: r {r:.3f}, agree {agree}/{len(gh)}, kappa {kappa:.3f}")

# ================================================================ Fig 3 (2): vs available software, on her fields
def grade_agree(fat, tis, ref):
    a = np.digitize(100 * ref / tis, CUTS)
    b = np.digitize(100 * fat / tis, CUTS)
    return 100 * (a == b).mean(), cohen_kappa_score(a, b), pearsonr(100 * ref / tis, 100 * fat / tis)[0]


rowsS = []
for name, fat, inter, colr in (
        ("Our model\n(U-Net, final recipe)", None, None, BLUE),
        ("Our rule-based\ndetector (teacher)", other.teacher_fat, other.teacher_int, GREY),
        ("Liver-Quant\n(published, open)", other.lq_fat, other.lq_int, ORANGE)):
    if fat is None:
        vals = []
        for s in ("", "_s1"):
            m, e = student["r8" + s]
            ga, k, rr = grade_agree(e[COL], e.tissue_px, e.ref_px)
            vals.append(dict(m, grade=ga, kappa=k, r=rr))
        rowsS.append(dict(name=name, color=colr, **{k: np.mean([v[k] for v in vals]) for k in vals[0]}))
    else:
        o = other.loc[e8.index]
        m = pooled(o[fat.name], o[inter.name], o.ref_px)
        ga, k, rr = grade_agree(o[fat.name], o.tissue_px, o.ref_px)
        rowsS.append(dict(name=name, color=colr, grade=ga, kappa=k, r=rr, **m))
S = pd.DataFrame(rowsS)
print(S.drop(columns="color").round(3).to_string())
fig, axs = plt.subplots(1, 5, figsize=(DOUBLE, 46 * MM), gridspec_kw={"wspace": 0.5})
for ax, (key, title, fmt, lim) in zip(axs, (
        ("dice", "Accuracy:\nDice with her fat", "{:.2f}", 1.0),
        ("missed", "Missed fat,\n% of hers", "{:.0f}%", 50),
        ("wrong", "Wrong fat,\n% of its own", "{:.0f}%", 40),
        ("r", "Correlation r,\nfield fat %", "{:.2f}", 1.0),
        ("grade", "Same steatosis\ngrade, % of fields", "{:.0f}%", 100))):
    y = np.arange(len(S))[::-1]
    ax.barh(y, S[key], color=S.color, height=0.62)
    for yy, v in zip(y, S[key]):
        ax.text(v + lim * 0.02, yy, fmt.format(v), va="center", fontsize=6)
    ax.set_xlim(0, lim * 1.22)
    ax.set_yticks(y, S.name if ax is axs[0] else [""] * len(S), fontsize=6)
    ax.tick_params(axis="y", length=0)
    ax.set_title(title, fontsize=6.6, pad=5)
    ax.grid(axis="x")
    ax.set_axisbelow(True)
save(fig, "ai_mash_fig3_software")

# ================================================================ Fig 4: mouse models from the census
ACC = re.compile(r"^(R\d{2}-{1,2}\d{3})")
rows = []
tiles = {}
for mpath in sorted(CENSUS.glob("*/meta.json")):
    d = json.loads(mpath.read_text())
    if d.get("coverage") != "complete":
        continue
    t = pd.read_csv(mpath.parent / "tiles.csv")
    nl = NONLIVER / d["slide"] / "nonliver_tiles.csv"
    if nl.exists():
        f = pd.read_csv(nl, usecols=["tile_x", "tile_y", "flagged"])
        t = t.merge(f, on=["tile_x", "tile_y"], how="left")
        t["flagged"] = t.flagged.fillna(False).astype(bool)
        t = t[~t.flagged]
    tiles[d["slide"]] = t
    rows.append({"slide": d["slide"], "batch": Path(d.get("slide_path", "")).parent.name,
                 "fat": 100 * t.fat_px.sum() / max(t.tissue_px.sum(), 1)})
C = pd.DataFrame(rows)
C["acc"] = C.slide.map(lambda s: ACC.match(s).group(1).replace("--", "-") if ACC.match(s) else s)


def group(r):
    s = r.slide.upper()
    if "CHOW" in s:
        return "Chow control"
    if "NASH" in s:
        return "NASH diet"
    if "CCl4" in r.batch:
        return "CCl$_4$ fibrosis"
    if r.acc == "R25-264":
        return "MASH model"
    return r.acc


C["group"] = C.apply(group, axis=1)
KNOWN = [("Chow control", BLUE), ("NASH diet", ORANGE), ("MASH model", ORANGE), ("CCl$_4$ fibrosis", AQUA)]
rest = sorted([g for g in C.group.unique() if g not in dict(KNOWN)])
order = [g for g, _ in KNOWN] + rest
cols = dict(KNOWN)
NOTE = {"Chow control": "R22-354, 4 mice\n(never trained on)", "NASH diet": "R22-354, 4 mice\n(never trained on)",
        "MASH model": "R25-264", "CCl$_4$ fibrosis": "R26-122"}
SHORT = {"Chow control": "Chow\ncontrol", "NASH diet": "NASH\ndiet", "MASH model": "MASH\nmodel", "CCl$_4$ fibrosis": "CCl$_4$\nfibrosis"}
fig = plt.figure(figsize=(DOUBLE, 72 * MM))
gs = fig.add_gridspec(1, 2, width_ratios=[1.45, 1], wspace=0.12, left=0.075, right=0.99, top=0.95, bottom=0.16)
ax = fig.add_subplot(gs[0, 0])
rng = np.random.default_rng(0)
for i, g in enumerate(order):
    v = C[C.group == g].fat.clip(lower=0.02)
    c = cols.get(g, GREY)
    ax.scatter(i + rng.uniform(-0.18, 0.18, len(v)), v, s=8, color=c, alpha=0.8, lw=0, zorder=3)
    ax.plot([i - 0.3, i + 0.3], [v.median()] * 2, color=INK, lw=1.1, zorder=4)
ax.set_yscale("log")
ax.set_ylim(0.02, 90)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
ax.axhline(0.5, color=INK2, lw=0.6, ls=":")
ax.text(len(order) - 0.45, 0.42, "0.5%", fontsize=5.5, color=INK2, ha="right", va="top")
ax.set_xticks(range(len(order)), [f"{SHORT.get(g, g)}\nn = {int((C.group == g).sum())}" for g in order], fontsize=5.6)
ax.tick_params(axis="x", length=0)
ax.axvline(3.5, color=LIGHT, lw=0.8)
ax.text(1.5, 40, "experiment known\nfrom the slide names", ha="center", va="center", fontsize=6, color=INK)
ax.text(3.5 + (len(rest) + 1) / 2, 40, "other cohorts, by accession:\nmodel / treatment not yet keyed", ha="center", va="center", fontsize=6, color=INK2)
ax.set_ylabel("macrovesicular fat per slide, % (log)")
ax.grid(axis="y")
ax.set_axisbelow(True)

# one whole-slide fat map per known group, the slide nearest its group median
sub = gs[0, 1].subgridspec(2, 2, wspace=0.05, hspace=0.32)
cmap = mcolors.LinearSegmentedColormap.from_list("fat", ["#f3faf3", "#a5d6a7", "#2e7d32", "#0b3d0b"])
norm = mcolors.PowerNorm(0.5, vmin=0, vmax=35)
for k, (g, _) in enumerate(KNOWN):
    gg = C[C.group == g]
    s = gg.iloc[(gg.fat - gg.fat.median()).abs().argsort().iloc[0]]
    t = tiles[s.slide]
    cx, cy = (t.tile_x // 512).astype(int), (t.tile_y // 512).astype(int)
    img = np.full((cy.max() - cy.min() + 1, cx.max() - cx.min() + 1), np.nan)
    img[cy - cy.min(), cx - cx.min()] = 100 * t.fat_fraction
    a = fig.add_subplot(sub[k // 2, k % 2])
    a.imshow(np.ma.masked_invalid(img), cmap=cmap, norm=norm, interpolation="nearest")
    a.set_xticks([])
    a.set_yticks([])
    for sp in a.spines.values():
        sp.set_visible(False)
    a.set_title(f"{g}: {s.fat:.2f}%", fontsize=6.2, pad=2)
cax = fig.add_axes([0.66, 0.08, 0.25, 0.022])
cb = plt.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
cb.set_ticks([0, 5, 15, 35])
cb.ax.tick_params(labelsize=5.5, length=2)
cb.set_label("fat % per 254 µm tile (≥ 35% saturates)", fontsize=5.8)
save(fig, "ai_mash_fig4_models")
summ = C.groupby("group").fat.agg(["count", "median", "min", "max"]).round(2)
print(summ.to_string())
summ.to_csv(F3.parent / "ai_mash_census_groups.csv")
