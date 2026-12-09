"""Figure 10: the first pathologist round.

A  how she calls objects against the teacher, by object size (her 46 work fields)
B  where her fat comes from and what she removed, as shares of area
C  the primary endpoint: each arm against the same students without her input,
   paired by field on her 24 held-back fields, per seed and pooled
D  the safety checks those arms are gated on: worst CCl4 slide and highest chow mouse

Sources: outputs/hitl/ingested/r1_path/objects_joined.pkl (her verdicts joined to
the teacher's candidates), outputs/hitl/ledger/tiles/r1_path.csv (per-field Dice),
outputs/unet/<run>/*/summary.json (floor and external checks),
outputs/hitl/floorcal/report.json (the CCl4-calibrated operating point, if present).
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import BLUE, DOUBLE, GREY, INK, INK2, LIGHT, MM, ORANGE, AQUA, letter, save

ROOT = Path(__file__).resolve().parents[2]
OBJ = ROOT / "outputs/hitl/ingested/r1_path/objects_joined.pkl"
TILES = ROOT / "outputs/hitl/ledger/tiles/r1_path.csv"
UNET = ROOT / "outputs/unet"
FLOOR = ROOT / "outputs/hitl/floorcal/report.json"

d = pd.read_pickle(OBJ)
d["her_fat"] = (d.verdict == "fat_macro") | ((d.verdict == "UNCHANGED") & (d.tclass == "macro"))
d["teach_fat"] = d.tclass == "macro"
w = d[d.role != "reference"].copy()

fig = plt.figure(figsize=(DOUBLE, 128 * MM))
gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.15], height_ratios=[1, 1.05],
                      wspace=0.95, hspace=0.62, left=0.085, right=0.985, top=0.95, bottom=0.08)

# ---------------- A: share called fat by size ----------------
ax = fig.add_subplot(gs[0, 0])
bins = [10, 20, 30, 40, 60, 80, 150, 400, 1e9]
labels = ["10–20", "20–30", "30–40", "40–60", "60–80", "80–150", "150–400", ">400"]
w["ab"] = pd.cut(w.area, bins, labels=labels, right=True)
g = w.groupby("ab", observed=True).agg(n=("id", "size"), her=("her_fat", "mean"), teach=("teach_fat", "mean"))
x = np.arange(len(g))
ax.axvspan(-0.5, 2.5, color=LIGHT, alpha=0.35, lw=0)
ax.text(1.0, 0.97, "under the teacher's\n40 µm² floor", ha="center", va="top", fontsize=6, color=INK2)
ax.plot(x, g.teach, "-o", color=GREY, ms=3.5, lw=1.2, label="rule-based teacher")
ax.plot(x, g.her, "-o", color=BLUE, ms=3.5, lw=1.2, label="pathologist")
ax.set_xticks(x); ax.set_xticklabels(labels, rotation=35, ha="right")
ax.set_ylim(0, 1.0); ax.set_ylabel("share of objects called macro fat")
ax.set_xlabel("object area (µm²)")
ax.grid(axis="y", lw=0.4, color="#e6e5e1")
ax.legend(loc="upper right", fontsize=6)
for xi, n in zip(x, g.n):
    ax.text(xi, 0.02, f"{n}", ha="center", va="bottom", fontsize=5, color=INK2)
letter(ax, "A", x=-0.16)

# ---------------- B: area decomposition ----------------
ax = fig.add_subplot(gs[0, 1])
A_her = w[w.her_fat].area.sum(); A_t = w[w.teach_fat].area.sum()
add = w[w.her_fat & ~w.teach_fat].copy()
grp = {"ragged outline": ["low_circularity", "low_solidity"], "below 40 µm²": ["small_white_object"],
       "split ensemble vote": ["minority_vote"], "elongated / at tile edge": ["elongated", "part_outside_label"]}
def bucket(r):
    for k, v in grp.items():
        if r in v:
            return k
    return "other"
add["b"] = add.reason.map(bucket)
adds = (add.groupby("b").area.sum() / A_her).reindex(list(grp) + ["other"]).fillna(0)
rem = w[~w.her_fat & w.teach_fat]
rems = (rem.groupby("verdict").area.sum() / A_t)
rem_map = {"vessel": "vessel or sinusoid", "fat_micro": "microvesicular", "clearing": "clearing / ballooning"}
rems = rems.rename(index=rem_map)
rows_add = list(adds.items()); rows_rem = [(k, rems.get(k, 0.0)) for k in rem_map.values()]
ylab, vals, cols = [], [], []
for k, v in rows_add:
    ylab.append(k); vals.append(v); cols.append(BLUE)
for k, v in rows_rem:
    ylab.append(k); vals.append(v); cols.append(ORANGE)
y = np.arange(len(ylab))[::-1]
ax.barh(y, vals, color=cols, height=0.62)
for yi, v in zip(y, vals):
    ax.text(v + 0.004, yi, f"{100 * v:.0f}%", va="center", fontsize=6, color=INK)
ax.set_yticks(y); ax.set_yticklabels(ylab)
ax.set_xlim(0, max(vals) * 1.25); ax.set_xlabel("share of area")
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{100 * v:.0f}%"))
n_add = len(rows_add)
ax.text(0.99, y[0] + 0.55, f"added by her: {100 * add.area.sum() / A_her:.0f}% of her fat area",
        ha="right", va="bottom", fontsize=6.5, color=BLUE, transform=ax.get_yaxis_transform())
ax.text(0.99, y[n_add] + 0.55, f"removed by her: {100 * rem.area.sum() / A_t:.0f}% of the teacher's fat area",
        ha="right", va="bottom", fontsize=6.5, color=ORANGE, transform=ax.get_yaxis_transform())
letter(ax, "B", x=-0.42)

# ---------------- C: primary endpoint, all 36 held-back fields ----------------
# Students graded on Fir (mashpath.hitl.floorcal, outputs/hitl/floorcal_fir3):
# output >= 0.5, predicted components under 150 px dropped, each field by the
# fold that held its batch out.
F3 = ROOT / "outputs/hitl/floorcal_fir3"
def per_field(name):
    e = pd.read_pickle(F3 / f"{name}.pkl")
    e = e[e.set == "expert"].set_index("tile_id")
    ss = e["fat_0.5_150"] + e.ref_px
    return pd.DataFrame({"dice": np.where(ss == 0, 1.0, 2 * e["int_0.5_150"] / ss.where(ss > 0, 1)),
                         "slide": e.slide}, index=e.index)
PF = {n: per_field(n) for n in ["v4", "v4_s1", "corr", "corr_s1", "r8", "r8_s1"]}
ax = fig.add_subplot(gs[1, 0])
rng = np.random.default_rng(0)
def paired(a, b, n=4000):
    dd = pd.concat([PF[x].dice for x in a], axis=1).mean(axis=1) - pd.concat([PF[x].dice for x in b], axis=1).mean(axis=1)
    sl = PF[a[0]].slide.reindex(dd.index); S = sl.unique()
    by = {k: dd[sl == k].to_numpy() for k in S}
    bs = [np.concatenate([by[k] for k in rng.choice(S, len(S))]).mean() for _ in range(n)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return dd.mean(), lo, hi
rows = [("same student, second seed (noise)", ["v4_s1"], ["v4"], GREY),
        ("corrector fitted on round 1", ["corr", "corr_s1"], ["v4", "v4_s1"], ORANGE),
        ("corrector fitted on rounds 1 + 2", ["r8", "r8_s1"], ["v4", "v4_s1"], ORANGE)]
yy = np.arange(len(rows))[::-1]
txt = []
for yi, (lab, a_, b_, c) in zip(yy, rows):
    m, lo, hi = paired(a_, b_)
    ax.plot([lo, hi], [yi, yi], color=c, lw=1.4, solid_capstyle="round")
    ax.plot([m], [yi], "o", color=c, ms=5, mec="white", mew=0.8)
    for s_a, s_b, off in ((a_[:1], b_[:1], 0.22), (a_[1:], b_[1:], -0.22)):
        if s_a and s_b:
            ms_, _, _ = paired(s_a, s_b, n=10)
            ax.plot([ms_], [yi + off], "|", color=c, ms=5, mew=1)
    txt.append((yi, f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]"))
ax.axvline(0, color=INK2, lw=0.7)
ax.set_yticks(yy); ax.set_yticklabels([r[0] for r in rows])
ax.set_xlabel("Δ Dice to her 36 held-back fields vs the students without her input")
ax.set_xlim(-0.03, 0.07)
for yi, s_ in txt:
    ax.text(1.02, yi, s_, ha="left", va="center", fontsize=5.8, color=INK, transform=ax.get_yaxis_transform())
ax.text(0.0, 1.03, "dot and bar: two seeds pooled, 95% slide bootstrap; ticks: each seed", transform=ax.transAxes,
        ha="left", va="bottom", fontsize=5.8, color=INK2)
ax.grid(axis="x", lw=0.4, color="#e6e5e1")
letter(ax, "C", x=-0.6)

# ---------------- D: safety, same students ----------------
ax = fig.add_subplot(gs[1, 1])
rep = json.loads((F3 / "report_all.json").read_text())
arms = [("students without her input", ["v4", "v4_s1"], GREY),
        ("corrector, round 1", ["corr", "corr_s1"], ORANGE),
        ("corrector, rounds 1 + 2", ["r8", "r8_s1"], ORANGE)]
ya = np.arange(len(arms))[::-1]
for yi, (lab, runs, c) in zip(ya, arms):
    for r in runs:
        v = rep[r]["default"]
        ax.plot([v["ccl4_worst"]], [yi + 0.13], "o", color=c, ms=4.5, mec="white", mew=0.6)
        ax.plot([v["chow_max"]], [yi - 0.13], "s", color=c, ms=4.0, mec="white", mew=0.6, alpha=0.75)
ax.axvline(0.35, color=ORANGE, lw=0.8, ls="--")
ax.text(0.35, ya[0] + 0.62, "CCl₄ gate 0.35%", color=ORANGE, fontsize=6, ha="left", va="bottom")
ax.set_xscale("log"); ax.set_xlim(0.08, 1.0)
ax.set_xticks([0.1, 0.35, 1]); ax.set_xticklabels(["0.1", "0.35", "1"])
ax.set_yticks(ya); ax.set_yticklabels([a[0] for a in arms])
ax.set_xlabel("false fat on fat-free tissue, % of tissue (log)")
ax.plot([], [], "o", color=INK2, ms=4, label="worst CCl₄ slide")
ax.plot([], [], "s", color=INK2, ms=4, label="highest chow mouse")
ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.86), fontsize=6)
ax.grid(axis="x", lw=0.4, color="#e6e5e1")
letter(ax, "D", x=-0.62)

save(fig, "fig10_pathologist")
