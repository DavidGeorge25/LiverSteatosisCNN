"""Slide-sized charts for the pathologist round-1 talk (16:9, large type).

Same sources as Figure 10, drawn for a projector: one message per chart.
Writes figures/paper/slides_r1/*.png.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import pearsonr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import BLUE, GREY, INK, INK2, LIGHT, ORANGE  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "slides_r1"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 15, "axes.labelsize": 16, "xtick.labelsize": 14,
                     "ytick.labelsize": 14, "legend.fontsize": 14, "axes.linewidth": 1.0,
                     "lines.linewidth": 2.2})
W, H = 12.8, 6.4


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=170, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print("wrote", name)


# ---------- 1. AI fat % vs her fat %, per held-back field ----------
# All 36 held-back fields (rounds 1 + 2), graded on Fir by mashpath.hitl.floorcal:
# "v4" = students without her input, "path_corr" = corrector fitted on both rounds (r8).
F3 = ROOT / "outputs/hitl/floorcal_fir3"
def _fields(run, label):
    e = pd.read_pickle(F3 / f"{run}.pkl")
    e = e[e.set == "expert"]
    return pd.DataFrame({"model": label, "tile_id": e.tile_id,
                         "her": 100 * e.ref_px / e.tissue_px, "pred": 100 * e["fat_0.5_150"] / e.tissue_px})
t = pd.concat([_fields("v4", "v4"), _fields("r8", "path_corr")], ignore_index=True)
fig, axes = plt.subplots(1, 2, figsize=(W, H), sharex=True, sharey=True)
for ax, (m, title, c) in zip(axes, [("v4", "Before her input", GREY),
                                    ("path_corr", "After learning from her corrections", ORANGE)]):
    g = t[t.model == m]
    r = pearsonr(g.pred, g.her)[0]
    mae = (g.pred - g.her).abs().mean()
    ax.plot([0, 35], [0, 35], color=INK2, lw=1, ls="--")
    ax.scatter(g.her, g.pred, s=70, color=c, edgecolor="white", linewidth=1, zorder=3)
    ax.set_title(title, fontsize=16, loc="left", color=INK)
    ax.text(0.04, 0.95, f"r = {r:.2f}\naverage error {mae:.1f} points", transform=ax.transAxes,
            va="top", fontsize=15, color=INK)
    ax.set_xlim(-1, 35); ax.set_ylim(-1, 35)
    ax.set_xlabel("pathologist's fat, % of field")
    ax.grid(lw=0.5, color="#e6e5e1")
axes[0].set_ylabel("AI's fat, % of field")
fig.text(0.5, -0.04, "36 held-back fields the AI never trained on; dashed line = perfect agreement",
         ha="center", fontsize=13, color=INK2)
save(fig, "1_fat_agreement")

# ---------- 2. how often the answers match, at the levels people use ----------
def grade(x):
    return np.digitize(x, [5, 33, 66])
g4, gc = t[t.model == "v4"], t[t.model == "path_corr"]
labels = ["Diet called right\n(8 mice, never trained on)", "Fat-free control\nread as fat-free (37)",
          "Steatosis grade\nmatches her (36 fields)"]
vals = [100, 100, 100 * (grade(gc.pred) == grade(gc.her)).mean()]
fig, ax = plt.subplots(figsize=(W, H * 0.8))
y = np.arange(len(labels))[::-1]
ax.barh(y, vals, color=[BLUE, BLUE, ORANGE], height=0.6)
for yi, v in zip(y, vals):
    ax.text(v - 2, yi, f"{v:.0f}%", ha="right", va="center", color="white", fontsize=18, fontweight="bold")
ax.set_yticks(y); ax.set_yticklabels(labels)
ax.set_xlim(0, 100); ax.set_xlabel("agreement")
ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
save(fig, "2_levels")

# ---------- 3. what she changed ----------
d = pd.read_pickle(ROOT / "outputs/hitl/ingested/r1_path/objects_joined.pkl")
d["her_fat"] = (d.verdict == "fat_macro") | ((d.verdict == "UNCHANGED") & (d.tclass == "macro"))
d["teach_fat"] = d.tclass == "macro"
w = d[d.role != "reference"]
A_her, A_t = w[w.her_fat].area.sum(), w[w.teach_fat].area.sum()
add = w[w.her_fat & ~w.teach_fat]
rem = w[~w.her_fat & w.teach_fat]
small = add[add.reason == "small_white_object"].area.sum() / A_her
ragged = add[add.reason.isin(["low_circularity", "low_solidity"])].area.sum() / A_her
other_add = add.area.sum() / A_her - small - ragged
vessel = rem[rem.verdict == "vessel"].area.sum() / A_t
micro = rem[rem.verdict == "fat_micro"].area.sum() / A_t
other_rem = rem.area.sum() / A_t - vessel - micro
fig, axes = plt.subplots(1, 2, figsize=(W, H))
for ax, title, items, c in [
        (axes[0], "Fat she added that the rules missed", [("ragged droplets", ragged), ("tiny droplets\n(< 40 µm²)", small), ("other", other_add)], BLUE),
        (axes[1], "Fat she removed that the rules called", [("vessels", vessel), ("microvesicular", micro), ("other", other_rem)], ORANGE)]:
    yy = np.arange(len(items))[::-1]
    ax.barh(yy, [v for _, v in items], color=c, height=0.6)
    for yi, (_, v) in zip(yy, items):
        ax.text(v + 0.006, yi, f"{100 * v:.0f}%", va="center", fontsize=16)
    ax.set_yticks(yy); ax.set_yticklabels([k for k, _ in items])
    ax.set_xlim(0, 0.38); ax.set_title(title, fontsize=16, loc="left")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{100 * v:.0f}%"))
    ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
axes[0].set_xlabel("share of her fat area"); axes[1].set_xlabel("share of the rules' fat area")
save(fig, "3_what_she_changed")

# ---------- 4. before vs after her input ----------
rep = json.loads((F3 / "report_all.json").read_text())
rep["corr"], rep["corr_s1"] = rep["r8"], rep["r8_s1"]
fig, axes = plt.subplots(1, 3, figsize=(W, H * 0.9))
items = [("Average error in fat %\n(lower is better)", [(g4.pred - g4.her).abs().mean(), (gc.pred - gc.her).abs().mean()], "{:.1f} pts"),
         ("Fat the AI misses vs her\n(closer to 0 is better)", [abs(rep["v4"]["default"]["fat_bias_pp"]), abs(rep["corr"]["default"]["fat_bias_pp"])], "{:.1f} pts"),
         ("Outline overlap (Dice)\n(higher is better)", [rep["v4"]["default"]["dice"], rep["corr"]["default"]["dice"]], "{:.2f}")]
for ax, (title, (b, a), fmt) in zip(axes, items):
    ax.bar([0, 1], [b, a], color=[GREY, ORANGE], width=0.6)
    for xi, v in zip([0, 1], [b, a]):
        ax.text(xi, v, fmt.format(v), ha="center", va="bottom", fontsize=16)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["before", "after"])
    ax.set_title(title, fontsize=14, loc="center")
    ax.set_yticks([]); ax.spines["left"].set_visible(False)
    ax.set_ylim(0, max(b, a) * 1.25)
save(fig, "4_before_after")

# ---------- 5. safety ----------
arms = [("before her input", ["v4", "v4_s1"], GREY), ("after", ["corr", "corr_s1"], ORANGE)]
fig, ax = plt.subplots(figsize=(W, H * 0.85))
ya = np.arange(len(arms))[::-1]
for yi, (lab, runs, c) in zip(ya, arms):
    for r in runs:
        ax.plot([rep[r]["default"]["ccl4_worst"]], [yi], "o", color=c, ms=14, mec="white", mew=1.5)
ax.axvline(0.35, color=ORANGE, ls="--", lw=1.5)
ax.text(0.36, ya[0] + 0.35, "safety limit 0.35%", color=ORANGE, fontsize=14)
ax.set_yticks(ya); ax.set_yticklabels([a[0] for a in arms])
ax.set_xlim(0, 0.8); ax.set_xlabel("false fat on the worst fat-free (CCl₄) slide, %  (one dot per training run)")
ax.set_ylim(-0.6, len(arms) - 0.3)
ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
ax.grid(axis="x", lw=0.5, color="#e6e5e1")
save(fig, "5_safety")

# ---------- 6. steatosis grade, her vs the AI ----------
gb = [5, 33, 66]
names = ["0\n<5%", "1\n5–33%", "2\n33–66%", "3\n>66%"]
cm = pd.crosstab(pd.Categorical(np.digitize(gc.her, gb), categories=range(4)),
                 pd.Categorical(np.digitize(gc.pred, gb), categories=range(4)), dropna=False).to_numpy()
fig, ax = plt.subplots(figsize=(W * 0.62, H))
for i in range(4):
    for j in range(4):
        n = cm[i, j]
        face = ORANGE if (i == j and n) else ("#f3d9cf" if n else "#f4f4f2")
        if i == j and not n:
            face = "#ebebe8"
        ax.add_patch(plt.Rectangle((j, 3 - i), 0.96, 0.96, color=face, lw=0))
        ax.text(j + 0.48, 3 - i + 0.48, str(n) if n else "–", ha="center", va="center",
                fontsize=26 if n else 18, color="white" if (i == j and n) else (INK if n else "#b5b5b0"),
                fontweight="bold" if n else "normal")
ax.set_xlim(0, 4); ax.set_ylim(0, 4); ax.set_aspect("equal")
ax.set_xticks(np.arange(4) + 0.48); ax.set_xticklabels(names)
ax.set_yticks(np.arange(4) + 0.48); ax.set_yticklabels(names[::-1])
ax.set_xlabel("AI's grade"); ax.set_ylabel("pathologist's grade")
ax.xaxis.set_label_position("top"); ax.xaxis.tick_top()
for s in ax.spines.values():
    s.set_visible(False)
ax.tick_params(length=0)
save(fig, "6_grades")
