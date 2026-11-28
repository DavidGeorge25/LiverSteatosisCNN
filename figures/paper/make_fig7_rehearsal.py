"""Figure 7: the loop run end to end with model (Claude vision) reviewers.

    .venv/bin/python figures/paper/make_fig7_rehearsal.py

A  Dice against the double-read reference consensus by tile type, for the
   teacher's labels (v4), the corrected labels (v5) and the students trained
   on each (outputs/hitl/student_errors/labels_vs_students.csv, section 8f).
B  Paired student deltas vs the v4 student, slide-bootstrap 95% CI, computed
   here with the scorer's own mashpath.hitl.student_eval.compare (2000 draws,
   seed 0) from student_tiles_r6i.csv (seeds 0-2) and student_tiles_s1.csv
   (the fine-tune), sections 8b-8e.
C  The minimum-component sweep on the REFINE tiles (selection set), section 8g.

Every number is against a MODEL-REVIEWED consensus, not ground truth. This is
the rehearsal that the pathologist round replaces.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "figures" / "paper"))
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

from style import (BLUE, DOUBLE, GREY, INK, INK2, MM, ORANGE, fig_letter, letter, save)
from mashpath.hitl.student_eval import compare

LIGHTBLUE = "#86b6ef"
EVAL = ROOT / "outputs" / "hitl" / "student_eval"

# ------------------------------------------------------------------ data
lv = pd.read_csv(ROOT / "outputs/hitl/student_errors/labels_vs_students.csv").set_index("subset")
groups = [("all", "All tiles", 400),
          (">= 500 consensus px, not lung", "Fat-bearing", 221),
          ("consensus empty, not lung", "Fat-free", 122),
          ("lung-flagged", "Lung", 26)]
series = [("v4 label", GREY, "Teacher labels (v4)"),
          ("v5 label", ORANGE, "Corrected labels (v5)"),
          ("student v4", LIGHTBLUE, "Student trained on v4"),
          ("student v5", BLUE, "Student trained on v5")]

r6 = pd.read_csv(EVAL / "student_tiles_r6i.csv")
s1 = pd.read_csv(EVAL / "student_tiles_s1.csv")
tiles = pd.concat([r6[r6.run.isin(["legacy_v4", "legacy_v4_s1", "legacy_v5",
                                   "legacy_v5_s1", "legacy_v5_s2"])],
                   s1[s1.run == "ft_v4"]])
cmp = compare(tiles, "legacy_v4").query("batch == 'all'").set_index("run")
p = tiles.pivot_table(index=["tile_id", "batch", "slide"], columns="run", values="dice")
pooled = pd.DataFrame({
    "v4_pooled": p[["legacy_v4", "legacy_v4_s1"]].mean(axis=1),
    "v5_pooled": p[["legacy_v5", "legacy_v5_s1", "legacy_v5_s2"]].mean(axis=1),
}).reset_index().melt(id_vars=["tile_id", "batch", "slide"], var_name="run", value_name="dice")
cmp_pool = compare(pooled, "v4_pooled").query("batch == 'all'").set_index("run")

rows = [  # label, (delta, lo, hi), emphasis
    ("Second seed of the v4 student\n(training noise)", cmp.loc["legacy_v4_s1"], "noise"),
    ("Retrain on v5, seed 0", cmp.loc["legacy_v5"], "seed"),
    ("Retrain on v5, seed 1", cmp.loc["legacy_v5_s1"], "seed"),
    ("Retrain on v5, seed 2", cmp.loc["legacy_v5_s2"], "seed"),
    ("Retrain on v5, 3 seeds pooled\n(vs 2 v4 seeds)", cmp_pool.loc["v5_pooled"], "pooled"),
    ("Fine-tune v4 student on\nreviewed tiles only", cmp.loc["ft_v4"], "ft"),
]

sw = pd.read_csv(ROOT / "outputs/hitl/minarea/sweep_refine_summary.csv")
sw = sw[(sw.variant == "area") & (sw.batch == "all")]
ref = pd.read_csv(ROOT / "outputs/hitl/minarea/reference_minarea150_summary.csv")
ref = ref[(ref.variant == "area") & (ref.batch == "all")].set_index(["run", "min_area"])

# ------------------------------------------------------------------ figure
fig = plt.figure(figsize=(DOUBLE, 118 * MM))
gs = fig.add_gridspec(1, 2, width_ratios=[1.3, 1], wspace=0.32,
                      left=0.075, right=0.985, top=0.905, bottom=0.55)
a, c = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
gb = fig.add_gridspec(1, 2, width_ratios=[1, 0.5], wspace=0.0,
                      left=0.29, right=0.985, top=0.40, bottom=0.09)
b = fig.add_subplot(gb[0, 0])
bt = fig.add_subplot(gb[0, 1], sharey=b)
bt.axis("off")

# A -----------------------------------------------------------------
x = np.arange(len(groups))
w = 0.2
for i, (col, color, lab) in enumerate(series):
    vals = [lv.loc[k, col] for k, _, _ in groups]
    a.bar(x + (i - 1.5) * w, vals, w * 0.92, color=color, label=lab, zorder=2)
    for xx, v in zip(x, vals):
        a.text(xx + (i - 1.5) * w, v + 0.012, f"{v:.2f}".lstrip("0"), ha="center", va="bottom",
               fontsize=4.8, color=INK2, rotation=90)
a.set_xticks(x)
a.set_xticklabels([f"{l}\n(n = {n})" for _, l, n in groups])
a.tick_params(axis="x", length=0)
a.set_ylim(0, 1.12)
a.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
a.yaxis.grid(True, zorder=0)
a.set_axisbelow(True)
a.set_ylabel("Mean tile Dice vs reference consensus\n(model-reviewed)")
a.legend(loc="upper center", bbox_to_anchor=(0.5, 1.2), ncol=4, fontsize=5.8,
         columnspacing=1.0, handlelength=0.9, handletextpad=0.4)
fig_letter(fig, "A", 0.0, 0.975)

# B -----------------------------------------------------------------
ys = np.arange(len(rows))[::-1]
b.axvline(0, color=INK2, lw=0.6, zorder=1)
for y, (lab, r, kind) in zip(ys, rows):
    color = {"noise": GREY, "seed": ORANGE, "pooled": ORANGE, "ft": BLUE}[kind]
    ms = 4.5 if kind == "pooled" else 3.2
    b.plot([r.lo, r.hi], [y, y], color=color, lw=1.2 if kind == "pooled" else 0.9,
           solid_capstyle="round", zorder=2)
    b.plot(r.delta, y, "o", color=color, ms=ms, mec="white", mew=0.6, zorder=3)
    bt.text(0.06, y, f"{r.delta:+.3f}  [{r.lo:+.3f}, {r.hi:+.3f}]    {r.wins} / {r.losses}",
            va="center", ha="left", fontsize=6, color=INK,
            fontweight="bold" if kind == "pooled" else "normal")
b.set_yticks(ys)
b.set_yticklabels([lab.replace("\n", " ") for lab, _, _ in rows], fontsize=6.3)
for t, (_, _, kind) in zip(b.get_yticklabels(), rows):
    if kind == "pooled":
        t.set_fontweight("bold")
b.tick_params(axis="y", length=0)
b.set_xlim(-0.045, 0.065)
b.set_ylim(-0.6, len(rows) - 0.4)
b.xaxis.set_major_locator(mticker.MultipleLocator(0.02))
b.xaxis.grid(True)
b.set_axisbelow(True)
b.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:+.2f}" if abs(v) > 1e-9 else "0"))
b.spines["left"].set_visible(False)
b.set_xlabel("Δ Dice vs the v4 student (seed 0), paired by tile, 95% slide-bootstrap CI; reference consensus (model-reviewed), 400 tiles")
bt.text(0.06, len(rows) - 0.45, "Δ Dice  [95% CI]           tiles better / worse", fontsize=6, color=INK2, va="bottom")
fig_letter(fig, "C", 0.0, 0.45)

# C -----------------------------------------------------------------
for run, color, lab in [("v5", BLUE, "Student trained on v5"), ("v4", LIGHTBLUE, "Student trained on v4")]:
    d = sw[sw.run == run].sort_values("min_area")
    c.plot(d.min_area, d.dice, "-o", color=color, ms=2.6, lw=1.1, label=lab, mec="white", mew=0.4)
c.axvline(150, color=ORANGE, lw=0.8, ls=(0, (3, 2)), zorder=0)
c.text(160, 0.703, "150 px ≈ the teacher's\n40 µm² droplet floor", fontsize=5.8, color=ORANGE,
       va="bottom", ha="left")
c.set_xlabel("Minimum predicted component area (px)")
c.set_ylabel("Mean tile Dice vs refined label\n(1,516 selection tiles)")
c.set_xticks([0, 100, 200, 300, 400])
c.set_ylim(0.70, 0.83)
c.yaxis.grid(True)
c.set_axisbelow(True)
c.legend(loc="upper right", bbox_to_anchor=(1.0, 0.85), fontsize=5.8)
r0, r150 = ref.loc[("v5", 0), "dice"], ref.loc[("v5", 150), "dice"]
c.text(0.98, 0.97, f"Applied once to the reference:\nv5 student {r0:.3f} $\\rightarrow$ {r150:.3f}",
       transform=c.transAxes, fontsize=5.8, color=INK, va="top", ha="right")
letter(c, "B", x=-0.2, y=1.1)

save(fig, "fig7_rehearsal")

for lab, r, _ in rows:
    print(f"{lab.replace(chr(10), ' '):48s} {r.delta:+.4f} [{r.lo:+.4f}, {r.hi:+.4f}] wins {r.wins} losses {r.losses}")
print("ref v5 0 -> 150:", r0, r150, ref.loc[("v5", 150), ["delta", "lo", "hi"]].to_dict())
print("ref v4 0 -> 150:", ref.loc[("v4", 0), "dice"], ref.loc[("v4", 150), "dice"])
