"""Two panels for the deck: where the student loses to the reviewers, and
the minimum-component sweep chosen off the grade.

    .venv/bin/python figures/make_student_gap_figure.py

Reads outputs/hitl/student_errors/labels_vs_students.csv (§8f) and
outputs/hitl/minarea/sweep_refine_summary.csv (§8g). Writes
figures/fig_day_student_gap.{png,pdf}.
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
BLUE, ORANGE, GRAY, AQUA = "#2E6FD8", "#E8762B", "#8A8F98", "#1FA8A0"

lv = pd.read_csv(ROOT / "outputs/hitl/student_errors/labels_vs_students.csv").set_index("subset")
order = [("all", "all 400 tiles"), ('>= 500 consensus px, not lung', "fat-bearing tiles (221)"),
         ('consensus empty, not lung', "fat-free tiles (122)"), ("lung-flagged", "lung tiles (26)")]
order = [(k, l) for k, l in order if k in lv.index]
sw = pd.read_csv(ROOT / "outputs/hitl/minarea/sweep_refine_summary.csv")
sw = sw[(sw.variant == "area") & (sw.batch == "all")] if "all" in set(sw.batch) else sw[sw.variant == "area"].groupby(["run", "min_area"], as_index=False)["dice"].mean()

fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.15, 1]})
x = range(len(order)); w = 0.2
for i, (col, color, lab) in enumerate([("v4 label", GRAY, "v4 labels"), ("v5 label", ORANGE, "v5 labels"),
                                       ("student v4", "#9DB9EA", "student on v4"), ("student v5", BLUE, "student on v5")]):
    vals = [lv.loc[k, col] for k, _ in order]
    a.bar([xx + (i - 1.5) * w for xx in x], vals, w, color=color, label=lab)
    for xx, v in zip(x, vals):
        a.text(xx + (i - 1.5) * w, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=7, color="#333")
a.set_xticks(list(x)); a.set_xticklabels([l for _, l in order], fontsize=9)
a.set_ylim(0, 1.05); a.set_ylabel("Dice vs reference consensus"); a.grid(axis="y", alpha=.3)
a.legend(fontsize=8, ncol=2, loc="upper right")
a.set_title("A  Labels moved toward the reviewers; the student only loses on fat-free tiles", fontsize=10, loc="left")

for run, color in [("v5", BLUE), ("v4", "#9DB9EA")]:
    d = sw[sw.run == run].sort_values("min_area")
    b.plot(d.min_area, d.dice, marker="o", color=color, label=f"student on {run}")
b.axvline(150, color=ORANGE, lw=1, ls="--"); b.text(152, b.get_ylim()[0] + 0.005, "150 px = teacher's 40 µm² floor", fontsize=8, color=ORANGE, va="bottom")
b.set_xlabel("minimum predicted component area (px)"); b.set_ylabel("mean tile Dice vs reviewer-refined mask")
b.grid(alpha=.3); b.legend(fontsize=8)
b.set_title("B  Chosen on the 1,516 REFINE tiles, not on the grade", fontsize=10, loc="left")
fig.suptitle("Where the student loses, and the one cheap fix: v5 student 0.724 → 0.782 on the reference", fontsize=12, x=0.01, ha="left")
fig.text(0.01, 0.005, "Model-reviewed consensus, not ground truth. Sources: outputs/hitl/student_errors/labels_vs_students.csv, outputs/hitl/minarea/sweep_refine_summary.csv (§8f–8g).", fontsize=7, color="#666")
fig.tight_layout(rect=(0, 0.03, 1, 0.95))
fig.savefig(ROOT / "figures/fig_day_student_gap.png", dpi=200); fig.savefig(ROOT / "figures/fig_day_student_gap.pdf")
print("ok")
