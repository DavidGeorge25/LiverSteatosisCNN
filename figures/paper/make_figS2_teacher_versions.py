"""Supplementary Figure S2: three teacher revisions on the same 38,850 tiles,
and what each one does to the students trained on it.

    .venv/bin/python figures/paper/make_figS2_teacher_versions.py

v2 = tuned 9-member ensemble; v3 = v2 + vessel-lumen guard + hepatocyte size
cap; v4 = v3 + watershed splitting of touching droplets
(docs/STEATOSIS_TEACHER_V4.md). Same tiles in every version: the v2 export
re-labelled, 400/400 control tiles byte-identical under v2's own config.

A  Mean fat on fat-positive slides, per staining batch, under each teacher
   (outputs/teacher_compare/per_batch.csv).
B  The 37 CCl4 slides under each teacher (outputs/teacher_compare/slides.csv).
C  Students on each label version: chow vs NASH effect size on R22-354, one
   dot per leave-one-batch-out fold (outputs/unet/compare/folds.csv).
D  Students on each label version: CCl4 floor of the fold that never saw
   CCl4, against that version's teacher (outputs/unet/compare/runs.csv).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import *  # noqa: E402,F401

ROOT = Path(__file__).resolve().parents[2]
TC = ROOT / "outputs/teacher_compare"
UC = ROOT / "outputs/unet/compare"
VERS = ["v2", "v3", "v4"]
COL = {"v2": GREY, "v3": BLUE, "v4": ORANGE}
NAME = {"v2": "v2 ensemble", "v3": "v3 + vessel guard, size cap", "v4": "v4 = v3 + watershed"}
LABEL = {
    "2025-03-07_Jaya HE": "2025-03-07 (R25-079)",
    "2025-04-29HE": "2025-04-29 (R25-151)",
    "2025-07-09_Evelyn_HE": "2025-07-09 (R25-223)",
    "2025-08-25HE": "2025-08-25 (R25-264)",
    "2025-09-24HE": "2025-09-24 (R22-063)",
    "2025-11-14HE": "2025-11-14 (R25-345)",
    "P273-2026-02-13_Christina HE": "2026-02-13 (R26-041)",
    "2025-03-28_Celina 656D H&E": "2025-03-28 (R22-354), reserved",
}


def main():
    pb = pd.read_csv(TC / "per_batch.csv")
    pb = pb[pb.slides_pos > 0].sort_values("pos_v3").reset_index(drop=True)
    sl = pd.read_csv(TC / "slides.csv")
    c = sl[sl.batch == "2026-04-20_CCl4_HE"]
    folds = pd.read_csv(UC / "folds.csv")
    runs = pd.read_csv(UC / "runs.csv").set_index("run")

    fig = plt.figure(figsize=(DOUBLE, 4.5))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.35, 1], hspace=0.62, wspace=0.42)
    axA = fig.add_subplot(gs[0, 0]); axB = fig.add_subplot(gs[0, 1])
    axC = fig.add_subplot(gs[1, 0]); axD = fig.add_subplot(gs[1, 1])

    # A
    y = np.arange(len(pb))
    axA.hlines(y, pb[["pos_v2", "pos_v3", "pos_v4"]].min(axis=1),
               pb[["pos_v2", "pos_v3", "pos_v4"]].max(axis=1), color=LIGHT, lw=1.0, zorder=1)
    for v in VERS:
        axA.scatter(pb[f"pos_{v}"], y, s=16, color=COL[v], edgecolors="white",
                    linewidths=0.5, zorder=3, label=NAME[v])
    for yi, r in zip(y, pb.itertuples()):
        axA.text(r.pos_v4 + 0.25, yi, f"+{r.pos_rel_gain * 100:.0f}%", va="center",
                 ha="left", fontsize=6, color=INK2)
    axA.set_yticks(y)
    axA.set_yticklabels([f"{LABEL[b]}  n={n}" for b, n in zip(pb.batch, pb.slides_pos)])
    axA.set_ylim(-0.6, len(pb) - 0.4)
    axA.spines["left"].set_visible(False); axA.tick_params(axis="y", length=0)
    axA.grid(axis="x"); axA.set_axisbelow(True)
    axA.set_xlim(0, 14)
    axA.set_xlabel("mean macro fat, fat-positive slides (% of tissue)")
    axA.legend(loc="lower right", fontsize=6, handletextpad=0.2, borderaxespad=0.2)
    axA.text(1.0, 1.01, "v3 to v4 relative gain", transform=axA.transAxes,
             ha="right", va="bottom", fontsize=6, color=INK2)

    # B
    rng = np.random.default_rng(0)
    for i, v in enumerate(VERS):
        vals = c[v].values
        axB.scatter(np.full(len(vals), i) + rng.uniform(-0.17, 0.17, len(vals)), vals, s=7,
                    color=COL[v], alpha=0.75, linewidths=0, zorder=3)
        axB.hlines(vals.mean(), i - 0.27, i + 0.27, color=INK, lw=1.0, zorder=4)
        axB.text(i + 0.3, vals.mean(), f"{vals.mean():.3f}", fontsize=6, color=INK,
                 va="center", ha="left")
        axB.text(i, vals.max() + 0.015, f"worst\n{vals.max():.3f}", fontsize=6, color=INK2,
                 ha="center", va="bottom", linespacing=1.0)
    axB.set_xticks(range(3)); axB.set_xticklabels(["v2", "v3", "v4"])
    axB.set_xlim(-0.6, 2.75); axB.set_ylim(0, 0.52)
    axB.grid(axis="y"); axB.set_axisbelow(True)
    axB.set_ylabel("teacher fat per CCl$_4$ slide (%)")
    axB.set_xlabel("teacher version (37 fat-free slides; bar = mean)")

    # C
    for i, v in enumerate(VERS):
        d = folds[folds.run == v].d.values
        axC.scatter(np.full(len(d), i) + rng.uniform(-0.12, 0.12, len(d)), d, s=12,
                    color=COL[v], edgecolors="white", linewidths=0.4, zorder=3)
        axC.hlines(d.mean(), i - 0.25, i + 0.25, color=INK, lw=1.0, zorder=4)
        axC.text(i + 0.3, d.mean(), f"{d.mean():.1f}", fontsize=6, color=INK,
                 va="center", ha="left")
    axC.set_xticks(range(3)); axC.set_xticklabels([f"student on {v}" for v in VERS])
    axC.set_xlim(-0.6, 2.75); axC.set_ylim(8, 13)
    axC.grid(axis="y"); axC.set_axisbelow(True)
    axC.set_ylabel("Cohen's d, chow vs NASH\non R22-354 (8 folds)")
    axC.text(1.0, 1.01, "AUC 1.000 on every fold of every run", transform=axC.transAxes,
             ha="right", va="bottom", fontsize=6, color=INK2)

    # D
    from matplotlib.lines import Line2D
    for i, v in enumerate(VERS):
        for kind, off in (("teacher", -0.14), ("student", 0.14)):
            col = "teacher_floor" if kind == "teacher" else "ccl4_floor"
            m, wst = runs.loc[v, f"{col}_mean"], runs.loc[v, f"{col}_worst"]
            c_ = GREY if kind == "teacher" else COL[v]
            fc = "white" if kind == "teacher" else c_
            axD.vlines(i + off, m, wst, color=c_, lw=0.8, zorder=2)
            axD.scatter([i + off], [m], s=20, marker="o", facecolors=fc, edgecolors=c_,
                        linewidths=0.9, zorder=3)
            axD.scatter([i + off], [wst], s=22, marker="^", facecolors=fc, edgecolors=c_,
                        linewidths=0.9, zorder=3)
            axD.text(i + off, wst + 0.015, f"{wst:.2f}", ha="center", va="bottom",
                     fontsize=5.5, color=INK2)
    axD.set_xticks(range(3)); axD.set_xticklabels(VERS)
    axD.set_xlim(-0.5, 2.5); axD.set_ylim(0, 0.55)
    axD.grid(axis="y"); axD.set_axisbelow(True)
    axD.set_ylabel("fat on CCl$_4$ slides (%)")
    axD.set_xlabel("label version (CCl$_4$ fold only)")
    h = [Line2D([], [], ls="", marker="o", mfc="white", mec=GREY, ms=4, label="teacher"),
         Line2D([], [], ls="", marker="o", mfc=INK2, mec=INK2, ms=4, label="student"),
         Line2D([], [], ls="", marker="o", mfc="none", mec=INK, ms=4, label="mean"),
         Line2D([], [], ls="", marker="^", mfc="none", mec=INK, ms=4, label="worst slide")]
    axD.legend(handles=h, loc="upper center", fontsize=6, ncol=4, handletextpad=0.1,
               columnspacing=0.7, borderaxespad=0.1)

    letter(axA, "A", x=-0.52)
    letter(axB, "B", x=-0.2)
    letter(axC, "C", x=-0.52)
    letter(axD, "D", x=-0.2)
    save(fig, "figS2_teacher_versions")

    print(pb[["batch", "slides_pos", "pos_v2", "pos_v3", "pos_v4", "pos_rel_gain", "rank_rho_v3_v4"]])
    print(c[VERS].agg(["mean", "max"]))
    print(folds.groupby("run").d.agg(["mean", "min"]))
    print(runs[["teacher_floor_mean", "teacher_floor_worst", "ccl4_floor_mean", "ccl4_floor_worst"]])


if __name__ == "__main__":
    main()
