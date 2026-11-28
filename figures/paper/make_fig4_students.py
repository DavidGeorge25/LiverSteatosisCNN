"""Figure 4: U-Net students trained only on pseudo-labels, eight
leave-one-batch-out folds (student on v4 labels, run fir_lobo_v4_certainty).

    .venv/bin/python figures/paper/make_fig4_students.py

A  Agreement with the teacher on the held-out staining batch, per fold.
B  Chow vs NASH effect size on the reserved R22-354 mice, per fold, against
   the teacher's own effect size on the same tiles.
C  The CCl4 fold: 37 fat-free slides, teacher vs the student that never saw
   that staining run.
D  R22-354, per mouse: teacher vs the eight fold students (unseen stain,
   unseen diet; never in any fold's training set).

Sources: outputs/unet/compare/folds.csv (fold rows written by
mashpath.train.compare_runs) and outputs/unet/fir_lobo_v4_certainty/<fold>/
predictions_{heldout,reserved}.csv; slide fat = mean of tile fat fractions,
as in mashpath.train.unet.slide_summary.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import ticker

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import *  # noqa: E402,F401

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "outputs/unet/fir_lobo_v4_certainty"
FOLDS = ROOT / "outputs/unet/compare/folds.csv"
CCL4 = "2026-04-20_CCl4_HE"
LABEL = {
    "2025-03-07_Jaya HE": "2025-03-07 (R25-079)",
    "2025-04-29HE": "2025-04-29 (R25-151)",
    "2025-07-09_Evelyn_HE": "2025-07-09 (R25-223)",
    "2025-08-25HE": "2025-08-25 (R25-264)",
    "2025-09-24HE": "2025-09-24 (R22-063)",
    "2025-11-14HE": "2025-11-14 (R25-345)",
    "2026-04-20_CCl4_HE": "2026-04-20 (R26-122, CCl$_4$)",
    "P273-2026-02-13_Christina HE": "2026-02-13 (R26-041)",
}


def cohens_d(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    s = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1))
                / (len(a) + len(b) - 2))
    return (b.mean() - a.mean()) / s


def slide_summary(p):
    return (p.groupby(["slide"] + [c for c in ("diet",) if c in p.columns])
             .agg(teacher=("fat_fraction", "mean"), model=("pred_fat_fraction", "mean"),
                  tiles=("id", "size")).reset_index()
             .assign(teacher=lambda x: x.teacher * 100, model=lambda x: x.model * 100))


def load_reserved():
    rows = []
    for fold in sorted(LABEL):
        sl = slide_summary(pd.read_csv(RUN / fold / "predictions_reserved.csv"))
        rows.append(sl.assign(fold=fold))
    return pd.concat(rows, ignore_index=True)


def fold_axis(ax, order):
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([LABEL[f] for f in order])
    for lab, f in zip(ax.get_yticklabels(), order):
        if f == CCL4:
            lab.set_color(ORANGE)
    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.invert_yaxis()
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x")
    ax.set_axisbelow(True)


def main():
    f = pd.read_csv(FOLDS)
    f = f[f.run == "v4"].set_index("fold")
    assert set(f.index) == set(LABEL) and (f.auc == 1.0).all()
    order = f.dice.sort_values(ascending=False).index.tolist()
    res = load_reserved()
    one = res[res.fold == order[0]]
    t_chow = one[one.diet == "chow"].teacher
    t_nash = one[one.diet == "nash"].teacher
    d_teacher = cohens_d(t_chow, t_nash)

    fig = plt.figure(figsize=(DOUBLE, 4.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.05], width_ratios=[1, 1],
                          hspace=0.6, wspace=0.55)
    axA = fig.add_subplot(gs[0, 0])
    axB = fig.add_subplot(gs[0, 1])
    axC = fig.add_subplot(gs[1, 0])
    axD = fig.add_subplot(gs[1, 1])

    # A: agreement with the teacher, held-out batch
    y = np.arange(len(order))
    v = f.loc[order, "dice"].values
    axA.hlines(y, 0.5, v, color=LIGHT, lw=1.0, zorder=2)
    axA.scatter(v, y, s=22, color=[ORANGE if o == CCL4 else BLUE for o in order],
                edgecolors="white", linewidths=0.6, zorder=3)
    for yi, vi in zip(y, v):
        axA.text(vi + 0.013, yi, f"{vi:.2f}", va="center", ha="left", fontsize=6, color=INK2)
    axA.axvline(v.mean(), color=INK2, lw=0.6, ls=(0, (3, 2)))
    axA.text(v.mean(), -0.95, f"mean {v.mean():.2f}", ha="center", va="bottom",
             fontsize=6, color=INK2)
    axA.set_xlim(0.5, 1.0)
    fold_axis(axA, order)
    axA.set_xlabel("Dice vs teacher, held-out batch (agreement)")

    # B: effect size on R22-354, per fold, same rows
    dv = f.loc[order, "d"].values
    axB.scatter(dv, y, s=22, color=BLUE, edgecolors="white", linewidths=0.6, zorder=3)
    axB.axvline(d_teacher, color=GREY, lw=1.0, zorder=1)
    axB.text(d_teacher - 0.05, -0.95, f"teacher d = {d_teacher:.1f}", ha="right",
             va="bottom", fontsize=6, color=INK2)
    for yi, vi in zip(y, dv):
        axB.text(vi + 0.11, yi, f"{vi:.1f}", va="center", ha="left", fontsize=6, color=INK2)
    axB.set_xlim(9.0, 13.0)
    fold_axis(axB, order)
    axB.set_yticklabels([])
    axB.set_xlabel("Cohen's d, chow vs NASH on R22-354 (4 vs 4 mice)")
    axB.text(1.0, 1.0, "AUC 1.000 in all 8 folds", transform=axB.transAxes,
             ha="right", va="bottom", fontsize=6, color=INK2)

    # C: CCl4 fold, 37 fat-free slides
    c = slide_summary(pd.read_csv(RUN / CCL4 / "predictions_heldout.csv"))
    lim = (0, 0.4)
    axC.plot(lim, lim, color=INK2, lw=0.6, ls=(0, (3, 2)), zorder=1)
    axC.scatter(c.teacher, c.model, s=12, color=ORANGE, alpha=0.8, edgecolors="white",
                linewidths=0.4, zorder=3)
    w = c.loc[c.teacher.idxmax()]
    axC.annotate("worst slide", (w.teacher, w.model), xytext=(0.25, 0.335),
                 fontsize=6, color=INK2, ha="right", va="center",
                 arrowprops=dict(arrowstyle="-", color=INK2, lw=0.5, shrinkB=3))
    axC.text(1.05, 0.0,
             f"mean slide\n  teacher {c.teacher.mean():.3f}%\n  student {c.model.mean():.3f}%\n"
             f"worst slide\n  teacher {c.teacher.max():.3f}%\n  student {c.model.max():.3f}%\n"
             f"student lower on\n{(c.model < c.teacher).sum()} of {len(c)} slides",
             transform=axC.transAxes, ha="left", va="bottom", fontsize=6, color=INK2,
             linespacing=1.3)
    axC.set_xlim(*lim); axC.set_ylim(*lim)
    axC.set_aspect("equal")
    axC.set_xticks([0, 0.1, 0.2, 0.3, 0.4]); axC.set_yticks([0, 0.1, 0.2, 0.3, 0.4])
    axC.grid(); axC.set_axisbelow(True)
    axC.set_xlabel("teacher, fat per CCl$_4$ slide (%)")
    axC.set_ylabel("student (never saw this\nstaining run), fat (%)")

    # D: R22-354 per mouse
    mice = (one.assign(o=np.where(one.diet == "chow", 0, 1))
               .sort_values(["o", "teacher"]).slide.tolist())
    rng = np.random.default_rng(0)
    axD.set_xscale("log")
    for i, m in enumerate(mice):
        r = res[res.slide == m]
        col = BLUE if r.diet.iloc[0] == "chow" else ORANGE
        axD.scatter(r.model, np.full(len(r), i) + rng.uniform(-0.18, 0.18, len(r)),
                    s=8, color=col, alpha=0.8, linewidths=0, zorder=3)
        axD.scatter([r.teacher.iloc[0]], [i], marker="D", s=14, facecolors="white",
                    edgecolors=INK, linewidths=0.8, zorder=4)
    names = [m.replace("R22-354_", "").replace("ACLY656 ", "ACLY656-").replace("NASH 6", "NASH6")
             for m in mice]
    names = [n.split("_", 1)[1] for n in names]
    axD.set_yticks(range(len(mice)))
    axD.set_yticklabels(names, fontsize=6)
    axD.set_ylim(-0.6, len(mice) - 0.4)
    axD.invert_yaxis()
    axD.spines["left"].set_visible(False)
    axD.tick_params(axis="y", length=0)
    axD.set_xlim(0.03, 30)
    axD.set_xticks([0.05, 0.1, 0.5, 1, 5, 10])
    axD.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    axD.xaxis.set_minor_formatter(ticker.NullFormatter())
    axD.grid(axis="x"); axD.set_axisbelow(True)
    axD.set_xlabel("fat per slide (% of tissue, log scale)")
    axD.scatter([], [], marker="D", s=14, facecolors="white", edgecolors=INK,
                linewidths=0.8, label="teacher")
    axD.scatter([], [], s=8, color=INK2, label="student, one dot per fold (8)")
    axD.legend(loc="lower right", bbox_to_anchor=(1.0, 0.98), ncol=2, fontsize=6,
               handletextpad=0.3, columnspacing=1.0, borderaxespad=0)
    axD.text(0.6, 1.5, "chow", color=BLUE, fontweight="bold", fontsize=6.5, va="center")
    axD.text(2.2, 5.5, "NASH diet", color=ORANGE, fontweight="bold", fontsize=6.5, va="center")

    letter(axA, "A", x=-0.62)
    letter(axB, "B", x=-0.06)
    letter(axC, "C", x=-0.3)
    letter(axD, "D", x=-0.32)
    save(fig, "fig4_students")

    rr = res.groupby(["slide", "diet"]).agg(model=("model", "mean"), teacher=("teacher", "first"))
    print(rr)
    print("teacher d", d_teacher, "student d mean", dv.mean(), "min", dv.min())
    print("dice", dict(zip(order, v.round(3))), "mean", v.mean())
    print("ccl4", c.teacher.mean(), c.teacher.max(), c.model.mean(), c.model.max(),
          (c.model < c.teacher).sum())
    ch = res[res.diet == "chow"]; na = res[res.diet == "nash"]
    print("student chow max over folds", ch.model.max(), "nash min", na.model.min())
    print("teacher chow max", t_chow.max(), "nash min", t_nash.min())


if __name__ == "__main__":
    main()
