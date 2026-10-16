"""Figures for the 2026-09-26 lab update: three teachers on the same 38,850 tiles,
and the matched student pair. Plain styling on purpose -- they go on
default-template slides.

    .venv/bin/python figures/make_update_figures.py
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TC = ROOT / "outputs/teacher_compare"
OUT = ROOT / "figures/update_2026-09-26"
OUT.mkdir(parents=True, exist_ok=True)

GREY, BLUE, ORANGE = "#9AA0A6", "#4285F4", "#E8710A"
INK, MUTED = "#202124", "#5F6368"
plt.rcParams.update({
    "font.family": "Arial", "font.size": 15, "axes.edgecolor": "#BDC1C6",
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#E8EAED", "axes.axisbelow": True,
    "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.facecolor": "white",
})

SHORT = {
    "2025-03-07_Jaya HE": "Jaya\n03-07", "2025-04-29HE": "04-29",
    "2025-07-09_Evelyn_HE": "Evelyn\n07-09", "2025-08-25HE": "08-25",
    "2025-09-24HE": "09-24", "2025-11-14HE": "11-14",
    "P273-2026-02-13_Christina HE": "Christina\n02-13",
    "2025-03-28_Celina 656D H&E": "R22-354\n(reserved)",
}


def fig_gain():
    pb = pd.read_csv(TC / "per_batch.csv")
    pb = pb[pb.slides_pos > 0].copy()
    pb["lab"] = pb.batch.map(SHORT)
    pb = pb.sort_values("pos_v3")
    x = np.arange(len(pb)); w = 0.38
    fig, ax = plt.subplots(figsize=(12, 5.6))
    ax.bar(x - w / 2 - 0.01, pb.pos_v3, w, color=BLUE, label="v3 teacher (vessel + size cap)")
    ax.bar(x + w / 2 + 0.01, pb.pos_v4, w, color=ORANGE, label="v4 teacher (v3 + watershed)")
    for i, r in enumerate(pb.itertuples()):
        ax.text(i + w / 2, r.pos_v4 + 0.15, f"+{r.pos_rel_gain*100:.0f}%",
                ha="center", va="bottom", fontsize=13, color=INK)
    ax.set_xticks(x, pb.lab, fontsize=13)
    ax.set_ylabel("Mean fat, positive slides (% of tissue)")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="x", visible=False)
    fig.savefig(OUT / "gain_per_batch.png"); plt.close(fig)


def fig_floor():
    sl = pd.read_csv(TC / "slides.csv")
    c = sl[sl.batch == "2026-04-20_CCl4_HE"]
    stats = {k: (c[k].mean(), c[k].max()) for k in ("v2", "v3", "v4")}
    labels = ["v2\n(current labels)", "v3\n(+ vessel, cap)", "v4\n(+ watershed)"]
    fig, ax = plt.subplots(figsize=(10, 5.6))
    x = np.arange(3); w = 0.38
    means = [stats[k][0] for k in ("v2", "v3", "v4")]
    worst = [stats[k][1] for k in ("v2", "v3", "v4")]
    ax.bar(x - w / 2 - 0.01, means, w, color=BLUE, label="Mean of 37 CCl4 slides")
    ax.bar(x + w / 2 + 0.01, worst, w, color=GREY, label="Worst CCl4 slide")
    for i in range(3):
        ax.text(i - w / 2, means[i] + 0.006, f"{means[i]:.3f}%", ha="center", fontsize=13)
        ax.text(i + w / 2, worst[i] + 0.006, f"{worst[i]:.3f}%", ha="center", fontsize=13)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Fat called on fat-free tissue (%)")
    ax.legend(frameon=False, loc="upper right")
    ax.set_ylim(0, 0.47)
    ax.grid(axis="x", visible=False)
    fig.savefig(OUT / "floor_teachers.png"); plt.close(fig)


def fig_reserved():
    sl = pd.read_csv(TC / "slides.csv")
    r = sl[sl.part == "reserved"]
    res = json.loads((TC / "reserved.json").read_text())
    fig, ax = plt.subplots(figsize=(10, 5.6))
    rng = np.random.default_rng(0)
    for i, k in enumerate(("v2", "v3", "v4")):
        for diet, col, off in (("chow", BLUE, -0.15), ("nash", ORANGE, 0.15)):
            v = r[r.diet == diet][k].values
            ax.scatter(np.full(len(v), i + off) + rng.uniform(-0.04, 0.04, len(v)),
                       v, s=90, color=col, edgecolor="white", linewidth=1.5, zorder=3,
                       label=("Chow (4 mice)" if diet == "chow" else "NASH diet (4 mice)") if i == 0 else None)
        ax.text(i, 14.6, f"AUC {res[k]['auc']:.2f}\nd = {res[k]['cohens_d']:.1f}",
                ha="center", fontsize=13, color=INK)
    ax.set_xticks(range(3), ["v2 teacher", "v3 teacher", "v4 teacher"])
    ax.set_xlim(-0.6, 2.6); ax.set_ylim(-0.5, 16.5)
    ax.set_ylabel("Slide fat (% of tissue)")
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
    ax.grid(axis="x", visible=False)
    fig.savefig(OUT / "reserved_diet.png"); plt.close(fig)


def fig_student_diet():
    """Effect size chow vs NASH on the 8 reserved mice, one dot per fold."""
    f = pd.read_csv(ROOT / "outputs/unet/compare/folds.csv")
    fig, ax = plt.subplots(figsize=(10, 5.6))
    rng = np.random.default_rng(1)
    names = {"v2": "Student on v2 labels", "v3": "Student on v3 labels", "v4": "Student on v4 labels"}
    for i, (run, col) in enumerate((("v2", GREY), ("v3", BLUE), ("v4", ORANGE))):
        d = f[f.run == run]
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(d)), d.d, s=90, color=col,
                   edgecolor="white", linewidth=1.5, zorder=3)
        ax.hlines(d.d.mean(), i - 0.25, i + 0.25, color=INK, linewidth=2, zorder=4)
        ax.text(i + 0.3, d.d.mean(), f"{d.d.mean():.1f}", va="center", fontsize=14, color=INK)
    ax.set_xticks(range(3), list(names.values()))
    ax.set_xlim(-0.5, 2.7); ax.set_ylim(7.5, 12)
    ax.set_ylabel("Chow vs NASH effect size (Cohen's d)")
    ax.grid(axis="x", visible=False)
    fig.savefig(OUT / "student_diet.png"); plt.close(fig)


def fig_student_floor():
    """CCl4 floor of the student that never saw CCl4 (the CCl4 fold)."""
    r = pd.read_csv(ROOT / "outputs/unet/compare/runs.csv").set_index("run")
    runs = ["v2", "v3", "v4"]
    fig, ax = plt.subplots(figsize=(10, 5.6))
    x = np.arange(3); w = 0.38
    means = r.loc[runs, "ccl4_floor_mean"].values
    worst = r.loc[runs, "ccl4_floor_worst"].values
    ax.bar(x - w / 2 - 0.01, means, w, color=BLUE, label="Mean of 37 CCl4 slides")
    ax.bar(x + w / 2 + 0.01, worst, w, color=GREY, label="Worst CCl4 slide")
    for i in range(3):
        ax.text(i - w / 2, means[i] + 0.006, f"{means[i]:.3f}%", ha="center", fontsize=13)
        ax.text(i + w / 2, worst[i] + 0.006, f"{worst[i]:.3f}%", ha="center", fontsize=13)
    ax.set_xticks(x, ["Student on v2 labels", "Student on v3 labels", "Student on v4 labels"])
    ax.set_ylabel("Fat called on fat-free tissue (%)")
    ax.set_ylim(0, 0.42)
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="x", visible=False)
    fig.savefig(OUT / "student_floor.png"); plt.close(fig)


if __name__ == "__main__":
    fig_gain(); fig_floor(); fig_reserved(); fig_student_diet(); fig_student_floor()
    print(sorted(p.name for p in OUT.glob("*.png")))
