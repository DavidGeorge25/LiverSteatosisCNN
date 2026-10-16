"""Figures for the lab-meeting deck on the label fixes (vessel rules + cap, watershed).

Styled like a default Google Sheets chart, since they sit on a default-theme
Google Slides deck. Every number comes from outputs/teacher_compare and
outputs/unet/compare; nothing is typed in.

    .venv/bin/python figures/make_lab_meeting_figures.py
"""

from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures/lab_meeting_2026-09"
OUT.mkdir(parents=True, exist_ok=True)

BLUE, RED, ORANGE = "#4285F4", "#EA4335", "#FF6D01"
TEXT, GRID = "#444444", "#D9D9D9"
plt.rcParams.update({
    "font.family": "Arial", "font.size": 16, "text.color": TEXT,
    "axes.labelcolor": TEXT, "xtick.color": TEXT, "ytick.color": TEXT,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.edgecolor": "#999999", "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": GRID, "axes.axisbelow": True, "ytick.left": False,
    "savefig.dpi": 160, "savefig.bbox": "tight", "savefig.facecolor": "white",
    "legend.frameon": False,
})

MODELS = {"v2": "Old labels", "v3": "Vessel fix only", "v4": "Both fixes"}
BATCH = {
    "2025-07-09_Evelyn_HE": "Jul 9 '25", "2025-03-07_Jaya HE": "Mar 7 '25",
    "2025-04-29HE": "Apr 29 '25", "2025-09-24HE": "Sep 24 '25",
    "P273-2026-02-13_Christina HE": "Feb 13 '26", "2025-08-25HE": "Aug 25 '25",
    "2025-11-14HE": "Nov 14 '25", "2025-03-28_Celina 656D H&E": "Mar 28 '25\n(diet mice)",
}

# The two example tiles, chosen by eye from a random sample of typical changes
# (not the largest ones, which are mostly edge cases).
SPLIT_TILE = "R25-345-13__tile_x021504_y009216"
VESSEL_TILE = "R25-151_2_HE__tile_x015360_y014848"


def _bgr(hexcol):
    h = hexcol.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (4, 2, 0))


def _tile_pair(stem, before_dir, after_dir, change_colour, name, scale=2):
    img = cv2.imread(str(ROOT / f"outputs/dataset_v2/images/{stem}.png"))
    a = cv2.imread(str(ROOT / f"{before_dir}/labels/{stem}.png"))[..., 0] > 127
    b = cv2.imread(str(ROOT / f"{after_dir}/labels/{stem}.png"))[..., 0] > 127
    big = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    def draw(canvas, mask, colour):
        m = cv2.resize(mask.astype(np.uint8), None, fx=scale, fy=scale,
                       interpolation=cv2.INTER_NEAREST)
        cnt, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(canvas, cnt, -1, _bgr(colour), 4)

    before = big.copy(); draw(before, a, BLUE)
    after = big.copy(); draw(after, a & b, BLUE)
    # Added pixels (b not a) or removed pixels (a not b), whichever this fix does.
    draw(after, (b & ~a) if (b & ~a).sum() > (a & ~b).sum() else (a & ~b), change_colour)
    cv2.imwrite(str(OUT / f"{name}_before.png"), before)
    cv2.imwrite(str(OUT / f"{name}_after.png"), after)


def examples():
    _tile_pair(VESSEL_TILE, "outputs/dataset_v2", "outputs/dataset_v3_local", RED, "vessel")
    _tile_pair(SPLIT_TILE, "outputs/dataset_v3_local", "outputs/dataset_v4_local", ORANGE, "split")


def more_fat():
    """Average fat on the fat-positive slides under each label version.

    Same 173 slides in every bar; only the labels change. (The per-batch
    breakdown -- higher on all 8 batches -- is in the caption and the notes.)
    """
    sl = pd.read_csv(ROOT / "outputs/teacher_compare/slides.csv")
    pos = sl[(sl.part == "main") & (sl.cohort == "positive")]
    vals = [pos[k].mean() for k in MODELS]
    fig, ax = plt.subplots(figsize=(13.6, 5.0))
    x = np.arange(3)
    ax.bar(x, vals, 0.5, color=BLUE)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.12, f"{v:.1f}%", ha="center", va="bottom", fontsize=16)
    ax.set_xticks(x, list(MODELS.values()))
    ax.set_xlim(-0.6, 2.6); ax.set_ylim(0, 8.5)
    ax.set_xlabel("Labels")
    ax.set_ylabel("Average fat (% of tissue)")
    fig.savefig(OUT / "more_fat_per_batch.png"); plt.close(fig)


def model_diet():
    m = pd.read_csv(ROOT / "outputs/unet/compare/reserved_per_mouse.csv")
    fig, ax = plt.subplots(figsize=(13.6, 5.0))
    rng = np.random.default_rng(0)
    for i, run in enumerate(MODELS):
        for diet, col, lab in (("chow", BLUE, "Chow mice"), ("nash", RED, "NASH-diet mice")):
            v = m[(m.run == run) & (m.diet == diet)].model_fat.values
            ax.scatter(i + rng.uniform(-0.06, 0.06, len(v)), v, s=110, color=col, zorder=3,
                       label=lab if i == 0 else None)
        nash = m[(m.run == run) & (m.diet == "nash")].model_fat.mean()
        ax.text(i + 0.14, nash, f"avg {nash:.1f}%", va="center", fontsize=14)
    ax.set_xticks(range(3), list(MODELS.values()))
    ax.set_xlim(-0.5, 2.6); ax.set_ylim(-0.5, 15)
    ax.set_xlabel("Model trained on")
    ax.set_ylabel("Fat measured (% of tissue)")
    ax.legend(loc="upper left", ncol=2, bbox_to_anchor=(0, 1.12))
    fig.savefig(OUT / "model_diet.png"); plt.close(fig)


def model_ccl4():
    r = pd.read_csv(ROOT / "outputs/unet/compare/runs.csv").set_index("run")
    x = np.arange(3); w = 0.36
    mean = r.loc[list(MODELS), "ccl4_floor_mean"].values
    worst = r.loc[list(MODELS), "ccl4_floor_worst"].values
    fig, ax = plt.subplots(figsize=(13.6, 5.0))
    ax.bar(x - w / 2, mean, w * 0.95, color=BLUE, label="Average slide")
    ax.bar(x + w / 2, worst, w * 0.95, color=RED, label="Worst slide")
    for i in range(3):
        ax.text(i - w / 2, mean[i] + 0.008, f"{mean[i]:.2f}%", ha="center", fontsize=14)
        ax.text(i + w / 2, worst[i] + 0.008, f"{worst[i]:.2f}%", ha="center", fontsize=14)
    ax.axhline(0.5, color="#999999", linestyle="--", linewidth=1.5)
    ax.text(2.55, 0.51, "below 0.5% = treated as zero", ha="right", va="bottom", fontsize=14)
    ax.set_xticks(x, list(MODELS.values()))
    ax.set_xlim(-0.6, 2.6); ax.set_ylim(0, 0.6)
    ax.set_xlabel("Model trained on")
    ax.set_ylabel("Fat measured (% of tissue)")
    ax.legend(loc="upper left", ncol=2, bbox_to_anchor=(0, 1.12))
    fig.savefig(OUT / "model_ccl4.png"); plt.close(fig)


if __name__ == "__main__":
    examples(); more_fat(); model_diet(); model_ccl4()
    print(sorted(p.name for p in OUT.glob("*.png")))
