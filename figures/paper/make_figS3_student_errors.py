"""Supplementary Figure S3: where the student disagrees with the reviewers.

    .venv/bin/python figures/paper/make_figS3_student_errors.py

The v5 student (seed 0, legacy recipe, each tile predicted by the fold that
held its batch out) against the double-read A/B consensus on the 400
REFERENCE tiles. Rows are chosen by mashpath.hitl.student_errors.pick_rows
(the rule behind figures/student_errors_montage.png), four tiles each:
worst Dice on non-lung tiles, most consensus fat missed, most fat invented,
largest boundary-only error. Masks: outputs/hitl/student_errors/v5_pred.npz
and outputs/hitl/student_eval/consensus.npz; per-tile Dice at the 150 px
minimum component area from outputs/hitl/minarea/reference_minarea150_tiles.csv.
Model-reviewed consensus, not ground truth.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "figures" / "paper"))
sys.path.insert(0, str(ROOT))

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from style import BLUE, DOUBLE, INK, INK2, MM, fig_letter, image_axes, save, scalebar
from mashpath.hitl.config import DEFAULT_ROOT
from mashpath.hitl.student_errors import _unpack, pick_rows

YELLOW = "#eda100"
MPP = 0.4953
N = 4
SHORT = {"2025-03-07_Jaya HE": "2025-03-07", "2025-04-29HE": "2025-04-29", "2025-07-09_Evelyn_HE": "2025-07-09",
         "2025-08-25HE": "2025-08-25", "2025-09-24HE": "2025-09-24", "2025-11-14HE": "2025-11-14",
         "2026-04-20_CCl4_HE": "2026-04-20 CCl$_4$", "P273-2026-02-13_Christina HE": "2026-02-13"}
ROW_TITLES = ["Fat invented on fat-free liver: vessel lumens (left) and specks the 150 px filter removes (right, circled)",
              "Most consensus fat missed",
              "Most fat invented (all on lung tiles)",
              "Largest boundary-only error"]

tiles = pd.read_csv(ROOT / "outputs/hitl/student_errors/v5_tiles.csv")
rows = pick_rows(tiles, N)
# row 1: the two worst lumen tiles, then the two largest specks the 150 px filter fixes
_m = pd.read_csv(ROOT / "outputs/hitl/minarea/reference_minarea150_tiles.csv")
_fix = _m[(_m.run == "v5") & (_m.min_area == 150)].set_index("tile_id")["dice"]
_e = tiles[(tiles.px_cons == 0) & (~tiles.lung) & (tiles.dice < 1)].assign(d150=lambda d: d.tile_id.map(_fix))
_specks = _e[_e.d150 == 1].sort_values("px_stu", ascending=False).head(2)
rows[0] = (rows[0][0], pd.concat([rows[0][1].head(2), _specks]))
SPECKS = set(_specks.tile_id)
preds = np.load(ROOT / "outputs/hitl/student_errors/v5_pred.npz")
cons = np.load(ROOT / "outputs/hitl/student_eval/consensus.npz")
m150 = pd.read_csv(ROOT / "outputs/hitl/minarea/reference_minarea150_tiles.csv")
d150 = m150[(m150.run == "v5") & (m150.min_area == 150)].set_index("tile_id")["dice"]


def hexrgb(h):
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], np.float32)


def panel(tid):
    rgb = cv2.cvtColor(cv2.imread(str(Path(DEFAULT_ROOT) / "images" / f"{tid}.png")), cv2.COLOR_BGR2RGB)
    stu, con = _unpack(preds[tid]), _unpack(cons[tid])
    img = rgb.astype(np.float32)
    img[stu] = 0.45 * img[stu] + 0.55 * hexrgb(YELLOW)
    img = img.astype(np.uint8)
    cs, _ = cv2.findContours(con.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(img, cs, -1, tuple(int(v) for v in hexrgb(BLUE)), 3)
    if tid in SPECKS:
        n, _, _, cen = cv2.connectedComponentsWithStats(stu.astype(np.uint8), connectivity=8)
        for cx, cy in cen[1:]:
            cv2.circle(img, (int(cx), int(cy)), 34, (20, 20, 20), 3)
    return img


fig = plt.figure(figsize=(DOUBLE, 212 * MM))
gs = fig.add_gridspec(len(rows), N, wspace=0.03, hspace=0.2, left=0.0, right=1.0, top=0.975, bottom=0.04)
first = True
for i, ((_, g), title) in enumerate(zip(rows, ROW_TITLES)):
    for j, r in enumerate(g.head(N).itertuples()):
        ax = fig.add_subplot(gs[i, j])
        ax.imshow(panel(r.tile_id))
        image_axes(ax)
        after = d150.get(r.tile_id, np.nan)
        extra = f" $\\rightarrow$ {after:.2f} at 150 px" if i == 0 and abs(after - r.dice) > 0.005 else ""
        ax.set_xlabel(f"{SHORT.get(r.batch, r.batch)}  Dice {r.dice:.2f}{extra}", fontsize=5.8,
                      color=INK2, labelpad=2)
        if first:
            scalebar(ax, 50, MPP, 512, color="black")
            first = False
    pos = fig.axes[-1].get_position()
    fig.text(0.0, pos.y1 + 0.006, title, fontsize=6.8, color=INK, ha="left", va="bottom", fontweight="bold")
fig.legend(handles=[Patch(facecolor="none", edgecolor=BLUE, lw=1.2, label="reviewer consensus (model-reviewed)"),
                    Patch(facecolor=YELLOW, alpha=0.7, label="student prediction (v5, out of batch)")],
           loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=2, fontsize=6.3, handlelength=1.2)
save(fig, "figS3_student_errors")
for (t, g) in rows:
    print(t, [(r.tile_id, r.batch, round(r.dice, 3), r.lung, r.dominant, round(d150.get(r.tile_id, np.nan), 3))
              for r in g.head(N).itertuples()])
