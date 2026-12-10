"""Figure 11: the final model measured on every tissue tile of the cohort.
Non-liver tiles (lung beside the liver; flags from mashpath.hitl.nonliver_slides)
are measured out on both axes.

The final model (`final_r8`, seed 0: U-Net trained on every exported batch with
labels from the corrector fitted on both pathologist rounds) run over every
tissue tile of 259 slides by `mashpath.viewer.precompute --min-area 150
--no-tile-masks` (cluster/viewer_pack.sbatch). One number per slide, a census not a sample.

A  slide fat % by staining run (log x). R22-354, the only run never trained on,
   is drawn by diet. CCl4 is now training data for this model, so its row is a
   floor, not a held-out test.
B  the census against the rule-based teacher run over every tissue tile of the
   same slides (outputs/hitl/nonliver/cohort_corrected.csv, fat_kept_pct).

Source: outputs/viewer_final/<slide>/{meta.json,tiles.csv} (rsynced from Fir).
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import BLUE, DOUBLE, GREY, INK, INK2, MM, ORANGE, letter, save

ROOT = Path(__file__).resolve().parents[2]
CENSUS = ROOT / "outputs/viewer_final"
ACC = re.compile(r"^(R\d{2}-\d{3})")

NONLIVER = ROOT / "outputs/hitl/nonliver/wholeslide"
rows = []
for m in sorted(CENSUS.glob("*/meta.json")):
    d = json.loads(m.read_text())
    if d.get("coverage") != "complete":
        continue
    path = d.get("slide_path", "")
    batch = Path(path).parent.name
    # Non-liver tiles (lung beside the liver, Fig. S1) are measured out, as the
    # cohort table does: the filter's per-tile flags share the census tile grid.
    t = pd.read_csv(m.parent / "tiles.csv")
    nl = NONLIVER / d["slide"] / "nonliver_tiles.csv"
    n_flag = 0
    if nl.exists():
        f = pd.read_csv(nl, usecols=["tile_x", "tile_y", "flagged"])
        t = t.merge(f, on=["tile_x", "tile_y"], how="left")
        t["flagged"] = t.flagged.fillna(False).astype(bool)
        n_flag = int(t.flagged.sum())
        k = t[~t.flagged]
    else:
        k = t
    fat_kept = 100 * k.fat_px.sum() / max(k.tissue_px.sum(), 1)
    rows.append({"slide": d["slide"], "batch": batch, "fat_raw": d["fat_percent"], "fat": fat_kept,
                 "tiles": d["tiles"], "flagged": n_flag, "tissue_mm2": d["tissue_mm2"],
                 "filter": nl.exists()})
C = pd.DataFrame(rows)
C["date"] = C.batch.str.extract(r"(\d{4}-\d{2}-\d{2})")[0]
C["control"] = C.batch.str.contains("CCl4")
C["reserved"] = C.batch.str.contains("Celina")
C["diet"] = np.where(C.slide.str.contains("CHOW", case=False), "chow",
                     np.where(C.slide.str.contains("NASH", case=False), "NASH", ""))
print(f"census: {len(C)} slides, {C.tiles.sum():,} tiles, {C.batch.nunique()} runs")


def label(g):
    accs = sorted({m.group(1) for s in g.slide if (m := ACC.match(s.replace("--", "-")))})
    return f"{g.date.iloc[0]} ({'/'.join(accs)})"


fig = plt.figure(figsize=(DOUBLE, 92 * MM))
gs = fig.add_gridspec(1, 2, width_ratios=[1.75, 1], wspace=0.32, left=0.2, right=0.985, top=0.95, bottom=0.14)

# ---------------- A ----------------
ax = fig.add_subplot(gs[0, 0])
order = C.groupby("batch").fat.median().sort_values().index.tolist()
ctrl = [b for b in order if "CCl4" in b]
order = ctrl + [b for b in order if b not in ctrl]
rng = np.random.default_rng(0)
ylabels = []
for i, b in enumerate(order):
    g = C[C.batch == b]
    y = len(order) - 1 - i
    jit = rng.uniform(-0.22, 0.22, len(g))
    if g.reserved.any():
        for diet, col in (("chow", BLUE), ("NASH", ORANGE)):
            s = g[g.diet == diet]
            ax.scatter(s.fat.clip(lower=0.012), y + jit[: len(s)], s=16, color=col, edgecolor="white",
                       linewidth=0.4, zorder=3)
            if diet == "chow":
                ax.text(s.fat.max() * 1.6, y, diet, color=col, fontsize=6.5, fontweight="bold", va="center")
            else:
                ax.text(s.fat.min() / 1.6, y, diet, color=col, fontsize=6.5, fontweight="bold", va="center", ha="right")
    else:
        col = ORANGE if g.control.any() else BLUE
        ax.scatter(g.fat.clip(lower=0.012), y + jit, s=7, color=col, alpha=0.75, edgecolor="none", zorder=3)
        ax.plot([g.fat.median()] * 2, [y - 0.32, y + 0.32], color=INK, lw=1.4, zorder=4)
    lab = label(g) + ("  CCl$_4$ (trained on)" if g.control.any() else "") + ("  never trained on" if g.reserved.any() else "")
    ylabels.append((y, lab, len(g)))
ax.set_yticks([y for y, _, _ in ylabels]); ax.set_yticklabels([l for _, l, _ in ylabels])
for y, _, n in ylabels:
    ax.text(1.005, y, f"n={n}", transform=ax.get_yaxis_transform(), fontsize=6, color=INK2, va="center")
ax.set_xscale("log"); ax.set_xlim(0.01, 40)
ax.set_xticks([0.01, 0.1, 0.5, 1, 5, 10, 30])
ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}"))
ax.xaxis.set_minor_formatter(ticker.NullFormatter())
ax.axvline(0.5, color=GREY, lw=0.6, ls=":")
ax.grid(axis="x", which="major"); ax.set_axisbelow(True)
ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
ax.set_xlabel("macrovesicular fat per slide, % of tissue, every tissue tile (log scale)")
letter(ax, "A", x=-0.5)

# ---------------- B ----------------
ax = fig.add_subplot(gs[0, 1])
# The teacher on every tissue tile with the same non-liver tiles removed
# (outputs/hitl/nonliver/cohort_corrected.csv, fat_kept_pct): census against census.
S = pd.read_csv(ROOT / "outputs/hitl/nonliver/cohort_corrected.csv").rename(columns={"fat_kept_pct": "macro_pct"})
S = S[S.macro_pct.notna()]
M = C.merge(S[["slide", "macro_pct"]], on="slide", how="inner")
rho = spearmanr(M.macro_pct, M.fat).statistic
lo, hi = 0.01, 40
ax.plot([lo, hi], [lo, hi], color=INK2, lw=0.7, ls="--")
cols = np.where(M.control, ORANGE, BLUE)
ax.scatter(M.macro_pct.clip(lower=lo), M.fat.clip(lower=lo), s=7, c=cols, alpha=0.7, edgecolor="none")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
for a_ in (ax.xaxis, ax.yaxis):
    a_.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    a_.set_minor_formatter(ticker.NullFormatter())
ax.set_xticks([0.01, 0.1, 1, 10]); ax.set_yticks([0.01, 0.1, 1, 10])
ax.set_xlabel("rule-based teacher, every tile (%)")
ax.set_ylabel("final model, every tile (%)")
ax.text(0.04, 0.96, f"{len(M)} slides\nSpearman ρ = {rho:.2f}", transform=ax.transAxes, va="top", fontsize=6.5)
ax.grid(lw=0.4, color="#e6e5e1"); ax.set_axisbelow(True)
letter(ax, "B", x=-0.28)

save(fig, "fig11_census")
summary = {"slides": int(len(C)), "tiles": int(C.tiles.sum()), "spearman_vs_teacher": float(rho),
           "flagged_tiles": int(C.flagged.sum()), "slides_with_filter": int(C["filter"].sum()),
           "by_batch_median_raw": C.groupby("batch").fat_raw.median().round(3).to_dict(),
           "by_batch_median": C.groupby("batch").fat.median().round(3).to_dict(),
           "ccl4_mean": float(C[C.control].fat.mean()), "ccl4_max": float(C[C.control].fat.max()),
           "chow": C[C.diet == "chow"].fat.round(3).tolist(), "nash": C[C.diet == "NASH"].fat.round(3).tolist()}
(ROOT / "outputs/viewer_final_summary.json").write_text(json.dumps(summary, indent=1))
print(json.dumps(summary, indent=1))
