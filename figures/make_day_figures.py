"""Slide-ready figures for the 2026-10-21/22 results, from data already on disk.

    .venv/bin/python figures/make_day_figures.py

Writes, under figures/, each as PNG (200 dpi) and PDF, plus DAY_FIGURES.md
with the exact numbers plotted:

    fig_day_recipes     paired Delta Dice vs legacy_v4 for the v4 recipes
    fig_day_labels      v5 relabel vs fine-tune, seed-pooled and per batch
    fig_day_stability   val_loss by epoch, one panel per recipe (v4 folds)
    fig_day_nonliver    Evelyn slide fat before/after the non-liver filter,
                        and the per-batch flagged fraction

These replace figures/r2_val_loss.png and r2_consensus_dice.png for the
deck: fewer lines, paired deltas with slide-bootstrap CIs instead of raw
per-run means. The reference consensus is model-reviewed (two Claude reads
per tile), not ground truth; every caption says so.

Numbers: STEATOSIS_TRAINING.md section 8 / 8b, STEATOSIS_CORRECTOR.md section 10,
STEATOSIS_NONLIVER_SLIDES.md. Paired deltas come from
`mashpath.hitl.student_eval.compare` (slide bootstrap, 2000 draws, seed 0);
a local copy of the same function is the fallback if the package does not
import, so the numbers do not depend on the environment.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "figures"
UNET = ROOT / "outputs" / "unet"
TILES = ROOT / "outputs" / "hitl" / "student_eval" / "student_tiles_s1.csv"
NONLIVER = ROOT / "outputs" / "hitl" / "nonliver"
N_BOOT = 2000
BASE = "legacy_v4"

# ---------------------------------------------------------------- palette
# dataviz reference palette (light mode), validated with validate_palette.js:
# slots 1-3 pass the lightness band, chroma floor, CVD and normal-vision
# floors; aqua is below 3:1 on the surface so every aqua mark carries a label.
BLUE = "#2a78d6"      # slot 1: the primary measured series
ORANGE = "#eb6834"    # slot 2: after a model-reviewed correction (v5 labels, filtered fat)
AQUA = "#1baf7a"      # slot 3: a second measurement of the same quantity
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
BAND = "#f0efec"      # neutral gray: the seed-noise band
SURFACE = "#ffffff"   # white, so the figure sits on a white slide without a visible box

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 10,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
    "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "grid.linestyle": "-",
    "xtick.color": AXIS, "ytick.color": AXIS,
    "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "xtick.labelsize": 9, "ytick.labelsize": 9,
    "legend.frameon": False, "legend.fontsize": 9,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})

SHORT = {"2025-03-07_Jaya HE": "Jaya", "2025-04-29HE": "04-29", "2025-07-09_Evelyn_HE": "Evelyn",
         "2025-08-25HE": "08-25", "2025-09-24HE": "09-24", "2025-11-14HE": "11-14",
         "2026-04-20_CCl4_HE": "CCl4", "P273-2026-02-13_Christina HE": "Christina"}
BATCHES = list(SHORT)  # dataset order

# ---------------------------------------------------------------- paired deltas
try:
    from mashpath.hitl.student_eval import compare  # the scorer's own function
except Exception:  # pragma: no cover - fallback keeps the figures reproducible
    def compare(tiles: pd.DataFrame, base: str, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
        """Every run against `base`, paired by tile, slide-bootstrap 95% CI
        (verbatim copy of mashpath.hitl.student_eval.compare)."""
        p = tiles.pivot_table(index=["tile_id", "batch", "slide"], columns="run",
                              values="dice").reset_index()
        rng = np.random.default_rng(seed)
        out = []
        for run in [r for r in p.columns if r not in ("tile_id", "batch", "slide", base)]:
            both = p.dropna(subset=[run, base]).assign(d=lambda x: x[run] - x[base])
            for batch, g in list(both.groupby("batch")) + [("all", both)]:
                dg = g["d"].to_numpy()
                slides = g["slide"].to_numpy()
                us = np.unique(slides)
                by = {s: dg[slides == s] for s in us}
                boots = np.array([np.concatenate([by[s] for s in rng.choice(us, len(us))]).mean()
                                  for _ in range(n_boot)])
                lo, hi = np.percentile(boots, [2.5, 97.5])
                out.append({"run": run, "base": base, "batch": batch, "tiles": len(g),
                            "delta": dg.mean(), "lo": lo, "hi": hi,
                            "wins": int((dg > 0).sum()), "losses": int((dg < 0).sum())})
        return pd.DataFrame(out)


def seed_pooled(tiles: pd.DataFrame) -> pd.DataFrame:
    """legacy_v5 vs legacy_v4 with each recipe's two seeds averaged per tile
    first, then the same paired slide bootstrap."""
    p = tiles.pivot_table(index=["tile_id", "batch", "slide"], columns="run", values="dice")
    pooled = pd.DataFrame({
        "legacy_v4_pooled": p[["legacy_v4", "legacy_v4_s1"]].mean(axis=1),
        "legacy_v5_pooled": p[["legacy_v5", "legacy_v5_s1"]].mean(axis=1),
    }).reset_index().melt(id_vars=["tile_id", "batch", "slide"], var_name="run", value_name="dice")
    return compare(pooled, "legacy_v4_pooled", N_BOOT)


# ---------------------------------------------------------------- chrome helpers
def title(fig: plt.Figure, head: str, sub: str, y: float = 0.955) -> None:
    fig.text(0.012, y, head, fontsize=14, fontweight="bold", color=INK, ha="left", va="bottom")
    fig.text(0.012, y - 0.035, sub, fontsize=10, color=INK2, ha="left", va="bottom")


def footer(fig: plt.Figure, text: str) -> None:
    fig.text(0.012, 0.012, text, fontsize=7.5, color=MUTED, ha="left", va="bottom", wrap=True)


def save(fig: plt.Figure, name: str) -> list[Path]:
    outs = []
    for ext in ("png", "pdf"):
        out = FIG / f"{name}.{ext}"
        fig.savefig(out, dpi=200)
        outs.append(out)
    plt.close(fig)
    return outs


def dot_ci(ax: plt.Axes, y: float, lo: float, hi: float, x: float, color: str, ms: float = 7.5) -> None:
    """A point with its CI as a thin horizontal line and a surface ring on the marker."""
    ax.hlines(y, lo, hi, color=color, lw=1.6, zorder=3)
    ax.plot([x], [y], "o", ms=ms, color=color, mec=SURFACE, mew=1.5, zorder=4)


def fmt_delta(d: float, lo: float, hi: float) -> str:
    return f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]"


# ---------------------------------------------------------------- figure 1: recipes
RECIPES = {
    "soft_v4": "soft-label Dice, seed 0",
    "soft_v4_s1": "soft-label Dice, seed 1",
    "soft_lr3e4_v4": "soft-label Dice, lr 3e-4",
    "hard_v4": "hard Dice + certainty BCE",
    "packed_v4": "vote-weighted Dice (the bug)",
    "legacy_v4_s1": "legacy, seed 1 (seed noise)",
}


def fig_recipes(cmp: pd.DataFrame, tiles: pd.DataFrame) -> pd.DataFrame:
    pooled = tiles.groupby("run")["dice"].mean()
    rows = (cmp[(cmp.batch == "all") & cmp.run.isin(RECIPES)]
            .assign(label=lambda d: d.run.map(RECIPES), dice=lambda d: d.run.map(pooled))
            .sort_values("delta", ascending=False).reset_index(drop=True))
    noise = rows[rows.run == "legacy_v4_s1"].iloc[0]

    fig, ax = plt.subplots(figsize=(10, 4.8))
    fig.subplots_adjust(left=0.27, right=0.80, top=0.82, bottom=0.17)
    n = len(rows)
    ys = np.arange(n)[::-1]
    ax.axvspan(noise.lo, noise.hi, color=BAND, zorder=0, lw=0)
    ax.axvline(0, color=AXIS, lw=1, zorder=1)
    for y, r in zip(ys, rows.itertuples()):
        c = MUTED if r.run == "legacy_v4_s1" else BLUE
        dot_ci(ax, y, r.lo, r.hi, r.delta, c)
    ax.set_yticks(ys)
    ax.set_yticklabels([f"{r.label}\n{r.run}" for r in rows.itertuples()], fontsize=9)
    for lab in ax.get_yticklabels():
        lab.set_color(INK2)
    ax.set_xlabel(f"Δ Dice vs {BASE} (seed 0), paired by tile, slide-bootstrap 95% CI")
    ax.set_xlim(-0.20, 0.06)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:+.2f}" if v else "0"))
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.6, n - 0.4)
    # the two number columns at the right
    tr = ax.get_yaxis_transform()
    ax.text(1.02, n - 0.25, "Δ Dice", transform=tr, fontsize=8.5, color=MUTED, ha="left", va="bottom")
    ax.text(1.17, n - 0.25, "pooled Dice", transform=tr, fontsize=8.5, color=MUTED, ha="left", va="bottom")
    for y, r in zip(ys, rows.itertuples()):
        ax.text(1.02, y, f"{r.delta:+.3f}", transform=tr, fontsize=9.5, color=INK2, ha="left", va="center")
        ax.text(1.17, y, f"{r.dice:.3f}", transform=tr, fontsize=9.5, color=INK, ha="left", va="center")
    ax.text(1.17, -0.9, f"{BASE}: {pooled[BASE]:.3f}", transform=tr, fontsize=8.5, color=MUTED,
            ha="left", va="center")
    ax.text(noise.hi, n - 0.35, "seed-replicate CI", fontsize=8, color=MUTED, ha="left", va="top")
    title(fig, "Correct per-pixel weighting buys nothing; wrong weighting cost 0.14",
          "U-Nets trained on v4 labels, 8 leave-one-batch-out folds, graded out of batch on 400 reference tiles")
    footer(fig, "Data: outputs/hitl/student_eval/student_tiles_s1.csv, mashpath.hitl.student_eval compare "
                f"(slide bootstrap, {N_BOOT} draws). Reference = model-reviewed consensus (two reads per tile), "
                "not ground truth. Gray band: the CI of a second seed of the same recipe, i.e. training noise.")
    save(fig, "fig_day_recipes")
    return rows


# ---------------------------------------------------------------- figure 2: labels
LABEL_ROWS = [
    ("legacy_v5", "retrain on v5, seed 0", ORANGE),
    ("legacy_v5_s1", "retrain on v5, seed 1", ORANGE),
    ("legacy_v5_pooled", "retrain on v5, seeds pooled", ORANGE),
    ("ft_v4", "fine-tune on the reviewed tiles", BLUE),
]


def fig_labels(cmp: pd.DataFrame, pooled: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    allrows = pd.concat([cmp[cmp.batch == "all"], pooled[pooled.batch == "all"]])
    a = pd.DataFrame([{"run": r, "label": lab, "color": c,
                       **allrows[allrows.run == r].iloc[0][["delta", "lo", "hi", "wins", "losses"]].to_dict()}
                      for r, lab, c in LABEL_ROWS])
    b = (pooled[pooled.batch != "all"].set_index("batch").loc[BATCHES].reset_index()
         .assign(short=lambda d: d.batch.map(SHORT)))

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12.5, 5.2), gridspec_kw={"width_ratios": [1.15, 1]})
    fig.subplots_adjust(left=0.165, right=0.985, top=0.80, bottom=0.165, wspace=0.62)

    # A: the four contrasts
    n = len(a)
    ys = np.arange(n)[::-1]
    ax.axvline(0, color=AXIS, lw=1, zorder=1)
    for y, r in zip(ys, a.itertuples()):
        dot_ci(ax, y, r.lo, r.hi, r.delta, r.color)
    ax.set_yticks(ys)
    ax.set_yticklabels([f"{r.label}\n{r.run}" for r in a.itertuples()], fontsize=9)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.set_ylim(-0.75, n - 0.4)
    ax.set_xlim(-0.05, 0.08)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:+.2f}" if v else "0"))
    ax.set_xlabel(f"Δ Dice vs {BASE}, paired by tile, slide-bootstrap 95% CI")
    tr = ax.get_yaxis_transform()
    ax.text(1.02, n - 0.3, "Δ Dice [95% CI]", transform=tr, fontsize=8.5, color=MUTED, ha="left", va="bottom")
    for y, r in zip(ys, a.itertuples()):
        ax.text(1.02, y, fmt_delta(r.delta, r.lo, r.hi), transform=tr, fontsize=8.5, color=INK2,
                ha="left", va="center")
    ax.set_title("A  Pooled over 400 reference tiles", loc="left", fontsize=10.5, color=INK, pad=12)
    ax.legend(handles=[plt.Line2D([], [], marker="o", ls="-", color=ORANGE, mec=SURFACE, ms=7.5, label="students retrained on the corrector's v5 labels"),
                       plt.Line2D([], [], marker="o", ls="-", color=BLUE, mec=SURFACE, ms=7.5, label="v4 student fine-tuned on the reviewed tiles only")],
              loc="lower right", fontsize=8, handlelength=1.6, borderaxespad=0.4)

    # B: per batch, seed-pooled
    x = np.arange(len(b))
    bx.axhline(0, color=AXIS, lw=1, zorder=1)
    bx.bar(x, b.delta, width=0.22, color=ORANGE, zorder=2, lw=0)
    bx.vlines(x, b.lo, b.hi, color=INK2, lw=1.2, zorder=3)
    for xi, r in zip(x, b.itertuples()):
        up = r.delta >= 0
        bx.text(xi, (r.hi + 0.006) if up else (r.lo - 0.006), f"{r.delta:+.2f}", ha="center",
                va="bottom" if up else "top", fontsize=8.5, color=INK2)
    bx.set_xticks(x)
    bx.set_xticklabels(b.short, fontsize=8.5)
    bx.grid(axis="x", visible=False)
    bx.tick_params(axis="x", length=0)
    bx.set_ylim(b.lo.min() - 0.035, b.hi.max() + 0.035)
    bx.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:+.2f}" if v else "0"))
    bx.set_ylabel("Δ Dice, v5 − v4 students, seeds pooled")
    bx.set_xlabel("held-out batch (50 reference tiles each)")
    bx.set_title("B  Per batch, seed-pooled, 95% CI", loc="left", fontsize=10.5, color=INK, pad=12)

    title(fig, "One model-reviewed round moves the students +0.02 toward the consensus",
          "Same folds, same tiles, same recipe (legacy); only the labels differ. Seeds pooled = the two seeds averaged per tile, then paired.")
    footer(fig, "Data: outputs/hitl/student_eval/student_tiles_s1.csv; mashpath.hitl.student_eval compare "
                f"(slide bootstrap, {N_BOOT} draws). Reference = model-reviewed consensus, not ground truth. "
                "The v5 labels are the corrector's relabel of all 37k tiles from ~1,300 reviewed ones per fold.")
    save(fig, "fig_day_labels")
    return a, b


# ---------------------------------------------------------------- figure 3: stability
PANELS = [
    ("r1_v4_legacy", "legacy_v4", "unweighted BCE + Dice, batch × mean vote"),
    ("r1_v4", "packed_v4", "certainty BCE + vote-weighted Dice (the bug)"),
    ("r2_v4_soft", "soft_v4", "certainty BCE + soft-label Dice (repaired)"),
    ("r3_v4_hard", "hard_v4", "certainty BCE + hard Dice (control)"),
]


def histories(tag: str) -> dict[str, pd.DataFrame]:
    d = UNET / tag
    return {f.name: pd.read_csv(f / "history.csv") for f in sorted(d.iterdir())
            if (f / "history.csv").exists()} if d.exists() else {}


def fig_stability() -> pd.DataFrame:
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.4), sharex=True)
    fig.subplots_adjust(left=0.07, right=0.985, top=0.80, bottom=0.13, hspace=0.42, wspace=0.18)
    rows = []
    for ax, (tag, run, desc) in zip(axes.ravel(), PANELS):
        hs = histories(tag)
        ratios = {f: h.val_loss.max() / h.val_loss.min() for f, h in hs.items()}
        worst = max(ratios, key=ratios.get)
        for f, h in hs.items():
            if f != worst:
                ax.plot(h.epoch + 1, h.val_loss, color=AXIS, lw=1.4, zorder=2)
        h = hs[worst]
        ax.plot(h.epoch + 1, h.val_loss, color=BLUE, lw=2, marker="o", ms=4, mec=SURFACE, mew=1, zorder=3)
        ax.text(h.epoch.iloc[-1] + 1.25, h.val_loss.iloc[-1], SHORT[worst], fontsize=8.5, color=INK2,
                ha="left", va="center")
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(mticker.LogLocator(base=10, subs=(1, 2, 5)))
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_locator(mticker.NullLocator())
        ax.set_title(f"{run}: {desc}", loc="left", fontsize=10, color=INK, pad=20)
        med = float(np.median(list(ratios.values())))
        ax.text(0.0, 1.015, f"max/min val_loss: worst {ratios[worst]:.1f}× ({SHORT[worst]}), median over folds {med:.1f}×",
                transform=ax.transAxes, fontsize=8.5, color=INK2, ha="left", va="bottom")
        ax.set_xlim(0.5, 12.6)
        ax.set_xticks(range(1, 12))
        ax.grid(axis="x", visible=False)
        ax.tick_params(axis="x", length=0)
        rows.append({"run": run, "tag": tag, "folds": len(hs), "worst_fold": SHORT[worst],
                     "worst_ratio": ratios[worst], "median_ratio": med,
                     "min_epochs": min(len(h) for h in hs.values()), "max_epochs": max(len(h) for h in hs.values()),
                     **{f"ratio_{SHORT[f]}": r for f, r in ratios.items()}})
    for ax in axes[1]:
        ax.set_xlabel("epoch")
    for ax in axes[:, 0]:
        ax.set_ylabel("val_loss on the dev slides (log)")
    axes[0, 0].legend(handles=[plt.Line2D([], [], color=BLUE, lw=2, marker="o", ms=4, mec=SURFACE, label="fold with the largest swing"),
                               plt.Line2D([], [], color=AXIS, lw=1.4, label="the other seven held-out folds")],
                      loc="upper right", fontsize=8.5, handlelength=1.8)
    title(fig, "The vote-weighted Dice was blind to false positives: val_loss by epoch",
          "v4 labels, one line per held-out batch (8 folds). Each recipe minimises its own loss, so levels are NOT comparable across panels; the swing is.")
    footer(fig, "Data: outputs/unet/{r1_v4_legacy, r1_v4, r2_v4_soft, r3_v4_hard}/<fold>/history.csv (Fir, pulled by rsync). "
                "legacy's loss is scaled by the batch-mean vote fraction (~0.05), hence its level. Lines end early where early stopping fired.")
    save(fig, "fig_day_stability")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figure 4: non-liver
def fig_nonliver() -> tuple[pd.DataFrame, pd.DataFrame]:
    ws = pd.read_csv(NONLIVER / "slides_wholeslide.csv")
    ev = (ws[ws.batch == "2025-07-09_Evelyn_HE"]
          .assign(before=lambda d: 100 * d.fat_all, after=lambda d: 100 * d.fat_kept,
                  flagged_pct=lambda d: 100 * d.flagged_fraction)
          .sort_values("before", ascending=False).reset_index(drop=True))
    bexp = pd.read_csv(NONLIVER / "batches.csv").set_index("batch").loc[BATCHES]
    bws = pd.read_csv(NONLIVER / "batches_wholeslide.csv").set_index("batch")
    nslides_total = pd.read_csv(NONLIVER / "slides.csv").groupby("batch").size()
    per_batch = pd.DataFrame({
        "batch": BATCHES, "short": [SHORT[b] for b in BATCHES],
        "export_flagged_pct": 100 * bexp.flagged_fraction.to_numpy(),
        "export_slides": bexp.n_slides.to_numpy(),
        "export_tiles": bexp.n_tiles.to_numpy(), "export_flagged": bexp.n_flagged.to_numpy(),
        "wholeslide_flagged_pct": [100 * bws.flagged_fraction.get(b, np.nan) for b in BATCHES],
        "wholeslide_slides": [bws.n_slides.get(b, np.nan) for b in BATCHES],
        "wholeslide_tiles": [bws.n_tiles.get(b, np.nan) for b in BATCHES],
        "slides_in_batch": [nslides_total.get(b, np.nan) for b in BATCHES],
    })
    mean_before, mean_after = ev.before.mean(), ev.after.mean()

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 7.2), gridspec_kw={"width_ratios": [1.15, 1]})
    fig.subplots_adjust(left=0.095, right=0.845, top=0.82, bottom=0.115, wspace=0.6)

    # A: Evelyn, slide by slide
    n = len(ev)
    ys = np.arange(n)[::-1]
    ax.axvline(mean_before, color=MUTED, lw=1, zorder=1)
    ax.axvline(mean_after, color=ORANGE, lw=1, zorder=1)
    ax.text(mean_before + 0.02, n - 0.3, f"mean {mean_before:.2f}%", fontsize=8.5, color=INK2, ha="left", va="bottom")
    ax.text(mean_after + 0.02, n - 0.3, f"mean {mean_after:.2f}%", fontsize=8.5, color=INK2, ha="left", va="bottom")
    for y, r in zip(ys, ev.itertuples()):
        ax.plot([r.after, r.before], [y, y], color=AXIS, lw=1.6, zorder=2)
        ax.plot([r.before], [y], "o", ms=7, color=MUTED, mec=SURFACE, mew=1.5, zorder=3)
        ax.plot([r.after], [y], "o", ms=7, color=ORANGE, mec=SURFACE, mew=1.5, zorder=4)
    ax.set_yticks(ys)
    ax.set_yticklabels(ev.slide.str.replace("_HE", ""), fontsize=8.5)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.set_ylim(-0.7, n + 0.3)
    ax.set_xlim(0, 1.85)
    ax.set_xlabel("macro-fat fraction of tissue (%), survey detector, whole slide")
    tr = ax.get_yaxis_transform()
    ax.text(1.02, n + 0.05, "tiles flagged", transform=tr, fontsize=8, color=MUTED, ha="left", va="bottom")
    for y, r in zip(ys, ev.itertuples()):
        ax.text(1.02, y, f"{r.flagged_pct:.0f}%", transform=tr, fontsize=8.5, color=INK2, ha="left", va="center")
    keep = ev[ev.after > 0.5]  # the two slides that keep fat: the pathologist's first check
    for y, r in zip(ys[keep.index], keep.itertuples()):
        ax.annotate(f"{r.after:.2f}%", (r.after, y), xytext=(7, 0), textcoords="offset points",
                    fontsize=8, color=INK2, ha="left", va="center")
    ax.legend(handles=[plt.Line2D([], [], marker="o", ls="", color=MUTED, mec=SURFACE, ms=7, label="all tissue tiles"),
                       plt.Line2D([], [], marker="o", ls="", color=ORANGE, mec=SURFACE, ms=7, label="flagged tiles removed")],
              loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, fontsize=8.5, handletextpad=0.3, borderaxespad=0)
    ax.set_title("A  The 23 Evelyn slides, sorted by fat before the filter", loc="left", fontsize=10.5, color=INK, pad=26)

    # B: per batch flagged fraction; the numbers live in two columns at the right
    m = len(per_batch)
    yb = np.arange(m)[::-1]
    bx.barh(yb, per_batch.export_flagged_pct, height=0.42, color=BLUE, zorder=2, lw=0)
    has = per_batch.wholeslide_flagged_pct.notna()
    bx.plot(per_batch.wholeslide_flagged_pct[has], yb[has.to_numpy()], "D", ms=7, color=AQUA, mec=SURFACE, mew=1.5, zorder=4)
    trb = bx.get_yaxis_transform()
    bx.text(1.03, m - 0.35, "export", transform=trb, fontsize=8, color=MUTED, ha="left", va="bottom")
    bx.text(1.22, m - 0.35, "whole slide (slides run)", transform=trb, fontsize=8, color=MUTED, ha="left", va="bottom")
    for y, r in zip(yb, per_batch.itertuples()):
        bx.text(1.03, y, f"{r.export_flagged_pct:.1f}%", transform=trb, fontsize=8.5, color=INK2, ha="left", va="center")
        if not np.isnan(r.wholeslide_flagged_pct):
            bx.text(1.22, y, f"{r.wholeslide_flagged_pct:.1f}%  ({int(r.wholeslide_slides)} of {int(r.slides_in_batch)})",
                    transform=trb, fontsize=8.5, color=INK2, ha="left", va="center")
        else:
            bx.text(1.22, y, "not run", transform=trb, fontsize=8.5, color=MUTED, ha="left", va="center")
    bx.set_yticks(yb)
    bx.set_yticklabels(per_batch.short, fontsize=9)
    bx.tick_params(axis="y", length=0)
    bx.grid(axis="y", visible=False)
    bx.set_ylim(-0.8, m - 0.3)
    bx.set_xlim(0, 30)
    bx.set_xlabel("tiles flagged non-liver or unusable (%)")
    bx.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=BLUE, label="150-tile export per slide, every slide"),
                       plt.Line2D([], [], marker="D", ls="", color=AQUA, mec=SURFACE, ms=7, label="every tissue tile, slides run")],
              loc="lower right", fontsize=8.5, handlelength=1.2)
    bx.set_title("B  Flagged fraction per batch", loc="left", fontsize=10.5, color=INK, pad=26)

    title(fig, f"Evelyn is a quarter lung: slide fat {mean_before:.2f}% $\\rightarrow$ {mean_after:.2f}%",
          "Non-liver tile filter on all 50,199 tissue tiles of the 23 Evelyn slides: every slide drops. The other batches flag < 3% of tiles and move by at most +0.23 pp.",
          y=0.945)
    footer(fig, "Data: outputs/hitl/nonliver/slides_wholeslide.csv (survey detector; Fir job 66711477), batches.csv (export, v4 teacher), "
                "batches_wholeslide.csv (only slides with ≥ 3 flagged export tiles were run, so non-Evelyn whole-slide values are biased upward). "
                "'Lung' is a model-reviewed tile call, not a pathologist's.")
    save(fig, "fig_day_nonliver")
    return ev, per_batch


# ---------------------------------------------------------------- the numbers file
def write_md(recipes: pd.DataFrame, labels: pd.DataFrame, perbatch: pd.DataFrame, stab: pd.DataFrame,
             ev: pd.DataFrame, nl: pd.DataFrame, pooled_dice: pd.Series) -> Path:
    L = []
    L.append("# Day figures, 2026-10-21/22: what each one plots\n")
    L.append("Generated by `figures/make_day_figures.py` from data already on disk; re-run it to regenerate "
             "the PNG/PDF pairs and this file. Every Dice here is against the double-read REFERENCE "
             "consensus (400 tiles, 50 per batch, scored under the fold that held the batch out): a "
             f"**model-reviewed consensus, not ground truth**. Paired deltas are by tile with a slide-bootstrap 95% CI ({N_BOOT} draws, seed 0), "
             "from `mashpath.hitl.student_eval.compare`.\n")

    L.append("## 1. `fig_day_recipes` — Correct per-pixel weighting buys nothing; wrong weighting cost 0.14\n")
    L.append("Source: `outputs/hitl/student_eval/student_tiles_s1.csv` (round-3 score, Fir job 66724083). "
             f"Base: `legacy_v4` seed 0, pooled Dice {pooled_dice[BASE]:.3f}. Rows ordered by Δ.\n")
    L.append("| run | recipe | Δ Dice vs legacy_v4 | 95% CI | pooled Dice | tiles better / worse |")
    L.append("| --- | --- | ---: | --- | ---: | --- |")
    for r in recipes.itertuples():
        L.append(f"| `{r.run}` | {r.label} | {r.delta:+.3f} | [{r.lo:+.3f}, {r.hi:+.3f}] | {r.dice:.3f} | {r.wins} / {r.losses} |")
    noise = recipes[recipes.run == "legacy_v4_s1"].iloc[0]
    L.append(f"\nThe gray band is the seed-replicate CI, [{noise.lo:+.3f}, {noise.hi:+.3f}]: every correctly weighted recipe "
             "sits inside it; only the vote-weighted Dice (`packed_v4`) is outside, and by 0.14.\n")

    L.append("## 2. `fig_day_labels` — One model-reviewed round moves the students +0.02 toward the consensus\n")
    L.append("Source: as above. Seeds pooled = `legacy_v4` and `legacy_v4_s1` averaged per tile, likewise `legacy_v5` and `legacy_v5_s1`, then paired.\n")
    L.append("**Panel A**, pooled over the 400 tiles:\n")
    L.append("| run | contrast | Δ Dice vs legacy_v4 | 95% CI | tiles better / worse |")
    L.append("| --- | --- | ---: | --- | --- |")
    for r in labels.itertuples():
        L.append(f"| `{r.run}` | {r.label} | {r.delta:+.3f} | [{r.lo:+.3f}, {r.hi:+.3f}] | {int(r.wins)} / {int(r.losses)} |")
    L.append("\n**Panel B**, per batch, seed-pooled `legacy_v5 − legacy_v4` (50 tiles each):\n")
    L.append("| batch | Δ Dice | 95% CI | tiles better / worse |")
    L.append("| --- | ---: | --- | --- |")
    for r in perbatch.itertuples():
        L.append(f"| {r.short} | {r.delta:+.3f} | [{r.lo:+.3f}, {r.hi:+.3f}] | {r.wins} / {r.losses} |")
    L.append("")

    L.append("## 3. `fig_day_stability` — The vote-weighted Dice was blind to false positives: val_loss by epoch\n")
    L.append("Source: `outputs/unet/<tag>/<fold>/history.csv`, v4 labels, 8 held-out folds per recipe. Levels are not comparable "
             "across panels (each recipe minimises its own loss; legacy's is scaled by the batch-mean vote fraction, ~0.05). "
             "max/min = the ratio of the largest to the smallest `val_loss` over the epochs a fold ran.\n")
    L.append("| run | tag | folds | epochs run | worst fold | worst max/min | median max/min | " + " | ".join(SHORT.values()) + " |")
    L.append("| --- | --- | ---: | --- | --- | ---: | ---: | " + " | ".join("---:" for _ in SHORT) + " |")
    for _, r in stab.iterrows():  # iterrows: itertuples would rename the hyphenated ratio_* columns
        cells = " | ".join(f"{r.get(f'ratio_{s}', float('nan')):.1f}×" for s in SHORT.values())
        L.append(f"| `{r['run']}` | `{r['tag']}` | {r['folds']} | {r['min_epochs']}–{r['max_epochs']} | {r['worst_fold']} | "
                 f"{r['worst_ratio']:.1f}× | {r['median_ratio']:.1f}× | {cells} |")
    L.append("")

    mb, ma = ev.before.mean(), ev.after.mean()
    L.append(f"## 4. `fig_day_nonliver` — Evelyn is a quarter lung: slide fat {mb:.2f}% → {ma:.2f}%\n")
    L.append("Source: `outputs/hitl/nonliver/slides_wholeslide.csv` (23 Evelyn slides, every tissue tile, the survey's own "
             "macro-fat detector; Fir array 66711477), `batches.csv` (the 150-tile export per slide, v4 teacher fat) and "
             "`batches_wholeslide.csv` (whole-slide, only the 43 slides run: all 23 Evelyn plus the 20 slides with ≥ 3 flagged "
             "export tiles, so the non-Evelyn whole-slide fractions are selected upward). 'Lung' is a model-reviewed tile call.\n")
    L.append(f"**Panel A**: mean of slides {mb:.2f}% → {ma:.2f}% (Δ {ma - mb:+.2f} pp); every slide drops, by "
             f"{-ev.delta_pp.max():.2f} to {-ev.delta_pp.min():.2f} pp; tiles flagged {ev.flagged_pct.min():.1f}–{ev.flagged_pct.max():.1f}% "
             f"(pooled {100 * ev.n_flagged.sum() / ev.n_tiles.sum():.1f}% of {ev.n_tiles.sum():,} tiles). "
             f"Two slides keep fat after the filter: " + ", ".join(f"{r.slide} {r.after:.2f}%" for r in ev[ev.after > 0.5].itertuples()) + ".\n")
    L.append("| slide | tiles | flagged % | fat all tiles % | fat kept % | Δ pp |")
    L.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for r in ev.itertuples():
        L.append(f"| {r.slide} | {r.n_tiles:,} | {r.flagged_pct:.1f} | {r.before:.2f} | {r.after:.2f} | {r.delta_pp:+.2f} |")
    L.append("\n**Panel B**, flagged fraction per batch:\n")
    L.append("| batch | export: slides | tiles | flagged | % | whole slide: slides run / in batch | tiles | % |")
    L.append("| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |")
    for r in nl.itertuples():
        if np.isnan(r.wholeslide_flagged_pct):
            w = "— | — | —"
        else:
            w = f"{int(r.wholeslide_slides)} / {int(r.slides_in_batch)} | {int(r.wholeslide_tiles):,} | {r.wholeslide_flagged_pct:.2f}"
        L.append(f"| {r.short} | {int(r.export_slides)} | {int(r.export_tiles):,} | {int(r.export_flagged)} | {r.export_flagged_pct:.2f} | {w} |")
    L.append("")
    out = FIG / "DAY_FIGURES.md"
    out.write_text("\n".join(L) + "\n")
    return out


def main() -> int:
    tiles = pd.read_csv(TILES)
    cmp = compare(tiles, BASE, N_BOOT)
    pooled = seed_pooled(tiles)
    recipes = fig_recipes(cmp, tiles)
    labels, perbatch = fig_labels(cmp, pooled)
    stab = fig_stability()
    ev, nl = fig_nonliver()
    md = write_md(recipes, labels, perbatch, stab, ev, nl, tiles.groupby("run")["dice"].mean())
    for name in ("fig_day_recipes", "fig_day_labels", "fig_day_stability", "fig_day_nonliver"):
        print(FIG / f"{name}.png")
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
