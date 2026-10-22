"""The non-liver tile filter on every slide of the nine-batch cohort.

    .venv/bin/python figures/make_nonliver_cohort_figure.py

Reads outputs/hitl/nonliver/cohort_corrected.csv (one row per slide: fat
over all tissue tiles and over the unflagged ones, the survey detector on
every tile; `nonliver_slides cohort`) and cohort_corrected_batches.csv, and
writes figures/nonliver_cohort.{png,pdf}: per batch, every slide's fat
before and after the filter as a paired point, batches in dataset order,
the flagged fraction per batch written above.

Palette and chrome are those of figures/make_day_figures.py (blue = measured,
orange = after the model-reviewed correction), copied rather than imported
so this script does not depend on that one's data files.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "figures"
NONLIVER = ROOT / "outputs" / "hitl" / "nonliver"

# ---------------------------------------------------------------- palette
# make_day_figures.py's slots (dataviz reference palette, light mode).
BLUE = "#2a78d6"      # slot 1: the primary measured series
ORANGE = "#eb6834"    # slot 2: after a model-reviewed correction
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SURFACE = "#ffffff"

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

# make_day_figures.py's dataset order, with Celina (not in the training
# manifest, so absent there) in its chronological place.
SHORT = {"2025-03-07_Jaya HE": "Jaya", "2025-03-28_Celina 656D H&E": "Celina",
         "2025-04-29HE": "04-29", "2025-07-09_Evelyn_HE": "Evelyn",
         "2025-08-25HE": "08-25", "2025-09-24HE": "09-24", "2025-11-14HE": "11-14",
         "2026-04-20_CCl4_HE": "CCl4", "P273-2026-02-13_Christina HE": "Christina"}
BATCHES = list(SHORT)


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


def jitter(values: np.ndarray, width: float) -> np.ndarray:
    """Deterministic horizontal spread: slides ranked by value fan out across
    the slot, so paired lines do not all sit on one vertical."""
    n = len(values)
    if n == 1:
        return np.zeros(1)
    rank = np.argsort(np.argsort(values))
    return (rank / (n - 1) - 0.5) * width


def main() -> None:
    sl = pd.read_csv(NONLIVER / "cohort_corrected.csv")
    bt = pd.read_csv(NONLIVER / "cohort_corrected_batches.csv").set_index("batch")
    sl = sl[sl.batch.isin(BATCHES) & sl.run.astype(bool)]
    present = [b for b in BATCHES if b in set(sl.batch)]
    batch_rows = bt.groupby(level=0).agg(n_slides=("n_slides", "sum"), n_tiles=("n_tiles", "sum"),
                                         n_flagged=("n_flagged", "sum"), n_survey_slides=("n_survey_slides", "sum"))
    batch_rows["flagged_pct"] = 100 * batch_rows.n_flagged / batch_rows.n_tiles

    fig, ax = plt.subplots(figsize=(12.5, 6.4))
    fig.subplots_adjust(left=0.065, right=0.985, top=0.80, bottom=0.19)
    # sqrt y: the Evelyn drop (1.2 -> 0.2) and the 0-16% range of the fat
    # batches must both be legible; log would lose the slides at zero.
    ax.set_yscale("function", functions=(np.sqrt, np.square))
    ticks = [0, 0.25, 1, 2, 4, 8, 16]
    ax.set_yticks(ticks)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_ylim(0, 18)
    ax.grid(axis="x", visible=False)

    half, spread = 0.2, 0.16
    xs = np.arange(len(present))
    n_moved = 0
    for x, b in zip(xs, present):
        d = sl[sl.batch == b]
        before, after = 100 * d.fat_all.to_numpy(), 100 * d.fat_kept.to_numpy()
        j = jitter(before, spread)
        xb, xa = x - half + j, x + half + j
        for b0, a0, p, q in zip(before, after, xb, xa):
            ax.plot([p, q], [b0, a0], color=AXIS, lw=0.9, zorder=2, solid_capstyle="round")
        ax.plot(xb, before, "o", ms=5, color=BLUE, mec=SURFACE, mew=0.9, zorder=3)
        ax.plot(xa, after, "o", ms=5, color=ORANGE, mec=SURFACE, mew=0.9, zorder=4)
        # per-batch means as short rules through each half-slot
        ax.hlines(before.mean(), x - half - spread / 2 - 0.05, x - half + spread / 2 + 0.05,
                  color=BLUE, lw=2, zorder=5)
        ax.hlines(after.mean(), x + half - spread / 2 - 0.05, x + half + spread / 2 + 0.05,
                  color=ORANGE, lw=2, zorder=5)
        r = batch_rows.loc[b]
        n_moved += int(d.changed_gt_0_1pp.sum())
        # the annotation row: flagged fraction, n, mean before -> after
        flag_lab = f"{r.flagged_pct:.2f}%" if r.flagged_pct < 0.1 else f"{r.flagged_pct:.1f}%"
        ax.text(x, 1.0, f"{flag_lab} flagged", transform=ax.get_xaxis_transform(),
                fontsize=9.5, color=INK, ha="center", va="bottom", fontweight="bold")
        ax.text(x, 1.065, f"mean {before.mean():.2f} $\\rightarrow$ {after.mean():.2f}%",
                transform=ax.get_xaxis_transform(), fontsize=8.5, color=INK2, ha="center", va="bottom")
        n_lab = f"n = {int(r.n_slides)}" if r.n_slides == r.n_survey_slides else f"n = {int(r.n_slides)} of {int(r.n_survey_slides)}"
        ax.text(x, 1.125, n_lab, transform=ax.get_xaxis_transform(),
                fontsize=8, color=MUTED, ha="center", va="bottom")
    ax.set_xticks(xs)
    ax.set_xticklabels([SHORT[b] for b in present])
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.7, len(present) - 0.4)
    ax.set_ylabel("macro-fat fraction of tissue (%), survey detector, every tissue tile  [sqrt scale]")
    ax.legend(handles=[plt.Line2D([], [], marker="o", ls="", color=BLUE, mec=SURFACE, ms=6, label="all tissue tiles"),
                       plt.Line2D([], [], marker="o", ls="", color=ORANGE, mec=SURFACE, ms=6,
                                  label="flagged tiles removed (non-liver or unusable)"),
                       plt.Line2D([], [], ls="-", color=INK2, lw=2, label="batch mean")],
              loc="upper left", bbox_to_anchor=(0.0, -0.075), ncol=3, handletextpad=0.4, borderaxespad=0,
              columnspacing=1.8)

    ev = sl[sl.batch == "2025-07-09_Evelyn_HE"]
    others = sl[sl.batch != "2025-07-09_Evelyn_HE"]
    ev_b, ev_a = 100 * ev.fat_all.mean(), 100 * ev.fat_kept.mean()
    oth_flag = 100 * others.n_flagged.sum() / others.n_tiles.sum()
    oth_max = others.delta_pp.abs().max()
    title(fig, f"Across all {len(sl)} slides the filter moves one batch: Evelyn, {ev_b:.2f}% $\\rightarrow$ {ev_a:.2f}%",
          f"Non-liver tile filter on every tissue tile of {len(sl)} slides in {len(present)} batches. Outside Evelyn "
          f"{oth_flag:.1f}% of tiles are flagged and no slide's fat changes by more than {oth_max:.2f} pp; "
          f"{n_moved} slides change by > 0.1 pp.",
          y=0.935)
    footer(fig, "Data: outputs/hitl/nonliver/cohort_corrected.csv (nonliver_slides cohort; Fir jobs 66711477 and 66734458, "
                "survey detector on every tissue tile, logistic image-only filter at t = 0.658). "
                "'Non-liver' is a model-reviewed tile call, not a pathologist's; the filter's recall on blood and debris is weak "
                "(STEATOSIS_CORRECTOR.md section 10.6), so a flagged tile outside Evelyn is a candidate.")
    outs = save(fig, "nonliver_cohort")
    print("\n".join(str(o) for o in outs))


if __name__ == "__main__":
    main()
