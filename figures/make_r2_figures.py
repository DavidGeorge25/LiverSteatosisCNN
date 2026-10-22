"""Round-2 recipe figures: did repairing the Dice term repair the training?

    .venv/bin/python figures/make_r2_figures.py

Reads each fold's `history.csv` under outputs/unet/<tag>/<fold>/ (pulled from
Fir with rsync; the checkpoints stay there) and the reference-consensus tile
table `outputs/hitl/student_eval/student_tiles.csv` written by
`mashpath.hitl.student_eval score` on Fir. Writes

    figures/r2_val_loss.png      val_loss per epoch, one panel per recipe,
                                 one line per held-out fold
    figures/r2_consensus_dice.png per-batch Dice against the double-read
                                 reference consensus, one marker per recipe

The curves are on the loss each recipe minimised, so their LEVELS are not
comparable across panels (legacy's loss is scaled by the batch-mean vote
fraction, ~0.05). What is comparable is their shape: a recipe whose val_loss
doubles and halves between epochs picks its checkpoint by luck.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
UNET = ROOT / "outputs" / "unet"
TILES = ROOT / "outputs" / "hitl" / "student_eval" / "student_tiles.csv"

# run name (as student_eval names it) -> fold directory tag
RUNS = {
    "legacy_v4": "r1_v4_legacy", "legacy_v5": "r1_v5_legacy",
    "packed_v4": "r1_v4", "packed_v5": "r1_v5",
    "soft_v4": "r2_v4_soft", "soft_v5": "r2_v5_soft",
    "soft_lr3e4_v4": "r2_v4_soft_lr3e4", "soft_lr3e4_v5": "r2_v5_soft_lr3e4",
    "hard_v4": "r3_v4_hard", "hard_v5": "r3_v5_hard",
    "legacy_v4_s1": "r3s1_v4_legacy", "soft_v4_s1": "r3s1_v4_soft", "legacy_v5_s1": "r3s1_v5_legacy",
}
SHORT = {"2025-03-07_Jaya HE": "Jaya", "2025-04-29HE": "04-29", "2025-07-09_Evelyn_HE": "Evelyn",
         "2025-08-25HE": "08-25", "2025-09-24HE": "09-24", "2025-11-14HE": "11-14",
         "2026-04-20_CCl4_HE": "CCl4", "P273-2026-02-13_Christina HE": "Christina"}


def histories(tag: str) -> dict[str, pd.DataFrame]:
    d = UNET / tag
    if not d.exists():
        return {}
    return {f.name: pd.read_csv(f / "history.csv") for f in sorted(d.iterdir())
            if (f / "history.csv").exists()}


def val_loss_figure(present: list[str]) -> Path:
    n = len(present)
    cols = (n + 2) // 3
    fig, axes = plt.subplots(3, cols, figsize=(3.6 * cols, 9), squeeze=False)
    for ax, name in zip(axes.ravel(), present):
        hs = histories(RUNS[name])
        for fold, h in hs.items():
            # One colour per held-out batch in every panel, so a missing fold
            # does not shift the colours of the ones after it.
            ax.plot(h["epoch"] + 1, h["val_loss"], marker="o", ms=2.5, lw=1,
                    color=f"C{list(SHORT).index(fold)}", label=SHORT.get(fold, fold))
        rng = max((h["val_loss"].max() / max(h["val_loss"].min(), 1e-9)) for h in hs.values()) if hs else float("nan")
        ax.set_title(f"{name}   max/min val_loss {rng:.1f}x", fontsize=9)
        ax.set_xlabel("epoch"); ax.set_ylabel("val_loss (dev slides)")
        ax.set_yscale("log")
        ax.grid(alpha=.3)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    axes.ravel()[0].legend(fontsize=6, ncol=2)
    fig.suptitle("Validation loss by epoch, one line per held-out fold (levels not comparable across panels)", fontsize=10)
    fig.tight_layout()
    out = ROOT / "figures" / "r2_val_loss.png"
    fig.savefig(out, dpi=150); plt.close(fig)
    return out


def consensus_figure(tiles: pd.DataFrame) -> Path:
    runs = [r for r in RUNS if r in set(tiles["run"])]
    g = tiles.groupby(["run", "batch"])["dice"].mean().unstack("run")[runs]
    g.index = [SHORT.get(b, b) for b in g.index]
    pooled = tiles.groupby("run")["dice"].mean()[runs]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = range(len(g))
    for i, r in enumerate(runs):
        ax.plot(list(x), g[r], marker="o", lw=1, label=f"{r} (pooled {pooled[r]:.3f})")
    ax.set_xticks(list(x)); ax.set_xticklabels(g.index, rotation=30, ha="right")
    ax.set_ylabel("Dice vs reference consensus (out of batch)")
    ax.set_ylim(0, 1); ax.grid(alpha=.3)
    ax.legend(fontsize=7)
    ax.set_title("Students graded on the 400 double-read REFERENCE tiles (model-reviewed consensus, not ground truth)", fontsize=9)
    fig.tight_layout()
    out = ROOT / "figures" / "r2_consensus_dice.png"
    fig.savefig(out, dpi=150); plt.close(fig)
    return out


def main() -> int:
    present = [n for n, t in RUNS.items() if histories(t)]
    print("runs with histories:", present)
    print(val_loss_figure(present))
    tiles_path = Path(sys.argv[1]) if len(sys.argv) > 1 else TILES
    if tiles_path.exists():
        print(consensus_figure(pd.read_csv(tiles_path)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
