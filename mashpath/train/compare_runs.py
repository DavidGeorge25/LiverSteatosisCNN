"""Leave-one-batch-out runs side by side, one row per run, fold-aggregated.

Written for the teacher question -- v2 vs v3 vs v4 labels under one training
recipe -- so it reports what `STEATOSIS_VESSELS.md` §5c says to quote: the
CCl4 floor (the CCl4 fold only), held-out chow across every fold, and an
effect size beside the AUC rather than the NASH/chow ratio.

    python -m mashpath.train.compare_runs \
        v2=outputs/unet/fir_lobo_certainty_bce \
        v3=outputs/unet/fir_lobo_v3_certainty v4=outputs/unet/fir_lobo_v4_certainty
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .unet import slide_summary

CCL4 = "2026-04-20_CCl4_HE"


def _d(chow, nash) -> float:
    a, b = np.asarray(chow, float), np.asarray(nash, float)
    s = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1))
                / (len(a) + len(b) - 2))
    return float((b.mean() - a.mean()) / s)


def fold_rows(run: Path) -> pd.DataFrame:
    rows = []
    for fold in sorted(p for p in run.iterdir() if (p / "summary.json").exists()):
        s = json.loads((fold / "summary.json").read_text())
        sl = slide_summary(pd.read_csv(fold / "predictions_reserved.csv"))
        chow = sl[sl.diet == "chow"].model_fat * 100
        nash = sl[sl.diet == "nash"].model_fat * 100
        fl = s.get("floor", {})
        rows.append({
            "fold": fold.name,
            "dice": s["dice_vs_teacher"],
            "chow_mean": chow.mean(), "chow_max": chow.max(),
            "nash_mean": nash.mean(), "nash_min": nash.min(),
            "auc": s["external"]["model_auc"], "d": _d(chow, nash),
            "floor_mean": fl.get("model_mean", np.nan) * 100 if "model_mean" in fl else np.nan,
            "floor_worst": fl.get("model_worst", np.nan) * 100 if "model_worst" in fl else np.nan,
            "teacher_floor_mean": fl.get("teacher_mean", np.nan) * 100 if "teacher_mean" in fl else np.nan,
            "teacher_floor_worst": fl.get("teacher_worst", np.nan) * 100 if "teacher_worst" in fl else np.nan,
        })
    return pd.DataFrame(rows)


def summarise(name: str, f: pd.DataFrame) -> dict:
    c = f[f.fold == CCL4]
    return {
        "run": name, "folds": len(f),
        "worst_auc": f.auc.min(), "mean_d": f.d.mean(), "min_d": f.d.min(),
        "chow_mean": f.chow_mean.mean(), "chow_worst": f.chow_max.max(),
        "nash_mean": f.nash_mean.mean(), "nash_min": f.nash_min.min(),
        "ccl4_floor_mean": c.floor_mean.iloc[0] if len(c) else np.nan,
        "ccl4_floor_worst": c.floor_worst.iloc[0] if len(c) else np.nan,
        "teacher_floor_mean": c.teacher_floor_mean.iloc[0] if len(c) else np.nan,
        "teacher_floor_worst": c.teacher_floor_worst.iloc[0] if len(c) else np.nan,
        "dice_mean": f.dice.mean(), "dice_worst": f.dice.min(),
    }


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    out = []
    folds = []
    for a in args:
        name, path = a.split("=", 1)
        f = fold_rows(Path(path))
        folds.append(f.assign(run=name))
        out.append(summarise(name, f))
    df = pd.DataFrame(out)
    pd.set_option("display.width", 240)
    print(df.round(3).to_string(index=False))
    Path("outputs/unet/compare").mkdir(parents=True, exist_ok=True)
    df.to_csv("outputs/unet/compare/runs.csv", index=False)
    pd.concat(folds).to_csv("outputs/unet/compare/folds.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
