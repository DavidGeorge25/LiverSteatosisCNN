"""Choose a student's output operating point on the negative control, then grade it.

The teacher's parameters were set against the CCl4 cohort, the one place where
every fat pixel is a known false positive. This does the same for a trained
student, at the output: a probability cut-off `t` and a minimum predicted
component area `a` (px). For each run it predicts, once, with the fold that
held each tile's batch out:

  * every CCl4 tile (the CCl4 fold only; REFERENCE-pool tiles excluded),
  * every R22-354 tile (all eight folds: the reserved batch is unseen by all),
  * the pathologist's held-back fields (`ingest.py` reference dir),

and records fat pixels for every (t, a) in the grid, so the choice costs no
second prediction. The rule, fixed before looking at the pathologist's scores:
the least aggressive (t, a), ordered by t then a, whose worst CCl4 slide is at
or under `--floor` (default 0.35%, the protocol's ship gate). Her Dice, fat
bias, the chow/NASH extremes and the CCl4 floor are then reported at that
point, and at the run's default (0.5, 150) for comparison.

    .venv-metal/bin/python -m mashpath.hitl.floorcal run \\
        --run v4=outputs/unet/r1_v4_legacy --run corr=outputs/unet/r7_corr_s0 \\
        --reference outputs/hitl/reference/r1_path --out outputs/hitl/floorcal

`NAME=DIR1+DIR2` grades the seed ensemble (mean probability); `--tta 8` averages
the eight flips/rotations; `--work` adds the pathologist's work fields.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

T_GRID = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
A_GRID = (0, 50, 100, 150, 300, 600, 1000)
# Extra cut-offs counted for the small-droplet rule only (`context_rule`).
T_LOW = (0.1, 0.15, 0.2, 0.25)
CCL4 = "2026-04-20_CCl4_HE"
SRC = Path("outputs/dataset_v4_local")
RESERVED = Path("outputs/dataset_v4_local_reserved")
EXCLUDE = Path("outputs/hitl/sets/reference.txt")


def _read(p: Path, color: bool = False) -> np.ndarray:
    if color:
        return cv2.cvtColor(cv2.imread(str(p), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)


def _areas(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(component label image, area per label) for one boolean mask."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return lab, stats[:, cv2.CC_STAT_AREA]


def grid_counts(prob: np.ndarray, tissue: np.ndarray, ref: np.ndarray | None = None) -> dict:
    """Fat px (and, with a reference mask, intersection px) for every (t, a)."""
    out = {}
    for t in T_LOW + T_GRID:
        m = (prob >= t) & tissue
        lab, area = _areas(m)
        for a in A_GRID:
            keep = area >= a
            keep[0] = False
            k = keep[lab]
            out[f"fat_{t}_{a}"] = int(k.sum())
            if ref is not None:
                out[f"int_{t}_{a}"] = int((k & ref).sum())
    return out


def _predict(models, x: np.ndarray, tta: int = 1) -> np.ndarray:
    """Mean probability over the models (a seed ensemble) and, with tta 4 or 8,
    over flipped / rotated copies mapped back."""
    views = [(False, 0), (True, 0), (False, 2), (True, 2), (False, 1), (True, 1), (False, 3), (True, 3)][:tta]
    acc = 0.0
    for m in models:
        for flip, k in views:
            v = x[:, :, ::-1] if flip else x
            v = np.rot90(v, k, axes=(1, 2))
            p = np.asarray(m.predict_on_batch(np.ascontiguousarray(v)))[..., 0]
            p = np.rot90(p, -k, axes=(1, 2))
            acc = acc + (p[:, :, ::-1] if flip else p)
    return acc / (len(models) * len(views))


def predict_set(model, root: Path, ids: list[str], ref: Path | None = None,
                batch: int = 16, tta: int = 1) -> list[dict]:
    models = model if isinstance(model, list) else [model]
    rows = []
    for i in range(0, len(ids), batch):
        chunk = ids[i:i + batch]
        img_root = ref if ref is not None else root
        x = np.stack([_read(img_root / "images" / f"{t}.png", True) for t in chunk]).astype(np.float32) / 255.0
        p = _predict(models, x, tta)
        for t, pr in zip(chunk, p):
            tp = img_root / "tissue" / f"{t}.png"
            tis = (_read(tp) > 127) if tp.exists() else np.ones(pr.shape, bool)
            r = {"tile_id": t, "tissue_px": int(tis.sum())}
            refm = None
            if ref is not None:
                refm = (_read(ref / "labels" / f"{t}.png") > 127) & tis
                r["ref_px"] = int(refm.sum())
            r.update(grid_counts(pr, tis, refm))
            rows.append(r)
    return rows


def run_one(name: str, run_dir, reference: Path, out: Path,
            src: Path | None = None, reserved: Path | None = None,
            exclude: Path | None = None, work: Path | None = None,
            tta: int = 1) -> pd.DataFrame:
    """`run_dir` may be a list of run directories: their fold models are
    averaged (a seed ensemble). `work` adds the pathologist's work fields
    (set "work", out-of-fold like the reference)."""
    os.environ.setdefault("KERAS_BACKEND", "tensorflow")
    import keras
    cache = out / f"{name}.pkl"
    if cache.exists():
        return pd.read_pickle(cache)
    SRC_, RES_ = src or SRC, reserved or RESERVED
    ex = exclude or EXCLUDE
    excl = set(ex.read_text().split()) if ex and ex.exists() else set()
    man = pd.read_csv(SRC_ / "manifest.csv")
    ccl4 = man[(man.batch == CCL4) & ~man.id.isin(excl)]
    res = pd.read_csv(RES_ / "manifest.csv")
    rman = pd.read_csv(reference / "manifest.csv")
    wman = pd.read_csv(work / "manifest.csv") if work is not None else rman.iloc[:0]
    dirs = [Path(d) for d in (run_dir if isinstance(run_dir, (list, tuple)) else [run_dir])]
    rows = []
    folds = sorted(set.intersection(*[{p.parent.name for p in d.glob("*/best.keras")} for d in dirs]))
    for fold in folds:
        model = [keras.models.load_model(str(d / fold / "best.keras"), compile=False) for d in dirs]
        if fold == CCL4:
            for r in predict_set(model, SRC_, list(ccl4.id), tta=tta):
                rows.append({**r, "set": "ccl4", "fold": fold})
        for r in predict_set(model, RES_, list(res.id), tta=tta):
            rows.append({**r, "set": "reserved", "fold": fold})
        for st, man_, root_ in (("expert", rman, reference), ("work", wman, work)):
            g = man_[man_.batch == fold]
            if len(g):
                for r in predict_set(model, SRC_, list(g.id), ref=root_, tta=tta):
                    rows.append({**r, "set": st, "fold": fold})
        del model
        keras.backend.clear_session()
        print(f"  {name}: {fold} done", flush=True)
    df = pd.DataFrame(rows)
    slide = pd.concat([man.set_index("id").slide, res.set_index("id").slide,
                       rman.set_index("id").slide, wman.set_index("id").slide]).groupby(level=0).first()
    diet = res.set_index("id").diet
    df["slide"] = df.tile_id.map(slide)
    df["diet"] = df.tile_id.map(diet)
    df.to_pickle(cache)
    return df


def summarize(df: pd.DataFrame, t: float, a: int) -> dict:
    f = f"fat_{t}_{a}"
    c = df[df.set == "ccl4"].groupby("slide")[[f, "tissue_px"]].sum()
    ccl4 = 100 * c[f] / c.tissue_px
    r = df[df.set == "reserved"].groupby(["fold", "slide", "diet"])[[f, "tissue_px"]].sum().reset_index()
    r["pct"] = 100 * r[f] / r.tissue_px
    chow, nash = r[r.diet == "chow"], r[r.diet == "nash"]
    auc = []
    for fold, g in r.groupby("fold"):
        cm, nm = g[g.diet == "chow"].pct.to_numpy(), g[g.diet == "nash"].pct.to_numpy()
        auc.append(np.mean([[n > c_ for c_ in cm] for n in nm]))
    e = df[df.set == "expert"].copy()
    s = e[f] + e.ref_px
    e["dice"] = np.where(s == 0, 1.0, 2 * e[f"int_{t}_{a}"] / s.where(s > 0, 1))
    e["bias"] = 100 * (e[f] - e.ref_px) / e.tissue_px
    return {"t": t, "a": a, "ccl4_mean": float(ccl4.mean()), "ccl4_worst": float(ccl4.max()),
            "chow_max": float(chow.pct.max()), "nash_min": float(nash.pct.min()),
            "auc_min": float(min(auc)) if auc else float("nan"),
            "dice": float(e.dice.mean()), "fat_bias_pp": float(e.bias.mean()),
            "dice_by_tile": e.set_index("tile_id").dice.to_dict(),
            "slide_by_tile": e.set_index("tile_id").slide.to_dict()}


def context_rule(df: pd.DataFrame, t: float = 0.5, a: int = 150, t2: float = 0.3,
                 a2: int = 0, c: float = 0.02) -> pd.DataFrame:
    """Small droplets count only where there is clearly fat. A field whose
    standard call (p >= t, components >= a px) covers at least a share c of its
    tissue is recounted with the looser (t2, a2); every other field keeps the
    standard call. Returned as the (0.5, 150) columns, so every grader reads it."""
    d = df.copy()
    hi = d[f"fat_{t}_{a}"] / d.tissue_px.clip(lower=1) >= c
    for k in ("fat", "int"):
        if f"{k}_{t}_{a}" in d:
            d[f"{k}_0.5_150"] = np.where(hi, df[f"{k}_{t2}_{a2}"], df[f"{k}_{t}_{a}"])
    return d


def choose(df: pd.DataFrame, floor: float) -> tuple[float, int] | None:
    for t in T_GRID:
        for a in A_GRID:
            if summarize(df, t, a)["ccl4_worst"] <= floor:
                return t, a
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--run", action="append", required=True, metavar="NAME=DIR")
    r.add_argument("--reference", required=True)
    r.add_argument("--out", default="outputs/hitl/floorcal")
    r.add_argument("--floor", type=float, default=0.35)
    r.add_argument("--src", default=None, help=f"dataset with the CCl4 tiles (default {SRC})")
    r.add_argument("--reserved", default=None, help=f"R22-354 dataset (default {RESERVED})")
    r.add_argument("--exclude", default=None, help=f"ids left out of the CCl4 set (default {EXCLUDE})")
    r.add_argument("--work", default=None, help="the pathologist's work fields (mashpath.hitl.work_set)")
    r.add_argument("--tta", type=int, default=1, choices=(1, 4, 8))
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    report = {}
    for spec in a.run:
        name, d = spec.split("=", 1)
        df = run_one(name, [Path(x) for x in d.split("+")], Path(a.reference), out,
                     Path(a.src) if a.src else None, Path(a.reserved) if a.reserved else None,
                     Path(a.exclude) if a.exclude else None,
                     Path(a.work) if a.work else None, a.tta)
        pick = choose(df, a.floor)
        report[name] = {"default": summarize(df, 0.5, 150),
                        "chosen": summarize(df, *pick) if pick else None}
    slim = {k: {kk: ({x: y for x, y in v.items() if not x.endswith("_by_tile")} if v else None)
                 for kk, v in d.items()} for k, d in report.items()}
    (out / "report.json").write_text(json.dumps(report, indent=1, default=float))
    print(json.dumps(slim, indent=1, default=lambda x: round(float(x), 3)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
