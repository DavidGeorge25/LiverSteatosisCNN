"""Students against the REFERENCE consensus: did training on v5 make a better
U-Net, judged by the double-read tiles no model was trained on?

`refeval` grades LABELS (v4, v5) against the A/B consensus. This grades the
STUDENTS trained on them. The comparison is only fair because both runs saw
exactly the same tiles (`dataset_r1v4` / `dataset_r1v5`: the same 37,166 ids,
REFERENCE and unusable tiles out of both) under the same fold, seed and
fixed per-pixel weighting -- the labels are the only difference.

A reference tile is graded under the fold that held its batch out, so every
number here is out-of-batch as well as out-of-tile: a student is never scored
on a staining run it trained on.

    python -m mashpath.hitl.student_eval consensus        # cache masks once
    python -m mashpath.hitl.student_eval score --run r1_v4=DIR --run r1_v5=DIR

`DIR/<held-out batch>/best.keras` per fold. Model-reviewed consensus, not
ground truth.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .apply import read_ids, refine
from .candidates import tile_candidates
from .config import DEFAULT_ROOT, REPO
from .refeval import reference_reads, slide_bootstrap

OUT = REPO / "outputs" / "hitl" / "student_eval"
SETS = REPO / "outputs" / "hitl" / "sets"


def dice(a: np.ndarray, b: np.ndarray) -> float:
    s = a.sum() + b.sum()
    # Both empty is agreement, as in refeval: a fat-free tile called fat-free.
    return 1.0 if s == 0 else float(2 * (a & b).sum() / s)


def build_consensus(root: Path = DEFAULT_ROOT) -> Path:
    reads = reference_reads()
    ids = [t for t in read_ids(SETS / "reference.txt") if len(reads.get(t, {})) == 2]
    man = pd.read_csv(root / "manifest.csv").set_index("id")
    masks, rows = {}, []
    for t in ids:
        tile, tc = tile_candidates(t, root)
        m = refine(t, [reads[t]["A"], reads[t]["B"]], root, tile=tile, teacher=tc)[0].astype(bool)
        masks[t] = np.packbits(m)
        rows.append({"tile_id": t, "batch": man.at[t, "batch"], "slide": man.at[t, "slide"],
                     "tissue_px": int(tile.tissue.sum()), "px_cons": int(m.sum()),
                     "px_teacher": int(tc.label.sum()),
                     "dice_teacher": dice(tc.label.astype(bool), m)})
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "consensus.npz", **masks)
    pd.DataFrame(rows).to_csv(OUT / "consensus.csv", index=False)
    return OUT / "consensus.npz"


def drop_small_components(mask: np.ndarray, min_area: int) -> np.ndarray:
    """Remove every 8-connected component smaller than `min_area` px. The
    measurement convention of STEATOSIS_TRAINING.md section 8g: chosen on the
    REFINE tiles at 150 px, the teacher's own 40 um^2 floor. 0 is a no-op.
    (`hitl.minarea.filter_components` is the same operation; it is not
    imported here because that module imports this one.)"""
    m = np.asarray(mask, bool)
    if min_area <= 0 or not m.any():
        return m
    import cv2
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= min_area
    keep[0] = False
    return keep[lab]


def score(runs: dict[str, Path], root: Path = DEFAULT_ROOT, n_boot: int = 1000,
          min_area: int = 0) -> pd.DataFrame:
    """`min_area` > 0 applies `drop_small_components` to every prediction and
    writes student_tiles_min<N>.csv / student_summary_min<N>.csv instead."""
    import keras
    from ..train.finetune import predict_masks
    meta = pd.read_csv(OUT / "consensus.csv")
    cons = np.load(OUT / "consensus.npz")
    suffix = f"_min{min_area}" if min_area > 0 else ""
    rows = []
    for name, d in runs.items():
        for batch, g in meta.groupby("batch"):
            ck = Path(d) / batch / "best.keras"
            if not ck.exists():
                print(f"{name}: no checkpoint for {batch}, skipped")
                continue
            model = keras.models.load_model(str(ck), compile=False)
            pred = predict_masks(model, root, list(g["tile_id"]))
            for r in g.itertuples():
                m = np.unpackbits(cons[r.tile_id])[: 512 * 512].reshape(512, 512).astype(bool)
                p = drop_small_components(pred[r.tile_id], min_area)
                rows.append({"run": name, "tile_id": r.tile_id, "batch": batch, "slide": r.slide,
                             "dice": dice(p, m), "fat_pred": p.sum() / max(r.tissue_px, 1),
                             "fat_cons": m.sum() / max(r.tissue_px, 1)})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / f"student_tiles{suffix}.csv", index=False)
    out = []
    for (name, batch), g in list(t.groupby(["run", "batch"])) + [((n, "all"), g) for n, g in t.groupby("run")]:
        _, lo, hi = slide_bootstrap(g, lambda x: {"d": x["dice"].mean()}, n_boot)["d"]
        out.append({"run": name, "batch": batch, "tiles": len(g), "dice": g["dice"].mean(),
                    "lo": lo, "hi": hi,
                    "fat_bias_pp": 100 * (g["fat_pred"] - g["fat_cons"]).mean()})
    s = pd.DataFrame(out)
    s.to_csv(OUT / f"student_summary{suffix}.csv", index=False)
    return s


def compare(tiles: pd.DataFrame, base: str, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Every run against `base`, PAIRED BY TILE, with a slide bootstrap CI.

    The per-run CIs `score` prints overlap long before a difference stops
    being real: two students graded on the same 400 tiles share the tiles'
    difficulty, and the paired delta removes it. Resampling slides rather
    than tiles keeps the 50 tiles of one slide from counting as 50
    independent draws. Per batch and pooled; the pooled row is the one with
    power (`STEATOSIS_EXPERT_LOOP.md` §5)."""
    p = tiles.pivot_table(index=["tile_id", "batch", "slide"], columns="run",
                          values="dice").reset_index()
    if base not in p:
        raise SystemExit(f"base run {base!r} not in {sorted(set(tiles['run']))}")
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


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("consensus")
    s = sub.add_parser("score")
    s.add_argument("--run", action="append", required=True, help="name=DIR")
    s.add_argument("--min-area", type=int, default=0,
                   help="drop predicted components below this many px (section 8g: 150)")
    c = sub.add_parser("compare", help="paired deltas vs one run, from student_tiles.csv")
    c.add_argument("--base", required=True)
    c.add_argument("--tiles", default=str(OUT / "student_tiles.csv"))
    c.add_argument("--n-boot", type=int, default=2000)
    a = p.parse_args(argv)
    if a.cmd == "consensus":
        print(build_consensus())
    elif a.cmd == "compare":
        t = compare(pd.read_csv(a.tiles), a.base, a.n_boot)
        t.to_csv(Path(a.tiles).with_name(f"student_compare_vs_{a.base}.csv"), index=False)
        print(t.to_string(index=False, float_format=lambda x: f"{x:+.3f}"))
    else:
        runs = dict(r.split("=", 1) for r in a.run)
        print(score(runs, min_area=a.min_area).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
