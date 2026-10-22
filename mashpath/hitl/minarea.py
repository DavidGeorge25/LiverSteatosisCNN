"""A minimum predicted-component area, chosen off the grade.

`STEATOSIS_TRAINING.md` §8f found that the students' deficit against the
reviewers' consensus on the 400 REFERENCE tiles is false fat on fat-free
tiles, and that dropping predicted components under 100 px lifts the v5
student there from 0.724 to 0.778 -- but that 100 was swept on the reference
itself, i.e. on the grade. This picks the threshold on tiles that share no
slide with the reference, then spends the reference once.

    python -m mashpath.hitl.minarea sweep --run v5=outputs/unet/r1_v5_legacy \\
        --run v4=outputs/unet/r1_v4_legacy --tiles refine [--out outputs/hitl/minarea]
    python -m mashpath.hitl.minarea sweep ... --tiles refine_r2          # second check
    python -m mashpath.hitl.minarea report --min-area N --run v5=DIR [--run v4=DIR]

TILES. `refine` is the 1,600 round-1 REFINE tiles (`sets/refine.txt`), each
read once by a model reviewer (`rounds/r1_model`, pass `refine`). The mask
scored against is that single read applied by `apply.refine` -- the function
that built `dataset_v5` -- so with one reviewer it is the reviewer's own
verdicts and paint on the teacher's candidates, the teacher standing where
the reviewer said nothing. Tiles the reviewer called unusable or nonliver
(84, the `unusable` rows of `dataset_v5_corrected/manifest_excluded.csv`)
are dropped. `refine_r2` is the 1,200 uncertainty-selected round-2 tiles
(`rounds/r2_model`), harder by construction, kept as a second check (148
unusable there). Both sets are slide-disjoint from the reference pool.

STUDENTS. `DIR/<held-out batch>/best.keras`; a tile is predicted under the
fold that held its batch out, as `student_eval.score` grades, so the REFINE
tiles -- training tiles for the other seven folds -- are out-of-batch and
out-of-tile for the fold that scores them. Predictions are cached as packed
bits in `<out>/<tiles>_<name>_pred.npz`, with each component's mean
probability beside them in `<tiles>_<name>_comp.npz`.

THE FILTER. Connected components (8-connected, as `student_errors`) of the
thresholded, tissue-confined prediction with fewer than N pixels are
dropped. A second variant drops such a component only when its mean
probability is under p, in case the specks the student is unsure of are the
false ones and the confident ones real.

THE RULE. N is the grid value with the highest mean tile Dice against the
refined mask over all usable REFINE tiles, pooled over batches, for the
first `--run` given; ties go to the smaller N. One number, fixed before the
reference is looked at; `report` then scores the reference at that N once.

MEASURES, per threshold, per batch and pooled: mean tile Dice (empty vs
empty = 1, the `student_eval` convention), pooled pixel Dice, fat bias in
percentage points of tissue, mean Dice on the tiles whose refined mask is
empty and on those where it is not, the number of empty tiles the filter
returns to Dice 1, and the paired delta against N = 0 with a slide-bootstrap
95% CI (slides resampled with replacement, tiles pooled; `student_eval.compare`).

Model-reviewed labels throughout, not ground truth. The held-out
`dice_vs_teacher` effect (`predictions_heldout.csv` keeps no masks) would
need the 37k held-out tiles re-predicted and is not done here.
"""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from . import schema
from .apply import UNUSABLE, collapse, read_ids, refine
from .candidates import tile_candidates
from .config import DEFAULT_ROOT, REPO
from .corrector import read_pass
from .student_eval import OUT as EVAL_OUT
from .student_eval import dice

HITL = REPO / "outputs" / "hitl"
SETS = HITL / "sets"
OUT = HITL / "minarea"
FLAGGED = HITL / "nonliver" / "flagged.txt"
ERRORS_OUT = HITL / "student_errors"
TILE = 512
AREAS = (0, 25, 50, 75, 100, 150, 200, 300, 400)
PROBS = (0.7, 0.8, 0.9)
TILESETS = {"refine": ("refine.txt", "rounds/r1_model"),
            "refine_r2": ("refine_r2.txt", "rounds/r2_model")}


# ---------------------------------------------------------------------------
# the filter
# ---------------------------------------------------------------------------

def component_stats(mask: np.ndarray, prob: np.ndarray | None = None
                    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(label map, area per label, mean probability per label); label 0 is
    the background and its area/probability are not meaningful."""
    k, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    area = st[:, cv2.CC_STAT_AREA].astype(np.int64)
    if prob is None:
        meanp = np.ones(k, np.float32)
    else:
        s = np.bincount(lab.ravel(), weights=np.asarray(prob, np.float64).ravel(), minlength=k)
        meanp = (s / np.maximum(area, 1)).astype(np.float32)
    return lab, area, meanp


def keep_vector(area: np.ndarray, min_area: int, meanp: np.ndarray | None = None,
                p: float | None = None) -> np.ndarray:
    """Which labels survive: area >= min_area, or (prob-gated variant) mean
    probability >= p. The background label never survives."""
    keep = area >= min_area
    if p is not None and meanp is not None:
        keep = keep | (meanp >= p)
    keep[0] = False
    return keep


def filter_components(mask: np.ndarray, min_area: int, prob: np.ndarray | None = None,
                      p: float | None = None) -> np.ndarray:
    """Drop every 8-connected component of `mask` with fewer than `min_area`
    pixels; with `prob` and `p`, keep a small component anyway when its mean
    probability is at least `p`. `min_area` 0 returns the mask unchanged."""
    m = np.asarray(mask, bool)
    if min_area <= 0 or not m.any():
        return m.copy()
    lab, area, meanp = component_stats(m, prob)
    return keep_vector(area, min_area, meanp, p)[lab]


# ---------------------------------------------------------------------------
# measures
# ---------------------------------------------------------------------------

def pooled_dice(inter: float, a: float, b: float) -> float:
    s = a + b
    return 1.0 if s == 0 else float(2 * inter / s)


def slide_boot_mean(x: np.ndarray, slides: np.ndarray, n_boot: int = 1000, seed: int = 0
                    ) -> tuple[float, float, float]:
    """(mean, lo, hi): the tile mean of `x`, with a percentile 95% CI from
    resampling slides with replacement and pooling their tiles -- the
    statistic `student_eval.compare` bootstraps, vectorised."""
    x = np.asarray(x, float)
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan")
    codes, uniq = pd.factorize(np.asarray(slides))
    sums = np.bincount(codes, weights=x, minlength=len(uniq))
    cnt = np.bincount(codes, minlength=len(uniq)).astype(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(uniq), (n_boot, len(uniq)))
    boots = sums[idx].sum(1) / cnt[idx].sum(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(x.mean()), float(lo), float(hi)


def _unpack(packed: np.ndarray) -> np.ndarray:
    return np.unpackbits(packed)[: TILE * TILE].reshape(TILE, TILE).astype(bool)


def tile_rows(meta: pd.DataFrame, pred, ref, comp=None, areas: tuple[int, ...] = AREAS,
              probs: tuple[float, ...] = PROBS) -> pd.DataFrame:
    """One row per (tile, variant, p, min_area): the filtered prediction
    against the refined mask. `pred`/`ref` map tile_id -> packed mask;
    `comp` (optional) tile_id -> (k, 2) [area, mean probability] per label
    in `cv2.connectedComponentsWithStats` order, which is deterministic for
    the same mask, so the labels line up with the ones recomputed here."""
    have_comp = set(comp.files) if comp is not None else set()
    rows = []
    for r in meta.itertuples():
        s, m = _unpack(pred[r.tile_id]), _unpack(ref[r.tile_id])
        lab, area, _ = component_stats(s)
        meanp = None
        if r.tile_id in have_comp:
            c = np.asarray(comp[r.tile_id])
            if len(c) != len(area):
                raise RuntimeError(f"{r.tile_id}: {len(c)} cached components, {len(area)} now")
            meanp = c[:, 1]
        variants = [("area", 0.0, a) for a in areas]
        if meanp is not None:
            variants += [("area_p", p, a) for p in probs for a in areas if a]
        px_ref = int(m.sum())
        for var, p, a in variants:
            f = keep_vector(area, a, meanp, p if var == "area_p" else None)[lab] if a else s
            rows.append({"tile_id": r.tile_id, "batch": r.batch, "slide": r.slide,
                         "variant": var, "p": p, "min_area": a, "tissue_px": int(r.tissue_px),
                         "lung": bool(r.lung), "px_ref": px_ref, "px_pred": int(f.sum()),
                         "inter": int((f & m).sum()), "dice": dice(f, m)})
    return pd.DataFrame(rows)


def summarise(rows: pd.DataFrame, n_boot: int = 1000, seed: int = 0) -> pd.DataFrame:
    """Per (variant, p, min_area) and per batch plus `all`: the measures of
    the module doc, with the paired delta against the unfiltered prediction."""
    base = rows[(rows["variant"] == "area") & (rows["min_area"] == 0)].set_index("tile_id")["dice"]
    out = []
    for (var, p, a), g in rows.groupby(["variant", "p", "min_area"], sort=True):
        for batch, h in list(g.groupby("batch")) + [("all", g)]:
            d = h["dice"].to_numpy()
            delta = d - base.loc[h["tile_id"]].to_numpy()
            empty = (h["px_ref"] == 0).to_numpy()
            lung = h["lung"].to_numpy(bool)
            mean_d, lo, hi = slide_boot_mean(delta, h["slide"].to_numpy(), n_boot, seed)
            ff = ((h["px_pred"] - h["px_ref"]) / h["tissue_px"].clip(lower=1)).to_numpy()
            out.append({"variant": var, "p": p, "min_area": a, "batch": batch, "tiles": len(h),
                        "dice": float(d.mean()), "delta": mean_d, "lo": lo, "hi": hi,
                        "wins": int((delta > 0).sum()), "losses": int((delta < 0).sum()),
                        "dice_pooled": pooled_dice(h["inter"].sum(), h["px_pred"].sum(), h["px_ref"].sum()),
                        "fat_bias_pp": float(100 * ff.mean()),
                        "n_empty": int(empty.sum()),
                        "dice_empty": float(d[empty].mean()) if empty.any() else np.nan,
                        "dice_nonempty": float(d[~empty].mean()) if (~empty).any() else np.nan,
                        "empty_at_1": int((empty & (d == 1.0)).sum()),
                        "n_lung": int(lung.sum()),
                        "dice_nonlung": float(d[~lung].mean()) if (~lung).any() else np.nan})
    return pd.DataFrame(out)


def choose(summary: pd.DataFrame) -> int:
    """THE RULE: the grid value with the highest mean tile Dice over all
    tiles (`batch == "all"`, plain `area` variant); ties to the smaller N."""
    s = summary[(summary["batch"] == "all") & (summary["variant"] == "area")]
    if s.empty:
        raise ValueError("no pooled rows to choose from")
    s = s.sort_values(["dice", "min_area"], ascending=[False, True])
    return int(s["min_area"].iloc[0])


# ---------------------------------------------------------------------------
# the refined masks of a tile set (process pool; no TF here)
# ---------------------------------------------------------------------------

_W: dict = {}


def _init(root: str, recs: dict) -> None:
    _W["root"], _W["recs"] = root, recs


def _one(tid: str) -> dict:
    tile, tc = tile_candidates(tid, _W["root"])
    m, _, info = refine(tid, [_W["recs"][tid]], _W["root"], tile=tile, teacher=tc)
    m = m.astype(bool)
    return {"tile_id": tid, "mask": np.packbits(m), "tissue_px": int(tile.tissue.sum()),
            "px_ref": int(m.sum()), "px_teacher": int(tc.label.sum()),
            "dice_teacher": dice(tc.label.astype(bool), m)}


def refine_records(tiles: str) -> dict[str, schema.Correction]:
    """Latest `refine`-pass record per tile of the set."""
    _, rd = TILESETS[tiles]
    recs: dict[str, schema.Correction] = {}
    for r in collapse(r for r in schema.read(HITL / rd) if read_pass(r.reviewer_id) == "refine"):
        if r.tile_id not in recs or r.created >= recs[r.tile_id].created:
            recs[r.tile_id] = r
    return recs


def lung_flags() -> set[str]:
    return set(read_ids(FLAGGED)) if FLAGGED.exists() else set()


def refined_masks(tiles: str, root: Path = DEFAULT_ROOT, out: Path = OUT, workers: int = 4,
                  force: bool = False) -> tuple[pd.DataFrame, Path]:
    """`<out>/<tiles>_meta.csv` and `<tiles>_refined.npz`: the usable tiles of
    the set with batch, slide, lung flag and their reviewer-refined mask."""
    setf, _ = TILESETS[tiles]
    ids = read_ids(SETS / setf)
    recs = refine_records(tiles)
    missing = [t for t in ids if t not in recs]
    if missing:
        print(f"{tiles}: {len(missing)} tiles without a refine record, dropped")
    quality = {t: recs[t].tile_calls.get("quality", "") for t in ids if t in recs}
    usable = [t for t in ids if t in recs and quality[t] not in UNUSABLE]
    meta_path, npz_path = out / f"{tiles}_meta.csv", out / f"{tiles}_refined.npz"
    if not force and meta_path.exists() and npz_path.exists():
        meta = pd.read_csv(meta_path)
        if set(meta["tile_id"]) == set(usable):
            print(f"{tiles}: refined masks cached ({len(meta)} tiles)")
            return meta, npz_path
    man = pd.read_csv(root / "manifest.csv").set_index("id")
    lung = lung_flags()
    t0 = time.time()
    with ProcessPoolExecutor(workers, initializer=_init,
                             initargs=(str(root), {t: recs[t] for t in usable})) as ex:
        res = list(ex.map(_one, usable, chunksize=8))
    masks = {r["tile_id"]: r.pop("mask") for r in res}
    meta = pd.DataFrame(res)
    meta.insert(1, "batch", [man.at[t, "batch"] for t in meta["tile_id"]])
    meta.insert(2, "slide", [man.at[t, "slide"] for t in meta["tile_id"]])
    meta.insert(3, "quality", [quality[t] for t in meta["tile_id"]])
    meta.insert(4, "lung", [t in lung for t in meta["tile_id"]])
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(npz_path, **masks)
    meta.to_csv(meta_path, index=False)
    print(f"{tiles}: refined {len(meta)} usable of {len(ids)} tiles in {time.time() - t0:.0f}s "
          f"({len(ids) - len(usable)} unusable/nonliver dropped) -> {npz_path}")
    return meta, npz_path


# ---------------------------------------------------------------------------
# students, out-of-batch
# ---------------------------------------------------------------------------

def _predict_probs(model, root: Path, ids: list[str], batch: int = 8, threshold: float = 0.5
                   ) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """`finetune.predict_masks` with the probability kept: whole 512 px tiles,
    the mask confined to tissue."""
    from ..train.finetune import Roots, _read
    R = Roots(root)
    out = {}
    for i in range(0, len(ids), batch):
        chunk = ids[i:i + batch]
        x = np.stack([_read(R("images", t), True) for t in chunk]).astype(np.float32) / 255.0
        p = np.asarray(model.predict_on_batch(x))[..., 0].astype(np.float32)
        for t, pt in zip(chunk, p):
            m = pt >= threshold
            tp = R("tissue", t)
            if tp.exists():
                m = m & (_read(tp) > 127)
            out[t] = (m, pt)
    return out


def predict_set(name: str, run_dir: Path, tiles: str, meta: pd.DataFrame, out: Path = OUT,
                root: Path = DEFAULT_ROOT, force: bool = False) -> tuple[Path, Path]:
    """`<out>/<tiles>_<name>_pred.npz` (packed masks) and `_comp.npz` (per
    label [area, mean probability]), each tile under the fold that held its
    batch out. Folds without a checkpoint are skipped, their tiles absent."""
    pred_path, comp_path = out / f"{tiles}_{name}_pred.npz", out / f"{tiles}_{name}_comp.npz"
    if not force and pred_path.exists() and comp_path.exists():
        have = set(np.load(pred_path).files)
        if set(meta["tile_id"]) <= have:
            print(f"{name}/{tiles}: predictions cached ({len(have)} tiles)")
            return pred_path, comp_path
    import keras
    masks, comps = {}, {}
    t0 = time.time()
    for batch, g in meta.groupby("batch"):
        ck = Path(run_dir) / batch / "best.keras"
        if not ck.exists():
            print(f"{name}: no checkpoint for {batch}, skipped")
            continue
        model = keras.models.load_model(str(ck), compile=False)
        for t, (m, p) in _predict_probs(model, Path(root), list(g["tile_id"])).items():
            _, area, meanp = component_stats(m, p)
            masks[t] = np.packbits(m)
            comps[t] = np.stack([area.astype(np.float32), meanp], 1)
        print(f"  {name}/{batch}: {len(g)} tiles, {time.time() - t0:.0f}s", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(pred_path, **masks)
    np.savez_compressed(comp_path, **comps)
    print(f"{name}/{tiles}: predicted {len(masks)} tiles in {time.time() - t0:.0f}s -> {pred_path}")
    return pred_path, comp_path


# ---------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------

def _short(batch: str) -> str:
    return (batch.replace(" HE", "").replace("HE", "").replace("_HE", "")
            .replace("2025-07-09_", "").replace("2026-04-20_", "").replace("P273-2026-02-13_", "")
            .rstrip("_"))


def _ci(r) -> str:
    return f"{r['delta']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]"


def md_summary(s: pd.DataFrame) -> str:
    """The pooled sweep table of one run (plain variant)."""
    a = s[(s["batch"] == "all") & (s["variant"] == "area")].sort_values("min_area")
    lines = ["| min area px | mean Dice | Δ vs 0 [95% CI] | pooled Dice | fat bias pp | "
             "empty tiles (n) | non-empty (n) | empty at Dice 1 | not lung |",
             "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for _, r in a.iterrows():
        lines.append(f"| {int(r['min_area'])} | {r['dice']:.3f} | {_ci(r)} | {r['dice_pooled']:.3f} | "
                     f"{r['fat_bias_pp']:+.2f} | {r['dice_empty']:.3f} ({int(r['n_empty'])}) | "
                     f"{r['dice_nonempty']:.3f} ({int(r['tiles'] - r['n_empty'])}) | "
                     f"{int(r['empty_at_1'])} | {r['dice_nonlung']:.3f} |")
    return "\n".join(lines)


def md_batches(s: pd.DataFrame) -> str:
    """Mean Dice per batch (columns) per threshold (rows), plain variant."""
    a = s[(s["variant"] == "area") & (s["batch"] != "all")]
    piv = a.pivot_table(index="min_area", columns="batch", values="dice")
    dl = a.pivot_table(index="min_area", columns="batch", values="delta")
    cols = list(piv.columns)
    lines = ["| min area px | " + " | ".join(_short(c) for c in cols) + " |",
             "| ---: | " + " | ".join("---:" for _ in cols) + " |"]
    for a_, row in piv.iterrows():
        cells = [f"{row[c]:.3f}" + ("" if a_ == 0 else f" ({dl.loc[a_, c]:+.3f})") for c in cols]
        lines.append(f"| {int(a_)} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def md_probgate(s: pd.DataFrame) -> str:
    a = s[(s["batch"] == "all") & (s["variant"] == "area_p")]
    if a.empty:
        return ""
    piv = a.pivot_table(index="min_area", columns="p", values="dice")
    ps = list(piv.columns)
    lines = ["| min area px | " + " | ".join(f"mean Dice, keep if mean p ≥ {p}" for p in ps) + " |",
             "| ---: | " + " | ".join("---:" for _ in ps) + " |"]
    for a_, row in piv.iterrows():
        lines.append(f"| {int(a_)} | " + " | ".join(f"{row[p]:.3f}" for p in ps) + " |")
    return "\n".join(lines)


def _runs(args: list[str]) -> dict[str, Path]:
    return {k: Path(v) for k, v in (r.split("=", 1) for r in args)}


# ---------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------

def sweep(runs: dict[str, Path], tiles: str, out: Path = OUT, root: Path = DEFAULT_ROOT,
          n_boot: int = 1000, workers: int = 4, force: bool = False) -> tuple[pd.DataFrame, int]:
    t0 = time.time()
    meta, ref_path = refined_masks(tiles, root, out, workers, force)
    ref = np.load(ref_path)
    summaries, all_rows = [], []
    for name, d in runs.items():
        pred_path, comp_path = predict_set(name, d, tiles, meta, out, root, force)
        pred, comp = np.load(pred_path), np.load(comp_path)
        have = set(pred.files)
        rows = tile_rows(meta[meta["tile_id"].isin(have)], pred, ref, comp)
        rows.insert(0, "run", name)
        s = summarise(rows, n_boot)
        s.insert(0, "run", name)
        summaries.append(s)
        all_rows.append(rows)
    summary, rows = pd.concat(summaries, ignore_index=True), pd.concat(all_rows, ignore_index=True)
    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / f"sweep_{tiles}_summary.csv", index=False)
    rows[rows["variant"] == "area"].to_csv(out / f"sweep_{tiles}_tiles.csv", index=False)
    first = next(iter(runs))
    chosen = choose(summary[summary["run"] == first])
    picks = {n: choose(summary[summary["run"] == n]) for n in runs}
    md = [f"# Minimum component area on `{tiles}` ({time.strftime('%Y-%m-%d %H:%M')})", "",
          f"{len(meta)} usable tiles ({meta['slide'].nunique()} slides, {meta['batch'].nunique()} batches), "
          f"each predicted under the fold that held its batch out, against the reviewer-refined mask "
          f"(`apply.refine`, one model read). {int(meta['lung'].sum())} lung-flagged, "
          f"{int((meta['px_ref'] == 0).sum())} with an empty refined mask. Model-reviewed labels, not ground truth.",
          "", f"**Rule.** N = argmax of the mean tile Dice over all tiles for `{first}`, ties to the smaller N: "
          f"**N = {chosen} px**" + (f" ({', '.join(f'{n}: {p}' for n, p in picks.items() if n != first)} by the same rule)"
                                     if len(picks) > 1 else "") + "."]
    for name in runs:
        s = summary[summary["run"] == name]
        md += ["", f"## {name}", "", md_summary(s), "", "Per batch, mean Dice (Δ vs 0):", "", md_batches(s)]
        pg = md_probgate(s)
        if pg:
            md += ["", "Prob-gated variant: a component under the area is dropped only if its mean probability "
                   "is under p (the first table is p = 1).", "", pg]
    md += ["", f"Runtime {time.time() - t0:.0f}s (`{out}`)."]
    (out / f"sweep_{tiles}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return summary, chosen


def reference_predictions(name: str, run_dir: Path, meta: pd.DataFrame, out: Path = OUT,
                          root: Path = DEFAULT_ROOT) -> Path:
    """The student's reference masks: `student_errors/<name>_pred.npz` when
    it covers the tiles at the right shape, else predicted and cached under
    `<out>/reference_<name>_pred.npz`."""
    need = TILE * TILE // 8
    for cand in (ERRORS_OUT / f"{name}_pred.npz", out / f"reference_{name}_pred.npz"):
        if cand.exists():
            z = np.load(cand)
            if set(meta["tile_id"]) <= set(z.files) and all(z[t].size == need for t in meta["tile_id"][:5]):
                print(f"{name}: reference predictions from {cand}")
                return cand
    import keras
    from ..train.finetune import predict_masks
    masks, t0 = {}, time.time()
    for batch, g in meta.groupby("batch"):
        ck = Path(run_dir) / batch / "best.keras"
        if not ck.exists():
            print(f"{name}: no checkpoint for {batch}, skipped")
            continue
        model = keras.models.load_model(str(ck), compile=False)
        masks.update({t: np.packbits(m) for t, m in predict_masks(model, Path(root), list(g["tile_id"])).items()})
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"reference_{name}_pred.npz"
    np.savez_compressed(path, **masks)
    print(f"{name}: predicted {len(masks)} reference tiles in {time.time() - t0:.0f}s -> {path}")
    return path


def report(runs: dict[str, Path], min_area: int, out: Path = OUT, root: Path = DEFAULT_ROOT,
           n_boot: int = 2000) -> pd.DataFrame:
    """The 400 reference tiles once, at N = `min_area`, against the A/B
    consensus `student_eval.build_consensus` cached."""
    meta = pd.read_csv(EVAL_OUT / "consensus.csv")
    cons = np.load(EVAL_OUT / "consensus.npz")
    lung = lung_flags()
    meta["lung"] = meta["tile_id"].isin(lung)
    summaries, all_rows = [], []
    for name, d in runs.items():
        pred = np.load(reference_predictions(name, d, meta, out, root))
        rows = tile_rows(meta[meta["tile_id"].isin(set(pred.files))], pred, cons, None, (0, min_area))
        rows.insert(0, "run", name)
        s = summarise(rows, n_boot)
        s.insert(0, "run", name)
        summaries.append(s)
        all_rows.append(rows)
    summary, rows = pd.concat(summaries, ignore_index=True), pd.concat(all_rows, ignore_index=True)
    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / f"reference_minarea{min_area}_summary.csv", index=False)
    rows.to_csv(out / f"reference_minarea{min_area}_tiles.csv", index=False)
    md = [f"# Reference at min area {min_area} px ({time.strftime('%Y-%m-%d %H:%M')})", "",
          f"{len(meta)} reference tiles vs the A/B consensus, out-of-batch folds; N chosen on REFINE "
          f"(`sweep_refine.md`), scored here once.", ""]
    for name in runs:
        s = summary[summary["run"] == name]
        md += [f"## {name}", "", md_summary(s), "", "Per batch, mean Dice (Δ vs 0):", "", md_batches(s), ""]
    (out / f"reference_minarea{min_area}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sweep", help="choose N on an independent tile set")
    s.add_argument("--run", action="append", required=True, help="name=DIR; the first run picks N")
    s.add_argument("--tiles", choices=sorted(TILESETS), default="refine")
    s.add_argument("--out", default=str(OUT))
    s.add_argument("--root", default=str(DEFAULT_ROOT))
    s.add_argument("--n-boot", type=int, default=1000)
    s.add_argument("--workers", type=int, default=4)
    s.add_argument("--force", action="store_true", help="rebuild cached masks and predictions")
    r = sub.add_parser("report", help="score the reference once at the chosen N")
    r.add_argument("--min-area", type=int, required=True)
    r.add_argument("--run", action="append", required=True, help="name=DIR")
    r.add_argument("--out", default=str(OUT))
    r.add_argument("--root", default=str(DEFAULT_ROOT))
    r.add_argument("--n-boot", type=int, default=2000)
    a = p.parse_args(argv)
    if a.cmd == "sweep":
        _, chosen = sweep(_runs(a.run), a.tiles, Path(a.out), Path(a.root), a.n_boot, a.workers, a.force)
        print(f"\nchosen min area on {a.tiles}: {chosen} px")
    else:
        report(_runs(a.run), a.min_area, Path(a.out), Path(a.root), a.n_boot)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
