"""The non-liver tile filter on WHOLE SLIDES: every tissue tile of a slide,
not the 150-per-slide training export.

    python -m mashpath.hitl.nonliver_slides fit                # image-only refit -> model_image.{pkl,json}
    python -m mashpath.hitl.nonliver_slides verify             # plain-array export == sklearn, on features.pkl
    python -m mashpath.hitl.nonliver_slides slide --slide S.svs --config survey.config.yaml \\
                                                  --model model_image.json --out OUT --workers 8
    python -m mashpath.hitl.nonliver_slides aggregate --src OUT   # slides_wholeslide.csv, batches_wholeslide.csv
    python -m mashpath.hitl.nonliver_slides cohort --slides slides_wholeslide_all.csv \\
                                                   --survey survey_9batches_vessel_zoned.csv   # cohort_corrected{,_batches}.csv

Work dir: ``outputs/hitl/nonliver/`` (the filter's); per-slide results under
``<out>/<slide>/`` (on Fir: ``$MASHPATH_OUT/nonliver_slides/<slide>/``).

WHY. `docs/STEATOSIS_CORRECTOR.md` §10 scores the 37,650 EXPORTED tiles and
finds 27.6% of the Evelyn batch to be lung, taking its slide fat fractions
from 1.61% to 0.19% -- but on a 150-tile sample per slide. The numbers the
cohort tables quote come from the slides themselves (the nine-batch survey,
`survey_9batches_*.csv`, 60 random tiles per slide; or a full run). Nothing
per tile survives from those runs for the Evelyn slides (`outputs/steatosis/
R25-223-*` on Fir hold only the Aug-13 timed-out stubs), so this module
re-walks every tissue tile of a slide with the pipeline's own tissue mask and
tiling (`core.tissue.detect_tissue`, `core.tiling.iter_tiles`), measures fat
with the survey's own detector path (`extract_components` + `tally`, the
survey's `fat` section unchanged), computes the filter's features on the same
tile, scores it, and reports the slide fat fraction with and without the
flagged tiles. Nothing about the detector is re-tuned; zonation (a partition
of the same fat, not a change to it) is switched off.

THE MODEL IS REFIT WITHOUT THE TEACHER GROUP. The carried `model.pkl` uses
six `man_*` features from the export manifest (the v4 teacher's fat fraction
and vote statistics), which a whole-slide tile does not have. `fit` refits
the same three candidates on the 60 image-derived features only, with the
same leave-one-slide-out protocol, threshold rule and held-out REFERENCE
evaluation as `nonliver.fit`, and reports both side by side (`cv_image.json`,
key `vs_carried`). `tissue_frac` is `man_tissue_fraction` by construction,
so only the five teacher-vote columns are really given up.

THE MODEL TRAVELS AS PLAIN ARRAYS. Fir's venv has no scikit-learn and a
different numpy, so `model_image.json` carries the gradient-boosting trees
(feature, threshold, missing-goes-left, children, leaf value) and the
logistic pipeline (medians, scaler, weights) as lists, and `ArrayModel`
scores with numpy alone. `verify` checks it reproduces sklearn's
probabilities on every exported tile, with NaNs injected, to 1e-9.

WHAT IS WRITTEN per slide: `nonliver_tiles.csv` (one row per tissue tile:
id in the export's form `<slide>__tile_x######_y######`, x, y, tissue
fraction, the detector's tissue area / macro area / fat fraction, p_nonliver,
flagged, and every image feature so the slide can be re-scored without being
re-read); `nonliver_summary.json` (the slide row: tiles, flagged, fat with
and without the flagged tiles, tissue-weighted exactly as the pipeline
weights it, the survey's 60-tile estimate beside it when `--survey` is
given, runtime); `nonliver_montage.png` (top flagged, borderline, and
low-p tiles, for a pathologist).

WHAT CANNOT BE MEASURED here: anything the filter could not measure on the
export (§10.6) -- the labels are model-reviewer calls, the filter is a lung
filter with a weak hand on blood and debris, and a flagged tile outside
Evelyn is a candidate, not a call.
"""

from __future__ import annotations

import argparse
import json
import os

# One OpenMP thread per process (see nonliver.py): parallelism is by process.
os.environ.setdefault("OMP_NUM_THREADS", "1")

import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from .. import core as _core  # noqa: F401  (pins OpenCV to one thread at import)
from ..config import MashConfig
from ..core.slide import Slide
from ..core.tiling import Tile, iter_tiles
from ..core.tissue import TissueMask, detect_tissue
from ..features.steatosis.detect import extract_components, tally
from . import nonliver as NL
from . import schema
from .apply import read_ids
from .nonliver import (MeanModel, NonliverConfig, NonliverModel, binary_metrics,
                       choose_threshold, feature_names, oof_proba, per_group_fpr, tile_targets)

OUT = NL.OUT
MODEL_PKL = OUT / "model_image.pkl"
MODEL_JSON = OUT / "model_image.json"
TEACHER_PREFIX = "man_"
TILES_CSV = "nonliver_tiles.csv"
SUMMARY_JSON = "nonliver_summary.json"
MONTAGE_PNG = "nonliver_montage.png"


# ---------------------------------------------------------------------------
# features: the image-only subset
# ---------------------------------------------------------------------------

def image_feature_names(cfg: NonliverConfig | None = None, stain: bool = False) -> list[str]:
    """`tile_features`' names minus the manifest (teacher) group and, unless
    asked for, the stain group: what a tile read straight off a slide has."""
    return [c for c in feature_names(cfg)
            if not c.startswith(TEACHER_PREFIX) and (stain or not c.startswith(NL.STAIN_PREFIX))]


# ---------------------------------------------------------------------------
# loading sklearn models written by `python -m mashpath.hitl.nonliver`
# ---------------------------------------------------------------------------

class _Unpickler(pickle.Unpickler):
    """`nonliver fit` runs as `__main__`, so its MeanModel pickles under that
    name; `nonliver._Unpickler` only remaps two of the three classes."""

    def find_class(self, module, name):
        if module == "__main__" and hasattr(NL, name):
            module = NL.__name__
        return super().find_class(module, name)


def load_model(path: str | Path) -> NonliverModel:
    with open(path, "rb") as f:
        return _Unpickler(f).load()


# ---------------------------------------------------------------------------
# the plain-array model
# ---------------------------------------------------------------------------

def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def _export_hgb(hgb) -> dict:
    """sklearn HistGradientBoostingClassifier (binary) -> trees as lists.
    Prediction on raw (unbinned) data walks `nodes`: NaN goes the way
    `missing_go_to_left` says, otherwise `x <= num_threshold` goes left."""
    if getattr(hgb, "is_categorical_", None) is not None and np.any(hgb.is_categorical_):
        raise ValueError("categorical features are not exported")
    trees = []
    for stage in hgb._predictors:
        if len(stage) != 1:
            raise ValueError("only binary classifiers are exported")
        n = stage[0].nodes
        trees.append({
            "feature": n["feature_idx"].astype(int).tolist(),
            "threshold": n["num_threshold"].astype(float).tolist(),
            "missing_left": n["missing_go_to_left"].astype(int).tolist(),
            "left": n["left"].astype(int).tolist(),
            "right": n["right"].astype(int).tolist(),
            "value": n["value"].astype(float).tolist(),
            "leaf": n["is_leaf"].astype(int).tolist(),
        })
    return {"baseline": float(np.ravel(hgb._baseline_prediction)[0]), "trees": trees}


def _export_logistic(pipe) -> dict:
    imp, sc, lr = [s[1] for s in pipe.steps]
    return {"median": np.asarray(imp.statistics_, float).tolist(),
            "mean": np.asarray(sc.mean_, float).tolist(),
            "scale": np.asarray(sc.scale_, float).tolist(),
            "coef": np.asarray(lr.coef_, float).ravel().tolist(),
            "intercept": float(np.ravel(lr.intercept_)[0])}


def export_arrays(nm: NonliverModel) -> dict:
    """A `NonliverModel` (hgb | logistic | mean) as JSON-able lists."""
    m = nm.model
    out: dict = {"features": list(nm.features), "threshold": float(nm.threshold),
                 "cfg": asdict(nm.cfg), "meta": dict(nm.meta)}
    try:
        import sklearn
        out["meta"]["sklearn"] = sklearn.__version__
    except ImportError:            # pragma: no cover
        pass
    if isinstance(m, MeanModel):
        out["kind"] = "mean"
        out["hgb"], out["logistic"] = _export_hgb(m.parts[0]), _export_logistic(m.parts[1])
    elif hasattr(m, "_predictors"):
        out["kind"] = "hgb"
        out["hgb"] = _export_hgb(m)
    elif hasattr(m, "steps"):
        out["kind"] = "logistic"
        out["logistic"] = _export_logistic(m)
    else:
        raise TypeError(f"cannot export {type(m).__name__}")
    return out


@dataclass
class ArrayModel:
    """The filter, scored with numpy alone (no sklearn, any numpy)."""

    kind: str
    features: list[str]
    threshold: float
    cfg: NonliverConfig
    hgb: dict | None = None
    logistic: dict | None = None
    meta: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: dict) -> "ArrayModel":
        hgb = None
        if d.get("hgb"):
            trees = []
            for t in d["hgb"]["trees"]:
                trees.append((np.asarray(t["feature"], np.int64), np.asarray(t["threshold"], np.float64),
                              np.asarray(t["missing_left"], bool), np.asarray(t["left"], np.int64),
                              np.asarray(t["right"], np.int64), np.asarray(t["value"], np.float64),
                              np.asarray(t["leaf"], bool)))
            hgb = {"baseline": float(d["hgb"]["baseline"]), "trees": trees}
        lg = None
        if d.get("logistic"):
            lg = {k: np.asarray(v, np.float64) for k, v in d["logistic"].items() if k != "intercept"}
            lg["intercept"] = float(d["logistic"]["intercept"])
        cfg = d.get("cfg") or {}
        cfg = {k: (tuple(v) if isinstance(v, list) else v) for k, v in cfg.items()}
        return cls(kind=d["kind"], features=list(d["features"]), threshold=float(d["threshold"]),
                   cfg=NonliverConfig(**cfg), hgb=hgb, logistic=lg, meta=dict(d.get("meta", {})))

    @classmethod
    def load(cls, path: str | Path) -> "ArrayModel":
        with open(path) as f:
            return cls.from_dict(json.load(f))

    @staticmethod
    def _hgb_raw(h: dict, X: np.ndarray) -> np.ndarray:
        n = X.shape[0]
        raw = np.full(n, h["baseline"], np.float64)
        rows = np.arange(n)
        for fi, thr, ml, left, right, val, leaf in h["trees"]:
            node = np.zeros(n, np.int64)
            while True:
                at_leaf = leaf[node]
                if at_leaf.all():
                    break
                x = X[rows, fi[node]]
                go_left = np.where(np.isnan(x), ml[node], x <= thr[node])
                nxt = np.where(go_left, left[node], right[node])
                node = np.where(at_leaf, node, nxt)
            raw += val[node]
        return raw

    @staticmethod
    def _logistic_raw(g: dict, X: np.ndarray) -> np.ndarray:
        Xi = np.where(np.isnan(X), g["median"], X)
        z = (Xi - g["mean"]) / g["scale"]
        return z @ g["coef"] + g["intercept"]

    def proba_array(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, np.float64)
        if not len(X):
            return np.zeros(0)
        ps = []
        if self.kind in ("hgb", "mean"):
            ps.append(_sigmoid(self._hgb_raw(self.hgb, X)))
        if self.kind in ("logistic", "mean"):
            ps.append(_sigmoid(self._logistic_raw(self.logistic, X)))
        return np.mean(ps, axis=0)

    def proba(self, df: pd.DataFrame) -> np.ndarray:
        missing = [c for c in self.features if c not in df.columns]
        if missing:
            raise KeyError(f"feature table lacks {missing[:5]}{'...' if len(missing) > 5 else ''}")
        return self.proba_array(df[self.features].to_numpy(np.float64))


# ---------------------------------------------------------------------------
# fit: the image-only model, same protocol as nonliver.fit_model
# ---------------------------------------------------------------------------

def fit_image_model(train: pd.DataFrame, cfg: NonliverConfig | None = None,
                    test: pd.DataFrame | None = None, verbose: bool = True
                    ) -> tuple[NonliverModel, pd.DataFrame, pd.DataFrame | None, dict]:
    """`nonliver.fit_model` on `image_feature_names` only: LOSO OOF for the
    three candidates, choice and threshold on the training OOF alone, one
    final fit, REFERENCE scored once. Returns (model, train+OOF, test+p, cv)."""
    cfg = cfg or NonliverConfig()
    train = train.reset_index(drop=True).copy()
    feats = image_feature_names(cfg)
    missing = [c for c in feats if c not in train.columns]
    if missing:
        raise KeyError(f"feature table lacks {missing[:5]}")
    y = train["y"].to_numpy(int)
    slides = train["slide"].to_numpy()
    groups = slides if cfg.loso else NL.slide_folds(slides, cfg.folds, cfg.seed)
    cv: dict = {"n_train": int(len(train)), "n_pos": int(y.sum()),
                "n_slides": int(len(np.unique(slides))), "features": feats,
                "dropped": [c for c in NL.feature_columns(train, cfg=cfg) if c not in feats]}
    t0 = time.time()
    train["p_oof_hgb"] = oof_proba(train, feats, lambda: NL._hgb(cfg), groups)
    train["p_oof_logit"] = oof_proba(train, feats, lambda: NL._logistic(cfg), groups)
    train["p_oof_mean"] = (train["p_oof_hgb"] + train["p_oof_logit"]) / 2
    if verbose:
        print(f"  OOF x3 ({'LOSO' if cfg.loso else f'{cfg.folds}-fold'}, "
              f"{len(np.unique(groups))} groups) {time.time() - t0:.0f}s", flush=True)
    cands = {"hgb": "p_oof_hgb", "logistic": "p_oof_logit", "mean": "p_oof_mean"}
    ops = {k: choose_threshold(y, train[c].to_numpy(), cfg.min_precision) for k, c in cands.items()}
    cv["selection"] = {k: {"f1": o["f1_at"]["f1"], "threshold": o["f1"]} for k, o in ops.items()}
    kind = cfg.model if cfg.model != "auto" else max(cands, key=lambda k: ops[k]["f1_at"]["f1"])
    cv["selected"] = kind
    train["p_oof"] = train[cands[kind]]
    op = ops[kind]
    t = op["f1"]
    cv["operating_points"] = op
    cv["threshold"] = t
    cv["oof"] = {k: binary_metrics(y, train[c], ops[k]["f1"]) for k, c in cands.items()}
    cv["oof"]["selected"] = binary_metrics(y, train["p_oof"], t)
    cv["oof_by_batch"] = per_group_fpr(train, "batch", "p_oof", t).to_dict("records")
    main_batch = train[train["y"] == 1]["batch"].mode()
    if len(main_batch):
        cv["main_batch"] = str(main_batch.iloc[0])
        rest = train[train["batch"] != cv["main_batch"]]
        cv["oof_outside_main_batch"] = binary_metrics(rest["y"], rest["p_oof"], t)

    model = NL._make(cfg, kind)
    model.fit(train[feats].to_numpy(np.float64), y)
    nm = NonliverModel(model=model, features=feats, threshold=t, cfg=cfg,
                       meta={"created": time.time(), "kind": kind, "n_train": int(len(train)),
                             "n_pos": int(y.sum()), "image_only": True,
                             "train_slides": sorted(map(str, np.unique(slides)))})
    if test is not None and len(test):
        test = test.reset_index(drop=True).copy()
        test["p"] = nm.proba(test)
        ev: dict = {"n_test": int(len(test)), "n_slides": int(test["slide"].nunique())}
        for ycol in ("y", "y_both", "nonliver", "unusable"):
            if ycol in test.columns:
                ev[ycol] = binary_metrics(test[ycol], test["p"], t)
        ev["by_batch"] = per_group_fpr(test, "batch", "p", t).to_dict("records")
        if "main_batch" in cv:
            rest = test[test["batch"] != cv["main_batch"]]
            ev["outside_main_batch"] = binary_metrics(rest["y"], rest["p"], t)
        cv["test"] = ev
    return nm, train, test, cv


def _m(m: dict) -> str:
    return NL._m(m)


def _compare_with_carried(cv: dict, carried: dict | None) -> dict:
    """Side by side: the carried (teacher-featured) model's numbers from
    cv.json against the image-only ones, for the same evaluations."""
    rows = []

    def pick(c, path):
        d = c
        for k in path:
            if d is None or k not in d:
                return None
            d = d[k]
        return d

    for label, path in (("REFINE LOSO OOF (selected)", ("oof", "selected")),
                        ("REFINE OOF outside main batch", ("oof_outside_main_batch",)),
                        ("REFERENCE y_any", ("test", "y")),
                        ("REFERENCE y_both", ("test", "y_both")),
                        ("REFERENCE outside main batch", ("test", "outside_main_batch"))):
        a, b = pick(carried, path) if carried else None, pick(cv, path)
        rows.append({"evaluation": label,
                     **{f"carried_{k}": (a or {}).get(k) for k in ("auc", "ap", "precision", "recall", "f1", "tp", "fp", "fn")},
                     **{f"image_{k}": (b or {}).get(k) for k in ("auc", "ap", "precision", "recall", "f1", "tp", "fp", "fn")}})
    return {"rows": rows,
            "carried_threshold": carried.get("threshold") if carried else None,
            "carried_selected": carried.get("selected") if carried else None,
            "image_threshold": cv["threshold"], "image_selected": cv["selected"]}


# ---------------------------------------------------------------------------
# one slide
# ---------------------------------------------------------------------------

_W: dict = {}


def _slide_init(path: str, cfg: dict, tissue: dict, nlcfg: dict) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    import cv2
    cv2.setNumThreads(0)
    _W["cfg"] = MashConfig.from_dict(cfg)
    _W["slide"] = Slide(path, _W["cfg"].slide)
    _W["tissue"] = TissueMask(**tissue)
    _W["nlcfg"] = NonliverConfig(**nlcfg)
    lvl = _W["cfg"].tiling.level
    _W["mpp"] = float(_W["slide"].mpp_at_level(lvl)[0])
    _W["um2"] = float(_W["slide"].um2_per_pixel(lvl))


def tile_row(slide: Slide, tissue: TissueMask, cfg: MashConfig, nlcfg: NonliverConfig,
             x: int, y: int, size: int, tissue_fraction: float,
             own: tuple | None = None, mpp: float | None = None, um2: float | None = None) -> dict:
    """Fat (the survey's own `extract_components` + `tally`) and the filter's
    image features for one tile read from the slide."""
    lvl = cfg.tiling.level
    mpp = float(slide.mpp_at_level(lvl)[0]) if mpp is None else mpp
    um2 = float(slide.um2_per_pixel(lvl)) if um2 is None else um2
    rgb = slide.read_region((x, y), lvl, (size, size))
    tmask = tissue.tile_mask(x, y, size, size)
    cset = extract_components(rgb, tmask, cfg.fat, um2, own=own)
    t = tally(cset, cfg.fat)
    f = NL.tile_features(rgb, tmask, mpp, None, nlcfg)
    name = f"tile_x{x:06d}_y{y:06d}"
    row = {"id": f"{slide.name}__{name}", "tile": name, "tile_x": x, "tile_y": y, "tile_size": size,
           "tissue_fraction": round(float(tissue_fraction), 4),
           "tissue_area_um2": round(t.tissue_area_um2, 1),
           "macro_count": t.macro_count, "macro_area_um2": round(t.macro_area_um2, 1),
           "macro_fat_fraction": round(t.macro_fraction, 6),
           "micro_count": t.micro_count, "micro_area_um2": round(t.micro_area_um2, 1),
           "total_fat_fraction": round(t.total_fraction, 6),
           "border_area_um2": round(t.border_area_um2, 1), "error": ""}
    row.update({k: v for k, v in f.items() if not k.startswith(TEACHER_PREFIX)})
    return row


def _slide_chunk(chunk: list[tuple]) -> list[dict]:
    out = []
    for x, y, size, frac, own in chunk:
        try:
            out.append(tile_row(_W["slide"], _W["tissue"], _W["cfg"], _W["nlcfg"], x, y, size, frac,
                                own, _W["mpp"], _W["um2"]))
        except Exception as exc:        # one bad read must not void the slide
            name = f"tile_x{x:06d}_y{y:06d}"
            out.append({"id": f"{_W['slide'].name}__{name}", "tile": name, "tile_x": x, "tile_y": y,
                        "tile_size": size, "tissue_fraction": round(float(frac), 4),
                        "error": f"{type(exc).__name__}: {exc}"})
    return out


def load_config(paths: Sequence[str | Path]) -> MashConfig:
    """The survey's resolved config (or a layered stack), with the two
    switches that would change nothing about the fat but cost time or files
    turned off: zonation and tile saving."""
    cfg = MashConfig.from_yaml(list(paths))
    cfg.zonation.enabled = False
    cfg.tiling.save_tiles = False
    cfg.qc.save_per_tile_qc = False
    return cfg


def slide_fat(df: pd.DataFrame, flagged: np.ndarray | None = None, col: str = "macro_area_um2") -> float:
    """Tissue-weighted fat fraction over the tiles, as the pipeline computes
    it: sum of droplet area over sum of tissue area."""
    ok = df["tissue_area_um2"].notna() & df[col].notna()
    if flagged is not None:
        ok &= ~np.asarray(flagged, bool)
    tis = float(df.loc[ok, "tissue_area_um2"].sum())
    return float(df.loc[ok, col].sum() / tis) if tis > 0 else float("nan")


def score_slide(slide_path: str | Path, cfg: MashConfig, model: ArrayModel, out_dir: str | Path,
                batch: str | None = None, workers: int = 4, limit: int = 0,
                threshold: float | None = None, survey: pd.DataFrame | None = None,
                montage: bool = True, chunk: int = 16, verbose: bool = True) -> dict:
    """Every tissue tile of one slide: fat + features + p_nonliver. Writes
    `<out_dir>/<slide>/{nonliver_tiles.csv, nonliver_summary.json,
    nonliver_montage.png}` and returns the summary."""
    slide_path = Path(slide_path)
    t_all = time.time()
    batch = batch or slide_path.parent.name
    thr = model.threshold if threshold is None else float(threshold)
    slide = Slide(str(slide_path), cfg.slide)
    try:
        name = slide.name
        tissue = detect_tissue(slide, cfg.tissue)
        tiles: list[Tile] = list(iter_tiles(slide, tissue, cfg.tiling, limit=limit))
        n_cand = len(tiles) if not limit else sum(
            1 for _ in iter_tiles(slide, tissue, cfg.tiling))
        if verbose:
            print(f"{name}: tissue {tissue.area_mm2:.1f} mm^2 (sat>{tissue.threshold:.0f}), "
                  f"{n_cand} tiles >= {cfg.tiling.min_tissue_fraction} tissue"
                  f"{f', --limit {limit}' if limit else ''}; {workers} workers", flush=True)
        if not tiles:
            raise RuntimeError("no tiles passed the tissue fraction threshold")
        mpp = float(slide.mpp_at_level(cfg.tiling.level)[0])
    finally:
        slide.close()

    jobs = [(t.x, t.y, t.size, t.tissue_fraction, t.own) for t in tiles]
    chunks = [jobs[i:i + chunk] for i in range(0, len(jobs), chunk)]
    tdict = {"mask": tissue.mask, "level": tissue.level, "downsample": tissue.downsample,
             "um2_per_pixel": tissue.um2_per_pixel, "threshold": tissue.threshold}
    init = (str(slide_path), cfg.to_dict(), tdict, asdict(model.cfg))
    rows: list[dict] = []
    t0 = time.time()
    if workers <= 1:
        _slide_init(*init)
        for i, c in enumerate(chunks):
            rows.extend(_slide_chunk(c))
            if verbose and (i + 1) % 25 == 0:
                print(f"  {len(rows)}/{len(jobs)} tiles  {time.time() - t0:.0f}s", flush=True)
    else:
        with ProcessPoolExecutor(workers, initializer=_slide_init, initargs=init) as ex:
            for i, r in enumerate(ex.map(_slide_chunk, chunks)):
                rows.extend(r)
                if verbose and (i + 1) % 25 == 0:
                    print(f"  {len(rows)}/{len(jobs)} tiles  {time.time() - t0:.0f}s", flush=True)
    secs_tiles = time.time() - t0

    df = pd.DataFrame(rows)
    df["slide"], df["batch"] = name, batch
    err = df["error"].fillna("").astype(str) != ""
    scored = ~err
    p = np.full(len(df), np.nan)
    if scored.any():
        p[scored.to_numpy()] = model.proba(df[scored])
    df["p_nonliver"] = np.round(p, 4)
    df["flagged"] = (p >= thr) & scored.to_numpy()
    front = ["id", "slide", "batch", "tile", "tile_x", "tile_y", "tile_size", "tissue_fraction",
             "tissue_area_um2", "macro_count", "macro_area_um2", "macro_fat_fraction", "micro_count",
             "micro_area_um2", "total_fat_fraction", "border_area_um2", "p_nonliver", "flagged", "error"]
    df = df[front + [c for c in df.columns if c not in front]]

    out = Path(out_dir) / name
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / TILES_CSV, index=False)

    fl = df["flagged"].to_numpy()
    fat_all, fat_kept = slide_fat(df), slide_fat(df, fl)
    tot_all, tot_kept = slide_fat(df, col="micro_area_um2"), slide_fat(df, fl, col="micro_area_um2")
    summary = {
        "slide": name, "batch": batch, "svs": str(slide_path),
        "n_candidates": int(n_cand), "n_tiles": int(len(df)), "limit": int(limit),
        "n_errors": int(err.sum()), "n_flagged": int(fl.sum()),
        "flagged_fraction": float(fl.sum() / max(1, scored.sum())),
        "p_mean": float(np.nanmean(p)) if scored.any() else float("nan"),
        "n_p_gt_0_9": int((p > 0.9).sum()), "n_borderline": int((np.abs(p - thr) < 0.15).sum()),
        "tissue_mm2_slide": float(tissue.area_mm2), "tissue_mm2_tiles": float(df["tissue_area_um2"].sum() / 1e6),
        "tissue_mm2_flagged": float(df.loc[fl, "tissue_area_um2"].sum() / 1e6),
        "fat_all": fat_all, "fat_kept": fat_kept, "delta_pp": 100 * (fat_kept - fat_all),
        "micro_all": tot_all, "micro_kept": tot_kept,
        "macro_count_all": int(df["macro_count"].fillna(0).sum()),
        "macro_count_flagged": int(df.loc[fl, "macro_count"].fillna(0).sum()),
        "threshold": thr, "model_kind": model.kind, "n_features": len(model.features),
        "mpp": mpp, "fat_cfg": asdict(cfg.fat), "tissue_otsu": float(tissue.threshold),
        "workers": workers, "seconds_tiles": secs_tiles, "tiles_per_s": len(df) / max(secs_tiles, 1e-9),
        "created": time.time(),
    }
    if survey is not None and name in set(survey["slide"]):
        s = survey[survey["slide"] == name].iloc[0]
        summary["survey_macro_pct"] = float(s["macro_pct"])
        summary["survey_cand_tiles"] = int(s["cand_tiles"])
        summary["survey_sampled"] = int(s["sampled"])
    if montage:
        try:
            summary["montage"] = str(slide_montage(slide_path, cfg, df, out / MONTAGE_PNG, thr))
        except Exception as exc:        # a figure must not void a measurement
            summary["montage_error"] = f"{type(exc).__name__}: {exc}"
    summary["seconds"] = time.time() - t_all
    (out / SUMMARY_JSON).write_text(json.dumps(summary, indent=2, default=str))
    if verbose:
        print(f"  {len(df)} tiles in {secs_tiles:.0f}s ({summary['tiles_per_s']:.1f}/s), "
              f"{summary['n_errors']} errors; flagged {summary['n_flagged']} "
              f"({100 * summary['flagged_fraction']:.1f}%) at t={thr:.3f}; "
              f"fat {100 * fat_all:.3f}% -> {100 * fat_kept:.3f}% ({summary['delta_pp']:+.3f} pp)"
              + (f"; survey {summary['survey_macro_pct']:.3f}%" if "survey_macro_pct" in summary else "")
              + f"\n  wrote {out}/{TILES_CSV}, {SUMMARY_JSON}" + (f", {MONTAGE_PNG}" if montage else ""),
              flush=True)
    return summary


def slide_montage(slide_path: str | Path, cfg: MashConfig, df: pd.DataFrame, out: str | Path,
                  threshold: float, per_row: int = 8, size: int = 176, seed: int = 0) -> Path:
    """Rows: the top-2*per_row flagged tiles by p, per_row tiles closest to
    the threshold, and per_row random unflagged tiles with p < 0.1 (the
    "missed lung?" check), each read back from the slide."""
    import cv2
    rng = np.random.default_rng(seed)
    d = df[df["p_nonliver"].notna()]
    top = d[d["flagged"]].sort_values("p_nonliver", ascending=False).head(2 * per_row)
    near = d.assign(gap=(d["p_nonliver"] - threshold).abs()).sort_values("gap").head(per_row)
    low = d[(~d["flagged"]) & (d["p_nonliver"] < 0.1)]
    low = low.iloc[rng.permutation(len(low))[:per_row]] if len(low) else low
    groups = [(f"top flagged by p ({int(d['flagged'].sum())} of {len(d)} flagged, t={threshold:.3f})",
               top.iloc[:per_row], (255, 255, 255)),
              ("top flagged, continued", top.iloc[per_row:], (255, 255, 255)),
              (f"borderline (|p - {threshold:.3f}| smallest)", near, (80, 220, 255)),
              ("random unflagged, p < 0.1 (missed lung?)", low, (120, 255, 120))]
    slide = Slide(str(slide_path), cfg.slide)
    panels = []
    try:
        lvl = cfg.tiling.level
        for label, rows_, colour in groups:
            if not len(rows_):
                continue
            thumbs = []
            for r in rows_.itertuples():
                rgb = slide.read_region((int(r.tile_x), int(r.tile_y)), lvl, (int(r.tile_size), int(r.tile_size)))
                im = cv2.cvtColor(cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR)
                cv2.rectangle(im, (0, 0), (size, 16), (0, 0, 0), -1)
                cv2.putText(im, f"p={r.p_nonliver:.2f} fat={100 * r.macro_fat_fraction:.1f}% {r.tile}",
                            (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.32, colour, 1, cv2.LINE_AA)
                thumbs.append(im)
            while len(thumbs) < per_row:
                thumbs.append(np.zeros((size, size, 3), np.uint8))
            strip = np.hstack(thumbs)
            head = np.full((22, strip.shape[1], 3), 30, np.uint8)
            cv2.putText(head, f"{slide.name}: {label}", (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (255, 255, 255), 1, cv2.LINE_AA)
            panels.append(np.vstack([head, strip]))
    finally:
        slide.close()
    if not panels:
        raise ValueError("nothing to draw")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), np.vstack(panels))
    return out


# ---------------------------------------------------------------------------
# aggregate
# ---------------------------------------------------------------------------

SLIDE_COLS = ["slide", "batch", "n_candidates", "n_tiles", "n_errors", "n_flagged", "flagged_fraction",
              "p_mean", "n_p_gt_0_9", "n_borderline", "tissue_mm2_tiles", "tissue_mm2_flagged",
              "fat_all", "fat_kept", "delta_pp", "macro_count_all", "macro_count_flagged",
              "survey_macro_pct", "survey_cand_tiles", "threshold", "seconds", "seconds_tiles",
              "tiles_per_s", "workers"]


def aggregate(src: str | Path, exported: str | Path | None = None, scores: str | Path | None = None
              ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """`<src>/*/nonliver_summary.json` -> one row per slide and one per
    batch. With `exported` (the filter's `slides.csv` on the 150-tile
    export) the export's flagged fraction and fat columns ride along; with
    `scores` (the export's `scores.csv`) the tiles common to both are
    compared: flag agreement and the rank correlation of p."""
    src = Path(src)
    rows = []
    for p in sorted(src.glob(f"*/{SUMMARY_JSON}")):
        s = json.loads(p.read_text())
        rows.append({k: s.get(k) for k in SLIDE_COLS})
    if not rows:
        raise FileNotFoundError(f"no {SUMMARY_JSON} under {src}")
    slides = pd.DataFrame(rows).sort_values(["batch", "slide"]).reset_index(drop=True)
    if exported is not None and Path(exported).exists():
        e = pd.read_csv(exported).rename(columns={
            "n_tiles": "export_n_tiles", "n_flagged": "export_n_flagged",
            "flagged_fraction": "export_flagged_fraction", "fat_all": "export_fat_all",
            "fat_kept": "export_fat_kept", "delta_pp": "export_delta_pp"})
        slides = slides.merge(e.drop(columns=["batch", "p_mean"], errors="ignore"), on="slide", how="left")
    if scores is not None and Path(scores).exists():
        sc = pd.read_csv(scores).set_index("id")
        agree = []
        for r in slides.itertuples():
            tp = src / r.slide / TILES_CSV
            if not tp.exists():
                agree.append({"slide": r.slide})
                continue
            t = pd.read_csv(tp, usecols=["id", "p_nonliver", "flagged"]).set_index("id")
            common = t.index.intersection(sc.index)
            if len(common) < 2:
                agree.append({"slide": r.slide, "n_common": int(len(common))})
                continue
            a, b = t.loc[common], sc.loc[common]
            rho = pd.Series(a["p_nonliver"].to_numpy()).corr(pd.Series(b["p_nonliver"].to_numpy()),
                                                              method="spearman")
            agree.append({"slide": r.slide, "n_common": int(len(common)),
                          "flag_agree": float((a["flagged"].astype(bool) == b["flagged"].astype(bool)).mean()),
                          "export_flagged_common": int(b["flagged"].astype(bool).sum()),
                          "wholeslide_flagged_common": int(a["flagged"].astype(bool).sum()),
                          "p_spearman": float(rho)})
        slides = slides.merge(pd.DataFrame(agree), on="slide", how="left")
    b = []
    for batch, d in slides.groupby("batch", sort=True):
        row = {"batch": batch, "n_slides": int(len(d)), "n_tiles": int(d["n_tiles"].sum()),
               "n_flagged": int(d["n_flagged"].sum()),
               "flagged_fraction": float(d["n_flagged"].sum() / max(1, d["n_tiles"].sum())),
               "slides_with_flags": int((d["n_flagged"] > 0).sum()),
               "fat_all_mean": float(d["fat_all"].mean()), "fat_kept_mean": float(d["fat_kept"].mean()),
               "delta_pp_mean": float(d["delta_pp"].mean()), "delta_pp_min": float(d["delta_pp"].min()),
               "delta_pp_max": float(d["delta_pp"].max()),
               "seconds_mean": float(d["seconds"].mean()), "tiles_per_s_mean": float(d["tiles_per_s"].mean())}
        if "survey_macro_pct" in d:
            row["survey_macro_mean"] = float(d["survey_macro_pct"].mean())
        if "export_fat_all" in d:
            row["export_fat_all_mean"] = float(d["export_fat_all"].mean())
            row["export_fat_kept_mean"] = float(d["export_fat_kept"].mean())
            row["export_flagged_fraction"] = float(d["export_n_flagged"].sum() / max(1, d["export_n_tiles"].sum()))
        if "flag_agree" in d:
            row["flag_agree_mean"] = float(d["flag_agree"].mean())
            row["p_spearman_mean"] = float(d["p_spearman"].mean())
        b.append(row)
    return slides, pd.DataFrame(b)


# ---------------------------------------------------------------------------
# the corrected cohort table
# ---------------------------------------------------------------------------

# What the cohort table (STEATOSIS_NINE_BATCHES.md §2) knows about each
# accession beyond the batch: a diet or treatment, where the lab recorded one.
# Everything else has no diet or cohort metadata, and says so.
ACCESSION_LABEL = {"R25-264": "MASH", "R26-122": "CCl4"}


def slide_cohort(slide: str) -> tuple[str, str]:
    """(accession, cohort) from a slide name: `R25-079_10_HE` -> `R25-079`;
    `R22--063-10_HE` (the 2025-09-24 batch's double dash) -> `R22-063`;
    R22-354's filenames carry the diet (`R22-354_7_WT-NASH1` -> `R22-354 NASH`,
    `R22-354_3_WT-CHOW3` -> `R22-354 chow`)."""
    m = pd.Series([slide]).str.extract(r"^(R\d{2})-+(\d{3})")
    acc = f"{m.iat[0, 0]}-{m.iat[0, 1]}" if pd.notna(m.iat[0, 0]) else slide.split("_")[0]
    up = slide.upper()
    if "NASH" in up:
        diet = "NASH"
    elif "CHOW" in up:
        diet = "chow"
    else:
        diet = ACCESSION_LABEL.get(acc, "")
    return acc, f"{acc} {diet}".strip()


def cohort_table(slides: pd.DataFrame, survey: pd.DataFrame, min_change_pp: float = 0.1
                 ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The cohort table with and without the flagged tiles. `slides` is
    `aggregate`'s per-slide table (every slide run); `survey` the nine-batch
    survey CSV (`group`, `slide`, `macro_pct`), which defines the cohort:
    every survey slide is a row, run or not. Returns one row per slide
    (batch, cohort, tiles, flagged fraction, fat all / kept in percent, delta
    in pp, whether |delta| > `min_change_pp`) and one per batch x cohort
    (slides in the survey and run, tiles, pooled and mean-of-slides flagged
    fraction, mean and median fat before and after, slides moved)."""
    sv = survey.rename(columns={"group": "batch", "macro_pct": "survey_macro_pct"})[
        ["batch", "slide", "survey_macro_pct"]].copy()
    acc = sv["slide"].map(slide_cohort)
    sv["accession"] = [a for a, _ in acc]
    sv["cohort"] = [c for _, c in acc]
    cols = ["slide", "n_tiles", "n_flagged", "flagged_fraction", "fat_all", "fat_kept", "delta_pp",
            "n_p_gt_0_9", "seconds"]
    per = sv.merge(slides[[c for c in cols if c in slides]], on="slide", how="left")
    per["run"] = per["n_tiles"].notna()
    per["fat_all_pct"] = 100 * per["fat_all"]
    per["fat_kept_pct"] = 100 * per["fat_kept"]
    per["changed_gt_0_1pp"] = per["delta_pp"].abs() > min_change_pp
    per = per.sort_values(["batch", "cohort", "slide"]).reset_index(drop=True)
    per = per[["slide", "batch", "accession", "cohort", "run", "n_tiles", "n_flagged", "flagged_fraction",
               "fat_all", "fat_kept", "fat_all_pct", "fat_kept_pct", "delta_pp", "changed_gt_0_1pp",
               "survey_macro_pct", "n_p_gt_0_9", "seconds"]]
    rows = []
    for (batch, cohort), d in per.groupby(["batch", "cohort"], sort=True):
        r = d[d["run"]]
        row = {"batch": batch, "cohort": cohort, "n_survey_slides": int(len(d)), "n_slides": int(len(r)),
               "n_tiles": int(r["n_tiles"].sum()), "n_flagged": int(r["n_flagged"].sum()),
               "flagged_fraction": float(r["n_flagged"].sum() / max(1, r["n_tiles"].sum())),
               "flagged_fraction_mean": float(r["flagged_fraction"].mean()) if len(r) else float("nan"),
               "flagged_fraction_max": float(r["flagged_fraction"].max()) if len(r) else float("nan"),
               "fat_all_mean": float(r["fat_all_pct"].mean()), "fat_all_median": float(r["fat_all_pct"].median()),
               "fat_kept_mean": float(r["fat_kept_pct"].mean()), "fat_kept_median": float(r["fat_kept_pct"].median()),
               "delta_pp_mean": float(r["delta_pp"].mean()), "delta_pp_min": float(r["delta_pp"].min()),
               "delta_pp_max": float(r["delta_pp"].max()),
               "n_changed_gt_0_1pp": int(r["changed_gt_0_1pp"].sum()),
               "survey_macro_mean": float(d["survey_macro_pct"].mean()),
               "seconds_mean": float(r["seconds"].mean()) if len(r) else float("nan")}
        rows.append(row)
    return per, pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    q = sub.add_parser("fit", help="image-only refit (no teacher features); model_image.{pkl,json}")
    q.add_argument("--out", default=str(OUT))
    q.add_argument("--features", default=None, help="default <out>/features.pkl")
    q.add_argument("--corrections", default=str(NL.ROUND_DIR))
    q.add_argument("--carried", default=None, help="cv.json of the carried model (default <out>/cv.json)")
    q.add_argument("--src", default=str(NL.DEFAULT_ROOT), help="export root, for the applied comparison")
    q.add_argument("--set", action="append", default=None, metavar="KEY=VALUE")

    q = sub.add_parser("verify", help="ArrayModel (json) == sklearn (pkl) on every exported tile")
    q.add_argument("--out", default=str(OUT))
    q.add_argument("--features", default=None)
    q.add_argument("--pkl", default=None, help="default <out>/model_image.pkl")
    q.add_argument("--json", default=None, help="default <out>/model_image.json")

    q = sub.add_parser("slide", help="score every tissue tile of one slide")
    q.add_argument("--slide", required=True)
    q.add_argument("--config", action="append", required=True, help="resolved survey config (layerable)")
    q.add_argument("--model", default=str(MODEL_JSON), help="model_image.json")
    q.add_argument("--out", required=True, help="per-slide results go to <out>/<slide>/")
    q.add_argument("--batch", default=None, help="default: the slide's parent directory name")
    q.add_argument("--workers", type=int, default=4)
    q.add_argument("--limit", type=int, default=0, help="first N tiles only (smoke test)")
    q.add_argument("--threshold", type=float, default=None)
    q.add_argument("--survey", default=None, help="survey CSV, to carry its 60-tile estimate beside")
    q.add_argument("--no-montage", action="store_true")

    q = sub.add_parser("aggregate", help="per-slide and per-batch tables from the per-slide summaries")
    q.add_argument("--src", required=True, help="dir holding <slide>/nonliver_summary.json")
    q.add_argument("--out", default=str(OUT))
    q.add_argument("--exported", default=None, help="default <out>/slides.csv")
    q.add_argument("--scores", default=None, help="default <out>/scores.csv")
    q.add_argument("--name", default="wholeslide")

    q = sub.add_parser("cohort", help="the cohort table with and without the flagged tiles")
    q.add_argument("--slides", required=True, help="aggregate's per-slide table (slides_<name>.csv)")
    q.add_argument("--survey", required=True, help="the nine-batch survey CSV: defines the cohort")
    q.add_argument("--out", default=str(OUT))
    q.add_argument("--name", default="cohort_corrected")
    q.add_argument("--min-change-pp", type=float, default=0.1)

    a = p.parse_args(argv)

    if a.cmd == "fit":
        cfg = NonliverConfig.from_args(a.set)
        out = Path(a.out)
        feats = pd.read_pickle(a.features or out / "features.pkl")
        refine_ids = read_ids(NL.SETS / "refine.txt")
        reference_ids = read_ids(NL.SETS / "reference.txt")
        tg = tile_targets(schema.read(a.corrections), refine_ids, reference_ids)
        tg["y"] = tg["y_any"]
        rows = tg[tg["tile_id"].isin(set(feats["tile_id"]))].merge(feats, on="tile_id", how="left")
        train, test = rows[rows["set"] == "refine"], rows[rows["set"] == "reference"]
        print(f"image-only fit: {len(image_feature_names(cfg))} features; train {len(train)} "
              f"({int(train['y'].sum())} pos), test {len(test)} ({int(test['y'].sum())} pos)", flush=True)
        t0 = time.time()
        nm, train, test, cv = fit_image_model(train, cfg, test)
        cv["seconds"] = time.time() - t0
        cv["cfg"] = asdict(cfg)
        carried_path = Path(a.carried) if a.carried else out / "cv.json"
        carried = json.loads(carried_path.read_text()) if carried_path.exists() else None
        cv["vs_carried"] = _compare_with_carried(cv, carried)
        nm.save(out / "model_image.pkl")
        arrays = export_arrays(nm)
        (out / "model_image.json").write_text(json.dumps(arrays))
        am = ArrayModel.from_dict(json.loads((out / "model_image.json").read_text()))
        # applied to every exported tile, beside the carried model's scores
        p_img = am.proba(feats)
        cv["verify_max_abs_diff"] = float(np.max(np.abs(p_img - nm.proba(feats))))
        sc_path = out / "scores.csv"
        if sc_path.exists() and (Path(a.src) / "manifest.csv").exists():
            sc = pd.read_csv(sc_path)
            man = pd.read_csv(Path(a.src) / "manifest.csv")
            fi = feats.set_index("tile_id")
            img = pd.DataFrame({"id": sc["id"], "slide": sc["slide"], "batch": sc["batch"],
                                "p_nonliver": np.round(am.proba(fi.loc[sc["id"]].reset_index()), 4)})
            img["flagged"] = img["p_nonliver"] >= nm.threshold
            slides_i, batches_i = NL.slide_summary(img, man)
            slides_i.to_csv(out / "slides_image.csv", index=False)
            batches_i.to_csv(out / "batches_image.csv", index=False)
            both = sc.merge(img[["id", "p_nonliver", "flagged"]], on="id", suffixes=("_carried", "_image"))
            cv["applied_vs_carried"] = {
                "n": int(len(both)),
                "flagged_carried": int(both["flagged_carried"].sum()),
                "flagged_image": int(both["flagged_image"].sum()),
                "both": int((both["flagged_carried"] & both["flagged_image"]).sum()),
                "carried_only": int((both["flagged_carried"] & ~both["flagged_image"]).sum()),
                "image_only": int((~both["flagged_carried"] & both["flagged_image"]).sum()),
                "p_spearman": float(both["p_nonliver_carried"].corr(both["p_nonliver_image"], method="spearman")),
                "by_batch": [{"batch": b, "carried": int(d["flagged_carried"].sum()),
                              "image": int(d["flagged_image"].sum()),
                              "both": int((d["flagged_carried"] & d["flagged_image"]).sum())}
                             for b, d in both.groupby("batch", sort=True)],
                "batches_image": batches_i.to_dict("records"),
            }
        (out / "cv_image.json").write_text(json.dumps(cv, indent=2, default=str))
        keep = ["tile_id", "set", "slide", "batch", "quality", "y", "y_both", "nonliver", "unusable"]
        parts = [train[keep + ["p_oof", "p_oof_hgb", "p_oof_logit", "p_oof_mean"]]]
        if test is not None:
            parts.append(test[keep + ["p"]])
        pd.concat(parts, ignore_index=True).to_csv(out / "oof_image.csv", index=False)
        print(f"selected {cv['selected']} t={cv['threshold']:.3f} (OOF F1: " +
              ", ".join(f"{k} {v['f1']:.3f}" for k, v in cv["selection"].items()) + ")")
        print("OOF selected   :", _m(cv["oof"]["selected"]))
        if "oof_outside_main_batch" in cv:
            print(f"OOF outside {cv['main_batch']}:", _m(cv["oof_outside_main_batch"]))
        if "test" in cv:
            print("REFERENCE y_any:", _m(cv["test"]["y"]))
            print("REFERENCE both :", _m(cv["test"]["y_both"]))
            if "outside_main_batch" in cv["test"]:
                print("REFERENCE outside main batch:", _m(cv["test"]["outside_main_batch"]))
        print("vs carried (cv.json):")
        for r in cv["vs_carried"]["rows"]:
            c = {k: r.get(f"carried_{k}") for k in ("auc", "ap", "precision", "recall", "f1")}
            i = {k: r.get(f"image_{k}") for k in ("auc", "ap", "precision", "recall", "f1")}
            fmt = lambda d: " ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} -" for k, v in d.items())
            print(f"  {r['evaluation']:<32} carried: {fmt(c)}\n  {'':<32} image  : {fmt(i)}")
        if "applied_vs_carried" in cv:
            v = cv["applied_vs_carried"]
            print(f"applied to {v['n']} exported tiles: carried flags {v['flagged_carried']}, image flags "
                  f"{v['flagged_image']}, both {v['both']}, carried-only {v['carried_only']}, "
                  f"image-only {v['image_only']}, Spearman {v['p_spearman']:.3f}")
            print(pd.DataFrame(v["batches_image"]).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
        print(f"array export max |diff| vs sklearn: {cv['verify_max_abs_diff']:.2e}")
        print(f"wrote {out}/model_image.pkl, model_image.json, cv_image.json, oof_image.csv ({cv['seconds']:.0f}s)")
        return 0

    if a.cmd == "verify":
        out = Path(a.out)
        feats = pd.read_pickle(a.features or out / "features.pkl")
        nm = load_model(a.pkl or out / "model_image.pkl")
        am = ArrayModel.load(a.json or out / "model_image.json")
        assert am.features == nm.features and am.threshold == nm.threshold
        d1 = float(np.max(np.abs(am.proba(feats) - nm.proba(feats))))
        rng = np.random.default_rng(0)
        sub_ = feats.sample(min(3000, len(feats)), random_state=0).copy()
        X = np.array(sub_[nm.features].to_numpy(np.float64), copy=True)   # pandas 3 hands out read-only views
        X[rng.random(X.shape) < 0.2] = np.nan
        d2 = float(np.max(np.abs(am.proba_array(X) - nm.model.predict_proba(X)[:, 1])))
        print(f"{len(feats)} tiles: max |p_array - p_sklearn| = {d1:.2e}; with 20% NaN injected: {d2:.2e}")
        return 0 if max(d1, d2) < 1e-9 else 1

    if a.cmd == "slide":
        cfg = load_config(a.config)
        model = ArrayModel.load(a.model)
        survey = pd.read_csv(a.survey) if a.survey and Path(a.survey).exists() else None
        score_slide(a.slide, cfg, model, a.out, batch=a.batch, workers=a.workers, limit=a.limit,
                    threshold=a.threshold, survey=survey, montage=not a.no_montage)
        return 0

    if a.cmd == "aggregate":
        out = Path(a.out)
        slides, batches = aggregate(a.src, Path(a.exported) if a.exported else out / "slides.csv",
                                    Path(a.scores) if a.scores else out / "scores.csv")
        slides.to_csv(out / f"slides_{a.name}.csv", index=False)
        batches.to_csv(out / f"batches_{a.name}.csv", index=False)
        cols = [c for c in ("slide", "batch", "n_tiles", "n_flagged", "flagged_fraction", "fat_all",
                            "fat_kept", "delta_pp", "survey_macro_pct", "export_flagged_fraction",
                            "export_fat_all", "export_fat_kept", "flag_agree", "p_spearman", "seconds")
                if c in slides.columns]
        print(slides[cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
        print()
        print(batches.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
        print(f"wrote {out}/slides_{a.name}.csv, batches_{a.name}.csv")
        return 0

    if a.cmd == "cohort":
        out = Path(a.out)
        per, by = cohort_table(pd.read_csv(a.slides), pd.read_csv(a.survey), a.min_change_pp)
        per.to_csv(out / f"{a.name}.csv", index=False)
        by.to_csv(out / f"{a.name}_batches.csv", index=False)
        print(by.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
        run = per[per["run"]]
        not_run = sorted(per.loc[~per["run"], "slide"])
        print(f"\n{len(per)} survey slides, {len(run)} run, {int(run['changed_gt_0_1pp'].sum())} change by "
              f"> {a.min_change_pp} pp; {len(not_run)} not run"
              + (f": {not_run[:20]}{' ...' if len(not_run) > 20 else ''}" if not_run else ""))
        print(f"wrote {out}/{a.name}.csv, {a.name}_batches.csv")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
