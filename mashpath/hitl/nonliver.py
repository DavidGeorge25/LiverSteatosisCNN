"""The non-liver tile filter: is this 512 px tile liver parenchyma at all?

    python -m mashpath.hitl.nonliver features                  # every tile of the root
    python -m mashpath.hitl.nonliver features --tiles reviewed # the 2,000 reviewed tiles only
    python -m mashpath.hitl.nonliver fit                       # LOSO CV on REFINE, test on REFERENCE
    python -m mashpath.hitl.nonliver apply                     # scores.csv, slides.csv, batches.csv
    python -m mashpath.hitl.nonliver montage                   # figures/nonliver_montage.png

Work dir: ``outputs/hitl/nonliver/``.

WHY. `docs/STEATOSIS_CORRECTOR.md` §6: the `2025-07-09_Evelyn_HE` sections
carry LUNG beside liver on the same glass, the v4 teacher counts alveolar
spaces as fat, and the corrector removes those objects one by one but has no
notion of "this tile is not liver" -- an unreviewed lung tile stays in the
training set as fat-free "liver", and in every slide fat fraction. This
module scores every tile with P(not usable liver) so such tiles can be
dropped (or zero-weighted) from training and from slide-level fat fractions.

WHAT IS LEARNED. The target is the reviewers' TILE-LEVEL quality call,
`tile_calls["quality"]` in round `r1_model`:

    y = 1   quality in {nonliver, unusable}   (= `apply.UNUSABLE`, the set
            `apply.refine_dataset` already excludes on reviewed tiles)
    y = 0   quality in {ok, edge, blurry, fold}  -- liver, if imperfect
    --      no quality call: the tile is dropped from the targets

so "non-liver" here means lung, adipose, lymph node, bronchus, diaphragm,
AND the unusable tiles (scanner background, a tile of blood, necrotic
debris): everything a training set should not contain as liver. The reviewed
`nonliver` reads are overwhelmingly Evelyn lung. A REFERENCE tile has two
independent reads (A and B); it is positive if EITHER read is positive
(`y_any`, the primary target: an A/B split on a lung tile is almost always
one reader calling a part-liver tile `edge` or `ok`, and a filter whose false
positive costs one tile of 37,650 should take the recall-oriented reading).
The consensus target (`y_both`) is reported beside it.

  * The labels are MODEL-REVIEWED: Claude vision agents' reads
    (`reviewer_kind: model`), not pathologist calls. Nothing here calls them
    ground truth. A pathologist should spot-check `figures/nonliver_montage.png`.
  * The confound: 111 of the 123 `nonliver` reads are on Evelyn, so a model
    could learn "Evelyn stain" instead of "lung". Mitigations: the 165 Evelyn
    `ok` reads are negatives in the same training set; no batch or slide
    identity is a feature; the PRIMARY model uses only the stain-robust
    feature groups below (raw colour means are a separate `stain` group,
    fitted only as a reported ablation); and the per-batch false-positive
    rate on reviewed liver tiles is reported for every batch.

FEATURES (`tile_features`; deterministic, a pure function of the tile RGB,
the exported tissue mask, the mpp and the manifest row). "White" is grey >=
`white` (200, the loosest threshold the teacher ensemble uses) inside the
tissue mask; "tissue" below means the non-white part of the tissue mask.

  white morphology    white fraction; components per mm^2; fraction of white
                      area in components >= 500 px, >= 2,000 px, >= one lumen
                      (`lumen_min_um2`), in the largest component, in
                      components touching the tile border; area-weighted
                      solidity and circularity of components >= 100 px; the
                      distance transform inside white (mean, p90, max): an
                      alveolus is a large, irregular, interconnected space, a
                      droplet a small convex disc
  tissue strands      the distance transform of tissue to the nearest white:
                      the fraction of tissue within 2, 4, 8 px of white and
                      its mean / p50 / p90. Alveolar septa are 1-3 cells
                      thin; hepatocyte cords between droplets are not
  nuclei              Otsu on the haematoxylin optical density (`rgb2hed`)
                      within tissue: nuclear area fraction, nuclei per mm^2
                      of tissue, mean and p90 nucleus area, share of small
                      nuclei; and a stain-relative darkness fraction. Septa
                      are packed with small nuclei; hepatocytes are not
  texture             rotation-invariant uniform LBP histograms (P = 8,
                      R = 1 and 3; monotone-grey invariant) over the tissue
                      mask, and GLCM contrast / homogeneity / correlation /
                      energy at 2 and 8 px on 32 grey levels
  quality             dark fraction (scanner background), erythrocyte
                      fraction (`detect.erythrocyte_mask`: a tile of blood),
                      grey standard deviation, tissue-mask fraction
  teacher             the manifest's v4 fat fraction, contested_of_label,
                      unanimous_of_any, any-vote and label fractions
  stain (ablation)    mean R, G, B of tissue, mean and p90 H and E, the
                      Otsu H threshold, mean saturation. NOT in the primary
                      model.

VALIDATION. Fitted on the REFINE reads only. Leave-one-slide-out over the
REFINE slides gives the out-of-fold probabilities for the AUC / average
precision, the per-batch false-positive rate and the THRESHOLD (max F1 on
the REFINE out-of-fold probabilities; the test set never touches it). A
5-fold grouped CV (`corrector.slide_folds`) is run beside it as a stability
check. The honest number is the REFERENCE set: slide-disjoint from REFINE
(`sample.py`), two reads per tile, never fitted on. REFERENCE is a tile
QUALITY label here, not a steatosis label, and it is still never admitted
to any set that trains the U-Net.

WHAT CANNOT BE MEASURED. Whether a flagged tile is lung rather than, say, a
large portal tract or a capsule, beyond what the reviewers' notes say; the
montage is for a human to check that. Whether unreviewed batches carry
non-liver tissue the reviewers never saw (the reserved R22-354 batch is not
scored here). And nothing about the quality of the liver on an unflagged
tile.
"""

from __future__ import annotations

import argparse
import json
import os

# One OpenMP thread (see corrector.py): parallelism is by process.
os.environ.setdefault("OMP_NUM_THREADS", "1")

import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np
import pandas as pd
from skimage.color import rgb2hed
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from skimage.filters import threshold_otsu

from ..features.steatosis.detect import erythrocyte_mask
from . import schema
from .apply import UNUSABLE, collapse, read_ids
from .candidates import _read_gray, _read_rgb, manifest_row
from .config import DEFAULT_ROOT, REPO
from .corrector import ROUND_DIR, SETS, read_pass, slide_folds

cv2.setNumThreads(1)

OUT = REPO / "outputs" / "hitl" / "nonliver"
FIGURE = REPO / "figures" / "nonliver_montage.png"

POSITIVE = frozenset(UNUSABLE)                       # {"nonliver", "unusable"}
NEGATIVE = frozenset({"ok", "edge", "blurry", "fold"})
ID_COLS = ("tile_id", "slide", "batch")
STAIN_PREFIX = "stain_"


@dataclass
class NonliverConfig:
    # ---- features ---------------------------------------------------------
    # Grey at or above this is "white": the loosest member of the v4 teacher
    # ensemble, so every alveolar space and every droplet the teacher could
    # have labelled is white here.
    white: int = 200
    # Tissue within this many px of white counts as a thin strand.
    thin_px: tuple = (2, 4, 8)
    # A white component at least this big is a lumen (1000 um^2 = a disc
    # ~36 um across; the corrector's `lumen_min_um2`).
    lumen_min_um2: float = 1000.0
    # Smallest white component whose shape is measured, px.
    shape_min_px: int = 100
    # Smallest haematoxylin blob that counts as a nucleus, px (12 px = 3 um^2
    # at 0.495 um/px, a fragment of a lymphocyte).
    nucleus_min_px: int = 12
    # A nucleus below this area is "small" (40 px ~ 10 um^2: a septal or
    # lymphoid nucleus, not a hepatocyte's).
    nucleus_small_px: int = 40
    # Tissue grey this far below the tissue median is "dark", stain-relative.
    dark_rel: int = 50
    # Grey below this anywhere on the tile is scanner background.
    dark_abs: int = 60
    lbp_radii: tuple = (1, 3)
    lbp_points: int = 8
    glcm_levels: int = 32
    glcm_distances: tuple = (2, 8)
    # ---- model ------------------------------------------------------------
    learning_rate: float = 0.05
    max_iter: int = 300
    max_leaf_nodes: int = 15
    min_samples_leaf: int = 20
    l2_regularization: float = 1.0
    folds: int = 5                 # the grouped-CV stability check
    loso: bool = True              # leave-one-slide-out for the OOF probabilities
    seed: int = 0
    # "none" or "balanced" (sklearn's inverse-frequency weights).
    class_weight: str = "none"
    # Which probability the model carries: "hgb", "logistic", "mean" (the
    # average of the two), or "auto" = whichever has the best max-F1 on the
    # REFINE out-of-fold probabilities. Chosen on training reads only.
    model: str = "auto"
    # Second operating point reported beside max-F1: the lowest threshold
    # whose OOF precision is at least this.
    min_precision: float = 0.9

    @classmethod
    def from_args(cls, sets: Sequence[str] | None) -> "NonliverConfig":
        cfg = cls()
        for s in sets or ():
            k, v = s.split("=", 1)
            if not hasattr(cfg, k):
                raise KeyError(f"unknown nonliver parameter {k!r}")
            cur = getattr(cfg, k)
            if isinstance(cur, bool):
                val = v.lower() in ("1", "true", "yes")
            elif isinstance(cur, tuple):
                val = tuple(type(cur[0])(x) for x in v.split(","))
            else:
                val = type(cur)(v)
            cfg = replace(cfg, **{k: val})
        return cfg


# ---------------------------------------------------------------------------
# features
# ---------------------------------------------------------------------------

def _stats(a: np.ndarray, prefix: str, qs: Sequence[int] = (50, 90)) -> dict:
    out = {f"{prefix}_mean": float(a.mean()) if a.size else float("nan")}
    for q in qs:
        out[f"{prefix}_p{q}"] = float(np.percentile(a, q)) if a.size else float("nan")
    return out


def _components(mask: np.ndarray) -> tuple[int, np.ndarray, np.ndarray]:
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return n - 1, lab, stats[1:]          # drop the background row


def tile_features(rgb: np.ndarray, tissue: np.ndarray, mpp: float = 0.4953,
                  row: dict | None = None, cfg: NonliverConfig | None = None) -> dict[str, float]:
    """One feature dict for one tile. Every value is a float; a quantity that
    is undefined on this tile (no tissue, no white, no nuclei) is NaN, which
    the gradient-boosting model takes as its own category and the logistic
    comparator imputes. See the module docstring for the groups."""
    cfg = cfg or NonliverConfig()
    H, W = rgb.shape[:2]
    um2_px = float(mpp) ** 2
    mm2_px = um2_px / 1e6
    f: dict[str, float] = {}

    grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    tm = tissue.astype(bool)
    white = (grey >= cfg.white) & tm
    strand = tm & ~white                     # "tissue" below
    n_tm, n_white, n_strand = int(tm.sum()), int(white.sum()), int(strand.sum())
    nan = float("nan")

    # ---- quality ----------------------------------------------------------
    f["tissue_frac"] = n_tm / (H * W)
    f["dark_frac"] = float((grey < cfg.dark_abs).mean())
    f["grey_std"] = float(grey.std())
    f["bright_frac"] = float(((grey >= 235) & tm).sum() / n_tm) if n_tm else nan
    rbc = erythrocyte_mask(rgb) & tm
    f["red_frac"] = float(rbc.sum() / n_tm) if n_tm else nan

    # ---- white morphology ---------------------------------------------------
    f["white_frac"] = n_white / n_tm if n_tm else nan
    lumen_px = cfg.lumen_min_um2 / um2_px
    if n_white:
        n_cc, lab, st = _components(white)
        area = st[:, cv2.CC_STAT_AREA].astype(np.float64)
        left, top = st[:, cv2.CC_STAT_LEFT], st[:, cv2.CC_STAT_TOP]
        right, bottom = left + st[:, cv2.CC_STAT_WIDTH], top + st[:, cv2.CC_STAT_HEIGHT]
        border = (left == 0) | (top == 0) | (right == W) | (bottom == H)
        f["white_n_per_mm2"] = n_cc / (n_tm * mm2_px)
        f["white_ge500_frac"] = float(area[area >= 500].sum() / n_white)
        f["white_ge2000_frac"] = float(area[area >= 2000].sum() / n_white)
        f["white_lumen_frac"] = float(area[area >= lumen_px].sum() / n_white)
        f["white_largest_frac"] = float(area.max() / n_white)
        f["white_largest_of_tissue"] = float(area.max() / n_tm)
        f["white_border_frac"] = float(area[border].sum() / n_white)
        # shape of the components worth measuring (one contour pass)
        cs, _ = cv2.findContours(white.astype(np.uint8), cv2.RETR_EXTERNAL,
                                 cv2.CHAIN_APPROX_SIMPLE)
        sol, circ, wts = [], [], []
        for c in cs:
            a = cv2.contourArea(c)
            if a < cfg.shape_min_px:
                continue
            hull = cv2.contourArea(cv2.convexHull(c))
            per = cv2.arcLength(c, True)
            sol.append(a / hull if hull > 0 else nan)
            circ.append(min(1.0, 4 * np.pi * a / (per * per)) if per > 0 else nan)
            wts.append(a)
        if wts:
            w = np.asarray(wts) / np.sum(wts)
            f["white_solidity_w"] = float(np.nansum(np.asarray(sol) * w))
            f["white_circ_w"] = float(np.nansum(np.asarray(circ) * w))
            f["white_solidity_p25"] = float(np.nanpercentile(sol, 25))
            f["white_n_shaped"] = float(len(wts))
        else:
            f["white_solidity_w"] = f["white_circ_w"] = f["white_solidity_p25"] = nan
            f["white_n_shaped"] = 0.0
        dw = cv2.distanceTransform(white.astype(np.uint8), cv2.DIST_L2, 3)[white]
        f.update(_stats(dw, "white_dist", (90,)))
        f["white_dist_max"] = float(dw.max())
    else:
        for k in ("white_n_per_mm2", "white_ge500_frac", "white_ge2000_frac", "white_lumen_frac",
                  "white_largest_frac", "white_largest_of_tissue", "white_border_frac",
                  "white_solidity_w", "white_circ_w", "white_solidity_p25"):
            f[k] = nan
        f["white_n_shaped"] = 0.0
        for k in ("white_dist_mean", "white_dist_p90", "white_dist_max"):
            f[k] = nan

    # ---- tissue strands -------------------------------------------------------
    if n_strand:
        ds = cv2.distanceTransform(strand.astype(np.uint8), cv2.DIST_L2, 3)[strand]
        for r in cfg.thin_px:
            f[f"strand_thin{r}"] = float((ds <= r).mean())
        f.update(_stats(ds, "strand_dist", (50, 90)))
    else:
        for r in cfg.thin_px:
            f[f"strand_thin{r}"] = nan
        f.update({"strand_dist_mean": nan, "strand_dist_p50": nan, "strand_dist_p90": nan})

    # ---- nuclei -----------------------------------------------------------------
    hed = rgb2hed(rgb)
    h, e = hed[..., 0], hed[..., 1]
    if n_strand >= 64:
        hs = h[strand]
        try:
            t = float(threshold_otsu(hs))
        except ValueError:          # a single grey level
            t = float(hs.mean())
        nuc = (h > t) & strand
        nuc = cv2.morphologyEx(nuc.astype(np.uint8), cv2.MORPH_OPEN,
                               np.ones((3, 3), np.uint8)).astype(bool)
        n_nuc, _, nst = _components(nuc)
        na = nst[:, cv2.CC_STAT_AREA].astype(np.float64)
        na = na[na >= cfg.nucleus_min_px]
        f["nuc_frac"] = float(nuc.sum() / n_strand)
        f["nuc_per_mm2"] = float(len(na) / (n_strand * mm2_px))
        f["nuc_area_mean"] = float(na.mean()) if na.size else nan
        f["nuc_area_p90"] = float(np.percentile(na, 90)) if na.size else nan
        f["nuc_small_frac"] = float((na < cfg.nucleus_small_px).mean()) if na.size else nan
        gs = grey[strand]
        f["dark_rel_frac"] = float((gs < np.median(gs) - cfg.dark_rel).mean())
        f[f"{STAIN_PREFIX}h_otsu"] = t
    else:
        for k in ("nuc_frac", "nuc_per_mm2", "nuc_area_mean", "nuc_area_p90", "nuc_small_frac",
                  "dark_rel_frac", f"{STAIN_PREFIX}h_otsu"):
            f[k] = nan

    # ---- texture ------------------------------------------------------------------
    for r in cfg.lbp_radii:
        lbp = local_binary_pattern(grey, cfg.lbp_points, r, method="uniform")
        nb = cfg.lbp_points + 2
        if n_tm:
            hist = np.bincount(lbp[tm].astype(np.int64), minlength=nb)[:nb] / n_tm
        else:
            hist = np.full(nb, nan)
        for i, v in enumerate(hist):
            f[f"lbp{r}_{i}"] = float(v)
    q = (grey.astype(np.int32) * cfg.glcm_levels // 256).astype(np.uint8)
    g = graycomatrix(q, list(cfg.glcm_distances), [0, np.pi / 2], levels=cfg.glcm_levels,
                     symmetric=True, normed=True)
    for prop in ("contrast", "homogeneity", "correlation", "energy"):
        v = graycoprops(g, prop).mean(axis=1)
        for d, x in zip(cfg.glcm_distances, v):
            f[f"glcm_{prop}_d{d}"] = float(x)

    # ---- stain (ablation group) ---------------------------------------------------
    if n_strand:
        for i, ch in enumerate("rgb"):
            f[f"{STAIN_PREFIX}{ch}_mean"] = float(rgb[..., i][strand].mean())
        f.update({f"{STAIN_PREFIX}{k}": v for k, v in _stats(h[strand], "h", (90,)).items()})
        f.update({f"{STAIN_PREFIX}{k}": v for k, v in _stats(e[strand], "e", (90,)).items()})
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        f[f"{STAIN_PREFIX}sat_mean"] = float(hsv[..., 1][strand].mean())
    else:
        for k in ("r_mean", "g_mean", "b_mean", "h_mean", "h_p90", "e_mean", "e_p90", "sat_mean"):
            f[f"{STAIN_PREFIX}{k}"] = nan

    # ---- teacher (manifest) ---------------------------------------------------------
    row = row or {}
    px = H * W

    def _num(k, default=nan):
        v = row.get(k, default)
        try:
            return float(v)
        except (TypeError, ValueError):
            return nan

    f["man_fat_fraction"] = _num("fat_fraction")
    f["man_contested"] = _num("contested_of_label")
    f["man_unanimous_of_any"] = _num("unanimous_of_any")
    f["man_any_frac"] = _num("any_px") / px
    f["man_label_frac"] = _num("label_px") / px
    f["man_tissue_fraction"] = _num("tissue_fraction")
    return f


_NAMES: dict = {}


def feature_names(cfg: NonliverConfig | None = None) -> list[str]:
    """The names `tile_features` produces, in order (from a dummy tile, so a
    table can be checked against the code that should have written it)."""
    cfg = cfg or NonliverConfig()
    key = json.dumps(asdict(cfg), sort_keys=True, default=str)
    if key not in _NAMES:
        rng = np.random.default_rng(0)
        rgb = np.clip(rng.normal(180, 20, (64, 64, 3)), 0, 255).astype(np.uint8)
        rgb[20:40, 20:40] = 250
        _NAMES[key] = list(tile_features(rgb, np.ones((64, 64), bool), 0.5, {"fat_fraction": 0.0}, cfg))
    return list(_NAMES[key])


def feature_columns(df: pd.DataFrame, stain: bool = False,
                    cfg: NonliverConfig | None = None) -> list[str]:
    """The model's columns: the features `tile_features` produces (never a
    label, an id, or anything merged in beside them), minus the `stain_`
    group unless asked for. Raises if the table lacks any of them."""
    names = feature_names(cfg)
    missing = [c for c in names if c not in df.columns]
    if missing:
        raise KeyError(f"feature table lacks {missing[:5]}{'...' if len(missing) > 5 else ''}; "
                       f"recompute `features` with this module's version")
    return [c for c in names if stain or not c.startswith(STAIN_PREFIX)]


# ---------------------------------------------------------------------------
# a set of tiles, in parallel
# ---------------------------------------------------------------------------

_W: dict = {}


def _feat_init(root: str, cfg: dict) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    cv2.setNumThreads(1)
    _W["root"] = Path(root)
    _W["cfg"] = NonliverConfig(**cfg)


def _feat_one(tid: str) -> dict:
    root = _W["root"]
    row = manifest_row(root, tid)
    rgb = _read_rgb(root / "images" / f"{tid}.png")
    tissue = _read_gray(root / "tissue" / f"{tid}.png") > 127
    f = tile_features(rgb, tissue, float(row["mpp"]), row, _W["cfg"])
    return {"tile_id": tid, "slide": row.get("slide"), "batch": row.get("batch"), **f}


def check_root(root: str | Path) -> Path:
    """A dataset root this module can score: manifest plus images/ and
    tissue/ masks. Refuses anything else rather than guessing a mask."""
    root = Path(root)
    for need in ("manifest.csv", "images", "tissue"):
        if not (root / need).exists():
            raise FileNotFoundError(f"{root}: no {need}; a scorable root has manifest.csv, "
                                    f"images/ and tissue/ (the exported tissue masks)")
    if not any((root / "tissue").iterdir()):
        raise FileNotFoundError(f"{root}/tissue is empty")
    return root


def compute_features(ids: Sequence[str], root: str | Path = DEFAULT_ROOT,
                     cfg: NonliverConfig | None = None, workers: int = 4,
                     verbose: bool = True) -> pd.DataFrame:
    """One row per tile, in the order given."""
    root = check_root(root)
    cfg = cfg or NonliverConfig()
    out, t0 = [], time.time()
    if workers <= 1:
        _feat_init(str(root), asdict(cfg))
        for i, tid in enumerate(ids):
            out.append(_feat_one(tid))
            if verbose and (i + 1) % 500 == 0:
                print(f"  features {i + 1}/{len(ids)}  {time.time() - t0:.0f}s", flush=True)
    else:
        with ProcessPoolExecutor(workers, initializer=_feat_init,
                                 initargs=(str(root), asdict(cfg))) as ex:
            for i, f in enumerate(ex.map(_feat_one, ids, chunksize=16)):
                out.append(f)
                if verbose and (i + 1) % 500 == 0:
                    print(f"  features {i + 1}/{len(ids)}  {time.time() - t0:.0f}s", flush=True)
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------
# targets
# ---------------------------------------------------------------------------

def tile_targets(recs: Iterable[schema.Correction], refine_ids: Iterable[str],
                 reference_ids: Iterable[str]) -> pd.DataFrame:
    """One row per reviewed tile: `set` (refine | reference), `n_reads`,
    `n_pos` (reads calling it nonliver/unusable), `y_any` (any read),
    `y_both` (every read), `quality` (the reads' calls, "|"-joined),
    `nonliver` (any read said nonliver). Reads without a quality call do not
    count; a tile with no counted read is left out."""
    refine_ids, reference_ids = set(refine_ids), set(reference_ids)
    by_tile: dict[str, list[tuple[str, str]]] = {}
    for r in collapse(recs):
        q = r.tile_calls.get("quality")
        if q is None:
            continue
        by_tile.setdefault(r.tile_id, []).append((read_pass(r.reviewer_id), q))
    rows = []
    for tid, reads in by_tile.items():
        qs = [q for _, q in reads]
        pos = [q in POSITIVE for q in qs]
        rows.append({
            "tile_id": tid,
            "set": "refine" if tid in refine_ids else "reference" if tid in reference_ids else "other",
            "n_reads": len(qs), "n_pos": int(sum(pos)),
            "y_any": int(any(pos)), "y_both": int(all(pos)),
            "nonliver": int(any(q == "nonliver" for q in qs)),
            "unusable": int(any(q == "unusable" for q in qs)),
            "quality": "|".join(f"{p}:{q}" for p, q in sorted(reads)),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------

def _hgb(cfg: NonliverConfig):
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(
        learning_rate=cfg.learning_rate, max_iter=cfg.max_iter,
        max_leaf_nodes=cfg.max_leaf_nodes, min_samples_leaf=cfg.min_samples_leaf,
        l2_regularization=cfg.l2_regularization, early_stopping=False,
        class_weight=None if cfg.class_weight == "none" else cfg.class_weight,
        random_state=cfg.seed)


class MeanModel:
    """The average of two fitted classifiers' probabilities (HGB, which takes
    NaN as a category and learns thresholds, and the logistic, which
    extrapolates linearly along a feature a rare class sits at the end of)."""

    def __init__(self, parts: list):
        self.parts = parts

    def fit(self, X, y):
        for m in self.parts:
            m.fit(X, y)
        return self

    def predict_proba(self, X):
        return np.mean([m.predict_proba(X) for m in self.parts], axis=0)


def _make(cfg: NonliverConfig, kind: str):
    if kind == "hgb":
        return _hgb(cfg)
    if kind == "logistic":
        return _logistic(cfg)
    if kind == "mean":
        return MeanModel([_hgb(cfg), _logistic(cfg)])
    raise ValueError(f"model kind {kind!r}; want hgb | logistic | mean")


def _logistic(cfg: NonliverConfig):
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=0.3, max_iter=2000, random_state=cfg.seed))


@dataclass
class NonliverModel:
    model: object
    features: list
    threshold: float
    cfg: NonliverConfig
    meta: dict = field(default_factory=dict)

    def proba(self, df: pd.DataFrame) -> np.ndarray:
        """P(the reviewers would call the tile nonliver or unusable)."""
        if not len(df):
            return np.zeros(0)
        missing = [c for c in self.features if c not in df.columns]
        if missing:
            raise KeyError(f"feature table lacks {missing[:5]}{'...' if len(missing) > 5 else ''}; "
                           f"recompute `features` with this module's version")
        return self.model.predict_proba(df[self.features].to_numpy(np.float64))[:, 1]

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str | Path) -> "NonliverModel":
        with open(path, "rb") as f:
            return _Unpickler(f).load()


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "__main__" and name in ("NonliverModel", "NonliverConfig"):
            module = __name__
        return super().find_class(module, name)


def binary_metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    from sklearn.metrics import average_precision_score, roc_auc_score
    y = np.asarray(y, int)
    p = np.asarray(p, float)
    pred = p >= threshold
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    tn = int((~pred & (y == 0)).sum())
    two = len(np.unique(y)) == 2
    return {
        "n": int(len(y)), "n_pos": int(y.sum()),
        "auc": float(roc_auc_score(y, p)) if two else float("nan"),
        "ap": float(average_precision_score(y, p)) if two else float("nan"),
        "threshold": float(threshold),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": tp / (tp + fp) if tp + fp else float("nan"),
        "recall": tp / (tp + fn) if tp + fn else float("nan"),
        "fpr": fp / (fp + tn) if fp + tn else float("nan"),
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else float("nan"),
    }


def choose_threshold(y: np.ndarray, p: np.ndarray, min_precision: float = 0.9) -> dict:
    """Operating points from one set of (out-of-fold) probabilities: the
    max-F1 threshold (`f1`, the one the model carries) and the lowest
    threshold whose precision is at least `min_precision` (`precise`)."""
    from sklearn.metrics import precision_recall_curve
    y = np.asarray(y, int)
    p = np.asarray(p, float)
    prec, rec, thr = precision_recall_curve(y, p)
    prec, rec = prec[:-1], rec[:-1]              # drop the (1, 0) sentinel
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    i = int(np.argmax(f1))
    ok = np.where(prec >= min_precision)[0]
    j = int(ok[0]) if ok.size else i
    return {"f1": float(thr[i]), "precise": float(thr[j]),
            "f1_at": {"precision": float(prec[i]), "recall": float(rec[i]), "f1": float(f1[i])},
            "precise_at": {"precision": float(prec[j]), "recall": float(rec[j]), "f1": float(f1[j])}}


def oof_proba(rows: pd.DataFrame, feats: list[str], make, groups: np.ndarray) -> np.ndarray:
    """Out-of-fold probabilities, one fit per unique group. A fold whose
    training part has a single class is scored at that class's prior."""
    X = rows[feats].to_numpy(np.float64)
    y = rows["y"].to_numpy(int)
    p = np.full(len(rows), np.nan)
    for g in np.unique(groups):
        te = groups == g
        tr = ~te
        if len(np.unique(y[tr])) < 2:
            p[te] = float(y[tr].mean())
            continue
        m = make()
        m.fit(X[tr], y[tr])
        p[te] = m.predict_proba(X[te])[:, 1]
    return p


def per_group_fpr(rows: pd.DataFrame, by: str, pcol: str, threshold: float) -> pd.DataFrame:
    """Per group: reviewed negatives, how many the filter flags, and the
    positives' recall."""
    out = []
    for g, d in rows.groupby(by, sort=True):
        neg, pos = d[d["y"] == 0], d[d["y"] == 1]
        out.append({by: g, "n": len(d), "n_neg": len(neg), "n_pos": len(pos),
                    "fp": int((neg[pcol] >= threshold).sum()),
                    "fpr": float((neg[pcol] >= threshold).mean()) if len(neg) else float("nan"),
                    "tp": int((pos[pcol] >= threshold).sum()),
                    "recall": float((pos[pcol] >= threshold).mean()) if len(pos) else float("nan")})
    return pd.DataFrame(out)


def fit_model(train: pd.DataFrame, cfg: NonliverConfig | None = None,
              test: pd.DataFrame | None = None, verbose: bool = True
              ) -> tuple[NonliverModel, pd.DataFrame, pd.DataFrame | None, dict]:
    """`train` and `test`: feature rows with `y`, `slide`, `batch`. The
    threshold and every CV number come from `train` alone; `test` is scored
    once, at the end, by the final model. Returns the model, `train` with
    OOF columns, `test` with `p` (or None) and the CV / evaluation dict."""
    cfg = cfg or NonliverConfig()
    train = train.reset_index(drop=True).copy()
    feats = feature_columns(train, cfg=cfg)
    feats_stain = feature_columns(train, stain=True, cfg=cfg)
    y = train["y"].to_numpy(int)
    slides = train["slide"].to_numpy()
    cv: dict = {"n_train": int(len(train)), "n_pos": int(y.sum()),
                "n_slides": int(len(np.unique(slides))), "features": feats,
                "features_stain_only": [c for c in feats_stain if c not in feats]}

    groups = slides if cfg.loso else slide_folds(slides, cfg.folds, cfg.seed)
    t0 = time.time()
    train["p_oof_hgb"] = oof_proba(train, feats, lambda: _hgb(cfg), groups)
    if verbose:
        print(f"  OOF hgb/robust ({'LOSO' if cfg.loso else f'{cfg.folds}-fold'}, "
              f"{len(np.unique(groups))} fits) {time.time() - t0:.0f}s", flush=True)
    train["p_oof_logit"] = oof_proba(train, feats, lambda: _logistic(cfg), groups)
    train["p_oof_mean"] = (train["p_oof_hgb"] + train["p_oof_logit"]) / 2
    train["p_oof_stain"] = oof_proba(train, feats_stain, lambda: _hgb(cfg), groups)
    kfold = slide_folds(slides, cfg.folds, cfg.seed)
    train["p_oof_kfold"] = oof_proba(train, feats, lambda: _hgb(cfg), kfold)
    train["fold"] = kfold

    # model choice and threshold: REFINE out-of-fold only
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
    cv["oof"] = {
        "selected": binary_metrics(y, train["p_oof"], t),
        "selected_precise": binary_metrics(y, train["p_oof"], op["precise"]),
        "hgb_robust": binary_metrics(y, train["p_oof_hgb"], ops["hgb"]["f1"]),
        "logistic_robust": binary_metrics(y, train["p_oof_logit"], ops["logistic"]["f1"]),
        "mean_robust": binary_metrics(y, train["p_oof_mean"], ops["mean"]["f1"]),
        "hgb_with_stain": binary_metrics(y, train["p_oof_stain"],
                                         choose_threshold(y, train["p_oof_stain"])["f1"]),
        "hgb_robust_kfold": binary_metrics(y, train["p_oof_kfold"],
                                           choose_threshold(y, train["p_oof_kfold"])["f1"]),
    }
    cv["oof_by_batch"] = per_group_fpr(train, "batch", "p_oof", t).to_dict("records")
    main_batch = train[train["y"] == 1]["batch"].mode()
    if len(main_batch):
        cv["main_batch"] = str(main_batch.iloc[0])
        rest = train[train["batch"] != cv["main_batch"]]
        cv["oof_outside_main_batch"] = binary_metrics(rest["y"], rest["p_oof"], t)
    if "quality" in train.columns:
        q = train.assign(q=train["quality"].str.split(":").str[-1])
        cv["oof_by_quality"] = per_group_fpr(q, "q", "p_oof", t).to_dict("records")

    model = _make(cfg, kind)
    model.fit(train[feats].to_numpy(np.float64), y)
    nm = NonliverModel(model=model, features=feats, threshold=t, cfg=cfg,
                       meta={"created": time.time(), "kind": kind, "n_train": int(len(train)),
                             "n_pos": int(y.sum()), "train_slides": sorted(map(str, np.unique(slides)))})

    if test is not None and len(test):
        test = test.reset_index(drop=True).copy()
        test["p"] = nm.proba(test)
        ev: dict = {"n_test": int(len(test)), "n_slides": int(test["slide"].nunique())}
        for ycol in ("y", "y_both", "nonliver", "unusable"):
            if ycol in test.columns:
                ev[ycol] = binary_metrics(test[ycol], test["p"], t)
        if "y_any" in test.columns and "y_both" in test.columns:
            a, b = test["y_any"].astype(int), test["y_both"].astype(int)
            ev["disagreement_tiles"] = int((a != b).sum())
        ev["by_batch"] = per_group_fpr(test, "batch", "p", t).to_dict("records")
        if "main_batch" in cv:
            rest = test[test["batch"] != cv["main_batch"]]
            ev["outside_main_batch"] = binary_metrics(rest["y"], rest["p"], t)
        ev["precise"] = binary_metrics(test["y"], test["p"], op["precise"])
        ev["importance"] = permutation_importance(nm, test, n_repeats=5, seed=cfg.seed)
        cv["test"] = ev
    return nm, train, test, cv


def permutation_importance(nm: NonliverModel, rows: pd.DataFrame, n_repeats: int = 5,
                           seed: int = 0, top: int = 20) -> list[dict]:
    """Drop in held-out AUC when one feature is shuffled (mean over repeats)."""
    from sklearn.metrics import roc_auc_score
    y = rows["y"].to_numpy(int)
    if len(np.unique(y)) < 2:
        return []
    X = rows[nm.features].to_numpy(np.float64)
    base = float(roc_auc_score(y, nm.model.predict_proba(X)[:, 1]))
    rng = np.random.default_rng(seed)
    drops = np.zeros((len(nm.features), n_repeats))
    for j in range(len(nm.features)):
        for r in range(n_repeats):
            Xp = X.copy()
            Xp[:, j] = rng.permutation(Xp[:, j])
            drops[j, r] = base - roc_auc_score(y, nm.model.predict_proba(Xp)[:, 1])
    mean, sd = drops.mean(axis=1), drops.std(axis=1)
    order = np.argsort(-mean)[:top]
    return [{"feature": nm.features[i], "auc_drop": float(mean[i]), "sd": float(sd[i]),
             "base_auc": base} for i in order]


# ---------------------------------------------------------------------------
# apply
# ---------------------------------------------------------------------------

def slide_summary(scores: pd.DataFrame, manifest: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per slide and per batch: tiles, flagged, and the tissue-weighted mean
    of the manifest's `fat_fraction` with and without the flagged tiles
    (`fat_all`, `fat_kept`, `delta_pp` in percentage points). The batch
    table averages the slide values (every slide one vote), as the batch
    comparisons in the teacher docs do."""
    m = manifest.set_index("id")
    s = scores.join(m[["tissue_fraction", "fat_fraction"]], on="id")
    s["w"] = s["tissue_fraction"].fillna(1.0)
    s["wf"] = s["w"] * s["fat_fraction"]
    rows = []
    for (batch, slide), d in s.groupby(["batch", "slide"], sort=True):
        k = d[~d["flagged"]]
        fat_all = d["wf"].sum() / d["w"].sum() if d["w"].sum() else float("nan")
        fat_kept = k["wf"].sum() / k["w"].sum() if k["w"].sum() else float("nan")
        rows.append({"slide": slide, "batch": batch, "n_tiles": len(d),
                     "n_flagged": int(d["flagged"].sum()),
                     "flagged_fraction": float(d["flagged"].mean()),
                     "p_mean": float(d["p_nonliver"].mean()),
                     "fat_all": float(fat_all), "fat_kept": float(fat_kept),
                     "delta_pp": float(100 * (fat_kept - fat_all))})
    slides = pd.DataFrame(rows)
    b = []
    for batch, d in slides.groupby("batch", sort=True):
        b.append({"batch": batch, "n_slides": len(d), "n_tiles": int(d["n_tiles"].sum()),
                  "n_flagged": int(d["n_flagged"].sum()),
                  "flagged_fraction": float(d["n_flagged"].sum() / d["n_tiles"].sum()),
                  "slides_with_flags": int((d["n_flagged"] > 0).sum()),
                  "fat_all_mean": float(d["fat_all"].mean()),
                  "fat_kept_mean": float(d["fat_kept"].mean()),
                  "delta_pp_mean": float(d["delta_pp"].mean()),
                  "delta_pp_min": float(d["delta_pp"].min())})   # the largest drop
    return slides, pd.DataFrame(b)


def apply_dataset(nm: NonliverModel, root: str | Path, features: pd.DataFrame | None = None,
                  workers: int = 4, threshold: float | None = None, verbose: bool = True
                  ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Score every tile of `root`'s manifest. `features` (from `features`)
    is used when it covers the manifest; otherwise features are computed."""
    root = check_root(root)
    man = pd.read_csv(root / "manifest.csv")
    ids = man["id"].tolist()
    t = nm.threshold if threshold is None else float(threshold)
    if features is not None and set(ids) <= set(features["tile_id"]):
        feats = features.set_index("tile_id").loc[ids].reset_index()
    else:
        if verbose:
            print(f"  computing features for {len(ids)} tiles", flush=True)
        feats = compute_features(ids, root, nm.cfg, workers, verbose)
    p = nm.proba(feats)
    scores = pd.DataFrame({"id": ids, "slide": man["slide"].to_numpy(),
                           "batch": man["batch"].to_numpy(),
                           "p_nonliver": np.round(p, 4), "flagged": p >= t})
    slides, batches = slide_summary(scores, man)
    return scores, slides, batches


# ---------------------------------------------------------------------------
# montage
# ---------------------------------------------------------------------------

def _thumb(root: Path, tid: str, size: int, text: str, colour=(255, 255, 255)) -> np.ndarray:
    im = cv2.imread(str(root / "images" / f"{tid}.png"), cv2.IMREAD_COLOR)
    if im is None:
        im = np.zeros((size, size, 3), np.uint8)
    im = cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA)
    cv2.rectangle(im, (0, 0), (size, 16), (0, 0, 0), -1)
    cv2.putText(im, text, (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, colour, 1, cv2.LINE_AA)
    return im


def montage(scores: pd.DataFrame, root: str | Path, out: str | Path = FIGURE,
            threshold: float | None = None, per_row: int = 8, size: int = 176,
            borderline_rows: int = 2, seed: int = 0) -> Path:
    """Rows: per batch, its highest-scoring FLAGGED tiles (fewer if fewer are
    flagged); then `borderline_rows` of tiles with p closest to the
    threshold, from every batch, for a human to judge where the cut falls."""
    root = Path(root)
    t = float(threshold if threshold is not None else scores.attrs.get("threshold", 0.5))
    rows, labels = [], []
    short = {b: (b[:10] + ".." if len(b) > 12 else b) for b in scores["batch"].unique()}
    for batch, d in scores.groupby("batch", sort=True):
        top = d[d["flagged"]].sort_values("p_nonliver", ascending=False).head(per_row)
        if not len(top):
            continue
        rows.append([_thumb(root, r.id, size, f"{short[batch]} p={r.p_nonliver:.2f}")
                     for r in top.itertuples()])
        labels.append(f"{batch}: {int(d['flagged'].sum())} flagged of {len(d)}")
    near = scores.assign(gap=(scores["p_nonliver"] - t).abs()).sort_values("gap")
    near = near.head(per_row * borderline_rows)
    for i in range(borderline_rows):
        chunk = near.iloc[i * per_row:(i + 1) * per_row]
        if not len(chunk):
            break
        rows.append([_thumb(root, r.id, size, f"{short[r.batch]} p={r.p_nonliver:.2f}",
                            (80, 220, 255)) for r in chunk.itertuples()])
        labels.append(f"borderline (|p - {t:.2f}| smallest), row {i + 1}")
    if not rows:
        raise ValueError("nothing to draw: no flagged tiles and no scores")
    margin = 22
    panels = []
    for lab, row in zip(labels, rows):
        while len(row) < per_row:
            row.append(np.zeros((size, size, 3), np.uint8))
        strip = np.hstack(row)
        head = np.full((margin, strip.shape[1], 3), 30, np.uint8)
        cv2.putText(head, lab, (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        panels.append(np.vstack([head, strip]))
    img = np.vstack(panels)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), img)
    return out


# ---------------------------------------------------------------------------
# reporting
# ---------------------------------------------------------------------------

def _m(m: dict) -> str:
    return (f"n={m['n']} pos={m['n_pos']}  AUC {m['auc']:.3f}  AP {m['ap']:.3f}  "
            f"t={m['threshold']:.3f}: P {m['precision']:.3f}  R {m['recall']:.3f}  "
            f"F1 {m['f1']:.3f}  FPR {m['fpr']:.4f}  (tp {m['tp']} fp {m['fp']} fn {m['fn']})")


def _table(rows: list[dict], cols: list[str], fmt: dict | None = None) -> str:
    fmt = fmt or {}
    out = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for r in rows:
        cells = []
        for c in cols:
            v = r.get(c, "")
            if isinstance(v, float):
                v = fmt.get(c, "{:.3f}").format(v) if v == v else "nan"
            cells.append(str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def eval_markdown(cv: dict, cfg: NonliverConfig) -> str:
    L = ["# Non-liver tile filter: fit and evaluation", "",
         f"Written by `python -m mashpath.hitl.nonliver fit` at "
         f"{time.strftime('%Y-%m-%d %H:%M')}. Labels are MODEL-REVIEWER tile quality calls "
         f"(round r1_model), positive = nonliver or unusable. Not pathologist calls.", "",
         f"Training (REFINE): {cv['n_train']} tiles, {cv['n_pos']} positive, "
         f"{cv['n_slides']} slides, {len(cv['features'])} features "
         f"(+{len(cv['features_stain_only'])} stain features in the ablation only).", "",
         "## Out-of-fold on REFINE "
         f"({'leave-one-slide-out' if cfg.loso else f'{cfg.folds}-fold grouped'})", ""]
    for k, m in cv["oof"].items():
        L.append(f"- `{k}`: {_m(m)}")
    op = cv["operating_points"]
    sel = ", ".join(f"{k} {v['f1']:.3f}" for k, v in cv.get("selection", {}).items())
    L += ["", f"Model carried: **{cv.get('selected', 'hgb')}** (config `model={cfg.model}`; "
          f"REFINE OOF max-F1 by candidate: {sel}).",
          f"Threshold carried by the model: **{cv['threshold']:.3f}** (max F1 on the REFINE "
          f"OOF probabilities; precision {op['f1_at']['precision']:.3f}, recall "
          f"{op['f1_at']['recall']:.3f}). Precision-{cfg.min_precision:.2f} point: "
          f"{op['precise']:.3f} (precision {op['precise_at']['precision']:.3f}, recall "
          f"{op['precise_at']['recall']:.3f})."]
    if "oof_outside_main_batch" in cv:
        L.append(f"OOF outside `{cv['main_batch']}` (the batch holding most positives): "
                 f"{_m(cv['oof_outside_main_batch'])}")
    L += ["",
          "### OOF by batch (reviewed negatives flagged = false positives)", "",
          _table(cv["oof_by_batch"], ["batch", "n", "n_neg", "fp", "fpr", "n_pos", "tp", "recall"],
                 {"fpr": "{:.4f}"})]
    if "oof_by_quality" in cv:
        L += ["", "### OOF by the reviewers' quality call", "",
              _table(cv["oof_by_quality"], ["q", "n", "n_neg", "fp", "fpr", "n_pos", "tp", "recall"],
                     {"fpr": "{:.4f}"})]
    if "test" in cv:
        ev = cv["test"]
        L += ["", f"## Held out: REFERENCE ({ev['n_test']} tiles, {ev['n_slides']} slides, "
              "two reads per tile, never fitted on)", ""]
        names = {"y": "y_any (either read positive; primary)", "y_both": "y_both (both reads)",
                 "nonliver": "nonliver reads only", "unusable": "unusable reads only"}
        for k, lab in names.items():
            if k in ev:
                L.append(f"- {lab}: {_m(ev[k])}")
        L.append(f"- y_any at the precision-{cfg.min_precision:.2f} threshold: {_m(ev['precise'])}")
        if "outside_main_batch" in ev:
            L.append(f"- y_any outside `{cv['main_batch']}`: {_m(ev['outside_main_batch'])}")
        L.append(f"- tiles where A and B disagree on positive: {ev.get('disagreement_tiles', 'n/a')}")
        L += ["", "### REFERENCE by batch", "",
              _table(ev["by_batch"], ["batch", "n", "n_neg", "fp", "fpr", "n_pos", "tp", "recall"],
                     {"fpr": "{:.4f}"}),
              "", "### Permutation importance on REFERENCE (AUC drop when shuffled; evaluation only)", "",
              _table(ev["importance"], ["feature", "auc_drop", "sd"], {"auc_drop": "{:.4f}", "sd": "{:.4f}"})]
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _reviewed_ids() -> list[str]:
    return read_ids(SETS / "refine.txt") + read_ids(SETS / "reference.txt")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(q):
        q.add_argument("--out", default=str(OUT), help="work dir")
        q.add_argument("--workers", type=int, default=6)
        q.add_argument("--set", action="append", default=None, metavar="KEY=VALUE",
                       help="NonliverConfig override, repeatable")

    q = sub.add_parser("features", help="tile features for a dataset root")
    common(q)
    q.add_argument("--src", default=str(DEFAULT_ROOT))
    q.add_argument("--tiles", default="all", help="all | reviewed | <id list file>")
    q.add_argument("--name", default="features")

    q = sub.add_parser("fit", help="LOSO CV on REFINE, held-out REFERENCE, model")
    common(q)
    q.add_argument("--features", default=None, help="default <out>/features.pkl")
    q.add_argument("--corrections", default=str(ROUND_DIR))

    q = sub.add_parser("apply", help="score every tile of a root")
    common(q)
    q.add_argument("--src", default=str(DEFAULT_ROOT))
    q.add_argument("--features", default=None, help="default <out>/features.pkl if it covers the root")
    q.add_argument("--model", default=None, help="default <out>/model.pkl")
    q.add_argument("--threshold", type=float, default=None)

    q = sub.add_parser("montage", help="top flagged tiles per batch, and borderline ones")
    common(q)
    q.add_argument("--src", default=str(DEFAULT_ROOT))
    q.add_argument("--scores", default=None, help="default <out>/scores.csv")
    q.add_argument("--model", default=None, help="default <out>/model.pkl (for the threshold)")
    q.add_argument("--figure", default=str(FIGURE))
    q.add_argument("--per-row", type=int, default=8)

    a = p.parse_args(argv)
    cfg = NonliverConfig.from_args(a.set)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    if a.cmd == "features":
        if a.tiles == "all":
            ids = pd.read_csv(Path(a.src) / "manifest.csv")["id"].tolist()
        elif a.tiles == "reviewed":
            ids = _reviewed_ids()
        else:
            ids = read_ids(a.tiles)
        print(f"features: {len(ids)} tiles from {a.src}, {a.workers} workers", flush=True)
        t0 = time.time()
        df = compute_features(ids, a.src, cfg, a.workers)
        path = out / f"{a.name}.pkl"
        df.to_pickle(path)
        (out / f"{a.name}.json").write_text(json.dumps(
            {"tiles": len(ids), "src": a.src, "cfg": asdict(cfg), "seconds": time.time() - t0,
             "columns": [c for c in df.columns if c not in ID_COLS], "created": time.time()}, indent=2))
        print(f"wrote {path}: {len(df)} tiles x {df.shape[1] - 3} features in {time.time() - t0:.0f}s")
        return 0

    if a.cmd == "fit":
        feats = pd.read_pickle(a.features or out / "features.pkl")
        refine_ids, reference_ids = read_ids(SETS / "refine.txt"), read_ids(SETS / "reference.txt")
        tg = tile_targets(schema.read(a.corrections), refine_ids, reference_ids)
        tg["y"] = tg["y_any"]
        have = set(feats["tile_id"])
        miss = tg[~tg["tile_id"].isin(have)]
        if len(miss):
            print(f"  warning: {len(miss)} reviewed tiles have no features; dropped", flush=True)
        rows = tg[tg["tile_id"].isin(have)].merge(feats, on="tile_id", how="left")
        train = rows[rows["set"] == "refine"]
        test = rows[rows["set"] == "reference"]
        print(f"targets: train {len(train)} ({int(train['y'].sum())} pos, "
              f"{train['slide'].nunique()} slides), test {len(test)} ({int(test['y'].sum())} pos, "
              f"{test['slide'].nunique()} slides)", flush=True)
        t0 = time.time()
        nm, train, test, cv = fit_model(train, cfg, test)
        cv["seconds"] = time.time() - t0
        cv["cfg"] = asdict(cfg)
        nm.save(out / "model.pkl")
        (out / "cv.json").write_text(json.dumps(cv, indent=2, default=str))
        (out / "eval.md").write_text(eval_markdown(cv, cfg))
        keep = ["tile_id", "set", "slide", "batch", "quality", "y", "y_both", "nonliver", "unusable"]
        parts = [train[keep + ["fold", "p_oof", "p_oof_hgb", "p_oof_logit", "p_oof_mean",
                               "p_oof_stain", "p_oof_kfold"]]]
        if test is not None:
            parts.append(test[keep + ["p"]])
        pd.concat(parts, ignore_index=True).to_csv(out / "oof.csv", index=False)
        print(f"selected {cv['selected']} (OOF F1: " +
              ", ".join(f"{k} {v['f1']:.3f}" for k, v in cv["selection"].items()) + ")")
        print("OOF selected   :", _m(cv["oof"]["selected"]))
        print("OOF hgb/robust :", _m(cv["oof"]["hgb_robust"]))
        print("OOF logistic   :", _m(cv["oof"]["logistic_robust"]))
        print("OOF mean       :", _m(cv["oof"]["mean_robust"]))
        print("OOF +stain     :", _m(cv["oof"]["hgb_with_stain"]))
        if "oof_outside_main_batch" in cv:
            print(f"OOF outside {cv['main_batch']}:", _m(cv["oof_outside_main_batch"]))
        if "test" in cv:
            print("REFERENCE y_any:", _m(cv["test"]["y"]))
            print("REFERENCE both :", _m(cv["test"]["y_both"]))
        print(f"wrote {out}/model.pkl, cv.json, eval.md, oof.csv  ({cv['seconds']:.0f}s)")
        return 0

    if a.cmd == "apply":
        nm = NonliverModel.load(a.model or out / "model.pkl")
        fpath = Path(a.features) if a.features else out / "features.pkl"
        feats = pd.read_pickle(fpath) if fpath.exists() else None
        t0 = time.time()
        scores, slides, batches = apply_dataset(nm, a.src, feats, a.workers, a.threshold)
        scores.to_csv(out / "scores.csv", index=False)
        slides.to_csv(out / "slides.csv", index=False)
        batches.to_csv(out / "batches.csv", index=False)
        t = nm.threshold if a.threshold is None else a.threshold
        # a plain id list, the form `corrector relabel --exclude` and
        # `apply.read_ids` take
        (out / "flagged.txt").write_text(
            f"# non-liver filter: p_nonliver >= {t:.4f} on {a.src}; {int(scores['flagged'].sum())} tiles\n"
            + "".join(f"{i}\n" for i in scores.loc[scores["flagged"], "id"]))
        print(f"scored {len(scores)} tiles at t={t:.3f}: {int(scores['flagged'].sum())} flagged "
              f"({100 * scores['flagged'].mean():.2f}%)  {time.time() - t0:.0f}s")
        print(batches.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        print(f"wrote {out}/scores.csv, slides.csv, batches.csv, flagged.txt")
        return 0

    if a.cmd == "montage":
        scores = pd.read_csv(a.scores or out / "scores.csv")
        t = None
        mp = Path(a.model) if a.model else out / "model.pkl"
        if mp.exists():
            t = NonliverModel.load(mp).threshold
        path = montage(scores, a.src, a.figure, t, per_row=a.per_row)
        print(f"wrote {path}")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
