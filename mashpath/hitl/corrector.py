"""The correction model: learn the reviewers' object verdict, propagate it to every tile.

    python -m mashpath.hitl.corrector features            # REFINE + REFERENCE tiles
    python -m mashpath.hitl.corrector fit                 # grouped CV, calibration, model
    python -m mashpath.hitl.corrector regions             # what the model cannot capture
    python -m mashpath.hitl.corrector relabel             # -> outputs/dataset_v5_corrected
    python -m mashpath.hitl.corrector relabel --reserved  # -> ..._reserved (R22-354)

(`mashpath.hitl.refeval` does the REFERENCE-set agreement and the accuracy of
teacher and corrector against the A/B consensus; `figures` and `report` live
there too because they need both.)

WHAT IS LEARNED. Reviewers correct the v4 label by OBJECT: every numbered
candidate (`candidates.enumerate_tile`) either keeps the teacher's call or is
flipped by an explicit verdict. A record lists only disagreements, so on a
reviewed tile EVERY candidate carries a target:

    y = 1   explicit fat_macro, or untouched and the teacher had it in the label
    y = 0   explicit vessel / clearing / artifact / nonliver / fat_micro, or
            untouched and the teacher left it out
    --      explicit unsure (dropped: not evidence either way)

The model is P(y = 1 | what is known about the candidate), fitted on the
REFINE tiles only. The teacher's own decision (class, reason, vote) is a
feature, so the model's prior IS the teacher and it flips a decision only
where the image evidence around the object outweighs it. That is the point:
1,600 reviewed tiles become a rule that can be applied to 37,650.

  * The `micro` class (10-40 um^2 specks, yellow in the kit) is NOT modelled.
    It is ~45% of all candidates, the teacher never labels it, reviewers flip
    it in well under 1% of reads, and including it would inflate every
    accuracy and AUC with free negatives. It keeps the teacher's call (out).
  * A record with `param_overrides` names ids of a DIFFERENT enumeration;
    its object verdicts are skipped for fitting (the tile still enters v5
    through `apply.refine`, which handles overrides).
  * Labels are "model-reviewed": the reviewers are Claude vision agents
    (same model family as nothing else here, but not pathologists). Nothing
    in this module calls them ground truth, and neither should a reader.

FEATURES (`candidate_features`; deterministic, a pure function of the tile
pixels, the tissue mask and the enumeration). Grouped as the reviewers'
protocol reasons (docs/HITL_REVIEWER_PROTOCOL.md: "read the rim, not the
hole"):

  candidate table   area, label area, diameter, vote fraction / max,
                    circularity, solidity, eccentricity, extent, aspect,
                    border flag and distance, the teacher's erythrocyte
                    fraction, teacher class and reason one-hot
  the hole          mean/std/p10 grey, mean RGB, H&E-deconvolved H and E
                    (skimage `rgb2hed`), fraction of grey "strands" below
                    `strand_white` (clearing has wisps crossing it), red-cell
                    fraction, core/full area
  the rim           a `rim_px` band outside the object: grey, darkness
                    relative to the tile's parenchyma, H (mean and p90 =
                    nuclei: a crescent nucleus or endothelium), E, red cells,
                    nuclear-pixel fraction
  the ring          `rim_px`..`ring_px` out: the next layer of cells --
                    grey, H, E, red cells, and how much of it is OTHER white
                    (a sinusoid network or a fused cluster)
  context           droplets and candidates within `neighbour_um`, local
                    label and white fraction, distance to the nearest large
                    lumen (teacher class vessel or >= `lumen_min_um2`) and to
                    non-tissue (capsule, tear, slide)
  tile / stain      parenchyma median grey and RGB, mean and p90 H, mean E,
                    tissue fraction, teacher fat %, candidate counts, red-cell
                    fraction. Stain-RELATIVE versions of the object features
                    (object H minus tile H, ...) so the model can transfer
                    across staining runs.

No batch identity: the reserved R22-354 batch has to go through the same
rule, and a batch one-hot would let the model learn "CCl4 -> remove" as a
label prior rather than from what the objects look like.

VALIDATION. Folds are whole SLIDES (`slide_folds`), never tiles: neighbouring
tiles share an animal, a section and a scan. Out-of-fold probabilities give
the AUC / accuracy / flip-precision table and fit the isotonic calibration;
the final model is refitted on all REFINE tiles. The honest check is the
REFERENCE set, slide-disjoint from REFINE by construction (`sample.py`) and
never fitted on: `refeval` scores the final model there against the A/B
consensus.

THE RELABEL CONTRACT (`compose`, `relabel_dataset`). Per candidate, with
calibrated p and threshold t:

    teacher in, p >= t      kept: its label pixels, its vote fraction
    teacher in, p <  t      FLIPPED OUT: the whole reference component leaves
                            the label (as an explicit non-fat verdict does in
                            `apply.reviewer_mask`)
    teacher out, p >= t     FLIPPED IN: the candidate's `core` pixels enter
                            (as an explicit fat_macro does)
    teacher out, p <  t     unchanged

CONFIDENCE. `unet.py` reads `confidence/` as the FAT VOTE FRACTION v: BCE is
weighted by certainty max(v, 1 - v), Dice by v. The corrector's calibrated p
IS a fat probability on the same scale, so where it flips a candidate the
flipped pixels get v = p (uint8 round(255 p)): a flip-out at p = 0.1 trains
as certainty 0.9 background with Dice weight 0.1; a flip-in at p = 0.62
trains as certainty 0.62 fat. Everywhere the corrector agrees with the
teacher the teacher's ensemble vote is carried byte for byte. A tile with no
flip is a pair of symlinks to the v4 files. REVIEWED (REFINE) tiles take
their actual reviewed label from `apply.refine` and its weight map
(confidence 0.5 +/- 0.5 w, as `apply.refine_dataset` writes), not the
corrector's. REFERENCE tiles are excluded from the manifest.
"""

from __future__ import annotations

import argparse
import json
import os

# One OpenMP thread for HistGradientBoosting. This machine is shared with the
# reviewer agents (load ~100 on 10 cores); measured there, the default thread
# pool made one 55k-row fit take >10 min of spin-waiting, one thread ~1 min.
# Parallelism here is by process (`--workers`), never by thread.
os.environ.setdefault("OMP_NUM_THREADS", "1")

import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
from skimage.color import rgb2hed
from skimage.morphology import disk

from ..features.steatosis.detect import erythrocyte_mask
from . import schema
from .apply import OUT_VERDICTS, UNUSABLE, _png, collapse, confidence_png, read_ids, refine
from .candidates import Tile, TileCandidates, tile_candidates
from .config import DEFAULT_ROOT, REPO, RESERVED_BATCHES, RESERVED_ROOT, HitlConfig

cv2.setNumThreads(1)

HITL = REPO / "outputs" / "hitl"
SETS = HITL / "sets"
ROUND = "r1_model"
ROUND_DIR = HITL / "rounds" / ROUND
OUT = HITL / "corrector"
V5_ROOT = REPO / "outputs" / "dataset_v5_corrected"
V5_RESERVED = REPO / "outputs" / "dataset_v5_corrected_reserved"

MODELLED_CLASSES = ("macro", "contested", "vessel", "rejected")
# `classify` reasons plus the enumeration's own; "accepted_by_vote:<r>" is
# folded to "accepted_by_vote" (the <r> is the centre setting's objection,
# which the vote overruled). Anything else maps to "other".
REASONS = ("accepted", "accepted_by_vote", "minority_vote", "part_outside_label",
           "low_circularity", "low_solidity", "elongated", "too_large",
           "erythrocytes", "lumen_fused", "lumen_flood", "endothelium",
           "interior_content", "interior_texture", "uncovered")
ID_COLS = ("tile_id", "object_id", "teacher_class", "reason")


@dataclass
class CorrectorConfig:
    # ---- features ---------------------------------------------------------
    # The rim: the band a reviewer reads for the crescent nucleus or the
    # endothelium. 3 px = 1.5 um, about the thickness of a hepatocyte's
    # cytoplasmic rim around a large droplet.
    rim_px: int = 3
    # The ring: rim_px..ring_px out, 5 um -- the next layer of cells, where a
    # vessel shows its wall and red cells and a droplet shows hepatocytes.
    ring_px: int = 10
    # Neighbourhood for droplet density, um. 50 um is ~2 hepatocytes: zonal
    # steatosis is patchy at that scale, an isolated "droplet" in a fat-free
    # field is more often a vessel profile.
    neighbour_um: float = 50.0
    # "Large lumen": teacher class vessel, or any white object at least this
    # big (1000 um^2 = a disc ~36 um across, larger than a hepatocyte).
    lumen_min_um2: float = 1000.0
    # Grey below this inside a candidate counts as a strand (the loosest
    # ensemble threshold is 200, so these are the non-white wisps that
    # fill_holes closed over -- clearing, not a droplet).
    strand_white: int = 200
    # Distances are capped here, um (one tile width), so "none on the tile"
    # is a finite, ordered value.
    distance_cap_um: float = 254.0
    # ---- model ------------------------------------------------------------
    learning_rate: float = 0.05
    max_iter: int = 400
    max_leaf_nodes: int = 31
    min_samples_leaf: int = 40
    l2_regularization: float = 1.0
    folds: int = 5
    seed: int = 0
    # Sample weight = the reviewer's trust (apply.ApplyConfig.confidence_scale
    # x weight_label_not_ok), so a "label still wrong, low confidence" record
    # counts for a third of a confident one.
    weight_by_trust: bool = True
    # ---- operating point ----------------------------------------------------
    # On the CALIBRATED probability; 0.5 is the accuracy-optimal cut for a
    # calibrated model.
    threshold: float = 0.5
    # ---- scope ---------------------------------------------------------------
    # Model the `micro` class too (10-40 um^2 objects the teacher never labels).
    # Off for the model reviewers, who flipped it in under 1% of reads; on for
    # a reader who does flip it (the first pathologist called about half of
    # them macro fat), or every one of those verdicts is thrown away.
    model_micro: bool = False

    def modelled_classes(self) -> tuple[str, ...]:
        return MODELLED_CLASSES + (("micro",) if self.model_micro else ())

    @classmethod
    def from_args(cls, sets: Sequence[str] | None) -> "CorrectorConfig":
        cfg = cls()
        for s in sets or ():
            k, v = s.split("=", 1)
            if not hasattr(cfg, k):
                raise KeyError(f"unknown corrector parameter {k!r}")
            cur = getattr(cfg, k)
            cfg = replace(cfg, **{k: (v.lower() in ("1", "true", "yes"))
                                  if isinstance(cur, bool) else type(cur)(v)})
        return cfg


# ---------------------------------------------------------------------------
# features
# ---------------------------------------------------------------------------

def _reason(r: str) -> str:
    r = r.split(":")[0]
    return r if r in REASONS else "other"


def _mean(a: np.ndarray, m: np.ndarray) -> float:
    return float(a[m].mean()) if m.any() else float("nan")


def _pct(a: np.ndarray, m: np.ndarray, q: float) -> float:
    return float(np.percentile(a[m], q)) if m.any() else float("nan")


def candidate_features(tile: Tile, tc: TileCandidates,
                       cfg: CorrectorConfig | None = None) -> pd.DataFrame:
    """One row per MODELLED candidate (class not micro). See the module
    docstring for the groups. Columns other than `ID_COLS` are numeric
    (bool as 0/1, NaN where a band is empty)."""
    cfg = cfg or CorrectorConfig()
    rgb, tissue = tile.rgb, tile.tissue.astype(bool)
    h, w = tc.shape
    mpp = float(tile.mpp)
    um2 = tc.um2_per_px
    modelled = cfg.modelled_classes()
    cands = [c for c in tc.candidates if c.teacher_class in modelled]
    if not cands:
        return pd.DataFrame(columns=list(ID_COLS))

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    hed = rgb2hed(rgb)
    H = hed[..., 0].astype(np.float32)
    E = hed[..., 1].astype(np.float32)
    ery = erythrocyte_mask(rgb)
    idmap = tc.id_map()
    white = idmap > 0

    # ---- tile: the stain of the parenchyma (tissue that is no candidate) --
    par = tissue & ~white
    if par.sum() < 100:
        par = tissue if tissue.sum() >= 100 else np.ones_like(tissue)
    t_gray = float(np.median(gray[par]))
    t_h, t_e = float(H[par].mean()), float(E[par].mean())
    t_h90 = float(np.percentile(H[par], 90))
    tile_f = {
        "tile_gray": t_gray,
        "tile_r": float(np.median(rgb[..., 0][par])),
        "tile_g": float(np.median(rgb[..., 1][par])),
        "tile_b": float(np.median(rgb[..., 2][par])),
        "tile_h": t_h, "tile_h_p90": t_h90, "tile_e": t_e,
        "tile_tissue_frac": float(tissue.mean()),
        "tile_fat_v4": tc.fat_fraction(),
        "tile_ery_frac": float(ery[tissue].mean()) if tissue.any() else 0.0,
        "tile_n_cand": len(cands),
        "tile_n_macro": sum(c.in_label for c in cands),
        "tile_n_contested": sum(c.teacher_class == "contested" for c in cands),
    }

    # ---- context maps ------------------------------------------------------
    cap = cfg.distance_cap_um
    lumens = [c for c in cands if c.teacher_class == "vessel" or c.area_um2 >= cfg.lumen_min_um2]
    lumen_mask = np.zeros((h, w), bool)
    for c in lumens:
        x0, y0, x1, y1 = c.bbox
        lumen_mask[y0:y1, x0:x1] |= c.full_crop
    lumen_ids = {c.id for c in lumens}

    def _edt_um(free: np.ndarray) -> np.ndarray | None:
        # distance (um) from each pixel to the nearest False pixel of `free`
        if free.all():
            return None
        return distance_transform_edt(free) * mpp

    d_lumen = _edt_um(~lumen_mask)
    d_nontis = _edt_um(tissue)
    integ_lab = cv2.integral(tc.label.astype(np.uint8))
    integ_white = cv2.integral(white.astype(np.uint8))
    r_px = cfg.neighbour_um / mpp
    rb = int(round(r_px))
    cent = np.array([c.centroid for c in cands], float)
    tree = cKDTree(cent)
    is_macro = np.array([c.in_label for c in cands])
    near = tree.query_ball_point(cent, r_px)
    k_rim = disk(cfg.rim_px).astype(np.uint8)
    k_ring = disk(cfg.ring_px).astype(np.uint8)
    pad = cfg.ring_px + 1

    rows = []
    for i, c in enumerate(cands):
        x0, y0, x1, y1 = c.bbox
        X0, Y0, X1, Y1 = max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad)
        full = np.zeros((Y1 - Y0, X1 - X0), np.uint8)
        full[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0] = c.full_crop
        fb = full.astype(bool)
        d1 = cv2.dilate(full, k_rim).astype(bool)
        d2 = cv2.dilate(full, k_ring).astype(bool)
        tis = tissue[Y0:Y1, X0:X1]
        other = white[Y0:Y1, X0:X1] & ~fb
        rim = d1 & ~fb & ~other & tis
        ring = d2 & ~d1 & ~other & tis
        around = d2 & ~fb
        g, hh, ee = gray[Y0:Y1, X0:X1], H[Y0:Y1, X0:X1], E[Y0:Y1, X0:X1]
        rr = rgb[Y0:Y1, X0:X1]
        ry = ery[Y0:Y1, X0:X1]
        core_n = int(c._crop("core").sum()) if c.core_crop is not None else 0
        full_n = int(c.full_crop.sum())
        cx, cy = c.centroid
        ix, iy = int(np.clip(round(cx), 0, w - 1)), int(np.clip(round(cy), 0, h - 1))

        if c.id in lumen_ids:
            own = lumen_mask.copy()
            own[y0:y1, x0:x1] &= ~c.full_crop
            dl = _edt_um(~own)
            dist_lumen = cap if dl is None else min(cap, float(dl[iy, ix]))
        else:
            dist_lumen = cap if d_lumen is None else min(cap, float(d_lumen[iy, ix]))
        dist_nontis = cap if d_nontis is None else min(cap, float(d_nontis[iy, ix]))
        bx0, by0 = max(0, ix - rb), max(0, iy - rb)
        bx1, by1 = min(w, ix + rb + 1), min(h, iy + rb + 1)
        box = (bx1 - bx0) * (by1 - by0)

        def _box(ii):
            return float(ii[by1, bx1] - ii[by0, bx1] - ii[by1, bx0] + ii[by0, bx0]) / box

        nb = [j for j in near[i] if j != i]
        o_gray = _mean(g, fb)
        rim_gray = _mean(g, rim)
        rim_h = _mean(hh, rim)
        bw, bh = x1 - x0, y1 - y0
        rows.append({
            "tile_id": tile.id, "object_id": c.id,
            "teacher_class": c.teacher_class, "reason": c.reason,
            # candidate table
            "in_label": int(c.in_label),
            "area_um2": c.area_um2, "log_area": float(np.log1p(c.area_um2)),
            "label_area_um2": c.label_area_um2,
            "label_frac": c.label_area_um2 / c.area_um2 if c.area_um2 > 0 else 0.0,
            "diameter_um": c.diameter_um, "vote_frac": c.vote_frac, "vote_max": c.vote_max,
            "circularity": c.circularity, "solidity": c.solidity,
            "eccentricity": c.eccentricity, "touches_border": int(c.touches_border),
            "erythrocyte_fraction": c.erythrocyte_fraction,
            "extent": full_n / max(1, bw * bh),
            "aspect": max(bw, bh) / max(1, min(bw, bh)),
            "core_frac": core_n / max(1, full_n),
            "border_dist_um": min(cx, cy, w - cx, h - cy) * mpp,
            # the hole
            "obj_gray": o_gray, "obj_gray_std": float(g[fb].std()) if fb.any() else float("nan"),
            "obj_gray_p10": _pct(g, fb, 10),
            "obj_r": _mean(rr[..., 0], fb), "obj_g": _mean(rr[..., 1], fb),
            "obj_b": _mean(rr[..., 2], fb),
            "obj_h": _mean(hh, fb), "obj_e": _mean(ee, fb),
            "obj_strand_frac": float((g[fb] < cfg.strand_white).mean()) if fb.any() else 0.0,
            "obj_ery_frac": float(ry[fb].mean()) if fb.any() else 0.0,
            # the rim
            "rim_gray": rim_gray, "rim_gray_std": float(g[rim].std()) if rim.any() else float("nan"),
            "rim_dark": t_gray - rim_gray, "rim_contrast": rim_gray - o_gray,
            "rim_r": _mean(rr[..., 0], rim), "rim_g": _mean(rr[..., 1], rim),
            "rim_b": _mean(rr[..., 2], rim),
            "rim_h": rim_h, "rim_h_p90": _pct(hh, rim, 90), "rim_e": _mean(ee, rim),
            "rim_ery": float(ry[rim].mean()) if rim.any() else float("nan"),
            "rim_nuc_frac": float((hh[rim] > t_h90).mean()) if rim.any() else float("nan"),
            "rim_tissue_frac": float(rim.sum()) / max(1, int((d1 & ~fb & ~other).sum())),
            # the ring
            "ring_gray": _mean(g, ring), "ring_h": _mean(hh, ring), "ring_e": _mean(ee, ring),
            "ring_ery": float(ry[ring].mean()) if ring.any() else float("nan"),
            "ring_nuc_frac": float((hh[ring] > t_h90).mean()) if ring.any() else float("nan"),
            "ring_white_frac": float(other[around].mean()) if around.any() else 0.0,
            "nontissue_adj": float((~tis[around]).mean()) if around.any() else 0.0,
            # stain-relative
            "rel_obj_h": _mean(hh, fb) - t_h, "rel_rim_h": rim_h - t_h,
            "rel_rim_e": _mean(ee, rim) - t_e, "rel_obj_gray": o_gray - t_gray,
            # context
            "n_macro_near": int(is_macro[nb].sum()) if nb else 0,
            "n_cand_near": len(nb),
            "local_label_frac": _box(integ_lab), "local_white_frac": _box(integ_white),
            "dist_lumen_um": dist_lumen, "dist_nontissue_um": dist_nontis,
            **tile_f,
        })
    df = pd.DataFrame(rows)
    for k in modelled:
        df[f"tc_{k}"] = (df["teacher_class"] == k).astype(int)
    red = df["reason"].map(_reason)
    for r in REASONS + ("other",):
        df[f"reason_{r}"] = (red == r).astype(int)
    return df


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in ID_COLS and c not in ("batch", "slide")]


# ---------------------------------------------------------------------------
# a set of tiles, in parallel
# ---------------------------------------------------------------------------

_W: dict = {}


def _feat_init(root: str, cfg: dict) -> None:
    _W["root"] = root
    _W["cfg"] = CorrectorConfig(**cfg)


def _feat_one(tid: str) -> pd.DataFrame:
    tile, tc = tile_candidates(tid, _W["root"])
    df = candidate_features(tile, tc, _W["cfg"])
    df["batch"] = tile.row.get("batch")
    df["slide"] = tile.row.get("slide")
    return df


def compute_features(ids: Sequence[str], root: str | Path = DEFAULT_ROOT,
                     cfg: CorrectorConfig | None = None, workers: int = 4,
                     verbose: bool = True) -> pd.DataFrame:
    cfg = cfg or CorrectorConfig()
    out, t0 = [], time.time()
    with ProcessPoolExecutor(workers, initializer=_feat_init,
                             initargs=(str(root), asdict(cfg))) as ex:
        for i, df in enumerate(ex.map(_feat_one, ids, chunksize=8)):
            out.append(df)
            if verbose and (i + 1) % 200 == 0:
                print(f"  features {i + 1}/{len(ids)}  {time.time() - t0:.0f}s", flush=True)
    return pd.concat([d for d in out if len(d)], ignore_index=True)


# ---------------------------------------------------------------------------
# targets
# ---------------------------------------------------------------------------

def read_round(round_dir: str | Path = ROUND_DIR) -> list[schema.Correction]:
    """Latest record per (tile, reviewer) under `round_dir`."""
    return collapse(schema.read(round_dir))


def read_pass(reviewer_id: str) -> str:
    """'refine', 'A' or 'B' from a chunk-named model reviewer id
    (model:claude-opus-5.5/reference_A_003b -> 'A'); anything else 'other'."""
    tail = reviewer_id.split("/")[-1]
    if tail.startswith("reference_A"):
        return "A"
    if tail.startswith("reference_B"):
        return "B"
    if tail.startswith("refine"):
        return "refine"
    return "other"


def record_trust(r: schema.Correction, hcfg: HitlConfig | None = None) -> float:
    a = (hcfg or HitlConfig()).apply
    t = a.confidence_scale[int(r.confidence) - 1]
    return t * (a.weight_label_not_ok if r.label_ok is False else 1.0)


def object_targets(feats: pd.DataFrame, recs: Iterable[schema.Correction]
                   ) -> tuple[pd.DataFrame, dict]:
    """One row per (record, modelled candidate): `y`, `explicit`, `verdict`,
    `reviewer_id`, `trust`, plus the feature row. Unsure dropped; records
    with overrides skipped. Returns (rows, counts)."""
    by_tile = {t: g for t, g in feats.groupby("tile_id", sort=False)}
    out, cnt = [], {"records": 0, "skipped_overrides": 0, "tiles_without_features": 0,
                    "unsure_dropped": 0, "verdicts_on_unmodelled": 0, "explicit": 0}
    for r in recs:
        cnt["records"] += 1
        if r.param_overrides:
            cnt["skipped_overrides"] += 1
            continue
        g = by_tile.get(r.tile_id)
        if g is None:
            cnt["tiles_without_features"] += 1
            continue
        verdict = {o.object_id: o.verdict for o in r.objects}
        ids = set(g["object_id"])
        cnt["verdicts_on_unmodelled"] += sum(1 for k in verdict if k not in ids)
        v = g["object_id"].map(verdict)
        y = np.where(v.isna(), g["in_label"].to_numpy(),
                     np.where(v == "fat_macro", 1, 0)).astype(float)
        y[(v == "unsure").to_numpy()] = np.nan
        d = g.copy()
        d["verdict"] = v.fillna("").to_numpy()
        d["explicit"] = v.notna().to_numpy()
        d["y"] = y
        d["reviewer_id"] = r.reviewer_id
        d["read"] = read_pass(r.reviewer_id)
        d["trust"] = record_trust(r)
        cnt["unsure_dropped"] += int(np.isnan(y).sum())
        d = d[~np.isnan(y)]
        cnt["explicit"] += int(d["explicit"].sum())
        out.append(d)
    rows = pd.concat(out, ignore_index=True) if out else pd.DataFrame()
    if len(rows):
        rows["y"] = rows["y"].astype(int)
    return rows, cnt


# ---------------------------------------------------------------------------
# the model
# ---------------------------------------------------------------------------

def slide_folds(slides: Sequence[str], k: int, seed: int = 0) -> np.ndarray:
    """Fold index per row, whole slides per fold. Slides are taken largest
    first (ties in a seeded order) and each goes to the fold with the fewest
    rows so far, so folds are balanced in rows, not just in slide count."""
    s = pd.Series(list(slides))
    size = s.value_counts()
    rng = np.random.default_rng(seed)
    order = pd.DataFrame({"slide": size.index, "n": size.to_numpy(),
                          "u": rng.random(len(size))}).sort_values(["n", "u"], ascending=[False, True])
    load = np.zeros(k, int)
    fold_of = {}
    for sl, n in zip(order["slide"], order["n"]):
        f = int(np.argmin(load))
        fold_of[sl] = f
        load[f] += n
    return s.map(fold_of).to_numpy()


def _hgb(cfg: CorrectorConfig):
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(
        learning_rate=cfg.learning_rate, max_iter=cfg.max_iter,
        max_leaf_nodes=cfg.max_leaf_nodes, min_samples_leaf=cfg.min_samples_leaf,
        l2_regularization=cfg.l2_regularization, early_stopping=False,
        random_state=cfg.seed)


@dataclass
class Corrector:
    model: object
    calibrator: object
    features: list
    cfg: CorrectorConfig
    meta: dict

    def raw(self, df: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(df[self.features].to_numpy(np.float32))[:, 1]

    def proba(self, df: pd.DataFrame) -> np.ndarray:
        """Calibrated P(reviewer would call it fat_macro)."""
        if not len(df):
            return np.zeros(0)
        return np.clip(self.calibrator.predict(self.raw(df)), 0.0, 1.0)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str | Path) -> "Corrector":
        with open(path, "rb") as f:
            return _Unpickler(f).load()


class _Unpickler(pickle.Unpickler):
    """A model saved by `python -m mashpath.hitl.corrector` names its classes
    `__main__.Corrector`; resolve those to this module wherever it is loaded."""

    def find_class(self, module, name):
        if module == "__main__" and name in ("Corrector", "CorrectorConfig"):
            module = __name__
        return super().find_class(module, name)


def object_metrics(y: np.ndarray, p: np.ndarray, teacher: np.ndarray,
                   threshold: float = 0.5) -> dict:
    """AUC / accuracy / calibration, and the numbers that matter for a
    corrector: of the decisions it flips, how many a reviewer flipped too
    (precision), and of the reviewers' flips, how many it finds (recall)."""
    from sklearn.metrics import roc_auc_score
    y, p, t = np.asarray(y, int), np.asarray(p, float), np.asarray(teacher, int)
    pred = (p >= threshold).astype(int)
    mflip, rflip = pred != t, y != t
    out = {"n": int(len(y)), "pos_rate": float(y.mean()) if len(y) else float("nan"),
           "auc": float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float("nan"),
           "acc": float((pred == y).mean()), "teacher_acc": float((t == y).mean()),
           "brier": float(np.mean((p - y) ** 2)),
           "ece": expected_calibration_error(y, p),
           "reviewer_flips": int(rflip.sum()), "model_flips": int(mflip.sum()),
           "flip_precision": float((y[mflip] == pred[mflip]).mean()) if mflip.any() else float("nan"),
           "flip_recall": float((pred[rflip] == y[rflip]).mean()) if rflip.any() else float("nan")}
    for name, tv in (("in", 0), ("out", 1)):
        m, r = mflip & (t == tv), rflip & (t == tv)
        out[f"model_flips_{name}"] = int(m.sum())
        out[f"reviewer_flips_{name}"] = int(r.sum())
        out[f"flip_precision_{name}"] = float((y[m] == pred[m]).mean()) if m.any() else float("nan")
        out[f"flip_recall_{name}"] = float((pred[r] == y[r]).mean()) if r.any() else float("nan")
    return out


def expected_calibration_error(y, p, bins: int = 10) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    if not len(y):
        return float("nan")
    idx = np.minimum((p * bins).astype(int), bins - 1)
    e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)


def fit_corrector(rows: pd.DataFrame, cfg: CorrectorConfig | None = None,
                  reference_ids: set[str] | None = None, verbose: bool = True
                  ) -> tuple[Corrector, pd.DataFrame, dict]:
    """Grouped CV over slides -> OOF probabilities -> isotonic calibration ->
    final model on everything. Returns (corrector, rows with `p_oof_raw` /
    `p_oof` / `fold`, cv summary)."""
    from sklearn.isotonic import IsotonicRegression
    cfg = cfg or CorrectorConfig()
    if reference_ids:
        bad = set(rows["tile_id"]) & set(reference_ids)
        if bad:
            raise ValueError(f"{len(bad)} REFERENCE tiles in the training rows, e.g. {sorted(bad)[0]}")
    feats = feature_columns(rows.drop(columns=["y", "verdict", "explicit", "reviewer_id",
                                               "read", "trust"], errors="ignore"))
    X = rows[feats].to_numpy(np.float32)
    y = rows["y"].to_numpy(int)
    sw = rows["trust"].to_numpy(float) if cfg.weight_by_trust else None
    fold = slide_folds(rows["slide"], cfg.folds, cfg.seed)
    oof = np.zeros(len(rows))
    for f in range(cfg.folds):
        te = fold == f
        m = _hgb(cfg)
        m.fit(X[~te], y[~te], sample_weight=None if sw is None else sw[~te])
        oof[te] = m.predict_proba(X[te])[:, 1]
        if verbose:
            print(f"  fold {f}: {te.sum()} rows, {rows.loc[te, 'slide'].nunique()} slides", flush=True)
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    iso.fit(oof, y, sample_weight=sw)
    model = _hgb(cfg)
    model.fit(X, y, sample_weight=sw)
    rows = rows.copy()
    rows["fold"] = fold
    rows["p_oof_raw"] = oof
    rows["p_oof"] = iso.predict(oof)
    t = rows["in_label"].to_numpy(int)
    summary = {
        "rows": int(len(rows)), "tiles": int(rows["tile_id"].nunique()),
        "slides": int(rows["slide"].nunique()), "features": len(feats),
        "oof_raw": object_metrics(y, oof, t, 0.5),
        # The calibration is fitted on these same OOF scores, so this row is
        # mildly optimistic on calibration; the REFERENCE numbers are clean.
        "oof_calibrated": object_metrics(y, rows["p_oof"].to_numpy(), t, cfg.threshold),
    }
    meta = {"created": time.time(), "cv": summary, "cfg": asdict(cfg),
            "train_tiles": sorted(rows["tile_id"].unique().tolist()),
            "train_slides": sorted(rows["slide"].unique().tolist())}
    return Corrector(model, iso, feats, cfg, meta), rows, summary


def per_group_metrics(rows: pd.DataFrame, by: str, pcol: str, threshold: float) -> pd.DataFrame:
    out = []
    for k, g in rows.groupby(by):
        m = object_metrics(g["y"], g[pcol], g["in_label"], threshold)
        m[by] = k
        out.append(m)
    return pd.DataFrame(out)


def importance(cor: Corrector, rows: pd.DataFrame, n_repeats: int = 1,
               max_rows: int = 6000) -> pd.DataFrame:
    """Permutation importance (AUC drop) of the fitted model on a random
    subsample of its own rows -- which features it USES, not a
    claim about held-out value."""
    from sklearn.inspection import permutation_importance
    s = rows.sample(min(max_rows, len(rows)), random_state=0)
    r = permutation_importance(cor.model, s[cor.features].to_numpy(np.float32),
                               s["y"].to_numpy(int), scoring="roc_auc",
                               n_repeats=n_repeats, random_state=0, n_jobs=1)
    return pd.DataFrame({"feature": cor.features, "auc_drop": r.importances_mean,
                         "std": r.importances_std}).sort_values("auc_drop", ascending=False)


# ---------------------------------------------------------------------------
# applying it
# ---------------------------------------------------------------------------

def compose(tc: TileCandidates, p_by_id: dict[int, float], threshold: float,
            threshold_out: float | None = None
            ) -> tuple[np.ndarray, np.ndarray, list[tuple[int, str, float]]]:
    """(label bool, confidence uint8, flips) for one tile under the corrector.

    Confidence starts as the teacher's exported vote, `uint8(votes / n * 255)`
    exactly as `relabel.py` casts it, and only a flipped candidate's pixels
    are rewritten, to round(255 p). Flip-outs are applied before flip-ins;
    candidates' full regions are disjoint, so the order cannot matter for
    the label, only for readability."""
    t_out = threshold if threshold_out is None else threshold_out
    label = tc.label.copy()
    conf = (tc.confidence * 255).astype(np.uint8)
    ids = tc.by_id()
    flips = []
    for oid, p in sorted(p_by_id.items()):
        c = ids[oid]
        if c.in_label and p < t_out:
            x0, y0, x1, y1 = c.bbox
            label[y0:y1, x0:x1] &= ~c.full_crop
            conf[y0:y1, x0:x1][c.full_crop] = np.uint8(round(255 * p))
            flips.append((oid, "out", float(p)))
    for oid, p in sorted(p_by_id.items()):
        c = ids[oid]
        if not c.in_label and p >= threshold:
            x0, y0, x1, y1 = c.bbox
            core = c._crop("core")
            label[y0:y1, x0:x1] |= core
            conf[y0:y1, x0:x1][core] = np.uint8(round(255 * p))
            flips.append((oid, "in", float(p)))
    return label, conf, flips


def predict_tile(cor: Corrector, tile: Tile, tc: TileCandidates) -> dict[int, float]:
    df = candidate_features(tile, tc, cor.cfg)
    if not len(df):
        return {}
    return dict(zip(df["object_id"].astype(int), cor.proba(df)))


def corrected_mask(cor: Corrector, tile: Tile, tc: TileCandidates,
                   threshold: float | None = None) -> np.ndarray:
    t = cor.cfg.threshold if threshold is None else threshold
    return compose(tc, predict_tile(cor, tile, tc), t)[0]


def _sha(path: str | Path) -> str:
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def _relabel_init(model_path: str, src: str, out: str, recs_by_tile: dict,
                  threshold: float) -> None:
    _W["cor"] = Corrector.load(model_path)
    _W["src"], _W["out"] = Path(src), Path(out)
    _W["recs"] = recs_by_tile
    _W["thr"] = threshold


def _link_or_write(path: Path, target: Path | None, arr: np.ndarray | None) -> None:
    if path.is_symlink() or path.exists():
        path.unlink()
    if target is not None:
        os.symlink(target.resolve(), path)
    else:
        _png(path, arr)


def _relabel_one(tid: str) -> dict:
    src, out, cor, thr = _W["src"], _W["out"], _W["cor"], _W["thr"]
    thr, thr_out = thr if isinstance(thr, tuple) else (thr, None)
    tile, tc = tile_candidates(tid, src)
    lab_p, conf_p = out / "labels" / f"{tid}.png", out / "confidence" / f"{tid}.png"
    p = predict_tile(cor, tile, tc)
    label, conf, flips = compose(tc, p, thr, thr_out)
    row = {"id": tid, "fat_fraction_v4": tc.fat_fraction(),
           "n_flipped_in": sum(f[1] == "in" for f in flips),
           "n_flipped_out": sum(f[1] == "out" for f in flips),
           "reviewed": False, "unusable": False}
    recs = _W["recs"].get(tid)
    if recs:
        mask, w, info = refine(tid, recs, src, tile=tile, teacher=tc)
        row["reviewed"] = True
        row["unusable"] = bool(info["unusable"])
        if row["unusable"]:
            for pth in (lab_p, conf_p):
                if pth.is_symlink() or pth.exists():
                    pth.unlink()
            row.update(fat_fraction=tc.fat_fraction(mask.astype(bool)), label_px=int(mask.sum()))
            return {"row": row, "flips": []}
        _link_or_write(lab_p, None, mask.astype(np.uint8) * 255)
        _link_or_write(conf_p, None, confidence_png(mask, w))
        _link_or_write(out / "weights" / f"{tid}.png", None, np.round(w * 255).astype(np.uint8))
        # On a reviewed tile the flip counts are the REVIEWERS' (summed over
        # reads); what the corrector would have done is kept beside them.
        row["corrector_flips_in"], row["corrector_flips_out"] = row["n_flipped_in"], row["n_flipped_out"]
        row["n_flipped_in"] = int(sum(f["in"] for f in info["flips"]))
        row["n_flipped_out"] = int(sum(f["out"] for f in info["flips"]))
        label = mask.astype(bool)
    elif flips:
        _link_or_write(lab_p, None, label.astype(np.uint8) * 255)
        _link_or_write(conf_p, None, conf)
    else:
        _link_or_write(lab_p, src / "labels" / f"{tid}.png", None)
        _link_or_write(conf_p, src / "confidence" / f"{tid}.png", None)
    row.update(fat_fraction=tc.fat_fraction(label), label_px=int(label.sum()))
    ids = tc.by_id()
    fl = [{"tile_id": tid, "object_id": oid, "direction": d, "p": pp,
           "teacher_class": ids[oid].teacher_class, "reason": ids[oid].reason,
           "area_um2": ids[oid].area_um2, "reviewed_tile": row["reviewed"]}
          for oid, d, pp in flips]
    return {"row": row, "flips": fl}


def relabel_dataset(model_path: str | Path, out_dir: str | Path,
                    src: str | Path = DEFAULT_ROOT,
                    corrections: str | Path | None = ROUND_DIR,
                    exclude: Iterable[str | Path] = (SETS / "reference.txt",),
                    workers: int = 4, threshold: float | None = None,
                    limit: int | None = None, force: bool = False,
                    resume: bool = False,
                    reserved: bool = False, verbose: bool = True,
                    threshold_out: float | None = None) -> dict:
    """Write the corrected dataset. See the module docstring for the contract.

    `exclude`: id lists never to put in the manifest (REFERENCE by default).
    `corrections`: reviewed tiles take `apply.refine` over these records
    (pass None for the reserved set, which is never reviewed). `reserved`
    must be set to build from a source holding a reserved batch, and then no
    correction may be passed."""
    src, out = Path(src), Path(out_dir)
    cor = Corrector.load(model_path)
    thr = cor.cfg.threshold if threshold is None else float(threshold)
    # A separate flip-out cut-off: adding fat can be made stricter than
    # removing it (a flip-in operating point set on the negative control).
    if threshold_out is not None and float(threshold_out) != thr:
        thr = (thr, float(threshold_out))
    man = pd.read_csv(src / "manifest.csv")
    has_reserved = bool(man["batch"].isin(RESERVED_BATCHES).any())
    if has_reserved and not reserved:
        raise ValueError(f"{src} holds a reserved batch; pass reserved=True to relabel it "
                         "(evaluation only, never trained on)")
    if reserved and corrections is not None:
        raise ValueError("the reserved set is never reviewed: corrections must be None")
    excluded: dict[str, str] = {}
    for pth in exclude:
        for i in read_ids(pth):
            excluded[i] = f"excluded:{Path(pth).name}"
    recs_by_tile: dict[str, list] = {}
    if corrections is not None:
        for r in collapse(schema.read(corrections)):
            if r.tile_id not in excluded:
                recs_by_tile.setdefault(r.tile_id, []).append(r)
    unknown = set(recs_by_tile) - set(man["id"])
    if unknown:
        raise KeyError(f"{len(unknown)} corrected tiles not in {src}, e.g. {sorted(unknown)[0]}")
    ids = [i for i in man["id"] if i not in excluded]
    if limit:
        ids = ids[:limit]
    if out.exists() and (out / "manifest.csv").exists() and not (force or resume):
        raise FileExistsError(f"{out} exists; pass --force to overwrite")
    for sub in ("labels", "confidence", "weights"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    for sub in ("images", "tissue"):
        if not (out / sub).exists():
            os.symlink((src / sub).resolve(), out / sub)
    # A tile that was excluded by an earlier, differently-configured run
    # must not survive on disk under labels/.
    for tid in excluded:
        for sub in ("labels", "confidence", "weights"):
            pth = out / sub / f"{tid}.png"
            if pth.is_symlink() or pth.exists():
                pth.unlink()

    # Journal: one JSON line per finished tile, so a run killed part-way
    # (a laptop that sleeps or runs out of battery) resumes where it stopped
    # instead of redoing hours of enumeration. Same model + threshold only.
    journal = out / "_relabel_journal.jsonl"
    key = {"model_sha": _sha(model_path), "threshold": thr}
    rows, flips = [], []
    if journal.exists() and resume:
        with journal.open() as f:
            head = json.loads(f.readline() or "{}")
            if head.get("key") == key:
                for line in f:
                    try:
                        res = json.loads(line)
                    except json.JSONDecodeError:
                        break                      # a line cut by the kill
                    rows.append(res["row"])
                    flips.extend(res["flips"])
        if verbose:
            print(f"  resume: {len(rows)} tiles from the journal", flush=True)
    done = {r["id"] for r in rows}
    if not rows:
        journal.write_text(json.dumps({"key": key}) + "\n")
    todo = [i for i in ids if i not in done]
    t0 = time.time()
    with ProcessPoolExecutor(workers, initializer=_relabel_init,
                             initargs=(str(model_path), str(src), str(out),
                                       recs_by_tile, thr)) as ex, journal.open("a") as jf:
        for i, res in enumerate(ex.map(_relabel_one, todo, chunksize=16)):
            rows.append(res["row"])
            flips.extend(res["flips"])
            jf.write(json.dumps(res, default=float) + "\n")
            jf.flush()
            if verbose and (i + 1) % 1000 == 0:
                el = time.time() - t0
                print(f"  relabel {len(done) + i + 1}/{len(ids)}  {el:.0f}s  "
                      f"(~{el / (i + 1) * (len(todo) - i - 1) / 60:.0f} min left)", flush=True)
    res = pd.DataFrame(rows)
    unusable = set(res.loc[res["unusable"], "id"])
    for tid in unusable:
        excluded[tid] = "unusable"
    keep = man[man["id"].isin(set(res["id"]) - unusable)].copy()
    keep = keep.drop(columns=["fat_fraction_v4"], errors="ignore")
    keep = keep.merge(res.drop(columns=["unusable"]).rename(
        columns={"fat_fraction": "_ff", "label_px": "_lp"}), on="id", how="left")
    keep["fat_fraction"] = keep["_ff"].round(6)
    keep["label_px"] = keep["_lp"].astype(int)
    keep["fat_fraction_v4"] = keep["fat_fraction_v4"].round(6)
    keep = keep.drop(columns=["_ff", "_lp"])
    keep.to_csv(out / "manifest.csv", index=False)
    ex_df = man[man["id"].isin(excluded)].copy()
    ex_df["excluded_because"] = ex_df["id"].map(excluded)
    ex_df.to_csv(out / "manifest_excluded.csv", index=False)
    fl = pd.DataFrame(flips)
    fl.to_csv(out / "flips.csv", index=False)
    prov = {"src": str(src), "model": str(model_path), "model_meta": {
                k: v for k, v in cor.meta.items() if k not in ("train_tiles", "train_slides")},
            "threshold": thr, "corrections": str(corrections) if corrections else None,
            "exclude": [str(p) for p in exclude], "tiles_out": int(len(keep)),
            "tiles_reviewed": int(keep["reviewed"].sum()),
            "tiles_excluded": len(excluded), "tiles_unusable": len(unusable),
            "tiles_changed_by_corrector": int(((keep["n_flipped_in"] + keep["n_flipped_out"]) > 0)
                                              [~keep["reviewed"]].sum()),
            "flips_in": int((fl["direction"] == "in").sum()) if len(fl) else 0,
            "flips_out": int((fl["direction"] == "out").sum()) if len(fl) else 0,
            "confidence_encoding": "teacher vote fraction where the corrector agrees; "
                                   "round(255*p_calibrated) on flipped candidates' pixels; "
                                   "reviewed tiles 0.5 +/- 0.5 w (apply.confidence_png)",
            "seconds": round(time.time() - t0, 1), "created": time.time(),
            "teacher_relabel": json.loads((src / "relabel.json").read_text())
            if (src / "relabel.json").exists() else None}
    (out / "corrector.json").write_text(json.dumps(prov, indent=2, default=str))
    return prov


# ---------------------------------------------------------------------------
# what object flips cannot capture: regions
# ---------------------------------------------------------------------------

def _regions_one(args) -> list[dict]:
    from .apply import reviewer_mask
    tid, root, recs = args
    tile, tc = tile_candidates(tid, root)
    out = []
    for r in recs:
        full = reviewer_mask(tile, tc, r, root)["mask"]
        r0 = schema.Correction.from_dict({**json.loads(r.to_json()), "regions": []})
        obj = reviewer_mask(tile, tc, r0, root)["mask"]
        t = tc.label
        out.append({"tile_id": tid, "reviewer_id": r.reviewer_id, "read": read_pass(r.reviewer_id),
                    "n_regions": len(r.regions), "overrides": bool(r.param_overrides),
                    "obj_added_px": int((obj & ~t).sum()), "obj_removed_px": int((t & ~obj).sum()),
                    "region_added_px": int((full & ~obj).sum()),
                    "region_removed_px": int((obj & ~full).sum()),
                    "teacher_px": int(t.sum()), "final_px": int(full.sum())})
    return out


def region_share(recs: list[schema.Correction], root: str | Path = DEFAULT_ROOT,
                 workers: int = 4) -> pd.DataFrame:
    """Per record: pixels changed by object verdicts vs by painted regions.
    Region pixels are what the corrector cannot propagate (no candidate to
    attach a verdict to). Records with overrides count all their change as
    object change of THEIR enumeration -- they are a handful."""
    by: dict[str, list] = {}
    for r in recs:
        by.setdefault(r.tile_id, []).append(r)
    jobs = [(t, str(root), rs) for t, rs in sorted(by.items())]
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(_regions_one, jobs, chunksize=8))
    return pd.DataFrame([x for r in res for x in r])


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _set_ids(name: str) -> list[str]:
    if name == "refine":
        return read_ids(SETS / "refine.txt")
    if name == "reference":
        return read_ids(SETS / "reference.txt")
    if name == "both":
        return read_ids(SETS / "refine.txt") + read_ids(SETS / "reference.txt")
    return read_ids(name)


def _fmt(m: dict) -> str:
    return (f"n={m['n']}  AUC {m['auc']:.3f}  acc {m['acc']:.4f} (teacher {m['teacher_acc']:.4f})  "
            f"flips model {m['model_flips']} / reviewers {m['reviewer_flips']}  "
            f"flip-precision {m['flip_precision']:.3f}  flip-recall {m['flip_recall']:.3f}  "
            f"ECE {m['ece']:.3f}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(q):
        q.add_argument("--out", default=str(OUT), help="corrector work dir")
        q.add_argument("--workers", type=int, default=4)
        q.add_argument("--set", action="append", default=None, metavar="KEY=VALUE",
                       help="CorrectorConfig override, repeatable")

    q = sub.add_parser("features", help="feature table for a tile set")
    common(q)
    q.add_argument("--tiles", default="both", help="refine | reference | both | <id list>")
    q.add_argument("--src", default=str(DEFAULT_ROOT))
    q.add_argument("--name", default="features_both")

    q = sub.add_parser("fit", help="grouped CV, calibration, final model")
    common(q)
    q.add_argument("--corrections", default=str(ROUND_DIR))
    q.add_argument("--features", default=None, help="default <out>/features_both.pkl")
    q.add_argument("--train-tiles", action="append", default=None, metavar="ID_LIST",
                   help="id list(s) of reviewed tiles to fit on, repeatable; "
                        "default sets/refine.txt (REFERENCE is always refused)")

    q = sub.add_parser("regions", help="object vs region share of reviewer changes")
    common(q)
    q.add_argument("--corrections", default=str(ROUND_DIR))

    q = sub.add_parser("relabel", help="write the corrected dataset")
    common(q)
    q.add_argument("--model", default=None, help="default <out>/corrector.pkl")
    q.add_argument("--dest", default=None)
    q.add_argument("--src", default=None)
    q.add_argument("--corrections", default=str(ROUND_DIR))
    q.add_argument("--exclude", action="append", default=None)
    q.add_argument("--reserved", action="store_true",
                   help="relabel R22-354 (outputs/dataset_v4_local_reserved) instead")
    q.add_argument("--threshold", type=float, default=None)
    q.add_argument("--threshold-out", type=float, default=None,
                   help="flip-out cut-off, if different from --threshold (flip-in)")
    q.add_argument("--limit", type=int, default=None)
    q.add_argument("--force", action="store_true")
    q.add_argument("--resume", action="store_true",
                   help="continue a killed run from <dest>/_relabel_journal.jsonl")
    a = p.parse_args(argv)
    cfg = CorrectorConfig.from_args(a.set)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    if a.cmd == "features":
        ids = _set_ids(a.tiles)
        print(f"features: {len(ids)} tiles from {a.src}, {a.workers} workers", flush=True)
        df = compute_features(ids, a.src, cfg, a.workers)
        path = out / f"{a.name}.pkl"
        df.to_pickle(path)
        (out / f"{a.name}.json").write_text(json.dumps(
            {"tiles": len(ids), "rows": len(df), "src": a.src, "cfg": asdict(cfg),
             "created": time.time()}, indent=2))
        print(f"wrote {path}: {len(df)} candidates")
        return 0

    if a.cmd == "fit":
        feats = pd.read_pickle(a.features or out / "features_both.pkl")
        refine_ids: set[str] = set()
        for pth in (a.train_tiles or [SETS / "refine.txt"]):
            refine_ids |= set(read_ids(pth))
        reference_ids = set(read_ids(SETS / "reference.txt"))
        recs = [r for r in read_round(a.corrections) if r.tile_id in refine_ids]
        rows, cnt = object_targets(feats[feats["tile_id"].isin(refine_ids)], recs)
        print(f"targets: {json.dumps(cnt)}; rows {len(rows)} on {rows['tile_id'].nunique()} tiles")
        cor, rows, cv = fit_corrector(rows, cfg, reference_ids)
        print("OOF raw       :", _fmt(cv["oof_raw"]))
        print("OOF calibrated:", _fmt(cv["oof_calibrated"]))
        cor.meta["targets"] = cnt
        cor.save(out / "corrector.pkl")
        keep = ["tile_id", "object_id", "batch", "slide", "teacher_class", "reason",
                "in_label", "area_um2", "y", "explicit", "verdict", "reviewer_id",
                "trust", "fold", "p_oof_raw", "p_oof"]
        rows[keep].to_pickle(out / "oof.pkl")
        per_group_metrics(rows, "batch", "p_oof", cfg.threshold).to_csv(out / "cv_by_batch.csv", index=False)
        per_group_metrics(rows, "teacher_class", "p_oof", cfg.threshold).to_csv(
            out / "cv_by_class.csv", index=False)
        (out / "cv.json").write_text(json.dumps({**cv, "targets": cnt}, indent=2))
        imp = importance(cor, rows)
        imp.to_csv(out / "importance.csv", index=False)
        print("top features:", ", ".join(f"{r.feature} {r.auc_drop:.3f}"
                                         for r in imp.head(12).itertuples()))
        return 0

    if a.cmd == "regions":
        refine_ids = set(read_ids(SETS / "refine.txt")) | set(read_ids(SETS / "reference.txt"))
        recs = [r for r in read_round(a.corrections) if r.tile_id in refine_ids]
        df = region_share(recs, DEFAULT_ROOT, a.workers)
        df.to_csv(out / "region_share.csv", index=False)
        for name, g in df.groupby(df["read"].map(lambda r: "refine" if r == "refine" else "reference")):
            ob = g["obj_added_px"].sum() + g["obj_removed_px"].sum()
            rg = g["region_added_px"].sum() + g["region_removed_px"].sum()
            print(f"{name}: {len(g)} records, object-flip px {ob}, region px {rg} "
                  f"({rg / max(1, ob + rg):.1%} of changed px), records with regions "
                  f"{(g['n_regions'] > 0).sum()}")
        return 0

    if a.cmd == "relabel":
        model = a.model or str(out / "corrector.pkl")
        if a.reserved:
            src = a.src or str(RESERVED_ROOT)
            dest = a.dest or str(V5_RESERVED)
            prov = relabel_dataset(model, dest, src, None, a.exclude or (), a.workers,
                                   a.threshold, a.limit, a.force, a.resume, reserved=True)
        else:
            src = a.src or str(DEFAULT_ROOT)
            dest = a.dest or str(V5_ROOT)
            excl = a.exclude if a.exclude is not None else [str(SETS / "reference.txt")]
            prov = relabel_dataset(model, dest, src, a.corrections, excl, a.workers,
                                   a.threshold, a.limit, a.force, a.resume,
                                   threshold_out=a.threshold_out)
        print(json.dumps({k: v for k, v in prov.items() if k not in ("model_meta", "teacher_relabel")},
                         indent=2, default=str))
        return 0
    return 1


if __name__ == "__main__":
    # Through the package module, so a saved model names
    # `mashpath.hitl.corrector.Corrector`, not `__main__.Corrector`.
    from mashpath.hitl import corrector as _self
    sys.exit(_self.main())
