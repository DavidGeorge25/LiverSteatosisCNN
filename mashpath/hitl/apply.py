"""Corrections -> refined label, weight map, and a dataset the trainer reads.

ONE REVIEWER (`reviewer_mask`), in this order of precedence, lowest first:

  1. BASE. The teacher's label and candidate set for the tile -- or, when the
     record carries `param_overrides`, the ensemble re-run with those
     overrides (`candidates.teacher_members`), whose label and candidates
     replace the teacher's as the starting point. The record's object ids
     refer to that enumeration; that is why overrides are stored beside them.
  2. OBJECT VERDICTS flip membership, one candidate at a time:
       fat_macro  -> in. An accepted droplet keeps its label pixels; one the
                     teacher left out enters with its `core` pixels (its
                     extent at the ensemble's median threshold), so a
                     recovered droplet gets the same kind of boundary as the
                     ones the teacher kept.
       unsure     -> membership unchanged, weight lowered. An "unsure" is not
                     evidence against the teacher, and flipping on it would
                     turn every hesitation into a deletion.
       anything else (fat_micro, vessel, clearing, artifact, nonliver)
                  -> out, the whole reference component. fat_micro is out
                     because the label is macrovesicular only; the call is
                     kept in the record for the subtype analysis.
     A verdict on an id the enumeration does not have is an error, and a
     verdict whose `teacher_said` disagrees with the enumeration is a warning
     in `info` -- the cheapest available check that ids have not drifted.
  3. REGIONS, in list order, so later paint wins as it does on a canvas:
       add fat_macro    -> polygon snapped to its bright pixels (see
                           `ApplyConfig.region_snap_*`), within tissue.
       add fat_micro    -> recorded, label unchanged (macro-only label).
       remove (any cls) -> the polygon, exactly.

SEVERAL REVIEWERS (`refine`): each produces a mask as above, independently,
and the label is the per-pixel majority; an exact tie keeps the TEACHER's
pixel (not any reviewer's base under overrides). Agreement -- the fraction
of reviewers who side with the final call -- is returned per pixel. Records
are first collapsed to the latest per (tile, reviewer), across rounds.

THE WEIGHT MAP (float32, 0..1), per pixel of a reviewed tile:

  n >= 2, unanimous      weight_agreed
  n >= 2, split          weight_contested, rising linearly to weight_agreed
                         as the majority grows (2 of 3 sits a third of the
                         way up): w = c + (a - c) * (2 * agreement - 1)
  n == 1                 weight_single
  ... times the mean reviewer trust: confidence_scale[confidence - 1], and
      weight_label_not_ok for a reviewer who said the result is still wrong;
  ... capped at weight_unsure inside any object a reviewer called unsure;
  ... and weight_unusable everywhere if most reviewers called the tile
      unusable / nonliver (`refine_dataset` drops such tiles outright).

Unreviewed pixels keep the teacher's certainty, max(v, 1 - v).

THE TRAINER'S VIEW. `mashpath.train.unet` reads `labels/` and `confidence/`,
where confidence is the FAT VOTE FRACTION v: the BCE term weights a pixel by
certainty max(v, 1-v), the Dice term by v. A refined tile writes

    confidence = 0.5 + 0.5 w   on label pixels,   0.5 - 0.5 w   elsewhere

so the unchanged trainer sees certainty 0.5 + 0.5 w -- its own scale, on
which 0.5 is "no information" -- and an unreviewed tile is byte-identical to
the teacher's. The exact weight is in `weights/` for a trainer that wants it
(`load_weight` derives it for unreviewed tiles).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes
from skimage.morphology import disk

from . import schema
from .candidates import Tile, TileCandidates, load_tile, tile_candidates
from .config import (DEFAULT_ROOT, RESERVED_BATCHES, RESERVED_ROOT, REPO,
                     HitlConfig, teacher_root)

cv2.setNumThreads(1)

OUT_VERDICTS = {"fat_micro", "vessel", "clearing", "artifact", "nonliver"}
UNUSABLE = {"unusable", "nonliver"}


# ---------------------------------------------------------------------------
# one reviewer
# ---------------------------------------------------------------------------

def polygon_mask(shape: tuple[int, int], polygon: Sequence[Sequence[float]]) -> np.ndarray:
    m = np.zeros(shape, dtype=np.uint8)
    pts = np.round(np.asarray(polygon, dtype=np.float64)).astype(np.int32)
    pts[:, 0] = pts[:, 0].clip(0, shape[1] - 1)
    pts[:, 1] = pts[:, 1].clip(0, shape[0] - 1)
    cv2.fillPoly(m, [pts.reshape(-1, 1, 2)], 1)
    return m.astype(bool)


def snap_region(rgb: np.ndarray, tissue: np.ndarray, poly: np.ndarray,
                hcfg: HitlConfig) -> np.ndarray:
    """An "add" polygon, snapped to the white it was drawn around."""
    a = hcfg.apply
    poly = poly & tissue
    if a.region_snap_white <= 0 or not poly.any():
        return poly
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    m = poly & (gray >= a.region_snap_white)
    if a.region_snap_close_px > 0 and m.any():
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE,
                             disk(a.region_snap_close_px).astype(np.uint8)).astype(bool)
    m = binary_fill_holes(m) & poly
    if m.sum() < a.region_snap_min_fill * poly.sum() and a.region_snap_fallback_polygon:
        return poly
    return m


def reviewer_mask(tile: Tile, teacher: TileCandidates, corr: schema.Correction,
                  dataset_root: str | Path = DEFAULT_ROOT,
                  hcfg: HitlConfig | None = None) -> dict:
    """One reviewer's label for one tile. Returns a dict with `mask` (bool),
    `unsure` (bool), `micro_paint` (bool) and bookkeeping."""
    hcfg = hcfg or HitlConfig()
    if corr.param_overrides:
        _, base = tile_candidates(tile.id, dataset_root, dict(corr.param_overrides),
                                  hcfg, tile=tile)
    else:
        base = teacher
    shape = base.shape
    mask = base.label.copy()
    unsure = np.zeros(shape, dtype=bool)
    micro_paint = np.zeros(shape, dtype=bool)
    ids = base.by_id()
    warnings: list[str] = []
    flips = {"in": 0, "out": 0, "unsure": 0, "kept": 0}

    for ov in corr.objects:
        c = ids.get(ov.object_id)
        if c is None:
            raise KeyError(f"{tile.id} / {corr.reviewer_id}: object {ov.object_id} "
                           f"not in the enumeration ({len(ids)} candidates"
                           f"{', overrides ' + str(corr.param_overrides) if corr.param_overrides else ''})")
        if ov.teacher_said and ov.teacher_said.split(":")[0] != c.teacher_class:
            warnings.append(f"object {ov.object_id}: record says teacher_said="
                            f"{ov.teacher_said!r}, enumeration says {c.teacher_said!r}")
        x0, y0, x1, y1 = c.bbox
        if ov.verdict == "fat_macro":
            if c.in_label:
                flips["kept"] += 1
            else:
                mask[y0:y1, x0:x1] |= c._crop("core")
                flips["in"] += 1
        elif ov.verdict == "unsure":
            unsure[y0:y1, x0:x1] |= c.full_crop
            flips["unsure"] += 1
        elif ov.verdict in OUT_VERDICTS:
            if c.in_label:
                flips["out"] += 1
            else:
                flips["kept"] += 1
            mask[y0:y1, x0:x1] &= ~c.full_crop
        else:  # validate() would have refused it; belt and braces
            raise ValueError(f"verdict {ov.verdict!r}")

    for r in corr.regions:
        poly = polygon_mask(shape, r.polygon)
        if r.op == "remove":
            mask &= ~poly
        elif r.cls == "fat_macro":
            snapped = snap_region(tile.rgb, tile.tissue, poly, hcfg)
            if snapped.sum() < hcfg.apply.region_snap_min_fill * max(int(poly.sum()), 1):
                warnings.append(f"add region at ~({int(np.mean([p[0] for p in r.polygon]))}, "
                                f"{int(np.mean([p[1] for p in r.polygon]))}): only "
                                f"{int(snapped.sum())} of {int(poly.sum())} px are white -- "
                                f"is the polygon on the droplet?")
            mask |= snapped
        else:
            micro_paint |= poly & tile.tissue

    a = hcfg.apply
    trust = a.confidence_scale[int(corr.confidence) - 1]
    if corr.label_ok is False:
        trust *= a.weight_label_not_ok
    return {"mask": mask, "unsure": unsure, "micro_paint": micro_paint,
            "trust": float(trust), "flips": flips, "warnings": warnings,
            "quality": corr.tile_calls.get("quality"),
            "reviewer_id": corr.reviewer_id, "overrides": dict(corr.param_overrides)}


# ---------------------------------------------------------------------------
# several reviewers
# ---------------------------------------------------------------------------

def collapse(corrections: Iterable[schema.Correction]) -> list[schema.Correction]:
    """Latest record per (tile, reviewer), across rounds and supersessions."""
    out: dict[tuple[str, str], schema.Correction] = {}
    for c in corrections:
        k = (c.tile_id, c.reviewer_id)
        if k not in out or c.created >= out[k].created:
            out[k] = c
    return list(out.values())


def refine(tile_id: str, corrections: list[schema.Correction],
           dataset_root: str | Path = DEFAULT_ROOT,
           cfg: HitlConfig | None = None,
           tile: Tile | None = None, teacher: TileCandidates | None = None
           ) -> tuple[np.ndarray, np.ndarray, dict]:
    """(mask uint8 {0,1}, weight float32 [0,1], info) for one tile.

    `info` carries the per-pixel `agreement` (float32) and `fat_votes`
    (uint8) arrays plus JSON-able bookkeeping; `summarize(info)` drops the
    arrays. With no corrections the teacher comes back with its certainty as
    the weight."""
    hcfg = cfg or HitlConfig()
    a = hcfg.apply
    if tile is None or teacher is None:
        tile, teacher = tile_candidates(tile_id, dataset_root, None, hcfg, tile=tile)
    recs = [c for c in collapse(corrections) if c.tile_id == tile_id]
    t_label = teacher.label
    t_conf = teacher.confidence
    t_cert = np.maximum(t_conf, 1 - t_conf) * a.unreviewed_scale

    if not recs:
        info = {"tile_id": tile_id, "n_reviewers": 0, "reviewed": False,
                "agreement": np.ones(t_label.shape, np.float32),
                "fat_votes": np.zeros(t_label.shape, np.uint8)}
        info.update(_stats(teacher, t_label, t_label))
        return t_label.astype(np.uint8), t_cert.astype(np.float32), info

    for r in recs:
        r.validate()
    per = [reviewer_mask(tile, teacher, r, dataset_root, hcfg) for r in recs]
    n = len(per)
    votes = np.sum([p["mask"] for p in per], axis=0).astype(np.uint8)
    final = np.where(2 * votes > n, True, np.where(2 * votes < n, False, t_label))
    agreement = np.where(final, votes, n - votes).astype(np.float32) / n

    trust = float(np.mean([p["trust"] for p in per]))
    if n == 1:
        single = (a.weight_single_pathologist if recs[0].reviewer_kind == "pathologist"
                  else a.weight_single)
        w = np.full(t_label.shape, single, np.float32)
    else:
        lift = np.clip(2 * agreement - 1, 0, 1)
        w = (a.weight_contested + (a.weight_agreed - a.weight_contested) * lift).astype(np.float32)
    w *= trust
    unsure = np.any([p["unsure"] for p in per], axis=0)
    w[unsure] = np.minimum(w[unsure], a.weight_unsure)

    qual = [p["quality"] for p in per if p["quality"]]
    unusable = sum(q in UNUSABLE for q in qual) * 2 > n
    if unusable:
        w[:] = a.weight_unusable

    info = {
        "tile_id": tile_id, "n_reviewers": n, "reviewed": True,
        "reviewers": [p["reviewer_id"] for p in per],
        "agreement": agreement, "fat_votes": votes,
        "agreement_mean": float(agreement.mean()),
        "contested_px": int((agreement < 1).sum()),
        "unsure_px": int(unsure.sum()),
        "unusable": bool(unusable),
        "quality_calls": qual,
        "trust": round(trust, 3),
        "weight_mean": float(w.mean()),
        "flips": [p["flips"] for p in per],
        "overrides": [p["overrides"] for p in per],
        "warnings": sum((p["warnings"] for p in per), []),
        "micro_paint_px": int(np.any([p["micro_paint"] for p in per], axis=0).sum()),
    }
    info.update(_stats(teacher, t_label, final))
    return final.astype(np.uint8), w.astype(np.float32), info


def _stats(tc: TileCandidates, before: np.ndarray, after: np.ndarray) -> dict:
    return {
        "teacher_px": int(before.sum()), "label_px": int(after.sum()),
        "added_px": int((after & ~before).sum()),
        "removed_px": int((before & ~after).sum()),
        "fat_fraction_teacher": round(tc.fat_fraction(before), 6),
        "fat_fraction": round(tc.fat_fraction(after), 6),
    }


def summarize(info: dict) -> dict:
    return {k: v for k, v in info.items() if not isinstance(v, np.ndarray)}


def confidence_png(mask: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """The trainer-compatible soft label: 0.5 +/- 0.5 w, see module doc."""
    m = mask.astype(bool)
    v = np.where(m, 0.5 + 0.5 * weight, 0.5 - 0.5 * weight)
    return np.clip(np.round(v * 255), 0, 255).astype(np.uint8)


def load_weight(root: str | Path, tile_id: str) -> np.ndarray:
    """Weight map of a refined dataset: `weights/<id>.png` when the tile was
    reviewed, else the teacher's certainty from `confidence/`."""
    root = Path(root)
    p = root / "weights" / f"{tile_id}.png"
    if p.exists():
        return cv2.imread(str(p), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
    c = cv2.imread(str(root / "confidence" / f"{tile_id}.png"),
                   cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
    return np.maximum(c, 1 - c)


# ---------------------------------------------------------------------------
# a whole dataset
# ---------------------------------------------------------------------------

def read_ids(path: str | Path) -> list[str]:
    return [l.split()[0] for l in Path(path).read_text().splitlines()
            if l.strip() and not l.startswith("#")]


def _png(path: Path, a: np.ndarray) -> None:
    cv2.imwrite(str(path), np.dstack([a] * 3) if a.ndim == 2 else a)


def refine_dataset(corrections: Iterable[str | Path], out_dir: str | Path,
                   dataset_root: str | Path = DEFAULT_ROOT,
                   cfg: HitlConfig | None = None,
                   exclude: Iterable[str | Path] = (),
                   rounds: Sequence[str] | None = None,
                   force: bool = False) -> dict:
    """Write a flat dataset `mashpath.train.unet` reads unchanged.

    images/ tissue/          directory symlinks to the source, like relabel.py
    labels/ confidence/      reviewed tiles written; the rest per-file
                             symlinks to the teacher's, so byte-identical
    weights/ agreement/      reviewed tiles only (uint8 = value * 255)
    manifest.csv             source rows minus excluded, plus hitl_* columns;
                             fat_fraction is the refined one,
                             fat_fraction_teacher the source's
    manifest_excluded.csv    rows dropped and why (evaluation sets, unusable)
    refine.json              provenance

    `exclude`: id lists (one id per line) whose tiles must not appear in the
    training manifest -- the REFERENCE set above all. A correction on an
    excluded tile is dropped, not applied, and counted in refine.json.
    Reserved-batch tiles are refused outright.
    """
    hcfg = cfg or HitlConfig()
    src, out = Path(dataset_root), Path(out_dir)
    import pandas as pd
    man = pd.read_csv(src / "manifest.csv")
    if man["batch"].isin(RESERVED_BATCHES).any():
        raise ValueError(f"{src} contains a reserved batch; refuse to build a "
                         "training set from it")
    reserved_ids: set[str] = set()
    if RESERVED_ROOT.exists():
        reserved_ids = set(pd.read_csv(RESERVED_ROOT / "manifest.csv", usecols=["id"])["id"])

    excluded: dict[str, str] = {}
    for p in exclude:
        for i in read_ids(p):
            excluded[i] = f"excluded:{Path(p).name}"

    recs = list(schema.read(corrections))
    if rounds:
        recs = [r for r in recs if r.round in set(rounds)]
    bad = sorted({r.tile_id for r in recs} & reserved_ids)
    if bad:
        raise ValueError(f"{len(bad)} corrections on reserved tiles, e.g. {bad[0]}")
    by_tile: dict[str, list[schema.Correction]] = {}
    dropped = 0
    for r in recs:
        if r.tile_id in excluded:
            dropped += 1
            continue
        by_tile.setdefault(r.tile_id, []).append(r)
    unknown = sorted(set(by_tile) - set(man["id"]))
    if unknown:
        raise KeyError(f"{len(unknown)} corrected tiles not in {src}, e.g. {unknown[0]}")

    if out.exists() and any(out.iterdir()) and not force:
        raise FileExistsError(f"{out} exists; pass force=True to overwrite")
    for sub in ("labels", "confidence", "weights", "agreement"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    for sub in ("images", "tissue"):
        link = out / sub
        if not link.exists():
            os.symlink((src / sub).resolve(), link)

    rows = []
    for tid in man["id"]:
        if tid in excluded:
            continue
        lab_p, conf_p = out / "labels" / f"{tid}.png", out / "confidence" / f"{tid}.png"
        for p in (lab_p, conf_p, out / "weights" / f"{tid}.png",
                  out / "agreement" / f"{tid}.png"):
            if p.is_symlink() or p.exists():
                p.unlink()
        if tid not in by_tile:
            os.symlink((src / "labels" / f"{tid}.png").resolve(), lab_p)
            os.symlink((src / "confidence" / f"{tid}.png").resolve(), conf_p)
            continue
        mask, w, info = refine(tid, by_tile[tid], src, hcfg)
        if info["unusable"]:
            excluded[tid] = "unusable"
            continue
        _png(lab_p, mask * 255)
        _png(conf_p, confidence_png(mask, w))
        _png(out / "weights" / f"{tid}.png", np.round(w * 255).astype(np.uint8))
        _png(out / "agreement" / f"{tid}.png",
             np.round(info["agreement"] * 255).astype(np.uint8))
        s = summarize(info)
        rows.append({"id": tid, "hitl_reviewed": True,
                     "hitl_n_reviewers": s["n_reviewers"],
                     "hitl_added_px": s["added_px"], "hitl_removed_px": s["removed_px"],
                     "hitl_agreement": round(s["agreement_mean"], 4),
                     "hitl_weight_mean": round(s["weight_mean"], 4),
                     "hitl_warnings": len(s["warnings"]),
                     "fat_fraction_new": s["fat_fraction"], "label_px_new": s["label_px"]})

    for tid in list(excluded):
        if excluded[tid] == "unusable":
            for p in (out / "labels" / f"{tid}.png", out / "confidence" / f"{tid}.png"):
                if p.is_symlink() or p.exists():
                    p.unlink()
    keep = man[~man["id"].isin(excluded)].copy()
    keep["fat_fraction_teacher"] = keep["fat_fraction"]
    add = pd.DataFrame(rows, columns=["id", "hitl_reviewed", "hitl_n_reviewers",
                                      "hitl_added_px", "hitl_removed_px",
                                      "hitl_agreement", "hitl_weight_mean",
                                      "hitl_warnings", "fat_fraction_new",
                                      "label_px_new"])
    keep = keep.merge(add, on="id", how="left")
    hit = keep["hitl_reviewed"].fillna(False).astype(bool)
    keep["hitl_reviewed"] = hit
    keep["hitl_n_reviewers"] = keep["hitl_n_reviewers"].fillna(0).astype(int)
    keep.loc[hit, "fat_fraction"] = keep.loc[hit, "fat_fraction_new"]
    keep.loc[hit, "label_px"] = keep.loc[hit, "label_px_new"].astype(int)
    keep = keep.drop(columns=["fat_fraction_new", "label_px_new"])
    keep.to_csv(out / "manifest.csv", index=False)
    ex = man[man["id"].isin(excluded)].copy()
    ex["excluded_because"] = ex["id"].map(excluded)
    ex.to_csv(out / "manifest_excluded.csv", index=False)

    prov = {
        "src": str(src), "corrections": [str(p) for p in corrections] if not isinstance(corrections, (str, Path)) else [str(corrections)],
        "rounds": list(rounds) if rounds else None,
        "exclude": [str(p) for p in exclude],
        "records": len(recs), "records_on_excluded_tiles_dropped": dropped,
        "tiles_reviewed": int(hit.sum()), "tiles_out": int(len(keep)),
        "tiles_excluded": len(excluded),
        "hitl_config": hcfg.to_dict(), "created": time.time(),
        "teacher_relabel": json.loads((src / "relabel.json").read_text())
        if (src / "relabel.json").exists() else None,
    }
    (out / "refine.json").write_text(json.dumps(prov, indent=2, default=str))
    return prov


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Build a refined flat dataset from corrections.")
    p.add_argument("--corrections", action="append", required=True,
                   help="JSONL file or directory of them; repeatable")
    p.add_argument("--out", required=True)
    p.add_argument("--src", default=str(DEFAULT_ROOT))
    p.add_argument("--config", default=None, help="configs/hitl.yaml")
    p.add_argument("--exclude", action="append", default=None,
                   help="id list never to train on (default: the REFERENCE set "
                        "outputs/hitl/sets/reference.txt if it exists)")
    p.add_argument("--round", action="append", default=None)
    p.add_argument("--force", action="store_true")
    a = p.parse_args(argv)
    excl = a.exclude
    if excl is None:
        ref = REPO / "outputs" / "hitl" / "sets" / "reference.txt"
        excl = [str(ref)] if ref.exists() else []
    prov = refine_dataset(a.corrections, a.out, a.src, HitlConfig.from_yaml(a.config),
                          excl, a.round, a.force)
    print(json.dumps({k: v for k, v in prov.items() if k != "hitl_config"}, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
