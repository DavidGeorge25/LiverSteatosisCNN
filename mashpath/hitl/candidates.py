"""Every white object on a tile, numbered, with what the teacher said about it.

A reviewer -- pathologist or model -- corrects a label by talking about
OBJECTS: "12 is a vessel, 31 is fat the teacher threw away". For that to mean
anything a year from now, object 12 must be the same pixels every time the
tile is enumerated, and the set of objects the teacher accepted must add up to
the label it actually exported, pixel for pixel. Both are properties of this
module, and both are tested (`tests/test_hitl_core.py`).

WHY CANDIDATES ARE NOT SIMPLY "THE COMPONENTS". The v4 label is not one
segmentation. It is a 9-member vote (`ensemble.default_ensemble`): three white
thresholds (200 / 210 / 220) x area floors x eccentricity ceilings, and a pixel
is labelled when >= 5 members call it fat. Each threshold yields its own
component set, with different boundaries and different watershed cuts, so no
single set's components union to the label. What makes a single numbering
possible is monotonicity: the opening, the closing and `fill_holes` are all
increasing operators, so the cleaned white mask at 220 lies inside the one at
210, which lies inside the one at 200 -- and splitting moves no pixel out of
its parent. So the LOOSEST threshold's components (the *reference* set) cover
every pixel any member could vote for, and each candidate is one of them:

    full   -- the reference component (w=200 piece), every pixel of it;
    label  -- full AND the exported label; non-empty exactly when the teacher
              put any of this object in the label (teacher_class "macro");
    core   -- full AND the cleaned white mask at the ensemble's MEDIAN
              threshold; what a reviewer's "this is fat" adds for an object
              the teacher left out, so a recovered droplet gets the same kind
              of boundary as the droplets the teacher kept rather than the
              loosest member's slightly fatter one.

The union of `label` over candidates is the exported label by construction,
and `enumerate_tile` asserts it (any label pixel not covered -- which the
argument above says cannot happen -- would become its own candidate with
reason "uncovered" rather than silently vanish).

WHAT IS LEFT OUT. Reference components under `min_candidate_um2` (10 um^2)
that carry no label pixel. See `CandidateConfig` for why; they can still be
painted in with a region.

ID ORDER. Candidates are sorted by centroid (y, then x, rounded to 0.01 px so
float noise cannot reorder them) and numbered from 1. That is the reading
order of the tile, which makes ids findable by eye, and it is a pure function
of the pixels and the teacher config.

PARAMETER OVERRIDES. `overrides` re-runs the whole ensemble with detector
parameters changed for this tile only. The three axes the ensemble spreads
(`white_threshold`, `min_area_um2`, `max_eccentricity`) are SHIFTED: an
override names the new centre of the spread and every member moves by the
same amount, so the vote keeps its width. Every other key is set on all
members. An override changes the candidate set, so object ids written against
an overridden enumeration refer to THAT enumeration -- `Correction` records
the overrides beside the ids for exactly this reason.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np
from skimage.measure import label as sk_label, regionprops
from skimage.morphology import disk

from ..features.steatosis.config import FatConfig
from ..features.steatosis.detect import MACRO, MICRO, classify, extract_components
from ..features.steatosis.ensemble import EnsembleMember, default_ensemble
from .config import DEFAULT_ROOT, HitlConfig, teacher_fat_config

cv2.setNumThreads(1)

# Grid axes of `default_ensemble` that an override shifts rather than sets.
# `micro_max_area_um2` rides with `min_area_um2`, as it does in the ensemble.
SHIFTED_AXES = ("white_threshold", "min_area_um2", "max_eccentricity")

# Rejection reasons that are positive evidence of a SPACE rather than a
# droplet that failed on shape -- mapped to teacher_class "vessel".
VESSEL_REASONS = {"too_large", "erythrocytes", "lumen_fused", "lumen_flood",
                  "endothelium"}

TEACHER_CLASSES = ("macro", "contested", "micro", "vessel", "rejected")


# ---------------------------------------------------------------------------
# the ensemble, with per-tile overrides
# ---------------------------------------------------------------------------

def teacher_members(fat: FatConfig, overrides: dict | None = None
                    ) -> list[EnsembleMember]:
    """`default_ensemble(fat)`, with `overrides` applied as described in the
    module docstring. With no overrides this is exactly the v4 ensemble."""
    members = default_ensemble(fat)
    if not overrides:
        return members
    bad = [k for k in overrides if not hasattr(fat, k)]
    if bad:
        raise KeyError(f"unknown detector parameter(s) {bad}")
    centre = {a: float(np.median([getattr(m.cfg, a) for m in members]))
              for a in SHIFTED_AXES}
    out = []
    for m in members:
        c = m.cfg
        for k, v in overrides.items():
            if k in SHIFTED_AXES:
                nv = getattr(c, k) + (float(v) - centre[k])
                if k == "white_threshold":
                    nv = int(round(min(254, max(1, nv))))
                elif k == "max_eccentricity":
                    nv = float(min(1.0, max(0.0, nv)))
                else:
                    nv = float(max(0.0, nv))
                c = replace(c, **{k: nv})
                if k == "min_area_um2":
                    c = replace(c, micro_max_area_um2=nv)
            else:
                cur = getattr(c, k)
                c = replace(c, **{k: type(cur)(v) if not isinstance(cur, bool)
                                  else bool(v)})
        out.append(EnsembleMember(m.name, c))
    return out


def _centre_config(fat: FatConfig, members: Sequence[EnsembleMember]) -> FatConfig:
    """The base config moved to the members' median on the shifted axes --
    the single setting whose `classify` verdict a reason string reports."""
    med = {a: float(np.median([getattr(m.cfg, a) for m in members]))
           for a in SHIFTED_AXES}
    c = replace(members[0].cfg, white_threshold=int(med["white_threshold"]),
                min_area_um2=med["min_area_um2"],
                micro_max_area_um2=med["min_area_um2"],
                max_eccentricity=med["max_eccentricity"])
    return c


# ---------------------------------------------------------------------------
# candidates
# ---------------------------------------------------------------------------

@dataclass
class Candidate:
    """One numbered white object. Coordinates are tile px, (x, y)."""

    id: int
    bbox: tuple[int, int, int, int]          # x0, y0, x1, y1 (exclusive)
    area_um2: float                          # of the full reference component
    label_area_um2: float                    # of the part in the label
    centroid: tuple[float, float]            # (x, y)
    teacher_class: str                       # see TEACHER_CLASSES
    reason: str                              # classify() reason, or "accepted"
    vote_frac: float                         # mean member vote over `full`
    vote_max: float                          # max member vote over `full`
    circularity: float
    solidity: float
    eccentricity: float
    diameter_um: float
    touches_border: bool
    erythrocyte_fraction: float
    # Crops at `bbox`. Private in spirit: use `mask()` / `contour()`.
    full_crop: np.ndarray = field(repr=False, default=None)
    label_crop: np.ndarray = field(repr=False, default=None)
    core_crop: np.ndarray = field(repr=False, default=None)

    @property
    def in_label(self) -> bool:
        return self.teacher_class == "macro"

    def _crop(self, which: str) -> np.ndarray:
        crop = {"full": self.full_crop, "label": self.label_crop,
                "core": self.core_crop}[which]
        if crop is None or not crop.any():
            # `core` can be empty for a pale object only the loosest member
            # sees; `label` is empty for every non-macro candidate. Either way
            # the honest fallback is the object itself.
            crop = self.full_crop
        return crop

    def mask(self, shape: tuple[int, int], which: str = "full") -> np.ndarray:
        """Full-size bool mask. `which`: "full" | "label" | "core"."""
        out = np.zeros(shape, dtype=bool)
        x0, y0, x1, y1 = self.bbox
        out[y0:y1, x0:x1] = self._crop(which)
        return out

    def contour(self, which: str = "full", epsilon_px: float = 0.0
                ) -> list[list[list[int]]]:
        """Outer contour(s) in tile px, as [[[x, y], ...], ...]. A watershed
        piece is one blob, but `label`/`core` parts can be several."""
        crop = self._crop(which).astype(np.uint8)
        cs, _ = cv2.findContours(crop, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        x0, y0 = self.bbox[:2]
        out = []
        for c in cs:
            if epsilon_px > 0 and len(c) > 4:
                c = cv2.approxPolyDP(c, epsilon_px, True)
            out.append([[int(p[0][0]) + x0, int(p[0][1]) + y0] for p in c])
        return out

    def to_dict(self, contours: bool = True, epsilon_px: float = 0.75) -> dict:
        d = {
            "id": self.id, "bbox": list(self.bbox),
            "area_um2": round(self.area_um2, 1),
            "label_area_um2": round(self.label_area_um2, 1),
            "centroid": [round(self.centroid[0], 1), round(self.centroid[1], 1)],
            "teacher_class": self.teacher_class, "reason": self.reason,
            "vote_frac": round(self.vote_frac, 3), "vote_max": round(self.vote_max, 3),
            "circularity": round(self.circularity, 3),
            "solidity": round(self.solidity, 3),
            "eccentricity": round(self.eccentricity, 3),
            "diameter_um": round(self.diameter_um, 2),
            "touches_border": self.touches_border,
            "erythrocyte_fraction": round(self.erythrocyte_fraction, 4),
        }
        if contours:
            d["contour"] = self.contour("full", epsilon_px)
            if self.in_label:
                d["label_contour"] = self.contour("label", epsilon_px)
        return d

    @property
    def teacher_said(self) -> str:
        """The `ObjectVerdict.teacher_said` string for this candidate."""
        return self.teacher_class if self.teacher_class == "macro" else \
            f"{self.teacher_class}:{self.reason}"


@dataclass
class TileCandidates:
    """A tile's enumeration plus the vote it was derived from."""

    candidates: list[Candidate]
    label: np.ndarray            # bool, the teacher label (== v4 export)
    votes: np.ndarray            # uint8, members calling each pixel fat
    n_members: int
    ref_white: int               # threshold of the reference component set
    core_white: int
    um2_per_px: float
    tissue_area_um2: float
    overrides: dict = field(default_factory=dict)
    uncovered_label_px: int = 0  # label pixels outside every reference piece

    @property
    def confidence(self) -> np.ndarray:
        return self.votes.astype(np.float32) / max(1, self.n_members)

    @property
    def shape(self) -> tuple[int, int]:
        return self.label.shape

    def by_id(self) -> dict[int, Candidate]:
        return {c.id: c for c in self.candidates}

    def id_map(self) -> np.ndarray:
        """int32 image: candidate id per pixel of its FULL region, 0 elsewhere."""
        out = np.zeros(self.shape, dtype=np.int32)
        for c in self.candidates:
            x0, y0, x1, y1 = c.bbox
            out[y0:y1, x0:x1][c.full_crop] = c.id
        return out

    def macro_union(self) -> np.ndarray:
        out = np.zeros(self.shape, dtype=bool)
        for c in self.candidates:
            if c.in_label:
                x0, y0, x1, y1 = c.bbox
                out[y0:y1, x0:x1] |= c.label_crop
        return out

    def fat_fraction(self, mask: np.ndarray | None = None) -> float:
        m = self.label if mask is None else mask
        return float(m.sum()) * self.um2_per_px / self.tissue_area_um2 \
            if self.tissue_area_um2 > 0 else 0.0


def _teacher_class(in_label: bool, vote_max: float, klass: str | None,
                   reason: str | None) -> tuple[str, str]:
    """(teacher_class, reason) for one reference component.

    Order matters. Label membership first, because it is the fact. Then the
    small-object band, BEFORE the vote: the a20 members count 20-40 um^2
    objects as macro, so most small objects carry 1-3 of 9 votes, and calling
    all of them "contested" would bury the handful of genuinely split
    decisions in the macro size band under hundreds of specks.
    """
    if in_label:
        return "macro", "accepted" if klass == MACRO else f"accepted_by_vote:{reason or klass}"
    if klass == MICRO:
        return "micro", "small_white_object"
    if vote_max > 0:
        # Droplet-sized; some members called part of it fat, never enough.
        return "contested", reason or "minority_vote"
    if klass == MACRO:
        # Passes the centre setting at the loosest threshold, but no member
        # agreed at its own threshold. Rare; keep it visible.
        return "contested", "minority_vote"
    if reason in VESSEL_REASONS:
        return "vessel", reason
    return "rejected", reason or "unknown"


def _part_candidate(part: np.ndarray, x0: int, y0: int, votes: np.ndarray, n: int,
                    core_mask: np.ndarray, um2: float, mpp: float,
                    shape: tuple[int, int]) -> Candidate:
    """A candidate for the unlabelled remainder of a labelled component.
    `part` is in the parent's bbox frame; shape stats are its own."""
    r = regionprops(part.astype(np.uint8))[0]
    py0, px0, py1, px1 = r.bbox
    crop = r.image.copy()
    gy0, gx0 = y0 + py0, x0 + px0
    v = votes[gy0:gy0 + crop.shape[0], gx0:gx0 + crop.shape[1]][crop].astype(np.float32) / n
    h, w = shape
    return Candidate(
        id=0, bbox=(int(gx0), int(gy0), int(gx0 + crop.shape[1]), int(gy0 + crop.shape[0])),
        area_um2=float(r.area) * um2, label_area_um2=0.0,
        centroid=(float(x0 + r.centroid[1]), float(y0 + r.centroid[0])),
        teacher_class="contested" if v.max() > 0 else "rejected",
        reason="part_outside_label",
        vote_frac=float(v.mean()), vote_max=float(v.max()),
        circularity=float(4 * np.pi * r.area / max(r.perimeter, 1e-6) ** 2),
        solidity=float(r.solidity), eccentricity=float(r.eccentricity),
        diameter_um=float(r.equivalent_diameter_area) * float(mpp),
        touches_border=bool(gx0 == 0 or gy0 == 0 or gx0 + crop.shape[1] == w
                            or gy0 + crop.shape[0] == h),
        erythrocyte_fraction=0.0,
        full_crop=crop, label_crop=np.zeros_like(crop),
        core_crop=core_mask[gy0:gy0 + crop.shape[0], gx0:gx0 + crop.shape[1]] & crop)


def enumerate_tile(rgb: np.ndarray, tissue: np.ndarray,
                   cfg: FatConfig | None = None, mpp: float = 0.4953,
                   overrides: dict | None = None,
                   hcfg: HitlConfig | None = None,
                   agree: float = 0.5) -> TileCandidates:
    """Vote the tile exactly as `ensemble.consensus` does and number its
    white objects. `cfg` is the teacher's FatConfig (default: v4's)."""
    cfg = cfg if cfg is not None else teacher_fat_config(DEFAULT_ROOT)
    hcfg = hcfg or HitlConfig()
    tissue = tissue.astype(bool)
    um2 = float(mpp) ** 2
    members = teacher_members(cfg, overrides)
    centre = _centre_config(cfg, members)

    # ---- the vote: a line-for-line mirror of ensemble.consensus ----------
    votes = np.zeros(rgb.shape[:2], dtype=np.uint8)
    by_white: dict[int, list[EnsembleMember]] = {}
    for m in members:
        by_white.setdefault(int(m.cfg.white_threshold), []).append(m)
    csets = {}
    for white, group in by_white.items():
        cset = extract_components(rgb, tissue, replace(group[0].cfg, white_threshold=white), um2)
        csets[white] = cset
        if cset.labels.size == 0:
            continue
        lut = np.zeros(int(cset.labels.max()) + 1, dtype=np.uint8)
        for m in group:
            for c in cset.components:
                klass, _ = classify(c, m.cfg)
                if klass is None:
                    continue
                if klass == MICRO and not m.cfg.include_microvesicular:
                    continue
                if c.touches_border and m.cfg.exclude_border:
                    continue
                lut[c.label] += 1
        votes += lut[cset.labels]
    n = len(members)
    label = votes >= np.ceil(agree * n)

    whites = sorted(by_white)
    ref_white = whites[0]
    core_white = int(np.median([m.cfg.white_threshold for m in members]))
    ref = csets[ref_white]
    core_mask = (csets[core_white].labels > 0) if core_white in csets else (ref.labels > 0)
    tissue_area = float(tissue.sum()) * um2

    # ---- one candidate per reference component ---------------------------
    raw: list[Candidate] = []
    covered = np.zeros_like(label)
    labels = ref.labels
    # `Component` carries no bbox or pixels; regionprops over the same label
    # image gives both, keyed by the same label value.
    props = {r.label: r for r in regionprops(labels)}
    rim = disk(hcfg.candidates.remainder_open_px).astype(np.uint8)
    for c in ref.components:
        r = props[c.label]
        y0, x0, y1, x1 = r.bbox
        full = r.image.copy()
        lab = label[y0:y1, x0:x1] & full
        has_label = bool(lab.any())
        if not has_label and c.area_um2 < hcfg.candidates.min_candidate_um2:
            continue
        covered[y0:y1, x0:x1] |= full
        core = core_mask[y0:y1, x0:x1] & full

        # A labelled droplet can share its reference component with a
        # neighbour the label does not hold: the two merge at the loosest
        # threshold, and only one reaches 5/9 at the stricter ones. Left
        # inside the macro candidate, the neighbour would be invisible on
        # the overlay (macro is drawn by its label part) and unreachable by a
        # verdict ("fat_macro" on a macro candidate keeps its label pixels).
        # So each droplet-sized REMAINDER becomes a candidate of its own. The
        # opening is what separates a remainder from the 1-2 px rim every
        # labelled droplet carries at w=200; the rim stays with the macro
        # candidate, so removing it still removes all of it.
        if has_label:
            rem = full & ~lab
            rem_o = cv2.morphologyEx(rem.astype(np.uint8), cv2.MORPH_OPEN, rim).astype(bool)
            for rr in regionprops(sk_label(rem_o)):
                if rr.area * um2 < max(hcfg.candidates.remainder_min_um2,
                                       hcfg.candidates.min_candidate_um2):
                    continue
                seed = np.zeros_like(rem)
                ry0, rx0, ry1, rx1 = rr.bbox
                seed[ry0:ry1, rx0:rx1] = rr.image
                part = cv2.dilate(seed.astype(np.uint8), rim).astype(bool) & rem
                full = full & ~part
                raw.append(_part_candidate(part, x0, y0, votes, n, core_mask, um2,
                                           mpp, labels.shape))
        v = votes[y0:y1, x0:x1][full].astype(np.float32) / n
        klass, reason = classify(c, centre)
        tclass, treason = _teacher_class(has_label, float(v.max()), klass, reason)
        raw.append(Candidate(
            id=0, bbox=(int(x0), int(y0), int(x1), int(y1)),
            area_um2=float(full.sum()) * um2, label_area_um2=float(lab.sum()) * um2,
            centroid=(float(c.centroid_x), float(c.centroid_y)),
            teacher_class=tclass, reason=treason,
            vote_frac=float(v.mean()), vote_max=float(v.max()),
            circularity=float(c.circularity), solidity=float(c.solidity),
            eccentricity=float(c.eccentricity),
            diameter_um=float(c.equivalent_diameter_um),
            touches_border=bool(c.touches_border),
            erythrocyte_fraction=float(c.erythrocyte_fraction),
            full_crop=full, label_crop=lab, core_crop=core & full,
        ))

    # ---- the safety net the monotonicity argument says is never used ----
    leftover = label & ~covered
    n_uncovered = int(leftover.sum())
    if n_uncovered:
        for r in regionprops(sk_label(leftover)):
            y0, x0, y1, x1 = r.bbox
            full = r.image.copy()
            v = votes[y0:y1, x0:x1][full].astype(np.float32) / n
            raw.append(Candidate(
                id=0, bbox=(int(x0), int(y0), int(x1), int(y1)),
                area_um2=float(r.area) * um2, label_area_um2=float(r.area) * um2,
                centroid=(float(r.centroid[1]), float(r.centroid[0])),
                teacher_class="macro", reason="uncovered",
                vote_frac=float(v.mean()), vote_max=float(v.max()),
                circularity=0.0, solidity=float(r.solidity),
                eccentricity=float(r.eccentricity),
                diameter_um=float(r.equivalent_diameter_area) * float(mpp),
                touches_border=False, erythrocyte_fraction=0.0,
                full_crop=full, label_crop=full.copy(), core_crop=full.copy()))

    raw.sort(key=lambda k: (round(k.centroid[1], 2), round(k.centroid[0], 2),
                            k.bbox[1], k.bbox[0]))
    for i, k in enumerate(raw, start=1):
        k.id = i

    return TileCandidates(
        candidates=raw, label=label, votes=votes, n_members=n,
        ref_white=int(ref_white), core_white=int(core_white),
        um2_per_px=um2, tissue_area_um2=tissue_area,
        overrides=dict(overrides or {}), uncovered_label_px=n_uncovered)


def enumerate_candidates(rgb: np.ndarray, tissue: np.ndarray,
                         cfg: FatConfig | None = None, mpp: float = 0.4953,
                         overrides: dict | None = None,
                         hcfg: HitlConfig | None = None) -> list[Candidate]:
    """The numbered candidates only. See `enumerate_tile` for the vote too."""
    return enumerate_tile(rgb, tissue, cfg, mpp, overrides, hcfg).candidates


# ---------------------------------------------------------------------------
# tiles on disk
# ---------------------------------------------------------------------------

@dataclass
class Tile:
    id: str
    rgb: np.ndarray
    tissue: np.ndarray           # bool
    label: np.ndarray            # bool, as exported
    confidence: np.ndarray       # float32 vote fraction, as exported
    mpp: float
    row: dict


@lru_cache(maxsize=8)
def _manifest(root: str) -> dict[str, dict]:
    import pandas as pd
    m = pd.read_csv(Path(root) / "manifest.csv")
    return {r["id"]: r for r in m.to_dict("records")}


def manifest_row(dataset_root: str | Path, tile_id: str) -> dict:
    rows = _manifest(str(Path(dataset_root).resolve()))
    if tile_id not in rows:
        raise KeyError(f"{tile_id} not in {dataset_root}/manifest.csv")
    return rows[tile_id]


def _read_rgb(path: Path) -> np.ndarray:
    im = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if im is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def _read_gray(path: Path) -> np.ndarray:
    im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if im is None:
        raise FileNotFoundError(path)
    return im if im.ndim == 2 else im[..., 0]


def load_tile(dataset_root: str | Path, tile_id: str) -> Tile:
    """Image, tissue, exported label and confidence for one tile -- read the
    way `relabel.py` and the trainer read them (channel 0, > 127 for masks)."""
    root = Path(dataset_root)
    row = manifest_row(root, tile_id)
    return Tile(
        id=tile_id,
        rgb=_read_rgb(root / "images" / f"{tile_id}.png"),
        tissue=_read_gray(root / "tissue" / f"{tile_id}.png") > 127,
        label=_read_gray(root / "labels" / f"{tile_id}.png") > 127,
        confidence=_read_gray(root / "confidence" / f"{tile_id}.png").astype(np.float32) / 255.0,
        mpp=float(row["mpp"]), row=row)


@lru_cache(maxsize=4)
def _teacher_cfg_cached(root: str) -> FatConfig:
    return teacher_fat_config(root)


def tile_candidates(tile_id: str, dataset_root: str | Path = DEFAULT_ROOT,
                    overrides: dict | None = None, hcfg: HitlConfig | None = None,
                    tile: Tile | None = None) -> tuple[Tile, TileCandidates]:
    """Load a tile and enumerate it under the dataset's own teacher config."""
    root = Path(dataset_root)
    tile = tile or load_tile(root, tile_id)
    tc = enumerate_tile(tile.rgb, tile.tissue, _teacher_cfg_cached(str(root.resolve())),
                        tile.mpp, overrides, hcfg)
    return tile, tc


# ---------------------------------------------------------------------------
# bundles for the web app
# ---------------------------------------------------------------------------

def bundle_dict(tile: Tile, tc: TileCandidates, teacher: str = "v4",
                hcfg: HitlConfig | None = None) -> dict:
    hcfg = hcfg or HitlConfig()
    eps = hcfg.candidates.contour_epsilon_px
    return {
        "tile_id": tile.id, "teacher": teacher,
        "slide": tile.row.get("slide"), "batch": tile.row.get("batch"),
        "mpp": tile.mpp, "shape": list(tc.shape),
        "overrides": tc.overrides,
        "n_members": tc.n_members, "ref_white": tc.ref_white,
        "core_white": tc.core_white,
        "tissue_area_um2": round(tc.tissue_area_um2, 1),
        "fat_fraction": round(tc.fat_fraction(), 6),
        # True when the enumeration reproduces the exported label exactly;
        # False means the tile was re-enumerated with overrides, or the export
        # is not this teacher's.
        "reproduces_label": bool(np.array_equal(tc.label, tile.label)),
        "counts": {k: sum(c.teacher_class == k for c in tc.candidates)
                   for k in TEACHER_CLASSES},
        "candidates": [c.to_dict(True, eps) for c in tc.candidates],
    }


def write_bundle(tile_id: str, out_dir: str | Path,
                 dataset_root: str | Path = DEFAULT_ROOT,
                 overrides: dict | None = None, teacher: str = "v4",
                 hcfg: HitlConfig | None = None) -> Path:
    """`<out_dir>/<tile_id>.json`: the candidate table with simplified
    contours, for the web app. Cached: an existing bundle for the same
    overrides is returned as is."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    suffix = "" if not overrides else "__" + "_".join(
        f"{k}{v}" for k, v in sorted(overrides.items()))
    path = out / f"{tile_id}{suffix}.json"
    if path.exists():
        return path
    tile, tc = tile_candidates(tile_id, dataset_root, overrides, hcfg)
    path.write_text(json.dumps(bundle_dict(tile, tc, teacher, hcfg),
                               separators=(",", ":")))
    return path


def candidate_table(tc: TileCandidates, only: Iterable[str] | None = None) -> str:
    """Compact text table a model reviewer reads beside the images."""
    keep = set(only) if only else None
    lines = ["id  class      reason                area_um2  diam_um  x    y    vote  circ  sol   ecc   edge"]
    for c in tc.candidates:
        if keep and c.teacher_class not in keep:
            continue
        lines.append(
            f"{c.id:<3d} {c.teacher_class:<10s} {c.reason[:21]:<21s} "
            f"{c.area_um2:8.0f}  {c.diameter_um:6.1f}  {c.centroid[0]:4.0f} {c.centroid[1]:4.0f} "
            f"{c.vote_frac:4.2f}  {c.circularity:4.2f}  {c.solidity:4.2f}  {c.eccentricity:4.2f}  "
            f"{'B' if c.touches_border else '-'}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# the reproduction check
# ---------------------------------------------------------------------------

def _verify_one(args) -> dict:
    root, tid = args
    tile, tc = tile_candidates(tid, root)
    raw_label = _read_gray(Path(root) / "labels" / f"{tid}.png")
    raw_conf = _read_gray(Path(root) / "confidence" / f"{tid}.png")
    m8 = tc.macro_union().astype(np.uint8) * 255
    c8 = (tc.confidence * 255).astype(np.uint8)   # exactly relabel.py's cast
    return {"id": tid, "label_equal": bool(np.array_equal(m8, raw_label)),
            "vote_label_equal": bool(np.array_equal(tc.label.astype(np.uint8) * 255, raw_label)),
            "confidence_equal": bool(np.array_equal(c8, raw_conf)),
            "uncovered_px": tc.uncovered_label_px, "n": len(tc.candidates)}


def verify_reproduction(dataset_root: str | Path = DEFAULT_ROOT, n: int = 240,
                        seed: int = 0, workers: int = 6) -> dict:
    """Byte-for-byte: does the union of macro candidates equal the exported
    label PNG, and the vote equal the exported confidence PNG? `n` tiles,
    an equal number from every batch."""
    import pandas as pd
    from concurrent.futures import ProcessPoolExecutor
    m = pd.read_csv(Path(dataset_root) / "manifest.csv")
    per = int(np.ceil(n / m["batch"].nunique()))
    ids = list(m.groupby("batch", group_keys=False)
               .apply(lambda g: g.sample(min(per, len(g)), random_state=seed))["id"])
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(_verify_one, [(str(dataset_root), i) for i in ids], chunksize=4))
    bad = [r["id"] for r in res if not (r["label_equal"] and r["confidence_equal"])]
    return {"tiles": len(res), "label_equal": sum(r["label_equal"] for r in res),
            "confidence_equal": sum(r["confidence_equal"] for r in res),
            "uncovered_px_total": int(sum(r["uncovered_px"] for r in res)),
            "candidates_mean": float(np.mean([r["n"] for r in res])),
            "mismatched": bad}


if __name__ == "__main__":
    import argparse
    import sys
    p = argparse.ArgumentParser(description="v4 reproduction check")
    p.add_argument("--src", default=str(DEFAULT_ROOT))
    p.add_argument("-n", type=int, default=240)
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    r = verify_reproduction(a.src, a.n, workers=a.workers)
    print(json.dumps(r, indent=1))
    sys.exit(1 if r["mismatched"] else 0)
