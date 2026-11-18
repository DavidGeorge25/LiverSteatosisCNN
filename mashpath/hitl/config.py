"""Parameters of the review loop: what a candidate is, how a correction becomes
a label, how a review image is drawn.

Kept out of `MashConfig` on purpose. `_apply_dict` rejects unknown keys, so a
`hitl:` block there would have to be added to the shared root config that
every other command loads -- and the loop's parameters are about REVIEW, not
about any detector. They live in `configs/hitl.yaml` and load with
`HitlConfig.from_yaml`, which accepts either a bare mapping or one nested
under `hitl:`.

The TEACHER is not configured here. It is whatever produced the dataset under
review, recorded in that dataset's own `relabel.json` (the chain of YAML files
given to `relabel.py`) or, failing that, its `config_used.yaml`. Reading it
from the dataset rather than from a copy here is what keeps an object id
meaning the same component the label was built from: two places that both
"know" the teacher config are two places that can drift apart.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from ..config import MashConfig
from ..features.steatosis.config import FatConfig

REPO = Path(__file__).resolve().parents[2]
DEFAULT_ROOT = REPO / "outputs" / "dataset_v4_local"
# R22-354, the chow/NASH diet contrast: the only batch whose biology is known
# independently of the teacher. It is never reviewed and never trained on; see
# `mashpath.train.splits.RESERVED_BATCHES`.
RESERVED_ROOT = REPO / "outputs" / "dataset_v4_local_reserved"
RESERVED_BATCHES = ("2025-03-28_Celina 656D H&E",)

# Teacher names a Correction may carry, and the dataset each one's object ids
# were enumerated against.
TEACHERS = {"v4": DEFAULT_ROOT}


@dataclass
class CandidateConfig:
    # Smallest white component that gets an object id, in um^2. 10 um^2 is a
    # disc 3.6 um across -- ~7 px at 0.495 um/px, the size at which a crisp
    # round hole stops being resolvable from a sinusoidal gap or a stain
    # dropout (reports/Liver HE confusable structures.md: "any crisp round
    # vacuole of at least ~3-4 px diameter is an object" is the floor of
    # possibility, not of reliability). Below it a dense tile carries hundreds
    # of specks that would bury the ids a reviewer can actually judge, and
    # none of them can enter the label: the smallest ensemble member's macro
    # floor is 20 um^2, and a 20-40 um^2 object gets at most 3 of 9 votes.
    # A speck that matters can still be painted in with a region.
    # Components carrying label pixels always get an id, whatever their size,
    # so the macro candidates reproduce the label exactly.
    min_candidate_um2: float = 10.0
    # Douglas-Peucker tolerance for the contours written to bundles, in tile
    # px. 0.75 px keeps a 7 px droplet recognisably round and cuts the vertex
    # count of a large one ~5x.
    contour_epsilon_px: float = 0.75
    # Opening radius, px, that separates the unlabelled REMAINDER of a
    # labelled component (a neighbour merged at the loosest threshold) from
    # the 1-2 px rim every labelled droplet carries there. See
    # `candidates.enumerate_tile`.
    remainder_open_px: int = 2
    # ...and the smallest remainder that gets its own id, um^2. Above the
    # general floor: a sliver under ~5 um across beside a labelled droplet is
    # its rim or a notch, not a second droplet worth adjudicating.
    remainder_min_um2: float = 20.0


@dataclass
class ApplyConfig:
    # ---- region paint ---------------------------------------------------
    # A reviewer's polygon is coarse -- a vision model gives a handful of
    # vertices, a pathologist a quick lasso -- and fat is white by definition.
    # So an "add" polygon is snapped to the pixels inside it that are at least
    # this bright (grey, 0-255), then closed and hole-filled like the
    # detector's own mask. 0 = paint the raw polygon. Set below the loosest
    # ensemble member (200) so a pale droplet the teacher missed because it
    # sat just under threshold is still reachable.
    region_snap_white: int = 190
    # If snapping keeps less than this fraction of the polygon, the reviewer
    # was painting something that is not bright: a droplet greyed by an
    # overlying fold -- or, far more often for a vision-model reviewer, a
    # polygon misplaced by a few rulers' worth of px onto cytoplasm and
    # nuclei. Fat is white by definition, so by default only the white is
    # kept and the reviewer is warned (`rerender` prints it). Set
    # `region_snap_fallback_polygon` to paint the raw polygon instead; the
    # first trial of the kit did, and a 30 px polygon a little off target
    # put a nucleus in the label.
    region_snap_min_fill: float = 0.15
    region_snap_fallback_polygon: bool = False
    # Closing radius applied to the snapped paint, px; repairs the ragged rim
    # a fixed grey cut leaves on a droplet.
    region_snap_close_px: int = 1

    # ---- multiple reviewers -------------------------------------------
    # Per-pixel majority over reviewers; an exact tie keeps the teacher.
    # (No parameter: anything else would let one reviewer outvote another.)

    # ---- the weight map ------------------------------------------------
    # Pixels every reviewer of the tile agrees on, when there are >= 2.
    weight_agreed: float = 1.0
    # Pixels of a tile with exactly one reviewer. Below `weight_agreed`
    # because a single model reviewer's error rate is unknown until the
    # REFERENCE set's double reads measure it.
    weight_single: float = 0.85
    # ...unless that one reviewer is a PATHOLOGIST. Her read is the expert
    # label this whole loop exists to collect; weighting it below the
    # teacher's own unanimous pixels would make the trainer trust the rules
    # over the expert. Her confidence (1-3) still scales it.
    weight_single_pathologist: float = 1.0
    # Pixels reviewers disagree on. Low, not zero: the majority is still the
    # best available guess, and a zero would silently drop the hardest
    # pixels -- exactly the ones the next round should look at.
    weight_contested: float = 0.2
    # Pixels of an object a reviewer called "unsure": membership stays the
    # teacher's (an unsure call is not evidence against it) and the weight
    # drops to this.
    weight_unsure: float = 0.3
    # Multiplier on the reviewed weight by the reviewer's own confidence
    # (1 low .. 3 high).
    confidence_scale: tuple[float, float, float] = (0.6, 0.85, 1.0)
    # A reviewer who says the corrected label is still wrong (`label_ok:
    # false`) has told us their own correction is not trustworthy.
    weight_label_not_ok: float = 0.3
    # Tile called `quality: unusable` (or `nonliver`) by a majority: weight 0
    # everywhere, the trainer learns nothing from it.
    weight_unusable: float = 0.0
    # Unreviewed pixels keep the teacher's certainty max(v, 1-v), times this.
    unreviewed_scale: float = 1.0


@dataclass
class RenderConfig:
    # Upscale of the full-tile views. 512 px x 2 = 1024, inside the ~1100 px
    # a vision model reads without being downsampled.
    scale: int = 2
    # Margin around the full-tile views for the coordinate rulers, px.
    margin_px: int = 36
    # Ruler tick spacing in TILE pixels (labelled), and minor ticks.
    grid_step_px: int = 64
    grid_minor_px: int = 32
    # Above this many numbered candidates the full view drops the numbers on
    # accepted droplets and the four 2x2 quadrant crops carry every id.
    dense_threshold: int = 45
    # Quadrant crops: 2x2 over the tile with this much overlap (tile px) so a
    # droplet on a quadrant seam is whole in at least one of them.
    quad_overlap_px: int = 32
    quad_scale: int = 3
    # Accepted (macro) droplets smaller than this are left unnumbered in the
    # FULL view of a sparse tile too -- they are outlined, and numbered in
    # the quadrants. 0 = number all.
    number_macro_min_um2: float = 0.0
    label_alpha: float = 0.38
    font_px: int = 13
    quad_font_px: int = 14


@dataclass
class HitlConfig:
    candidates: CandidateConfig = field(default_factory=CandidateConfig)
    apply: ApplyConfig = field(default_factory=ApplyConfig)
    render: RenderConfig = field(default_factory=RenderConfig)

    @classmethod
    def from_yaml(cls, path: str | Path | None) -> "HitlConfig":
        cfg = cls()
        if path is None:
            return cfg
        data = yaml.safe_load(Path(path).read_text()) or {}
        data = data.get("hitl", data)
        for sect, vals in data.items():
            sub = getattr(cfg, sect)  # AttributeError on an unknown section
            for k, v in (vals or {}).items():
                if not hasattr(sub, k):
                    raise KeyError(f"hitl.{sect}.{k}: unknown key")
                cur = getattr(sub, k)
                setattr(sub, k, tuple(v) if isinstance(cur, tuple) else v)
        return cfg

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def teacher_config_paths(dataset_root: str | Path) -> list[Path]:
    """The YAML chain that produced this dataset's labels.

    `relabel.json` records the exact `--config` list; a dataset built by
    `build_flat_dataset` instead has only `config_used.yaml`, which is the
    fully resolved result and so equivalent.
    """
    root = Path(dataset_root)
    rj = root / "relabel.json"
    if rj.exists():
        paths = [Path(p) for p in json.loads(rj.read_text())["configs"]]
        return [p if p.is_absolute() else REPO / p for p in paths]
    return [root / "config_used.yaml"]


def teacher_fat_config(dataset_root: str | Path = DEFAULT_ROOT) -> FatConfig:
    return MashConfig.from_yaml([str(p) for p in teacher_config_paths(dataset_root)]).fat


def teacher_root(teacher: str) -> Path:
    if teacher not in TEACHERS:
        raise KeyError(f"unknown teacher {teacher!r}; known: {sorted(TEACHERS)}")
    return TEACHERS[teacher]
