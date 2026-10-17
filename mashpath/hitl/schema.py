"""The correction record: what a reviewer says about one tile.

This is the contract between every producer of corrections (the pathologist
app, the vision-model reviewers) and every consumer (the label applier, the
fine-tuner, the agreement statistics). Change it only by adding optional
fields; records already on disk are the irreplaceable part of this project.

Storage: append-only JSONL, one record per line, one file per reviewer per
round -- ``outputs/hitl/rounds/<round>/<reviewer_id>.jsonl``. A later record
for the same (tile_id, reviewer_id, round) supersedes an earlier one; nothing
is ever edited in place.

Coordinates are level-0 pixels of the 512 px exported tile, origin top-left,
(x, y). Object ids refer to the candidate enumeration in
``mashpath.hitl.candidates`` for the named ``teacher`` -- deterministic from
the tile pixels plus the teacher config, so an id written today still names
the same white component next year.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Iterator

SCHEMA_VERSION = 1

# What a white component actually is. FAT_MACRO includes small-droplet
# macrovesicular (displaces nothing, but is a discrete vacuole); FAT_MICRO is
# foamy cytoplasm of sub-micron droplets around a central nucleus.
OBJECT_CLASSES = (
    "fat_macro",      # a lipid droplet (single, or one of a fused group)
    "fat_micro",      # microvesicular change, if a component captures it
    "vessel",         # vessel lumen, sinusoid, portal space
    "clearing",       # cytoplasmic clearing: glycogen, hydropic, ballooning
    "artifact",       # tear, fold, edge, bubble, out of focus
    "nonliver",       # lung, adipose, lymph node
    "unsure",
)

# Tile-level calls. Each is optional; omit a key rather than guess.
TILE_CALLS = {
    "micro": ("none", "focal", "diffuse"),             # microvesicular change
    "quality": ("ok", "blurry", "fold", "edge", "nonliver", "unusable"),
    "macro_large_present": ("yes", "no"),             # Ld-MaS (> half the cell)
    "macro_small_present": ("yes", "no"),             # Sd-MaS
}

REGION_OPS = ("add", "remove")
REGION_CLASSES = ("fat_macro", "fat_micro")


@dataclass
class ObjectVerdict:
    object_id: int
    verdict: str                     # one of OBJECT_CLASSES
    teacher_said: str = ""           # e.g. "macro", "rejected:low_circularity"
    split: bool = False              # fused group: label is right, outline isn't


@dataclass
class Region:
    """Paint for what no candidate captures: a missed droplet, or a slab of
    false positive no single object id covers."""
    op: str                          # "add" | "remove"
    cls: str                         # one of REGION_CLASSES
    polygon: list[list[float]] = field(default_factory=list)   # [[x, y], ...]


@dataclass
class Correction:
    tile_id: str
    reviewer_id: str                 # "path:<initials>" | "model:<model>/<agent>"
    reviewer_kind: str               # "pathologist" | "model"
    round: str                       # e.g. "r0_claude_pilot", "r1_path"
    teacher: str                     # teacher version the object ids refer to
    objects: list[ObjectVerdict] = field(default_factory=list)
    regions: list[Region] = field(default_factory=list)
    tile_calls: dict[str, str] = field(default_factory=dict)
    # Per-tile detector overrides tried during review ("readjust for this
    # image"), e.g. {"white_threshold": 205}. Recorded so the refined label is
    # reproducible; the applier uses the verdicts, not these, as the label.
    param_overrides: dict[str, float] = field(default_factory=dict)
    label_ok: bool | None = None     # reviewer's overall verdict on the result
    confidence: int = 2              # 1 low .. 3 high
    iterations: int = 1              # review passes it took to converge
    notes: str = ""
    created: float = field(default_factory=time.time)
    schema_version: int = SCHEMA_VERSION
    # --- optional, added for the pathologist app (mashpath/hitl/app) --------
    # Active seconds on this tile (visible tab, input within the last 60 s),
    # summed over visits. What the per-round pathologist-hours estimate in
    # docs/STEATOSIS_EXPERT_LOOP.md is checked against. 0 = not measured.
    seconds: float = 0.0
    # Which producer wrote the record, e.g. "hitl-app/1" or "claude-review".
    client: str = ""

    def validate(self) -> "Correction":
        if self.reviewer_kind not in ("pathologist", "model"):
            raise ValueError(f"reviewer_kind {self.reviewer_kind!r}")
        for o in self.objects:
            if o.verdict not in OBJECT_CLASSES:
                raise ValueError(f"object {o.object_id}: verdict {o.verdict!r}")
        for r in self.regions:
            if r.op not in REGION_OPS or r.cls not in REGION_CLASSES:
                raise ValueError(f"region {r.op}/{r.cls}")
            if len(r.polygon) < 3:
                raise ValueError("region polygon needs >= 3 points")
        for k, v in self.tile_calls.items():
            if k not in TILE_CALLS or v not in TILE_CALLS[k]:
                raise ValueError(f"tile call {k}={v!r}")
        if not 1 <= self.confidence <= 3:
            raise ValueError("confidence must be 1..3")
        return self

    def to_json(self) -> str:
        return json.dumps(asdict(self), separators=(",", ":"))

    @classmethod
    def from_dict(cls, d: dict) -> "Correction":
        d = dict(d)
        d["objects"] = [ObjectVerdict(**o) for o in d.get("objects", [])]
        d["regions"] = [Region(**r) for r in d.get("regions", [])]
        return cls(**d)


def append(path: str | Path, records: Iterable[Correction]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("a") as f:
        for r in records:
            f.write(r.validate().to_json() + "\n")
            n += 1
    return n


def read(paths: str | Path | Iterable[str | Path]) -> Iterator[Correction]:
    """Every record under the given files or directories (``*.jsonl``)."""
    if isinstance(paths, (str, Path)):
        paths = [paths]
    for p in paths:
        p = Path(p)
        files = sorted(p.rglob("*.jsonl")) if p.is_dir() else [p]
        for fp in files:
            with fp.open() as f:
                for line in f:
                    if line.strip():
                        yield Correction.from_dict(json.loads(line))


def latest(records: Iterable[Correction]) -> dict[tuple[str, str, str], Correction]:
    """Collapse to the last record per (tile, reviewer, round)."""
    out: dict[tuple[str, str, str], Correction] = {}
    for r in records:
        key = (r.tile_id, r.reviewer_id, r.round)
        if key not in out or r.created >= out[key].created:
            out[key] = r
    return out
