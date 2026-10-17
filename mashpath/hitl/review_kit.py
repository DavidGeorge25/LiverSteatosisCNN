"""The kit a model reviewer works from: images, a candidate table, a draft.

    python -m mashpath.hitl.review_kit prepare  --tiles ids.txt --out KIT
    python -m mashpath.hitl.review_kit rerender --draft KIT/<tile>/draft.json
    python -m mashpath.hitl.review_kit validate KIT/<tile>/draft.json
    python -m mashpath.hitl.review_kit submit   --draft KIT/<tile>/draft.json \
                                                --round r1_model

`prepare` writes, per tile, `KIT/<tile>/`:

    raw.png            the tile at 2x, rulers in tile px, nothing on the tissue
    overlay.png        current label filled, every candidate outlined by the
                       teacher's verdict, ids (see render.py for the scheme)
    q1..q4.png         dense tiles only: overlapping quadrants at 3x, every id
    candidates.txt     one line per candidate: id, class, reason, area, x, y,
                       vote -- for looking ids up, not for reading end to end
    draft.json         a correction pre-filled with the tile id; the reviewer
                       edits it

`rerender` applies a draft exactly as the label applier will (`apply.refine`,
one reviewer) and draws the result: refined label filled, green outline =
added relative to the teacher, magenta = removed. With `param_overrides` in
the draft it also writes the overridden enumeration (`candidates_overrides.txt`
and `overlay_overrides.png`) -- the ids change, and the draft's object ids
must refer to the NEW numbering from then on.

`validate` checks a draft or a JSONL against the schema AND against the
enumeration (every id exists, polygons inside the tile, tile not reserved).

`submit` fills what a reviewer should not have to type (`teacher_said` from
the enumeration, `created`), validates, and appends the record to
`outputs/hitl/rounds/<round>/<reviewer>.jsonl` -- append-only, a later record
supersedes an earlier one for the same tile.

Drafts may omit `reviewer_kind` (inferred from the `model:`/`path:` prefix),
`teacher` ("v4"), `created` and `schema_version`. A draft file may hold one
record, a JSON list, or JSONL.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

from . import render as R
from . import schema
from .apply import refine, summarize
from .candidates import TileCandidates, candidate_table, load_tile, tile_candidates
from .config import DEFAULT_ROOT, REPO, RESERVED_BATCHES, HitlConfig, teacher_root

ROUNDS_DIR = REPO / "outputs" / "hitl" / "rounds"


# ---------------------------------------------------------------------------
# drafts
# ---------------------------------------------------------------------------

def _defaults(d: dict) -> dict:
    d = dict(d)
    d.setdefault("teacher", "v4")
    rid = d.get("reviewer_id", "")
    if "reviewer_kind" not in d:
        d["reviewer_kind"] = "pathologist" if rid.startswith("path:") else "model"
    d.setdefault("round", "draft")
    d.setdefault("reviewer_id", "model:unknown")
    known = set(schema.Correction.__dataclass_fields__)
    extra = set(d) - known
    if extra:
        raise KeyError(f"unknown field(s) {sorted(extra)}; allowed {sorted(known)}")
    return d


def load_drafts(path: str | Path) -> list[schema.Correction]:
    text = Path(path).read_text().strip()
    if not text:
        return []
    if text.startswith("["):
        items = json.loads(text)
    else:
        try:
            items = [json.loads(text)]
        except json.JSONDecodeError:
            items = [json.loads(l) for l in text.splitlines() if l.strip()]
    return [schema.Correction.from_dict(_defaults(d)) for d in items]


def draft_template(tile_id: str, reviewer_id: str = "model:REPLACE", rnd: str = "draft") -> dict:
    return {"tile_id": tile_id, "reviewer_id": reviewer_id, "round": rnd,
            "teacher": "v4", "objects": [], "regions": [], "tile_calls": {},
            "param_overrides": {}, "label_ok": None, "confidence": 2,
            "iterations": 1, "notes": ""}


# ---------------------------------------------------------------------------
# checks
# ---------------------------------------------------------------------------

def check(corr: schema.Correction, src: Path = DEFAULT_ROOT,
          hcfg: HitlConfig | None = None, cache: dict | None = None) -> list[str]:
    """Problems with one record; empty list = valid."""
    errs: list[str] = []
    try:
        corr.validate()
    except ValueError as e:
        return [f"schema: {e}"]
    try:
        root = teacher_root(corr.teacher)
    except KeyError as e:
        return [str(e)]
    if Path(src).resolve() != root.resolve():
        root = Path(src)
    try:
        tile = load_tile(root, corr.tile_id)
    except (KeyError, FileNotFoundError) as e:
        return [f"tile: {e}"]
    if tile.row.get("batch") in RESERVED_BATCHES:
        return [f"{corr.tile_id} is in a reserved batch and must never be reviewed"]
    key = (corr.tile_id, json.dumps(corr.param_overrides, sort_keys=True))
    if cache is not None and key in cache:
        tc = cache[key]
    else:
        try:
            _, tc = tile_candidates(corr.tile_id, root, dict(corr.param_overrides) or None,
                                    hcfg, tile=tile)
        except KeyError as e:
            return [f"param_overrides: {e}"]
        if cache is not None:
            cache[key] = tc
    ids = tc.by_id()
    seen = set()
    for o in corr.objects:
        if o.object_id in seen:
            errs.append(f"object {o.object_id} given twice")
        seen.add(o.object_id)
        c = ids.get(o.object_id)
        if c is None:
            errs.append(f"object {o.object_id}: no such candidate (1..{len(ids)})")
        elif o.teacher_said and o.teacher_said.split(":")[0] != c.teacher_class:
            errs.append(f"object {o.object_id}: teacher_said {o.teacher_said!r} but "
                        f"enumeration says {c.teacher_said!r} -- wrong id?")
    h, w = tc.shape
    for i, r in enumerate(corr.regions):
        pts = np.asarray(r.polygon, dtype=float)
        if pts.ndim != 2 or pts.shape[1] != 2:
            errs.append(f"region {i}: polygon must be [[x, y], ...]")
            continue
        if (pts < -1).any() or (pts[:, 0] > w + 1).any() or (pts[:, 1] > h + 1).any():
            errs.append(f"region {i}: vertex outside the {w}x{h} tile")
    return errs


def fill_teacher_said(corr: schema.Correction, tc: TileCandidates) -> None:
    ids = tc.by_id()
    for o in corr.objects:
        if not o.teacher_said and o.object_id in ids:
            o.teacher_said = ids[o.object_id].teacher_said


# ---------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------

def _header(tile, tc: TileCandidates) -> str:
    counts = {k: sum(c.teacher_class == k for c in tc.candidates)
              for k in ("macro", "contested", "rejected", "vessel", "micro")}
    r = tile.row
    return (f"tile {tile.id}\nbatch {r.get('batch')}  slide {r.get('slide')}  "
            f"cohort {r.get('cohort')}\n"
            f"teacher fat {tc.fat_fraction() * 100:.2f}% of tissue  "
            f"(contested share of label {float(r.get('contested_of_label', 0)):.2f})  "
            f"tissue {tc.tissue_area_um2 / 1e3:.1f}k um^2  mpp {tile.mpp}\n"
            f"candidates: " + "  ".join(f"{k} {v}" for k, v in counts.items()) +
            (f"\noverrides {tc.overrides}" if tc.overrides else "") +
            "\nvote = mean fraction of the 9 ensemble members calling the object fat; "
            "label needs >= 5/9 per pixel\n")


def prepare_tile(tile_id: str, out: Path, src: Path, hcfg: HitlConfig,
                 reviewer_id: str = "model:REPLACE", rnd: str = "draft",
                 raw_quadrants: bool = False) -> dict:
    d = out / tile_id
    d.mkdir(parents=True, exist_ok=True)
    tile, tc = tile_candidates(tile_id, src, None, hcfg)
    if tile.row.get("batch") in RESERVED_BATCHES:
        raise ValueError(f"{tile_id}: reserved batch")
    R.save(R.render_raw(tile, hcfg), d / "raw.png")
    R.save(R.render_overlay(tile, tc, hcfg=hcfg), d / "overlay.png")
    files = ["raw.png", "overlay.png"]
    if R.needs_quadrants(tc, hcfg):
        for i, im in enumerate(R.render_quadrants(tile, tc, hcfg=hcfg), 1):
            R.save(im, d / f"q{i}.png")
            files.append(f"q{i}.png")
    if raw_quadrants:
        for i, im in enumerate(R.render_quadrant_raw(tile, hcfg), 1):
            R.save(im, d / f"raw_q{i}.png")
            files.append(f"raw_q{i}.png")
    (d / "candidates.txt").write_text(_header(tile, tc) + candidate_table(tc) + "\n")
    draft = d / "draft.json"
    if not draft.exists():
        draft.write_text(json.dumps(draft_template(tile_id, reviewer_id, rnd), indent=1))
    return {"tile_id": tile_id, "files": files, "n_candidates": len(tc.candidates),
            "fat_pct": round(tc.fat_fraction() * 100, 2)}


def cmd_prepare(a) -> int:
    hcfg = HitlConfig.from_yaml(a.config)
    out, src = Path(a.out), Path(a.src)
    ids = [l.split()[0] for l in Path(a.tiles).read_text().splitlines()
           if l.strip() and not l.startswith("#")] if a.tiles else a.tile
    index = []
    for tid in ids:
        t0 = time.time()
        info = prepare_tile(tid, out, src, hcfg, a.reviewer, a.round, a.raw_quadrants)
        index.append(info)
        print(f"{tid}  {info['n_candidates']:4d} candidates  {info['fat_pct']:5.2f}%  "
              f"{', '.join(info['files'])}  ({time.time() - t0:.1f}s)", flush=True)
    (out / "index.json").write_text(json.dumps(index, indent=1))
    return 0


def rerender_one(corr: schema.Correction, out: Path, src: Path, hcfg: HitlConfig,
                 quadrants: bool = False) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    tile, teacher = tile_candidates(corr.tile_id, src, None, hcfg)
    errs = check(corr, src, hcfg)
    if errs:
        return {"tile_id": corr.tile_id, "errors": errs}
    mask, w, info = refine(corr.tile_id, [corr], src, hcfg, tile=tile, teacher=teacher)
    m = mask.astype(bool)
    add, rem = m & ~teacher.label, teacher.label & ~m
    base = teacher
    if corr.param_overrides:
        _, base = tile_candidates(corr.tile_id, src, dict(corr.param_overrides), hcfg, tile=tile)
        R.save(R.render_overlay(tile, base, hcfg=hcfg,
                                title=f"overrides {corr.param_overrides} (NEW ids)"),
               out / "overlay_overrides.png")
        (out / "candidates_overrides.txt").write_text(
            _header(tile, base) + candidate_table(base) + "\n")
    R.save(R.render_overlay(tile, base, label=m, hcfg=hcfg, title="after", diff=(add, rem)),
           out / "after.png")
    files = ["after.png"] + (["overlay_overrides.png", "candidates_overrides.txt"]
                             if corr.param_overrides else [])
    if quadrants:
        for i, im in enumerate(R.render_quadrants(tile, base, label=m, hcfg=hcfg,
                                                  diff=(add, rem)), 1):
            R.save(im, out / f"after_q{i}.png")
            files.append(f"after_q{i}.png")
    s = summarize(info)
    s["files"] = files
    return s


def cmd_rerender(a) -> int:
    hcfg = HitlConfig.from_yaml(a.config)
    recs = load_drafts(a.draft)
    if a.tile:
        recs = [r for r in recs if r.tile_id == a.tile]
    if not recs:
        print("no record for that tile in the draft", file=sys.stderr)
        return 1
    rc = 0
    for r in recs:
        out = Path(a.out) if a.out else Path(a.draft).parent
        if len(recs) > 1 and not a.out:
            out = Path(a.draft).parent / r.tile_id
        s = rerender_one(r, out, Path(a.src), hcfg, a.quadrants)
        if "errors" in s:
            rc = 1
            print(f"{r.tile_id}: NOT rendered\n  " + "\n  ".join(s["errors"]))
            continue
        print(f"{r.tile_id}: teacher {s['fat_fraction_teacher'] * 100:.2f}% -> "
              f"{s['fat_fraction'] * 100:.2f}%   +{s['added_px']} px  -{s['removed_px']} px   "
              f"flips {s['flips'][0]}   -> {out}/{', '.join(s['files'])}")
        for wmsg in s.get("warnings", []):
            print("  warning:", wmsg)
    return rc


def cmd_validate(a) -> int:
    hcfg = HitlConfig.from_yaml(a.config)
    bad = n = 0
    cache: dict = {}
    for path in a.files:
        p = Path(path)
        recs = list(schema.read(p)) if p.suffix == ".jsonl" else load_drafts(p)
        for r in recs:
            n += 1
            errs = check(r, Path(a.src), hcfg, cache)
            if errs:
                bad += 1
                print(f"{p.name}  {r.tile_id}  {r.reviewer_id}:\n  " + "\n  ".join(errs))
    print(f"{n - bad}/{n} records valid")
    return 1 if bad else 0


def _reviewer_file(rid: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", rid).strip("_") + ".jsonl"


def cmd_submit(a) -> int:
    hcfg = HitlConfig.from_yaml(a.config)
    recs = load_drafts(a.draft)
    rc = 0
    for r in recs:
        if a.round:
            r.round = a.round
        if a.reviewer:
            r.reviewer_id = a.reviewer
        if r.round == "draft" or r.reviewer_id.endswith("REPLACE"):
            print(f"{r.tile_id}: set round and reviewer_id before submitting")
            rc = 1
            continue
        _, tc = tile_candidates(r.tile_id, Path(a.src),
                                dict(r.param_overrides) or None, hcfg)
        fill_teacher_said(r, tc)
        errs = check(r, Path(a.src), hcfg)
        if errs:
            print(f"{r.tile_id}: NOT submitted\n  " + "\n  ".join(errs))
            rc = 1
            continue
        r.created = time.time()
        if hasattr(r, "client") and not r.client:
            r.client = "review_kit"
        dest = Path(a.rounds_dir) / r.round / _reviewer_file(r.reviewer_id)
        schema.append(dest, [r])
        print(f"{r.tile_id} -> {dest}")
    return rc


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--src", default=str(DEFAULT_ROOT), help="dataset under review")
    p.add_argument("--config", default=None, help="configs/hitl.yaml")
    sub = p.add_subparsers(dest="cmd", required=True)

    q = sub.add_parser("prepare")
    q.add_argument("--tiles", help="file of tile ids, one per line")
    q.add_argument("--tile", action="append", default=[])
    q.add_argument("--out", required=True)
    q.add_argument("--reviewer", default="model:REPLACE")
    q.add_argument("--round", default="draft")
    q.add_argument("--raw-quadrants", action="store_true",
                   help="also write raw_q1..4.png (raw quadrants at 3x)")
    q.set_defaults(fn=cmd_prepare)

    q = sub.add_parser("rerender")
    q.add_argument("--draft", required=True)
    q.add_argument("--tile", default=None)
    q.add_argument("--out", default=None, help="default: next to the draft")
    q.add_argument("--quadrants", action="store_true")
    q.set_defaults(fn=cmd_rerender)

    q = sub.add_parser("validate")
    q.add_argument("files", nargs="+")
    q.set_defaults(fn=cmd_validate)

    q = sub.add_parser("submit")
    q.add_argument("--draft", required=True)
    q.add_argument("--round", default=None)
    q.add_argument("--reviewer", default=None)
    q.add_argument("--rounds-dir", default=str(ROUNDS_DIR))
    q.set_defaults(fn=cmd_submit)

    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
