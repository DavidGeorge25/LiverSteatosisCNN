"""The HITL core: candidate ids, the v4 reproduction, and how a correction
becomes a label. The parts where a mistake trains a model on the wrong pixels
without anything looking broken.

    .venv/bin/python -m pytest -q tests/test_hitl_core.py      # ~20 s
    .venv/bin/python tests/test_hitl_core.py                   # same, no pytest

  ids          object 12 must be the same pixels every time a tile is
               enumerated, or every record on disk silently re-targets.
  v4           the union of macro candidates must BE the exported label, byte
               for byte, on real tiles -- otherwise a "no change" review would
               already change the label.
  apply        each verdict and region op does what `apply.py` says, and only
               that: in, out, unsure, snap, remove, overrides.
  schema       records survive the round trip; a later record supersedes.
  reviewers    per-pixel majority; an exact tie keeps the TEACHER.
  leakage      `refine_dataset` never writes a reference tile into a training
               manifest, by explicit list or by the CLI's default.

Synthetic 128 px tiles (pink tissue, white discs) enumerated by the REAL v4
teacher config, so every id below is one the real pipeline would assign.
Real tiles only where the property is about real data (the reproduction).
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from mashpath.hitl import apply, schema  # noqa: E402
from mashpath.hitl.candidates import (Tile, _verify_one, enumerate_tile,  # noqa: E402
                                      tile_candidates)
from mashpath.hitl.config import (DEFAULT_ROOT, HitlConfig,  # noqa: E402
                                  teacher_config_paths, teacher_fat_config)

S, MPP = 128, 0.4953
DIM = (20, 14)                    # a dim disc: never white at 220, so contested
BRIGHT = [(60, 30), (100, 30), (30, 70), (70, 70), (100, 100)]
_FIX: dict = {}


def _draw(seed: int = 0) -> np.ndarray:
    """Droplets on fixed, well-separated centres. The dim disc sits first in
    reading order, so dropping it from the enumeration renumbers everything."""
    import cv2
    rng = np.random.default_rng(seed)
    img = np.zeros((S, S, 3), np.uint8)
    img[:] = (205, 120, 165)
    img = np.clip(img + rng.normal(0, 6, img.shape), 0, 255).astype(np.uint8)
    # Rim at 204 (white only at 200), centre at 212 (also at 210, the median):
    # so its `core` is strictly inside its `full` extent.
    cv2.circle(img, DIM, 9, (204, 204, 204), -1)
    cv2.circle(img, DIM, 6, (212, 212, 212), -1)
    for c in BRIGHT:
        cv2.circle(img, c, 8, (246, 244, 245), -1)
    return img


def _teacher():
    if "cfg" not in _FIX:
        _FIX["cfg"] = teacher_fat_config(DEFAULT_ROOT)
    return _FIX["cfg"]


def _tile(seed: int = 0, tid: str = "syn__t0") -> tuple[Tile, object]:
    rgb = _draw(seed)
    tissue = np.ones((S, S), bool)
    tc = enumerate_tile(rgb, tissue, _teacher(), MPP)
    tile = Tile(id=tid, rgb=rgb, tissue=tissue, label=tc.label.copy(),
                confidence=tc.confidence, mpp=MPP, row={"mpp": MPP})
    return tile, tc


def _at(tc, xy) -> int:
    """Id of the candidate whose centroid is nearest `xy`."""
    return min(tc.candidates, key=lambda c: (c.centroid[0] - xy[0]) ** 2
               + (c.centroid[1] - xy[1]) ** 2).id


def _rec(tid="syn__t0", who="path:AA", objects=(), regions=(), **kw) -> schema.Correction:
    return schema.Correction(
        tile_id=tid, reviewer_id=who,
        reviewer_kind="model" if who.startswith("model:") else "pathologist",
        round=kw.pop("round_", "r_test"), teacher="v4",
        objects=[schema.ObjectVerdict(i, v) for i, v in objects],
        regions=[schema.Region(op, cls, poly) for op, cls, poly in regions],
        **kw)


def _box(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def _dataset() -> Path:
    """A flat dataset on disk under the v4 teacher chain: 2 batches x 2 slides
    x 2 tiles, plus one tile whose id is the first in the real reference list
    -- so the CLI's default exclusion is exercised on its real input."""
    if "root" in _FIX:
        return _FIX["root"]
    import cv2
    root = Path(tempfile.mkdtemp(prefix="hitl_core_"))
    for d in ("images", "labels", "confidence", "tissue"):
        (root / d).mkdir()
    (root / "relabel.json").write_text(json.dumps(
        {"configs": [str(p) for p in teacher_config_paths(DEFAULT_ROOT)]}))
    ref_file = REPO / "outputs" / "hitl" / "sets" / "reference.txt"
    ref_id = apply.read_ids(ref_file)[0] if ref_file.exists() else "ref_slide__tile_x0"
    ids = [(f"b{b}_s{s}__tile_x{t}", f"batch{b}", f"b{b}_s{s}")
           for b in range(2) for s in range(2) for t in range(2)]
    ids.append((ref_id, "batch0", ref_id.split("__")[0]))
    rows = []
    for k, (tid, batch, slide) in enumerate(ids):
        rgb = _draw(k)
        tc = enumerate_tile(rgb, np.ones((S, S), bool), _teacher(), MPP)
        conf = (tc.confidence * 255).astype(np.uint8)
        cv2.imwrite(str(root / "images" / f"{tid}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(root / "labels" / f"{tid}.png"), tc.label.astype(np.uint8) * 255)
        cv2.imwrite(str(root / "confidence" / f"{tid}.png"), conf)
        cv2.imwrite(str(root / "tissue" / f"{tid}.png"), np.full((S, S), 255, np.uint8))
        lp = int(tc.label.sum())
        rows.append({"id": tid, "cohort": "positive", "slide": slide, "tile_x": k,
                     "tile_y": 0, "tile_size": S, "mpp": MPP, "tissue_fraction": 1.0,
                     "fat_fraction": lp / S ** 2, "label_px": lp, "is_negative": False,
                     "batch": batch, "diet": "unknown"})
    pd.DataFrame(rows).to_csv(root / "manifest.csv", index=False)
    _FIX["root"], _FIX["ref_id"] = root, ref_id
    return root


# ---- candidate ids ------------------------------------------------------------

def test_candidate_ids_are_a_pure_function_of_the_pixels():
    _, a = _tile()
    _, b = _tile()
    assert [c.id for c in a.candidates] == list(range(1, len(a.candidates) + 1))
    for x, y in zip(a.candidates, b.candidates, strict=True):
        assert (x.id, x.bbox, x.teacher_class) == (y.id, y.bbox, y.teacher_class)
        assert np.array_equal(x.full_crop, y.full_crop)
    # Reading order: sorted by centroid y, then x.
    keys = [(round(c.centroid[1], 2), round(c.centroid[0], 2)) for c in a.candidates]
    assert keys == sorted(keys)
    assert _at(a, DIM) == 1, "fixture: the dim disc should be first in reading order"


def test_candidate_ids_on_a_real_tile_are_stable():
    m = pd.read_csv(DEFAULT_ROOT / "manifest.csv", usecols=["id", "label_px"])
    tid = m[m.label_px > 5000].sort_values("id").iloc[0].id
    _, a = tile_candidates(tid, DEFAULT_ROOT)
    _, b = tile_candidates(tid, DEFAULT_ROOT)
    assert len(a.candidates) > 10
    assert [(c.id, c.bbox, c.teacher_class) for c in a.candidates] == \
        [(c.id, c.bbox, c.teacher_class) for c in b.candidates]
    assert np.array_equal(a.id_map(), b.id_map())


# ---- the v4 reproduction --------------------------------------------------------

def test_v4_label_and_confidence_reproduce_byte_for_byte():
    """One tile per batch, chosen deterministically, the positives preferred:
    union of macro candidates == labels/<id>.png and the vote ==
    confidence/<id>.png, exactly. ~0.5 s a tile."""
    m = pd.read_csv(DEFAULT_ROOT / "manifest.csv", usecols=["id", "batch", "label_px"])
    ids = []
    for _, g in m.sort_values("id").groupby("batch"):
        pos = g[g.label_px > 2000]
        ids.append((pos if len(pos) else g).iloc[0].id)
    neg = m[(m.label_px == 0)].sort_values("id")
    ids += neg.id.iloc[:1].tolist()          # an empty label must reproduce too
    for tid in ids[:6]:
        r = _verify_one((str(DEFAULT_ROOT), tid))
        assert r["label_equal"] and r["vote_label_equal"] and r["confidence_equal"], r
        assert r["uncovered_px"] == 0, r


# ---- apply: object verdicts -------------------------------------------------------

def test_fat_macro_on_a_rejected_object_adds_its_core():
    tile, tc = _tile()
    k = _at(tc, DIM)
    c = tc.by_id()[k]
    assert not c.in_label
    out = apply.reviewer_mask(tile, tc, _rec(objects=[(k, "fat_macro")]), DEFAULT_ROOT)
    added = out["mask"] & ~tc.label
    core = c.mask(tc.shape, "core")
    assert 0 < core.sum() < 0.8 * c.mask(tc.shape, "full").sum(), "fixture: core == full"
    assert np.array_equal(added, core), \
        "a recovered droplet must enter with its median-threshold core, nothing else"
    assert out["flips"]["in"] == 1


def test_vessel_and_clearing_remove_the_whole_component():
    tile, tc = _tile()
    a, b = _at(tc, BRIGHT[0]), _at(tc, BRIGHT[1])
    out = apply.reviewer_mask(tile, tc, _rec(objects=[(a, "vessel"), (b, "clearing")]),
                              DEFAULT_ROOT)
    for k in (a, b):
        full = tc.by_id()[k].mask(tc.shape, "full")
        assert not (out["mask"] & full).any(), f"object {k} still in the label"
    rest = tc.label & ~tc.by_id()[a].mask(tc.shape) & ~tc.by_id()[b].mask(tc.shape)
    assert np.array_equal(out["mask"], rest), "an out verdict touched other pixels"
    assert out["flips"]["out"] == 2


def test_unsure_keeps_the_teacher_and_lowers_the_weight():
    tile, tc = _tile()
    k = _at(tc, BRIGHT[2])
    rec = _rec(objects=[(k, "unsure")], confidence=3)
    out = apply.reviewer_mask(tile, tc, rec, DEFAULT_ROOT)
    assert np.array_equal(out["mask"], tc.label), "unsure changed membership"
    mask, w, info = apply.refine(tile.id, [rec], DEFAULT_ROOT, tile=tile, teacher=tc)
    a = HitlConfig().apply
    full = tc.by_id()[k].mask(tc.shape)
    assert np.array_equal(mask.astype(bool), tc.label)
    # `_rec` is a pathologist (path:AA): her single read carries the
    # pathologist weight (1.0), not the model reviewer's 0.85.
    single = a.weight_single_pathologist
    assert np.allclose(w[full], min(single, a.weight_unsure))
    assert np.allclose(w[~full], single)
    m = _rec(who="model:x/y", objects=[(k, "unsure")], confidence=3)
    _, wm, _ = apply.refine(tile.id, [m], DEFAULT_ROOT, tile=tile, teacher=tc)
    assert np.allclose(wm[~full], a.weight_single), "a single model reviewer keeps the lower weight"


def test_a_verdict_on_an_unknown_id_is_an_error():
    tile, tc = _tile()
    try:
        apply.reviewer_mask(tile, tc, _rec(objects=[(999, "vessel")]), DEFAULT_ROOT)
    except KeyError:
        return
    raise AssertionError("an id outside the enumeration was accepted")


def test_teacher_said_mismatch_is_a_warning():
    tile, tc = _tile()
    k = _at(tc, BRIGHT[0])                    # macro
    rec = _rec()
    rec.objects = [schema.ObjectVerdict(k, "fat_macro", teacher_said="vessel:too_large")]
    out = apply.reviewer_mask(tile, tc, rec, DEFAULT_ROOT)
    assert any("teacher_said" in w for w in out["warnings"]), out["warnings"]


# ---- apply: regions -----------------------------------------------------------------

def test_add_region_snaps_to_the_white_inside_it():
    """A coarse box around the (unlabelled) dim disc adds the disc, not the
    pink tissue around it."""
    tile, tc = _tile()
    box = _box(DIM[0] - 11, DIM[1] - 11, DIM[0] + 11, DIM[1] + 11)
    out = apply.reviewer_mask(tile, tc, _rec(regions=[("add", "fat_macro", box)]),
                              DEFAULT_ROOT)
    added = out["mask"] & ~tc.label
    disc = tc.by_id()[_at(tc, DIM)].mask(tc.shape, "full")
    poly = apply.polygon_mask(tc.shape, box)
    assert added.sum() < 0.6 * poly.sum(), "the raw polygon was painted"
    assert (added & disc).sum() > 0.9 * disc.sum(), "the droplet was not reached"
    assert (added & ~disc).sum() < 0.1 * disc.sum(), "pink tissue entered the label"
    assert not out["warnings"]


def test_add_region_over_tissue_paints_only_its_white_and_warns():
    """A polygon mostly on cytoplasm: by default only its white pixels enter
    and the reviewer is warned; `region_snap_fallback_polygon` restores the old
    raw-polygon paint."""
    tile, tc = _tile()
    cx, cy = BRIGHT[3]
    box = _box(cx + 4, cy - 20, cx + 40, cy + 20)    # clips the droplet's edge
    rec = _rec(regions=[("add", "fat_macro", box)])
    gray = __import__("cv2").cvtColor(tile.rgb, __import__("cv2").COLOR_RGB2GRAY)
    poly = apply.polygon_mask(tc.shape, box)
    white = poly & (gray >= HitlConfig().apply.region_snap_white)
    assert 0 < white.sum() < HitlConfig().apply.region_snap_min_fill * poly.sum(), \
        "fixture: the polygon should be mostly non-white"

    out = apply.reviewer_mask(tile, tc, rec, DEFAULT_ROOT)
    added = out["mask"] & ~tc.label
    assert not (added & ~white).any(), "non-white tissue was painted as fat"
    assert any("white" in w for w in out["warnings"]), out["warnings"]

    h = HitlConfig()
    h.apply.region_snap_fallback_polygon = True
    old = apply.reviewer_mask(tile, tc, rec, DEFAULT_ROOT, h)
    assert np.array_equal(old["mask"], tc.label | poly), "fallback must paint the polygon"


def test_add_region_with_snapping_off_paints_the_polygon():
    tile, tc = _tile()
    box = _box(4, 100, 30, 124)
    h = HitlConfig()
    h.apply.region_snap_white = 0
    out = apply.reviewer_mask(tile, tc, _rec(regions=[("add", "fat_macro", box)]),
                              DEFAULT_ROOT, h)
    assert np.array_equal(out["mask"], tc.label | apply.polygon_mask(tc.shape, box))


def test_remove_region_removes_exactly_the_polygon():
    tile, tc = _tile()
    cx, cy = BRIGHT[4]
    box = _box(cx - 3, cy - 12, cx + 12, cy + 12)    # half a droplet
    out = apply.reviewer_mask(tile, tc, _rec(regions=[("remove", "fat_macro", box)]),
                              DEFAULT_ROOT)
    poly = apply.polygon_mask(tc.shape, box)
    assert (tc.label & poly).any()
    assert np.array_equal(out["mask"], tc.label & ~poly)


def test_fat_micro_paint_is_recorded_and_does_not_enter_the_label():
    tile, tc = _tile()
    box = _box(4, 100, 30, 124)
    out = apply.reviewer_mask(tile, tc, _rec(regions=[("add", "fat_micro", box)]),
                              DEFAULT_ROOT)
    assert np.array_equal(out["mask"], tc.label)
    assert out["micro_paint"].sum() == apply.polygon_mask(tc.shape, box).sum()


def test_later_regions_win():
    tile, tc = _tile()
    box = _box(4, 100, 30, 124)
    h = HitlConfig()
    h.apply.region_snap_white = 0
    rec = _rec(regions=[("add", "fat_macro", box), ("remove", "fat_macro", box)])
    out = apply.reviewer_mask(tile, tc, rec, DEFAULT_ROOT, h)
    assert np.array_equal(out["mask"], tc.label & ~apply.polygon_mask(tc.shape, box))


# ---- apply: parameter overrides --------------------------------------------------------

def test_param_overrides_renumber_and_ids_follow_the_override():
    """white_threshold 230 shifts the spread to 220/230/240, so the dim disc
    (grey 212) is no longer white anywhere and leaves the enumeration. Every
    later id moves down by one, and a record carrying the override means the
    overridden numbering: its id 1 is the first BRIGHT droplet."""
    root = _dataset()
    tid = "b0_s0__tile_x0"
    _, tc = tile_candidates(tid, root)
    _, tco = tile_candidates(tid, root, {"white_threshold": 230})
    assert _at(tc, DIM) == 1 and _at(tc, BRIGHT[0]) == 2
    assert _at(tco, BRIGHT[0]) == 1, "the override did not renumber"
    assert all(np.hypot(c.centroid[0] - DIM[0], c.centroid[1] - DIM[1]) > 5
               for c in tco.candidates), "the dim disc survived a 220+ threshold"

    from mashpath.hitl.candidates import load_tile
    tile = load_tile(root, tid)
    rec = _rec(tid, objects=[(1, "vessel")], param_overrides={"white_threshold": 230})
    out = apply.reviewer_mask(tile, tc, rec, root)
    droplet = tco.by_id()[1].mask(tco.shape)
    assert not (out["mask"] & droplet).any(), "id 1 was read against the teacher numbering"
    assert np.array_equal(out["mask"], tco.label & ~droplet)
    assert out["overrides"] == {"white_threshold": 230}


# ---- schema ---------------------------------------------------------------------------

def test_schema_round_trip_and_validation():
    rec = _rec(objects=[(3, "vessel"), (5, "unsure")],
               regions=[("add", "fat_macro", _box(1, 2, 30, 40))],
               tile_calls={"micro": "focal", "quality": "ok"},
               param_overrides={"white_threshold": 205.0}, label_ok=True,
               confidence=3, notes="n", seconds=12.5, client="test")
    d = Path(tempfile.mkdtemp())
    assert schema.append(d / "a.jsonl", [rec]) == 1
    back = list(schema.read(d))
    assert len(back) == 1 and back[0] == rec
    assert back[0].objects[0].verdict == "vessel" and back[0].regions[0].polygon[2] == [30, 40]
    for bad in (dict(objects=[(1, "fat")]), dict(tile_calls={"micro": "lots"}),
                dict(regions=[("add", "fat_macro", [[0, 0], [1, 1]])]),
                dict(confidence=4)):
        try:
            _rec(**bad).validate()
        except ValueError:
            continue
        raise AssertionError(f"{bad} validated")
    # Unknown keys are refused rather than silently dropped.
    try:
        schema.Correction.from_dict({**json.loads(rec.to_json()), "extra": 1})
    except TypeError:
        pass
    else:
        raise AssertionError("an unknown field was accepted")


def test_latest_supersedes_per_tile_reviewer_round():
    t0 = time.time()
    a1 = _rec(objects=[(1, "vessel")], created=t0)
    a2 = _rec(objects=[(1, "fat_macro")], created=t0 + 5)
    b = _rec(who="path:BB", created=t0 + 1)
    a_other_round = _rec(round_="r_other", created=t0 + 2)
    d = Path(tempfile.mkdtemp())
    schema.append(d / "x.jsonl", [a2, a1, b, a_other_round])   # out of order on disk
    got = schema.latest(schema.read(d))
    assert len(got) == 3
    assert got[("syn__t0", "path:AA", "r_test")].objects[0].verdict == "fat_macro"
    # `apply.collapse` goes further: latest per (tile, reviewer) ACROSS rounds.
    col = apply.collapse(schema.read(d))
    assert len(col) == 2
    assert {c.reviewer_id: c.created for c in col}["path:AA"] == t0 + 5


# ---- several reviewers ------------------------------------------------------------------

def test_majority_over_reviewers_and_ties_keep_the_teacher():
    tile, tc = _tile()
    k = _at(tc, BRIGHT[0])          # in the teacher label
    j = _at(tc, DIM)                # not in it
    full_k = tc.by_id()[k].mask(tc.shape)
    core_j = tc.by_id()[j].mask(tc.shape, "core")
    a = _rec(who="path:AA", objects=[(k, "vessel"), (j, "fat_macro")])
    b = _rec(who="path:BB")
    c = _rec(who="path:CC", objects=[(k, "vessel")])

    # 1 vs 1: a tie on both objects, so the teacher's pixel wins both ways.
    m2, w2, i2 = apply.refine(tile.id, [a, b], DEFAULT_ROOT, tile=tile, teacher=tc)
    assert np.array_equal(m2.astype(bool), tc.label), "a tie did not keep the teacher"
    assert np.allclose(i2["agreement"][full_k], 0.5)
    ap = HitlConfig().apply
    trust = ap.confidence_scale[1]
    assert np.allclose(w2[full_k], ap.weight_contested * trust)
    assert np.allclose(w2[~(full_k | core_j)], ap.weight_agreed * trust)

    # 2 of 3 call k a vessel: out. Only 1 of 3 recovers j: stays out.
    m3, w3, i3 = apply.refine(tile.id, [a, b, c], DEFAULT_ROOT, tile=tile, teacher=tc)
    assert not (m3.astype(bool) & full_k).any()
    assert not (m3.astype(bool) & core_j & ~tc.label).any()
    assert np.allclose(i3["agreement"][full_k], 2 / 3)
    lift = 2 * (2 / 3) - 1
    assert np.allclose(w3[full_k], (ap.weight_contested
                                    + (ap.weight_agreed - ap.weight_contested) * lift) * trust)

    # A tie keeps the TEACHER's pixel, not either reviewer's base -- here one
    # reviewer worked on an overridden enumeration.
    d = _rec(who="path:DD", param_overrides={"white_threshold": 230})
    m_tie, _, _ = apply.refine(tile.id, [_rec(who="path:AA", objects=[(j, "fat_macro")]), d],
                               _dataset(), tile=tile, teacher=tc)
    assert np.array_equal(m_tie.astype(bool), tc.label)


def test_no_corrections_returns_the_teacher_and_its_certainty():
    tile, tc = _tile()
    m, w, info = apply.refine(tile.id, [], DEFAULT_ROOT, tile=tile, teacher=tc)
    assert np.array_equal(m.astype(bool), tc.label) and not info["reviewed"]
    assert np.allclose(w, np.maximum(tc.confidence, 1 - tc.confidence))


def test_unusable_majority_zeroes_the_weight():
    tile, tc = _tile()
    recs = [_rec(who=f"path:{w}", tile_calls={"quality": q})
            for w, q in (("AA", "unusable"), ("BB", "nonliver"), ("CC", "ok"))]
    _, w, info = apply.refine(tile.id, recs, DEFAULT_ROOT, tile=tile, teacher=tc)
    assert info["unusable"] and not w.any()


def test_confidence_png_is_what_the_unchanged_trainer_reads_as_certainty():
    mask = np.array([[1, 0], [1, 0]], np.uint8)
    w = np.array([[1.0, 1.0], [0.2, 0.2]], np.float32)
    v = apply.confidence_png(mask, w).astype(np.float32) / 255
    assert np.allclose(np.maximum(v, 1 - v), 0.5 + 0.5 * w, atol=1 / 255)
    assert ((v >= 0.5) == mask.astype(bool)).all()


# ---- refine_dataset: the reference never reaches a training manifest ---------------------

def _corrections(root: Path, ids: list[str]) -> Path:
    d = Path(tempfile.mkdtemp(prefix="hitl_corr_"))
    recs = []
    for tid in ids:
        _, tc = tile_candidates(tid, root)
        recs.append(_rec(tid, objects=[(_at(tc, BRIGHT[0]), "vessel")]))
    schema.append(d / "aa.jsonl", recs)
    return d


def test_refine_dataset_excludes_the_reference_list():
    root = _dataset()
    ref_id = _FIX["ref_id"]
    ids = ["b0_s0__tile_x0", "b1_s1__tile_x1", ref_id]
    corr = _corrections(root, ids)
    refl = Path(tempfile.mkdtemp()) / "reference.txt"
    refl.write_text(f"# reference\n{ref_id}\n")
    out = Path(tempfile.mkdtemp()) / "refined"
    prov = apply.refine_dataset([corr], out, root, exclude=[refl])
    man = pd.read_csv(out / "manifest.csv")
    assert ref_id not in set(man.id), "a reference tile is in the training manifest"
    assert not (out / "labels" / f"{ref_id}.png").exists()
    assert not (out / "weights" / f"{ref_id}.png").exists()
    assert prov["records_on_excluded_tiles_dropped"] == 1
    assert set(man[man.hitl_reviewed].id) == set(ids[:2])
    ex = pd.read_csv(out / "manifest_excluded.csv")
    assert ex.set_index("id").loc[ref_id, "excluded_because"].startswith("excluded:")
    # The edit landed on the reviewed tiles and nowhere else.
    import cv2
    for tid in man.id:
        lab = cv2.imread(str(out / "labels" / f"{tid}.png"), cv2.IMREAD_GRAYSCALE)
        src = cv2.imread(str(root / "labels" / f"{tid}.png"), cv2.IMREAD_GRAYSCALE)
        if tid in ids:
            assert (lab > 127).sum() < (src > 127).sum(), tid
        else:
            assert (out / "labels" / f"{tid}.png").is_symlink() and np.array_equal(lab, src)


def test_refine_cli_excludes_the_real_reference_list_by_default():
    """No --exclude: `apply.main` must fall back to outputs/hitl/sets/
    reference.txt, and the fixture's tile carrying that list's first id must
    not come out the other side."""
    ref_file = REPO / "outputs" / "hitl" / "sets" / "reference.txt"
    if not ref_file.exists():
        return
    root = _dataset()
    ref_id = _FIX["ref_id"]
    corr = _corrections(root, [ref_id, "b0_s1__tile_x0"])
    out = Path(tempfile.mkdtemp()) / "refined_cli"
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        assert apply.main(["--corrections", str(corr), "--out", str(out),
                           "--src", str(root)]) == 0
    man = pd.read_csv(out / "manifest.csv")
    assert ref_id not in set(man.id)
    assert man.hitl_reviewed.sum() == 1


def main() -> int:
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  PASS {name}")
        except Exception as exc:
            failed += 1
            print(f"  FAIL {name}: {type(exc).__name__}: {exc}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
