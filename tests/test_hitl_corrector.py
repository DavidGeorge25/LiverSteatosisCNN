"""The correction model (`mashpath.hitl.corrector`): features, grouped CV, the
relabel contract.

    .venv/bin/python tests/test_hitl_corrector.py        # ~30 s on a laptop CPU

Same runner and the same kind of fixture as tests/test_hitl_loop.py: 3
batches x 2 slides x 3 tiles of 128 px pink with white discs (droplets) and
white streaks (vessel-like), labelled by the REAL teacher enumeration so
candidate ids, `apply.refine` and the corrector all agree.
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from mashpath.hitl import corrector as C  # noqa: E402
from mashpath.hitl import schema  # noqa: E402

BATCHES = ("bA", "bB", "2026-04-20_CCl4_HE")
_FIX: dict = {}


def _draw(seed: int, n_fat: int, n_vessel: int, size: int = 128) -> np.ndarray:
    import cv2
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size, 3), np.uint8)
    img[:] = (205, 120, 165)
    img = np.clip(img + rng.normal(0, 6, img.shape), 0, 255).astype(np.uint8)
    cells = [(x, y) for y in range(20, size - 10, 30) for x in range(20, size - 10, 30)]
    for i in rng.permutation(len(cells))[:n_fat]:
        x, y = cells[i]
        c = (int(x + rng.integers(-3, 4)), int(y + rng.integers(-3, 4)))
        cv2.circle(img, c, int(rng.integers(7, 10)), (246, 244, 245), -1)
    for _ in range(n_vessel):
        p = rng.integers(10, size - 10, 2)
        q = np.clip(p + rng.integers(-40, 40, 2), 5, size - 5)
        cv2.line(img, tuple(int(v) for v in p), tuple(int(v) for v in q), (244, 240, 242), 5)
    return img


def fixture() -> Path:
    if "root" in _FIX:
        return _FIX["root"]
    import cv2
    from mashpath.hitl.candidates import enumerate_tile
    from mashpath.hitl.config import teacher_fat_config
    root = Path(tempfile.mkdtemp(prefix="hitl_corr_"))
    for d in ("images", "labels", "confidence", "tissue"):
        (root / d).mkdir()
    (root / "relabel.json").write_text(json.dumps({"configs": ["configs/default.yaml"]}))
    cfg = teacher_fat_config(root)
    rows, k = [], 0
    for b in BATCHES:
        neg = b.endswith("CCl4_HE")
        for s in range(2):
            slide = f"{b}_s{s}"
            for t in range(3):
                k += 1
                tid = f"{slide}__tile_x{t:03d}"
                rgb = _draw(k, 2 if neg else 6 + t, 2)
                tc = enumerate_tile(rgb, np.ones(rgb.shape[:2], bool), cfg, 0.4953)
                conf = (tc.confidence * 255).astype(np.uint8)
                cv2.imwrite(str(root / "images" / f"{tid}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                cv2.imwrite(str(root / "labels" / f"{tid}.png"), tc.label.astype(np.uint8) * 255)
                cv2.imwrite(str(root / "confidence" / f"{tid}.png"), conf)
                cv2.imwrite(str(root / "tissue" / f"{tid}.png"), np.full(rgb.shape[:2], 255, np.uint8))
                lp = int(tc.label.sum())
                rows.append({"id": tid, "cohort": "negative" if neg else "positive",
                             "slide": slide, "tile_x": t, "tile_y": 0, "tile_size": 128,
                             "mpp": 0.4953, "tissue_fraction": 1.0,
                             "fat_fraction": lp / 128 ** 2, "label_px": lp,
                             "is_negative": neg, "batch": b, "diet": "unknown"})
    pd.DataFrame(rows).to_csv(root / "manifest.csv", index=False)
    _FIX["root"] = root
    return root


def _features() -> pd.DataFrame:
    if "feats" not in _FIX:
        root = fixture()
        ids = pd.read_csv(root / "manifest.csv")["id"].tolist()
        _FIX["feats"] = C.compute_features(ids, root, workers=1, verbose=False)
    return _FIX["feats"]


def _record(tid: str, objects, reviewer="model:test/refine_000a") -> schema.Correction:
    return schema.Correction(tile_id=tid, reviewer_id=reviewer, reviewer_kind="model",
                             round="r_test", teacher="v4",
                             objects=[schema.ObjectVerdict(i, v) for i, v in objects]).validate()


def _small_cfg() -> C.CorrectorConfig:
    return C.CorrectorConfig(folds=3, max_iter=20, min_samples_leaf=2, max_leaf_nodes=7)


def _model(tmp: Path) -> Path:
    """A corrector fitted on the fixture with a synthetic reviewer who calls
    every elongated (vessel-like) teacher-accepted object a vessel."""
    if "model" in _FIX:
        return _FIX["model"]
    f = _features()
    recs = []
    for tid, g in f.groupby("tile_id"):
        out = g[(g["in_label"] == 1) & (g["eccentricity"] > 0.9)]["object_id"].tolist()
        recs.append(_record(tid, [(int(i), "vessel") for i in out]))
    rows, _ = C.object_targets(f, recs)
    cor, _, _ = C.fit_corrector(rows, _small_cfg(), verbose=False)
    path = tmp / "corrector.pkl"
    cor.save(path)
    _FIX["model"] = path
    return path


# ---- features ------------------------------------------------------------------

def test_features_are_deterministic():
    from mashpath.hitl.candidates import tile_candidates
    root = fixture()
    tid = pd.read_csv(root / "manifest.csv")["id"].iloc[1]
    tile, tc = tile_candidates(tid, root)
    a = C.candidate_features(tile, tc)
    tile2, tc2 = tile_candidates(tid, root)
    b = C.candidate_features(tile2, tc2)
    pd.testing.assert_frame_equal(a, b)
    assert len(a) > 0
    # ... and the same through the worker pool as in-process
    pool = _features()
    p = pool[pool["tile_id"] == tid].drop(columns=["batch", "slide"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(a.reset_index(drop=True), p)


def test_features_cover_modelled_candidates_only():
    from mashpath.hitl.candidates import tile_candidates
    root = fixture()
    tid = pd.read_csv(root / "manifest.csv")["id"].iloc[2]
    tile, tc = tile_candidates(tid, root)
    f = C.candidate_features(tile, tc)
    want = {c.id for c in tc.candidates if c.teacher_class in C.MODELLED_CLASSES}
    assert set(f["object_id"]) == want
    assert "micro" not in set(f["teacher_class"])
    num = f[C.feature_columns(f)]
    assert all(np.issubdtype(t, np.number) for t in num.dtypes), num.dtypes[~num.dtypes.map(
        lambda t: np.issubdtype(t, np.number))]
    assert "batch" not in C.feature_columns(_features()), "batch identity must not be a feature"


# ---- targets and CV ------------------------------------------------------------

def test_targets_implicit_explicit_unsure_and_overrides():
    f = _features()
    tid = f["tile_id"].iloc[0]
    g = f[f["tile_id"] == tid]
    macro = int(g[g["in_label"] == 1]["object_id"].iloc[0])
    other = g[g["in_label"] == 0]["object_id"]
    recs = [_record(tid, [(macro, "vessel")] + ([(int(other.iloc[0]), "unsure")] if len(other) else []))]
    ov = _record(f["tile_id"].iloc[-1], [])
    ov.param_overrides = {"white_threshold": 205}
    rows, cnt = C.object_targets(f, recs + [ov])
    assert cnt["skipped_overrides"] == 1
    r = rows.set_index("object_id")
    assert r.loc[macro, "y"] == 0 and r.loc[macro, "explicit"]
    implicit = r[~r["explicit"]]
    assert (implicit["y"] == implicit["in_label"]).all(), "untouched candidates must keep the teacher"
    if len(other):
        assert int(other.iloc[0]) not in r.index, "unsure was not dropped"


def test_slide_folds_never_split_a_slide():
    rng = np.random.default_rng(1)
    slides = [f"s{i}" for i in rng.integers(0, 37, 5000)]
    fold = C.slide_folds(slides, 5, seed=3)
    df = pd.DataFrame({"slide": slides, "fold": fold})
    assert (df.groupby("slide")["fold"].nunique() == 1).all()
    assert set(fold) == set(range(5))
    sizes = df["fold"].value_counts()
    assert sizes.max() < 1.5 * sizes.min(), sizes.to_dict()
    assert (C.slide_folds(slides, 5, seed=3) == fold).all(), "not deterministic"


def test_fit_oof_is_grouped_by_slide_and_refuses_reference_tiles():
    f = _features()
    recs = [_record(t, []) for t in f["tile_id"].unique()]
    rows, _ = C.object_targets(f, recs)
    # Make the target slide-specific, so a leaking CV would score perfectly:
    # every slide has its own random "reviewer habit".
    habit = {s: i % 2 for i, s in enumerate(sorted(rows["slide"].unique()))}
    rows["y"] = rows["slide"].map(habit).astype(int)
    cor, oof, cv = C.fit_corrector(rows, _small_cfg(), verbose=False)
    assert (oof.groupby("slide")["fold"].nunique() == 1).all(), "a slide sits in two folds"
    for f_ in range(3):
        tr = set(oof.loc[oof["fold"] != f_, "slide"])
        te = set(oof.loc[oof["fold"] == f_, "slide"])
        assert not tr & te
    try:
        C.fit_corrector(rows, _small_cfg(), reference_ids={rows["tile_id"].iloc[0]}, verbose=False)
    except ValueError:
        pass
    else:
        raise AssertionError("fit accepted a REFERENCE tile")


# ---- applying it ------------------------------------------------------------------

def test_compose_flip_contract():
    from mashpath.hitl.candidates import tile_candidates
    root = fixture()
    tid = pd.read_csv(root / "manifest.csv")["id"].iloc[2]
    tile, tc = tile_candidates(tid, root)
    ins = [c for c in tc.candidates if c.in_label]
    outs = [c for c in tc.candidates if not c.in_label and c.teacher_class in C.MODELLED_CLASSES]
    assert ins and outs, "fixture tile needs both kinds"
    p = {c.id: 0.9 for c in ins}
    p.update({c.id: 0.1 for c in outs})
    p[ins[0].id] = 0.2           # flip out
    p[outs[0].id] = 0.7          # flip in
    label, conf, flips = C.compose(tc, p, 0.5)
    assert sorted((d, i) for i, d, _ in flips) == sorted([("out", ins[0].id), ("in", outs[0].id)])
    full_out = ins[0].mask(tc.shape, "full")
    core_in = outs[0].mask(tc.shape, "core")
    assert not label[full_out].any()
    assert label[core_in].all()
    assert (conf[full_out] == round(255 * 0.2)).all() and (conf[core_in] == round(255 * 0.7)).all()
    teacher = (tc.confidence * 255).astype(np.uint8)
    rest = ~(full_out | core_in)
    assert np.array_equal(conf[rest], teacher[rest]), "unflipped pixels must keep the teacher vote"
    assert np.array_equal(label[rest], tc.label[rest])


def test_relabel_excludes_reference_and_reviewed_tiles_take_reviewed_label():
    from mashpath.hitl.apply import refine
    from mashpath.hitl.candidates import _read_gray, tile_candidates
    root = fixture()
    tmp = Path(tempfile.mkdtemp(prefix="hitl_corr_out_"))
    model = _model(tmp)
    ids = pd.read_csv(root / "manifest.csv")["id"].tolist()
    ref_ids, reviewed = ids[:2], ids[4]
    (tmp / "reference.txt").write_text("\n".join(ref_ids) + "\n")
    _, tc = tile_candidates(reviewed, root)
    macro = [c.id for c in tc.candidates if c.in_label]
    corr = tmp / "corr"
    schema.append(corr / "rev.jsonl", [_record(reviewed, [(macro[0], "vessel")]),
                                       _record(ref_ids[0], [])])     # on a reference tile
    out = tmp / "v5"
    prov = C.relabel_dataset(model, out, root, corr, [tmp / "reference.txt"], workers=1,
                             verbose=False)
    man = pd.read_csv(out / "manifest.csv")
    assert not set(man["id"]) & set(ref_ids), "a REFERENCE tile is in the manifest"
    for t in ref_ids:
        assert not (out / "labels" / f"{t}.png").exists()
    assert set(ref_ids) <= set(pd.read_csv(out / "manifest_excluded.csv")["id"])
    row = man.set_index("id").loc[reviewed]
    assert bool(row["reviewed"]) and row["n_flipped_out"] == 1
    assert man["reviewed"].sum() == 1, "the record on the reference tile was applied"
    want, _, _ = refine(reviewed, [_record(reviewed, [(macro[0], "vessel")])], root)
    got = _read_gray(out / "labels" / f"{reviewed}.png") > 127
    assert np.array_equal(got, want.astype(bool)), "reviewed tile is not its reviewed label"
    for c in ("fat_fraction", "fat_fraction_v4", "n_flipped_in", "n_flipped_out", "reviewed"):
        assert c in man, c
    # unchanged unreviewed tiles are symlinks to the teacher's bytes
    still = man[~man["reviewed"] & (man["n_flipped_in"] + man["n_flipped_out"] == 0)]
    for t in still["id"]:
        assert (out / "labels" / f"{t}.png").is_symlink()
    assert prov["tiles_out"] == len(ids) - len(ref_ids)


def test_relabel_resumes_from_its_journal():
    root = fixture()
    tmp = Path(tempfile.mkdtemp(prefix="hitl_corr_resume_"))
    model = _model(tmp)
    (tmp / "ref.txt").write_text("")
    full = tmp / "full"
    C.relabel_dataset(model, full, root, None, [tmp / "ref.txt"], workers=1, verbose=False)
    want = pd.read_csv(full / "manifest.csv")
    # a run killed after 7 tiles, its last line cut mid-write
    lines = (full / "_relabel_journal.jsonl").read_text().splitlines()
    part = tmp / "part"
    part.mkdir()
    (part / "_relabel_journal.jsonl").write_text("\n".join(lines[:8]) + "\n" + lines[8][:20])
    C.relabel_dataset(model, part, root, None, [tmp / "ref.txt"], workers=1, verbose=False,
                      resume=True)
    got = pd.read_csv(part / "manifest.csv")
    pd.testing.assert_frame_equal(want.sort_values("id").reset_index(drop=True),
                                  got.sort_values("id").reset_index(drop=True))


def test_relabel_refuses_reviews_on_the_reserved_set():
    tmp = Path(tempfile.mkdtemp(prefix="hitl_corr_res_"))
    try:
        C.relabel_dataset(_model(tmp), tmp / "x", fixture(), corrections=tmp, exclude=(),
                          reserved=True, workers=1, verbose=False)
    except ValueError:
        return
    raise AssertionError("reserved relabel accepted corrections")


def main() -> int:
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_")]
    failed = 0
    t0 = time.time()
    for name, fn in tests:
        t = time.time()
        try:
            fn()
            print(f"  PASS {name}  ({time.time() - t:.1f} s)", flush=True)
        except Exception as exc:  # noqa: BLE001
            import traceback
            failed += 1
            print(f"  FAIL {name}: {type(exc).__name__}: {exc}", flush=True)
            traceback.print_exc()
    print(f"\n{len(tests) - failed}/{len(tests)} passed in {time.time() - t0:.0f} s")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
