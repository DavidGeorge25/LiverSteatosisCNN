"""The non-liver tile filter (`mashpath.hitl.nonliver`): features, targets,
the training-only threshold, the root check, the apply/montage outputs.

    .venv/bin/python tests/test_nonliver.py        # ~15 s on a laptop CPU

Fixture: 2 batches x 3 slides x 8 tiles of 128 px synthetic tissue -- "liver"
(pink with round white discs and sparse nuclei), "lung" (large irregular white
spaces leaving thin septa packed with small nuclei), and one black
scanner-background tile per slide. No real tile, no teacher.
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from mashpath.hitl import nonliver as N  # noqa: E402
from mashpath.hitl import schema  # noqa: E402

_FIX: dict = {}
FAST = N.NonliverConfig(max_iter=30, loso=False, folds=3, min_samples_leaf=5)


def _base(rng, size):
    img = np.zeros((size, size, 3), np.uint8)
    img[:] = (205, 120, 165)
    return np.clip(img + rng.normal(0, 6, img.shape), 0, 255).astype(np.uint8)


def draw_liver(seed: int, size: int = 128) -> np.ndarray:
    import cv2
    rng = np.random.default_rng(seed)
    img = _base(rng, size)
    for y in range(16, size - 8, 24):
        for x in range(16, size - 8, 24):
            c = (int(x + rng.integers(-3, 4)), int(y + rng.integers(-3, 4)))
            if rng.random() < 0.5:
                cv2.circle(img, c, int(rng.integers(5, 9)), (246, 244, 245), -1)
            cv2.circle(img, (c[0] + 9, c[1] + 9), 3, (70, 30, 110), -1)      # a nucleus
    return img


def draw_lung(seed: int, size: int = 128) -> np.ndarray:
    import cv2
    rng = np.random.default_rng(seed)
    img = _base(rng, size)
    for _ in range(26):                                   # big irregular spaces
        c = (int(rng.integers(0, size)), int(rng.integers(0, size)))
        ax = (int(rng.integers(10, 22)), int(rng.integers(8, 18)))
        cv2.ellipse(img, c, ax, float(rng.integers(0, 180)), 0, 360, (246, 244, 245), -1)
    strand = (img[..., 0] < 230)
    ys, xs = np.where(strand)
    for i in rng.permutation(len(ys))[:120]:              # septa full of small nuclei
        cv2.circle(img, (int(xs[i]), int(ys[i])), 2, (70, 30, 110), -1)
    return img


def fixture() -> Path:
    if "root" in _FIX:
        return _FIX["root"]
    import cv2
    root = Path(tempfile.mkdtemp(prefix="nonliver_"))
    for d in ("images", "tissue"):
        (root / d).mkdir()
    rows, k = [], 0
    for b in ("bA", "bB"):
        for s in range(3):
            slide = f"{b}_s{s}"
            for t in range(8):
                k += 1
                kind = "black" if t == 7 else "lung" if t % 3 == 0 else "liver"
                rgb = (np.zeros((128, 128, 3), np.uint8) if kind == "black"
                       else draw_lung(k) if kind == "lung" else draw_liver(k))
                tid = f"{slide}__tile_x{t:03d}"
                cv2.imwrite(str(root / "images" / f"{tid}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                tissue = np.full((128, 128), 255, np.uint8)
                if t == 6:                                 # an edge tile: half background
                    tissue[:, 64:] = 0
                cv2.imwrite(str(root / "tissue" / f"{tid}.png"), tissue)
                rows.append({"id": tid, "slide": slide, "batch": b, "mpp": 0.4953,
                             "tissue_fraction": float((tissue > 0).mean()),
                             "fat_fraction": 0.3 if kind == "lung" else 0.05 if kind == "liver" else 0.0,
                             "label_px": 100, "any_px": 200, "unanimous_of_any": 0.5,
                             "contested_of_label": 0.2, "kind": kind})
    pd.DataFrame(rows).to_csv(root / "manifest.csv", index=False)
    _FIX["root"] = root
    return root


def _features() -> pd.DataFrame:
    if "feats" not in _FIX:
        root = fixture()
        man = pd.read_csv(root / "manifest.csv")
        df = N.compute_features(man["id"].tolist(), root, FAST, workers=1, verbose=False)
        df = df.merge(man[["id", "kind"]].rename(columns={"id": "tile_id"}), on="tile_id")
        df["y"] = (df["kind"] != "liver").astype(int)     # lung and black are not liver
        _FIX["feats"] = df
    return _FIX["feats"].copy()


# ---------------------------------------------------------------------------

def test_features_are_finite_and_shape_stable():
    f_liver = N.tile_features(draw_liver(1), np.ones((128, 128), bool), 0.4953, {"fat_fraction": 0.05})
    f_lung = N.tile_features(draw_lung(2), np.ones((128, 128), bool), 0.4953)
    f_black = N.tile_features(np.zeros((128, 128, 3), np.uint8), np.ones((128, 128), bool), 0.4953)
    f_none = N.tile_features(draw_liver(3), np.zeros((128, 128), bool), 0.4953)
    keys = list(f_liver)
    assert keys == list(f_lung) == list(f_black) == list(f_none), "feature keys differ between tiles"
    assert len(keys) > 50
    assert all(isinstance(v, float) for v in f_liver.values())
    robust = [k for k in keys if not k.startswith(N.STAIN_PREFIX) and not k.startswith("man_")]
    bad = [k for k in robust if not np.isfinite(f_liver[k])]
    assert not bad, f"non-finite on a plain liver tile: {bad}"
    bad = [k for k in robust if not np.isfinite(f_lung[k])]
    assert not bad, f"non-finite on a lung tile: {bad}"
    # manifest-less call: the teacher group is NaN, nothing else is
    assert np.isnan(f_lung["man_fat_fraction"]) and f_liver["man_fat_fraction"] == 0.05
    # no tissue: tissue-dependent quantities are NaN, not an exception
    assert f_none["tissue_frac"] == 0.0 and np.isnan(f_none["white_frac"])
    # the black tile is dark and has no white
    assert f_black["dark_frac"] > 0.99 and f_black["white_frac"] == 0.0
    # and the lung-like tile reads as lung on the intended axes
    assert f_lung["white_frac"] > f_liver["white_frac"]
    assert f_lung["strand_thin4"] > f_liver["strand_thin4"]
    assert f_lung["nuc_per_mm2"] > f_liver["nuc_per_mm2"]


def test_feature_columns_split_the_stain_group():
    df = _features()
    robust = N.feature_columns(df)
    with_stain = N.feature_columns(df, stain=True)
    assert not any(c.startswith(N.STAIN_PREFIX) for c in robust)
    assert len(with_stain) > len(robust)
    # nothing merged in beside the features (labels, ids, the fixture's `kind`) is a feature
    for c in ("y", "slide", "batch", "tile_id", "kind"):
        assert c not in with_stain, c
    assert set(with_stain) <= set(df.columns)
    assert len(df) == 48 and df["tile_id"].is_unique
    # a stale table (a feature missing) is refused, not silently narrowed
    try:
        N.feature_columns(df.drop(columns=["white_frac"]))
    except KeyError:
        return
    raise AssertionError("a table missing a feature was accepted")


def test_targets_any_and_both_reads():
    def rec(tid, rid, q=None):
        r = schema.Correction(tile_id=tid, reviewer_id=rid, reviewer_kind="model",
                              round="r1_model", teacher="v4")
        if q:
            r.tile_calls["quality"] = q
        return r
    recs = [rec("t1", "model:x/refine_001a", "ok"),
            rec("t2", "model:x/refine_001a", "nonliver"),
            rec("t3", "model:x/reference_A_001a", "nonliver"), rec("t3", "model:x/reference_B_002a", "edge"),
            rec("t4", "model:x/reference_A_001a", "unusable"), rec("t4", "model:x/reference_B_002a", "nonliver"),
            rec("t5", "model:x/refine_002a")]                        # no quality call
    tg = N.tile_targets(recs, ["t1", "t2", "t5"], ["t3", "t4"]).set_index("tile_id")
    assert "t5" not in tg.index
    assert tg.loc["t1", ["y_any", "y_both"]].tolist() == [0, 0]
    assert tg.loc["t2", ["y_any", "y_both", "set"]].tolist() == [1, 1, "refine"]
    assert tg.loc["t3", ["y_any", "y_both", "n_reads", "set"]].tolist() == [1, 0, 2, "reference"]
    assert tg.loc["t4", ["y_any", "y_both", "nonliver", "unusable"]].tolist() == [1, 1, 1, 1]


def test_threshold_is_chosen_on_training_reads_only():
    df = _features()
    train = df[df["batch"] == "bA"]
    test = df[df["batch"] == "bB"]
    m0, tr0, _, cv0 = N.fit_model(train, FAST, test=None, verbose=False)
    m1, tr1, te1, cv1 = N.fit_model(train, FAST, test=test, verbose=False)
    # flipping every test label must change nothing about the model or its cut
    flipped = test.assign(y=1 - test["y"])
    m2, tr2, te2, cv2 = N.fit_model(train, FAST, test=flipped, verbose=False)
    assert m0.threshold == m1.threshold == m2.threshold
    assert cv0["threshold"] == cv1["threshold"]
    np.testing.assert_allclose(tr0["p_oof"], tr1["p_oof"])
    np.testing.assert_allclose(te1["p"], te2["p"])
    assert m1.threshold == N.choose_threshold(tr1["y"], tr1["p_oof"], FAST.min_precision)["f1"]
    # the training set's OOF probabilities, not the test set's, define it
    assert "test" in cv1 and cv1["test"]["y"]["n"] == len(test)
    # and the fixture is learnable: held-out AUC well above chance
    assert cv1["test"]["y"]["auc"] > 0.9, cv1["test"]["y"]


def test_model_choice_is_made_on_training_oof_and_the_mean_pickles():
    import dataclasses
    df = _features()
    train = df[df["batch"] == "bA"]
    _, _, _, cv = N.fit_model(train, FAST, verbose=False)
    assert cv["selected"] in ("hgb", "logistic", "mean")
    best = max(cv["selection"], key=lambda k: cv["selection"][k]["f1"])
    assert cv["selected"] == best
    assert cv["threshold"] == cv["selection"][best]["threshold"]
    cfg = dataclasses.replace(FAST, model="mean")
    nm, tr, te, cv2 = N.fit_model(train, cfg, test=df[df["batch"] == "bB"], verbose=False)
    assert cv2["selected"] == "mean" and nm.meta["kind"] == "mean"
    assert cv2["test"]["importance"] and cv2["test"]["importance"][0]["auc_drop"] >= 0
    assert isinstance(nm.model, N.MeanModel)
    X = train[nm.features].to_numpy(float)
    parts = [m.predict_proba(X)[:, 1] for m in nm.model.parts]
    np.testing.assert_allclose(nm.proba(train), np.mean(parts, axis=0))
    np.testing.assert_allclose(tr["p_oof"], (tr["p_oof_hgb"] + tr["p_oof_logit"]) / 2)
    tmp = Path(tempfile.mkdtemp(prefix="nonliver_mean_"))
    nm.save(tmp / "model.pkl")
    np.testing.assert_allclose(N.NonliverModel.load(tmp / "model.pkl").proba(train), nm.proba(train))


def test_apply_refuses_a_root_without_tissue_masks():
    import shutil
    root = fixture()
    bare = Path(tempfile.mkdtemp(prefix="nonliver_bare_"))
    shutil.copy(root / "manifest.csv", bare / "manifest.csv")
    shutil.copytree(root / "images", bare / "images")
    df = _features()
    nm, *_ = N.fit_model(df[df["batch"] == "bA"], FAST, verbose=False)
    for fn in (lambda: N.apply_dataset(nm, bare, workers=1, verbose=False),
               lambda: N.compute_features(["bA_s0__tile_x000"], bare, FAST, workers=1, verbose=False)):
        try:
            fn()
        except FileNotFoundError as e:
            assert "tissue" in str(e)
            continue
        raise AssertionError("a root without tissue/ was accepted")
    (bare / "tissue").mkdir()                                    # present but empty
    try:
        N.apply_dataset(nm, bare, workers=1, verbose=False)
    except FileNotFoundError:
        return
    raise AssertionError("a root with an empty tissue/ was accepted")


def test_apply_scores_every_tile_and_summarises_slides():
    root = fixture()
    df = _features()
    nm, *_ = N.fit_model(df, FAST, verbose=False)
    tmp = Path(tempfile.mkdtemp(prefix="nonliver_model_"))
    nm.save(tmp / "model.pkl")
    back = N.NonliverModel.load(tmp / "model.pkl")
    np.testing.assert_allclose(back.proba(df), nm.proba(df))
    scores, slides, batches = N.apply_dataset(back, root, df, workers=1, verbose=False)
    man = pd.read_csv(root / "manifest.csv")
    assert list(scores.columns) == ["id", "slide", "batch", "p_nonliver", "flagged"]
    assert len(scores) == len(man) and set(scores["id"]) == set(man["id"])
    assert scores["flagged"].dtype == bool
    assert (scores["flagged"] == (scores["p_nonliver"] >= back.threshold)).all()
    for c in ("slide", "batch", "n_tiles", "n_flagged", "flagged_fraction", "fat_all", "fat_kept", "delta_pp"):
        assert c in slides.columns, c
    assert slides["n_tiles"].sum() == len(man) and len(slides) == 6
    assert (slides["n_flagged"] <= slides["n_tiles"]).all()
    assert batches["n_flagged"].sum() == scores["flagged"].sum()
    # fat_all is the tissue-weighted manifest fat fraction, and dropping the
    # (high-fat) lung tiles cannot raise it on a slide where only they are flagged
    m = man.set_index("id")
    s0 = slides.iloc[0]
    d = scores[scores["slide"] == s0["slide"]].join(m[["tissue_fraction", "fat_fraction"]], on="id")
    want = (d["tissue_fraction"] * d["fat_fraction"]).sum() / d["tissue_fraction"].sum()
    assert abs(s0["fat_all"] - want) < 1e-9
    # a tile the model never saw as a feature row is computed on the fly
    scores2, _, _ = N.apply_dataset(back, root, None, workers=1, verbose=False)
    np.testing.assert_allclose(scores2["p_nonliver"], scores["p_nonliver"], atol=1e-4)
    # montage draws the flagged rows plus the borderline rows
    fig = N.montage(scores, root, tmp / "montage.png", back.threshold, per_row=4, size=64)
    assert fig.exists() and fig.stat().st_size > 1000
    # the eval markdown renders from the cv dict
    _, _, _, cv = N.fit_model(df[df["batch"] == "bA"], FAST, test=df[df["batch"] == "bB"], verbose=False)
    md = N.eval_markdown(cv, FAST)
    assert "REFERENCE" in md and "Permutation importance" in md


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
