"""The whole-slide non-liver filter (`mashpath.hitl.nonliver_slides`): the
image-only feature subset, the plain-array export of every model kind
(bit-for-bit against sklearn, NaNs included), the pickle remap, the
tissue-weighted slide fat, and the per-slide / per-batch aggregation.

    .venv/bin/python tests/test_nonliver_slides.py        # ~20 s on a laptop CPU

Reuses `tests/test_nonliver.py`'s synthetic fixture (liver / lung / black
tiles). No slide is read: the slide path needs an SVS, which the Fir smoke
test and the array job cover.
"""

from __future__ import annotations

import json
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
sys.path.insert(0, str(REPO / "tests"))

from mashpath.hitl import nonliver as N  # noqa: E402
from mashpath.hitl import nonliver_slides as S  # noqa: E402
from test_nonliver import FAST, _features  # noqa: E402


def _train_test():
    df = _features()
    return df[df["batch"] == "bA"], df[df["batch"] == "bB"]


def test_image_features_drop_teacher_and_stain_groups():
    names = N.feature_names(FAST)
    img = S.image_feature_names(FAST)
    assert not any(c.startswith("man_") or c.startswith(N.STAIN_PREFIX) for c in img)
    assert len(img) == len([c for c in names if not c.startswith(("man_", N.STAIN_PREFIX))])
    assert "tissue_frac" in img and "white_frac" in img and "lbp1_0" in img
    with_stain = S.image_feature_names(FAST, stain=True)
    assert len(with_stain) > len(img) and not any(c.startswith("man_") for c in with_stain)
    # order is the feature order `tile_features` produces
    assert img == [c for c in names if c in img]


def test_fit_image_model_uses_only_image_features_and_chooses_on_train():
    train, test = _train_test()
    nm, tr, te, cv = S.fit_image_model(train, FAST, test=test, verbose=False)
    assert nm.features == S.image_feature_names(FAST)
    assert not any(c.startswith("man_") for c in nm.features)
    assert cv["selected"] in ("hgb", "logistic", "mean") and 0 < cv["threshold"] < 1
    assert nm.threshold == N.choose_threshold(tr["y"], tr["p_oof"], FAST.min_precision)["f1"]
    # flipping the test labels changes neither the model nor the cut
    nm2, _, te2, _ = S.fit_image_model(train, FAST, test=test.assign(y=1 - test["y"]), verbose=False)
    assert nm2.threshold == nm.threshold
    np.testing.assert_allclose(te["p"], te2["p"])
    assert cv["test"]["y"]["auc"] > 0.9, cv["test"]["y"]


def test_array_export_matches_sklearn_for_every_kind_with_nans():
    train, test = _train_test()
    X_all = _features()
    rng = np.random.default_rng(0)
    for kind in ("hgb", "logistic", "mean"):
        cfg = N.NonliverConfig(**{**FAST.__dict__, "model": kind})
        nm, _, _, _ = S.fit_image_model(train, cfg, test=None, verbose=False)
        d = json.loads(json.dumps(S.export_arrays(nm)))        # through JSON, as it ships
        am = S.ArrayModel.from_dict(d)
        assert am.kind == kind and am.features == nm.features and am.threshold == nm.threshold
        assert am.cfg == nm.cfg
        p_sk = nm.proba(X_all)
        p_np = am.proba(X_all)
        assert np.max(np.abs(p_sk - p_np)) < 1e-9, (kind, np.max(np.abs(p_sk - p_np)))
        X = np.array(X_all[nm.features].to_numpy(np.float64), copy=True)
        X[rng.random(X.shape) < 0.3] = np.nan
        p_sk = nm.model.predict_proba(X)[:, 1]
        p_np = am.proba_array(X)
        assert np.max(np.abs(p_sk - p_np)) < 1e-9, (kind, "nan", np.max(np.abs(p_sk - p_np)))
    # an all-NaN row scores, and a table lacking a feature is refused
    assert np.isfinite(am.proba_array(np.full((1, len(am.features)), np.nan))).all()
    try:
        am.proba(X_all.drop(columns=[am.features[0]]))
    except KeyError:
        pass
    else:
        raise AssertionError("a table missing a feature was accepted")


def test_pickle_remap_loads_a_main_written_model():
    import pickle
    train, _ = _train_test()
    nm, _, _, _ = S.fit_image_model(train, N.NonliverConfig(**{**FAST.__dict__, "model": "mean"}),
                                    test=None, verbose=False)
    # emulate `python -m mashpath.hitl.nonliver fit`, where the classes live in __main__
    import __main__
    saved = {k: getattr(__main__, k, None) for k in ("NonliverModel", "NonliverConfig", "MeanModel")}
    for k in saved:
        setattr(__main__, k, getattr(N, k))
    try:
        nm.model.__class__ = type("MeanModel", (N.MeanModel,), {"__module__": "__main__"})
        __main__.MeanModel = nm.model.__class__
        with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as f:
            path = f.name
        with open(path, "wb") as f:
            pickle.dump(nm, f)
    finally:
        for k, v in saved.items():
            if v is None:
                delattr(__main__, k)
            else:
                setattr(__main__, k, v)
    loaded = S.load_model(path)
    assert isinstance(loaded.model, N.MeanModel) and loaded.threshold == nm.threshold
    os.unlink(path)


def test_slide_fat_is_tissue_weighted_and_skips_flagged():
    df = pd.DataFrame({"tissue_area_um2": [100.0, 300.0, 600.0, np.nan],
                       "macro_area_um2": [10.0, 0.0, 60.0, 5.0]})
    assert abs(S.slide_fat(df) - 70 / 1000) < 1e-12                     # the NaN row drops out
    assert abs(S.slide_fat(df, np.array([True, False, False, False])) - 60 / 900) < 1e-12
    assert np.isnan(S.slide_fat(df, np.array([True, True, True, True])))


def test_aggregate_joins_export_and_scores():
    root = Path(tempfile.mkdtemp(prefix="nlslides_"))
    thr = 0.5
    for slide, batch, ps in (("s1", "bA", [0.9, 0.1, 0.8, 0.2]), ("s2", "bA", [0.1, 0.2, 0.3, 0.4]),
                             ("s3", "bB", [0.95, 0.9, 0.1, 0.2])):
        d = root / slide
        d.mkdir()
        tiles = pd.DataFrame({"id": [f"{slide}__tile_x{i:06d}_y000000" for i in range(4)],
                              "tissue_area_um2": [100.0] * 4, "macro_area_um2": [10.0, 0.0, 10.0, 0.0],
                              "p_nonliver": ps})
        tiles["flagged"] = tiles["p_nonliver"] >= thr
        tiles.to_csv(d / S.TILES_CSV, index=False)
        fl = tiles["flagged"].to_numpy()
        s = {"slide": slide, "batch": batch, "n_candidates": 4, "n_tiles": 4, "n_errors": 0,
             "n_flagged": int(fl.sum()), "flagged_fraction": float(fl.mean()), "p_mean": float(np.mean(ps)),
             "n_p_gt_0_9": int((np.array(ps) > 0.9).sum()), "n_borderline": 0, "tissue_mm2_tiles": 4e-4,
             "tissue_mm2_flagged": float(fl.sum()) * 1e-4, "fat_all": S.slide_fat(tiles),
             "fat_kept": S.slide_fat(tiles, fl), "macro_count_all": 2, "macro_count_flagged": int(fl[[0, 2]].sum()),
             "threshold": thr, "seconds": 1.0, "seconds_tiles": 0.5, "tiles_per_s": 8.0, "workers": 2,
             "survey_macro_pct": 1.0}
        s["delta_pp"] = 100 * (s["fat_kept"] - s["fat_all"])
        (d / S.SUMMARY_JSON).write_text(json.dumps(s))
    exported = pd.DataFrame({"slide": ["s1", "s3"], "batch": ["bA", "bB"], "n_tiles": [2, 2], "n_flagged": [1, 2],
                             "flagged_fraction": [0.5, 1.0], "p_mean": [0.5, 0.9], "fat_all": [0.05, 0.1],
                             "fat_kept": [0.0, np.nan], "delta_pp": [-5.0, np.nan]})
    exported.to_csv(root / "slides.csv", index=False)
    scores = pd.DataFrame({"id": ["s1__tile_x000000_y000000", "s1__tile_x000002_y000000",
                                  "s3__tile_x000000_y000000", "s3__tile_x000001_y000000", "zz__tile"],
                           "slide": ["s1", "s1", "s3", "s3", "zz"], "batch": ["bA"] * 2 + ["bB"] * 2 + ["bC"],
                           "p_nonliver": [0.8, 0.9, 0.99, 0.1, 0.5], "flagged": [True, True, True, False, True]})
    scores.to_csv(root / "scores.csv", index=False)
    slides, batches = S.aggregate(root, root / "slides.csv", root / "scores.csv")
    assert slides["slide"].tolist() == ["s1", "s2", "s3"]
    s1 = slides.set_index("slide").loc["s1"]
    assert s1["n_flagged"] == 2 and abs(s1["fat_all"] - 0.05) < 1e-12 and abs(s1["fat_kept"] - 0.0) < 1e-12
    assert s1["export_n_flagged"] == 1 and s1["n_common"] == 2 and s1["flag_agree"] == 1.0
    s3 = slides.set_index("slide").loc["s3"]
    assert s3["n_common"] == 2 and s3["flag_agree"] == 0.5          # export flags one of its two, we flag both
    assert np.isnan(slides.set_index("slide").loc["s2", "n_common"]) or \
        slides.set_index("slide").loc["s2", "n_common"] == 0
    b = batches.set_index("batch")
    assert b.loc["bA", "n_slides"] == 2 and b.loc["bA", "n_flagged"] == 2 and b.loc["bB", "slides_with_flags"] == 1
    assert abs(b.loc["bA", "fat_all_mean"] - 0.05) < 1e-12 and abs(b.loc["bA", "survey_macro_mean"] - 1.0) < 1e-12
    assert "export_fat_all_mean" in b.columns and "flag_agree_mean" in b.columns


if __name__ == "__main__":
    t0 = time.time()
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            t1 = time.time()
            fn()
            print(f"  ok  {name}  ({time.time() - t1:.1f}s)")
    print(f"all passed in {time.time() - t0:.0f}s")
