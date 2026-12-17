"""The U-Net's plumbing: the parts that are silently wrong rather than loud.

Runs under plain python (no pytest, no GPU):

    python tests/test_unet.py

Synthetic 32 px tiles written to a temp directory. Nothing here trains a model
worth anything -- the point is the three places where a mistake produces
numbers that look fine:

  order      `predict_frame` joins each prediction to a tissue mask BY ROW
             ORDER. If the evaluation dataset ever shuffled, every tile would
             be masked with a different tile's tissue and the fat fractions
             would still look plausible.
  tissue     the teacher measures fat inside tissue only. A student scored on
             the whole tile is scored on a bigger canvas, and since glass is
             white the difference is systematic, not noise.
  weighting  a confidence-weighted loss that silently ignored its weights
             would train fine and report a normal loss curve.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import numpy as np

os.environ.setdefault("KERAS_BACKEND", "tensorflow")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from mashpath.train.unet import (UNetConfig, _dev_split, build_unet,  # noqa: E402
                                 dice, make_dataset, make_loss, predict_frame,
                                 soft_dice_loss, weighted_bce)

SIZE = 32


def _fixture(n: int = 6, tissue_fraction: float = 0.5) -> tuple[Path, pd.DataFrame]:
    """A tiny dataset on disk. Left half of every tile is tissue; the model
    under test predicts fat everywhere, so anything counted outside that half
    is the bug."""
    import cv2
    root = Path(tempfile.mkdtemp())
    for sub in ("images", "labels", "confidence", "tissue"):
        (root / sub).mkdir()
    cut = int(SIZE * tissue_fraction)
    rows = []
    for i in range(n):
        stem = f"s{i:02d}__tile"
        img = np.full((SIZE, SIZE, 3), 200, np.uint8)
        lab = np.zeros((SIZE, SIZE), np.uint8); lab[:, :cut // 2] = 255
        con = np.full((SIZE, SIZE), 255, np.uint8)
        tis = np.zeros((SIZE, SIZE), np.uint8); tis[:, :cut] = 255
        for sub, a in (("images", img), ("labels", lab),
                       ("confidence", con), ("tissue", tis)):
            arr = a if a.ndim == 3 else np.dstack([a, a, a])
            cv2.imwrite(str(root / sub / f"{stem}.png"),
                        cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))
        rows.append({"id": stem, "slide": f"s{i:02d}", "batch": f"B{i % 2}",
                     "cohort": "positive", "diet": "nash" if i % 2 else "chow",
                     "tile_size": SIZE, "tissue_fraction": tissue_fraction,
                     "fat_fraction": 0.5})
    return root, pd.DataFrame(rows)


class _AllFat:
    """Stands in for a trained model: predicts fat on every pixel."""
    def predict_on_batch(self, xb):
        n = int(np.asarray(xb).shape[0])
        return np.ones((n, SIZE, SIZE, 1), np.float32)


def test_predictions_are_confined_to_tissue():
    root, df = _fixture(tissue_fraction=0.5)
    out = predict_frame(_AllFat(), df, root, UNetConfig(), batch_size=2)
    expected = SIZE * (SIZE // 2)          # the left half only
    assert (out["pred_label_px"] == expected).all(), \
        f"expected {expected} px inside tissue, got {out['pred_label_px'].tolist()}"
    # And the fraction is then over tissue area, so a model that fills the
    # tissue reads 1.0 -- never more.
    assert np.allclose(out["pred_fat_fraction"], 1.0), \
        f"fat fraction outside [0,1]: {out['pred_fat_fraction'].tolist()}"


def test_a_missing_tissue_directory_is_loud():
    root, df = _fixture()
    import shutil
    shutil.rmtree(root / "tissue")
    out = predict_frame(_AllFat(), df, root, UNetConfig(), batch_size=2)
    assert (out["pred_fat_fraction"] > 1.0).all(), \
        "without tissue masks the whole tile is counted; that must be visible"


def test_the_evaluation_dataset_does_not_shuffle():
    """Load-bearing: predict_frame joins tissue masks by row order."""
    root, df = _fixture(n=6)
    ds = make_dataset(df, root, UNetConfig(), training=False, batch_size=1)
    seen = []
    for xb, yb, _ in ds:
        seen.append(float(np.asarray(yb).sum()))
    assert len(seen) == len(df)
    # Every fixture tile is identical, so order cannot be checked by content.
    # Check the property directly instead: two passes must agree element-wise,
    # which a shuffled pipeline with reshuffle_each_iteration would fail.
    again = [float(np.asarray(y).sum())
             for _, y, _ in make_dataset(df, root, UNetConfig(),
                                         training=False, batch_size=1)]
    assert seen == again, "the evaluation pipeline is not order-stable"


def test_the_loss_actually_uses_its_weights():
    import keras.ops as K
    y = K.convert_to_tensor(np.ones((1, 4, 4, 1), np.float32))
    p = K.convert_to_tensor(np.full((1, 4, 4, 1), 0.1, np.float32))
    w_all = K.convert_to_tensor(np.ones((1, 4, 4, 1), np.float32))
    w_half = K.convert_to_tensor(
        np.array([[1, 1, 0, 0]] * 4, np.float32).reshape(1, 4, 4, 1))
    # Same predictions everywhere, so a weighted MEAN is unchanged by masking
    # half the pixels -- that is the invariant. What must NOT happen is the
    # weights being ignored: make half the pixels easy and confirm the weighted
    # loss tracks only the hard ones.
    p2 = np.full((1, 4, 4, 1), 0.1, np.float32)
    p2[:, :, 2:, :] = 0.99
    p2 = K.convert_to_tensor(p2)
    hard_only = float(weighted_bce(y, p2, w_half))
    everything = float(weighted_bce(y, p2, w_all))
    assert hard_only > everything + 0.5, \
        (f"weights were ignored: masking the easy half gave {hard_only:.3f} "
         f"against {everything:.3f} for all pixels")


def _weights_from_dataset(confidence: np.ndarray, cfg: UNetConfig) -> np.ndarray:
    """Run one confidence map through `make_dataset` and return the weight the
    loss would actually receive -- the transform under test lives in the input
    pipeline, not in the loss."""
    import cv2

    root = Path(tempfile.mkdtemp())
    n = confidence.shape[0]
    for d in ("images", "labels", "confidence", "tissue"):
        (root / d).mkdir(parents=True, exist_ok=True)
    stem = "t0"
    cv2.imwrite(str(root / "images" / f"{stem}.png"),
                np.zeros((n, n, 3), np.uint8))
    cv2.imwrite(str(root / "labels" / f"{stem}.png"),
                ((confidence >= 0.5) * 255).astype(np.uint8))
    cv2.imwrite(str(root / "confidence" / f"{stem}.png"),
                np.clip(confidence * 255, 0, 255).astype(np.uint8))
    cv2.imwrite(str(root / "tissue" / f"{stem}.png"),
                np.full((n, n), 255, np.uint8))
    df = pd.DataFrame([{"id": stem, "tile_size": n, "tissue_fraction": 1.0,
                        "fat_fraction": 0.0, "slide": "s", "batch": "b"}])
    ds = make_dataset(df, root, cfg, training=False, batch_size=1)
    for _, _, w in ds:
        return np.asarray(w)[0, ..., 0]
    raise AssertionError("dataset produced nothing")


def test_the_dataset_hands_the_loss_the_raw_vote_fraction():
    """The two loss terms need different weights, so the transform belongs in
    `make_loss`. A dataset that had already collapsed the vote fraction into
    one of them could not give the other what it needs."""
    conf = np.zeros((8, 8), np.float32)
    conf[0, :] = 1.0
    conf[1, :] = 0.5
    w = _weights_from_dataset(conf, UNetConfig())
    assert w[4, 4] == 0.0, f"expected the raw vote fraction, got {w[4, 4]}"
    assert w[0, 0] > 0.9
    assert 0.4 < w[1, 0] < 0.6


def _fixture_loss_inputs(n=32):
    conf = np.zeros((n, n), np.float32)
    conf[:4, :4] = 1.0                       # a small real droplet
    label = (conf >= 0.5).astype(np.float32)
    good = label.copy()
    bad = label.copy()
    bad[16:28, 16:28] = 1.0                  # invented, all at confidence 0
    return conf, label, good, bad


def _ev(cfg, label, conf, pred):
    import keras.ops as K
    loss = make_loss(cfg)
    return float(loss(K.convert_to_tensor(label[None, ..., None]),
                      K.convert_to_tensor(pred[None, ..., None].astype(np.float32)),
                      K.convert_to_tensor(conf[None, ..., None])))


def test_inventing_fat_on_rejected_tissue_costs_something():
    """The property the whole weighting question is about: painting fat where
    the ensemble unanimously said background must move the loss."""
    conf, label, good, bad = _fixture_loss_inputs()
    penalty = (_ev(UNetConfig(), label, conf, bad)
               - _ev(UNetConfig(), label, conf, good))
    assert penalty > 1e-3, (
        f"inventing 144 px of fat on unanimously-background tissue cost "
        f"{penalty:.3e}")


def test_the_published_folds_weighting_is_still_reachable_and_still_blind():
    """The first eight folds were designed with the vote fraction in the BCE
    (and, under Keras 3, actually trained unweighted -- see
    `UNetConfig.legacy_batch_weight`); the first eight PACKED folds (r1_v4,
    r1_v5) had it weighting both Dice sums as well. Each design stays
    available by name, including the blindness, so it can be compared with
    what replaced it."""
    conf, label, good, bad = _fixture_loss_inputs()
    cfg = UNetConfig(weight_mode="vote_fraction", dice_target="vote_weighted")
    d = _ev(cfg, label, conf, bad) - _ev(cfg, label, conf, good)
    assert abs(d) < 1e-9, f"the vote_fraction path should be blind here: {d:.3e}"


def test_the_dice_term_sees_fat_invented_on_unanimous_background():
    """The r1 packed folds' Dice weighted both sums by the vote fraction, so
    `sum(w*p)` ran over the voted pixels only and fat invented where every
    member said background cost the term nothing -- the BCE alone carried
    the false positives, at 1/N of a tile each, and the folds over-predicted.
    Against the vote fraction as a soft target, `sum(p)` is over every pixel."""
    import keras.ops as K
    from mashpath.train.unet import soft_label_dice_loss
    conf, label, good, bad = _fixture_loss_inputs()
    v = K.convert_to_tensor(conf[None, ..., None])
    y = K.convert_to_tensor(label[None, ..., None])
    pg, pb = (K.convert_to_tensor(a[None, ..., None]) for a in (good, bad))
    blind = float(soft_dice_loss(y, pb, v)) - float(soft_dice_loss(y, pg, v))
    assert abs(blind) < 1e-9, f"fixture no longer shows the r1 blindness: {blind:.2e}"
    seen = float(soft_label_dice_loss(v, pb)) - float(soft_label_dice_loss(v, pg))
    assert seen > 0.5, f"144 invented px on a 16 px droplet cost only {seen:.3f}"
    # And it is the shipped default: the whole loss moves by at least that much.
    d = _ev(UNetConfig(), label, conf, bad) - _ev(UNetConfig(), label, conf, good)
    assert d > 0.5, f"make_loss moved by only {d:.3f}"


def test_a_contested_pixel_counts_in_proportion_to_its_votes():
    """Predicting fat on a pixel 8 of 9 members voted for must cost less than
    predicting it on one 2 of 9 did; a binary vote map must give exactly the
    legacy folds' unweighted Dice."""
    import keras.ops as K
    from mashpath.train.unet import soft_label_dice_loss
    n = 16
    conf = np.zeros((n, n), np.float32)
    conf[:4, :4] = 1.0
    conf[8, 8] = 8 / 9
    conf[8, 10] = 2 / 9
    def with_fat_at(r, c):
        p = (conf >= 0.5).astype(np.float32); p[r, c] = 1.0
        return float(soft_label_dice_loss(K.convert_to_tensor(conf[None, ..., None]),
                                          K.convert_to_tensor(p[None, ..., None])))
    assert with_fat_at(8, 8) < with_fat_at(8, 10) < with_fat_at(12, 12)
    binary = (conf >= 0.5).astype(np.float32)
    rng = np.random.default_rng(1)
    p = K.convert_to_tensor(rng.random((1, n, n, 1)).astype(np.float32))
    yb = K.convert_to_tensor(binary[None, ..., None])
    assert abs(float(soft_label_dice_loss(yb, p)) - float(soft_dice_loss(yb, p))) < 1e-6


def test_the_hard_target_is_the_legacy_dice_beside_the_weighted_bce():
    """`dice_target="hard"` is the control: the legacy folds' unweighted Dice
    with the certainty-weighted BCE in front of it. Its Dice term must not
    see the vote fraction at all, and must still charge for invented fat."""
    import keras.ops as K
    conf, label, good, bad = _fixture_loss_inputs()
    soft_conf = conf.copy(); soft_conf[:4, :4] = 0.6          # a contested droplet
    cfg = UNetConfig(dice_target="hard")
    def dice_part(c):
        return _ev(cfg, label, c, good) - _ev(UNetConfig(dice_target="hard", dice_weight=0), label, c, good)
    assert abs(dice_part(conf) - dice_part(soft_conf)) < 1e-6, "hard Dice read the vote fraction"
    want = float(soft_dice_loss(K.convert_to_tensor(label[None, ..., None]),
                                K.convert_to_tensor(good[None, ..., None])))
    assert abs(dice_part(conf) - want) < 1e-6
    assert _ev(cfg, label, conf, bad) - _ev(cfg, label, conf, good) > 0.5


def test_the_dice_term_does_not_depend_on_the_weight_mode():
    """`weight_mode` is about the BCE weight. Whatever it is set to, the Dice
    term must be the same number -- the thing that went wrong once was the
    Dice being handed certainty, which saturates it on an empty label."""
    conf, label, good, bad = _fixture_loss_inputs()
    pred = np.full_like(label, 0.02); pred[:4, :4] = 0.9
    def dice_part(mode):
        return (_ev(UNetConfig(weight_mode=mode), label, conf, pred)
                - _ev(UNetConfig(weight_mode=mode, dice_weight=0), label, conf, pred))
    assert abs(dice_part("certainty") - dice_part("vote_fraction")) < 1e-6


def test_without_confidence_the_dice_target_is_the_hard_label():
    """`--no-confidence` hands the loss a map of ones in place of the vote
    fraction. That is a weight, not a label: a soft target of all ones would
    ask for fat on every pixel."""
    import keras.ops as K
    conf, label, good, bad = _fixture_loss_inputs()
    ones = np.ones_like(conf)
    cfg = UNetConfig(confidence_weighting=False)
    got = _ev(cfg, label, ones, good) - _ev(UNetConfig(confidence_weighting=False, dice_weight=0), label, ones, good)
    want = float(soft_dice_loss(K.convert_to_tensor(label[None, ..., None]),
                                K.convert_to_tensor(good[None, ..., None])))
    assert abs(got - want) < 1e-6, (got, want)
    assert got < 0.1, f"a perfect prediction scored Dice loss {got:.3f} without confidence"


def test_an_output_pixel_maps_to_its_input_pixel():
    """'same' padding throughout, or a predicted mask is offset from the
    pseudo-label it is scored against and every Dice is quietly wrong."""
    m = build_unet(UNetConfig(base_filters=4, depth=2))
    x = np.zeros((1, 64, 64, 3), np.float32)
    assert m.predict(x, verbose=0).shape[1:3] == (64, 64)


def test_two_empty_masks_agree():
    assert dice(np.zeros((8, 8)), np.zeros((8, 8))) == 1.0
    assert dice(np.ones((8, 8)), np.zeros((8, 8))) == 0.0


def test_cross_entropy_is_happy_with_an_empty_prediction_and_dice_is_not():
    """The collapse guard, and the reason the loss has two terms.

    Fat is ~5% of the pixels in a positive tile. Predicting nothing everywhere
    is cheap under cross-entropy, and the first smoke run did exactly that:
    four epochs, falling train and validation loss, every predicted fat
    fraction 0.000. It reads as a working run until someone looks at a
    prediction, which is why this is pinned rather than trusted."""
    import keras.ops as K
    y = np.zeros((1, 16, 16, 1), np.float32)
    y[:, :4, :4, :] = 1.0                       # a 6.25%-positive tile
    empty = np.full((1, 16, 16, 1), 1e-4, np.float32)
    yt, pt = K.convert_to_tensor(y), K.convert_to_tensor(empty)

    bce = float(weighted_bce(yt, pt))
    dl = float(soft_dice_loss(yt, pt))
    assert bce < 0.6, f"cross-entropy should find the empty mask cheap, got {bce:.3f}"
    # Not 1.0: the smoothing constant of 1.0 (see `soft_dice_loss`) softens the
    # empty case in proportion to how much label there is -- here 16 positive
    # pixels, giving 1 - 1/17. The property under test is that Dice is large
    # where cross-entropy is small, and it is: 0.94 against 0.58.
    assert dl > 0.9, f"Dice should reject the empty mask, got {dl:.3f}"
    assert dl > bce + 0.3, \
        f"Dice {dl:.3f} is not clearly rejecting where BCE {bce:.3f} accepts"

    combined = float(make_loss(UNetConfig(dice_weight=1.0))(yt, pt))
    plain = float(make_loss(UNetConfig(dice_weight=0.0))(yt, pt))
    assert combined > plain + 0.9, \
        f"the Dice term is not reaching the loss: {combined:.3f} vs {plain:.3f}"


def test_a_perfect_prediction_costs_almost_nothing():
    import keras.ops as K
    y = np.zeros((1, 16, 16, 1), np.float32)
    y[:, :4, :4, :] = 1.0
    good = np.clip(y, 1e-4, 1 - 1e-4)
    loss = float(make_loss(UNetConfig())(K.convert_to_tensor(y),
                                         K.convert_to_tensor(good)))
    assert loss < 0.02, f"a near-perfect prediction should be cheap, got {loss:.4f}"


def _train_frame() -> pd.DataFrame:
    rows = []
    for b, n_slides in (("B1", 10), ("B2", 8), ("B3", 6)):
        for i in range(n_slides):
            neg = i < 3
            for t in range(4):
                rows.append({"slide": f"{b}_s{i}", "batch": b, "id": f"{b}_s{i}_{t}",
                             "is_negative": neg})
    return pd.DataFrame(rows)


def test_the_dev_split_never_puts_a_slide_on_both_sides():
    fit, dev = _dev_split(_train_frame(), 0.2, 0)
    overlap = set(fit["slide"]) & set(dev["slide"])
    assert not overlap, f"slides on both sides: {sorted(overlap)}"
    assert len(fit) + len(dev) == len(_train_frame())


def test_the_dev_split_covers_every_training_batch_and_both_classes():
    """A dev set missing a staining run selects the checkpoint on a narrower
    distribution than the model is training on; one missing the negatives
    selects it on data where predicting fat everywhere is never punished."""
    _, dev = _dev_split(_train_frame(), 0.2, 0)
    assert set(dev["batch"]) == {"B1", "B2", "B3"}, sorted(set(dev["batch"]))
    per_slide = dev.groupby("slide")["is_negative"].first()
    assert per_slide.any() and (~per_slide).any(), \
        f"dev is single-class: {per_slide.value_counts().to_dict()}"


def test_the_dev_split_never_consumes_a_whole_stratum():
    """With one slide in a stratum, taking `fraction` of it must still leave
    something to fit on rather than moving the only slide to dev."""
    tiny = pd.DataFrame([{"slide": "only", "batch": "B9", "id": "x",
                          "is_negative": False}])
    fit, dev = _dev_split(pd.concat([_train_frame(), tiny], ignore_index=True),
                          0.5, 0)
    assert "only" in set(fit["slide"]), "the lone slide of a stratum went to dev"


def test_an_empty_label_has_no_cliff_to_fall_off():
    """With a 1e-6 epsilon the empty-label Dice keeps falling as outputs are
    driven toward 1e-12, so the model is rewarded for numerical extremity
    rather than segmentation -- measured at val_loss 0.0013 on a held-out
    batch that is 67% empty labels. Smoothing of 1.0 makes it degrade
    smoothly instead."""
    import keras.ops as K
    sh = (1, 32, 32, 1)
    y = K.convert_to_tensor(np.zeros(sh, np.float32))
    w = K.convert_to_tensor(np.ones(sh, np.float32))
    losses = [float(soft_dice_loss(y, K.convert_to_tensor(np.full(sh, v, np.float32)), w))
              for v in (1e-9, 1e-4, 1e-2, 1e-1)]
    assert losses == sorted(losses), f"not monotone in the prediction mass: {losses}"
    # The step from "essentially zero" to "a little" must be small, not a cliff.
    assert losses[1] - losses[0] < 0.2, f"cliff between 1e-9 and 1e-4: {losses}"



# ---- the weight must reach the gradient THROUGH model.fit ----------------------
#
# Everything above calls the loss directly, with the weight as a third
# argument -- which works, and is why none of it caught that Keras 3's `fit`
# never makes that call. It calls fn(y_true, y_pred) and scales the result by
# the batch-mean weight (docs/STEATOSIS_EXPERT_LOOP.md §9). These tests take
# one optimizer step through `fit` itself and compare the weights it leaves.

def _one_step(cfg: UNetConfig, x, y, w, packed: bool = True) -> np.ndarray:
    """Weights of a tiny U-Net after ONE SGD step on one batch, from a fixed
    initialisation. `packed=False` is the pre-fix path: (x, y, w) straight
    into `fit`, so Keras treats w as sample_weight."""
    import keras
    import tensorflow as tf
    from mashpath.train.unet import pack_weights
    keras.utils.set_random_seed(0)
    m = build_unet(UNetConfig(base_filters=2, depth=1, dropout=0.0))
    m.compile(optimizer=keras.optimizers.SGD(0.5), loss=make_loss(cfg))
    ds = tf.data.Dataset.from_tensor_slices((x, y, w)).batch(len(x))
    m.fit(pack_weights(ds) if packed else ds, epochs=1, verbose=0, shuffle=False)
    return np.concatenate([np.ravel(v) for v in m.get_weights()])


def _step_inputs(n: int = 2, size: int = 16):
    rng = np.random.default_rng(0)
    x = rng.random((n, size, size, 3)).astype(np.float32)
    y = np.zeros((n, size, size, 1), np.float32)
    y[:, 2:6, 2:6] = 1.0
    w = np.zeros_like(y)
    w[:, 2:6, 2:6] = 1.0                         # a unanimous droplet ...
    w[:, 8:, 8:] = 0.5                           # ... and a contested quadrant
    return x, y, w


def test_fit_ignores_labels_where_the_weight_is_zero():
    """Change the label only where the weight is 0: the update must not move.
    vote_fraction mode, where both terms take w itself, so w == 0 means the
    pixel is in neither numerator nor normaliser of either term."""
    cfg = UNetConfig(weight_mode="vote_fraction")
    x, y, w = _step_inputs()
    y2 = y.copy()
    y2[:, 10:14, 0:4] = 1.0                      # invented, at w == 0
    a, b = _one_step(cfg, x, y, w), _one_step(cfg, x, y2, w)
    assert np.allclose(a, b, atol=1e-7, rtol=0), \
        f"zero-weight pixels moved the update by {np.abs(a - b).max():.2e}"
    # The pre-fix path saw those pixels at full weight: the label change moves it.
    a0, b0 = (_one_step(cfg, x, y, w, packed=False),
              _one_step(cfg, x, y2, w, packed=False))
    assert np.abs(a0 - b0).max() > 1e-5, "fixture no longer shows the old bug"


def test_the_two_weight_modes_now_train_differently():
    x, y, w = _step_inputs()
    cert = _one_step(UNetConfig(weight_mode="certainty"), x, y, w)
    vote = _one_step(UNetConfig(weight_mode="vote_fraction"), x, y, w)
    assert np.abs(cert - vote).max() > 1e-5, "weight_mode does not reach the gradient"
    # Before the fix they were identical: the loss never saw a weight, so the
    # mode switch inside it had nothing to act on.
    c0 = _one_step(UNetConfig(weight_mode="certainty"), x, y, w, packed=False)
    v0 = _one_step(UNetConfig(weight_mode="vote_fraction"), x, y, w, packed=False)
    assert np.allclose(c0, v0, atol=1e-7, rtol=0), "fixture no longer shows the old bug"


def test_a_batch_with_no_voted_pixel_still_teaches():
    """An all-background batch (every pixel w == 0: CCl4) is unanimous, so
    under certainty it is the most trustworthy batch there is. Pre-fix,
    Keras scaled its loss by mean(w) == 0 and it taught nothing."""
    x, _, _ = _step_inputs()
    y = np.zeros((len(x), 16, 16, 1), np.float32)
    w = np.zeros_like(y)
    import keras
    keras.utils.set_random_seed(0)
    init = np.concatenate([np.ravel(v) for v in build_unet(
        UNetConfig(base_filters=2, depth=1, dropout=0.0)).get_weights()])
    after = _one_step(UNetConfig(), x, y, w)
    before_fix = _one_step(UNetConfig(), x, y, w, packed=False)
    assert np.abs(after - init).max() > 1e-4, "an unanimous batch gave no gradient"
    # BatchNorm moving statistics update in a forward pass whatever the loss,
    # so compare trainable weights only for the pre-fix zero-gradient claim.
    assert _trainable_delta(before_fix, init) < 1e-9, "fixture no longer shows the old bug"


def _trainable_delta(a: np.ndarray, b: np.ndarray) -> float:
    import keras
    keras.utils.set_random_seed(0)
    m = build_unet(UNetConfig(base_filters=2, depth=1, dropout=0.0))
    mask = np.concatenate([np.full(int(np.prod(v.shape)), v.trainable)
                           for v in m.weights])
    return float(np.abs(a - b)[mask].max())


def test_fit_and_a_direct_call_compute_the_same_loss():
    """The packed y_true must give exactly the number the 3-argument call
    gives, so every loss-level test above still describes training."""
    import keras
    import keras.ops as K
    import tensorflow as tf
    from mashpath.train.unet import pack_weights
    x, y, w = _step_inputs()
    cfg = UNetConfig()
    keras.utils.set_random_seed(0)
    m = build_unet(UNetConfig(base_filters=2, depth=1, dropout=0.0))
    m.compile(loss=make_loss(cfg))
    ds = pack_weights(tf.data.Dataset.from_tensor_slices((x, y, w)).batch(len(x)))
    via_fit = float(m.evaluate(ds, verbose=0))
    p = m.predict(x, verbose=0)
    direct = float(make_loss(cfg)(K.convert_to_tensor(y), K.convert_to_tensor(p),
                                  K.convert_to_tensor(w)))
    assert abs(via_fit - direct) < 1e-5, (via_fit, direct)


def test_a_checkpoint_trained_packed_loads_for_inference(tmp_path=None):
    """The extra channel lives in the targets, never in the model, so a
    checkpoint saved by `fit` loads with compile=False and predicts 1 channel."""
    import keras
    import tensorflow as tf
    from mashpath.train.unet import pack_weights
    d = Path(tmp_path or tempfile.mkdtemp())
    x, y, w = _step_inputs()
    keras.utils.set_random_seed(0)
    m = build_unet(UNetConfig(base_filters=2, depth=1, dropout=0.0))
    m.compile(optimizer="sgd", loss=make_loss(UNetConfig()))
    m.fit(pack_weights(tf.data.Dataset.from_tensor_slices((x, y, w)).batch(2)),
          epochs=1, verbose=0)
    m.save(str(d / "best.keras"))
    r = keras.models.load_model(str(d / "best.keras"), compile=False)
    assert r.predict(x, verbose=0).shape == (2, 16, 16, 1)
    assert np.allclose(r.predict(x, verbose=0), m.predict(x, verbose=0), atol=1e-6)


def test_the_confidence_floor_applies_after_the_weight_mode():
    """A floor of 0.75 under certainty must drop the contested band (certainty
    < 0.75), not -- as when it was applied to the raw vote fraction -- turn
    every floored pixel into a certainty-1 pixel."""
    import keras.ops as K
    y = np.zeros((1, 4, 4, 1), np.float32)
    p = np.full((1, 4, 4, 1), 0.3, np.float32)
    p[:, :2] = 0.9                               # the contested half is the hard half
    w = np.zeros_like(y)
    w[:, :2] = 0.5
    args = [K.convert_to_tensor(a) for a in (y, p, w)]
    no_floor = float(make_loss(UNetConfig(dice_weight=0))(*args))
    floored = float(make_loss(UNetConfig(dice_weight=0, confidence_floor=0.75))(*args))
    easy_only = float(weighted_bce(args[0][:, 2:], args[1][:, 2:]))
    assert abs(floored - easy_only) < 1e-5, (floored, easy_only)
    assert no_floor > floored + 0.3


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


def test_a_frame_without_not_fat_masks_still_predicts():
    """The reserved set has no negatives/ directory. A run trained with not-fat
    masks must still predict on it (the mask channel is all zero there)."""
    root, df = _fixture(n=2)
    cfg = UNetConfig(neg_dir="negatives", neg_weight=0.05)
    ds = make_dataset(df, root, cfg, training=False, batch_size=1)
    for _, _, w in ds:
        w = np.asarray(w)
        assert w.shape[-1] == 2 and not w[..., 1].any()
    pred = predict_frame(_AllFat(), df, root, cfg)
    assert len(pred) == 2


def test_the_cosine_run_keeps_its_last_weights_and_the_constant_one_its_best():
    """Cosine: the step ends near 1% of the start, every epoch runs, and the
    saved model is the one returned (the last epoch). Constant: unchanged."""
    import tempfile
    import keras
    from mashpath.train.unet import train_fold
    root, df = _fixture(n=12)
    df = df.assign(slide=[f"s{i // 2}" for i in range(12)],
                   batch=["b0"] * 4 + ["b1"] * 4 + ["b2"] * 4)
    base = dict(epochs=3, crop=32, base_filters=4, depth=2, batch_size=2, augment="none",
                legacy_batch_weight=True)
    base = {k: v for k, v in base.items() if hasattr(UNetConfig(), k)}
    for sched in ("cosine", "constant"):
        out = Path(tempfile.mkdtemp())
        model, hist = train_fold(df, root, "b2", UNetConfig(lr_schedule=sched, **base), out, verbose=0)
        assert (out / "best.keras").exists() and (out / "history.csv").exists()
        lr = float(model.optimizer.learning_rate)
        if sched == "constant":
            assert abs(lr - 1e-3) < 1e-9
            continue
        assert len(hist.history["loss"]) == 3
        assert lr < 2e-5, lr
        back = keras.models.load_model(str(out / "best.keras"), compile=False)
        for a, b in zip(model.get_weights(), back.get_weights()):
            assert np.allclose(a, b)
