"""A U-Net on the pseudo-labels, and a loss that treats them as what they are.

Nothing in this file assumes the label is correct. `outputs/dataset_v2` ships a
per-pixel confidence map -- the fraction of nine parameter settings that agreed
that pixel is fat -- and on a positive tile a mean 26% of the labelled area is
contested rather than unanimous. A plain binary cross-entropy would spend the
same gradient on a pixel nine members agreed about and a pixel five of them
argued over, which is the single easiest way to make a weakly supervised model
confidently reproduce its teacher's mistakes.

WHAT IS BEING MEASURED, AND WHAT CANNOT BE. Held-out-batch agreement with the
pseudo-labels is agreement with the TEACHER, not accuracy; a model that matched
the teacher perfectly would have learned its false positives too. So it is
reported as `dice_vs_teacher` and never as Dice, and the numbers that carry
weight are the two that do not come from the teacher:

  the reserved batch    R22-354, four chow against four NASH, stained together.
                        Known diet, never trained on, and not scored by the
                        detector under test. This is the external validation.
  the CCl4 floor        fat-free tissue. The model must not invent droplets on
                        it, and 0.17% is the number to beat.

A model that agrees with the teacher at Dice 0.9, separates chow from NASH, and
holds the floor has learned steatosis. One that agrees at 0.9 and fails either
of the other two has learned the teacher.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("KERAS_BACKEND", "tensorflow")


@dataclass
class UNetConfig:
    """Everything the training run needs. Saved next to the weights."""

    # --- data ---
    crop: int = 256          # random crop from the 512 px tile; see `_crop`
    batch_size: int = 16
    shuffle_buffer: int = 512
    # --- model ---
    base_filters: int = 32
    depth: int = 4
    dropout: float = 0.1
    # --- optimisation ---
    epochs: int = 15
    learning_rate: float = 1e-3
    # "constant": fixed step, early stopping, the epoch with the best dev loss
    # is kept. "cosine": the step falls smoothly to 1% over all epochs and the
    # LAST weights are kept. With a constant step the dev loss jumps several-fold
    # between late epochs, so which weights are kept is partly luck; four r8
    # seeds span 0.676-0.733 pooled Dice on the work fields.
    lr_schedule: str = "constant"
    # --- the two ablation switches ---
    #
    # Both default ON here and each is a claim that has to be measured, not
    # assumed. `docs/BATCH_EFFECTS.md` §4-5 argues normalization and
    # augmentation are opposites: normalizing tries to make every batch look
    # alike and asks the model to trust that it worked, augmenting makes the
    # model stop relying on how a batch looks at all. Stain normalization is
    # therefore OFF by default there and stays off here -- the first number
    # must be the un-normalized baseline anything later has to beat.
    confidence_weighting: bool = True
    augment: str = "strong"          # none | mild | strong
    stain_normalize: str = "none"    # none | macenko | reinhard

    # HOW THE CONFIDENCE MAP BECOMES THE **BCE** WEIGHT. The map stores the
    # fraction of ensemble members that voted FAT, so it runs 0 (every member
    # said background) to 1 (every member said fat). Certainty is U-shaped in
    # it -- both ends are unanimous -- and the middle is the contested region
    # the weighting exists to discount.
    #
    #   "certainty"      max(c, 1-c), in [0.5, 1]. A pixel nine members agreed
    #                    about weighs 1 whichever way they agreed; a pixel five
    #                    argued over weighs 0.5. This is what §5 of
    #                    STEATOSIS_TRAINING.md describes.
    #   "vote_fraction"  c itself. What the first eight folds were MEANT to
    #                    be trained with (they were not: see
    #                    `legacy_batch_weight`). It sets
    #                    the weight of every unanimously-background pixel to
    #                    ZERO, and `weighted_bce` reduces as sum(bce*w)/sum(w),
    #                    so such a pixel enters neither the numerator nor the
    #                    normaliser. 93.5% of an average tile is in that state.
    #
    # This setting reaches the BCE only. The soft-Dice term always takes the
    # raw vote fraction, because it is a positive-class overlap statistic and
    # certainty is the wrong weight for it -- see `make_loss`, which carries
    # the measurement showing what happens when it is not.
    weight_mode: str = "certainty"   # certainty | vote_fraction

    # WHAT THE DICE TERM IS COMPUTED AGAINST.
    #
    #   "soft"           the vote fraction is the target: 2 sum(v p) /
    #                    (sum(v) + sum(p)). sum(p) runs over every pixel, so a
    #                    false positive on unanimous background costs overlap.
    #                    Equal to the legacy folds' unweighted Dice wherever
    #                    the vote map is binary. `soft_label_dice_loss`.
    #   "vote_weighted"  the hard label, with the vote fraction as a per-pixel
    #                    weight on BOTH sums. That removes every w == 0 pixel
    #                    from sum(w p) too, so the term cannot see fat
    #                    invented on unanimous background. The r1_v4 / r1_v5
    #                    packed folds of 2026-10-18 trained this way, swung
    #                    0.15-2.0 in val_loss and over-predicted on every
    #                    batch; kept so that run is reproducible by name.
    #   "hard"           the hard label, unweighted: exactly the legacy
    #                    folds' Dice, beside the certainty-weighted BCE. The
    #                    control that separates "the BCE weight" from "the
    #                    Dice target". Also the right choice for a label set
    #                    whose confidence/ map is not a P(fat): dataset_v5
    #                    stores calibrated flip probabilities and reviewer
    #                    weights there, which the soft target would read as
    #                    "30% fat" on a candidate the corrector removed.
    dice_target: str = "soft"        # soft | hard | vote_weighted

    # Reproduce how every run before 2026-10-16 ACTUALLY trained: hand `fit`
    # the (x, y, w) tuple, so Keras 3 drops w from the loss call, computes
    # unweighted BCE + Dice, and scales each batch by mean(w). `weight_mode`
    # then has no effect. Off: the weight is packed into y_true and reaches
    # the loss per pixel (`pack_weights`). Exists only so an old fold can be
    # re-run like-for-like beside a fixed one.
    legacy_batch_weight: bool = False

    # Weight floor, applied to the BCE weight after `weight_mode`. Pixels
    # below it contribute nothing. 0 keeps every pixel and lets the weight do
    # the work; raising it is a harder, more explicit claim about which
    # pseudo-label pixels are worth learning. Under "certainty" the weight
    # never falls below 0.5, so a floor above that discards the contested
    # band outright. (Until 2026-10-16 the floor was applied to the raw vote
    # fraction in `make_dataset`, before `weight_mode`, so under "certainty"
    # a floored pixel came back at weight max(0, 1-0) = 1 -- the opposite of
    # the intent. No run ever set it; the CLI never exposed it.)
    confidence_floor: float = 0.0
    # Slides held out of the fit, from the TRAINING batches, for early stopping
    # and checkpoint selection. See `_dev_split`.
    dev_fraction: float = 0.12
    # Weight on the soft-Dice term. 0 is plain weighted cross-entropy, which on
    # this class balance collapses to an empty mask -- see `soft_dice_loss`.
    dice_weight: float = 1.0
    seed: int = 0
    # Fat on an EMPTY-label crop, charged at the crop's price (STEATOSIS_TRAINING
    # §8f's "next lever"). Under `legacy_batch_weight` a crop with no fat in its
    # label is trained only in proportion to its batch-mates' fat, and a batch of
    # them not at all, so a lumen the label leaves empty costs the student
    # nothing to paint. With `empty_penalty` > 0 each empty-label crop adds
    # -log(1 - mean of its `empty_topk` most confident pixels), averaged over
    # the batch and NOT scaled by the batch weight. `empty_topk` = 150 is the
    # output rule's minimum component: a 150 px false droplet costs the crop.
    empty_penalty: float = 0.0
    empty_topk: int = 150
    # If set, the empty-crop term applies only to crops from the tiles listed
    # here (known fat-free tissue: reviewed hard negatives, CCl4, non-liver).
    # Without it every empty-label crop is charged, which also punishes fat a
    # label missed -- and labels miss whole steatotic tiles (pale stains).
    empty_penalty_ids: str = ""
    # Pixel-level hard negatives: `neg_dir` (absolute, or relative to the
    # dataset root) holds a 0/255 mask per reviewed tile of regions a reviewer
    # confirmed are NOT macrovesicular fat (vessel, clearing, artifact, lung,
    # micro), plus `_zero.png` for every other tile. Each batch adds
    # `neg_weight` x the mean of -log(1 - p) over those pixels, not scaled by
    # the batch weight, so a lumen inside a fatty crop is charged too.
    neg_dir: str = ""
    neg_weight: float = 0.0
    # Tiles listed in this file (one id per line) appear `oversample_factor`
    # times in the fit set, which is then shuffled once by `seed` (the 512-row
    # shuffle buffer alone would leave the copies at the end of each epoch).
    # The dev split is drawn first, so no copy can reach it.
    oversample_ids: str = ""
    oversample_factor: int = 1

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


# ---- model ----------------------------------------------------------------

def build_unet(cfg: UNetConfig, channels: int = 3):
    """Plain U-Net. Deliberately unremarkable.

    The contribution this project is making is the labels and the evaluation,
    not the architecture, and an unusual backbone would make every held-out
    batch number harder to attribute. Padding is 'same' throughout so an output
    pixel maps to its input pixel, which is what lets a predicted mask be
    compared with a pseudo-label without a crop offset.
    """
    from keras import layers, models

    def block(x, f):
        for _ in range(2):
            x = layers.Conv2D(f, 3, padding="same", use_bias=False)(x)
            x = layers.BatchNormalization()(x)
            x = layers.Activation("relu")(x)
        return x

    inp = layers.Input((None, None, channels))
    skips, x, f = [], inp, cfg.base_filters
    for _ in range(cfg.depth):
        x = block(x, f)
        skips.append(x)
        x = layers.MaxPooling2D(2)(x)
        if cfg.dropout:
            x = layers.Dropout(cfg.dropout)(x)
        f *= 2
    x = block(x, f)
    for skip in reversed(skips):
        f //= 2
        x = layers.Conv2DTranspose(f, 2, strides=2, padding="same")(x)
        x = layers.Concatenate()([x, skip])
        if cfg.dropout:
            x = layers.Dropout(cfg.dropout)(x)
        x = block(x, f)
    out = layers.Conv2D(1, 1, activation="sigmoid", dtype="float32")(x)
    return models.Model(inp, out, name="unet")


# ---- loss -----------------------------------------------------------------

def weighted_bce(y_true, y_pred, sample_weight=None):
    """Per-pixel BCE, weighted by how much the ensemble agreed about that pixel.

    The reduction is explicit: the mean is over WEIGHT, not over pixels.
    Dividing by pixel count instead would let a tile whose label is almost
    entirely contested contribute as much gradient as one the ensemble was
    unanimous about, which is the opposite of the intent. Under `fit` the
    weight reaches this function only because `make_loss` unpacks it from
    y_true; Keras itself never hands a function loss its `sample_weight`
    (see `pack_weights`).
    """
    import keras.ops as K
    eps = 1e-7
    p = K.clip(y_pred, eps, 1.0 - eps)
    bce = -(y_true * K.log(p) + (1.0 - y_true) * K.log(1.0 - p))
    if sample_weight is None:
        return K.mean(bce)
    w = sample_weight
    return K.sum(bce * w) / (K.sum(w) + eps)


def soft_dice_loss(y_true, y_pred, sample_weight=None):
    """1 - soft Dice, confidence-weighted. The term that stops the collapse.

    Fat is roughly 5% of the pixels in a positive tile and 0% in most negative
    ones, and cross-entropy's cheapest minimum on that distribution is an empty
    mask: predicting nothing everywhere scores a low loss and a smooth curve.
    The first smoke run did exactly that -- three epochs, falling training and
    validation loss, and every predicted fat fraction 0.000, which reads as a
    working run right up until someone looks at a prediction.

    Dice has no such minimum. An empty prediction scores 0 overlap against any
    non-empty label however small that label is, so the term is large exactly
    where cross-entropy has gone quiet.

    Computed over the whole batch rather than per image: per-image Dice on a
    tile whose label is empty is either undefined or 1 by convention, and 67%
    of the negative tiles carry an empty mask.

    THE WEIGHTED FORM IS BLIND TO FALSE POSITIVES, and that is why it is no
    longer the default (`UNetConfig.dice_target`). With `sample_weight` the
    vote fraction, both sums carry w, so a pixel every member called
    background (w == 0: 93.5% of a tile, every vessel lumen, all of CCl4)
    drops out of `sum(w * y_pred)` as well. Fat predicted there costs this
    term nothing; only the BCE sees it, at 1/262,144 of a tile per pixel.
    The first eight packed folds (r1_v4 / r1_v5, 2026-10-18) trained that way
    and over-predicted on every batch (+1.8 pp fat pooled, +9 pp on Evelyn,
    chow max 2.5% on the Christina fold), with val_loss swinging 0.15-2.0
    epoch to epoch and one fold collapsing, and scored 0.14 Dice below the
    unweighted legacy recipe against the reference consensus. The function
    stays, with the weight, so that result can be reproduced by name
    (`--dice-target vote_weighted`); `soft_label_dice_loss` replaces it.
    """
    import keras.ops as K
    w = K.ones_like(y_true) if sample_weight is None else sample_weight
    num = 2.0 * K.sum(w * y_true * y_pred)
    den = K.sum(w * y_true) + K.sum(w * y_pred)
    return 1.0 - (num + DICE_SMOOTH) / (den + DICE_SMOOTH)


# Smoothing of 1.0, not 1e-6. With a tiny epsilon the empty-label case has a
# cliff: when the label is empty the loss is 1 - eps/(sum(p)+eps), which keeps
# falling as the outputs are driven toward 1e-12, so the model is rewarded for
# numerical extremity rather than for segmentation. Measured on the CCl4 fold,
# where 67% of tiles carry an empty label: validation loss reached 0.0013 after
# one epoch, which is that cliff and not a good model. At 1.0 the empty case
# degrades smoothly to roughly sum(p) and there is nothing to win past
# predicting nothing.
DICE_SMOOTH = 1.0


def soft_label_dice_loss(vote, y_pred):
    """1 - soft Dice between the prediction and the VOTE FRACTION ITSELF.

    The ensemble's vote fraction is already a soft label: 1 where every member
    called fat, 0 where every member called background, 0.4 where four of nine
    did. Dice between two soft masks,

        2 * sum(v * p) / (sum(v) + sum(p)),

    is the Dice the model would score against the teacher if both were read as
    fuzzy masks. It keeps the one thing the weighted form lost: `sum(p)` runs
    over EVERY pixel, so fat invented on unanimous background shrinks the
    overlap like any other false positive. And it keeps the thing the weighting
    was for: raising p at a pixel helps iff 2v exceeds the current batch Dice,
    so a pixel with fewer than ~40% of the votes is pushed toward background
    and a unanimous one toward fat, with the contested band in between pulled
    in proportion to its votes rather than at full strength either way.

    With a binary vote map this is exactly the unweighted Dice the legacy
    folds trained on, so the legacy recipe is the special case v == y.
    """
    import keras.ops as K
    num = 2.0 * K.sum(vote * y_pred)
    den = K.sum(vote) + K.sum(y_pred)
    return 1.0 - (num + DICE_SMOOTH) / (den + DICE_SMOOTH)


def make_loss(cfg: "UNetConfig"):
    """`weighted_bce` plus `dice_weight` times the soft-Dice term.

    Both, not one: Dice alone is unstable early -- with a near-empty prediction
    its gradient is dominated by a handful of pixels -- while cross-entropy is
    well behaved everywhere and merely has the wrong minimum. Together, BCE
    supplies the stable early signal and Dice supplies the reason not to
    settle for nothing.

    THE TWO TERMS TAKE DIFFERENT WEIGHTS, and that is the substantive part.
    `sample_weight` arrives as the ensemble's FAT vote fraction, 0 when every
    member called a pixel background and 1 when every member called it fat.

      BCE gets CERTAINTY, max(w, 1-w). It is a symmetric, per-pixel
      classification loss, so a pixel nine members agreed about should weigh
      the same whichever way they agreed. Feeding it the vote fraction instead
      sets the weight of every unanimously-background pixel to zero, and since
      the reduction is sum(bce*w)/sum(w) such a pixel then contributes to
      neither the numerator nor the normaliser. Measured on dataset_v2: 93.5%
      of an average tile sits at w == 0, and painting 3,600 px of invented fat
      across it moved the loss by exactly 0.0. Every vessel lumen the ensemble
      rejected is in that set, which is where the student was seen inventing
      fat while its loss stayed silent.

      DICE TAKES THE VOTE FRACTION AS ITS TARGET (`dice_target="soft"`,
      `soft_label_dice_loss`): 2 sum(v p) / (sum(v) + sum(p)). Not as a
      per-pixel weight. Weighting both Dice sums by the vote fraction
      (`dice_target="vote_weighted"`, what the first packed folds did) makes
      `sum(w p)` the model's mass over the voted pixels only, so fat invented
      on unanimous background is invisible to the term; weighting by certainty
      instead makes an empty tile saturate at ~1 with a flat gradient. The
      soft target does neither: `sum(p)` is over every pixel, so a false
      positive costs overlap wherever it is, and a contested pixel enters the
      overlap in proportion to its votes.

    So the two terms must not be given the same thing, and neither should be
    given the vote fraction as a weight.

    HOW THE WEIGHT GETS HERE. Two call forms, one arithmetic:

      loss(y, p, w)    direct, as the unit tests call it;
      loss(yw, p)      under `fit`/`evaluate`, where y_true is the 2-channel
                       [label, vote fraction] that `pack_weights` builds.

    The second is the only form that works under Keras 3. Its `fit` calls a
    plain-function loss as fn(y_true, y_pred) -- never with the dataset's
    sample_weight -- and multiplies the scalar it returns by the batch's
    MEAN weight afterwards. Every run before 2026-10-16 trained that way;
    see docs/STEATOSIS_TRAINING.md §5 for what it did to them.
    """
    import keras.ops as K

    if cfg.weight_mode not in ("certainty", "vote_fraction"):
        raise ValueError(f"weight_mode must be 'certainty' or 'vote_fraction', "
                         f"got {cfg.weight_mode!r}")
    if cfg.dice_target not in ("soft", "hard", "vote_weighted"):
        raise ValueError(f"dice_target must be 'soft', 'hard' or 'vote_weighted', "
                         f"got {cfg.dice_target!r}")
    # With confidence weighting off the dataset hands over a map of ones in
    # place of the vote fraction. That is a weight, not a label, and a soft
    # target of all ones would ask for fat everywhere -- so the Dice then
    # falls back to the hard label, which is the unweighted Dice either way.
    soft_target = cfg.dice_target == "soft" and cfg.confidence_weighting
    # Legacy recipe plus the empty-crop term: the weight is packed so the term
    # can escape the batch scaling, and the legacy part is rebuilt by hand
    # (unweighted BCE + hard-label Dice, times the batch's mean weight).
    legacy_plus = cfg.legacy_batch_weight and (cfg.empty_penalty > 0 or cfg.neg_weight > 0)
    use_flag = bool(cfg.empty_penalty and cfg.empty_penalty_ids)
    use_neg = bool(cfg.neg_weight and cfg.neg_dir)
    nch = 2 + use_flag + use_neg

    def loss(y_true, y_pred, sample_weight=None):
        flag = neg = None
        if sample_weight is None and nch > 2 and y_true.shape[-1] == nch:
            k = 2
            if use_flag:
                flag = y_true[..., k:k + 1]
                k += 1
            if use_neg:
                neg = y_true[..., k:k + 1]
            y_true, sample_weight = y_true[..., 0:1], y_true[..., 1:2]
        elif sample_weight is None and y_true.shape[-1] == 2:
            y_true, sample_weight = y_true[..., 0:1], y_true[..., 1:2]
        if legacy_plus:
            base = weighted_bce(y_true, y_pred, None)
            if cfg.dice_weight:
                base = base + cfg.dice_weight * soft_dice_loss(y_true, y_pred)
            if sample_weight is not None:
                base = base * K.mean(sample_weight)
            out = base
            if cfg.empty_penalty:
                out = out + cfg.empty_penalty * empty_crop_penalty(y_true, y_pred, cfg.empty_topk, flag)
            if neg is not None:
                pc = K.clip(y_pred, 1e-6, 1.0 - 1e-6)
                out = out + cfg.neg_weight * K.sum(-K.log(1.0 - pc) * neg) / (K.sum(neg) + 1.0)
            return out
        if sample_weight is None or cfg.weight_mode == "vote_fraction":
            w_bce = sample_weight
        else:
            w_bce = K.maximum(sample_weight, 1.0 - sample_weight)
        if w_bce is not None and cfg.confidence_floor > 0:
            w_bce = K.where(w_bce >= cfg.confidence_floor, w_bce,
                            K.zeros_like(w_bce))
        out = weighted_bce(y_true, y_pred, w_bce)
        if cfg.dice_weight:
            if soft_target and sample_weight is not None:
                d = soft_label_dice_loss(sample_weight, y_pred)
            elif cfg.dice_target in ("soft", "hard"):
                d = soft_dice_loss(y_true, y_pred)
            else:
                d = soft_dice_loss(y_true, y_pred, sample_weight)
            out = out + cfg.dice_weight * d
        return out
    loss.__name__ = "weighted_bce_dice"
    return loss


def empty_crop_penalty(y_true, y_pred, k: int = 150, flag=None):
    """Mean over the batch of -log(1 - top-k mean probability) on crops whose
    label is empty (and, with `flag`, whose tile is listed as known fat-free);
    other crops contribute 0. See `UNetConfig.empty_penalty`."""
    import keras.ops as K
    b = K.shape(y_pred)[0]
    p = K.reshape(y_pred, (b, -1))
    y = K.reshape(y_true, (b, -1))
    empty = K.cast(K.sum(y, axis=1) < 0.5, p.dtype)
    if flag is not None:
        empty = empty * K.max(K.reshape(flag, (b, -1)), axis=1)
    top = K.top_k(p, k)[0]
    m = K.clip(K.mean(top, axis=1), 0.0, 1.0 - 1e-6)
    return K.sum(-K.log(1.0 - m) * empty) / K.cast(b, p.dtype)


def pack_weights(ds):
    """(x, y, w) batches -> (x, [y, w]): the per-pixel weight rides in y_true.

    Why not hand `fit` the 3-tuple. Keras 3 (3.14 on Fir, 3.15 here) reads the
    third element as `sample_weight` and does NOT pass it to a plain-function
    loss: the loss is called as fn(y_true, y_pred) and its scalar output is
    multiplied by mean(w) over the batch. A per-pixel weight therefore
    collapsed to one number per batch, `weight_mode` changed nothing, and a
    batch with no voted pixel (mean vote fraction 0 -- most CCl4 batches)
    contributed zero gradient. Inside y_true the weight cannot be dropped:
    `make_loss` unpacks it and does its own reduction, and there is no
    sample_weight left for Keras to apply on top.

    The model never sees the extra channel, so the saved graph is unchanged
    and `keras.models.load_model(path, compile=False)` loads every checkpoint,
    old or new, for inference. Backend-neutral: Keras iterates a tf.data
    pipeline under the torch and jax backends too.
    """
    import tensorflow as tf
    return ds.map(lambda x, y, w: (x, tf.concat([y, w], axis=-1)),
                  num_parallel_calls=tf.data.AUTOTUNE)


def dice(y_true, y_pred, threshold: float = 0.5) -> float:
    """Agreement with the pseudo-label. Named `dice_vs_teacher` at the call
    site, because against a programmatic label this is not accuracy."""
    a = np.asarray(y_true, dtype=bool)
    b = np.asarray(y_pred, dtype=float) >= threshold
    denom = a.sum() + b.sum()
    # Two empty masks agree completely, and on this dataset 67% of negative
    # tiles carry one. Returning 0 there would drag every negative batch's
    # mean down and read as a model failure on exactly the tissue it handles
    # best; NaN would silently drop them. 1.0 is the honest answer to "how much
    # do these two masks agree".
    return 1.0 if denom == 0 else float(2.0 * (a & b).sum() / denom)


# ---- data -----------------------------------------------------------------

def _paths(df: pd.DataFrame, root: Path) -> tuple[list[str], list[str], list[str]]:
    ids = df["id"].tolist()
    return ([str(root / "images" / f"{i}.png") for i in ids],
            [str(root / "labels" / f"{i}.png") for i in ids],
            [str(root / "confidence" / f"{i}.png") for i in ids])


def make_dataset(df: pd.DataFrame, root: str | Path, cfg: UNetConfig,
                 training: bool = True, batch_size: int | None = None):
    """tf.data over a slice of the manifest.

    The slice is chosen by the CALLER, from `mashpath.train.splits`. This
    function takes rows and never decides which rows: given a `frame` and a
    `seed` it could produce a random split, and then nothing downstream could
    distinguish that from the batch-aware one it is supposed to be fed. Passing
    an already-split frame makes the wrong thing unreachable from here.
    """
    import tensorflow as tf

    root = Path(root)
    imgs, labs, confs = _paths(df, root)
    bs = batch_size or cfg.batch_size
    # A per-tile flag rides as a second weight channel when the empty-crop term
    # is restricted to listed tiles; every other run keeps the 1-channel weight.
    use_flag = bool(cfg.empty_penalty and cfg.empty_penalty_ids)
    if use_flag:
        listed = set(Path(cfg.empty_penalty_ids).read_text().split())
        flags = [1.0 if i in listed else 0.0 for i in df["id"]]
    else:
        flags = [0.0] * len(imgs)
    use_neg = bool(cfg.neg_weight and cfg.neg_dir)
    if use_neg:
        nd = Path(cfg.neg_dir) if Path(cfg.neg_dir).is_absolute() else root / cfg.neg_dir
        # a frame with no not-fat masks (the reserved set) gets an all-zero channel
        no_masks = not nd.is_dir()
        have = set() if no_masks else set(os.listdir(nd))
        negs = [str(nd / f"{i}.png") if f"{i}.png" in have else str(nd / "_zero.png") for i in df["id"]]
        if no_masks:
            negs = imgs                  # placeholder, never read
    else:
        no_masks = False
        negs = imgs                      # placeholder, never read
    nw = 1 + use_flag + use_neg

    aug = None
    if training and cfg.augment != "none":
        from .augment import default_pipeline
        aug = default_pipeline(cfg.augment)
    norm = None
    if cfg.stain_normalize != "none":
        from .stain import make_normalizer
        norm = make_normalizer(cfg.stain_normalize)

    def _read(p, channels=3):
        return tf.image.decode_png(tf.io.read_file(p), channels=channels)

    def load(ip, lp, cp, fl, npth):
        x = tf.cast(_read(ip), tf.float32) / 255.0
        y = tf.cast(_read(lp)[..., :1], tf.float32) / 255.0
        w = tf.cast(_read(cp)[..., :1], tf.float32) / 255.0
        parts = [w]
        if use_flag:
            parts.append(tf.ones_like(w) * fl)
        if use_neg:
            parts.append(tf.zeros_like(w) if no_masks else tf.cast(_read(npth)[..., :1], tf.float32) / 255.0)
        if len(parts) > 1:
            w = tf.concat(parts, axis=-1)
        return x, y, w

    def crop(x, y, w):
        # One crop window for all three, so image, label and confidence stay
        # registered. Concatenating first is the only way tf.image.random_crop
        # can be trusted to use one window.
        s = tf.concat([x, y, w], axis=-1)
        s = tf.image.random_crop(s, (cfg.crop, cfg.crop, 4 + nw))
        return s[..., :3], s[..., 3:4], s[..., 4:]

    def geometric(x, y, w):
        # Free and exactly correct for histology: a liver section has no
        # canonical orientation, so a flip or a quarter turn is another real
        # section rather than a distortion of this one.
        s = tf.concat([x, y, w], axis=-1)
        s = tf.image.random_flip_left_right(s)
        s = tf.image.random_flip_up_down(s)
        s = tf.image.rot90(s, tf.random.uniform((), 0, 4, tf.int32))
        return s[..., :3], s[..., 3:4], s[..., 4:]

    def colour(x, y, w):
        def _np(a):
            u8 = (np.clip(a, 0, 1) * 255).astype(np.uint8)
            if norm is not None:
                try:
                    u8 = norm(u8)
                except Exception:
                    # A tile with too little stained tissue: both normalizers
                    # refuse rather than guess, and the un-normalized tile is
                    # the honest fallback. Silently substituting the reference
                    # matrix would make it LOOK normalized.
                    pass
            if aug is not None:
                u8 = aug(u8)
            return (u8.astype(np.float32) / 255.0)
        out = tf.numpy_function(_np, [x], tf.float32)
        out.set_shape(x.shape)
        return out, y, w

    def weight(x, y, w):
        """Pass the ensemble's FAT vote fraction through as the sample weight.

        Deliberately NOT transformed here. The two loss terms need different
        weights -- see `make_loss` -- and a dataset that has already collapsed
        the vote fraction into one of them cannot give the other what it
        needs. The confidence floor is a statement about the BCE weight
        and so is applied in `make_loss` too, after `weight_mode`.
        """
        if not cfg.confidence_weighting:
            w = tf.concat([tf.ones_like(w[..., :1]), w[..., 1:]], axis=-1)
        return x, y, w

    AUTO = tf.data.AUTOTUNE
    ds = tf.data.Dataset.from_tensor_slices((imgs, labs, confs, tf.constant(flags, tf.float32), negs))
    if training:
        ds = ds.shuffle(min(cfg.shuffle_buffer, len(imgs)), seed=cfg.seed,
                        reshuffle_each_iteration=True)
    ds = ds.map(load, num_parallel_calls=AUTO)
    if training:
        ds = ds.map(crop, num_parallel_calls=AUTO)
        ds = ds.map(geometric, num_parallel_calls=AUTO)
        if aug is not None or norm is not None:
            ds = ds.map(colour, num_parallel_calls=AUTO)
    elif norm is not None:
        ds = ds.map(colour, num_parallel_calls=AUTO)
    ds = ds.map(weight, num_parallel_calls=AUTO)
    return ds.batch(bs).prefetch(AUTO)


# ---- evaluation -----------------------------------------------------------

def teacher_rule_mask(pred: np.ndarray, mpp: float,
                      fat_cfg=None) -> np.ndarray:
    """Keep only predicted components the teacher's own rules would accept.

    WHY THIS IS A PROJECTION AND NOT A NEW RULE. The label the student was
    fit to is, by construction, a union of connected components that each
    passed an area, circularity, solidity and eccentricity test. A predicted
    component that fails one of those is not a disagreement with the teacher,
    it is an output the teacher's vocabulary has no word for -- the teacher
    could not have drawn it whatever the tissue looked like. Removing it makes
    the student's mask mean the same thing as the label it is scored against.

    WHY IT IS NEEDED AT ALL. The teacher rejects a vessel lumen by measuring a
    whole connected component. A convolutional student has no such step: it
    sees a neighbourhood and asks whether the middle of it looks like fat, and
    the middle of a vein lumen looks exactly like the middle of a droplet. The
    global fact that this particular white region is 40 um across and joined
    to a sinusoid is not available anywhere in its receptive field. Observed
    directly on the held-out CCl4 fold, where the teacher reads 0.00% on a
    tile and the student paints a whole lumen at 1.27%.

    Applied AFTER the tissue mask and BEFORE any area is counted. Off unless
    a caller asks for it, because it changes the reported fat fraction.
    """
    from skimage.measure import label, regionprops

    from ..features.steatosis.config import FatConfig
    from ..features.steatosis.detect import _circularity

    cfg = fat_cfg if fat_cfg is not None else FatConfig()
    um2_per_px = mpp * mpp
    lab = label(pred)
    if lab.max() == 0:
        return pred
    out = np.zeros_like(pred, dtype=bool)
    for r in regionprops(lab):
        area = r.area * um2_per_px
        if not (cfg.min_area_um2 <= area <= cfg.max_area_um2):
            continue
        if _circularity(r.area, r.perimeter) < cfg.circularity_min:
            continue
        if float(r.solidity) < cfg.solidity_min:
            continue
        if float(r.eccentricity) > cfg.max_eccentricity:
            continue
        out[lab == r.label] = True
    return out


def predict_frame(model, df: pd.DataFrame, root: str | Path, cfg: UNetConfig,
                  threshold: float = 0.5, batch_size: int = 8) -> pd.DataFrame:
    """Per tile: predicted fat fraction and agreement with the pseudo-label.

    Evaluated on the WHOLE 512 px tile, not a crop. The model is fully
    convolutional so nothing stops it, and a metric computed on random crops
    would not be comparable between runs -- the crop, not the model, would be
    part of the number.
    """
    import tensorflow as tf

    root = Path(root)
    out = df.copy().reset_index(drop=True)
    ds = make_dataset(out, root, cfg, training=False, batch_size=batch_size)

    # Predictions are confined to tissue, because the teacher's were. The
    # detector does `white &= tissue_mask` before it measures anything, so a
    # student scored on the whole tile is scored on a larger canvas than the
    # one that produced its labels -- and since glass is white, the difference
    # is not noise. `make_dataset(training=False)` does not shuffle, so the
    # tiles come back in the order of `out` and the mask for row i is row i's.
    tissue_dir = root / "tissue"
    have_tissue = tissue_dir.is_dir()
    if not have_tissue:
        print(f"WARNING: {tissue_dir} is missing; predictions are NOT confined "
              f"to tissue and are not comparable with the teacher's numbers",
              flush=True)

    import cv2
    preds, dices, row = [], [], 0
    for xb, yb, _ in ds:
        pb = model.predict_on_batch(xb)
        for i in range(pb.shape[0]):
            p = np.asarray(pb[i, ..., 0]) >= threshold
            y = np.asarray(yb[i, ..., 0]) >= 0.5
            if have_tissue:
                tp = tissue_dir / f"{out['id'].iloc[row]}.png"
                t = cv2.imread(str(tp), cv2.IMREAD_GRAYSCALE)
                if t is not None and t.shape == p.shape:
                    p = p & (t > 127)
            preds.append(float(p.sum()))
            dices.append(dice(y, p.astype(float), 0.5))
            row += 1
    px = out["tile_size"] ** 2 * out["tissue_fraction"].clip(lower=1e-6)
    out["pred_label_px"] = preds[:len(out)]
    out["pred_fat_fraction"] = out["pred_label_px"] / px
    out["dice_vs_teacher"] = dices[:len(out)]
    return out


def slide_summary(pred: pd.DataFrame) -> pd.DataFrame:
    """One row per slide. Tiles within a slide are not independent, so every
    claim about an animal is made here rather than on the tile table."""
    keep = [c for c in ("batch", "cohort", "diet") if c in pred.columns]
    return (pred.groupby(["slide"] + keep, dropna=False)
                .agg(tiles=("id", "size"),
                     teacher_fat=("fat_fraction", "mean"),
                     model_fat=("pred_fat_fraction", "mean"),
                     dice_vs_teacher=("dice_vs_teacher", "mean"))
                .reset_index())


def external_test(pred: pd.DataFrame) -> dict:
    """Chow vs NASH on the reserved batch: the one number not from the teacher.

    Reported at slide level, because diet is a property of an animal, and
    alongside the teacher's own AUC on the same slides so the two are read
    together. A model scoring 1.000 where the teacher also scores 1.000 has
    inherited a working measurement; a model scoring below it has lost
    something the pseudo-labels contained.
    """
    from .evaluate import auc
    sl = slide_summary(pred)
    if "diet" not in sl.columns:
        return {"error": "no diet column"}
    n = sl[sl["diet"] == "nash"]; c = sl[sl["diet"] == "chow"]
    if n.empty or c.empty:
        return {"error": f"need both diets, have {sl['diet'].unique().tolist()}"}
    y = np.r_[np.ones(len(n)), np.zeros(len(c))]
    return {
        "n_nash": len(n), "n_chow": len(c),
        "model_auc": auc(y, np.r_[n["model_fat"], c["model_fat"]]),
        "teacher_auc": auc(y, np.r_[n["teacher_fat"], c["teacher_fat"]]),
        "model_chow_max": float(c["model_fat"].max()),
        "model_nash_min": float(n["model_fat"].min()),
        "teacher_chow_max": float(c["teacher_fat"].max()),
        "teacher_nash_min": float(n["teacher_fat"].min()),
    }


def floor_test(pred: pd.DataFrame, negative_batch: str = "2026-04-20_CCl4_HE") -> dict:
    """Does the model invent fat on tissue known to have none?

    The teacher's floor is 0.17% mean / 0.44% worst slide. A student above that
    has learned to hallucinate droplets; a student below it is the interesting
    case, and is the only way this design can show the model beating its
    teacher rather than copying it.
    """
    sl = slide_summary(pred)
    neg = sl[sl["batch"] == negative_batch]
    if neg.empty:
        return {"error": f"no slides from {negative_batch!r}"}
    return {"slides": len(neg),
            "model_mean": float(neg["model_fat"].mean()),
            "model_worst": float(neg["model_fat"].max()),
            "teacher_mean": float(neg["teacher_fat"].mean()),
            "teacher_worst": float(neg["teacher_fat"].max())}


def _dev_split(train: pd.DataFrame, fraction: float, seed: int
               ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Whole slides from the TRAINING batches, for checkpoint selection.

    Early stopping and "save the best epoch" are model selection, and doing
    them on the held-out batch means the held-out batch is not held out --
    the fold's headline number would then be reported on data that chose the
    weights. `BATCH_EFFECTS.md` spends its length on making the wrong split
    unreachable; leaving this one in place would undo that at the last step.

    It is also degenerate on some folds. On the CCl4 fold 67% of held-out tiles
    carry an empty label, so a loss computed there is minimised by predicting
    nothing at all, and the checkpoint chosen would be the emptiest epoch.

    By slide, never by tile -- adjacent tiles share staining and often the same
    hepatocytes across their border. Stratified by (batch, is_negative) so the
    dev set cannot come back all-positive or missing a staining run, and every
    stratum yields at least one slide.
    """
    rng = np.random.default_rng(seed)
    keys = ["batch"] + (["is_negative"] if "is_negative" in train.columns else [])
    dev_slides: list[str] = []
    for _, grp in train.groupby(keys, dropna=False):
        slides = sorted(grp["slide"].unique())
        n = max(1, int(round(len(slides) * fraction)))
        n = min(n, len(slides) - 1) if len(slides) > 1 else 0
        if n:
            dev_slides += list(rng.choice(slides, n, replace=False))
    dev_set = set(dev_slides)
    dev = train[train["slide"].isin(dev_set)]
    fit = train[~train["slide"].isin(dev_set)]
    if dev.empty or fit.empty:
        raise ValueError(f"dev_fraction {fraction} left {len(fit)} fit rows and "
                         f"{len(dev)} dev rows")
    return fit, dev


# ---- one fold -------------------------------------------------------------

def train_fold(manifest: pd.DataFrame, root: str | Path, held_out: str | None,
               cfg: UNetConfig, out_dir: str | Path, verbose: int = 2):
    """Train on every batch except `held_out`, validate on it.

    The split comes from `split_by_batch`, which is keyword-only on its
    `validation` argument, subtracts the reserved batches from train before
    anything else, and calls `assert_no_leakage` itself. Building the two
    frames by hand here would work and would also be the exact shortcut that
    module exists to make unreachable.
    """
    import keras
    from .splits import split_by_batch

    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    if held_out is None:
        # The final model: every exported batch trains (the reserved batch is
        # never exported, so it stays unseen); nothing is held out, and the
        # dev split still chooses the checkpoint. Its evidence is the folds.
        tr, va = manifest.copy(), manifest.iloc[:0]
        train_batches = sorted(tr.batch.unique())
        print(f"final model: all {len(train_batches)} batches, {len(tr)} rows", flush=True)
    else:
        split = split_by_batch(manifest, validation=[held_out])
        tr, va = split.subset(manifest, "train"), split.subset(manifest, "validation")
        train_batches = sorted(split.folds["train"])
        print(split.summary(manifest).to_string(), flush=True)
    if tr.empty or (va.empty and held_out is not None):
        raise ValueError(f"fold {held_out!r} has an empty side: "
                         f"{len(tr)} train, {len(va)} validation rows")

    fit_df, dev_df = _dev_split(tr, cfg.dev_fraction, cfg.seed)
    if cfg.oversample_ids and cfg.oversample_factor > 1:
        ids = set(Path(cfg.oversample_ids).read_text().split())
        extra = fit_df[fit_df["id"].isin(ids)]
        fit_df = pd.concat([fit_df] + [extra] * (cfg.oversample_factor - 1), ignore_index=True)
        fit_df = fit_df.sample(frac=1.0, random_state=cfg.seed).reset_index(drop=True)
        print(f"oversampled {len(extra)} listed fit tiles x{cfg.oversample_factor}", flush=True)
    print(f"fit {len(fit_df)} rows / {fit_df.slide.nunique()} slides   "
          f"dev {len(dev_df)} rows / {dev_df.slide.nunique()} slides   "
          f"held-out {len(va)} rows / {va.slide.nunique()} slides", flush=True)

    keras.utils.set_random_seed(cfg.seed)
    model = build_unet(cfg)
    if cfg.lr_schedule not in ("constant", "cosine"):
        raise ValueError(f"unknown lr_schedule {cfg.lr_schedule!r}")
    cosine = cfg.lr_schedule == "cosine"
    train_ds = make_dataset(fit_df, root, cfg, training=True)
    lr = cfg.learning_rate
    if cosine:
        steps = int(train_ds.cardinality())
        if steps <= 0:
            raise ValueError("cosine schedule needs a dataset of known length")
        lr = keras.optimizers.schedules.CosineDecay(lr, steps * cfg.epochs, alpha=0.01)
        print(f"cosine step over {cfg.epochs} epochs x {steps} batches, last weights kept", flush=True)
    model.compile(optimizer=keras.optimizers.Adam(lr),
                  loss=make_loss(cfg))
    pack = (lambda ds: ds) if (cfg.legacy_batch_weight and not cfg.empty_penalty
                               and not cfg.neg_weight) else pack_weights
    hist = model.fit(
        # Packed, so the per-pixel weight reaches the loss: see `pack_weights`.
        pack(train_ds),
        # Dev, NOT the held-out batch: see `_dev_split`. The held-out batch is
        # scored once, after training, and never chooses a weight. Packed
        # too, so val_loss -- which picks the checkpoint -- is the same
        # per-pixel-weighted quantity the fit minimises.
        validation_data=pack(make_dataset(
            dev_df, root, cfg, training=False,
            batch_size=max(cfg.batch_size // 2, 1))),
        epochs=cfg.epochs, verbose=verbose,
        callbacks=[keras.callbacks.CSVLogger(str(out_dir / "history.csv"))] if cosine else [
            keras.callbacks.ModelCheckpoint(
                str(out_dir / "best.keras"), monitor="val_loss",
                save_best_only=True),
            # Restore, so what gets evaluated is the epoch that validated best
            # on staining the model never trained on -- not whichever epoch the
            # loop happened to stop at.
            keras.callbacks.EarlyStopping(monitor="val_loss", patience=4,
                                          restore_best_weights=True),
            keras.callbacks.CSVLogger(str(out_dir / "history.csv")),
        ])
    if cosine:
        # "best.keras" is the name every grader loads; here it is the last epoch.
        model.save(str(out_dir / "best.keras"))
    import json
    (out_dir / "config.json").write_text(json.dumps(
        {**cfg.to_dict(), "held_out_batch": held_out,
         "train_batches": train_batches,
         "fit_rows": len(fit_df), "fit_slides": int(fit_df.slide.nunique()),
         "dev_rows": len(dev_df), "dev_slides": sorted(dev_df.slide.unique()),
         "held_out_rows": len(va)}, indent=2))
    return model, hist


def main(argv: list[str] | None = None) -> int:
    """One fold per invocation, so a SLURM array is the natural driver.

        python -m mashpath.train.unet --manifest DS/manifest.csv --root DS \\
            --held-out 2025-08-25HE --out runs/lobo/2025-08-25HE \\
            --reserved-root DS_reserved

    `--reserved-root` points at the separately exported R22-354 tiles. They are
    not in the training manifest at all -- `build_flat_dataset` refuses to
    export a reserved batch -- so evaluating on them takes a second path that
    someone has to name deliberately.
    """
    import argparse
    import json

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--manifest", required=True)
    p.add_argument("--root", required=True)
    p.add_argument("--held-out", default=None,
                   help="batch to hold out; omit with --all-batches for the final model")
    p.add_argument("--all-batches", action="store_true",
                   help="train the final model on every exported batch (no held-out score)")
    p.add_argument("--out", required=True)
    p.add_argument("--reserved-root", default=None,
                   help="directory of the reserved batch's exported tiles")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--crop", type=int, default=None)
    p.add_argument("--base-filters", type=int, default=None,
                   help="width of the first block; halving it is ~4x cheaper "
                        "and is how this runs on a CPU at all")
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--dice-weight", type=float, default=None,
                   help="ablation: 0 is plain cross-entropy, which collapses")
    p.add_argument("--no-confidence", action="store_true",
                   help="ablation: train with every pseudo-label pixel equal")
    p.add_argument("--weight-mode", default=None,
                   choices=["certainty", "vote_fraction"],
                   help="how the vote fraction becomes a weight; "
                        "'vote_fraction' is the first eight folds' intended weight and "
                        "gives every unanimously-background pixel weight 0")
    p.add_argument("--confidence-floor", type=float, default=None,
                   help="BCE weight below which a pixel contributes nothing "
                        "(after --weight-mode); default 0")
    p.add_argument("--dice-target", default=None,
                   choices=["soft", "hard", "vote_weighted"],
                   help="what the Dice term is scored against: the vote "
                        "fraction as a soft label (default); the hard label, "
                        "unweighted (the legacy Dice, beside the weighted BCE); "
                        "or the hard label with the vote fraction weighting both "
                        "sums -- the 2026-10-18 packed folds, blind to false "
                        "positives")
    p.add_argument("--learning-rate", type=float, default=None,
                   help="Adam step; default 1e-3")
    p.add_argument("--lr-schedule", default=None, choices=["constant", "cosine"],
                   help="cosine: step falls to 1%% over all epochs, no early "
                        "stopping, last weights kept")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--legacy-batch-weight", action="store_true",
                   help="train as every run before 2026-10-16 did: per-pixel "
                        "weight dropped by Keras, batch scaled by mean(w)")
    p.add_argument("--augment", default=None, choices=["none", "mild", "strong"])
    p.add_argument("--stain-normalize", default=None,
                   choices=["none", "macenko", "reinhard"])
    p.add_argument("--empty-penalty", type=float, default=None,
                   help="weight of the empty-label-crop term (UNetConfig.empty_penalty)")
    p.add_argument("--empty-topk", type=int, default=None)
    p.add_argument("--neg-dir", default=None, help="dir of not-fat masks (UNetConfig.neg_dir)")
    p.add_argument("--neg-weight", type=float, default=None)
    p.add_argument("--empty-penalty-ids", default=None,
                   help="file of tile ids the empty-crop term is restricted to")
    p.add_argument("--oversample-ids", default=None,
                   help="file of tile ids to repeat in the fit set")
    p.add_argument("--oversample-factor", type=int, default=None)
    a = p.parse_args(argv)

    cfg = UNetConfig()
    for k, v in (("epochs", a.epochs), ("crop", a.crop),
                 ("base_filters", a.base_filters),
                 ("batch_size", a.batch_size), ("augment", a.augment),
                 ("stain_normalize", a.stain_normalize),
                 ("weight_mode", a.weight_mode),
                 ("confidence_floor", a.confidence_floor),
                 ("dice_weight", a.dice_weight),
                 ("dice_target", a.dice_target),
                 ("learning_rate", a.learning_rate), ("seed", a.seed),
                 ("lr_schedule", a.lr_schedule),
                 ("empty_penalty", a.empty_penalty), ("empty_topk", a.empty_topk),
                 ("empty_penalty_ids", a.empty_penalty_ids),
                 ("neg_dir", a.neg_dir), ("neg_weight", a.neg_weight),
                 ("oversample_ids", a.oversample_ids),
                 ("oversample_factor", a.oversample_factor)):
        if v is not None:
            setattr(cfg, k, v)
    if a.no_confidence:
        cfg.confidence_weighting = False
    if a.legacy_batch_weight:
        cfg.legacy_batch_weight = True

    manifest = pd.read_csv(a.manifest)
    out = Path(a.out)
    if (a.held_out is None) == (not a.all_batches):
        p.error("give exactly one of --held-out or --all-batches")
    model, _ = train_fold(manifest, a.root, a.held_out, cfg, out)

    if a.all_batches:
        summary = {"held_out_batch": None, "final_model": True}
    else:
        from .splits import split_by_batch
        va = split_by_batch(manifest, validation=[a.held_out]).subset(
            manifest, "validation")
        pred = predict_frame(model, va, a.root, cfg)
        pred.to_csv(out / "predictions_heldout.csv", index=False)
        summary = {"held_out_batch": a.held_out,
                   "dice_vs_teacher": float(pred["dice_vs_teacher"].mean()),
                   "floor": floor_test(pred)}

    if a.reserved_root:
        rroot = Path(a.reserved_root)
        rman = pd.read_csv(rroot / "manifest.csv")
        rpred = predict_frame(model, rman, rroot, cfg)
        rpred.to_csv(out / "predictions_reserved.csv", index=False)
        summary["external"] = external_test(rpred)

    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps(summary, indent=2, default=float), flush=True)
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
