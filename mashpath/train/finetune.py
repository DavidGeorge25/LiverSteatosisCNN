"""Fine-tune a trained fold on expert-corrected tiles, and say whether it helped.

    python -m mashpath.train.finetune \\
        --run outputs/unet/fir_lobo_v4_certainty --fold 2026-04-20_CCl4_HE \\
        --refined outputs/hitl/refined/r1 --reference outputs/hitl/reference/r1 \\
        --reserved-root outputs/dataset_v4_local_reserved \\
        --out outputs/unet/ft_r1/2026-04-20_CCl4_HE

    python -m mashpath.train.finetune report outputs/unet/ft_r1

WHAT IS TRAINED ON. The refined dataset `apply.refine_dataset` writes holds
every training tile: the reviewed ones with expert labels and a per-pixel
weight map (`weights/`), the rest symlinked to the teacher's. A fine-tuning
batch mixes the two:

  corrected   `hitl_reviewed` tiles, label from the experts, BCE weighted by
              the agreement map times `--corrected-weight`, Dice scored
              against the label pulled toward 0.5 where reviewers disagreed
              (`load_example`). Only tiles from this fold's TRAINING batches:
              a corrected tile from the held-out batch would put the unseen
              stain into the fit and the fold would no longer measure what
              it says.
  replay      unreviewed tiles from the same training batches, the teacher's
              label with the original recipe (certainty-weighted BCE, Dice
              against the vote fraction). Without replay a few hundred corrected
              tiles would drag the model wherever they happen to sit and it
              would forget the 30,000 tiles it learned the stain from; with
              `--replay-ratio 0.5` half of every batch is a reminder.
              `--replay-reward` re-weights replay tiles by a reward model's
              score of their teacher label (`hitl/reward.py`): reward-weighted
              fine-tuning, the RLHF-flavoured option.

THE LOSS GETS ITS WEIGHTS THROUGH y_true. Keras 3 (3.14 on Fir, 3.15 here)
does not pass a dataset's `sample_weight` into a plain-function loss -- it
calls `fn(y_true, y_pred)` and multiplies the scalar it returns afterwards --
so the `sample_weight` argument of a loss is always None at train time.
Here the label and both weight maps travel as three channels of y_true and
the loss unpacks them, which makes the weighting impossible to drop
silently. `unet.pack_weights` now does the same for the from-scratch trainer.
(Measured; see docs/STEATOSIS_EXPERT_LOOP.md §9.)

WHAT CHOOSES THE CHECKPOINT. A dev split of the CORRECTED tiles, by slide --
an expert-labelled early-stopping set. Never the reference set: that is the
test, and a test that chose the epoch is not one. If too few corrected slides
exist to split, dev falls back to replay tiles and the summary says so.

WHAT IS REPORTED, for the base checkpoint AND the fine-tuned one, in the same
run so the delta has one code path:

  expert Dice      vs the reference CONSENSUS (`ingest.py`), per batch, worst
                   first, with the fold's held-out batch flagged -- the only
                   accuracy number this project could ever quote, and the
                   held-out-batch rows are the only ones not touched by the
                   fit's stain. The TEACHER's Dice vs the same consensus sits
                   beside it: the question is whether the student moved
                   closer to the experts than the labels it learned from.
  external         R22-354 chow vs NASH AUC, Cohen's d, chow max, NASH min.
  floor            CCl4 mean / worst slide, on the CCl4 fold.
  forgetting       dice_vs_teacher on replay dev tiles, base vs fine-tuned.

`summary.json` keeps the keys `unet.py` writes (held_out_batch,
dice_vs_teacher, floor, external) so `compare_runs` and `report_folds` read a
fine-tuned run unchanged, and adds `expert`, `base`, `forgetting` and
`provenance`: the base checkpoint's digest, the refined dataset's
`refine.json` (rounds, correction files), the reviewers whose records reached
the labels, and the reference set version -- enough to trace any model to the
exact corrections that made it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("KERAS_BACKEND", "tensorflow")

REPO = Path(__file__).resolve().parents[2]
CCL4 = "2026-04-20_CCl4_HE"


@dataclass
class FinetuneConfig:
    learning_rate: float = 1e-4        # a tenth of the original: adjust, not relearn
    epochs: int = 20
    steps_per_epoch: int = 0           # 0 = auto: ~4 passes over corrected tiles
    batch_size: int = 16
    crop: int = 256
    replay_ratio: float = 0.5
    corrected_weight: float = 3.0
    replay_weight: float = 1.0
    dice_weight: float = 1.0
    augment: str = "strong"
    dev_fraction: float = 0.25
    min_dev_slides: int = 2
    patience: int = 4
    replay_reward: str = ""
    reward_beta: float = 1.0
    max_replay: int = 0                # 0 = every eligible replay tile
    max_eval: int = 0                  # smoke: cap tiles per evaluation set
    freeze_encoder: bool = False
    seed: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


# ---- provenance -------------------------------------------------------------

def sha12(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


def _commit() -> str:
    try:
        return subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, timeout=5).stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def correction_provenance(refined: Path) -> dict:
    """Which rounds and reviewers reached this refined dataset's labels."""
    rj = refined / "refine.json"
    if not rj.exists():
        return {"refine_json": None}
    prov = json.loads(rj.read_text())
    out = {"refine_json": str(rj), "rounds": prov.get("rounds"),
           "corrections": prov.get("corrections"), "records": prov.get("records"),
           "tiles_reviewed": prov.get("tiles_reviewed"),
           "teacher_relabel": prov.get("teacher_relabel"), "source": prov.get("src")}
    try:
        from ..hitl import schema
        recs = list(schema.read([p for p in prov.get("corrections", []) if Path(p).exists()]))
        if prov.get("rounds"):
            recs = [r for r in recs if r.round in set(prov["rounds"])]
        kinds: dict[str, int] = {}
        for r in recs:
            kinds[r.reviewer_id] = kinds.get(r.reviewer_id, 0) + 1
        out["reviewers"] = kinds
        out["rounds_seen"] = sorted({r.round for r in recs})
    except Exception as exc:  # noqa: BLE001 -- provenance must not kill a run
        out["reviewers_error"] = str(exc)
    return out


# ---- data ---------------------------------------------------------------------

def _read(path: Path, color: bool = False) -> np.ndarray:
    import cv2
    im = cv2.imread(str(path), cv2.IMREAD_COLOR if color else cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB) if color else im


class Roots:
    """Where each file of a tile comes from.

    The refined dataset `apply.refine_dataset` writes holds real files only for
    REVIEWED tiles; everything else is a symlink into the source dataset on the
    machine that built it. Copied to the cluster without links (`rsync -r`), it
    is a few hundred real files and the source dataset already on the cluster
    supplies the rest. So: refined file if it is a real, readable file, else
    the source's. With source == refined this is the plain single-root case.
    """

    def __init__(self, refined: Path, source: Path | None = None):
        self.refined = Path(refined)
        self.source = Path(source) if source else self.refined

    def __call__(self, sub: str, tid: str) -> Path:
        p = self.refined / sub / f"{tid}.png"
        return p if p.exists() else self.source / sub / f"{tid}.png"


def load_example(root, tid: str, corrected: bool, cfg: FinetuneConfig,
                 tile_weight: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """(x float32 HxWx3 in [0,1], y float32 HxWx4 = [label, w_bce, v, k]).

    `v` is the Dice term's SOFT TARGET and `k` a per-tile scalar on it (see
    `packed_loss`). For a replay tile v is the teacher's vote fraction. For a
    corrected tile it is the expert label pulled toward 0.5 where the
    reviewers disagreed: 0.5 + (label - 0.5) * w, the encoding
    `apply.confidence_png` writes, so a contested pixel asks for nothing
    either way and an agreed one asks for its label in full. The BCE weight
    is the reviewers' agreement (corrected) or the teacher's certainty
    (replay), times the tile's weight.
    """
    R = root if isinstance(root, Roots) else Roots(root)
    x = _read(R("images", tid), True).astype(np.float32) / 255.0
    lab = (_read(R("labels", tid)) > 127).astype(np.float32)
    if corrected:
        wp = R.refined / "weights" / f"{tid}.png"
        if wp.exists():
            w = _read(wp).astype(np.float32) / 255.0
        else:   # refined tile without a weight map: derive from confidence
            c = _read(R("confidence", tid)).astype(np.float32) / 255.0
            w = np.abs(2 * c - 1)
        k = cfg.corrected_weight * tile_weight
        y = np.dstack([lab, w * k, 0.5 + (lab - 0.5) * w, np.full_like(lab, k)])
    else:
        v = _read(R("confidence", tid)).astype(np.float32) / 255.0
        k = cfg.replay_weight * tile_weight
        y = np.dstack([lab, np.maximum(v, 1 - v) * k, v, np.full_like(lab, k)])
    return x, y.astype(np.float32)


def make_ft_dataset(root, rows: pd.DataFrame, cfg: FinetuneConfig,
                    training: bool, weights: dict[str, float] | None = None):
    """tf.data of (x, y4). Training: infinite, cropped, flipped, colour-jittered."""
    import tensorflow as tf
    ids = rows["id"].tolist()
    corr = rows["hitl_reviewed"].astype(bool).tolist() if "hitl_reviewed" in rows else [False] * len(ids)
    tw = [float((weights or {}).get(i, 1.0)) for i in ids]
    aug = None
    if training and cfg.augment != "none":
        from .augment import default_pipeline
        aug = default_pipeline(cfg.augment)

    def _load(i, c, w):
        x, y = load_example(root, i.decode() if isinstance(i, bytes) else str(i), bool(c), cfg, float(w))
        return x, y

    def load(i, c, w):
        x, y = tf.numpy_function(_load, [i, c, w], [tf.float32, tf.float32])
        x.set_shape((None, None, 3)); y.set_shape((None, None, 4))
        return x, y

    def crop_flip(x, y):
        s = tf.concat([x, y], -1)
        s = tf.image.random_crop(s, (cfg.crop, cfg.crop, 7))
        s = tf.image.random_flip_left_right(s)
        s = tf.image.random_flip_up_down(s)
        s = tf.image.rot90(s, tf.random.uniform((), 0, 4, tf.int32))
        return s[..., :3], s[..., 3:]

    def colour(x, y):
        def _np(a):
            u8 = (np.clip(a, 0, 1) * 255).astype(np.uint8)
            return aug(u8).astype(np.float32) / 255.0
        out = tf.numpy_function(_np, [x], tf.float32)
        out.set_shape(x.shape)
        return out, y

    AUTO = tf.data.AUTOTUNE
    ds = tf.data.Dataset.from_tensor_slices((ids, corr, tw))
    if training:
        ds = ds.shuffle(max(len(ids), 1), seed=cfg.seed, reshuffle_each_iteration=True).repeat()
    ds = ds.map(load, num_parallel_calls=AUTO)
    if training:
        ds = ds.map(crop_flip, num_parallel_calls=AUTO)
        if aug is not None:
            ds = ds.map(colour, num_parallel_calls=AUTO)
    return ds


def packed_loss(dice_weight: float = 1.0):
    """Weighted BCE + soft-label Dice, everything unpacked from y_true.

    y_true is [label, w_bce, v, k]. Same reductions as `unet.weighted_bce` /
    `unet.soft_label_dice_loss`: BCE is a mean over WEIGHT, Dice is pooled
    over the batch with smoothing 1.0 and scored against the soft target v,
    with k -- constant across a tile -- scaling that tile's share of both
    sums. k is never 0 on a pixel of a tile that is in the batch, so
    `sum(k p)` runs over every pixel and an invented droplet costs overlap
    wherever it lands. Until 2026-10-21 the Dice here carried a per-PIXEL
    weight on both sums, which for replay tiles was the vote fraction: 0 on
    unanimous background, so fat predicted there was invisible to the term
    (`unet.soft_dice_loss` records the measured consequences)."""
    import keras.ops as K

    def loss(y_true, y_pred):
        y, wb = y_true[..., 0:1], y_true[..., 1:2]
        v, k = y_true[..., 2:3], y_true[..., 3:4]
        eps = 1e-7
        p = K.clip(y_pred, eps, 1 - eps)
        bce = -(y * K.log(p) + (1 - y) * K.log(1 - p))
        out = K.sum(bce * wb) / (K.sum(wb) + eps)
        if dice_weight:
            num = 2.0 * K.sum(k * v * y_pred)
            den = K.sum(k * v) + K.sum(k * y_pred)
            out = out + dice_weight * (1.0 - (num + 1.0) / (den + 1.0))
        return out
    loss.__name__ = "packed_bce_dice"
    return loss


def split_dev(corr: pd.DataFrame, fraction: float, min_slides: int, seed: int):
    """Whole slides of corrected tiles for early stopping, stratified by batch."""
    rng = np.random.default_rng(seed)
    slides = sorted(corr["slide"].unique())
    if len(slides) < min_slides + 1:
        return corr, corr.iloc[0:0]
    dev: list[str] = []
    for _, g in corr.groupby("batch"):
        s = sorted(g["slide"].unique())
        n = int(round(len(s) * fraction))
        if n and len(s) > 1:
            dev += list(rng.choice(s, min(n, len(s) - 1), replace=False))
    if len(dev) < min_slides:
        extra = [s for s in slides if s not in dev]
        dev += list(rng.choice(extra, min(min_slides - len(dev), len(extra) - 1), replace=False))
    d = corr[corr["slide"].isin(dev)]
    return corr[~corr["slide"].isin(dev)], d


# ---- evaluation ---------------------------------------------------------------

def predict_masks(model, root, ids: list[str], batch: int = 8,
                  threshold: float = 0.5) -> dict[str, np.ndarray]:
    """Whole 512 px tiles, tissue-confined, like `unet.predict_frame`."""
    R = root if isinstance(root, Roots) else Roots(root)
    out = {}
    for i in range(0, len(ids), batch):
        chunk = ids[i:i + batch]
        x = np.stack([_read(R("images", t), True) for t in chunk]).astype(np.float32) / 255.0
        p = np.asarray(model.predict_on_batch(x))[..., 0] >= threshold
        for t, m in zip(chunk, p):
            tp = R("tissue", t)
            if tp.exists():
                m = m & (_read(tp) > 127)
            out[t] = m
    return out


def _dice(a, b) -> float:
    from .unet import dice
    return dice(a, np.asarray(b, float), 0.5)


def expert_eval(models: dict, reference: Path, teacher_root: Path | None,
                held_out: str, cap: int = 0) -> pd.DataFrame:
    """Per reference tile: Dice of each model (and of the teacher) vs the
    expert consensus."""
    man = pd.read_csv(reference / "manifest.csv")
    if cap:
        man = man.groupby("batch", group_keys=False).head(max(cap // max(man.batch.nunique(), 1), 1))
    ids = man["id"].tolist()
    cons = {t: _read(reference / "labels" / f"{t}.png") > 127 for t in ids}
    rows = {t: {"id": t} for t in ids}
    for name, m in models.items():
        pred = predict_masks(m, reference, ids)
        for t in ids:
            rows[t][f"dice_{name}"] = _dice(cons[t], pred[t])
            rows[t][f"px_{name}"] = int(pred[t].sum())
    if teacher_root is not None:
        for t in ids:
            lp = teacher_root / "labels" / f"{t}.png"
            if lp.exists():
                rows[t]["dice_teacher"] = _dice(cons[t], _read(lp) > 127)
    df = man[["id", "slide", "batch"] + [c for c in ("n_reviewers", "agreement_mean", "fat_fraction")
                                        if c in man.columns]].merge(pd.DataFrame(rows.values()), on="id")
    df["consensus_px"] = [int(cons[t].sum()) for t in df["id"]]
    df["held_out"] = df["batch"] == held_out
    return df


def paired_ci(a: np.ndarray, b: np.ndarray, n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Mean of (b - a) with a percentile bootstrap 95% CI over tiles."""
    d = np.asarray(b, float) - np.asarray(a, float)
    if len(d) == 0:
        return (float("nan"),) * 3
    rng = np.random.default_rng(seed)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def expert_summary(df: pd.DataFrame) -> dict:
    def block(g):
        s = {"tiles": int(len(g))}
        for c in ("dice_base", "dice_finetuned", "dice_teacher"):
            if c in g:
                s[c] = float(g[c].mean())
        if {"dice_base", "dice_finetuned"} <= set(g.columns) and len(g):
            m, lo, hi = paired_ci(g["dice_base"], g["dice_finetuned"])
            s["delta"], s["delta_lo"], s["delta_hi"] = m, lo, hi
        return s
    per = {b: block(g) for b, g in df.groupby("batch")}
    return {"all": block(df), "held_out_batch": block(df[df["held_out"]]),
            "seen_batches": block(df[~df["held_out"]]), "per_batch": per}


def cohens_d(chow, nash) -> float:
    a, b = np.asarray(chow, float), np.asarray(nash, float)
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    s = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return float((b.mean() - a.mean()) / s) if s > 0 else float("nan")


def unet_cfg(fold_dir: Path | None):
    from .unet import UNetConfig
    cfg = UNetConfig()
    if fold_dir and (fold_dir / "config.json").exists():
        d = json.loads((fold_dir / "config.json").read_text())
        for k in cfg.__dataclass_fields__:
            if k in d:
                setattr(cfg, k, d[k])
    return cfg


def external_block(model, reserved_root: Path, ucfg, cap: int = 0) -> tuple[dict, pd.DataFrame]:
    from .unet import external_test, predict_frame, slide_summary
    rman = pd.read_csv(reserved_root / "manifest.csv")
    if cap:
        rman = rman.groupby("slide", group_keys=False).head(max(cap // rman.slide.nunique(), 1))
    rpred = predict_frame(model, rman, reserved_root, ucfg)
    ext = external_test(rpred)
    sl = slide_summary(rpred)
    ext["cohens_d"] = cohens_d(sl[sl.diet == "chow"].model_fat, sl[sl.diet == "nash"].model_fat)
    return ext, rpred


# ---- one fold -----------------------------------------------------------------

def finetune_fold(checkpoint: Path, refined: Path, out: Path, cfg: FinetuneConfig,
                  held_out: str | None = None, reference: Path | None = None,
                  reserved_root: Path | None = None, teacher_root: Path | None = None,
                  skip_heldout: bool = False, verbose: int = 2,
                  source_root: Path | None = None,
                  exclude_ids: list[Path] | None = None) -> dict:
    import keras
    import tensorflow as tf
    from .splits import RESERVED_BATCHES, split_by_batch
    from .unet import floor_test, predict_frame

    t_start = time.time()
    out.mkdir(parents=True, exist_ok=True)
    fold_dir = checkpoint.parent
    fold_cfg = json.loads((fold_dir / "config.json").read_text()) if (fold_dir / "config.json").exists() else {}
    held_out = held_out or fold_cfg.get("held_out_batch")
    if not held_out:
        raise ValueError("cannot tell which batch this checkpoint held out; pass --held-out")
    ucfg = unet_cfg(fold_dir)
    keras.utils.set_random_seed(cfg.seed)
    if source_root is None and (refined / "refine.json").exists():
        src = Path(json.loads((refined / "refine.json").read_text()).get("src", ""))
        source_root = src if (src / "manifest.csv").exists() else None
    R = Roots(refined, source_root)
    # The teacher's own labels, for held-out scoring and the forgetting check:
    # the source dataset when there is one (refined labels of a reviewed tile
    # are the experts', not the teacher's).
    teacher_root = teacher_root or source_root or refined

    man = pd.read_csv(refined / "manifest.csv")
    if "hitl_reviewed" not in man.columns:
        raise ValueError(f"{refined} has no hitl_reviewed column: not a refined dataset")
    man["hitl_reviewed"] = man["hitl_reviewed"].astype(str).str.lower().eq("true")
    split = split_by_batch(man, validation=[held_out])
    train = split.subset(man, "train")
    if man["batch"].isin(RESERVED_BATCHES).any():
        raise ValueError("refined dataset contains a reserved batch")

    # The reference set must never be trained on, whatever refine_dataset did.
    ref_ids: set[str] = set()
    if reference is not None and (reference / "manifest.csv").exists():
        ref_ids = set(pd.read_csv(reference / "manifest.csv")["id"])
    from ..hitl.select import REFERENCE_POOL, read_id_list
    lists = exclude_ids if exclude_ids is not None else (
        [REFERENCE_POOL] if REFERENCE_POOL.exists() else [])
    for f in lists:
        ref_ids |= set(read_id_list(f))
    leak = sorted(set(train["id"]) & ref_ids)
    if leak:
        raise ValueError(f"{len(leak)} reference tiles are in the training manifest "
                         f"(e.g. {leak[0]}); rebuild the refined dataset with "
                         f"exclude=reference_ids.txt")

    corr = train[train["hitl_reviewed"]]
    replay = train[~train["hitl_reviewed"]]
    heldout_corrected = man[(man["batch"] == held_out) & man["hitl_reviewed"]]
    if corr.empty:
        raise ValueError(f"no corrected tiles in the training batches of fold {held_out!r}")
    fit_c, dev_c = split_dev(corr, cfg.dev_fraction, cfg.min_dev_slides, cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    # Replay dev: whole slides, for the forgetting measurement and as the
    # early-stopping fallback.
    rs = sorted(replay["slide"].unique())
    rdev_slides = set(rng.choice(rs, max(1, len(rs) // 12), replace=False)) if len(rs) > 2 else set()
    replay_dev = replay[replay["slide"].isin(rdev_slides)]
    replay_fit = replay[~replay["slide"].isin(rdev_slides)]
    if cfg.max_replay and len(replay_fit) > cfg.max_replay:
        replay_fit = replay_fit.sample(cfg.max_replay, random_state=cfg.seed)
    replay_dev = replay_dev.sample(min(len(replay_dev), cfg.max_eval or 256), random_state=cfg.seed)

    rweights = None
    if cfg.replay_reward:
        from ..hitl.reward import reward_weights
        rweights = reward_weights(pd.read_csv(cfg.replay_reward), cfg.reward_beta).to_dict()

    dev_kind = "expert" if len(dev_c) else "replay"
    dev_rows = dev_c if len(dev_c) else replay_dev
    print(f"fold {held_out}: corrected fit {len(fit_c)} tiles / {fit_c.slide.nunique()} slides, "
          f"expert dev {len(dev_c)} / {dev_c.slide.nunique() if len(dev_c) else 0}, "
          f"replay {len(replay_fit)} (+{len(replay_dev)} dev), "
          f"corrected tiles in held-out batch excluded from fit: {len(heldout_corrected)}; "
          f"early stopping on {dev_kind} dev", flush=True)

    base = keras.models.load_model(str(checkpoint), compile=False)
    model = keras.models.load_model(str(checkpoint), compile=False)
    if cfg.freeze_encoder:
        # Encoder = everything before the first transposed conv.
        for layer in model.layers:
            if isinstance(layer, keras.layers.Conv2DTranspose):
                break
            layer.trainable = False
    model.compile(optimizer=keras.optimizers.Adam(cfg.learning_rate),
                  loss=packed_loss(cfg.dice_weight))

    dc = make_ft_dataset(R, fit_c, cfg, True)
    parts, w = [dc], [1.0]
    if cfg.replay_ratio > 0 and len(replay_fit):
        parts.append(make_ft_dataset(R, replay_fit, cfg, True, rweights))
        w = [1 - cfg.replay_ratio, cfg.replay_ratio]
    train_ds = (tf.data.Dataset.sample_from_datasets(parts, weights=w, seed=cfg.seed)
                if len(parts) > 1 else dc).batch(cfg.batch_size).prefetch(tf.data.AUTOTUNE)
    steps = cfg.steps_per_epoch or max(8, int(np.ceil(4 * len(fit_c) / max(cfg.batch_size * (1 - cfg.replay_ratio), 1))))
    dev_ds = make_ft_dataset(R, dev_rows, cfg, False).batch(max(cfg.batch_size // 2, 1))

    hist = model.fit(train_ds, steps_per_epoch=steps, epochs=cfg.epochs,
                     validation_data=dev_ds, verbose=verbose,
                     callbacks=[
                         keras.callbacks.ModelCheckpoint(str(out / "best.keras"), monitor="val_loss",
                                                         save_best_only=True),
                         keras.callbacks.EarlyStopping(monitor="val_loss", patience=cfg.patience,
                                                       restore_best_weights=True),
                         keras.callbacks.CSVLogger(str(out / "history.csv"))])
    # The base model's dev loss, so "the fine-tune improved dev" is a number.
    base.compile(loss=packed_loss(cfg.dice_weight))
    base_dev = float(base.evaluate(dev_ds, verbose=0))
    best_dev = float(min(hist.history["val_loss"]))
    t_fit = time.time() - t_start

    models = {"base": base, "finetuned": model}
    summary: dict = {"held_out_batch": held_out,
                     "dev": {"kind": dev_kind, "base_loss": base_dev, "finetuned_loss": best_dev,
                             "epochs_run": len(hist.history["val_loss"]),
                             "best_epoch": int(np.argmin(hist.history["val_loss"])) + 1},
                     "fit_seconds": round(t_fit, 1)}

    # forgetting: agreement with the teacher on replay tiles neither model fit
    forget = {}
    if len(replay_dev):
        ids = replay_dev["id"].tolist()
        lab = {t: _read(Path(teacher_root) / "labels" / f"{t}.png") > 127 for t in ids}
        for name, m in models.items():
            pr = predict_masks(m, R, ids)
            forget[f"dice_vs_teacher_{name}"] = float(np.mean([_dice(lab[t], pr[t]) for t in ids]))
        forget["tiles"] = len(ids)
    summary["forgetting"] = forget

    if reference is not None and (reference / "manifest.csv").exists():
        ex = expert_eval(models, reference, Path(teacher_root), held_out, cfg.max_eval)
        ex.to_csv(out / "expert_eval.csv", index=False)
        summary["expert"] = expert_summary(ex)
    else:
        summary["expert"] = {"error": "no reference consensus given (--reference)"}

    if not skip_heldout:
        va = split.subset(man, "validation")
        if cfg.max_eval:
            va = va.groupby("slide", group_keys=False).head(max(cfg.max_eval // va.slide.nunique(), 1))
        # Held-out tiles are scored against the TEACHER (dice_vs_teacher), as
        # unet.py scores them; reviewed held-out tiles have expert labels in
        # the refined root, and those belong to the expert columns instead.
        for name, m in models.items():
            pv = predict_frame(m, va, Path(teacher_root), ucfg)
            if name == "finetuned":
                pv.to_csv(out / "predictions_heldout.csv", index=False)
                summary["dice_vs_teacher"] = float(pv["dice_vs_teacher"].mean())
                summary["floor"] = floor_test(pv)
            else:
                summary.setdefault("base", {})["dice_vs_teacher"] = float(pv["dice_vs_teacher"].mean())
                summary["base"]["floor"] = floor_test(pv)
    if reserved_root is not None and (reserved_root / "manifest.csv").exists():
        for name, m in models.items():
            ext, rpred = external_block(m, reserved_root, ucfg, cfg.max_eval)
            if name == "finetuned":
                rpred.to_csv(out / "predictions_reserved.csv", index=False)
                summary["external"] = ext
            else:
                rpred.to_csv(out / "predictions_reserved_base.csv", index=False)
                summary.setdefault("base", {})["external"] = ext

    gpus = [d.name for d in tf.config.list_physical_devices("GPU")]
    prov = {"base_checkpoint": str(checkpoint), "base_sha12": sha12(checkpoint),
            "base_config": fold_cfg, "refined": str(refined),
            "source_root": str(source_root) if source_root else None,
            "corrections": correction_provenance(refined),
            "reference": json.loads((reference / "reference.json").read_text())
            if reference is not None and (reference / "reference.json").exists() else None,
            "reserved_root": str(reserved_root) if reserved_root else None,
            "commit": _commit(), "tensorflow": tf.__version__, "keras": keras.__version__,
            "host": platform.node(), "gpus": gpus,
            "created": time.strftime("%Y-%m-%d %H:%M"),
            "finetuned_sha12": sha12(out / "best.keras") if (out / "best.keras").exists() else None}
    summary["provenance"] = prov
    (out / "config.json").write_text(json.dumps(
        {**cfg.to_dict(), "held_out_batch": held_out, "base_checkpoint": str(checkpoint),
         "fit_corrected": len(fit_c), "dev_corrected": len(dev_c),
         "dev_slides": sorted(dev_rows["slide"].unique()), "replay_fit": len(replay_fit),
         "heldout_corrected_excluded": len(heldout_corrected),
         # unet.py's keys, so the fold can be predicted with its own recipe
         **{k: getattr(ucfg, k) for k in ("base_filters", "depth", "dropout", "crop",
                                          "stain_normalize")}}, indent=2, default=str))
    (out / "lineage.json").write_text(json.dumps({
        "model": str(out / "best.keras"), "model_sha12": prov["finetuned_sha12"],
        "parent": str(checkpoint), "parent_sha12": prov["base_sha12"],
        "teacher_relabel": prov["corrections"].get("teacher_relabel"),
        "rounds": prov["corrections"].get("rounds_seen") or prov["corrections"].get("rounds"),
        "reviewers": prov["corrections"].get("reviewers"),
        "reference": (prov["reference"] or {}).get("round")}, indent=2, default=str))
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps({k: v for k, v in summary.items() if k != "provenance"}, indent=2, default=float),
          flush=True)
    return summary


# ---- report -------------------------------------------------------------------

def report(run: Path) -> str:
    """Per fold, worst held-out-batch expert Dice first."""
    rows = []
    for f in sorted(p for p in run.iterdir() if (p / "summary.json").exists()):
        s = json.loads((f / "summary.json").read_text())
        ex = s.get("expert", {})
        ho, al = ex.get("held_out_batch", {}), ex.get("all", {})
        e, eb = s.get("external", {}), s.get("base", {}).get("external", {})
        fl, flb = s.get("floor", {}), s.get("base", {}).get("floor", {})
        fg = s.get("forgetting", {})
        rows.append({
            "fold": s.get("held_out_batch", f.name), "ref_tiles_heldout": ho.get("tiles", 0),
            "expert_base": ho.get("dice_base"), "expert_ft": ho.get("dice_finetuned"),
            "delta": ho.get("delta"), "lo": ho.get("delta_lo"), "hi": ho.get("delta_hi"),
            "teacher": ho.get("dice_teacher"),
            "expert_all_base": al.get("dice_base"), "expert_all_ft": al.get("dice_finetuned"),
            "auc": e.get("model_auc"), "auc_base": eb.get("model_auc"),
            "d": e.get("cohens_d"), "d_base": eb.get("cohens_d"),
            "chow_max": e.get("model_chow_max"), "nash_min": e.get("model_nash_min"),
            "floor_mean": fl.get("model_mean"), "floor_worst": fl.get("model_worst"),
            "floor_base_worst": flb.get("model_worst"),
            "forget_base": fg.get("dice_vs_teacher_base"), "forget_ft": fg.get("dice_vs_teacher_finetuned"),
        })
    if not rows:
        return f"no fine-tuned folds under {run}\n"
    df = pd.DataFrame(rows).sort_values("expert_ft", na_position="first")
    df.to_csv(run / "finetune_folds.csv", index=False)
    f = lambda v, p=3: "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{p}f}"
    pct = lambda v: "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{100 * v:.3f}"
    L = [f"# Fine-tuned on expert corrections: {run.name}", "",
         "Expert Dice is against the reference CONSENSUS on the fold's held-out batch only "
         "(tiles whose stain the fit never saw); n is small, so read the CI.", "",
         "| held-out batch | ref tiles | expert Dice base | fine-tuned | Δ [95% CI] | teacher vs experts | all ref tiles base → ft | AUC base → ft | d base → ft | chow max % | NASH min % | CCl4 floor mean / worst % | teacher-agreement on replay base → ft |",
         "| --- | ---: | ---: | ---: | --- | ---: | --- | --- | --- | ---: | ---: | --- | --- |"]
    for _, r in df.iterrows():
        L.append(f"| {r.fold} | {r.ref_tiles_heldout} | {f(r.expert_base)} | {f(r.expert_ft)} | "
                 f"{f(r.delta)} [{f(r.lo)}, {f(r.hi)}] | {f(r.teacher)} | "
                 f"{f(r.expert_all_base)} → {f(r.expert_all_ft)} | {f(r.auc_base)} → {f(r.auc)} | "
                 f"{f(r.d_base, 2)} → {f(r.d, 2)} | {pct(r.chow_max)} | {pct(r.nash_min)} | "
                 f"{pct(r.floor_mean)} / {pct(r.floor_worst)} | {f(r.forget_base)} → {f(r.forget_ft)} |")
    ok = df["expert_ft"].notna()
    if ok.any():
        w = df[ok].iloc[0]
        L += ["", f"**Worst held-out batch: {w.fold}, expert Dice {f(w.expert_ft)} "
                  f"(base {f(w.expert_base)}).** Mean over folds {f(df.loc[ok, 'expert_ft'].mean())}, "
                  f"spread {f(df.loc[ok, 'expert_ft'].max() - df.loc[ok, 'expert_ft'].min())}."]
    L += ["", "A fine-tune that raises expert Dice while AUC, d or the CCl4 floor regress has "
          "traded the one external validation for agreement with a handful of tiles; "
          "it does not ship.", ""]
    md = "\n".join(L)
    (run / "FINETUNE_REPORT.md").write_text(md)
    return md


def main(argv: list[str] | None = None) -> int:
    import sys
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "report":
        print(report(Path(argv[1])))
        return 0
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--checkpoint", default=None, help="a fold's best.keras")
    p.add_argument("--run", default=None, help="LOBO run dir; with --fold picks <run>/<fold>/best.keras")
    p.add_argument("--fold", default=None)
    p.add_argument("--held-out", default=None, help="override the checkpoint's held-out batch")
    p.add_argument("--refined", required=True, help="apply.refine_dataset output")
    p.add_argument("--reference", default=None, help="ingest.py reference consensus dir")
    p.add_argument("--reserved-root", default=None)
    p.add_argument("--teacher-root", default=None, help="teacher labels for teacher-vs-expert Dice")
    p.add_argument("--source-root", default=None,
                   help="dataset supplying every file the refined dir lacks "
                        "(default: refine.json's src, if present here)")
    p.add_argument("--out", required=True)
    p.add_argument("--exclude-ids", action="append", default=None,
                   help="id lists that must not appear in training (default: "
                        "outputs/hitl/sets/reference.txt when it exists)")
    p.add_argument("--skip-heldout", action="store_true")
    p.add_argument("--smoke", action="store_true",
                   help="2 epochs x 4 steps, 128 px crops, 40 tiles per evaluation set")
    for k, v in FinetuneConfig().to_dict().items():
        flag = "--" + k.replace("_", "-")
        if isinstance(v, bool):
            p.add_argument(flag, action="store_true", default=None)
        else:
            p.add_argument(flag, type=type(v), default=None)
    a = p.parse_args(argv)
    cfg = FinetuneConfig()
    if a.smoke:
        cfg.epochs, cfg.steps_per_epoch, cfg.crop, cfg.batch_size = 2, 4, 128, 4
        cfg.max_eval, cfg.max_replay, cfg.patience = 40, 400, 2
    for k in cfg.to_dict():
        v = getattr(a, k)
        if v is not None:
            setattr(cfg, k, v)
    ck = Path(a.checkpoint) if a.checkpoint else Path(a.run) / a.fold / "best.keras"
    if not ck.exists():
        raise FileNotFoundError(ck)
    finetune_fold(ck, Path(a.refined), Path(a.out), cfg, a.held_out,
                  Path(a.reference) if a.reference else None,
                  Path(a.reserved_root) if a.reserved_root else None,
                  Path(a.teacher_root) if a.teacher_root else None,
                  a.skip_heldout, source_root=Path(a.source_root) if a.source_root else None,
                  exclude_ids=[Path(x) for x in a.exclude_ids] if a.exclude_ids else None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
