"""Pathologist preferences, and a reward model trained on them.

This is the part of the loop that is genuinely "learning from human feedback"
in the RLHF sense, and it is deliberately the SECOND thing to use, not the
first -- see docs/STEATOSIS_EXPERT_LOOP.md §6. A correction is a dense
per-pixel target and supervised fine-tuning uses it directly; a preference
("A is the better label for this field") is one bit per field. What a
preference buys that a correction cannot is a judgment on a WHOLE mask that
nobody had to draw, which is cheap to give at volume (~5 s each) and is the
only signal that can rank outputs the experts never corrected.

THE RECORD (`Preference`). One per (pair, reviewer); append-only JSONL at
`outputs/hitl/prefs/<round>/<reviewer>.jsonl` -- a separate tree from
`rounds/`, so `schema.read(rounds/<round>)` never parses a preference as a
correction. `choice` is in terms of the pair's own `first`/`second`, never the
screen side; `shown_left` records which one was on the left so a side bias can
be measured.

IMPLIED PREFERENCES. Every correction is also a preference: the reviewer's
refined mask is preferred to the teacher's on that field (or tied with it, if
they changed nothing). `implied_pairs` turns a round of corrections into
pairs at no extra reviewer cost, so the reward model has data from round 1.

THE MODEL. A small CNN r(image, mask) -> scalar, trained Bradley-Terry:
P(first > second) = sigmoid(r_first - r_second). Ties target 0.5; "both
wrong" adds a hinge pushing both below the running median. Uses:

  rank / filter     score the teacher's label on every unreviewed tile and
                    drop or down-weight the worst from the replay set
                    (`score` -> CSV -> `finetune.py --replay-reward`).
  reward-weighted   weight each replay tile's loss by exp((r - mean) / beta),
  fine-tuning       clipped -- reward-weighted regression, the simplest
                    member of the RLHF family that needs no policy-gradient
                    machinery and cannot run away from the data.
  choose outputs    pick between candidate masks (teacher, student, TTA
                    variants) per tile at inference.

    python -m mashpath.hitl.reward train --root outputs/dataset_v4_local \\
        --prefs outputs/hitl/prefs --corrections outputs/hitl/rounds \\
        --out outputs/hitl/reward/rm_r1
    python -m mashpath.hitl.reward score --model outputs/hitl/reward/rm_r1 \\
        --root outputs/dataset_v4_local --out outputs/hitl/reward/rm_r1/teacher_scores.csv
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np
import pandas as pd

CHOICES = ("first", "second", "tie", "both_bad")
PREF_SCHEMA_VERSION = 1


@dataclass
class Preference:
    pair_id: str
    tile_id: str
    reviewer_id: str
    reviewer_kind: str               # "pathologist" | "model"
    round: str
    first_source: str                # e.g. "teacher@v4", "run:outputs/unet/x"
    second_source: str
    choice: str                      # one of CHOICES
    shown_left: str = "first"
    confidence: int = 2
    seconds: float = 0.0
    created: float = field(default_factory=time.time)
    client: str = ""
    schema_version: int = PREF_SCHEMA_VERSION

    def validate(self) -> "Preference":
        if self.reviewer_kind not in ("pathologist", "model"):
            raise ValueError(f"reviewer_kind {self.reviewer_kind!r}")
        if self.choice not in CHOICES:
            raise ValueError(f"choice {self.choice!r}")
        if self.shown_left not in ("first", "second"):
            raise ValueError(f"shown_left {self.shown_left!r}")
        if not 1 <= int(self.confidence) <= 3:
            raise ValueError("confidence must be 1..3")
        return self

    @classmethod
    def from_dict(cls, d: dict) -> "Preference":
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in d.items() if k in known})


def append_prefs(path: str | Path, recs: Iterable[Preference]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("a") as f:
        for r in recs:
            f.write(json.dumps(asdict(r.validate()), separators=(",", ":")) + "\n")
            n += 1
    return n


def read_prefs(paths) -> Iterator[Preference]:
    if isinstance(paths, (str, Path)):
        paths = [paths]
    for p in paths:
        p = Path(p)
        files = sorted(p.rglob("*.jsonl")) if p.is_dir() else [p]
        for fp in files:
            for line in fp.read_text().splitlines():
                if line.strip():
                    yield Preference.from_dict(json.loads(line))


def latest_prefs(recs: Iterable[Preference]) -> list[Preference]:
    out: dict[tuple[str, str], Preference] = {}
    for r in recs:
        k = (r.pair_id, r.reviewer_id)
        if k not in out or r.created >= out[k].created:
            out[k] = r
    return list(out.values())


# ---- training pairs ----------------------------------------------------------

@dataclass
class Pair:
    tile_id: str
    first: np.ndarray                # bool mask
    second: np.ndarray
    target: float                    # P(first better): 1, 0, or 0.5 for a tie
    both_bad: bool = False
    weight: float = 1.0
    source: str = "explicit"         # explicit | implied
    reviewer_id: str = ""


def _source_spec(s: str) -> str:
    return s.split("@", 1)[0]


def explicit_pairs(prefs: list[Preference], root: Path, batch_of: dict) -> list[Pair]:
    from .serve import mask_from_source
    models: dict = {}
    out = []
    conf_w = {1: 0.5, 2: 0.8, 3: 1.0}
    for p in prefs:
        m1 = mask_from_source(_source_spec(p.first_source), p.tile_id, root,
                              batch_of.get(p.tile_id, ""), models)
        m2 = mask_from_source(_source_spec(p.second_source), p.tile_id, root,
                              batch_of.get(p.tile_id, ""), models)
        t = {"first": 1.0, "second": 0.0, "tie": 0.5, "both_bad": 0.5}[p.choice]
        out.append(Pair(p.tile_id, m1, m2, t, p.choice == "both_bad",
                        conf_w[int(p.confidence)], "explicit", p.reviewer_id))
    return out


def implied_pairs(corrections, root: Path, min_changed_px: int = 30,
                  max_tiles: int | None = None) -> list[Pair]:
    """(reviewer's refined mask) vs (teacher label), per reviewed tile.

    Changed by fewer than `min_changed_px` pixels counts as the reviewer
    accepting the teacher: a tie, which teaches the model that a mask the
    expert left alone is not worse than itself -- the calibration anchor
    a preference-only dataset otherwise lacks."""
    from . import schema
    from .apply import collapse, refine
    from .candidates import tile_candidates
    recs = [c for c in collapse(corrections)]
    out = []
    for c in recs[:max_tiles] if max_tiles else recs:
        try:
            tile, tc = tile_candidates(c.tile_id, root)
            mask, _, info = refine(c.tile_id, [c], root, tile=tile, teacher=tc)
        except (KeyError, FileNotFoundError):
            continue
        mask = mask.astype(bool)
        changed = int((mask ^ tc.label).sum())
        t = 0.5 if changed < min_changed_px else 1.0
        out.append(Pair(c.tile_id, mask, tc.label.copy(), t, False,
                        0.5 if t == 0.5 else 1.0, "implied", c.reviewer_id))
    return out


# ---- the model ---------------------------------------------------------------

def build_reward_model(size: int = 256, width: int = 16):
    """r(image, mask): four channels in, one scalar out. Small on purpose:
    with hundreds of pairs, capacity is the overfitting knob."""
    from keras import layers, models
    inp = layers.Input((size, size, 4))
    x = inp
    for f in (width, width * 2, width * 4, width * 4):
        x = layers.Conv2D(f, 3, strides=2, padding="same", activation="relu")(x)
        x = layers.Conv2D(f, 3, padding="same", activation="relu")(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.2)(x)
    x = layers.Dense(32, activation="relu")(x)
    out = layers.Dense(1, dtype="float32")(x)
    return models.Model(inp, out, name="reward")


def _stack(rgb: np.ndarray, mask: np.ndarray, size: int) -> np.ndarray:
    import cv2
    x = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    m = cv2.resize(mask.astype(np.float32), (size, size), interpolation=cv2.INTER_AREA)
    return np.dstack([x, m[..., None]])


def _rgb(root: Path, tid: str) -> np.ndarray:
    import cv2
    return cv2.cvtColor(cv2.imread(str(root / "images" / f"{tid}.png")), cv2.COLOR_BGR2RGB)


def train_reward(pairs: list[Pair], root: Path, out: Path, size: int = 256,
                 epochs: int = 30, lr: float = 1e-3, val_fraction: float = 0.2,
                 seed: int = 0, verbose: int = 1) -> dict:
    """Bradley-Terry on (first, second, target). Held-out pairs are split BY
    TILE, so a tile's explicit and implied pairs never straddle the split."""
    import keras
    import tensorflow as tf
    keras.utils.set_random_seed(seed)
    out.mkdir(parents=True, exist_ok=True)
    tiles = sorted({p.tile_id for p in pairs})
    rng = np.random.default_rng(seed)
    val_t = set(rng.choice(tiles, max(1, int(len(tiles) * val_fraction)), replace=False)) \
        if len(tiles) > 4 else set()
    rgb = {t: _rgb(root, t) for t in tiles}

    def arrays(ps):
        a = np.stack([_stack(rgb[p.tile_id], p.first, size) for p in ps])
        b = np.stack([_stack(rgb[p.tile_id], p.second, size) for p in ps])
        y = np.array([p.target for p in ps], np.float32)
        w = np.array([p.weight for p in ps], np.float32)
        bb = np.array([p.both_bad for p in ps], np.float32)
        return a, b, y, w, bb

    tr = [p for p in pairs if p.tile_id not in val_t]
    va = [p for p in pairs if p.tile_id in val_t]
    model = build_reward_model(size)
    opt = keras.optimizers.Adam(lr)

    @tf.function
    def step(a, b, y, w, bb):
        with tf.GradientTape() as tape:
            ra = model(a, training=True)[:, 0]
            rb = model(b, training=True)[:, 0]
            logit = ra - rb
            bt = tf.nn.sigmoid_cross_entropy_with_logits(labels=y, logits=logit)
            # "both wrong": push both below zero (the running reference point
            # every tie anchors), hinged so a mask already judged bad stops
            # pulling.
            bad = bb * (tf.nn.relu(ra + 1.0) + tf.nn.relu(rb + 1.0))
            # A small L2 on the reward keeps the scale identifiable: BT only
            # sees differences, so without it r drifts.
            reg = 1e-3 * (ra ** 2 + rb ** 2)
            loss = tf.reduce_sum(w * (bt + bad + reg)) / (tf.reduce_sum(w) + 1e-6)
        g = tape.gradient(loss, model.trainable_variables)
        opt.apply_gradients(zip(g, model.trainable_variables))
        return loss

    A, B, Y, W, BB = arrays(tr)
    hist = []
    best, best_state = -1.0, None
    Va = arrays(va) if va else None
    for ep in range(epochs):
        idx = rng.permutation(len(A))
        losses = []
        for i in range(0, len(idx), 16):
            j = idx[i:i + 16]
            # Augment: the same flip/rotation on both members of a pair.
            k = int(rng.integers(4))
            a, b = np.rot90(A[j], k, axes=(1, 2)), np.rot90(B[j], k, axes=(1, 2))
            losses.append(float(step(tf.constant(a.copy()), tf.constant(b.copy()),
                                     tf.constant(Y[j]), tf.constant(W[j]),
                                     tf.constant(BB[j]))))
        rec = {"epoch": ep + 1, "loss": float(np.mean(losses))}
        if Va is not None:
            rec["val_accuracy"] = pair_accuracy(model, Va[0], Va[1], Va[2])
            if rec["val_accuracy"] >= best:
                best, best_state = rec["val_accuracy"], model.get_weights()
        hist.append(rec)
        if verbose:
            print(json.dumps(rec), flush=True)
    if best_state is not None:
        model.set_weights(best_state)
    model.save(str(out / "reward.keras"))
    meta = {"pairs_train": len(tr), "pairs_val": len(va),
            "explicit": sum(p.source == "explicit" for p in pairs),
            "implied": sum(p.source == "implied" for p in pairs),
            "reviewers": sorted({p.reviewer_id for p in pairs}),
            "size": size, "epochs": epochs, "seed": seed,
            "val_accuracy": best if best >= 0 else None,
            "train_accuracy": pair_accuracy(model, A, B, Y),
            "history": hist, "created": time.strftime("%Y-%m-%d %H:%M")}
    (out / "reward.json").write_text(json.dumps(meta, indent=2))
    return meta


def pair_accuracy(model, A, B, Y) -> float:
    """Fraction of non-tie pairs where the higher reward is the preferred
    mask. Ties are excluded: there is no right answer to get."""
    keep = Y != 0.5
    if not keep.any():
        return float("nan")
    ra = np.asarray(model.predict(A[keep], verbose=0))[:, 0]
    rb = np.asarray(model.predict(B[keep], verbose=0))[:, 0]
    return float(np.mean((ra > rb) == (Y[keep] > 0.5)))


def score_masks(model_dir: str | Path, root: str | Path, tile_ids: list[str],
                source: str = "teacher", batch_of: dict | None = None,
                size: int | None = None) -> pd.DataFrame:
    import keras
    from .serve import mask_from_source
    model_dir, root = Path(model_dir), Path(root)
    meta = json.loads((model_dir / "reward.json").read_text())
    size = size or meta["size"]
    model = keras.models.load_model(str(model_dir / "reward.keras"), compile=False)
    batch_of = batch_of or {}
    models: dict = {}
    rows = []
    for i in range(0, len(tile_ids), 32):
        chunk = tile_ids[i:i + 32]
        x = np.stack([_stack(_rgb(root, t), mask_from_source(
            source, t, root, batch_of.get(t, ""), models), size) for t in chunk])
        r = np.asarray(model.predict(x, verbose=0))[:, 0]
        rows += [{"id": t, "reward": float(v), "source": source} for t, v in zip(chunk, r)]
    return pd.DataFrame(rows)


def reward_weights(scores: pd.DataFrame, beta: float = 1.0, lo: float = 0.25,
                   hi: float = 4.0) -> pd.Series:
    """Reward-weighted regression weights, per tile, mean 1 before clipping:
    w = exp((r - mean r) / beta), clipped to [lo, hi]. `beta` is the
    temperature: large -> uniform (ignore the reward), small -> trust it."""
    r = scores.set_index("id")["reward"]
    w = np.exp((r - r.mean()) / max(beta, 1e-6))
    return (w / w.mean()).clip(lo, hi)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--root", required=True)
    t.add_argument("--prefs", action="append", default=[],
                   help="prefs JSONL file or directory; repeatable")
    t.add_argument("--corrections", action="append", default=[],
                   help="correction JSONL file or directory, for implied pairs")
    t.add_argument("--exclude", action="append", default=[],
                   help="id lists never to train on (default: outputs/hitl/sets/reference.txt)")
    t.add_argument("--out", required=True)
    t.add_argument("--epochs", type=int, default=30)
    t.add_argument("--size", type=int, default=256)
    t.add_argument("--max-implied", type=int, default=None)
    t.add_argument("--kinds", default="pathologist",
                   help="reviewer kinds to learn from (comma list); 'model' admits "
                        "the stand-in reviewers, for rehearsal only")
    t.add_argument("--round", action="append", default=None,
                   help="only these rounds (default: all under the given paths)")
    s = sub.add_parser("score")
    s.add_argument("--model", required=True)
    s.add_argument("--root", required=True)
    s.add_argument("--source", default="teacher")
    s.add_argument("--ids", default=None, help="file of tile ids (default: all)")
    s.add_argument("--out", required=True)
    a = p.parse_args(argv)

    root = Path(a.root)
    man = pd.read_csv(root / "manifest.csv")
    batch_of = dict(zip(man["id"], man["batch"]))
    if a.cmd == "train":
        from . import schema
        from .select import REFERENCE_POOL, read_id_list
        excl: set[str] = set()
        for f in a.exclude or ([str(REFERENCE_POOL)] if REFERENCE_POOL.exists() else []):
            excl |= set(read_id_list(f))
        kinds = set(a.kinds.split(","))
        keep = lambda r: (r.tile_id not in excl and r.reviewer_kind in kinds
                          and (not a.round or r.round in a.round))
        prefs = [x for x in latest_prefs(read_prefs(a.prefs)) if keep(x)] if a.prefs else []
        pairs = explicit_pairs(prefs, root, batch_of)
        if a.corrections:
            corr = [c for c in schema.read(a.corrections)
                    if keep(c) and c.tile_id in batch_of]
            pairs += implied_pairs(corr, root, max_tiles=a.max_implied)
        if len(pairs) < 4:
            print(f"only {len(pairs)} pairs; need at least 4 to train anything")
            return 1
        meta = train_reward(pairs, root, Path(a.out), a.size, a.epochs)
        print(json.dumps({k: v for k, v in meta.items() if k != "history"}, indent=2))
        return 0
    ids = Path(a.ids).read_text().split() if a.ids else man["id"].tolist()
    unknown = [i for i in ids if i not in batch_of]
    if unknown:
        print(f"skipping {len(unknown)} ids not in {root}/manifest.csv, e.g. {unknown[0]!r}")
    ids = [i for i in ids if i in batch_of]
    df = score_masks(a.model, root, ids, a.source, batch_of)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(df["reward"].describe().to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
