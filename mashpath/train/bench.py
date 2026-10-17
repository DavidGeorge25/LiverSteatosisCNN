"""How fast does the U-Net train HERE, and does this backend compute the same
model? Two measurements, one per subcommand, so a new device or Keras backend
is judged on numbers rather than on whether it imported.

    python -m mashpath.train.bench train   --root outputs/dataset_v4_local --seconds 120
    python -m mashpath.train.bench predict --checkpoint RUN/FOLD/best.keras \\
        --root outputs/dataset_v4_local --n 6 --out /tmp/pred_cpu.npz
    python -m mashpath.train.bench compare /tmp/pred_cpu.npz /tmp/pred_mps.npz

TRAIN runs `train_fold`'s own recipe -- `build_unet`, `make_loss`,
`make_dataset(training=True)` through `pack_weights`, Adam at the config's
rate -- on a random slice of the manifest, for a wall-clock budget, and
reports tiles/s over the steps after the first `--warmup` (graph tracing and
kernel compilation are a fixed cost, not a rate). `--synthetic` swaps the PNG
pipeline for one cached random batch, which separates the model's own speed
from decode + augmentation: if the two differ, the input pipeline is the
bottleneck and a faster device will not help.

PREDICT writes a checkpoint's sigmoid output on `--n` whole 512 px tiles,
chosen deterministically (the same ids on every machine). COMPARE reads two
such files and reports the max / mean absolute difference and how many
pixels flip at 0.5 -- the test a new backend must pass before any number it
trains is believed.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("KERAS_BACKEND", "tensorflow")


def _device() -> str:
    import keras
    b = keras.backend.backend()
    if b == "tensorflow":
        import tensorflow as tf
        gpus = tf.config.list_physical_devices("GPU")
        return f"tensorflow:{'GPU' if gpus else 'CPU'}"
    if b == "torch":
        import torch
        from keras.src.backend.torch.core import get_device
        return f"torch:{get_device()}:{torch.__version__}"
    return b


def _slice(root: Path, n: int, seed: int) -> pd.DataFrame:
    from .splits import RESERVED_BATCHES
    m = pd.read_csv(root / "manifest.csv")
    m = m[~m["batch"].isin(RESERVED_BATCHES)]
    return m.sample(min(n, len(m)), random_state=seed).reset_index(drop=True)


def train(a) -> dict:
    import keras
    import tensorflow as tf
    from .unet import UNetConfig, build_unet, make_dataset, make_loss, pack_weights

    cfg = UNetConfig(seed=a.seed)
    for k in ("crop", "batch_size", "base_filters", "augment"):
        if getattr(a, k) is not None:
            setattr(cfg, k, getattr(a, k))
    keras.utils.set_random_seed(cfg.seed)
    model = build_unet(cfg)
    model.compile(optimizer=keras.optimizers.Adam(cfg.learning_rate), loss=make_loss(cfg))

    if a.synthetic:
        rng = np.random.default_rng(0)
        bs, c = cfg.batch_size, cfg.crop
        x = rng.random((bs, c, c, 3)).astype(np.float32)
        y = (rng.random((bs, c, c, 1)) > 0.95).astype(np.float32)
        w = rng.random((bs, c, c, 1)).astype(np.float32)
        ds = pack_weights(tf.data.Dataset.from_tensors((x, y, w))).repeat()
    else:
        df = _slice(Path(a.root), a.tiles, a.seed)
        ds = pack_weights(make_dataset(df, a.root, cfg, training=True)).repeat()

    times: list[float] = []
    losses: list[float] = []

    class Clock(keras.callbacks.Callback):
        def on_train_batch_end(self, batch, logs=None):
            times.append(time.perf_counter())
            losses.append(float((logs or {}).get("loss", np.nan)))
            if times[-1] - times[0] > a.seconds:
                self.model.stop_training = True

    t0 = time.perf_counter()
    # One long "epoch"; Clock ends it on the wall-clock budget.
    model.fit(ds, steps_per_epoch=100000, epochs=1, verbose=0, callbacks=[Clock()])
    steps = len(times) - a.warmup
    if steps < 2:
        raise RuntimeError(f"only {len(times)} steps in {a.seconds}s; raise --seconds")
    dt = times[-1] - times[a.warmup]
    k = max(1, len(losses) // 5)
    out = {"mode": "synthetic" if a.synthetic else "pipeline", "device": _device(),
           "keras": keras.__version__, "crop": cfg.crop, "batch_size": cfg.batch_size,
           "base_filters": cfg.base_filters, "augment": cfg.augment,
           "steps_timed": steps - 1, "seconds_timed": round(dt, 1),
           "first_step_s": round(times[0] - t0, 1),
           "tiles_per_s": round((steps - 1) * cfg.batch_size / dt, 2),
           "loss_first_fifth": round(float(np.nanmean(losses[:k])), 4),
           "loss_last_fifth": round(float(np.nanmean(losses[-k:])), 4)}
    return out


def _predict_ids(root: Path, n: int) -> list[str]:
    """Positives first (where a disagreement would show), deterministic."""
    m = pd.read_csv(root / "manifest.csv", usecols=["id", "batch", "label_px"])
    m = m.sort_values("id")
    pos = m[m.label_px > 3000].groupby("batch").head(1)
    return pos["id"].tolist()[:n]


def predict(a) -> dict:
    import cv2
    import keras
    root = Path(a.root)
    ids = _predict_ids(root, a.n)
    x = np.stack([cv2.cvtColor(cv2.imread(str(root / "images" / f"{i}.png")),
                               cv2.COLOR_BGR2RGB) for i in ids]).astype(np.float32) / 255.0
    model = keras.models.load_model(a.checkpoint, compile=False)
    t = time.perf_counter()
    p = np.concatenate([np.asarray(model.predict_on_batch(x[i:i + 2]))
                        for i in range(0, len(x), 2)])
    dt = time.perf_counter() - t
    np.savez_compressed(a.out, pred=p[..., 0].astype(np.float32), ids=np.array(ids))
    return {"device": _device(), "tiles": len(ids), "seconds": round(dt, 2),
            "mean_prob": float(p.mean()), "out": a.out}


def compare(a) -> dict:
    r, s = np.load(a.ref), np.load(a.other)
    assert list(r["ids"]) == list(s["ids"]), "different tiles"
    d = np.abs(r["pred"] - s["pred"])
    flips = ((r["pred"] >= 0.5) != (s["pred"] >= 0.5))
    return {"tiles": int(len(r["ids"])), "max_abs_diff": float(d.max()),
            "mean_abs_diff": float(d.mean()), "pixels_flipped_at_0.5": int(flips.sum()),
            "pixels": int(flips.size)}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--root", default="outputs/dataset_v4_local")
    t.add_argument("--seconds", type=float, default=120)
    t.add_argument("--warmup", type=int, default=3)
    t.add_argument("--tiles", type=int, default=4000,
                   help="manifest rows sampled for the pipeline")
    t.add_argument("--synthetic", action="store_true")
    t.add_argument("--crop", type=int, default=None)
    t.add_argument("--batch-size", type=int, default=None)
    t.add_argument("--base-filters", type=int, default=None)
    t.add_argument("--augment", default=None, choices=["none", "mild", "strong"])
    t.add_argument("--seed", type=int, default=0)
    q = sub.add_parser("predict")
    q.add_argument("--checkpoint", required=True)
    q.add_argument("--root", default="outputs/dataset_v4_local")
    q.add_argument("--n", type=int, default=6)
    q.add_argument("--out", required=True)
    c = sub.add_parser("compare")
    c.add_argument("ref")
    c.add_argument("other")
    a = p.parse_args(argv)
    res = {"train": train, "predict": predict, "compare": compare}[a.cmd](a)
    print(json.dumps(res, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
