"""Mine a student's false fat on its training tiles, for a targeted review round.

Every tile of a dataset is predicted by the leave-one-batch-out fold that held
its batch out (so each call is out of sample), at the primary endpoint's output
rule (probability >= 0.5, predicted components under 150 px dropped). Each
predicted component is compared with the dataset's label and given the
evidence the rule-based detector uses for vessels:

  * label_frac   share of its pixels inside the label (0 = the student made it up)
  * ery_frac     share of a 4 px ring around and inside it that is red cells
                 (erythrocyte_mask), the detector's vessel trigger
  * lumen_um2    area of the largest raw white object it overlaps; a droplet
                 is under ~2000 um2, a vessel lumen is not
  * on_empty     the tile's label has no fat at all

Label components that carry the same vessel evidence are listed too (kind =
"label"), since a vessel the label still calls fat cannot be learned away.

    python -m mashpath.hitl.mine run --run outputs/unet/r8_corr_s0 \
        --dataset outputs/dataset_r8corr --exclude outputs/hitl/sets/reference.txt \
        --out outputs/hitl/mine_r8
    python -m mashpath.hitl.mine masks --run ... --dataset ... --ids picked.txt --out ...

`run` writes components.csv and tiles.csv; `masks` re-predicts a short list of
tiles and stores their probability maps (uint8) in one npz, for rendering.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from mashpath.features.steatosis.detect import erythrocyte_mask

MPP = 0.4953
UM2 = MPP ** 2
T, MIN_PX = 0.5, 150
WHITE_GRAY = 205          # raw white for the lumen test; droplets and lumens both pass it
LUMEN_UM2 = 3000.0        # configs/vessel.yaml lumen_min_area_um2


def _read(p: Path, color: bool = False) -> np.ndarray:
    if color:
        return cv2.cvtColor(cv2.imread(str(p), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)


def predicted(prob: np.ndarray, tissue: np.ndarray) -> tuple[np.ndarray, int]:
    n, lab, stats, _ = cv2.connectedComponentsWithStats(((prob >= T) & tissue).astype(np.uint8), connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= MIN_PX
    keep[0] = False
    lab = np.where(keep[lab], lab, 0)
    return lab, n


def describe(rgb: np.ndarray, tissue: np.ndarray, label: np.ndarray, prob: np.ndarray, tid: str) -> tuple[list, dict]:
    ery = erythrocyte_mask(rgb)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    wn, wlab, wstats, _ = cv2.connectedComponentsWithStats((gray >= WHITE_GRAY).astype(np.uint8), connectivity=8)
    warea = wstats[:, cv2.CC_STAT_AREA] * UM2
    warea[0] = 0
    plab, _ = predicted(prob, tissue)
    pred = plab > 0
    rows = []
    ring_k = np.ones((9, 9), np.uint8)
    for kind, lab_img in (("pred", plab), ("label", cv2.connectedComponents(label.astype(np.uint8), connectivity=8)[1])):
        for k in np.unique(lab_img):
            if k == 0:
                continue
            m = lab_img == k
            a = int(m.sum())
            if kind == "label" and a < MIN_PX:
                continue
            ys, xs = np.nonzero(m)
            ring = cv2.dilate(m.astype(np.uint8), ring_k).astype(bool)
            w = np.unique(wlab[m])
            rows.append({
                "tile_id": tid, "kind": kind, "comp": int(k), "area_px": a,
                "area_um2": a * UM2,
                "x0": int(xs.min()), "y0": int(ys.min()), "x1": int(xs.max()), "y1": int(ys.max()),
                "cx": float(xs.mean()), "cy": float(ys.mean()),
                "mean_prob": float(prob[m].mean()),
                "label_frac": float(label[m].mean()) if kind == "pred" else 1.0,
                "pred_frac": float(pred[m].mean()) if kind == "label" else 1.0,
                "ery_frac": float(ery[ring].mean()),
                "lumen_um2": float(warea[w].max()) if len(w) else 0.0,
            })
    tile = {"tile_id": tid, "tissue_px": int(tissue.sum()), "label_px": int(label.sum()),
            "pred_px": int(pred.sum()), "fp_px": int((pred & ~label).sum()), "fn_px": int((label & ~pred).sum())}
    return rows, tile


def _folds(run_dir: Path) -> list[str]:
    return sorted(p.parent.name for p in run_dir.glob("*/best.keras"))


def _batches(man: pd.DataFrame, ids: list[str], root: Path, model, fn, bs: int = 16):
    for i in range(0, len(ids), bs):
        chunk = ids[i:i + bs]
        imgs = [_read(root / "images" / f"{t}.png", True) for t in chunk]
        x = np.stack(imgs).astype(np.float32) / 255.0
        p = np.asarray(model.predict_on_batch(x))[..., 0]
        for t, rgb, pr in zip(chunk, imgs, p):
            fn(t, rgb, pr)


def run(run_dir: Path, dataset: Path, out: Path, exclude: set[str]) -> None:
    os.environ.setdefault("KERAS_BACKEND", "tensorflow")
    import keras
    out.mkdir(parents=True, exist_ok=True)
    man = pd.read_csv(dataset / "manifest.csv")
    man = man[~man.id.isin(exclude)]
    if "reviewed" in man:
        man = man[~man.reviewed.fillna(False).astype(bool)]   # the pathologist's own fields stay hers
    comps, tiles = [], []
    for fold in _folds(run_dir):
        ids = list(man[man.batch == fold].id)
        if not ids:
            continue
        model = keras.models.load_model(str(run_dir / fold / "best.keras"), compile=False)

        def take(t, rgb, pr):
            tis = _read(dataset / "tissue" / f"{t}.png") > 127
            lab = (_read(dataset / "labels" / f"{t}.png") > 127) & tis
            r, s = describe(rgb, tis, lab, pr, t)
            comps.extend(r)
            tiles.append({**s, "batch": fold})

        _batches(man, ids, dataset, model, take)
        del model
        keras.backend.clear_session()
        print(f"{fold}: {len(ids)} tiles", flush=True)
    c = pd.DataFrame(comps)
    t = pd.DataFrame(tiles)
    t["slide"] = t.tile_id.map(man.set_index("id").slide)
    c = c.merge(t[["tile_id", "batch", "slide", "label_px"]], on="tile_id")
    c["on_empty"] = c.label_px == 0
    c.to_csv(out / "components.csv", index=False)
    t.to_csv(out / "tiles.csv", index=False)
    print(f"{len(t)} tiles, {len(c)} components -> {out}")


def masks(run_dir: Path, dataset: Path, ids_file: Path, out: Path) -> None:
    os.environ.setdefault("KERAS_BACKEND", "tensorflow")
    import keras
    ids = ids_file.read_text().split()
    man = pd.read_csv(dataset / "manifest.csv").set_index("id").loc[ids]
    probs = {}
    for fold, g in man.groupby("batch"):
        model = keras.models.load_model(str(run_dir / fold / "best.keras"), compile=False)
        _batches(man, list(g.index), dataset, model,
                 lambda t, rgb, pr: probs.__setitem__(t, np.clip(pr * 255, 0, 255).astype(np.uint8)))
        del model
        keras.backend.clear_session()
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **probs)
    print(f"{len(probs)} probability maps -> {out}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--run", required=True)
    r.add_argument("--dataset", required=True)
    r.add_argument("--exclude", default=None, help="ids to leave out (the reference pool)")
    r.add_argument("--out", required=True)
    m = sub.add_parser("masks")
    m.add_argument("--run", required=True)
    m.add_argument("--dataset", required=True)
    m.add_argument("--ids", required=True)
    m.add_argument("--out", required=True, help="npz path")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        ex = set(Path(a.exclude).read_text().split()) if a.exclude else set()
        run(Path(a.run), Path(a.dataset), Path(a.out), ex)
    else:
        masks(Path(a.run), Path(a.dataset), Path(a.ids), Path(a.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
