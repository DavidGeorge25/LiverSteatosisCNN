"""Where a student loses Dice against the pathologist, and which output fixes pay.

Two sets, kept apart:
  * TUNE: her 46 corrected work fields (`apply` output, real files only). Any
    output setting is chosen here.
  * TEST: her 24 held-back fields (`ingest.py` reference). Reported, never tuned on.

Every field is predicted by the fold that held its staining batch out. For each
run the probability map is kept once, so the grid (cut-off t, minimum component
area a, dilation d px) costs no second prediction. `errors` splits TEST pixels by
what the teacher's candidate under them was and what she called it.

    .venv-metal/bin/python -m mashpath.hitl.path_errors \\
        --run v4=outputs/unet/r1_v4_legacy --run corr=outputs/unet/r7_corr_s0
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

SRC = Path("outputs/dataset_v4_local")
REFINED = Path("outputs/hitl/refined/r1_path")
REF = Path("outputs/hitl/reference/r1_path")
OUT = Path("outputs/hitl/path_errors")
T_GRID = (0.3, 0.4, 0.5, 0.6)
A_GRID = (0, 50, 100, 150)
D_GRID = (0, 1, 2, 3)


def _read(p: Path, color: bool = False) -> np.ndarray:
    if color:
        return cv2.cvtColor(cv2.imread(str(p), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)


def dice(a: np.ndarray, b: np.ndarray) -> float:
    s = int(a.sum()) + int(b.sum())
    return 1.0 if s == 0 else 2.0 * int((a & b).sum()) / s


def post(prob: np.ndarray, tissue: np.ndarray, t: float, a: int, d: int) -> np.ndarray:
    m = (prob >= t) & tissue
    if a > 0 and m.any():
        n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
        keep = st[:, cv2.CC_STAT_AREA] >= a
        keep[0] = False
        m = keep[lab]
    if d > 0 and m.any():
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * d + 1, 2 * d + 1))
        m = cv2.dilate(m.astype(np.uint8), k).astype(bool) & tissue
    return m


def fields() -> pd.DataFrame:
    man = pd.read_csv(SRC / "manifest.csv").set_index("id")
    work = sorted(p.stem for p in (REFINED / "labels").iterdir() if p.is_file() and not p.is_symlink())
    ref = pd.read_csv(REF / "manifest.csv")
    rows = [{"tile_id": t, "set": "tune", "batch": man.loc[t, "batch"], "slide": man.loc[t, "slide"],
             "truth": str(REFINED / "labels" / f"{t}.png"), "img": str(SRC / "images" / f"{t}.png"),
             "tissue": str(SRC / "tissue" / f"{t}.png")} for t in work]
    rows += [{"tile_id": r.id, "set": "test", "batch": r.batch, "slide": r.slide,
              "truth": str(REF / "labels" / f"{r.id}.png"), "img": str(REF / "images" / f"{r.id}.png"),
              "tissue": str(REF / "tissue" / f"{r.id}.png")} for r in ref.itertuples()]
    return pd.DataFrame(rows)


def predict_run(name: str, run: Path, F: pd.DataFrame) -> dict[str, np.ndarray]:
    cache = OUT / f"prob_{name}.npz"
    if cache.exists():
        z = np.load(cache)
        return {k: z[k].astype(np.float32) / 255.0 for k in z.files}
    os.environ.setdefault("KERAS_BACKEND", "tensorflow")
    import keras
    probs = {}
    for batch, g in F.groupby("batch"):
        model = keras.models.load_model(str(run / batch / "best.keras"), compile=False)
        x = np.stack([_read(Path(p), True) for p in g.img]).astype(np.float32) / 255.0
        p = np.asarray(model.predict(x, batch_size=8, verbose=0))[..., 0]
        for t, pr in zip(g.tile_id, p):
            probs[t] = pr
        del model
        keras.backend.clear_session()
    np.savez_compressed(cache, **{k: np.round(v * 255).astype(np.uint8) for k, v in probs.items()})
    return probs


def grid(name: str, probs: dict, F: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for r in F.itertuples():
        tru = _read(Path(r.truth)) > 127
        tis = _read(Path(r.tissue)) > 127
        tru &= tis
        for t in T_GRID:
            for a in A_GRID:
                for d in D_GRID:
                    m = post(probs[r.tile_id], tis, t, a, d)
                    rows.append({"run": name, "set": r.set, "tile_id": r.tile_id, "slide": r.slide,
                                 "t": t, "a": a, "d": d, "dice": dice(m, tru),
                                 "pred_pct": 100 * m.sum() / max(tis.sum(), 1),
                                 "truth_pct": 100 * tru.sum() / max(tis.sum(), 1)})
    return pd.DataFrame(rows)


def errors(name: str, probs: dict, F: pd.DataFrame, t=0.5, a=150, d=0) -> pd.DataFrame:
    """TEST pixels by what lies under them: the teacher's candidate class (for
    misses) and her verdict on that candidate (for false fat)."""
    from mashpath.hitl.candidates import tile_candidates
    recs = {}
    for f in Path("outputs/hitl/rounds/r1_path").glob("*.jsonl"):
        for line in f.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                recs[r["tile_id"]] = {o["object_id"]: o["verdict"] for o in r["objects"]}
    out = []
    for r in F[F.set == "test"].itertuples():
        tru = (_read(Path(r.truth)) > 127)
        tis = _read(Path(r.tissue)) > 127
        tru &= tis
        m = post(probs[r.tile_id], tis, t, a, d)
        _, tc = tile_candidates(r.tile_id, SRC)
        idmap = tc.id_map()
        by = tc.by_id()
        ver = recs.get(r.tile_id, {})
        fn, fp = tru & ~m, m & ~tru
        # boundary: within 2 px of the truth edge (either side)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        edge = (cv2.dilate(tru.astype(np.uint8), k).astype(bool) & ~cv2.erode(tru.astype(np.uint8), k).astype(bool))
        for kind, px in (("missed", fn), ("false", fp)):
            for cid in np.unique(idmap[px]):
                sel = px & (idmap == cid)
                n_edge = int((sel & edge).sum()); n_all = int(sel.sum())
                if cid == 0:
                    cls, v = "no candidate", "painted" if kind == "missed" else "-"
                else:
                    c = by[int(cid)]
                    cls = c.teacher_class
                    v = ver.get(int(cid), "kept teacher call")
                out.append({"run": name, "tile_id": r.tile_id, "kind": kind, "teacher_class": cls,
                            "her_verdict": v, "px": n_all, "edge_px": n_edge})
    return pd.DataFrame(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, metavar="NAME=DIR")
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    F = fields()
    allg, alle = [], []
    for spec in a.run:
        name, d = spec.split("=", 1)
        probs = predict_run(name, Path(d), F)
        allg.append(grid(name, probs, F))
        alle.append(errors(name, probs, F))
    G = pd.concat(allg); E = pd.concat(alle)
    G.to_csv(OUT / "grid.csv", index=False); E.to_csv(OUT / "errors.csv", index=False)
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
