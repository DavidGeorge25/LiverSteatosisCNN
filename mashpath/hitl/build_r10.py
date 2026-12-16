"""Build a relabelled dataset with not-fat masks from review rounds and, optionally,
a ranker's confident calls on unreviewed tiles (round r10, docs/VESSEL_ROUND_PROTOCOL.md).

For every tile with something to change, the student's out-of-fold prediction is
recomputed (the fold that held the tile's batch out), its components are matched
to the mined objects by bounding box, and:

  reviewed objects (any round's verdicts; the last round wins):
    predicted, not in the label, fat_macro          -> added to labels/
    in the label, not fat                            -> removed from labels/
    not fat (either kind; --neg-classes, default all)-> drawn into negatives/
  unreviewed objects, with --auto (ranker p_notfat):
    predicted, not in the label, p < --add-below     -> added to labels/
    p >= --neg-above (either kind)                   -> drawn into negatives/
                                                        (and removed if in the label)

The output dataset shares images and tissue with the source by directory link and
labels/confidence by hard link (Fir scratch has a file-count quota); changed tiles
get real files. negatives/ holds one 0/255 mask per tile with any not-fat object,
plus _zero.png. Model-reviewed and ranker labels are not ground truth.

    python -m mashpath.hitl.build_r10 --run RUN --dataset SRC --out DEST \\
        --round R9DIR --round R10DIR [--auto scored_suspects.pkl --add-below 0.01 --neg-above 0.97]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from mashpath.hitl.mine import _read, predicted

NOT_FAT = {"fat_micro", "vessel", "clearing", "artifact", "nonliver"}


def reviewed_objects(rounds: list[Path]) -> pd.DataFrame:
    """One row per reviewed object: tile, kind, comp, bbox, verdict (later rounds win)."""
    rows = []
    for r in rounds:
        objs = pd.read_csv(r / "picked_objects.csv")
        for f in sorted(glob.glob(str(r / "verdicts" / "*.jsonl"))):
            for line in open(f):
                if not line.strip():
                    continue
                rec = json.loads(line)
                kit = json.loads((r / "kit" / f"{rec['tile_id']}.json").read_text())
                v = {o["n"]: o["verdict"] for o in rec.get("objects", [])}
                for o in kit["objects"]:
                    rows.append({"tile_id": rec["tile_id"], "kind": o["kind"], "comp": o["comp"],
                                 "verdict": v.get(o["n"], "unsure"), "round": r.name})
        del objs
    d = pd.DataFrame(rows).drop_duplicates(["tile_id", "kind", "comp"], keep="last")
    return d


def _components(prob: np.ndarray, tis: np.ndarray, lab: np.ndarray):
    plab, _ = predicted(prob, tis)
    llab = cv2.connectedComponents(lab.astype(np.uint8), connectivity=8)[1]
    out = {}
    for kind, L in (("pred", plab), ("label", llab)):
        bb = []
        for k in range(1, int(L.max()) + 1):
            ys, xs = np.nonzero(L == k)
            if len(xs):
                bb.append((k, xs.min(), ys.min(), xs.max(), ys.max()))
        out[kind] = (L, bb)
    return out


def _match(comps, kind, r):
    L, bb = comps[kind]
    best, bi = 0.0, None
    for k, x0, y0, x1, y1 in bb:
        ix = max(0, min(x1, r.x1) - max(x0, r.x0) + 1)
        iy = max(0, min(y1, r.y1) - max(y0, r.y0) + 1)
        inter = ix * iy
        union = (x1 - x0 + 1) * (y1 - y0 + 1) + (r.x1 - r.x0 + 1) * (r.y1 - r.y0 + 1) - inter
        if inter and inter / union > best:
            best, bi = inter / union, k
    return (L == bi) if bi is not None and best >= 0.5 else None


def build(run: Path, src: Path, out: Path, rounds: list[Path], auto: Path | None,
          add_below: float, neg_above: float, exclude: set[str],
          nonliver: Path | None = None, ccl4_batch: str = "2026-04-20_CCl4_HE",
          neg_classes: set[str] = NOT_FAT, add_classes: set[str] = frozenset({"fat_macro"})) -> None:
    os.environ.setdefault("KERAS_BACKEND", "tensorflow")
    import keras

    rev = reviewed_objects(rounds)
    # bounding boxes and features of the reviewed objects come from each round's table
    tabs = pd.concat([pd.read_csv(r / "picked_objects.csv") for r in rounds]).drop_duplicates(
        ["tile_id", "kind", "comp"], keep="last")
    rev = rev.merge(tabs[["tile_id", "kind", "comp", "x0", "y0", "x1", "y1"]], on=["tile_id", "kind", "comp"])
    rev["action"] = np.select(
        [(rev.kind == "pred") & rev.verdict.isin(add_classes), rev.verdict.isin(neg_classes)],
        ["add", "neg"], "keep")
    acts = [rev[rev.action != "keep"][["tile_id", "kind", "comp", "x0", "y0", "x1", "y1", "action"]].assign(src="review")]
    if auto is not None:
        s = pd.read_csv(auto) if str(auto).endswith(".csv") else pd.read_pickle(auto)
        s = s[~s.tile_id.isin(set(rev.tile_id)) & ~s.tile_id.isin(exclude)]
        add = s[(s.why == "pred_only") & (s.p_notfat < add_below)].assign(action="add")
        neg = s[s.p_notfat >= neg_above].assign(action="neg")
        acts.append(pd.concat([add, neg])[["tile_id", "kind", "comp", "x0", "y0", "x1", "y1", "action"]].assign(src="ranker"))
    A = pd.concat(acts, ignore_index=True)
    A = A[~A.tile_id.isin(exclude)]
    man = pd.read_csv(src / "manifest.csv").set_index("id")
    A = A[A.tile_id.isin(man.index)]
    print(A.groupby(["src", "action"]).size().unstack(fill_value=0), flush=True)

    if out.exists():
        raise SystemExit(f"{out} exists")
    out.mkdir(parents=True)
    for p in src.iterdir():
        if p.name in ("labels", "confidence"):
            subprocess.run(["cp", "-al", str(p), str(out / p.name)], check=True)
        elif p.is_dir() or p.is_symlink():
            (out / p.name).symlink_to(p.resolve(), target_is_directory=p.resolve().is_dir())
        else:
            shutil.copy2(p, out / p.name)
    nd = out / "negatives"
    nd.mkdir()
    cv2.imwrite(str(nd / "_zero.png"), np.zeros((512, 512), np.uint8))

    log = []
    by_tile = {t: g for t, g in A.groupby("tile_id")}
    tiles = list(by_tile)
    batches = man.loc[tiles, "batch"]
    for fold, ids in batches.groupby(batches).groups.items():
        model = keras.models.load_model(str(run / fold / "best.keras"), compile=False)
        ids = list(ids)
        for i in range(0, len(ids), 16):
            chunk = ids[i:i + 16]
            imgs = [_read(src / "images" / f"{t}.png", True) for t in chunk]
            P = np.asarray(model.predict_on_batch(np.stack(imgs).astype(np.float32) / 255.0))[..., 0]
            for t, pr in zip(chunk, P):
                tis = _read(src / "tissue" / f"{t}.png") > 127
                lab = (_read(src / "labels" / f"{t}.png") > 127) & tis
                comps = _components(pr, tis, lab)
                new, negm = lab.copy(), np.zeros_like(lab)
                na = nr = nn = miss = 0
                for r in by_tile[t].itertuples():
                    m = _match(comps, r.kind, r)
                    if m is None:
                        miss += 1
                        continue
                    if r.action == "add":
                        na += int((m & ~new).sum())
                        new |= m
                    else:
                        nn += int(m.sum())
                        negm |= m
                        if r.kind == "label":
                            nr += int((m & new).sum())
                            new &= ~m
                if na or nr:
                    conf = _read(src / "confidence" / f"{t}.png")
                    conf = np.where(new & ~lab, 255, np.where(lab & ~new, 0, conf)).astype(np.uint8)
                    for d, img in (("labels", (new * 255).astype(np.uint8)), ("confidence", conf)):
                        (out / d / f"{t}.png").unlink()
                        cv2.imwrite(str(out / d / f"{t}.png"), img)
                if negm.any():
                    cv2.imwrite(str(nd / f"{t}.png"), (negm * 255).astype(np.uint8))
                log.append({"tile_id": t, "added_px": na, "removed_px": nr, "neg_px": nn, "unmatched": miss})
        del model
        keras.backend.clear_session()
        print(f"{fold}: {len(ids)} tiles", flush=True)
    L = pd.DataFrame(log)
    L.to_csv(out / "build_r10_log.csv", index=False)
    # training lists: tiles with a not-fat mask are shown more often; the
    # empty-crop term is restricted to those plus tiles known to be fat-free
    over = sorted(p.stem for p in nd.glob("*.png") if p.name != "_zero.png")
    (out / "oversample.txt").write_text("\n".join(over) + "\n")
    known = set(over) | set(man[man.batch == ccl4_batch].index)
    if nonliver is not None and nonliver.exists():
        known |= {l.strip() for l in nonliver.read_text().splitlines() if l.strip() and not l.startswith("#")}
    (out / "known_negatives.txt").write_text("\n".join(sorted(known & set(man.index))) + "\n")
    res = src.parent / f"{src.name}_reserved"
    if res.exists():
        (out.parent / f"{out.name}_reserved").symlink_to(res.resolve(), target_is_directory=True)
    print(f"{len(L)} tiles; added {L.added_px.sum()} px, removed {L.removed_px.sum()} px, "
          f"not-fat masks {int((L.neg_px > 0).sum())} tiles / {L.neg_px.sum()} px, unmatched objects {L.unmatched.sum()}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--round", action="append", required=True)
    ap.add_argument("--auto", default=None)
    ap.add_argument("--add-below", type=float, default=0.01)
    ap.add_argument("--neg-above", type=float, default=0.97)
    ap.add_argument("--exclude", action="append", default=[])
    ap.add_argument("--nonliver", default=None, help="flagged non-liver tile list (known fat-free)")
    ap.add_argument("--neg-classes", default=",".join(sorted(NOT_FAT)),
                    help="verdicts drawn as not-fat (and removed from labels); others are left as labelled")
    ap.add_argument("--add-classes", default="fat_macro",
                    help="verdicts of predicted-only objects added to the labels as fat")
    a = ap.parse_args(argv)
    ex = set()
    for f in a.exclude:
        ex |= set(Path(f).read_text().split())
    build(Path(a.run), Path(a.dataset), Path(a.out), [Path(r) for r in a.round],
          Path(a.auto) if a.auto else None, a.add_below, a.neg_above, ex,
          Path(a.nonliver) if a.nonliver else None, neg_classes=set(a.neg_classes.split(",")),
          add_classes=set(a.add_classes.split(",")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
