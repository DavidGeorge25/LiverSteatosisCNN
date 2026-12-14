"""A targeted review round on a student's own false fat (vessels, specks, clearing).

Built on mashpath.hitl.mine. The student's out-of-fold predictions on its
training tiles are mined for objects it calls fat that the label does not hold,
or that carry vessel evidence; the most suspicious tiles are picked, each object
is numbered on one image, and a reviewer (pathologist or model) classifies each
number. The verdicts change the labels in two ways and mark tiles for a third:

  * predicted, not in the label, reviewer says fat_macro   -> added to the label
  * in the label, reviewer says vessel / clearing / artifact -> removed
  * predicted, not in the label, reviewer says not fat      -> label already right;
    the tile is listed as a hard negative (hard_negatives.txt) for oversampling

    python -m mashpath.hitl.vessel_round pick   --mine outputs/hitl/mine_r8 --n 240 --out R
    python -m mashpath.hitl.vessel_round kit    --round R --dataset outputs/dataset_r8corr --probs R/probs.npz
    python -m mashpath.hitl.vessel_round apply  --round R --dataset outputs/dataset_r8corr --out outputs/dataset_r9v

Reviews from a model are model-reviewed labels, never ground truth; grade any
retrain on the pathologist's held-back fields only.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from mashpath.hitl.mine import MIN_PX, T, _read, predicted

VERDICTS = ("fat_macro", "fat_micro", "vessel", "clearing", "artifact", "nonliver", "unsure")
NOT_FAT = {"fat_micro", "vessel", "clearing", "artifact", "nonliver"}   # micro is not macro (her definition)
SCALE = 1.5


# ------------------------------------------------------------------ pick
def suspects(c: pd.DataFrame) -> pd.DataFrame:
    """Objects worth a look, with a score that ranks vessel-like false fat first."""
    p = c[(c.kind == "pred") & (c.label_frac < 0.2)].copy()           # student made it up
    p["why"] = "pred_only"
    lab = c[(c.kind == "label") & ((c.ery_frac >= 0.05) | (c.lumen_um2 >= 3000))].copy()
    lab["why"] = "label_vessel_sign"
    s = pd.concat([p, lab], ignore_index=True)
    vessel = (s.ery_frac >= 0.05) | (s.lumen_um2 >= 3000)
    s["score"] = s.area_um2 * (1 + 3 * vessel) * (1 + s.on_empty)
    return s


def pick(mine: Path, n: int, out: Path, seed: int = 0, exclude: set[str] | None = None,
         max_objects: int = 25) -> None:
    """Four strata, each spread over batches, so the round answers four questions:

      vessel     predicted-only objects with vessel evidence (red-cell ring or a
                 vessel-sized white space): is the student painting lumens?
      empty      predicted-only objects on tiles whose label is empty
      label      label objects with vessel evidence: does the label itself hold lumens?
      random     any tile with a predicted-only object: how often is "not in the
                 label" really fat the label missed (the base rate)?

    Shares of n: 100/60/40/40 out of 240. Each tile shows at most `max_objects`
    of its suspects, highest score first.
    """
    c = pd.read_csv(mine / "components.csv")
    if exclude:
        c = c[~c.tile_id.isin(exclude)]
    s = suspects(c)
    vessel_sign = (s.ery_frac >= 0.05) | (s.lumen_um2 >= 3000)
    strata = {
        "vessel": s[(s.why == "pred_only") & vessel_sign],
        "empty": s[(s.why == "pred_only") & s.on_empty],
        "label": s[(s.why == "label_vessel_sign") & ((s.lumen_um2 >= 3000) | (s.ery_frac >= 0.1))],
        "random": s[s.why == "pred_only"],
    }
    share = {"vessel": 100, "empty": 60, "label": 40, "random": 40}
    rng = np.random.default_rng(seed)
    taken: list[tuple[str, str, str]] = []
    used: set[str] = set()
    for name, g in strata.items():
        k = round(n * share[name] / 240)
        per = g.groupby(["tile_id", "batch"]).score.sum().reset_index()
        per = per[~per.tile_id.isin(used)]
        nb = per.batch.nunique()
        if name == "random":
            pick_ = per.sample(frac=1.0, random_state=seed).groupby("batch").head(-(-k // nb))
        else:
            pick_ = per.sort_values("score", ascending=False).groupby("batch").head(-(-k // nb))
        pick_ = pick_.sort_values("score", ascending=False).head(k)
        for r in pick_.itertuples():
            taken.append((r.tile_id, r.batch, name))
            used.add(r.tile_id)
    sel = pd.DataFrame(taken, columns=["tile_id", "batch", "stratum"])
    objs = s[s.tile_id.isin(used)].sort_values("score", ascending=False).groupby("tile_id").head(max_objects)
    out.mkdir(parents=True, exist_ok=True)
    sel.to_csv(out / "picked_tiles.csv", index=False)
    objs.to_csv(out / "picked_objects.csv", index=False)
    (out / "picked.txt").write_text("\n".join(sel.tile_id) + "\n")
    print(sel.groupby(["batch", "stratum"]).size().unstack(fill_value=0))
    print(f"{len(sel)} tiles, {len(objs)} objects -> {out}")


# ------------------------------------------------------------------ kit
def _font(size: int):
    for f in ("/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            continue
    return ImageFont.load_default()


def objects_for(tile: str, dataset: Path, prob: np.ndarray, objs: pd.DataFrame):
    """Masks of the numbered objects, in the order they are drawn."""
    tis = _read(dataset / "tissue" / f"{tile}.png") > 127
    lab = (_read(dataset / "labels" / f"{tile}.png") > 127) & tis
    # probs are stored as uint8, so a pixel at exactly 0.5 can land either
    # side of the cut: match each mined object to a component by bounding-box
    # overlap rather than trusting the component index.
    plab, _ = predicted((prob.astype(np.float32) + 0.5) / 255.0, tis)
    llab = cv2.connectedComponents(lab.astype(np.uint8), connectivity=8)[1]
    boxes = {}
    for kind, L in (("pred", plab), ("label", llab)):
        n = int(L.max())
        bb = []
        for k in range(1, n + 1):
            ys, xs = np.nonzero(L == k)
            if len(xs):
                bb.append((k, xs.min(), ys.min(), xs.max(), ys.max()))
        boxes[kind] = (L, bb)

    def match(kind, r):
        L, bb = boxes[kind]
        best, bi = 0.0, None
        for k, x0, y0, x1, y1 in bb:
            ix = max(0, min(x1, r.x1) - max(x0, r.x0) + 1)
            iy = max(0, min(y1, r.y1) - max(y0, r.y0) + 1)
            inter = ix * iy
            union = (x1 - x0 + 1) * (y1 - y0 + 1) + (r.x1 - r.x0 + 1) * (r.y1 - r.y0 + 1) - inter
            if inter and inter / union > best:
                best, bi = inter / union, k
        return (L == bi) if bi is not None and best >= 0.5 else None

    out = []
    i = 0
    for r in objs.sort_values(["cy", "cx"]).itertuples():
        m = match(r.kind, r)
        if m is None:
            continue
        i += 1
        out.append((i, r, m))
    return lab, out


def render(tile: str, dataset: Path, prob: np.ndarray, objs: pd.DataFrame, path: Path) -> list[dict]:
    rgb = _read(dataset / "images" / f"{tile}.png", True)
    lab, items = objects_for(tile, dataset, prob, objs)
    S = int(512 * SCALE)
    raw = cv2.resize(rgb, (S, S), interpolation=cv2.INTER_CUBIC)
    ov = rgb.astype(float)
    ov[lab] = 0.55 * ov[lab] + 0.45 * np.array([40, 120, 214])
    ov = cv2.resize(ov.astype(np.uint8), (S, S), interpolation=cv2.INTER_CUBIC)
    canvas = Image.new("RGB", (2 * S + 24, S + 40), (250, 250, 248))
    canvas.paste(Image.fromarray(raw), (0, 40))
    canvas.paste(Image.fromarray(ov), (S + 24, 40))
    d = ImageDraw.Draw(canvas)
    f, fs = _font(22), _font(18)
    d.text((6, 8), "H&E", fill=(20, 20, 20), font=f)
    d.text((S + 30, 8), "blue = current label;  yellow outline + number = object to classify", fill=(20, 20, 20), font=fs)
    listing = []
    for i, r, m in items:
        cnts, _ = cv2.findContours(cv2.resize(m.astype(np.uint8), (S, S), interpolation=cv2.INTER_NEAREST),
                                   cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cn in cnts:
            pts = [(int(p[0][0]) + S + 24, int(p[0][1]) + 40) for p in cn]
            if len(pts) > 2:
                d.line(pts + [pts[0]], fill=(255, 214, 0), width=3)
        x, y = int(r.cx * SCALE) + S + 24, int(r.cy * SCALE) + 40
        tx, ty = min(x + 8, 2 * S + 24 - 30), max(y - 26, 40)
        d.rectangle([tx - 2, ty - 1, tx + 12 * len(str(i)) + 4, ty + 21], fill=(20, 20, 20))
        d.text((tx, ty), str(i), fill=(255, 214, 0), font=f)
        listing.append({"n": i, "kind": r.kind, "why": r.why, "comp": int(r.comp),
                        "area_um2": round(float(r.area_um2), 1), "in_label": bool(r.kind == "label" or r.label_frac >= 0.5),
                        "ery_frac": round(float(r.ery_frac), 3), "lumen_um2": round(float(r.lumen_um2), 0),
                        "cx": round(float(r.cx)), "cy": round(float(r.cy))})
    canvas.save(path)
    return listing


def kit(rnd: Path, dataset: Path, probs: Path) -> None:
    objs = pd.read_csv(rnd / "picked_objects.csv")
    P = np.load(probs)
    tiles = pd.read_csv(rnd / "picked_tiles.csv")
    K = rnd / "kit"
    K.mkdir(exist_ok=True)
    for t in tiles.itertuples():
        listing = render(t.tile_id, dataset, P[t.tile_id], objs[objs.tile_id == t.tile_id], K / f"{t.tile_id}.png")
        (K / f"{t.tile_id}.json").write_text(json.dumps({"tile_id": t.tile_id, "batch": t.batch, "objects": listing}, indent=1))
    print(f"{len(tiles)} tiles -> {K}")


# ------------------------------------------------------------------ apply
def apply(rnd: Path, dataset: Path, out: Path, probs: Path) -> None:
    objs = pd.read_csv(rnd / "picked_objects.csv")
    P = np.load(probs)
    recs = {}
    for f in sorted((rnd / "verdicts").glob("*.jsonl")):
        for line in f.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                recs[r["tile_id"]] = r                     # last record per tile wins
    if out.exists():
        raise SystemExit(f"{out} exists; refusing to overwrite")
    # Images, tissue and confidence are shared with the source dataset by one
    # directory link each (Fir scratch has a file-count quota); labels get one
    # link per tile, replaced by a real file only where the review changed it.
    out.mkdir(parents=True)
    per_file = ("labels", "confidence")
    for p in dataset.iterdir():
        if p.name in per_file:
            continue
        if p.is_dir():
            (out / p.name).symlink_to(p.resolve(), target_is_directory=True)
        else:
            shutil.copy2(p, out / p.name)
    for d in per_file:
        (out / d).mkdir()
        for p in (dataset / d).iterdir():
            (out / d / p.name).symlink_to(p.resolve())
    rows, hard = [], []
    for tile, rec in recs.items():
        lab, items = objects_for(tile, dataset, P[tile], objs[objs.tile_id == tile])
        v = {int(o["n"]): o["verdict"] for o in rec.get("objects", [])}
        new = lab.copy()
        added = removed = 0
        neg = False
        for i, r, m in items:
            ver = v.get(i, "unsure")
            if ver == "fat_macro" and r.kind == "pred":
                added += int((m & ~new).sum())
                new |= m
            elif ver in NOT_FAT and r.kind == "label":
                removed += int((m & new).sum())
                new &= ~m
            elif ver in NOT_FAT and r.kind == "pred":
                neg = True
            rows.append({"tile_id": tile, "n": i, "kind": r.kind, "verdict": ver, "area_um2": r.area_um2})
        if added or removed:
            # The confidence map is the ensemble's fat vote fraction; a reviewed
            # object is no longer contested, so its pixels go to 0 or 255.
            conf = _read(dataset / "confidence" / f"{tile}.png")
            conf = np.where(new & ~lab, 255, np.where(lab & ~new, 0, conf)).astype(np.uint8)
            for d, img in (("labels", (new * 255).astype(np.uint8)), ("confidence", conf)):
                (out / d / f"{tile}.png").unlink()
                cv2.imwrite(str(out / d / f"{tile}.png"), img)
        if neg:
            hard.append(tile)
    pd.DataFrame(rows).to_csv(out / "vessel_round_verdicts.csv", index=False)
    (out / "changed_tiles.txt").write_text("\n".join(t for t in recs if (out / "labels" / f"{t}.png").is_file()
                                                    and not (out / "labels" / f"{t}.png").is_symlink()) + "\n")
    (out / "hard_negatives.txt").write_text("\n".join(hard) + "\n")
    v = pd.DataFrame(rows)
    print(v.groupby(["kind", "verdict"]).size().unstack(fill_value=0))
    print(f"{len(recs)} tiles reviewed, {len(hard)} hard negatives -> {out}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("pick")
    a.add_argument("--mine", required=True)
    a.add_argument("--n", type=int, default=240)
    a.add_argument("--out", required=True)
    a.add_argument("--exclude", action="append", default=[], help="file(s) of tile ids to leave out")
    b = sub.add_parser("kit")
    b.add_argument("--round", required=True)
    b.add_argument("--dataset", required=True)
    b.add_argument("--probs", required=True)
    c = sub.add_parser("apply")
    c.add_argument("--round", required=True)
    c.add_argument("--dataset", required=True)
    c.add_argument("--probs", required=True)
    c.add_argument("--out", required=True)
    x = ap.parse_args(argv)
    if x.cmd == "pick":
        ex = set()
        for f in x.exclude:
            ex |= set(Path(f).read_text().split())
        pick(Path(x.mine), x.n, Path(x.out), exclude=ex)
    elif x.cmd == "kit":
        kit(Path(x.round), Path(x.dataset), Path(x.probs))
    else:
        apply(Path(x.round), Path(x.dataset), Path(x.out), Path(x.probs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
