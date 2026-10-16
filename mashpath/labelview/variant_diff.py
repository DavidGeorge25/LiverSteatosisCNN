"""Where two detector configs disagree, rendered, one slide at a time.

    python -m mashpath.labelview.variant_diff \
        --a configs/tuned.yaml,configs/vessel.yaml \
        --b configs/tuned.yaml,configs/vessel.yaml,configs/watershed.yaml \
        --slides data/R25-264_MASH_HE/R25-264-34.svs ... --out outputs/x

The cohort survey says HOW MUCH a change moves the numbers; this says WHAT it
moved. Every change to the pseudo-label is supposed to be looked at here
before it ships -- the interior-texture rule looked like a 5% cost in the
survey and was a 20% cost on one slide, visible only by rendering it
(docs/STEATOSIS_PSEUDOLABEL_AUDIT.md, iteration 1).

Each sampled 512 px box is read with a 256 px margin and detected on the
padded image, so a config with `tiling.own_centre` sees whole droplets at the
box edge exactly as overlapping tiles would; a config without it is detected
on the bare 512 box, as the shipped tiling does. Green = fat only B finds,
magenta = fat only A finds.
"""
from __future__ import annotations

import argparse
import random
import zlib
from pathlib import Path

import cv2
import numpy as np
import yaml

from ..config import MashConfig
from ..core.slide import Slide
from ..core.tissue import detect_tissue
from ..features.steatosis.detect import detect_fat
from ..features.steatosis.survey import candidate_tiles

M = 256  # margin


def load(paths: str) -> MashConfig:
    d: dict = {}
    for p in paths.split(","):
        y = yaml.safe_load(open(p)) or {}
        for k, v in y.items():
            if isinstance(v, dict):
                d.setdefault(k, {}).update(v)
            else:
                d[k] = v
    return MashConfig.from_dict(d)


def macro_box(slide, tissue, cfg, x, y, um2):
    """Macro mask of the 512 box at (x, y), per this config's tiling."""
    if cfg.tiling.own_centre:
        rgb = slide.read_region((x - M, y - M), 0, (512 + 2 * M, 512 + 2 * M))
        tm = tissue.tile_mask(x - M, y - M, 512 + 2 * M, 512 + 2 * M)
        res = detect_fat(rgb, tm, cfg.fat, um2, own=(M, M, M + 512, M + 512))
        return res.macro_mask[M:M + 512, M:M + 512], rgb[M:M + 512, M:M + 512]
    rgb = slide.read_region((x, y), 0, (512, 512))
    res = detect_fat(rgb, tissue.tile_mask(x, y, 512, 512), cfg.fat, um2)
    return res.macro_mask, rgb


def diff_slide(path, a, b, n, keep):
    s = Slide(path, a.slide)
    tis = detect_tissue(s, a.tissue)
    cands = candidate_tiles(s, tis, a.tiling.__class__(tile_size=512, stride=512))
    random.Random(zlib.crc32(Path(path).stem.encode())).shuffle(cands)
    um2 = s.um2_per_pixel(0)
    rows, tot = [], np.zeros(3)
    for t in cands[:n]:
        ma, rgb = macro_box(s, tis, a, t.x, t.y, um2)
        mb, _ = macro_box(s, tis, b, t.x, t.y, um2)
        tot += [ma.sum(), mb.sum(), tis.tile_mask(t.x, t.y, 512, 512).sum()]
        rows.append(((ma ^ mb).sum(), rgb, ma, mb, t))
    s.close()
    rows.sort(key=lambda r: -r[0])
    return s.name, tot, rows[:keep]


def overlay(rgb, ma, mb):
    out = rgb.copy()
    for m, col in ((mb & ~ma, (0, 200, 60)), (ma & ~mb, (230, 0, 200)), (ma & mb, (0, 210, 255))):
        cts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, cts, -1, col, 2 if col != (0, 210, 255) else 1)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True); ap.add_argument("--b", required=True)
    ap.add_argument("--slides", nargs="+", required=True)
    ap.add_argument("--tiles", type=int, default=40); ap.add_argument("--keep", type=int, default=4)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    a, b = load(args.a), load(args.b)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    F = cv2.FONT_HERSHEY_SIMPLEX
    for p in args.slides:
        name, tot, rows = diff_slide(p, a, b, args.tiles, args.keep)
        print(f"{name}: fat A {tot[0]/tot[2]*100:.2f}%  B {tot[1]/tot[2]*100:.2f}%  ({(tot[1]/max(tot[0],1)-1)*100:+.1f}%)", flush=True)
        ims = []
        for d, rgb, ma, mb, t in rows:
            im = overlay(rgb, ma, mb)
            cv2.rectangle(im, (0, 0), (512, 24), (255, 255, 255), -1)
            cv2.putText(im, f"x{t.x} y{t.y}  +{(mb&~ma).sum()} -{(ma&~mb).sum()} px", (5, 17), F, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
            ims.append(im)
        if ims:
            cv2.imwrite(str(out / f"{name}.jpg"), np.concatenate(ims, 1)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])


if __name__ == "__main__":
    main()
