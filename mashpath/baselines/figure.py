"""The figure that makes the Liver-Quant comparison arguable rather than asserted.

One row per tile, five columns: the H&E, our detector as shipped, our detector
with `configs/watershed.yaml` layered on, Liver-Quant at its published
defaults, and a set-difference panel of the last two.

The third column is the point of the figure. Columns 2 and 4 show a gap; column
3 shows that the gap is one config flag and not a difference of method, which
is a claim a reader can check by eye on the same pixels.

    .venv/bin/python -m mashpath.baselines.figure \
        --tile R25-264-1:14336,2048 --tile R26-122-10_HE_79:9216,11264 \
        --out figures/Fig_liverquant_compare.png
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from ..config import Config
from ..core.slide import Slide
from ..core.tissue import detect_tissue
from ..core.viz import grid, label_panel, save_rgb
from ..features.steatosis.detect import detect_fat
from . import liverquant_fat as lq
from .compare import BOTH, OURS, THEIRS, _agreement_panel, _shade

SLIDE_DIRS = [Path("data/R25-264_MASH_HE"), Path("data/2026-04-20_CCl4_HE")]


def _find(stem: str) -> Path:
    for d in SLIDE_DIRS:
        for p in d.glob(f"{stem}.svs"):
            return p
    raise FileNotFoundError(f"no slide named {stem}.svs under {SLIDE_DIRS}")


def _pct(mask: np.ndarray, tissue_px: int) -> float:
    return 100.0 * mask.sum() / tissue_px if tissue_px else 0.0


def build(specs: list[tuple[str, int, int]], out: str | Path,
          config: list[str] | None = None, size: int = 512,
          variant: list[str] | None = None, variant_label: str = "",
          verbose: bool = True) -> Path:
    """Five-column rows: H&E, baseline, a variant, Liver-Quant, agreement.

    `variant` is a config layer stack for the third column -- whatever is being
    argued for. It defaults to the watershed alone, which is what the first
    version of this figure showed; pass `configs/watershed.yaml` and
    `configs/vessel.yaml` together to show the combination the gate sweep
    recommends.
    """
    cfg = Config.from_yaml(config or ["configs/tuned.yaml"])
    if variant:
        ws_fat = Config.from_yaml(list(config or ["configs/tuned.yaml"])
                                  + list(variant)).fat
        label = variant_label or "+".join(Path(v).stem for v in variant)
    else:
        ws_fat = replace(cfg.fat, watershed=True)
        label = variant_label or "watershed"

    rows: list[np.ndarray] = []
    for stem, x, y in specs:
        sl = Slide(str(_find(stem)), cfg.slide)
        u = sl.um2_per_pixel(0)
        mpp = float(np.sqrt(u))
        tissue = detect_tissue(sl, cfg.tissue)
        rgb = sl.read_region((x, y), 0, (size, size))
        tm = tissue.tile_mask(x, y, size, size)
        tis = int(tm.sum())

        shipped = detect_fat(rgb, tm, cfg.fat, u).label_mask
        withws = detect_fat(rgb, tm, ws_fat, u).label_mask
        theirs = lq.detect_fat(rgb, tm, mpp, lq.PUBLISHED)
        sl.close()

        dice = 2 * (withws & theirs).sum() / max(1, withws.sum() + theirs.sum())
        cells = [
            label_panel(rgb, f"{stem}  x{x} y{y}"),
            label_panel(_shade(rgb, shipped, OURS),
                        f"ours, tuned.yaml   {_pct(shipped, tis):.2f}%"),
            label_panel(_shade(rgb, withws, OURS),
                        f"ours + {label}   {_pct(withws, tis):.2f}%"),
            label_panel(_shade(rgb, theirs, THEIRS),
                        f"Liver-Quant        {_pct(theirs, tis):.2f}%"),
            label_panel(_agreement_panel(rgb, withws, theirs),
                        f"agreement, Dice {dice:.2f}"),
        ]
        rows.append(grid(cells, cols=5, gap=6))
        if verbose:
            print(f"{stem} x{x} y{y}: shipped {_pct(shipped, tis):.2f}%  "
                  f"+{label} {_pct(withws, tis):.2f}%  "
                  f"liverquant {_pct(theirs, tis):.2f}%  dice {dice:.2f}")

    w = max(r.shape[1] for r in rows)
    padded = [cv2.copyMakeBorder(r, 0, 0, 0, w - r.shape[1],
                                 cv2.BORDER_CONSTANT, value=(255, 255, 255))
              for r in rows]
    fig = np.concatenate(
        [np.full((10, w, 3), 255, np.uint8)] +
        [p for r in padded for p in (r, np.full((10, w, 3), 255, np.uint8))],
        axis=0)
    return save_rgb(out, fig)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--tile", action="append", required=True,
                   metavar="STEM:X,Y", help="repeatable; one row each")
    p.add_argument("--config", action="append", default=None)
    p.add_argument("--variant", action="append", default=None,
                   help="extra config layer(s) for the third column")
    p.add_argument("--variant-label", default="")
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)

    specs = []
    for t in a.tile:
        stem, coords = t.rsplit(":", 1)
        sx, sy = coords.split(",")
        specs.append((stem, int(sx), int(sy)))
    print(f"-> {build(specs, a.out, a.config, a.size, a.variant, a.variant_label)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
