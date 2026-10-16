"""Run our fat detector and Liver-Quant's over the same tiles and diff them.

Both detectors see the identical pixels, the identical tissue mask and the
identical MPP, so every difference in the output is a difference in method.

The unit of comparison is the pixel, not the droplet. Droplet counts are not
comparable between the two -- we split fused droplets with a depth-seeded
watershed and they split with a distance-peak watershed, so the same blob can
legitimately be 1 object to one and 3 to the other while the painted area is
identical. Area is what both agree is the measurement, and area is what the
slide-level number (`fat_percent`) is built from.

Outputs, per slide, under `<out>/<slide>/`:

    tiles.csv          one row per tile: each detector's fat fraction, IoU,
                       Dice, and the two one-sided disagreement areas
    panels/*.png       four-up figures for the most-agreeing and
                       most-disagreeing tiles
    summary.json       slide-level totals and the agreement distribution

Usage:

    .venv/bin/python -m mashpath.baselines.compare \
        --slide data/R25-264_MASH_HE/R25-264-1.svs \
        --config configs/tuned.yaml --tiles 120 --out outputs/baseline_compare
"""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..config import MashConfig as Config
from ..core.slide import Slide
from ..core.tiling import Tile, iter_tiles
from ..core.tissue import detect_tissue
from ..core.viz import grid, label_panel, save_rgb
from ..features.steatosis.detect import detect_fat as mashpath_detect_fat
from . import liverquant_fat as lq

# Panel colours, chosen so the four-up reads at a glance: ours is the red the
# rest of the project already uses for fat, theirs is a blue that cannot be
# confused with it, and the agreement panel is the standard set-difference
# colouring (both / only-A / only-B).
OURS = (220, 30, 30)
THEIRS = (30, 120, 235)
BOTH = (35, 170, 75)


def _shade(rgb: np.ndarray, mask: np.ndarray, color, alpha: float = 0.55):
    out = rgb.copy()
    if mask.any():
        out[mask] = (
            (1 - alpha) * out[mask] + alpha * np.array(color, dtype=float)
        ).astype(np.uint8)
    return out


def _agreement_panel(rgb: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Ours-only / theirs-only / both, over a desaturated tile."""
    grey = rgb.mean(axis=2).astype(np.uint8)
    out = np.dstack([grey, grey, grey])
    out = _shade(out, a & ~b, OURS, 0.75)
    out = _shade(out, b & ~a, THEIRS, 0.75)
    out = _shade(out, a & b, BOTH, 0.75)
    return out


def _panel(tile: Tile, rgb: np.ndarray, ours: np.ndarray,
           theirs: np.ndarray, row: dict[str, Any], preset: str) -> np.ndarray:
    cells = [
        label_panel(rgb, f"{tile.name}  H&E"),
        label_panel(_shade(rgb, ours, OURS),
                    f"mashpath  {row['ours_fat_pct']:.2f}%"),
        label_panel(_shade(rgb, theirs, THEIRS),
                    f"liverquant/{preset}  {row['theirs_fat_pct']:.2f}%"),
        label_panel(_agreement_panel(rgb, ours, theirs),
                    f"IoU {row['iou']:.2f}  Dice {row['dice']:.2f}"),
    ]
    return grid(cells, cols=4, gap=6)


def _metrics(ours: np.ndarray, theirs: np.ndarray, tissue_px: int,
             um2_per_px: float) -> dict[str, float]:
    inter = int((ours & theirs).sum())
    union = int((ours | theirs).sum())
    a, b = int(ours.sum()), int(theirs.sum())
    # An empty-vs-empty tile is perfect agreement, not undefined: both
    # detectors were asked and both said "no fat here". Scoring it NaN would
    # silently drop every clean tile from the mean and inflate the
    # disagreement, since clean tiles are where the two agree most.
    iou = 1.0 if union == 0 else inter / union
    dice = 1.0 if a + b == 0 else 2.0 * inter / (a + b)
    frac = (lambda px: px / tissue_px if tissue_px else 0.0)
    return {
        "tissue_px": tissue_px,
        "tissue_area_um2": round(tissue_px * um2_per_px, 1),
        "ours_px": a,
        "theirs_px": b,
        "both_px": inter,
        "ours_fat_pct": round(100 * frac(a), 4),
        "theirs_fat_pct": round(100 * frac(b), 4),
        "ours_only_pct": round(100 * frac(a - inter), 4),
        "theirs_only_pct": round(100 * frac(b - inter), 4),
        "iou": round(iou, 4),
        "dice": round(dice, 4),
    }


def compare_slide(
    slide_path: str | Path,
    cfg: Config,
    preset: str = "published",
    limit: int = 0,
    sample: int = 0,
    seed: int = 0,
    out_dir: str | Path = "outputs/baseline_compare",
    n_panels: int = 8,
    verbose: bool = True,
) -> dict[str, Any]:
    """Both detectors over one slide's tiles. Returns the slide-level summary."""
    lq_cfg = lq.PRESETS[preset]
    slide = Slide(str(slide_path), cfg.slide)
    out = Path(out_dir) / slide.name
    (out / "panels").mkdir(parents=True, exist_ok=True)

    um2_per_px = slide.um2_per_pixel(0)
    mpp = float(np.sqrt(um2_per_px))
    if verbose:
        print(f"{slide.name}: {slide.dimensions[0]}x{slide.dimensions[1]} "
              f"@ {mpp:.4f} um/px -- liverquant preset '{preset}'")

    tissue = detect_tissue(slide, cfg.tissue)
    tiles = list(iter_tiles(slide, tissue, cfg.tiling, limit=limit))
    if sample and sample < len(tiles):
        # Sampled from the whole slide rather than taking the first N in raster
        # order, which would be the top edge of the section only -- and fat is
        # zonal, so the top edge is not a fair draw.
        tiles = random.Random(seed).sample(tiles, sample)
        tiles.sort(key=lambda t: (t.y, t.x))
    if verbose:
        print(f"  {len(tiles)} tiles")

    rows: list[dict[str, Any]] = []
    keep: list[tuple[float, Tile, np.ndarray, np.ndarray, np.ndarray, dict]] = []
    t0 = time.time()

    for i, tile in enumerate(tiles):
        rgb = tile.read(slide)
        tmask = tissue.tile_mask(tile.x, tile.y, tile.size, tile.size)

        ours = mashpath_detect_fat(rgb, tmask, cfg.fat, um2_per_px).label_mask
        theirs = lq.detect_fat(rgb, tmask, mpp, lq_cfg)

        row = {"tile_x": tile.x, "tile_y": tile.y,
               "tissue_fraction": round(tile.tissue_fraction, 4)}
        row.update(_metrics(ours, theirs, int(tmask.sum()), um2_per_px))
        rows.append(row)

        # Keep only the tiles that could end up in a panel, so a whole-slide
        # run does not hold 2500 tiles of pixels in memory.
        keep.append((row["dice"], tile, rgb, ours, theirs, row))
        keep.sort(key=lambda k: k[0])
        if len(keep) > 2 * n_panels:
            del keep[n_panels:-n_panels]

        if verbose and (i + 1) % 25 == 0:
            print(f"  {i+1}/{len(tiles)}  {time.time()-t0:.0f}s", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out / "tiles.csv", index=False)

    # Panels: the worst and best agreement. The worst are the ones worth
    # looking at -- they are the specific structures the two methods argue
    # about -- and the best are there so the figure cannot be accused of
    # showing only the failures.
    worst, best = keep[:n_panels], keep[-n_panels:][::-1]
    for tag, group in (("disagree", worst), ("agree", best)):
        for rank, (_, tile, rgb, a, b, row) in enumerate(group):
            save_rgb(out / "panels" / f"{tag}_{rank:02d}_{tile.name}.png",
                     _panel(tile, rgb, a, b, row, preset))

    tot_tissue = float(df["tissue_px"].sum())
    summary = {
        "slide": slide.name,
        "mpp": mpp,
        "preset": preset,
        "liverquant_config": asdict(lq_cfg),
        "tiles": len(df),
        "sampled": bool(sample),
        "tissue_area_mm2": round(tot_tissue * um2_per_px / 1e6, 3),
        # Slide-level numbers are area-weighted totals, not means of the
        # per-tile percentages: a tile that is 60% tissue must not count the
        # same as one that is 100%.
        "ours_fat_pct": round(100 * df["ours_px"].sum() / tot_tissue, 4),
        "theirs_fat_pct": round(100 * df["theirs_px"].sum() / tot_tissue, 4),
        "both_fat_pct": round(100 * df["both_px"].sum() / tot_tissue, 4),
        "ours_only_pct": round(
            100 * (df["ours_px"].sum() - df["both_px"].sum()) / tot_tissue, 4),
        "theirs_only_pct": round(
            100 * (df["theirs_px"].sum() - df["both_px"].sum()) / tot_tissue, 4),
        "pixel_iou": round(
            df["both_px"].sum()
            / max(1, df["ours_px"].sum() + df["theirs_px"].sum()
                  - df["both_px"].sum()), 4),
        "pixel_dice": round(
            2 * df["both_px"].sum()
            / max(1, df["ours_px"].sum() + df["theirs_px"].sum()), 4),
        "tile_dice_median": round(float(df["dice"].median()), 4),
        "tile_dice_p10": round(float(df["dice"].quantile(0.10)), 4),
        "tile_fat_pct_correlation": round(
            float(df["ours_fat_pct"].corr(df["theirs_fat_pct"], method="spearman")), 4)
        if len(df) > 2 else None,
        "runtime_s": round(time.time() - t0, 1),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    slide.close()

    if verbose:
        print(f"  ours {summary['ours_fat_pct']:.3f}%  "
              f"theirs {summary['theirs_fat_pct']:.3f}%  "
              f"pixel-Dice {summary['pixel_dice']:.3f}  "
              f"rho {summary['tile_fat_pct_correlation']}")
        print(f"  -> {out}")
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--slide", action="append", required=True,
                   help="slide file; repeatable")
    p.add_argument("--config", action="append", default=None,
                   help="config YAML; repeatable, layered left to right "
                        "(e.g. --config configs/tuned.yaml "
                        "--config configs/watershed.yaml)")
    p.add_argument("--preset", default="published",
                   choices=sorted(lq.PRESETS))
    p.add_argument("--tag", default=None,
                   help="suffix for the summary CSV; defaults to --preset")
    p.add_argument("--tiles", type=int, default=0,
                   help="cap on tiles scanned (0 = whole slide)")
    p.add_argument("--sample", type=int, default=0,
                   help="random-sample this many of the accepted tiles")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--panels", type=int, default=8)
    p.add_argument("--out", default="outputs/baseline_compare")
    a = p.parse_args(argv)

    if not lq.AVAILABLE:
        print(f"liverquant not importable: {lq.IMPORT_ERROR}")
        return 2

    cfg = Config.from_yaml(a.config or ["configs/tuned.yaml"])
    tag = a.tag or a.preset
    summaries = [
        # Each run gets its own subdirectory, so two runs that differ only in
        # preset or config cannot silently overwrite each other's panels.
        compare_slide(s, cfg, preset=a.preset, limit=a.tiles, sample=a.sample,
                      seed=a.seed, out_dir=Path(a.out) / tag,
                      n_panels=a.panels)
        for s in a.slide
    ]
    root = Path(a.out)
    root.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summaries).to_csv(root / f"summary_{tag}.csv", index=False)
    print(f"\n{len(summaries)} slide(s) -> {root}/summary_{tag}.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
