"""A whole-slide Liver-Quant pass, written as a viewer artifact.

Same job as `mashpath.viewer.precompute`, same output layout, different
detector: every tissue tile at native resolution, exhaustively, no sampling.
Because the artifact is byte-compatible with the model's,
`mashpath.viewer.export_static` renders it into DeepZoom tiles with no changes,
and the viewer can put the two overlays on the same slide.

THE COMPARISON THIS MAKES POSSIBLE. The viewer currently shows one overlay and
a single number, and a reader has no way to tell a real measurement from a
confident-looking artefact. A second overlay from a tool that was never tuned
on this cohort turns "here is our answer" into "here is our answer and here is
an independent one, on the same pixels" -- and the places where the two differ
are exactly the places to point a pathologist at.

WHAT IS AND IS NOT COMPARABLE. The fat percentage is, because both are
tissue-confined pixel areas over the same tissue mask on the same tile grid.
Droplet counts are not, and are deliberately not written here: the two use
different watershed rules, so the same blob is legitimately one object to one
and three to the other.

Runs at roughly 0.15 s/tile on a laptop core, so a 2,500-tile slide is about
six minutes -- no GPU, unlike the model pass.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, replace
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from ..config import Config
from ..core.slide import Slide
from ..core.tiling import iter_tiles
from ..core.tissue import detect_tissue
from . import liverquant_fat as lq


def precompute_slide(
    slide_path: str | Path,
    out_dir: str | Path,
    cfg: Config | None = None,
    preset: str = "published",
    limit: int = 0,
    progress_every: int = 100,
    verbose: bool = True,
    record_path: str | Path | None = None,
) -> dict:
    """Run liverquant over every tissue tile; write mask tiles + meta.json."""
    if not lq.AVAILABLE:
        raise RuntimeError(f"liverquant not importable: {lq.IMPORT_ERROR}")

    cfg = cfg or Config()
    lq_cfg = lq.PRESETS[preset]
    slide_path = Path(slide_path)
    recorded = Path(record_path) if record_path else slide_path
    out_dir = Path(out_dir)
    (out_dir / "mask" / "l0").mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    sl = Slide(str(slide_path), cfg.slide)
    tissue = detect_tissue(sl, cfg.tissue)
    W, H = sl.dimensions
    mpp = float(sl.mpp_x)
    um2_per_px = sl.um2_per_pixel(0)

    # No resampling branch, unlike the model pass. Liverquant takes the pixel
    # size as an argument and expresses every cutoff in microns, so it is
    # scale-correct at whatever the slide's native mpp happens to be; there is
    # no trained scale to match. The tile grid is therefore just the config's.
    tile = cfg.tiling.tile_size
    tiling = replace(cfg.tiling, tile_size=tile, stride=tile)
    tiles = list(iter_tiles(sl, tissue, tiling, limit=limit))
    if not tiles:
        raise RuntimeError(f"{slide_path.name}: no tissue tiles found")

    if verbose:
        print(f"{slide_path.name}: {W}x{H}  mpp {mpp:.4f}  {len(tiles)} tiles  "
              f"tissue {tissue.area_mm2:.1f} mm2  preset '{preset}'", flush=True)

    ds4 = np.zeros((max(1, -(-H // 4)), max(1, -(-W // 4))), np.uint8)
    rows: list[dict] = []
    total_fat = total_tissue = 0

    for i, tl in enumerate(tiles):
        rgb = sl.read_region((tl.x, tl.y), 0, (tile, tile))
        tmask = tissue.tile_mask(tl.x, tl.y, tile, tile)
        fat = lq.detect_fat(rgb, tmask, mpp, lq_cfg)

        fat_px, tis_px = int(fat.sum()), int(tmask.sum())
        total_fat += fat_px
        total_tissue += tis_px

        if fat_px:
            m8 = fat.astype(np.uint8) * 255
            cv2.imwrite(str(out_dir / "mask" / "l0" /
                            f"{tl.x:06d}_{tl.y:06d}.png"), m8)
            small = cv2.resize(m8, (max(1, m8.shape[1] // 4),
                                    max(1, m8.shape[0] // 4)),
                               interpolation=cv2.INTER_AREA)
            yy, xx = tl.y // 4, tl.x // 4
            sub = ds4[yy:yy + small.shape[0], xx:xx + small.shape[1]]
            if sub.size:
                np.maximum(sub, small[:sub.shape[0], :sub.shape[1]], out=sub)

        rows.append({
            "tile_x": tl.x, "tile_y": tl.y, "tile_size": tl.size,
            "tissue_fraction": round(float(tl.tissue_fraction), 4),
            "tissue_px": tis_px, "fat_px": fat_px,
            "fat_fraction": (fat_px / tis_px) if tis_px else 0.0,
        })

        if verbose and progress_every and (i + 1) % progress_every == 0:
            el = time.time() - t0
            print(f"  {i+1}/{len(tiles)}  {el:.0f}s "
                  f"({el/(i+1)*1000:.0f} ms/tile)  running "
                  f"{100*total_fat/max(total_tissue,1):.2f}%", flush=True)

    pd.DataFrame(rows).to_csv(out_dir / "tiles.csv", index=False)
    cv2.imwrite(str(out_dir / "mask" / "ds4.png"), ds4)

    frac = total_fat / total_tissue if total_tissue else 0.0
    meta = {
        "slide": recorded.stem,
        "slide_path": str(recorded),
        "read_from": str(slide_path),
        "width": W, "height": H, "mpp": mpp,
        "mask_tile": tile,
        "tile_size": tile,
        "fat_fraction": frac,
        "fat_percent": 100.0 * frac,
        "coverage": "complete" if not limit else f"partial ({len(tiles)} tiles)",
        "tiles": len(tiles),
        "fat_px": total_fat,
        "tissue_px": total_tissue,
        "tissue_mm2": tissue.area_mm2,
        "um2_per_px": um2_per_px,
        "runtime_s": round(time.time() - t0, 1),
        # Provenance, so a number lifted out of this file can never be mistaken
        # for one of ours.
        "detector": "liverquant",
        "detector_version": _liverquant_version(),
        "detector_preset": preset,
        "detector_config": asdict(lq_cfg),
        "detector_source": "https://github.com/mfarzi/liverquant (MIT)",
        "detector_citation": (
            "Farzi et al., Liver-Quant: feature-based image analysis toolkit "
            "for automatic quantification of MASLD, Comput Biol Med, 2025"
        ),
        "validated_against_reference": False,
        "resampled_to_training_mpp": False,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    sl.close()

    if verbose:
        print(f"  {slide_path.name}: {100*frac:.3f}% fat over "
              f"{tissue.area_mm2:.1f} mm2 in {meta['runtime_s']}s -> {out_dir}",
              flush=True)
    return meta


def _liverquant_version() -> str:
    try:
        from importlib.metadata import version

        return version("liverquant")
    except Exception:  # noqa: BLE001
        return "unknown"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--slide", action="append", required=True)
    p.add_argument("--config", action="append", default=None)
    p.add_argument("--out", required=True,
                   help="root; each slide lands in <out>/<slide-stem>/")
    p.add_argument("--preset", default="published", choices=sorted(lq.PRESETS))
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args(argv)

    cfg = Config.from_yaml(a.config or ["configs/tuned.yaml"])
    for s in a.slide:
        precompute_slide(s, Path(a.out) / Path(s).stem, cfg=cfg,
                         preset=a.preset, limit=a.limit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
