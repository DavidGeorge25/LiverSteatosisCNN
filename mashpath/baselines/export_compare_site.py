"""Build the two-overlay comparison site: our model and Liver-Quant, one slide.

Takes two precomputed artifacts for the same slide -- one from
`mashpath.viewer.precompute` (the U-Net) and one from
`mashpath.baselines.precompute_liverquant` -- renders both overlays into
DeepZoom tiles, and writes a page that puts them on the same pixels.

The agreement figures are EXACT, not sampled. Both artifacts store their mask
on the same 512 px level-0 grid, so the intersection is a per-tile bitwise AND
over the union of the two tile sets -- a few thousand PNG reads, no slide
access, no model. Anything less would undercut the point: the viewer's whole
claim is that its number is a census rather than an estimate, and a sampled
agreement statistic sitting next to a census percentage invites exactly the
question it cannot answer.

Usage:

    .venv/bin/python -m mashpath.baselines.export_compare_site \
        --model outputs/viewer/R25-264-1 \
        --baseline outputs/viewer_liverquant/R25-264-1 \
        --out share/viewer_compare
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

from ..config import Config
from ..viewer.export_static import export_slide, slug

STATIC = Path(__file__).parent / "static"
VIEWER_STATIC = Path(__file__).parents[1] / "viewer" / "static"

#: The four decisions the two detectors make differently, for the page's table.
#: Kept here rather than in the HTML so the page stays data-driven and this
#: stays next to the code that knows the parameter names.
DIFFERENCES = [
    ["What counts as white", "grey ≥ 210", "HSV S ≤ 25, V ≥ 200"],
    ["Size band", "40–2000 µm²", "⌀ 5–100 µm (≈20–7850 µm²)"],
    ["Roundness", "circ ≥ .55, sol ≥ .85, ecc ≤ .80", "roundness > .4, sol > .85"],
    ["Splits touching droplets", "off in tuned.yaml", "always"],
    ["Rejects vessel lumens", "erythrocytes, fusion, flood", "not tested"],
]

CITATION = (
    'Liver-Quant — <a href="https://github.com/mfarzi/liverquant" '
    'target="_blank" rel="noopener">github.com/mfarzi/liverquant</a> (MIT). '
    'Farzi et al., <i>Liver-Quant: feature-based image analysis toolkit for '
    'automatic quantification of metabolic dysfunction-associated steatotic '
    'liver disease</i>, Computers in Biology and Medicine, 2025. '
    'Run unmodified at its published defaults.'
)

RHO_NOTE = ("ρ = 0.92 against pathologist steatosis scores in its own "
            "validation cohort")


#: The baseline overlay's colour, matching the page's `--theirs` token.
#: `export_slide` paints every overlay in its own red (`tile_rgba`'s default,
#: which it never overrides), so without this pass both layers arrive the same
#: colour and turning them both on shows nothing — the one thing the page
#: exists to do. Recolouring afterwards rather than threading a parameter
#: through `export_slide` keeps this change confined to the baseline package.
THEIRS_RGB = (42, 120, 214)


def recolour(files_dir: Path, rgb: tuple[int, int, int],
             verbose: bool = True) -> int:
    """Repaint every overlay tile's RGB, leaving alpha -- the mask -- alone.

    Safe to re-run: the colour is written absolutely, not blended, so a second
    pass over already-recoloured tiles is a no-op rather than a drift.
    """
    b, g, r = rgb[2], rgb[1], rgb[0]
    n = 0
    for p in sorted(files_dir.rglob("*.png")):
        a = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if a is None or a.ndim != 3 or a.shape[2] != 4:
            continue
        a[..., 0], a[..., 1], a[..., 2] = b, g, r
        cv2.imwrite(str(p), a, [int(cv2.IMWRITE_PNG_COMPRESSION), 9])
        n += 1
    if verbose:
        print(f"  recoloured {n} overlay tiles -> rgb{rgb}", flush=True)
    return n


def _mask_tiles(store: Path) -> dict[tuple[int, int], Path]:
    """Index a mask store's level-0 PNGs by their (x, y) level-0 origin."""
    out: dict[tuple[int, int], Path] = {}
    d = store / "mask" / "l0"
    if not d.is_dir():
        return out
    for p in d.glob("*.png"):
        try:
            sx, sy = p.stem.split("_")
            out[(int(sx), int(sy))] = p
        except ValueError:
            continue
    return out


def agreement(model: Path, baseline: Path, verbose: bool = True) -> dict:
    """Exact whole-slide overlap between the two stored masks.

    A tile absent from a store held no fat there, so it contributes nothing to
    the intersection and its counterpart's pixels to that side's total -- which
    is why the walk is over the UNION of the two key sets and not over either
    one alone. Iterating only the model's tiles would silently drop every
    region the baseline found and the model missed, and that region is the
    entire reason this function exists.
    """
    a_t, b_t = _mask_tiles(model), _mask_tiles(baseline)
    keys = sorted(set(a_t) | set(b_t))
    a_px = b_px = both_px = 0

    for i, k in enumerate(keys):
        a = cv2.imread(str(a_t[k]), cv2.IMREAD_GRAYSCALE) if k in a_t else None
        b = cv2.imread(str(b_t[k]), cv2.IMREAD_GRAYSCALE) if k in b_t else None
        am = a > 127 if a is not None else None
        bm = b > 127 if b is not None else None
        if am is not None:
            a_px += int(am.sum())
        if bm is not None:
            b_px += int(bm.sum())
        if am is not None and bm is not None and am.shape == bm.shape:
            both_px += int((am & bm).sum())
        if verbose and (i + 1) % 500 == 0:
            print(f"  agreement {i+1}/{len(keys)} tiles", flush=True)

    union = a_px + b_px - both_px
    return {
        "ours_px": a_px, "theirs_px": b_px, "both_px": both_px,
        "pixel_dice": (2 * both_px / (a_px + b_px)) if (a_px + b_px) else 1.0,
        "pixel_iou": (both_px / union) if union else 1.0,
        "tiles_compared": len(keys),
    }


def build(model: str | Path, baseline: str | Path, out: str | Path,
          cfg: Config | None = None, quality: int = 72,
          min_downsample: int = 2, verbose: bool = True) -> dict:
    model, baseline, out = Path(model), Path(baseline), Path(out)
    out.mkdir(parents=True, exist_ok=True)

    m_meta = json.loads((model / "meta.json").read_text())
    b_meta = json.loads((baseline / "meta.json").read_text())
    if (m_meta["width"], m_meta["height"]) != (b_meta["width"], b_meta["height"]):
        raise ValueError(
            "the two artifacts are not the same slide: "
            f"{m_meta['width']}x{m_meta['height']} vs "
            f"{b_meta['width']}x{b_meta['height']}"
        )
    name = m_meta["slide"]
    dirname = slug(name)

    # Two exports into the same directory. The first writes slide_files plus
    # the model's overlay; the second rewrites the identical slide tiles (same
    # source, same quality, byte-for-byte) and its own overlay, which is then
    # renamed out of the way. Re-rendering the slide pyramid costs a couple of
    # minutes and buys not having to reach into export_slide's level loop.
    if verbose:
        print(f"exporting model overlay for {name} ...", flush=True)
    m_row = export_slide(model, out, cfg, quality, min_downsample, verbose)

    if verbose:
        print(f"exporting baseline overlay for {name} ...", flush=True)
    stage = out / "_stage"
    b_row = export_slide(baseline, stage, cfg, quality, min_downsample, verbose)

    dest = out / dirname
    for suffix in ("overlay.dzi", "overlay_files"):
        src = stage / dirname / suffix
        dst = dest / suffix.replace("overlay", "overlay_lq")
        if dst.exists():
            shutil.rmtree(dst) if dst.is_dir() else dst.unlink()
        shutil.move(str(src), str(dst))
    shutil.rmtree(stage, ignore_errors=True)
    recolour(dest / "overlay_lq_files", THEIRS_RGB, verbose=verbose)

    if verbose:
        print("computing exact agreement ...", flush=True)
    ag = agreement(model, baseline, verbose=verbose)

    tissue_px = float(m_meta["tissue_px"])
    both_pct = 100 * ag["both_px"] / tissue_px
    payload = {
        "slides": [{
            "name": name,
            "dir": dirname,
            "width": m_meta["width"], "height": m_meta["height"],
            "mpp": m_meta["mpp"],
            "tiles": m_meta["tiles"],
            "tissue_mm2": m_meta["tissue_mm2"],
            "model_overlay": "overlay.dzi",
            "baseline_overlay": "overlay_lq.dzi",
            "model_fat_percent": m_meta["fat_percent"],
            "baseline_fat_percent": b_meta["fat_percent"],
            "agreement": {
                "pixel_dice": round(ag["pixel_dice"], 4),
                "pixel_iou": round(ag["pixel_iou"], 4),
                "both_pct": round(both_pct, 4),
                "ours_only_pct": round(
                    100 * (ag["ours_px"] - ag["both_px"]) / tissue_px, 4),
                "theirs_only_pct": round(
                    100 * (ag["theirs_px"] - ag["both_px"]) / tissue_px, 4),
                "tile_rho": None,
                "note": (f"Exact, not sampled: every one of "
                         f"{ag['tiles_compared']:,} mask tiles was compared."),
            },
        }],
        "differences": DIFFERENCES,
        "citation": CITATION,
        "baseline_rho_note": RHO_NOTE,
    }
    (out / "compare.json").write_text(json.dumps(payload, indent=2))

    shutil.copy(VIEWER_STATIC / "openseadragon.min.js",
                out / "openseadragon.min.js")
    shutil.copytree(VIEWER_STATIC / "images", out / "images", dirs_exist_ok=True)
    shutil.copy(VIEWER_STATIC / "LICENSE.openseadragon.txt",
                out / "LICENSE.openseadragon.txt")
    shutil.copy(STATIC / "compare.html", out / "index.html")

    if verbose:
        print(f"\n{name}: ours {m_meta['fat_percent']:.2f}%  "
              f"liverquant {b_meta['fat_percent']:.2f}%  "
              f"Dice {ag['pixel_dice']:.3f}  IoU {ag['pixel_iou']:.3f}")
        print(f"site -> {out}  ({m_row['tiles'] + b_row['tiles']} tiles)")
    return payload


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", required=True,
                   help="precomputed U-Net artifact directory")
    p.add_argument("--baseline", required=True,
                   help="precomputed liverquant artifact directory")
    p.add_argument("--out", required=True)
    p.add_argument("--quality", type=int, default=72)
    p.add_argument("--min-downsample", type=int, default=2)
    a = p.parse_args(argv)
    build(a.model, a.baseline, a.out, quality=a.quality,
          min_downsample=a.min_downsample)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
