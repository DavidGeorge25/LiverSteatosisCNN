"""Bake the overlays into a grid of tiles, for looking at rather than clicking.

`export.py` writes each category as its own transparent layer so the browser
can toggle them; that is right for a person with a mouse and wrong for reading
many tiles at once. This flattens a chosen set of layers onto the H&E and tiles
the results into one image, so twelve decisions can be taken in at a glance and
two configs can be put side by side.

Every judgement this repo has had to reverse -- solidity 0.90 rejecting real
droplets on mild slides, the watershed manufacturing round components out of
sinusoid, the lumen rules rejecting an 11.7 um droplet for what was beside it --
was found by looking, and missed by the summary number. This is the looking.

    .venv/bin/python -m mashpath.labelview.contact \
        --slide data/R25-264_MASH_HE/R25-264-1.svs \
        --config configs/tuned.yaml --config configs/vessel.yaml \
        --tiles 12 --out /tmp/sheet.png

    # A/B: same tiles, two configs, one image each
    .venv/bin/python -m mashpath.labelview.contact ... --at 10752,12288 \
        --config configs/tuned.yaml --config configs/vessel.yaml \
        --config configs/lumen_guard.yaml --out /tmp/guarded.png

`--at` pins exact tile coordinates so an A/B compares the same tissue; without
it tiles are stratified across the fat range the way the gallery is.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from ..config import MashConfig as Config
from ..core.slide import Slide
from ..core.tiling import iter_tiles
from ..core.tissue import detect_tissue
from ..features.steatosis.detect import classify, extract_components
from .export import LAYERS, SHAPE_KEYS, VESSEL_KEYS, _categorise, _stratified

#: Layer key -> colour, taken from the gallery so the two never disagree about
#: what grey means. A sheet whose colours drift from the page it is auditing is
#: worse than no sheet.
COLOURS = {L["key"]: L["rgb"] for L in LAYERS}
LABELS = {L["key"]: L["label"] for L in LAYERS}


def _flatten(rgb: np.ndarray, masks: dict[str, np.ndarray],
             keys: list[str], alpha: float) -> np.ndarray:
    """Paint each requested layer onto a copy of the tile, in LAYERS order."""
    out = rgb.astype(np.float32)
    for k in keys:
        m = masks.get(k)
        if m is None or not m.any():
            continue
        col = np.array(COLOURS[k], np.float32)
        out[m] = (1 - alpha) * out[m] + alpha * col
    return out.astype(np.uint8)


def _caption(img: np.ndarray, lines: list[str], scale: float = 0.42) -> np.ndarray:
    """A dark strip under the tile. Unreadable captions defeat the purpose."""
    pad = 15 * len(lines) + 8
    h, w = img.shape[:2]
    out = np.zeros((h + pad, w, 3), np.uint8)
    out[:h] = img
    out[h:] = (22, 22, 24)
    for i, t in enumerate(lines):
        cv2.putText(out, t, (6, h + 15 * i + 15), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, (236, 236, 232), 1, cv2.LINE_AA)
    return out


#: Sampling mode -> the caveat printed across the top of every sheet.
#:
#: This banner exists because the same mistake has now been made four times in
#: one audit: a figure read off deliberately-selected tiles was quoted as if it
#: described the cohort, and overstated it by 10x, 25x, 250x and 12x on the four
#: occasions. Every time, the caveat was known and stated in prose, and every
#: time it detached from the picture on its way to being used. A sheet is a
#: portable object; the caveat has to be part of the pixels.
BANNERS = {
    "pinned": "PINNED TILES - chosen by coordinate for an A/B. Not a sample "
              "of anything; do not read cohort rates off this sheet.",
    "stratified": "STRATIFIED across the fat range - extremes are "
                  "over-represented BY DESIGN. Shows mechanism, not rates. "
                  "Quoting a cohort figure from this sheet will overstate it.",
    # "representative" was the first wording here and it was wrong in a way
    # that immediately caused the error it was written to prevent: six random
    # tiles from R25-264-1 were read as a MASH figure, and R25-264-1 turns out
    # to carry the highest shape-rejected fraction of all 14 MASH slides --
    # 10.30% against a cohort 3.65%, in a cohort that spans 0.86% to 10.30%.
    # Random within one slide is not random within a cohort.
    "random": "RANDOM tiles from ONE SLIDE. Representative of this slide only "
              "- per-slide spread across a cohort runs 10x or more, so do NOT "
              "read a cohort figure off this sheet either.",
}


def _banner(width: int, text: str) -> np.ndarray:
    """A full-width strip above the grid. Wrapped by hand: cv2.putText has no
    line breaking, and a caveat truncated at the right edge is worse than none.
    """
    import textwrap
    lines = textwrap.wrap(text, max(28, width // 8))
    h = 8 + 15 * len(lines)
    strip = np.full((h, width, 3), 38, np.uint8)
    for i, ln in enumerate(lines):
        cv2.putText(strip, ln, (8, 16 + 15 * i), cv2.FONT_HERSHEY_SIMPLEX,
                    0.44, (250, 224, 130), 1, cv2.LINE_AA)
    return strip


def sheet(slide_path: str | Path, cfg: Config, keys: list[str], out: Path,
          n: int = 12, scan: int = 300, seed: int = 0, cols: int = 4,
          alpha: float = 0.55, at: list[tuple[int, int]] | None = None,
          thumb: int = 384, sampling: str = "stratified") -> dict:
    sl = Slide(str(slide_path), cfg.slide)
    um2 = sl.um2_per_pixel(0)
    tissue = detect_tissue(sl, cfg.tissue)
    S = cfg.tiling.tile_size
    cands = list(iter_tiles(sl, tissue, cfg.tiling, limit=0))

    import random
    rng = random.Random(seed)
    if at:
        sampling = "pinned"
        want = set(at)
        chosen = [t for t in cands if (t.x, t.y) in want]
        missing = want - {(t.x, t.y) for t in chosen}
        if missing:
            raise SystemExit(f"no tissue tile at {sorted(missing)}")
    elif sampling == "random":
        chosen = rng.sample(cands, n) if n < len(cands) else list(cands)
    else:
        sampling = "stratified"
        pool = rng.sample(cands, scan) if scan and scan < len(cands) else cands
        scored = []
        for t in pool:
            cs = extract_components(t.read(sl), tissue.tile_mask(t.x, t.y, S, S),
                                    cfg.fat, um2)
            fat = sum(c.area_um2 for c in cs.components
                      if classify(c, cfg.fat)[0] == "macro")
            scored.append((t, fat / (cs.tissue_area_um2 or 1.0)))
        chosen = [t for t, _ in
                  _stratified(scored, n, key=lambda s: s[1], seed=seed)]

    cells, stats = [], []
    for t in chosen:
        rgb = t.read(sl)
        cs = extract_components(rgb, tissue.tile_mask(t.x, t.y, S, S), cfg.fat, um2)
        masks = {k: np.zeros((S, S), bool) for k in COLOURS}
        area = {k: 0.0 for k in COLOURS}
        for c in cs.components:
            kl, r = classify(c, cfg.fat)
            key = _categorise(c, kl, r, cfg.fat)
            if key is None:
                continue
            masks[key] |= cs.labels == c.label
            area[key] += c.area_um2
        tis = cs.tissue_area_um2 or 1.0
        pct = {k: 100 * v / tis for k, v in area.items()}
        stats.append({"x": t.x, "y": t.y, **{k: round(v, 2) for k, v in pct.items()}})
        img = cv2.resize(_flatten(rgb, masks, keys, alpha), (thumb, thumb),
                         interpolation=cv2.INTER_AREA)
        shape_pct = sum(pct[k] for k in SHAPE_KEYS)
        ves_pct = sum(pct[k] for k in VESSEL_KEYS)
        cells.append(_caption(img, [
            f"x{t.x} y{t.y}",
            f"fat {pct['macro']:5.2f}%  vasc {ves_pct:5.2f}%"
            f" (lumen {pct['lumen']:4.2f}%)",
            f"shape {shape_pct:5.2f}%  small {pct['small']:5.2f}%",
        ]))

    rows = (len(cells) + cols - 1) // cols
    ch, cw = cells[0].shape[:2]
    grid = np.full((rows * (ch + 6) + 6, cols * (cw + 6) + 6, 3), 14, np.uint8)
    for i, c in enumerate(cells):
        r, k = divmod(i, cols)
        grid[6 + r * (ch + 6): 6 + r * (ch + 6) + ch,
             6 + k * (cw + 6): 6 + k * (cw + 6) + cw] = c
    grid = np.vstack([_banner(grid.shape[1], BANNERS[sampling]), grid])

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
    sl.close()
    return {"out": str(out), "slide": sl.name, "tiles": stats,
            "layers_drawn": keys, "sampling": sampling}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--slide", required=True)
    p.add_argument("--config", action="append")
    p.add_argument("--layers", default="macro,blood,oversize,lumen,ragged,notched,elongated",
                   help="comma-separated layer keys to bake in, in LAYERS order")
    p.add_argument("--tiles", type=int, default=12)
    p.add_argument("--at", action="append", default=None,
                   help="pin a tile as x,y; repeatable. Overrides --tiles")
    p.add_argument("--scan", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cols", type=int, default=4)
    p.add_argument("--alpha", type=float, default=0.55)
    p.add_argument("--thumb", type=int, default=384)
    p.add_argument("--sampling", choices=("stratified", "random"),
                   default="stratified",
                   help="how tiles are chosen when --at is not given; "
                        "printed on the sheet either way")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)

    keys = [k for k in (L["key"] for L in LAYERS)
            if k in {s.strip() for s in a.layers.split(",")}]
    at = [tuple(int(v) for v in s.split(",")) for s in a.at] if a.at else None
    cfg = Config.from_yaml(a.config or ["configs/tuned.yaml"])
    r = sheet(a.slide, cfg, keys, Path(a.out), a.tiles, a.scan, a.seed,
              a.cols, a.alpha, at, a.thumb, a.sampling)
    print(f"{r['out']}  {len(r['tiles'])} tiles  {r['sampling'].upper()}  "
          f"layers={','.join(keys)}")
    for s in r["tiles"]:
        print(f"  x{s['x']} y{s['y']}  fat {s['macro']:6.2f}  "
              f"lumen {s['lumen']:6.2f}  ragged {s['ragged']:6.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
