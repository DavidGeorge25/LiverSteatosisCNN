"""Overlapping tiles with centroid ownership, measured against the CCl4 floor.

`LIMITATIONS.md` §8: 12.7-19.0% of detected fat area touches a tile edge, and
droplets spanning a boundary are counted as two partials. `--stride` alone does
NOT fix it -- `iter_tiles` emits overlapping tiles and nothing deduplicates
them, so stride 256 scores every interior pixel four times and leaves the
border-touching share unchanged. The fat fraction survives because numerator
and denominator inflate together, which makes it a silent failure.

THE OWNERSHIP RULE. Each tile owns the central `stride x stride` box of its
`tile_size x tile_size` extent; a component counts only if its CENTROID lands
inside. Consecutive owned boxes are contiguous and non-overlapping, so every
slide pixel belongs to exactly one tile. And since the box is inset
(512-256)/2 = 128 px, an owned component cannot reach its tile's border unless
it is over 256 px (127 um) across -- far beyond `max_area_um2`. Double counting
and clipping are fixed by the same rule.

THE MARGIN, which is the part that silently breaks. Owned boxes start at
`inset`, so without special handling the outer 128 px rim of every section
belongs to no tile and is dropped from the measurement -- invisibly, because
the fat FRACTION over what remains looks perfectly normal. The first tile on
each axis therefore owns out to 0, and the last owns out to its full extent.
`--check-margin` asserts the owned boxes tile the grid exactly.

Ownership now lives in the shipping path (`tiling.own_centre` ->
`iter_tiles` -> `Tile.own` -> `extract_components`) and this module drives it
from there rather than recomputing it. It was originally implemented here, and
the two agreeing is what validated the core change; keeping both would only
invite drift.

    .venv/bin/python -m mashpath.labelview.stride_sweep --check-margin
    .venv/bin/python -m mashpath.labelview.stride_sweep \
        --mash-dir data/R25-264_MASH_HE \
        --control-dir data/2026-04-20_CCl4_HE --tiles 40 \
        --out outputs/stride_sweep
"""

from __future__ import annotations

import argparse
import random
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import MashConfig as Config
from ..core.slide import Slide
from ..core.tiling import grid_origins, iter_tiles, owned_box
from ..core.tissue import detect_tissue
from ..features.steatosis.detect import MACRO, classify, extract_components

SKIP = {"R26-122-14_HE"}


#: Geometry lives in core/tiling.py so the sweep and the shipping path
#: cannot drift; `check_margin` below exercises that same pair.

def check_margin(extent: int = 40000, size: int = 512,
                 strides: tuple[int, ...] = (512, 256, 128)) -> None:
    """Assert owned boxes tile [0, last+size) exactly: no gap, no overlap."""
    for stride in strides:
        o = grid_origins(extent, size, stride)
        boxes = [owned_box(x, o[0], o[-1], size, stride) for x in o]
        assert boxes[0][0] == 0, f"stride {stride}: left margin dropped"
        for (a_lo, a_hi), (b_lo, b_hi) in zip(boxes, boxes[1:]):
            assert a_hi == b_lo, (f"stride {stride}: gap/overlap at "
                                  f"{a_hi} != {b_lo}")
        assert boxes[-1][1] == o[-1] + size, f"stride {stride}: right margin"
        covered = boxes[-1][1] - boxes[0][0]
        print(f"  stride {stride:4d}: {len(o):5d} tiles, owned boxes tile "
              f"[0, {covered}) exactly — no gap, no overlap")
    print("  margin handling OK")


def score_slide(path: Path, cfg: Config, stride: int, own: bool, tiles: int,
                seed: int, watershed: bool | None = None) -> dict | None:
    """Score one slide. Ownership runs through the SHIPPING path.

    Since iteration 13 this drives `tiling.own_centre` -> `iter_tiles` ->
    `Tile.own` -> `extract_components` rather than recomputing the owned box
    here, so the sweep exercises the code that would actually run. The earlier
    analysis-layer version served its purpose -- agreeing with this one is what
    validated the implementation -- and keeping both would only invite drift.
    """
    sl = Slide(str(path), cfg.slide)
    um2 = sl.um2_per_pixel(0)
    tis = detect_tissue(sl, cfg.tissue)
    S = cfg.tiling.tile_size
    fat_cfg = cfg.fat if watershed is None else replace(cfg.fat,
                                                        watershed=watershed)
    tcfg = replace(cfg.tiling, stride=stride, own_centre=own)
    w, h = sl.dimensions
    ox, oy = grid_origins(w, S, stride), grid_origins(h, S, stride)
    if not ox or not oy:
        sl.close()
        return None

    cands = list(iter_tiles(sl, tis, tcfg, limit=0))
    if not cands:
        sl.close()
        return None
    # An owned box is stride x stride, so at stride 256 each tile contributes a
    # QUARTER of the tissue a stride-512 tile does. Sampling the same number of
    # tiles would measure a quarter of the area, making the ownership variant
    # noisier -- and `worst CCl4` is a max, which noise inflates, so the variant
    # would look worse on the metric that decides. Scale the sample to keep
    # measured area comparable. Not applied to the no-ownership arm, which is
    # there to show what plain `--stride` does and over-counts rather than
    # under-samples.
    n = tiles * (S // stride) ** 2 if own else tiles
    rng = random.Random(seed)
    pool = rng.sample(cands, n) if n and n < len(cands) else cands

    fat = tissue = 0.0
    n_comp = n_border = 0
    for t in pool:
        tm = tis.tile_mask(t.x, t.y, S, S)
        cs = extract_components(t.read(sl), tm, fat_cfg, um2, own=t.own)
        tissue += cs.tissue_area_um2
        for c in cs.components:
            if not cs.owns(c):
                continue
            if classify(c, fat_cfg)[0] != MACRO:
                continue
            fat += c.area_um2
            n_comp += 1
            n_border += bool(c.touches_border)
    name = sl.name
    sl.close()
    if tissue <= 0:
        return None
    return {"slide": name, "stride": stride, "own": own,
            "watershed": fat_cfg.watershed,
            "fat_pct": 100 * fat / tissue, "fat_um2": fat,
            "tissue_um2": tissue, "n_comp": n_comp, "n_border": n_border,
            "n_tiles": len(pool)}


def _w(d: pd.DataFrame) -> float:
    if d.empty or d.tissue_um2.sum() <= 0:
        return float("nan")
    return 100 * d.fat_um2.sum() / d.tissue_um2.sum()


def report(df: pd.DataFrame) -> str:
    out = [f"{'variant':<28}{'MASH':>8}{'CCl4':>8}{'ratio':>8}"
           f"{'worst CCl4':>12}{'worst ratio':>13}{'border':>9}"]
    for (stride, own, ws), d in df.groupby(["stride", "own", "watershed"],
                                           sort=True):
        m, c = d[d.cohort == "MASH"], d[d.cohort == "CONTROL"]
        mm, cc = _w(m), _w(c)
        wc = c.fat_pct.max() if not c.empty else float("nan")
        wm = m.fat_pct.min() if not m.empty else float("nan")
        nb, nc = d.n_border.sum(), d.n_comp.sum()
        name = (f"stride {stride}" + (" + own" if own else "")
                + (" + ws" if ws else ""))
        out.append(f"{name:<28}{mm:>7.3f}%{cc:>7.3f}%{mm/cc:>8.1f}"
                   f"{wc:>11.3f}%{wm/wc:>13.1f}{100*nb/max(1,nc):>8.0f}%")
    out.append("")
    out.append("border = share of ACCEPTED components touching a tile edge; "
               "ownership should drive it to 0.")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--check-margin", action="store_true",
                   help="verify owned boxes tile the grid exactly, then exit")
    p.add_argument("--mash-dir")
    p.add_argument("--control-dir")
    p.add_argument("--config", action="append")
    p.add_argument("--tiles", type=int, default=40)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="outputs/stride_sweep")
    a = p.parse_args(argv)

    if a.check_margin:
        check_margin()
        return 0
    if not (a.mash_dir and a.control_dir):
        p.error("--mash-dir and --control-dir are required without --check-margin")

    print("margin check first — a dropped rim is invisible in the fat fraction:")
    check_margin()

    cfg = Config.from_yaml(a.config or ["configs/tuned.yaml"])
    jobs = ([("MASH", q) for q in sorted(Path(a.mash_dir).glob("*.svs"))]
            + [("CONTROL", q) for q in sorted(Path(a.control_dir).glob("*.svs"))])
    # The 2x2 that answers whether the watershed still pays once ownership is
    # on. Its worst false positive was a border-cropped vessel, which ownership
    # removes on its own -- so the +1.27 pp the watershed is credited with may
    # partly belong to a fix that is now applied anyway. Plus the plain
    # stride-256 arm, kept because it is the control showing stride alone does
    # nothing.
    variants = [(512, False, False), (512, False, True),
                (256, False, True), (256, True, False), (256, True, True)]
    rows, t0 = [], time.time()
    for stride, own, ws in variants:
        for cohort, path in jobs:
            if Path(path).stem in SKIP:
                continue
            try:
                r = score_slide(path, cfg, stride, own, a.tiles, a.seed,
                                watershed=ws)
            except Exception as exc:  # noqa: BLE001
                print(f"  SKIP {Path(path).stem}: {type(exc).__name__}: {exc}",
                      flush=True)
                continue
            if r is None:
                continue
            r["cohort"] = cohort
            rows.append(r)
        d = pd.DataFrame(rows)
        d = d[(d.stride == stride) & (d.own == own) & (d.watershed == ws)]
        print(f"  stride {stride} own={own} ws={ws}: "
              f"MASH {_w(d[d.cohort=='MASH']):.3f}% "
              f"CCl4 {_w(d[d.cohort=='CONTROL']):.3f}%  "
              f"({time.time()-t0:.0f}s)", flush=True)

    df = pd.DataFrame(rows)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "per_slide.csv", index=False)
    txt = report(df)
    (out / "summary.txt").write_text(txt)
    print("\n" + txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
