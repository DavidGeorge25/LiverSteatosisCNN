"""Where does the watershed's +1.27 pp actually come from?

Every sweep in this repo reports cohort means, and a mean is the wrong summary
for an intervention that does nothing to most tiles and a great deal to a few.
`gate_sweep` puts `ws+vessel` at +1.27 pp on MASH (+13% relative). Two dense
tiles measured by hand came in at +31% and +148%. Those cannot both describe
the same distribution unless most tiles are near zero, and if that is so then
"+13%" is not a description of the effect -- it is a description of how often
the effect applies, multiplied by how big it is when it does.

This scores every tile twice -- watershed off and on, lumen evidence computed
in both so the vessel rules are identical across the pair -- and reports the
distribution rather than its mean:

    share of tiles that move at all
    deciles of the per-tile delta
    concentration: what fraction of the total gain the top 10% of tiles carry
    delta against baseline fat, which is the mechanism claim -- the watershed
        should pay where droplets are dense enough to have fused

The same treatment is applied to the CCl4 cohort, where the interesting
question is the mirror image: the floor rises +0.022 pp, and whether that is
spread over every tile or concentrated in a few decides whether it is a
property of the method or of a handful of bad fields.

    .venv/bin/python -m mashpath.labelview.tile_delta \
        --mash-dir data/R25-264_MASH_HE \
        --control-dir data/2026-04-20_CCl4_HE --tiles 40 \
        --out outputs/tile_delta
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
from ..core.tiling import iter_tiles
from ..core.tissue import detect_tissue
from ..features.steatosis.config import FatConfig
from ..features.steatosis.detect import MACRO, classify, extract_components

SKIP = {"R26-122-14_HE"}


def _with(base: FatConfig, watershed: bool) -> FatConfig:
    """Lumen evidence on in both arms, so the only difference is the splitter."""
    return replace(base, watershed=watershed,
                   reject_erythrocyte_fraction=0.005, lumen_min_area_um2=3000.0,
                   reject_fused_to_lumen=True, reject_flooding_to_lumen=True,
                   flood_drop_gray=30)


def score_slide(path: Path, cfg: Config, tiles: int, seed: int) -> list[dict]:
    sl = Slide(str(path), cfg.slide)
    um2 = sl.um2_per_pixel(0)
    tis = detect_tissue(sl, cfg.tissue)
    S = cfg.tiling.tile_size
    cands = list(iter_tiles(sl, tis, cfg.tiling, limit=0))
    if not cands:
        sl.close()
        return []
    rng = random.Random(seed)
    pool = rng.sample(cands, tiles) if tiles and tiles < len(cands) else cands
    off, on = _with(cfg.fat, False), _with(cfg.fat, True)

    rows = []
    for t in pool:
        rgb = t.read(sl)
        tm = tis.tile_mask(t.x, t.y, S, S)
        vals = {}
        for name, fc in (("off", off), ("on", on)):
            cs = extract_components(rgb, tm, fc, um2)
            fat = sum(c.area_um2 for c in cs.components
                      if classify(c, fc)[0] == MACRO)
            vals[name] = (fat, cs.tissue_area_um2)
        a_off, tis_a = vals["off"]
        a_on, _ = vals["on"]
        if tis_a <= 0:
            continue
        rows.append({"slide": sl.name, "x": t.x, "y": t.y,
                     "tissue_um2": tis_a, "fat_off_um2": a_off,
                     "fat_on_um2": a_on,
                     "fat_off_pct": 100 * a_off / tis_a,
                     "fat_on_pct": 100 * a_on / tis_a,
                     "d_pp": 100 * (a_on - a_off) / tis_a})
    sl.close()
    return rows


def report(df: pd.DataFrame) -> str:
    out = []
    for cohort in ("MASH", "CONTROL"):
        d = df[df.cohort == cohort]
        if d.empty:
            continue
        n = len(d)
        # Area-weighted cohort delta, so this reconciles with gate_sweep.
        agg = 100 * (d.fat_on_um2.sum() - d.fat_off_um2.sum()) / d.tissue_um2.sum()
        moved = (d.d_pp.abs() > 0.01).sum()
        neg = (d.d_pp < -0.01).sum()
        out.append(f"\n{cohort}  {n} tiles   cohort delta {agg:+.3f} pp "
                   f"(area-weighted, reconciles with gate_sweep)")
        out.append(f"  tiles that move at all (|d| > 0.01 pp): "
                   f"{moved} ({100*moved/n:.0f}%)   of which DOWN: {neg}")
        q = d.d_pp.quantile([.1, .25, .5, .75, .9, .99]).round(3)
        out.append(f"  per-tile delta pp   p10 {q[.1]:+.3f}  p25 {q[.25]:+.3f}  "
                   f"median {q[.5]:+.3f}  p75 {q[.75]:+.3f}  p90 {q[.9]:+.3f}  "
                   f"p99 {q[.99]:+.3f}   max {d.d_pp.max():+.3f}")
        # Concentration: how much of the total gain the busiest tiles carry.
        gain = (d.fat_on_um2 - d.fat_off_um2).clip(lower=0).sort_values(ascending=False)
        tot = gain.sum()
        if tot > 0:
            for frac in (0.05, 0.10, 0.25):
                k = max(1, int(frac * n))
                out.append(f"  top {100*frac:.0f}% of tiles carry "
                           f"{100*gain.iloc[:k].sum()/tot:.0f}% of the total gain")
        # Mechanism: does the watershed pay where droplets are dense?
        band = pd.cut(d.fat_off_pct, [-.01, 1, 5, 10, 20, 100],
                      labels=["<1%", "1-5%", "5-10%", "10-20%", ">20%"])
        g = d.groupby(band, observed=True).apply(
            lambda x: pd.Series({
                "n": len(x),
                "d_pp": 100*(x.fat_on_um2.sum()-x.fat_off_um2.sum())/x.tissue_um2.sum(),
                "d_rel": 100*(x.fat_on_um2.sum()/x.fat_off_um2.sum()-1)
                if x.fat_off_um2.sum() > 0 else float("nan")}),
            include_groups=False)
        out.append(f"  {'baseline fat':<14}{'n':>6}{'delta pp':>11}{'delta rel':>11}")
        for idx, r in g.iterrows():
            out.append(f"  {str(idx):<14}{int(r['n']):>6}{r['d_pp']:>+10.3f}"
                       f"{r['d_rel']:>+10.1f}%")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--mash-dir", required=True)
    p.add_argument("--control-dir", required=True)
    p.add_argument("--config", action="append")
    p.add_argument("--tiles", type=int, default=40)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="outputs/tile_delta")
    a = p.parse_args(argv)

    cfg = Config.from_yaml(a.config or ["configs/tuned.yaml"])
    jobs = ([("MASH", p) for p in sorted(Path(a.mash_dir).glob("*.svs"))]
            + [("CONTROL", p) for p in sorted(Path(a.control_dir).glob("*.svs"))])
    print(f"{len(jobs)} slides, {a.tiles} tiles each, 2 extractions per tile")
    rows, t0 = [], time.time()
    for i, (cohort, path) in enumerate(jobs):
        if Path(path).stem in SKIP:
            continue
        try:
            r = score_slide(path, cfg, a.tiles, a.seed)
        except Exception as exc:  # noqa: BLE001
            print(f"  SKIP {Path(path).stem}: {type(exc).__name__}: {exc}",
                  flush=True)
            continue
        for x in r:
            x["cohort"] = cohort
        rows.extend(r)
        print(f"  [{i+1}/{len(jobs)}] {Path(path).stem:<22} {cohort:<8} "
              f"{len(r):3d} tiles   ({time.time()-t0:.0f}s)", flush=True)
    df = pd.DataFrame(rows)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "per_tile.csv", index=False)
    txt = report(df)
    (out / "summary.txt").write_text(txt)
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
