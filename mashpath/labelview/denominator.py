"""What is the fat fraction a fraction OF?

`fat_fraction` divides accepted droplet area by `tissue_area_um2`, which is the
tissue mask. Vessel and sinusoidal lumen sit inside that mask, so they are
excluded from the numerator and kept in the denominator: every vein in a tile
dilutes the reported fat fraction, and dilutes it more in vessel-rich tissue
than in parenchyma. Both rodent and human scoring evaluate "only hepatocyte
sheets while excluding vascular and portal structures"
(docs/STEATOSIS_WHAT_IS_MISSED.md:45) -- this repo applies that to the numerator
and has never applied it to the denominator.

THE CORRECTION CANNOT SIMPLY BE `denominator -= amber`. The amber layer is
keyed on vascular *evidence*, and a visual audit (§4, 2026-09-21) established
that it also holds real macrovesicular fat -- on R25-264-1 x10752 y12288 a
cluster of plainly fat droplets is drawn amber, and only 6.04% of that tile's
15.02% amber is a lumen rejection at all. Subtracting the whole layer would
remove fat-bearing area from the denominator and inflate the result twice over.

So this reports a ladder of denominators rather than one answer, from the
current definition to the most aggressive defensible exclusion, and lets the
gap between them be the finding:

    tissue        what ships now: the whole tissue mask
    -ery          minus components with red cells in them. The only class with
                  direct positive evidence of being a blood space, and the rule
                  carrying almost all of vessel.yaml's measured benefit.
    -ery-big      also minus `too_large` components that are NOT round --
                  circularity below `circularity_min`. Round ones are left in
                  because round-and-too-large is exactly the confluent-fat-vs-
                  small-vein call that §2 says shape cannot settle.
    -amber        minus the whole vessel layer. Reported as the upper bound it
                  is, NOT as a proposal: it subtracts the misclassified fat.

Ranking is checked because a denominator change is non-uniform by construction
-- vessel-rich slides move more -- and the whole cohort claim rests on relative
ordering of animals, not on absolute percentages.

    .venv/bin/python -m mashpath.labelview.denominator \
        --mash-dir data/R25-264_MASH_HE \
        --control-dir data/2026-04-20_CCl4_HE \
        --config configs/tuned.yaml --config configs/watershed.yaml \
        --config configs/vessel.yaml --tiles 60 --out outputs/denominator
"""

from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import MashConfig as Config
from ..core.slide import Slide
from ..core.tiling import iter_tiles
from ..core.tissue import detect_tissue
from ..features.steatosis.detect import MACRO, classify, extract_components
from .export import VESSEL_KEYS, _categorise

# R26-122-14_HE is truncated -- its TIFF header points past the end of the
# file -- and has been since the cohort arrived. Same skip list as gate_sweep.
SKIP = {"R26-122-14_HE"}

DENOMS = ["tissue", "-ery", "-ery-big", "-amber"]


def score_slide(path: Path, cfg: Config, tiles: int, seed: int) -> dict | None:
    sl = Slide(str(path), cfg.slide)
    um2 = sl.um2_per_pixel(0)
    tis = detect_tissue(sl, cfg.tissue)
    S = cfg.tiling.tile_size
    cands = list(iter_tiles(sl, tis, cfg.tiling, limit=0))
    if not cands:
        sl.close()
        return None
    rng = random.Random(seed)
    pool = rng.sample(cands, tiles) if tiles and tiles < len(cands) else cands

    tissue = fat = a_ery = a_big_irr = a_amber = 0.0
    for t in pool:
        cs = extract_components(t.read(sl), tis.tile_mask(t.x, t.y, S, S),
                                cfg.fat, um2)
        tissue += cs.tissue_area_um2
        for c in cs.components:
            k, r = classify(c, cfg.fat)
            if k == MACRO:
                fat += c.area_um2
                continue
            if _categorise(c, k, r, cfg.fat) not in VESSEL_KEYS:
                continue
            a_amber += c.area_um2
            ery = (cfg.fat.reject_erythrocyte_fraction > 0
                   and c.erythrocyte_fraction >= cfg.fat.reject_erythrocyte_fraction)
            if ery:
                a_ery += c.area_um2
            elif (c.area_um2 > cfg.fat.max_area_um2
                  and c.circularity < cfg.fat.circularity_min):
                a_big_irr += c.area_um2
    sl.close()
    if tissue <= 0:
        return None

    sub = {"tissue": 0.0, "-ery": a_ery, "-ery-big": a_ery + a_big_irr,
           "-amber": a_amber}
    row = {"slide": Path(path).stem, "tissue_mm2": tissue / 1e6,
           "fat_um2": fat, "amber_pct": 100 * a_amber / tissue,
           "ery_pct": 100 * a_ery / tissue,
           "big_irregular_pct": 100 * a_big_irr / tissue}
    for name in DENOMS:
        d = tissue - sub[name]
        row[name] = 100 * fat / d if d > 0 else float("nan")
    return row


def run(mash: list[Path], control: list[Path], cfg: Config, tiles: int,
        seed: int, verbose: bool = True) -> pd.DataFrame:
    rows = []
    jobs = [("MASH", p) for p in mash] + [("CONTROL", p) for p in control]
    t0 = time.time()
    for i, (cohort, p) in enumerate(jobs):
        if Path(p).stem in SKIP:
            continue
        try:
            r = score_slide(p, cfg, tiles, seed)
        except Exception as exc:  # noqa: BLE001
            print(f"  SKIP {Path(p).stem}: {type(exc).__name__}: {exc}",
                  flush=True)
            continue
        if r is None:
            continue
        r["cohort"] = cohort
        rows.append(r)
        if verbose:
            print(f"  [{i+1}/{len(jobs)}] {r['slide']:<22} {cohort:<8} "
                  f"tissue {r['tissue']:6.3f}%  -ery {r['-ery']:6.3f}%  "
                  f"-amber {r['-amber']:6.3f}%   ({time.time()-t0:.0f}s)",
                  flush=True)
    return pd.DataFrame(rows)


def report(df: pd.DataFrame) -> str:
    """Cohort means area-weighted, plus what the change does to ranking."""
    out = []
    for cohort in ("MASH", "CONTROL"):
        d = df[df.cohort == cohort]
        if d.empty:
            continue
        out.append(f"\n{cohort}  (n={len(d)} slides)")
        out.append(f"  {'denominator':<12} {'mean':>8} {'vs tissue':>11}")
        base = None
        for name in DENOMS:
            m = float(d[name].mean())
            if base is None:
                base = m
            out.append(f"  {name:<12} {m:>7.3f}% {100*(m/base-1):>+10.1f}%")
    m = df[df.cohort == "MASH"]
    if len(m) > 2:
        from scipy.stats import spearmanr
        out.append("\nranking across MASH slides, vs the shipped denominator")
        for name in DENOMS[1:]:
            rho, p = spearmanr(m["tissue"], m[name])
            moved = int((m["tissue"].rank(ascending=False)
                         != m[name].rank(ascending=False)).sum())
            out.append(f"  {name:<12} rho {rho:.4f}  p {p:.2g}  "
                       f"{moved}/{len(m)} slides change position")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--mash-dir", required=True)
    p.add_argument("--control-dir", required=True)
    p.add_argument("--config", action="append")
    p.add_argument("--tiles", type=int, default=60)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="outputs/denominator")
    a = p.parse_args(argv)

    cfg = Config.from_yaml(a.config or ["configs/tuned.yaml"])
    mash = sorted(Path(a.mash_dir).glob("*.svs"))
    ctrl = sorted(Path(a.control_dir).glob("*.svs"))
    print(f"{len(mash)} MASH + {len(ctrl)} control slides, {a.tiles} tiles each")
    df = run(mash, ctrl, cfg, a.tiles, a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "per_slide.csv", index=False)
    txt = report(df)
    (out / "summary.txt").write_text(txt)
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
