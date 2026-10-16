"""What does `max_hole_area_um2` cost, and what does it buy?

`detect_tissue` fills any enclosed background region under `max_hole_area_um2`
(200,000 um2, a ~450 um square). That is right for a vessel lumen inside the
section -- it should count as tissue, not punch a hole in it -- and wrong for
the glass between two folds of a section, which is equally enclosed and equally
under the threshold. LIMITATIONS.md §10 measured the second on four tiles:
tissue-pixel share falls from 100% to 59-83% with the fill off.

WHY THIS NEEDS ITS OWN SWEEP RATHER THAN A ROW IN gate_sweep. Every variant
there shares an extraction because they differ only inside `classify`. This one
changes the TISSUE MASK, so it changes which pixels are tissue, which
components exist, and -- through `min_tissue_fraction` -- which tiles are
scored at all. Nothing can be shared; each setting is a full pass.

WHAT TO WATCH, and it is not the fat fraction. Removing glass from the
denominator raises every fat fraction, MASH and CCl4 alike, so both cohorts
move up together and the headline number cannot tell you whether the change
helped. The question is whether MASH rises FASTER than the floor: the
measurement already separates at ~55:1, so a setting is only worth having if
the ratio holds or improves.

The second failure mode has no number at all and needs the gallery: set the
threshold low enough and real intra-tissue lumens stop being filled, so genuine
vessel space leaves the denominator too and the section develops holes. That is
`--render`, and it is not optional -- the ratio can improve while the mask is
being visibly destroyed.

    .venv/bin/python -m mashpath.labelview.holefill_sweep \
        --mash-dir data/R25-264_MASH_HE \
        --control-dir data/2026-04-20_CCl4_HE \
        --config configs/tuned.yaml --config configs/watershed.yaml \
        --config configs/vessel.yaml --tiles 40 --out outputs/holefill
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
from ..features.steatosis.detect import MACRO, classify, extract_components

SKIP = {"R26-122-14_HE"}

#: um2. 200,000 is shipped; 0 disables the fill entirely. A central vein lumen
#: of 200x200 um is 40,000 um2, so the lower settings are expected to start
#: punching real vessels out of the section -- which is what `--render` checks.
HOLES = (200_000.0, 100_000.0, 50_000.0, 20_000.0, 0.0)


def score(path: Path, cfg: Config, hole: float, tiles: int, seed: int) -> dict | None:
    sl = Slide(str(path), cfg.slide)
    um2 = sl.um2_per_pixel(0)
    tis = detect_tissue(sl, replace(cfg.tissue, max_hole_area_um2=hole))
    S = cfg.tiling.tile_size
    cands = list(iter_tiles(sl, tis, cfg.tiling, limit=0))
    if not cands:
        sl.close()
        return None
    rng = random.Random(seed)
    pool = rng.sample(cands, tiles) if tiles and tiles < len(cands) else cands

    tissue = fat = 0.0
    for t in pool:
        cs = extract_components(t.read(sl), tis.tile_mask(t.x, t.y, S, S),
                                cfg.fat, um2)
        tissue += cs.tissue_area_um2
        for c in cs.components:
            if classify(c, cfg.fat)[0] == MACRO:
                fat += c.area_um2
    name, cov, mm2 = sl.name, tis.coverage, tis.area_mm2
    sl.close()
    if tissue <= 0:
        return None
    # Area-weighted within the slide: fat area over tissue area, never a mean
    # of per-tile percentages. Same convention as gate_sweep.
    return {"slide": name, "hole_um2": hole, "fat_pct": 100 * fat / tissue,
            "tissue_um2": tissue, "fat_um2": fat, "n_tiles": len(pool),
            "n_candidate_tiles": len(cands), "coverage": cov, "area_mm2": mm2}


def run(mash, control, cfg, tiles, seed, verbose=True) -> pd.DataFrame:
    rows, t0 = [], time.time()
    jobs = [("MASH", p) for p in mash] + [("CONTROL", p) for p in control]
    for hole in HOLES:
        for cohort, p in jobs:
            if Path(p).stem in SKIP:
                continue
            try:
                r = score(p, cfg, hole, tiles, seed)
            except Exception as exc:  # noqa: BLE001
                print(f"  SKIP {Path(p).stem} @ {hole:.0f}: "
                      f"{type(exc).__name__}: {exc}", flush=True)
                continue
            if r is None:
                continue
            r["cohort"] = cohort
            rows.append(r)
        if verbose:
            d = pd.DataFrame(rows)
            d = d[d.hole_um2 == hole]
            m = d[d.cohort == "MASH"]
            c = d[d.cohort == "CONTROL"]
            print(f"  hole {hole:>9,.0f}  MASH {_wmean(m):6.3f}%  "
                  f"CCl4 {_wmean(c):6.3f}%   ({time.time()-t0:.0f}s)", flush=True)
    return pd.DataFrame(rows)


def _wmean(d: pd.DataFrame) -> float:
    """Area-weighted cohort mean: a small section must not weigh as much as a
    large one, which a mean of per-slide percentages would let it do."""
    if d.empty or d["tissue_um2"].sum() <= 0:
        return float("nan")
    return 100 * d["fat_um2"].sum() / d["tissue_um2"].sum()


def report(df: pd.DataFrame) -> str:
    out = [f"{'hole um2':>10} {'MASH':>8} {'CCl4':>8} {'ratio':>7} "
           f"{'worst CCl4':>11} {'worst ratio':>12} {'tissue mm2':>11}"]
    base = None
    for hole in HOLES:
        d = df[df.hole_um2 == hole]
        if d.empty:
            continue
        m, c = d[d.cohort == "MASH"], d[d.cohort == "CONTROL"]
        mm, cc = _wmean(m), _wmean(c)
        worst_c = c["fat_pct"].max() if not c.empty else float("nan")
        worst_m = m["fat_pct"].min() if not m.empty else float("nan")
        mm2 = d.drop_duplicates("slide")["area_mm2"].sum()
        if base is None:
            base = (mm, cc)
        out.append(f"{hole:>10,.0f} {mm:>7.3f}% {cc:>7.3f}% {mm/cc:>7.1f} "
                   f"{worst_c:>10.3f}% {worst_m/worst_c:>12.1f} {mm2:>11.1f}")
    out.append("")
    out.append("ratio is the number to judge on: removing glass from the "
               "denominator raises")
    out.append("both cohorts, so a rising MASH figure alone says nothing.")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--mash-dir", required=True)
    p.add_argument("--control-dir", required=True)
    p.add_argument("--config", action="append")
    p.add_argument("--tiles", type=int, default=40)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="outputs/holefill")
    a = p.parse_args(argv)

    cfg = Config.from_yaml(a.config or ["configs/tuned.yaml"])
    mash = sorted(Path(a.mash_dir).glob("*.svs"))
    ctrl = sorted(Path(a.control_dir).glob("*.svs"))
    print(f"{len(mash)} MASH + {len(ctrl)} control, {a.tiles} tiles each, "
          f"{len(HOLES)} settings (no extraction can be shared)")
    df = run(mash, ctrl, cfg, a.tiles, a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "per_slide.csv", index=False)
    txt = report(df)
    (out / "summary.txt").write_text(txt)
    print("\n" + txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
