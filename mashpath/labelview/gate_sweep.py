"""Can the watershed be turned on without losing the false-positive floor?

`configs/watershed.yaml` recovers the fused droplets the shape gates throw away
-- `docs/STEATOSIS_WHAT_IS_MISSED.md` puts that at ~9% of MASH tissue -- but it
sets its own acceptance test and fails it: splitting white regions in fat-free
tissue manufactures round objects out of sinusoidal space, and the CCl4 floor
rises. `configs/vessel.yaml` pushes the floor the other way. Nobody has run
them together, which is the obvious thing to try and the reason this exists.

THE ECONOMICS, which is what makes a real sweep affordable. `extract_components`
is the expensive half and depends only on the threshold, the morphology and the
watershed; the shape and lumen gates are per-component lookups inside
`classify`. So each tile is extracted exactly twice -- watershed off and on --
with the lumen evidence computed both times, and every gate combination is then
scored by `tally` for almost nothing. Fifteen variants cost the same two
extractions as one.

Judged on the three numbers `configs/watershed.yaml` itself names:

    MASH mean          must not fall
    CCl4 mean          the false-positive floor; must not rise
    worst-case ratio   weakest MASH slide over worst CCl4 slide -- the number
                       that actually decides whether a cohort can be separated

Reported area-weighted across slides, never as a mean of per-slide percentages,
so a small section cannot carry the same weight as a large one.

    .venv/bin/python -m mashpath.labelview.gate_sweep \
        --mash-dir data/R25-264_MASH_HE \
        --control-dir data/2026-04-20_CCl4_HE \
        --tiles 80 --control-slides 20 --out outputs/gate_sweep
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
from ..features.steatosis.detect import Tally, extract_components, tally

# Slides that cannot be opened. R26-122-14_HE is truncated -- its TIFF header
# points past the end of the file -- and has been since the cohort arrived.
SKIP = {"R26-122-14_HE"}


def _variants(base: FatConfig) -> dict[str, FatConfig]:
    """Gate combinations to score. Keys are stable; order is the report order.

    `vessel` here means the three lumen REJECTIONS, not the evidence: the
    evidence is always computed during extraction so that a variant can switch
    the rejection on without paying for a second pass.
    """
    ves = dict(reject_erythrocyte_fraction=0.005, lumen_min_area_um2=3000.0,
               reject_fused_to_lumen=True, reject_flooding_to_lumen=True,
               flood_drop_gray=30)
    off = dict(reject_erythrocyte_fraction=0.0, reject_fused_to_lumen=False,
               reject_flooding_to_lumen=False)

    v: dict[str, FatConfig] = {}
    v["baseline"] = replace(base, watershed=False, **off)
    v["vessel"] = replace(base, watershed=False, **ves)
    v["ws"] = replace(base, watershed=True, **off)
    v["ws+vessel"] = replace(base, watershed=True, **ves)
    # Relaxing the gates only makes sense on top of the watershed: without it
    # the gates are doing the fused-droplet rejection, and loosening them lets
    # fused pairs through at whatever inflated size they merged to.
    v["ws+vessel+circ.45"] = replace(base, watershed=True, circularity_min=0.45, **ves)
    v["ws+vessel+sol.80"] = replace(base, watershed=True, solidity_min=0.80, **ves)
    v["ws+vessel+ecc.85"] = replace(base, watershed=True, max_eccentricity=0.85, **ves)
    v["ws+vessel+circ.45+sol.80"] = replace(
        base, watershed=True, circularity_min=0.45, solidity_min=0.80, **ves)
    v["ws+vessel+all-loose"] = replace(
        base, watershed=True, circularity_min=0.45, solidity_min=0.80,
        max_eccentricity=0.85, **ves)

    # How deep a notch has to be before `h_maxima` calls it two droplets.
    # 1.5 um is the shipped value and it leaves most fused clusters intact --
    # on R25-264-1 x10752 y23040 the concave-rejected area only falls from
    # 19.1% to 13.0% of tissue when the watershed runs. These test whether a
    # shallower notch splits them without over-splitting single droplets,
    # which would show up immediately as a rising CCl4 floor.
    for d in (1.0, 0.75, 0.5, 0.25):
        v[f"ws+vessel+depth{d}"] = replace(
            base, watershed=True, watershed_min_depth_um=d, **ves)
    # Depth plus a lower floor on what is offered to the watershed at all:
    # `watershed_min_area_um2 = 0` means 2x min_area (80 um2), so a cluster of
    # two 45 um2 droplets is never even considered for splitting.
    v["ws+vessel+depth0.5+floor60"] = replace(
        base, watershed=True, watershed_min_depth_um=0.5,
        watershed_min_area_um2=60.0, **ves)

    # THE LUMEN GUARD. `floods_to_lumen` and `fused_to_lumen` judge a component
    # by its neighbourhood, which is how they reach a round vein and also how
    # they reject a round droplet that happens to sit beside confluent fat.
    # Found by looking at the gallery: on R25-264-1 x10752 y12288 an entire
    # cluster of plainly macrovesicular droplets is drawn amber, and one of the
    # rejected components is 107 um2 at circularity 0.90 / solidity 0.95 with no
    # red cells in it. See configs/lumen_guard.yaml.
    #
    # The ceiling is the open question and the reason this is a sweep rather
    # than a setting. 700 um2 came from normal hepatocyte diameter and is
    # visibly too small -- it left that whole cluster amber. `max_area_um2` is
    # 2000. Somewhere between them the guard stops rescuing droplets and starts
    # handing back the round veins vessel.yaml exists to catch, and only the
    # CCl4 floor can say where. Guard fields are consulted in `classify` only,
    # so these cost no extra extraction.
    for a in (700.0, 1000.0, 1400.0, 2000.0):
        v[f"ws+vessel+guard{int(a)}"] = replace(
            base, watershed=True, lumen_guard_circularity=0.80,
            lumen_guard_solidity=0.90, lumen_guard_max_area_um2=a, **ves)
    # BORDER-CROPPED VASCULAR SPACE. The watershed's floor cost is extremely
    # concentrated -- the top 5% of control tiles carry 88% of it -- and the
    # worst single case is a vascular space crossing a tile edge: on
    # R26-122-13_HE_83 x20992 y14336 the tile goes 0.00% -> 3.24% fat, and both
    # manufactured components have `touches_border` set and no erythrocyte
    # evidence (the red cells sit outside the white component; LIMITATIONS §14).
    # On the 60 highest-gain tiles per cohort, accepted fat in border-touching
    # components is 34.4% for CCl4 against 14.2% for MASH -- 2.4x enriched, so
    # the rule removes more floor than signal, but not by the margin that would
    # make it obvious. Hence a measured variant rather than a config change.
    v["ws+vessel+exclude_border"] = replace(
        base, watershed=True, exclude_border=True, **ves)
    # Without the watershed, to separate "border cropping is bad" from "border
    # cropping is bad ONCE THE SPLITTER HAS ACTED ON IT".
    v["vessel+exclude_border"] = replace(
        base, watershed=False, exclude_border=True, **ves)

    # Is roundness or the ceiling doing the work? Same ceiling, looser and
    # tighter shape demands, so the two axes can be told apart.
    v["ws+vessel+guard1400+circ.70"] = replace(
        base, watershed=True, lumen_guard_circularity=0.70,
        lumen_guard_solidity=0.90, lumen_guard_max_area_um2=1400.0, **ves)
    v["ws+vessel+guard1400+circ.88"] = replace(
        base, watershed=True, lumen_guard_circularity=0.88,
        lumen_guard_solidity=0.93, lumen_guard_max_area_um2=1400.0, **ves)
    return v


def _ex_key(cfg: FatConfig) -> tuple:
    """What `extract_components` actually depends on.

    Two variants sharing this key can share one extraction; anything else needs
    its own. Getting this wrong silently scores a variant against the wrong
    segmentation, so it lists the fields rather than guessing from `watershed`
    alone -- the depth sweep added three more that matter.
    """
    return (cfg.method, cfg.white_threshold, cfg.open_radius_px,
            cfg.close_radius_px, cfg.fill_holes, cfg.watershed,
            cfg.watershed_min_depth_um, cfg.watershed_min_area_um2)


def _extract_cfg(base: FatConfig, watershed: bool) -> FatConfig:
    """Extraction settings: lumen evidence always on, watershed per argument.

    The evidence flags cost one pass over the tile each and are what let every
    variant reuse this extraction, so they are never switched off here even
    when no variant under test uses them.
    """
    return replace(base, watershed=watershed,
                   reject_erythrocyte_fraction=0.005,
                   lumen_min_area_um2=3000.0,
                   reject_fused_to_lumen=True,
                   reject_flooding_to_lumen=True,
                   flood_drop_gray=30)


def run(mash: list[Path], control: list[Path], cfg: Config, tiles: int = 80,
        seed: int = 0, verbose: bool = True) -> pd.DataFrame:
    """Score every variant on every slide. One row per (slide, variant)."""
    variants = _variants(cfg.fat)
    # One extraction per distinct segmentation, not per variant. The lumen
    # evidence is computed in all of them so any variant can consult it.
    ex_cfgs: dict[tuple, FatConfig] = {}
    ex_for: dict[str, tuple] = {}
    for name, vcfg in variants.items():
        e = _extract_cfg(cfg.fat, vcfg.watershed)
        e = replace(e, watershed_min_depth_um=vcfg.watershed_min_depth_um,
                    watershed_min_area_um2=vcfg.watershed_min_area_um2)
        k = _ex_key(e)
        ex_cfgs.setdefault(k, e)
        ex_for[name] = k
    if verbose:
        print(f"  {len(ex_cfgs)} distinct segmentations for "
              f"{len(variants)} variants", flush=True)

    rows: list[dict] = []
    jobs = [("MASH", p) for p in mash] + [("CONTROL", p) for p in control]
    t0 = time.time()

    for i, (cohort, path) in enumerate(jobs):
        try:
            sl = Slide(str(path), cfg.slide)
        except Exception as exc:  # noqa: BLE001
            print(f"  SKIP {Path(path).stem}: {type(exc).__name__}: {exc}",
                  flush=True)
            continue
        um2 = sl.um2_per_pixel(0)
        tmask = detect_tissue(sl, cfg.tissue)
        cand = list(iter_tiles(sl, tmask, cfg.tiling, limit=0))
        if not cand:
            sl.close()
            continue
        if tiles and tiles < len(cand):
            cand = random.Random(seed).sample(cand, tiles)

        acc: dict[str, Tally] = {k: Tally() for k in variants}
        for t in cand:
            rgb = t.read(sl)
            tm = tmask.tile_mask(t.x, t.y, t.size, t.size)
            csets = {k: extract_components(rgb, tm, e, um2)
                     for k, e in ex_cfgs.items()}
            for name, vcfg in variants.items():
                acc[name] += tally(csets[ex_for[name]], vcfg)
        sl.close()

        for name, tl in acc.items():
            rows.append({
                "slide": sl.name, "cohort": cohort, "variant": name,
                "tiles": tl.tiles,
                "tissue_um2": tl.tissue_area_um2,
                "macro_area_um2": tl.macro_area_um2,
                "macro_pct": 100 * tl.macro_fraction,
                "macro_count": tl.macro_count,
            })
        if verbose:
            b = acc["baseline"]
            w = acc["ws+vessel"]
            el = time.time() - t0
            print(f"  [{i+1}/{len(jobs)}] {sl.name:20s} {cohort:8s} "
                  f"base {100*b.macro_fraction:6.3f}%  ws+vessel "
                  f"{100*w.macro_fraction:6.3f}%   ({el:.0f}s)", flush=True)

    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    """Cohort totals per variant, area-weighted, plus the separation numbers."""
    out = []
    for name, g in df.groupby("variant", sort=False):
        m = g[g.cohort == "MASH"]
        c = g[g.cohort == "CONTROL"]
        if not len(m) or not len(c):
            continue
        m_pct = 100 * m.macro_area_um2.sum() / m.tissue_um2.sum()
        c_pct = 100 * c.macro_area_um2.sum() / c.tissue_um2.sum()
        # Per-slide values for the worst case, which is what a cohort
        # separation actually rests on: the weakest positive against the
        # noisiest negative, not two averages.
        m_worst = m.macro_pct.min()
        c_worst = c.macro_pct.max()
        out.append({
            "variant": name,
            "MASH_mean_pct": round(m_pct, 3),
            "CCl4_mean_pct": round(c_pct, 3),
            "mean_ratio": round(m_pct / c_pct, 1) if c_pct else np.inf,
            "MASH_worst_pct": round(m_worst, 3),
            "CCl4_worst_pct": round(c_worst, 3),
            "worst_ratio": round(m_worst / c_worst, 1) if c_worst else np.inf,
            "MASH_n": len(m), "CCl4_n": len(c),
        })
    s = pd.DataFrame(out)
    base = s[s.variant == "baseline"]
    if len(base):
        b = base.iloc[0]
        s["d_MASH_pp"] = (s.MASH_mean_pct - b.MASH_mean_pct).round(3)
        s["d_CCl4_pp"] = (s.CCl4_mean_pct - b.CCl4_mean_pct).round(3)
    return s


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--mash-dir", required=True)
    p.add_argument("--control-dir", required=True)
    p.add_argument("--config", action="append", default=None)
    p.add_argument("--tiles", type=int, default=80)
    p.add_argument("--control-slides", type=int, default=0,
                   help="cap the control cohort (0 = all)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="outputs/gate_sweep")
    a = p.parse_args(argv)

    cfg = Config.from_yaml(a.config or ["configs/tuned.yaml"])
    keep = lambda ps: sorted(x for x in ps if x.stem not in SKIP)  # noqa: E731
    mash = keep(Path(a.mash_dir).glob("*.svs"))
    ctrl = keep(Path(a.control_dir).glob("*.svs"))
    if a.control_slides and a.control_slides < len(ctrl):
        ctrl = random.Random(a.seed).sample(ctrl, a.control_slides)
        ctrl.sort()

    print(f"{len(mash)} MASH + {len(ctrl)} control slides, "
          f"{a.tiles} tiles each, {len(_variants(cfg.fat))} variants",
          flush=True)

    df = run(mash, ctrl, cfg, a.tiles, a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "per_slide.csv", index=False)

    s = summarise(df)
    s.to_csv(out / "summary.csv", index=False)
    txt = s.to_string(index=False)
    (out / "summary.txt").write_text(txt)
    print("\n" + txt)
    print(f"\n-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
