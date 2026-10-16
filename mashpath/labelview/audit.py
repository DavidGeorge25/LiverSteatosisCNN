"""Quantify what the pseudo-label leaves out, and whether it looks like fat.

The gallery shows you that material is being discarded. This answers the next
question: how much, and is it real. Both are needed, because the two are
uncorrelated -- the amber vessel layer is visually enormous and quantitatively
negligible, while the grey shape layer is visually unremarkable and is the
actual problem.

THE TEST IS THE NEGATIVE CONTROL, NOT THE EYE. For every layer this reports
area as a fraction of tissue in a steatotic cohort and in a fibrosis cohort with
no steatosis. A layer that is real fat must be far more common in MASH; a layer
that is vessel must be more common in CCl4, since CCl4 slides are mostly vessel
and scar. The ratio settles in one number an argument that screenshots cannot.

Writes two CSVs -- one row per component, one row per tile -- so any further
question can be asked without re-reading the slides, which is the expensive
part.

    .venv/bin/python -m mashpath.labelview.audit \
        --mash data/R25-264_MASH_HE/R25-264-1.svs \
        --mash data/R25-264_MASH_HE/R25-264-11.svs \
        --control data/2026-04-20_CCl4_HE/R26-122-10_HE_79.svs \
        --config configs/tuned.yaml --config configs/vessel.yaml \
        --tiles 120 --out outputs/label_audit
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import MashConfig as Config
from ..core.slide import Slide
from ..core.tiling import iter_tiles
from ..core.tissue import detect_tissue
from ..features.steatosis.detect import classify, extract_components
from .export import _categorise, _vascular


def collect(slides: dict[str, list[str]], cfg: Config, tiles: int = 120,
            seed: int = 0, verbose: bool = True
            ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One row per component and one per tile, over every named slide."""
    comp: list[dict] = []
    tile_rows: list[dict] = []

    for cohort, paths in slides.items():
        for path in paths:
            sl = Slide(str(path), cfg.slide)
            um2 = sl.um2_per_pixel(0)
            tmask = detect_tissue(sl, cfg.tissue)
            cand = list(iter_tiles(sl, tmask, cfg.tiling, limit=0))
            if tiles and tiles < len(cand):
                cand = random.Random(seed).sample(cand, tiles)

            for t in cand:
                rgb = t.read(sl)
                tm = tmask.tile_mask(t.x, t.y, t.size, t.size)
                cs = extract_components(rgb, tm, cfg.fat, um2)
                tid = f"{sl.name}:{t.x}:{t.y}"
                tile_rows.append({"slide": sl.name, "cohort": cohort,
                                  "tile": tid, "tissue": cs.tissue_area_um2})
                for c in cs.components:
                    k, r = classify(c, cfg.fat)
                    comp.append({
                        "slide": sl.name, "cohort": cohort, "tile": tid,
                        "area": c.area_um2, "circ": c.circularity,
                        "sol": c.solidity, "ecc": c.eccentricity,
                        "reason": k or r,
                        "layer": _categorise(c, k, r, cfg.fat),
                        "vascular": _vascular(c, cfg.fat),
                        "ery": c.erythrocyte_fraction,
                        "fused": c.fused_to_lumen, "flood": c.floods_to_lumen,
                        "too_large": c.area_um2 > cfg.fat.max_area_um2,
                    })
            sl.close()
            if verbose:
                print(f"  {sl.name} ({cohort}): {len(cand)} tiles", flush=True)

    return pd.DataFrame(comp), pd.DataFrame(tile_rows)


def report(comp: pd.DataFrame, tiles: pd.DataFrame) -> str:
    """The tables that decide whether a discarded layer is fat."""
    tis = tiles.groupby("cohort")["tissue"].sum()
    out: list[str] = []

    area = comp.groupby(["cohort", "layer"])["area"].sum().unstack(fill_value=0)
    pct = (100 * area.div(tis, axis=0)).round(3)
    out.append("LAYER AREA, % of tissue\n" + pct.to_string())

    # The ratio is the verdict: real fat is many times more common in the
    # steatotic cohort; a vessel layer is more common in the control, which
    # reads as a ratio below 1 and is the signature to look for.
    if len(pct.index) >= 2:
        hi, lo = pct.index[1], pct.index[0]
        ratio = (pct.loc[hi] / pct.loc[lo].replace(0, np.nan)).round(2)
        out.append(f"\nRATIO {hi} : {lo}\n" + ratio.to_string())

    v = comp[comp.layer == "vessel"].copy()
    if len(v):
        def why(r):
            if r.ery >= 0.005:
                return "erythrocytes"
            if r.too_large:
                return "too_large"
            if r.fused:
                return "fused_to_lumen"
            if r.flood:
                return "floods_to_lumen"
            return "unknown"
        v["why"] = v.apply(why, axis=1)
        w = v.groupby(["cohort", "why"])["area"].sum().unstack(fill_value=0)
        out.append("\nAMBER DECOMPOSED, % of tissue\n"
                   + (100 * w.div(tis, axis=0)).round(3).to_string())

        # How much of the amber could actually be confluent fat: round, convex,
        # and free of red cells. If this is small, the vessel layer is not
        # hiding the missing fat and the search moves elsewhere.
        lines = []
        for co, g in v.groupby("cohort"):
            fl = g[(g.circ >= 0.55) & (g.sol >= 0.85)
                   & (g.ecc <= 0.80) & (g.ery < 0.005)]
            lines.append(f"  {co}: amber {100*g.area.sum()/tis[co]:.3f}% | "
                         f"fat-like {100*fl.area.sum()/tis[co]:.3f}% "
                         f"({100*fl.area.sum()/max(g.area.sum(),1):.0f}% of amber)")
        out.append("\nAMBER THAT COULD BE CONFLUENT FAT\n" + "\n".join(lines))

    # Does the discarded area scale with severity? A constant loss distorts
    # ratios between animals; a proportional one does not.
    per = comp.groupby(["tile", "layer"])["area"].sum().unstack(fill_value=0)
    per = per.join(tiles.set_index("tile")[["tissue", "cohort"]])
    per = per[per.tissue > 0]
    for col in ("macro", "shape"):
        if col not in per:
            per[col] = 0.0
    per["label_pct"] = 100 * per["macro"] / per.tissue
    per["grey_pct"] = 100 * per["shape"] / per.tissue
    # Named explicitly, not taken from row order: `iloc[-1]` silently selected
    # the CONTROL cohort here, and a severity table computed on fat-free tissue
    # is meaningless -- every tile sits in the first bin.
    top = per[per.cohort == "MASH"]
    if len(top) > 10:
        b = pd.cut(top.label_pct, [0, 5, 10, 15, 20, 25, 100], right=False)
        g = top.groupby(b, observed=True).agg(
            n=("label_pct", "size"), label=("label_pct", "mean"),
            grey=("grey_pct", "mean"))
        g["grey_share_%"] = (100 * g.grey / (g.label + g.grey)).round(1)
        out.append(f"\nGREY vs SEVERITY ({top.cohort.iloc[0]})\n"
                   + g.round(2).to_string()
                   + f"\n  Spearman(label, grey) = "
                     f"{top.label_pct.corr(top.grey_pct, method='spearman'):.3f}")

    rows = []
    for s, g in comp.groupby("slide"):
        st = tiles[tiles.slide == s].tissue.sum()
        mac = 100 * g[g.layer == "macro"].area.sum() / st
        grey = 100 * g[g.layer == "shape"].area.sum() / st
        rows.append({"slide": s, "label_%": round(mac, 2),
                     "label+grey_%": round(mac + grey, 2),
                     "grey/label": round(grey / mac, 2) if mac else np.nan})
    out.append("\nPER SLIDE\n" + pd.DataFrame(rows).to_string(index=False))
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--control", action="append", default=[],
                   help="fat-free cohort (CCl4); repeatable")
    p.add_argument("--mash", action="append", default=[],
                   help="steatotic cohort; repeatable")
    p.add_argument("--config", action="append", default=None)
    p.add_argument("--tiles", type=int, default=120)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="outputs/label_audit")
    a = p.parse_args(argv)
    if not a.mash:
        p.error("at least one --mash slide is required")

    cfg = Config.from_yaml(a.config or ["configs/tuned.yaml"])
    # Control first so it sorts below MASH and the ratio reads MASH:control.
    slides = {}
    if a.control:
        slides["CONTROL"] = a.control
    slides["MASH"] = a.mash

    comp, tiles = collect(slides, cfg, a.tiles, a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    comp.to_csv(out / "components.csv", index=False)
    tiles.to_csv(out / "tiles.csv", index=False)

    txt = report(comp, tiles)
    (out / "report.txt").write_text(txt)
    print("\n" + txt)
    print(f"\n-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
