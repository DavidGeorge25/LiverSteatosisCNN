"""Macrovesicular steatosis split into large-droplet and small-droplet.

The pathology this is grounded in (docs/STEATOSIS_SUBTYPES.md §1):

  * **Large-droplet macrovesicular (Ld-MaS)** -- one vacuole larger than about
    half the hepatocyte, which pushes the nucleus to the cell's edge.
  * **Small-droplet macrovesicular (Sd-MaS)** -- discrete vacuoles smaller
    than half the cell, which leave the nucleus where it was.
  * **Microvesicular** -- sub-micron droplets that make the cytoplasm foamy
    around a central nucleus. Not resolvable as objects at 0.5 um/px and not
    handled here at all; see the doc, §5.

The detector already finds Ld and Sd droplets: both are discrete white round
objects of 40-2,000 um2 (7-50 um across), and both land in its MACRO class.
What it never did was say which is which. This module does that per droplet,
from the droplet's **equivalent diameter relative to the hepatocyte's**:

    Ld  iff  diameter_um >= large_fraction_of_cell * hepatocyte_diameter_um

with a mouse hepatocyte of 23.5 um (measured on this cohort by the ballooning
segmentation at upscale 2: median territory 433 um2, 23.5 um across --
`features/ballooning/config.py`) and the "half the cell" read on diameter,
which puts the default cut at **12 um** (113 um2). The cut is a parameter,
not a finding: every result that uses it is re-derived at 8-20 um from the
diameter histogram this module records, and the nuclear-displacement test
(`rim_nuclei`) is what checks the cut against the criterion it stands in for.

Two deliberate choices:

* **Diameter, not area, carries the cut** -- pathologists judge "half the
  cell" by eye on a section, i.e. on a linear extent. The alternative reading
  (half the cell's *area*) gives 16.6 um and is inside the sensitivity band.
* **The split adds classes, it changes no existing number.** `split_droplets`
  re-labels MACRO droplets as MACRO_LARGE / MACRO_SMALL; MICRO droplets (the
  misnamed 3-40 um2 band, LIMITATIONS.md §9) pass through untouched, and the
  two new classes partition MACRO exactly, so macro area is conserved.

Zonation per subtype rides on `core.zonation` unchanged: `tally_tile` already
keys its accounting on `Droplet.klass`, so feeding it re-labelled droplets
gives per-subtype zone fractions and axis profiles for free. What this module
adds is a **diameter x axis-bin histogram** per slide (`SizeAxisTally`),
recorded for the real zone map and for the same map rotated 180 deg against
the tissue (the null of docs/STEATOSIS_ZONATION.md §3). With it, the core-bin
ratio of any subtype under any cut is a sum over a stored array, so the
sensitivity analysis needs no second pass over the slides.

Run on a cohort (CPU, no GPU; see docs/CLUSTER.md for Fir):

    python -m mashpath.features.steatosis.subtype survey \\
        --group NAME=DIR [--group ...] \\
        --config configs/tuned.yaml --config configs/vessel.yaml \\
        --config configs/zonation.yaml --tiles 150 --workers 8 \\
        --out outputs/subtypes/survey_TAG
"""

from __future__ import annotations

import argparse
import json
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import yaml

from .detect import MACRO, MICRO, Droplet

MACRO_LARGE = "macro_large"
MACRO_SMALL = "macro_small"
SUBTYPES = (MACRO_LARGE, MACRO_SMALL)

# Lower edges, in um, of the diameter bins the histogram records for MACRO
# droplets. The first edge is the detector's macro floor (40 um2 -> 7.14 um);
# the last bin is open. Integer edges from 8 to 18 so a cut anywhere in the
# plausible band falls exactly on an edge.
DIAMETER_EDGES_UM: tuple[float, ...] = (
    7.14, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0,
    20.0, 22.0, 25.0, 30.0, 40.0,
)
N_AXIS = 10           # matches core.zonation.N_BINS
OFF_AXIS = N_AXIS     # extra column: tissue/fat not placed on the axis

# Core-bin ratio as docs/STEATOSIS_ZONATION.md §3b recommends: mean density in
# bins 5-7 (central half of the core) over bins 2-4 (portal half), which keeps
# the vessel-wall bins 0-1 and 8-9 out of it.
CORE_PORTAL_BINS = (2, 3, 4)
CORE_CENTRAL_BINS = (5, 6, 7)


@dataclass
class SubtypeConfig:
    """The `subtype:` block of configs/subtype.yaml.

    NOT a MashConfig section -- MashConfig rejects unknown keys and this module
    owns no part of it -- so it is loaded by `load_subtype_config` on its own.
    """

    # Median hepatocyte diameter, um. 23.5 measured on R25-264-1 by the
    # ballooning watershed at upscale 2; the textbook mouse range is 20-30.
    hepatocyte_diameter_um: float = 23.5
    # "Larger than half the cell", read on diameter.
    large_fraction_of_cell: float = 0.5
    # Explicit cut in um; when > 0 it overrides the two fields above.
    large_diameter_um: float = 0.0

    # --- nuclear displacement test (`rim_nuclei`) -------------------------
    # A nucleus "touches" a droplet when its mask comes within this of the
    # droplet's edge.
    rim_contact_um: float = 1.5
    # ...and reads as displaced/compressed when it is flattened (minor/major
    # at most this) with its long axis along the droplet's rim (the angle
    # between its major axis and the droplet->nucleus radius at least this).
    flat_axis_ratio_max: float = 0.6
    tangent_angle_min_deg: float = 60.0
    # Hepatocyte-sized nuclei only: endothelial and Kupffer nuclei are flat
    # by nature, so they are excluded by size before the shape test.
    min_nucleus_area_um2: float = 18.0
    max_nucleus_area_um2: float = 120.0

    def cut_um(self) -> float:
        if self.large_diameter_um > 0:
            return float(self.large_diameter_um)
        return float(self.large_fraction_of_cell * self.hepatocyte_diameter_um)


def load_subtype_config(path: str | Path | None) -> SubtypeConfig:
    cfg = SubtypeConfig()
    if path is None:
        return cfg
    with open(path) as fh:
        data = (yaml.safe_load(fh) or {}).get("subtype", {}) or {}
    valid = {f for f in asdict(cfg)}
    for k, v in data.items():
        if k not in valid:
            raise KeyError(f"unknown subtype key {k!r}; valid: {sorted(valid)}")
        setattr(cfg, k, v)
    return cfg


# --------------------------------------------------------------------------
# per-droplet classification
# --------------------------------------------------------------------------


def subtype_of(diameter_um: float, cut_um: float) -> str:
    """MACRO_LARGE at or above the cut, MACRO_SMALL below it."""
    return MACRO_LARGE if diameter_um >= cut_um else MACRO_SMALL


def split_droplets(droplets: Iterable[Droplet], cut_um: float) -> list[Droplet]:
    """Re-label MACRO droplets by subtype. Everything else passes through.

    The two subtypes partition MACRO, so the sum of their areas equals the
    MACRO area of the input exactly -- the property that keeps every existing
    macro number unchanged by turning this on.
    """
    out = []
    for d in droplets:
        if d.klass == MACRO:
            d = replace(d, klass=subtype_of(d.equivalent_diameter_um, cut_um))
        out.append(d)
    return out


def diameter_bin(diameter_um: float | np.ndarray) -> np.ndarray:
    """Index into DIAMETER_EDGES_UM. Values under the first edge go to bin 0:
    a MACRO droplet at exactly 40 um2 has a pixel-quantised diameter a hair
    either side of 7.14, and it is still a macro droplet."""
    e = np.asarray(DIAMETER_EDGES_UM)
    b = np.searchsorted(e, np.asarray(diameter_um, float), side="right") - 1
    return np.clip(b, 0, len(e) - 1)


def cut_index(cut_um: float) -> int:
    """First diameter bin counted as LARGE for a cut. Exact when the cut is an
    edge; otherwise the nearest edge, and `cut_is_exact` says so."""
    e = np.asarray(DIAMETER_EDGES_UM)
    return int(np.argmin(np.abs(e - cut_um)))


def cut_is_exact(cut_um: float) -> bool:
    e = np.asarray(DIAMETER_EDGES_UM)
    return bool(np.min(np.abs(e - cut_um)) < 1e-6)


# --------------------------------------------------------------------------
# diameter x axis accounting
# --------------------------------------------------------------------------


@dataclass
class SizeAxisTally:
    """Fat area and count per (diameter bin, axis bin), tissue per axis bin.

    Column OFF_AXIS holds tissue and fat that the zone map did not place on
    the porto-central axis, so row sums are whole-sample totals and the
    slide's overall Ld / Sd fractions come out of the same array.
    """

    tissue: np.ndarray = field(default_factory=lambda: np.zeros(N_AXIS + 1))
    area: np.ndarray = field(
        default_factory=lambda: np.zeros((len(DIAMETER_EDGES_UM), N_AXIS + 1)))
    count: np.ndarray = field(
        default_factory=lambda: np.zeros((len(DIAMETER_EDGES_UM), N_AXIS + 1)))
    micro_area: np.ndarray = field(default_factory=lambda: np.zeros(N_AXIS + 1))

    def __iadd__(self, other: "SizeAxisTally") -> "SizeAxisTally":
        self.tissue += other.tissue
        self.area += other.area
        self.count += other.count
        self.micro_area += other.micro_area
        return self


def _bin_col(b: int) -> int:
    return OFF_AXIS if b >= N_AXIS else int(b)


def tally_size_axis(bins_px: np.ndarray, tissue_px: np.ndarray, droplets,
                    um2_per_px: float, own=None) -> SizeAxisTally:
    """One tile. `bins_px` is `ZoneMap.tile_bins` for the tile (NO_BIN where
    off the axis); droplet centroids are tile-local pixels. Honours `own` like
    `core.zonation.tally_tile`, so numerator and denominator cover one box."""
    st = SizeAxisTally()
    t = tissue_px
    if own is not None:
        x0, y0, x1, y1 = own
        t = np.zeros_like(tissue_px)
        t[y0:y1, x0:x1] = tissue_px[y0:y1, x0:x1]
    b = bins_px[t]
    ks, ns = np.unique(np.minimum(b, N_AXIS), return_counts=True)
    for k, n in zip(ks, ns):
        st.tissue[int(k)] += n * um2_per_px
    h, w = bins_px.shape
    for d in droplets:
        cx = min(max(int(d.centroid_x), 0), w - 1)
        cy = min(max(int(d.centroid_y), 0), h - 1)
        col = _bin_col(int(bins_px[cy, cx]))
        if d.klass == MICRO:
            st.micro_area[col] += d.area_um2
            continue
        r = int(diameter_bin(d.equivalent_diameter_um))
        st.area[r, col] += d.area_um2
        st.count[r, col] += 1
    return st


def profile(area: np.ndarray, tissue: np.ndarray, rows: slice | np.ndarray) -> np.ndarray:
    """Fat fraction per axis bin (0..N_AXIS-1) for the selected diameter rows.
    NaN where a bin holds no tissue."""
    num = np.asarray(area)[rows].sum(axis=0)[:N_AXIS]
    den = np.asarray(tissue)[:N_AXIS]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)


def core_ratio(prof: np.ndarray) -> float:
    """Mean fat density in bins 5-7 over bins 2-4 (central over portal core).
    NaN when the portal core holds no fat or any core bin no tissue."""
    p = np.asarray(prof, float)
    a = p[list(CORE_CENTRAL_BINS)]
    b = p[list(CORE_PORTAL_BINS)]
    if np.isnan(a).any() or np.isnan(b).any() or b.mean() <= 0:
        return float("nan")
    return float(a.mean() / b.mean())


def subtype_rows(cut_um: float) -> tuple[np.ndarray, np.ndarray]:
    """Boolean row masks (large, small) over the diameter bins for a cut."""
    k = cut_index(cut_um)
    idx = np.arange(len(DIAMETER_EDGES_UM))
    return idx >= k, idx < k


# --------------------------------------------------------------------------
# nuclear displacement: the criterion the diameter cut stands in for
# --------------------------------------------------------------------------


@dataclass
class RimNucleus:
    nucleus_id: int
    area_um2: float
    axis_ratio: float     # minor / major
    tangent_deg: float    # angle between nucleus major axis and the radius; 90 = along the rim
    displaced: bool       # flattened AND lying along the rim


def rim_nuclei(droplet_mask: np.ndarray, nuclei: np.ndarray, um_per_px: float,
               cfg: SubtypeConfig) -> list[RimNucleus]:
    """Hepatocyte-sized nuclei touching one droplet, with a displacement call.

    `droplet_mask` is a boolean image of one droplet; `nuclei` an int label
    image (StarDist instances) on the same grid. A nucleus a large droplet has
    pushed aside is pressed against the droplet as a crescent: flattened, its
    long axis following the rim. A nucleus that merely sits next to a small
    vacuole keeps its round shape. That shape is the measurable form of
    "displaces the nucleus", and endothelial and Kupffer nuclei -- flat by
    nature and lining every sinusoid -- are kept out by the size window.
    """
    import cv2

    r_px = max(1, int(round(cfg.rim_contact_um / um_per_px)))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_px + 1, 2 * r_px + 1))
    ring = cv2.dilate(droplet_mask.astype(np.uint8), k).astype(bool)
    ids = np.unique(nuclei[ring & ~droplet_mask])
    ids = ids[ids > 0]
    if ids.size == 0:
        return []
    ys, xs = np.nonzero(droplet_mask)
    dcy, dcx = ys.mean(), xs.mean()
    um2 = um_per_px ** 2
    out = []
    for nid in ids:
        py, px = np.nonzero(nuclei == nid)
        a = py.size * um2
        if not cfg.min_nucleus_area_um2 <= a <= cfg.max_nucleus_area_um2:
            continue
        # Principal axes from the pixel covariance -- convention-free, unlike
        # regionprops' `orientation`, whose sign depends on the axis order.
        ny, nx = py.mean(), px.mean()
        cov = np.cov(np.vstack([py - ny, px - nx])) if py.size > 2 else np.eye(2)
        evals, evecs = np.linalg.eigh(cov)
        ratio = float(np.sqrt(max(evals[0], 0) / max(evals[1], 1e-9)))
        my, mx = evecs[:, 1]
        ry, rx = ny - dcy, nx - dcx
        cosang = abs(my * ry + mx * rx) / max(np.hypot(ry, rx), 1e-9)
        ang = float(np.degrees(np.arccos(min(1.0, cosang))))
        disp = ratio <= cfg.flat_axis_ratio_max and ang >= cfg.tangent_angle_min_deg
        out.append(RimNucleus(int(nid), float(a), ratio, ang, bool(disp)))
    return out


# --------------------------------------------------------------------------
# survey: per-slide diameter x axis histograms, real and null zone maps
# --------------------------------------------------------------------------


def survey_slide(path: str | Path, cfg, n_tiles: int, seed: int,
                 cut_um: float) -> dict[str, Any]:
    """Random-tile survey of one slide, mirroring `survey.survey_slide` (same
    tiles, same seed derivation, same ownership) but keeping the size x axis
    histogram per droplet. Returns a dict with a flat `row` and the arrays."""
    from ...core.slide import Slide
    from ...core.tissue import detect_tissue
    from ...core.zonation import ZoneMap, zone_map
    from .detect import build_result, extract_components
    from .survey import _slide_seed, sample_tiles

    path = Path(path)
    row: dict[str, Any] = {"slide": path.stem}
    out: dict[str, Any] = {"row": row}
    t0 = time.time()
    slide = None
    try:
        slide = Slide(str(path), cfg.slide)
        tissue = detect_tissue(slide, cfg.tissue)
        tiles, n_cand = sample_tiles(slide, tissue, cfg.tiling, n_tiles,
                                     _slide_seed(path.stem, seed))
        if not tiles:
            row["error"] = "no tiles passed the tissue fraction threshold"
            return out
        um2_px = slide.um2_per_pixel(cfg.tiling.level)
        zmap = zone_map(slide, tissue, cfg.zonation)
        # The null: the same map rotated 180 deg against the tissue. Same
        # vessel counts, same axis distribution, anatomy scrambled.
        null = ZoneMap(zmap.zones[::-1, ::-1].copy(), zmap.axis[::-1, ::-1].copy(),
                       zmap.cell_px)
        real, rot = SizeAxisTally(), SizeAxisTally()
        halves = (SizeAxisTally(), SizeAxisTally())
        for i, tile in enumerate(tiles):
            rgb = tile.read(slide, cfg.tiling.level)
            tmask = tissue.tile_mask(tile.x, tile.y, tile.size, tile.size)
            cset = extract_components(rgb, tmask, cfg.fat, um2_px, own=tile.own)
            res = build_result(cset, cfg.fat)
            b = zmap.tile_bins(tile.x, tile.y, tile.size, tile.size)
            st = tally_size_axis(b, tmask, res.droplets, um2_px, own=tile.own)
            real += st
            halves[i % 2].__iadd__(st)
            bn = null.tile_bins(tile.x, tile.y, tile.size, tile.size)
            rot += tally_size_axis(bn, tmask, res.droplets, um2_px, own=tile.own)

        tis = real.tissue.sum()
        large, small = subtype_rows(cut_um)
        row.update(
            cand_tiles=n_cand, sampled=len(tiles),
            sampled_tissue_mm2=tis / 1e6,
            macro_pct=real.area.sum() / tis * 100 if tis else 0.0,
            ld_pct=real.area[large].sum() / tis * 100 if tis else 0.0,
            sd_pct=real.area[small].sum() / tis * 100 if tis else 0.0,
            micro_band_pct=real.micro_area.sum() / tis * 100 if tis else 0.0,
            macro_n=int(real.count.sum()),
            ld_n=int(real.count[large].sum()),
            sd_n=int(real.count[small].sum()),
            portal_n=zmap.count("portal"), central_n=zmap.count("central"),
            zoned_two_sided=zmap.two_sided_share, zoned_one_sided=zmap.one_sided_share,
            on_axis_share=real.tissue[:N_AXIS].sum() / tis if tis else 0.0,
            lobule_length_um=zmap.lobule_length_um,
            zonation_note=zmap.note, cut_um=cut_um,
            seconds=time.time() - t0,
        )
        for name, st in (("real", real), ("null", rot),
                         ("half_a", halves[0]), ("half_b", halves[1])):
            out[f"{name}_tissue"] = st.tissue
            out[f"{name}_area"] = st.area
            out[f"{name}_count"] = st.count
            out[f"{name}_micro"] = st.micro_area
        return out
    except Exception as exc:  # one bad slide must not kill the cohort
        row["error"] = f"{type(exc).__name__}: {exc}"
        return out
    finally:
        if slide is not None:
            slide.close()


def _worker(args):
    path, cfg_dict, n_tiles, seed, group, cut_um = args
    from ...config import MashConfig

    res = survey_slide(path, MashConfig.from_dict(cfg_dict), n_tiles, seed, cut_um)
    res["row"]["group"] = group
    return res


ARRAY_KEYS = tuple(f"{n}_{k}" for n in ("real", "null", "half_a", "half_b")
                   for k in ("tissue", "area", "count", "micro"))


def run_survey(groups: dict[str, Sequence[Path]], cfg, n_tiles: int, out: Path,
               cut_um: float, seed: int = 0, workers: int = 1) -> None:
    """Write `<out>.csv` (one row per slide) and `<out>.npz` (stacked arrays,
    slide order = CSV order)."""
    import pandas as pd

    jobs = [(str(p), cfg.to_dict(), n_tiles, seed, g, cut_um)
            for g, ps in groups.items() for p in ps]
    results = []
    t0 = time.time()
    if workers <= 1:
        for i, j in enumerate(jobs, 1):
            results.append(_worker(j))
            print(f"  [{i}/{len(jobs)}] {Path(j[0]).stem}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(_worker, j): j for j in jobs}
            for i, f in enumerate(as_completed(futs), 1):
                results.append(f.result())
                print(f"  [{i}/{len(jobs)}] {Path(futs[f][0]).stem}", flush=True)
    print(f"  subtype survey done in {time.time() - t0:.0f}s ({workers} workers)")
    results.sort(key=lambda r: (r["row"].get("group", ""), r["row"]["slide"]))
    df = pd.DataFrame([r["row"] for r in results])
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out.with_suffix(".csv"), index=False)
    nd = len(DIAMETER_EDGES_UM)
    shapes = {"tissue": (N_AXIS + 1,), "area": (nd, N_AXIS + 1),
              "count": (nd, N_AXIS + 1), "micro": (N_AXIS + 1,)}
    arrays = {}
    for key in ARRAY_KEYS:
        shp = shapes[key.rsplit("_", 1)[1]]
        arrays[key] = np.stack([r.get(key, np.full(shp, np.nan)) for r in results])
    np.savez_compressed(out.with_suffix(".npz"), slides=df["slide"].to_numpy(str),
                        groups=df["group"].to_numpy(str),
                        diameter_edges_um=np.asarray(DIAMETER_EDGES_UM), **arrays)
    print(f"  -> {out.with_suffix('.csv')}  {out.with_suffix('.npz')}")


def load_survey(path: str | Path):
    """(DataFrame, dict of arrays) for a survey written by `run_survey`."""
    import pandas as pd

    path = Path(path)
    df = pd.read_csv(path.with_suffix(".csv"))
    z = np.load(path.with_suffix(".npz"), allow_pickle=False)
    arrs = {k: z[k] for k in z.files}
    assert list(arrs["slides"]) == list(df["slide"].astype(str)), "csv/npz order"
    return df, arrs


def slide_core_ratios(arrs: dict, cut_um: float, which: str = "real") -> dict[str, np.ndarray]:
    """Per-slide core ratio for macro, Ld and Sd under one cut."""
    large, small = subtype_rows(cut_um)
    T, A = arrs[f"{which}_tissue"], arrs[f"{which}_area"]
    out = {k: np.full(len(T), np.nan) for k in ("macro", "ld", "sd")}
    for i in range(len(T)):
        out["macro"][i] = core_ratio(profile(A[i], T[i], slice(None)))
        out["ld"][i] = core_ratio(profile(A[i], T[i], large))
        out["sd"][i] = core_ratio(profile(A[i], T[i], small))
    return out


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def _parse_groups(specs: list[str], pattern: str) -> dict[str, list[Path]]:
    groups: dict[str, list[Path]] = {}
    for s in specs:
        name, _, d = s.partition("=")
        groups[name] = sorted(Path(d).glob(pattern))
    return groups


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="mashpath.features.steatosis.subtype")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("survey", help="per-slide diameter x axis histograms")
    s.add_argument("--group", action="append", required=True, help="NAME=DIR")
    s.add_argument("--pattern", default="*.svs")
    s.add_argument("--config", action="append", required=True)
    s.add_argument("--subtype-config", default=None)
    s.add_argument("--tiles", type=int, default=150)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--workers", type=int, default=1)
    s.add_argument("--limit-slides", type=int, default=0)
    s.add_argument("--out", required=True, help="path stem; .csv and .npz are written")
    a = ap.parse_args(argv)

    from ...config import MashConfig

    cfg = MashConfig.from_yaml(a.config)
    cfg.zonation.enabled = True
    if cfg.fat.micro_max_area_um2 != cfg.fat.min_area_um2:  # the CLI invariant
        cfg.fat.micro_max_area_um2 = cfg.fat.min_area_um2
    scfg = load_subtype_config(a.subtype_config)
    groups = _parse_groups(a.group, a.pattern)
    if a.limit_slides:
        groups = {g: ps[: a.limit_slides] for g, ps in groups.items()}
    n = sum(len(v) for v in groups.values())
    print(f"subtype survey: {n} slides, {len(groups)} groups, cut {scfg.cut_um():.2f} um, "
          f"{a.tiles} tiles/slide; configs {a.config}")
    meta = {"configs": a.config, "subtype": asdict(scfg), "tiles": a.tiles,
            "seed": a.seed, "groups": {g: [p.name for p in v] for g, v in groups.items()}}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out + ".meta.json").write_text(json.dumps(meta, indent=1))
    run_survey(groups, cfg, a.tiles, Path(a.out), scfg.cut_um(), a.seed, a.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
