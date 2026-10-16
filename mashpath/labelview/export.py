"""Export tiles and every detector decision on them as toggleable layers.

One row of the output is one tile. For each, the H&E is written once as a JPEG
and every category of component is written as an RGBA PNG whose alpha *is* the
mask -- so the page can stack them with CSS and the toggles cost nothing at
view time.

WHY LAYERS AND NOT A BAKED OVERLAY. The interesting question about a
pseudo-label is almost never "where is the fat" -- that is obvious from the
H&E. It is "why is this obviously-white blob not red", and the answer is always
one of a small number of named rejections. Baking the accepted mask into the
image throws that away. Keeping each rejection class as its own layer turns
`rej_low_circularity: 32` from a number in a CSV into something you can point
at on a slide.

Categories are assigned by re-running `classify()` per component rather than
re-deriving any rule here, so this page cannot drift from what the pipeline
actually did:

    macro     accepted -> this IS the exported pseudo-label
    small     3-40 um2 white objects; measured, not exported (see LAYERS --
              this is NOT microvesicular steatosis and is not labelled as such)
    vessel    vascular space: see below
    ragged    rejected on circularity
    notched   rejected on solidity   -- fused droplets live here
    elongated rejected on eccentricity
    size      rejected as too small

The three shape gates are separate layers rather than one grey blanket because
they fail for different reasons and have different remedies; `group: "shape"`
in the manifest lets the page still show their total.

THE VASCULAR LAYERS ARE SPLIT THREE WAYS, and the history is worth keeping
because the first design was wrong in an instructive way.

Originally this was one amber "Vessel / lumen" layer keyed on the *evidence* —
any component with red cells in it, fused to or flooding into a lumen, or too
large to be a droplet. The stated reason was that `classify()` runs the shape
gates before the lumen gates, so a big obvious vein is attributed to
`too_large` or `low_circularity` and never reaches the lumen branch; keying on
the winning reason would draw an empty vessel overlay on a tile that is mostly
vessel, which reads as "the detector sees no vessels here".

That reasoning is sound about big veins and wrong about everything else. It
made one layer out of three mechanisms, so a reader judging whether
`configs/vessel.yaml` works was looking at work done by the size band and the
shape gates. On R25-264-1 x10752 y12288, of 15.02% amber, 4.77% was
`low_circularity` that would be grey without the flood flag and 4.21% was a
single `too_large` component. The lumen rules owned 6.04% of what they appeared
to own 15.02% of.

So: red cells and oversize stay keyed on evidence — both are statements about
the object, and a blood-filled vein is `too_large` by gate order, so drawing it
as "too large" would bury the one thing a reader most wants to see. The
original worry is answered by `oversize`, which is populated on exactly the
tiles that prompted it. Everything droplet-sized and bloodless is then keyed on
which gate actually rejected it, so `lumen` holds only what the lumen rules
themselves refused, and a shape-rejected component that also floods is drawn in
its shape layer where it belongs.

`blood` and `lumen` require `configs/vessel.yaml` to be layered on; without it
only `oversize` is populated, and the page says which case it is rather than
hiding it.

Usage:

    .venv/bin/python -m mashpath.labelview.export \
        --slide data/R25-264_MASH_HE/R25-264-1.svs \
        --slide data/2026-04-20_CCl4_HE/R26-122-10_HE_79.svs \
        --config configs/tuned.yaml --config configs/vessel.yaml \
        --per-slide 12 --out share/labelview
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..config import MashConfig as Config
from ..core.slide import Slide
from ..core.tiling import iter_tiles
from ..core.tissue import detect_tissue
from ..features.steatosis.detect import (
    MACRO,
    MICRO,
    classify,
    extract_components,
)

STATIC = Path(__file__).parent / "static"

#: Category -> (rejection reasons it collects, RGB, human label, on by default).
#: `macro` and `small` are keyed by class rather than reason; everything else
#: is keyed by the string `classify` returns.
#:
#: TWO NAMING DECISIONS ARE ENCODED HERE, both of them deliberate.
#:
#: `small` is the class `classify` calls MICRO, and it is NOT labelled
#: "microvesicular" because it is not microvesicular steatosis. The band is
#: 3-40 um2, i.e. 2.0-7.1 um across; true microvesicular steatosis is sub-1 um
#: droplets diffusely filling the cytoplasm with a *central* nucleus. What is
#: actually in this band is mostly small-droplet macrovesicular steatosis --
#: which both the human and the rodent scoring systems count as MACROvesicular
#: -- mixed with sinusoidal space. The real macro/micro distinction is nuclear
#: displacement, and the detector never looks at the nucleus. Calling this
#: layer "microvesicular" told a pathologist we had measured something we had
#: not. It is excluded from the label for a measurement reason (1.94% on MASH
#: against 1.80% on fat-free CCl4 -- no separation), never a pathology one.
#:
#: The former single "Rejected on shape" layer is split into its three gates.
#: That layer was the largest thing on the page -- 22.9% of tissue on a tile
#: with a 7.6% label -- and one grey blanket over three different failures
#: answered "how much" while hiding "why". The three do not have the same
#: remedy: `notched` is fused droplets and the watershed recovers part of it,
#: `elongated` is mostly lumen doing its job, `ragged` is the gate genuinely
#: closest to real droplets. See docs/STEATOSIS_WHAT_IS_MISSED.md.
LAYERS: list[dict[str, Any]] = [
    {"key": "macro",  "rgb": (227, 73, 72),   "label": "Fat (macrovesicular)",
     "reasons": [], "on": True, "group": None,
     "note": "The exported pseudo-label. This is what the U-Net is trained on."},
    {"key": "small",  "rgb": (0, 190, 240),
     "label": "Small white objects (3–40 µm²)",
     "reasons": [], "on": False, "group": None,
     "note": "NOT microvesicular steatosis — that is sub-1 µm droplets with a "
             "central nucleus, far below anything this detector resolves. This "
             "band is 2.0–7.1 µm across: small-droplet macrovesicular fat "
             "mixed with sinusoidal space, and we cannot separate the two. "
             "Excluded because it reads 1.94% on MASH against 1.80% on "
             "fat-free CCl4 — no separation, so no signal."},
    # THE VESSEL LAYER IS SPLIT BY WHAT THE EVIDENCE ACTUALLY IS, because as
    # one layer it overstated the lumen rules. `_categorise` draws a component
    # amber whenever it carries vascular evidence, including components the
    # shape gates had already rejected -- so on R25-264-1 x10752 y12288, of
    # 15.02% amber, 4.77% was `low_circularity` that would be grey without the
    # flood flag and 4.21% was a single `too_large` component. Anyone reading
    # the page to judge whether vessel.yaml is working was reading three
    # mechanisms and attributing all of it to one.
    #
    # Ordered and coloured by strength of evidence, dark to pale:
    #   blood     red cells inside the object. Direct, decisive, about the
    #             object itself. (But see configs/vessel.yaml: it measures the
    #             plasma BETWEEN erythrocytes, so it under-reads packed veins.)
    #   oversize  larger than any droplet can be. Rejected on its own account;
    #             needs no vessel rule at all.
    #   lumen     fused to or flooding into a lumen, and nothing else. This is
    #             the ONLY class where the lumen rules are decisive, and the
    #             class iteration 1 found contains real macrovesicular fat.
    {"key": "blood",  "rgb": (183, 92, 38),   "label": "Vessel: red cells in it",
     "reasons": [], "on": True, "group": "vessel",
     "note": "Erythrocytes inside the white object — direct evidence of a "
             "blood space, and the only vascular test that reads the object "
             "rather than its surroundings. Under-reads densely packed veins: "
             "red cells are not white, so they fall outside the component."},
    {"key": "oversize", "rgb": (242, 161, 58), "label": "Vessel: too large",
     "reasons": [], "on": True, "group": "vessel",
     "note": "Above max_area_um2 (2000 µm², 50 µm across), so larger than a "
             "macrovesicular droplet can be whatever else is true of it. "
             "Rejected on its own account — the lumen rules are not involved. "
             "A round, convex, bloodless one is the confluent-fat-versus-"
             "small-vein call that shape cannot settle."},
    {"key": "lumen",  "rgb": (250, 205, 120),
     "label": "Vessel: connected to a lumen",
     "reasons": [], "on": True, "group": "vessel",
     "note": "Fused to, or flooding into, a white object too large to be a "
             "droplet — with no red cells of its own and not oversize itself. "
             "Includes the narrow plasma channels between erythrocytes in a "
             "packed vein. NOT the same as 'the lumen rules rejected this': "
             "many of these were rejected on shape first, and the stats panel "
             "gives that figure separately. Known to contain real fat — these "
             "tests read the neighbourhood, and in dense steatosis a "
             "droplet's neighbourhood is confluent fat."},
    {"key": "ragged", "rgb": (140, 138, 130),
     "label": "Rejected: ragged edge",
     "reasons": ["low_circularity"], "on": False, "group": "shape",
     "note": "circularity 4πA/P² below the floor — a crenated or scalloped "
             "boundary. This gate sits closest to real droplets: a genuine "
             "droplet with a torn edge lands here. Loosening it was measured "
             "and rejected (costs more specificity than it buys signal)."},
    {"key": "notched", "rgb": (92, 134, 158),
     "label": "Rejected: notched / fused",
     "reasons": ["low_solidity"], "on": False, "group": "shape",
     "note": "solidity (area ÷ convex-hull area) below the floor — the outline "
             "has a bite out of it, which is what two droplets thresholded "
             "into one component look like. This is the part the watershed "
             "(configs/watershed.yaml) can recover; compare with the "
             "recommended gallery."},
    {"key": "elongated", "rgb": (150, 92, 132),
     "label": "Rejected: elongated",
     "reasons": ["elongated"], "on": False, "group": "shape",
     "note": "ellipse eccentricity above the ceiling — long and thin, so not a "
             "droplet. Mostly sinusoidal and vascular lumen with no red cells "
             "in it, i.e. the gate working as intended. Do not read this layer "
             "as lost fat."},
    {"key": "size",   "rgb": (60, 62, 68),    "label": "Below every floor",
     "reasons": ["too_small"], "on": False, "group": None,
     "note": "Under micro_min_area_um2 (3 µm²), below even the small-object "
             "band — single-pixel speckle. Usually near-empty, because "
             "anything from 3–40 µm² is drawn as a small white object."},
]

_REASON_TO_KEY = {r: L["key"] for L in LAYERS for r in L["reasons"]}

#: Keys the viewer sums into one "shape-rejected, all gates" figure, so that
#: splitting the layer does not cost the one number the split was prompted by.
SHAPE_KEYS = [L["key"] for L in LAYERS if L.get("group") == "shape"]

#: Same for the vascular layers. Downstream code that wants "is this component
#: vascular" must test membership here rather than compare against the string
#: "vessel", which is now a group name and never a layer key.
VESSEL_KEYS = [L["key"] for L in LAYERS if L.get("group") == "vessel"]

#: Rejection reasons that mean the lumen rules -- and only the lumen rules --
#: are what rejected the component. Used for the "lumen rules decisive" figure,
#: which is the honest measure of what configs/vessel.yaml costs and buys.
LUMEN_REASONS = ("lumen_fused", "lumen_flood")


def _vascular(c, cfg) -> bool:
    """Positive evidence that this component is a space rather than a droplet.

    `erythrocyte_fraction`, `fused_to_lumen` and `floods_to_lumen` are only
    populated when the corresponding rule is enabled; each defaults to the
    inert value, so this reads False rather than raising on a `tuned.yaml`-only
    run. `too_large` needs no rule -- a white object above `max_area_um2`
    cannot be a macrovesicular droplet whatever else is true of it.
    """
    if c.area_um2 > cfg.max_area_um2:
        return True
    if cfg.reject_erythrocyte_fraction > 0 and \
            c.erythrocyte_fraction >= cfg.reject_erythrocyte_fraction:
        return True
    return bool(c.fused_to_lumen or c.floods_to_lumen)


def _categorise(c, klass: str | None, reason: str | None, cfg) -> str | None:
    """Which layer a component belongs to. Acceptance always wins.

    Order matters: a component the detector ACCEPTED as fat is drawn as fat
    even if it also trips a vascular flag, because the pseudo-label is the
    thing being audited and hiding an accepted component inside the vessel
    layer would misrepresent it.

    Within the vascular group the order is strongest evidence first, so a
    component appears in the layer carrying the best reason to believe it is a
    space. `lumen` is last precisely so that it holds only what the lumen rules
    alone rejected -- the layer exists to be judged, and padding it with
    components that had a stronger reason to be rejected would flatter it.
    """
    if klass == MACRO:
        return "macro"
    if klass == MICRO:
        return "small"
    if not _vascular(c, cfg):
        return _REASON_TO_KEY.get(reason)
    # Red cells and oversize are read as evidence rather than as gate order,
    # because both are statements about the object and neither depends on
    # which test happened to run first -- a blood-filled vein is `too_large`
    # by gate order, and drawing it as "too large" would bury the one thing a
    # reader most wants to see.
    if (cfg.reject_erythrocyte_fraction > 0
            and c.erythrocyte_fraction >= cfg.reject_erythrocyte_fraction):
        return "blood"
    if c.area_um2 > cfg.max_area_um2:
        return "oversize"
    # Everything else carrying lumen evidence is drawn as lumen-connected even
    # when a shape gate is what formally rejected it.
    #
    # An earlier version of this split keyed here on `reason in LUMEN_REASONS`
    # instead, so that the layer would hold only what the lumen rules
    # themselves refused. Rendering it killed the idea: on R25-264-1 x19968
    # y31744 -- a vein visibly packed with erythrocytes -- vascular area fell
    # from 9.70% of tissue to 0.88%, and the vein was drawn as ragged-edge
    # droplet material. Red cells fragment the white space into narrow plasma
    # channels, so no single component is `too_large` and every one of them is
    # shape-rejected; `oversize` rescues the clean vein in the tile below it
    # and cannot rescue this one.
    #
    # That is precisely the failure the original single-layer design documented
    # and this split dismissed: a layer keyed on the winning gate draws an
    # empty vascular overlay on a tile that is mostly vessel. The colouring was
    # never the bug. The bug was that the page offered no way to see how much
    # of the amber the lumen rules owned, and that is a statistic, not a
    # colour -- `lumen_decisive` in the manifest, shown under the vascular
    # total on the page.
    return "lumen"


def _rgba(mask: np.ndarray, rgb: tuple[int, int, int]) -> np.ndarray:
    """Flat colour, alpha carrying the mask. OpenCV wants BGRA."""
    h, w = mask.shape
    out = np.zeros((h, w, 4), np.uint8)
    out[..., 0] = rgb[2]
    out[..., 1] = rgb[1]
    out[..., 2] = rgb[0]
    out[..., 3] = mask.astype(np.uint8) * 255
    return out


def _png(arr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", arr, [int(cv2.IMWRITE_PNG_COMPRESSION), 9])
    if not ok:
        raise RuntimeError("PNG encode failed")
    return buf.tobytes()


def _jpeg(rgb: np.ndarray, q: int) -> bytes:
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                           [int(cv2.IMWRITE_JPEG_QUALITY), q])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return buf.tobytes()


def _stratified(tiles: list, k: int, key, seed: int) -> list:
    """Pick `k` tiles spread across the range of `key`, not uniformly at random.

    A uniform draw is dominated by typical tiles, and the whole point of this
    page is to show the cases where a decision was close — which live at the
    extremes. Same reasoning as `annotate.py`, and the same failure if skipped:
    a gallery of twelve average tiles teaches nothing.
    """
    if k <= 0 or k >= len(tiles):
        return list(tiles)
    ranked = sorted(tiles, key=key)
    rng = random.Random(seed)
    out, n = [], len(ranked)
    for i in range(k):
        lo, hi = i * n // k, max(i * n // k + 1, (i + 1) * n // k)
        out.append(ranked[rng.randrange(lo, min(hi, n))])
    return out


def export_slide(slide_path: str | Path, out_root: Path, cfg: Config,
                 per_slide: int = 12, scan: int = 400, seed: int = 0,
                 quality: int = 88, verbose: bool = True) -> list[dict]:
    """Write one slide's tiles and layers; return their manifest entries."""
    sl = Slide(str(slide_path), cfg.slide)
    um2_per_px = sl.um2_per_pixel(0)
    tissue = detect_tissue(sl, cfg.tissue)
    size = cfg.tiling.tile_size

    candidates = list(iter_tiles(sl, tissue, cfg.tiling, limit=0))
    if not candidates:
        raise RuntimeError(f"{sl.name}: no tissue tiles")
    # Score a bounded random subset rather than the whole slide: stratifying
    # needs a fat fraction per tile, and measuring 2,500 tiles to display 12
    # would cost minutes for no extra information.
    rng = random.Random(seed)
    pool = (rng.sample(candidates, scan) if scan and scan < len(candidates)
            else list(candidates))

    if verbose:
        print(f"{sl.name}: scoring {len(pool)} of {len(candidates)} tiles",
              flush=True)

    scored = []
    for t in pool:
        rgb = t.read(sl)
        tm = tissue.tile_mask(t.x, t.y, size, size)
        cset = extract_components(rgb, tm, cfg.fat, um2_per_px)
        fat = ves = 0.0
        for c in cset.components:
            klass, reason = classify(c, cfg.fat)
            key = _categorise(c, klass, reason, cfg.fat)
            if key == "macro":
                fat += c.area_um2
            elif key in VESSEL_KEYS:
                # Membership, not `== "vessel"`: that is a group name now and
                # never a layer key. Comparing to it would score every tile at
                # zero vessel area and silently empty the reserved slots.
                ves += c.area_um2
        tis = cset.tissue_area_um2 or 1.0
        scored.append((t, fat / tis, ves / tis))

    # Two reservations, because one axis cannot show both things. Stratifying
    # on fat alone reliably produces a gallery with an empty vessel layer --
    # vessels are sparse, so every stratum is parenchyma. `vessel_slots` buys
    # back the tiles where the vascular rules are the interesting decision.
    vessel_slots = min(3, max(0, per_slide // 4))
    by_vessel = sorted(scored, key=lambda s: -s[2])[:vessel_slots]
    taken = {id(s) for s in by_vessel}
    rest = [s for s in scored if id(s) not in taken]

    chosen = _stratified(rest, per_slide - len(by_vessel),
                         key=lambda s: s[1], seed=seed) + by_vessel
    chosen.sort(key=lambda s: s[1])

    entries = []
    for t, frac, _ves in chosen:
        rgb = t.read(sl)
        tm = tissue.tile_mask(t.x, t.y, size, size)
        cset = extract_components(rgb, tm, cfg.fat, um2_per_px)

        masks = {L["key"]: np.zeros((size, size), bool) for L in LAYERS}
        counts = {L["key"]: 0 for L in LAYERS}
        areas = {L["key"]: 0.0 for L in LAYERS}

        # `lumen_decisive` is what the lumen rules actually cost: components
        # inside the size band, shape-accepted and bloodless, that only
        # configs/vessel.yaml refused. Recorded per tile because the amber
        # total is not that number and was read as though it were.
        lum_n, lum_a = 0, 0.0
        for c in cset.components:
            klass, reason = classify(c, cfg.fat)
            key = _categorise(c, klass, reason, cfg.fat)
            if key is None:               # e.g. "border" when exclude_border
                continue
            if reason in LUMEN_REASONS:
                lum_n += 1
                lum_a += c.area_um2
            masks[key] |= cset.labels == c.label
            counts[key] += 1
            areas[key] += c.area_um2

        stem = f"{sl.name}__{t.name}"
        d = out_root / "tiles"
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{stem}.jpg").write_bytes(_jpeg(rgb, quality))

        present = []
        for L in LAYERS:
            m = masks[L["key"]]
            if not m.any():
                continue
            (d / f"{stem}.{L['key']}.png").write_bytes(_png(_rgba(m, L["rgb"])))
            present.append(L["key"])

        tis = cset.tissue_area_um2
        entries.append({
            "id": stem,
            "slide": sl.name,
            "x": t.x, "y": t.y, "size": size,
            "tissue_fraction": round(float(t.tissue_fraction), 3),
            "fat_pct": round(100 * frac, 2),
            "layers": present,
            "counts": counts,
            "area_pct": {k: round(100 * v / tis, 3) if tis else 0.0
                         for k, v in areas.items()},
            "lumen_decisive": {
                "n": lum_n,
                "pct": round(100 * lum_a / tis, 3) if tis else 0.0},
        })
        if verbose:
            print(f"  {stem}  fat {100*frac:5.2f}%  "
                  f"macro {counts['macro']:4d}  "
                  f"vasc {sum(counts[k] for k in VESSEL_KEYS):3d}  "
                  f"lumen-decisive {lum_n:3d}",
                  flush=True)

    sl.close()
    return entries


def build(slides: list[str | Path], out: str | Path, cfg: Config,
          per_slide: int = 12, scan: int = 400, seed: int = 0,
          quality: int = 88, verbose: bool = True) -> dict:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    entries: list[dict] = []
    for s in slides:
        entries.extend(export_slide(s, out, cfg, per_slide, scan, seed,
                                    quality, verbose))

    vessel_on = bool(cfg.fat.reject_erythrocyte_fraction > 0
                     or cfg.fat.reject_fused_to_lumen
                     or cfg.fat.reject_flooding_to_lumen)
    manifest = {
        "tiles": entries,
        "layers": [{k: L[k] for k in ("key", "label", "note", "on", "group")}
                   | {"rgb": list(L["rgb"])} for L in LAYERS],
        "config": {
            "white_threshold": cfg.fat.white_threshold,
            "min_area_um2": cfg.fat.min_area_um2,
            "max_area_um2": cfg.fat.max_area_um2,
            "circularity_min": cfg.fat.circularity_min,
            "solidity_min": cfg.fat.solidity_min,
            "max_eccentricity": cfg.fat.max_eccentricity,
            "watershed": cfg.fat.watershed,
            "include_microvesicular": cfg.fat.include_microvesicular,
            "vessel_rules_on": vessel_on,
        },
        "generated_s": round(time.time() - t0, 1),
    }
    (out / "tiles.json").write_text(json.dumps(manifest, indent=2))
    shutil.copy(STATIC / "index.html", out / "index.html")

    if verbose:
        print(f"\n{len(entries)} tiles -> {out}  "
              f"(vessel rules {'ON' if vessel_on else 'OFF'})")
    return manifest


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--slide", action="append", required=True)
    p.add_argument("--config", action="append", default=None)
    p.add_argument("--per-slide", type=int, default=12)
    p.add_argument("--scan", type=int, default=400,
                   help="tiles scored per slide before stratifying (0 = all)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--quality", type=int, default=88)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)

    cfg = Config.from_yaml(a.config or ["configs/tuned.yaml"])
    build(a.slide, a.out, cfg, a.per_slide, a.scan, a.seed, a.quality)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
