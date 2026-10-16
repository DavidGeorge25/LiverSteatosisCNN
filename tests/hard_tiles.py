"""A fixed bank of hard tiles, and what the detector says about each.

    python tests/hard_tiles.py --select     # choose the tiles (rarely)
    python tests/hard_tiles.py --record     # write the golden numbers
    python tests/hard_tiles.py              # check against them

WHY THIS EXISTS. The cohort survey answers "did the mean move", and the mean is
the wrong instrument for the failures this detector actually has. A change that
deletes every vein false positive and half the droplets on mild slides can
leave the CCl4 mean looking better and the MASH mean looking unchanged, because
those are averages over tens of thousands of components dominated by the easy
ones. The hard cases are a few dozen tiles, and they are where a change shows.

WHAT IS IN IT. Tiles chosen for a named reason, not sampled -- a vein lumen cut
round, a blood-filled vessel running through fatty tissue, the largest lumen on
the slide, the tissue edge, the tiles where the shape filters throw away the
most area. Each carries its reason in the bank file, so a number that moves can
be read as "the vein case got better and the confluent case got worse" rather
than as one undifferentiated delta.

WHAT IT IS NOT. Not ground truth. Nothing here says how much fat is actually in
these tiles -- there are still no annotations, and LIMITATIONS.md §1 is
untouched by any of it. It records what the detector DID, so that a change to
what it does is a decision rather than a discovery.

Slides live outside the repo, so a missing slide SKIPS rather than fails; the
bank and the golden file are committed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

BANK = Path(__file__).resolve().parent / "golden" / "hard_tiles.json"
GOLDEN = Path(__file__).resolve().parent / "golden" / "hard_tiles_expected.json"

# Config stacks the bank is evaluated under. Both, because the point of an
# overlay is the A/B, and a golden file that pins only one side cannot show
# that the switches are inert when they are off.
STACKS = {
    "tuned": ["configs/tuned.yaml"],
    "tuned+vessel+cap": ["configs/tuned.yaml", "configs/vessel.yaml",
                         "configs/hepatocyte_cap.yaml"],
}

# Tolerance on a recorded fat fraction, in percentage points. Zero would be
# right in principle -- the pipeline is deterministic -- but openslide's JPEG
# decode is not bit-identical across libjpeg builds, and a test that fails on
# another machine for that reason gets switched off rather than investigated.
TOL_PP = 0.02


def _cfg(stack):
    from mashpath.config import MashConfig
    return MashConfig.from_yaml([str(ROOT / p) for p in stack])


def _score(slide_path, coords, cfg):
    """Run the detector on named tiles of one slide."""
    from mashpath.core.slide import Slide
    from mashpath.core.tiling import Tile
    from mashpath.core.tissue import detect_tissue
    from mashpath.features.steatosis.detect import (MACRO, build_result,
                                                    extract_components)

    sl = Slide(str(slide_path), cfg.slide)
    try:
        tissue = detect_tissue(sl, cfg.tissue)
        um2 = sl.um2_per_pixel(0)
        out = {}
        for x, y in coords:
            t = Tile(x=x, y=y, size=cfg.tiling.tile_size, tissue_fraction=1.0)
            rgb = t.read(sl)
            tm = tissue.tile_mask(x, y, t.size, t.size)
            cs = extract_components(rgb, tm, cfg.fat, um2)
            res = build_result(cs, cfg.fat)
            out[f"{x}_{y}"] = {
                "macro_pct": round(res.fat_fraction(MACRO) * 100, 4),
                "macro_n": res.count(MACRO),
                "macro_mean_um2": round(res.mean_area_um2(MACRO), 1),
                "rejected": {k: v for k, v in res.rejected.items() if v},
            }
        return out
    finally:
        sl.close()


# ---- selecting the bank ---------------------------------------------------

REASON = {
    "most_fat": "highest accepted fat fraction -- on CCl4 every pixel of it is "
                "a false positive, on MASH it is the signal",
    "most_blood": "a blood-filled vessel in the tile: the case the erythrocyte "
                  "rule exists for, and the case where it could eat real "
                  "droplets instead",
    "biggest_lumen": "contains the largest white object on the slide -- a vein "
                     "or portal lumen, and the round bays around its wall",
    "most_rejected": "most area thrown away by the shape filters: confluent "
                     "droplets, which is where signal is lost rather than "
                     "false positives removed",
    "least_tissue": "lowest tissue fraction: the tissue-edge gap, where the "
                    "coarse mask and the detector disagree",
}

WANT = [
    ("data/2026-04-20_CCl4_HE/R26-122-33_HE_92.svs", "CCl4", 4, "most_fat"),
    ("data/2026-04-20_CCl4_HE/R26-122-10_HE_79.svs", "CCl4", 3, "most_fat"),
    ("data/2026-04-20_CCl4_HE/R26-122-10_HE_79.svs", "CCl4", 2, "most_blood"),
    ("data/2026-04-20_CCl4_HE/R26-122-1_HE_70.svs", "CCl4", 2, "biggest_lumen"),
    ("data/2026-04-20_CCl4_HE/R26-122-19_HE_103.svs", "CCl4", 2, "most_fat"),
    ("data/R25-264_MASH_HE/R25-264-1.svs", "MASH", 3, "most_fat"),
    ("data/R25-264_MASH_HE/R25-264-1.svs", "MASH", 2, "most_blood"),
    ("data/R25-264_MASH_HE/R25-264-34.svs", "MASH", 3, "most_fat"),
    ("data/R25-264_MASH_HE/R25-264-34.svs", "MASH", 2, "biggest_lumen"),
    ("data/R25-264_MASH_HE/R25-264-10.svs", "MASH", 2, "most_rejected"),
    ("data/R25-264_MASH_HE/R25-264-10.svs", "MASH", 2, "least_tissue"),
]


def select(args) -> int:
    """Choose tiles by a named property and write the bank.

    Run rarely and deliberately. The bank is meant to be stable: re-selecting
    it whenever a parameter moves would make the regression file track the
    detector instead of constraining it.
    """
    from mashpath.core.slide import Slide
    from mashpath.core.tiling import iter_tiles
    from mashpath.core.tissue import detect_tissue
    from mashpath.features.steatosis.detect import (MACRO, build_result,
                                                    erythrocyte_mask,
                                                    extract_components)

    cfg = _cfg(STACKS["tuned"])
    entries: list[dict] = []

    for rel, cohort, n, prop in WANT:
        p = ROOT / rel
        if not p.exists():
            print(f"  skip (missing) {rel}")
            continue
        sl = Slide(str(p), cfg.slide)
        tissue = detect_tissue(sl, cfg.tissue)
        um2 = sl.um2_per_pixel(0)
        tiles = list(iter_tiles(sl, tissue, cfg.tiling))
        rng = np.random.default_rng(0)
        idx = rng.choice(len(tiles), size=min(args.scan, len(tiles)), replace=False)
        scored = []
        for i in sorted(idx):
            t = tiles[i]
            rgb = t.read(sl)
            tm = tissue.tile_mask(t.x, t.y, t.size, t.size)
            cs = extract_components(rgb, tm, cfg.fat, um2)
            res = build_result(cs, cfg.fat)
            if prop == "most_fat":
                s = res.fat_fraction(MACRO)
            elif prop == "most_blood":
                s = float(erythrocyte_mask(rgb).mean())
            elif prop == "biggest_lumen":
                s = max((c.area_um2 for c in cs.components), default=0.0)
            elif prop == "most_rejected":
                s = (sum(c.area_um2 for c in cs.components
                         if c.area_um2 >= cfg.fat.min_area_um2)
                     - res.area_um2(MACRO))
            else:  # least_tissue
                s = -t.tissue_fraction
            scored.append((s, t))
        scored.sort(key=lambda z: -z[0])
        taken = 0
        for _, t in scored:
            if taken >= n:
                break
            if any((e["slide"], e["x"], e["y"]) == (rel, t.x, t.y) for e in entries):
                continue
            entries.append({"slide": rel, "cohort": cohort, "x": t.x, "y": t.y,
                            "property": prop, "why": REASON[prop]})
            taken += 1
        sl.close()
        print(f"  {Path(rel).stem:<20} {prop:<14} {taken} tiles")

    BANK.parent.mkdir(parents=True, exist_ok=True)
    BANK.write_text(json.dumps({"tile_size": cfg.tiling.tile_size,
                                "tiles": entries}, indent=2) + "\n")
    print(f"\n{len(entries)} tiles -> {BANK}")
    return 0


# ---- record and check -----------------------------------------------------

def _run_all():
    bank = json.loads(BANK.read_text())
    by_slide: dict[str, list] = {}
    for e in bank["tiles"]:
        by_slide.setdefault(e["slide"], []).append((e["x"], e["y"]))

    out: dict[str, dict] = {}
    skipped: list[str] = []
    for name, stack in STACKS.items():
        cfg = _cfg(stack)
        out[name] = {}
        for rel, coords in by_slide.items():
            p = ROOT / rel
            if not p.exists():
                skipped.append(rel)
                continue
            out[name][rel] = _score(p, coords, cfg)
    return out, sorted(set(skipped))


def record(args) -> int:
    out, skipped = _run_all()
    if skipped:
        print(f"REFUSING to record: {len(skipped)} slide(s) missing")
        for s in skipped:
            print(f"  {s}")
        print("A golden file recorded from a subset would pass silently on "
              "every tile it never saw.")
        return 1
    GOLDEN.write_text(json.dumps(out, indent=2) + "\n")
    n = sum(len(v) for st in out.values() for v in st.values())
    print(f"recorded {n} tile results -> {GOLDEN}")
    return 0


def check(args) -> int:
    if not GOLDEN.exists():
        print(f"no golden file at {GOLDEN}; run --record first")
        return 1
    want = json.loads(GOLDEN.read_text())
    got, skipped = _run_all()
    for s in skipped:
        print(f"  SKIP (slide not present) {s}")

    failed = checked = 0
    for stack, slides in want.items():
        for rel, tiles in slides.items():
            if rel not in got.get(stack, {}):
                continue
            for key, exp in tiles.items():
                act = got[stack][rel].get(key)
                checked += 1
                if act is None:
                    print(f"  FAIL {stack} {rel} {key}: not produced")
                    failed += 1
                    continue
                d = abs(act["macro_pct"] - exp["macro_pct"])
                if d > TOL_PP:
                    print(f"  FAIL {stack:<17} {Path(rel).stem:<18} {key:<14} "
                          f"macro {exp['macro_pct']:7.4f}% -> "
                          f"{act['macro_pct']:7.4f}%  ({d:+.4f} pp)")
                    failed += 1
                elif act["macro_n"] != exp["macro_n"]:
                    print(f"  FAIL {stack:<17} {Path(rel).stem:<18} {key:<14} "
                          f"same area, different droplets: "
                          f"{exp['macro_n']} -> {act['macro_n']}")
                    failed += 1

    if not checked:
        print("no tiles checked -- every slide in the bank is missing")
        return 0
    print(f"\n{checked - failed}/{checked} hard-tile results unchanged")
    return 1 if failed else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--select", action="store_true",
                    help="re-choose the bank (rarely; see select())")
    ap.add_argument("--record", action="store_true",
                    help="write the golden numbers for the current code")
    ap.add_argument("--scan", type=int, default=250,
                    help="tiles sampled per slide when selecting")
    args = ap.parse_args()
    if args.select:
        return select(args)
    if args.record:
        return record(args)
    return check(args)


if __name__ == "__main__":
    sys.exit(main())
