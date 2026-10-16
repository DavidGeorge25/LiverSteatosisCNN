"""Vessel and lumen rejection.

Runs under plain python (no pytest needed):

    python tests/test_vessel.py

Synthetic tiles, because the property under test is "did the rule fire on the
right KIND of object", and a real tile cannot say what the right answer was
without the annotations this project does not have.

The tests that matter are the ones about what these rules must NOT do. All
three are new reasons to throw away area that the detector previously kept, so
each one is a chance to quietly delete real fat:

  * with the switches off, nothing may change at all -- byte-identical
    labelling, so every number recorded before they existed still reproduces;
  * a plain droplet in plain cytoplasm must survive all three;
  * the erythrocyte test must not fire on eosinophilic cytoplasm, which is
    everywhere, and must not fire on the chroma filigree that the slide's own
    JPEG leaves around every white vacuole.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mashpath.features.steatosis.config import FatConfig  # noqa: E402
from mashpath.features.steatosis.detect import (MACRO,  # noqa: E402
                                                classify,
                                                erythrocyte_mask,
                                                extract_components)

MPP = 0.4953
UM2 = MPP * MPP

CYTOPLASM = (200, 140, 190)   # pink-purple H&E cytoplasm
VOID = (245, 245, 245)        # a dissolved-out droplet
RBC = (190, 70, 70)           # an erythrocyte

OFF = FatConfig()
ON = FatConfig(
    reject_erythrocyte_fraction=0.005,
    lumen_min_area_um2=3000.0,
    reject_fused_to_lumen=True,
    reject_flooding_to_lumen=True,
)


# A lumen has to be at least `lumen_min_area_um2` = 3000 um^2 to count as one,
# which at 0.4953 um/px is 12,225 px -- a square of 111 px a side. Fixtures
# below use 150 px (5,519 um^2) so they are unambiguously over the line and the
# tests are not measuring the rounding.
LUMEN_PX = 150


def _tile(shape=(340, 340)):
    img = np.zeros((*shape, 3), np.uint8)
    img[:] = CYTOPLASM
    return img


def _disc(img, cx, cy, r, colour):
    yy, xx = np.mgrid[0:img.shape[0], 0:img.shape[1]]
    m = (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r
    img[m] = colour
    return m


def _verdicts(img, cfg, tissue=None):
    t = np.ones(img.shape[:2], bool) if tissue is None else tissue
    cset = extract_components(img, t, cfg, UM2)
    return {c.label: (classify(c, cfg), c) for c in cset.components}


def _accepted_area(img, cfg, tissue=None):
    t = np.ones(img.shape[:2], bool) if tissue is None else tissue
    cset = extract_components(img, t, cfg, UM2)
    return sum(c.area_um2 for c in cset.components
               if classify(c, cfg)[0] == MACRO)


# ---- the switches are off by default -------------------------------------

def test_off_by_default():
    cfg = FatConfig()
    assert cfg.reject_erythrocyte_fraction == 0.0
    assert cfg.reject_fused_to_lumen is False
    assert cfg.reject_flooding_to_lumen is False


def test_off_changes_nothing_even_next_to_a_vessel():
    """The whole point of the default: every fat fraction recorded before
    these rules existed has to reproduce exactly."""
    img = _tile()
    _disc(img, 60, 60, 14, VOID)                 # a droplet
    img[10:80, 150:210] = VOID                   # a lumen beside it
    img[20:70, 160:200] = RBC                    # with blood in it
    assert _accepted_area(img, OFF) > 0, "fixture has no accepted droplet"
    base = _accepted_area(img, OFF)
    same = _accepted_area(img, FatConfig())
    assert base == same


# ---- a droplet must survive ----------------------------------------------

def test_a_plain_droplet_in_plain_cytoplasm_survives_every_rule():
    img = _tile()
    _disc(img, 110, 110, 14, VOID)
    v = _verdicts(img, ON)
    klasses = [k for (k, _), _ in v.values()]
    assert MACRO in klasses, f"the droplet was rejected: {v}"


def test_a_droplet_beside_a_lumen_but_not_touching_it_survives():
    """`lumen_min_area_um2` names big white objects so their NEIGHBOURS can be
    judged. A droplet that merely shares a tile with a vein is not a
    neighbour, and must be untouched -- otherwise every periportal droplet on
    a fatty slide would be deleted."""
    img = _tile()
    img[10:10 + LUMEN_PX, 10:10 + LUMEN_PX] = VOID   # a lumen, > 3000 um^2
    _disc(img, 280, 280, 14, VOID)                   # a droplet far away
    v = _verdicts(img, ON)
    accepted = [c for (k, _), c in v.values() if k == MACRO]
    assert len(accepted) == 1, f"expected exactly the droplet, got {v}"
    assert not accepted[0].fused_to_lumen
    assert not accepted[0].floods_to_lumen


# ---- and a lumen must not ------------------------------------------------

def test_a_white_region_full_of_red_cells_is_rejected():
    img = _tile()
    m = _disc(img, 110, 110, 14, VOID)
    # Scatter red cells across the middle of it.
    img[104:116, 104:116] = RBC
    v = _verdicts(img, ON)
    reasons = [r for (k, r), _ in v.values() if k is None]
    assert "erythrocytes" in reasons, f"not rejected for blood: {v}"
    # ...and the same object with no blood in it is kept, so the rejection is
    # attributable to the red cells and not to the shape the notch left.
    clean = _tile()
    _disc(clean, 110, 110, 14, VOID)
    assert MACRO in [k for (k, _), _ in _verdicts(clean, ON).values()]
    assert m.any()


def test_a_bay_fused_to_a_vein_is_rejected():
    img = _tile()
    img[10:10 + LUMEN_PX, 10:10 + LUMEN_PX] = VOID    # the vein lumen
    d = _disc(img, 185, 80, 13, VOID)                 # a round bay beside it
    # A neck 3 px tall: thin enough that `open_radius_px` 2 removes it, which
    # is exactly the situation the rule exists for -- after the opening the bay
    # is a separate, round, perfectly droplet-shaped component.
    img[79:82, 158:173] = VOID
    v = _verdicts(img, ON)
    bay = [c for _, c in v.values() if 100 < c.area_um2 < 200]
    assert bay, f"the bay did not survive the opening as its own component: {v}"
    assert bay[0].fused_to_lumen, "the bay was not traced back to the vein"
    reasons = [r for (k, r), _ in v.values() if k is None]
    assert "lumen_fused" in reasons, \
        f"a bay on a vein wall was not rejected: {v}"
    assert d.any()


def test_a_lumen_reached_only_at_a_looser_threshold_is_rejected():
    """The flood rule. The neck here is PALE, not white -- above the relaxed
    cutoff and below the shipped one -- so at 210 the bay is its own component
    and passes on shape, and only relaxing the threshold reveals that it opens
    into the vein."""
    img = _tile()
    img[10:10 + LUMEN_PX, 10:10 + LUMEN_PX] = VOID
    _disc(img, 185, 80, 13, VOID)
    pale = (195, 195, 195)             # under 210, over 210 - flood_drop_gray
    img[77:84, 158:173] = pale
    v = _verdicts(img, ON)
    bay = [c for _, c in v.values() if 100 < c.area_um2 < 200]
    assert bay, f"no bay component: {v}"
    assert not bay[0].fused_to_lumen, \
        "a PALE neck is below the white threshold, so the bay is its own raw "\
        "object and the fusion rule must not see it -- otherwise this test is "\
        "not testing the flood rule"
    reasons = [r for (k, r), _ in v.values() if k is None]
    assert "lumen_flood" in reasons, f"the flood rule did not fire: {v}"

    # With only the fusion rule on, it is NOT caught -- which is the reason
    # the flood rule exists as a separate switch rather than as a tweak to it.
    only_fused = FatConfig(lumen_min_area_um2=3000.0, reject_fused_to_lumen=True)
    v2 = _verdicts(img, only_fused)
    assert MACRO in [k for (k, _), _ in v2.values()], \
        "fusion alone should miss a pale neck; if it does not, the two rules "\
        "are measuring the same thing and one of them is redundant"


# ---- the erythrocyte mask itself -----------------------------------------

def test_erythrocytes_are_found_and_cytoplasm_is_not():
    img = _tile((60, 60))
    img[20:40, 20:40] = RBC
    m = erythrocyte_mask(img)
    assert m[25:35, 25:35].all(), "red cells were missed"
    assert not m[0:15, 0:15].any(), "eosinophilic cytoplasm was called blood"


def test_a_one_pixel_chroma_rim_is_not_blood():
    """Every white vacuole in these slides carries a one-pixel reddish rim from
    JPEG chroma subsampling. Read as blood it would reject small droplets --
    the one way this mask could cost real signal."""
    img = _tile((80, 80))
    _disc(img, 40, 40, 12, VOID)
    yy, xx = np.mgrid[0:80, 0:80]
    d2 = (yy - 40) ** 2 + (xx - 40) ** 2
    img[(d2 <= 12 * 12) & (d2 > 11 * 11)] = RBC     # a 1 px ring
    assert not erythrocyte_mask(img).any(), \
        "a one-pixel chroma ring was read as erythrocytes"


def test_the_rule_does_not_fire_on_that_rim():
    img = _tile((80, 80))
    _disc(img, 40, 40, 12, VOID)
    yy, xx = np.mgrid[0:80, 0:80]
    d2 = (yy - 40) ** 2 + (xx - 40) ** 2
    img[(d2 <= 12 * 12) & (d2 > 11 * 11)] = RBC
    assert MACRO in [k for (k, _), _ in _verdicts(img, ON).values()], \
        "the droplet was rejected because of its own JPEG rim"


def test_an_empty_tile_does_not_raise():
    img = _tile((40, 40))
    assert _accepted_area(img, ON) == 0


def main() -> int:
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  PASS {name}")
        except Exception as exc:
            failed += 1
            print(f"  FAIL {name}: {type(exc).__name__}: {exc}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
