"""Lobular zonation.

Runs under plain python (no pytest needed):

    python tests/test_zonation.py

Synthetic images, for the same reason as tests/test_vessel.py: the property
under test is "did the rule fire on the right KIND of object", and a real
slide cannot say what the right answer was without annotations.

What is pinned, and why each one fails silently if it breaks:

  * a lumen with a nucleus-dense collar is called portal and a bare one
    central -- the whole axis hangs on this call;
  * the call is relative to the parenchyma AROUND THE SAME VESSEL, so a
    staining gradient across the glass cannot flip it (the first version used
    a slide-wide baseline and called one half of a section portal);
  * a white region touching the tissue edge is not a vessel;
  * `tile_zones` maps level-0 coordinates onto the grid exactly -- an
    off-by-one-cell shift would move every droplet into its neighbour's zone
    and still produce plausible numbers;
  * fat accounting honours `own`, or the zone fractions are numerator and
    denominator over different regions.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mashpath.core.zonation import (CENTRAL, PORTAL, UNASSIGNED,  # noqa: E402
                                    ZONE1, ZONE3, ZonationConfig, ZoneMap,
                                    ZoneTally, _confirm_lumen, find_vessels,
                                    tally_tile)
from skimage.measure import regionprops  # noqa: E402

UM_PX = 2.0  # level-1-ish
CYTO = (200, 140, 190)
NUC = (70, 50, 130)
VOID = (245, 245, 245)


def _canvas(shape=(400, 800), colour=CYTO):
    img = np.zeros((*shape, 3), np.uint8)
    img[:] = colour
    return img


def _disc_mask(shape, cx, cy, r):
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    return (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r


def _speckle(img, mask, density, rng):
    """Scatter 2 px nuclei over `mask` at `density` (fraction of pixels)."""
    ys, xs = np.nonzero(mask)
    pick = rng.random(ys.size) < density / 4
    for y, x in zip(ys[pick], xs[pick]):
        img[y:y + 2, x:x + 2] = NUC


def _two_vessels(parenchyma_density_left=0.05, parenchyma_density_right=0.05):
    """A portal-like vessel on the left (dense collar) and a central-like one
    on the right (collar no denser than parenchyma)."""
    rng = np.random.default_rng(0)
    img = _canvas()
    h, w = img.shape[:2]
    left = np.zeros((h, w), bool); left[:, : w // 2] = True
    _speckle(img, left, parenchyma_density_left, rng)
    _speckle(img, ~left, parenchyma_density_right, rng)
    # 40 px radius at 2 um/px = 80 um across, ~5000 um2: over the floor.
    for cx, collar in ((200, True), (600, False)):
        lumen = _disc_mask(img.shape, cx, 200, 40)
        if collar:
            ring = _disc_mask(img.shape, cx, 200, 55) & ~lumen
            _speckle(img, ring, 0.5, rng)
        img[lumen] = VOID
    return img


def _cfg(**kw):
    kw.setdefault("min_vessels_each", 1)
    return ZonationConfig(enabled=True, **kw)


def test_dense_collar_is_portal_bare_is_central():
    img = _two_vessels()
    tissue = np.ones(img.shape[:2], bool)
    _, vessels, _, _ = find_vessels(img, tissue, _cfg(), UM_PX, 4.0)
    assert len(vessels) == 2, [v.area_um2 for v in vessels]
    by_x = sorted(vessels, key=lambda v: v.centroid_x)
    assert by_x[0].kind == PORTAL, by_x[0]
    assert by_x[1].kind == CENTRAL, by_x[1]


def test_call_survives_a_staining_gradient():
    # The right half is stained three times as darkly. Against a slide-wide
    # baseline the bare vessel there would read dense; against its own
    # surroundings it must still be central.
    img = _two_vessels(parenchyma_density_left=0.03, parenchyma_density_right=0.15)
    tissue = np.ones(img.shape[:2], bool)
    _, vessels, _, _ = find_vessels(img, tissue, _cfg(), UM_PX, 4.0)
    by_x = sorted(vessels, key=lambda v: v.centroid_x)
    assert [v.kind for v in by_x] == [PORTAL, CENTRAL], [(v.kind, v.portal_ratio) for v in by_x]


def test_lumen_open_to_the_tissue_edge_is_not_a_vessel():
    img = _canvas()
    tissue = np.ones(img.shape[:2], bool)
    tissue[:, :100] = False  # glass on the left
    img[150:250, 60:200] = VOID  # a white bay opening onto the glass
    _, vessels, _, _ = find_vessels(img, tissue, _cfg(), UM_PX, 4.0)
    assert vessels == [], vessels


def test_small_white_region_is_not_a_vessel():
    # 10 px radius = 20 um across, ~1250 um2: a big droplet, not a vein.
    img = _canvas()
    img[_disc_mask(img.shape, 400, 200, 10)] = VOID
    _, vessels, _, _ = find_vessels(img, np.ones(img.shape[:2], bool), _cfg(), UM_PX, 4.0)
    assert vessels == []


def _grid_map():
    """A 4x4 grid, 100 level-0 px per cell: zone 1 on the left half, zone 3
    on the right."""
    zones = np.full((4, 4), ZONE1, np.uint8)
    zones[:, 2:] = ZONE3
    axis = np.where(zones == ZONE1, 0.1, 0.9).astype(np.float32)
    return ZoneMap(zones=zones, axis=axis, cell_px=100.0)


def test_tile_zones_maps_coordinates_exactly():
    zm = _grid_map()
    # A tile straddling the boundary at x=200, offset by half a cell.
    z = zm.tile_zones(150, 50, 100, 100)
    assert z.shape == (100, 100)
    assert (z[:, :50] == ZONE1).all() and (z[:, 50:] == ZONE3).all(), np.unique(z[:, 45:55])
    assert zm.zone_at(199, 10) == ZONE1 and zm.zone_at(200, 10) == ZONE3


def test_tile_zones_off_grid_is_off():
    zm = _grid_map()
    z = zm.tile_zones(350, 0, 100, 100)  # right half beyond the 400 px grid
    assert (z[:, :50] == ZONE3).all() and (z[:, 50:] == 0).all()


class _D:
    def __init__(self, x, y, a, klass="macro"):
        self.centroid_x, self.centroid_y, self.area_um2, self.klass = x, y, a, klass


def test_fat_and_tissue_land_in_the_right_zones():
    zm = _grid_map()
    tissue = np.ones((100, 100), bool)
    droplets = [_D(10, 10, 50.0), _D(90, 90, 30.0)]  # left -> zone1, right -> zone3
    zt = tally_tile(zm, 150, 50, 100, tissue, droplets, um2_per_px=1.0)
    assert zt.tissue_um2 == {ZONE1: 5000.0, ZONE3: 5000.0}, zt.tissue_um2
    s = zt.summary(("macro",))
    assert abs(s["macro_zone1_fraction"] - 50 / 5000) < 1e-12
    assert abs(s["macro_zone3_fraction"] - 30 / 5000) < 1e-12
    assert abs(s["macro_z3_over_z1"] - 0.6) < 1e-9
    assert abs(s["macro_zone1_share"] - 50 / 80) < 1e-12


def test_ownership_restricts_tissue_as_well_as_fat():
    # Fat outside the owned box is never passed in (the detector drops it);
    # the denominator must be cut to the same box or the fraction is wrong.
    zm = _grid_map()
    tissue = np.ones((100, 100), bool)
    zt = tally_tile(zm, 150, 50, 100, tissue, [_D(10, 10, 50.0)], 1.0,
                    own=(0, 0, 50, 100))
    assert zt.tissue_um2 == {ZONE1: 5000.0}, zt.tissue_um2


def test_unassigned_fat_is_kept_not_dropped():
    zt = ZoneTally()
    zt.add_fat("macro", 0, 10.0)  # OFF grid -> counted as unassigned
    assert zt.fat_um2 == {("macro", UNASSIGNED): 10.0}


def test_tallies_add():
    a, b = ZoneTally(), ZoneTally()
    a.add_fat("macro", ZONE1, 1.0); b.add_fat("macro", ZONE1, 2.0)
    a.bin_tissue_um2[3] = 5.0; b.bin_tissue_um2[3] = 7.0
    a += b
    assert a.fat_um2[("macro", ZONE1)] == 3.0 and a.bin_tissue_um2[3] == 12.0


class _FakeSlide:
    """Serves one level-0 image; `_confirm_lumen` reads its candidate's bbox."""

    def __init__(self, img):
        self.img = img

    def read_region(self, loc, level, size):
        x, y = loc
        w, h = size
        return self.img[y:y + h, x:x + w]


def _confirm(img0, r_px):
    """Run `_confirm_lumen` on the disc at the centre of a level-0 image,
    presenting it as a level-1 region with downsample 4."""
    ds = 4
    um0 = 0.5
    h, w = img0.shape[:2]
    lvl1 = np.zeros((h // ds, w // ds), np.uint8)
    yy, xx = np.mgrid[0:h // ds, 0:w // ds]
    lvl1[(yy - h // ds // 2) ** 2 + (xx - w // ds // 2) ** 2 <= (r_px // ds) ** 2] = 1
    r = regionprops(lvl1)[0]
    return _confirm_lumen(_FakeSlide(img0), r, _cfg(), ds, um0 * ds)


def _lumen_image(r_px, with_cells):
    img = _canvas((4 * r_px, 4 * r_px))
    c = 2 * r_px
    img[_disc_mask(img.shape, c, c, r_px)] = VOID
    if with_cells:
        for dx in range(-r_px // 2, r_px // 2, 12):
            img[c - 2:c + 3, c + dx - 2:c + dx + 3] = (190, 70, 70)
    return img


def test_empty_droplet_sized_lumen_is_rejected():
    # 60 px radius at 0.5 um/px: ~2,800 um2, the size of a giant droplet.
    assert not _confirm(_lumen_image(60, with_cells=False), 60)


def test_lumen_holding_red_cells_is_kept():
    assert _confirm(_lumen_image(60, with_cells=True), 60)


def test_empty_lumen_too_big_to_be_a_droplet_is_kept():
    # 100 px radius: ~7,850 um2, over the exemption -- no droplet is this big,
    # and large veins are the ones most often washed clean.
    assert _confirm(_lumen_image(100, with_cells=False), 100)


def test_hole_in_a_blood_pool_is_not_a_vessel():
    img = _canvas()
    pool = _disc_mask(img.shape, 400, 200, 120)
    img[pool] = (190, 70, 70)
    img[_disc_mask(img.shape, 400, 200, 40)] = VOID
    _, vessels, _, _ = find_vessels(img, np.ones(img.shape[:2], bool), _cfg(), UM_PX, 4.0)
    assert vessels == [], vessels


def test_red_stain_everywhere_does_not_cost_veins():
    # R22-354: eosin red enough that ordinary cytoplasm passes the blood
    # colour test. The collar then reads "blood", but no more than the
    # parenchyma does, and the vein must stay.
    img = _canvas(colour=(190, 70, 70))
    img[_disc_mask(img.shape, 400, 200, 40)] = VOID
    _, vessels, _, _ = find_vessels(img, np.ones(img.shape[:2], bool), _cfg(), UM_PX, 4.0)
    assert len(vessels) == 1, vessels


def test_collar_with_no_nuclei_does_not_crash_the_split():
    # Ratio 0 -> log(0) = -inf -> Otsu raised and the whole slide failed.
    img = _canvas((400, 1600))
    for cx in (200, 600, 1000, 1400):
        img[_disc_mask(img.shape, cx, 200, 40)] = VOID
    _, vessels, cut, _ = find_vessels(img, np.ones(img.shape[:2], bool), _cfg(), UM_PX, 4.0)
    assert len(vessels) == 4 and np.isfinite(cut), (len(vessels), cut)


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"  ok    {name}")
            except AssertionError as e:
                fails += 1
                print(f"  FAIL  {name}: {e}")
    print(f"\n{'all passed' if not fails else f'{fails} failed'}")
    sys.exit(1 if fails else 0)
