"""Large-droplet vs small-droplet macrovesicular split (`features/steatosis/subtype.py`).

Runs under plain python (no pytest needed):

    python tests/test_subtype.py

What is pinned, and why each one fails silently if it breaks:

  * the split PARTITIONS macro: Ld + Sd area equals macro area exactly, and
    MICRO droplets pass through untouched -- otherwise turning the split on
    would change the headline macro number;
  * the cut is inclusive at the boundary and the stored histogram edges hold
    the default cut exactly, so the survey's Ld/Sd columns and the offline
    re-derivation from the histogram agree;
  * the size x axis tally conserves fat and tissue, puts off-axis material in
    its own column, and honours tile ownership -- the same contract as
    `core.zonation.tally_tile`, whose per-bin macro area it must reproduce;
  * the core ratio reads bins 5-7 over 2-4 and nothing else, so the vessel-wall
    bins cannot leak back in (docs/STEATOSIS_ZONATION.md §3b);
  * the displacement test calls a flattened nucleus lying ALONG a droplet's rim
    displaced, and neither a round nucleus nor a flat one pointing at the
    droplet -- the geometry the diameter cut is validated against;
  * an unknown key in configs/subtype.yaml is an error, not a silent default.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mashpath.core.zonation import NO_BIN, ZoneMap, tally_tile  # noqa: E402
from mashpath.features.steatosis.detect import MACRO, MICRO, Droplet  # noqa: E402
from mashpath.features.steatosis.subtype import (  # noqa: E402
    DIAMETER_EDGES_UM, MACRO_LARGE, MACRO_SMALL, N_AXIS, OFF_AXIS, SubtypeConfig,
    core_ratio, cut_index, cut_is_exact, diameter_bin, load_subtype_config, profile,
    rim_nuclei, split_droplets, subtype_of, subtype_rows, tally_size_axis)


def _drop(d_um, klass=MACRO, cx=10.0, cy=10.0):
    a = np.pi * (d_um / 2) ** 2
    return Droplet(klass, a, d_um, 0.9, 0.95, cx, cy, False)


def test_cut_is_inclusive_and_default_is_twelve():
    cfg = SubtypeConfig()
    assert abs(cfg.cut_um() - 11.75) < 1e-9, cfg.cut_um()
    assert load_subtype_config(ROOT / "configs/subtype.yaml").cut_um() == 12.0
    assert subtype_of(12.0, 12.0) == MACRO_LARGE
    assert subtype_of(11.999, 12.0) == MACRO_SMALL


def test_split_partitions_macro_and_leaves_micro_alone():
    ds = [_drop(d) for d in (7.2, 9.0, 11.9, 12.0, 15.0, 30.0)] + [_drop(4.0, MICRO)]
    out = split_droplets(ds, 12.0)
    assert [d.klass for d in out] == [MACRO_SMALL] * 3 + [MACRO_LARGE] * 3 + [MICRO]
    macro = sum(d.area_um2 for d in ds if d.klass == MACRO)
    sub = sum(d.area_um2 for d in out if d.klass in (MACRO_LARGE, MACRO_SMALL))
    assert abs(macro - sub) < 1e-9
    assert out[-1] is ds[-1]


def test_histogram_edges_hold_the_cut_band_exactly():
    for c in range(8, 19):
        assert cut_is_exact(c), c
    assert DIAMETER_EDGES_UM[cut_index(12.0)] == 12.0
    # A 40 um2 droplet quantises a hair under 7.14 um; it is still bin 0.
    assert diameter_bin(7.10) == 0 and diameter_bin(7.14) == 0
    assert diameter_bin(11.99) == cut_index(12.0) - 1 and diameter_bin(12.0) == cut_index(12.0)
    assert diameter_bin(500.0) == len(DIAMETER_EDGES_UM) - 1
    large, small = subtype_rows(12.0)
    assert not (large & small).any() and (large | small).all()


def _bins_tile(size=64):
    """Left half on the axis (bins 0..N-1 by column band), right half off it."""
    b = np.full((size, size), NO_BIN, np.uint8)
    for c in range(size // 2):
        b[:, c] = min(c * N_AXIS // (size // 2), N_AXIS - 1)
    return b


def test_size_axis_tally_conserves_area_and_tissue():
    b = _bins_tile()
    tissue = np.ones_like(b, bool)
    ds = [_drop(9.0, cx=5, cy=5), _drop(20.0, cx=30, cy=5), _drop(14.0, cx=50, cy=5),
          _drop(4.0, MICRO, cx=10, cy=40)]
    st = tally_size_axis(b, tissue, ds, 0.25)
    assert abs(st.tissue.sum() - 64 * 64 * 0.25) < 1e-9
    assert abs(st.tissue[OFF_AXIS] - 32 * 64 * 0.25) < 1e-9
    macro = sum(d.area_um2 for d in ds if d.klass == MACRO)
    assert abs(st.area.sum() - macro) < 1e-9 and st.count.sum() == 3
    assert st.area[:, OFF_AXIS].sum() == ds[2].area_um2      # x=50 is off-axis
    assert abs(st.micro_area.sum() - ds[3].area_um2) < 1e-9


def test_size_axis_tally_honours_ownership():
    b = _bins_tile()
    tissue = np.ones_like(b, bool)
    st = tally_size_axis(b, tissue, [], 0.25, own=(0, 0, 16, 64))
    assert abs(st.tissue.sum() - 16 * 64 * 0.25) < 1e-9


def test_matches_zonation_tally_per_bin():
    """Summed over diameter rows, the histogram is the zonation module's own
    per-bin macro tally -- so subtype profiles and the shipped macro profile
    are the same measurement split two ways."""
    size, cell = 64, 8.0
    g = size // int(cell)
    axis = np.tile(np.linspace(0.02, 0.98, g, dtype=np.float32), (g, 1))
    zones = np.ones((g, g), np.uint8)
    zm = ZoneMap(zones, axis, cell)
    tissue = np.ones((size, size), bool)
    ds = [_drop(d, cx=x, cy=20) for d, x in ((8, 3), (13, 17), (25, 33), (10, 60))]
    zt = tally_tile(zm, 0, 0, size, tissue, ds, 0.25)
    st = tally_size_axis(zm.tile_bins(0, 0, size, size), tissue, ds, 0.25)
    for k in range(N_AXIS):
        assert abs(zt.bin_fat_um2.get((MACRO, k), 0.0) - st.area[:, k].sum()) < 1e-9, k
        assert abs(zt.bin_tissue_um2.get(k, 0.0) - st.tissue[k]) < 1e-9, k


def test_core_ratio_uses_only_the_core_bins():
    p = np.array([9, 9, 1, 1, 1, 2, 2, 2, 9, 9], float)
    assert abs(core_ratio(p) - 2.0) < 1e-12
    p2 = p.copy(); p2[[0, 1, 8, 9]] = [0, 50, 0, 50]
    assert core_ratio(p2) == core_ratio(p)
    assert np.isnan(core_ratio(np.zeros(10)))
    p3 = p.copy(); p3[6] = np.nan
    assert np.isnan(core_ratio(p3))


def test_profile_is_fat_over_tissue_per_bin():
    area = np.zeros((len(DIAMETER_EDGES_UM), N_AXIS + 1)); area[0, 2] = 5; area[-1, 2] = 5
    tissue = np.zeros(N_AXIS + 1); tissue[2] = 100; tissue[OFF_AXIS] = 1e6
    large, small = subtype_rows(12.0)
    assert profile(area, tissue, slice(None))[2] == 0.1
    assert profile(area, tissue, large)[2] == 0.05 and profile(area, tissue, small)[2] == 0.05
    assert np.isnan(profile(area, tissue, slice(None))[3])


def _disc(shape, cy, cx, r):
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    return (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r


def _ellipse(shape, cy, cx, ry, rx):
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    return ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 <= 1


def test_displacement_geometry():
    cfg = SubtypeConfig()
    shape = (200, 200)
    drop = _disc(shape, 100, 100, 30)        # 30 um diameter at 0.5 um/px
    def call(ry, rx):
        nuc = np.zeros(shape, np.int32)
        nuc[_ellipse(shape, 100, 100 + 30 + rx + 1, ry, rx)] = 1
        r = rim_nuclei(drop, nuc, 0.5, cfg)
        assert len(r) == 1, r
        return r[0]
    assert call(9, 4).displaced                       # crescent along the rim
    assert not call(4, 9).displaced                   # flat, but pointing at it
    assert not call(6, 6).displaced                   # round nucleus
    # Too small to be a hepatocyte nucleus (endothelial): not counted at all.
    nuc = np.zeros(shape, np.int32); nuc[_ellipse(shape, 100, 133, 3, 1.5)] = 1
    assert rim_nuclei(drop, nuc, 0.5, cfg) == []
    # Not touching: 10 um away.
    nuc = np.zeros(shape, np.int32); nuc[_ellipse(shape, 100, 155, 9, 4)] = 1
    assert rim_nuclei(drop, nuc, 0.5, cfg) == []


def test_unknown_config_key_is_an_error():
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        f.write("subtype:\n  large_diamter_um: 14\n")
    try:
        load_subtype_config(f.name)
    except KeyError:
        return
    finally:
        Path(f.name).unlink()
    raise AssertionError("typo in subtype.yaml was silently ignored")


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
