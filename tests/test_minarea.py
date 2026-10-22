"""`mashpath.hitl.minarea` on synthetic masks: the component filter drops
only what is under the area, the threshold rule, and the Dice convention.

    .venv/bin/python -m pytest -q tests/test_minarea.py     # < 2 s
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from mashpath.hitl import student_eval  # noqa: E402
from mashpath.hitl.minarea import (choose, dice, filter_components,  # noqa: E402
                                   pooled_dice, summarise, tile_rows)

S = 64


def _scene():
    """Three components: 4 px, 36 px and 144 px, plus a probability map
    where the 36 px one is confident and the 4 px one is not."""
    m = np.zeros((S, S), bool)
    m[2:4, 2:4] = True              # 4 px
    m[10:16, 10:16] = True          # 36 px
    m[30:42, 30:42] = True          # 144 px
    prob = np.where(m, 0.6, 0.0).astype(np.float32)
    prob[10:16, 10:16] = 0.95
    return m, prob


def test_filter_removes_only_small_components():
    m, prob = _scene()
    assert filter_components(m, 0).sum() == 184
    assert filter_components(m, 5).sum() == 180          # the 4 px speck goes
    assert filter_components(m, 100).sum() == 144        # only the big one stays
    assert (filter_components(m, 100) == (m & ~np.pad(np.ones((16, 16), bool), ((0, S - 16), (0, S - 16))))).all()
    assert filter_components(m, 1000).sum() == 0
    # The prob gate keeps a small but confident component and still drops the unsure speck.
    gated = filter_components(m, 100, prob, 0.9)
    assert gated.sum() == 180 and not gated[2:4, 2:4].any()
    # Input is not modified.
    assert m.sum() == 184


def test_choose_is_argmax_mean_dice_ties_to_smaller():
    rows = []
    for a, d in ((0, 0.70), (25, 0.74), (50, 0.76), (100, 0.78), (150, 0.78), (200, 0.75)):
        rows.append({"variant": "area", "p": 0.0, "min_area": a, "batch": "all", "dice": d})
        rows.append({"variant": "area", "p": 0.0, "min_area": a, "batch": "B1", "dice": d + 0.1})  # ignored
        rows.append({"variant": "area_p", "p": 0.8, "min_area": a, "batch": "all", "dice": 0.99})  # ignored
    assert choose(pd.DataFrame(rows)) == 100


def test_dice_convention_matches_student_eval():
    e = np.zeros((8, 8), bool)
    a = e.copy()
    a[:2, :2] = True
    assert dice is student_eval.dice
    assert dice(e, e) == 1.0 and student_eval.dice(e, e) == 1.0
    assert dice(a, e) == 0.0 and dice(a, a) == 1.0
    assert pooled_dice(0, 0, 0) == 1.0 and pooled_dice(4, 4, 8) == 2 * 4 / 12
    # Through the tile table: an empty refined mask with an empty (filtered) prediction scores 1,
    # and the pooled delta vs N = 0 is what the filter buys.
    m, _ = _scene()
    speck = np.zeros((512, 512), bool)
    speck[:2, :2] = True                                    # 4 px of false fat on a fat-free tile
    big = np.zeros((512, 512), bool)
    big[100:124, 100:124] = True                            # 576 px droplet both agree on
    meta = pd.DataFrame([{"tile_id": "t_empty", "batch": "b", "slide": "s1", "tissue_px": 512 * 512, "lung": False},
                         {"tile_id": "t_fat", "batch": "b", "slide": "s2", "tissue_px": 512 * 512, "lung": False}])
    pred = {"t_empty": np.packbits(speck), "t_fat": np.packbits(big | speck)}
    ref = {"t_empty": np.packbits(np.zeros((512, 512), bool)), "t_fat": np.packbits(big)}
    rows = tile_rows(meta, pred, ref, None, areas=(0, 10))
    r = rows.set_index(["tile_id", "min_area"])["dice"]
    assert r[("t_empty", 0)] == 0.0 and r[("t_empty", 10)] == 1.0
    assert r[("t_fat", 0)] < 1.0 and r[("t_fat", 10)] == 1.0
    s = summarise(rows, n_boot=50).set_index(["batch", "min_area"])
    assert s.loc[("all", 0), "dice"] < s.loc[("all", 10), "dice"] == 1.0
    assert s.loc[("all", 10), "delta"] > 0 and s.loc[("all", 10), "empty_at_1"] == 1
    assert s.loc[("all", 0), "fat_bias_pp"] > 0 and s.loc[("all", 10), "fat_bias_pp"] == 0
