"""`mashpath.hitl.student_errors` on synthetic masks: the XOR partition is a
partition, the >= 50%-of-body object rule, and the size bins.

    .venv/bin/python -m pytest -q tests/test_student_errors.py     # < 2 s
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from mashpath.hitl.student_errors import (CATS, decompose, object_calls,  # noqa: E402
                                          object_fractions, size_bin)

S = 96


def _disc(cx: int, cy: int, r: int, shape=(S, S)) -> np.ndarray:
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    return (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r


def _scene():
    """Four candidates: 1 agreed, 2 missed by the student, 3 invented by the
    student (a candidate the consensus left out), 4 a macro droplet with a
    rim (full > body). Plus a student blob in no candidate at all."""
    full = np.zeros((S, S), np.int32)
    body = np.zeros((S, S), np.int32)
    for i, (cx, cy, r) in enumerate(((20, 20, 8), (60, 20, 6), (20, 60, 7), (64, 64, 9)), start=1):
        full[_disc(cx, cy, r + 1)] = i          # loosest-threshold component
        body[_disc(cx, cy, r)] = i              # label part / core
    cons = (body == 1) | (body == 2) | (body == 4)
    stu = (body == 1) | _disc(20, 20, 10) | (full == 3) | (body == 4) | _disc(84, 84, 4)
    return full, body, cons, stu


def test_decomposition_is_a_partition_of_the_xor():
    full, body, cons, stu = _scene()
    n = 4
    cf, sf = object_calls(cons, body, n), object_calls(stu, body, n)
    assert cf.tolist() == [False, True, True, False, True]
    assert sf.tolist() == [False, True, False, True, True]
    d = decompose(cons, stu, full, body, cf, sf, band_px=3, masks=True)
    xor = cons ^ stu
    assert sum(d[k] for k in CATS) == d["xor"] == int(xor.sum())
    # The category masks are disjoint and cover the XOR exactly.
    stack = np.stack([d["masks"][k] for k in CATS])
    assert np.array_equal(stack.any(0), xor)
    assert stack.sum(0).max() == 1
    # Every pixel of the missed disc is a missed-object pixel, and nothing else is.
    assert d["missed_object"] == int((body == 2).sum())
    # The student's version of candidate 3 (its full component) is invented-object.
    assert d["invented_object"] == int((full == 3).sum())
    # Disc 1 is agreed; the student's 2 px over-segmentation of it is boundary.
    assert d["boundary"] == int((_disc(20, 20, 10) & ~(body == 1)).sum())
    # The blob in no candidate, > 3 px from anything agreed, is invented_outside.
    assert d["invented_outside"] == int(_disc(84, 84, 4).sum())
    assert d["missed_nocand"] == 0 and d["missed_other"] == 0 and d["invented_partial"] == 0
    # The boundary carries its sign: here the student is loose, not tight.
    assert d["boundary_miss"] + d["boundary_inv"] == d["boundary"]
    assert d["boundary_miss"] == 0 and d["boundary_inv"] == d["boundary"]
    # A student chunk inside candidate 4's full component that covers < 50% of
    # its body is invented_partial, not invented_object (4 is agreed: its own
    # 3 px band takes the pixels next to the body, the rest is partial).
    stu2 = stu.copy()
    stu2[body == 4] = False
    stu2[full == 4] |= _disc(64, 64, 4)[full == 4]          # 1/5 of the body
    cf2, sf2 = object_calls(cons, body, n), object_calls(stu2, body, n)
    assert not sf2[4]
    d2 = decompose(cons, stu2, full, body, cf2, sf2, band_px=3)
    assert d2["missed_object"] == int((body == 2).sum()) + int(((body == 4) & ~_disc(64, 64, 4)).sum())
    assert d2["invented_partial"] == 0 and sum(d2[k] for k in CATS) == int((cons ^ stu2).sum())
    stu3 = stu.copy()
    stu3[full == 3] = False
    stu3[(full == 3) & _disc(20, 60, 3)] = True             # 9 of 153 px of candidate 3
    sf3 = object_calls(stu3, body, n)
    assert not sf3[3]
    d3 = decompose(cons, stu3, full, body, cf, sf3, band_px=3)
    assert d3["invented_partial"] == int(((full == 3) & _disc(20, 60, 3)).sum())
    assert d3["invented_object"] == 0
    # Random masks: still a partition, whatever the geometry.
    rng = np.random.default_rng(0)
    for _ in range(5):
        a, b = rng.random((S, S)) < 0.3, rng.random((S, S)) < 0.3
        cf, sf = object_calls(a, body, n), object_calls(b, body, n)
        dd = decompose(a, b, full, body, cf, sf)
        assert sum(dd[k] for k in CATS) == int((a ^ b).sum())


def test_object_rule_is_half_of_the_body():
    body = np.zeros((S, S), np.int32)
    body[10:20, 10:30] = 1          # 200 px body
    body[40:50, 10:30] = 2
    full = body.copy()
    full[8:22, 8:32] = np.where(full[8:22, 8:32] == 0, 1, full[8:22, 8:32])   # a rim on 1
    m = np.zeros((S, S), bool)
    m[10:20, 10:20] = True          # exactly 100 of 200 px of object 1
    m[40:50, 10:19] = True          # 90 of 200 px of object 2
    fr = object_fractions(m, body, 2)
    assert fr[0] == 0.0 and np.isclose(fr[1], 0.5) and np.isclose(fr[2], 0.45)
    calls = object_calls(m, body, 2)
    assert calls.tolist() == [False, True, False]
    # The rim alone (full minus body) does not make an object fat.
    rim = (full == 1) & (body == 0)
    assert object_calls(rim, body, 2).tolist() == [False, False, False]
    # An object with no pixels in the map is never fat and never divides by zero.
    assert object_calls(m, body, 3).tolist() == [False, True, False, False]


def test_size_bins_are_half_open():
    assert size_bin(0) == "<100" and size_bin(99) == "<100"
    assert size_bin(100) == "100-400" and size_bin(399) == "100-400"
    assert size_bin(400) == "400-1600" and size_bin(1599) == "400-1600"
    assert size_bin(1600) == ">1600" and size_bin(10 ** 6) == ">1600"


if __name__ == "__main__":
    for f in (test_decomposition_is_a_partition_of_the_xor, test_object_rule_is_half_of_the_body,
              test_size_bins_are_half_open):
        f()
        print("ok", f.__name__)
