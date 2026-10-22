"""`mashpath.hitl.microcalls`: the tile-call tally for `micro`, on synthetic
records only.

    .venv/bin/python -m pytest -q tests/test_microcalls.py     # < 2 s
    .venv/bin/python tests/test_microcalls.py                  # same, no pytest

  dedupe     within one (tile, reviewer, round) the LAST record wins as a
             whole -- a re-submit that omits `micro` leaves the read
             uncalled; another reviewer's read of the same tile is its own row.
  wilson     the interval is the textbook one, clipped to [0, 1], nan at n=0.
  kappa      Cohen's kappa on a toy table (po 0.7, pe 0.5 -> 0.4), and the
             linear-weighted variant forgives one-step disagreements more
             than two-step ones.
  end to end `run` on a two-reader toy round writes every table with the
             rates and A/B agreement the records imply.
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from mashpath.hitl import microcalls as M, schema  # noqa: E402


def _rec(tile, reviewer, round_="rX", created=1.0, **calls):
    return schema.Correction(tile_id=tile, reviewer_id=f"model:toy/{reviewer}", reviewer_kind="model",
                             round=round_, teacher="v4", tile_calls=calls, created=created,
                             confidence=3, notes="foamy lacy cytoplasm" if calls.get("micro") == "diffuse" else "")


def test_dedupe_last_record_wins_as_a_whole():
    recs = [
        _rec("t1", "reference_A_000", created=1.0, micro="diffuse", quality="ok"),
        _rec("t1", "reference_A_000", created=2.0, quality="ok"),            # re-submit, no micro
        _rec("t2", "reference_A_000", created=1.0, micro="none"),
        _rec("t2", "reference_A_000", created=3.0, micro="focal"),
        _rec("t1", "reference_B_000", created=1.0, micro="focal"),            # another reviewer: own row
    ]
    df = M.collect(recs)
    assert len(df) == 3
    a1 = df[(df.tile_id == "t1") & (df.reader == "reference_A")].iloc[0]
    assert pd.isna(a1.micro) and a1.quality == "ok"
    assert df[(df.tile_id == "t2")].iloc[0].micro == "focal"
    assert df[(df.tile_id == "t1") & (df.reader == "reference_B")].iloc[0].micro == "focal"
    assert M.reader_of("model:claude-opus-5.5/reference_A_003b") == "reference_A"
    assert M.reader_of("model:claude-opus-5.5/refine2_017") == "refine2"


def test_wilson_interval():
    lo, hi = M.wilson(5, 10)
    assert abs(lo - 0.2366) < 1e-3 and abs(hi - 0.7634) < 1e-3
    lo, hi = M.wilson(0, 10)
    assert lo == 0.0 and abs(hi - 0.2775) < 1e-3
    lo, hi = M.wilson(10, 10)
    assert abs(lo - 0.7225) < 1e-3 and hi == 1.0
    assert all(math.isnan(v) for v in M.wilson(0, 0))
    # wider at smaller n, and contains the point estimate
    assert (M.wilson(5, 10)[1] - M.wilson(5, 10)[0]) > (M.wilson(50, 100)[1] - M.wilson(50, 100)[0])
    assert M.wilson(3, 7)[0] < 3 / 7 < M.wilson(3, 7)[1]


def test_kappa_on_toy_table():
    # 20 items, 14 agree (7 yes-yes, 7 no-no), 6 disagree (3 + 3): po 0.7, pe 0.5
    a = ["y"] * 7 + ["n"] * 7 + ["y"] * 3 + ["n"] * 3
    b = ["y"] * 7 + ["n"] * 7 + ["n"] * 3 + ["y"] * 3
    assert abs(M.cohen_kappa(a, b) - 0.4) < 1e-9
    assert M.cohen_kappa(["x", "y", "z"], ["x", "y", "z"]) == 1.0
    assert abs(M.weighted_kappa([0, 1, 2, 0, 1, 2], [0, 1, 2, 0, 1, 2], 3) - 1.0) < 1e-9
    # one-step slips (none<->focal) are forgiven more than two-step ones (none<->diffuse)
    truth = [0, 1, 2] * 4
    one_step = [1, 0, 1, 0, 1, 2, 0, 1, 2, 0, 1, 2]
    two_step = [2, 1, 0, 0, 1, 2, 0, 1, 2, 0, 1, 2]
    assert M.weighted_kappa(truth, one_step, 3) > M.weighted_kappa(truth, two_step, 3)
    codes = {0: "none", 1: "focal", 2: "diffuse"}
    assert M.weighted_kappa(truth, one_step, 3) > M.cohen_kappa([codes[x] for x in truth], [codes[x] for x in one_step])


def test_fat_bins():
    assert [M.fat_bin(x) for x in (0.0, 0.004, 0.01, 0.049, 0.05, 0.3)] == ["0", "<1%", "1-5%", "1-5%", ">5%", ">5%"]
    assert [M.fat_bin(x, "r0") for x in (0.0, 0.005, 0.02, 0.9)] == ["<0.5%", "0.5-1.5%", "1.5-5%", ">5%"]
    assert M.fat_bin(float("nan")) == "unknown"


def test_end_to_end_rates_and_agreement():
    tiles = {f"t{i}": ("b1" if i < 4 else "b2", "positive" if i % 2 else "negative", [0.0, 0.002, 0.03, 0.1, 0.0, 0.2][i])
             for i in range(6)}
    manifest = pd.DataFrame([{"id": t, "slide": f"s_{b}", "batch": b, "cohort": c, "diet": "unknown", "fat_fraction": f}
                             for t, (b, c, f) in tiles.items()])
    A = ["diffuse", "focal", "none", "diffuse"]
    B = ["diffuse", "none", "none", "focal"]
    recs = [_rec(f"t{i}", "reference_A_000", micro=A[i], quality="ok", macro_large_present="yes") for i in range(4)]
    recs += [_rec(f"t{i}", "reference_B_000", micro=B[i], quality="ok", macro_large_present="no" if i == 0 else "yes")
             for i in range(4)]
    recs += [_rec("t4", "refine_000", micro="none", quality="nonliver"), _rec("t5", "refine_000", quality="ok")]
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "rounds" / "rX").mkdir(parents=True)
        schema.append(tmp / "rounds" / "rX" / "model_toy_reference_A_000.jsonl", recs[:4])
        schema.append(tmp / "rounds" / "rX" / "model_toy_reference_B_000.jsonl", recs[4:8])
        schema.append(tmp / "rounds" / "rX" / "model_toy_refine_000.jsonl", recs[8:])
        (tmp / "ds").mkdir()
        manifest.to_csv(tmp / "ds" / "manifest.csv", index=False)
        s = M.run(["rX"], tmp / "out", tmp / "rounds", tmp / "ds", figure=None, verbose=False)
        out = tmp / "out"
        tc = pd.read_csv(out / "tile_calls.csv")
        assert len(tc) == 10 and tc.micro.notna().sum() == 9
        assert set(tc.columns) >= {"tile_id", "slide", "batch", "cohort", "diet", "round", "reviewer", "micro",
                                   "macro_large_present", "macro_small_present", "quality", "fat_fraction"}
        bb = pd.read_csv(out / "micro_by_batch.csv")
        r = bb[(bb.slice == "all") & (bb.batch == "all") & (bb.cohort == "all")].iloc[0]
        # 9 called reads: diffuse 3, focal 2, none 4 -> any 5/9
        assert r.n_reads == 10 and r.n_micro_called == 9 and r.micro_any_n == 5
        assert abs(r.micro_any_frac - 5 / 9) < 1e-9 and r.micro_any_lo < 5 / 9 < r.micro_any_hi
        assert r.n_tiles == 6
        b2 = bb[(bb.slice == "all") & (bb.batch == "b2") & (bb.cohort == "all")].iloc[0]
        assert b2.n_reads == 2 and b2.n_micro_called == 1 and b2.micro_none_n == 1
        ag = json.loads((out / "reference_agreement.json").read_text())
        assert ag["n_tiles"] == 4 and ag["micro"]["n_both_called"] == 4
        assert abs(ag["micro"]["pct_agree"] - 50.0) < 1e-9             # t0, t2 agree
        assert abs(ag["micro_binary"]["pct_agree"] - 75.0) < 1e-9      # t3 diffuse/focal agree binary
        assert ag["micro"]["table"]["diffuse"]["focal"] == 1
        assert abs(ag["macro_large_present"]["pct_agree"] - 75.0) < 1e-9
        assert ag["quality"]["pct_agree"] == 100.0 and math.isnan(ag["quality"]["kappa"])   # one category only
        vf = pd.read_csv(out / "micro_vs_fat.csv")
        z = vf[(vf.binning == "spec") & (vf.slice == "all") & (vf.cohort == "all") & (vf.fat_bin == "0")].iloc[0]
        assert z.n_reads == 3 and z.n_micro_called == 3 and z.micro_diffuse_n == 2       # t0 twice, t4 once
        sl = pd.read_csv(out / "micro_by_slide.csv")
        assert set(sl.slide) == {"s_b1", "s_b2"}
        nv = pd.read_csv(out / "notes_vocabulary.csv").set_index("micro_call")
        assert nv.loc["diffuse", "foam"] == 1.0 and nv.loc["none", "foam"] == 0.0
        assert nv.loc["absent", "n_reads"] == 1
        # lower bound counts the uncalled read as none: 5 / 10 reads
        assert abs(r.micro_any_of_reads_frac - 0.5) < 1e-9
        assert s["n_reads"] == 10 and s["reference_agreement"]["n_tiles"] == 4


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
