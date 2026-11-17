"""The loop with ONE pathologist: a capped reference round, blind repeats,
a single-reader reference, repeat-read reliability, the practice fields in
the package, and the accuracy ledger.

    .venv/bin/python tests/test_hitl_single_reader.py        # ~1 min, CPU

Reuses the synthetic fixture of tests/test_hitl_loop.py.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("KERAS_BACKEND", "tensorflow")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))

from test_hitl_loop import BATCHES, _cands, _rec, fixture  # noqa: E402

from mashpath.hitl import schema  # noqa: E402
from mashpath.hitl import select as sel  # noqa: E402

_W: dict = {}


def work() -> Path:
    if "w" not in _W:
        _W["w"] = Path(tempfile.mkdtemp(prefix="hitl_single_"))
    return _W["w"]


def _scored(root):
    man = pd.read_csv(root / "manifest.csv")
    cfg = sel.SelectConfig(n_active=4, reviewers=1, tta=False, seed=0, max_per_slide=3)
    return man, sel.score_pool(man, root, None, cfg, verbose=False), cfg


def test_reference_cap_spreads_over_batches_and_later_rounds_repeat():
    root = fixture()
    man, scored, cfg = _scored(root)
    ref = sel.build_reference(man, n=4, seed=0)            # one per batch
    cfg.reference_n = 2
    m1 = sel.select_round(scored, cfg, ref)
    new = m1[m1.role == "reference"]
    assert len(new) == 2 and new.batch.nunique() == 2, new[["tile_id", "batch"]]
    assert m1.slot.nunique() == 1 and not (m1.role == "reference_repeat").any()
    # round 2: the two unread reference tiles come, plus one blind repeat
    cfg2 = sel.SelectConfig(n_active=4, reviewers=1, tta=False, seed=1, max_per_slide=3,
                            reference_n=2, reference_repeat=1)
    m2 = sel.select_round(scored, cfg2, ref, already_read_reference=set(new.tile_id),
                          exclude=set(m1.loc[~m1.role.str.startswith("reference"), "tile_id"]))
    assert set(m2.loc[m2.role == "reference", "tile_id"]) == set(ref.tile_id) - set(new.tile_id)
    rep = m2[m2.role == "reference_repeat"]
    assert len(rep) == 1 and rep.tile_id.iloc[0] in set(new.tile_id), rep
    # a repeat is a reference tile: never in the work set, every slot sees it
    assert not (set(rep.tile_id) & set(m2.loc[m2.role.isin(["active", "negative", "random"]), "tile_id"]))
    _W["ref"], _W["m1"], _W["m2"] = ref, m1, m2


def _write_round(name, m):
    w = work()
    d = w / "rounds" / name
    d.mkdir(parents=True, exist_ok=True)
    m = m.copy(); m["round"] = name
    m.to_csv(d / "manifest.csv", index=False)
    (d / "round.json").write_text(json.dumps({"teacher": sel.teacher_of(fixture())}))
    return d


def test_single_reader_reference_and_repeat_consistency():
    from mashpath.hitl import ingest
    if "m1" not in _W:
        test_reference_cap_spreads_over_batches_and_later_rounds_repeat()
    root, w = fixture(), work()
    ref, m1, m2 = _W["ref"], _W["m1"], _W["m2"]
    ref.to_csv(w / "reference_set.csv", index=False)
    d1 = _write_round("r1", m1)
    # one pathologist reads every field of round 1; on reference tiles she flips
    # the first accepted droplet to vessel
    recs = []
    for tid in m1.tile_id.unique():
        macro = [c.id for c in _cands(tid) if c.teacher_class == "macro"]
        recs.append(_rec(tid, "path:JS", [(macro[0], "vessel")] if macro else [], round_="r1", seconds=40))
    schema.append(d1 / "path_JS.jsonl", recs)
    rc = ingest.main(["--round", "r1", "--root", str(root), "--rounds-dir", str(w / "rounds"),
                      "--prefs-dir", str(w / "prefs"), "--out", str(w / "ingested" / "r1"),
                      "--reference", str(w / "reference_set.csv"),
                      "--reference-out", str(w / "reference" / "r1")])
    assert rc == 0
    rman = pd.read_csv(w / "reference" / "r1" / "manifest.csv")
    assert len(rman) == 2 and (rman.n_reviewers == 1).all(), rman[["id", "n_reviewers"]]
    assert set(rman.id) == set(m1.loc[m1.role == "reference", "tile_id"])
    summ = json.loads((w / "ingested" / "r1" / "summary.json").read_text())
    assert summ["reviewers"][0]["tiles"] == m1.tile_id.nunique()
    assert "repeats" not in summ, "round 1 has no repeats"

    # round 2: the repeat tile is read again, blind, and she changes her mind on it
    d2 = _write_round("r2", m2)
    rep_tid = m2.loc[m2.role == "reference_repeat", "tile_id"].iloc[0]
    recs2 = []
    for tid in m2.tile_id.unique():
        macro = [c.id for c in _cands(tid) if c.teacher_class == "macro"]
        if tid == rep_tid:
            objs = [(macro[0], "vessel"), (macro[1], "vessel")] if len(macro) > 1 else []
        else:
            objs = [(macro[0], "vessel")] if macro else []
        recs2.append(_rec(tid, "path:JS", objs, round_="r2", seconds=30))
    schema.append(d2 / "path_JS.jsonl", recs2)
    rc = ingest.main(["--round", "r2", "--root", str(root), "--rounds-dir", str(w / "rounds"),
                      "--prefs-dir", str(w / "prefs"), "--out", str(w / "ingested" / "r2"),
                      "--reference", str(w / "reference_set.csv"),
                      "--reference-out", str(w / "reference" / "r2")])
    assert rc == 0
    rep = pd.read_csv(w / "ingested" / "r2" / "repeats.csv")
    assert len(rep) == 1 and rep.reviewer.iloc[0] == "path:JS" and rep.tiles.iloc[0] == 1, rep
    macro = [c.id for c in _cands(rep_tid) if c.teacher_class == "macro"]
    if len(macro) > 1:
        assert rep.dice_mean.iloc[0] < 1.0, "a changed verdict must show as disagreement with herself"
    txt = (w / "ingested" / "r2" / "report.md").read_text()
    assert "Repeat reads" in txt
    # the reference now covers all four tiles (two per round), each with one reader
    rman2 = pd.read_csv(w / "reference" / "r2" / "manifest.csv")
    assert len(rman2) == 4 and (rman2.n_reviewers == 1).all(), rman2[["id", "n_reviewers"]]
    _W["ref_dir"] = w / "reference" / "r2"


def test_package_carries_practice_fields_outside_the_round():
    from mashpath.hitl.serve import build_package
    if "m1" not in _W:
        test_reference_cap_spreads_over_batches_and_later_rounds_repeat()
    root, w = fixture(), work()
    m1 = _W["m1"]
    _write_round("r1", m1)
    man = pd.read_csv(root / "manifest.csv")
    spare = [t for t in man["id"] if t not in set(m1.tile_id)][:2]
    spec = [{"tile_id": spare[0], "steps": [{"type": "enter", "text": "Press Enter."}]},
            {"tile_id": spare[1], "steps": [{"type": "verdict", "object_id": 1, "verdict": "vessel",
                                             "text": "hover, press 3"},
                                            {"type": "enter", "text": "Enter"}]}]
    (w / "practice.json").write_text(json.dumps(spec))
    pkg = build_package("r1", root, w / "rounds", pairs=0, bundle_cache=w / "bundles",
                        verbose=False, practice=w / "practice.json")
    data = (pkg / "data.js").read_text()
    d = json.loads(data[data.index("{"):data.index(";\n")])
    assert [p["key"] for p in d["practice"]] == ["p0001", "p0002"]
    assert d["practice"][1]["steps"][0]["object_id"] == 1
    assert (pkg / "tiles" / "p0001.png").exists() and (pkg / "bundles" / "p0002.js").exists()
    assert '"slide"' not in (pkg / "bundles" / "p0001.js").read_text()
    assert d["slots"] == [1]
    assert json.loads((pkg / "package.json").read_text())["practice"] == 2
    # a practice tile that is in the round is refused
    bad = [{"tile_id": m1.tile_id.iloc[0], "steps": []}]
    (w / "bad.json").write_text(json.dumps(bad))
    try:
        build_package("r1", root, w / "rounds", pairs=0, bundle_cache=w / "bundles",
                      verbose=False, practice=w / "bad.json")
        assert False, "a practice tile inside the round was accepted"
    except ValueError:
        pass
    # the server must refuse a record for a practice tile
    from mashpath.hitl.serve import Store
    st = Store(w / "rounds", w / "prefs", "r1", pkg)
    assert spare[0] not in st.tile_ids
    js = (REPO / "mashpath/hitl/app/app.js").read_text()
    assert "D.practice" in js and "finishPractice" in js and "if (S.practice)" in js


def test_ledger_scores_teacher_and_students_against_the_reference():
    from mashpath.hitl import ledger
    from mashpath.train.unet import UNetConfig, build_unet
    if "ref_dir" not in _W:
        test_single_reader_reference_and_repeat_consistency()
    root, w = fixture(), work()
    ref = _W["ref_dir"]
    # two untrained tiny students, one fold per batch, as a LOBO run dir would hold
    runs = {}
    for name, seed in (("s_a", 0), ("s_b", 1)):
        d = w / "unet" / name
        for b in BATCHES:
            (d / b).mkdir(parents=True, exist_ok=True)
            import keras
            keras.utils.set_random_seed(seed)
            build_unet(UNetConfig(base_filters=4, depth=2, dropout=0)).save(str(d / b / "best.keras"))
        runs[name] = d
    ledger.LEDGER = w / "ledger"
    ledger.FIG = w / "ledger" / "fig.png"
    summ = ledger.score_round("r2", ref, runs, root, min_area=0, n_boot=50, verbose=False,
                              ingested=w / "ingested" / "r2")
    got = summ[summ["round"] == "r2"].set_index("model")
    assert {"teacher", "s_a", "s_b"} <= set(got.index), got.index
    assert got.loc["teacher", "tiles"] == 4 and got.loc["s_a", "tiles"] == 4
    assert 0 <= got.loc["teacher", "dice"] <= 1 and got.loc["teacher", "dice_lo"] <= got.loc["teacher", "dice"] <= got.loc["teacher", "dice_hi"]
    assert pd.notna(got.loc["s_a", "delta_vs_teacher"]) and pd.isna(got.get("delta_vs_teacher", pd.Series()).get("teacher", np.nan))
    tiles = pd.read_csv(w / "ledger" / "tiles" / "r2.csv")
    assert len(tiles) == 12 and set(tiles.model) == {"teacher", "s_a", "s_b"}
    # idempotent: re-scoring replaces rows
    summ2 = ledger.score_round("r2", ref, runs, root, min_area=0, n_boot=50, verbose=False,
                               ingested=w / "ingested" / "r2")
    assert len(summ2) == 3
    rev = pd.read_csv(w / "ledger" / "reviewer.csv")
    assert len(rev) == 1 and rev.reviewer.iloc[0] == "path:JS" and rev.repeat_tiles.iloc[0] == 1, rev
    md = ledger.report(w / "ledger" / "ledger.md", w / "ledger" / "fig.png")
    assert "| r2 | s_a |" in md and "teacher" in md and "path:JS" in md
    assert (w / "ledger" / "fig.png").exists()


if __name__ == "__main__":
    import time
    import traceback
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            t0 = time.time()
            try:
                fn()
                print(f"ok    {name} ({time.time() - t0:.1f}s)")
            except Exception:  # noqa: BLE001
                fails += 1
                print(f"FAIL  {name}")
                traceback.print_exc()
    print("all passed" if not fails else f"{fails} failed")
    sys.exit(1 if fails else 0)
