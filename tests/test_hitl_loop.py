"""The expert loop end to end on a synthetic dataset: select -> package ->
serve -> ingest/agreement -> refine -> fine-tune -> report, plus the reward
model and the one Keras behaviour the fine-tuner is built around.

    .venv/bin/python tests/test_hitl_loop.py            # ~2 min on a laptop CPU

No pytest needed (none in the venv), same runner as tests/test_unet.py. The
fixture is 4 batches x 2 slides x 3 tiles of 128 px pink with white discs
(droplets) and white streaks (vessel-like), labelled by the REAL teacher
enumeration so candidate ids, apply.refine and the trainer all agree.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("KERAS_BACKEND", "tensorflow")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from mashpath.hitl import agreement, schema  # noqa: E402
from mashpath.hitl import select as sel  # noqa: E402

BATCHES = ("bA", "bB", "bC", "2026-04-20_CCl4_HE")
_FIX: dict = {}


def _draw(seed: int, n_fat: int, n_vessel: int, size: int = 128) -> np.ndarray:
    import cv2
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size, 3), np.uint8)
    img[:] = (205, 120, 165)
    noise = rng.normal(0, 6, img.shape)
    img = np.clip(img + noise, 0, 255).astype(np.uint8)
    # Droplets on a jittered grid so they never fuse: a fused pair fails the
    # teacher's shape tests and the fixture would have no accepted droplets.
    cells = [(x, y) for y in range(20, size - 10, 30) for x in range(20, size - 10, 30)]
    for i in rng.permutation(len(cells))[:n_fat]:
        x, y = cells[i]
        c = (int(x + rng.integers(-3, 4)), int(y + rng.integers(-3, 4)))
        cv2.circle(img, c, int(rng.integers(7, 10)), (246, 244, 245), -1)
    for _ in range(n_vessel):
        p = rng.integers(10, size - 10, 2)
        q = np.clip(p + rng.integers(-40, 40, 2), 5, size - 5)
        cv2.line(img, tuple(int(v) for v in p), tuple(int(v) for v in q), (244, 240, 242), 5)
    return img


def fixture() -> Path:
    """Build once per process: images, teacher labels, confidence, tissue."""
    if "root" in _FIX:
        return _FIX["root"]
    import cv2
    from mashpath.hitl.candidates import enumerate_tile
    from mashpath.hitl.config import teacher_fat_config
    root = Path(tempfile.mkdtemp(prefix="hitl_ds_"))
    for d in ("images", "labels", "confidence", "tissue"):
        (root / d).mkdir()
    (root / "relabel.json").write_text(json.dumps({"configs": ["configs/default.yaml"]}))
    cfg = teacher_fat_config(root)
    rows, k = [], 0
    for b in BATCHES:
        neg = b.endswith("CCl4_HE")
        for s in range(2):
            slide = f"{b}_s{s}"
            for t in range(3):
                k += 1
                tid = f"{slide}__tile_x{t:03d}"
                rgb = _draw(k, 1 if neg else 6 + t, 1 if neg else 2)
                tissue = np.ones(rgb.shape[:2], bool)
                tc = enumerate_tile(rgb, tissue, cfg, 0.4953)
                conf = (tc.votes.astype(np.float32) / tc.n_members * 255).round().astype(np.uint8)
                cv2.imwrite(str(root / "images" / f"{tid}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                cv2.imwrite(str(root / "labels" / f"{tid}.png"), tc.label.astype(np.uint8) * 255)
                cv2.imwrite(str(root / "confidence" / f"{tid}.png"), conf)
                cv2.imwrite(str(root / "tissue" / f"{tid}.png"), np.full(rgb.shape[:2], 255, np.uint8))
                lp = int(tc.label.sum())
                rows.append({"id": tid, "cohort": "negative" if neg else "positive", "slide": slide,
                             "tile_x": t, "tile_y": 0, "tile_size": 128, "mpp": 0.4953,
                             "tissue_fraction": 1.0, "fat_fraction": lp / 128 ** 2,
                             "label_px": lp, "unanimous_px": int((conf == 255).sum()),
                             "any_px": int((conf > 0).sum()), "contested_of_label": 0.0,
                             "is_negative": neg, "batch": b, "diet": "unknown"})
    pd.DataFrame(rows).to_csv(root / "manifest.csv", index=False)
    _FIX["root"] = root
    return root


def _work() -> Path:
    if "work" not in _FIX:
        _FIX["work"] = Path(tempfile.mkdtemp(prefix="hitl_work_"))
    return _FIX["work"]


def _round(name="r1", reviewers=2, n_active=6) -> tuple[Path, pd.DataFrame]:
    root, w = fixture(), _work()
    man = pd.read_csv(root / "manifest.csv")
    ref = sel.build_reference(man, n=4, seed=0)
    ref.to_csv(w / "reference_set.csv", index=False)
    (w / "reference_ids.txt").write_text("\n".join(ref["tile_id"]) + "\n")
    cfg = sel.SelectConfig(n_active=n_active, reviewers=reviewers, overlap=0.5,
                           max_per_slide=2, tta=False, seed=0)
    scored = sel.score_pool(man, root, None, cfg, verbose=False)
    m = sel.select_round(scored, cfg, ref)
    m["round"] = name
    (w / "rounds" / name).mkdir(parents=True, exist_ok=True)
    m.to_csv(w / "rounds" / name / "manifest.csv", index=False)
    (w / "rounds" / name / "round.json").write_text(json.dumps({"teacher": sel.teacher_of(root)}))
    return w, m


# ---- selection ----------------------------------------------------------------

def test_reference_set_is_stratified_one_tile_per_slide():
    man = pd.read_csv(fixture() / "manifest.csv")
    ref = sel.build_reference(man, n=4, seed=0)
    assert len(ref) == 4, len(ref)
    assert ref["slide"].is_unique, "two reference tiles from one slide"
    assert ref["batch"].nunique() == 4, ref["batch"].tolist()


def test_round_manifest_roles_slots_and_exclusions():
    w, m = _round()
    ref = pd.read_csv(w / "reference_set.csv")
    for s in (1, 2):
        got = set(m[(m.slot == s) & m.role.str.startswith("reference")].tile_id)
        assert got == set(ref.tile_id), f"slot {s} is missing reference tiles"
    work = m[~m.role.str.startswith("reference")]
    assert not set(work.tile_id) & set(ref.tile_id), "a reference tile was also selected as work"
    assert (work.groupby("tile_id").slot.nunique() > 1).any(), "overlap produced no double reads"
    assert work.drop_duplicates("tile_id").groupby("slide").size().max() <= 2
    assert {"active", "negative", "random"} & set(work.role)
    # a later round never re-sends an earlier round's work tiles
    excl = sel.excluded_ids(w / "rounds", "r2")
    assert set(work.tile_id) <= excl


def test_disagreement_is_damped_on_specks():
    df = pd.DataFrame({"label_px": [5, 5000], "pred_label_px": [3, 4000],
                       "dice_vs_teacher": [0.0, 0.5], "pred_fat_fraction": [0.0, 0.1],
                       "fat_fraction": [0.0, 0.12]})
    s = sel.disagreement_score(df)
    assert s[1] > s[0], "a 5-pixel speck outranked a real disagreement"


def test_active_picks_come_from_the_tta_shortlist():
    """A tile outside the TTA shortlist has no uncertainty, and its score is
    renormalised over the other two components -- a different scale. Found by
    running TTA for real: such tiles outranked scored ones."""
    rng = np.random.default_rng(0)
    n = 200
    df = pd.DataFrame({"id": [f"t{i}" for i in range(n)], "slide": [f"s{i % 40}" for i in range(n)],
                       "batch": ["bA", "bB"] * (n // 2), "fat_fraction": rng.random(n) * .1,
                       "tile_size": 512, "tissue_fraction": 1.0, "any_px": rng.integers(0, 5000, n),
                       "unanimous_px": 0, "label_px": rng.integers(0, 5000, n),
                       "pred_label_px": rng.integers(0, 5000, n), "dice_vs_teacher": rng.random(n),
                       "pred_fat_fraction": rng.random(n) * .1, "is_negative": False,
                       "cohort": "positive"})
    df["s_contested"] = sel.contested_score(df)
    df["s_disagreement"] = sel.disagreement_score(df)
    df["entropy"] = np.nan
    df["tta_std"] = 0.0
    df.loc[df.index[:40], "entropy"] = rng.random(40)
    df["s_uncertainty"] = sel._rank01(df["entropy"] + df["tta_std"])
    cfg = sel.SelectConfig(n_active=20, negative_fraction=0, random_fraction=0, max_per_slide=5)
    df["score"] = sel.combine(df, cfg)
    m = sel.select_round(df, cfg)
    assert m["s_uncertainty"].notna().all(), m["s_uncertainty"].isna().sum()


# ---- package + server ------------------------------------------------------------

def _package():
    if "pkg" in _FIX:
        return _FIX["pkg"]
    from mashpath.hitl.serve import build_package
    w, m = _round()
    pkg = build_package("r1", fixture(), w / "rounds", pairs=3, bundle_cache=w / "bundles",
                        verbose=False)
    _FIX["pkg"] = (w, m, pkg)
    return _FIX["pkg"]


def test_package_is_static_and_blind():
    w, m, pkg = _package()
    data = (pkg / "data.js").read_text()
    assert data.startswith("window.HITL = ")
    d = json.loads(data[data.index("{"):data.index(";\n")])
    assert len(d["tiles"]) == m.tile_id.nunique()
    assert set(d["order"]) == {"1", "2"}
    b = (pkg / "bundles" / "t0001.js").read_text()
    assert b.startswith('HITL_BUNDLE("t0001",')
    assert '"slide"' not in b and '"batch"' not in b, "bundle leaks the slide/batch"
    assert all(Path(pkg / t["image"]).name.startswith("t") for t in d["tiles"])
    for p in d["pairs"]:
        assert not str(m.set_index("tile_id").role.get(p["tile_id"], "")).startswith("reference")
    html = (pkg / "index.html").read_text()
    import re
    js = (pkg / "app.js").read_text()
    assert not re.search(r"fetch\(\s*[`'\"](?:\./)?(?:data|bundles|tiles|pairs)", js), \
        "the app must not fetch its data (file:// would break)"
    assert set(re.findall(r"fetch\(\s*[`'\"]([a-z/]+)", js)) <= {"api/ping"}, \
        "only the server probe and the api() helper may fetch"
    assert '<script src="data.js">' in html


def test_app_js_parses():
    import subprocess
    node = shutil.which("node")
    if not node:
        print("    (node not installed; skipped)")
        return
    r = subprocess.run([node, "-e", "new Function(require('fs').readFileSync(process.argv[1],'utf8'))",
                        str(REPO / "mashpath/hitl/app/app.js")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def _post(url, body):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def _rec(tid, who="path:AA", objects=(), kind="pathologist", round_="r1", **kw):
    return schema.Correction(tile_id=tid, reviewer_id=who, reviewer_kind=kind, round=round_,
                             teacher=sel.teacher_of(fixture()),
                             objects=[schema.ObjectVerdict(i, v) for i, v in objects], **kw)


def test_server_appends_validates_and_resumes():
    from dataclasses import asdict
    from mashpath.hitl.serve import make_server
    w, m, pkg = _package()
    srv = make_server("r1", w / "rounds", w / "prefs", pkg, port=0)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{port}"
    try:
        with urllib.request.urlopen(base + "/api/ping") as r:
            assert json.loads(r.read())["ok"]
        tid = m.tile_id.iloc[0]
        code, j = _post(base + "/api/corrections", [asdict(_rec(tid, seconds=12.5, client="test"))])
        assert code == 200 and j["written"] == 1, j
        assert (w / "rounds" / "r1" / "path_AA.jsonl").exists()
        bad = asdict(_rec(tid)); bad["confidence"] = 9
        assert _post(base + "/api/corrections", [bad])[0] == 400
        assert _post(base + "/api/corrections", [asdict(_rec("not_a_tile"))])[0] == 400
        assert _post(base + "/api/corrections", [asdict(_rec(tid, round_="r9"))])[0] == 400
        with urllib.request.urlopen(base + "/api/records?reviewer=path%3AAA") as r:
            got = json.loads(r.read())
        assert [c["tile_id"] for c in got["corrections"]] == [tid]
        assert got["corrections"][0]["seconds"] == 12.5
        d = json.loads((pkg / "data.js").read_text().split("= ", 1)[1].split(";\n")[0])
        if d["pairs"]:
            pr = d["pairs"][0]
            code, _ = _post(base + "/api/preferences", [{
                "pair_id": pr["pair_id"], "tile_id": pr["tile_id"], "reviewer_id": "path:AA",
                "reviewer_kind": "pathologist", "round": "r1", "first_source": pr["first"]["source"],
                "second_source": pr["second"]["source"], "choice": "second", "shown_left": "second"}])
            assert code == 200
        with urllib.request.urlopen(base + "/../../etc/passwd") as r:
            assert False, "path traversal served a file"
    except urllib.error.HTTPError as e:
        assert e.code == 404
    finally:
        srv.shutdown()
        # the round's corrections file is the only thing this test should leave
        (w / "rounds" / "r1" / "path_AA.jsonl").unlink(missing_ok=True)


# ---- ingest + agreement -----------------------------------------------------------

def _cands(tid):
    from mashpath.hitl.candidates import tile_candidates
    return tile_candidates(tid, fixture())[1].candidates


def test_identical_reviewers_agree_perfectly_and_a_noisy_one_ranks_worst():
    w, m = _round()
    ref = pd.read_csv(w / "reference_set.csv").tile_id.tolist()
    recs = []
    rng = np.random.default_rng(0)
    for tid in ref:
        cs = _cands(tid)
        macro = [c.id for c in cs if c.teacher_class == "macro"]
        other = [c.id for c in cs if c.teacher_class != "macro"]
        truth = ([(macro[0], "vessel")] if macro else []) + ([(other[0], "fat_macro")] if other else [])
        recs += [_rec(tid, "path:AA", truth), _rec(tid, "path:BB", truth)]
        noisy = truth + [(c.id, "fat_macro" if c.teacher_class != "macro" else "clearing")
                         for c in cs if rng.random() < 0.6]
        recs.append(_rec(tid, "path:CC", noisy))
    res = agreement.run(recs, fixture())
    ob = res["objects"].set_index(["a", "b"])
    assert ob.loc[("path:AA", "path:BB"), "kappa_fat"] == 1.0
    px = res["pixels"]
    assert (px[(px.a == "path:AA") & (px.b == "path:BB")].dice == 1.0).all()
    vc = res["vs_consensus"]
    assert vc.iloc[0].reviewer == "path:CC", vc
    cons = agreement.consensus_records(res["views"], "r1")
    assert len(cons) == len(ref)
    for c in cons:
        c.validate()
        got = {(o.object_id, o.verdict) for o in c.objects}
        exp = {o for o in [(x.object_id, x.verdict) for r in recs if r.tile_id == c.tile_id
                           and r.reviewer_id == "path:AA" for x in r.objects]}
        assert exp <= got, (c.tile_id, got, exp)
    _FIX["ref_recs"] = recs


def test_kappa_edge_cases():
    assert agreement.cohen_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0
    assert np.isnan(agreement.cohen_kappa([1, 1], [1, 1]))
    assert agreement.cohen_kappa([1, 0, 1, 0], [0, 1, 0, 1]) < 0
    t = np.array([[0, 3], [3, 0], [0, 3]])
    assert agreement.fleiss_kappa(t) == 1.0


def test_ingest_inbox_dedups_and_builds_a_reference_without_model_reviewers():
    from mashpath.hitl import ingest
    w, m = _round()
    if "ref_recs" not in _FIX:
        test_identical_reviewers_agree_perfectly_and_a_noisy_one_ranks_worst()
    recs = _FIX["ref_recs"]
    inbox = w / "inbox"; inbox.mkdir(exist_ok=True)
    (inbox / "aa.jsonl").write_text("".join(r.to_json() + "\n" for r in recs if r.reviewer_id == "path:AA")
                                    + "this is not json\n")
    st = ingest.ingest_inbox(inbox, w / "rounds", w / "prefs", "r1")
    assert st["corrections"] == sum(r.reviewer_id == "path:AA" for r in recs) and len(st["errors"]) == 1
    (inbox / "again.jsonl").write_text((inbox / "ingested" / "aa.jsonl").read_text())
    st2 = ingest.ingest_inbox(inbox, w / "rounds", w / "prefs", "r1")
    assert st2["corrections"] == 0 and st2["duplicates"] == st["corrections"], st2
    others = [r for r in recs if r.reviewer_id != "path:AA"]
    schema.append(w / "rounds" / "r1" / "rest.jsonl", others)
    # a model reviewer on every reference tile must not make the reference
    model = [_rec(r.tile_id, "model:claude/x", [], kind="model") for r in recs if r.reviewer_id == "path:AA"]
    schema.append(w / "rounds" / "r1" / "model.jsonl", model)
    rc = ingest.main(["--round", "r1", "--root", str(fixture()), "--rounds-dir", str(w / "rounds"),
                      "--prefs-dir", str(w / "prefs"), "--out", str(w / "ingested"),
                      "--reference", str(w / "reference_set.csv"),
                      "--reference-out", str(w / "reference")])
    assert rc == 0
    rman = pd.read_csv(w / "reference" / "manifest.csv")
    assert len(rman) == 4 and (rman.n_reviewers == 3).all(), rman[["id", "n_reviewers"]]
    assert "model:claude/x" not in ";".join(rman.reviewers)
    assert not (w / "reference" / "images" / f"{rman.id[0]}.png").is_symlink(), \
        "reference images must be copies, so the set can travel to the cluster"
    assert (w / "ingested" / "consensus.jsonl").exists()
    rep = (w / "ingested" / "report.md").read_text()
    assert "path:CC" in rep and "Reference consensus" in rep


# ---- the Keras behaviour the fine-tuner is built around ------------------------------

def test_keras_fit_does_not_hand_sample_weight_to_a_function_loss():
    """Documents the fact about Keras 3 that `finetune.packed_loss` and
    `unet.pack_weights` exist for: under `fit`/`evaluate`, a plain-function
    loss is called as fn(y_true, y_pred), and the dataset's sample_weight only
    scales the scalar it returns. Every U-Net trained before 2026-10-16 was
    trained that way (docs/STEATOSIS_EXPERT_LOOP.md §9). If this starts
    failing, Keras changed; the packed path is unaffected either way."""
    import keras
    import tensorflow as tf
    seen = []

    def spy(y, p, sample_weight=None):
        seen.append(sample_weight is None)
        return keras.ops.mean((y - p) ** 2)
    inp = keras.layers.Input((4, 4, 1))
    mdl = keras.Model(inp, keras.layers.Conv2D(1, 1)(inp))
    mdl.compile("sgd", loss=spy)
    x = np.random.default_rng(0).random((2, 4, 4, 1)).astype("f4")
    w0 = np.zeros_like(x)
    l0 = mdl.evaluate(tf.data.Dataset.from_tensor_slices((x, x * 0, w0)).batch(2), verbose=0)
    assert set(seen) == {True}, "Keras now passes sample_weight into the loss"
    assert l0 == 0.0, "an all-zero weight no longer zeroes the batch"


def test_packed_loss_sees_its_weights_through_fit():
    from mashpath.train.finetune import packed_loss
    y = np.zeros((1, 8, 8, 1), "f4"); y[:, :2, :2] = 1
    p_bad = np.full((1, 8, 8, 1), 0.9, "f4")      # fat everywhere
    loss = packed_loss(1.0)
    one = np.ones_like(y)
    w_on = np.concatenate([y, one, y, one], -1)
    w_off = np.concatenate([y, one * 1e-6, y, one], -1)
    w_off[:, :2, :2, 1:2] = 1                      # only the true droplet counts in the BCE
    hi, lo = float(loss(w_on, p_bad)), float(loss(w_off, p_bad))
    assert hi > lo + 0.3, (hi, lo)


def test_packed_dice_is_not_blind_to_fat_on_unanimous_background():
    """A replay tile's soft target is 0 on every pixel the ensemble called
    background. The Dice term must still charge for fat predicted there --
    the per-pixel-weighted form it replaced did not."""
    from mashpath.train.finetune import packed_loss
    y = np.zeros((1, 16, 16, 1), "f4"); y[:, :3, :3] = 1
    good = y.copy()
    bad = y.copy(); bad[:, 8:14, 8:14] = 1        # invented, where v == 0
    one = np.ones_like(y)
    yt = np.concatenate([y, one, y, one], -1)      # v == label: a unanimous teacher
    d = float(packed_loss(1.0)(yt, bad)) - float(packed_loss(1.0)(yt, good))
    assert d > 0.5, f"36 invented px on a 9 px droplet cost {d:.3f}"
    # And a contested pixel (v == 0.5) is charged half as much as a unanimous one.
    v = y.copy(); v[:, 0, 0] = 0.5
    yt2 = np.concatenate([y, one, v, one], -1)
    assert float(packed_loss(1.0)(yt2, good)) > float(packed_loss(1.0)(yt, good))


# ---- refine + fine-tune -------------------------------------------------------------

def _base_checkpoint(held_out="bA") -> Path:
    import keras
    from mashpath.train.unet import UNetConfig, build_unet
    d = _work() / "base" / held_out
    if (d / "best.keras").exists():
        return d / "best.keras"
    d.mkdir(parents=True, exist_ok=True)
    cfg = UNetConfig(base_filters=4, depth=2, dropout=0.1)
    keras.utils.set_random_seed(0)
    m = build_unet(cfg)
    m.save(str(d / "best.keras"))
    (d / "config.json").write_text(json.dumps({**cfg.to_dict(), "held_out_batch": held_out}))
    return d / "best.keras"


def _refined() -> Path:
    from mashpath.hitl.apply import refine_dataset
    w, m = _round()
    out = w / "refined"
    if (out / "manifest.csv").exists():
        return out
    work = m[~m.role.str.startswith("reference")].drop_duplicates("tile_id")
    recs = []
    for tid in work.tile_id:
        cs = _cands(tid)
        macro = [c.id for c in cs if c.teacher_class == "macro"]
        recs.append(_rec(tid, "path:AA", [(macro[0], "vessel")] if macro else [], round_="r1"))
    (w / "corr").mkdir(exist_ok=True)
    schema.append(w / "corr" / "aa.jsonl", recs)
    refine_dataset([w / "corr"], out, fixture(), exclude=[w / "reference_ids.txt"], force=True)
    return out


def test_finetune_runs_keeps_lobo_and_records_provenance():
    from mashpath.train.finetune import FinetuneConfig, finetune_fold, report
    refined = _refined()
    w = _work()
    if not (w / "reference" / "manifest.csv").exists():
        test_ingest_inbox_dedups_and_builds_a_reference_without_model_reviewers()
    ck = _base_checkpoint("bA")
    cfg = FinetuneConfig(epochs=2, steps_per_epoch=2, batch_size=2, crop=64, min_dev_slides=1,
                         max_eval=12, augment="none", patience=2)
    out = w / "ft" / "bA"
    s = finetune_fold(ck, refined, out, cfg, reference=w / "reference", verbose=0,
                      source_root=fixture())
    for k in ("held_out_batch", "dice_vs_teacher", "floor", "expert", "base", "provenance", "forgetting"):
        assert k in s, k
    assert s["held_out_batch"] == "bA"
    cfgj = json.loads((out / "config.json").read_text())
    man = pd.read_csv(refined / "manifest.csv")
    fit_batches = set(man[man.hitl_reviewed.astype(str).str.lower() == "true"].batch) - {"bA"}
    assert cfgj["fit_corrected"] > 0 and fit_batches
    assert cfgj["heldout_corrected_excluded"] == int(((man.batch == "bA") & (man.hitl_reviewed.astype(str).str.lower() == "true")).sum())
    lin = json.loads((out / "lineage.json").read_text())
    assert lin["parent_sha12"] and lin["model_sha12"] and "path:AA" in lin["reviewers"]
    ex = pd.read_csv(out / "expert_eval.csv")
    assert {"dice_base", "dice_finetuned", "dice_teacher", "held_out"} <= set(ex.columns)
    md = report(w / "ft")
    assert "bA" in md and "Worst held-out batch" in md


def test_finetune_refuses_a_reference_tile_in_training():
    from mashpath.train.finetune import FinetuneConfig, finetune_fold
    refined = _refined()
    w = _work()
    bad = w / "refined_leaky"
    if bad.exists():
        shutil.rmtree(bad)
    shutil.copytree(refined, bad, symlinks=True)
    man = pd.read_csv(bad / "manifest.csv")
    leak = pd.read_csv(fixture() / "manifest.csv")
    ref = set(pd.read_csv(w / "reference" / "manifest.csv").id)
    man = pd.concat([man, leak[leak.id.isin(ref)].assign(hitl_reviewed=False)], ignore_index=True)
    man.to_csv(bad / "manifest.csv", index=False)
    try:
        finetune_fold(_base_checkpoint("bA"), bad, w / "ft_leak", FinetuneConfig(epochs=1),
                      reference=w / "reference", verbose=0, source_root=fixture())
    except ValueError as e:
        assert "reference tiles" in str(e)
    else:
        raise AssertionError("trained with reference tiles in the manifest")


# ---- reward model -------------------------------------------------------------------

def test_preference_record_validates():
    from mashpath.hitl.reward import Preference
    p = Preference("r1:p1", "t", "path:AA", "pathologist", "r1", "teacher@v4", "run:x", "first")
    p.validate()
    for bad in ({"choice": "left"}, {"shown_left": "a"}, {"reviewer_kind": "human"}):
        q = Preference(**{**p.__dict__, **bad})
        try:
            q.validate()
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad}")


def test_reward_weights_are_mean_one_and_clipped():
    from mashpath.hitl.reward import reward_weights
    s = pd.DataFrame({"id": list("abcd"), "reward": [-10.0, 0.0, 0.1, 10.0]})
    w = reward_weights(s, beta=1.0)
    assert w.min() >= 0.25 and w.max() <= 4.0 and w["d"] > w["a"]


def test_reward_model_learns_an_obvious_preference():
    """first = the teacher's label, second = the same plus a slab of invented
    fat over plain tissue. A reward model that cannot learn this cannot learn
    anything a pathologist will tell it."""
    from mashpath.hitl.reward import Pair, train_reward
    import cv2
    root = fixture()
    man = pd.read_csv(root / "manifest.csv")
    rng = np.random.default_rng(0)
    pairs = []
    for tid in man.id:
        lab = cv2.imread(str(root / "labels" / f"{tid}.png"), 0) > 127
        for k in range(3):
            bad = lab.copy()
            y, x = rng.integers(0, 80, 2)
            bad[y:y + 48, x:x + 48] = True
            first_good = bool(k % 2)
            pairs.append(Pair(tid, lab if first_good else bad, bad if first_good else lab,
                              1.0 if first_good else 0.0))
    meta = train_reward(pairs, root, _work() / "rm", size=64, epochs=25, lr=3e-3, verbose=0)
    assert meta["train_accuracy"] >= 0.8, meta["train_accuracy"]


def main() -> int:
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_")]
    failed = 0
    t0 = time.time()
    for name, fn in tests:
        t = time.time()
        try:
            fn()
            print(f"  PASS {name}  ({time.time() - t:.1f} s)", flush=True)
        except Exception as exc:  # noqa: BLE001
            import traceback
            failed += 1
            print(f"  FAIL {name}: {type(exc).__name__}: {exc}", flush=True)
            traceback.print_exc()
    print(f"\n{len(tests) - failed}/{len(tests)} passed in {time.time() - t0:.0f} s")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
