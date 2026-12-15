"""A ranker of mined objects: how likely is an object the student calls fat to be NOT
macrovesicular fat, learned from model-review verdicts (vessel rounds r9, r10).

    python -m mashpath.hitl.ranker fit   --round R9 --round R10 --mine outputs/hitl/mine_r8 --out R10/ranker.pkl
    python -m mashpath.hitl.ranker score --model R10/ranker.pkl --mine outputs/hitl/mine_r8 --out R10/scored_suspects.pkl
    python -m mashpath.hitl.ranker qc    --model R10/ranker.pkl --round R10

`fit` reports a tile-grouped cross-validated AUC. `qc` compares each verdict file
with the out-of-fold ranker: a chunk whose calls disagree with the ranker far more
than the others is a chunk to re-read (a reviewer can be off by an object).
Ranker calls are model-derived labels, not ground truth.
"""
from __future__ import annotations

import argparse
import glob
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from mashpath.hitl.vessel_round import suspects

FEAT = ["area_um2", "label_frac", "pred_frac", "ery_frac", "lumen_um2", "mean_prob",
        "on_empty", "is_label", "x_edge", "batch_code"]


def features(x: pd.DataFrame, batches: list[str]) -> pd.DataFrame:
    x = x.copy()
    x["is_label"] = (x.kind == "label").astype(int)
    x["on_empty"] = x.on_empty.astype(int)
    x["x_edge"] = ((x.x0 <= 1) | (x.y0 <= 1) | (x.x1 >= 510) | (x.y1 >= 510)).astype(int)
    x["batch_code"] = pd.Categorical(x.batch, categories=batches).codes
    return x


def verdicts(rounds: list[Path]) -> pd.DataFrame:
    rows = []
    for r in rounds:
        objs = pd.read_csv(r / "picked_objects.csv")
        for f in sorted(glob.glob(str(r / "verdicts" / "*.jsonl"))):
            for line in open(f):
                if not line.strip():
                    continue
                rec = json.loads(line)
                kit = json.loads((r / "kit" / f"{rec['tile_id']}.json").read_text())
                v = {o["n"]: o["verdict"] for o in rec.get("objects", [])}
                for o in kit["objects"]:
                    rows.append({"tile_id": rec["tile_id"], "kind": o["kind"], "comp": o["comp"],
                                 "verdict": v.get(o["n"], "unsure"), "round": r.name, "file": Path(f).stem})
        d = pd.DataFrame(rows)
        rows = d.to_dict("records")
    d = pd.DataFrame(rows).drop_duplicates(["tile_id", "kind", "comp"], keep="last")
    tabs = pd.concat([pd.read_csv(r / "picked_objects.csv") for r in rounds]).drop_duplicates(
        ["tile_id", "kind", "comp"], keep="last")
    d = d.merge(tabs, on=["tile_id", "kind", "comp"])
    d = d[d.verdict != "unsure"]
    d["notfat"] = (d.verdict != "fat_macro").astype(int)
    return d


def _model():
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                          categorical_features=[FEAT.index("batch_code")])


def fit(rounds, mine, out):
    batches = sorted(pd.read_csv(mine / "tiles.csv", usecols=["batch"]).batch.unique())
    d = features(verdicts(rounds), batches)
    oof = np.zeros(len(d))
    for tr, te in GroupKFold(5).split(d, d.notfat, d.tile_id):
        oof[te] = _model().fit(d.iloc[tr][FEAT], d.iloc[tr].notfat).predict_proba(d.iloc[te][FEAT])[:, 1]
    d["oof"] = oof
    print(f"{len(d)} objects from {d.tile_id.nunique()} tiles, not-fat share {d.notfat.mean():.3f}, "
          f"tile-grouped CV AUC {roc_auc_score(d.notfat, oof):.3f}")
    for lo, hi in [(0, 0.01), (0.01, 0.5), (0.5, 0.97), (0.97, 1.01)]:
        g = d[(d.oof >= lo) & (d.oof < hi)]
        print(f"  oof p in [{lo},{hi}): {len(g):>6} objects, truly not-fat {g.notfat.mean():.3f}")
    m = _model().fit(d[FEAT], d.notfat)
    pickle.dump({"model": m, "feat": FEAT, "batches": batches}, open(out, "wb"))
    d.to_pickle(out.with_name("ranker_training.pkl"))


def score(model_path, mine, out):
    M = pickle.load(open(model_path, "rb"))
    s = features(suspects(pd.read_csv(mine / "components.csv")), M["batches"])
    s["p_notfat"] = M["model"].predict_proba(s[M["feat"]])[:, 1]
    s.to_pickle(out)
    print(f"{len(s)} suspects scored -> {out}")
    for lo, hi in [(0, 0.01), (0.01, 0.5), (0.5, 0.97), (0.97, 1.01)]:
        g = s[(s.p_notfat >= lo) & (s.p_notfat < hi)]
        print(f"  p in [{lo},{hi}): {len(g):>7} objects, {g.area_um2.sum() / 1e6:.2f} mm2, {g.tile_id.nunique()} tiles")


def qc(model_path, rnd):
    d = pd.read_pickle(Path(model_path).with_name("ranker_training.pkl"))
    d = d[d["round"] == rnd.name]
    d["disagree"] = ((d.oof >= 0.5).astype(int) != d.notfat).astype(int)
    q = d.groupby("file").agg(objects=("comp", "size"), disagree=("disagree", "mean"),
                              notfat=("notfat", "mean")).sort_values("disagree", ascending=False)
    mu, sd = q.disagree.mean(), q.disagree.std()
    q["flag"] = q.disagree > mu + 2 * sd
    print(q.round(3).to_string())
    print(f"mean disagreement {mu:.3f}, flagged chunks: {list(q.index[q.flag])}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--round", action="append", required=True)
    f.add_argument("--mine", required=True)
    f.add_argument("--out", required=True)
    s = sub.add_parser("score")
    s.add_argument("--model", required=True)
    s.add_argument("--mine", required=True)
    s.add_argument("--out", required=True)
    q = sub.add_parser("qc")
    q.add_argument("--model", required=True)
    q.add_argument("--round", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "fit":
        fit([Path(r) for r in a.round], Path(a.mine), Path(a.out))
    elif a.cmd == "score":
        score(Path(a.model), Path(a.mine), Path(a.out))
    else:
        qc(Path(a.model), Path(a.round))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
