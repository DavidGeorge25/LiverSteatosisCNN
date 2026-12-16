"""Output operating point (probability cut-off t, minimum component area a)
chosen on the pathologist's work fields under the false-fat gates
(docs/VESSEL_ROUND_PROTOCOL.md, "Autonomous search").

For each candidate (one or more seed pkls from `floorcal --work`) and every
(t, a) in the floorcal grid: work-field pooled Dice (seeds averaged), missed and
wrong fat, worst CCl4 slide, top chow mouse and chow-vs-NASH AUC (worst seed).
The pick is the highest work pooled Dice whose gates hold on every seed.

    python -m mashpath.hitl.opgrid --cand r8=S/r8.pkl,S/r8_s1.pkl --cand r8ens=S/r8ens.pkl
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from mashpath.hitl.floorcal import A_GRID, T_GRID, summarize

CCL4_GATE, CHOW_GATE = 0.35, 0.40


def table(paths: list[str]) -> pd.DataFrame:
    dfs = [pd.read_pickle(p) for p in paths]
    rows = []
    for t in T_GRID:
        for a in A_GRID:
            F, I = f"fat_{t}_{a}", f"int_{t}_{a}"
            dice, miss, wrong, pf = [], [], [], []
            for df in dfs:
                w = df[df.set == "work"]
                f, i, r = w[F].sum(), w[I].sum(), w.ref_px.sum()
                dice.append(2 * i / (f + r)); miss.append(100 * (1 - i / r)); wrong.append(100 * (1 - i / f))
                s = w[F] + w.ref_px
                pf.append(np.where(s == 0, 1.0, 2 * w[I] / s.where(s > 0, 1)).mean())
            g = [summarize(df[df.set != "work"], t, a) for df in dfs]
            rows.append({"t": t, "a": a, "work_pooled": np.mean(dice), "work_perfield": np.mean(pf),
                         "missed": np.mean(miss), "wrong": np.mean(wrong),
                         "ccl4_worst": max(x["ccl4_worst"] for x in g),
                         "chow_max": max(x["chow_max"] for x in g),
                         "auc_min": min(x["auc_min"] for x in g)})
    d = pd.DataFrame(rows)
    d["gates"] = (d.ccl4_worst <= CCL4_GATE) & (d.chow_max <= CHOW_GATE) & (d.auc_min >= 1.0)
    return d


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cand", action="append", required=True, help="NAME=a.pkl[,b.pkl]")
    ap.add_argument("--show", type=int, default=5)
    a = ap.parse_args(argv)
    best = []
    for spec in a.cand:
        name, paths = spec.split("=", 1)
        d = table(paths.split(","))
        ok = d[d.gates].sort_values("work_pooled", ascending=False)
        dflt = d[(d.t == 0.5) & (d.a == 150)].iloc[0]
        print(f"\n== {name}: default (0.5, 150) work pooled {dflt.work_pooled:.3f}, per-field {dflt.work_perfield:.3f}, "
              f"missed {dflt.missed:.1f}, wrong {dflt.wrong:.1f}, CCl4 {dflt.ccl4_worst:.2f}, chow {dflt.chow_max:.2f}, gates {dflt.gates}")
        print(ok.head(a.show).round(3).to_string(index=False))
        if len(ok):
            best.append({"cand": name, **ok.iloc[0].to_dict()})
    print("\n== best gated point per candidate")
    print(pd.DataFrame(best).round(3).sort_values("work_pooled", ascending=False).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
