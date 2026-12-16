"""Grade retrain arms against a baseline on the pathologist's held-back fields.

Reads `mashpath.hitl.floorcal` caches (one pkl per run and seed) and applies
docs/VESSEL_ROUND_PROTOCOL.md: default output (>= 0.5, components < 150 px),
primary = mean per-field Dice paired by field against the baseline, two seeds
pooled (each field's Dice averaged over seeds first), 95% slide bootstrap;
secondary = pooled Dice, missed and wrong fat %, field fat r; gates = worst
CCl4 slide, highest chow mouse, chow-vs-NASH AUC.

    python -m mashpath.hitl.arms --base r8=outputs/hitl/floorcal_fir3/r8.pkl,outputs/hitl/floorcal_fir3/r8_s1.pkl \
        --arm r9lab=outputs/hitl/floorcal_r9/r9lab.pkl,outputs/hitl/floorcal_r9/r9lab_s1.pkl \
        --arm r9neg=outputs/hitl/floorcal_r9/r9neg.pkl,outputs/hitl/floorcal_r9/r9neg_s1.pkl
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from mashpath.hitl.floorcal import summarize

T, A = 0.5, 150
F, I = f"fat_{T}_{A}", f"int_{T}_{A}"


def per_run(path: str, st: str = "expert") -> dict:
    df = pd.read_pickle(path)
    if st != "expert":                  # summarize() reads the "expert" set
        df = df[df.set != "expert"].replace({"set": {st: "expert"}})
    s = summarize(df, T, A)
    e = df[df.set == "expert"].set_index("tile_id")
    Fs, Is, Rs = e[F].sum(), e[I].sum(), e.ref_px.sum()
    r = np.corrcoef(100 * e.ref_px / e.tissue_px, 100 * e[F] / e.tissue_px)[0, 1]
    return {"dice": pd.Series(s["dice_by_tile"]), "slide": pd.Series(s["slide_by_tile"]),
            "F": e[F], "I": e[I], "R": e.ref_px,
            "mean_dice": s["dice"], "pooled_dice": 2 * Is / (Fs + Rs),
            "missed": 100 * (1 - Is / Rs), "wrong": 100 * (1 - Is / Fs), "r": r,
            "ccl4_worst": s["ccl4_worst"], "chow_max": s["chow_max"], "auc_min": s["auc_min"]}


def paired(base: pd.Series, arm: pd.Series, slide: pd.Series, n: int = 4000, seed: int = 0):
    d = (arm - base).dropna()
    sl = slide.loc[d.index]
    groups = {k: d[sl == k].values for k in sl.unique()}
    keys = list(groups)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n):
        pick = rng.choice(len(keys), len(keys), replace=True)
        boots.append(np.concatenate([groups[keys[i]] for i in pick]).mean())
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi), int((d > 1e-9).sum()), int((d < -1e-9).sum())


def paired_pooled(base: list[dict], arm: list[dict], n: int = 4000, seed: int = 0):
    """Pooled Dice (seeds pooled) arm minus base, 95% slide bootstrap."""
    def sums(runs):
        return (sum(r["F"] for r in runs), sum(r["I"] for r in runs), sum(r["R"] for r in runs))
    bF, bI, bR = sums(base)
    aF, aI, aR = sums(arm)
    slide = base[0]["slide"].loc[bF.index]
    keys = slide.unique()
    idx = {k: slide.index[slide == k] for k in keys}
    def d(ix):
        return 2 * aI[ix].sum() / (aF[ix].sum() + aR[ix].sum()) - 2 * bI[ix].sum() / (bF[ix].sum() + bR[ix].sum())
    rng = np.random.default_rng(seed)
    boots = [d(np.concatenate([idx[keys[i]] for i in rng.choice(len(keys), len(keys))])) for _ in range(n)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(d(bF.index)), float(lo), float(hi)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base", required=True, help="NAME=seed0.pkl,seed1.pkl")
    ap.add_argument("--arm", action="append", required=True)
    ap.add_argument("--out", default=None, help="write the table as json")
    ap.add_argument("--set", default="expert", help="expert (the held-back test) or work (selection)")
    a = ap.parse_args(argv)

    def load(spec):
        name, paths = spec.split("=", 1)
        return name, [per_run(p, a.set) for p in paths.split(",")]

    bname, base = load(a.base)
    bd = pd.concat([r["dice"] for r in base], axis=1).mean(axis=1)
    slide = base[0]["slide"]
    rows = []
    for name, runs in [(bname, base)] + [load(s) for s in a.arm]:
        ad = pd.concat([r["dice"] for r in runs], axis=1).mean(axis=1)
        row = {"arm": name}
        for k in ("mean_dice", "pooled_dice", "missed", "wrong", "r", "ccl4_worst", "chow_max", "auc_min"):
            row[k] = " / ".join(f"{r[k]:.3f}" for r in runs)
        if name != bname:
            m, lo, hi, up, down = paired(bd, ad, slide)
            row["delta_vs_base"] = f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]  ({up} better, {down} worse)"
            pm, plo, phi = paired_pooled(base, runs)
            row["pooled_delta"] = f"{pm:+.3f} [{plo:+.3f}, {phi:+.3f}]"
            wrong_lower = all(r["wrong"] < b["wrong"] for r, b in zip(runs, base))
            gate = all(r["ccl4_worst"] <= 0.35 for r in runs) and all(r["auc_min"] >= 1.0 for r in runs)
            row["decision"] = "REPLACES base" if (wrong_lower and lo > -0.01 and gate) else "base stays"
            row["criteria"] = f"wrong lower both seeds: {wrong_lower}; delta lower bound > -0.01: {lo > -0.01}; gates: {gate}"
        rows.append(row)
    t = pd.DataFrame(rows).set_index("arm")
    with pd.option_context("display.max_colwidth", 200, "display.width", 250):
        print(t.T.to_string())
    if a.out:
        t.to_json(a.out, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
