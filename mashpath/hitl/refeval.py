"""The REFERENCE set: how consistent the reviewers are, how wrong the teacher is,
and whether the corrector moves the label toward the reviewers.

    python -m mashpath.hitl.refeval run        # reference tables (+ corrector if fitted)
    python -m mashpath.hitl.refeval taxonomy   # what gets flipped, to what
    python -m mashpath.hitl.refeval sanity     # v4 vs v5 fat by batch, CCl4, R22-354
    python -m mashpath.hitl.refeval figures    # figures/hitl_*.png

THE REFERENCE SET (`sets/reference.txt`, 400 tiles, 63 slides) is read twice,
by independent passes A (`reference_A_*` chunks) and B (`reference_B_*`), and
is slide-disjoint from REFINE, so nothing fitted on REFINE has seen its
animals. It is never trained on. Readers are Claude vision agents: every
number here is about MODEL-REVIEWED labels -- agreement between two reads
of the same model family, and the teacher's distance from their consensus.
None of it is accuracy against ground truth.

READER IDENTITY. Each 20-tile chunk had its own agent and its own
`reviewer_id`, so a pairwise table over reviewer ids would be 20 x 20 sparse
pairs. The unit of independence is the PASS: every tile's A read and B read
came from different agents in different company (`sample.py`). So records
are keyed by pass (`corrector.read_pass`) and agreement is A vs B.

CONSENSUS with two readers: an object both readers call the same way is
"agreed"; on a split the teacher's call stands -- exactly `apply.refine`'s
per-pixel tie rule, so the object and pixel consensus say the same thing.
Teacher-vs-consensus is reported (a) over all objects with that tie rule and
(b) over agreed objects only; (a) is conservative for the teacher's error
rate (ties go its way), (b) is the cleaner one for the corrector.

LEVELS, as in `agreement.py`: objects (binary fat_macro vs not; kappa over
all candidates and over those either reader touched), pixels (each reader's
`apply.reviewer_mask`; Dice per tile, empty-empty = 1), tile calls.

CIs are a bootstrap over SLIDES (tiles of one slide are not independent):
slides resampled with replacement within the group being summarised,
`n_boot` times, percentile 95% interval.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import schema
from .agreement import _binary, cohen_kappa, dice, effective_verdicts, teacher_default
from .apply import read_ids, refine, reviewer_mask
from .candidates import tile_candidates
from .config import DEFAULT_ROOT, REPO, RESERVED_ROOT
from .corrector import (OUT, ROUND_DIR, SETS, V5_RESERVED, V5_ROOT, Corrector, compose,
                        predict_tile, read_pass, read_round)

FIG = REPO / "figures"
_W: dict = {}


# ---------------------------------------------------------------------------
# one reference tile
# ---------------------------------------------------------------------------

def _init(root: str, recs: dict, model: str | None) -> None:
    _W["root"], _W["recs"] = root, recs
    _W["cor"] = Corrector.load(model) if model else None


def _one(tid: str) -> dict:
    root, cor = _W["root"], _W["cor"]
    tile, tc = tile_candidates(tid, root)
    reads = _W["recs"].get(tid, {})
    A, B = reads.get("A"), reads.get("B")
    p = predict_tile(cor, tile, tc) if cor is not None else {}
    v5 = compose(tc, p, cor.cfg.threshold)[0] if cor is not None else None
    vA = effective_verdicts(A, tc.candidates) if A else {}
    vB = effective_verdicts(B, tc.candidates) if B else {}
    tA = {o.object_id for o in A.objects} if A else set()
    tB = {o.object_id for o in B.objects} if B else set()
    objs = []
    for c in tc.candidates:
        objs.append({"tile_id": tid, "object_id": c.id, "teacher_class": c.teacher_class,
                     "reason": c.reason, "touches_border": c.touches_border,
                     "area_um2": c.area_um2, "in_label": int(c.in_label),
                     "teacher_default": teacher_default(c),
                     "vA": vA.get(c.id), "vB": vB.get(c.id),
                     "touched_A": c.id in tA, "touched_B": c.id in tB,
                     "p": p.get(c.id, np.nan)})
    t = tc.label
    masks = {"teacher": t}
    if A:
        masks["A"] = reviewer_mask(tile, tc, A, root)["mask"]
    if B:
        masks["B"] = reviewer_mask(tile, tc, B, root)["mask"]
    if A and B:
        masks["cons"] = refine(tid, [A, B], root, tile=tile, teacher=tc)[0].astype(bool)
    if v5 is not None:
        masks["v5"] = v5
    pix = {"tile_id": tid, "reads": int(bool(A)) + int(bool(B)),
           "tissue_px": int(tile.tissue.sum())}
    for k, m in masks.items():
        pix[f"px_{k}"] = int(m.sum())
        pix[f"fat_{k}"] = tc.fat_fraction(m)
    for a, b in (("A", "B"), ("teacher", "cons"), ("v5", "cons"), ("teacher", "A"),
                 ("teacher", "B"), ("v5", "A"), ("v5", "B")):
        if a in masks and b in masks:
            pix[f"dice_{a}_{b}"] = dice(masks[a], masks[b])
            pix[f"inter_{a}_{b}"] = int((masks[a] & masks[b]).sum())
    calls = {"tile_id": tid}
    for nm, r in (("A", A), ("B", B)):
        if r:
            for k, v in r.tile_calls.items():
                calls[f"{nm}_{k}"] = v
            calls[f"{nm}_confidence"] = r.confidence
            calls[f"{nm}_label_ok"] = r.label_ok
    return {"objs": objs, "pix": pix, "calls": calls}


def reference_reads(round_dir: str | Path = ROUND_DIR) -> dict[str, dict[str, schema.Correction]]:
    """{tile: {"A": rec, "B": rec}} for REFERENCE tiles. A second record of the
    same pass on a tile (an agent re-run under a new id) keeps the later."""
    ref = set(read_ids(SETS / "reference.txt"))
    out: dict[str, dict] = {}
    for r in read_round(round_dir):
        if r.tile_id not in ref:
            continue
        k = read_pass(r.reviewer_id)
        if k not in ("A", "B"):
            continue
        cur = out.setdefault(r.tile_id, {}).get(k)
        if cur is None or r.created >= cur.created:
            out[r.tile_id][k] = r
    return out


def run_reference(model: str | None, round_dir=ROUND_DIR, workers: int = 4,
                  root=DEFAULT_ROOT) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    reads = reference_reads(round_dir)
    ids = sorted(reads)
    with ProcessPoolExecutor(workers, initializer=_init,
                             initargs=(str(root), reads, model)) as ex:
        res = list(ex.map(_one, ids, chunksize=4))
    objs = pd.DataFrame([o for r in res for o in r["objs"]])
    pix = pd.DataFrame([r["pix"] for r in res])
    calls = pd.DataFrame([r["calls"] for r in res])
    meta = pd.read_csv(SETS / "reference.csv")[["id", "batch", "slide", "fat_bin"]].rename(
        columns={"id": "tile_id"})
    objs = objs.merge(meta, on="tile_id", how="left")
    pix = pix.merge(meta, on="tile_id", how="left")
    calls = calls.merge(meta, on="tile_id", how="left")
    return objs, pix, calls


# ---------------------------------------------------------------------------
# statistics
# ---------------------------------------------------------------------------

def add_consensus(objs: pd.DataFrame) -> pd.DataFrame:
    o = objs[objs["vA"].notna() & objs["vB"].notna()].copy()
    o["yA"] = o["vA"].map(_binary)
    o["yB"] = o["vB"].map(_binary)
    o["agreed"] = o["yA"] == o["yB"]
    o["y_cons"] = np.where(o["agreed"], o["yA"], o["in_label"])
    o["touched"] = o["touched_A"] | o["touched_B"]
    return o


def ab_agreement(o: pd.DataFrame, pix: pd.DataFrame, calls: pd.DataFrame) -> dict:
    t = o[o["touched"]]
    m = o[o["teacher_class"] != "micro"]
    two = pix[pix["reads"] == 2]
    out = {"tiles": int(two["tile_id"].nunique()), "objects": int(len(o)),
           "touched": int(len(t)),
           "kappa_fat_all": cohen_kappa(o["yA"].tolist(), o["yB"].tolist()),
           "kappa_fat_modelled": cohen_kappa(m["yA"].tolist(), m["yB"].tolist()),
           "kappa_fat_touched": cohen_kappa(t["yA"].tolist(), t["yB"].tolist()),
           "kappa_class_touched": cohen_kappa(t["vA"].tolist(), t["vB"].tolist()),
           "pct_agree_touched": float((t["yA"] == t["yB"]).mean()) if len(t) else float("nan"),
           "touched_by_both": int((o["touched_A"] & o["touched_B"]).sum()),
           "dice_px_mean": float(two["dice_A_B"].mean()),
           "dice_px_median": float(two["dice_A_B"].median()),
           "dice_px_pooled": float(2 * two["inter_A_B"].sum() / max(1, (two["px_A"] + two["px_B"]).sum())),
           "fat_abs_diff_pp_mean": float((two["fat_A"] - two["fat_B"]).abs().mean() * 100)}
    tc = {}
    for k in schema.TILE_CALLS:
        a, b = f"A_{k}", f"B_{k}"
        if a in calls and b in calls:
            c = calls[calls[a].notna() & calls[b].notna()]
            if len(c):
                tc[k] = {"n": int(len(c)), "agree": float((c[a] == c[b]).mean()),
                         "kappa": cohen_kappa(c[a].tolist(), c[b].tolist())}
    out["tile_calls"] = tc
    return out


def tile_table(o: pd.DataFrame, pix: pd.DataFrame, agreed_only: bool = False) -> pd.DataFrame:
    """Per tile (two reads): object tp/fp/fn of teacher and v5 vs consensus,
    pixel Dice, fat%. `agreed_only` restricts the OBJECT counts to agreed
    objects (pixel numbers are always the full consensus mask)."""
    oo = o[o["agreed"]] if agreed_only else o
    rows = []
    has_v5 = "fat_v5" in pix
    for tid, g in oo.groupby("tile_id"):
        y = g["y_cons"].to_numpy()
        r = {"tile_id": tid}
        preds = {"teacher": g["in_label"].to_numpy()}
        if has_v5:
            pv = g["p"].to_numpy()
            thr = _W.get("thr", 0.5)
            preds["v5"] = np.where(np.isnan(pv), g["in_label"], (pv >= thr).astype(int))
        for k, pr in preds.items():
            r[f"tp_{k}"] = int(((pr == 1) & (y == 1)).sum())
            r[f"fp_{k}"] = int(((pr == 1) & (y == 0)).sum())
            r[f"fn_{k}"] = int(((pr == 0) & (y == 1)).sum())
        rows.append(r)
    cnt_cols = [f"{a}_{k}" for k in ("teacher", "v5") if k == "teacher" or has_v5
                for a in ("tp", "fp", "fn")]
    t = pd.DataFrame(rows, columns=["tile_id"] + cnt_cols)
    keep = ["tile_id", "batch", "slide", "fat_bin", "fat_teacher", "fat_cons",
            "dice_teacher_cons", "inter_teacher_cons", "px_teacher", "px_cons",
            "dice_A_B", "inter_A_B", "px_A", "px_B", "fat_A", "fat_B"]
    if has_v5:
        keep += ["fat_v5", "dice_v5_cons", "inter_v5_cons", "px_v5"]
    # Left from the pixel side: a tile with no candidate at all still has a
    # pixel consensus (a painted region, or agreement on an empty label).
    out = pix[pix["reads"] == 2][keep].merge(t, on="tile_id", how="left")
    out[cnt_cols] = out[cnt_cols].fillna(0).astype(int)
    return out


def _stats(t: pd.DataFrame, who: str) -> dict:
    tp, fp, fn = t[f"tp_{who}"].sum(), t[f"fp_{who}"].sum(), t[f"fn_{who}"].sum()
    return {"obj_precision": tp / (tp + fp) if tp + fp else np.nan,
            "obj_recall": tp / (tp + fn) if tp + fn else np.nan,
            "dice_px_mean": t[f"dice_{who}_cons"].mean(),
            "dice_px_pooled": 2 * t[f"inter_{who}_cons"].sum() / max(1, (t[f"px_{who}"] + t["px_cons"]).sum()),
            "fat_bias_pp": ((t[f"fat_{who}"] - t["fat_cons"]) * 100).mean()}


def _ab_stats(t: pd.DataFrame) -> dict:
    return {"dice_px_mean": t["dice_A_B"].mean(),
            "dice_px_pooled": 2 * t["inter_A_B"].sum() / max(1, (t["px_A"] + t["px_B"]).sum()),
            "fat_absdiff_pp": ((t["fat_A"] - t["fat_B"]).abs() * 100).mean()}


def slide_bootstrap(t: pd.DataFrame, fn, n_boot: int = 1000, seed: int = 0) -> dict:
    """{stat: (point, lo, hi)}; slides resampled with replacement."""
    point = fn(t)
    t = t.reset_index(drop=True)
    idx = list(t.groupby("slide").indices.values())
    rng = np.random.default_rng(seed)
    reps = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(idx), len(idx))
        reps.append(fn(t.iloc[np.concatenate([idx[i] for i in pick])]))
    out = {}
    for k, v in point.items():
        arr = np.array([r[k] for r in reps], float)
        arr = arr[~np.isnan(arr)]
        lo, hi = (np.percentile(arr, [2.5, 97.5]) if len(arr) else (np.nan, np.nan))
        out[k] = (float(v), float(lo), float(hi))
    return out


def grouped(t: pd.DataFrame, by: str | None, whos: tuple[str, ...], n_boot: int) -> pd.DataFrame:
    rows = []
    groups = [("all", t)] if by is None else list(t.groupby(by))
    if by is not None:
        groups = [("all", t)] + groups
    for k, g in groups:
        base = {"group": k, "tiles": len(g), "slides": g["slide"].nunique()}
        for who in whos:
            fn = _ab_stats if who == "AB" else (lambda x, w=who: _stats(x, w))
            for stat, (v, lo, hi) in slide_bootstrap(g, fn, n_boot).items():
                base[f"{who}_{stat}"] = v
                base[f"{who}_{stat}_lo"] = lo
                base[f"{who}_{stat}_hi"] = hi
        rows.append(base)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# error taxonomy
# ---------------------------------------------------------------------------

def _key(teacher_class: str, reason: str, border: bool) -> str:
    r = reason.split(":")[0]
    return f"{teacher_class}:{r}" + (" [edge]" if border else "")


def taxonomy_reference(o: pd.DataFrame) -> pd.DataFrame:
    """Agreed flips: both readers against the teacher, the same way."""
    f = o[o["agreed"] & (o["y_cons"] != o["in_label"])].copy()
    f["to"] = np.where(f["vA"] == f["vB"], f["vA"],
                       np.where(f["y_cons"] == 1, "fat_macro", "not_fat(mixed)"))
    return _tax(f, o)


def taxonomy_refine(oof: pd.DataFrame) -> pd.DataFrame:
    """Single REFINE reads, modelled candidates (from the corrector's OOF rows)."""
    f = oof[oof["y"] != oof["in_label"]].copy()
    f["to"] = f["verdict"]
    f["touches_border"] = f.get("touches_border", False)
    return _tax(f, oof)


def _tax(f: pd.DataFrame, denom: pd.DataFrame) -> pd.DataFrame:
    if not len(f):
        return pd.DataFrame(columns=["from", "to", "n", "share", "rate"])
    border = f["touches_border"].astype(bool) if "touches_border" in f else False
    f = f.assign(**{"from": [_key(a, b, c) for a, b, c in
                             zip(f["teacher_class"], f["reason"], border)]})
    db = denom["touches_border"].astype(bool) if "touches_border" in denom else \
        pd.Series(False, index=denom.index)
    dk = pd.Series([_key(a, b, c) for a, b, c in
                    zip(denom["teacher_class"], denom["reason"], db)]).value_counts()
    t = f.groupby(["from", "to"]).size().rename("n").reset_index()
    t["share"] = t["n"] / t["n"].sum()
    t["of_class"] = t["from"].map(dk)
    t["rate"] = t["n"] / t["of_class"]
    return t.sort_values("n", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# v4 vs v5 at slide level
# ---------------------------------------------------------------------------

def slide_fat(man: pd.DataFrame, col: str) -> pd.Series:
    w = man["tissue_fraction"]
    g = (man[col] * w).groupby(man["slide"]).sum() / w.groupby(man["slide"]).sum()
    return g * 100


def sanity(v5=V5_ROOT, v5r=V5_RESERVED, work: str | Path = OUT) -> dict:
    from ..train.evaluate import auc
    out = {}
    work = Path(work)
    m = pd.read_csv(Path(v5) / "manifest.csv")
    s4, s5 = slide_fat(m, "fat_fraction_v4"), slide_fat(m, "fat_fraction")
    sl = m.groupby("slide").agg(batch=("batch", "first"), cohort=("cohort", "first")).join(
        s4.rename("v4")).join(s5.rename("v5")).reset_index()
    sl.to_csv(work / "slides_v4_v5.csv", index=False)
    rows = []
    for (b, coh), g in sl.groupby(["batch", "cohort"]):
        rows.append({"batch": b, "cohort": coh, "slides": len(g), "v4_mean": g["v4"].mean(),
                     "v5_mean": g["v5"].mean(), "v4_max": g["v4"].max(), "v5_max": g["v5"].max(),
                     "rel_change": g["v5"].mean() / g["v4"].mean() - 1 if g["v4"].mean() > 0 else np.nan})
    out["per_batch"] = pd.DataFrame(rows)
    flips = m.groupby("batch").agg(tiles=("id", "size"), reviewed=("reviewed", "sum"),
                                   flipped_in=("n_flipped_in", "sum"),
                                   flipped_out=("n_flipped_out", "sum"),
                                   tiles_changed=("n_flipped_in", lambda s: 0))
    nr = m[~m["reviewed"]]
    flips["corrector_in"] = nr.groupby("batch")["n_flipped_in"].sum()
    flips["corrector_out"] = nr.groupby("batch")["n_flipped_out"].sum()
    flips["tiles_changed"] = nr.assign(ch=(nr["n_flipped_in"] + nr["n_flipped_out"]) > 0
                                       ).groupby("batch")["ch"].sum()
    out["flips"] = flips.drop(columns=["flipped_in", "flipped_out"]).reset_index()
    if Path(v5r, "manifest.csv").exists():
        r = pd.read_csv(Path(v5r) / "manifest.csv")
        rs = r.groupby("slide").agg(diet=("diet", "first")).join(
            slide_fat(r, "fat_fraction_v4").rename("v4")).join(
            slide_fat(r, "fat_fraction").rename("v5")).reset_index()
        rs.to_csv(work / "reserved_slides_v4_v5.csv", index=False)
        res = {}
        for c in ("v4", "v5"):
            ch, na = rs.loc[rs["diet"] == "chow", c], rs.loc[rs["diet"] == "nash", c]
            sd = np.sqrt(((len(ch) - 1) * ch.var() + (len(na) - 1) * na.var()) / (len(ch) + len(na) - 2))
            res[c] = {"chow_mean": ch.mean(), "chow_max": ch.max(), "nash_mean": na.mean(),
                      "nash_min": na.min(), "auc": auc((rs["diet"] == "nash").astype(int), rs[c]),
                      "cohens_d": (na.mean() - ch.mean()) / sd, "slides": len(rs)}
        out["reserved"] = res
    return out


# ---------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------

INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
S1, S2, S3 = "#2a78d6", "#eb6834", "#1baf7a"


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=8)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def fig_taxonomy(tax_ref: pd.DataFrame, tax_refine: pd.DataFrame, path: Path, top: int = 12) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    for ax, t, title in ((axes[0], tax_refine, "REFINE (single reads)"),
                         (axes[1], tax_ref, "REFERENCE (A and B agree)")):
        _style(ax)
        t = t.head(top).iloc[::-1]
        lab = [f"{a}  →  {b}" for a, b in zip(t["from"], t["to"])]
        col = [S1 if b == "fat_macro" else S2 for b in t["to"]]
        ax.barh(range(len(t)), t["n"], color=col, height=0.7)
        for i, (n, s, r) in enumerate(zip(t["n"], t["share"], t["rate"])):
            ax.text(n, i, f"  {n}  ({s:.0%} of flips; {r:.0%} of class)", va="center",
                    fontsize=7.5, color=MUTED)
        ax.set_yticks(range(len(t)))
        ax.set_yticklabels(lab, fontsize=8, color=INK)
        ax.set_xlim(0, t["n"].max() * 1.6 if len(t) else 1)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.set_xlabel("objects flipped against the teacher", fontsize=8, color=MUTED)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=S1, label="teacher out → fat (flip in)"),
                        Patch(color=S2, label="teacher in → not fat (flip out)")],
               loc="lower center", ncol=2, frameon=False, fontsize=8)
    fig.suptitle("v4 teacher errors, by teacher class:reason, as judged by model reviewers "
                 "(model-reviewed, not ground truth)", fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_fat(san: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pb = san["per_batch"].copy()
    pb["name"] = pb["batch"].str.replace("_HE", "").str.replace(" HE", "").str.replace("HE", "") \
        + " (" + pb["cohort"].str[:3] + ")"
    rows = list(pb[["name", "v4_mean", "v5_mean"]].itertuples(index=False, name=None))
    if "reserved" in san:
        r = san["reserved"]
        rows += [("R22-354 chow (reserved)", r["v4"]["chow_mean"], r["v5"]["chow_mean"]),
                 ("R22-354 NASH (reserved)", r["v4"]["nash_mean"], r["v5"]["nash_mean"])]
    fig, ax = plt.subplots(figsize=(8, 0.34 * len(rows) + 1.4))
    _style(ax)
    y = np.arange(len(rows))[::-1]
    for yi, (nm, a, b) in zip(y, rows):
        ax.plot([a, b], [yi, yi], color=GRID, lw=2, zorder=1)
    ax.scatter([r[1] for r in rows], y, s=40, color=S1, label="v4 teacher", zorder=2,
               edgecolor="white", lw=1.5)
    ax.scatter([r[2] for r in rows], y, s=40, color=S2, label="v5 corrected", zorder=3,
               edgecolor="white", lw=1.5)
    for yi, (nm, a, b) in zip(y, rows):
        ax.text(max(a, b), yi, f"  {a:.2f} → {b:.2f}", va="center", fontsize=7.5, color=MUTED)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=8)
    ax.set_xscale("symlog", linthresh=0.5)
    ax.set_xlabel("mean slide fat, % of tissue (symlog)", fontsize=8, color=MUTED)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_title("Slide fat by batch and cohort: v4 label vs v5 (corrector-propagated, "
                 "model-reviewed)", fontsize=9.5, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_montage(flips: pd.DataFrame, model: str, path: Path, n_each: int = 6,
                root=DEFAULT_ROOT, win: int = 112, seed: int = 0) -> None:
    """~12 corrector flips on UNREVIEWED tiles, both directions, drawn with
    `mashpath.hitl.render`: raw window | overlay with the v5 label filled blue,
    teacher outlines in their class colours, green = added, magenta = removed."""
    from PIL import Image, ImageDraw
    from . import render as R
    from .config import HitlConfig
    cor = Corrector.load(model)
    rc = HitlConfig().render
    f = flips[~flips["reviewed_tile"].astype(bool)].copy()
    f["batch"] = f["tile_id"].map(_batch_of(root))
    rng = np.random.default_rng(seed)
    pick = []
    for d in ("in", "out"):
        g = f[(f["direction"] == d) & (f["area_um2"] >= 40)]
        # spread over batches and reasons, confident flips (|p - t| >= 0.2)
        g = g[(g["p"] - cor.cfg.threshold).abs() >= 0.2] if len(g) > 50 else g
        g = g.assign(u=rng.random(len(g))).sort_values("u")
        seen = set()
        for r in g.itertuples():
            k = (r.batch, r.reason.split(":")[0])
            if k in seen and len(seen) < 30:
                continue
            seen.add(k)
            pick.append(r)
            if sum(p.direction == d for p in pick) >= n_each:
                break
    panels = []
    s = 2
    for r in pick:
        tile, tc = tile_candidates(r.tile_id, root)
        v5 = compose(tc, predict_tile(cor, tile, tc), cor.cfg.threshold)[0]
        c = tc.by_id()[r.object_id]
        cx, cy = c.centroid
        h, w = tc.shape
        x0 = int(np.clip(cx - win, 0, w - 2 * win)); y0 = int(np.clip(cy - win, 0, h - 2 * win))
        wnd = (x0, y0, x0 + 2 * win, y0 + 2 * win)
        add, rem = v5 & ~tc.label, tc.label & ~v5
        view, items = R._overlay_view(tile, tc, v5, wnd, s, rc, {r.object_id}, rc.font_px, (add, rem))
        ov = R._frame(view, x0, y0, s, rc, grid=False)
        R._labels(ov, items, rc.font_px, rc.margin_px)
        raw = R._frame(R._up(tile.rgb[y0:y0 + 2 * win, x0:x0 + 2 * win], s), x0, y0, s, rc)
        pan = Image.new("RGB", (raw.width + ov.width, raw.height + 30), "white")
        pan.paste(raw, (0, 30)); pan.paste(ov, (raw.width, 30))
        d = ImageDraw.Draw(pan)
        arrow = "OUT (teacher fat -> not)" if r.direction == "out" else "IN (teacher not -> fat)"
        d.text((6, 2), f"{arrow}  p={r.p:.2f}  #{r.object_id} {r.teacher_class}:{r.reason}  "
                       f"{r.area_um2:.0f} um2", fill=(0, 0, 0), font=R._font(13))
        d.text((6, 16), f"{r.batch}  {r.tile_id}", fill=(80, 80, 80), font=R._font(11))
        panels.append(pan)
    if not panels:
        return
    cols = 2
    pw, ph = panels[0].width, panels[0].height
    rows = int(np.ceil(len(panels) / cols))
    sheet = Image.new("RGB", (cols * pw + 10, rows * ph + 50), "white")
    d = ImageDraw.Draw(sheet)
    d.text((8, 8), "Corrector flips on unreviewed tiles (left raw, right v5 label in blue; "
                   "green = added vs v4, magenta = removed). Model-reviewed targets, not ground truth.",
           fill=(0, 0, 0), font=R._font(14))
    for i, pan in enumerate(panels):
        sheet.paste(pan, ((i % cols) * pw + 5, 40 + (i // cols) * ph))
    sheet.save(path, optimize=True)


def _batch_of(root) -> dict:
    m = pd.read_csv(Path(root) / "manifest.csv", usecols=["id", "batch"])
    return dict(zip(m["id"], m["batch"]))


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------

def _ci(row, k, fmt="{:.3f}", scale=1.0) -> str:
    v, lo, hi = row[k] * scale, row[f"{k}_lo"] * scale, row[f"{k}_hi"] * scale
    return (fmt.format(v) + " [" + fmt.format(lo) + ", " + fmt.format(hi) + "]") if pd.notna(v) else "—"


def table_md(g: pd.DataFrame, whos: tuple[str, ...]) -> str:
    head = "| group | tiles | slides | " + " | ".join(
        f"{w} obj P | {w} obj R | {w} Dice | {w} fat bias pp" for w in whos if w != "AB") + \
        (" | A–B Dice |" if "AB" in whos else " |")
    L = [head, "|" + " --- |" * (head.count("|") - 1)]
    for _, r in g.iterrows():
        cells = [str(r["group"]), str(r["tiles"]), str(r["slides"])]
        for w in whos:
            if w == "AB":
                continue
            cells += [_ci(r, f"{w}_obj_precision"), _ci(r, f"{w}_obj_recall"),
                      _ci(r, f"{w}_dice_px_mean"), _ci(r, f"{w}_fat_bias_pp", "{:+.2f}")]
        if "AB" in whos:
            cells.append(_ci(r, "AB_dice_px_mean"))
        L.append("| " + " | ".join(cells) + " |")
    return "\n".join(L)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("cmd", choices=["run", "taxonomy", "sanity", "figures"])
    p.add_argument("--model", default=None, help="default <out>/corrector.pkl")
    p.add_argument("--no-model", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--corrections", default=str(ROUND_DIR))
    p.add_argument("--out", default=str(OUT), help="work dir for every table written here")
    p.add_argument("--dataset", default=str(V5_ROOT), help="corrected dataset (sanity, figures)")
    p.add_argument("--dataset-reserved", default=str(V5_RESERVED))
    a = p.parse_args(argv)
    work = Path(a.out)
    work.mkdir(parents=True, exist_ok=True)
    model_path = a.model or str(work / "corrector.pkl")
    model = None if a.no_model or not Path(model_path).exists() else model_path

    if a.cmd == "run":
        t0 = time.time()
        if model:
            _W["thr"] = Corrector.load(model).cfg.threshold
        objs, pix, calls = run_reference(model, a.corrections, a.workers)
        objs.to_pickle(work / "ref_objects.pkl")
        pix.to_csv(work / "ref_pixels.csv", index=False)
        calls.to_csv(work / "ref_calls.csv", index=False)
        o = add_consensus(objs)
        ab = ab_agreement(o, pix, calls)
        whos = ("teacher", "v5", "AB") if model else ("teacher", "AB")
        res = {"reads": {k: int(v) for k, v in pix["reads"].value_counts().items()},
               "ab": ab}
        md = [f"# REFERENCE set: reviewers, teacher, corrector ({time.strftime('%Y-%m-%d %H:%M')})", "",
              f"Tiles with reads: {len(pix)}; with both A and B: {ab['tiles']}. "
              "Model-reviewed (Claude vision readers), not ground truth.", "",
              "## A vs B", "", "```", json.dumps(ab, indent=1, default=float), "```"]
        for agreed in (False, True):
            t = tile_table(o, pix, agreed_only=agreed)
            tag = "agreed" if agreed else "all"
            t.to_csv(work / f"ref_tiles_{tag}.csv", index=False)
            for by in (None, "batch", "fat_bin"):
                g = grouped(t, by, whos, a.n_boot)
                g.to_csv(work / f"ref_{tag}_{by or 'pooled'}.csv", index=False)
                md += ["", f"## vs A/B consensus — objects: {tag}; by {by or 'pooled'}", "",
                       table_md(g, whos)]
        if model:
            from .corrector import object_metrics
            m = o[o["teacher_class"] != "micro"]
            for nm, mm in (("all (ties -> teacher)", m), ("agreed", m[m["agreed"]])):
                res[f"corrector_objects_{nm}"] = object_metrics(
                    mm["y_cons"], mm["p"], mm["in_label"], _W["thr"])
            for rd in ("A", "B"):
                res[f"corrector_vs_{rd}"] = object_metrics(m[f"y{rd}"], m["p"], m["in_label"], _W["thr"])
            md += ["", "## Corrector on REFERENCE objects (modelled classes)", "", "```",
                   json.dumps({k: v for k, v in res.items() if k.startswith("corrector")},
                              indent=1, default=float), "```"]
        (work / "refeval.json").write_text(json.dumps(res, indent=2, default=float))
        (work / "refeval.md").write_text("\n".join(md) + "\n")
        print("\n".join(md))
        print(f"[{time.time() - t0:.0f}s]")
        return 0

    if a.cmd == "taxonomy":
        o = add_consensus(pd.read_pickle(work / "ref_objects.pkl"))
        tr = taxonomy_reference(o)
        tr.to_csv(work / "taxonomy_reference.csv", index=False)
        oof = pd.read_pickle(work / "oof.pkl")
        feats = pd.read_pickle(work / "features_both.pkl")[["tile_id", "object_id", "touches_border"]]
        oof = oof.merge(feats, on=["tile_id", "object_id"], how="left")
        tf = taxonomy_refine(oof)
        tf.to_csv(work / "taxonomy_refine.csv", index=False)
        print("REFERENCE (agreed flips):\n", tr.head(20).to_string())
        print("REFINE (single reads):\n", tf.head(20).to_string())
        return 0

    if a.cmd == "sanity":
        san = sanity(a.dataset, a.dataset_reserved, work)
        print(san["per_batch"].to_string())
        print(san["flips"].to_string())
        print(json.dumps(san.get("reserved"), indent=1, default=float))
        san["per_batch"].to_csv(work / "sanity_per_batch.csv", index=False)
        san["flips"].to_csv(work / "sanity_flips.csv", index=False)
        (work / "sanity_reserved.json").write_text(json.dumps(san.get("reserved"), indent=2, default=float))
        return 0

    if a.cmd == "figures":
        FIG.mkdir(exist_ok=True)
        fig_taxonomy(pd.read_csv(work / "taxonomy_reference.csv"),
                     pd.read_csv(work / "taxonomy_refine.csv"), FIG / "hitl_taxonomy.png")
        fig_fat(sanity(a.dataset, a.dataset_reserved, work), FIG / "hitl_fat_v4_v5.png")
        fig_montage(pd.read_csv(Path(a.dataset) / "flips.csv"), model, FIG / "hitl_flip_montage.png")
        print("wrote figures/hitl_taxonomy.png, hitl_fat_v4_v5.png, hitl_flip_montage.png")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
