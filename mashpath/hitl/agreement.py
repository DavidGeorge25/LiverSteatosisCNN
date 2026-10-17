"""How much the reviewers agree, with each other and with their consensus.

AGREEMENT IS NOT ACCURACY, and with no ground truth it is the ceiling on any
accuracy claim: a model cannot be shown to match experts more closely than
experts match each other. Every number here is about reviewers; the model
appears nowhere. (`finetune.py` reports the model against the consensus.)

THREE LEVELS, because they fail differently:

  objects     Per candidate outline, each reviewer's effective call -- their
              explicit verdict, or the teacher's if they left it alone. Cohen's
              kappa per pair of reviewers and Fleiss' kappa over all, on the
              binary call (fat_macro vs everything else) and on the full class.
              Reported twice: over ALL objects of the shared tiles (inflated by
              the many easy objects nobody touched) and over DISPUTED objects
              only (touched by at least one reviewer) -- the honest one.
  pixels      Each reviewer's own label (`apply.reviewer_mask`, the exact mask
              the trainer would see from that reviewer alone), Dice per tile
              between every pair. Two empty masks agree (1.0), as in unet.dice.
  tile calls  Cohen's kappa per call (micro, quality, Ld/Sd present) per pair,
              on tiles both reviewers answered.

PER REVIEWER VS CONSENSUS is leave-one-out: each reviewer against the
majority of the OTHERS, so nobody is graded partly against themselves. Sorted
worst first -- the reviewer furthest from the others is the one whose
calibration session should be repeated before their corrections are trusted.

CONSENSUS RECORDS (`consensus_records`) hold the object majority and the tile
call majority per tile, for reporting and for the subtype analysis. They do
NOT carry merged regions: the pixel consensus is `apply.refine`'s per-pixel
majority over the raw records, which is what both the refined training set and
the reference masks are built from.
"""

from __future__ import annotations

import itertools
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from . import schema

NOT_FAT = "not_fat_teacher"      # an untouched outline the teacher left out


def teacher_default(c) -> str:
    """The class an untouched candidate carries: what the teacher said."""
    return {"macro": "fat_macro", "micro": "fat_micro",
            "vessel": "vessel"}.get(c.teacher_class, NOT_FAT)


def effective_verdicts(rec: schema.Correction, cands) -> dict[int, str]:
    v = {c.id: teacher_default(c) for c in cands}
    for o in rec.objects:
        if o.object_id in v:
            v[o.object_id] = o.verdict
    return v


def cohen_kappa(a: list, b: list) -> float:
    """Cohen's kappa. NaN when undefined (fewer than 2 items, or both raters
    used a single, identical category -- agreement then carries no
    information beyond chance)."""
    if len(a) < 2 or len(a) != len(b):
        return float("nan")
    cats = sorted(set(a) | set(b))
    if len(cats) < 2:
        return float("nan")
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[c] * cb[c] for c in cats) / (n * n)
    return float("nan") if pe >= 1 else float((po - pe) / (1 - pe))


def fleiss_kappa(table: np.ndarray) -> float:
    """Fleiss' kappa from an (items x categories) count table with the same
    number of raters on every item."""
    t = np.asarray(table, float)
    if t.shape[0] < 2:
        return float("nan")
    n = t.sum(1)
    if not np.all(n == n[0]) or n[0] < 2:
        return float("nan")
    n = n[0]
    p_j = t.sum(0) / t.sum()
    P_i = ((t * t).sum(1) - n) / (n * (n - 1))
    Pbar, Pe = P_i.mean(), (p_j ** 2).sum()
    return float("nan") if Pe >= 1 else float((Pbar - Pe) / (1 - Pe))


def dice(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    d = a.sum() + b.sum()
    return 1.0 if d == 0 else float(2 * (a & b).sum() / d)


def _binary(v: str) -> int:
    return int(v == "fat_macro")


# ---- per-tile material ---------------------------------------------------------

class TileView:
    """Everything agreement needs for one tile: the enumeration, and each
    reviewer's effective verdicts and pixel mask. Enumerated once."""

    def __init__(self, tile_id: str, recs: list[schema.Correction], root: Path,
                 masks: bool = True):
        from .apply import reviewer_mask
        from .candidates import tile_candidates
        self.tile_id = tile_id
        self.tile, self.tc = tile_candidates(tile_id, root)
        self.recs = {r.reviewer_id: r for r in recs}
        self.verdicts = {rid: effective_verdicts(r, self.tc.candidates)
                         for rid, r in self.recs.items()}
        self.masks = {}
        if masks:
            for rid, r in self.recs.items():
                self.masks[rid] = reviewer_mask(self.tile, self.tc, r, root)["mask"]

    @property
    def reviewers(self) -> list[str]:
        return sorted(self.recs)


def build_views(records: Iterable[schema.Correction], root: str | Path,
                tiles: set[str] | None = None, min_reviewers: int = 2,
                masks: bool = True, verbose: bool = False) -> dict[str, TileView]:
    latest = schema.latest(records)
    by_tile: dict[str, list[schema.Correction]] = defaultdict(list)
    # Across rounds the latest per (tile, reviewer) wins, as in apply.collapse.
    per: dict[tuple[str, str], schema.Correction] = {}
    for (tid, rid, _), r in latest.items():
        k = (tid, rid)
        if k not in per or r.created >= per[k].created:
            per[k] = r
    for (tid, _), r in per.items():
        if tiles is None or tid in tiles:
            by_tile[tid].append(r)
    out = {}
    for i, (tid, recs) in enumerate(sorted(by_tile.items())):
        if len(recs) >= min_reviewers:
            out[tid] = TileView(tid, recs, Path(root), masks)
            if verbose and (i + 1) % 10 == 0:
                print(f"  agreement: {i + 1}/{len(by_tile)} tiles", flush=True)
    return out


# ---- the statistics ------------------------------------------------------------

def object_agreement(views: dict[str, TileView]) -> pd.DataFrame:
    """One row per reviewer pair: kappa (binary, multiclass) over all and over
    disputed objects, with the object counts behind each."""
    rows = []
    reviewers = sorted({r for v in views.values() for r in v.reviewers})
    for a, b in itertools.combinations(reviewers, 2):
        all_a, all_b, dis_a, dis_b = [], [], [], []
        tiles = 0
        for v in views.values():
            if a not in v.verdicts or b not in v.verdicts:
                continue
            tiles += 1
            touched = {o.object_id for r in v.recs.values() for o in r.objects}
            for oid in v.verdicts[a]:
                x, y = v.verdicts[a][oid], v.verdicts[b][oid]
                all_a.append(x); all_b.append(y)
                if oid in touched:
                    dis_a.append(x); dis_b.append(y)
        if not tiles:
            continue
        rows.append({
            "a": a, "b": b, "tiles": tiles, "objects": len(all_a),
            "disputed": len(dis_a),
            "kappa_fat": cohen_kappa([_binary(x) for x in all_a], [_binary(x) for x in all_b]),
            "kappa_fat_disputed": cohen_kappa([_binary(x) for x in dis_a], [_binary(x) for x in dis_b]),
            "kappa_class": cohen_kappa(all_a, all_b),
            "kappa_class_disputed": cohen_kappa(dis_a, dis_b),
            "pct_agree_disputed": float(np.mean([x == y for x, y in zip(dis_a, dis_b)]))
            if dis_a else float("nan"),
        })
    return pd.DataFrame(rows)


def fleiss_objects(views: dict[str, TileView]) -> dict:
    """Fleiss' kappa on the binary fat call, over tiles grouped by reviewer
    count (Fleiss needs a constant number of raters per item)."""
    out = {}
    by_n: dict[int, list[list[int]]] = defaultdict(list)
    by_n_dis: dict[int, list[list[int]]] = defaultdict(list)
    for v in views.values():
        n = len(v.reviewers)
        touched = {o.object_id for r in v.recs.values() for o in r.objects}
        for oid in v.verdicts[v.reviewers[0]]:
            calls = [_binary(v.verdicts[r][oid]) for r in v.reviewers]
            row = [len(calls) - sum(calls), sum(calls)]
            by_n[n].append(row)
            if oid in touched:
                by_n_dis[n].append(row)
    for n in sorted(by_n):
        out[f"{n}_raters"] = {"objects": len(by_n[n]),
                              "fleiss_fat": fleiss_kappa(np.array(by_n[n])),
                              "disputed": len(by_n_dis[n]),
                              "fleiss_fat_disputed": fleiss_kappa(np.array(by_n_dis[n]))
                              if by_n_dis[n] else float("nan")}
    return out


def pixel_agreement(views: dict[str, TileView]) -> pd.DataFrame:
    rows = []
    for v in views.values():
        for a, b in itertools.combinations(v.reviewers, 2):
            rows.append({"tile_id": v.tile_id, "a": a, "b": b,
                         "dice": dice(v.masks[a], v.masks[b]),
                         "px_a": int(v.masks[a].sum()), "px_b": int(v.masks[b].sum())})
    return pd.DataFrame(rows)


def tile_call_agreement(views: dict[str, TileView]) -> pd.DataFrame:
    rows = []
    reviewers = sorted({r for v in views.values() for r in v.reviewers})
    for key in schema.TILE_CALLS:
        for a, b in itertools.combinations(reviewers, 2):
            xa, xb = [], []
            for v in views.values():
                ra, rb = v.recs.get(a), v.recs.get(b)
                if ra and rb and key in ra.tile_calls and key in rb.tile_calls:
                    xa.append(ra.tile_calls[key]); xb.append(rb.tile_calls[key])
            if xa:
                rows.append({"call": key, "a": a, "b": b, "n": len(xa),
                             "agree": float(np.mean([x == y for x, y in zip(xa, xb)])),
                             "kappa": cohen_kappa(xa, xb)})
    return pd.DataFrame(rows)


def vs_consensus(views: dict[str, TileView]) -> pd.DataFrame:
    """Each reviewer against the leave-one-out majority of the others.
    Pixel majority ties go to the teacher, as in apply.refine."""
    acc: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for v in views.values():
        for r in v.reviewers:
            others = [o for o in v.reviewers if o != r]
            if not others:
                continue
            votes = np.sum([v.masks[o] for o in others], axis=0)
            n = len(others)
            cons = np.where(2 * votes > n, True,
                            np.where(2 * votes < n, False, v.tc.label))
            acc[r]["dice"].append(dice(v.masks[r], cons))
            acc[r]["dice_teacher"].append(dice(v.masks[r], v.tc.label))
            for oid, mine in v.verdicts[r].items():
                ov = Counter(_binary(v.verdicts[o][oid]) for o in others)
                maj = 1 if ov[1] > ov[0] else 0 if ov[0] > ov[1] else _binary(teacher_default(v.tc.by_id()[oid]))
                acc[r]["obj_mine"].append(_binary(mine)); acc[r]["obj_cons"].append(maj)
            acc[r]["seconds"].append(v.recs[r].seconds)
    rows = []
    for r, d in acc.items():
        rows.append({"reviewer": r, "tiles": len(d["dice"]),
                     "dice_vs_others": float(np.mean(d["dice"])),
                     "dice_vs_others_worst": float(np.min(d["dice"])),
                     "dice_vs_teacher": float(np.mean(d["dice_teacher"])),
                     "kappa_fat_vs_others": cohen_kappa(d["obj_mine"], d["obj_cons"]),
                     "median_seconds": float(np.median(d["seconds"]))})
    return pd.DataFrame(rows).sort_values("dice_vs_others") if rows else pd.DataFrame()


def consensus_records(views: dict[str, TileView], round_name: str) -> list[schema.Correction]:
    """Object and tile-call majority per tile; ties -> 'unsure' / omitted."""
    out = []
    for v in views.values():
        kinds = {r.reviewer_kind for r in v.recs.values()}
        objs = []
        for c in v.tc.candidates:
            calls = Counter(v.verdicts[r][c.id] for r in v.reviewers)
            (top, k), *rest = calls.most_common()
            tie = rest and rest[0][1] == k
            verdict = "unsure" if tie else top
            if verdict == NOT_FAT:
                continue              # majority left it as the teacher had it
            if verdict == teacher_default(c) and not tie:
                continue
            objs.append(schema.ObjectVerdict(c.id, verdict, c.teacher_said))
        calls = {}
        for key in schema.TILE_CALLS:
            vals = Counter(r.tile_calls[key] for r in v.recs.values() if key in r.tile_calls)
            if vals:
                (top, k), *rest = vals.most_common()
                if not (rest and rest[0][1] == k) and 2 * k > len(v.reviewers) - 0:
                    calls[key] = top
        ok = [r.label_ok for r in v.recs.values() if r.label_ok is not None]
        out.append(schema.Correction(
            tile_id=v.tile_id, reviewer_id=f"consensus:{round_name}",
            reviewer_kind="pathologist" if kinds == {"pathologist"} else "model",
            round=f"{round_name}_consensus",
            teacher=next(iter(v.recs.values())).teacher, objects=objs,
            tile_calls=calls,
            label_ok=(sum(ok) * 2 > len(ok)) if ok else None,
            confidence=int(round(np.median([r.confidence for r in v.recs.values()]))),
            notes=f"majority of {len(v.reviewers)}: {', '.join(v.reviewers)}; "
                  "regions not merged -- pixel consensus is apply.refine",
            client="hitl-agreement/1").validate())
    return out


def run(records: Iterable[schema.Correction], root: str | Path,
        tiles: set[str] | None = None, verbose: bool = False) -> dict:
    views = build_views(records, root, tiles, min_reviewers=2, verbose=verbose)
    if not views:
        return {"tiles": 0}
    pix = pixel_agreement(views)
    return {"tiles": len(views), "views": views,
            "objects": object_agreement(views), "fleiss": fleiss_objects(views),
            "pixels": pix, "tile_calls": tile_call_agreement(views),
            "vs_consensus": vs_consensus(views)}


def report(res: dict, title: str = "Inter-reviewer agreement") -> str:
    L = [f"## {title}", ""]
    if not res.get("tiles"):
        return "\n".join(L + ["No tile has two or more reviewers yet.", ""])
    L.append(f"{res['tiles']} tiles with two or more reviewers. Agreement, not "
             "accuracy: it bounds what any model can be shown to achieve.")
    vc = res["vs_consensus"]
    if len(vc):
        L += ["", "### Each reviewer vs the others (leave-one-out), worst first", "",
              "| reviewer | tiles | Dice vs others | worst tile | Dice vs teacher | kappa fat vs others | median s/tile |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for _, r in vc.iterrows():
            L.append(f"| {r.reviewer} | {r.tiles} | {r.dice_vs_others:.3f} | "
                     f"{r.dice_vs_others_worst:.3f} | {r.dice_vs_teacher:.3f} | "
                     f"{r.kappa_fat_vs_others:.3f} | {r.median_seconds:.0f} |")
    ob = res["objects"]
    if len(ob):
        L += ["", "### Objects, per pair", "",
              "| a | b | tiles | objects | disputed | kappa fat (all) | kappa fat (disputed) | kappa class (disputed) | % agree disputed |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for _, r in ob.sort_values("kappa_fat_disputed").iterrows():
            L.append(f"| {r.a} | {r.b} | {r.tiles} | {r.objects} | {r.disputed} | "
                     f"{r.kappa_fat:.3f} | {r.kappa_fat_disputed:.3f} | "
                     f"{r.kappa_class_disputed:.3f} | {r.pct_agree_disputed:.2f} |")
    for k, f in res["fleiss"].items():
        L.append(f"\nFleiss kappa (fat call), {k.replace('_', ' ')}: "
                 f"{f['fleiss_fat']:.3f} over {f['objects']} objects; "
                 f"{f['fleiss_fat_disputed']:.3f} over {f['disputed']} disputed.")
    px = res["pixels"]
    if len(px):
        g = px.groupby(["a", "b"])["dice"].agg(["count", "mean", "min"]).reset_index()
        L += ["", "### Pixels: Dice between reviewers' own labels", "",
              "| a | b | tiles | mean Dice | worst tile |", "| --- | --- | ---: | ---: | ---: |"]
        for _, r in g.sort_values("mean").iterrows():
            L.append(f"| {r.a} | {r.b} | {int(r['count'])} | {r['mean']:.3f} | {r['min']:.3f} |")
    tc = res["tile_calls"]
    if len(tc):
        L += ["", "### Tile calls", "", "| call | a | b | n | % agree | kappa |",
              "| --- | --- | --- | ---: | ---: | ---: |"]
        for _, r in tc.iterrows():
            k = "—" if pd.isna(r.kappa) else f"{r.kappa:.3f}"
            L.append(f"| {r.call} | {r.a} | {r.b} | {r.n} | {r.agree:.2f} | {k} |")
    L += ["", "Kappa over ALL objects is inflated by the outlines nobody touched; "
          "the disputed column is the one to quote. NaN = undefined (one category "
          "only, or too few items).", ""]
    return "\n".join(L)
