"""Where the student loses to the reviewers: an error taxonomy on the REFERENCE.

`student_eval.score` says HOW FAR a student sits from the A/B consensus
(0.70-0.72 Dice whatever labels it trained on, against 0.87 for the labels
themselves). This says WHERE: which objects, which pixels, which tiles.

    python -m mashpath.hitl.student_errors --run v5=outputs/unet/r1_v5_legacy \\
        --run v4=outputs/unet/r1_v4_legacy [--out outputs/hitl/student_errors]

Each run is `DIR/<held-out batch>/best.keras`; a reference tile is predicted
under the fold that held its batch out (out-of-batch and out-of-tile, exactly
as `student_eval` grades). Predictions are cached as packed bits in
`<out>/<name>_pred.npz`, so a re-run with the same checkpoints is instant.

FOUR VIEWS of the same 400 double-read tiles, all against the consensus mask
`student_eval.build_consensus` cached (A/B per-pixel majority, ties to the
teacher).

  objects   Every candidate of the teacher's enumeration
            (`candidates.tile_candidates`) is called fat by the consensus when
            at least half of its BODY lies in the consensus mask, and by the
            student likewise. The body is the pixel set a verdict moves: the
            label part of a macro candidate, the core of any other (what a
            reviewer's "fat_macro" adds; `apply.reviewer_mask`). So the object
            consensus here is read off the same mask the pixel Dice is scored
            on; the verdict-based rule `refeval.add_consensus` uses (A and B
            agree, else the teacher) is carried along as a cross-check and
            agrees on > 99% of objects. Consensus fat in NO candidate (painted
            regions, droplets the loosest threshold never saw) is counted on
            its own.
  pixels    1 - Dice of a tile is |cons XOR student| / (|cons| + |student|).
            The XOR is partitioned, in this order, into
              missed_object     consensus-fat body of an object the student
                                does not call fat
              invented_object   student fat within 3 px of an object the
                                student calls fat and the consensus does not
              boundary          any remaining disagreement within 3 px of an
                                object BOTH call fat (its rim, or a hole)
              missed_nocand     remaining consensus fat outside every candidate
              missed_other      remaining consensus fat inside a candidate (a
                                missed object's pixels beyond its body; rare)
              invented_partial  remaining student fat inside a candidate the
                                student does NOT call fat by the 50% rule: a
                                chunk of a vessel lumen or an airspace
              invented_outside  remaining student fat outside every candidate
            The boundary term also carries its sign (consensus-only vs
            student-only pixels), which says whether the student is tight or
            loose on the droplets both sides agree on.
            Two weightings. Pixel MASS pools the XOR over tiles and is owned
            by the fat-rich tiles; the DICE DEFICIT splits each tile's
            (1 - Dice) in proportion to its XOR, so a near-empty tile with 60
            invented pixels and Dice 0 weighs as much as a tile with 20,000
            wrong pixels. The second is the one that explains the mean Dice
            the student is graded on.
  tiles     The worst tiles, and the share of the deficit that sits on the
            lung-flagged (`nonliver/flagged.txt`) and near-empty tiles.
  sizes     Recall of consensus-fat objects by body area, by batch.

Model-reviewed consensus (two Claude vision passes), not ground truth: a
"missed object" is an object the reviewers called fat and the student did
not, and nothing here says which of them is right.
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .agreement import _binary, effective_verdicts
from .candidates import tile_candidates
from .config import DEFAULT_ROOT, REPO
from .refeval import reference_reads
from .student_eval import OUT as EVAL_OUT
from .student_eval import dice

OUT = REPO / "outputs" / "hitl" / "student_errors"
FLAGGED = REPO / "outputs" / "hitl" / "nonliver" / "flagged.txt"
FIG = REPO / "figures" / "student_errors_montage.png"
TILE = 512
BAND_PX = 3
NEAR_EMPTY_PX = 500
CATS = ("missed_object", "missed_nocand", "missed_other", "boundary",
        "invented_object", "invented_partial", "invented_outside")
REF_TILES = REPO / "outputs" / "hitl" / "corrector" / "ref_tiles_all.csv"
SIZE_BINS = ((0, 100, "<100"), (100, 400, "100-400"), (400, 1600, "400-1600"),
             (1600, np.inf, ">1600"))
# Okabe-Ito: blue for the reviewers, orange for the student.
C_CONS, C_STU = (0, 114, 178), (230, 159, 0)


# ---------------------------------------------------------------------------
# the rules (pure numpy; tested on synthetic masks)
# ---------------------------------------------------------------------------

def size_bin(area_px: float) -> str:
    """Half-open bins: [0, 100), [100, 400), [400, 1600), [1600, inf)."""
    for lo, hi, name in SIZE_BINS:
        if lo <= area_px < hi:
            return name
    return SIZE_BINS[-1][2]


def object_maps(tc) -> tuple[np.ndarray, np.ndarray]:
    """(full_id, body_id): int32 images with the candidate id on every pixel
    of its full reference component / of its body (label part for macro,
    core otherwise -- `Candidate._crop` falls back to the full component
    when the core is empty). Candidates are disjoint, so both are maps."""
    full = tc.id_map()
    body = np.zeros(tc.shape, np.int32)
    for c in tc.candidates:
        x0, y0, x1, y1 = c.bbox
        crop = c._crop("label") if c.in_label else c._crop("core")
        body[y0:y1, x0:x1][crop] = c.id
    return full, body


def object_fractions(mask: np.ndarray, id_map: np.ndarray, n: int) -> np.ndarray:
    """Fraction of each object's pixels (ids 1..n in `id_map`) that `mask`
    covers; index 0 is the background and comes back 0."""
    sel = id_map > 0
    ids = id_map[sel]
    cnt = np.bincount(ids, minlength=n + 1).astype(float)
    hit = np.bincount(ids, weights=mask[sel].astype(float), minlength=n + 1)
    out = np.where(cnt > 0, hit / np.maximum(cnt, 1), 0.0)
    out[0] = 0.0
    return out


def object_calls(mask: np.ndarray, body_id: np.ndarray, n: int,
                 thr: float = 0.5) -> np.ndarray:
    """bool per id (0..n): the object is fat when >= `thr` of its body is in
    `mask`. Index 0 is always False."""
    return object_fractions(mask, body_id, n) >= thr


def _dilate(m: np.ndarray, px: int) -> np.ndarray:
    if px <= 0:
        return m.astype(bool)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
    return cv2.dilate(m.astype(np.uint8), k).astype(bool)


def decompose(cons: np.ndarray, stu: np.ndarray, full_id: np.ndarray,
              body_id: np.ndarray, cons_fat: np.ndarray, stu_fat: np.ndarray,
              band_px: int = BAND_PX, masks: bool = False) -> dict:
    """Partition `cons XOR stu` into CATS, in that priority order (module
    docstring). `cons_fat` / `stu_fat` are bool arrays indexed by candidate
    id (0 = background, False). Returns pixel counts, plus the category
    masks under "masks" when asked."""
    cons, stu = cons.astype(bool), stu.astype(bool)
    cf, sf = np.asarray(cons_fat, bool).copy(), np.asarray(stu_fat, bool).copy()
    cf[0] = sf[0] = False
    miss, inv = cons & ~stu, stu & ~cons
    m_obj = miss & (cf & ~sf)[body_id]
    i_obj = inv & _dilate((sf & ~cf)[full_id], band_px)
    rest = (miss | inv) & ~m_obj & ~i_obj
    bnd = rest & _dilate((cf & sf)[body_id], band_px)
    rest &= ~bnd
    nocand = full_id == 0
    parts = {"missed_object": m_obj, "missed_nocand": rest & miss & nocand,
             "missed_other": rest & miss & ~nocand, "boundary": bnd,
             "invented_object": i_obj, "invented_partial": rest & inv & ~nocand,
             "invented_outside": rest & inv & nocand}
    out = {k: int(v.sum()) for k, v in parts.items()}
    out["xor"] = int((miss | inv).sum())
    out["boundary_miss"] = int((bnd & miss).sum())
    out["boundary_inv"] = int((bnd & inv).sum())
    if masks:
        out["masks"] = parts
    return out


def dominant(row) -> str:
    vals = {k: row[k] for k in CATS}
    return "none" if max(vals.values()) == 0 else max(vals, key=vals.get)


# ---------------------------------------------------------------------------
# predictions (TF; cached)
# ---------------------------------------------------------------------------

def _unpack(packed: np.ndarray) -> np.ndarray:
    return np.unpackbits(packed)[: TILE * TILE].reshape(TILE, TILE).astype(bool)


def predict_reference(name: str, run_dir: Path, meta: pd.DataFrame, out: Path,
                      root: Path = DEFAULT_ROOT) -> Path:
    """`<out>/<name>_pred.npz`: packed student masks for every reference tile,
    each under the fold that held its batch out. Folds without a checkpoint
    are skipped (their tiles are absent from the cache and from every table)."""
    path = out / f"{name}_pred.npz"
    if path.exists():
        have = set(np.load(path).files)
        if set(meta["tile_id"]) <= have:
            print(f"{name}: predictions cached ({len(have)} tiles)")
            return path
    import keras
    from ..train.finetune import predict_masks
    masks: dict[str, np.ndarray] = {}
    t0 = time.time()
    for batch, g in meta.groupby("batch"):
        ck = Path(run_dir) / batch / "best.keras"
        if not ck.exists():
            print(f"{name}: no checkpoint for {batch}, skipped")
            continue
        model = keras.models.load_model(str(ck), compile=False)
        pred = predict_masks(model, Path(root), list(g["tile_id"]))
        masks.update({t: np.packbits(m) for t, m in pred.items()})
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **masks)
    print(f"{name}: predicted {len(masks)} tiles in {time.time() - t0:.0f}s -> {path}")
    return path


# ---------------------------------------------------------------------------
# one tile, every run (process pool; no TF here)
# ---------------------------------------------------------------------------

_W: dict = {}


def _init(root: str, reads: dict, preds: dict[str, str], cons: str) -> None:
    _W["root"], _W["reads"] = root, reads
    _W["preds"] = {n: np.load(p) for n, p in preds.items()}
    _W["cons"] = np.load(cons)


def _one(tid: str) -> dict:
    tile, tc = tile_candidates(tid, _W["root"])
    cons = _unpack(_W["cons"][tid])
    full_id, body_id = object_maps(tc)
    n = len(tc.candidates)
    cf = object_fractions(cons, body_id, n)
    y_cons = cf >= 0.5
    reads = _W["reads"].get(tid, {})
    verd = {}
    if "A" in reads and "B" in reads:
        vA = effective_verdicts(reads["A"], tc.candidates)
        vB = effective_verdicts(reads["B"], tc.candidates)
        for c in tc.candidates:
            a, b = _binary(vA[c.id]), _binary(vB[c.id])
            verd[c.id] = a if a == b else int(c.in_label)
    body_px = np.bincount(body_id[body_id > 0], minlength=n + 1)
    full_px = np.bincount(full_id[full_id > 0], minlength=n + 1)
    nocand = cons & (full_id == 0)
    n_cc = int(cv2.connectedComponents(nocand.astype(np.uint8))[0]) - 1 if nocand.any() else 0
    base = {"tile_id": tid, "tissue_px": int(tile.tissue.sum()), "px_cons": int(cons.sum()),
            "nocand_px": int(nocand.sum()), "nocand_cc": n_cc, "n_cand": n}
    out = {"tile_id": tid, "runs": {}}
    for name, pz in _W["preds"].items():
        if tid not in pz.files:
            continue
        stu = _unpack(pz[tid])
        sf = object_fractions(stu, body_id, n)
        y_stu = sf >= 0.5
        parts = decompose(cons, stu, full_id, body_id, y_cons, y_stu)
        objs = [{"tile_id": tid, "object_id": c.id, "teacher_class": c.teacher_class,
                 "reason": c.reason.split(":")[0], "touches_border": c.touches_border,
                 "body_px": int(body_px[c.id]), "full_px": int(full_px[c.id]),
                 "cons_frac": float(cf[c.id]), "stu_frac": float(sf[c.id]),
                 "y_cons": int(y_cons[c.id]), "y_stu": int(y_stu[c.id]),
                 "y_cons_verdict": verd.get(c.id, np.nan)} for c in tc.candidates]
        row = dict(base, px_stu=int(stu.sum()), inter=int((cons & stu).sum()),
                   dice=dice(cons, stu), nocand_caught_px=int((nocand & stu).sum()), **parts)
        out["runs"][name] = {"objs": objs, "tile": row}
    return out


# ---------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------

def object_table(o: pd.DataFrame) -> pd.DataFrame:
    """Per teacher class (and class:reason): n, consensus-fat rate, student
    recall / precision on the >= 50% rule, and the raw miss / invent counts."""
    rows = []
    groups = [("all", "all", o)]
    groups += [("class", k, g) for k, g in o.groupby("teacher_class")]
    groups += [("class:reason", f"{k[0]}:{k[1]}", g)
               for k, g in o.groupby(["teacher_class", "reason"]) if len(g) >= 20]
    for level, key, g in groups:
        yc, ys = g["y_cons"].to_numpy(bool), g["y_stu"].to_numpy(bool)
        tp = int((yc & ys).sum())
        nc, ns = int(yc.sum()), int(ys.sum())
        v = g["y_cons_verdict"]
        rows.append({"level": level, "group": key, "n": len(g), "cons_fat": nc,
                     "cons_fat_rate": nc / max(len(g), 1),
                     "student_fat": ns,
                     "recall": tp / nc if nc else np.nan,
                     "precision": tp / ns if ns else np.nan,
                     "missed": nc - tp, "invented": ns - tp,
                     "invented_nonlung": int((ys & ~yc & ~g["lung"].to_numpy(bool)).sum()),
                     "verdict_rule_agrees": float((v.dropna() == g.loc[v.notna(), "y_cons"]).mean())
                     if v.notna().any() else np.nan})
    return pd.DataFrame(rows)


def pixel_table(t: pd.DataFrame) -> pd.DataFrame:
    """Per batch and pooled: the XOR split by category, as pixel mass and as
    Dice deficit (sum over tiles of cat_px / (px_cons + px_stu), against the
    sum of (1 - dice))."""
    rows = []
    for batch, g in list(t.groupby("batch")) + [("all", t)]:
        denom = (g["px_cons"] + g["px_stu"]).to_numpy(float)
        deficit = (1 - g["dice"]).to_numpy()
        tot_def = deficit.sum()
        xor = g["xor"].sum()
        r = {"batch": batch, "tiles": len(g), "dice_mean": g["dice"].mean(),
             "dice_pooled": 2 * g["inter"].sum() / max(1, (g["px_cons"] + g["px_stu"]).sum()),
             "xor_px": int(xor), "deficit_sum": tot_def,
             "boundary_tight": g["boundary_miss"].sum() / g["boundary"].sum()
             if g["boundary"].sum() else np.nan}
        for k in CATS:
            px = g[k].to_numpy(float)
            r[f"{k}_px"] = int(px.sum())
            r[f"{k}_mass"] = px.sum() / xor if xor else np.nan
            with np.errstate(invalid="ignore", divide="ignore"):
                per = np.where(denom > 0, px / np.maximum(denom, 1), 0.0)
            r[f"{k}_deficit"] = per.sum() / tot_def if tot_def else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def deficit_shares(t: pd.DataFrame) -> pd.DataFrame:
    """How much of the mean-Dice deficit sits on lung-flagged / near-empty
    tiles, and the mean Dice of the rest."""
    deficit = 1 - t["dice"]
    tot = deficit.sum()
    rows = []
    empty = t["px_cons"] == 0
    for name, sel in (("lung-flagged", t["lung"]),
                      ("consensus empty (0 px)", empty),
                      ("consensus empty, student > 0 px (Dice 0)", empty & (t["px_stu"] > 0)),
                      ("consensus empty, student > 0 px, not lung", empty & (t["px_stu"] > 0) & ~t["lung"]),
                      (f"< {NEAR_EMPTY_PX} consensus px", t["px_cons"] < NEAR_EMPTY_PX),
                      (f"< {NEAR_EMPTY_PX} px, not lung", (t["px_cons"] < NEAR_EMPTY_PX) & ~t["lung"]),
                      ("either", t["lung"] | (t["px_cons"] < NEAR_EMPTY_PX))):
        rows.append({"subset": name, "tiles": int(sel.sum()),
                     "dice_in": t.loc[sel, "dice"].mean() if sel.any() else np.nan,
                     "deficit_share": deficit[sel].sum() / tot if tot else np.nan,
                     "dice_without": t.loc[~sel, "dice"].mean() if (~sel).any() else np.nan,
                     "tiles_without": int((~sel).sum())})
    return pd.DataFrame(rows)


def size_table(o: pd.DataFrame) -> pd.DataFrame:
    """Student recall of consensus-fat objects by body-area bin x batch."""
    f = o[o["y_cons"] == 1].copy()
    f["bin"] = f["body_px"].map(size_bin)
    order = [b[2] for b in SIZE_BINS]
    rows = []
    for batch, g in list(f.groupby("batch")) + [("all", f)]:
        r = {"batch": batch}
        for b in order:
            gb = g[g["bin"] == b]
            r[f"n {b}"] = len(gb)
            r[f"recall {b}"] = gb["y_stu"].mean() if len(gb) else np.nan
        r["n all"] = len(g)
        r["recall all"] = g["y_stu"].mean() if len(g) else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# markdown
# ---------------------------------------------------------------------------

def _short(batch: str) -> str:
    return (batch.replace("_HE", "").replace(" HE", "").replace("HE", "")
            .replace("P273-2026-02-13_", "").replace("2026-04-20_", "").replace("2025-07-09_", ""))


def _pct(x) -> str:
    return "—" if pd.isna(x) else f"{100 * x:.0f}%"


def _md(df: pd.DataFrame, cols: list[tuple[str, str, object]]) -> str:
    head = "| " + " | ".join(h for _, h, _ in cols) + " |"
    L = [head, "|" + " --- |" * len(cols)]
    for r in df.to_dict("records"):   # not iterrows: an all-numeric row would upcast ints to float
        L.append("| " + " | ".join(f(r[c]) if callable(f) else str(r[c]) for c, _, f in cols) + " |")
    return "\n".join(L)


def md_objects(ot: pd.DataFrame) -> str:
    g = ot[ot["level"] != "class:reason"]
    cols = [("group", "teacher class", str), ("n", "n", str), ("cons_fat_rate", "cons fat", _pct),
            ("recall", "student recall", _pct), ("precision", "student precision", _pct),
            ("missed", "cons fat, student miss", str), ("invented", "cons not, student fat", str),
            ("invented_nonlung", "…of which non-lung tiles", str)]
    return _md(g, cols)


def md_reasons(ot: pd.DataFrame, top: int = 10) -> str:
    g = ot[ot["level"] == "class:reason"].copy()
    g["err"] = g["missed"] + g["invented"]
    g = g.sort_values("err", ascending=False).head(top)
    cols = [("group", "class:reason", str), ("n", "n", str), ("cons_fat_rate", "cons fat", _pct),
            ("recall", "recall", _pct), ("precision", "precision", _pct),
            ("missed", "missed", str), ("invented", "invented", str)]
    return _md(g, cols)


def md_pixels(pt: pd.DataFrame, weight: str) -> str:
    g = pt.copy()
    g["batch"] = g["batch"].map(lambda b: b if b == "all" else _short(b))
    cols = [("batch", "batch", str), ("tiles", "tiles", str),
            ("dice_mean", "Dice", lambda x: f"{x:.3f}"), ("xor_px", "XOR px", lambda x: f"{x:,}")]
    cols += [(f"{k}_{weight}", k.replace("_", " "), _pct) for k in CATS]
    if weight == "mass":
        cols.append(("boundary_tight", "boundary: student tight", _pct))
    return _md(g, cols)


def md_shares(ds: pd.DataFrame) -> str:
    cols = [("subset", "subset", str), ("tiles", "tiles", str),
            ("dice_in", "Dice on them", lambda x: f"{x:.3f}"),
            ("deficit_share", "share of (1 − mean Dice)", _pct),
            ("dice_without", "Dice without them", lambda x: f"{x:.3f}"),
            ("tiles_without", "tiles left", str)]
    return _md(ds, cols)


def md_tiles(tt: pd.DataFrame, n: int = 40) -> str:
    g = tt.sort_values(["dice", "xor"], ascending=[True, False]).head(n).copy()
    g["batch"] = g["batch"].map(_short)
    g["tissue"] = g["tissue_px"] / (TILE * TILE)
    cols = [("tile_id", "tile", str), ("batch", "batch", str),
            ("tissue", "tissue", _pct), ("px_cons", "cons px", str), ("px_stu", "student px", str),
            ("dice", "Dice", lambda x: f"{x:.2f}"), ("lung", "lung", lambda x: "yes" if x else ""),
            ("dominant", "dominant error", str)]
    return _md(g, cols)


def md_sizes(st: pd.DataFrame) -> str:
    g = st.copy()
    g["batch"] = g["batch"].map(lambda b: b if b == "all" else _short(b))
    cols = [("batch", "batch", str)]
    for b in [s[2] for s in SIZE_BINS] + ["all"]:
        cols.append((f"recall {b}", f"{b} px", lambda x: _pct(x)))
        cols.append((f"n {b}", "n", str))
    return _md(g, cols)


def reading(name: str, pt: pd.DataFrame, ds: pd.DataFrame, st: pd.DataFrame,
            ot: pd.DataFrame, nocand: dict) -> str:
    pooled = pt[pt["batch"] == "all"].iloc[0]
    by_def = sorted(CATS, key=lambda k: -pooled[f"{k}_deficit"])
    by_mass = sorted(CATS, key=lambda k: -pooled[f"{k}_mass"])
    per_batch = []
    for _, r in pt[pt["batch"] != "all"].iterrows():
        k = max(CATS, key=lambda c: r[f"{c}_deficit"])
        per_batch.append(f"{_short(r['batch'])} {r['dice_mean']:.2f}: {k.replace('_', ' ')} "
                         f"{_pct(r[f'{k}_deficit'])}")
    sz = st[st["batch"] == "all"].iloc[0]
    cls = ot.set_index("group")
    lines = [
        f"**{name}.** Mean Dice {pooled['dice_mean']:.3f}, pooled (pixel) Dice "
        f"{pooled['dice_pooled']:.3f}; {pooled['xor_px']:,} disagreeing pixels on "
        f"{int(pooled['tiles'])} tiles.",
        "- By Dice deficit (what the mean Dice is made of): " + ", ".join(
            f"{k.replace('_', ' ')} {_pct(pooled[f'{k}_deficit'])}" for k in by_def) + ".",
        "- By pixel mass (what the fat-rich tiles are made of): " + ", ".join(
            f"{k.replace('_', ' ')} {_pct(pooled[f'{k}_mass'])}" for k in by_mass)
        + f". Of the boundary pixels {_pct(pooled['boundary_tight'])} are consensus-only: the student is "
        + ("tight" if pooled["boundary_tight"] > 0.5 else "loose") + " on agreed droplets.",
        "- Per batch, Dice and the category that owns most of its deficit: " + "; ".join(per_batch) + ".",
        "- Recall of consensus-fat objects by body area: " + ", ".join(
            f"{b} px {_pct(sz[f'recall {b}'])} (n={int(sz[f'n {b}'])})" for b in [s[2] for s in SIZE_BINS])
        + f"; all {_pct(sz['recall all'])}.",
        "- Objects: macro recall " + _pct(cls.at["macro", "recall"]) + ", precision "
        + _pct(cls.at["macro", "precision"]) + "; "
        + ", ".join(f"{c} {_pct(cls.at[c, 'cons_fat_rate'])} consensus-fat, recall {_pct(cls.at[c, 'recall'])}, "
                    f"{int(cls.at[c, 'invented'])} invented"
                    for c in ("contested", "rejected", "vessel", "micro") if c in cls.index) + ".",
        f"- Consensus fat in no candidate: {nocand['px']:,} px in {nocand['cc']} components on "
        f"{nocand['tiles']} tiles; the student catches {_pct(nocand['caught'])} of those pixels.",
        "- " + "; ".join(f"{r['subset']}: {int(r['tiles'])} tiles carry {_pct(r['deficit_share'])} of the deficit "
                         f"(Dice {r['dice_in']:.2f} on them, {r['dice_without']:.3f} without)"
                         for _, r in ds.iterrows()) + ".",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# montage
# ---------------------------------------------------------------------------

def _tile_short(tid: str) -> str:
    s, _, xy = tid.partition("__tile_")
    return s.replace("_HE", "") + " " + xy.replace("_", " ").replace("x0", "x").replace("y0", "y")


def _panel(tid: str, cons: np.ndarray, stu: np.ndarray, root: Path, size: int) -> np.ndarray:
    rgb = cv2.cvtColor(cv2.imread(str(Path(root) / "images" / f"{tid}.png")), cv2.COLOR_BGR2RGB)
    img = rgb.astype(np.float32)
    fill = np.array(C_STU, np.float32)
    img[stu] = 0.5 * img[stu] + 0.5 * fill
    img = img.astype(np.uint8)
    cs, _ = cv2.findContours(cons.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(img, cs, -1, C_CONS, 3)
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


def pick_rows(t: pd.DataFrame, n: int = 6) -> list[tuple[str, pd.DataFrame]]:
    """Four rows of `n` distinct tiles: worst Dice (non-lung), most missed
    consensus fat, most invented fat, largest boundary-only error."""
    seen: set[str] = set()
    t = t.assign(miss_px=t["px_cons"] - t["inter"], inv_px=t["px_stu"] - t["inter"],
                 bnd_share=t["boundary"] / t["xor"].replace(0, np.nan))

    def take(df: pd.DataFrame) -> pd.DataFrame:
        g = df[~df["tile_id"].isin(seen)].head(n)
        seen.update(g["tile_id"])
        return g

    rows = [("worst Dice, non-lung tiles",
             take(t[~t["lung"]].sort_values(["dice", "xor"], ascending=[True, False]))),
            ("most consensus fat missed (px)", take(t.sort_values("miss_px", ascending=False))),
            ("most fat invented (px)", take(t.sort_values("inv_px", ascending=False)))]
    b = t[t["bnd_share"] >= 0.5].sort_values("boundary", ascending=False)
    b = pd.concat([b, t.sort_values("boundary", ascending=False)])
    b = b.drop_duplicates("tile_id")
    rows.append(("largest boundary-only error (boundary ≥ 50% of XOR)", take(b)))
    return rows


def montage(name: str, tiles: pd.DataFrame, pred_path: Path, cons_path: Path,
            path: Path = FIG, root: Path = DEFAULT_ROOT, size: int = 300, n: int = 6) -> Path:
    from PIL import Image, ImageDraw
    try:
        from .render import _font
    except Exception:  # pragma: no cover
        from PIL import ImageFont
        _font = lambda px: ImageFont.load_default()  # noqa: E731
    preds, cons = np.load(pred_path), np.load(cons_path)
    rows = pick_rows(tiles, n)
    cap, head, pad = 34, 26, 6
    W = n * (size + pad) + pad
    H = 44 + len(rows) * (head + size + cap + pad)
    sheet = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(sheet)
    d.text((pad, 6), f"Student {name} vs the A/B consensus on the REFERENCE: blue outline = consensus, "
                     "orange fill = student. Model-reviewed consensus, not ground truth.",
           fill=(0, 0, 0), font=_font(14))
    d.text((pad, 24), "Rows: (1) worst Dice, non-lung; (2) most consensus fat missed; "
                      "(3) most fat invented; (4) largest boundary-only error.",
           fill=(80, 80, 80), font=_font(12))
    y = 44
    for title, g in rows:
        d.text((pad, y + 4), title, fill=(0, 0, 0), font=_font(13))
        y += head
        for i, r in enumerate(g.itertuples()):
            if r.tile_id not in preds.files:
                continue
            pan = _panel(r.tile_id, _unpack(cons[r.tile_id]), _unpack(preds[r.tile_id]), root, size)
            x = pad + i * (size + pad)
            sheet.paste(Image.fromarray(pan), (x, y))
            d.text((x, y + size + 2), f"{_tile_short(r.tile_id)}  {_short(r.batch)}"
                                      + ("  LUNG" if r.lung else ""), fill=(0, 0, 0), font=_font(10))
            d.text((x, y + size + 16), f"Dice {r.dice:.2f}  cons {r.px_cons:,} px  student {r.px_stu:,} px  "
                                       f"{r.dominant.replace('_', ' ')}", fill=(80, 80, 80), font=_font(10))
        y += size + cap + pad
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path, optimize=True)
    if path.stat().st_size > 5 * 1024 ** 2:
        jpg = path.with_suffix(".jpg")
        sheet.save(jpg, quality=90)
        path.unlink()
        path = jpg
    return path


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------

def load_meta(lung_path: Path = FLAGGED) -> pd.DataFrame:
    meta = pd.read_csv(EVAL_OUT / "consensus.csv")
    lung = set()
    if Path(lung_path).exists():
        lung = {l.strip() for l in Path(lung_path).read_text().splitlines()
                if l.strip() and not l.startswith("#")}
    meta["lung"] = meta["tile_id"].isin(lung)
    return meta


def analyse(names: list[str], out: Path, meta: pd.DataFrame, root: Path = DEFAULT_ROOT,
            workers: int = 6) -> dict[str, dict]:
    reads = reference_reads()
    preds = {n: str(out / f"{n}_pred.npz") for n in names}
    ids = list(meta["tile_id"])
    t0 = time.time()
    with ProcessPoolExecutor(workers, initializer=_init,
                             initargs=(str(root), reads, preds, str(EVAL_OUT / "consensus.npz"))) as ex:
        res = list(ex.map(_one, ids, chunksize=4))
    print(f"taxonomy on {len(res)} tiles x {len(names)} runs in {time.time() - t0:.0f}s")
    keep = meta[["tile_id", "batch", "slide", "lung"]]
    results = {}
    for name in names:
        objs = pd.DataFrame([o for r in res for o in r["runs"].get(name, {}).get("objs", [])])
        tiles = pd.DataFrame([r["runs"][name]["tile"] for r in res if name in r["runs"]])
        objs = objs.merge(keep, on="tile_id", how="left")
        tiles = tiles.merge(keep, on="tile_id", how="left")
        tiles["dominant"] = tiles.apply(dominant, axis=1)
        tiles = tiles.sort_values(["dice", "xor"], ascending=[True, False]).reset_index(drop=True)
        ot, pt, ds, st = object_table(objs), pixel_table(tiles), deficit_shares(tiles), size_table(objs)
        nc = tiles[tiles["nocand_px"] > 0]
        nocand = {"px": int(tiles["nocand_px"].sum()), "cc": int(tiles["nocand_cc"].sum()),
                  "tiles": int(len(nc)),
                  "caught": tiles["nocand_caught_px"].sum() / max(1, tiles["nocand_px"].sum())}
        objs.to_csv(out / f"{name}_object_rows.csv", index=False)
        ot.to_csv(out / f"{name}_objects.csv", index=False)
        pt.to_csv(out / f"{name}_pixels.csv", index=False)
        tiles.to_csv(out / f"{name}_tiles.csv", index=False)
        st.to_csv(out / f"{name}_sizes.csv", index=False)
        ds.to_csv(out / f"{name}_deficit_shares.csv", index=False)
        sw = min_area_sweep(tiles, out / f"{name}_pred.npz", EVAL_OUT / "consensus.npz")
        sw.to_csv(out / f"{name}_min_area.csv", index=False)
        results[name] = {"objects": ot, "pixels": pt, "shares": ds, "sizes": st,
                         "tiles": tiles, "nocand": nocand, "object_rows": objs, "sweep": sw}
    return results


def min_area_sweep(tiles: pd.DataFrame, pred_path: Path, cons_path: Path,
                   areas: tuple[int, ...] = (0, 25, 50, 100, 200, 400, 800)) -> pd.DataFrame:
    """Mean Dice after dropping every predicted component under `area` px --
    the cheapest possible test of whether the fat the student invents on
    fat-free tiles is specks or lumens. On all tiles, on the fat-rich non-lung
    tiles (what a filter can cost), on the consensus-empty non-lung tiles and
    the lung tiles (what it can buy), with the number of consensus-empty
    tiles it returns to Dice 1."""
    preds, cons = np.load(pred_path), np.load(cons_path)
    t = tiles.set_index("tile_id")
    sm = {tid: _unpack(preds[tid]) for tid in t.index if tid in preds.files}
    cm = {tid: _unpack(cons[tid]) for tid in sm}
    lung = t["lung"].astype(bool)
    empty = t["px_cons"] == 0
    rich = (t["px_cons"] >= NEAR_EMPTY_PX) & ~lung
    rows = []
    for a in areas:
        d = {}
        for tid, s in sm.items():
            if a:
                k, lab, st, _ = cv2.connectedComponentsWithStats(s.astype(np.uint8))
                keep = np.zeros(k, bool)
                keep[1:] = st[1:, cv2.CC_STAT_AREA] >= a
                s = keep[lab]
            d[tid] = dice(cm[tid], s)
        d = pd.Series(d).reindex(t.index)
        rows.append({"min_area_px": a, "dice_all": d.mean(), "dice_fatrich_nonlung": d[rich].mean(),
                     "dice_empty_nonlung": d[empty & ~lung].mean(), "dice_lung": d[lung].mean(),
                     "empty_tiles_at_dice_1": int((empty & (d == 1.0)).sum()),
                     "empty_tiles": int(empty.sum())})
    return pd.DataFrame(rows)


def md_sweep(sw: pd.DataFrame) -> str:
    f3 = lambda x: f"{x:.3f}"  # noqa: E731
    cols = [("min_area_px", "min component px", str), ("dice_all", "Dice, all", f3),
            ("dice_fatrich_nonlung", f"≥ {NEAR_EMPTY_PX} px, not lung", f3),
            ("dice_empty_nonlung", "empty, not lung", f3), ("dice_lung", "lung", f3),
            ("empty_tiles_at_dice_1", "empty tiles at Dice 1", str)]
    return _md(sw, cols)


def label_vs_student(results: dict[str, dict], meta: pd.DataFrame) -> pd.DataFrame:
    """Mean Dice vs the consensus of the v4 teacher label (`consensus.csv`),
    the v5 label (`refeval`'s `ref_tiles_all.csv`, when present) and each
    student, on the same tile subsets and per batch: the fair statement of
    where the gap between labels and students sits."""
    base = meta[["tile_id", "batch", "px_cons", "lung", "dice_teacher"]].rename(
        columns={"dice_teacher": "v4 label"})
    if REF_TILES.exists():
        v5 = pd.read_csv(REF_TILES, usecols=["tile_id", "dice_v5_cons"]).rename(
            columns={"dice_v5_cons": "v5 label"})
        base = base.merge(v5, on="tile_id", how="left")
    for name, r in results.items():
        base = base.merge(r["tiles"][["tile_id", "dice"]].rename(columns={"dice": f"student {name}"}),
                          on="tile_id", how="left")
    cols = [c for c in base.columns if c.endswith(" label") or c.startswith("student ")]
    empty, lung = base["px_cons"] == 0, base["lung"].to_numpy(bool)
    subsets = [("all", np.ones(len(base), bool)), ("lung-flagged", lung),
               ("consensus empty, not lung", empty & ~lung),
               (f"1-{NEAR_EMPTY_PX - 1} consensus px, not lung",
                ~empty & (base["px_cons"] < NEAR_EMPTY_PX) & ~lung),
               (f">= {NEAR_EMPTY_PX} consensus px, not lung", (base["px_cons"] >= NEAR_EMPTY_PX) & ~lung)]
    subsets += [(f"batch {_short(b)}", (base["batch"] == b).to_numpy()) for b in sorted(base["batch"].unique())]
    rows = []
    for name, sel in subsets:
        sel = np.asarray(sel, bool)
        rows.append({"subset": name, "tiles": int(sel.sum()),
                     **{c: base.loc[sel, c].mean() if sel.any() else np.nan for c in cols}})
    return pd.DataFrame(rows)


def md_labels(lt: pd.DataFrame) -> str:
    cols = [("subset", "subset", str), ("tiles", "tiles", str)]
    cols += [(c, c, lambda x: "—" if pd.isna(x) else f"{x:.3f}") for c in lt.columns if c not in ("subset", "tiles")]
    return _md(lt, cols)


def write_summary(results: dict[str, dict], out: Path, fig: Path | None,
                  meta: pd.DataFrame | None = None) -> Path:
    md = [f"# Where the student loses to the reviewers ({time.strftime('%Y-%m-%d %H:%M')})", "",
          "400 REFERENCE tiles, each predicted under the fold that held its batch out, "
          "against the A/B consensus mask (`student_eval/consensus.npz`). Model-reviewed "
          "consensus, not ground truth. Rules: an object is fat for a side when >= 50% of "
          f"its body is in that side's mask; the XOR is split with a {BAND_PX} px band "
          "(`mashpath.hitl.student_errors`).", ""]
    if fig:
        md += [f"Montage: `{fig}`", ""]
    md += ["## Reading", ""]
    for name, r in results.items():
        md += [reading(name, r["pixels"], r["shares"], r["sizes"], r["objects"], r["nocand"]), ""]
    if meta is not None:
        lt = label_vs_student(results, meta)
        lt.to_csv(out / "labels_vs_students.csv", index=False)
        md += ["## Labels and students on the same tiles (mean Dice vs the consensus)", "",
               md_labels(lt), ""]
    for name, r in results.items():
        md += [f"## {name}", "",
               "### (a) objects vs the consensus, by teacher class", "", md_objects(r["objects"]), "",
               "Verdict-rule cross-check (A and B agree, else teacher) agrees with the >= 50% pixel rule on "
               + _pct(r["objects"].loc[r["objects"]["group"] == "all", "verdict_rule_agrees"].iloc[0])
               + " of objects.", "",
               "Largest class:reason groups by error count:", "", md_reasons(r["objects"]), "",
               f"Consensus fat in no candidate: {r['nocand']['px']:,} px, {r['nocand']['cc']} components, "
               f"{r['nocand']['tiles']} tiles; student catches {_pct(r['nocand']['caught'])}.", "",
               "### (b) pixels: the XOR split, as share of the Dice deficit", "",
               md_pixels(r["pixels"], "deficit"), "",
               "Same split as share of pooled pixel mass:", "", md_pixels(r["pixels"], "mass"), "",
               "### (c) tiles", "", md_shares(r["shares"]), "",
               "40 worst tiles by Dice:", "", md_tiles(r["tiles"]), "",
               "### (d) recall of consensus-fat objects by body area", "", md_sizes(r["sizes"]), ""]
        if "sweep" in r:
            md += ["### (e) minimum-component-area filter on the cached masks", "",
                   md_sweep(r["sweep"]), ""]
    path = out / "summary.md"
    path.write_text("\n".join(md))
    return path


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--run", action="append", required=True, help="name=DIR (DIR/<batch>/best.keras)")
    p.add_argument("--out", default=str(OUT))
    p.add_argument("--root", default=str(DEFAULT_ROOT))
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--montage", default=None, help="run name to draw (default: the first)")
    p.add_argument("--figure", default=str(FIG))
    p.add_argument("--no-figure", action="store_true")
    a = p.parse_args(argv)
    t0 = time.time()
    out, root = Path(a.out), Path(a.root)
    out.mkdir(parents=True, exist_ok=True)
    runs = dict(r.split("=", 1) for r in a.run)
    meta = load_meta()
    for name, d in runs.items():
        predict_reference(name, Path(d), meta, out, root)
    results = analyse(list(runs), out, meta, root, a.workers)
    fig = None
    if not a.no_figure:
        name = a.montage or list(runs)[0]
        fig = montage(name, results[name]["tiles"], out / f"{name}_pred.npz",
                      EVAL_OUT / "consensus.npz", Path(a.figure), root)
        print(f"montage ({name}): {fig}")
    path = write_summary(results, out, fig, meta)
    print(path.read_text())
    print(f"[{time.time() - t0:.0f}s]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
