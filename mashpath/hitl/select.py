"""Which tiles go to the pathologists next round, and why those.

A pathologist's afternoon is the scarcest resource in this project, so a round
is not a random sample: most of it goes where a correction changes the most.
But not all of it, and the parts that are not chosen for informativeness are
the parts that make the round's numbers mean anything.

A ROUND MANIFEST HAS FOUR KINDS OF TILE (column `role`):

  reference   The fixed expert reference set (`reference_set.csv`), built once,
              shown to EVERY pathologist, NEVER trained on in any fold. Its
              consensus is the only ground truth this project will ever have,
              and the same tiles double as the inter-rater calibration set:
              agreement between pathologists is measured where every one of
              them saw the same pixels. Round 1 carries all of it; later rounds
              carry a repeat subset (`--reference-repeat`) to measure drift.
  active      Chosen by score: student uncertainty, teacher-ensemble contest
              and student-teacher disagreement (below), stratified so every
              staining batch gets an equal quota and no slide more than
              `--max-per-slide` tiles.
  negative    Negative tissue (the CCl4 batch, derived-negative slides) ranked
              by how much fat the student INVENTS there. A loop fed only
              uncertain positive tiles learns to find more fat everywhere; the
              CCl4 floor is the column that catches that, and these tiles are
              how the corrections defend it.
  random      Uniform within batch. The only unbiased slice of the round: the
              error rate measured on active tiles is inflated by construction
              (they were chosen for being hard), so the random slice is what
              says how wrong the teacher is on an ordinary tile.

THE SCORES. Each is rank-normalised within the pool before being combined, so
no component dominates by having a larger scale.

  uncertainty    Student predictive entropy over tissue, averaged across the
                 8 dihedral transforms (test-time augmentation) and, with
                 `--mc N`, N dropout samples. Needs the fold checkpoints; uses
                 the fold that HELD OUT the tile's batch, so the uncertainty is
                 the one the model has on a stain it never saw.
  disagreement   Out-of-fold student vs teacher: (1 - dice) damped on tiles
                 where both masks are specks, plus |fat fraction difference|.
                 Read from each fold's `predictions_heldout.csv`, so it costs
                 nothing.
  contested      Teacher-ensemble contest: pixels some but not all 9 members
                 called fat, over tissue. From the manifest.

    python -m mashpath.hitl.select reference --root outputs/dataset_v4_local \\
        --n 48 --out outputs/hitl/reference_set.csv
    python -m mashpath.hitl.select round --root outputs/dataset_v4_local \\
        --runs outputs/unet/fir_lobo_v4_certainty --round r1_path \\
        --n-active 90 --reviewers 3 --overlap 0.1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ..train.splits import RESERVED_BATCHES

REPO = Path(__file__).resolve().parents[2]
HITL_OUT = REPO / "outputs" / "hitl"
REFERENCE_CSV = HITL_OUT / "reference_set.csv"
# The slide-disjoint REFERENCE pool `mashpath.hitl.sample` draws (~400 tiles,
# two model reads each), which `apply.refine_dataset` excludes by default. The
# expert reference is a subset of it, so one exclusion list covers both.
REFERENCE_POOL = HITL_OUT / "sets" / "reference.txt"
NEGATIVE_BATCHES = ("2026-04-20_CCl4_HE",)
FAT_BINS = (-1.0, 0.0005, 0.01, 0.05, 1.01)          # empty, <1%, 1-5%, >5%
FAT_BIN_NAMES = ("empty", "trace", "mild", "steatotic")


@dataclass
class SelectConfig:
    n_active: int = 90
    negative_fraction: float = 0.15
    random_fraction: float = 0.15
    max_per_slide: int = 2
    reviewers: int = 1
    overlap: float = 0.10                 # fraction of active tiles double-read
    # Reference tiles ALREADY read by this reviewer in an earlier round that
    # are shown again this round, blind, for intra-reviewer reliability
    # (role `reference_repeat`). 0 = none.
    reference_repeat: int = 0
    # Cap on NEW reference tiles per round (role `reference`), spread across
    # batches. 0 = every reference tile not yet read. With one pathologist and
    # an hour a round, 20 in round 1 and the rest over later rounds keeps the
    # held-back set growing without spending the whole first hour on it.
    reference_n: int = 0
    w_uncertainty: float = 0.40
    w_disagreement: float = 0.35
    w_contested: float = 0.25
    shortlist_factor: int = 4             # TTA runs on this many x n_active
    tta: bool = True
    mc: int = 0
    seed: int = 0


def read_id_list(path: str | Path) -> list[str]:
    """Tile ids from a .txt (one per line, # comments) or a .csv with a
    `tile_id` or `id` column -- both formats exist in outputs/hitl."""
    p = Path(path)
    if p.suffix == ".csv":
        df = pd.read_csv(p)
        col = "tile_id" if "tile_id" in df.columns else "id"
        return df[col].astype(str).tolist()
    return [l.split()[0] for l in p.read_text().splitlines()
            if l.strip() and not l.startswith("#")]


# ---- provenance -------------------------------------------------------------

def git_commit() -> str:
    try:
        return subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short",
                               "HEAD"], capture_output=True, text=True,
                              timeout=5).stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def file_digest(path: str | Path, n: int = 12) -> str:
    p = Path(path)
    if not p.exists():
        return "missing"
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:n]


def teacher_of(root: str | Path) -> str:
    """The teacher version a dataset's labels came from.

    Read from `relabel.json` (written by relabel.py) when present: the config
    chain IS the teacher. A digest of that chain is recorded beside the short
    name so that two datasets both calling themselves "v4" can be told apart.
    """
    root = Path(root)
    rl = root / "relabel.json"
    if rl.exists():
        cfgs = json.loads(rl.read_text()).get("configs", [])
        names = [Path(c).stem for c in cfgs]
        short = ("v4" if "watershed" in names else
                 "v3" if "vessel" in names else "v2")
        return short
    return "v2"


def dataset_provenance(root: str | Path) -> dict:
    root = Path(root)
    return {"root": str(root), "teacher": teacher_of(root),
            "relabel_json": file_digest(root / "relabel.json"),
            "config_used": file_digest(root / "config_used.yaml"),
            "manifest": file_digest(root / "manifest.csv")}


# ---- scores ------------------------------------------------------------------

def _rank01(s: pd.Series) -> pd.Series:
    """Rank-normalise to [0, 1]; NaN stays NaN so a missing score is not 0."""
    r = s.rank(method="average")
    n = r.notna().sum()
    return (r - 1) / max(n - 1, 1)


def contested_score(man: pd.DataFrame) -> pd.Series:
    """Pixels some-but-not-all members called fat, over tissue pixels."""
    tissue_px = man["tile_size"] ** 2 * man["tissue_fraction"].clip(lower=1e-6)
    if {"any_px", "unanimous_px"} <= set(man.columns):
        return ((man["any_px"] - man["unanimous_px"]).clip(lower=0) / tissue_px)
    return man.get("contested_of_label", pd.Series(0.0, index=man.index))


def load_oof_predictions(runs: str | Path | None) -> pd.DataFrame:
    """Out-of-fold student predictions: each tile scored by the fold that
    held its batch out. Empty frame when there is no run."""
    if not runs:
        return pd.DataFrame(columns=["id"])
    frames = []
    for fold in sorted(Path(runs).iterdir()):
        p = fold / "predictions_heldout.csv"
        if p.exists():
            f = pd.read_csv(p, usecols=lambda c: c in (
                "id", "pred_fat_fraction", "pred_label_px", "dice_vs_teacher"))
            f["fold"] = fold.name
            frames.append(f)
    if not frames:
        return pd.DataFrame(columns=["id"])
    return pd.concat(frames, ignore_index=True).drop_duplicates("id")


def disagreement_score(df: pd.DataFrame) -> pd.Series:
    """Student-teacher disagreement, damped where both masks are specks.

    Dice on two near-empty masks swings between 0 and 1 on a handful of
    pixels, so raw (1 - dice) would fill the round with tiles where neither
    the teacher nor the student sees anything worth a pathologist's minute.
    """
    if "pred_fat_fraction" not in df or df["pred_fat_fraction"].isna().all():
        return pd.Series(np.nan, index=df.index)
    mass = (df["label_px"].fillna(0) + df["pred_label_px"].fillna(0)) / 2.0
    damp = 1.0 - np.exp(-mass / 1500.0)
    d = (1.0 - df["dice_vs_teacher"].fillna(1.0)) * damp
    ff = (df["pred_fat_fraction"] - df["fat_fraction"]).abs()
    return _rank01(d) * 0.6 + _rank01(ff) * 0.4


def tta_uncertainty(model, images: list[np.ndarray], tissue: list[np.ndarray],
                    mc: int = 0, batch: int = 8) -> list[dict]:
    """Per tile: mean binary entropy of the TTA(+MC)-averaged probability over
    tissue, and the mean across-sample std.

    MC dropout runs with BatchNorm frozen: in Keras 3 a BN layer whose
    `trainable` is False runs in inference mode even under training=True, so
    only the dropout masks vary. Unfrozen, the "uncertainty" would be batch
    statistics noise.
    """
    import tensorflow as tf
    if mc:
        for layer in model.layers:
            if layer.__class__.__name__ == "BatchNormalization":
                layer.trainable = False
    out = []
    for i in range(0, len(images), batch):
        x = np.stack(images[i:i + batch]).astype(np.float32) / 255.0
        samples = []
        for k in range(8):
            xt = np.rot90(x, k % 4, axes=(1, 2))
            if k >= 4:
                xt = xt[:, :, ::-1]
            passes = [model(tf.constant(xt.copy()), training=False)]
            for _ in range(mc):
                passes.append(model(tf.constant(xt.copy()), training=True))
            for p in passes:
                p = np.asarray(p)[..., 0]
                if k >= 4:
                    p = p[:, :, ::-1]
                samples.append(np.rot90(p, -(k % 4), axes=(1, 2)))
        s = np.stack(samples)                       # (S, B, H, W)
        pm = s.mean(0).clip(1e-6, 1 - 1e-6)
        ent = -(pm * np.log2(pm) + (1 - pm) * np.log2(1 - pm))
        sd = s.std(0)
        for j in range(pm.shape[0]):
            t = tissue[i + j]
            t = t if t is not None and t.shape == pm[j].shape else np.ones_like(pm[j], bool)
            n = max(int(t.sum()), 1)
            out.append({"entropy": float(ent[j][t].sum() / n),
                        "tta_std": float(sd[j][t].sum() / n),
                        "tta_fat": float((pm[j] >= 0.5)[t].sum() / n)})
    return out


def _read(root: Path, sub: str, tid: str, color: bool):
    import cv2
    im = cv2.imread(str(root / sub / f"{tid}.png"),
                    cv2.IMREAD_COLOR if color else cv2.IMREAD_GRAYSCALE)
    if im is None:
        return None
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB) if color else im > 127


def score_pool(man: pd.DataFrame, root: str | Path, runs: str | Path | None,
               cfg: SelectConfig, shortlist: pd.Index | None = None,
               verbose: bool = True) -> pd.DataFrame:
    """Every score for every tile in `man`. TTA only on `shortlist`."""
    root = Path(root)
    df = man.copy()
    df["s_contested"] = contested_score(df)
    oof = load_oof_predictions(runs)
    df = df.merge(oof, on="id", how="left")
    df["s_disagreement"] = disagreement_score(df)
    df["entropy"] = np.nan
    df["tta_std"] = np.nan
    if cfg.tta and runs:
        _tta(df, root, Path(runs), cfg, shortlist, verbose)
    df["s_uncertainty"] = _rank01(df["entropy"] + df["tta_std"])
    df["score"] = combine(df, cfg)
    return df


def _tta(df, root, runs, cfg, shortlist, verbose):
    import keras
    idx = df.index if shortlist is None else df.index.intersection(shortlist)
    for batch, grp in df.loc[idx].groupby("batch"):
        ck = runs / batch / "best.keras"
        if not ck.exists():
            if verbose:
                print(f"  no checkpoint for fold {batch!r}; uncertainty blank",
                      flush=True)
            continue
        model = keras.models.load_model(str(ck), compile=False)
        ims = [_read(root, "images", t, True) for t in grp["id"]]
        tis = [_read(root, "tissue", t, False) for t in grp["id"]]
        t0 = time.time()
        res = tta_uncertainty(model, ims, tis, mc=cfg.mc)
        df.loc[grp.index, "entropy"] = [r["entropy"] for r in res]
        df.loc[grp.index, "tta_std"] = [r["tta_std"] for r in res]
        if verbose:
            print(f"  TTA {batch}: {len(grp)} tiles, {time.time() - t0:.0f} s",
                  flush=True)
        del model
        keras.backend.clear_session()


def combine(df: pd.DataFrame, cfg: SelectConfig) -> pd.Series:
    """Weighted mean of the available rank scores. A score that is blank for
    a tile drops out of that tile's mean rather than counting as zero."""
    parts = [("s_uncertainty", cfg.w_uncertainty),
             ("s_disagreement", cfg.w_disagreement),
             ("s_contested", cfg.w_contested)]
    num = pd.Series(0.0, index=df.index)
    den = pd.Series(0.0, index=df.index)
    for col, w in parts:
        if col in df and w > 0:
            v = _rank01(df[col]) if col == "s_contested" else df[col]
            ok = v.notna()
            num[ok] += w * v[ok]
            den[ok] += w
    return num / den.replace(0, np.nan)


# ---- selection -------------------------------------------------------------

def _take(cands: pd.DataFrame, n: int, per_slide: dict, cap: int,
          by: str | None, rng) -> list:
    """Up to n rows, in `by` order (descending) or random, honouring the
    per-slide cap across every stratum of the round."""
    order = (cands.sort_values(by, ascending=False) if by
             else cands.sample(frac=1.0, random_state=int(rng.integers(1 << 31))))
    out = []
    for i, r in order.iterrows():
        if len(out) >= n:
            break
        if per_slide.get(r["slide"], 0) >= cap:
            continue
        per_slide[r["slide"]] = per_slide.get(r["slide"], 0) + 1
        out.append(i)
    return out


def _quotas(n: int, keys: list[str]) -> dict[str, int]:
    base, extra = divmod(n, max(len(keys), 1))
    return {k: base + (1 if i < extra else 0) for i, k in enumerate(keys)}


def is_negative(df: pd.DataFrame) -> pd.Series:
    neg = df["batch"].isin(NEGATIVE_BATCHES)
    if "is_negative" in df:
        neg |= df["is_negative"].astype(str).str.lower().eq("true")
    if "diet" in df:
        neg |= df["diet"].eq("chow")
    return neg


def excluded_ids(rounds_dir: Path, current: str) -> set[str]:
    """Tiles any earlier round already sent out (active/negative/random)."""
    out: set[str] = set()
    if not rounds_dir.is_dir():
        return out
    for m in rounds_dir.glob("*/manifest.csv"):
        if m.parent.name == current:
            continue
        f = pd.read_csv(m)
        if not {"role", "tile_id"} <= set(f.columns):
            continue           # not a select.py manifest
        out |= set(f.loc[~f["role"].astype(str).str.startswith("reference"), "tile_id"])
    return out


def select_round(scored: pd.DataFrame, cfg: SelectConfig,
                 reference: pd.DataFrame | None = None,
                 already_read_reference: set[str] = frozenset(),
                 exclude: set[str] = frozenset(),
                 exclude_slides: set[str] = frozenset()) -> pd.DataFrame:
    """The round manifest. Pure given the scored pool, the config and seed."""
    rng = np.random.default_rng(cfg.seed)
    pool = scored[~scored["batch"].isin(RESERVED_BATCHES)].copy()
    ref_ids = set() if reference is None else set(reference["tile_id"])
    pool = pool[~pool["id"].isin(ref_ids | set(exclude))]
    # Slide-disjoint from every reference tile: a work tile from a reference
    # slide would put that animal, section and scan into training.
    if exclude_slides:
        pool = pool[~pool["slide"].isin(exclude_slides)]
    pool["negative"] = is_negative(pool)
    batches = sorted(pool["batch"].unique())

    n_neg = int(round(cfg.n_active * cfg.negative_fraction))
    n_rand = int(round(cfg.n_active * cfg.random_fraction))
    n_act = cfg.n_active - n_neg - n_rand
    per_slide: dict[str, int] = {}
    rows: list[tuple[int, str]] = []

    # Negatives: rank by what the student invents there (out-of-fold fat);
    # without a student, by the teacher's own fat on fat-free tissue.
    neg = pool[pool["negative"]]
    inv = neg["pred_fat_fraction"] if "pred_fat_fraction" in neg else None
    neg = neg.assign(_inv=(inv.fillna(neg["fat_fraction"]) if inv is not None
                           else neg["fat_fraction"]) + neg["score"].fillna(0) * 1e-6)
    nb = sorted(neg["batch"].unique())
    for b, q in _quotas(n_neg, nb).items():
        rows += [(i, "negative") for i in
                 _take(neg[neg["batch"] == b], q, per_slide, cfg.max_per_slide,
                       "_inv", rng)]
    taken = {i for i, _ in rows}

    rest = pool.drop(index=list(taken))
    for b, q in _quotas(n_act, batches).items():
        cand = rest[(rest["batch"] == b) & rest["score"].notna()]
        # Where TTA ran for this batch, rank only the tiles it scored. A tile
        # outside the shortlist has a blank uncertainty, its score is the mean
        # of the other two components, and it would be compared with tiles
        # scored on all three -- not the same scale.
        if "s_uncertainty" in cand and cand["s_uncertainty"].notna().sum() >= q:
            cand = cand[cand["s_uncertainty"].notna()]
        got = _take(cand, q, per_slide, cfg.max_per_slide, "score", rng)
        rows += [(i, "active") for i in got]
    taken = {i for i, _ in rows}
    # A batch that could not fill its quota (small, or capped by slides) hands
    # the shortfall to the best remaining tiles anywhere, so the round size is
    # what was asked for.
    short = n_act - sum(r == "active" for _, r in rows)
    if short > 0:
        rest = pool.drop(index=list(taken))
        rows += [(i, "active") for i in _take(rest[rest["score"].notna()], short,
                                              per_slide, cfg.max_per_slide + 1,
                                              "score", rng)]
    taken = {i for i, _ in rows}

    rest = pool.drop(index=list(taken))
    for b, q in _quotas(n_rand, batches).items():
        rows += [(i, "random") for i in
                 _take(rest[rest["batch"] == b], q, per_slide,
                       cfg.max_per_slide, None, rng)]

    sel = pool.loc[[i for i, _ in rows]].copy()
    sel["role"] = [r for _, r in rows]
    sel = sel.rename(columns={"id": "tile_id"})

    if reference is not None and len(reference):
        ref = reference.copy()
        todo = ref[~ref["tile_id"].isin(already_read_reference)]
        if cfg.reference_n and len(todo) > cfg.reference_n:
            todo = _spread(todo, cfg.reference_n, cfg.seed)
        parts = [todo.assign(role="reference")]
        done = ref[ref["tile_id"].isin(already_read_reference)]
        if cfg.reference_repeat and len(done):
            # Blind repeats: the app keys its records by round, so a tile read
            # in r1 arrives in r2 with no edits pre-filled. ingest.py compares
            # the two reads (`repeat_consistency`).
            parts.append(done.sample(min(cfg.reference_repeat, len(done)),
                                     random_state=cfg.seed).assign(role="reference_repeat"))
        todo = pd.concat(parts, ignore_index=True)
        keep = [c for c in sel.columns if c in todo.columns]
        sel = pd.concat([sel, todo[keep + (["role"] if "role" not in keep else [])]],
                        ignore_index=True)
    return assign_reviewers(sel, cfg)


def _spread(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """`n` rows of `df`, round-robin over `batch` after a seeded shuffle, so a
    capped reference round still touches every staining batch (and, within a
    batch, every fat bin the shuffle happens to reach)."""
    rng = np.random.default_rng(seed)
    df = df.sample(frac=1.0, random_state=int(rng.integers(1 << 31)))
    groups = {b: list(g.index) for b, g in df.groupby("batch")}
    out: list = []
    while len(out) < n and any(groups.values()):
        for b in sorted(groups):
            if groups[b] and len(out) < n:
                out.append(groups[b].pop(0))
    return df.loc[out]


def assign_reviewers(sel: pd.DataFrame, cfg: SelectConfig) -> pd.DataFrame:
    """Slots 1..R. Reference tiles go to every slot; active/negative/random
    are partitioned, with `overlap` of them read by a second slot so agreement
    can also be measured on the hard tiles, not only the reference ones.

    Presentation order per slot is a seeded shuffle with the reference tiles
    spread evenly through it, so a reviewer's drift across an afternoon is not
    confounded with which tiles came first.
    """
    rng = np.random.default_rng(cfg.seed + 1)
    R = max(cfg.reviewers, 1)
    sel = sel.reset_index(drop=True)
    shared = sel["role"].str.startswith("reference")
    work = sel.index[~shared].to_numpy().copy()
    rng.shuffle(work)
    slots = {i: [] for i in range(1, R + 1)}
    for k, i in enumerate(work):
        slots[k % R + 1].append(i)
    n_double = int(round(len(work) * cfg.overlap)) if R > 1 else 0
    for k, i in enumerate(work[:n_double]):
        first = k % R + 1
        slots[first % R + 1].append(i)
    out = []
    ref_idx = list(sel.index[shared])
    for s, idx in slots.items():
        idx = list(idx)
        rng.shuffle(idx)
        r = list(ref_idx)
        rng.shuffle(r)
        # Fractional position for every tile; reference tiles evenly spaced,
        # work tiles evenly spaced, then merged by position.
        keyed = [((j + 0.5) / len(r), 0, t) for j, t in enumerate(r)]
        keyed += [((j + 0.5) / max(len(idx), 1), 1, t) for j, t in enumerate(idx)]
        merged = [t for _, _, t in sorted(keyed)]
        for order, i in enumerate(merged):
            row = sel.loc[i].to_dict()
            row["slot"] = s
            row["order"] = order
            out.append(row)
    m = pd.DataFrame(out)
    m["n_readers"] = m.groupby("tile_id")["slot"].transform("nunique")
    return m


# ---- the reference set -------------------------------------------------------

def build_reference(man: pd.DataFrame, n: int = 48, seed: int = 0,
                    include_reserved: bool = False,
                    pool: set[str] | None = None) -> pd.DataFrame:
    """The fixed expert reference set. Built ONCE and then frozen.

    Stratified by staining batch x teacher fat bin (empty / trace / mild /
    steatotic) so the consensus Dice can be reported per held-out batch and
    the empty-tile case -- where the floor lives -- is represented rather than
    left to chance. One tile per slide at most: tiles of one slide are not
    independent, and a reference set of 48 tiles from 12 slides is a reference
    set of 12.

    R22-354 is excluded by default: it is the diet validation, never reviewed,
    and its slide names carry the diet.

    `pool`: draw only from these ids -- in practice the slide-disjoint
    REFERENCE pool of `mashpath.hitl.sample` (`REFERENCE_POOL`), so the expert
    reference inherits its slide-disjointness from the refine set and is
    excluded from training by `apply.refine_dataset`'s default.
    """
    rng = np.random.default_rng(seed)
    allowed = pool
    pool = man if include_reserved else man[~man["batch"].isin(RESERVED_BATCHES)]
    if allowed is not None:
        pool = pool[pool["id"].isin(allowed)]
    pool = pool.assign(fat_bin=pd.cut(pool["fat_fraction"], FAT_BINS,
                                      labels=FAT_BIN_NAMES))
    batches = sorted(pool["batch"].unique())
    quota = _quotas(n, batches)
    out, used_slides = [], set()
    for b in batches:
        g = pool[pool["batch"] == b]
        bins = [x for x in FAT_BIN_NAMES if (g["fat_bin"] == x).any()]
        for fb, q in _quotas(quota[b], bins).items():
            c = g[(g["fat_bin"] == fb) & ~g["slide"].isin(used_slides)]
            c = c.sample(frac=1.0, random_state=int(rng.integers(1 << 31)))
            for _, r in c.drop_duplicates("slide").head(q).iterrows():
                out.append(r)
                used_slides.add(r["slide"])
        # A stratum can run dry under one-tile-per-slide (6-slide batches in
        # the pool); top the batch up from its unused slides, any fat bin.
        short = quota[b] - sum(1 for r in out if r["batch"] == b)
        if short > 0:
            c = g[~g["slide"].isin(used_slides)].sample(
                frac=1.0, random_state=int(rng.integers(1 << 31)))
            for _, r in c.drop_duplicates("slide").head(short).iterrows():
                out.append(r)
                used_slides.add(r["slide"])
    ref = pd.DataFrame(out).rename(columns={"id": "tile_id"})
    keep = ["tile_id", "slide", "batch", "cohort", "fat_fraction", "fat_bin",
            "tissue_fraction"]
    ref = ref[[c for c in keep if c in ref.columns]].reset_index(drop=True)
    ref["role"] = "reference"
    return ref


def load_reference(path: str | Path = REFERENCE_CSV) -> pd.DataFrame | None:
    p = Path(path)
    return pd.read_csv(p) if p.exists() else None


def reference_already_read(rounds_dir: Path, current: str) -> set[str]:
    out: set[str] = set()
    for m in rounds_dir.glob("*/manifest.csv"):
        if m.parent.name != current:
            f = pd.read_csv(m)
            if {"role", "tile_id"} <= set(f.columns):
                out |= set(f.loc[f["role"].astype(str).str.startswith("reference"), "tile_id"])
    return out


# ---- CLI ---------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("reference", help="build the frozen reference set (once)")
    r.add_argument("--root", required=True)
    r.add_argument("--n", type=int, default=48)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--out", default=str(REFERENCE_CSV))
    r.add_argument("--pool", default=str(REFERENCE_POOL) if REFERENCE_POOL.exists() else None,
                   help="draw only from these ids (default: the sample.py REFERENCE "
                        "pool, outputs/hitl/sets/reference.txt, when it exists)")
    r.add_argument("--force", action="store_true",
                   help="overwrite an existing reference set (invalidates "
                        "every expert Dice computed against the old one)")

    s = sub.add_parser("round", help="write a round manifest")
    s.add_argument("--root", required=True, help="flat dataset (manifest.csv)")
    s.add_argument("--round", required=True)
    s.add_argument("--runs", default=None,
                   help="LOBO run dir: <fold>/predictions_heldout.csv and, for "
                        "TTA uncertainty, <fold>/best.keras")
    s.add_argument("--reference", default=str(REFERENCE_CSV))
    s.add_argument("--reference-pool", default=str(REFERENCE_POOL),
                   help="every slide with a tile in this list is kept out of the "
                        "work tiles (slide-disjointness); missing file = none")
    s.add_argument("--rounds-dir", default=str(HITL_OUT / "rounds"))
    s.add_argument("--n-active", type=int, default=SelectConfig.n_active)
    s.add_argument("--reviewers", type=int, default=1)
    s.add_argument("--overlap", type=float, default=SelectConfig.overlap)
    s.add_argument("--max-per-slide", type=int, default=SelectConfig.max_per_slide)
    s.add_argument("--negative-fraction", type=float,
                   default=SelectConfig.negative_fraction)
    s.add_argument("--random-fraction", type=float,
                   default=SelectConfig.random_fraction)
    s.add_argument("--reference-repeat", type=int, default=8,
                   help="already-read reference tiles shown again, blind, for "
                        "intra-reviewer reliability (role reference_repeat)")
    s.add_argument("--reference-n", type=int, default=SelectConfig.reference_n,
                   help="cap on NEW reference tiles this round, spread over "
                        "batches; 0 = all not yet read")
    s.add_argument("--no-tta", action="store_true")
    s.add_argument("--mc", type=int, default=0)
    s.add_argument("--shortlist-factor", type=int,
                   default=SelectConfig.shortlist_factor)
    s.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)

    man = pd.read_csv(Path(a.root) / "manifest.csv")
    if a.cmd == "reference":
        out = Path(a.out)
        if out.exists() and not a.force:
            print(f"{out} exists and is frozen; pass --force to replace it")
            return 1
        pool = set(read_id_list(a.pool)) if a.pool else None
        if pool is not None:
            print(f"drawing from the reference pool {a.pool} ({len(pool)} tiles)")
        ref = build_reference(man, a.n, a.seed, pool=pool)
        out.parent.mkdir(parents=True, exist_ok=True)
        ref.to_csv(out, index=False)
        # Plain id list, the format `apply.refine_dataset(exclude=...)` reads.
        out.with_name(out.stem.replace("_set", "") + "_ids.txt").write_text(
            "# expert reference set: never train on these\n"
            + "\n".join(ref["tile_id"]) + "\n")
        (out.with_suffix(".json")).write_text(json.dumps({
            "created": time.strftime("%Y-%m-%d %H:%M"), "n": len(ref),
            "seed": a.seed, "pool": a.pool, "dataset": dataset_provenance(a.root),
            "commit": git_commit(), "digest": file_digest(out)}, indent=2))
        print(ref.groupby(["batch", "fat_bin"], observed=True).size().to_string())
        print(f"{len(ref)} reference tiles -> {out}")
        return 0

    cfg = SelectConfig(n_active=a.n_active, reviewers=a.reviewers,
                       overlap=a.overlap, max_per_slide=a.max_per_slide,
                       negative_fraction=a.negative_fraction,
                       random_fraction=a.random_fraction,
                       reference_repeat=a.reference_repeat, reference_n=a.reference_n,
                       tta=not a.no_tta, mc=a.mc, shortlist_factor=a.shortlist_factor,
                       seed=a.seed)
    rounds = Path(a.rounds_dir)
    out = rounds / a.round
    ref = load_reference(a.reference)
    if ref is None:
        print(f"WARNING: no reference set at {a.reference}; the round will have "
              f"no expert-consensus evaluation tiles. Build one with "
              f"`python -m mashpath.hitl.select reference` first.")
    excl = excluded_ids(rounds, a.round)
    ref_slides: set[str] = set()
    pool_ids = set(read_id_list(a.reference_pool)) if Path(a.reference_pool).exists() else set()
    if ref is not None:
        pool_ids |= set(ref["tile_id"])
    ref_slides = set(man.loc[man["id"].isin(pool_ids), "slide"])

    # Cheap scores everywhere, then TTA on the shortlist only.
    pre = score_pool(man, a.root, a.runs, SelectConfig(**{**asdict(cfg), "tta": False}),
                     verbose=False)
    pre = pre[~pre["batch"].isin(RESERVED_BATCHES)]
    k = cfg.n_active * cfg.shortlist_factor
    shortlist = pd.Index([])
    for b, g in pre.groupby("batch"):
        shortlist = shortlist.union(g["score"].nlargest(
            max(k // pre["batch"].nunique(), 8)).index)
    neg = pre[is_negative(pre)]
    if "pred_fat_fraction" in neg:
        shortlist = shortlist.union(neg["pred_fat_fraction"].nlargest(k // 4).index)
    scored = score_pool(man, a.root, a.runs, cfg, shortlist=shortlist) \
        if cfg.tta and a.runs else pre
    m = select_round(scored, cfg, ref, reference_already_read(rounds, a.round), excl,
                     ref_slides)
    m["round"] = a.round
    out.mkdir(parents=True, exist_ok=True)
    cols = ["round", "slot", "order", "tile_id", "role", "n_readers", "slide",
            "batch", "cohort", "fat_fraction", "pred_fat_fraction", "score",
            "s_uncertainty", "s_disagreement", "s_contested", "entropy",
            "tta_std", "dice_vs_teacher", "fold"]
    m = m[[c for c in cols if c in m.columns]].sort_values(["slot", "order"])
    m.to_csv(out / "manifest.csv", index=False)
    meta = {"round": a.round, "created": time.strftime("%Y-%m-%d %H:%M"),
            "commit": git_commit(), "dataset": dataset_provenance(a.root),
            "teacher": teacher_of(a.root), "runs": a.runs,
            "reference": {"path": a.reference,
                          "digest": file_digest(a.reference)},
            "excluded_from_earlier_rounds": len(excl),
            "reference_pool": a.reference_pool, "reference_slides_excluded": len(ref_slides),
            "config": asdict(cfg),
            "counts": m.drop_duplicates("tile_id")["role"].value_counts().to_dict(),
            "tiles_per_slot": m.groupby("slot").size().to_dict()}
    (out / "round.json").write_text(json.dumps(meta, indent=2, default=str))
    u = m.drop_duplicates("tile_id")
    print(pd.crosstab(u["batch"], u["role"]).to_string())
    print(f"\n{len(u)} unique tiles; per slot: {meta['tiles_per_slot']}")
    print(f"-> {out / 'manifest.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
