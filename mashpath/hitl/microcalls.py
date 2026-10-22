"""What the model reviewers called "micro", tile by tile, across the rounds.

docs/STEATOSIS_SUBTYPES.md section 5 concluded that a vision model cannot
label microvesicular steatosis from these tiles: 145 blind calls tracked the
teacher's macro fat (Spearman 0.81) with a test-retest kappa of 0.56. The
correction rounds (``r1_model``, ``r2_model``) nevertheless carry the optional
tile call ``micro: none | focal | diffuse`` on most records, written by the
same kind of reviewer while it corrected the macro label on 3,200 further
tiles. This module collects those calls and asks the section-5 questions of
them at that scale:

  * how often micro is called, per batch and per cohort, per round;
  * whether two independent reads of one tile agree -- the 400 REFERENCE
    tiles of round 1 were read by chunks ``reference_A_*`` and
    ``reference_B_*`` (`mashpath.hitl.sample`), which is the only
    test-retest the rounds contain;
  * whether the call tracks the teacher's macro fat, or appears where the
    teacher sees nothing (the question a real micro signal must pass).

    python -m mashpath.hitl.microcalls --rounds r1_model r2_model \\
        --out outputs/hitl/microcalls

Writes, under ``--out``:

  tile_calls.csv            one row per READ: (round, reviewer chunk, tile),
                            the four tile calls, slide/batch/cohort/diet and
                            the teacher fat fraction from the dataset manifest
  micro_by_batch.csv        per slice x batch x cohort: fraction of called
                            reads with micro none / focal / diffuse / any,
                            macro_large yes, macro_small yes, Wilson 95% CIs
  micro_by_slide.csv        per slide: reads, called, fraction focal+diffuse
  reference_agreement.json  A vs B on the REFERENCE tiles: percent agreement
                            and Cohen's kappa per call, micro also binary
  micro_vs_fat.csv          micro call rate by teacher fat bin, two binnings
                            (this module's 0 / <1% / 1-5% / >5%, and the
                            section-5 bins for a direct comparison)
  notes_vocabulary.csv      which words the reviewers' notes use, per call
  summary.json              the headline numbers

and ``figures/micro_calls_montage.jpg``: 8 tiles both readers called diffuse,
8 both called focal, 8 both called none at the highest teacher fat, at native
resolution, for a pathologist to say what the reviewers' "micro" is.

UNITS. A row of tile_calls.csv is one read. REFERENCE tiles have two (A and
B), so rate tables count reads and carry n_tiles beside n_reads; agreement
is per tile. Within one chunk file a re-submitted tile is superseded by the
last record (`schema.latest`), as a whole, so a later record that omits
``micro`` leaves the read uncalled. ``micro`` is optional in the protocol
("omit a key rather than guess"), and it is omitted most often on tiles the
reviewer called ``nonliver``; rates are over the reads that carry the call.

SLICES. Neither round is a population sample. Round 1 is flat over teacher
fat bins with contested tiles oversampled; round 2 is uncertainty-selected
except for its ``random`` role (`select.py`: uniform within batch), which is
reported as its own slice ``r2_model:random``. These are model-reviewed
calls, not pathology, and the protocol's own definition of "micro" is
"foamy microvesicular cells present" -- the same reviewer that section 5
showed cannot resolve sub-micron droplets.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from . import schema
from .agreement import cohen_kappa

ROUNDS_ROOT = Path("outputs/hitl/rounds")
DATASET = Path("outputs/dataset_v4_local")
OUT = Path("outputs/hitl/microcalls")
MONTAGE = Path("figures/micro_calls_montage.jpg")

CALLS = ("micro", "macro_large_present", "macro_small_present", "quality")
MICRO_LEVELS = schema.TILE_CALLS["micro"]                    # none, focal, diffuse
MICRO_ORDINAL = {k: i for i, k in enumerate(MICRO_LEVELS)}
REFERENCE_READERS = ("reference_A", "reference_B")

# Teacher fat-fraction bins. "spec": the bins asked for here. "r0": the bins
# section 5 of STEATOSIS_SUBTYPES.md reported its 145 blind calls in, so the
# two reviewers can be put side by side.
FAT_BINS = {
    "spec": ((0.0, 0.0, "0"), (0.0, 0.01, "<1%"), (0.01, 0.05, "1-5%"), (0.05, 1.01, ">5%")),
    "r0": ((0.0, 0.005, "<0.5%"), (0.005, 0.015, "0.5-1.5%"), (0.015, 0.05, "1.5-5%"),
           (0.05, 1.01, ">5%")),
}

# Words in the reviewers' notes that say what they were looking at.
NOTE_WORDS = ("micro", "foam", "lacy", "clearing", "glycogen", "hydropic",
              "balloon", "rarefied", "vacuol", "small droplet")


# ---------------------------------------------------------------- statistics

def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for k successes in n trials. (nan, nan) at n=0."""
    if n <= 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def fat_bin(ff: float, binning: str = "spec") -> str:
    """Bin label for a teacher fat fraction. The "0" bin is exactly zero;
    every other bin is half-open on the right except the last."""
    bins = FAT_BINS[binning]
    if ff is None or (isinstance(ff, float) and math.isnan(ff)):
        return "unknown"
    for lo, hi, name in bins:
        if lo == hi == 0.0:          # the exact-zero bin
            if ff == 0.0:
                return name
        elif lo <= ff < hi:
            return name
    return bins[-1][2]


# --------------------------------------------------------------- collection

def reader_of(reviewer_id: str) -> str:
    """'model:claude-opus-5.5/reference_A_003b' -> 'reference_A';
    'model:claude-opus-5.5/refine2_017' -> 'refine2'."""
    chunk = reviewer_id.rsplit("/", 1)[-1]
    m = re.match(r"^(.*?)_\d+[a-z]?$", chunk)
    return m.group(1) if m else chunk


def collect(records: Iterable[schema.Correction]) -> pd.DataFrame:
    """One row per (round, reviewer, tile), the last record winning within a
    (tile, reviewer, round) key. Calls absent from the record are NaN."""
    rows = []
    for (tile, rev, rnd), r in schema.latest(records).items():
        tc = r.tile_calls or {}
        rows.append({
            "tile_id": tile, "round": rnd, "reviewer": rev, "reader": reader_of(rev),
            **{c: tc.get(c, np.nan) for c in CALLS},
            "confidence": r.confidence, "label_ok": r.label_ok,
            "n_fat_micro_objects": sum(o.verdict == "fat_micro" for o in r.objects),
            "n_fat_micro_regions": sum(g.cls == "fat_micro" for g in r.regions),
            "notes": r.notes or "", "created": r.created,
        })
    cols = ["tile_id", "round", "reviewer", "reader", *CALLS, "confidence", "label_ok",
            "n_fat_micro_objects", "n_fat_micro_regions", "notes", "created"]
    df = pd.DataFrame(rows, columns=cols)
    return df.sort_values(["round", "reviewer", "tile_id"]).reset_index(drop=True)


def annotate(calls: pd.DataFrame, manifest: pd.DataFrame,
             roles: dict[str, pd.Series] | None = None) -> pd.DataFrame:
    """Join slide / batch / cohort / diet / teacher fat fraction from the
    dataset manifest (``id`` column), and a per-round ``role`` (from the
    round manifest's role column where one exists, else reference / refine
    from the reader name)."""
    m = manifest.set_index("id")
    keep = [c for c in ("slide", "batch", "cohort", "diet", "fat_fraction") if c in m.columns]
    df = calls.join(m[keep], on="tile_id")
    missing = df["batch"].isna().sum() if "batch" in df else 0
    if missing:
        raise KeyError(f"{missing} reads name tiles absent from the manifest")
    role = np.where(df["reader"].isin(REFERENCE_READERS), "reference", "refine")
    df["role"] = role
    for rnd, s in (roles or {}).items():
        sel = df["round"] == rnd
        df.loc[sel, "role"] = df.loc[sel, "tile_id"].map(s).fillna(df.loc[sel, "role"])
    order = ["tile_id", "slide", "batch", "cohort", "diet", "round", "role", "reviewer", "reader",
             *CALLS, "fat_fraction", "confidence", "label_ok",
             "n_fat_micro_objects", "n_fat_micro_regions", "notes", "created"]
    return df[[c for c in order if c in df.columns]]


def load_round_roles(rounds: Sequence[str], root: Path) -> dict[str, pd.Series]:
    out = {}
    for rnd in rounds:
        p = root / rnd / "manifest.csv"
        if p.exists():
            m = pd.read_csv(p)
            if {"tile_id", "role"} <= set(m.columns):
                out[rnd] = m.drop_duplicates("tile_id").set_index("tile_id")["role"]
    return out


def slices(df: pd.DataFrame) -> dict[str, pd.Series]:
    """Named boolean masks: all, each round, and each round's random role."""
    out = {"all": pd.Series(True, index=df.index)}
    for rnd in sorted(df["round"].unique()):
        out[rnd] = df["round"] == rnd
        rand = out[rnd] & (df["role"] == "random")
        if rand.any():
            out[f"{rnd}:random"] = rand
    return out


# -------------------------------------------------------------------- rates

def _rate(k: int, n: int) -> dict[str, float]:
    lo, hi = wilson(k, n)
    return {"frac": (k / n) if n else float("nan"), "lo": lo, "hi": hi}


def rate_row(g: pd.DataFrame) -> dict:
    """Counts and Wilson-CI fractions of one group of reads."""
    row = {"n_reads": int(len(g)), "n_tiles": int(g["tile_id"].nunique()),
           "n_quality_ok": int((g["quality"] == "ok").sum())}
    mc = g["micro"].dropna()
    row["n_micro_called"] = int(len(mc))
    for lvl in MICRO_LEVELS:
        k = int((mc == lvl).sum())
        row[f"micro_{lvl}_n"] = k
        for s, v in _rate(k, len(mc)).items():
            row[f"micro_{lvl}_{s}"] = v
    k = int(mc.isin(("focal", "diffuse")).sum())
    row["micro_any_n"] = k
    for s, v in _rate(k, len(mc)).items():
        row[f"micro_any_{s}"] = v
    # lower bound: every read without a micro call counted as "none"
    for s, v in _rate(k, len(g)).items():
        row[f"micro_any_of_reads_{s}"] = v
    for call, short in (("macro_large_present", "macro_large"), ("macro_small_present", "macro_small")):
        c = g[call].dropna()
        k = int((c == "yes").sum())
        row[f"{short}_called"] = int(len(c))
        row[f"{short}_yes_n"] = k
        for s, v in _rate(k, len(c)).items():
            row[f"{short}_yes_{s}"] = v
    return row


def by_batch(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, mask in slices(df).items():
        d = df[mask]
        groups = [((b, c), g) for (b, c), g in d.groupby(["batch", "cohort"], sort=True)]
        groups += [((b, "all"), g) for b, g in d.groupby("batch", sort=True)]
        groups += [(("all", c), g) for c, g in d.groupby("cohort", sort=True)]
        groups += [(("all", "all"), d)]
        for (b, c), g in groups:
            rows.append({"slice": name, "batch": b, "cohort": c, **rate_row(g)})
    return pd.DataFrame(rows)


def by_slide(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (slide, batch, cohort), g in df.groupby(["slide", "batch", "cohort"], sort=True):
        mc = g["micro"].dropna()
        k = int(mc.isin(("focal", "diffuse")).sum())
        lo, hi = wilson(k, len(mc))
        rows.append({"slide": slide, "batch": batch, "cohort": cohort,
                     "n_reads": int(len(g)), "n_tiles": int(g["tile_id"].nunique()),
                     "n_called": int(len(mc)), "n_focal": int((mc == "focal").sum()),
                     "n_diffuse": int((mc == "diffuse").sum()), "n_any": k,
                     "frac_any": (k / len(mc)) if len(mc) else float("nan"), "lo": lo, "hi": hi,
                     "rounds": "+".join(sorted(g["round"].unique())),
                     "median_fat_fraction": float(g["fat_fraction"].median())})
    return pd.DataFrame(rows).sort_values(["batch", "slide"]).reset_index(drop=True)


def vs_fat(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for binning, bins in FAT_BINS.items():
        names = [b[2] for b in bins]
        fb = df["fat_fraction"].map(lambda x: fat_bin(x, binning))
        for name, mask in slices(df).items():
            for cohort in ("all", "positive", "negative"):
                sel = mask if cohort == "all" else mask & (df["cohort"] == cohort)
                for bn in names:
                    g = df[sel & (fb == bn)]
                    if len(g) == 0:
                        continue
                    rows.append({"binning": binning, "slice": name, "cohort": cohort,
                                 "fat_bin": bn, **rate_row(g)})
    return pd.DataFrame(rows)


def spearman_micro_fat(df: pd.DataFrame) -> dict:
    """Spearman rho of the ordinal micro call (none < focal < diffuse) against
    the teacher fat fraction, per slice. Section 5's number was 0.81."""
    from scipy.stats import spearmanr
    out = {}
    for name, mask in slices(df).items():
        d = df[mask].dropna(subset=["micro"])
        if d["micro"].nunique() < 2 or len(d) < 3:
            out[name] = {"n": int(len(d)), "rho": float("nan")}
            continue
        rho, p = spearmanr(d["micro"].map(MICRO_ORDINAL), d["fat_fraction"])
        out[name] = {"n": int(len(d)), "rho": float(rho), "p": float(p)}
    return out


# ---------------------------------------------------------------- agreement

def _pair(df: pd.DataFrame, readers=REFERENCE_READERS) -> pd.DataFrame:
    """Reads of the tiles that both readers saw, one row per tile, columns
    ``<call>_a`` / ``<call>_b``."""
    a = df[df["reader"] == readers[0]].drop_duplicates("tile_id").set_index("tile_id")
    b = df[df["reader"] == readers[1]].drop_duplicates("tile_id").set_index("tile_id")
    common = a.index.intersection(b.index)
    cols = [*CALLS, "confidence", "fat_fraction", "batch", "cohort", "slide"]
    out = a.loc[common, cols].add_suffix("_a").join(b.loc[common, [*CALLS, "confidence"]].add_suffix("_b"))
    return out.rename(columns={"fat_fraction_a": "fat_fraction", "batch_a": "batch",
                               "cohort_a": "cohort", "slide_a": "slide"})


def _agree(a: pd.Series, b: pd.Series, levels: Sequence[str] | None = None) -> dict:
    both = a.notna() & b.notna()
    xa, xb = a[both].astype(str).tolist(), b[both].astype(str).tolist()
    n = len(xa)
    res = {"n_both_called": n, "n_a_only": int((a.notna() & b.isna()).sum()),
           "n_b_only": int((a.isna() & b.notna()).sum()), "n_neither": int((a.isna() & b.isna()).sum()),
           "pct_agree": (100.0 * sum(x == y for x, y in zip(xa, xb)) / n) if n else float("nan"),
           "kappa": cohen_kappa(xa, xb) if n else float("nan")}
    lv = list(levels) if levels else sorted(set(xa) | set(xb))
    res["table"] = {la: {lb: int(sum(x == la and y == lb for x, y in zip(xa, xb))) for lb in lv}
                    for la in lv}
    return res


def reference_agreement(df: pd.DataFrame, readers=REFERENCE_READERS) -> dict:
    """A vs B on the tiles both read. For micro also the binary call
    (focal + diffuse vs none) and a weighted kappa on none < focal < diffuse."""
    p = _pair(df, readers)
    out = {"readers": list(readers), "n_tiles": int(len(p)),
           "rounds": sorted(df.loc[df["reader"].isin(readers), "round"].unique().tolist())}
    for call in CALLS:
        levels = schema.TILE_CALLS[call]
        out[call] = _agree(p[f"{call}_a"], p[f"{call}_b"], levels)
    ba = p["micro_a"].map(lambda v: v if pd.isna(v) else ("micro" if v != "none" else "none"))
    bb = p["micro_b"].map(lambda v: v if pd.isna(v) else ("micro" if v != "none" else "none"))
    out["micro_binary"] = _agree(ba, bb, ("none", "micro"))
    both = p["micro_a"].notna() & p["micro_b"].notna()
    out["micro"]["kappa_linear_weighted"] = weighted_kappa(
        p.loc[both, "micro_a"].map(MICRO_ORDINAL).tolist(),
        p.loc[both, "micro_b"].map(MICRO_ORDINAL).tolist(), len(MICRO_LEVELS))
    # where the two reads disagree on micro, how far apart is the teacher fat
    dis = both & (p["micro_a"] != p["micro_b"])
    out["micro"]["disagreements_median_fat_fraction"] = (
        float(p.loc[dis, "fat_fraction"].median()) if dis.any() else float("nan"))
    out["micro"]["agreements_median_fat_fraction"] = (
        float(p.loc[both & ~dis, "fat_fraction"].median()) if (both & ~dis).any() else float("nan"))
    return out


def weighted_kappa(a: Sequence[int], b: Sequence[int], k: int) -> float:
    """Linear-weighted Cohen's kappa on ordinal codes 0..k-1."""
    if len(a) < 2 or len(a) != len(b):
        return float("nan")
    obs = np.zeros((k, k))
    for x, y in zip(a, b):
        obs[x, y] += 1
    n = obs.sum()
    exp = np.outer(obs.sum(1), obs.sum(0)) / n
    w = np.abs(np.subtract.outer(np.arange(k), np.arange(k))) / (k - 1)
    de = (w * exp).sum()
    return float("nan") if de == 0 else float(1 - (w * obs).sum() / de)


# ---------------------------------------------------------------- notes

def notes_vocabulary(df: pd.DataFrame) -> pd.DataFrame:
    """Fraction of reads whose notes contain each word, per micro call
    (``absent`` = no micro call)."""
    rows = []
    micro = df["micro"].fillna("absent")
    for call in (*MICRO_LEVELS, "absent"):
        g = df[micro == call]
        notes = g["notes"].fillna("").str.lower()
        row = {"micro_call": call, "n_reads": int(len(g))}
        for w in NOTE_WORDS:
            row[w.replace(" ", "_")] = float(notes.str.contains(w, regex=False).mean()) if len(g) else float("nan")
        row["fat_micro_objects"] = int(g["n_fat_micro_objects"].sum())
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- montage

def montage_picks(df: pd.DataFrame, n_each: int = 8, seed: int = 0,
                  readers=REFERENCE_READERS) -> pd.DataFrame:
    """n_each tiles both readers called diffuse, focal, and none; the first
    two ordered by the readers' joint confidence, the none row by teacher fat
    descending. Falls back to single-read tiles of the same call (highest
    confidence, then fat) when fewer than n_each agree."""
    p = _pair(df, readers)
    rng = np.random.default_rng(seed)
    p = p.assign(u=rng.random(len(p)), conf=p["confidence_a"] + p["confidence_b"])
    picks = []
    for call in ("diffuse", "focal", "none"):
        g = p[(p["micro_a"] == call) & (p["micro_b"] == call)]
        g = (g.sort_values(["fat_fraction", "conf", "u"], ascending=[False, False, True]) if call == "none"
             else g.sort_values(["conf", "fat_fraction", "u"], ascending=[False, call != "none", True]))
        chosen = g.head(n_each)
        for tid, r in chosen.iterrows():
            picks.append({"call": call, "tile_id": tid, "agreement": "A=B", "confidence": f"{r.confidence_a}/{r.confidence_b}",
                          "fat_fraction": r.fat_fraction, "batch": r.batch, "slide": r.slide, "cohort": r.cohort})
        if len(chosen) < n_each:
            single = df[(df["micro"] == call) & ~df["tile_id"].isin(p.index)].drop_duplicates("tile_id")
            single = single.assign(u=rng.random(len(single))).sort_values(
                ["confidence", "fat_fraction", "u"], ascending=[False, call != "none", True]).head(n_each - len(chosen))
            for r in single.itertuples():
                picks.append({"call": call, "tile_id": r.tile_id, "agreement": "single read",
                              "confidence": str(r.confidence), "fat_fraction": r.fat_fraction,
                              "batch": r.batch, "slide": r.slide, "cohort": r.cohort})
    return pd.DataFrame(picks)


def _font(size: int):
    from PIL import ImageFont
    for name in ("DejaVuSans.ttf", "Arial.ttf", "Helvetica.ttc"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def montage(picks: pd.DataFrame, images: Path, path: Path, tile_px: int = 512, cols: int = 8) -> Path:
    """Three rows (diffuse / focal / none) of native-resolution tiles with a
    caption strip: the calls, teacher fat, batch and tile id."""
    from PIL import Image, ImageDraw
    if picks.empty:
        raise ValueError("no tiles to draw: no reads carry a micro call")
    cap, gutter, left = 44, 6, 150
    rows = [c for c in ("diffuse", "focal", "none") if (picks["call"] == c).any()]
    n_rows = len(rows)
    W = left + cols * (tile_px + gutter) + gutter
    H = 70 + n_rows * (tile_px + cap + gutter)
    sheet = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(sheet)
    f_title, f_cap, f_row = _font(22), _font(14), _font(20)
    d.text((gutter, 8), "Model reviewers' tile call `micro`, rounds 1-2. Each tile 512 px = 254 um at "
                        "0.495 um/px, native resolution.", fill=(0, 0, 0), font=f_title)
    d.text((gutter, 38), "Rows: both REFERENCE readers (A and B) said diffuse / focal / none; the `none` row is the "
                         "highest teacher fat. Caption: calls A/B, confidence A/B, teacher fat %, batch.",
           fill=(90, 90, 90), font=f_cap)
    y = 70
    for call in rows:
        g = picks[picks["call"] == call].reset_index(drop=True)
        d.text((gutter, y + tile_px // 2 - 12), f"micro = {call}", fill=(0, 0, 0), font=f_row)
        d.text((gutter, y + tile_px // 2 + 14), f"n = {len(g)}", fill=(90, 90, 90), font=f_cap)
        for i, r in g.iterrows():
            x = left + i * (tile_px + gutter)
            p = images / f"{r.tile_id}.png"
            if p.exists():
                im = Image.open(p).convert("RGB")
                if im.size != (tile_px, tile_px):
                    im = im.resize((tile_px, tile_px), Image.LANCZOS)
                sheet.paste(im, (x, y))
            else:
                d.rectangle([x, y, x + tile_px, y + tile_px], outline=(200, 0, 0))
                d.text((x + 10, y + 10), "missing image", fill=(200, 0, 0), font=f_cap)
            ab = f"{call}/{call}" if r.agreement == "A=B" else f"{call} ({r.agreement})"
            d.text((x, y + tile_px + 4), f"{ab}  conf {r.confidence}  fat {100 * r.fat_fraction:.1f}%  "
                                         f"{str(r.batch)[:22]}", fill=(0, 0, 0), font=f_cap)
            d.text((x, y + tile_px + 22), str(r.tile_id)[:60], fill=(110, 110, 110), font=f_cap)
        y += tile_px + cap + gutter
    path.parent.mkdir(parents=True, exist_ok=True)
    # JPEG at q92 (4 MB) rather than PNG (12.6 MB): the cytoplasm stays
    # judgeable and the repo does not carry a 13 MB montage.
    sheet.convert("RGB").save(path, quality=92, subsampling=0, optimize=True)
    return path


# ---------------------------------------------------------------- driver

def _headline(bb: pd.DataFrame, agree: dict, vf: pd.DataFrame, rho: dict, df: pd.DataFrame) -> dict:
    def pick(frame, **kw):
        m = pd.Series(True, index=frame.index)
        for k, v in kw.items():
            m &= frame[k] == v
        r = frame[m]
        return r.iloc[0].to_dict() if len(r) else {}

    per_batch = {}
    for b in sorted(df["batch"].unique()):
        per_batch[b] = {s: {k: pick(bb, slice=s, batch=b, cohort="all").get(k)
                            for k in ("n_micro_called", "micro_any_frac", "micro_any_lo", "micro_any_hi",
                                      "micro_diffuse_frac", "micro_focal_frac")}
                        for s in bb["slice"].unique()}
    return {
        "n_reads": int(len(df)), "n_tiles": int(df["tile_id"].nunique()),
        "n_micro_called": int(df["micro"].notna().sum()),
        "micro_absent_by_quality": {str(k): int(v) for k, v in
                                    df.loc[df["micro"].isna(), "quality"].fillna("absent").value_counts().items()},
        "any_micro_by_slice": {s: {k: pick(bb, slice=s, batch="all", cohort="all").get(k)
                                   for k in ("n_micro_called", "micro_any_frac", "micro_any_lo", "micro_any_hi",
                                             "micro_diffuse_frac", "micro_focal_frac", "micro_none_frac")}
                               for s in bb["slice"].unique()},
        "any_micro_by_slice_cohort": {f"{s}/{c}": {k: pick(bb, slice=s, batch="all", cohort=c).get(k)
                                                  for k in ("n_micro_called", "micro_any_frac", "micro_any_lo", "micro_any_hi")}
                                      for s in bb["slice"].unique() for c in ("positive", "negative")},
        "any_micro_by_batch": per_batch,
        "reference_agreement": {
            "n_tiles": agree["n_tiles"],
            "micro_3class": {k: agree["micro"][k] for k in ("n_both_called", "pct_agree", "kappa", "kappa_linear_weighted")},
            "micro_binary": {k: agree["micro_binary"][k] for k in ("n_both_called", "pct_agree", "kappa")},
            "macro_large_present": {k: agree["macro_large_present"][k] for k in ("n_both_called", "pct_agree", "kappa")},
            "macro_small_present": {k: agree["macro_small_present"][k] for k in ("n_both_called", "pct_agree", "kappa")},
            "quality": {k: agree["quality"][k] for k in ("n_both_called", "pct_agree", "kappa")},
        },
        "micro_vs_fat_spec_all": {r.fat_bin: {"n": r.n_micro_called, "any": r.micro_any_frac, "lo": r.micro_any_lo, "hi": r.micro_any_hi}
                                  for r in vf[(vf["binning"] == "spec") & (vf["slice"] == "all") & (vf["cohort"] == "all")].itertuples()},
        "micro_vs_fat_r0bins_all": {r.fat_bin: {"n": r.n_micro_called, "any": r.micro_any_frac}
                                    for r in vf[(vf["binning"] == "r0") & (vf["slice"] == "all") & (vf["cohort"] == "all")].itertuples()},
        "zero_fat_by_cohort": {r.cohort: {"n": r.n_micro_called, "any": r.micro_any_frac, "any_n": r.micro_any_n, "lo": r.micro_any_lo, "hi": r.micro_any_hi}
                               for r in vf[(vf["binning"] == "spec") & (vf["slice"] == "all") & (vf["fat_bin"] == "0")].itertuples()},
        "spearman_micro_vs_fat": rho,
        "fat_micro_object_verdicts": int(df["n_fat_micro_objects"].sum()),
    }


def run(rounds: Sequence[str], out: Path, rounds_root: Path = ROUNDS_ROOT, dataset: Path = DATASET,
        figure: Path | None = MONTAGE, n_each: int = 8, verbose: bool = True) -> dict:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    paths = [Path(rounds_root) / r for r in rounds]
    for p in paths:
        if not p.is_dir():
            raise FileNotFoundError(p)
    manifest = pd.read_csv(Path(dataset) / "manifest.csv")
    df = annotate(collect(schema.read(paths)), manifest, load_round_roles(rounds, Path(rounds_root)))
    df.to_csv(out / "tile_calls.csv", index=False)
    bb = by_batch(df)
    bb.to_csv(out / "micro_by_batch.csv", index=False)
    by_slide(df).to_csv(out / "micro_by_slide.csv", index=False)
    agree = reference_agreement(df)
    (out / "reference_agreement.json").write_text(json.dumps(agree, indent=1))
    vf = vs_fat(df)
    vf.to_csv(out / "micro_vs_fat.csv", index=False)
    notes_vocabulary(df).to_csv(out / "notes_vocabulary.csv", index=False)
    rho = spearman_micro_fat(df)
    summary = _headline(bb, agree, vf, rho, df)
    if figure is not None:
        picks = montage_picks(df, n_each=n_each)
        picks.to_csv(out / "montage_picks.csv", index=False)
        summary["montage"] = str(montage(picks, Path(dataset) / "images", Path(figure)))
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    if verbose:
        print(report(summary))
    return summary


def report(s: dict) -> str:
    L = [f"reads {s['n_reads']}  tiles {s['n_tiles']}  micro called on {s['n_micro_called']} reads",
         "", "any micro (focal+diffuse) among called reads:"]
    for sl, v in s["any_micro_by_slice"].items():
        L.append(f"  {sl:18s} n={v['n_micro_called']:5d}  any {100 * v['micro_any_frac']:.1f}% "
                 f"[{100 * v['micro_any_lo']:.1f}, {100 * v['micro_any_hi']:.1f}]  "
                 f"diffuse {100 * v['micro_diffuse_frac']:.1f}%  focal {100 * v['micro_focal_frac']:.1f}%")
    L.append("per batch (slice all):")
    for b, v in s["any_micro_by_batch"].items():
        a = v.get("all", {})
        L.append(f"  {b:30s} n={a.get('n_micro_called', 0):5d}  any {100 * a.get('micro_any_frac', float('nan')):.1f}%")
    ra = s["reference_agreement"]
    L += ["", f"REFERENCE A vs B, {ra['n_tiles']} tiles:"]
    for k, v in ra.items():
        if isinstance(v, dict):
            kw = f"  weighted {v['kappa_linear_weighted']:.2f}" if "kappa_linear_weighted" in v else ""
            L.append(f"  {k:20s} both called {v['n_both_called']:4d}  agree {v['pct_agree']:.1f}%  kappa {v['kappa']:.2f}{kw}")
    L += ["", "micro vs teacher fat (all reads):"]
    for b, v in s["micro_vs_fat_spec_all"].items():
        L.append(f"  fat {b:5s} n={v['n']:5d}  any {100 * v['any']:.1f}% [{100 * v['lo']:.1f}, {100 * v['hi']:.1f}]")
    L.append("  spearman: " + ", ".join(f"{k} {v['rho']:.2f} (n={v['n']})" for k, v in s["spearman_micro_vs_fat"].items()))
    L.append("  at zero teacher fat: " + ", ".join(f"{c} {v['any_n']}/{v['n']}" for c, v in s["zero_fat_by_cohort"].items()))
    if "montage" in s:
        L.append(f"montage: {s['montage']}")
    return "\n".join(L)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--rounds", nargs="+", default=["r1_model", "r2_model"])
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--rounds-root", default=str(ROUNDS_ROOT))
    ap.add_argument("--dataset", default=str(DATASET))
    ap.add_argument("--figure", default=str(MONTAGE))
    ap.add_argument("--no-montage", action="store_true")
    ap.add_argument("--n-each", type=int, default=8)
    a = ap.parse_args(argv)
    run(a.rounds, Path(a.out), Path(a.rounds_root), Path(a.dataset),
        None if a.no_montage else Path(a.figure), a.n_each)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
