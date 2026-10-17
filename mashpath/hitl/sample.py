"""Choose which tiles get reviewed: a REFINE set and a REFERENCE set.

    python -m mashpath.hitl.sample --out outputs/hitl/sets

REFINE (~1,600 tiles) -- corrections that will be trained on.
REFERENCE (~400 tiles) -- evaluation only, each read by two independent
reviewers; never enters a training manifest (`apply.refine_dataset` excludes
it by default).

THE FRAME, and why each piece of it:

* **Only `dataset_v4_local`.** The R22-354 diet contrast lives in a separate
  dataset and is never offered; `sample` refuses a source holding a reserved
  batch.
* **Slides, not tiles, are split between the two sets** (stratified by
  batch). Tiles from one slide share an animal, a section, a stain run and a
  scan; a reference tile whose neighbours were corrected and trained on
  measures memory of that slide as much as label quality. Slide-disjoint sets
  make the reference an estimate for slides the reviewers never saw.
* **Equal allocation across the 8 training batches**, not proportional.
  Batch is the nuisance factor (docs/BATCH_EFFECTS.md): a batch with half the
  tiles is not half as likely to break the teacher, and CCl4 -- fat-free, so
  everything the teacher finds there is a false positive -- must carry its
  full share.
* **A cap per slide.** The audit's repeated lesson
  (docs/STEATOSIS_PSEUDOLABEL_AUDIT.md, iterations 1 and 3): a population
  peculiar to one slide is invisible in a sample spread thinly over many, and
  dominant in a sample drawn heavily from one. Every slide of a batch gets an
  equal share, up to the cap.
* **Flat over fat level within a batch.** Tiles are binned by teacher fat
  fraction (zero / <2% / 2-8% / 8-15% / >15%), and each bin present in a
  batch is weighted to an equal share -- the teacher's errors differ by
  regime (vessels and clearing at the low end, fused clusters and grey layer
  at the high end), and a proportional draw would be mostly mid-range.
* **Oversampled where the teacher is least sure or most likely wrong**:
  `contested_of_label` >= 0.5 (most of the label carries a split vote) and
  *false-positive hunting* -- tiles under 0.2% fat that still have ensemble
  votes, where any accepted object is suspect. Each flag multiplies a tile's
  weight by `--oversample` (default 3).

Sampling within a batch is weighted without replacement (Efraimidis-Spirakis
keys u^(1/w), fixed seed), walking the keys in order and skipping a slide at
its cap -- so the result is deterministic and the strata weights are exact in
expectation rather than forced quotas that could not be met on small batches.

Also written: `chunks/` -- id lists of `--chunk` tiles for reviewer agents.
REFERENCE is chunked twice with different shuffles (`reference_A_*`,
`reference_B_*`), so the two reads of a tile land with different agents and
in different company.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DEFAULT_ROOT, REPO, RESERVED_BATCHES

FAT_BINS = (-1.0, 0.001, 0.02, 0.08, 0.15, 1.01)
FAT_NAMES = ("zero", "low", "mid", "high", "vhigh")


def frame(man: pd.DataFrame, contested_min: float = 0.5, fp_max_fat: float = 0.002
          ) -> pd.DataFrame:
    m = man.copy()
    m["fat_bin"] = pd.cut(m["fat_fraction"], FAT_BINS, labels=FAT_NAMES).astype(str)
    m["contested"] = (m["contested_of_label"] >= contested_min) & (m["label_px"] > 0)
    m["fp_hunt"] = (m["fat_fraction"] < fp_max_fat) & (m["any_px"] > 0)
    return m


def _weights(b: pd.DataFrame, oversample: float) -> np.ndarray:
    share = b["fat_bin"].map(b["fat_bin"].value_counts())
    w = 1.0 / share.to_numpy(dtype=float)
    w *= np.where(b["contested"], oversample, 1.0)
    w *= np.where(b["fp_hunt"], oversample, 1.0)
    return w


def draw(b: pd.DataFrame, n: int, cap: int, oversample: float,
         rng: np.random.Generator) -> pd.DataFrame:
    w = _weights(b, oversample)
    keys = rng.random(len(b)) ** (1.0 / w)
    order = np.argsort(-keys)
    taken, per = [], {}
    for i in order:
        s = b["slide"].iloc[i]
        if per.get(s, 0) >= cap:
            continue
        per[s] = per.get(s, 0) + 1
        taken.append(i)
        if len(taken) == n:
            break
    return b.iloc[taken]


def split_slides(m: pd.DataFrame, ref_fraction: float, rng: np.random.Generator
                 ) -> set[str]:
    """Slides for the reference set, the same fraction of every batch."""
    ref = set()
    for _, g in m.groupby("batch"):
        slides = sorted(g["slide"].unique())
        k = max(1, int(round(ref_fraction * len(slides))))
        ref |= set(rng.choice(slides, size=k, replace=False))
    return ref


def make_sets(man: pd.DataFrame, n_refine: int = 1600, n_reference: int = 400,
              ref_slide_fraction: float = 0.25, oversample: float = 3.0,
              seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    if man["batch"].isin(RESERVED_BATCHES).any():
        raise ValueError("the source holds a reserved batch; refuse to sample from it")
    rng = np.random.default_rng(seed)
    m = frame(man)
    ref_slides = split_slides(m, ref_slide_fraction, rng)
    batches = sorted(m["batch"].unique())
    out = {"refine": [], "reference": []}
    for name, total, pool in (("refine", n_refine, m[~m["slide"].isin(ref_slides)]),
                              ("reference", n_reference, m[m["slide"].isin(ref_slides)])):
        per_batch = total // len(batches)
        extra = total - per_batch * len(batches)
        for i, bname in enumerate(batches):
            b = pool[pool["batch"] == bname].reset_index(drop=True)
            n = per_batch + (1 if i < extra else 0)
            cap = int(np.ceil(n / max(1, b["slide"].nunique()))) + 1
            out[name].append(draw(b, n, cap, oversample, rng))
    refine = pd.concat(out["refine"], ignore_index=True)
    reference = pd.concat(out["reference"], ignore_index=True)
    assert not set(refine["id"]) & set(reference["id"])
    assert not set(refine["slide"]) & set(reference["slide"])
    return refine, reference


def _chunks(ids: list[str], size: int, prefix: str, out: Path) -> int:
    n = 0
    for k in range(0, len(ids), size):
        (out / f"{prefix}_{k // size:03d}.txt").write_text("\n".join(ids[k:k + size]) + "\n")
        n += 1
    return n


def _table(df: pd.DataFrame, by: str) -> str:
    t = df.groupby(by).agg(tiles=("id", "size"), slides=("slide", "nunique"),
                           contested=("contested", "sum"), fp_hunt=("fp_hunt", "sum"),
                           mean_fat_pct=("fat_fraction", lambda x: round(100 * x.mean(), 2)))
    lines = [f"| {by} | tiles | slides | contested | fp_hunt | mean fat % |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for k, r in t.iterrows():
        lines.append(f"| {k} | {int(r.tiles)} | {int(r.slides)} | {int(r.contested)} | "
                     f"{int(r.fp_hunt)} | {r.mean_fat_pct:.2f} |")
    return "\n".join(lines)


def write(refine: pd.DataFrame, reference: pd.DataFrame, out: Path, args: dict,
          chunk: int = 40, seed: int = 0) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "chunks").mkdir(exist_ok=True)
    cols = ["id", "batch", "slide", "fat_fraction", "contested_of_label", "any_px",
            "fat_bin", "contested", "fp_hunt"]
    rng = np.random.default_rng(seed + 1)
    for name, df in (("refine", refine), ("reference", reference)):
        df[cols].to_csv(out / f"{name}.csv", index=False)
        (out / f"{name}.txt").write_text("\n".join(df["id"]) + "\n")
    # Chunks shuffled so every agent sees a mix of batches and fat levels.
    nr = _chunks(list(rng.permutation(refine["id"].to_numpy())), chunk, "refine", out / "chunks")
    na = _chunks(list(rng.permutation(reference["id"].to_numpy())), chunk, "reference_A", out / "chunks")
    nb = _chunks(list(rng.permutation(reference["id"].to_numpy())), chunk, "reference_B", out / "chunks")
    readme = f"""# HITL review sets

Generated by `python -m mashpath.hitl.sample` ({json.dumps(args)}).
Source: `outputs/dataset_v4_local/manifest.csv` (v4 teacher). The reserved
R22-354 batch is not in the source and never reviewed. The frame and its
reasons are in the docstring of `mashpath/hitl/sample.py`.

| set | tiles | slides | role |
| --- | ---: | ---: | --- |
| REFINE | {len(refine)} | {refine.slide.nunique()} | corrections used for label refinement and training |
| REFERENCE | {len(reference)} | {reference.slide.nunique()} | evaluation only; two independent reads per tile; **never trained on** |

Slide-disjoint: no slide contributes to both sets. `apply.refine_dataset`
drops `reference.txt` tiles from every training manifest it writes.

Chunks for reviewer agents ({chunk} tiles each): `chunks/refine_*.txt` ({nr}),
`chunks/reference_A_*.txt` ({na}) and `chunks/reference_B_*.txt` ({nb}) -- the
A and B passes over the reference set use different shuffles, so the two
reads of a tile go to different agents. Give no agent both an A and a B
chunk.

Flags: `contested` = contested_of_label >= 0.5; `fp_hunt` = teacher fat
< 0.2% with ensemble votes present. Each multiplies a tile's sampling weight
by {args.get('oversample')}. `fat_bin`: zero <0.1%, low <2%, mid <8%, high <15%, vhigh.

## REFINE by batch

{_table(refine, 'batch')}

## REFINE by fat bin

{_table(refine, 'fat_bin')}

## REFERENCE by batch

{_table(reference, 'batch')}

## REFERENCE by fat bin

{_table(reference, 'fat_bin')}
"""
    (out / "README.md").write_text(readme)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--src", default=str(DEFAULT_ROOT))
    p.add_argument("--out", default=str(REPO / "outputs" / "hitl" / "sets"))
    p.add_argument("--n-refine", type=int, default=1600)
    p.add_argument("--n-reference", type=int, default=400)
    p.add_argument("--ref-slide-fraction", type=float, default=0.25)
    p.add_argument("--oversample", type=float, default=3.0)
    p.add_argument("--chunk", type=int, default=40)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--exclude", action="append", default=[],
                   help="id list to keep out of both sets (e.g. the pilot)")
    a = p.parse_args(argv)
    man = pd.read_csv(Path(a.src) / "manifest.csv")
    for e in a.exclude:
        drop = {l.split()[0] for l in Path(e).read_text().splitlines() if l.strip()}
        man = man[~man["id"].isin(drop)]
    refine, reference = make_sets(man, a.n_refine, a.n_reference,
                                  a.ref_slide_fraction, a.oversample, a.seed)
    write(refine, reference, Path(a.out), vars(a), a.chunk, a.seed)
    print(f"refine {len(refine)} tiles / {refine.slide.nunique()} slides; "
          f"reference {len(reference)} / {reference.slide.nunique()} -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
