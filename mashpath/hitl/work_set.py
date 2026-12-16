"""The pathologist's corrected work fields (active, negative, random; rounds r1 and
r2) as a flat evaluation set, for choosing between retrain arms without using
the held-back reference fields.

These fields are training-allowed (the corrector was fitted on them), so a
student's out-of-fold prediction on them is a fair selection signal but not a
clean test; the reference fields stay the test. Masks are built exactly as the
reference masks are (`ingest.build_reference_masks`).

    python -m mashpath.hitl.work_set --out outputs/hitl/reference/work_path
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from mashpath.hitl import schema
from mashpath.hitl.ingest import build_reference_masks, validate_round

ROLES = ("active", "negative", "random")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--round", action="append", default=None)
    ap.add_argument("--rounds-dir", default="outputs/hitl/rounds")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    rounds = a.round or ["r1_path", "r2_path"]
    rd, out = Path(a.rounds_dir), Path(a.out)
    recs, ids, ref = [], set(), set()
    for r in rounds:
        man = pd.read_csv(rd / r / "manifest.csv")
        meta = json.loads((rd / r / "round.json").read_text())
        good, _ = validate_round(rd, r, man, meta["dataset"]["teacher"])
        recs += list(schema.latest(good).values())
        ids |= set(man.loc[man.role.isin(ROLES), "tile_id"])
        ref |= set(man.loc[man.role.astype(str).str.startswith("reference"), "tile_id"])
        root = Path(meta["dataset"]["root"])
    ids -= ref
    prov = build_reference_masks(recs, ids, root, out, {"pathologist"}, 1, "+".join(rounds))
    m = pd.read_csv(out / "manifest.csv")
    print(f"{prov['tiles']} work fields -> {out}; batches {m.batch.value_counts().to_dict()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
