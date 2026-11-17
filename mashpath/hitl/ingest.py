"""Collect a round: validate every record, measure agreement, build consensus.

    python -m mashpath.hitl.ingest --round r1_path --root outputs/dataset_v4_local \\
        [--inbox ~/Downloads/hitl_r1]          # files reviewers emailed back

WHAT IT DOES, in order, and what it refuses:

  1. INBOX. Downloaded `.jsonl` files (from a reviewer who worked offline or on
     a hosted copy) are split line by line into corrections and A/B
     preferences, and appended to the round's per-reviewer files -- unless an
     identical record (same tile/pair, reviewer, `created`) is already there,
     so re-ingesting the same email twice is harmless. Processed files move to
     `<inbox>/ingested/`.
  2. VALIDATE every line of `rounds/<round>/*.jsonl` against the schema. A bad
     line is reported with file:line and SKIPPED; it never stops the round,
     because one malformed record must not cost an afternoon of good ones.
     Records whose tile is not in the round manifest, or whose teacher differs
     from the round's, are reported and excluded.
  3. LATEST per (tile, reviewer, round) -- the schema's supersession rule.
  4. PER REVIEWER: tiles done, reference tiles done, active hours, median
     seconds per tile, how much they changed.
  5. AGREEMENT on every tile with two or more reviewers (`agreement.py`).
  6. CONSENSUS records (object / tile-call majority) ->
     `ingested/<round>/consensus.jsonl`.
  7. REFERENCE MASKS: for reference tiles read by at least `--min-readers`
     pathologists, the per-pixel majority label (`apply.refine`, the same
     merge the training set uses), written as a flat evaluation dataset under
     `outputs/hitl/reference/<round>/` for `finetune.py --reference`. Model
     reviewers are excluded from the reference unless `--reference-kinds`
     says otherwise -- a reference built by the stand-in reviewers would be
     the loop grading itself.

Outputs land in `outputs/hitl/ingested/<round>/`, NOT under `rounds/`, because
`schema.read(rounds/<round>)` reads every `*.jsonl` beneath it and must only
ever see reviewers' own records.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from . import agreement, schema
from .reward import Preference, append_prefs, latest_prefs, read_prefs
from .select import dataset_provenance, git_commit, read_id_list
from .serve import HITL_OUT, PREFS, ROUNDS, safe_name


def _read_lines(path: Path):
    for i, line in enumerate(path.read_text().splitlines(), 1):
        if line.strip():
            yield i, line


def ingest_inbox(inbox: Path, rounds_dir: Path, prefs_dir: Path, round_name: str,
                 move: bool = True) -> dict:
    """Append downloaded records into the round's files, deduplicated."""
    stats = {"files": 0, "corrections": 0, "preferences": 0, "duplicates": 0,
             "other_round": 0, "errors": []}
    have_c = {(r.tile_id, r.reviewer_id, round(r.created, 3))
              for r in schema.read(rounds_dir / round_name)} \
        if (rounds_dir / round_name).is_dir() else set()
    have_p = {(r.pair_id, r.reviewer_id, round(r.created, 3))
              for r in read_prefs(prefs_dir / round_name)} \
        if (prefs_dir / round_name).is_dir() else set()
    files = sorted(p for p in inbox.glob("*.jsonl") if p.is_file())
    for f in files:
        stats["files"] += 1
        corr: dict[str, list] = {}
        prefs: dict[str, list] = {}
        for i, line in _read_lines(f):
            try:
                d = json.loads(line)
                if "pair_id" in d:
                    p = Preference.from_dict(d).validate()
                    if p.round != round_name:
                        stats["other_round"] += 1; continue
                    k = (p.pair_id, p.reviewer_id, round(p.created, 3))
                    if k in have_p:
                        stats["duplicates"] += 1; continue
                    have_p.add(k); prefs.setdefault(p.reviewer_id, []).append(p)
                else:
                    c = schema.Correction.from_dict(d).validate()
                    if c.round != round_name:
                        stats["other_round"] += 1; continue
                    k = (c.tile_id, c.reviewer_id, round(c.created, 3))
                    if k in have_c:
                        stats["duplicates"] += 1; continue
                    have_c.add(k); corr.setdefault(c.reviewer_id, []).append(c)
            except Exception as exc:  # noqa: BLE001 -- report, never stop
                stats["errors"].append(f"{f.name}:{i}: {exc}")
        for rid, recs in corr.items():
            stats["corrections"] += schema.append(
                rounds_dir / round_name / f"{safe_name(rid)}.jsonl", recs)
        for rid, recs in prefs.items():
            stats["preferences"] += append_prefs(
                prefs_dir / round_name / f"{safe_name(rid)}.jsonl", recs)
        if move:
            (inbox / "ingested").mkdir(exist_ok=True)
            shutil.move(str(f), inbox / "ingested" / f.name)
    return stats


def validate_round(rounds_dir: Path, round_name: str, manifest: pd.DataFrame | None,
                   teacher: str | None) -> tuple[list[schema.Correction], list[str]]:
    good, problems = [], []
    tiles = set(manifest["tile_id"]) if manifest is not None else None
    for f in sorted((rounds_dir / round_name).glob("*.jsonl")):
        for i, line in _read_lines(f):
            try:
                c = schema.Correction.from_dict(json.loads(line)).validate()
            except Exception as exc:  # noqa: BLE001
                problems.append(f"{f.name}:{i}: invalid: {exc}")
                continue
            if c.round != round_name:
                problems.append(f"{f.name}:{i}: round {c.round!r} in {round_name}'s folder; skipped")
                continue
            if tiles is not None and c.tile_id not in tiles:
                problems.append(f"{f.name}:{i}: tile {c.tile_id} is not in this round's manifest; skipped")
                continue
            if teacher and c.teacher != teacher:
                problems.append(f"{f.name}:{i}: teacher {c.teacher!r}, round is {teacher!r}; "
                                "object ids would not refer to the same outlines -- skipped")
                continue
            good.append(c)
    return good, problems


def reviewer_table(latest: list[schema.Correction], manifest: pd.DataFrame | None) -> pd.DataFrame:
    role = dict(zip(manifest["tile_id"], manifest["role"])) if manifest is not None else {}
    rows = []
    for rid in sorted({c.reviewer_id for c in latest}):
        cs = [c for c in latest if c.reviewer_id == rid]
        secs = [c.seconds for c in cs if c.seconds > 0]
        rows.append({
            "reviewer": rid, "kind": cs[0].reviewer_kind, "tiles": len(cs),
            "reference_tiles": sum(str(role.get(c.tile_id, "")).startswith("reference") for c in cs),
            "hours": round(sum(secs) / 3600, 2),
            "median_s": float(np.median(secs)) if secs else float("nan"),
            "objects_changed_per_tile": float(np.mean([len(c.objects) for c in cs])),
            "regions_per_tile": float(np.mean([len(c.regions) for c in cs])),
            "untouched_tiles": sum(not c.objects and not c.regions for c in cs),
            "label_still_wrong": sum(c.label_ok is False for c in cs),
            "unusable": sum(c.tile_calls.get("quality") in ("unusable", "nonliver") for c in cs),
            "low_confidence": sum(c.confidence == 1 for c in cs),
        })
    return pd.DataFrame(rows)


def build_reference_masks(records: list[schema.Correction], reference_ids: set[str],
                          root: Path, out: Path, kinds: set[str], min_readers: int,
                          round_name: str) -> dict:
    """Flat evaluation dataset: images/ tissue/ (copied), labels/
    (consensus), agreement/, manifest.csv. Built from the raw records with
    apply.refine, i.e. the per-pixel majority the training set uses."""
    import cv2
    from .apply import collapse, refine, summarize
    recs = [c for c in collapse(records)
            if c.tile_id in reference_ids and c.reviewer_kind in kinds]
    by_tile: dict[str, list] = {}
    for c in recs:
        by_tile.setdefault(c.tile_id, []).append(c)
    ready = {t: v for t, v in by_tile.items() if len(v) >= min_readers}
    if not ready:
        return {"tiles": 0, "waiting": {t: len(v) for t, v in by_tile.items()}}
    for sub in ("labels", "agreement", "images", "tissue"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    man = pd.read_csv(root / "manifest.csv").set_index("id")
    rows = []
    for tid, rs in sorted(ready.items()):
        mask, w, info = refine(tid, rs, root)
        if info.get("unusable"):
            continue
        cv2.imwrite(str(out / "labels" / f"{tid}.png"), (mask * 255).astype(np.uint8))
        cv2.imwrite(str(out / "agreement" / f"{tid}.png"),
                    np.round(info["agreement"] * 255).astype(np.uint8))
        # Copies, not symlinks: the reference set is small (tens of tiles) and
        # has to travel to the cluster intact, where a link back into this
        # machine's dataset would dangle.
        for sub in ("images", "tissue"):
            dst = out / sub / f"{tid}.png"
            if dst.is_symlink() or dst.exists():
                dst.unlink()
            shutil.copy2(root / sub / f"{tid}.png", dst)
        s = summarize(info)
        row = man.loc[tid].to_dict()
        row.update({"id": tid, "teacher_fat_fraction": row.get("fat_fraction"),
                    "fat_fraction": s["fat_fraction"], "label_px": s["label_px"],
                    "n_reviewers": s["n_reviewers"],
                    "reviewers": ";".join(sorted(s["reviewers"])),
                    "agreement_mean": round(s["agreement_mean"], 4),
                    "contested_px": s["contested_px"]})
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(out / "manifest.csv", index=False)
    prov = {"round": round_name, "built": time.strftime("%Y-%m-%d %H:%M"),
            "source": dataset_provenance(root), "kinds": sorted(kinds),
            "min_readers": min_readers, "tiles": len(df),
            "reviewers": sorted({r for v in ready.values() for r in (c.reviewer_id for c in v)}),
            "waiting_for_readers": {t: len(v) for t, v in by_tile.items() if t not in ready},
            "commit": git_commit()}
    (out / "reference.json").write_text(json.dumps(prov, indent=2))
    return prov


def repeat_consistency(latest: list[schema.Correction], rounds_dir: Path, round_name: str,
                       manifest: pd.DataFrame | None, root: Path) -> pd.DataFrame:
    """Intra-reviewer reliability: the same reviewer on the same tile, this
    round against their EARLIEST read of it in an earlier round.

    `select.py --reference-repeat` puts already-read reference tiles back into
    a round under role `reference_repeat`. The app keys its records by round,
    so the repeat is read blind, and `schema.latest`/`apply.collapse` would
    otherwise let the new read silently replace the old one. Here the earlier
    read is re-labelled `<reviewer>@earlier` and the pair is pushed through the
    same agreement statistics two different reviewers get: pixel Dice between
    the two labels, kappa on the objects either read touched.

    With ONE pathologist this is the only reliability number the study has,
    and it is the ceiling on any model-vs-expert claim: a model cannot be
    shown to match her more closely than she matches herself.
    """
    from dataclasses import replace
    if manifest is None or "role" not in manifest:
        return pd.DataFrame()
    rep = set(manifest.loc[manifest["role"].astype(str) == "reference_repeat", "tile_id"])
    if not rep:
        return pd.DataFrame()
    first: dict[tuple[str, str], schema.Correction] = {}
    for c in sorted(schema.read(rounds_dir), key=lambda c: c.created):
        if c.round != round_name and c.tile_id in rep:
            first.setdefault((c.tile_id, c.reviewer_id), c)
    pairs: list[schema.Correction] = []
    for c in latest:
        e = first.get((c.tile_id, c.reviewer_id))
        if c.tile_id in rep and e is not None:
            pairs += [replace(e, reviewer_id=e.reviewer_id + "@earlier"), c]
    if not pairs:
        return pd.DataFrame()
    res = agreement.run(pairs, root)
    if not res.get("tiles"):
        return pd.DataFrame()
    px = res["pixels"]
    ob = res["objects"]
    rows = []
    for rid in sorted({c.reviewer_id for c in pairs if not c.reviewer_id.endswith("@earlier")}):
        a, b = rid + "@earlier", rid
        p = px[((px.a == a) & (px.b == b)) | ((px.a == b) & (px.b == a))]
        o = ob[((ob.a == a) & (ob.b == b)) | ((ob.a == b) & (ob.b == a))]
        rows.append({"reviewer": rid, "tiles": int(len(p)),
                     "dice_mean": float(p["dice"].mean()) if len(p) else float("nan"),
                     "dice_min": float(p["dice"].min()) if len(p) else float("nan"),
                     "kappa_fat_disputed": float(o["kappa_fat_disputed"].iloc[0]) if len(o) else float("nan"),
                     "pct_agree_disputed": float(o["pct_agree_disputed"].iloc[0]) if len(o) else float("nan"),
                     "disputed_objects": int(o["disputed"].iloc[0]) if len(o) else 0})
    return pd.DataFrame(rows)


def preference_summary(prefs: list[Preference]) -> dict:
    if not prefs:
        return {"n": 0}
    df = pd.DataFrame([asdict(p) for p in prefs])
    decided = df[df.choice.isin(["first", "second"])]
    left = (decided.choice == decided.shown_left).mean() if len(decided) else float("nan")
    by_src = {}
    for (a, b), g in df.groupby(["first_source", "second_source"]):
        by_src[f"{a} vs {b}"] = g.choice.value_counts().to_dict()
    return {"n": len(df), "reviewers": df.reviewer_id.nunique(),
            "choices": df.choice.value_counts().to_dict(),
            "left_side_rate": float(left), "by_sources": by_src,
            "median_s": float(df.seconds.median())}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--round", required=True)
    p.add_argument("--root", required=True, help="the dataset the round came from")
    p.add_argument("--rounds-dir", default=str(ROUNDS))
    p.add_argument("--prefs-dir", default=str(PREFS))
    p.add_argument("--out", default=None, help="default outputs/hitl/ingested/<round>")
    p.add_argument("--inbox", default=None, help="folder of downloaded .jsonl files")
    p.add_argument("--keep-inbox", action="store_true", help="do not move inbox files")
    p.add_argument("--reference", default=str(HITL_OUT / "reference_set.csv"),
                   help="ids whose consensus becomes the reference (.csv or .txt); "
                        "the 400-tile sets/reference.txt with --reference-kinds model "
                        "builds the stand-in reviewers' rehearsal reference")
    p.add_argument("--reference-out", default=None,
                   help="default outputs/hitl/reference/<round>")
    p.add_argument("--reference-kinds", default="pathologist",
                   help="comma list of reviewer kinds the reference may use")
    p.add_argument("--min-readers", type=int, default=1,
                   help="pathologist reads a reference tile needs before its "
                        "consensus mask is written. 1 = a single pathologist's "
                        "correction IS the reference (the study's design with one "
                        "reader; her repeat reads bound its reliability). Raise to "
                        "2 when two or more pathologists read the same tiles.")
    p.add_argument("--skip-agreement", action="store_true")
    a = p.parse_args(argv)

    rounds, prefs_dir, root = Path(a.rounds_dir), Path(a.prefs_dir), Path(a.root)
    rdir = rounds / a.round
    out = Path(a.out) if a.out else HITL_OUT / "ingested" / a.round
    out.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(rdir / "manifest.csv") if (rdir / "manifest.csv").exists() else None
    meta = json.loads((rdir / "round.json").read_text()) if (rdir / "round.json").exists() else {}
    teacher = meta.get("teacher")
    L = [f"# Round {a.round}: ingest", "",
         f"{time.strftime('%Y-%m-%d %H:%M')} · commit {git_commit()} · teacher {teacher or '?'}", ""]

    if a.inbox:
        st = ingest_inbox(Path(a.inbox).expanduser(), rounds, prefs_dir, a.round,
                          move=not a.keep_inbox)
        L += [f"**Inbox:** {st['files']} files -> {st['corrections']} corrections, "
              f"{st['preferences']} preferences appended; {st['duplicates']} duplicates "
              f"and {st['other_round']} other-round records ignored; "
              f"{len(st['errors'])} bad lines.", ""]
        L += [f"- {e}" for e in st["errors"][:20]]

    good, problems = validate_round(rounds, a.round, manifest, teacher)
    latest = list(schema.latest(good).values())
    L += [f"**Records:** {len(good)} valid lines, {len(latest)} after supersession, "
          f"{len(problems)} problems.", ""]
    L += [f"- {x}" for x in problems[:50]]
    if len(problems) > 50:
        L.append(f"- ... and {len(problems) - 50} more (see problems.txt)")
    (out / "problems.txt").write_text("\n".join(problems) + "\n")
    with (out / "latest.jsonl").open("w") as f:
        for c in sorted(latest, key=lambda c: (c.reviewer_id, c.tile_id)):
            f.write(c.to_json() + "\n")

    rt = reviewer_table(latest, manifest)
    if len(rt):
        rt.to_csv(out / "reviewers.csv", index=False)
        L += ["## Reviewers", "", "| reviewer | kind | tiles | reference | hours | median s | objects changed/tile | regions/tile | untouched | still wrong | unusable | low conf |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for _, r in rt.iterrows():
            L.append(f"| {r.reviewer} | {r.kind} | {r.tiles} | {r.reference_tiles} | {r.hours:.2f} | "
                     f"{r.median_s:.0f} | {r.objects_changed_per_tile:.1f} | {r.regions_per_tile:.2f} | "
                     f"{r.untouched_tiles} | {r.label_still_wrong} | {r.unusable} | {r.low_confidence} |")
        L.append("")
    if manifest is not None and len(latest):
        need = manifest.groupby("slot")["tile_id"].apply(set).to_dict()
        L.append("**Coverage by slot:** " + ", ".join(
            f"slot {s}: {len(ts & {c.tile_id for c in latest})}/{len(ts)} tiles have a record"
            for s, ts in need.items()))
        L.append("")

    summary = {"round": a.round, "records": len(good), "latest": len(latest),
               "problems": len(problems), "reviewers": rt.to_dict("records") if len(rt) else []}
    if not a.skip_agreement and latest:
        res = agreement.run(latest, root, verbose=True)
        L.append(agreement.report(res))
        if res.get("tiles"):
            for k in ("objects", "pixels", "tile_calls", "vs_consensus"):
                if len(res[k]):
                    res[k].to_csv(out / f"agreement_{k}.csv", index=False)
            cons = agreement.consensus_records(res["views"], a.round)
            with (out / "consensus.jsonl").open("w") as f:
                for c in cons:
                    f.write(c.to_json() + "\n")
            summary["agreement"] = {
                "tiles": res["tiles"], "fleiss": res["fleiss"],
                "pixel_dice_mean": float(res["pixels"]["dice"].mean()) if len(res["pixels"]) else None,
                "vs_consensus": res["vs_consensus"].to_dict("records")}
            L.append(f"Consensus records: {len(cons)} -> `{out / 'consensus.jsonl'}`\n")

    if latest:
        rc = repeat_consistency(latest, rounds, a.round, manifest, root)
        if len(rc):
            rc.to_csv(out / "repeats.csv", index=False)
            summary["repeats"] = rc.to_dict("records")
            L += ["## Repeat reads: same reviewer, same tile, earlier round vs this round", "",
                  "| reviewer | tiles | mean Dice | worst tile | kappa fat (disputed) | % agree (disputed) | disputed objects |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
            for _, r in rc.iterrows():
                L.append(f"| {r.reviewer} | {r.tiles} | {r.dice_mean:.3f} | {r.dice_min:.3f} | "
                         f"{r.kappa_fat_disputed:.3f} | {r.pct_agree_disputed:.2f} | {r.disputed_objects} |")
            L += ["", "Intra-reviewer reliability. With one pathologist it is the ceiling on "
                  "any model-vs-expert Dice: a model cannot be shown closer to her than she "
                  "is to herself. Below 0.8 Dice, re-run the calibration walk-through before "
                  "using this round's corrections.", ""]
        elif manifest is not None and (manifest["role"].astype(str) == "reference_repeat").any():
            L += ["## Repeat reads", "", "This round carries repeat reference tiles but no "
                  "earlier read by the same reviewer was found to compare with.", ""]

    ref = pd.DataFrame({"tile_id": read_id_list(a.reference)}) \
        if Path(a.reference).exists() else None
    if ref is not None and latest:
        rout = Path(a.reference_out) if a.reference_out else HITL_OUT / "reference" / a.round
        kinds = set(a.reference_kinds.split(","))
        # Every round's records count toward the reference: a reference tile
        # read by two pathologists in r1 and a third in r2 has three readers.
        all_recs = [c for c in schema.read(rounds) if c.tile_id in set(ref["tile_id"])]
        prov = build_reference_masks(all_recs, set(ref["tile_id"]), root, rout, kinds,
                                     a.min_readers, a.round)
        summary["reference"] = prov
        if prov.get("tiles"):
            L += ["## Reference consensus", "",
                  f"{prov['tiles']} of {len(ref)} reference tiles have >= {a.min_readers} "
                  f"readers of kind {sorted(kinds)} -> `{rout}`. "
                  f"{len(prov['waiting_for_readers'])} are waiting for more readers.", ""]
        else:
            L += ["## Reference consensus", "",
                  f"No reference tile has {a.min_readers} readers of kind {sorted(kinds)} yet "
                  f"({len(prov.get('waiting', {}))} have fewer).", ""]

    prefs = latest_prefs(read_prefs(prefs_dir / a.round)) if (prefs_dir / a.round).is_dir() else []
    ps = preference_summary(prefs)
    summary["preferences"] = ps
    if ps["n"]:
        L += ["## A/B preferences", "",
              f"{ps['n']} choices from {ps['reviewers']} reviewer(s): {ps['choices']}. "
              f"Left-side rate among decided pairs {ps['left_side_rate']:.2f} (0.5 = no side bias). "
              f"Median {ps['median_s']:.0f} s per comparison.", ""]
        for k, v in ps["by_sources"].items():
            L.append(f"- {k}: {v}")
        L.append("")

    (out / "report.md").write_text("\n".join(L) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print("\n".join(L))
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
