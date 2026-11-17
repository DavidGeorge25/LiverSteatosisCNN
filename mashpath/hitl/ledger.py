"""The accuracy ledger: every model against the pathologist's held-back
fields, round after round, in one table.

    python -m mashpath.hitl.ledger score --round r1_path \\
        --reference outputs/hitl/reference/r1_path \\
        --run v5=outputs/unet/r1_v5_legacy --run v4=outputs/unet/r1_v4_legacy \\
        --teacher-root outputs/dataset_v4_local --min-area 150
    python -m mashpath.hitl.ledger report          # ledger.md + the figure

WHAT IS GRADED. `ingest.py` writes the pathologist's corrected masks for the
held-back (reference) tiles of a round to `outputs/hitl/reference/<round>/`.
Those tiles were never trained on, in any fold, under any round
(`apply.refine_dataset` and `finetune.py` refuse them). Each student run is a
set of leave-one-batch-out folds, and a tile is scored by the fold that held
its staining batch out, so every Dice here is out-of-tile AND out-of-batch.
The teacher (the rule-based labels the students learned from) is graded on
the same tiles: the question a round answers is whether the student has
moved closer to the expert than the labels it was taught from.

WHAT IS WRITTEN, per `score` call (rows for the same round and model are
replaced, so re-scoring is idempotent):

  outputs/hitl/ledger/tiles/<round>.csv     one row per (model, tile): Dice,
                                            predicted and expert fat fraction
  outputs/hitl/ledger/accuracy.csv          one row per (round, model): pooled
                                            Dice with a slide-bootstrap 95% CI,
                                            Dice on fat-bearing and on fat-free
                                            tiles, fat bias, paired delta vs
                                            the teacher with its CI, counts,
                                            the min-area convention, the
                                            reference digest and the commit
  outputs/hitl/ledger/reviewer.csv          one row per (round, reviewer):
                                            fields, hours, seconds per field,
                                            objects changed, repeat-read Dice
                                            (from ingest's summary.json)

`report` renders both as `outputs/hitl/ledger/ledger.md` and plots Dice by
round for every model (`figures/ledger_accuracy.png`).

The min-area convention (STEATOSIS_TRAINING.md section 8g, 150 px = the
teacher's 40 um^2 floor) is applied to every student prediction and recorded
in the row; the teacher's labels already carry that floor.

THE CEILING. With one pathologist there is no inter-rater agreement; the
reliability number is her repeat reads (`ingest.repeat_consistency`), carried
in reviewer.csv. A model cannot be shown to match her more closely than she
matches herself, and the report prints the two side by side for that reason.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .config import REPO
from .select import file_digest, git_commit

LEDGER = REPO / "outputs" / "hitl" / "ledger"
FIG = REPO / "figures" / "ledger_accuracy.png"
MIN_AREA_DEFAULT = 150


def _read(p: Path, color: bool = False):
    import cv2
    im = cv2.imread(str(p), cv2.IMREAD_COLOR if color else cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise FileNotFoundError(p)
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB) if color else im


def dice(a: np.ndarray, b: np.ndarray) -> float:
    s = int(a.sum()) + int(b.sum())
    return 1.0 if s == 0 else float(2 * int((a & b).sum()) / s)


def drop_small(mask: np.ndarray, min_area: int) -> np.ndarray:
    if min_area <= 0 or not mask.any():
        return mask
    import cv2
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= min_area
    keep[0] = False
    return keep[lab]


def slide_boot(df: pd.DataFrame, col: str, n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Mean of `col` with a 95% CI from resampling SLIDES: the tiles of one
    slide are not independent draws."""
    rng = np.random.default_rng(seed)
    v, s = df[col].to_numpy(float), df["slide"].to_numpy()
    us = np.unique(s)
    if len(v) == 0:
        return (float("nan"),) * 3
    by = {x: v[s == x] for x in us}
    boots = np.array([np.concatenate([by[x] for x in rng.choice(us, len(us))]).mean() for _ in range(n)])
    return float(v.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def load_reference(ref: Path) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict[str, np.ndarray]]:
    man = pd.read_csv(ref / "manifest.csv")
    cons, tissue = {}, {}
    for t in man["id"]:
        cons[t] = _read(ref / "labels" / f"{t}.png") > 127
        tp = ref / "tissue" / f"{t}.png"
        tissue[t] = (_read(tp) > 127) if tp.exists() else np.ones_like(cons[t])
    return man, cons, tissue


def predict(model, ref: Path, ids: list[str], tissue: dict, min_area: int,
            batch: int = 8) -> dict[str, np.ndarray]:
    out = {}
    for i in range(0, len(ids), batch):
        chunk = ids[i:i + batch]
        x = np.stack([_read(ref / "images" / f"{t}.png", True) for t in chunk]).astype(np.float32) / 255.0
        p = np.asarray(model.predict_on_batch(x))[..., 0] >= 0.5
        for t, m in zip(chunk, p):
            out[t] = drop_small(m & tissue[t], min_area)
    return out


def score_round(round_name: str, ref: Path, runs: dict[str, Path], teacher_root: Path | None,
                min_area: int = MIN_AREA_DEFAULT, n_boot: int = 2000, verbose: bool = True,
                ingested: Path | None = None) -> pd.DataFrame:
    import os
    os.environ.setdefault("KERAS_BACKEND", "tensorflow")
    import keras
    man, cons, tissue = load_reference(ref)
    man = man.rename(columns={"id": "tile_id"})
    tis_px = {t: int(tissue[t].sum()) for t in man["tile_id"]}
    rows = []
    if teacher_root is not None:
        for t in man["tile_id"]:
            lp = Path(teacher_root) / "labels" / f"{t}.png"
            if lp.exists():
                m = (_read(lp) > 127) & tissue[t]
                rows.append({"model": "teacher", "tile_id": t, "dice": dice(m, cons[t]),
                             "fat_pred": m.sum() / max(tis_px[t], 1)})
    for name, d in runs.items():
        for batch, g in man.groupby("batch"):
            ck = Path(d) / batch / "best.keras"
            if not ck.exists():
                if verbose:
                    print(f"  {name}: no fold for {batch} at {ck}; its {len(g)} tiles skipped")
                continue
            model = keras.models.load_model(str(ck), compile=False)
            pred = predict(model, ref, list(g["tile_id"]), tissue, min_area)
            for t in g["tile_id"]:
                rows.append({"model": name, "tile_id": t, "dice": dice(pred[t], cons[t]),
                             "fat_pred": pred[t].sum() / max(tis_px[t], 1)})
            del model
            keras.backend.clear_session()
    tiles = pd.DataFrame(rows).merge(
        man[[c for c in ("tile_id", "slide", "batch", "n_reviewers", "agreement_mean") if c in man.columns]],
        on="tile_id")
    tiles["fat_cons"] = [cons[t].sum() / max(tis_px[t], 1) for t in tiles["tile_id"]]
    tiles["fat_bearing"] = tiles["fat_cons"] > 0
    tiles["round"] = round_name
    LEDGER.mkdir(parents=True, exist_ok=True)
    (LEDGER / "tiles").mkdir(exist_ok=True)
    tiles.to_csv(LEDGER / "tiles" / f"{round_name}.csv", index=False)

    piv = tiles.pivot_table(index=["tile_id", "slide"], columns="model", values="dice").reset_index()
    out = []
    for name, g in tiles.groupby("model"):
        m, lo, hi = slide_boot(g, "dice", n_boot)
        row = {"date": time.strftime("%Y-%m-%d"), "round": round_name, "model": name,
               "checkpoints": str(runs.get(name, teacher_root or "")),
               "tiles": int(len(g)), "slides": int(g["slide"].nunique()),
               "batches": int(g["batch"].nunique()),
               "dice": m, "dice_lo": lo, "dice_hi": hi,
               "dice_fat_tiles": float(g.loc[g.fat_bearing, "dice"].mean()) if g.fat_bearing.any() else float("nan"),
               "dice_empty_tiles": float(g.loc[~g.fat_bearing, "dice"].mean()) if (~g.fat_bearing).any() else float("nan"),
               "fat_bias_pp": float(100 * (g["fat_pred"] - g["fat_cons"]).mean()),
               "min_area_px": min_area if name != "teacher" else 0,
               "reference": str(ref), "reference_digest": file_digest(ref / "manifest.csv"),
               "commit": git_commit()}
        if name != "teacher" and "teacher" in piv:
            both = piv.dropna(subset=[name, "teacher"]).assign(d=lambda x: x[name] - x["teacher"])
            dm, dlo, dhi = slide_boot(both, "d", n_boot)
            row.update({"delta_vs_teacher": dm, "delta_lo": dlo, "delta_hi": dhi})
        out.append(row)
    summ = pd.DataFrame(out)
    acc_p = LEDGER / "accuracy.csv"
    if acc_p.exists():
        old = pd.read_csv(acc_p)
        old = old[~((old["round"] == round_name) & old["model"].isin(summ["model"]))]
        summ = pd.concat([old, summ], ignore_index=True)
    summ.to_csv(acc_p, index=False)
    reviewer_rows(round_name, ingested)
    if verbose:
        cols = ["round", "model", "tiles", "dice", "dice_lo", "dice_hi", "dice_fat_tiles",
                "dice_empty_tiles", "fat_bias_pp", "delta_vs_teacher", "delta_lo", "delta_hi"]
        print(summ[summ["round"] == round_name][[c for c in cols if c in summ.columns]]
              .to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    return summ


def reviewer_rows(round_name: str, ingested: Path | None = None) -> pd.DataFrame | None:
    """The pathologist's side of the ledger, from ingest's summary.json
    (default outputs/hitl/ingested/<round>/)."""
    sp = (Path(ingested) if ingested else REPO / "outputs" / "hitl" / "ingested" / round_name) / "summary.json"
    if not sp.exists():
        return None
    s = json.loads(sp.read_text())
    reps = {r["reviewer"]: r for r in s.get("repeats", [])}
    rows = []
    for r in s.get("reviewers", []):
        rep = reps.get(r["reviewer"], {})
        rows.append({"round": round_name, "reviewer": r["reviewer"], "kind": r["kind"],
                     "fields": r["tiles"], "reference_fields": r["reference_tiles"],
                     "hours": r["hours"], "median_s_per_field": r["median_s"],
                     "objects_changed_per_field": r["objects_changed_per_tile"],
                     "regions_per_field": r["regions_per_tile"],
                     "untouched_fields": r["untouched_tiles"],
                     "label_still_wrong": r["label_still_wrong"],
                     "repeat_tiles": rep.get("tiles", 0),
                     "repeat_dice": rep.get("dice_mean", float("nan")),
                     "repeat_kappa_fat": rep.get("kappa_fat_disputed", float("nan"))})
    df = pd.DataFrame(rows)
    LEDGER.mkdir(parents=True, exist_ok=True)
    p = LEDGER / "reviewer.csv"
    if p.exists():
        old = pd.read_csv(p)
        df = pd.concat([old[old["round"] != round_name], df], ignore_index=True)
    df.to_csv(p, index=False)
    return df


def report(out: Path = LEDGER / "ledger.md", fig: Path = FIG) -> str:
    acc = pd.read_csv(LEDGER / "accuracy.csv") if (LEDGER / "accuracy.csv").exists() else pd.DataFrame()
    rev = pd.read_csv(LEDGER / "reviewer.csv") if (LEDGER / "reviewer.csv").exists() else pd.DataFrame()
    L = ["# Accuracy ledger: models against the pathologist's held-back fields", "",
         f"Updated {time.strftime('%Y-%m-%d %H:%M')} · commit {git_commit()}", "",
         "Every Dice is on fields the pathologist corrected and no model ever trained on, "
         "each scored by the fold that held the field's staining batch out. CIs are 95% "
         "slide bootstraps. The teacher row is the rule-based labels the students learned "
         "from. `delta vs teacher` is paired by tile.", ""]
    if len(acc):
        L += ["## Models", "",
              "| round | model | fields | Dice [95% CI] | fat-bearing | fat-free | fat bias (pp) | Δ vs teacher [95% CI] | min area |",
              "| --- | --- | ---: | --- | ---: | ---: | ---: | --- | ---: |"]
        for _, r in acc.sort_values(["round", "model"]).iterrows():
            d = (f"{r.delta_vs_teacher:+.3f} [{r.delta_lo:+.3f}, {r.delta_hi:+.3f}]"
                 if pd.notna(r.get("delta_vs_teacher", np.nan)) else "—")
            L.append(f"| {r['round']} | {r.model} | {r.tiles} | {r.dice:.3f} [{r.dice_lo:.3f}, {r.dice_hi:.3f}] | "
                     f"{r.dice_fat_tiles:.3f} | {r.dice_empty_tiles:.3f} | {r.fat_bias_pp:+.2f} | {d} | {int(r.min_area_px)} |")
        L.append("")
    if len(rev):
        L += ["## The pathologist", "",
              "| round | reviewer | fields | held-back | hours | s/field | objects changed/field | untouched | repeat fields | repeat Dice | repeat kappa |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for _, r in rev.iterrows():
            rd = f"{r.repeat_dice:.3f}" if pd.notna(r.repeat_dice) else "—"
            rk = f"{r.repeat_kappa_fat:.3f}" if pd.notna(r.repeat_kappa_fat) else "—"
            L.append(f"| {r['round']} | {r.reviewer} | {r.fields} | {r.reference_fields} | {r.hours:.2f} | "
                     f"{r.median_s_per_field:.0f} | {r.objects_changed_per_field:.1f} | {r.untouched_fields} | "
                     f"{int(r.repeat_tiles)} | {rd} | {rk} |")
        L += ["", "Repeat Dice is the pathologist against herself on fields shown again in a later "
              "round, blind. It is the ceiling: no model can be shown closer to her than that.", ""]
    if len(acc) and acc["round"].nunique() >= 1:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig_, ax = plt.subplots(figsize=(7, 4))
            rounds = sorted(acc["round"].unique())
            x = {r: i for i, r in enumerate(rounds)}
            for name, g in acc.groupby("model"):
                g = g.sort_values("round")
                xs = [x[r] for r in g["round"]]
                ax.errorbar(xs, g["dice"], yerr=[g["dice"] - g["dice_lo"], g["dice_hi"] - g["dice"]],
                            marker="o", capsize=3, label=name)
            if len(rev) and rev["repeat_dice"].notna().any():
                rr = rev.dropna(subset=["repeat_dice"])
                ax.plot([x[r] for r in rr["round"]], rr["repeat_dice"], "k--", marker="s",
                        label="pathologist repeat (ceiling)")
            ax.set_xticks(list(x.values())); ax.set_xticklabels(rounds)
            ax.set_ylabel("Dice vs pathologist, held-back fields"); ax.set_xlabel("round")
            ax.set_ylim(0, 1); ax.grid(alpha=.3); ax.legend(fontsize=8)
            ax.set_title("Accuracy over rounds (out-of-batch, never-trained fields)")
            fig.parent.mkdir(parents=True, exist_ok=True)
            fig_.tight_layout(); fig_.savefig(fig, dpi=150); plt.close(fig_)
            L += [f"![accuracy over rounds]({fig.relative_to(REPO) if fig.is_relative_to(REPO) else fig})", ""]
        except Exception as exc:  # noqa: BLE001 -- the table is the deliverable
            L += [f"(figure not drawn: {exc})", ""]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n")
    return "\n".join(L)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score", help="grade models (and the teacher) on a round's reference")
    s.add_argument("--round", required=True)
    s.add_argument("--reference", required=True, help="ingest.py reference dir")
    s.add_argument("--run", action="append", default=[], metavar="NAME=DIR",
                   help="LOBO run dir with <batch>/best.keras per fold; repeatable")
    s.add_argument("--teacher-root", default=None, help="dataset whose labels/ is the teacher")
    s.add_argument("--min-area", type=int, default=MIN_AREA_DEFAULT)
    s.add_argument("--n-boot", type=int, default=2000)
    s.add_argument("--ingested", default=None, help="ingest.py output dir for the reviewer rows "
                   "(default outputs/hitl/ingested/<round>)")
    r = sub.add_parser("report", help="write ledger.md and the figure")
    r.add_argument("--out", default=str(LEDGER / "ledger.md"))
    a = p.parse_args(argv)
    if a.cmd == "score":
        runs = {k: Path(v) for k, v in (x.split("=", 1) for x in a.run)}
        score_round(a.round, Path(a.reference), runs,
                    Path(a.teacher_root) if a.teacher_root else None, a.min_area, a.n_boot,
                    ingested=Path(a.ingested) if a.ingested else None)
        print(report())
    else:
        print(report(Path(a.out)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
