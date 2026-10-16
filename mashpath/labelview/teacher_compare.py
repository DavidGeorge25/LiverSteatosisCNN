"""Three teachers on the same 38,850 tiles: v2 (shipped), v3 (+vessel +cap), v4 (v3 +watershed).

The watershed was recommended on two cohorts from one staining run
(`STEATOSIS_WHAT_IS_MISSED.md` "What to do" item 3), with the explicit instruction
that it be confirmed on the other staining runs before it ships and that the
confirmation report a distribution, not a mean. This is that run. Every tile is
the same pixels under every teacher -- `relabel.py` re-derives labels from the
exported PNGs and reproduces the v2 labels byte for byte -- so every difference
here is the teacher and nothing else.

    python -m mashpath.labelview.teacher_compare --out outputs/teacher_compare
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

CCL4 = "2026-04-20_CCl4_HE"


def load(main: dict[str, str], reserved: dict[str, str]) -> pd.DataFrame:
    """One row per tile, a fat column per teacher."""
    frames = []
    for part, paths in (("main", main), ("reserved", reserved)):
        base = None
        for name, root in paths.items():
            m = pd.read_csv(Path(root) / "manifest.csv")
            if base is None:
                base = m.drop(columns=[c for c in ("fat_fraction", "fat_fraction_src")
                                       if c in m.columns]).copy()
                if "fat_fraction_src" in m.columns:
                    base["v2"] = m["fat_fraction_src"].values
            base = base.merge(m[["id", "fat_fraction"]].rename(
                columns={"fat_fraction": name}), on="id", validate="one_to_one")
        base["part"] = part
        frames.append(base)
    df = pd.concat(frames, ignore_index=True)
    for c in ("v2", "v3", "v4"):
        df[c] = df[c] * 100
    return df


def slides(df: pd.DataFrame) -> pd.DataFrame:
    """Slide-level fat = tissue-weighted mean of tile fat, which is area over area."""
    w = df["tissue_fraction"]
    agg = {}
    for c in ("v2", "v3", "v4"):
        df[f"_{c}"] = df[c] * w
    g = df.groupby(["part", "batch", "slide", "cohort", "diet"], dropna=False)
    out = g[[f"_{c}" for c in ("v2", "v3", "v4")]].sum().div(
        g["tissue_fraction"].sum(), axis=0)
    out.columns = ["v2", "v3", "v4"]
    out["tiles"] = g.size()
    return out.reset_index()


def top_share(delta: pd.Series, q: float = 0.10) -> float:
    """Share of the total positive change carried by the top q of tiles."""
    d = delta.clip(lower=0).sort_values(ascending=False)
    if d.sum() <= 0:
        return float("nan")
    k = max(1, int(round(len(d) * q)))
    return float(d.iloc[:k].sum() / d.sum())


def cohens_d(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    s = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1))
                / (len(a) + len(b) - 2))
    return float((b.mean() - a.mean()) / s) if s > 0 else float("nan")


def per_batch(df: pd.DataFrame, sl: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (part, batch), t in df.groupby(["part", "batch"]):
        s = sl[(sl.part == part) & (sl.batch == batch)]
        pos = s[s.cohort == "positive"]
        neg = s[s.cohort == "negative"]
        tpos = t[t.cohort == "positive"]
        tneg = t[t.cohort == "negative"]
        d_pos = tpos.v4 - tpos.v3
        d_neg = tneg.v4 - tneg.v3
        rho = spearmanr(s.v3, s.v4).statistic if len(s) > 2 else np.nan
        rows.append({
            "part": part, "batch": batch,
            "slides_pos": len(pos), "slides_neg": len(neg),
            "pos_v2": pos.v2.mean(), "pos_v3": pos.v3.mean(), "pos_v4": pos.v4.mean(),
            "neg_v2": neg.v2.mean(), "neg_v3": neg.v3.mean(), "neg_v4": neg.v4.mean(),
            "neg_worst_v3": neg.v3.max(), "neg_worst_v4": neg.v4.max(),
            "pos_rel_gain": (pos.v4.mean() / pos.v3.mean() - 1) if len(pos) else np.nan,
            "pos_tiles_moved": float((d_pos.abs() > 1e-9).mean()) if len(tpos) else np.nan,
            "neg_tiles_moved": float((d_neg.abs() > 1e-9).mean()) if len(tneg) else np.nan,
            "pos_top10_share": top_share(d_pos) if len(tpos) else np.nan,
            "neg_top10_share": top_share(d_neg) if len(tneg) else np.nan,
            "rank_rho_v3_v4": rho,
        })
    return pd.DataFrame(rows)


def reserved_test(sl: pd.DataFrame) -> dict:
    r = sl[sl.part == "reserved"]
    out = {}
    for c in ("v2", "v3", "v4"):
        chow, nash = r[r.diet == "chow"][c], r[r.diet == "nash"][c]
        out[c] = {
            "chow_mean": chow.mean(), "chow_max": chow.max(),
            "nash_mean": nash.mean(), "nash_min": nash.min(),
            "auc": float((nash.values[:, None] > chow.values[None, :]).mean()),
            "cohens_d": cohens_d(chow, nash),
        }
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="outputs/teacher_compare")
    a = p.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    df = load({"v3": "outputs/dataset_v3_local", "v4": "outputs/dataset_v4_local"},
              {"v3": "outputs/dataset_v3_local_reserved",
               "v4": "outputs/dataset_v4_local_reserved"})
    sl = slides(df)
    pb = per_batch(df, sl)
    res = reserved_test(sl)

    df[["id", "part", "batch", "slide", "cohort", "diet", "tissue_fraction",
        "v2", "v3", "v4"]].to_csv(out / "tiles.csv", index=False)
    sl.to_csv(out / "slides.csv", index=False)
    pb.to_csv(out / "per_batch.csv", index=False)
    (out / "reserved.json").write_text(json.dumps(res, indent=2, default=float))

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    print(pb.round(3).to_string(index=False))
    print(json.dumps(res, indent=2, default=lambda x: round(float(x), 4)))

    # cohort-level: CCl4 floor, and every derived-negative slide
    for label, s in (("CCl4", sl[sl.batch == CCL4]),
                     ("all negatives (main)", sl[(sl.part == "main") & (sl.cohort == "negative")]),
                     ("all positives (main)", sl[(sl.part == "main") & (sl.cohort == "positive")])):
        print(f"{label:24s} n={len(s):3d}  " + "  ".join(
            f"{c}: mean {s[c].mean():.3f} worst {s[c].max():.3f}" for c in ("v2", "v3", "v4")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
