"""Slide-level steatosis features for the overview figure (Figure 1 b, c).

Every slide measured by the final U-Net (outputs/viewer_final), non-liver fields removed.
Writes outputs/fig_nature/slide_features.csv. Droplets are counted per 512 px field, so a
droplet on a field border is counted twice; area-based values are unaffected.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CENSUS, NONLIVER = ROOT / "outputs/viewer_final", ROOT / "outputs/hitl/nonliver/wholeslide"
MPP = 0.4953
DIAM = [(7, 10), (10, 15), (15, 20), (20, 99)]

man = pd.read_csv(ROOT / "outputs/hitl/manifests/v4_noref.csv", usecols=["slide", "batch"]).drop_duplicates("slide")
order = sorted(b for b in man.batch.unique() if "CCl4" not in b and not b.startswith("P273"))
order += [b for b in man.batch.unique() if b.startswith("P273")] + [b for b in man.batch.unique() if "CCl4" in b]
BATCH = {s: order.index(b) + 1 for s, b in zip(man.slide, man.batch)}


def group(s, b):
    if "CHOW" in s.upper():
        return "Chow"
    if "NASH" in s.upper():
        return "NASH diet"
    if b == 8:
        return "CCl4"
    return "MASH" if s.startswith("R25-264-") else "MASH study, group not given"


def moran(g):
    """Moran's I of the field grid, rook neighbours, fields with tissue only."""
    v = g - np.nanmean(g)
    num, w = 0.0, 0
    for a, b in ((v[1:, :], v[:-1, :]), (v[:, 1:], v[:, :-1])):
        m = ~np.isnan(a) & ~np.isnan(b)
        num += 2 * (a[m] * b[m]).sum(); w += 2 * m.sum()
    den = np.nansum(v ** 2); n = (~np.isnan(v)).sum()
    return n / w * num / den if den > 0 and w else np.nan


rows = []
for p in sorted(CENSUS.glob("*/meta.json")):
    s = p.parent.name
    m = json.loads(p.read_text())
    if m.get("coverage") != "complete":
        print("skip", s, m.get("coverage")); continue
    b = BATCH.get(s, 9 if s.startswith("R22-354") else None)
    assert b, s
    t = pd.read_csv(p.parent / "tiles.csv")
    f = pd.read_csv(NONLIVER / s / "nonliver_tiles.csv", usecols=["tile_x", "tile_y", "flagged"])
    t = t.merge(f, on=["tile_x", "tile_y"], how="left", validate="1:1")
    t = t[~t.flagged.eq(True)]
    loc = 100 * t.fat_px / t.tissue_px
    full = t.tissue_fraction >= 0.5
    x, y = (t.tile_x // 512).to_numpy(), (t.tile_y // 512).to_numpy()
    g = np.full((y.max() - y.min() + 1, x.max() - x.min() + 1), np.nan)
    g[y - y.min(), x - x.min()] = np.where(full, loc, np.nan)
    h = m["droplets"]["histogram"]; e = np.array(h["edges"]); c = np.array(h["counts"], float)
    if len(e) == len(c) + 1:
        a_mid = np.sqrt(e[:-1] * e[1:])
    else:
        a_mid = e[: len(c)]
    d_mid = 2 * np.sqrt(a_mid / np.pi); area = c * a_mid
    share = {f"share_{lo}_{hi}": (area[(d_mid >= lo) & (d_mid < hi)].sum() / area.sum() if area.sum() else np.nan) for lo, hi in DIAM}
    tissue_mm2 = t.tissue_px.sum() * MPP ** 2 / 1e6
    n_drop = (t.micro_n + t.macro_n + t.other_n).sum()
    A = m["droplets"]["area_um2"]
    rows.append(dict(slide=s, batch=b, group=group(s, b), fields=len(t), tissue_mm2=tissue_mm2,
                     steatosis_pct=100 * t.fat_px.sum() / t.tissue_px.sum(),
                     droplets_per_mm2=n_drop / tissue_mm2,
                     median_diam_um=2 * np.sqrt(A["median"] / np.pi) if A.get("median") else np.nan,
                     p90_diam_um=2 * np.sqrt(A["p90"] / np.pi) if A.get("p90") else np.nan,
                     tissue_ge5_pct=100 * (t.tissue_px[loc >= 5].sum() / t.tissue_px.sum()),
                     local_iqr_pp=float(np.subtract(*np.percentile(loc[full], [75, 25]))) if full.any() else np.nan,
                     moran_i=moran(g), **share,
                     mean_prob=m["certainty"]["mean_probability_of_called_fat"],
                     ambiguous_pct=100 * m["certainty"]["ambiguous_fraction_of_tissue"]))
S = pd.DataFrame(rows)
print(len(S), S.batch.value_counts().sort_index().to_dict(), S.group.value_counts().to_dict())
print(S.describe().T.round(3).to_string())
S.to_csv(ROOT / "outputs/fig_nature/slide_features.csv", index=False)
