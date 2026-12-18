"""Figure 4, treatment part: control against treatment in each mouse study.

Reads figures/nature/group_key.csv, one row per slide:
  slide   as in outputs/viewer_final (already filled in)
  study   one name per experiment, as it should read on the figure
  group   group name as it should read on the figure (mathtext allowed, e.g. CCl$_4$)
  order   0 for the study's control, 1, 2, ... for its treatments, in drawing order
Rows with a blank study, group or order are left out and counted on the terminal. Slides of
any other accession can be added as new rows. Slides are never compared between studies.

Drawn per study: the fat map of the slide nearest each group's median, all at one
scale, and the fat of every slide with the group median. Each treatment is compared
with its own control by a two-sided Mann-Whitney test (exact when there are no ties),
Holm-corrected within the study; the difference in medians has a bootstrap 95% CI.
A test needs one slide per mouse: if a mouse has several slides, average them first.

    .venv/bin/python figures/nature/make_fig4_treatment.py
    (--key FILE --out DIR --data DIR write elsewhere, for a trial run)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import matplotlib.pyplot as plt  # noqa: E402

import nstyle as ns  # noqa: E402
from make_fig4 import TILE_MM, bar_mm, colorbar, fat_grid, load_slide, representative, section_map, slide_fat, swarm  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--key", type=Path, default=HERE / "group_key.csv")
ap.add_argument("--out", type=Path, default=ns.OUT)
ap.add_argument("--data", type=Path, default=ns.DATA)
NBOOT, MAXW = 10_000, 176


def read_key(path):
    K = pd.read_csv(path, dtype=str, keep_default_na=False).apply(lambda c: c.str.strip())
    assert list(K.columns) == ["slide", "study", "group", "order"], "key columns must be slide,study,group,order"
    assert K.slide.is_unique, f"slide listed twice: {K.slide[K.slide.duplicated()].tolist()}"
    full = (K[["study", "group", "order"]] != "").all(axis=1)
    part = (K[["study", "group", "order"]] != "").any(axis=1) & ~full
    print(f"{full.sum()} slides labelled, {(~full).sum()} left out" + (f"; incomplete rows: {K.slide[part].tolist()}" if part.any() else ""))
    K = K[full].copy()
    K["order"] = K.order.astype(int)
    for study, d in K.groupby("study"):
        pairs = d[["group", "order"]].drop_duplicates()
        assert pairs.group.is_unique and pairs.order.is_unique, f"{study}: each group needs one order of its own"
        assert (pairs.order == 0).sum() == 1, f"{study}: exactly one group must have order 0 (the control)"
        assert len(pairs) > 1, f"{study}: no treatment group"
    return K


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    q = np.empty(len(p))
    q[o] = np.minimum(1, np.maximum.accumulate(p[o] * (len(p) - np.arange(len(p)))))
    return q


def statistics(S, rng):
    rows = []
    for study in S.study.unique():
        d = S[S.study == study]
        c = d[d.order == 0]
        part = []
        for _, t in d[d.order > 0].groupby("order"):
            a, b = c.fat.to_numpy(), t.fat.to_numpy()
            boot = np.median(rng.choice(b, (NBOOT, len(b))), 1) - np.median(rng.choice(a, (NBOOT, len(a))), 1)
            tie = len(np.unique(np.r_[a, b])) < len(a) + len(b)
            part.append(dict(study=study, control=c.group.iloc[0], treatment=t.group.iloc[0], n_control=len(a), n_treatment=len(b),
                             median_control=np.median(a), median_treatment=np.median(b), difference=np.median(b) - np.median(a),
                             ci_low=np.percentile(boot, 2.5), ci_high=np.percentile(boot, 97.5),
                             p=mannwhitneyu(a, b, method="asymptotic" if tie else "exact").pvalue))
        for r, q in zip(part, holm([r["p"] for r in part])):
            rows.append({**r, "p_holm": q})
    return pd.DataFrame(rows)


def layout(studies):
    """Studies (name, number of groups) left to right in one row of up to 6 groups, else in the two most even rows."""
    total = sum(n for _, n in studies)
    if total <= 6:
        return [studies]
    for per_row in range(max(n for _, n in studies), total + 1):
        rows = [[]]
        for s, n in studies:
            if rows[-1] and sum(k for _, k in rows[-1]) + n > per_row:
                rows.append([])
            rows[-1].append((s, n))
        if len(rows) <= 2:
            return rows


def main(a):
    K = read_key(a.key)
    if K.empty:
        sys.exit("The group key is still empty: fill in study, group and order first.")
    tiles = {s: load_slide(s)[1] for s in K.slide}
    K["fat"] = [slide_fat(tiles[s]) for s in K.slide]
    S = K.sort_values(["study", "order", "slide"], kind="stable").reset_index(drop=True)
    first = {s: i for i, s in reversed(list(enumerate(K.study)))}       # studies in the order the key lists them
    S = S.sort_values("study", key=lambda c: c.map(first), kind="stable").reset_index(drop=True)
    T = statistics(S, np.random.default_rng(0))

    studies = [(s, S[S.study == s].order.nunique()) for s in S.study.unique()]
    axis_w, gap = 9, 5
    rows = layout(studies)
    cell = min(38, min((MAXW - axis_w * len(r) - gap * (len(r) - 1)) / sum(n for _, n in r) for r in rows))
    reps = {(s, g): representative(d).slide for (s, g), d in S.groupby(["study", "group"])}
    dims = [np.array(fat_grid(tiles[r])[0].shape) * TILE_MM for r in reps.values()]
    scale = min((cell - 1.5) / max(d[1] for d in dims), (30 if len(rows) == 1 else 24) / max(d[0] for d in dims))
    h_map = max(d[0] for d in dims) * scale + 0.6
    h_plot = 42 if len(rows) == 1 else 34
    h_row = 10 + h_map + 4 + h_plot + 12
    H = h_row * len(rows)
    assert H <= 170.5, f"{H:.0f} mm tall: split the studies over two figures"
    fig = plt.figure(figsize=(ns.DOUBLE, H * ns.MM))
    top = np.percentile([np.nanpercentile(tiles[r].fat, 99) for r in reps.values()], 100)
    vmax = int(np.ceil(top / 10) * 10)
    lo = max(0.02, S.fat.min() / 1.6)
    k = 0
    for i, row in enumerate(rows):
        x, y = 0, i * h_row
        for study, n in row:
            d = S[S.study == study]
            ns.panel(fig, "abcdefghijkl"[k], x, y)
            fig.text((x + axis_w + n * cell / 2) / 183, 1 - (y + 2.2) / H, study, ha="center", va="center", fontsize=7)
            ax = ns.axes_mm(fig, x + axis_w, y + 10 + h_map + 4, n * cell, h_plot)
            for j, (_, g) in enumerate(d.groupby("order")):
                v, name = g.fat.to_numpy(), g.group.iloc[0]
                r = reps[study, name]
                m, *_ = section_map(fig, tiles[r], x + axis_w + j * cell, y + 10, cell, h_map, scale, vmax)
                fig.text((x + axis_w + (j + 0.5) * cell) / 183, 1 - (y + 7) / H, f"{slide_fat(tiles[r]):.1f}% steatosis", ha="center",
                         va="center", fontsize=6, color=ns.MID)
                if k == 0 and j == 0:
                    bar_mm(m, 2, 0.02, 0.0)
                u = 1 / cell                                           # one printed mm on the x axis
                px = swarm(np.log10(np.maximum(v, lo)), 1.9 * u, 1.7 / h_plot * np.log10(60 / lo))
                # filled = control, open = treatment
                ax.scatter(j + px, np.maximum(v, lo), s=9, fc=ns.MASH if j == 0 else "white", ec=ns.MASH, lw=0.8, zorder=3)
                ax.plot([j - 0.3, j + 0.3], [np.median(v)] * 2, color=ns.INK, lw=1, zorder=4)
            ax.set(yscale="log", ylim=(lo * 0.8, 60), xlim=(-0.5, n - 0.5))
            t = [v for v in (0.1, 1, 10) if v > lo * 0.8]
            ax.set_yticks(t, [f"{v:g}" for v in t])
            ax.set_xticks(range(n), [f"{g.group.iloc[0]}\n$n$ = {len(g)}" for _, g in d.groupby("order")])
            ax.tick_params(axis="x", length=0)
            if x == 0:
                ax.set_ylabel("Steatosis area per slide (% of tissue)")
            x += axis_w + n * cell + gap
            k += 1
    colorbar(fig, 177.5, 12, 1.6, h_map - 4, vmax, [0, vmax // 2, vmax], "Steatosis\narea (%)")
    a.out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(a.out / f"fig4_treatment.{ext}", dpi=450)
    S.to_csv(a.data / "source_fig4_treatment_slides.csv", index=False)
    T.to_csv(a.data / "source_fig4_treatment_tests.csv", index=False)
    print(T.round(4).to_string(index=False))


if __name__ == "__main__":
    main(ap.parse_args())
