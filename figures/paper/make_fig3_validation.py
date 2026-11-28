"""Figure 3: the rule-based teacher, validated without a single annotation.

    .venv/bin/python figures/paper/make_fig3_validation.py

A  259 slides, nine staining runs, tuned parameters unchanged
   (outputs/survey_9batches.csv, 60-tile survey per slide).
B  R22-354: 4 chow vs 4 NASH-diet mice, one staining run the detector was
   never tuned on (same file).
C  The 360-cell parameter sweep: every cell separates 14 MASH from 37 CCl4
   slides, while the absolute fat it reports moves 1.6x
   (outputs/sweep_ecc_14v37_per_slide.csv).
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import ticker
from scipy.stats import mannwhitneyu

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import *  # noqa: E402,F401

ROOT = Path(__file__).resolve().parents[2]
SURVEY = ROOT / "outputs/survey_9batches.csv"
SWEEP = ROOT / "outputs/sweep_ecc_14v37_per_slide.csv"
CONTROL = "2026-04-20_CCl4"
DIET = "2025-03-28_Celina"
SHIPPED = dict(white=210, circularity_min=0.55, solidity_min=0.85,
               min_area_um2=40.0, max_eccentricity=0.80)   # configs/tuned.yaml
ACC = re.compile(r"^(R\d{2}-\d{3})")


def batch_label(group, slides):
    accs = sorted({m.group(1) for s in slides if (m := ACC.match(s.replace("--", "-")))})
    date = re.search(r"(\d{4}-\d{2}-\d{2})", group).group(1)
    return f"{date} ({'/'.join(accs)})"


def cohens_d(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    s = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1))
                / (len(a) + len(b) - 2))
    return (b.mean() - a.mean()) / s


def log_x(ax, lo=0.03, hi=25, ticks=(0.05, 0.1, 0.5, 1, 5, 10)):
    ax.set_xscale("log")
    ax.set_xlim(lo, hi)
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(ticker.NullFormatter())
    ax.grid(axis="x", which="major")
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)


def panel_batches(ax, d):
    order = d.groupby("group")["macro_pct"].median().sort_values().index.tolist()
    rng = np.random.default_rng(0)
    log_x(ax)
    ax.axvline(0.5, color=LIGHT, lw=0.8, zorder=1)
    labels = []
    for i, g in enumerate(order):
        sub = d[d.group == g]
        v = sub.macro_pct.to_numpy()
        y = len(order) - 1 - i
        c = ORANGE if g == CONTROL else BLUE
        ax.scatter(v, y + rng.uniform(-0.24, 0.24, len(v)), s=5, color=c,
                   alpha=0.6, linewidths=0, zorder=3)
        ax.plot([np.median(v)], [y], "|", ms=9, mew=1.4, color=INK, zorder=5)
        ax.text(24, y, f"n = {len(v)}", fontsize=6, color=INK2, va="center", ha="right")
        labels.append(batch_label(g, sub.slide) + ("  CCl$_4$ control" if g == CONTROL else ""))
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(labels[::-1])
    for lab, g in zip(ax.get_yticklabels(), order[::-1]):
        if g == CONTROL:
            lab.set_color(ORANGE)
    ax.set_ylim(-0.7, len(order) - 0.4)
    ax.set_xlabel("macrovesicular fat per slide (% of tissue area, log scale)")
    ax.text(0.52, len(order) - 0.55, "0.5%", fontsize=6, color=INK2, va="center", ha="left")


def panel_diet(ax, d):
    r = d[d.group == DIET].copy()
    r["diet"] = np.where(r.slide.str.contains("CHOW", case=False), "chow", "nash")
    r = r.sort_values(["diet", "macro_pct"])
    ctrl = d[d.group == CONTROL].macro_pct
    chow, nash = r[r.diet == "chow"].macro_pct, r[r.diet == "nash"].macro_pct
    p = mannwhitneyu(nash, chow, alternative="two-sided").pvalue
    dd = cohens_d(chow, nash)
    log_x(ax)
    ax.axvspan(ctrl.min(), ctrl.max(), color="#ecebe7", lw=0, zorder=1)
    ys = np.arange(len(r))[::-1]
    for y, (_, row) in zip(ys, r.iterrows()):
        c = BLUE if row.diet == "chow" else ORANGE
        ax.scatter([row.macro_pct], [y], s=22, color=c, edgecolors="white",
                   linewidths=0.8, zorder=4)
    names = [s.replace("R22-354_", "").replace("ACLY656 ", "ACLY656-")
             .replace("NASH 6", "NASH6") for s in r.slide]
    names = [re.sub(r"^\d+_", "", n) for n in names]
    ax.set_yticks(ys)
    ax.set_yticklabels(names, fontsize=6)
    ax.set_ylim(-1.3, len(r) - 0.4)
    n_chow = len(chow)
    ax.text(0.27, np.mean(ys[:n_chow]), "chow", color=BLUE, fontweight="bold",
            ha="left", va="center")
    ax.text(5.0, np.mean(ys[n_chow:]), "NASH\ndiet", color=ORANGE, fontweight="bold",
            ha="right", va="center", linespacing=1.0)
    ax.text(np.sqrt(chow.max() * nash.min()), (ys[n_chow - 1] + ys[n_chow]) / 2,
            f"AUC 1.000\nd = {dd:.1f}\np = {p:.3f}", ha="center", va="center",
            fontsize=6.5, color=INK, linespacing=1.25)
    ax.text(np.sqrt(ctrl.min() * ctrl.max()), -0.85,
            f"CCl$_4$ range (n = {len(ctrl)})", ha="center", va="center",
            fontsize=6, color=INK2)
    ax.set_xlabel("macrovesicular fat (% of tissue area, log scale)")
    return dict(chow_min=chow.min(), chow_max=chow.max(), nash_min=nash.min(),
                nash_max=nash.max(), p=p, d=dd)


def panel_sweep(ax):
    """One dot per parameter cell: its worst fat-free slide against its weakest
    steatotic slide. Every dot above y = x is a cell that separates the cohorts
    completely; how far the dots spread is how much the absolute numbers move."""
    s = pd.read_csv(SWEEP)
    keys = list(SHIPPED)
    piv = s.pivot_table(index="slide", columns=keys, values="macro_pct")
    grp = s.drop_duplicates("slide").set_index("slide").group.reindex(piv.index)
    mash, ccl4 = piv[grp == "MASH"], piv[grp == "CCl4"]
    x, y = ccl4.max().values, mash.min().values
    assert (y > x).all()
    shipped = tuple(SHIPPED[k] for k in keys)
    ax.set_xscale("log"); ax.set_yscale("log")
    lim = (0.1, 10)
    ax.plot(lim, lim, color=INK2, lw=0.6, ls=(0, (3, 2)), zorder=1)
    ax.scatter(x, y, s=7, color=BLUE, alpha=0.45, linewidths=0, zorder=3)
    sx, sy = ccl4[shipped].max(), mash[shipped].min()
    ax.scatter([sx], [sy], s=26, facecolors="none", edgecolors=ORANGE, linewidths=1.2, zorder=4)
    ax.annotate("shipped\nsetting", (sx, sy), xytext=(1.6, 0.55),
                fontsize=6, color=INK2, ha="left", va="center", linespacing=1.0,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.5, shrinkA=1, shrinkB=3))
    ax.text(6.0, 4.6, "y = x", fontsize=6, color=INK2, rotation=45, ha="center", va="center")
    ax.text(9.0, 0.115, "all 360 cells lie\nabove y = x\n(AUC 1.000 in each)",
            fontsize=6, color=INK2, ha="right", va="bottom", linespacing=1.1)
    ax.set_xlim(*lim); ax.set_ylim(*lim)
    for a in (ax.xaxis, ax.yaxis):
        a.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        a.set_minor_formatter(ticker.NullFormatter())
    ax.set_xticks([0.1, 0.2, 0.5, 1, 2, 5, 10]); ax.set_yticks([0.1, 0.2, 0.5, 1, 2, 5, 10])
    ax.grid(which="major"); ax.set_axisbelow(True)
    ax.set_aspect("equal")
    ax.set_xlabel("worst CCl$_4$ slide, % (log)")
    ax.set_ylabel("weakest MASH slide, % (log)")
    rk = mash.rank().corr()
    iu = np.triu_indices(len(rk), 1)
    rho = rk.values[iu]
    return dict(cells=len(x), mean_lo=mash.mean().min(), mean_hi=mash.mean().max(),
                min_lo=y.min(), min_hi=y.max(), ccl4max_lo=x.min(), ccl4max_hi=x.max(),
                margin_min=(y / x).min(), rho_min=rho.min(), rho_mean=rho.mean(),
                pairs=len(rho), shipped_ccl4max=sx, shipped_mashmin=sy,
                shipped_mash_mean=mash[shipped].mean(), shipped_ccl4_mean=ccl4[shipped].mean())


def main():
    d = pd.read_csv(SURVEY)
    d = d[d.macro_pct.notna()].copy()
    fig = plt.figure(figsize=(DOUBLE, 4.55))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1], width_ratios=[1.45, 1],
                          hspace=0.55, wspace=0.35)
    axA = fig.add_subplot(gs[0, :])
    axB = fig.add_subplot(gs[1, 0])
    axC = fig.add_subplot(gs[1, 1])
    panel_batches(axA, d)
    st = panel_diet(axB, d)
    sw = panel_sweep(axC)
    letter(axA, "A", x=-0.235)
    letter(axB, "B", x=-0.2)
    letter(axC, "C", x=-0.3)
    save(fig, "fig3_validation")
    print(st)
    print(sw)


if __name__ == "__main__":
    main()
