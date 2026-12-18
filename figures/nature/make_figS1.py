"""Supplementary Figure 1: whole-slide fat by the U-Net and by Liver-Quant on the same 85 slides.

U-Net: every field of the slide (source_fig4_b.csv). Liver-Quant: up to 120 fields per slide,
a sample of tissue tiles (outputs/lq_compare_fir).
    .venv/bin/python figures/nature/make_figS1.py
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import nstyle as N
from nstyle import CCL4, CHOW, DATA, INK, MASH, MM, NASH, axes_mm

U = pd.read_csv(DATA / "source_fig4_b.csv").set_index("slide")
L = pd.concat(pd.read_csv(f) for f in (N.ROOT / "outputs/lq_compare_fir").glob("summary_*.csv")).set_index("slide")
U["lq"], U["lq_tiles"] = L.theirs_fat_pct, L.tiles
assert len(U) == 85 and U.lq.notna().all()
U[["group", "fat", "lq", "lq_tiles"]].rename(columns={"fat": "unet_fat_pct", "lq": "liverquant_fat_pct"}).to_csv(DATA / "source_figS1.csv")
rng = np.random.default_rng(0)
x, y = U.lq.to_numpy(), U.fat.to_numpy()
bs = [spearmanr(x[i], y[i])[0] for i in rng.integers(0, 85, (2000, 85))]
print("tiles", U.lq_tiles.min(), U.lq_tiles.max(), "Spearman", round(spearmanr(x, y)[0], 2), np.percentile(bs, [2.5, 97.5]).round(2))
print(U.groupby("group").agg(n=("fat", "size"), unet=("fat", "median"), lq=("lq", "median")).round(2))
print(U.groupby("group").apply(lambda g: pd.Series({"pearson": g.fat.corr(g.lq), "spearman": g.fat.corr(g.lq, method="spearman")})).round(2))

fig = plt.figure(figsize=(N.SINGLE, 68 * MM))
ax = axes_mm(fig, 13, 3, 54, 54)
ax.set_xscale("log"); ax.set_yscale("log")
lim = (0.03, 40)
ax.plot(lim, lim, color=INK, lw=0.5, ls=(0, (4, 3)), zorder=1)
for g, c, mk in (("CCl4", CCL4, "o"), ("MASH", MASH, "o"), ("Chow", CHOW, "s"), ("NASH diet", NASH, "s")):
    q = U[U.group == g]
    assert len(q), g
    ax.scatter(q.lq, q.fat, s=12, marker=mk, color=c, ec="white", lw=0.3, zorder=3, label=f"{'CCl$_4$' if g == 'CCl4' else g} ({len(q)})")
ax.set_xlim(*lim); ax.set_ylim(*lim)
t = [0.1, 1, 10]
ax.set_xticks(t, [f"{v:g}" for v in t]); ax.set_yticks(t, [f"{v:g}" for v in t]); ax.minorticks_off()
ax.set_xlabel("Liver-Quant, steatosis area per slide (%)"); ax.set_ylabel("U-Net, steatosis area per slide (%)")
ax.legend(loc="lower right", handletextpad=0.1, borderaxespad=0.2, labelspacing=0.3)
N.save(fig, "figS1")
