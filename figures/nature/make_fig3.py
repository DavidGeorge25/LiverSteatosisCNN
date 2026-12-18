"""Figure 3: agreement with the pathologist, and comparison with Liver-Quant.

  a,b  fat area per held-out field, U-Net / Liver-Quant against the pathologist
  c    share of the pathologist's fat found, by droplet diameter (grey bars: where the fat is)
  d    three held-out fields with vessels (two where only Liver-Quant takes the
       vessel for fat, one where both do)
  e    pooled Dice, missed, wrong with slide-bootstrap intervals, fields above and below 5% fat
  f    fat called on the 37 CCl4 slides, paired by slide
a to d use training run 1 (the run whose masks are drawn), e and f the mean of the
two runs. Vessel objects come from make_fig2.py masks, so run that first.
Plotted numbers: outputs/fig_nature/source_fig3_*.csv; every legend number is printed.
    .venv/bin/python figures/nature/make_fig3.py
"""
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb
from matplotlib.patches import Rectangle
from scipy.stats import rankdata, wilcoxon
from sklearn.metrics import cohen_kappa_score

import nstyle as N
from nstyle import DATA, HIT, INK, LQ, MISS, MM, PALE, PATH, PSEUDO, UNET, WRONG, axes_mm, image_axes, panel

REF = N.ROOT / "outputs/hitl/reference/r2_path"
CUTS, NB = [5, 33, 66], 10_000
# One row of panel e per entry: name, column prefix in fields36.csv, colour, marker. To add a method, write its
# <prefix>_fat and <prefix>_inter columns there and add an entry here; statistics, kappa and source data follow.
METHODS = [("U-Net", "unet", UNET, "o"), ("Pseudo-labels", "teacher", PSEUDO, "s"), ("Liver-Quant", "lq", LQ, "D")]
if "pixclf_fat" in pd.read_csv(DATA / "fields36.csv", nrows=1):
    METHODS.append(("Pixel classifier", "pixclf", "#7A5C99", "^"))
BY = {m[1]: m for m in METHODS}
RUNS = {"unet": ["r8_run1", "r8_run2"]}           # panels e and f: mean of the two training runs (a-d: run 1)
EX = [("R26-041-29__tile_x028160_y006656", "Field 1"), ("R26-041-11__tile_x023552_y017920", "Field 2"),
      ("R26-122-20_HE_104__tile_x019968_y024064", "Field 3 (CCl$_4$)")]
LUNG = "R25-223-11_HE__tile_x011776_y006144"      # the one field that is not liver

T = pd.read_csv(DATA / "fields36.csv").set_index("tile_id")
T = T.drop(columns=["unet_fat", "unet_inter"]).assign(unet_fat=T.unet_fat, unet_inter=T.unet_inter)
n = len(T)
assert n == T.slide.nunique() == 36
P = pd.DataFrame({k: 100 * T[c] / T.tissue for k, c in
                  [("pathologist", "pathologist"), ("run2", "r8_run2_fat")] + [(m, f"{m}_fat") for m in BY]})
rng = np.random.default_rng(0)
B = rng.integers(0, n, (NB, n))                    # resampled slides (one field per slide)


# ---------------------------------------------------------------- statistics
def ci(v):
    return np.nanpercentile(v, [2.5, 97.5], axis=0)


def rows_r(x, y):
    x, y = x - x.mean(-1, keepdims=True), y - y.mean(-1, keepdims=True)
    with np.errstate(invalid="ignore"):
        return (x * y).sum(-1) / np.sqrt((x ** 2).sum(-1) * (y ** 2).sum(-1))


def rows_rho(x, y):
    return rows_r(rankdata(x, axis=-1), rankdata(y, axis=-1))


def rows_ccc(x, y):
    c = ((x - x.mean(-1, keepdims=True)) * (y - y.mean(-1, keepdims=True))).mean(-1)
    return 2 * c / (x.var(-1) + y.var(-1) + (x.mean(-1) - y.mean(-1)) ** 2)


def pooled(m, ix):
    """Dice, missed %, wrong % over all pixels of the fields in ix (last axis)."""
    F, I = (T[f"{m}_{k}"].to_numpy()[ix].sum(-1) for k in ("fat", "inter"))
    R = T.pathologist.to_numpy()[ix].sum(-1)
    return np.stack([2 * I / (F + R), 100 * (1 - I / R), 100 * (1 - I / F)], -1)


def show(name, est, boot):
    lo, hi = ci(boot)
    print(f"  {name:34s} {est:8.3f}  [{lo:.3f}, {hi:.3f}]")
    return est, lo, hi


def pooled_mean(m, ix):
    return np.mean([pooled(q, ix) for q in RUNS.get(m, [m])], axis=0)


x, every = P.pathologist.to_numpy(), np.arange(n)
low = x < 5
print(f"{n} fields; pathologist 0 in {(x == 0).sum()}, under 5% in {low.sum()}")
agree_rows, metric_rows, kappa_rows = [], [], []


def kappas(a, b):
    """Cohen's kappa for grades 0-3 along the last axis: unweighted, linear and quadratic weights.
    Undefined (nan) when a resample holds a single grade for both readers."""
    i, j = np.indices((4, 4))
    O = np.stack([((a == p) & (b == q)).mean(-1) for p in range(4) for q in range(4)], -1).reshape(*a.shape[:-1], 4, 4)
    E = O.sum(-1)[..., :, None] * O.sum(-2)[..., None, :]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.stack([1 - (w * O).sum((-1, -2)) / (w * E).sum((-1, -2)) for w in ((i != j) * 1.0, abs(i - j) / 3, (i - j) ** 2 / 9)], -1)


for m in ("unet", "run2", *[k for k in BY if k != "unet"]):
    y, f = P[m].to_numpy(), {"run2": "r8_run2"}.get(m, m)
    print(m)
    for s, fn in (("Pearson r", rows_r), ("Spearman rho", rows_rho), ("Lin concordance", rows_ccc)):
        agree_rows.append((m, s, *show(s, fn(x, y), fn(x[B], y[B]))))
    agree_rows.append((m, "mean difference (pp)", *show("mean difference", (y - x).mean(), (y - x)[B].mean(1))))
    sd = (y - x).std(ddof=1)
    print(f"  limits of agreement {(y - x).mean() - 1.96 * sd:.2f} to {(y - x).mean() + 1.96 * sd:.2f}"
          f"; below 5%: rho {rows_rho(x[low], y[low]):.2f}, mean diff {(y - x)[low].mean():.2f}"
          f"; at 5% or more: diffs {np.round((y - x)[~low], 1)}, mean {(y - x)[~low].mean():.2f}")
    gx, gy = np.digitize(x, CUTS), np.digitize(y, CUTS)
    k, kb = kappas(gx, gy), kappas(gx[B], gy[B])
    for j, (s, w) in enumerate((("unweighted", None), ("linear", "linear"), ("quadratic", "quadratic"))):
        assert np.isclose(k[j], cohen_kappa_score(gx, gy, weights=w))
        kappa_rows.append((m, s, *show(f"kappa, {s}", k[j], kb[:, j]), n, (gx == gy).sum(), int(((gx == 0) & (gy == 0)).sum()), int(np.isnan(kb[:, j]).sum())))
    print("  same grade", (gx == gy).sum(), " both grade 0", ((gx == 0) & (gy == 0)).sum())
    est, bt = pooled_mean(f, every), pooled_mean(f, B)
    for j, s in enumerate(("Dice", "missed (%)", "wrong (%)")):
        metric_rows.append((m, s, *show("pooled " + s, est[j], bt[:, j])))
    if m != "lq":
        de, db = est - pooled("lq", every), bt - pooled("lq", B)
        for j, s in enumerate(("Dice", "missed (%)", "wrong (%)")):
            metric_rows.append((f"{m} minus lq", s, *show(f"minus Liver-Quant, {s}", de[j], db[:, j])))
        L = np.flatnonzero(T.index != LUNG)
        lb = L[np.random.default_rng(0).integers(0, n - 1, (NB, n - 1))]
        for j, s in enumerate(("Dice", "missed (%)", "wrong (%)")):
            metric_rows.append((f"{m} minus lq, 35 liver fields", s, *show(f"same without the lung field, {s}", (pooled_mean(f, L) - pooled("lq", L))[j],
                                                                         (pooled_mean(f, lb) - pooled("lq", lb))[:, j])))
    den = T[f"{f}_fat"] + T.pathologist
    D = (2 * T[f"{f}_inter"] / den.where(den > 0)).fillna(1.0)          # both empty counts as 1
    print(f"  per-field Dice: mean {D.mean():.3f} (empty = 1), fields with fat {D[x > 0].mean():.3f}, at 5% or more {D[~low].mean():.3f}")


# the same three scores for fields with at least 5% and under 5% fat; slides are resampled within each group
strata_rows = []
for tag, ix in (("at least 5% fat", np.flatnonzero(~low)), ("under 5% fat", np.flatnonzero(low))):
    b = ix[np.random.default_rng(0).integers(0, len(ix), (NB, len(ix)))]
    for m in BY:
        e_, b_ = pooled_mean(m, ix), pooled_mean(m, b)
        for j, s in enumerate(("Dice", "missed (%)", "wrong (%)")):
            strata_rows.append((m, tag, len(ix), s, *show(f"{m}, {tag}, {s}", e_[j], b_[:, j])))
    d_, db = pooled_mean("unet", ix) - pooled("lq", ix), pooled_mean("unet", b) - pooled("lq", b)
    for j, s in enumerate(("Dice", "missed (%)", "wrong (%)")):
        strata_rows.append(("unet minus lq", tag, len(ix), s, *show(f"U-Net minus LQ, {tag}, {s}", d_[j], db[:, j])))


def mask(folder, i):
    return cv2.imread(str(folder / f"{i}.png"), 0) > 127


# The pathologist's objects by diameter of the circle of equal area: share of their area that each method called.
EDGES = [0, np.sqrt(4 * 150 * N.MPP ** 2 / np.pi), 10, 15, 20, 1e9]       # first edge: the 150 px minimum object size
ZN = [f"<{EDGES[1]:.0f}", f"{EDGES[1]:.0f}–10", "10–15", "15–20", ">20"]
za = np.zeros((n, len(ZN), 4))                     # objects, area, called by the U-Net, called by Liver-Quant
for f, i in enumerate(T.index):
    _, l, s, _ = cv2.connectedComponentsWithStats(mask(REF / "labels", i).astype("uint8"), connectivity=8)
    a = s[:, 4]
    b = np.digitize(np.sqrt(4 * a * N.MPP ** 2 / np.pi), EDGES) - 1
    q = [np.ones(len(a)), a] + [np.bincount(l[mask(DATA / f"{m}36", i)], minlength=len(a)) for m in ("unet", "lq")]
    for j, v in enumerate(q):
        za[f, :, j] = np.bincount(b[1:], np.asarray(v, float)[1:], len(ZN))
Z = pd.DataFrame({"objects": za[..., 0].sum(0), "share": 100 * za[..., 1].sum(0) / za[..., 1].sum()}, index=ZN)
for j, m in ((2, "unet"), (3, "lq")):
    Z[m] = 100 * za[..., j].sum(0) / za[..., 1].sum(0)
    with np.errstate(invalid="ignore"):
        Z[m + "_lo"], Z[m + "_hi"] = ci(100 * za[B][..., j].sum(1) / za[B][..., 1].sum(1))
print(Z.round(1).to_string(), f"\nobjects in {(za[..., 0].sum(1) > 0).sum()} fields")
Z.rename_axis("diameter_um").rename(columns={"share": "share_of_pathologist_fat_area_pct", "unet": "unet_found_pct", "lq": "liverquant_found_pct"}).to_csv(DATA / "source_fig3_c.csv")


def untouched(m):
    """Called objects that lie (almost) wholly outside the pathologist's fat: does not depend on outline placement."""
    out = []
    for i in T.index:
        r = mask(REF / "labels", i)
        k, l, s, _ = cv2.connectedComponentsWithStats(mask(DATA / f"{m}36", i).astype("uint8"), connectivity=8)
        hit = np.bincount(l.ravel(), r.ravel(), k)[1:]
        a = s[1:, 4]
        bad = a[hit < 0.1 * a]
        out.append((bad.sum(), (bad >= 1000).sum(), (bad * (bad >= 1000)).sum()))
    return np.array(out)


Uo, Lo = untouched("unet"), untouched("lq")
for name, o, f in (("U-Net", Uo, "unet"), ("Liver-Quant", Lo, "lq")):
    print(f"{name}: wrong objects = {100 * o[:, 0].sum() / T[f + '_fat'].sum():.1f}% of called area; "
          f"of >= 1000 px (18 um across): {o[:, 1].sum()} in {(o[:, 1] > 0).sum()} fields, {o[:, 2].sum() * N.MPP ** 2:.0f} um2 "
          f"(lung field: {o[T.index == LUNG, 1].sum()}, {o[T.index == LUNG, 2].sum() * N.MPP ** 2:.0f} um2)")
sh = lambda o, f, ix: 100 * o[:, 0][ix].sum(-1) / T[f + "_fat"].to_numpy()[ix].sum(-1)
show("wrong objects, U-Net minus LQ", sh(Uo, "unet", every) - sh(Lo, "lq", every), sh(Uo, "unet", B) - sh(Lo, "lq", B))

# objects the pathologist called a vessel (made by make_fig2.py masks), liver fields only; U-Net run 1
V = pd.read_csv(DATA / "source_fig2_vessel_objects.csv").rename(columns={"round2": "unet_px", "pseudo": "teacher_px"})
V["lq_px"] = 0
for i, g in V.groupby("tile_id"):
    inside = np.bincount(cv2.imread(str(DATA / "fig2_masks/vessels" / f"{i}.png"), cv2.IMREAD_UNCHANGED)[mask(DATA / "lq36", i)], minlength=g.object.max() + 1)
    V.loc[g.index, "lq_px"] = inside[g.object.to_numpy()]
V = V[V.tile_id != LUNG]
V[["tile_id", "object", "explicit", "area_px", "unet_px", "teacher_px", "lq_px"]].to_csv(DATA / "source_fig3_vessel_objects.csv", index=False)
vs = np.zeros((n, 6))
for k, c in enumerate(("unet_px", "lq_px")):
    vs[:, k] = V[c].groupby(V.tile_id).sum().reindex(T.index).fillna(0)
    vs[:, 2 + k] = (V[c] >= 0.5 * V.area_px).groupby(V.tile_id).sum().reindex(T.index).fillna(0)
vs[:, 4] = V.area_px.groupby(V.tile_id).sum().reindex(T.index).fillna(0)
print(f"vessel objects {len(V)} in {V.tile_id.nunique()} fields, called as fat: U-Net {vs[:, 2].sum():.0f}, pseudo-labels "
      f"{(V.teacher_px >= 0.5 * V.area_px).sum()}, Liver-Quant {vs[:, 3].sum():.0f}, both {((V.unet_px >= 0.5 * V.area_px) & (V.lq_px >= 0.5 * V.area_px)).sum()}"
      f"; fields {(vs[:, 2] > 0).sum()} / {(vs[:, 3] > 0).sum()}; largest {V.sort_values('area_px').tail(8)[['area_px', 'unet_px', 'lq_px']].to_numpy().tolist()}")
VB = vs[B].sum(1)
for k, c in enumerate(("U-Net", "Liver-Quant")):
    show(f"vessel area called, {c} (%)", 100 * vs[:, k].sum() / vs[:, 4].sum(), 100 * VB[:, k] / VB[:, 4])
show("vessel area, U-Net minus LQ", 100 * (vs[:, 0] - vs[:, 1]).sum() / vs[:, 4].sum(), 100 * (VB[:, 0] - VB[:, 1]) / VB[:, 4])
show("vessel objects, U-Net minus LQ", (vs[:, 2] - vs[:, 3]).sum(), VB[:, 2] - VB[:, 3])

C = pd.read_csv(DATA / "ccl4_slides.csv").set_index("slide")
C["unet"] = C[["r8_run1", "r8_run2"]].mean(axis=1)
for r in ("unet", "r8_run1", "r8_run2"):
    d = (C.liverquant - C[r]).to_numpy()
    print(f"CCl4 {r}: n {len(d)}, medians {C[r].median():.3f} / {C.liverquant.median():.3f}, max {C[r].max():.3f} / {C.liverquant.max():.3f}, "
          f"higher with LQ {(d > 0).sum()}, Wilcoxon P {wilcoxon(d).pvalue:.2g}")
    show("median paired difference", np.median(d), np.median(d[rng.integers(0, len(d), (NB, len(d)))], axis=1))

P[["pathologist", "unet", "run2", "lq"]].rename(columns={"unet": "unet_fat_pct", "run2": "unet_second_run_fat_pct", "lq": "liverquant_fat_pct",
                                          "pathologist": "pathologist_fat_pct"}).assign(
    unet_minus_pathologist=P.unet - x, liverquant_minus_pathologist=P.lq - x).to_csv(DATA / "source_fig3_abc.csv")
col = ["method", "statistic", "estimate", "ci_low", "ci_high"]
nm = {"unet": "U-Net", "run2": "U-Net, second run", "teacher": "pseudo-labels", "lq": "Liver-Quant",
      "unet minus lq": "U-Net minus Liver-Quant", "run2 minus lq": "U-Net, second run, minus Liver-Quant", "teacher minus lq": "pseudo-labels minus Liver-Quant"}
nm |= {k + ", 35 liver fields": v + ", 35 liver fields" for k, v in nm.items() if " minus " in k}
nm |= {m: BY[m][0] for m in BY if m not in nm} | {f"{m} minus lq": f"{BY[m][0]} minus Liver-Quant" for m in BY if f"{m} minus lq" not in nm}
pd.DataFrame(kappa_rows, columns=["method", "weights", "kappa", "ci_low", "ci_high", "fields", "same_grade", "both_grade_0", "undefined_resamples"]
             ).replace({"method": nm}).to_csv(DATA / "source_fig3_kappa.csv", index=False)
SR = pd.DataFrame(strata_rows, columns=["method", "fields_with", "fields", "statistic", "estimate", "ci_low", "ci_high"])
SR.replace({"method": nm}).to_csv(DATA / "source_fig3_e_by_fat_level.csv", index=False)
for rows, f in ((agree_rows, "abc_statistics"), (metric_rows, "e")):
    pd.DataFrame(rows, columns=col).replace({"method": nm}).to_csv(DATA / f"source_fig3_{f}.csv", index=False)
C[["tiles", "unet", "r8_run1", "r8_run2", "liverquant"]].rename(columns={"unet": "unet_mean_fat_pct", "r8_run1": "unet_run1_fat_pct", "r8_run2": "unet_run2_fat_pct", "liverquant": "liverquant_fat_pct"}).to_csv(DATA / "source_fig3_f.csv")

# ---------------------------------------------------------------- drawing
fig = plt.figure(figsize=(N.DOUBLE, 159 * MM))
SQ = (lambda v: np.sqrt(np.clip(v, 0, None)), lambda v: np.square(v))
TOP, S = 5.5, 43.5
XS = (11, 72.5, 137.5)
ticks, lim = [0, 1, 5, 10, 20, 30, 40], 41

for px, letter, (name, m, c, mk) in zip(XS, "ab", (BY["unet"], BY["lq"])):
    ax = axes_mm(fig, px, TOP, S, S)
    ax.set_xscale("function", functions=SQ); ax.set_yscale("function", functions=SQ)
    ax.plot([0, lim], [0, lim], color=INK, lw=0.5, ls=(0, (4, 3)), zorder=1)
    ax.scatter(P.pathologist, P[m], s=13, marker=mk, color=c, ec="white", lw=0.35, zorder=3, clip_on=False)
    for (i, _), off in zip(EX, (((4, -5), (4, -5), (4, 1)) if m == "unet" else ((-5, 3), (-5, 2), (4, 1)))):
        ax.annotate(str([e[0] for e in EX].index(i) + 1), (x[T.index.get_loc(i)], P[m][i]), xytext=off, textcoords="offset points",
                    ha="center", va="center", fontsize=6, fontweight="bold")
    ax.set_xlim(0, lim); ax.set_ylim(0, lim); ax.set_xticks(ticks); ax.set_yticks(ticks)
    ax.set_xlabel("Pathologist, steatosis area (%)"); ax.set_ylabel(f"{name}, steatosis area (%)")
    panel(fig, letter, px - 10.5, 1)

ax = axes_mm(fig, XS[2], TOP, S, S)
k = np.arange(len(Z))
ax.bar(k, Z.share, width=0.72, color="#dcdcdc", ec="none", zorder=0)
for name, m, c, mk in (BY["lq"], BY["unet"]):
    ax.plot(k, Z[m], color=c, lw=0.9, zorder=2)
    ax.vlines(k, Z[m + "_lo"], Z[m + "_hi"], color=c, lw=0.6, zorder=2)
    ax.scatter(k, Z[m], s=15, marker=mk, color=c, ec="white", lw=0.35, zorder=3, label=name, clip_on=False)
ax.set_xlim(-0.6, len(Z) - 0.4); ax.set_xticks(k, Z.index); ax.tick_params(axis="x", length=0)
ax.set_ylim(0, 100); ax.set_yticks(range(0, 101, 25))
ax.set_xlabel("Droplet diameter (µm)"); ax.set_ylabel("Sensitivity (%)")
ax.text(0.78, 70, "U-Net", color=UNET, ha="right", va="center")
ax.text(2.2, 49, "Liver-Quant", color=LQ, ha="left", va="center")
ax.text(len(Z) - 1, 2, "share of\nreference\narea", color=N.MID, ha="center", va="bottom", fontsize=5.5, linespacing=1.05)
panel(fig, "c", XS[2] - 10.5, 1)

# d: tissue
Y0, IM, G, X0 = 62.5, 29, 1, 6
cell = lambda r, c: axes_mm(fig, X0 + c * (IM + G), Y0 + r * (IM + G), IM, IM)


def outline(ax, m, c, lw):
    cs, _ = cv2.findContours(np.pad(m, 1).astype("uint8"), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    for k in cs:
        k = np.vstack([k[:, 0], k[:1, 0]]) - 1
        ax.plot(k[:, 0], k[:, 1], color=c, lw=lw, solid_joinstyle="round")


def agreement(img, pred, ref):
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(float)
    out = np.repeat((90 + g * 0.63)[..., None], 3, 2).clip(0, 250)
    for m, c in ((pred & ref, HIT), (ref & ~pred, MISS), (pred & ~ref, WRONG)):
        out[m] = 0.12 * out[m] + 0.88 * 255 * np.array(to_rgb(c))
    return out.astype("uint8")


for r, (i, head) in enumerate(EX):
    img = cv2.cvtColor(cv2.imread(str(REF / "images" / f"{i}.png")), cv2.COLOR_BGR2RGB)
    ref, u, q = mask(REF / "labels", i), mask(DATA / "unet36", i), mask(DATA / "lq36", i)
    for c, (title, im) in enumerate((("H&E", img), ("Pathologist", img), ("U-Net", agreement(img, u, ref)), ("Liver-Quant", agreement(img, q, ref)))):
        ax = cell(r, c)
        ax.imshow(im, interpolation="lanczos")
        if c == 1:
            outline(ax, ref, PATH, 0.5)
        ax.set_xlim(-0.5, 511.5); ax.set_ylim(511.5, -0.5); image_axes(ax)
        if r == 0:
            ax.set_title(title, pad=2.5)
        if c == 0:
            ax.set_ylabel(head, labelpad=2.5)
            N.scalebar(ax, 50, 512, color=INK if r == 1 else "white")
    print(head, "fat % pathologist, U-Net, Liver-Quant:", P.loc[i, ["pathologist", "unet", "lq"]].round(1).tolist())
panel(fig, "d", 0.5, Y0 - 4.5)
ky = axes_mm(fig, X0 + 2 * (IM + G), Y0 + 3 * (IM + G) + 0.8, 2 * IM + G, 3)
ky.set_xlim(0, 2 * IM + G); ky.set_ylim(0, 3); image_axes(ky)
for kx, c, s in ((0, HIT, "True positive"), (19.5, MISS, "False negative"), (39.5, WRONG, "False positive")):
    ky.add_patch(Rectangle((kx, 0.4), 2.2, 2.2, fc=c, ec="none"))
    ky.text(kx + 3, 1.4, s, va="center", fontsize=6)

# e: pooled accuracy, fatty fields and low-fat fields side by side
RX, RW, EW = 146, 35, 15
M = SR.set_index(["method", "fields_with", "statistic"])[["estimate", "ci_low", "ci_high"]]
for q, (tag, head) in enumerate((("at least 5% fat", "≥5% steatosis"), ("under 5% fat", "<5% steatosis"))):
    nf = SR.fields[SR.fields_with == tag].iloc[0]
    for k, (s, lab) in enumerate((("Dice", "Dice coefficient"), ("missed (%)", "False-negative rate (%)"), ("wrong (%)", "False-discovery rate (%)"))):
        ax = axes_mm(fig, RX + q * (RW - EW), Y0 + k * 18 + 1.5, EW, 9.5)
        sc = 100 if s == "Dice" else 1
        for y, (name, m, c, mk) in enumerate(METHODS):
            e, lo, hi = M.loc[(m, tag, s)] * sc
            ax.plot([lo, hi], [y, y], color=c, lw=1, solid_capstyle="butt", clip_on=False)
            ax.scatter(e, y, s=18 if mk == "^" else 14, marker=mk, color=c, ec="white", lw=0.35, zorder=3, clip_on=False)
        ax.set_ylim(len(METHODS) - 0.4, -0.6); ax.set_yticks(range(len(METHODS)), [a[0] for a in METHODS] if q == 0 else []); ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.set_xlim(0, 100); ax.set_xticks([0, 50, 100], ["0", "0.5", "1"] if s == "Dice" else ["0", "50", "100"])
        ax.tick_params(axis="y", pad=3)
        if q == 0:
            fig.text((RX + RW / 2) / 183, 1 - (Y0 + k * 18 + 14.5) / 159, lab, ha="center", va="top")
        if k == 0:
            ax.set_title(f"{head}\n({nf} fields)", pad=1.5, fontsize=6, linespacing=1.05)
panel(fig, "e", 129, Y0 - 4.5)

# f: CCl4 slides, foot of the axis on the foot of the images
FT = Y0 + 3 * 18 + 5
ax = axes_mm(fig, RX, FT, RW, Y0 + 3 * IM + 2 * G - FT)
jit = rng.uniform(-0.07, 0.07, len(C))             # sideways spread only, so every slide shows
ax.plot([jit, 1 + jit], C[["unet", "liverquant"]].T, color=N.RULE, lw=0.4, zorder=1)
for k, (c, (name, _, colr, mk)) in enumerate((("unet", BY["unet"]), ("liverquant", BY["lq"]))):
    ax.scatter(k + jit, C[c], s=9, marker=mk, color=colr, ec="white", lw=0.3, zorder=3)
    o = -0.3 if k == 0 else 0.3
    ax.plot([k + o - 0.13, k + o + 0.13], [C[c].median()] * 2, color=INK, lw=1.2, solid_capstyle="butt")
ax.set_xlim(-0.5, 1.5); ax.set_xticks([0, 1], ["U-Net", "Liver-Quant"]); ax.tick_params(axis="x", length=0)
ax.set_ylim(0, 1.2); ax.set_yticks([0, 0.4, 0.8, 1.2])
ax.set_ylabel("Steatosis called in\nCCl$_4$ liver (% of tissue)")
panel(fig, "f", 129, FT - 4.5)
N.save(fig, "fig3")
