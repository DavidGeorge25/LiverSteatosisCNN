"""Figure 2: pseudo-labels, pathologist correction and training results.

  .venv-metal/bin/python figures/nature/make_fig2.py masks   (once, 1 min)
      masks of the U-Net before correction and after round 1 (training run 1,
      staining batch held out) on the 36 held-out fields, and the area called
      fat inside every object the pathologist called a vessel
  .venv/bin/python figures/nature/make_fig2.py               the figure
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
DATA, REF, V4 = ROOT / "outputs/fig_nature", ROOT / "outputs/hitl/reference/r2_path", ROOT / "outputs/dataset_v4_local"
MASKS = DATA / "fig2_masks"
LUNG = "R25-223-11_HE__tile_x011776_y006144"        # lung, not liver (non-liver filter p = 0.997)
STAGES = ["pseudo", "unet", "round1", "round2"]
MASKDIR = {"pseudo": DATA / "teacher36", "unet": MASKS / "unet", "round1": MASKS / "round1", "round2": DATA / "unet36"}


def mask(p):
    return cv2.imread(str(p), 0) > 127


def rgb(p):
    return cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)


def prep_masks():
    import tensorflow as tf
    from mashpath.hitl.candidates import tile_candidates
    from mashpath.hitl.floorcal import _areas, _predict
    T = pd.read_csv(DATA / "fields36.csv", index_col=0)
    for name, run, col in (("unet", "r1_v4_legacy", "v4_run1_fat"), ("round1", "r7_corr_s0", "corr_run1_fat")):
        (MASKS / name).mkdir(parents=True, exist_ok=True)
        worst = 0
        for batch, ids in T.groupby("batch").groups.items():
            model = tf.keras.models.load_model(ROOT / "outputs/unet" / run / batch / "best.keras", compile=False)
            for i in ids:
                x = rgb(REF / "images" / f"{i}.png")[None].astype("float32") / 255.0
                lab, area = _areas(np.asarray(_predict([model], x))[0].squeeze() >= 0.5)
                keep = area >= 150
                keep[0] = False
                m = keep[lab] & mask(REF / "tissue" / f"{i}.png")
                cv2.imwrite(str(MASKS / name / f"{i}.png"), m.astype("uint8") * 255)
                worst = max(worst, abs(int(m.sum()) - int(T.loc[i, col])))
        print(name, "largest difference from the graded run:", worst, "px")
    recs = {}
    for r in ("r1_path", "r2_path"):
        for line in (ROOT / f"outputs/hitl/ingested/{r}/latest.jsonl").read_text().splitlines():
            if line.strip():
                q = json.loads(line)
                recs[q["tile_id"]] = {o["object_id"]: o["verdict"] for o in q["objects"]}
    rows = []
    for i in T.index:
        cands = tile_candidates(i, V4)[1]
        ves = np.zeros((512, 512), np.uint16)
        idm, ms = cands.id_map(), {s: mask(MASKDIR[s] / f"{i}.png") for s in STAGES}
        for c, o in cands.by_id().items():
            if recs[i].get(c) == "vessel" or (recs[i].get(c) is None and o.teacher_class == "vessel"):
                sel = idm == c
                ves[sel] = c
                x0, y0, x1, y1 = o.bbox
                rows.append(dict(tile_id=i, object=c, explicit=recs[i].get(c) == "vessel", area_px=int(sel.sum()), x0=x0, y0=y0, x1=x1, y1=y1,
                                 **{s: int((ms[s] & sel).sum()) for s in STAGES}))
        (MASKS / "vessels").mkdir(exist_ok=True)
        cv2.imwrite(str(MASKS / "vessels" / f"{i}.png"), ves)
    pd.DataFrame(rows).to_csv(DATA / "source_fig2_vessel_objects.csv", index=False)


if __name__ == "__main__" and sys.argv[1:] == ["masks"]:
    prep_masks()
    sys.exit()

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from nstyle import (DOUBLE, HIT, INK, MAXH, MID, MISS, MM, PATH, PSEUDO, RULE, UNET, UNET_L, WRONG,  # noqa: E402
                    axes_mm, image_axes, panel, save, scalebar)

T = pd.read_csv(DATA / "fields36.csv", index_col=0)
T["pct"] = 100 * T.pathologist / T.tissue
RUNS = {"pseudo": ["teacher"], "unet": ["v4_run1", "v4_run2"], "round1": ["corr_run1", "corr_run2"],
        "round2": ["r8_run1", "r8_run2"]}
TICKS = ["Pseudo-\nlabels", "U-Net\n ", "Round 1\n ", "Round 2\n "]
METRICS = [("dice", "Dice coefficient", (0.3, 1)), ("missed", "False-negative\nrate (%)", (0, 80)), ("wrong", "False-discovery\nrate (%)", (0, 50))]
X = np.arange(4)


def scores(F, I, R):
    """Dice, missed % and wrong % from pixel counts."""
    return np.stack([2 * I / (F + R), 100 * (1 - I / R), 100 * (1 - I / F)])


def pooled(t, idx=None):
    """{stage: [metric, run]} over all fields of t, or [metric, resample, run]."""
    out = {}
    for s, rs in RUNS.items():
        v = []
        for r in rs:
            c = [t[f"{r}_fat"].values, t[f"{r}_inter"].values, t.pathologist.values]
            v.append(scores(*(x.sum() if idx is None else x[idx].sum(1) for x in c)))
        out[s] = np.stack(v, -1)
    return out


# ------------------------------------------------------------ statistics
def summary(t, seed=0):
    idx = np.random.default_rng(seed).integers(0, len(t), (10000, len(t)))
    P, B = pooled(t), pooled(t, idx)
    rows, change = [], []
    for k, (m, _, _) in enumerate(METRICS):
        for s in STAGES:
            lo, hi = np.percentile(B[s].mean(-1)[k], [2.5, 97.5])
            rows.append(dict(metric=m, stage=s, n_fields=len(t), pooled=P[s][k].mean(), ci_low=lo, ci_high=hi,
                             run1=P[s][k][0], run2=P[s][k][-1] if len(P[s][k]) > 1 else np.nan))
        for a, b in (("pseudo", "round2"), ("unet", "round2"), ("pseudo", "unet"), ("round1", "round2")):
            d = B[b].mean(-1)[k] - B[a].mean(-1)[k]
            change.append(dict(metric=m, change=f"{a} to {b}", n_fields=len(t), difference=P[b][k].mean() - P[a][k].mean(),
                               ci_low=np.percentile(d, 2.5), ci_high=np.percentile(d, 97.5)))
    return pd.DataFrame(rows), pd.DataFrame(change)


(A, dA), (L, dL) = summary(T), summary(T.drop(LUNG))
pd.concat([A, L]).to_csv(DATA / "source_fig2_b_pooled.csv", index=False)
pd.concat([dA, dL]).to_csv(DATA / "source_fig2_b_change.csv", index=False)
per = []
for i, r in T.iterrows():
    for s, rs in RUNS.items():
        with np.errstate(all="ignore"):
            v = [scores(*np.float64([r[f"{c}_fat"], r[f"{c}_inter"], r.pathologist])) for c in rs]
        per.append(dict(tile_id=i, slide=r.slide, pathologist_pct=r.pct, stage=s, fat_pct=np.mean([100 * r[f"{c}_fat"] / r.tissue for c in rs]),
                        **{m[0]: np.mean([x[k] for x in v]) for k, m in enumerate(METRICS)}))
per = pd.DataFrame(per)
per.to_csv(DATA / "source_fig2_b_fields.csv", index=False)
fatty = T[T.pct >= 5].sort_values("pct")
print(A.round(3).to_string(), dA.round(3).to_string(), L.round(3).to_string(), dL.round(3).to_string(), sep="\n")
print("per-field Dice, fields with fat / at least 5% fat:")
print(per[per.pathologist_pct > 0].groupby("stage").dice.mean().round(3).to_dict(), int((T.pct > 0).sum()),
      per[per.pathologist_pct >= 5].groupby("stage").dice.mean().round(3).to_dict(), len(fatty))

fig = plt.figure(figsize=(DOUBLE, MAXH))
W, H = DOUBLE / MM, MAXH / MM
txt = lambda x, y, s, **k: fig.text(x / W, 1 - y / H, s, **{"ha": "center", "va": "center", **k})

# ------------------------------------------------------------ a, fields
IM, GAP, X0, Y0 = 34.2, 1.0, 7.6, 7.6
low = per[(per.stage == "round2") & per.tile_id.isin(fatty.index)].set_index("tile_id").dice.idxmin()
pick = [(fatty.index[-1], "Most fat"), (fatty.index[len(fatty) // 2], "Median fat"), (low, "Lowest Dice")]
HEADS = ["H&E", "Pathologist", "Pseudo-labels", "U-Net before correction", "U-Net after round 2"]


def outline(ax, m, color, lw):
    for c in cv2.findContours(m.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]:
        p = np.vstack([c[:, 0], c[:1, 0]])
        ax.plot(p[:, 0], p[:, 1], color=color, lw=lw, solid_joinstyle="round")


def agreement(img, ref, call):
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(float)
    out = np.repeat((60 + g * 0.76)[..., None], 3, 2)
    for m, c in ((ref & call, HIT), (ref & ~call, MISS), (call & ~ref, WRONG)):
        out[m] = 0.1 * out[m] + 0.9 * np.array(to_rgb(c)) * 255
    return out.clip(0, 255).astype(np.uint8)


src = []
for i, (t, name) in enumerate(pick):
    img, ref = rgb(REF / "images" / f"{t}.png"), mask(REF / "labels" / f"{t}.png") & mask(REF / "tissue" / f"{t}.png")
    y = Y0 + i * (IM + GAP)
    pct = f"{T.pct[t]:.{0 if T.pct[t] > 10 else 1}f}%"
    show = {"Most fat": "Highest steatosis", "Median fat": "Median steatosis"}.get(name, name)
    txt(3.2 + 1.6, y + IM / 2, f"{show} ({pct})" if show != name else f"{show} ({pct} steatosis)", rotation=90)
    for j, h in enumerate(HEADS):
        ax = axes_mm(fig, X0 + j * (IM + GAP), y, IM, IM)
        st = [None, None, "pseudo", "unet", "round2"][j]
        if st:
            m = mask(MASKDIR[st] / f"{t}.png")
            ax.imshow(agreement(img, ref, m), interpolation="lanczos")
            s = scores(m.sum(), (m & ref).sum(), ref.sum())
            src.append(dict(tile_id=t, row=name, pathologist_pct=T.pct[t], stage=st, dice=s[0], missed=s[1], wrong=s[2]))
        else:
            ax.imshow(img, interpolation="lanczos")
            if j == 1:
                outline(ax, ref, PATH, 0.6)
        ax.set_xlim(-0.5, 511.5); ax.set_ylim(511.5, -0.5)
        image_axes(ax)
        if i == 0:
            txt(X0 + j * (IM + GAP) + IM / 2, Y0 - 1.9, h)
        if i == 0 and j == 0:
            scalebar(ax, 50, 512, color="black")
pd.DataFrame(src).to_csv(DATA / "source_fig2_a.csv", index=False)
print(pd.DataFrame(src).round(3).to_string())
xk = X0 + 2 * (IM + GAP)
for c, s, dx in ((HIT, "True positive", 0), (MISS, "False negative", 19), (WRONG, "False positive", 39)):
    k = axes_mm(fig, xk + 15 + dx, 1.0, 2.2, 2.2)
    k.set_facecolor(c); image_axes(k)
    txt(xk + 18 + dx, 2.1, s, ha="left")
panel(fig, "a", 0, 0.4)

# ------------------------------------------------------------ b, c
PY, PH, PW = 118.5, 21.5, 35.5
step = (W - 1 - 8.5 - PW) / 3
PX = [8.5 + k * step for k in range(4)]


def stage_axis(ax):
    ax.set_xticks(X, TICKS)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.45, 3.45)


for k, (m, lab, lim) in enumerate(METRICS):
    ax = axes_mm(fig, PX[k], PY, PW, PH)
    for t in fatty.index:
        ax.plot(X, per[per.tile_id == t].set_index("stage")[m].loc[STAGES], color="#b9b9b9", lw=0.5, zorder=1)
    a = A[A.metric == m].set_index("stage").loc[STAGES]
    ax.plot(X[1:], a.pooled[1:], color=UNET, lw=1.0, zorder=4)
    for x, s in zip(X, STAGES):
        c = PSEUDO if s == "pseudo" else UNET
        ax.plot([x, x], [a.ci_low[s], a.ci_high[s]], color=c, lw=0.9, zorder=3, solid_capstyle="butt")
        ax.scatter(x, a.pooled[s], s=15, color=c, lw=0, zorder=6)
        if s != "pseudo":
            ax.scatter([x + 0.2] * 2, [a.run1[s], a.run2[s]], s=5, facecolor="white", edgecolor=UNET, lw=0.5, zorder=5)
    if m == "wrong":
        b = L[L.metric == m].set_index("stage").loc[STAGES]
        ax.plot(X, b.pooled, color=INK, lw=0.7, ls=(0, (2.5, 1.5)), zorder=4)
    stage_axis(ax)
    ax.set_ylim(*lim)
    ax.set_ylabel(lab)
panel(fig, "b", 0, PY - 4.2)

C = pd.read_csv(DATA / "ccl4_slides.csv", index_col=0)
V = pd.DataFrame({"pseudo": C.pseudolabel, "unet": C[["v4_run1", "v4_run2"]].mean(axis=1),
                  "round1": C[["corr_run1", "corr_run2"]].mean(axis=1), "round2": C[["r8_run1", "r8_run2"]].mean(axis=1)})
V.to_csv(DATA / "source_fig2_c.csv")
rng = np.random.default_rng(1)
bm = np.percentile(np.median((V.round2 - V.pseudo).values[rng.integers(0, 37, (10000, 37))], axis=1), [2.5, 97.5])
print("CCl4 medians", V.median().round(3).to_dict(), "max", V.max().round(3).to_dict(), "paired median change pseudo to round 2",
      round((V.round2 - V.pseudo).median(), 3), bm.round(3), "lower on", int((V.round2 < V.pseudo).sum()), "of", len(V))
ax = axes_mm(fig, PX[3], PY, PW, PH)
jit = np.random.default_rng(2).uniform(-0.16, 0.16, len(V))
for x, s in zip(X, STAGES):
    ax.scatter(x + jit, V[s], s=4.5, color=PSEUDO if s == "pseudo" else UNET, alpha=0.65, lw=0, zorder=2)
    ax.plot([x - 0.3, x + 0.3], [V[s].median()] * 2, color=INK, lw=1.0, zorder=3)
stage_axis(ax)
ax.set_ylim(0, 0.35)
ax.set_ylabel("Steatosis called in\nCCl$_4$ liver (% of tissue)")
panel(fig, "c", PX[3] - 10.5, PY - 4.2)

# ------------------------------------------------------------ d, vessels
O = pd.read_csv(DATA / "source_fig2_vessel_objects.csv")
O["liver"] = O.tile_id != LUNG
for s in STAGES:
    O[f"{s}_called"] = O[s] >= 0.5 * O.area_px
liver = O[O.liver]
print("vessel objects", len(liver), "fields", liver.tile_id.nunique(), "called", {s: int(liver[f"{s}_called"].sum()) for s in STAGES},
      "area %", {s: round(100 * liver[s].sum() / liver.area_px.sum(), 2) for s in STAGES})
S_ = liver[liver[[f"{s}_called" for s in STAGES]].any(axis=1)].copy()
key = lambda r: (0 if r.pseudo_called and not r.round2_called else 1 if r.pseudo_called else 2, -r.area_px)
S_["order"] = [key(r) for r in S_.itertuples()]
S_ = S_.sort_values("order").reset_index(drop=True)
S_.drop(columns="order").to_csv(DATA / "source_fig2_d.csv", index=False)
# two pieces of one lumen (the same field, touching) share a crop
S_["crop"] = np.arange(len(S_))
twin = S_[S_.tile_id.str.startswith("R26-122-24_")]
assert len(twin) == 2
S_.loc[twin.index, "crop"] = twin.crop.min()
G = S_.groupby("crop").agg(tile_id=("tile_id", "first"), x0=("x0", "min"), y0=("y0", "min"), x1=("x1", "max"), y1=("y1", "max"),
                           objects=("object", list), **{f"{s}_called": (f"{s}_called", "max") for s in STAGES})
group = [0 if r.pseudo_called and not r.round2_called else 1 if r.pseudo_called else 2 for r in G.itertuples()]
CX0, CY, N, HALF = 17.5, 150.8, len(G), 64
cg, sep = 0.7, 2.6
cs = (W - 1 - CX0 - cg * (N - 1) - 2 * sep) / N
cxs = [CX0 + j * (cs + cg) + g * sep for j, g in enumerate(group)]
for g, name in enumerate(("Removed by training", "Persisting", "Introduced by training")):
    js = [cxs[j] for j in range(N) if group[j] == g]
    txt((js[0] + js[-1] + cs) / 2, CY - 1.9, name)
for j, r in enumerate(G.itertuples()):
    img = rgb(REF / "images" / f"{r.tile_id}.png")
    cx = int(np.clip((r.x0 + r.x1) // 2, HALF, 512 - HALF))
    cy = int(np.clip((r.y0 + r.y1) // 2, HALF, 512 - HALF))
    ax = axes_mm(fig, cxs[j], CY, cs, cs)
    ax.imshow(img, interpolation="lanczos")
    ids = cv2.imread(str(MASKS / "vessels" / f"{r.tile_id}.png"), cv2.IMREAD_UNCHANGED)
    ves = cv2.morphologyEx(np.isin(ids, r.objects).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    outline(ax, ves, INK, 0.6)
    if j == 0:
        ax.plot([cx + HALF - 6 - 20 / 0.4953, cx + HALF - 6], [cy + HALF - 8] * 2, color="black", lw=1.2, solid_capstyle="butt")
    ax.set_xlim(cx - HALF - 0.5, cx + HALF - 0.5); ax.set_ylim(cy + HALF - 0.5, cy - HALF - 0.5)
    image_axes(ax)
    for k, s in enumerate(STAGES):
        called = getattr(r, f"{s}_called")
        m = axes_mm(fig, cxs[j] + cs / 2 - 0.85, CY + cs + 0.9 + k * 2.2, 1.7, 1.7)
        m.scatter(0, 0, s=11, facecolor=(WRONG if called else "white"), edgecolor=WRONG if called else MID, lw=0.5, clip_on=False)
        m.set_axis_off()
for k, s in enumerate(["Pseudo-labels", "U-Net", "Round 1", "Round 2"]):
    txt(CX0 - 1.5, CY + cs + 0.9 + k * 2.2 + 0.85, s, ha="right", fontsize=6)
panel(fig, "d", 0, CY - 3.4)
save(fig, "fig2")
