"""A conventional pixel classifier as a second software comparison (Fig. 3e).

The workflow a lab without its own network would use (QuPath: random trees on
multi-scale filter responses; e.g. Lee et al., Vet Pathol 2026, mouse MASH H&E).
Trained on the same 69 pathologist-corrected fields, leaving out the staining
batch of the field being scored. All settings were fixed before scoring and are
QuPath's options: channels R, G, B, haematoxylin, eosin; Gaussian, gradient
magnitude and Laplacian at sigma 0.5, 1, 2, 4, 8 um; random forest; objects
< 150 px dropped, as for the U-Net. The forest sees 40% fat pixels in training,
so 0.5 need not be its best cut-off. The cut-off used is the one with the best pooled
Dice on the 69 training fields (each predicted with its batch left out), and is
then applied once to the 36 held-out fields. p >= 0.5 is kept as pixclf50.
Adds pixclf_* and pixclf50_* to fields36.csv and writes pixclf36/<id>.png.
    nice -n 15 .venv/bin/python figures/nature/prep_pixel_classifier.py
"""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.color import rgb2hed
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parents[2]
REF, WORK, OUT = ROOT / "outputs/hitl/reference/r2_path", ROOT / "outputs/hitl/reference/work_path", ROOT / "outputs/fig_nature"
SIG = [s / 0.4953 for s in (0.5, 1, 2, 4, 8)]
N = 4000                        # pixels per field, half fat where available
rng = np.random.default_rng(0)
m = lambda p: cv2.imread(str(p), 0) > 127


def feats(root, i):
    im = cv2.cvtColor(cv2.imread(str(root / "images" / f"{i}.png")), cv2.COLOR_BGR2RGB)
    ch = list(np.moveaxis(im.astype("float32") / 255, 2, 0)) + list(np.moveaxis(rgb2hed(im).astype("float32"), 2, 0)[:2])
    f = [g(c, s) for c in ch for s in SIG for g in (ndi.gaussian_filter, ndi.gaussian_gradient_magnitude, ndi.gaussian_laplace)]
    return np.stack(f, -1)


wm, rm = pd.read_csv(WORK / "manifest.csv"), pd.read_csv(REF / "manifest.csv")
assert not set(wm.slide) & set(rm.slide), "training and held-out fields share a slide"
X, y, b = [], [], []
for i, batch in zip(wm.id, wm.batch):
    F, lab, tis = feats(WORK, i), m(WORK / "labels" / f"{i}.png"), m(WORK / "tissue" / f"{i}.png")
    for want in (True, False):
        idx = np.flatnonzero((lab == want) & tis)
        k = rng.choice(idx, min(N // 2, len(idx)), replace=False)
        X.append(F.reshape(-1, F.shape[-1])[k]); y.append(np.full(len(k), want)); b += [batch] * len(k)
X, y, b = np.concatenate(X), np.concatenate(y), np.array(b)
print("training pixels", X.shape, "fat share", y.mean().round(3))
T = pd.read_csv(OUT / "fields36.csv", index_col=0)
(OUT / "pixclf36").mkdir(exist_ok=True)


def call(p, c, tis):
    _, L, st, _ = cv2.connectedComponentsWithStats((p >= c).astype("uint8"), connectivity=8)
    keep = st[:, 4] >= 150
    keep[0] = False
    return keep[L] & tis


prob = {}
for batch in sorted(set(wm.batch) | set(rm.batch)):
    rf = RandomForestClassifier(100, min_samples_leaf=5, n_jobs=6, random_state=0).fit(X[b != batch], y[b != batch])
    for root, man in ((WORK, wm), (REF, rm)):
        for i in man.id[man.batch == batch]:
            F = feats(root, i)
            prob[root.name, i] = rf.predict_proba(F.reshape(-1, F.shape[-1]))[:, 1].reshape(F.shape[:2]).astype("float32")
grid, score = np.arange(0.5, 0.96, 0.05).round(2), []
for c in grid:
    k = np.zeros(3)
    for i in wm.id:
        tis, ref = m(WORK / "tissue" / f"{i}.png"), m(WORK / "labels" / f"{i}.png")
        u = call(prob[WORK.name, i], c, tis)
        k += u.sum(), (u & ref).sum(), (ref & tis).sum()
    score.append(2 * k[1] / (k[0] + k[2]))
best = grid[int(np.argmax(score))]
print("Dice on the 69 training fields by cut-off", dict(zip(grid.tolist(), np.round(score, 3).tolist())), "-> cut-off", best)
for i in rm.id:
    tis, ref = m(REF / "tissue" / f"{i}.png"), m(REF / "labels" / f"{i}.png")
    for name, c in (("pixclf", best), ("pixclf50", 0.5)):
        u = call(prob[REF.name, i], c, tis)
        T.loc[i, [f"{name}_fat", f"{name}_inter"]] = u.sum(), (u & ref).sum()
        if name == "pixclf":
            cv2.imwrite(str(OUT / "pixclf36" / f"{i}.png"), u.astype("uint8") * 255)
T.to_csv(OUT / "fields36.csv")
for name, t in (("36 fields", T), ("without the lung field", T.drop("R25-223-11_HE__tile_x011776_y006144"))):
    for c in ("pixclf", "pixclf50"):
        F, I, R = t[f"{c}_fat"].sum(), t[f"{c}_inter"].sum(), t.pathologist.sum()
        print(name, c, f"Dice {2*I/(F+R):.3f} missed {100*(1-I/R):.1f} wrong {100*(1-I/F):.1f}")
