"""Shared inputs for the manuscript figures (outputs/fig_nature/).

  unet36/<id>.png     U-Net after round 2, training run 1 (r8_corr_s0), each field
                      predicted by the fold that held its staining batch out;
                      p >= 0.5, components < 150 px dropped, inside tissue
  teacher36/<id>.png  the pseudo-labels (lq36 is written by prep_lq.py, run it second)
  fields36.csv        per-field pixel counts for every method and stage
    .venv-metal/bin/python figures/nature/prep_shared.py
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from mashpath.hitl.floorcal import _areas, _predict  # noqa: E402

REF, V4 = ROOT / "outputs/hitl/reference/r2_path", ROOT / "outputs/dataset_v4_local"
F3, OUT = ROOT / "outputs/hitl/floorcal_fir3", ROOT / "outputs/fig_nature"
g = lambda p: cv2.imread(str(p), 0) > 127
man = pd.read_csv(REF / "manifest.csv").set_index("id")
r8 = pd.read_pickle(F3 / "r8.pkl")
r8 = r8[r8.set == "expert"].set_index("tile_id")
import tensorflow as tf  # noqa: E402

T = pd.DataFrame({"slide": r8.slide, "batch": man.batch.reindex(r8.index), "tissue": r8.tissue_px, "pathologist": r8.ref_px})
for run in ("v4", "corr", "r8"):
    for k, s in enumerate(("", "_s1"), 1):
        d = pd.read_pickle(F3 / f"{run}{s}.pkl")
        d = d[d.set == "expert"].set_index("tile_id").loc[T.index]
        T[f"{run}_run{k}_fat"], T[f"{run}_run{k}_inter"] = d["fat_0.5_150"], d["int_0.5_150"]
for batch, ids in T.groupby("batch").groups.items():
    model = tf.keras.models.load_model(ROOT / "outputs/unet/r8_corr_s0" / batch / "best.keras", compile=False)
    for i in ids:
        img = cv2.cvtColor(cv2.imread(str(REF / "images" / f"{i}.png")), cv2.COLOR_BGR2RGB)
        tis, ref = g(REF / "tissue" / f"{i}.png"), g(REF / "labels" / f"{i}.png")
        p = np.asarray(_predict([model], img[None].astype("float32") / 255.0))[0].squeeze()
        lab, area = _areas(p >= 0.5)
        keep = area >= 150
        keep[0] = False
        u = keep[lab] & tis
        t = g(V4 / "labels" / f"{i}.png") & tis
        for name, m in (("unet36", u), ("teacher36", t)):
            cv2.imwrite(str(OUT / name / f"{i}.png"), m.astype("uint8") * 255)
            T.loc[i, [f"{name[:-2]}_fat", f"{name[:-2]}_inter"]] = m.sum(), (m & ref).sum()
T.to_csv(OUT / "fields36.csv")
d = (T.unet_fat - T.r8_run1_fat).abs()
print("local vs Fir fat px: total", T.unet_fat.sum(), T.r8_run1_fat.sum(), "max field diff", d.max())
