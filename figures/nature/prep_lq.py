"""Liver-Quant (published preset) for the manuscript figures.

  fields   lq36/<id>.png and the lq columns of fields36.csv
  ccl4     every CCl4 tile the U-Net was graded on (held-out fold), same tissue
           masks: ccl4_slides.csv = false fat % per slide for the pseudo-labels,
           Liver-Quant and the U-Net after each stage
    .venv/bin/python figures/nature/prep_lq.py fields|ccl4
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from mashpath.baselines.liverquant_fat import PUBLISHED, detect_fat  # noqa: E402

REF, V4 = ROOT / "outputs/hitl/reference/r2_path", ROOT / "outputs/dataset_v4_local"
F3, OUT, MPP = ROOT / "outputs/hitl/floorcal_fir3", ROOT / "outputs/fig_nature", 0.4953


def g(p):
    return cv2.imread(str(p), 0) > 127


def one(i, root=V4):
    img = cv2.cvtColor(cv2.imread(str(root / "images" / f"{i}.png")), cv2.COLOR_BGR2RGB)
    tis = g(root / "tissue" / f"{i}.png")
    return tis, detect_fat(img, tis, MPP, PUBLISHED) & tis


def ccl4_tile(i):
    tis, q = one(i)
    return i, int(tis.sum()), int((g(V4 / "labels" / f"{i}.png") & tis).sum()), int(q.sum())


def fields():
    T = pd.read_csv(OUT / "fields36.csv", index_col=0)
    for i in T.index:
        _, q = one(i, REF)
        cv2.imwrite(str(OUT / "lq36" / f"{i}.png"), q.astype("uint8") * 255)
        T.loc[i, ["lq_fat", "lq_inter"]] = q.sum(), (q & g(REF / "labels" / f"{i}.png")).sum()
    T.to_csv(OUT / "fields36.csv")
    old = pd.read_csv(F3.parent / "ai_mash_ref36_teacher_lq.csv").set_index("tile_id").loc[T.index]
    print("match earlier run:", (old.lq_fat == T.lq_fat).all(), (old.teacher_fat == T.teacher_fat).all())


def ccl4():
    d = pd.read_pickle(F3 / "r8.pkl")
    d = d[d.set == "ccl4"].set_index("tile_id")
    with ProcessPoolExecutor(2) as ex:
        T = pd.DataFrame(ex.map(ccl4_tile, d.index, chunksize=20), columns=["tile_id", "tissue", "pseudolabel", "liverquant"]).set_index("tile_id")
    T["slide"] = d.slide
    assert (T.tissue == d.tissue_px).all(), "tissue masks differ"
    for run in ("v4", "corr", "r8"):
        for k, s in enumerate(("", "_s1"), 1):
            e = pd.read_pickle(F3 / f"{run}{s}.pkl")
            T[f"{run}_run{k}"] = e[e.set == "ccl4"].set_index("tile_id")["fat_0.5_150"]
    T.to_csv(OUT / "ccl4_tiles.csv")
    S = T.groupby("slide").sum()
    P = S.drop(columns="tissue").div(S.tissue, axis=0) * 100
    P.insert(0, "tiles", T.groupby("slide").size())
    P.to_csv(OUT / "ccl4_slides.csv")
    print(P.describe().round(3).to_string())


if __name__ == "__main__":
    {"fields": fields, "ccl4": ccl4}[sys.argv[1]]()
