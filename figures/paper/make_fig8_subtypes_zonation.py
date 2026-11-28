"""Fig. 8 -- large- and small-droplet macrosteatosis, and where each sits in the lobule.

Data: the Fir subtype survey (outputs/subtypes/subtype_9batches_base.{csv,npz},
150 seeded tiles per slide, configs tuned + vessel + zonation), the per-slide
table outputs/subtypes/per_slide_base.csv and tables_base.json written by
outputs/subtypes/analyze.py. Analysis set as in docs/STEATOSIS_SUBTYPES.md §3:
2025-07-09 batch excluded (lung beside liver), >= 1% macro fat and a zone map,
151 slides in 7 batches. Example fields are re-detected here with the same
detector and config from outputs/dataset_v4_local tiles.

    .venv/bin/python figures/paper/make_fig8_subtypes_zonation.py
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
from skimage.measure import label, regionprops

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT))
from style import *  # noqa: E402,F401
from mashpath.config import MashConfig  # noqa: E402
from mashpath.features.steatosis.detect import extract_components, build_result  # noqa: E402
from mashpath.features.steatosis.subtype import load_survey, profile, subtype_rows  # noqa: E402

SUB = ROOT / "outputs/subtypes"
MPP = 0.4953
CUT = 12.0
DATE = {"2025-03-07 Jaya": "2025-03-07", "2025-03-28 Celina (R22-354)": "2025-03-28\n(R22-354)",
        "2025-04-29": "2025-04-29", "2025-08-25 (incl. R25-264 MASH)": "2025-08-25\n(R25-264)",
        "2025-09-24": "2025-09-24", "2025-11-14": "2025-11-14", "P273 Christina": "2026-02-13"}
EXAMPLES = [  # (slide, x, y, head) -- same tiles as figures/subtypes_examples.png
    ("R25-264-14", 39424, 20992, "Ld-dominant (MASH)"),
    ("R26-041-22", 4096, 14848, "Sd-rich (2026-02-13 batch)"),
    ("R26-122-17_HE_101", 17920, 28672, "CCl$_4$: glycogen-type clearing"),
]


def example(slide, x, y, cfg):
    p = ROOT / "outputs/dataset_v4_local/images" / f"{slide}__tile_x{x:06d}_y{y:06d}.png"
    rgb = np.asarray(Image.open(p).convert("RGB"))
    res = build_result(extract_components(rgb, np.ones(rgb.shape[:2], bool), cfg.fat, MPP ** 2), cfg.fat)
    lab = label(res.macro_mask)
    crop = slice(128, 384)
    up = 3
    big = cv2.resize(rgb[crop, crop], (256 * up, 256 * up), interpolation=cv2.INTER_LANCZOS4)
    ov = big.copy()
    n_ld = n_sd = 0
    a_ld = a_sd = 0.0
    for r in regionprops(lab):
        dia = r.equivalent_diameter_area * MPP
        is_ld = dia >= CUT
        m = (lab == r.label)[crop, crop].astype(np.uint8)
        if m.sum() == 0:
            continue
        mb = cv2.resize(m, (256 * up, 256 * up), interpolation=cv2.INTER_NEAREST)
        cs, _ = cv2.findContours(mb, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        col = (0x2a, 0x78, 0xd6) if is_ld else (0xeb, 0x68, 0x34)
        cv2.drawContours(ov, cs, -1, col, 5)
        if is_ld:
            n_ld += 1; a_ld += r.area
        else:
            n_sd += 1; a_sd += r.area
    share = a_sd / (a_ld + a_sd) if a_ld + a_sd else np.nan
    return big, ov, n_ld, n_sd, share


def main():
    T = json.load(open(SUB / "tables_base.json"))
    P = pd.read_csv(SUB / "per_slide_base.csv")
    df, A = load_survey(SUB / "subtype_9batches_base")
    assert len(P) == T["n_slides"] == 151
    idx = [int(np.flatnonzero(df.slide.to_numpy() == s)[0]) for s in P.slide]
    L, S = subtype_rows(CUT)

    def rel(which, rows):
        out = []
        for i in idx:
            p = profile(A[f"{which}_area"][i], A[f"{which}_tissue"][i], rows)
            m = np.nanmean(p)
            out.append(p / m if m > 0 else p * np.nan)
        return np.array(out)

    W, H = DOUBLE, 5.0
    fig = plt.figure(figsize=(W, H))

    # ---- A: example fields, raw over outlined ---------------------------------
    cfg = MashConfig.from_yaml([ROOT / "configs/tuned.yaml", ROOT / "configs/vessel.yaml"])
    s_in = 1.13
    x0_in, y_top_in, g = 0.22, 0.25, 0.04
    for j, (slide, x, y, head) in enumerate(EXAMPLES):
        raw, ov, nl, ns, sh = example(slide, x, y, cfg)
        for r_, im in enumerate((raw, ov)):
            ax = fig.add_axes([(x0_in + j * (s_in + g)) / W,
                               1 - (y_top_in + (r_ + 1) * s_in + r_ * g) / H, s_in / W, s_in / H])
            ax.imshow(im, interpolation="lanczos")
            image_axes(ax)
            if r_ == 0:
                ax.set_title(head, loc="center", fontsize=6.5, pad=2)
            if j == 0 and r_ == 1:
                n = im.shape[0]
                Lb = 20 / MPP * (n / 256)
                from matplotlib.patches import Rectangle
                ax.add_patch(Rectangle((n * 0.95 - Lb - n * 0.03, n * 0.80), Lb + n * 0.06, n * 0.17,
                                       fc="white", ec="none", alpha=0.85))
                ax.plot([n * 0.95 - Lb, n * 0.95], [n * 0.93] * 2, color="black", lw=2, solid_capstyle="butt")
                ax.text(n * 0.95 - Lb / 2, n * 0.90, "20 µm", ha="center", va="bottom", fontsize=5.5)
            if j == 0:
                ax.set_ylabel("H&E" if r_ == 0 else "macro droplets", fontsize=6.5)
        print(f"example {slide}: Ld {nl}, Sd {ns}, Sd share of macro area in crop {sh}")
    fig_letter(fig, "A", 0.0, 1 - 0.02 / H)
    ly = 1 - (y_top_in + 2 * s_in + g + 0.13) / H
    from matplotlib.lines import Line2D
    fig.legend([Line2D([], [], color=BLUE, lw=1.6), Line2D([], [], color=ORANGE, lw=1.6)],
               ["Ld-MaS outline (≥ 12 µm across)", "Sd-MaS outline (7–12 µm)"],
               loc="center left", bbox_to_anchor=(x0_in / W - 0.01, ly), ncol=2, fontsize=6.5,
               handlelength=1.4, columnspacing=1.5, borderaxespad=0)

    # ---- B: zonal profiles, real map and rotated null --------------------------
    x = np.arange(10)
    bx = (x0_in + 3 * s_in + 2 * g + 0.55) / W
    bw = (W - 0.08) / W - bx
    for k, (which, ttl) in enumerate((("real", "zone map"), ("null", "zone map rotated 180° (null)"))):
        ax = fig.add_axes([bx, 1 - (y_top_in + (k + 1) * 1.0 + k * 0.32) / H + 0.0, bw, 1.0 / H])
        ax.axvspan(1.5, 4.5, color="#eef4fc", zorder=0, lw=0)
        ax.axvspan(4.5, 7.5, color="#fdf0ea", zorder=0, lw=0)
        ax.axhline(1, color=LIGHT, lw=0.8, zorder=1)
        for rows, col, name in ((L, BLUE, "Ld-MaS"), (S, ORANGE, "Sd-MaS")):
            pr = rel(which, rows)
            med = np.nanmedian(pr, 0); lo, hi = np.nanpercentile(pr, [25, 75], 0)
            ax.fill_between(x, lo, hi, color=col, alpha=0.13, lw=0)
            ax.plot(x, med, color=col, lw=1.2, marker="o", ms=2.8, label=name)
            if which == "real":
                print(name, "median profile", np.round(med, 2).tolist())
        ax.set_ylim(0, 1.6); ax.set_yticks([0, 0.5, 1, 1.5])
        ax.set_xlim(-0.4, 9.4); ax.set_xticks(x)
        ax.set_title(ttl, fontsize=6.5, pad=2)
        if k == 0:
            ax.text(3, 1.47, "portal core", ha="center", fontsize=5.8, color=INK2)
            ax.text(6, 1.47, "central core", ha="center", fontsize=5.8, color=INK2)
            ax.set_xticklabels([])
            ax.legend(loc="lower center", ncol=2, fontsize=6, borderaxespad=0.2)
            letter(ax, "B", x=-0.13, y=1.05)
        else:
            ax.set_xticklabels(["0\nportal"] + [str(i) for i in range(1, 9)] + ["9\ncentral"])
            ax.set_xlabel("porto-central axis bin", labelpad=1)
        ax.set_ylabel("fat density ÷\nslide mean", fontsize=6.5)

    # ---- C: Ld share of macro area per slide, by batch --------------------------
    order = sorted(P.batch.unique(), key=lambda b: DATE[b].replace("\n", " "))
    rng = np.random.default_rng(0)
    axC = fig.add_axes([0.07, 0.135, 0.40, 0.215])
    for k, b in enumerate(order):
        v = P.loc[P.batch == b, "ld_share"].to_numpy() * 100
        axC.scatter(k + rng.uniform(-0.17, 0.17, len(v)), v, s=7, color=BLUE, alpha=0.55, lw=0)
        axC.plot([k - 0.25, k + 0.25], [np.median(v)] * 2, color=INK, lw=1.2)
    med_all = P.ld_share.median() * 100
    axC.axhline(med_all, color=LIGHT, lw=0.8, zorder=0)
    axC.set_xticks(range(len(order)))
    axC.set_xticklabels([DATE[b].split("\n")[0] for b in order], fontsize=5.8, rotation=30, ha="right",
                        rotation_mode="anchor")
    axC.set_ylim(14, 100); axC.set_yticks([20, 40, 60, 80, 100]); axC.set_ylabel("Ld-MaS share of\nmacro fat area, %")
    axC.set_xlabel("staining batch", labelpad=1)
    for k, b in enumerate(order):
        axC.text(k, 16, f"n={int((P.batch == b).sum())}", ha="center", fontsize=5.5, color=INK2)
    axC.text(-0.45, 98, f"grey line: median of all 151 slides, {med_all:.0f}%", ha="left",
             va="top", fontsize=5.8, color=INK2)
    letter(axC, "C", x=-0.13, y=1.02)

    # ---- D: core ratio per slide, Ld vs Sd, by batch ----------------------------
    axD = fig.add_axes([0.58, 0.135, 0.40, 0.215])
    for k, b in enumerate(order):
        gb = P[P.batch == b]
        for off, col, key in ((-0.17, BLUE, "real_ld"), (0.17, ORANGE, "real_sd")):
            v = gb[key].clip(0.4, 2.5).to_numpy()
            axD.scatter(np.full(len(v), k + off) + rng.uniform(-0.06, 0.06, len(v)), v, s=5,
                        color=col, alpha=0.45, lw=0)
            axD.plot([k + off - 0.13, k + off + 0.13], [gb[key].median()] * 2, color=col, lw=1.4)
    axD.axhline(1, color=INK2, lw=0.6, zorder=0)
    axD.set_yscale("log"); axD.set_ylim(0.4, 2.6)
    axD.set_yticks([0.5, 0.7, 1, 1.4, 2]); axD.set_yticklabels(["0.5", "0.7", "1", "1.4", "2"])
    axD.minorticks_off()
    axD.set_xticks(range(len(order)))
    axD.set_xticklabels([DATE[b].split("\n")[0] for b in order], fontsize=5.8, rotation=30, ha="right",
                        rotation_mode="anchor")
    axD.set_ylabel("core ratio, central ÷\nportal (log)")
    axD.set_xlabel("staining batch", labelpad=1)
    tt = T["tests"]
    axD.text(0.0, 2.45, f"median Ld {tt['real_ld']['median']:.2f}, Sd {tt['real_sd']['median']:.2f}; "
             f"null map Ld {tt['null_ld']['median']:.2f}, Sd {tt['null_sd']['median']:.2f}",
             fontsize=5.8, color=INK2, va="top")
    axD.scatter([], [], s=10, color=BLUE, label="Ld-MaS"); axD.scatter([], [], s=10, color=ORANGE, label="Sd-MaS")
    axD.legend(loc="lower right", ncol=2, fontsize=6, borderaxespad=0.1, handletextpad=0.2)
    letter(axD, "D", x=-0.13, y=1.02)
    print("tests", {k: tt[k] for k in ("real_ld", "real_sd", "null_ld", "null_sd", "diff", "null_diff")})
    print("ld_share median", med_all, "p10/p90", np.percentile(P.ld_share * 100, [10, 90]))
    save(fig, "fig8_subtypes_zonation", dpi=600)


if __name__ == "__main__":
    main()
