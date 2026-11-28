"""Fig. 5 -- the whole-slide census: every tissue tile measured, not a sample.

Data: the viewer artifacts written by `mashpath.viewer.precompute` with the
U-Net fold that held out batch 2025-08-25 (outputs/viewer/<slide>/tiles.csv,
mask/l0/*.png, meta.json), and the slide's own DeepZoom pyramid exported to
share/viewer_site/<slide>/slide_files. For this checkpoint all three slides are
out of training: R22-354 is the reserved diet batch (never trained on, by any
fold) and R25-264 belongs to the 2025-08-25 batch the fold held out.

Nothing is re-inferred here; the masks and per-tile numbers are the census.

    .venv/bin/python figures/paper/make_fig5_wholeslide.py
"""
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
from style import *  # noqa: E402,F401

VIEW = ROOT / "outputs/viewer"
SITE = ROOT / "share/viewer_site"
MPP = 0.4953
THUMB_DS = 32
SLIDES = [  # census dir, site dir, column head, colour for panel D
    ("R22-354_3_WT-CHOW3", "R22-354_3_WT-CHOW3", "R22-354, chow diet", GREY),
    ("R22-354_23_ACLY656 NASH4", "R22-354_23_ACLY656-NASH4", "R22-354, NASH diet", ORANGE),
    ("R25-264-1", "R25-264-1", "R25-264-1, MASH model", BLUE),
]
SEQ = ["#ffffff", "#eef4fc", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
CMAP = LinearSegmentedColormap.from_list("seq_blue", SEQ[1:])
CMAP.set_bad((1, 1, 1, 0))
NORM = PowerNorm(gamma=0.5, vmin=0, vmax=32)


def max_level(w, h):
    return max(1, math.ceil(math.log2(max(w, h))))


def dzi_region(site_dir, w, h, ds, x0=0, y0=0, rw=None, rh=None):
    """Read a level-0 rectangle from the exported DZI at downsample `ds` (power of 2)."""
    L = max_level(w, h) - int(round(math.log2(ds)))
    lw, lh = math.ceil(w / ds), math.ceil(h / ds)
    rw = lw if rw is None else rw // ds
    rh = lh if rh is None else rh // ds
    x0 //= ds; y0 //= ds
    out = np.full((rh, rw, 3), 255, np.uint8)
    d = SITE / site_dir / "slide_files" / str(L)
    for ty in range(y0 // 512, (y0 + rh - 1) // 512 + 1):
        for tx in range(x0 // 512, (x0 + rw - 1) // 512 + 1):
            p = d / f"{tx}_{ty}.jpg"
            if not p.exists():
                continue
            t = np.asarray(Image.open(p).convert("RGB"))
            gx, gy = tx * 512, ty * 512
            sx0, sy0 = max(x0, gx), max(y0, gy)
            sx1, sy1 = min(x0 + rw, gx + t.shape[1]), min(y0 + rh, gy + t.shape[0])
            if sx1 <= sx0 or sy1 <= sy0:
                continue
            out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = t[sy0 - gy:sy1 - gy, sx0 - gx:sx1 - gx]
    return out


def whiten(thumb):
    """Scanner background (bright, unsaturated) -> pure white."""
    hsv = cv2.cvtColor(thumb, cv2.COLOR_RGB2HSV)
    bg = (hsv[..., 2] > 215) & (hsv[..., 1] < 22)
    bg = cv2.morphologyEx(bg.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    out = thumb.copy(); out[bg] = 255
    return out


def window(ax, tiles, ds, half_w, half_h):
    """Same physical window on every slide, centred on its tissue."""
    cx = (tiles.tile_x.min() + tiles.tile_x.max() + 512) / 2 / ds
    cy = (tiles.tile_y.min() + tiles.tile_y.max() + 512) / 2 / ds
    ax.set_xlim(cx - half_w, cx + half_w); ax.set_ylim(cy + half_h, cy - half_h)


def heat(tiles, w, h, ds):
    a = np.full((math.ceil(h / ds), math.ceil(w / ds)), np.nan)
    s = 512 // ds
    for r in tiles.itertuples():
        a[r.tile_y // ds:r.tile_y // ds + s, r.tile_x // ds:r.tile_x // ds + s] = r.fat_fraction * 100
    return a


def pick_tile(tiles, census):
    """A full-tissue tile whose fat is closest to the slide's census value."""
    t = tiles[tiles.tissue_fraction >= 0.97].copy()
    t["d"] = (t.fat_fraction * 100 - census).abs()
    return t.sort_values("d").iloc[0]


def inset(name, site_dir, w, h, r):
    rgb = dzi_region(site_dir, w, h, 2, int(r.tile_x), int(r.tile_y), 512, 512)
    mp = VIEW / name / "mask/l0" / f"{int(r.tile_x):06d}_{int(r.tile_y):06d}.png"
    m = np.asarray(Image.open(mp)) > 127 if mp.exists() else np.zeros((512, 512), bool)
    m2 = cv2.resize(m.astype(np.uint8), (256, 256), interpolation=cv2.INTER_NEAREST).astype(bool)
    up = 3  # draw outlines on a 3x upsampled copy so they stay thin in print
    big = cv2.resize(rgb, (256 * up, 256 * up), interpolation=cv2.INTER_LANCZOS4)
    mb = cv2.resize(m2.astype(np.uint8), (256 * up, 256 * up), interpolation=cv2.INTER_NEAREST)
    col = np.array([0x22, 0xb0, 0x4b], float)
    out = big.astype(float)
    out[mb > 0] = out[mb > 0] * 0.75 + col * 0.25
    out = out.astype(np.uint8)
    cs, _ = cv2.findContours(mb, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, cs, -1, tuple(int(c) for c in col), 2)
    return out, m.mean() * 100


def sampling(tiles, ns, draws=4000, seed=0):
    rng = np.random.default_rng(seed)
    f, t = tiles.fat_px.to_numpy(float), tiles.tissue_px.to_numpy(float)
    census = f.sum() / t.sum() * 100
    rows = []
    for n in ns:
        idx = np.array([rng.choice(len(f), n, replace=False) for _ in range(draws)])
        est = f[idx].sum(1) / t[idx].sum(1) * 100
        lo, hi = np.percentile(est - census, [2.5, 97.5])
        rows.append((n, lo, hi))
    return census, pd.DataFrame(rows, columns=["n", "lo", "hi"])


def main():
    W = DOUBLE
    FH = 6.35
    fig = plt.figure(figsize=(W, FH))
    colw = 0.305
    xs = [0.035, 0.035 + colw + 0.012, 0.035 + 2 * (colw + 0.012)]
    rowA = (0.645, 0.325)     # (bottom, height) in figure fractions
    rowB = (0.30, 0.325)
    # common half-window (thumbnail px): the largest tissue extent over the three slides
    ext = []
    for name, *_ in SLIDES:
        t = pd.read_csv(VIEW / name / "tiles.csv")
        ext.append(((t.tile_x.max() - t.tile_x.min() + 512) / THUMB_DS,
                    (t.tile_y.max() - t.tile_y.min() + 512) / THUMB_DS))
    half_h = max(e[1] for e in ext) / 2 * 1.04
    half_w = max(max(e[0] for e in ext) / 2 * 1.04, half_h * (colw * W) / (rowA[1] * FH))
    half_h = half_w * (rowA[1] * FH) / (colw * W)
    data = []
    for k, (name, site, head, col) in enumerate(SLIDES):
        meta = json.load(open(VIEW / name / "meta.json"))
        tiles = pd.read_csv(VIEW / name / "tiles.csv")
        w, h = meta["width"], meta["height"]
        census = tiles.fat_px.sum() / tiles.tissue_px.sum() * 100
        thumb = whiten(dzi_region(site, w, h, THUMB_DS))
        hm = heat(tiles, w, h, THUMB_DS)
        r = pick_tile(tiles, census)
        data.append((name, site, head, col, meta, tiles, census, r))

        axA = fig.add_axes([xs[k], rowA[0], colw, rowA[1]])
        axA.imshow(thumb, interpolation="lanczos")
        window(axA, tiles, THUMB_DS, half_w, half_h)
        axA.set_axis_off()
        axA.set_title(head, loc="center", fontsize=7, pad=2)
        axA.add_patch(Rectangle((r.tile_x / THUMB_DS, r.tile_y / THUMB_DS), 16, 16,
                                fill=False, ec=INK, lw=0.8))
        if k == 0:
            # 2 mm scale bar on the thumbnail
            L = 2000 / MPP / THUMB_DS
            (x0w, x1w), (y1w, y0w) = axA.get_xlim(), axA.get_ylim()
            x1 = x1w - (x1w - x0w) * 0.03; y = y1w - (y1w - y0w) * 0.04
            axA.plot([x1 - L, x1], [y, y], color=INK, lw=2, solid_capstyle="butt")
            axA.text(x1 - L / 2, y - (y1w - y0w) * 0.02, "2 mm", ha="center", va="bottom", fontsize=6)

        axB = fig.add_axes([xs[k], rowB[0], colw, rowB[1]])
        grey = (0.85 * 255 + 0.15 * thumb.mean(2, keepdims=True).repeat(3, 2)).astype(np.uint8)
        axB.imshow(grey, interpolation="lanczos")
        im = axB.imshow(hm, cmap=CMAP, norm=NORM, interpolation="nearest")
        window(axB, tiles, THUMB_DS, half_w, half_h)
        axB.set_axis_off()
        axB.text(0.5, -0.01, f"census {census:.2f}% of {len(tiles):,} tissue tiles",
                 transform=axB.transAxes, ha="center", va="top", fontsize=6.5, color=INK)
        print(f"{name}: census {census:.4f}% tiles {len(tiles)} pick x{r.tile_x} y{r.tile_y} "
              f"tile fat {r.fat_fraction*100:.2f}%")

    fig_letter(fig, "A", 0.0, rowA[0] + rowA[1] + 0.03)
    fig_letter(fig, "B", 0.0, rowB[0] + rowB[1] + 0.005)
    cax = fig.add_axes([0.975, rowB[0] + 0.05, 0.010, rowB[1] - 0.10])
    cb = fig.colorbar(im, cax=cax, ticks=[0, 1, 5, 10, 20, 30])
    cb.ax.tick_params(labelsize=6, length=2, width=0.5)
    cb.outline.set_linewidth(0.5)
    cb.set_label("macro fat, % of tile area (sqrt scale)", fontsize=6.5, labelpad=2)

    # C: one native field per slide (DZI at 2x down, ~1 µm/px), U-Net mask outlined
    cw = 0.142
    for k, (name, site, head, col, meta, tiles, census, r) in enumerate(data):
        img, pct = inset(name, site, meta["width"], meta["height"], r)
        ax = fig.add_axes([0.035 + k * (cw + 0.008), 0.035, cw, cw * W / FH])
        ax.imshow(img, interpolation="lanczos")
        image_axes(ax)
        ax.set_title(f"{head.split(',')[1].strip()}: {pct:.2f}%" if pct < 1 else f"{head.split(',')[1].strip()}: {pct:.1f}%", loc="center", fontsize=6.5, pad=2)
        if k == 0:
            n = img.shape[0]
            L = 50 / (MPP * 2) * (n / 256)
            ax.add_patch(Rectangle((n * 0.95 - L - n * 0.03, n * 0.80), L + n * 0.06, n * 0.17,
                                   fc="white", ec="none", alpha=0.85))
            ax.plot([n * 0.95 - L, n * 0.95], [n * 0.93] * 2, color="black", lw=2, solid_capstyle="butt")
            ax.text(n * 0.95 - L / 2, n * 0.90, "50 µm", ha="center", va="bottom", fontsize=5.5)
    fig_letter(fig, "C", 0.0, 0.035 + cw * W / FH + 0.04)

    # D: what a random sample of tiles would have reported instead of the census
    ax = fig.add_axes([0.575, 0.085, 0.40, 0.155])
    ns = [25, 60, 100, 150, 300, 600]
    for j, (name, site, head, col, meta, tiles, census, r) in enumerate(data):
        _, s = sampling(tiles, ns)
        off = (j - 1) * 0.045
        x = np.log10(s.n) + off
        ax.vlines(x, s.lo, s.hi, color=col, lw=1.6)
        ax.plot(x, (s.lo + s.hi) / 2, "o", ms=2.5, color=col)
        ax.plot([], [], color=col, lw=1.6, label=head.replace(", MASH model", ""))
        print(f"  sampling {name}: " + ", ".join(f"n={a} [{b:+.2f},{c:+.2f}]" for a, b, c in s.itertuples(index=False)))
    ax.axhline(0, color=INK2, lw=0.6)
    ax.set_xticks(np.log10(ns))
    ax.set_xticklabels([{60: "60\nsurvey", 150: "150\nexport"}.get(n, str(n)) for n in ns])
    ax.set_xlim(np.log10(ns[0]) - 0.12, np.log10(ns[-1]) + 0.1)
    ax.legend(loc="upper right", fontsize=6, handlelength=1.0, borderaxespad=0.1)
    ax.set_xlabel("random tissue tiles sampled per slide", labelpad=1)
    ax.set_ylabel("sample − census, pp\n(95% of 4,000 draws)")
    ax.grid(axis="y")
    ax.set_ylim(-2.4, 3.2)
    letter(ax, "D", x=-0.16, y=1.0)
    save(fig, "fig5_wholeslide", dpi=600)


if __name__ == "__main__":
    main()
