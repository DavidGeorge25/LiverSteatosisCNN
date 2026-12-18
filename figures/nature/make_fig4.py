"""Figure 4: steatosis across mouse models, whole-slide measurement.

  a  one slide per group (nearest the group median): fat map of the whole section
     at a common scale, and one H&E field with the fat found by the U-Net outlined
  b  fat per slide, every slide
  c  how much of each liver lies above a given local fat level
  d  two MASH slides with the same whole-slide fat and different distributions

Whole-slide values: outputs/viewer_final/<slide>/tiles.csv (final U-Net, trained on
every staining batch except the chow / NASH-diet one), without the fields flagged as
non-liver in outputs/hitl/nonliver/wholeslide. The whole-slide masks are not on this
machine, so the outlines in a are predicted here by the round-2 U-Net that had not
seen the slide's staining batch. Run `fields` once, then the figure:

    .venv-metal/bin/python figures/nature/make_fig4.py fields
    .venv/bin/python figures/nature/make_fig4.py
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CENSUS, NONLIVER = ROOT / "outputs/viewer_final", ROOT / "outputs/hitl/nonliver/wholeslide"
DATA = ROOT / "outputs/fig_nature"
MASKS = DATA / "fig4_masks"
TILE_MM = 512 * 0.4953 / 1000

GROUPS = ["Chow", "NASH diet", "CCl4", "MASH"]
# field shown for each representative slide: exported at full resolution, >= 95% tissue,
# fat within 0.1 percentage points of its slide; network = staining batch it never saw
CCL4_OUT, MASH_OUT = "2026-04-20_CCl4_HE", "2025-08-25HE"
FIELD = {"Chow": ("dataset_v4_local_reserved", 19456, 8704, CCL4_OUT),
         "NASH diet": ("dataset_v4_local_reserved", 15872, 15360, CCL4_OUT),
         "CCl4": ("dataset_v4_local", 20992, 10240, CCL4_OUT),
         "MASH": ("dataset_v4_local", 35328, 14336, MASH_OUT)}
SAME_FAT = ["R25-264-17", "R25-264-19"]


def slide_group(slide, batch):
    """Group from what the slide name or its folder states; None where no key exists."""
    if "CHOW" in slide.upper():
        return "Chow"
    if "NASH" in slide.upper():
        return "NASH diet"
    if "CCl4" in batch:
        return "CCl4"
    return "MASH" if slide.startswith("R25-264-") else None


def load_slide(slide):
    """(meta, tiles) of one fully measured slide, non-liver fields removed."""
    meta = json.loads((CENSUS / slide / "meta.json").read_text())
    assert meta["coverage"] == "complete" and meta["tile_size"] == 512 and meta["mpp"] == 0.4953, slide
    t = pd.read_csv(CENSUS / slide / "tiles.csv")
    f = pd.read_csv(NONLIVER / slide / "nonliver_tiles.csv", usecols=["tile_x", "tile_y", "flagged"])
    t = t.merge(f, on=["tile_x", "tile_y"], how="left", validate="1:1")
    t = t[~t.flagged.eq(True)].reset_index(drop=True)
    t["fat"] = 100 * t.fat_px / t.tissue_px
    return meta, t


def slide_fat(t):
    return 100 * t.fat_px.sum() / t.tissue_px.sum()


def fat_grid(t, value="fat"):
    """Tile values on the slide's 512 px grid, cropped to the section."""
    x, y = (t.tile_x // 512).to_numpy(), (t.tile_y // 512).to_numpy()
    g = np.full((y.max() - y.min() + 1, x.max() - x.min() + 1), np.nan)
    g[y - y.min(), x - x.min()] = t[value]
    return g, x.min(), y.min()


def representative(d):
    """Slide nearest the group median (for an even n, the upper of the middle two)."""
    return d.sort_values("fat").iloc[len(d) // 2]


def load_named():
    rows, tiles = [], {}
    for p in sorted(CENSUS.glob("*/meta.json")):
        s = p.parent.name
        g = slide_group(s, Path(json.loads(p.read_text())["slide_path"]).parent.name)
        if g:
            _, t = load_slide(s)
            tiles[s] = t
            rows.append(dict(slide=s, group=g, fat=slide_fat(t), fields=len(t), tissue_mm2=t.tissue_px.sum() * 0.4953**2 / 1e6))
    S = pd.DataFrame(rows)
    assert S.group.value_counts().to_dict() == {"MASH": 40, "CCl4": 37, "Chow": 4, "NASH diet": 4}
    return S, tiles


def field_paths(slide, g):
    d, x, y, _ = FIELD[g]
    n = f"{slide}__tile_x{x:06d}_y{y:06d}.png"
    return ROOT / "outputs" / d / "images" / n, ROOT / "outputs" / d / "tissue" / n, MASKS / f"{g.replace(' ', '_')}.png"


def predict_fields():
    sys.path.insert(0, str(ROOT))
    import tensorflow as tf
    from mashpath.hitl.floorcal import _areas, _predict
    S, tiles = load_named()
    MASKS.mkdir(exist_ok=True)
    for g in GROUPS:
        r = representative(S[S.group == g])
        img, tis, out = field_paths(r.slide, g)
        model = tf.keras.models.load_model(ROOT / "outputs/unet/r8_corr_s0" / FIELD[g][3] / "best.keras", compile=False)
        x = cv2.cvtColor(cv2.imread(str(img)), cv2.COLOR_BGR2RGB)
        lab, area = _areas(np.asarray(_predict([model], x[None].astype("float32") / 255))[0].squeeze() >= 0.5)
        keep = area >= 150
        keep[0] = False
        tissue = cv2.imread(str(tis), 0) > 127
        m = keep[lab] & tissue
        cv2.imwrite(str(out), m.astype("uint8") * 255)
        t = tiles[r.slide]
        c = t[(t.tile_x == FIELD[g][1]) & (t.tile_y == FIELD[g][2])].iloc[0]
        print(f"{g}: {r.slide} slide {r.fat:.2f}%, field {c.fat:.2f}% (whole-slide U-Net), {100 * m.sum() / tissue.sum():.2f}% (outlined)")


if sys.argv[1:] == ["fields"]:
    predict_fields()
    sys.exit()

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nstyle as ns  # noqa: E402
from nstyle import MM, axes_mm, image_axes, panel, save  # noqa: E402

COLOR = {"Chow": ns.CHOW, "NASH diet": ns.NASH, "CCl4": ns.CCL4, "MASH": ns.MASH}
LABEL = {"CCl4": "CCl$_4$"}
STYLE = {"Chow": (0, (2.2, 1)), "NASH diet": (0, (2.2, 1)), "CCl4": "-", "MASH": "-"}  # dashed: the diet experiment
FATMAP = LinearSegmentedColormap.from_list("fat", ["#eef4f9", "#9dbfdc", ns.UNET, "#0d2b47"])  # as in Fig. 1


def swarm(v, width, dy):
    """Horizontal offsets that keep points of similar height apart (dy in data units of v)."""
    x, o = np.zeros(len(v)), np.argsort(v)
    done = []
    for i in o:
        near = [x[j] for j in done if abs(v[j] - v[i]) < dy]
        k = 0
        while True:
            c = ((k + 1) // 2) * width * (1 if k % 2 else -1)
            if all(abs(c - n) > width * 0.99 for n in near):
                break
            k += 1
        x[i] = c
        done.append(i)
    return x


def section_map(fig, t, x, y, w, h, scale, vmax, center=True):
    """Fat map at `scale` printed mm per tissue mm, with the section outline."""
    ax = axes_mm(fig, x, y, w, h)
    g, x0, y0 = fat_grid(t)
    H, W = g.shape
    ax.imshow(np.ma.masked_invalid(g), cmap=FATMAP, vmin=0, vmax=vmax, interpolation="none", extent=(0, W, H, 0))
    k = 12
    solid = np.pad(np.isfinite(g), 1).repeat(k, 0).repeat(k, 1).astype(float)
    ax.contour((np.arange(solid.shape[1]) + 0.5) / k - 1, (np.arange(solid.shape[0]) + 0.5) / k - 1, solid, [0.5],
               colors=[ns.MID], linewidths=0.4)
    s = TILE_MM * scale                                  # printed mm per tile
    cx = W / 2 if center else w / s / 2
    ax.set_xlim(cx - w / s / 2, cx + w / s / 2)
    ax.set_ylim(H / 2 + h / s / 2, H / 2 - h / s / 2)
    image_axes(ax)
    return ax, x0, y0


def bar_mm(ax, mm, x, y, color=ns.INK):
    """Scale bar of `mm` tissue mm, x, y in axes fraction."""
    (a, b), (c, d) = ax.get_xlim(), ax.get_ylim()
    X, Y = a + x * (b - a), c + y * (d - c)
    ax.plot([X, X + mm / TILE_MM], [Y, Y], color=color, lw=1.5, solid_capstyle="butt")


def colorbar(fig, x, y, w, h, vmax, ticks, label):
    cax = axes_mm(fig, x, y, w, h)
    cb = fig.colorbar(plt.cm.ScalarMappable(Normalize(0, vmax), FATMAP), cax=cax, ticks=ticks)
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(length=1.5, pad=1)
    fig.text((x + 5.1) * MM / fig.get_figwidth(), 1 - (y - 1) * MM / fig.get_figheight(), label, ha="right", va="bottom", fontsize=6)


def main():
    S, tiles = load_named()
    S.to_csv(DATA / "source_fig4_b.csv", index=False)
    fig = plt.figure(figsize=(183 * MM, 149 * MM))

    # a ------------------------------------------------------------------
    C, G = 41, 4
    X = [i * (C + G) for i in range(4)]
    y_map, h_map, y_he = 8, 32, 42
    scale = C / 17.0
    panel(fig, "a", 0, 0)
    src = []
    for g, x in zip(GROUPS, X):
        r = representative(S[S.group == g])
        t = tiles[r.slide]
        fig.text((x + C / 2) / 183, 1 - 2.2 / 149, LABEL.get(g, g), ha="center", va="center", fontsize=7)
        fig.text((x + C / 2) / 183, 1 - 5.6 / 149, f"{r.fat:.1f}% steatosis", ha="center", va="center", fontsize=6, color=ns.MID)
        ax, x0, y0 = section_map(fig, t, x, y_map, C, h_map, scale, 30)
        fx, fy = FIELD[g][1] / 512 - x0 + 0.5, FIELD[g][2] / 512 - y0 + 0.5
        ax.plot(fx, fy, "s", ms=3.6, mfc="none", mec=ns.INK, mew=0.7)
        if g == "Chow":
            bar_mm(ax, 2, 0.0, 0.03)
        ip, _, mp = field_paths(r.slide, g)
        img, m = cv2.cvtColor(cv2.imread(str(ip)), cv2.COLOR_BGR2RGB), cv2.imread(str(mp), 0)
        ax = axes_mm(fig, x, y_he, C, C)
        ax.imshow(img, interpolation="lanczos")
        big = cv2.resize(m, None, fx=4, fy=4, interpolation=cv2.INTER_LINEAR)
        for c in cv2.findContours((big > 127).astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
            c = np.vstack([c[:, 0], c[:1, 0]]) / 4 - 0.375
            c[((c < 0.5) | (c > 510.5)).any(1)] = np.nan  # no line along the edge of the field
            ax.plot(*c.T, color="#00d5ff", lw=0.6)
        ax.set_xlim(-0.5, 511.5)
        ax.set_ylim(511.5, -0.5)
        image_axes(ax)
        if g == "Chow":
            ax.plot([20, 20 + 50 / 0.4953], [492, 492], color="white", lw=1.5, solid_capstyle="butt")
        src.append(t.assign(group=g, slide=r.slide)[["group", "slide", "tile_x", "tile_y", "tissue_px", "fat_px", "fat"]])
    pd.concat(src).to_csv(DATA / "source_fig4_a.csv", index=False)
    colorbar(fig, 177.5, y_map + 4, 1.6, h_map - 8, 30, [0, 10, 20, 30], "Steatosis\narea (%)")

    # b ------------------------------------------------------------------
    y3, h3 = 92, 50
    panel(fig, "b", 0, 87)
    ax = axes_mm(fig, 9, y3, 47, h3)
    for i, g in enumerate(GROUPS):
        v = S[S.group == g].fat.to_numpy()
        ax.scatter(i + swarm(np.log10(v), 0.078, 0.05), v, s=4.5, color=COLOR[g], lw=0, zorder=3)
        ax.plot([i - 0.36, i + 0.36], [np.median(v)] * 2, color=ns.INK, lw=1, zorder=4)
    ax.set(yscale="log", ylim=(0.03, 40), xlim=(-0.6, 3.6), ylabel="Steatosis area per slide (% of tissue)")
    ax.set_yticks([0.1, 1, 10], ["0.1", "1", "10"])
    ax.set_xticks(range(4), [f"{LABEL.get(g, g)}\n$n$ = {(S.group == g).sum()}" for g in GROUPS])
    ax.tick_params(axis="x", length=0)

    # c ------------------------------------------------------------------
    panel(fig, "c", 63, 87)
    ax = axes_mm(fig, 73, y3, 47, h3)
    q = np.logspace(-1, np.log10(50), 200)
    rows = []
    for g in ["CCl4", "Chow", "MASH", "NASH diet"]:
        E = []
        for s in S[S.group == g].slide:
            t = tiles[s]
            o = np.argsort(t.fat.to_numpy())
            v, w = t.fat.to_numpy()[o], np.cumsum(t.tissue_px.to_numpy()[o]) / t.tissue_px.sum()
            e = 100 * (1 - np.concatenate([[0], w])[np.searchsorted(v, q, side="right")])
            E.append(e)
            ax.plot(q, e, color=COLOR[g], lw=0.35, alpha=0.4, zorder=2)
            rows.append(pd.DataFrame(dict(group=g, slide=s, fat_above=q, liver_area_pct=e)))
        ax.plot(q, np.median(E, 0), color=COLOR[g], lw=1.6, ls=STYLE[g], zorder=4, label=LABEL.get(g, g))
    pd.concat(rows).to_csv(DATA / "source_fig4_c.csv", index=False)
    ax.set(xscale="log", xlim=(0.1, 50), ylim=(0, 100), xlabel="Local steatosis area (% of field)", ylabel="Tissue area above threshold (%)")
    ax.set_xticks([0.1, 1, 10], ["0.1", "1", "10"])
    H, L = ax.get_legend_handles_labels()
    k = [L.index(LABEL.get(g, g)) for g in GROUPS]
    ax.legend([H[i] for i in k], [L[i] for i in k], loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=4, handlelength=1.6,
              handletextpad=0.4, columnspacing=1.1, borderaxespad=0.1)

    # d ------------------------------------------------------------------
    panel(fig, "d", 127, 87)
    sc = 33 / 18.4
    y = y3 - 4.5
    for s in SAME_FAT:
        h = fat_grid(tiles[s])[0].shape[0] * TILE_MM * sc + 0.4
        fig.text((135 + C / 2) / 183, 1 - (y + 1.4) / 149, f"MASH, {slide_fat(tiles[s]):.1f}% steatosis", ha="center", va="center", fontsize=6, color=ns.MID)
        ax, *_ = section_map(fig, tiles[s], 135, y + 3.4, C, h, sc, 15)
        y += h + 5
    bar_mm(ax, 2, 0.0, 0.03)
    colorbar(fig, 177.5, y3 + 11, 1.6, 24, 15, [0, 5, 10, 15], "Steatosis\narea (%)")
    pd.concat([tiles[s].assign(slide=s)[["slide", "tile_x", "tile_y", "tissue_px", "fat_px", "fat"]] for s in SAME_FAT]).to_csv(
        DATA / "source_fig4_d.csv", index=False)
    save(fig, "fig4")


if __name__ == "__main__":
    main()
