"""Open an image, run the model on it, and turn the masks into numbers.

Two kinds of input:

  slide   a whole-slide file. Tissue is found and cut into fields exactly as for
          the published measurements (`viewer.precompute`), so the same file
          and model give the same number.
  field   a small flat image (a photo of one field). There is no glass to find
          the tissue against, so the whole image is the denominator, and the
          image is padded by reflection instead of dropping the partial fields
          at the edges.

The model is only ever run at 0.4953 um per pixel. A file at another scale is
resampled, and a file with no scale is refused until someone gives it.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from ..config import Config
from ..core.slide import MissingScaleError, Slide
from ..core.tiling import Tile
from ..core.tissue import TissueMask, detect_tissue
from . import scalecheck
from ..viewer.precompute import TRAINING_MPP, precompute_slide

THRESHOLD, MIN_AREA = 0.5, 50           # the settings every reported number uses
MAX_FIELD_MP = 64
FIELD_TYPES = (".png", ".jpg", ".jpeg", ".bmp")
SLIDE_TYPES = (".svs", ".tif", ".tiff", ".ndpi", ".scn", ".bif", ".svslide")
LOCAL_ONLY_TYPES = (".mrxs", ".vms", ".vmu")   # several files each, so no upload
DIAM_BINS = [(0, 10, "under 10"), (10, 15, "10 to 15"), (15, 20, "15 to 20"), (20, 1e9, "over 20")]  # first label says no floor, so it holds whatever MIN_AREA is
REFERENCE = json.loads(p.read_text()) if (p := Path(__file__).with_name("reference.json")).exists() else {}


class Cancelled(Exception):
    pass


class InputError(ValueError):
    """Something about the file the user can act on."""


class FieldImage:
    """A flat image behind the same interface as `Slide`. Reads past the edge
    are reflected, so the network never sees an invented border."""

    level_count, level_downsamples = 1, (1.0,)

    def __init__(self, path: Path, mpp: float):
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise InputError("This image could not be read.")
        self.path, self.rgb = Path(path), cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        self.mpp_x = self.mpp_y = float(mpp)
        self.level_dimensions = (self.dimensions,)

    @property
    def dimensions(self):
        return self.rgb.shape[1], self.rgb.shape[0]

    def read_region(self, location, level, size):
        (x, y), (w, h) = location, size
        a = self.rgb[y:y + h, x:x + w]
        ph, pw = h - a.shape[0], w - a.shape[1]
        if ph or pw:
            mode = cv2.BORDER_REFLECT_101 if ph < a.shape[0] and pw < a.shape[1] else cv2.BORDER_REPLICATE
            a = cv2.copyMakeBorder(a, 0, ph, 0, pw, mode)
        return a

    def close(self):
        pass


def probe(path: Path) -> dict:
    """What the file is and whether it states its scale. Reads headers only."""
    path, ext = Path(path), Path(path).suffix.lower()
    if ext in FIELD_TYPES:
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = None
        try:
            with Image.open(path) as im:
                w, h = im.size
        except Exception as e:
            raise InputError("This image could not be read.") from e
        if w * h > MAX_FIELD_MP * 1e6:
            raise InputError(f"Flat images are limited to {MAX_FIELD_MP} megapixels. Use the scanner's own slide file.")
        info = {"kind": "field", "width": w, "height": h, "mpp": None}
    else:
        try:
            s = Slide(path, Config().slide)
            mpp = s.mpp_x
        except MissingScaleError:
            cfg = Config().slide
            cfg.mpp_x = cfg.mpp_y = 1.0
            s, mpp = Slide(path, cfg), None
        except Exception as e:
            why = str(e).strip().rstrip(".")
            raise InputError("This file could not be opened as a slide"
                             + (f": {why}." if why else ".")
                             + " It may be an unfinished copy, or a format this scanner"
                               " writes that the reader on the server does not know.") from e
        w, h = s.dimensions
        flat = s.level_count == 1 and w * h <= MAX_FIELD_MP * 1e6 and ext in (".tif", ".tiff")
        s.close()
        if mpp is not None and not 0.05 < mpp < 20:     # a 72 dpi tag is not a microscope scale
            mpp = None
        info = {"kind": "field" if flat else "slide", "width": w, "height": h, "mpp": mpp}
    if min(info["width"], info["height"]) < 64:
        raise InputError("The image is too small to analyse.")
    return info


def open_image(path: Path, kind: str, mpp: float):
    if kind == "field":
        return FieldImage(path, mpp)
    cfg = Config().slide
    cfg.mpp_x = cfg.mpp_y = float(mpp)      # the file's own scale, or the one entered when it has none
    cfg.override_mpp = True
    return Slide(path, cfg)


def _field_tiles(w: int, h: int):
    return lambda n: [Tile(x, y, n, 1.0) for y in range(0, h, n) for x in range(0, w, n)]


def stain_stats(rgb: np.ndarray) -> dict:
    """Median colour (CIELAB) and sharpness of the stained pixels of one field."""
    lab = cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    on = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[..., 1] > 40
    if on.mean() < 0.05:
        on[:] = True
    L, a, b = (float(np.median(lab[..., i][on])) for i in range(3))
    g = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (0, 0), 1)
    return {"L": L, "a": a, "b": b, "focus": float(math.log10(cv2.Laplacian(g, cv2.CV_64F).var() + 1e-3))}


def analyse(path: Path, kind: str, mpp: float, out: Path, checkpoint: str, model, progress) -> None:
    """Run the model and write meta.json, tiles.csv, masks, tissue, droplets and checks to `out`."""
    out = Path(out)
    sl = open_image(path, kind, mpp)
    try:
        try:
            scale_note = scalecheck.check(sl, mpp)
        except Exception:
            scale_note = None
        if kind == "field":
            w, h = sl.dimensions
            tissue = TissueMask(np.ones((h, w), bool), 0, 1.0, sl.mpp_x ** 2, 0.0)
            tiler = _field_tiles(w, h)
        else:
            tissue, tiler = detect_tissue(sl, Config().tissue), None
        try:
            r = precompute_slide(path, checkpoint, out, slide=sl, tissue=tissue, tiler=tiler, model=model,
                                 progress=progress, threshold=THRESHOLD, min_area=MIN_AREA, verbose=False)
        except RuntimeError as e:
            if "no tissue" in str(e):
                raise InputError("No tissue was found on this slide.") from e
            raise
        np.savez_compressed(out / "tissue.npz", mask=np.packbits(tissue.mask), shape=tissue.mask.shape,
                            level=tissue.level, downsample=tissue.downsample, um2=tissue.um2_per_pixel)
        _droplets(out, r.meta)
        tiles = pd.read_csv(out / "tiles.csv")
        pick = tiles.iloc[np.unique(np.linspace(0, len(tiles) - 1, min(48, len(tiles))).astype(int))]
        n = r.meta["mask_tile"]
        st = pd.DataFrame([stain_stats(cv2.resize(sl.read_region((int(x), int(y)), 0, (n, n)), (512, 512),
                                                  interpolation=cv2.INTER_AREA))
                           for x, y in zip(pick.tile_x, pick.tile_y)]).median().to_dict()
        (out / "stain.json").write_text(json.dumps(st))
        if scale_note is not None:
            mp = out / "meta.json"
            m = json.loads(mp.read_text())
            m["scale_check"] = scale_note
            mp.write_text(json.dumps(m, indent=2, default=float))
    finally:
        sl.close()


def _droplets(out: Path, meta: dict) -> None:
    """Centre and area of every droplet, so excluding a region can drop its droplets too."""
    rows, um2 = [], meta["mpp"] ** 2
    for p in (out / "mask" / "l0").glob("*.png"):
        x, y = map(int, p.stem.split("_"))
        n, _, st, c = cv2.connectedComponentsWithStats((cv2.imread(str(p), 0) > 127).astype(np.uint8), 8)
        rows.append(np.column_stack([c[1:, 0] + x, c[1:, 1] + y, st[1:, cv2.CC_STAT_AREA] * um2]))
    np.save(out / "droplets.npy", np.concatenate(rows).astype(np.float32) if rows else np.zeros((0, 3), np.float32))


def load_tissue(out: Path) -> TissueMask:
    z = np.load(Path(out) / "tissue.npz")
    shape = tuple(z["shape"])
    m = np.unpackbits(z["mask"], count=shape[0] * shape[1]).reshape(shape).astype(bool)
    return TissueMask(m, int(z["level"]), float(z["downsample"]), float(z["um2"]), 0.0)


def _inside(polys: list[np.ndarray], x: int, y: int, n: int) -> np.ndarray:
    """Pixels of one field that lie in any of the outlines."""
    m = np.zeros((n, n), np.uint8)
    for p in polys:
        cv2.fillPoly(m, [np.round(p - (x, y)).astype(np.int32)], 1)
    return m.astype(bool)


def excluded(regions: list[dict], x: int, y: int, n: int) -> np.ndarray:
    return _inside([np.asarray(r["points"], float) for r in regions if r["kind"] == "exclude"], x, y, n)


def _touched(tiles: pd.DataFrame, polys: list[np.ndarray], n: int) -> np.ndarray:
    hit = np.zeros(len(tiles), bool)
    for p in polys:
        (x0, y0), (x1, y1) = p.min(0), p.max(0)
        hit |= ((tiles.tile_x < x1) & (tiles.tile_x + n > x0) & (tiles.tile_y < y1) & (tiles.tile_y + n > y0)).to_numpy()
    return np.flatnonzero(hit)


def summarise(out: Path, regions: list[dict]) -> dict:
    """Every number on the results page, after taking out the excluded regions."""
    out = Path(out)
    meta = json.loads((out / "meta.json").read_text())
    tiles, drops, tissue = pd.read_csv(out / "tiles.csv"), np.load(out / "droplets.npy"), load_tissue(out)
    n, um2 = meta["mask_tile"], meta["mpp"] ** 2
    poly = lambda r: np.asarray(r["points"], float)
    excl, meas = [poly(r) for r in regions if r["kind"] == "exclude"], [r for r in regions if r["kind"] == "measure"]
    fat, tis = tiles.fat_px.to_numpy(float), tiles.tissue_px.to_numpy(float)

    def pixels(i):
        x, y = int(tiles.tile_x[i]), int(tiles.tile_y[i])
        p = out / "mask" / "l0" / f"{x:06d}_{y:06d}.png"
        f = cv2.imread(str(p), 0) > 127 if p.exists() else np.zeros((n, n), bool)
        keep = tissue.tile_mask(x, y, n, n)
        if excl:
            keep &= ~_inside(excl, x, y, n)
        return x, y, f, keep

    for i in _touched(tiles, excl, n):
        _, _, f, keep = pixels(i)
        fat[i], tis[i] = (f & keep).sum(), keep.sum()
    measured = {}
    for r in meas:
        a = b = 0
        for i in _touched(tiles, [poly(r)], n):
            x, y, f, keep = pixels(i)
            keep = keep & _inside([poly(r)], x, y, n)
            a, b = a + int((f & keep).sum()), b + int(keep.sum())
        measured[r["id"]] = {"steatosis_pct": 100 * a / b if b else None, "tissue_mm2": b * um2 / 1e6}

    if excl and len(drops):
        centre = [tuple(map(float, d[:2])) for d in drops]
        gone = np.array([any(cv2.pointPolygonTest(p.astype(np.float32), c, False) >= 0 for p in excl) for c in centre])
        drops = drops[~gone]
    area, diam = drops[:, 2], 2 * np.sqrt(drops[:, 2] / math.pi)
    T = tis.sum()
    local = np.divide(100 * fat, tis, out=np.zeros_like(fat), where=tis > 0)
    used = tis > 0
    q = (lambda v: float(np.percentile(local[used], v))) if used.any() else (lambda v: None)
    return {
        "steatosis_pct": 100 * fat.sum() / T if T else None,
        "tissue_mm2": T * um2 / 1e6,
        "excluded_mm2": (tiles.tissue_px.sum() - T) * um2 / 1e6,
        "fields": int(used.sum()),
        "droplets": int(len(drops)),
        "droplets_per_mm2": len(drops) / (T * um2 / 1e6) if T else None,
        "median_diam_um": float(np.median(diam)) if len(diam) else None,
        "p90_diam_um": float(np.percentile(diam, 90)) if len(diam) else None,
        "size_share": [{"label": name, "pct": 100 * float(area[(diam >= lo) & (diam < hi)].sum() / area.sum()) if len(area) else 0}
                       for lo, hi, name in DIAM_BINS],
        "tissue_ge5_pct": 100 * tis[local >= 5].sum() / T if T else None,
        "local_p10": q(10), "local_median": q(50), "local_p90": q(90), "local_max": q(100),
        "regions": measured,
        "grid": {"n": n, "x": tiles.tile_x.tolist(), "y": tiles.tile_y.tolist(),
                 "v": [round(float(v), 3) if t else None for v, t in zip(local, tis)],
                 "whole": (tis >= 0.95 * n * n).tolist()},       # nearly all tissue and nothing excluded
    }


def checks(out: Path, kind: str, summary: dict) -> list[dict]:
    """Reasons to trust this result less. Limits are from the training slides (reference.json)."""
    out = Path(out)
    meta, st = json.loads((out / "meta.json").read_text()), json.loads((out / "stain.json").read_text())
    ref, rows = REFERENCE.get("stain", {}), []
    add = lambda name, ok, text: rows.append({"name": name, "ok": bool(ok), "text": text})
    mpp = meta["mpp"]
    if not meta["resampled_to_training_mpp"]:
        add("Scale", True, f"{mpp:.4f} µm per pixel, the scale the model was trained at.")
    elif mpp > 1.0:
        add("Scale", False, f"{mpp:.3f} µm per pixel is too coarse to show small droplets. Scan at 20× or higher.")
    else:
        add("Scale", False, f"{mpp:.3f} µm per pixel, resampled to {TRAINING_MPP}. The model has not been tested on other scanners.")
    # The nucleus-size estimate is recorded in meta.json but deliberately not
    # shown yet: see mashpath/webapp/scalecheck.py for what it still needs.
    if ref:
        off = [n for k, n in (("L", "brightness"), ("a", "red"), ("b", "blue")) if not ref[k][0] <= st[k] <= ref[k][2]]
        add("Stain", not off, "Colour is within the range of the training slides." if not off else
            "Colour is outside the range of the training slides. Check the outlines by eye.")
        add("Focus", st["focus"] >= ref["focus"][0], "Sharpness is within the range of the training slides."
            if st["focus"] >= ref["focus"][0] else "Softer than the training slides. Small droplets may be missed.")
    mm2 = summary["tissue_mm2"]
    if kind == "field":
        add("Coverage", False, f"One image of {mm2:.2f} mm². It may not represent the whole liver.")
    else:
        add("Coverage", mm2 >= 5, f"{mm2:.1f} mm² measured, every field with at least half tissue." if mm2 >= 5
            else f"Only {mm2:.1f} mm² of tissue was measured.")
    pct = summary["steatosis_pct"]
    if pct is not None:
        add("Steatosis level", pct >= 5, "Within the range where the model agreed best with the pathologist." if pct >= 5 else
            "Below 5%. In test fields this low the outlines agreed poorly with the pathologist (Dice 0.26, against 0.88 at 5% or more).")
    amb, lim = 100 * meta["certainty"]["ambiguous_fraction_of_tissue"], REFERENCE.get("ambiguous_pct_p95")
    if lim:
        add("Model certainty", amb <= lim, f"{amb:.2f}% of tissue is near the decision threshold" +
            (", as in the study slides." if amb <= lim else f", more than in 95% of the study slides ({lim}%)."))
    return rows
