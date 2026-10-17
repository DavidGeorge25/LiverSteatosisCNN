"""Review images drawn for a reader that is a vision model.

A model reviewer sees a downsampled bitmap, reads numbers off it, and gives
coordinates back. Three things follow, each learned by looking at renders
during the pilot (docs/HITL_REVIEWER_PROTOCOL.md):

* **The raw tile must be shown clean.** Every overlay hides the rim of the
  object it outlines, and the rim -- crescent nucleus, endothelium, cytoplasm
  -- is where the fat/vessel call is made (reports/Liver HE confusable
  structures.md, "read the rim, not the hole"). So `raw` carries rulers in
  the margin and nothing on the tissue.
* **Numbers must not collide.** A dense MASH tile has 150+ white objects.
  The full overlay numbers only what a reviewer is likely to dispute --
  everything the teacher did NOT accept, down to `number_min_um2` -- plus the
  accepted droplets when the tile is sparse; above `dense_threshold` the
  accepted ones are numbered in the four overlapping quadrant crops instead,
  at 3x, where every id has room.
* **Coordinates are tile pixels everywhere.** Every image, crop or not,
  carries rulers in TILE px (0-512), so a polygon read off a quadrant needs
  no arithmetic. Faint grid lines every `grid_step_px` on the overlays only.

Colour code (also printed in each overlay's header):

    filled blue   the current label            (what training will see)
    blue outline  accepted droplet (macro)
    magenta       contested: droplet-sized, some members voted fat, < 5/9
    orange        rejected on shape (ragged / notched / elongated)
    red           rejected as a space: too large, red cells, lumen
    yellow        small white object, 10-40 um^2 (never in the label)

and in a diff: green = added relative to the teacher, magenta = removed.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .candidates import Candidate, TileCandidates, Tile
from .config import HitlConfig, RenderConfig

CLASS_RGB = {
    "macro": (0, 90, 255),
    "contested": (225, 0, 225),
    "rejected": (255, 140, 0),
    "vessel": (215, 0, 0),
    "micro": (235, 205, 0),
}
LABEL_RGB = (40, 130, 255)
ADD_RGB = (0, 200, 60)
REMOVE_RGB = (235, 0, 200)


@lru_cache(maxsize=8)
def _font(px: int):
    try:
        from matplotlib import font_manager
        path = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans",
                                                                 weight="bold"))
        return ImageFont.truetype(path, px)
    except Exception:  # pragma: no cover - font lookup is environment noise
        return ImageFont.load_default()


# ---------------------------------------------------------------------------
# geometry helpers
# ---------------------------------------------------------------------------

def _up(rgb: np.ndarray, s: int) -> np.ndarray:
    return cv2.resize(rgb, (rgb.shape[1] * s, rgb.shape[0] * s),
                      interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)


def _fill(canvas: np.ndarray, mask: np.ndarray, rgb, alpha: float) -> None:
    if not mask.any():
        return
    c = np.array(rgb, dtype=np.float32)
    canvas[mask] = (canvas[mask].astype(np.float32) * (1 - alpha) + c * alpha).astype(np.uint8)


def _mask_up(mask: np.ndarray, s: int) -> np.ndarray:
    return cv2.resize(mask.astype(np.uint8), (mask.shape[1] * s, mask.shape[0] * s),
                      interpolation=cv2.INTER_NEAREST).astype(bool)


def _outline(canvas: np.ndarray, mask_up: np.ndarray, rgb, thick: int = 2) -> None:
    cs, _ = cv2.findContours(mask_up.astype(np.uint8), cv2.RETR_EXTERNAL,
                             cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(canvas, cs, -1, tuple(int(v) for v in rgb), thick,
                     lineType=cv2.LINE_8)


def _crop_mask(c: Candidate, which: str, x0: int, y0: int, x1: int, y1: int,
               s: int) -> np.ndarray | None:
    """Candidate mask restricted to the view window [x0,x1)x[y0,y1), upscaled."""
    bx0, by0, bx1, by1 = c.bbox
    if bx1 <= x0 or bx0 >= x1 or by1 <= y0 or by0 >= y1:
        return None
    m = np.zeros((y1 - y0, x1 - x0), dtype=bool)
    crop = c._crop(which)
    ix0, iy0 = max(bx0, x0), max(by0, y0)
    ix1, iy1 = min(bx1, x1), min(by1, y1)
    m[iy0 - y0:iy1 - y0, ix0 - x0:ix1 - x0] = crop[iy0 - by0:iy1 - by0, ix0 - bx0:ix1 - bx0]
    return _mask_up(m, s)


# ---------------------------------------------------------------------------
# frame: margins, rulers, grid, header
# ---------------------------------------------------------------------------

def _frame(view: np.ndarray, x0: int, y0: int, s: int, rc: RenderConfig,
           header: str = "", grid: bool = False) -> Image.Image:
    """Put `view` (already upscaled, covering tile px x0.. / y0..) in a margin
    with rulers labelled in TILE px."""
    m = rc.margin_px
    h, w = view.shape[:2]
    if grid:
        view = view.copy()
        g = rc.grid_step_px
        for t in range((x0 // g + 1) * g, x0 + w // s, g):
            xx = (t - x0) * s
            view[:, xx:xx + 1] = (view[:, xx:xx + 1].astype(np.int16) * 0.55 + 255 * 0.45).astype(np.uint8)
        for t in range((y0 // g + 1) * g, y0 + h // s, g):
            yy = (t - y0) * s
            view[yy:yy + 1, :] = (view[yy:yy + 1, :].astype(np.int16) * 0.55 + 255 * 0.45).astype(np.uint8)
    img = Image.new("RGB", (w + 2 * m, h + 2 * m), (255, 255, 255))
    img.paste(Image.fromarray(view), (m, m))
    d = ImageDraw.Draw(img)
    f = _font(11)
    for axis in (0, 1):
        lo = x0 if axis == 0 else y0
        n = (w if axis == 0 else h) // s
        for t in range(((lo + rc.grid_minor_px - 1) // rc.grid_minor_px) * rc.grid_minor_px,
                       lo + n + 1, rc.grid_minor_px):
            p = m + (t - lo) * s
            major = t % rc.grid_step_px == 0
            L = 9 if major else 4
            if axis == 0:
                d.line([(p, m - L), (p, m)], fill=(0, 0, 0), width=1)
                d.line([(p, m + h), (p, m + h + L)], fill=(0, 0, 0), width=1)
                if major:
                    d.text((p, m + h + L + 1), str(t), fill=(0, 0, 0), font=f, anchor="mt")
            else:
                d.line([(m - L, p), (m, p)], fill=(0, 0, 0), width=1)
                d.line([(m + w, p), (m + w + L, p)], fill=(0, 0, 0), width=1)
                if major:
                    d.text((m - L - 1, p), str(t), fill=(0, 0, 0), font=f, anchor="rm")
    if header:
        d.text((m, 3), header, fill=(0, 0, 0), font=_font(12))
    return img


def _labels(img: Image.Image, items: list[tuple[str, float, float, tuple]],
            font_px: int, offset: int) -> None:
    """Draw id numbers: class-coloured text with a black stroke, centred on the
    object. A white droplet interior under a black-stroked colour digit is the
    most legible combination found; black-on-white vanished into the fat."""
    d = ImageDraw.Draw(img)
    f = _font(font_px)
    for text, x, y, rgb in items:
        d.text((x + offset, y + offset), text, fill=tuple(int(v) for v in rgb),
               font=f, anchor="mm", stroke_width=2, stroke_fill=(0, 0, 0))


def _bright(rgb) -> tuple:
    """Lift a class colour toward white so a digit in it reads on dark stroke."""
    return tuple(int(v + (255 - v) * 0.35) for v in rgb)


# ---------------------------------------------------------------------------
# public renders
# ---------------------------------------------------------------------------

def render_raw(tile: Tile, hcfg: HitlConfig | None = None) -> Image.Image:
    rc = (hcfg or HitlConfig()).render
    return _frame(_up(tile.rgb, rc.scale), 0, 0, rc.scale, rc,
                  header=f"{tile.id}   raw, {rc.scale}x   rulers = tile px")


def _numbered(tc: TileCandidates, rc: RenderConfig, quadrant: bool) -> set[int]:
    """Which ids get a number in this view (see module docstring)."""
    dense = sum(c.teacher_class != "micro" for c in tc.candidates) > rc.dense_threshold
    out = set()
    for c in tc.candidates:
        if c.teacher_class == "micro":
            # Small objects: numbered in quadrants only when the tile is
            # dense, in the full view when it is sparse (where they are the
            # false-positive hunting ground and there is room).
            if quadrant or not dense:
                out.add(c.id)
        elif c.teacher_class == "macro":
            if quadrant or (not dense and c.label_area_um2 >= rc.number_macro_min_um2):
                out.add(c.id)
        else:
            out.add(c.id)
    return out


def _overlay_view(tile: Tile, tc: TileCandidates, label: np.ndarray,
                  win: tuple[int, int, int, int], s: int, rc: RenderConfig,
                  numbered: set[int], font_px: int, diff: np.ndarray | None = None
                  ) -> tuple[np.ndarray, list]:
    x0, y0, x1, y1 = win
    view = _up(tile.rgb[y0:y1, x0:x1], s)
    _fill(view, _mask_up(label[y0:y1, x0:x1], s), LABEL_RGB, rc.label_alpha)
    items = []
    for c in tc.candidates:
        which = "label" if c.in_label else "full"
        mu = _crop_mask(c, which, x0, y0, x1, y1, s)
        if mu is None or not mu.any():
            continue
        thick = 1 if c.teacher_class == "micro" else 2
        _outline(view, mu, CLASS_RGB[c.teacher_class], thick)
        if c.id in numbered:
            cx, cy = c.centroid
            if x0 <= cx < x1 and y0 <= cy < y1:
                items.append((str(c.id), (cx - x0) * s, (cy - y0) * s,
                              _bright(CLASS_RGB[c.teacher_class])))
    if diff is not None:
        add, rem = diff
        _outline(view, _mask_up(add[y0:y1, x0:x1], s), ADD_RGB, 3)
        _outline(view, _mask_up(rem[y0:y1, x0:x1], s), REMOVE_RGB, 3)
    return view, items


HEADER = ("fill=label  blue=accepted  magenta=contested  orange=shape-rejected  "
          "red=space  yellow=small")


def render_overlay(tile: Tile, tc: TileCandidates, label: np.ndarray | None = None,
                   hcfg: HitlConfig | None = None, title: str = "overlay",
                   diff: tuple[np.ndarray, np.ndarray] | None = None) -> Image.Image:
    rc = (hcfg or HitlConfig()).render
    label = tc.label if label is None else label
    h, w = label.shape
    numbered = _numbered(tc, rc, quadrant=False)
    view, items = _overlay_view(tile, tc, label, (0, 0, w, h), rc.scale, rc,
                                numbered, rc.font_px, diff)
    hdr = f"{title}  {tc.fat_fraction(label) * 100:.2f}% of tissue   " + (
        "green=added  magenta=removed" if diff is not None else HEADER)
    img = _frame(view, 0, 0, rc.scale, rc, header=hdr, grid=True)
    _labels(img, items, rc.font_px, rc.margin_px)
    return img


def quadrant_windows(shape: tuple[int, int], overlap: int) -> list[tuple[int, int, int, int]]:
    h, w = shape
    hx, hy = w // 2, h // 2
    return [(0, 0, hx + overlap, hy + overlap), (hx - overlap, 0, w, hy + overlap),
            (0, hy - overlap, hx + overlap, h), (hx - overlap, hy - overlap, w, h)]


def render_quadrants(tile: Tile, tc: TileCandidates, label: np.ndarray | None = None,
                     hcfg: HitlConfig | None = None,
                     diff: tuple[np.ndarray, np.ndarray] | None = None
                     ) -> list[Image.Image]:
    rc = (hcfg or HitlConfig()).render
    label = tc.label if label is None else label
    numbered = _numbered(tc, rc, quadrant=True)
    out = []
    names = ("top-left", "top-right", "bottom-left", "bottom-right")
    for name, win in zip(names, quadrant_windows(label.shape, rc.quad_overlap_px)):
        view, items = _overlay_view(tile, tc, label, win, rc.quad_scale, rc,
                                    numbered, rc.quad_font_px, diff)
        img = _frame(view, win[0], win[1], rc.quad_scale, rc, grid=True,
                     header=f"{name} quadrant, {rc.quad_scale}x   x {win[0]}-{win[2]}, "
                            f"y {win[1]}-{win[3]}")
        _labels(img, items, rc.quad_font_px, rc.margin_px)
        out.append(img)
    return out


def needs_quadrants(tc: TileCandidates, hcfg: HitlConfig | None = None) -> bool:
    rc = (hcfg or HitlConfig()).render
    return sum(c.teacher_class != "micro" for c in tc.candidates) > rc.dense_threshold


def render_quadrant_raw(tile: Tile, hcfg: HitlConfig | None = None) -> list[Image.Image]:
    """Raw quadrants at the quadrant zoom -- for reading a rim at 3x."""
    rc = (hcfg or HitlConfig()).render
    out = []
    for win in quadrant_windows(tile.rgb.shape[:2], rc.quad_overlap_px):
        x0, y0, x1, y1 = win
        out.append(_frame(_up(tile.rgb[y0:y1, x0:x1], rc.quad_scale), x0, y0,
                          rc.quad_scale, rc, header=f"raw {rc.quad_scale}x  x {x0}-{x1}, y {y0}-{y1}"))
    return out


def save(img: Image.Image, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, optimize=True)
    return path
