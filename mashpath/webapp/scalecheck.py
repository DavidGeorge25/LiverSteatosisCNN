"""Estimate the scale of an H&E image from nucleus size, as a sanity check.

Hepatocyte nuclei are a usable internal ruler: measured at a known scale their
median diameter is 4.73 to 5.00 um across a fivefold range of magnification
(69 reference fields, 2026-12-28). What that buys is limited. Pooled over the
tiles of one image the estimate lands within 10 per cent of the true scale about
two thirds of the time, so it is not good enough to set the scale by itself. It
is good enough for the mistake that matters: a 20x image labelled 40x, or the
reverse, is caught about nine times in ten, and that factor of two costs up to
eight points of steatosis area on a single field.

So this is a warning, never an override. The number the user gave always stands.
"""

from __future__ import annotations

import numpy as np

try:
    import cv2
except Exception:                                    # pragma: no cover
    cv2 = None

# Ruifrok stain matrix; only the haematoxylin column is used.
_HED = np.linalg.inv(np.array([[0.65, 0.70, 0.29],
                               [0.07, 0.99, 0.11],
                               [0.27, 0.57, 0.78]]))

NUCLEUS_UM = 4.808          # calibrated median hepatocyte nucleus diameter
_GRID = np.exp(np.linspace(np.log(0.12), np.log(2.0), 25))
MIN_NUCLEI = 25
FACTOR = 1.5                # flag only a disagreement this large or worse


def _haem(rgb: np.ndarray) -> np.ndarray:
    od = -np.log10(np.clip(rgb.astype(np.float32) / 255.0, 1e-6, 1.0))
    return (od.reshape(-1, 3) @ _HED[:, 0]).reshape(rgb.shape[:2])


def _median_nucleus_px(rgb: np.ndarray, guess_mpp: float):
    """Median area of round haematoxylin blobs, with every size in microns so
    the measurement does not depend on the resolution it is made at."""
    h = _haem(rgb)
    span = max(float(h.max() - h.min()), 1e-6)
    v = np.clip((h - h.min()) / span * 255, 0, 255).astype(np.uint8)
    _, bw = cv2.threshold(v, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k = max(1, int(round(1.0 / guess_mpp)))          # a 1 um opening
    if k > 1:
        bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(bw, 8)
    lo, hi = 4.0 / guess_mpp ** 2, 120.0 / guess_mpp ** 2
    keep = []
    for i in range(1, n):
        a = st[i, cv2.CC_STAT_AREA]
        if not lo <= a <= hi:
            continue
        w, hgt = st[i, cv2.CC_STAT_WIDTH], st[i, cv2.CC_STAT_HEIGHT]
        if min(w, hgt) / max(w, hgt) < 0.55 or a / (w * hgt) < 0.55:
            continue
        keep.append(a)
    return (float(np.median(keep)), len(keep)) if len(keep) >= MIN_NUCLEI else (None, len(keep))


def estimate_mpp(rgb: np.ndarray) -> float | None:
    """The scale at which the ruler agrees with itself, or None."""
    if cv2 is None or rgb is None or rgb.ndim != 3:
        return None
    best = None
    for g in _GRID:
        med, _ = _median_nucleus_px(rgb, float(g))
        if med is None:
            continue
        implied = NUCLEUS_UM / (2.0 * np.sqrt(med / np.pi))
        r = abs(np.log(implied / g))
        if best is None or r < best[0]:
            best = (r, float(g), float(implied))
    if best is None:
        return None
    return float(np.sqrt(best[1] * best[2]))


def disagreement(stated_mpp: float, tiles) -> tuple[float | None, float]:
    """Pooled estimate over sample tiles, and how far the stated scale is from
    it as a factor (1.0 means they agree)."""
    ests = [e for e in (estimate_mpp(t) for t in tiles) if e is not None]
    if len(ests) < 3:
        return None, 1.0
    est = float(np.median(ests))
    return est, float(np.exp(abs(np.log(stated_mpp / est))))


MIN_TILES = 36              # below this the estimate is too noisy to warn on


def sample_tiles(sl, size: int = 512, want: int = 64):
    """Up to `want` square crops of the image at its own resolution, skipping
    crops that are mostly background."""
    if cv2 is None:
        return []
    W, H = sl.dimensions
    if W < size or H < size:
        return []
    nx = max(1, min(int(np.sqrt(want * W / max(H, 1))), W // size * 2))
    ny = max(1, min(int(np.ceil(want / nx)), H // size * 2))
    xs = np.linspace(0, W - size, nx).astype(int)
    ys = np.linspace(0, H - size, ny).astype(int)
    out = []
    for y in ys:
        for x in xs:
            try:
                a = np.asarray(sl.read_region((int(x), int(y)), 0, (size, size)))
            except Exception:
                continue
            if a.ndim == 3 and a.shape[2] == 4:
                a = a[..., :3]
            if a.ndim != 3 or a.shape[2] != 3:
                continue
            g = cv2.cvtColor(a.astype(np.uint8), cv2.COLOR_RGB2GRAY)
            if (g < 220).mean() < 0.5:          # mostly slide background
                continue
            out.append(a.astype(np.uint8))
            if len(out) >= want:
                return out
    return out


def check(sl, stated_mpp: float) -> dict | None:
    """None when there is not enough tissue to judge. Otherwise the estimate,
    the disagreement factor, and whether it is far enough to be worth saying."""
    tiles = sample_tiles(sl)
    if len(tiles) < MIN_TILES:
        return None
    est, factor = disagreement(float(stated_mpp), tiles)
    if est is None:
        return None
    return {"estimated_mpp": est, "factor": factor, "n_tiles": len(tiles),
            "disagrees": bool(factor > FACTOR)}


# Why this does not warn the user yet
# ----------------------------------
# Validated on the 69 reference fields, whose true scale is 0.4953 um per pixel,
# and on copies of them resampled coarser and finer. Pooled over 36 or more
# tiles the warning fires on 9 per cent of correctly labelled images and catches
# 95 to 100 per cent of images mislabelled by a factor of two.
#
# Those numbers are only trustworthy in one direction. Making an image coarser
# by downsampling really does remove detail, the way a lower-power scan does, so
# that arm of the test is fair. Making one finer by interpolation does not add
# the detail a 40x scan would have, so it is not a stand-in for one. On an
# upscaled image this estimator can be confidently wrong: a 20x field enlarged
# twofold, correctly labelled 0.25, is estimated at 1.48 and would be flagged.
#
# Every reference field here is 0.4953, so there is nothing in hand to test the
# other direction on. Before this warning is shown to anyone it needs one slide
# scanned at 40x, or any image of known scale that is genuinely finer than the
# training set, to measure the false alarm rate on real data. Until then the
# estimate is recorded and nothing is said.
