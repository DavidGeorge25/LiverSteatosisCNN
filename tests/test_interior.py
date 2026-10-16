"""Interior evidence: a lipid droplet is optically empty.

    python tests/test_interior.py

Pinned:
  * with the rules off, nothing changes (they read nothing);
  * a plain droplet, including its anti-aliased rim, survives both rules --
    the rim is below threshold by construction and must not count;
  * a lumen with red cells floating in it is rejected on content;
  * a lacy clearing (strands crossing a white region) is rejected on texture;
  * a droplet with JPEG-level noise inside is still a droplet.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mashpath.features.steatosis.config import FatConfig  # noqa: E402
from mashpath.features.steatosis.detect import MACRO, classify, extract_components  # noqa: E402

UM2 = 0.4953 ** 2
ON = FatConfig(white_threshold=210, reject_interior_std=7.0, reject_interior_content=0.002)
OFF = FatConfig(white_threshold=210)


def _scene(fill):
    img = np.zeros((200, 200, 3), np.uint8); img[:] = (200, 140, 190)
    yy, xx = np.mgrid[0:200, 0:200]
    disc = (yy - 100) ** 2 + (xx - 100) ** 2 <= 25 ** 2
    img[disc] = (245, 245, 245)
    fill(img, disc)
    img = cv2.GaussianBlur(img, (3, 3), 0)  # an anti-aliased rim, as a scan has
    return img


def _verdict(img, cfg):
    cs = extract_components(img, np.ones(img.shape[:2], bool), cfg, UM2)
    big = max(cs.components, key=lambda c: c.area_um2)
    return classify(big, cfg)[0], big


def test_plain_droplet_survives():
    k, c = _verdict(_scene(lambda i, d: None), ON)
    assert k == MACRO, (c.interior_std, c.interior_content)


def test_noisy_droplet_survives():
    rng = np.random.default_rng(0)
    def noise(img, d):
        img[d] = np.clip(245 + rng.normal(0, 2.5, (d.sum(), 3)), 0, 255).astype(np.uint8)
    k, c = _verdict(_scene(noise), ON)
    assert k == MACRO, (c.interior_std, c.interior_content)


def test_lumen_with_red_cells_rejected():
    def cells(img, d):
        for x, y in ((92, 95), (104, 100), (98, 108)):
            img[y - 2:y + 3, x - 2:x + 3] = (190, 70, 70)
    k, c = _verdict(_scene(cells), ON)
    assert k is None, (c.interior_std, c.interior_content)
    assert _verdict(_scene(cells), OFF)[0] == MACRO  # and the rule is what did it


def test_lacy_clearing_rejected():
    # Strands faint enough to stay ABOVE the white threshold, so the component
    # stays whole and content stays 0 -- only texture can catch it. Mottled
    # 214-245, as the clearings in the audit were (interior std 7-15).
    rng = np.random.default_rng(1)
    def lace(img, d):
        # 2-3 px strands: a binary mottle, half the pixels at 214 and half at
        # 245, which is what lace looks like before the scan blurs it.
        mot = cv2.GaussianBlur(rng.random((200, 200)).astype(np.float32), (0, 0), 1.0) > 0.5
        v = np.where(mot, 214, 245).astype(np.uint8)
        img[d] = np.dstack([v, v, v])[d]
    k, c = _verdict(_scene(lace), ON)
    assert k is None, (c.interior_std, c.interior_content)


def test_lumen_lined_by_nuclei_is_rejected_droplet_is_not():
    from mashpath.features.steatosis.config import FatConfig
    cfg = FatConfig(white_threshold=210, reject_wall_nuclei=3)
    def lining(img, d):
        # five small dark nuclei just outside the wall (radius 25 -> 28)
        for ang in np.linspace(0, 2 * np.pi, 5, endpoint=False):
            x, y = int(100 + 29 * np.cos(ang)), int(100 + 29 * np.sin(ang))
            img[y - 3:y + 4, x - 2:x + 3] = (60, 40, 120)
    def crescent(img, d):
        img[71:78, 96:105] = (60, 40, 120)  # ONE nucleus against the droplet
    k, c = _verdict(_scene(lining), cfg)
    assert k is None and c.wall_nuclei >= 3, c.wall_nuclei
    k, c = _verdict(_scene(crescent), cfg)
    assert k == MACRO, c.wall_nuclei


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn(); print(f"  ok    {name}")
            except AssertionError as e:
                fails += 1; print(f"  FAIL  {name}: {e}")
    print(f"\n{'all passed' if not fails else f'{fails} failed'}"); sys.exit(1 if fails else 0)
