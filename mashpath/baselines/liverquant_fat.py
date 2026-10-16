"""Liver-Quant's fat-globule detector, wrapped to run on our tiles.

Upstream: https://github.com/mfarzi/liverquant (MIT). Published as Farzi et al.,
"Liver-Quant: Feature-based image analysis toolkit for automatic quantification
of metabolic dysfunction-associated steatotic liver disease", Computers in
Biology and Medicine, 2025; the steatosis arm reports rho = 0.92 against
pathologist scores. It is rule-based -- HSV colour segmentation plus
morphological filters -- so it is a genuine independent second opinion rather
than another network with its own training-set biases.

WHY THIS IS WORTH HAVING. Our detector and theirs agree on the biology (fat is
a round white void, because lipid dissolves out in processing) and were written
without reference to each other. Where they agree, the pseudo-label is not an
artefact of one team's threshold choices. Where they disagree, the disagreement
is interpretable, because the two make different decisions at exactly four
points:

    question            mashpath                    liverquant
    ---------------------------------------------------------------------
    what is "white"     grey >= 210                 HSV S <= 25 and V >= 200
    how big             area 40-2000 um^2           enclosing-circle diameter
                                                    5-100 um
    how round           circ >= 0.55, sol >= 0.85,  moment roundness > 0.4,
                        ecc <= 0.80                 sol > 0.85
    is it a vessel      erythrocyte fraction,       -- not asked --
                        lumen fusion, flood test

The roundness gates are near-identical by accident, which is a useful check on
both: liverquant's `elongation` is (mu20+mu02-sqrt(...))/(mu20+mu02+sqrt(...)),
which for an ellipse of semi-axes a >= b reduces to (b/a)^2. Their cut at 0.4
is therefore eccentricity < 0.775, against our 0.80. Two independent tunings
landed within 0.03 of each other on the shape question.

The two real differences are size and vessels. Their size band is much wider at
both ends (5 um diameter is ~20 um^2, half our floor; 100 um is ~7850 um^2,
nearly 4x our ceiling), and they apply no vessel test at all. So expect
liverquant to detect strictly more than we do, and expect the excess to be
small specks and large round lumens. `PUBLISHED` vs `ADAPTED` below separates
"their method disagrees with ours" from "their default size band disagrees with
ours", which are very different findings.

Their own example runs at resolution=0.4942 um/px; this cohort is 0.4953, so
the detector is being used at the scale it was written for and no resampling is
involved.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

# Imported lazily-ish at module scope but guarded, because `liverquant` is an
# optional extra: the main pipeline must keep importing on a machine that does
# not have it (the cluster images, for one).
try:  # pragma: no cover - exercised by whether the import lands
    from liverquant import detect_fat_globules as _detect_fat_globules

    AVAILABLE = True
    IMPORT_ERROR: str | None = None
except Exception as exc:  # noqa: BLE001 - we want the reason, whatever it is
    _detect_fat_globules = None
    AVAILABLE = False
    IMPORT_ERROR = f"{type(exc).__name__}: {exc}"


@dataclass(frozen=True)
class LiverquantConfig:
    """Arguments passed straight through to `liverquant.detect_fat_globules`.

    Field names mirror theirs so a reader can check this against their
    signature without a translation step.
    """

    # HSV bounds for "white". OpenCV convention: H 0-179, S 0-255, V 0-255.
    lowerb: tuple[int, int, int] = (0, 0, 200)
    upperb: tuple[int, int, int] = (180, 25, 255)
    # Diameter of the minimum enclosing circle, in microns.
    min_diameter: float = 5.0
    max_diameter: float = 100.0
    # A label for provenance, written into every CSV this produces.
    preset: str = "published"


#: Package defaults, unmodified. This is the number to quote to anyone asking
#: "what does an independent published tool say about these slides".
PUBLISHED = LiverquantConfig()

#: The same detector with its size band narrowed to match ours, so that a
#: comparison isolates the *method* rather than the size convention.
#:
#: 7.1 um is the diameter of a 40 um^2 disc (our `min_area_um2`); 50.5 um is the
#: diameter of a 2000 um^2 disc (our `max_area_um2`). Nothing else is touched --
#: the colour rule, the shape rule and the watershed stay exactly as published,
#: because those are the parts worth getting a second opinion from.
ADAPTED = replace(
    PUBLISHED, min_diameter=7.1, max_diameter=50.5, preset="adapted"
)

PRESETS = {"published": PUBLISHED, "adapted": ADAPTED}


def um2_to_diameter_um(area_um2: float) -> float:
    """Diameter of the disc with this area -- how our area cutoffs map to theirs."""
    return 2.0 * float(np.sqrt(area_um2 / np.pi))


def detect_fat(
    rgb: np.ndarray,
    tissue_mask: np.ndarray | None,
    mpp: float,
    cfg: LiverquantConfig = PUBLISHED,
) -> np.ndarray:
    """Run liverquant on one tile. Returns a boolean fat mask, their geometry.

    `rgb` is uint8 HxWx3. `tissue_mask` is a boolean array of the same shape as
    the tile, restricting the search exactly as it does for our own detector --
    without it the off-tissue background of an edge tile is a very large, very
    white, very round object and both detectors would have to be defended
    against it separately.
    """
    if not AVAILABLE:
        raise RuntimeError(
            "the `liverquant` package is not importable "
            f"({IMPORT_ERROR}). Install with: pip install --no-deps liverquant "
            "cv2geojson geojson"
        )
    if rgb.dtype != np.uint8:
        raise TypeError(f"rgb must be uint8, got {rgb.dtype}")

    # Their API wants 0/255 uint8, and `None` rather than an all-true mask.
    mask = None
    if tissue_mask is not None:
        if tissue_mask.shape != rgb.shape[:2]:
            raise ValueError(
                f"tissue_mask {tissue_mask.shape} does not match tile "
                f"{rgb.shape[:2]}"
            )
        if not tissue_mask.any():
            return np.zeros(rgb.shape[:2], dtype=bool)
        mask = (tissue_mask.astype(np.uint8)) * 255

    out = _detect_fat_globules(
        rgb,
        mask=mask,
        lowerb=list(cfg.lowerb),
        upperb=list(cfg.upperb),
        overlap=0,
        resolution=float(mpp),
        min_diameter=float(cfg.min_diameter),
        max_diameter=float(cfg.max_diameter),
    )
    return np.asarray(out) > 0
