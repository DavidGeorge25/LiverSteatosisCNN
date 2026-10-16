"""Fat droplet pseudo-labeling.

Lipid dissolves out during processing, so fat droplets are white/clear voids in
an H&E section. Thresholding for white finds them -- along with vein lumens,
sinusoids, tears, and the tissue-edge gap. Shape filters separate the two:
droplets are round and convex, the false positives are elongated or irregular.

Every filter is expressed in physical units (square microns) via the slide's
MPP, so a parameter means the same thing regardless of magnification.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes, distance_transform_edt
from skimage.filters import threshold_otsu
from skimage.measure import label, regionprops
from skimage.morphology import disk, h_maxima
from skimage.segmentation import watershed

from .config import FatConfig

MACRO = "macro"
MICRO = "micro"


@dataclass(frozen=True)
class Droplet:
    """One accepted connected component."""

    klass: str  # MACRO | MICRO
    area_um2: float
    equivalent_diameter_um: float
    circularity: float
    solidity: float
    centroid_x: float  # tile-local pixels
    centroid_y: float
    touches_border: bool


@dataclass
class FatResult:
    """Per-tile fat detection output."""

    macro_mask: np.ndarray
    micro_mask: np.ndarray
    droplets: list[Droplet]
    tissue_area_um2: float
    threshold: float
    rejected: dict[str, int] = field(default_factory=dict)
    # Border-touching components that PASSED every other filter. Reported
    # whether or not exclude_border is on, so the tradeoff is visible.
    border_count: int = 0
    border_area_um2: float = 0.0
    border_excluded: bool = False
    include_micro: bool = False

    # ---- masks ----------------------------------------------------------

    @property
    def label_mask(self) -> np.ndarray:
        """The pseudo-label actually exported.

        `micro_mask` is always populated so QC can show both classes; whether
        micro is part of the training label is a separate decision.
        """
        return self.macro_mask | self.micro_mask if self.include_micro else self.macro_mask

    # ---- per-class aggregates -------------------------------------------

    def _of(self, klass: str) -> list[Droplet]:
        return [d for d in self.droplets if d.klass == klass]

    def count(self, klass: str | None = None) -> int:
        return len(self.droplets if klass is None else self._of(klass))

    def area_um2(self, klass: str | None = None) -> float:
        ds = self.droplets if klass is None else self._of(klass)
        return float(sum(d.area_um2 for d in ds))

    def fat_fraction(self, klass: str | None = None) -> float:
        """Droplet area as a fraction of TISSUE area in the tile."""
        if self.tissue_area_um2 <= 0:
            return 0.0
        return self.area_um2(klass) / self.tissue_area_um2

    def mean_area_um2(self, klass: str | None = None) -> float:
        ds = self.droplets if klass is None else self._of(klass)
        return float(np.mean([d.area_um2 for d in ds])) if ds else 0.0

    def median_area_um2(self, klass: str | None = None) -> float:
        ds = self.droplets if klass is None else self._of(klass)
        return float(np.median([d.area_um2 for d in ds])) if ds else 0.0

    def areas(self, klass: str | None = None) -> np.ndarray:
        ds = self.droplets if klass is None else self._of(klass)
        return np.array([d.area_um2 for d in ds], dtype=float)


def _circularity(area_px: float, perimeter_px: float) -> float:
    """4*pi*A / P^2. Dimensionless, so pixel units are fine (MPP is isotropic).
    Approaches 1 for a perfect disc; low for elongated or ragged shapes."""
    if perimeter_px <= 0:
        return 0.0
    return float(4.0 * np.pi * area_px / (perimeter_px**2))


def _equiv_diameter_px(region) -> float:
    """scikit-image 0.26 renamed `equivalent_diameter` to
    `equivalent_diameter_area`."""
    try:
        return float(region.equivalent_diameter_area)
    except AttributeError:
        return float(region.equivalent_diameter)


def erythrocyte_mask(rgb: np.ndarray) -> np.ndarray:
    """Red blood cells: strongly eosinophilic, and free of hematoxylin.

    Used as positive evidence that a white region is a vessel lumen rather
    than a fat droplet. A droplet sits inside a hepatocyte and cannot contain
    red cells; a vein, a portal vessel or a dilated sinusoid routinely does.

    Deliberately strict, and strict in a specific direction. A loose version
    finds eosinophilic *cytoplasm*, which is everywhere, and would then reject
    real droplets on the fattiest tissue -- the worst available direction for
    the error, since it would remove signal exactly where signal is. The first
    draft of this made that mistake and read HIGHER around MASH droplets than
    around CCl4 false positives.

    The separation that works is the green channel. Red cells are dark in G
    while pink cytoplasm is not, so `r - g` is large for the first and
    moderate for the second; requiring G to be dark as well as R to be high
    is what excludes cytoplasm. Everything here is a ratio or a difference
    between channels rather than an absolute level, which is what lets it
    survive a staining run it was not tuned on -- see LIMITATIONS.md §11 on
    absolute-unit thresholds being the component most likely to fail.
    """
    r = rgb[..., 0].astype(np.int16)
    g = rgb[..., 1].astype(np.int16)
    b = rgb[..., 2].astype(np.int16)
    m = (r > 120) & (g < 130) & (r - g > 70) & (r - b > 55)

    # A 3x3 opening, because the raw test also lights up a one-pixel filigree
    # along the rim of every white vacuole. That is chroma interpolation at a
    # hard dark/light edge in the slide's JPEG, not blood, and it is the one
    # place this mask could cost real signal: a ring of it inside a small
    # droplet is a few percent of that droplet's pixels, which is enough to
    # trip an area-fraction rule. A red cell is 6-8 um -- 12 to 16 px at this
    # resolution -- so nothing real is at risk from removing single pixels.
    return cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN,
                            np.ones((3, 3), np.uint8)).astype(bool)


def _lumen_mask(white: np.ndarray, cfg: FatConfig,
                um2_per_px: float) -> np.ndarray:
    """White objects too large to be a macrovesicular droplet.

    `max_area_um2` already rejects these as `too_large` on their own account.
    The reason to name them separately is what sits NEXT to them: a bay on a
    vein wall, or the round end of a lumen pinched off by the opening, is a
    space rather than a droplet no matter how round it looks in isolation.
    """
    if cfg.lumen_min_area_um2 <= 0:
        return np.zeros_like(white, dtype=bool)
    lab = label(white)
    out = np.zeros_like(white, dtype=bool)
    if lab.max() == 0:
        return out
    areas = np.bincount(lab.ravel()) * um2_per_px
    big = np.flatnonzero(areas >= cfg.lumen_min_area_um2)
    big = big[big > 0]
    if big.size:
        out = np.isin(lab, big)
    return out


def _white_mask(rgb: np.ndarray, cfg: FatConfig) -> tuple[np.ndarray, float]:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if cfg.method == "fixed":
        thresh = float(cfg.white_threshold)
    elif cfg.method == "otsu":
        # Degenerate on a uniform tile; fall back to the fixed cutoff.
        thresh = float(threshold_otsu(gray)) if gray.min() != gray.max() else float(
            cfg.white_threshold
        )
    else:
        raise ValueError(f"fat.method must be 'fixed' or 'otsu', got {cfg.method!r}")
    return gray >= thresh, thresh


def _droplet_shaped(mask: np.ndarray, cfg: FatConfig) -> bool:
    """Would this piece pass the macro shape tests on its own?"""
    props = regionprops(mask.astype(np.uint8))
    if not props:
        return False
    r = props[0]
    return (_circularity(r.area, r.perimeter) >= cfg.circularity_min
            and r.solidity >= cfg.solidity_min
            and r.eccentricity <= cfg.max_eccentricity)


def _neck_ratio(ws: np.ndarray, m: np.ndarray, parts) -> float:
    """Largest (cut length / smaller piece's equivalent diameter) over every
    pair of adjacent pieces. The cut is counted as the pixels of one piece
    4-adjacent to the other -- in pixels, like the diameter, so the ratio is
    unit-free."""
    worst = 0.0
    sub = np.where(m, ws, 0)
    for i, a in enumerate(parts):
        ma = sub == a
        grown = cv2.dilate(ma.astype(np.uint8), np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.uint8)).astype(bool)
        for b in parts[i + 1:]:
            mb = sub == b
            cut = int((grown & mb).sum())
            if cut == 0:
                continue
            d = min(np.sqrt(4 * ma.sum() / np.pi), np.sqrt(4 * mb.sum() / np.pi))
            worst = max(worst, cut / max(d, 1e-6))
    return worst


def split_touching(white: np.ndarray, cfg: FatConfig,
                   um2_per_px: float) -> tuple[np.ndarray, int]:
    """Label `white`, splitting components that are two or more droplets fused.

    Returns (labels, n_split). `n_split` counts components that came apart, so
    a run can report how often this fired instead of leaving it to be inferred
    from a shifted mean.

    The method is the standard distance-transform watershed, with two guards
    that do the actual work:

    **Depth, not distance, chooses the seeds.** `h_maxima` keeps a maximum only
    if it stands `h` above the saddle connecting it to any taller one. A single
    droplet with a scalloped border produces a ridge of shallow maxima and
    collapses to one seed; two fused droplets produce two peaks separated by a
    genuine notch at their waist. Using `peak_local_max` with a minimum
    separation instead would key on how far apart the bumps are, which for a
    large droplet is exactly the wrong question -- the bigger the droplet, the
    more its boundary noise looks like a second droplet.

    **Small components are not offered to it at all.** A component the size of
    one droplet cannot be two, and letting the watershed try can only damage a
    class that is already right.

    No `watershed_line`, so every pixel of the input keeps a label and the
    total fat area is unchanged by splitting -- only its partition into
    droplets moves. That matters because area is the reported quantity and
    droplet count is the diagnostic; if splitting could quietly delete boundary
    pixels the two would drift apart and the fat fraction would look like it
    had responded to something biological.
    """
    base = label(white)
    if base.max() == 0:
        return base, 0

    px_per_um = 1.0 / np.sqrt(um2_per_px)
    depth_px = max(cfg.watershed_min_depth_um * px_per_um, 1e-6)
    floor_um2 = cfg.watershed_min_area_um2 or (2.0 * cfg.min_area_um2)
    floor_px = floor_um2 / um2_per_px

    # Only the components big enough to be a merge go to the watershed; the
    # rest are copied through untouched.
    big = np.zeros_like(white, dtype=bool)
    for r in regionprops(base):
        if r.area >= floor_px:
            big[base == r.label] = True
    if not big.any():
        return base, 0

    dist = distance_transform_edt(big).astype(np.float32)
    seeds = label(h_maxima(dist, depth_px))
    if seeds.max() == 0:
        return base, 0
    ws = watershed(-dist, markers=seeds, mask=big)

    # Stitch: untouched components keep their identity, split ones are
    # renumbered. A big component the seeding missed entirely (possible when
    # its distance transform is flat) falls back to one label rather than
    # vanishing -- losing it would remove real fat area and look like the
    # split had improved specificity.
    out = np.zeros_like(base)
    nxt, n_split = 1, 0
    for r in regionprops(base):
        m = base == r.label
        if r.area < floor_px:
            out[m] = nxt; nxt += 1
            continue
        parts = np.unique(ws[m])
        parts = parts[parts > 0]
        if len(parts) == 0:
            out[m] = nxt; nxt += 1
            continue
        if len(parts) > 1 and (
                (cfg.watershed_require_all_round and not all(
                    _droplet_shaped(m & (ws == pl), cfg) for pl in parts))
                or (cfg.watershed_max_neck_ratio > 0 and
                    _neck_ratio(ws, m, parts) > cfg.watershed_max_neck_ratio)):
            # The split does not explain the shape: keep the region whole.
            out[m] = nxt; nxt += 1
            continue
        for pl in parts:
            out[m & (ws == pl)] = nxt; nxt += 1
        if len(parts) > 1:
            n_split += 1
    return out, n_split


@dataclass(frozen=True)
class Component:
    """One connected white region, before any shape filtering."""

    label: int
    area_um2: float
    circularity: float
    solidity: float
    # Eccentricity of the best-fit ellipse: 0 is a circle, 1 a line segment.
    # Circularity (4*pi*A/P^2) is dominated by boundary raggedness and barely
    # responds to elongation -- a smooth 2.5:1 ellipse still scores ~0.87 --
    # so vessel lumens need this separate measure to be rejected on shape.
    eccentricity: float
    equivalent_diameter_um: float
    centroid_x: float
    centroid_y: float
    touches_border: bool

    # ---- evidence that this is a space rather than a droplet -----------
    #
    # The three fields below answer a different question from the shape
    # measures above. Shape asks "could this be a droplet"; these ask "is
    # there positive evidence that it is a lumen". A vessel cut at its
    # narrowest is round, and a bay on a vein wall is round, so shape alone
    # cannot reach them. All three default to the inert value so a
    # `Component` built without them behaves exactly as before.
    #
    # Fraction of the component's pixels that are red blood cells.
    erythrocyte_fraction: float = 0.0
    # Most of this component lies inside a RAW white object too large to be a
    # droplet -- measured before the morphology, so a bay and the vein it opens
    # onto are still one object however thin the neck between them was.
    fused_to_lumen: bool = False
    # Merges into such an object when the white threshold is relaxed. A
    # droplet is walled in by stained cytoplasm and stays put; a lumen is
    # continuous with the sinusoidal space through pixels only just below the
    # cutoff, so it floods as soon as the cutoff moves.
    floods_to_lumen: bool = False
    # Interior evidence, see FatConfig. Inert defaults again: 0 std and 0
    # content never trip a rule, so a Component built without them behaves
    # exactly as before.
    interior_std: float = 0.0
    interior_content: float = 0.0
    # Nuclei centred just outside the wall -- endothelium. See FatConfig.
    wall_nuclei: int = 0


@dataclass
class ComponentSet:
    """All candidate components in a tile, plus the label image they index."""

    labels: np.ndarray
    components: list[Component]
    threshold: float
    tissue_area_um2: float
    # How many white components the watershed came apart into more than one
    # droplet. 0 when splitting is off, and 0 when it is on and fired nowhere.
    n_split: int = 0
    # Tile-local (x0, y0, x1, y1) this tile is responsible for under
    # `tiling.own_centre`, or None when it owns all of itself. When set,
    # `tissue_area_um2` above is already scoped to it, and `classify`'s callers
    # drop components whose centroid falls outside -- the two must move
    # together or the fraction is numerator and denominator from different
    # regions.
    own: tuple[int, int, int, int] | None = None

    def owns(self, c: "Component") -> bool:
        """Is this component this tile's to count?"""
        if self.own is None:
            return True
        x0, y0, x1, y1 = self.own
        return x0 <= c.centroid_x < x1 and y0 <= c.centroid_y < y1


def extract_components(
    rgb: np.ndarray,
    tissue_mask: np.ndarray,
    cfg: FatConfig,
    um2_per_px: float,
    own: tuple[int, int, int, int] | None = None,
) -> ComponentSet:
    """Threshold, clean up, and measure every white region in a tile.

    This is the expensive half of detection and depends only on the threshold
    and morphology settings -- not on the area/shape cutoffs. Parameter sweeps
    over the shape filters can therefore extract once and re-classify cheaply.
    """
    white, thresh = _white_mask(rgb, cfg)
    white &= tissue_mask

    # Kept before the morphology runs, because the lumen rules below are
    # questions about the SPACE, and the opening is what destroys the evidence:
    # its whole job is to pinch a bay off the vein it belongs to, after which
    # the bay is a separate round component and nothing downstream can tell it
    # was ever attached.
    raw_white = white.copy()

    # Opening removes speckle and pinches apart droplets joined by a thin
    # bridge; closing then repairs ragged droplet borders.
    if cfg.open_radius_px > 0:
        white = cv2.morphologyEx(
            white.astype(np.uint8), cv2.MORPH_OPEN,
            disk(cfg.open_radius_px).astype(np.uint8),
        ).astype(bool)
    if cfg.close_radius_px > 0:
        white = cv2.morphologyEx(
            white.astype(np.uint8), cv2.MORPH_CLOSE,
            disk(cfg.close_radius_px).astype(np.uint8),
        ).astype(bool)

    # Droplets often contain a compressed nucleus or debris speck.
    if cfg.fill_holes:
        white = binary_fill_holes(white)

    h, w = white.shape
    if cfg.watershed:
        labels, n_split = split_touching(white, cfg, um2_per_px)
    else:
        labels, n_split = label(white), 0

    # ---- lumen evidence, measured once for the whole tile ---------------
    #
    # Computed here rather than in `classify` because all of it depends on the
    # image and the white threshold, and none of it on the area/shape cutoffs.
    # That keeps the ensemble's economics intact: `extract_components` still
    # runs once per distinct `white_threshold`, and each member's verdict is
    # still a cheap per-component lookup.
    want_ery = cfg.reject_erythrocyte_fraction > 0
    want_lumen = cfg.lumen_min_area_um2 > 0 and (
        cfg.reject_fused_to_lumen or cfg.reject_flooding_to_lumen)
    ery = erythrocyte_mask(rgb) if want_ery else None

    lumen = flood_of = None
    if want_lumen:
        # Measured on the RAW white, so a bay and the vein it opens onto are
        # still one object here however thin the neck between them was. A
        # component is then "fused" when it lies inside such an object: not
        # "next to something big" but "a piece of something that cannot be
        # fat". Adjacency in the cleaned mask would be the wrong test -- after
        # the opening there is a gap there by construction.
        lumen = _lumen_mask(raw_white, cfg, um2_per_px)
        if cfg.reject_flooding_to_lumen:
            # Relax the threshold and see which components land inside an
            # object too large to be fat. `_white_mask` is not reused because
            # the relaxed pass must not inherit the morphology -- the question
            # is about connectivity in the raw intensity, and an opening would
            # pinch exactly the thin necks that carry the answer.
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            loose = (gray >= max(0, thresh - cfg.flood_drop_gray)) & tissue_mask
            loose_lab = label(loose)
            loose_area = np.bincount(loose_lab.ravel()) * um2_per_px
            flood_of = (loose_lab, loose_area)

    # Interior evidence, measured only when a rule will read it. One erosion
    # for the whole tile rather than one per component: the eroded label image
    # restricted to a component IS that component eroded, because erosion of
    # a union of disjoint regions is the union of their erosions only up to
    # where they touch -- and touching components are already one label.
    want_interior = cfg.reject_interior_std > 0 or cfg.reject_interior_content > 0
    gray_t = core = None
    if want_interior:
        gray_t = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        core = cv2.erode((labels > 0).astype(np.uint8), disk(2).astype(np.uint8)).astype(bool)

    # Wall nuclei: hematoxylin blobs of nucleus size, by centroid. Only
    # macro-sized components are asked, since only they can be rejected for it.
    want_wall = cfg.reject_wall_nuclei > 0
    nuc_pts = None
    if want_wall:
        g8 = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        rr = rgb[..., 0].astype(np.int16); bb = rgb[..., 2].astype(np.int16)
        nm = cv2.morphologyEx(((g8 < 125) & (bb > rr - 25)).astype(np.uint8),
                              cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        nuc_pts = np.array([p.centroid for p in regionprops(label(nm))
                            if 6 <= p.area * um2_per_px <= 90]).reshape(-1, 2)
        wall_px = int(np.ceil(cfg.wall_nucleus_um / np.sqrt(um2_per_px)))
        wall_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * wall_px + 1, 2 * wall_px + 1))

    components: list[Component] = []
    for r in regionprops(labels):
        min_row, min_col, max_row, max_col = r.bbox
        m = None
        ery_frac = 0.0
        if want_ery:
            sub = labels[min_row:max_row, min_col:max_col]
            m = sub == r.label
            ery_frac = float(ery[min_row:max_row, min_col:max_col][m].mean())

        fused = False
        if lumen is not None and cfg.reject_fused_to_lumen:
            if m is None:
                sub = labels[min_row:max_row, min_col:max_col]
                m = sub == r.label
            # A majority, not a single pixel: the closing and `fill_holes` push
            # a component a little past the raw white it came from, so a
            # droplet that merely abuts a vein wall would otherwise pick up a
            # few of the vein's pixels and be thrown away with it.
            fused = bool(lumen[min_row:max_row, min_col:max_col][m].mean() > 0.5)

        floods = False
        if flood_of is not None:
            loose_lab, loose_area = flood_of
            if m is None:
                sub = labels[min_row:max_row, min_col:max_col]
                m = sub == r.label
            ids = loose_lab[min_row:max_row, min_col:max_col][m]
            ids = ids[ids > 0]
            if ids.size:
                # The label covering most of the component, so a stray pixel
                # of a neighbouring region cannot decide this.
                vals, cnt = np.unique(ids, return_counts=True)
                floods = bool(loose_area[vals[cnt.argmax()]]
                              >= cfg.lumen_min_area_um2)

        i_std = i_content = 0.0
        if want_interior:
            if m is None:
                sub = labels[min_row:max_row, min_col:max_col]
                m = sub == r.label
            g = gray_t[min_row:max_row, min_col:max_col]
            inner = m & core[min_row:max_row, min_col:max_col]
            body = inner if inner.sum() >= 5 else m
            i_std = float(g[body].std())
            # On the eroded core, not the whole component: the closing and
            # fill_holes both push a component a pixel or two past the white
            # it came from, so its rim is below threshold by construction and
            # would read as "content" on every droplet.
            i_content = float((g[body] < thresh).mean())

        n_wall = 0
        if want_wall and nuc_pts.size and cfg.min_area_um2 <= r.area * um2_per_px <= cfg.max_area_um2:
            y0, x0 = max(0, min_row - wall_px), max(0, min_col - wall_px)
            y1, x1 = min(h, max_row + wall_px), min(w, max_col + wall_px)
            own_m = labels[y0:y1, x0:x1] == r.label
            ring = cv2.dilate(own_m.astype(np.uint8), wall_k).astype(bool) & ~own_m
            sel = ((nuc_pts[:, 0] >= y0) & (nuc_pts[:, 0] < y1)
                   & (nuc_pts[:, 1] >= x0) & (nuc_pts[:, 1] < x1))
            pts = nuc_pts[sel].astype(int)
            if pts.size:
                n_wall = int(ring[pts[:, 0] - y0, pts[:, 1] - x0].sum())

        components.append(
            Component(
                label=int(r.label),
                area_um2=r.area * um2_per_px,
                circularity=_circularity(r.area, r.perimeter),
                solidity=float(r.solidity),
                eccentricity=float(r.eccentricity),
                equivalent_diameter_um=_equiv_diameter_px(r) * np.sqrt(um2_per_px),
                centroid_x=float(r.centroid[1]),
                centroid_y=float(r.centroid[0]),
                touches_border=(
                    min_row == 0 or min_col == 0 or max_row == h or max_col == w
                ),
                erythrocyte_fraction=ery_frac,
                fused_to_lumen=fused,
                floods_to_lumen=floods,
                interior_std=i_std,
                interior_content=i_content,
                wall_nuclei=n_wall,
            )
        )

    # Under ownership the denominator is the owned box, not the whole tile --
    # the numerator is already restricted to it by the centroid test, and a
    # fraction taken over two different regions is meaningless.
    if own is None:
        tissue_px = float(tissue_mask.sum())
    else:
        x0, y0, x1, y1 = own
        tissue_px = float(tissue_mask[y0:y1, x0:x1].sum())

    return ComponentSet(
        labels=labels,
        components=components,
        threshold=thresh,
        tissue_area_um2=tissue_px * um2_per_px,
        n_split=n_split,
        own=own,
    )


def _lumen_guarded(c: Component, cfg: FatConfig) -> bool:
    """Is this component too obviously a droplet for the lumen rules to reject?

    All three thresholds must be set; any at 0 disables the guard entirely,
    which is the default. Callers have already applied the erythrocyte test,
    which the guard never overrides.
    """
    if not (cfg.lumen_guard_circularity > 0 and cfg.lumen_guard_solidity > 0
            and cfg.lumen_guard_max_area_um2 > 0):
        return False
    return (c.area_um2 <= cfg.lumen_guard_max_area_um2
            and c.circularity >= cfg.lumen_guard_circularity
            and c.solidity >= cfg.lumen_guard_solidity)


def classify(c: Component, cfg: FatConfig) -> tuple[str | None, str | None]:
    """Assign a component to MACRO / MICRO, or reject it.

    Returns (class, rejection_reason); exactly one is non-None.
    """
    if cfg.min_area_um2 <= c.area_um2 <= cfg.max_area_um2:
        if c.circularity < cfg.circularity_min:
            return None, "low_circularity"
        if c.solidity < cfg.solidity_min:
            return None, "low_solidity"
        if c.eccentricity > cfg.max_eccentricity:
            return None, "elongated"
        # The lumen rules come after the shape rules, so the counts stay
        # comparable with every run recorded before they existed: a component
        # shape already rejected is still attributed to shape.
        if (cfg.reject_erythrocyte_fraction > 0
                and c.erythrocyte_fraction >= cfg.reject_erythrocyte_fraction):
            return None, "erythrocytes"
        # Interior evidence is about the object itself, like the erythrocyte
        # test, so the lumen guard below does not override it either.
        if cfg.reject_interior_content > 0 and c.interior_content > cfg.reject_interior_content:
            return None, "interior_content"
        if cfg.reject_interior_std > 0 and c.interior_std > cfg.reject_interior_std:
            return None, "interior_texture"
        if cfg.reject_wall_nuclei > 0 and c.wall_nuclei >= cfg.reject_wall_nuclei:
            return None, "endothelium"
        # The lumen rules read the neighbourhood; the guard reads the object.
        # Where the object itself is unambiguously a droplet -- round, convex,
        # no bigger than the hepatocyte containing it, no red cells -- what is
        # next to it does not get to overrule that. See FatConfig.
        if not _lumen_guarded(c, cfg):
            if cfg.reject_fused_to_lumen and c.fused_to_lumen:
                return None, "lumen_fused"
            if cfg.reject_flooding_to_lumen and c.floods_to_lumen:
                return None, "lumen_flood"
        return MACRO, None
    if cfg.micro_min_area_um2 <= c.area_um2 < cfg.min_area_um2:
        # Below the macro cutoff -> microvesicular candidate. Always measured;
        # `include_microvesicular` only decides whether it is written into the
        # exported pseudo-label.
        if c.circularity < cfg.micro_circularity_min:
            return None, "low_circularity"
        if c.solidity < cfg.micro_solidity_min:
            return None, "low_solidity"
        return MICRO, None
    if c.area_um2 > cfg.max_area_um2:
        return None, "too_large"
    return None, "too_small"


@dataclass
class Tally:
    """Scalar aggregate of a tile's components -- no masks allocated.

    `build_result` paints every accepted component into a full-size mask, which
    is the bulk of the cost when a parameter sweep re-classifies the same tile
    dozens of times. Sweeps and cohort surveys only need the numbers, so they
    use this instead; it is additive across tiles.
    """

    tissue_area_um2: float = 0.0
    macro_count: int = 0
    micro_count: int = 0
    macro_area_um2: float = 0.0
    micro_area_um2: float = 0.0
    border_count: int = 0
    border_area_um2: float = 0.0
    tiles: int = 0
    rejected: dict[str, int] = field(default_factory=dict)

    def __iadd__(self, other: "Tally") -> "Tally":
        self.tissue_area_um2 += other.tissue_area_um2
        self.macro_count += other.macro_count
        self.micro_count += other.micro_count
        self.macro_area_um2 += other.macro_area_um2
        self.micro_area_um2 += other.micro_area_um2
        self.border_count += other.border_count
        self.border_area_um2 += other.border_area_um2
        self.tiles += other.tiles
        for k, v in other.rejected.items():
            self.rejected[k] = self.rejected.get(k, 0) + v
        return self

    def _frac(self, area: float) -> float:
        return area / self.tissue_area_um2 if self.tissue_area_um2 > 0 else 0.0

    @property
    def macro_fraction(self) -> float:
        return self._frac(self.macro_area_um2)

    @property
    def micro_fraction(self) -> float:
        return self._frac(self.micro_area_um2)

    @property
    def total_fraction(self) -> float:
        return self._frac(self.macro_area_um2 + self.micro_area_um2)


def tally(cset: ComponentSet, cfg: FatConfig) -> Tally:
    """Classify components and accumulate scalars only. Mirrors `build_result`
    exactly -- same `classify`, same border handling -- minus the masks."""
    t = Tally(tissue_area_um2=cset.tissue_area_um2, tiles=1)
    for c in cset.components:
        # Not this tile's to count: a neighbour owns it and will. Tested before
        # `classify` so ownership does not distort the rejection counts either
        # -- a component rejected in four overlapping views would otherwise be
        # counted as four rejections.
        if not cset.owns(c):
            continue
        klass, reason = classify(c, cfg)
        if klass is None:
            t.rejected[reason] = t.rejected.get(reason, 0) + 1
            continue
        if c.touches_border:
            t.border_count += 1
            t.border_area_um2 += c.area_um2
            if cfg.exclude_border:
                t.rejected["border"] = t.rejected.get("border", 0) + 1
                continue
        if klass == MACRO:
            t.macro_count += 1
            t.macro_area_um2 += c.area_um2
        else:
            t.micro_count += 1
            t.micro_area_um2 += c.area_um2
    return t


def detect_fat(
    rgb: np.ndarray,
    tissue_mask: np.ndarray,
    cfg: FatConfig,
    um2_per_px: float,
    own: tuple[int, int, int, int] | None = None,
) -> FatResult:
    """Detect fat droplets in a single tile.

    `tissue_mask` restricts the search to tissue, which removes the off-tissue
    background of edge tiles at the resolution of the tissue mask.

    `own` is `Tile.own` -- pass it whenever `tiling.own_centre` is set, or the
    flag is configured and silently does nothing, which is the failure mode
    this parameter exists to make impossible to reach by accident. Defaults to
    None so every existing caller keeps its current behaviour.
    """
    cset = extract_components(rgb, tissue_mask, cfg, um2_per_px, own=own)
    return build_result(cset, cfg)


def build_result(cset: ComponentSet, cfg: FatConfig) -> FatResult:
    """Apply the shape/area filters to already-measured components."""
    shape = cset.labels.shape
    macro = np.zeros(shape, dtype=bool)
    micro = np.zeros(shape, dtype=bool)
    droplets: list[Droplet] = []
    rejected = {
        "too_small": 0, "too_large": 0,
        "low_circularity": 0, "low_solidity": 0, "elongated": 0, "border": 0,
        "erythrocytes": 0, "lumen_fused": 0, "lumen_flood": 0,
        "interior_content": 0, "interior_texture": 0, "endothelium": 0,
    }
    border_count = 0
    border_area = 0.0

    for c in cset.components:
        # Owned by a neighbouring tile; see `tally`, which must skip the same
        # components or the two stop mirroring each other.
        if not cset.owns(c):
            continue
        klass, reason = classify(c, cfg)
        if klass is None:
            rejected[reason] += 1
            continue

        area_um2 = c.area_um2
        touches = c.touches_border
        if touches:
            border_count += 1
            border_area += area_um2
            if cfg.exclude_border:
                rejected["border"] += 1
                continue

        (macro if klass == MACRO else micro)[cset.labels == c.label] = True
        droplets.append(
            Droplet(klass, area_um2, c.equivalent_diameter_um,
                    c.circularity, c.solidity, c.centroid_x, c.centroid_y, touches)
        )

    return FatResult(
        macro_mask=macro,
        micro_mask=micro,
        droplets=droplets,
        tissue_area_um2=cset.tissue_area_um2,
        threshold=cset.threshold,
        rejected=rejected,
        border_count=border_count,
        border_area_um2=border_area,
        border_excluded=cfg.exclude_border,
        include_micro=cfg.include_microvesicular,
    )
