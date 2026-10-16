"""Lobular zonation: where in the lobule a point of tissue sits.

A liver lobule runs from the portal tracts at its corners to the central vein
at its middle, and the hepatocytes along that axis are metabolically different
-- zone 1 (periportal) oxidises fat, zone 3 (centrilobular) makes it. So *where*
the fat is carries information the fat fraction alone does not, and it is a
separate axis of what a pathologist reports: "zone 3 predominant", "azonal",
"panlobular".

The method is the one a pathologist uses at low power, made explicit:

  1. Find the vessel lumens -- large white spaces inside the tissue, too big to
     be a droplet. Level 1 (~2 um/px) is plenty: the smallest vein that matters
     is ~30 um across.
  2. Call each one PORTAL or CENTRAL from its collar. A portal tract carries a
     bile duct, an artery, connective tissue and its resident lymphocytes, so
     the ring just outside its lumen is dense in nuclei. A central vein is a
     thin-walled hole whose wall is the hepatocyte plate itself; its collar
     looks like parenchyma.
  3. For every tissue point, take its distance to the nearest portal lumen and
     to the nearest central one, and place it on the porto-central axis:

         z = d_portal / (d_portal + d_central)      0 = portal, 1 = central

     Thirds of z are zones 1, 2 and 3.

**Nothing here looks at fat.** The vessel calls read nuclear density in a ring
outside the lumen and never the droplet mask, and the lumen candidates are
size-gated well above any single droplet. That is the property that keeps a
zonal claim from being circular -- if the vessels were found by the fat, the
fat would be "near the vessels" by construction.

**What it cannot do.** It works on a 2D section, so a lobule cut obliquely has
its central vein missing from the plane, and the nearest one is in a different
lobule. Points far from every detected vessel are therefore left UNASSIGNED
rather than given a zone (`max_distance_um`), and the unassigned share is
reported so a slide with too few vessels is visible as one. And it has no
ground truth: the portal/central call is checked by eye on the QC overlay and
by the CCl4 cohort, whose injury is centrilobular by mechanism -- not by an
annotated vessel set, which does not exist yet.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes, distance_transform_edt
from skimage.filters import threshold_otsu
from skimage.measure import label, regionprops
from skimage.morphology import disk

from .slide import Slide
from .tissue import TissueMask

PORTAL = "portal"
CENTRAL = "central"

# Zone ids in the zone map. 0 is off tissue; UNASSIGNED is tissue too far from
# any vessel of one kind or the other to be placed on the axis.
OFF = 0
ZONE1, ZONE2, ZONE3 = 1, 2, 3
UNASSIGNED = 4
ZONE_NAMES = {ZONE1: "zone1", ZONE2: "zone2", ZONE3: "zone3", UNASSIGNED: "unassigned"}

# The continuous version of the zones: the porto-central axis in N_BINS equal
# steps. Three zones are what a pathologist reports; the profile is what shows
# whether a zonal difference is a gradient or a step at one end.
N_BINS = 10
NO_BIN = 255


@dataclass
class ZonationConfig:
    """The `zonation:` block. Off by default: every run recorded before it
    existed reproduces unchanged, and enabling it adds columns, never changes
    existing ones."""

    enabled: bool = False

    # Pyramid level the vessels are found at. Level 1 is a 4x downsample,
    # ~2 um/px on these slides -- a 30 um central vein is ~15 px across.
    level: int = 1

    # A lumen is white. Slightly above the droplet cutoff (210), because the
    # downsampled level blurs a thin vessel wall into the lumen next to it.
    white_threshold: int = 215

    # Smallest lumen that counts as a vessel. Above `fat.max_area_um2` (2000)
    # so no single droplet can qualify; a mouse central vein is 30-80 um
    # across, i.e. ~700-5000 um2, so this keeps the larger majority of them
    # and gives up the smallest. Missing a vein costs resolution on the axis,
    # which the distance cap below absorbs; calling a fat cluster a vein would
    # put fat "next to a vein" by construction, which nothing downstream can
    # detect. That asymmetry is why the floor sits high.
    min_lumen_area_um2: float = 2500.0

    # Confluent macrovesicular fat at level 1 is a cluster of round lobes --
    # low solidity at large area. A vessel lumen is one space. Components
    # below this solidity are dropped as probable fat clusters.
    min_lumen_solidity: float = 0.70

    # Each candidate is re-read at level 0 and kept only if its largest
    # single white component there is at least this share of its level-1
    # area. See `_confirm_lumen`.
    lumen_level0_share: float = 0.6

    # A lumen must hold at least this fraction of enclosed non-white material
    # (red cells, plasma, debris) -- a droplet is optically empty. Lumens of
    # at least `lumen_empty_exempt_um2` are exempt: no droplet is that big.
    # 0 disables. See `_confirm_lumen`.
    min_lumen_content: float = 0.003
    lumen_empty_exempt_um2: float = 6000.0

    # Reject a lumen when more than this fraction of its collar is red blood
    # cells -- round white holes in a blood pool passed every other test on
    # R25-079_14 (Jaya). 1.0 disables.
    max_collar_blood: float = 0.3
    # ...and only when that is also this multiple of the blood-coloured
    # fraction of the slide's parenchyma, so a stain whose eosin passes the
    # colour test everywhere does not lose its veins.
    collar_blood_over_parenchyma: float = 3.0

    # Width of the collar, measured outward from the lumen edge. Wide enough
    # to reach a bile duct sitting beside the portal vein, narrow enough that
    # the next lobule's parenchyma does not wash the signal out.
    collar_um: float = 40.0

    # The collar is compared to the parenchyma in a wider ring around the
    # same vessel, from `baseline_inner_um` to `baseline_outer_um` out. LOCAL,
    # not slide-wide: the first version used one baseline per slide and the
    # QC overlay showed portal calls on one half of a section and central on
    # the other -- a staining gradient across the glass, read as anatomy.
    baseline_inner_um: float = 100.0
    baseline_outer_um: float = 200.0

    # A collar pixel is "nuclear" when it is dark and blue -- hematoxylin.
    nucleus_gray_max: int = 130

    # Portal when the collar's nuclear density is at least this multiple of
    # the slide's own parenchyma. A ratio to the slide's own baseline, not an
    # absolute level, so a darker staining run does not turn every vein
    # portal (LIMITATIONS.md §11). When the slide's ratios are clearly
    # bimodal the Otsu split between the modes is used instead, never lower
    # than `portal_ratio_floor`.
    portal_ratio_min: float = 1.6
    portal_ratio_floor: float = 1.25

    # Grid the zone map is computed on. Fine enough that a tile (512 px,
    # ~254 um) spans ~16 cells, coarse enough that the distance transform over
    # a whole slide is instant.
    grid_um: float = 16.0

    # Points farther than this from the nearest portal OR nearest central
    # lumen are UNASSIGNED. A mouse lobule is ~0.5-0.8 mm across, so a point
    # more than this far from any vein of a kind is in a lobule whose vein
    # was not in the section.
    max_distance_um: float = 600.0

    # Place points with only one kind of vessel in reach, using the slide's
    # own measured porto-central length. See `zone_map`.
    one_sided: bool = True

    # Fewer vessels of either kind than this and the slide is not zoned at
    # all: every tissue point is UNASSIGNED and the reason is recorded.
    min_vessels_each: int = 3


@dataclass
class Vessel:
    """One lumen, with the evidence behind its call."""

    id: int
    kind: str  # PORTAL | CENTRAL
    area_um2: float
    centroid_x: float  # level-0 px
    centroid_y: float
    solidity: float
    collar_nuclear: float  # fraction of collar pixels that are hematoxylin
    portal_ratio: float  # collar_nuclear / the vessel's own surrounding parenchyma


@dataclass
class ZoneMap:
    """Zone id per grid cell, plus the geometry to map level-0 coords onto it."""

    zones: np.ndarray  # uint8, grid shape; OFF / ZONE1-3 / UNASSIGNED
    axis: np.ndarray  # float32, z in [0, 1]; NaN where not assigned
    cell_px: float  # level-0 pixels per grid cell
    vessels: list[Vessel] = field(default_factory=list)
    portal_cut: float = 0.0  # the portal_ratio threshold actually used
    baseline_nuclear: float = 0.0
    note: str = ""
    lobule_length_um: float = 0.0  # median d_portal + d_central, two-sided points
    two_sided_share: float = 0.0
    one_sided_share: float = 0.0

    @property
    def zoned(self) -> bool:
        return bool(((self.zones >= ZONE1) & (self.zones <= ZONE3)).any())

    def count(self, kind: str) -> int:
        return sum(v.kind == kind for v in self.vessels)

    def tile_zones(self, x0: int, y0: int, w: int, h: int) -> np.ndarray:
        """Zone id per pixel of a LEVEL-0 box, nearest-neighbour upsampled."""
        return self._tile_grid(self.zones, x0, y0, w, h)

    def tile_bins(self, x0: int, y0: int, w: int, h: int) -> np.ndarray:
        """Axis bin (0..N_BINS-1) per pixel of a LEVEL-0 box; NO_BIN where the
        point is not on the axis."""
        b = np.full(self.axis.shape, NO_BIN, np.uint8)
        ok = ~np.isnan(self.axis)
        b[ok] = np.minimum((self.axis[ok] * N_BINS).astype(np.int32), N_BINS - 1)
        return self._tile_grid(b, x0, y0, w, h, fill=NO_BIN)

    def _tile_grid(self, grid: np.ndarray, x0: int, y0: int, w: int, h: int,
                   fill: int = OFF) -> np.ndarray:
        c = self.cell_px
        gx0, gy0 = int(np.floor(x0 / c)), int(np.floor(y0 / c))
        gx1, gy1 = int(np.ceil((x0 + w) / c)), int(np.ceil((y0 + h) / c))
        gh, gw = grid.shape
        crop = np.full((max(1, gy1 - gy0), max(1, gx1 - gx0)), fill, np.uint8)
        sx0, sy0, sx1, sy1 = max(0, gx0), max(0, gy0), min(gw, gx1), min(gh, gy1)
        if sx1 > sx0 and sy1 > sy0:
            crop[sy0 - gy0:sy1 - gy0, sx0 - gx0:sx1 - gx0] = grid[sy0:sy1, sx0:sx1]
        # Map the grid crop onto exact pixels: the crop starts at gx0*c, which
        # is up to one cell before x0.
        big = cv2.resize(crop, (int(round(crop.shape[1] * c)), int(round(crop.shape[0] * c))),
                         interpolation=cv2.INTER_NEAREST)
        ox, oy = int(round(x0 - gx0 * c)), int(round(y0 - gy0 * c))
        out = np.full((h, w), fill, np.uint8)
        sub = big[oy:oy + h, ox:ox + w]
        out[:sub.shape[0], :sub.shape[1]] = sub
        return out

    def zone_at(self, x: float, y: float) -> int:
        """Zone id at a LEVEL-0 point."""
        gx, gy = int(x // self.cell_px), int(y // self.cell_px)
        gh, gw = self.zones.shape
        if 0 <= gx < gw and 0 <= gy < gh:
            return int(self.zones[gy, gx])
        return OFF


def blood_mask(rgb: np.ndarray) -> np.ndarray:
    """Red blood cells at level 1 -- the channel-difference rule of
    `features.steatosis.detect.erythrocyte_mask`, without its 3x3 opening.

    Not imported from there: core does not depend on a feature, and the
    opening is tuned for level 0, where it removes one-pixel JPEG filigree
    around droplets. At level 1 a red cell is only 3-4 px and the opening
    would take real cells with it. The question asked here is also coarser:
    not "is there a red cell" but "is this collar mostly blood".
    """
    r = rgb[..., 0].astype(np.int16)
    g = rgb[..., 1].astype(np.int16)
    b = rgb[..., 2].astype(np.int16)
    return (r > 120) & (g < 130) & (r - g > 70) & (r - b > 55)


def nuclear_mask(rgb: np.ndarray, gray_max: int) -> np.ndarray:
    """Hematoxylin: dark, and bluer than eosin-dense cytoplasm or red cells.

    The blue test is relative (`b > r - 30`), for the same reason every colour
    rule in this project is a channel difference: it is what survives a
    staining run it was not tuned on.
    """
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    r = rgb[..., 0].astype(np.int16)
    b = rgb[..., 2].astype(np.int16)
    return (gray <= gray_max) & (b > r - 30)


def _confirm_lumen(slide: Slide, r, cfg: ZonationConfig, downsample: float,
                   um_per_px: float) -> bool:
    """Is this level-1 white region a vessel lumen, judged at full resolution?

    Two tests, each aimed at one way fat passes for a vein at level 1:

    **One space, not many.** A cluster of packed droplets looks like one
    smooth white region at level 1; at level 0 the septa between droplets are
    resolved and it falls apart. Kept only if its largest single white
    component holds `lumen_level0_share` of its area.

    **Not empty.** A single GIANT droplet passes the first test -- it is one
    space -- and in batches whose droplets run past 2,500 um2 it is the
    commonest thing above the lumen floor (12 of 12 sampled "central veins"
    on R22--063-20). What separates it from a vein is that a droplet is
    optically empty, while a vein lumen nearly always holds something: red
    cells, plasma, a strand of debris. Measured on 139 vessels labelled by eye
    from nine batches (docs/STEATOSIS_ZONATION.md §2): every non-vessel had
    under 0.3% enclosed non-white material, and this rule removed 33 of 34 of
    them at the cost of 13 of 105 real veins. Lumens of at least
    `lumen_empty_exempt_um2` skip it -- no droplet is that large, and the
    largest veins are the ones most often washed clean.
    """
    r0, c0, r1, c1 = r.bbox
    x0, y0 = int(c0 * downsample), int(r0 * downsample)
    w, h = int((c1 - c0) * downsample), int((r1 - r0) * downsample)
    # Bound the read: lumens this big are large veins, never in doubt, and a
    # level-0 read of their whole bbox is the expensive case.
    if w * h > 4096 * 4096:
        return True
    rgb0 = slide.read_region((x0, y0), 0, (w, h))
    white0 = cv2.cvtColor(rgb0, cv2.COLOR_RGB2GRAY) >= cfg.white_threshold
    lab0 = label(white0)
    if lab0.max() == 0:
        return False
    counts = np.bincount(lab0.ravel())
    counts[0] = 0
    big = int(counts.argmax())
    lumen = binary_fill_holes(lab0 == big)
    area0 = r.area * downsample * downsample
    if lumen.sum() < cfg.lumen_level0_share * area0:
        return False
    if cfg.min_lumen_content > 0:
        um2_0 = (um_per_px / downsample) ** 2
        if lumen.sum() * um2_0 < cfg.lumen_empty_exempt_um2:
            content = float((lumen & (lab0 != big)).sum()) / float(lumen.sum())
            if content < cfg.min_lumen_content:
                return False
    return True


def find_vessels(rgb: np.ndarray, tissue: np.ndarray, cfg: ZonationConfig,
                 um_per_px: float, downsample: float,
                 slide: Slide | None = None) -> tuple[np.ndarray, list[Vessel], float, float]:
    """Lumens, their portal/central calls, and the label image they index.

    `rgb` and `tissue` are at the working level; `downsample` maps a working
    pixel to level 0 for the reported centroids. Returns (labels, vessels,
    portal_cut, baseline_nuclear).
    """
    um2_per_px = um_per_px ** 2
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    white = (gray >= cfg.white_threshold) & tissue
    # Fill holes, so red cells and debris floating in a lumen do not split
    # it. Deliberately NO closing: at level 1 a 2 px closing bridges the
    # one-micron septa between packed droplets, and on the fattiest slide the
    # first version called 92 droplet clusters "central veins" -- which would
    # have made zone 3 fatty by construction.
    white = binary_fill_holes(white) & tissue

    # A lumen must be enclosed by tissue. A white region that reaches the
    # tissue edge is the glass outside the section, a tear, or a fold.
    outside = cv2.dilate((~tissue).astype(np.uint8), disk(2).astype(np.uint8)).astype(bool)

    nuc = nuclear_mask(rgb, cfg.nucleus_gray_max)
    blood = blood_mask(rgb) if cfg.max_collar_blood < 1 else None
    lab = label(white)
    collar_px = max(1, int(round(cfg.collar_um / um_per_px)))
    kernel = disk(collar_px).astype(np.uint8)

    kept = np.zeros_like(lab)
    cands: list[tuple[int, object, float]] = []
    min_px = cfg.min_lumen_area_um2 / um2_per_px
    H, W = lab.shape
    for r in regionprops(lab):
        if r.area < min_px or r.solidity < cfg.min_lumen_solidity:
            continue
        r0, c0, r1, c1 = r.bbox
        if outside[r0:r1, c0:c1][r.image].any():
            continue
        if slide is not None and not _confirm_lumen(slide, r, cfg, downsample, um_per_px):
            continue
        # Collar: a band outward from the lumen edge, inside tissue, and not
        # inside some other lumen.
        p0, q0 = max(0, r0 - collar_px), max(0, c0 - collar_px)
        p1, q1 = min(H, r1 + collar_px), min(W, c1 + collar_px)
        me = lab[p0:p1, q0:q1] == r.label
        ring = cv2.dilate(me.astype(np.uint8), kernel).astype(bool) & ~me
        ring &= tissue[p0:p1, q0:q1] & ~white[p0:p1, q0:q1]
        if ring.sum() < 20:
            continue
        collar_blood = float(blood[p0:p1, q0:q1][ring].mean()) if blood is not None else 0.0
        frac = float(nuc[p0:p1, q0:q1][ring].mean())
        # Local baseline: a wider band around the same vessel.
        b0 = max(1, int(round(cfg.baseline_inner_um / um_per_px)))
        b1 = max(b0 + 1, int(round(cfg.baseline_outer_um / um_per_px)))
        P0, Q0 = max(0, r0 - b1), max(0, c0 - b1)
        P1, Q1 = min(H, r1 + b1), min(W, c1 + b1)
        me2 = (lab[P0:P1, Q0:Q1] == r.label).astype(np.uint8)
        band = (cv2.dilate(me2, disk(b1).astype(np.uint8)).astype(bool)
                & ~cv2.dilate(me2, disk(b0).astype(np.uint8)).astype(bool))
        band &= tissue[P0:P1, Q0:Q1] & ~white[P0:P1, Q0:Q1]
        local = float(nuc[P0:P1, Q0:Q1][band].mean()) if band.sum() > 50 else np.nan
        cands.append((r.label, r, frac, local, collar_blood))
        kept[lab == r.label] = len(cands)

    # The slide's own parenchyma: tissue that is neither lumen nor collar.
    near = cv2.dilate((kept > 0).astype(np.uint8), kernel).astype(bool)
    paren = tissue & ~white & ~near
    base = float(nuc[paren].mean()) if paren.any() else float(nuc[tissue].mean())
    base = max(base, 1e-6)

    # A lumen walled by blood is not a vessel: it is a hole in a haemorrhage,
    # or a globule in the clot filling a large vein. Judged against the
    # slide's OWN parenchyma, not as an absolute colour: the first version
    # used the absolute rule alone and on R22-354, whose eosin is red enough
    # to pass it, removed 27 of 46 vessels -- every one a real vein.
    if blood is not None and cands:
        p_blood = float(blood[paren].mean()) if paren.any() else 0.0
        keep = [c[4] <= cfg.max_collar_blood
                or c[4] < cfg.collar_blood_over_parenchyma * p_blood
                for c in cands]
        relabel = np.zeros(len(cands) + 1, kept.dtype)
        n = 0
        for i, k in enumerate(keep, start=1):
            if k:
                n += 1
                relabel[i] = n
        kept = relabel[kept]
        cands = [c for c, k in zip(cands, keep) if k]

    ratios = np.array([c[2] / (c[3] if c[3] == c[3] and c[3] > 0 else base)
                       for c in cands])
    cut = cfg.portal_ratio_min
    # Floored before the log: a collar with no nuclear pixel at all gives a
    # ratio of exactly 0, log -inf, and Otsu raises -- which took down three
    # whole Jaya slides, plain fat numbers included, in the first Fir run.
    logr = np.log(np.maximum(ratios, 1e-3))
    if len(ratios) >= 2 * cfg.min_vessels_each and np.ptp(logr) > 0:
        # Two populations is the expected case: let the slide place the split
        # between them, but never below the floor -- a slide whose vessels
        # are all central would otherwise have half of them called portal.
        otsu = float(np.exp(threshold_otsu(logr)))
        cut = max(cfg.portal_ratio_floor, otsu)

    vessels: list[Vessel] = []
    for i, ((_, r, frac, _l, _b), ratio) in enumerate(zip(cands, ratios), start=1):
        cy, cx = r.centroid
        vessels.append(Vessel(
            id=i,
            kind=PORTAL if ratio >= cut else CENTRAL,
            area_um2=float(r.area * um2_per_px),
            centroid_x=float(cx * downsample),
            centroid_y=float(cy * downsample),
            solidity=float(r.solidity),
            collar_nuclear=frac,
            portal_ratio=float(ratio),
        ))
    return kept, vessels, cut, base


def zone_map(slide: Slide, tissue: TissueMask, cfg: ZonationConfig) -> ZoneMap:
    """Find the vessels on a whole slide and build its zone map."""
    level = slide.resolve_level(cfg.level)
    rgb = slide.read_level(level)
    h, w = rgb.shape[:2]
    ds = float(slide.level_downsamples[level])
    um_px = float(np.sqrt(slide.um2_per_pixel(level)))
    tmask = tissue.upsample_to((w, h))

    labels, vessels, cut, base = find_vessels(rgb, tmask, cfg, um_px, ds, slide)
    del rgb

    # Down to the zoning grid. A cell is tissue if most of it is; a cell is
    # lumen of a kind if any of it is, so a narrow vein is not lost.
    step = max(1, int(round(cfg.grid_um / um_px)))
    gh, gw = int(np.ceil(h / step)), int(np.ceil(w / step))
    pad_h, pad_w = gh * step - h, gw * step - w

    def pool(a: np.ndarray, how: str) -> np.ndarray:
        a = np.pad(a, ((0, pad_h), (0, pad_w)))
        a = a.reshape(gh, step, gw, step)
        return a.mean(axis=(1, 3)) if how == "mean" else a.max(axis=(1, 3))

    kind_of = np.zeros(len(vessels) + 1, np.uint8)
    for v in vessels:
        kind_of[v.id] = 1 if v.kind == PORTAL else 2
    vk = kind_of[labels]
    portal_g = pool((vk == 1).astype(np.float32), "max") > 0
    central_g = pool((vk == 2).astype(np.float32), "max") > 0
    tissue_g = pool(tmask.astype(np.float32), "mean") >= 0.5
    tissue_g &= ~(portal_g | central_g)

    cell_um = step * um_px
    cell_px = step * ds
    zones = np.where(tissue_g, UNASSIGNED, OFF).astype(np.uint8)
    axis = np.full(zones.shape, np.nan, np.float32)

    n_p = sum(v.kind == PORTAL for v in vessels)
    n_c = len(vessels) - n_p
    if n_p < cfg.min_vessels_each or n_c < cfg.min_vessels_each:
        note = (f"not zoned: {n_p} portal / {n_c} central vessels, "
                f"need >= {cfg.min_vessels_each} of each")
        return ZoneMap(zones, axis, cell_px, vessels, cut, base, note)

    d_p = distance_transform_edt(~portal_g) * cell_um
    d_c = distance_transform_edt(~central_g) * cell_um
    near_p = d_p <= cfg.max_distance_um
    near_c = d_c <= cfg.max_distance_um

    # Two-sided: both kinds of vessel in reach, so the point's place on the
    # axis is measured, not assumed.
    both = tissue_g & near_p & near_c
    z = np.full(zones.shape, np.nan, np.float32)
    z[both] = (d_p / np.maximum(d_p + d_c, 1e-6))[both]

    # One-sided: only one kind in reach. Small portal tracts are the vessels
    # the lumen floor gives up (see `min_lumen_area_um2` -- lowering it turns
    # confluent fat into "central veins" by the thousand on the fattiest
    # slide), so without this most of a section would be unassigned. The
    # point is placed using the slide's OWN porto-central length, measured on
    # its two-sided points, not a textbook lobule size. Recorded separately
    # (`one_sided_share`) so a slide zoned mostly this way is visible as one.
    L = float(np.median((d_p + d_c)[both])) if both.sum() >= 50 else 0.0
    one = np.zeros_like(both)
    if L > 0 and cfg.one_sided:
        only_c = tissue_g & near_c & ~near_p
        only_p = tissue_g & near_p & ~near_c
        z[only_c] = np.clip(1.0 - d_c[only_c] / L, 0.0, 1.0)
        z[only_p] = np.clip(d_p[only_p] / L, 0.0, 1.0)
        one = only_c | only_p

    ok = both | one
    axis[ok] = z[ok]
    zones[ok & (z < 1 / 3)] = ZONE1
    zones[ok & (z >= 1 / 3) & (z < 2 / 3)] = ZONE2
    zones[ok & (z >= 2 / 3)] = ZONE3

    t = max(int(tissue_g.sum()), 1)
    note = (f"{n_p} portal / {n_c} central vessels (portal cut x{cut:.2f}); "
            f"porto-central length {L:.0f} um; tissue zoned two-sided "
            f"{both.sum() / t:.0%}, one-sided {one.sum() / t:.0%}, "
            f"unassigned {(zones == UNASSIGNED).sum() / t:.0%}")
    zm = ZoneMap(zones, axis, cell_px, vessels, cut, base, note)
    zm.lobule_length_um = L
    zm.two_sided_share = both.sum() / t
    zm.one_sided_share = one.sum() / t
    return zm


# --------------------------------------------------------------------------
# per-zone accounting
# --------------------------------------------------------------------------


@dataclass
class ZoneTally:
    """Tissue and fat area per zone, additive across tiles."""

    tissue_um2: dict[int, float] = field(default_factory=dict)
    fat_um2: dict[tuple[str, int], float] = field(default_factory=dict)
    # Same, per axis bin. Keys are bin indices 0..N_BINS-1.
    bin_tissue_um2: dict[int, float] = field(default_factory=dict)
    bin_fat_um2: dict[tuple[str, int], float] = field(default_factory=dict)

    def __iadd__(self, other: "ZoneTally") -> "ZoneTally":
        for mine, theirs in ((self.tissue_um2, other.tissue_um2),
                             (self.fat_um2, other.fat_um2),
                             (self.bin_tissue_um2, other.bin_tissue_um2),
                             (self.bin_fat_um2, other.bin_fat_um2)):
            for k, v in theirs.items():
                mine[k] = mine.get(k, 0.0) + v
        return self

    def add_bins(self, bins_px: np.ndarray, tissue_px: np.ndarray, um2_per_px: float) -> None:
        b = bins_px[tissue_px]
        for k, n in zip(*np.unique(b[b != NO_BIN], return_counts=True)):
            self.bin_tissue_um2[int(k)] = self.bin_tissue_um2.get(int(k), 0.0) + n * um2_per_px

    def add_bin_fat(self, klass: str, b: int, area_um2: float) -> None:
        if b != NO_BIN:
            self.bin_fat_um2[(klass, b)] = self.bin_fat_um2.get((klass, b), 0.0) + area_um2

    def profile(self, klass: str) -> np.ndarray:
        """Fat fraction per axis bin, portal (0) to central (N_BINS-1). NaN
        where a bin holds no tissue."""
        out = np.full(N_BINS, np.nan)
        for k in range(N_BINS):
            t = self.bin_tissue_um2.get(k, 0.0)
            if t > 0:
                out[k] = self.bin_fat_um2.get((klass, k), 0.0) / t
        return out

    def add_tissue(self, zones_px: np.ndarray, tissue_px: np.ndarray, um2_per_px: float) -> None:
        z = zones_px[tissue_px]
        for k, n in zip(*np.unique(z, return_counts=True)):
            k = int(k) if k != OFF else UNASSIGNED  # tissue the grid called glass
            self.tissue_um2[k] = self.tissue_um2.get(k, 0.0) + n * um2_per_px

    def add_fat(self, klass: str, zone: int, area_um2: float) -> None:
        zone = UNASSIGNED if zone == OFF else zone
        key = (klass, zone)
        self.fat_um2[key] = self.fat_um2.get(key, 0.0) + area_um2

    def summary(self, classes: tuple[str, ...]) -> dict[str, float]:
        """Flat columns: per-zone tissue, per-zone fat fraction, and where the
        fat is (each zone's share of the class's zoned fat)."""
        out: dict[str, float] = {}
        tot_t = sum(self.tissue_um2.values())
        for k, name in ZONE_NAMES.items():
            t = self.tissue_um2.get(k, 0.0)
            out[f"{name}_tissue_share"] = t / tot_t if tot_t else 0.0
        for klass in classes:
            zoned = sum(self.fat_um2.get((klass, k), 0.0) for k in (ZONE1, ZONE2, ZONE3))
            for k, name in ZONE_NAMES.items():
                t = self.tissue_um2.get(k, 0.0)
                f = self.fat_um2.get((klass, k), 0.0)
                out[f"{klass}_{name}_fraction"] = f / t if t else 0.0
                if k != UNASSIGNED:
                    out[f"{klass}_{name}_share"] = f / zoned if zoned else 0.0
            # The one-number summary: zone 3 fat density over zone 1. Above 1
            # is centrilobular-predominant, below 1 periportal. Undefined
            # (0) when zone 1 holds no tissue or no fat.
            f1 = out[f"{klass}_zone1_fraction"]
            out[f"{klass}_z3_over_z1"] = out[f"{klass}_zone3_fraction"] / f1 if f1 else 0.0
            for k, v in enumerate(self.profile(klass)):
                out[f"{klass}_axis{k}"] = v
        return out


def tally_tile(zmap: ZoneMap, x: int, y: int, size: int, tissue_px: np.ndarray,
               droplets, um2_per_px: float,
               own: tuple[int, int, int, int] | None = None) -> ZoneTally:
    """Zone accounting for one tile: its tissue by zone, its droplets by the
    zone their centroid falls in. Honours `own` the same way the fat tally
    does, or the zone fractions would be numerator and denominator over
    different regions."""
    zt = ZoneTally()
    zpx = zmap.tile_zones(x, y, size, size)
    t = tissue_px
    if own is not None:
        x0, y0, x1, y1 = own
        t = np.zeros_like(tissue_px)
        t[y0:y1, x0:x1] = tissue_px[y0:y1, x0:x1]
    bpx = zmap.tile_bins(x, y, size, size)
    zt.add_tissue(zpx, t, um2_per_px)
    zt.add_bins(bpx, t, um2_per_px)
    for d in droplets:
        cx = min(max(int(d.centroid_x), 0), size - 1)
        cy = min(max(int(d.centroid_y), 0), size - 1)
        zt.add_fat(d.klass, int(zpx[cy, cx]), d.area_um2)
        zt.add_bin_fat(d.klass, int(bpx[cy, cx]), d.area_um2)
    return zt


def qc_overlay(slide: Slide, zmap: ZoneMap, max_dim: int = 2000) -> np.ndarray:
    """Thumbnail with zones tinted and each vessel ringed by its call.

    Zone 1 green, zone 2 yellow, zone 3 magenta; portal vessels ringed blue,
    central ringed red, each labelled with its collar ratio so a wrong call
    can be traced to the number that made it.
    """
    thumb = slide.thumbnail(max_dim)
    th, tw = thumb.shape[:2]
    z = cv2.resize(zmap.zones, (tw, th), interpolation=cv2.INTER_NEAREST)
    tint = {ZONE1: (40, 170, 60), ZONE2: (230, 200, 40), ZONE3: (200, 40, 170),
            UNASSIGNED: (150, 150, 150)}
    out = thumb.astype(np.float32)
    for k, col in tint.items():
        m = z == k
        out[m] = 0.72 * out[m] + 0.28 * np.array(col, np.float32)
    out = out.astype(np.uint8)
    scale = tw / slide.dimensions[0]
    for v in zmap.vessels:
        c = (int(v.centroid_x * scale), int(v.centroid_y * scale))
        rad = max(4, int(np.sqrt(v.area_um2 / np.pi) / np.sqrt(slide.um2_per_pixel(0)) * scale) + 3)
        col = (30, 60, 230) if v.kind == PORTAL else (220, 30, 30)
        cv2.circle(out, c, rad, col, 2)
        cv2.putText(out, f"{v.portal_ratio:.1f}", (c[0] + rad, c[1]),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, col, 1, cv2.LINE_AA)
    return out
