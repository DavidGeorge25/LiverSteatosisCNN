"""Level-0 tiling over the detected tissue.

Tiles are enumerated lazily and read one at a time via openslide's region
interface -- level 0 (35856 x 40087 here) is never held in memory. Tissue
fraction is answered from the low-resolution tissue mask, so background tiles
are skipped without any level-0 read at all.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np

from .config import TilingConfig
from .slide import Slide
from .tissue import TissueMask


def reject_ownership(cfg, what: str) -> None:
    """Refuse to run a MASK-EMITTING path under `tiling.own_centre`.

    Ownership is a measurement rule: it stops one droplet being counted by two
    overlapping tiles. It is not a labelling rule. A path that writes a
    per-tile mask -- a training pseudo-label, a starting mask for an annotator
    -- must label everything visible in that tile, including the droplets near
    its edges that a neighbouring tile happens to own. Applying ownership there
    would silently punch holes in the mask exactly where objects are hardest,
    and a model trained on it would learn that edges are background.

    So these paths refuse rather than ignore. Ignoring would be the worse
    failure: the flag would appear to be honoured because the measurement
    entry points do honour it, and only the exported masks would be wrong.
    """
    if getattr(cfg.tiling, "own_centre", False):
        raise ValueError(
            f"tiling.own_centre is set, but {what} emits per-tile masks and "
            f"cannot honour it: an owned box would drop the droplets near each "
            f"tile edge from the mask. Ownership is for measurement paths "
            f"(pipeline, survey). Re-run this export with own_centre off."
        )


def grid_origins(extent: int, size: int, stride: int) -> list[int]:
    """Tile origins along one axis. Must match `iter_tiles` exactly.

    Derived from the geometry, never from which tiles passed the tissue
    filter: ownership has to partition the plane whether or not a given tile
    was scored, or a filtered-out tile silently widens its neighbours' boxes.
    """
    return list(range(0, extent - size + 1, stride))


def owned_box(origin: int, first: int, last: int, size: int,
              stride: int) -> tuple[int, int]:
    """Half-open [lo, hi) this tile owns along one axis, in slide coordinates.

    Interior tiles own the central `stride`-wide band, so consecutive boxes are
    contiguous and disjoint and every pixel belongs to exactly one tile. Two
    consequences fall out of the inset:

    * a component owned by a tile cannot reach that tile's border unless it is
      wider than `size - stride` -- 256 px (127 um) at the shipped size, far
      beyond `max_area_um2` -- so clipping and double counting are fixed by the
      same rule;
    * the first and last tile on each axis must own out to their full extent,
      or the outer `(size-stride)/2` px rim of every section belongs to nobody
      and is dropped. That failure does NOT change the fat fraction, since it
      removes numerator and denominator together, so nothing signals it. It is
      pinned by a test for that reason.
    """
    inset = (size - stride) // 2
    lo = origin if origin == first else origin + inset
    hi = origin + size if origin == last else origin + inset + stride
    return lo, hi


@dataclass(frozen=True)
class Tile:
    """One tile's geometry. Coordinates are level-0 pixels."""

    x: int
    y: int
    size: int
    tissue_fraction: float
    #: Tile-local half-open (x0, y0, x1, y1) this tile is responsible for, or
    #: None when ownership is off and the tile owns all of itself. Tile-local
    #: rather than slide coordinates because every consumer indexes masks and
    #: component centroids in tile space.
    own: tuple[int, int, int, int] | None = None

    @property
    def name(self) -> str:
        """Filename stem with coordinates encoded."""
        return f"tile_x{self.x:06d}_y{self.y:06d}"

    def read(self, slide: Slide, level: int = 0) -> np.ndarray:
        return slide.read_region((self.x, self.y), level, (self.size, self.size))


def iter_tiles(
    slide: Slide, tissue: TissueMask, cfg: TilingConfig, limit: int = 0
) -> Iterator[Tile]:
    """Yield tiles whose tissue fraction meets the threshold, in raster order.

    `limit` > 0 stops after that many *accepted* tiles, which is what makes
    --limit useful for iteration: it bounds work, not just output.
    """
    w, h = slide.dimensions
    size, stride = cfg.tile_size, cfg.stride
    if stride <= 0:
        raise ValueError(f"tiling.stride must be > 0, got {stride}")

    own_on = getattr(cfg, "own_centre", False)
    ox, oy = grid_origins(w, size, stride), grid_origins(h, size, stride)
    if own_on and not (ox and oy):
        raise ValueError("tiling.own_centre needs at least one tile per axis")

    emitted = 0
    for y in range(0, h - size + 1, stride):
        for x in range(0, w - size + 1, stride):
            frac = tissue.tissue_fraction(x, y, size, size)
            if frac < cfg.min_tissue_fraction:
                continue
            own = None
            if own_on:
                xl, xh = owned_box(x, ox[0], ox[-1], size, stride)
                yl, yh = owned_box(y, oy[0], oy[-1], size, stride)
                own = (xl - x, yl - y, xh - x, yh - y)  # tile-local
            yield Tile(x=x, y=y, size=size, tissue_fraction=frac, own=own)
            emitted += 1
            if limit and emitted >= limit:
                return


def count_candidate_tiles(
    slide: Slide, tissue: TissueMask, cfg: TilingConfig
) -> int:
    """Total tiles passing the tissue filter, without reading any pixels."""
    w, h = slide.dimensions
    size, stride = cfg.tile_size, cfg.stride
    n = 0
    for y in range(0, h - size + 1, stride):
        for x in range(0, w - size + 1, stride):
            if tissue.tissue_fraction(x, y, size, size) >= cfg.min_tissue_fraction:
                n += 1
    return n
