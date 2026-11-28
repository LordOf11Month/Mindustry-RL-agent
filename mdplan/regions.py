"""Ore region extraction: flood fill per item, then split into blocks of at most 15x15."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import label

from . import constants as C
from .mapgen import GameMap


@dataclass
class Region:
    id: int
    item: int
    tiles: np.ndarray  # (n, 2) int array of (y, x)
    bbox: tuple[int, int, int, int]  # y0, x0, y1, x1 (inclusive)

    @property
    def size(self):
        return len(self.tiles)

    def centroid(self):
        return self.tiles.mean(axis=0)


def extract_regions(gmap: GameMap, max_edge: int = C.REGION_MAX, min_tiles: int = 8):
    """Return (regions, region_map). region_map[y, x] is the region id or -1."""
    res = gmap.resource()
    regions: list[Region] = []
    region_map = np.full(gmap.shape, -1, dtype=np.int16)
    for item in range(C.N_ITEMS):
        lab, n = label(res == item)  # 4-connected flood fill
        for comp in range(1, n + 1):
            ys, xs = np.nonzero(lab == comp)
            y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
            ny = -(-(y1 - y0 + 1) // max_edge)
            nx = -(-(x1 - x0 + 1) // max_edge)
            ey = -(-(y1 - y0 + 1) // ny)  # even split of the bounding box
            ex = -(-(x1 - x0 + 1) // nx)
            by, bx = (ys - y0) // ey, (xs - x0) // ex
            for b in np.unique(by * nx + bx):
                sel = (by * nx + bx) == b
                if sel.sum() < min_tiles:
                    continue
                t = np.stack([ys[sel], xs[sel]], axis=1)
                rid = len(regions)
                regions.append(Region(rid, item, t, (int(t[:, 0].min()), int(t[:, 1].min()),
                                                     int(t[:, 0].max()), int(t[:, 1].max()))))
                region_map[t[:, 0], t[:, 1]] = rid
    return regions, region_map
