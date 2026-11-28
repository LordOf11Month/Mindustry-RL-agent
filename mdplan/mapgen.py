"""Procedural map generator (noise-based ore patches, walls, a core)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import gaussian_filter

from . import constants as C


@dataclass
class GameMap:
    floor: np.ndarray  # (H, W) int8, index into C.FLOORS
    ore: np.ndarray  # (H, W) int8, index into C.ORES
    block: np.ndarray  # (H, W) int8, index into C.BLOCKS
    core: tuple[int, int]  # top-left (y, x) of the 3x3 core
    seed: int = 0
    meta: dict = field(default_factory=dict)

    @property
    def shape(self):
        return self.floor.shape

    def core_tiles(self):
        y, x = self.core
        return [(y + dy, x + dx) for dy in range(C.CORE_SIZE) for dx in range(C.CORE_SIZE)]

    def core_center(self):
        return self.core[0] + 1, self.core[1] + 1

    def buildable(self) -> np.ndarray:
        """Tiles where a building may stand on the empty map."""
        deep = self.floor == C.FLOOR_ID["deep-water"]
        return (self.block == C.BLOCK_ID["air"]) & ~deep

    def resource(self) -> np.ndarray:
        """Item id a drill would get from each tile (-1 = nothing). Ore overlay wins over floor."""
        res = np.full(self.shape, -1, dtype=np.int8)
        for name, item in C.FLOOR_DROP.items():
            res[self.floor == C.FLOOR_ID[name]] = C.ITEM_ID[item]
        for name, item in C.ORE_DROP.items():
            res[self.ore == C.ORE_ID[name]] = C.ITEM_ID[item]
        res[self.block != C.BLOCK_ID["air"]] = -1
        return res


def _noise(rng, shape, scale):
    """Smooth noise, rank-normalised to a uniform [0, 1] field."""
    n = gaussian_filter(rng.standard_normal(shape), scale, mode="reflect")
    n += 0.25 * gaussian_filter(rng.standard_normal(shape), scale / 2, mode="reflect")
    ranks = n.ravel().argsort().argsort().reshape(shape)
    return ranks / (n.size - 1)


def generate_map(seed: int, size: int = 48, *, ores=("copper", "lead", "coal", "titanium"),
                 ore_cover: float = 0.045, wall_cover: float = 0.10, sand_cover: float = 0.04,
                 water_cover: float = 0.05, far_rich: float = 0.5, thorium: bool = False, titanium: bool = True) -> GameMap:
    """Generate one map.

    ore_cover: target fraction of tiles per ore type.
    far_rich:  0..1, how strongly ore is pushed away from the core (rich but distant patches).
    titanium:  False removes titanium only; every other tile stays identical (hidden-ore test).
    """
    rng = np.random.default_rng(seed)
    H = W = size
    shape = (H, W)
    floor = np.full(shape, C.FLOOR_ID["stone"], dtype=np.int8)
    ore = np.zeros(shape, dtype=np.int8)
    block = np.zeros(shape, dtype=np.int8)

    lo, hi = size // 3, size - size // 3 - C.CORE_SIZE
    core = (int(rng.integers(lo, hi + 1)), int(rng.integers(lo, hi + 1)))
    cy, cx = core[0] + 1, core[1] + 1
    yy, xx = np.mgrid[0:H, 0:W]
    dist = np.maximum(np.abs(yy - cy), np.abs(xx - cx))
    dnorm = dist / dist.max()

    floor[_noise(rng, shape, 5.0) > 0.72] = C.FLOOR_ID["grass"]
    sandn = _noise(rng, shape, 4.0)
    floor[sandn > 1 - sand_cover] = C.FLOOR_ID["sand-floor"]
    floor[(sandn > 1 - 1.4 * sand_cover) & (sandn <= 1 - sand_cover)] = C.FLOOR_ID["darksand"]
    watn = _noise(rng, shape, 4.0)
    floor[watn > 1 - water_cover] = C.FLOOR_ID["shallow-water"]
    floor[watn > 1 - water_cover / 3] = C.FLOOR_ID["deep-water"]

    block[_noise(rng, shape, 2.5) > 1 - wall_cover] = C.BLOCK_ID["stone-wall"]

    names = list(ores) + (["thorium"] if thorium else [])
    for name in names:
        # copper is common and close; harder ores sit further out
        push = far_rich * {"copper": 0.3, "lead": 0.6, "coal": 0.8, "titanium": 1.0, "thorium": 1.0}[name]
        n = _noise(rng, shape, 3.2) + push * (dnorm - 0.5) * 0.25
        cover = ore_cover * {"copper": 1.3, "lead": 1.0, "coal": 0.9, "titanium": 0.8, "thorium": 0.5}[name]
        thr = np.quantile(n, 1 - cover)
        m = (n > thr) & (ore == 0) & (floor != C.FLOOR_ID["deep-water"])
        if name == "titanium" and not titanium:
            continue  # noise is still drawn, so the rest of the map does not change
        ore[m] = C.ORE_ID["ore-" + name]

    # A guaranteed small copper patch near the core, so every map has a possible opening move.
    ang = rng.uniform(0, 2 * np.pi)
    py, px = int(cy + 6 * np.sin(ang)), int(cx + 6 * np.cos(ang))
    patch = (np.abs(yy - py) <= 1) & (np.abs(xx - px) <= 2)
    ore[patch] = C.ORE_ID["ore-copper"]
    block[patch] = 0
    floor[patch & (floor == C.FLOOR_ID["deep-water"])] = C.FLOOR_ID["stone"]

    # Clear the area around the core.
    clear = dist <= 3
    ore[clear] = 0
    block[clear] = 0
    floor[clear] = C.FLOOR_ID["stone"]
    ore[block != 0] = 0
    for (y, x) in [(core[0] + dy, core[1] + dx) for dy in range(3) for dx in range(3)]:
        block[y, x] = C.BLOCK_ID["core-shard"]

    return GameMap(floor, ore, block, core, seed, {"size": size, "ores": tuple(names)})
