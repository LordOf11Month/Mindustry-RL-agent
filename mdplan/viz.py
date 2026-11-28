"""Drawing helpers (matplotlib)."""
from __future__ import annotations

import numpy as np

from . import constants as C
from .sim import K_BELT, K_DRILL, K_JUNCTION, K_PRESS

ITEM_COLOR = {"copper": "#d99d73", "lead": "#8c7fa9", "sand": "#f7cba4", "coal": "#272727",
              "titanium": "#8da1e3", "thorium": "#f9a3c7", "graphite": "#b2c6d2"}  # Items.java colours
FLOOR_COLOR = {"stone": "#8f8f8f", "grass": "#6f9a5a", "sand-floor": "#e8d2a8", "darksand": "#b9a27f",
               "shallow-water": "#6f9fd0", "deep-water": "#3f5f9f"}


def _rgb(h):
    return [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]


def map_image(gmap, world=None) -> np.ndarray:
    """RGB image of a map, optionally with everything a World has built on it."""
    H, W = gmap.shape
    img = np.zeros((H, W, 3))
    for name, i in C.FLOOR_ID.items():
        img[gmap.floor == i] = _rgb(FLOOR_COLOR[name])
    img = 0.55 * img + 0.45  # wash out the floor so ore and buildings stand out
    for name, item in C.ORE_DROP.items():
        img[gmap.ore == C.ORE_ID[name]] = _rgb(ITEM_COLOR[item])
    img[gmap.block == C.BLOCK_ID["stone-wall"]] = (0.25, 0.22, 0.22)
    img[gmap.block == C.BLOCK_ID["core-shard"]] = (1.0, 0.82, 0.2)
    if world is not None:
        img[world.kind == K_DRILL] = (0.85, 0.15, 0.15)
        img[world.kind == K_BELT] = (0.1, 0.1, 0.1)
        img[world.kind == K_JUNCTION] = (1.0, 0.4, 0.0)
        img[world.kind == K_PRESS] = (0.1, 0.7, 0.3)
    return img


def draw_layout(ax, prob, lay, res=None):
    """One region problem with a layout: ore tiles, drills (squares), conveyor tree (lines)."""
    from matplotlib.patches import Rectangle
    h, w = prob.free.shape
    img = np.ones((h, w, 3))
    img[~prob.free] = (0.25, 0.22, 0.22)
    if res is not None:
        sub = res[prob.y0:prob.y0 + h, prob.x0:prob.x0 + w]
        for i, name in enumerate(C.ITEMS):
            img[(sub == i) & prob.free] = _rgb(ITEM_COLOR[name])
    ax.imshow(img, interpolation="nearest")
    for (y, x, k) in lay.drills:
        ax.add_patch(Rectangle((x - prob.x0 - 0.45, y - prob.y0 - 0.45), 1.9, 1.9, fill=True,
                               fc=("#d62728" if k == 0 else "#1f77b4"), ec="k", lw=0.8, alpha=0.85))
    for t, n in lay.belts.items():
        y, x = t[0] - prob.y0, t[1] - prob.x0
        if n is None:
            ax.plot(x, y, "k*", ms=9)
        else:
            ax.annotate("", xy=(n[1] - prob.x0, n[0] - prob.y0), xytext=(x, y),
                        arrowprops=dict(arrowstyle="->", color="k", lw=1.2))
    ax.set_xticks([])
    ax.set_yticks([])
