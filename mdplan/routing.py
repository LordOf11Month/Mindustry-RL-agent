"""Conveyor routing on the 4-connected tile grid.

Occupancy codes (shared with the simulator):
  FREE     nothing built, buildable
  BLOCKED  wall, deep water, core, drill, schematic block, junction
  BELT     conveyor that cannot be crossed (corner, end, inside a region layout)
  BELT_H / BELT_V  straight trunk conveyor running east-west / north-south;
           a new line may cross it at right angles, which turns the tile into a junction.
"""
from __future__ import annotations

import heapq
from collections import deque

import numpy as np

from . import constants as C

FREE, BLOCKED, BELT, BELT_H, BELT_V = 0, 1, 2, 3, 4
DIRS = [(0, 1), (1, 0), (0, -1), (-1, 0)]  # E, S, W, N ; index % 2 == 0 -> horizontal
ORE_EPS = 0.5  # search penalty per ore tile covered (not charged as copper): a line accepts one
# extra conveyor to avoid two ore tiles, which keeps drill spots of later regions free


def bfs_dist(passable: np.ndarray, sources) -> np.ndarray:
    """Exact 4-connected step distance from the nearest source to every tile (-1 = unreachable)."""
    H, W = passable.shape
    dist = np.full((H, W), -1, dtype=np.int32)
    q = deque()
    for (y, x) in sources:
        if dist[y, x] < 0:
            dist[y, x] = 0
            q.append((y, x))
    while q:
        y, x = q.popleft()
        d = dist[y, x] + 1
        for dy, dx in DIRS:
            ny, nx = y + dy, x + dx
            if 0 <= ny < H and 0 <= nx < W and dist[ny, nx] < 0 and passable[ny, nx]:
                dist[ny, nx] = d
                q.append((ny, nx))
    return dist


def core_ports(gmap, occ=None):
    """Free tiles orthogonally adjacent to the core. A belt ending there feeds the core."""
    y0, x0 = gmap.core
    s = C.CORE_SIZE
    H, W = gmap.shape
    ports = []
    for i in range(s):
        for (y, x) in ((y0 - 1, x0 + i), (y0 + s, x0 + i), (y0 + i, x0 - 1), (y0 + i, x0 + s)):
            if 0 <= y < H and 0 <= x < W and (occ is None or occ[y, x] == FREE):
                ports.append((y, x))
    return ports


def manhattan_to(shape, goals) -> np.ndarray:
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    h = np.full(shape, 10 ** 6, dtype=np.int32)
    for (gy, gx) in goals:
        h = np.minimum(h, np.abs(yy - gy) + np.abs(xx - gx))
    return h


def astar(occ: np.ndarray, starts, goals, ore_mask=None, junction_cost: int = C.JUNCTION_COST,
          allow_cross: bool = True, heuristic: bool = True):
    """Cheapest conveyor line from any start tile to any goal tile.

    starts: tiles the line continues from (already a belt / port; not rebuilt).
    goals:  FREE tiles; the line ends on one of them.
    Path cost = 1 copper per new conveyor, `junction_cost` per crossing of a straight belt.
    A* with the Manhattan heuristic (admissible because every step costs >= 1).
    Returns (path, copper_cost, expanded) with path = [(y, x, is_junction), ...] excluding the
    start tile, or (None, None, expanded) if no route exists.
    """
    H, W = occ.shape
    goals = set(goals)
    if not goals:
        return None, None, 0
    h = manhattan_to(occ.shape, goals) if heuristic else np.zeros(occ.shape, dtype=np.int32)
    # state = (y, x, d): d = direction of the move into the tile (4 = start tile)
    best = {}
    parent = {}
    pq = []
    for (y, x) in starts:
        st = (y, x, 4)
        best[st] = 0.0
        heapq.heappush(pq, (float(h[y, x]), 0.0, st))
    expanded = 0
    while pq:
        f, g, st = heapq.heappop(pq)
        if g > best.get(st, 1e18):
            continue
        y, x, d = st
        expanded += 1
        if d != 4 and (y, x) in goals and occ[y, x] == FREE:
            path = []
            cur = st
            while cur[2] != 4:
                path.append((cur[0], cur[1], occ[cur[0], cur[1]] != FREE))
                cur = parent[cur]
            path.reverse()
            cost = sum(junction_cost if j else C.CONVEYOR_COST for (_, _, j) in path)
            return path, cost, expanded
        crossing = d != 4 and occ[y, x] != FREE
        for nd, (dy, dx) in enumerate(DIRS):
            if crossing and nd != d:
                continue  # a junction passes items straight through
            if d != 4 and nd == (d + 2) % 4:
                continue
            ny, nx = y + dy, x + dx
            if not (0 <= ny < H and 0 <= nx < W):
                continue
            o = occ[ny, nx]
            if o == FREE:
                step = C.CONVEYOR_COST + (ORE_EPS if ore_mask is not None and ore_mask[ny, nx] else 0.0)
            elif allow_cross and ((o == BELT_H and nd % 2 == 1) or (o == BELT_V and nd % 2 == 0)):
                step = junction_cost
            else:
                continue
            ns = (ny, nx, nd)
            ng = g + step
            if ng < best.get(ns, 1e18):
                best[ns] = ng
                parent[ns] = st
                heapq.heappush(pq, (ng + h[ny, nx], ng, ns))
    return None, None, expanded


def commit_path(occ: np.ndarray, start, path):
    """Write a routed line into the occupancy grid. Straight pieces stay crossable."""
    pts = [start] + [(y, x) for (y, x, _) in path]
    for i in range(1, len(pts)):
        y, x = pts[i]
        if path[i - 1][2]:
            occ[y, x] = BLOCKED  # junction: both axes in use
            continue
        din = (pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1])
        if i + 1 < len(pts):
            dout = (pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1])
            occ[y, x] = (BELT_H if din[0] == 0 else BELT_V) if din == dout else BELT
        else:
            occ[y, x] = BELT


def path_start(starts, path):
    """The start tile a returned path is attached to."""
    y, x, _ = path[0]
    for s in starts:
        if abs(s[0] - y) + abs(s[1] - x) == 1:
            return s
    raise ValueError("path is not attached to a start tile")


def monotone_path_exists(passable: np.ndarray, a, b) -> bool:
    """Is there a staircase (monotone) path a -> b inside their bounding box? DP over the box.
    If yes, the shortest path length equals the Manhattan distance."""
    (ay, ax), (by, bx) = a, b
    sy = 1 if by >= ay else -1
    sx = 1 if bx >= ax else -1
    ny, nx = abs(by - ay) + 1, abs(bx - ax) + 1
    reach = np.zeros((ny, nx), dtype=bool)
    for i in range(ny):
        for j in range(nx):
            y, x = ay + sy * i, ax + sx * j
            ok = passable[y, x] or (i == 0 and j == 0)
            if not ok:
                continue
            reach[i, j] = (i == 0 and j == 0) or (i > 0 and reach[i - 1, j]) or (j > 0 and reach[i, j - 1])
    return bool(reach[-1, -1])


def route_nets(occ: np.ndarray, nets, ore_mask=None, rip_up: bool = True, max_rounds: int = 30):
    """Route several lines one after another (multi-commodity routing, VLSI style).

    nets: list of (starts, goals). Each routed line blocks later ones (except junction crossings).
    Plain sequential routing can fail because an early line walls off a later one. With rip_up,
    a failed net is moved to the front of the order and everything is routed again.
    Returns (paths or None per net, total copper cost, rounds used).
    """
    order = list(range(len(nets)))
    best = None
    for rnd in range(1, max_rounds + 1):
        work = occ.copy()
        paths = [None] * len(nets)
        total, failed = 0, None
        for k in order:
            starts, goals = nets[k]
            goals = [g for g in goals if work[g] == FREE]
            path, cost, _ = astar(work, starts, goals, ore_mask)
            if path is None:
                failed = k if failed is None else failed
                continue
            commit_path(work, path_start(starts, path), path)
            paths[k] = path
            total += cost
        n_ok = sum(p is not None for p in paths)
        if best is None or (n_ok, -total) > (best[3], -best[1]):
            best = (paths, total, rnd, n_ok)
        if failed is None or not rip_up:
            break
        order.remove(failed)
        order.insert(0, failed)
    return best[0], best[1], best[2]
