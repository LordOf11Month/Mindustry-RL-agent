"""Our own algorithms for the drill placement problem (PLAN.md section 5.4).

  solve_greedy      constructive: repeatedly add the drill with the best rate per copper,
                    paying for the conveyor needed to connect it.
  solve_sa          simulated annealing over drill priority orders, decoded by the same
                    constructive step.
  solve_lagrangian  Lagrangian relaxation of the budget and capacity constraints on the
                    family of straight-belt ("spine") layouts. Without the coupling
                    constraints each side of a spine is a weighted interval problem that a
                    one-pass dynamic program solves exactly; multipliers are updated by a
                    subgradient method.

CP-SAT (packing.solve_cpsat) is the exact reference for all three.
"""
from __future__ import annotations

import math
import random
import time
from collections import deque

import numpy as np

from . import constants as C
from .packing import Cand, Layout, Problem, make_layout

NB = ((0, 1), (1, 0), (0, -1), (-1, 0))


class TreeBuilder:
    """Incrementally grows a conveyor tree from a root and attaches drills to it."""

    def __init__(self, prob: Problem, root):
        self.p = prob
        self.root = root
        self.belts = {root: None}
        self.drill_tiles = set()
        self.drills: list[Cand] = []
        self.cu = prob.roots[root] + C.CONVEYOR_COST
        self.gr = 0
        self.rate = 0.0
        self._bfs()

    def _bfs(self):
        """Distance (in new conveyor tiles) from the tree to every free tile."""
        h, w = self.p.free.shape
        self.dist = {t: 0 for t in self.belts}
        self.par = {}
        q = deque(self.belts)
        while q:
            t = q.popleft()
            for dy, dx in NB:
                u = (t[0] + dy, t[1] + dx)
                if (0 <= u[0] < h and 0 <= u[1] < w and self.p.free[u] and u not in self.dist
                        and u not in self.drill_tiles):
                    self.dist[u] = self.dist[t] + 1
                    self.par[u] = t
                    q.append(u)

    def plan(self, c: Cand):
        """New conveyor tiles needed to attach drill c, or None if it cannot be attached."""
        ft = c.tiles()
        if any(t in self.drill_tiles or t in self.belts for t in ft):
            return None
        fts = set(ft)
        for a in sorted((a for a in c.adjacent() if a in self.dist), key=self.dist.__getitem__):
            path, cur = [], a
            while cur not in self.belts:
                if cur in fts:
                    path = None
                    break
                path.append(cur)
                cur = self.par[cur]
            if path is not None:
                return path
        return None

    def fits(self, c: Cand, path) -> bool:
        return (self.cu + c.cu + C.CONVEYOR_COST * len(path) <= self.p.budget_cu
                and self.gr + c.gr <= self.p.budget_gr
                and self.rate + c.rate <= self.p.capacity + 1e-9)

    def add(self, c: Cand, path):
        for t in path:  # path runs from the drill towards the tree
            self.belts[t] = self.par[t]
        self.drill_tiles.update(c.tiles())
        self.drills.append(c)
        self.cu += c.cu + C.CONVEYOR_COST * len(path)
        self.gr += c.gr
        self.rate += c.rate
        if path:
            self._bfs()
        else:  # tiles under the new drill are no longer walkable
            self._bfs()

    def layout(self, **kw) -> Layout:
        return make_layout(self.p, self.drills, self.belts, self.root, **kw)


def _root_order(prob: Problem, k: int):
    """The k most promising roots: cheap line to the core and close to the ore."""
    if not prob.cands:
        return []
    cy = np.mean([c.y for c in prob.cands])
    cx = np.mean([c.x for c in prob.cands])
    return sorted(prob.roots, key=lambda t: prob.roots[t] + abs(t[0] - cy) + abs(t[1] - cx))[:k]


def _grow(prob: Problem, root, order=None):
    """order=None: pure greedy by rate per copper. Otherwise add drills in the given order."""
    tb = TreeBuilder(prob, root)
    if tb.cu > prob.budget_cu:
        return tb
    if order is not None:
        for c in order:
            path = tb.plan(c)
            if path is not None and tb.fits(c, path):
                tb.add(c, path)
        return tb
    while True:
        best, best_score = None, 0.0
        for c in prob.cands:
            path = tb.plan(c)
            if path is None or not tb.fits(c, path):
                continue
            score = c.rate / (c.cu + C.CONVEYOR_COST * len(path))
            if score > best_score:
                best, best_score = (c, path), score
        if best is None:
            return tb
        tb.add(*best)


def solve_greedy(prob: Problem, n_roots: int = 4) -> Layout:
    t0 = time.perf_counter()
    best = None
    for root in _root_order(prob, n_roots):
        tb = _grow(prob, root)
        if best is None or (tb.rate, -tb.cu) > (best.rate, -best.cu):
            best = tb
    dt = time.perf_counter() - t0
    if best is None or not best.drills:
        return Layout(prob.item, status="HEURISTIC", seconds=dt, method="greedy")
    return best.layout(status="HEURISTIC", seconds=dt, method="greedy")


def solve_sa(prob: Problem, iters: int = 400, t_start: float = 0.3, t_end: float = 0.005,
             seed: int = 0, n_roots: int = 4) -> Layout:
    """Simulated annealing on a priority order of drill candidates (plus the root choice)."""
    t0 = time.perf_counter()
    rng = random.Random(seed)
    roots = _root_order(prob, n_roots)
    if not roots:
        return Layout(prob.item, status="HEURISTIC", method="sa")
    start = max((_grow(prob, r) for r in roots), key=lambda tb: (tb.rate, -tb.cu))
    chosen = list(start.drills)
    rest = [c for c in prob.cands if c not in chosen]
    rng.shuffle(rest)
    order, root = chosen + rest, start.root
    cur = best = start
    best_key = cur_key = (start.rate, -start.cu)
    n = len(order)
    head = max(4, len(chosen) + 4)  # the part of the order that matters
    for it in range(iters):
        temp = t_start * (t_end / t_start) ** (it / max(iters - 1, 1))
        new_order, new_root = order[:], root
        move = rng.random()
        if move < 0.1 and len(roots) > 1:
            new_root = rng.choice(roots)
        elif move < 0.6 and n > 1:  # pull a random candidate to the front part
            i = rng.randrange(n)
            new_order.insert(rng.randrange(min(head, n)), new_order.pop(i))
        elif n > 1:  # swap inside the front part
            i, j = rng.randrange(min(head, n)), rng.randrange(min(head, n))
            new_order[i], new_order[j] = new_order[j], new_order[i]
        tb = _grow(prob, new_root, new_order)
        key = (tb.rate, -tb.cu)
        delta = (key[0] - cur_key[0]) + 1e-4 * (key[1] - cur_key[1])
        if delta >= 0 or rng.random() < math.exp(delta / temp):
            order, root, cur, cur_key = new_order, new_root, tb, key
            if key > best_key:
                best, best_key = tb, key
    dt = time.perf_counter() - t0
    if not best.drills:
        return Layout(prob.item, status="HEURISTIC", seconds=dt, method="sa")
    return best.layout(status="HEURISTIC", seconds=dt, method="sa")


# --- Lagrangian relaxation on spine layouts ----------------------------------------------

def _spines(prob: Problem):
    """All straight belts that start at a root on the box edge and run inwards.
    For each spine: tiles, and per side the best candidates at each position."""
    h, w = prob.free.shape
    cmap = {}
    for c in prob.cands:
        cmap.setdefault((c.y, c.x), []).append(c)
    spines = []
    for root, ext in prob.roots.items():
        for (dy, dx) in NB:
            py, px = root[0] - dy, root[1] - dx
            if 0 <= py < h and 0 <= px < w:
                continue  # the spine must start on the edge and run into the box
            tiles = []
            t = root
            while 0 <= t[0] < h and 0 <= t[1] < w and prob.free[t]:
                tiles.append(t)
                t = (t[0] + dy, t[1] + dx)
            if len(tiles) < 1:
                continue
            sides = []
            for sgn in (1, -1):
                ny, nx = sgn * dx, sgn * dy  # normal to the spine
                side = []
                for (ty, tx) in tiles:
                    corners = [(ty + a * dy + b * ny, tx + a * dx + b * nx) for a in (0, 1) for b in (1, 2)]
                    tl = (min(c[0] for c in corners), min(c[1] for c in corners))
                    side.append(cmap.get(tl, []))
                sides.append(side)
            if any(any(s) for s in sides):
                spines.append((root, ext, tiles, sides))
    return spines


def _spine_dp(spine, lam_cu, lam_gr, mu):
    """Best Lagrangian value over all prefixes of one spine. Exact DP, O(length)."""
    root, ext, tiles, sides = spine
    L = len(tiles)
    F, pick = [], []
    for side in sides:
        f = [0.0] * (L + 1)
        ch = [None] * L
        for j in range(L):
            wbest, cbest = 0.0, None
            for c in side[j]:
                wj = c.rate * (1 - mu) - lam_cu * c.cu - lam_gr * c.gr
                if wj > wbest:
                    wbest, cbest = wj, c
            take = (f[j - 1] if j >= 1 else 0.0) + wbest
            if cbest is not None and take > f[j]:
                f[j + 1], ch[j] = take, cbest
            else:
                f[j + 1] = f[j]
        F.append(f)
        pick.append(ch)
    best_val, best_len = 0.0, 0
    for ln in range(1, L + 1):
        v = F[0][ln] + F[1][ln] - lam_cu * (C.CONVEYOR_COST * ln + ext)
        if v > best_val:
            best_val, best_len = v, ln
    drills = []
    for f, ch in zip(F, pick):
        j = best_len - 1
        while j >= 0:
            if ch[j] is not None and f[j + 1] > f[j]:
                drills.append((j, ch[j]))
                j -= 2
            else:
                j -= 1
    return best_val, best_len, drills


def _repair(prob: Problem, spine, drills):
    """Make a relaxed spine solution feasible: drop the worst drills, trim the belt."""
    root, ext, tiles, _ = spine
    drills = sorted(drills, key=lambda jc: jc[1].rate / jc[1].cu, reverse=True)
    while drills:
        ln = max(j for j, _ in drills) + 1
        cu = sum(c.cu for _, c in drills) + C.CONVEYOR_COST * ln + ext
        gr = sum(c.gr for _, c in drills)
        rate = sum(c.rate for _, c in drills)
        if cu <= prob.budget_cu and gr <= prob.budget_gr and rate <= prob.capacity + 1e-9:
            return rate, cu, ln, drills
        if gr > prob.budget_gr:  # drop a graphite user first
            k = max(range(len(drills)), key=lambda i: (drills[i][1].gr > 0, i))
            drills.pop(k)
        else:
            drills.pop()
    return 0.0, 0, 0, []


def solve_lagrangian(prob: Problem, iters: int = 60, theta: float = 1.0) -> Layout:
    """Subgradient method on  min_{lam, mu >= 0}  max_{spine layouts}  L(lam, mu).

    The returned layout is the best repaired (feasible) solution seen. Layout.bound is the
    Lagrangian dual value: an upper bound on the best *spine* layout, not on the full problem.
    """
    t0 = time.perf_counter()
    spines = _spines(prob)
    if not spines:
        return Layout(prob.item, status="HEURISTIC", method="lagrangian")
    bcu, bgr, cap = prob.budget_cu, prob.budget_gr, prob.capacity
    lam_cu, lam_gr, mu = 0.0, 0.0, 0.0
    best = (0.0, 0, None, 0, [])  # rate, cu, spine, length, drills
    dual = float("inf")
    stall = 0
    for it in range(iters):
        val, arg = 0.0, None
        for sp in spines:
            v, ln, dr = _spine_dp(sp, lam_cu, lam_gr, mu)
            if v > val:
                val, arg = v, (sp, ln, dr)
        lagr = val + lam_cu * bcu + lam_gr * bgr + mu * cap
        if lagr < dual - 1e-9:
            dual, stall = lagr, 0
        else:
            stall += 1
            if stall >= 8:
                theta, stall = theta / 2, 0
        if arg is None:
            g = np.array([bcu, bgr, cap], dtype=float)
        else:
            sp, ln, dr = arg
            rate, cu, ln2, dr2 = _repair(prob, sp, dr)
            if (rate, -cu) > (best[0], -best[1]):
                best = (rate, cu, sp, ln2, dr2)
            use_cu = sum(c.cu for _, c in dr) + C.CONVEYOR_COST * ln + sp[1]
            use_gr = sum(c.gr for _, c in dr)
            use_rate = sum(c.rate for _, c in dr)
            g = np.array([bcu - use_cu, bgr - use_gr, cap - use_rate], dtype=float)
        # constraints with an effectively unlimited budget never bind
        if bcu >= 10 ** 5:
            g[0] = 0.0
        if bgr >= 10 ** 5:
            g[1] = 0.0
        norm = float(g @ g)
        if norm < 1e-12 or dual - best[0] < 1e-6:
            break
        step = theta * (lagr - best[0]) / norm
        lam_cu = max(0.0, lam_cu - step * g[0])
        lam_gr = max(0.0, lam_gr - step * g[1])
        mu = max(0.0, mu - step * g[2])
    dt = time.perf_counter() - t0
    rate, cu, sp, ln, dr = best
    if not dr:
        return Layout(prob.item, status="HEURISTIC", seconds=dt, method="lagrangian", bound=dual)
    root, ext, tiles, _ = sp
    belts = {tiles[j]: (tiles[j - 1] if j > 0 else None) for j in range(ln)}
    return make_layout(prob, [c for _, c in dr], belts, root, status="HEURISTIC", seconds=dt,
                       method="lagrangian", bound=dual)
