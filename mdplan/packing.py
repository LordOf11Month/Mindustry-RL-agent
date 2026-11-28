"""Drill placement inside one ore region under a material budget (PLAN.md section 5.1).

Integer program (solved with OR-Tools CP-SAT):

  variables   x_p   drill of type k at candidate position p        (binary)
              y_t   conveyor on tile t                              (binary)
              a_tu  conveyor on t feeds the conveyor on neighbour u (binary)
              r_t   t is the root: the tile where the line leaves the region (binary)
              d_t   depth of t in the conveyor tree                 (integer)
  maximise    sum_p rate_p x_p                       (then, as a tie-break, minimum cost)
  subject to  no two buildings on one tile            (set packing)
              every drill touches a conveyor
              the conveyors form a tree that drains into the root   (a_tu, d_t)
              sum_p rate_p x_p <= conveyor capacity
              copper:   drills + conveyors + line from the root to the core <= budget
              graphite: pneumatic drills <= budget   (knapsack constraints)
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field, replace

import numpy as np

from . import constants as C

INF_BUDGET = 10 ** 6
RATE_SCALE = 1000  # rates are handled as integer milli-items per second


@dataclass
class Cand:
    y: int  # local top-left
    x: int
    kind: int  # index into C.DRILL_NAMES
    n: int  # ore tiles counted
    rate: float
    cu: int
    gr: int

    def tiles(self):
        return [(self.y, self.x), (self.y, self.x + 1), (self.y + 1, self.x), (self.y + 1, self.x + 1)]

    def adjacent(self):
        y, x = self.y, self.x
        return [(y - 1, x), (y - 1, x + 1), (y + 2, x), (y + 2, x + 1),
                (y, x - 1), (y + 1, x - 1), (y, x + 2), (y + 1, x + 2)]


@dataclass
class Problem:
    item: int
    y0: int  # box origin in map coordinates
    x0: int
    free: np.ndarray  # (h, w) bool, tiles that may hold a building
    cands: list[Cand]
    roots: dict  # local tile -> copper cost of the line from that tile to the core
    budget_cu: int = INF_BUDGET
    budget_gr: int = INF_BUDGET
    capacity: float = C.CONVEYOR_CAPACITY
    # Extension ("build on top") problems: buildings that already stand and must stay.
    # Budgets then count only what is added. A fixed drill may be swapped for a higher tier.
    fixed_drills: tuple = ()  # local (y, x, kind)
    fixed_belts: dict | None = None  # local tile -> next tile (None at the root)

    def with_budget(self, cu, gr):
        return replace(self, budget_cu=int(min(cu, INF_BUDGET)), budget_gr=int(min(gr, INF_BUDGET)))


@dataclass
class Layout:
    item: int
    drills: list = field(default_factory=list)  # (y, x, kind) map coordinates, top-left
    belts: dict = field(default_factory=dict)  # (y, x) -> next (y, x), or None at the root
    root: tuple | None = None
    rate: float = 0.0
    cost_cu: int = 0  # drills + conveyors inside the region (without the line to the core)
    cost_gr: int = 0
    ext: int = 0  # estimated copper for the line root -> core
    status: str = "EMPTY"
    seconds: float = 0.0
    bound: float | None = None  # proven upper bound on the rate, if any
    method: str = ""
    inc_cu: int = 0  # extension problems: copper / graphite spent on top of the old layout
    inc_gr: int = 0

    @property
    def empty(self):
        return not self.drills

    @property
    def total_cu(self):
        return self.cost_cu + self.ext


def dominant_item(res_tiles, tier: int):
    """Mindustry's Drill.countOre: (item, count) a drill mines from the tiles under it.
    Order: non-low-priority first, then tile count, then item id."""
    counts = {}
    for r in res_tiles:
        if r >= 0 and C.HARDNESS[C.ITEMS[r]] <= tier:
            counts[r] = counts.get(r, 0) + 1
    if not counts:
        return -1, 0
    item = max(counts, key=lambda i: (C.ITEMS[i] not in C.LOW_PRIORITY, counts[i], i))
    return item, counts[item]


def build_problem(gmap, region, dist_core: np.ndarray, occupied: np.ndarray | None = None,
                  res: np.ndarray | None = None, drills=tuple(C.DRILL_NAMES)) -> Problem:
    """Local instance for one region: the bounding box padded by one tile.

    dist_core[y, x]: number of conveyor tiles needed after (y, x) to reach the core (-1 = cut off).
    occupied: tiles already taken by other buildings.
    """
    H, W = gmap.shape
    res = gmap.resource() if res is None else res
    by0, bx0, by1, bx1 = region.bbox
    y0, x0 = max(by0 - 1, 0), max(bx0 - 1, 0)
    y1, x1 = min(by1 + 1, H - 1), min(bx1 + 1, W - 1)
    h, w = y1 - y0 + 1, x1 - x0 + 1
    free = gmap.buildable()[y0:y1 + 1, x0:x1 + 1].copy()
    if occupied is not None:
        free &= ~occupied[y0:y1 + 1, x0:x1 + 1]
    mine = np.zeros((h, w), dtype=bool)
    mine[region.tiles[:, 0] - y0, region.tiles[:, 1] - x0] = True
    lres = res[y0:y1 + 1, x0:x1 + 1]
    cands = []
    for y in range(h - 1):
        for x in range(w - 1):
            if not free[y:y + 2, x:x + 2].all() or not mine[y:y + 2, x:x + 2].any():
                continue
            under = [int(v) for v in lres[y:y + 2, x:x + 2].ravel()]
            for k, name in enumerate(C.DRILL_NAMES):
                if name not in drills:
                    continue
                item, n = dominant_item(under, C.DRILLS[name]["tier"])
                if item != region.item:
                    continue
                cost = C.DRILLS[name]["cost"]
                cands.append(Cand(y, x, k, n, C.drill_rate(name, C.ITEMS[item], n),
                                  cost.get("copper", 0), cost.get("graphite", 0)))
    roots = {}
    for y in range(h):
        for x in range(w):
            if (y in (0, h - 1) or x in (0, w - 1)) and free[y, x] and dist_core[y0 + y, x0 + x] >= 0:
                roots[(y, x)] = int(dist_core[y0 + y, x0 + x]) * C.CONVEYOR_COST
    return Problem(region.item, y0, x0, free, cands, roots)


def extension_problem(gmap, region, dist_core, occupied, res, layout: Layout, capacity: float) -> Problem:
    """Problem of adding to an existing layout. `occupied` must not include the layout's own
    tiles. `capacity` is what the region's line can carry in total after the upgrade."""
    p = build_problem(gmap, region, dist_core, occupied, res)
    loc = lambda t: None if t is None else (t[0] - p.y0, t[1] - p.x0)
    p.fixed_drills = tuple((y - p.y0, x - p.x0, k) for (y, x, k) in layout.drills)
    p.fixed_belts = {loc(t): loc(n) for t, n in layout.belts.items()}
    p.roots = {loc(layout.root): 0}  # the line to the core already exists
    p.capacity = capacity
    return p


def fixed_costs(prob: Problem, c: Cand):
    """(copper, graphite) a candidate costs given what already stands; None = not allowed."""
    for (y, x, k) in prob.fixed_drills:
        if (y, x) == (c.y, c.x):
            return (0, 0) if c.kind == k else (c.cu, c.gr) if c.kind > k else None
    return c.cu, c.gr


def make_layout(prob: Problem, drills: list[Cand], belts: dict, root, **kw) -> Layout:
    """Build a Layout (map coordinates) from local-coordinate parts."""
    if not drills:
        return Layout(prob.item, **kw)
    g = lambda t: None if t is None else (t[0] + prob.y0, t[1] + prob.x0)
    return Layout(prob.item, [(c.y + prob.y0, c.x + prob.x0, c.kind) for c in drills],
                  {g(t): g(n) for t, n in belts.items()}, g(root),
                  rate=sum(c.rate for c in drills),
                  cost_cu=sum(c.cu for c in drills) + C.CONVEYOR_COST * len(belts),
                  cost_gr=sum(c.gr for c in drills), ext=prob.roots[root], **kw)


def check_layout(prob: Problem, lay: Layout) -> list[str]:
    """Independent feasibility check. Returns a list of violated rules (empty = valid)."""
    errs = []
    if lay.empty:
        return errs
    loc = lambda t: (t[0] - prob.y0, t[1] - prob.x0)
    h, w = prob.free.shape
    used = set()
    cmap = {(c.y, c.x, c.kind): c for c in prob.cands}
    rate = cu = gr = 0
    belts = {loc(t): (None if n is None else loc(n)) for t, n in lay.belts.items()}
    for t in belts:
        if not (0 <= t[0] < h and 0 <= t[1] < w and prob.free[t]):
            errs.append(f"belt on unusable tile {t}")
        used.add(t)
    cu += C.CONVEYOR_COST * len(belts)
    for (y, x, k) in lay.drills:
        c = cmap.get((y - prob.y0, x - prob.x0, k))
        if c is None:
            errs.append("drill is not a valid candidate")
            continue
        for t in c.tiles():
            if t in used:
                errs.append(f"overlap at {t}")
            used.add(t)
        if not any(a in belts for a in c.adjacent()):
            errs.append("drill without adjacent conveyor")
        rate += c.rate
        cu += c.cu
        gr += c.gr
    root = loc(lay.root)
    if root not in prob.roots or belts.get(root, 0) is not None:
        errs.append("bad root")
    for t in belts:  # every belt must drain into the root without a cycle
        cur, steps = t, 0
        while cur != root and steps <= len(belts):
            nxt = belts.get(cur)
            if nxt is None or abs(nxt[0] - cur[0]) + abs(nxt[1] - cur[1]) != 1:
                errs.append(f"belt {t} does not reach the root")
                break
            cur, steps = nxt, steps + 1
        if steps > len(belts):
            errs.append("belt cycle")
    if rate > prob.capacity + 1e-6:
        errs.append("over conveyor capacity")
    if prob.fixed_belts is not None:  # extension: old buildings kept, only additions are paid
        pos = {(y - prob.y0, x - prob.x0): k for (y, x, k) in lay.drills}
        if any(pos.get((y, x), -1) < k for (y, x, k) in prob.fixed_drills):
            errs.append("an existing drill was removed or downgraded")
        if any(belts.get(t, 0) != n for t, n in prob.fixed_belts.items()):
            errs.append("an existing conveyor was changed")
        if lay.inc_cu > prob.budget_cu or lay.inc_gr > prob.budget_gr:
            errs.append("over budget")
    elif cu + prob.roots.get(root, 0) > prob.budget_cu:
        errs.append("over copper budget")
    elif gr > prob.budget_gr:
        errs.append("over graphite budget")
    if abs(rate - lay.rate) > 1e-6 or cu != lay.cost_cu or gr != lay.cost_gr:
        errs.append("layout totals are inconsistent")
    return errs


def _reach(prob: Problem) -> dict:
    """Dijkstra inside the box from all roots, started at their line cost to the core."""
    import heapq
    h, w = prob.free.shape
    best = {t: e + C.CONVEYOR_COST for t, e in prob.roots.items()}
    if prob.fixed_belts is not None:
        best = {t: 0 for t in prob.fixed_belts}  # existing conveyors are free starting points
    pq = [(v, t) for t, v in best.items()]
    heapq.heapify(pq)
    while pq:
        v, t = heapq.heappop(pq)
        if v > best[t]:
            continue
        for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
            u = (t[0] + dy, t[1] + dx)
            if 0 <= u[0] < h and 0 <= u[1] < w and prob.free[u] and v + C.CONVEYOR_COST < best.get(u, 1 << 60):
                best[u] = v + C.CONVEYOR_COST
                heapq.heappush(pq, (best[u], u))
    return best


def solve_cpsat(prob: Problem, time_limit: float = 10.0, workers: int = 1, hint: Layout | None = None,
                seed: int = 0, conn: str = "depth") -> Layout:
    """conn: how the conveyor tree is enforced. "depth" = depth labels (MTZ style),
    "flow" = every conveyor sends one unit of flow to the root. "depth" was faster in our tests."""
    from ortools.sat.python import cp_model

    t0 = time.perf_counter()
    ext = prob.fixed_belts is not None
    fixed_b = prob.fixed_belts or {}
    cost = {id(c): fixed_costs(prob, c) for c in prob.cands}
    cands = [c for c in prob.cands if cost[id(c)] is not None
             and cost[id(c)][0] <= prob.budget_cu and cost[id(c)][1] <= prob.budget_gr]
    ccu = lambda c: cost[id(c)][0]
    cgr = lambda c: cost[id(c)][1]
    if not ext and (not cands or not prob.roots
                    or min(prob.roots.values()) + 1 + min(c.cu for c in cands) > prob.budget_cu):
        return Layout(prob.item, status="OPTIMAL", method="cpsat", bound=0.0)
    h, w = prob.free.shape
    # Reachability cut: reach[t] = cheapest copper to have a conveyor on t (line to the core
    # included). Tiles and drills that cannot be afforded even alone are removed.
    reach = _reach(prob)
    min_cu = min((ccu(c) for c in cands if ccu(c) > 0), default=0)
    tiles = [t for t, v in reach.items() if v + min_cu <= prob.budget_cu or t in fixed_b]
    tset = set(tiles)
    cands = [c for c in cands if ccu(c) == 0 or
             min((reach[a] for a in c.adjacent() if a in tset), default=INF_BUDGET * 2) + ccu(c) <= prob.budget_cu]
    if not cands:
        return Layout(prob.item, status="OPTIMAL", method="cpsat", bound=0.0)
    m = cp_model.CpModel()
    xv = [m.NewBoolVar(f"x{i}") for i in range(len(cands))]
    yv = {t: m.NewBoolVar(f"y{t}") for t in tiles}
    rv = {t: m.NewBoolVar(f"r{t}") for t in prob.roots if t in tset}
    # at most this many conveyors are affordable next to one drill and the cheapest root
    max_belts = max(1, min(len(tiles), prob.budget_cu - min_cu - min(prob.roots.values()) + len(fixed_b)))
    max_depth = max_belts
    dv = {t: m.NewIntVar(0, max_depth, f"d{t}") for t in tiles} if conn == "depth" else {}
    av, fv = {}, {}
    inflow = {t: [] for t in tiles}
    for t in tiles:
        outs = []
        for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
            u = (t[0] + dy, t[1] + dx)
            if u in tset:
                a = m.NewBoolVar(f"a{t}{u}")
                av[t, u] = a
                outs.append(a)
                m.AddImplication(a, yv[u])
                if conn == "depth":
                    m.Add(dv[t] >= dv[u] + 1).OnlyEnforceIf(a)
                else:
                    f = m.NewIntVar(0, max_belts, f"f{t}{u}")
                    m.Add(f <= max_belts * a)
                    m.Add(f >= a)
                    fv[t, u] = f
                    inflow[u].append(f)
        m.Add(sum(outs) + (rv[t] if t in rv else 0) == yv[t])  # exactly one way out
    if conn == "flow":  # flow out = flow in + own unit; the root absorbs everything
        outs_of = {t: [] for t in tiles}
        for (t, u), f in fv.items():
            outs_of[t].append(f)
        for t in tiles:
            if t in rv:
                absorb = m.NewIntVar(0, max_belts, f"s{t}")
                m.Add(absorb <= max_belts * rv[t])
                m.Add(sum(outs_of[t]) + absorb == sum(inflow[t]) + yv[t])
            else:
                m.Add(sum(outs_of[t]) == sum(inflow[t]) + yv[t])
    m.Add(sum(rv.values()) <= 1)
    m.Add(sum(yv.values()) <= max_belts)
    for t, n in fixed_b.items():  # existing conveyors stay exactly as they are
        m.Add(yv[t] == 1)
        m.Add((rv[t] if n is None else av[t, n]) == 1)
    for (fy, fx, fk) in prob.fixed_drills:  # existing drills stay, possibly as a higher tier
        m.Add(sum(x for c, x in zip(cands, xv) if (c.y, c.x) == (fy, fx)) == 1)
    cover = {}
    for i, c in enumerate(cands):
        for t in c.tiles():
            cover.setdefault(t, []).append(xv[i])
        adj = [yv[t] for t in c.adjacent() if t in tset]
        m.AddBoolOr(adj + [xv[i].Not()])
    for t, xs in cover.items():  # tiles too far for a conveyor can still hold a drill
        m.Add(sum(xs) + (yv[t] if t in yv else 0) <= 1)
    rate_i = [int(round(c.rate * RATE_SCALE)) for c in cands]
    total_rate = sum(r * x for r, x in zip(rate_i, xv))
    m.Add(total_rate <= int(round(prob.capacity * RATE_SCALE)))
    cost_cu = (sum(ccu(c) * x for c, x in zip(cands, xv))
               + C.CONVEYOR_COST * sum(v for t, v in yv.items() if t not in fixed_b)
               + sum(prob.roots[t] * rv[t] for t in rv))
    cost_gr = sum(cgr(c) * x for c, x in zip(cands, xv))
    m.Add(cost_cu <= prob.budget_cu)
    m.Add(cost_gr <= prob.budget_gr)
    big = 20000  # larger than any possible copper cost, so rate strictly dominates
    m.Maximize(big * total_rate - cost_cu)

    if hint is not None and not hint.empty:
        loc = lambda t: (t[0] - prob.y0, t[1] - prob.x0)
        hd = {(y - prob.y0, x - prob.x0, k) for (y, x, k) in hint.drills}
        hb = {loc(t): (None if n is None else loc(n)) for t, n in hint.belts.items()}
        for i, c in enumerate(cands):
            m.AddHint(xv[i], int((c.y, c.x, c.kind) in hd))
        for t in tiles:
            m.AddHint(yv[t], int(t in hb))
        for (t, u), a in av.items():
            m.AddHint(a, int(hb.get(t, 0) == u))
        for t in rv:
            m.AddHint(rv[t], int(t in hb and hb[t] is None))

    s = cp_model.CpSolver()
    s.parameters.max_time_in_seconds = time_limit
    s.parameters.num_workers = workers
    s.parameters.random_seed = seed
    st = s.Solve(m)
    dt = time.perf_counter() - t0
    if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return Layout(prob.item, status="UNKNOWN", seconds=dt, method="cpsat")
    bound = (s.BestObjectiveBound() + min(prob.budget_cu, big - 1)) / big / RATE_SCALE
    bound = min(bound, prob.capacity)
    drills = [c for c, x in zip(cands, xv) if s.Value(x)]
    belts = {t: None for t in tiles if s.Value(yv[t])}
    for (t, u), a in av.items():
        if s.Value(a):
            belts[t] = u
    root = next((t for t in rv if s.Value(rv[t])), None)
    status = "OPTIMAL" if st == cp_model.OPTIMAL else "FEASIBLE"
    lay = make_layout(prob, drills, belts, root, status=status, seconds=dt, method="cpsat")
    lay.bound = lay.rate if status == "OPTIMAL" else max(bound, lay.rate)
    if ext:
        lay.inc_cu = sum(ccu(c) for c in drills) + C.CONVEYOR_COST * sum(t not in fixed_b for t in belts)
        lay.inc_gr = sum(cgr(c) for c in drills)
    return lay


def lp_bound(prob: Problem) -> float:
    """Upper bound on the rate from the LP relaxation (HiGHS) of the model without the
    tree/acyclicity variables: packing + drill-touches-conveyor + capacity + budgets."""
    from scipy.optimize import linprog
    from scipy.sparse import lil_matrix

    cands = [c for c in prob.cands if c.cu <= prob.budget_cu and c.gr <= prob.budget_gr]
    if not cands or not prob.roots:
        return 0.0
    h, w = prob.free.shape
    tiles = [(y, x) for y in range(h) for x in range(w) if prob.free[y, x]]
    tid = {t: i for i, t in enumerate(tiles)}
    roots = list(prob.roots)
    nx, ny, nr = len(cands), len(tiles), len(roots)
    n = nx + ny + nr
    rows = len(tiles) + nx + 4 + ny
    A = lil_matrix((rows, n))
    b = np.zeros(rows)
    r = 0
    for t in tiles:  # packing
        A[r, nx + tid[t]] = 1
        b[r] = 1
        r += 1
    for i, c in enumerate(cands):
        for t in c.tiles():
            A[tid[t], i] = 1
        A[r, i] = 1  # x_p <= sum of adjacent y
        for t in c.adjacent():
            if t in tid:
                A[r, nx + tid[t]] = -1
        r += 1
    for i, c in enumerate(cands):
        A[r, i] = c.rate
        A[r + 1, i] = c.cu
        A[r + 2, i] = c.gr
    A[r + 1, nx:nx + ny] = C.CONVEYOR_COST
    for j, t in enumerate(roots):
        A[r + 1, nx + ny + j] = prob.roots[t]
        A[r + 3, nx + ny + j] = 1
    b[r:r + 4] = [prob.capacity, prob.budget_cu, prob.budget_gr, 1]
    r += 4
    for t in tiles:  # a conveyor needs a root somewhere: y_t <= sum r
        A[r, nx + tid[t]] = 1
        A[r, nx + ny:] = -1
        r += 1
    cvec = np.zeros(n)
    cvec[:nx] = [-c.rate for c in cands]
    out = linprog(cvec, A_ub=A.tocsr(), b_ub=b, bounds=(0, 1), method="highs")
    return float(-out.fun) if out.status == 0 else float("nan")


def solve_region(prob: Problem, method: str = "cpsat", **kw) -> Layout:
    from . import heuristics

    if method == "cpsat":
        return solve_cpsat(prob, **kw)
    if method == "cpsat_hint":
        # CP-SAT started from the greedy layout. Under a short time limit it may return nothing
        # or something worse than its starting point; then the greedy layout is kept.
        start = heuristics.solve_greedy(prob)
        lay = solve_cpsat(prob, hint=start, **kw)
        return lay if (lay.rate, -lay.total_cu) >= (start.rate, -start.total_cu) else start
    return {"greedy": heuristics.solve_greedy, "sa": heuristics.solve_sa,
            "lagrangian": heuristics.solve_lagrangian}[method](prob, **kw)
