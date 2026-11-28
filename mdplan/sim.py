"""Economy simulator: world state, building, steady-state flow (PLAN.md section 6)."""
from __future__ import annotations

import os
import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import constants as C
from . import packing, production, routing
from .mapgen import GameMap, generate_map
from .regions import extract_regions
from .routing import BELT, BLOCKED, FREE

# Budget levels at which region layouts are cached (PLAN.md 5.1 "precompute").
CU_LEVELS = [25, 32, 40, 50, 60, 70, 80, 95, 110, 130, 150, 175, 200, 250, 300, 400, 500]
GR_LEVELS = [0, 10, 30, 60, 120, 250]

# kinds of built tiles, for observations and drawing
K_NONE, K_DRILL, K_BELT, K_JUNCTION, K_PRESS = range(5)


def quantize(v, levels):
    """Largest level <= v, or None if v is below the lowest level."""
    out = None
    for lv in levels:
        if lv <= v:
            out = lv
    return out


class MapData:
    """Everything static about one map: regions, distances, region problems, layout cache."""

    def __init__(self, gmap: GameMap, solver: str = "cpsat_hint", solver_kw: dict | None = None):
        self.gmap = gmap
        self.regions, self.region_map = extract_regions(gmap)
        self.res = gmap.resource()
        self.ore_mask = self.res >= 0
        self.ports = routing.core_ports(gmap)
        self.dist_core = routing.bfs_dist(gmap.buildable(), self.ports)
        self.problems = [packing.build_problem(gmap, r, self.dist_core, res=self.res) for r in self.regions]
        self.solver = solver
        self.solver_kw = {"time_limit": 1.0} if solver_kw is None and solver.startswith("cpsat") else (solver_kw or {})
        self.cache: dict = {}
        self.cache_dirty = False
        # cheapest possible build per region: (copper, graphite) for each usable drill type
        self.min_cost = []
        for p in self.problems:
            opts = []
            if p.roots and p.cands:
                ext = min(p.roots.values()) + C.CONVEYOR_COST
                for k in sorted({c.kind for c in p.cands}):
                    cost = C.DRILLS[C.DRILL_NAMES[k]]["cost"]
                    opts.append((ext + cost.get("copper", 0), cost.get("graphite", 0)))
            self.min_cost.append(opts)

    # -- layout cache -------------------------------------------------------------------
    def solve(self, rid: int, cu: int, gr: int, occupied=None) -> packing.Layout:
        if occupied is None:
            prob = self.problems[rid].with_budget(cu, gr)
            return packing.solve_region(prob, self.solver, **self.solver_kw)
        # Something was built inside the region's box: solve again around it. These solves are
        # remembered too, keyed by what is occupied inside the box.
        base = self.problems[rid]
        h, w = base.free.shape
        key = (rid, cu, gr, occupied[base.y0:base.y0 + h, base.x0:base.x0 + w].tobytes())
        lay = self.cache.get(key)
        if lay is None:
            prob = packing.build_problem(self.gmap, self.regions[rid], self.dist_core, occupied,
                                         self.res).with_budget(cu, gr)
            kw = dict(self.solver_kw)
            if "time_limit" in kw:
                kw["time_limit"] = min(kw["time_limit"], 0.3)
            lay = self.cache[key] = packing.solve_region(prob, self.solver, **kw)
            self.cache_dirty = True
        return lay

    def upgrade(self, rid: int, old: packing.Layout, cu: int, gr: int, capacity: float, occupied) -> packing.Layout:
        """Best layout that keeps `old` and adds to it with (cu, gr). Solved on demand with
        CP-SAT (started from the old layout) and remembered."""
        base = self.problems[rid]
        h, w = base.free.shape
        key = (rid, "up", tuple(sorted(old.drills)), tuple(sorted(old.belts)), cu, gr, round(capacity, 3),
               occupied[base.y0:base.y0 + h, base.x0:base.x0 + w].tobytes())
        lay = self.cache.get(key)
        if lay is None:
            prob = packing.extension_problem(self.gmap, self.regions[rid], self.dist_core, occupied, self.res,
                                             old, capacity).with_budget(cu, gr)
            lay = self.cache[key] = packing.solve_cpsat(prob, time_limit=0.3, hint=old)
            self.cache_dirty = True
        return lay

    def layout(self, rid: int, cu: float, gr: float) -> packing.Layout:
        """Cached layout for the budget rounded down to the cache levels."""
        qcu, qgr = quantize(cu, CU_LEVELS), quantize(gr, GR_LEVELS)
        if qcu is None:
            return packing.Layout(self.regions[rid].item)
        key = (rid, qcu, qgr)
        lay = self.cache.get(key)
        if lay is None:
            # A layout solved for a larger budget that also fits this one is still the best here.
            for k2, l2 in self.cache.items():
                if len(k2) != 3:
                    continue
                r2, cu2, gr2 = k2
                if (r2 == rid and cu2 >= qcu and gr2 >= qgr and not l2.empty
                        and l2.total_cu <= qcu and l2.cost_gr <= qgr):
                    lay = l2
                    break
            if lay is None:
                lay = self.solve(rid, qcu, qgr)
            self.cache[key] = lay
            self.cache_dirty = True
        return lay

    def affordable(self, rid: int, cu: float, gr: float) -> bool:
        return any(cu >= c and gr >= g for c, g in self.min_cost[rid])


def load_mapdata(seed: int, cache_dir: str | Path | None = "cache", map_kw: dict | None = None,
                 **kw) -> MapData:
    md = MapData(generate_map(seed, **(map_kw or {})), **kw)
    md.cache_path = None
    if cache_dir is not None:
        tag = "_".join(f"{k}{v}" for k, v in sorted((map_kw or {}).items()))
        md.cache_path = Path(cache_dir) / f"map{seed}_{md.solver}{'_' + tag if tag else ''}.pkl"
        if md.cache_path.exists():
            with open(md.cache_path, "rb") as f:
                md.cache = pickle.load(f)
    return md


def save_cache(md: MapData):
    if getattr(md, "cache_path", None) is not None and md.cache_dirty:
        md.cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = md.cache_path.with_suffix(f".tmp{os.getpid()}")  # atomic: several runs share the cache
        with open(tmp, "wb") as f:
            pickle.dump(md.cache, f)
        os.replace(tmp, md.cache_path)
        md.cache_dirty = False


@dataclass
class Line:
    """One conveyor line: from a region (or a press output) to the core or into another line."""
    kind: str  # "region" | "press"
    parent: int  # index of the line it merges into, -1 = core
    trunk: list  # tiles other lines may merge into / presses may tap
    item: int = -1
    rate: float = 0.0  # region: mined items/s ; press: max graphite/s
    source: int = -1  # press: index of the tapped coal line
    rid: int = -1
    layout: packing.Layout | None = None
    cost_cu: int = 0


class World:
    """Mutable game state on one map."""

    def __init__(self, md: MapData, start_inventory: dict | None = None, infinite: bool = False,
                 merge: bool = True):
        self.md = md
        g = md.gmap
        self.occ = np.where(g.buildable(), FREE, BLOCKED).astype(np.int8)
        self.kind = np.zeros(g.shape, dtype=np.int8)
        self.inv = np.zeros(C.N_ITEMS)
        for k, v in (C.START_INVENTORY if start_inventory is None else start_inventory).items():
            self.inv[C.ITEM_ID[k]] = v
        self.infinite = infinite
        if infinite:
            self.inv[:] = 10 ** 6
        self.merge = merge  # may a new line join an existing one (shared trunk)?
        self.t = 0.0
        self.lines: list[Line] = []
        self.built = np.zeros(len(md.regions), dtype=bool)
        self.rates = np.zeros(C.N_ITEMS)
        self.press_use: dict = {}
        self.sch = production.load_schematics()["graphite"]
        self.last_info = {}
        self.blocked: set = set()  # regions that cannot be connected right now
        self.press_blocked = False
        self.failed: dict = {}  # region -> budget level at which the last build attempt failed
        self.no_upgrade: dict = {}  # region -> state in which the last upgrade attempt gained nothing
        self.placed: list = []  # every block placed, in order: dicts for the in-game replay
        self._root_yx = [np.array(list(p.roots)) + (p.y0, p.x0) if p.roots else np.zeros((0, 2), int)
                         for p in md.problems]
        self._static_ext = [min(p.roots.values()) if p.roots else None for p in md.problems]
        self._refresh()

    # -- queries ------------------------------------------------------------------------
    @property
    def n_presses(self):
        return sum(ln.kind == "press" for ln in self.lines)

    def free_ports(self):
        return [p for p in self.md.ports if self.occ[p] == FREE]

    def _max_load(self):
        """Worst-case flow through every line (all drills running, nothing tapped)."""
        load = [0.0] * len(self.lines)
        for i, ln in enumerate(self.lines):
            a = i
            while a != -1:
                load[a] += ln.rate
                a = self.lines[a].parent
        return load

    def goals(self, rate: float = 0.0, exclude: int = -1) -> dict:
        """Tiles where a new line carrying `rate` items/s may end -> line it joins (-1 = core)."""
        out = {}
        if self.merge and self.lines:
            load = self._max_load()
            H, W = self.occ.shape
            for i, ln in enumerate(self.lines):
                a, ok = i, i != exclude
                while ok and a != -1:
                    ok = load[a] + rate <= C.CONVEYOR_CAPACITY + 1e-9 and a != exclude
                    a = self.lines[a].parent
                if not ok:
                    continue
                for (y, x) in ln.trunk:
                    for dy, dx in routing.DIRS:
                        t = (y + dy, x + dx)
                        if 0 <= t[0] < H and 0 <= t[1] < W and self.occ[t] == FREE:
                            out.setdefault(t, i)
        for p in self.free_ports():
            out[p] = -1
        return out

    def _refresh(self):
        """Distance from every free tile to the nearest place a line can end."""
        self.dist_goal = routing.bfs_dist(self.occ == FREE, list(self.goals()))

    def min_ext(self, rid: int):
        """Cheapest line from the region's box edge to a goal, or None if cut off."""
        yx = self._root_yx[rid]
        if len(yx) == 0:
            return None
        d = self.dist_goal[yx[:, 0], yx[:, 1]]
        d = d[d >= 0]
        return int(d.min()) if len(d) else None

    def region_mask(self) -> np.ndarray:
        """Regions that can plausibly be built now (cheap estimate, PLAN.md 5.2)."""
        md = self.md
        cu, gr = self.inv[C.COPPER], self.inv[C.GRAPHITE]
        mask = np.zeros(len(md.regions), dtype=bool)
        for r in range(len(md.regions)):
            if self.built[r] or not md.min_cost[r] or r in self.blocked:
                continue
            ext = self.min_ext(r)
            if ext is None:
                continue
            # same budget rounding as build_region, so "available" means the optimizer will be
            # asked with a budget that covers at least the cheapest build
            if self.failed.get(r) == (quantize(cu, CU_LEVELS), quantize(gr, GR_LEVELS)):
                continue
            qcu = quantize(cu + max(self._static_ext[r] - ext, 0), CU_LEVELS) or 0
            qgr = quantize(gr, GR_LEVELS) or 0
            mask[r] = any(qcu >= c and qgr >= g for c, g in md.min_cost[r])
        return mask

    # -- upgrades ("build on top") ---------------------------------------------------------
    def line_of(self, rid: int) -> int:
        return next(i for i, ln in enumerate(self.lines) if ln.rid == rid)

    def _upgrade_state(self, rid: int):
        """(copper level, graphite level, capacity the region's line may reach) or None."""
        li = self.line_of(rid)
        load = self._max_load()
        spare, a = C.CONVEYOR_CAPACITY, li
        while a != -1:
            spare = min(spare, C.CONVEYOR_CAPACITY - load[a])
            a = self.lines[a].parent
        qcu = quantize(self.inv[C.COPPER], CU_LEVELS)
        if qcu is None or spare < 0.05:
            return None
        return qcu, quantize(self.inv[C.GRAPHITE], GR_LEVELS) or 0, round(self.lines[li].rate + spare, 3)

    def upgrade_mask(self) -> np.ndarray:
        """Built regions where adding to the layout may pay off now."""
        mask = np.zeros(len(self.md.regions), dtype=bool)
        for ln in self.lines:
            if ln.kind == "region":
                st = self._upgrade_state(ln.rid)
                mask[ln.rid] = st is not None and self.no_upgrade.get(ln.rid) != st
        return mask

    def preview_upgrade(self, rid: int):
        """The extended layout the optimizer would build now, or None if nothing can be gained."""
        st = self._upgrade_state(rid) if self.built[rid] else None
        if st is None:
            return None
        line = self.lines[self.line_of(rid)]
        occupied = self.occ != FREE
        for (y, x, _) in line.layout.drills:
            occupied[y:y + 2, x:x + 2] = False
        for t in line.layout.belts:
            occupied[t] = False
        lay = self.md.upgrade(rid, line.layout, st[0], st[1], st[2], occupied)
        if lay.empty or lay.rate <= line.rate + 1e-6 or lay.inc_cu > self.inv[C.COPPER] or lay.inc_gr > self.inv[C.GRAPHITE]:
            self.no_upgrade[rid] = st
            return None
        return lay

    def upgrade_region(self, rid: int) -> bool:
        """Keep everything in the region and add drills / conveyors / drill-tier swaps."""
        self.last_info = {"type": "upgrade", "rid": rid, "ok": False}
        lay = self.preview_upgrade(rid)
        if lay is None:
            return False
        line = self.lines[self.line_of(rid)]
        old = line.layout
        for (y, x, k) in sorted(set(lay.drills) - set(old.drills)):  # new drills and tier swaps
            self.occ[y:y + 2, x:x + 2] = BLOCKED
            self.kind[y:y + 2, x:x + 2] = K_DRILL
            self.placed.append({"block": C.DRILL_NAMES[k], "pos": (y, x)})
        for t, n in lay.belts.items():
            if t not in old.belts:
                self.occ[t] = BELT
                self.kind[t] = K_BELT
                self._record_belt(t, n)
        if not self.infinite:
            self.inv[C.COPPER] -= lay.inc_cu
            self.inv[C.GRAPHITE] -= lay.inc_gr
        gain = lay.rate - line.rate
        line.rate, line.layout = lay.rate, lay
        line.cost_cu += lay.inc_cu
        self.blocked.clear()
        self.failed.clear()
        self.press_blocked = False
        self.no_upgrade.clear()
        self._update_flow()
        self.last_info = {"type": "upgrade", "rid": rid, "ok": True, "rate": lay.rate, "gain": gain, "cost": lay.inc_cu}
        return True

    def spare_coal(self):
        """Indices of coal lines that still deliver coal to the core."""
        used = {}
        for j, u in self.press_use.items():
            src = self.lines[j].source
            used[src] = used.get(src, 0.0) + u
        return [i for i, b in enumerate(self.lines)
                if b.kind == "region" and b.item == C.COAL and b.rate - used.get(i, 0.0) > 0.05]

    def press_possible(self) -> bool:
        cost = self.sch["cost"]
        return (not self.press_blocked and self.inv[C.COPPER] >= cost["copper"] + 2
                and self.inv[C.LEAD] >= cost["lead"] and bool(self.spare_coal()))

    # -- building -----------------------------------------------------------------------
    def _conflict(self, lay: packing.Layout) -> bool:
        for (y, x, _) in lay.drills:
            if (self.occ[y:y + 2, x:x + 2] != FREE).any():
                return True
        return any(self.occ[t] != FREE for t in lay.belts)

    def _route_out(self, occ, start, rate, exclude=-1):
        """Route a line from `start` to the core or into another line. -> (path, cost, parent)."""
        goals = {t: p for t, p in self.goals(rate, exclude).items() if occ[t] == FREE or t == start}
        if start in goals:
            return [], 0, goals[start]
        path, cost, _ = routing.astar(occ, [start], list(goals), self.md.ore_mask)
        if path is None:
            return None, None, None
        return path, cost, goals[path[-1][:2]]

    def preview(self, rid: int) -> packing.Layout:
        """The layout the optimizer would build now (cached; nothing is changed)."""
        ext = self.min_ext(rid)
        if self.built[rid] or ext is None:
            return packing.Layout(self.md.regions[rid].item)
        budget, gr = int(self.inv[C.COPPER]) + max(self._static_ext[rid] - ext, 0), int(self.inv[C.GRAPHITE])
        lay = self.md.layout(rid, budget, gr)
        if not lay.empty and self._conflict(lay):
            lay = self.md.solve(rid, quantize(budget, CU_LEVELS) or 0, quantize(gr, GR_LEVELS) or 0,
                                occupied=self.occ != FREE)
            if lay.empty:
                self.blocked.add(rid)  # other buildings leave no room; only a map change helps
        return lay

    def build_region(self, rid: int) -> bool:
        md = self.md
        self.last_info = {"type": "region", "rid": rid, "ok": False}
        ext = self.min_ext(rid)
        if self.built[rid] or ext is None:
            return False
        cu, gr = int(self.inv[C.COPPER]), int(self.inv[C.GRAPHITE])
        # Cached layouts assume the line runs all the way to the core. If an existing line is
        # closer, the saved copper is added to the budget.
        budget = cu + max(self._static_ext[rid] - ext, 0)
        route_failed = False
        for _ in range(len(CU_LEVELS) + 4):
            lay = md.layout(rid, budget, gr)
            if not lay.empty and self._conflict(lay):  # something was built over the cached layout
                lay = md.solve(rid, quantize(budget, CU_LEVELS) or 0, quantize(gr, GR_LEVELS) or 0,
                               occupied=self.occ != FREE)
                route_failed = route_failed or (lay.empty and budget >= CU_LEVELS[-1] // 2)
            if lay.empty:
                break
            occ = self.occ.copy()
            for (y, x, _) in lay.drills:
                occ[y:y + 2, x:x + 2] = BLOCKED
            for t in lay.belts:
                occ[t] = BELT
            path, pcost, parent = self._route_out(occ, lay.root, lay.rate)
            if path is None:
                # No line with enough spare capacity is reachable: try a smaller (slower) layout.
                route_failed = True
                budget = (quantize(budget, CU_LEVELS) or 0) - 1
                continue
            total = lay.cost_cu + pcost
            if total <= cu:
                break
            budget -= max(total - cu, 1)  # the real line is longer than the estimate: shrink, retry
        else:
            lay = packing.Layout(md.regions[rid].item)
        if lay.empty:
            if route_failed:
                self.blocked.add(rid)  # more copper will not help until the map changes
            else:  # not possible at this budget level: leave the mask until the budget grows
                self.failed[rid] = (quantize(cu, CU_LEVELS), quantize(gr, GR_LEVELS))
            return False
        routing.commit_path(occ, lay.root, path)
        self.occ = occ
        for (y, x, _) in lay.drills:
            self.kind[y:y + 2, x:x + 2] = K_DRILL
        for t in lay.belts:
            self.kind[t] = K_BELT
        for (y, x, j) in path:
            self.kind[y, x] = K_JUNCTION if j else K_BELT
        if not self.infinite:
            self.inv[C.COPPER] -= total
            self.inv[C.GRAPHITE] -= lay.cost_gr
        trunk = [lay.root] + [(y, x) for (y, x, j) in path if not j]
        for (y, x, k) in lay.drills:
            self.placed.append({"block": C.DRILL_NAMES[k], "pos": (y, x)})
        for t, n in lay.belts.items():
            if n is not None:
                self._record_belt(t, n)
        self._record_line(lay.root, path, parent)
        self.lines.append(Line("region", parent, trunk, lay.item, lay.rate, rid=rid, layout=lay, cost_cu=total))
        self.built[rid] = True
        self.failed.clear()
        self.blocked.clear()
        self.press_blocked = False
        self._seal(trunk[-1], parent)
        self._update_flow()
        self.last_info = {"type": "region", "rid": rid, "ok": True, "rate": lay.rate, "cost": total,
                          "line": len(path), "line_estimate": lay.ext, "merged": parent != -1}
        return True

    def _record_belt(self, t, nxt):
        self.placed.append({"block": "conveyor", "pos": tuple(t), "dir": (nxt[0] - t[0], nxt[1] - t[1])})

    def _line_target(self, last, parent):
        """The tile a line's last conveyor points at: a core tile or a tile of the parent line."""
        targets = set(self.md.gmap.core_tiles()) if parent == -1 else set(self.lines[parent].trunk)
        for dy, dx in routing.DIRS:
            t = (last[0] + dy, last[1] + dx)
            if t in targets:
                return t
        raise RuntimeError("line end is not next to its target")

    def _record_line(self, start, path, parent):
        """Record the conveyors of a routed line (start tile included) with their directions."""
        pts = [tuple(start)] + [(y, x) for (y, x, _) in path]
        junction = [False] + [j for (_, _, j) in path]
        for i, t in enumerate(pts):
            if junction[i]:
                self.placed.append({"block": "junction", "pos": t})
            else:
                self._record_belt(t, pts[i + 1] if i + 1 < len(pts) else self._line_target(t, parent))

    def _seal(self, last, parent):
        """A belt that receives a side input can no longer be turned into a junction."""
        if parent == -1:
            return
        for dy, dx in routing.DIRS:
            t = (last[0] + dy, last[1] + dx)
            if t in self.lines[parent].trunk and self.occ[t] in (routing.BELT_H, routing.BELT_V):
                self.occ[t] = BELT

    def build_press(self) -> bool:
        """Place the graphite schematic and route coal in and graphite out.

        Placement: among all positions and 4 rotations, minimise (tap line length + output line
        length) using exact BFS distances; the best candidates are then routed with A*."""
        self.last_info = {"type": "press", "ok": False}
        if not self.press_possible():
            return False
        md, sch = self.md, self.sch
        out_rate = sch["recipe"]["out"]["graphite"]
        H, W = self.occ.shape
        freem = self.occ == FREE
        unbuilt_ore = np.zeros((H, W), dtype=bool)
        for r, reg in enumerate(md.regions):
            if not self.built[r]:
                unbuilt_ore[reg.tiles[:, 0], reg.tiles[:, 1]] = True
        ok_tile = freem & ~unbuilt_ore
        options = []
        for src in self.spare_coal():
            d_out = routing.bfs_dist(freem, list(self.goals(out_rate, exclude=src)))
            d_src = routing.bfs_dist(freem, self.lines[src].trunk)
            for rot in range(4):
                cells, pin, pout, (h, w) = production.footprint(sch, rot)
                allc = cells + [pin, pout]
                for y in range(H - h + 1):
                    for x in range(W - w + 1):
                        gi, go = (y + pin[0], x + pin[1]), (y + pout[0], x + pout[1])
                        if d_src[gi] < 1 or d_out[go] < 0:
                            continue
                        if not all(ok_tile[y + cy, x + cx] for cy, cx in allc):
                            continue
                        options.append((int(d_src[gi]) - 1 + int(d_out[go]), src, rot, y, x))
        options.sort()
        for est, src, rot, y, x in options[:8]:
            cells, pin, pout, _ = production.footprint(sch, rot)
            occ = self.occ.copy()
            body = [(y + cy, x + cx) for cy, cx in cells]
            gi, go = (y + pin[0], x + pin[1]), (y + pout[0], x + pout[1])
            for t in body:
                occ[t] = BLOCKED
            occ[go] = BLOCKED  # keep the input line off the output port
            starts = self.lines[src].trunk
            pin_path, c1, _ = routing.astar(occ, starts, [gi], md.ore_mask)
            if pin_path is None:
                continue
            routing.commit_path(occ, routing.path_start(starts, pin_path), pin_path)
            occ[go] = BELT
            pout_path, c2, parent = self._route_out(occ, go, out_rate, exclude=src)
            if pout_path is None:
                continue
            # the schematic's own two conveyors are in its cost; the input port is the last path tile
            total = sch["cost"]["copper"] + (c1 - C.CONVEYOR_COST) + c2
            if total > self.inv[C.COPPER]:
                continue
            routing.commit_path(occ, go, pout_path)
            self.occ = occ
            for t in body:
                self.kind[t] = K_PRESS
            self.kind[go] = K_BELT
            for (py, px, j) in pin_path + pout_path:
                self.kind[py, px] = K_JUNCTION if j else K_BELT
            if not self.infinite:
                self.inv[C.COPPER] -= total
                self.inv[C.LEAD] -= sch["cost"]["lead"]
            trunk = [go] + [(py, px) for (py, px, j) in pout_path if not j]
            # In the real game a belt cannot branch by itself: the tap point becomes a router.
            tap = routing.path_start(starts, pin_path)
            self.placed.append({"block": "router", "pos": tuple(tap)})
            pts = [(py, px) for (py, px, _) in pin_path]
            for i, t in enumerate(pts):
                if pin_path[i][2]:
                    self.placed.append({"block": "junction", "pos": t})
                elif i + 1 < len(pts):
                    self._record_belt(t, pts[i + 1])
                else:  # the input port feeds the press
                    self._record_belt(t, next(b for b in body if abs(b[0] - t[0]) + abs(b[1] - t[1]) == 1))
            self.placed.append({"block": "graphite-press", "pos": (min(b[0] for b in body), min(b[1] for b in body))})
            self.lines.append(Line("press", parent, trunk, C.GRAPHITE, out_rate, source=src, cost_cu=total))
            self._record_line(go, pout_path, parent)
            self._seal(trunk[-1], parent)
            self.blocked.clear()
            self._update_flow()
            self.last_info = {"type": "press", "ok": True, "cost": total, "source": src}
            return True
        self.press_blocked = len(options) == 0 or self.inv[C.COPPER] >= 300  # no place / no route
        return False

    # -- time ---------------------------------------------------------------------------
    def _update_flow(self):
        rec = self.sch["recipe"]
        self.rates, self.press_use = production.solve_flow(
            [{"kind": ln.kind, "parent": ln.parent, "item": ln.item, "rate": ln.rate, "source": ln.source}
             for ln in self.lines], rec["in"]["coal"], rec["out"]["graphite"])
        self._refresh()

    def advance(self, dt: float) -> float:
        """Run the economy for dt seconds. Returns the weighted value delivered to the core."""
        delivered = self.rates * dt
        self.t += dt
        if not self.infinite:
            self.inv = np.minimum(self.inv + delivered, C.CORE_CAPACITY)  # a full core voids items
        return float(C.REWARD_VEC @ delivered)
