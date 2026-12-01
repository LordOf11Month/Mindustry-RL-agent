"""Upper bound on the score of any policy: a relaxed planning problem solved as an LP (or MILP).

The real game is relaxed in these ways (each one can only raise the best score):
- every region may use any layout the optimizer has found for it (all entries of the layout cache:
  from-scratch, conflict re-solves and upgrades), at its in-region copper / graphite cost;
- the line from a region to the core is free (shared trunks can make it short, so 0 is safe);
- investment is fractional (a convex combination of layouts) and may be re-allocated freely,
  as long as the cumulative copper / graphite spent on a region never decreases;
- any number of builds per 30 s step (LP); the MILP version allows one new region per step;
- core capacity and space conflicts between regions / ports are ignored.
What still binds: start inventory, the timing of income (spending at step t only from items
delivered before t), presses (75 copper + 30 lead, at most 2/3 graphite/s each, 2 coal per
graphite) and the horizon.

Caveat: "any layout the optimizer has found" means the bound is for policies that build with our
optimizer (the agents' action space), assuming the cache holds the best layouts it can produce.
"""
from __future__ import annotations

import numpy as np
from ortools.linear_solver import pywraplp

from . import constants as C

PRESS_CU, PRESS_PB = 75, 30
PRESS_RATE = 1.0 / 1.5  # graphite per second per press (90 ticks)


def region_points(md, rid: int):
    """Pareto-optimal (copper, graphite, rate) layouts known for a region, plus the empty one."""
    pts = {(0, 0, 0.0)}
    for k, lay in md.cache.items():
        if isinstance(k, tuple) and k and k[0] == rid and lay is not None and not lay.empty:
            pts.add((int(lay.cost_cu), int(lay.cost_gr), round(float(lay.rate), 6)))
    pts = sorted(pts)
    keep = [p for p in pts if not any(q != p and q[0] <= p[0] and q[1] <= p[1] and q[2] >= p[2] for q in pts)]
    return keep


def planning_bound(md, horizon: float = C.HORIZON_SECONDS, step: float = C.STEP_SECONDS,
                   actions: bool = False, time_limit: float = 60.0):
    """Returns (bound on total weighted value, solver status, details dict).

    actions=False: LP (any number of builds per step).
    actions=True:  MILP with one action per step, like the real game: in each step at most one
                   region may receive more copper/graphite (a new build or an upgrade) or one press
                   is built. If the time limit stops the solver, its proven best bound is returned
                   (still a valid upper bound)."""
    T = int(round(horizon / step))
    s = pywraplp.Solver.CreateSolver("SCIP" if actions else "GLOP")
    if actions:
        s.SetTimeLimit(int(time_limit * 1000))
    inf = s.infinity()
    R = len(md.regions)
    items = [md.regions[r].item for r in range(R)]
    pts = [region_points(md, r) for r in range(R)]
    rate = {}  # (r, t) -> linear expression
    act = [[] for _ in range(T)]  # binaries "this step's action is ..."
    who = [[] for _ in range(T)]  # ... region id or "press"
    obj = 0
    cu_spend = [0] * T
    gr_spend = [0] * T
    for r in range(R):
        prev_cu = prev_gr = None
        m_cu = max(p[0] for p in pts[r]) or 1
        m_gr = max(p[1] for p in pts[r]) or 1
        for t in range(T):
            lam = [s.NumVar(0, 1, "") for _ in pts[r]]
            s.Add(sum(lam) <= 1)
            scu, sgr = s.NumVar(0, inf, ""), s.NumVar(0, inf, "")
            s.Add(scu >= sum(l * p[0] for l, p in zip(lam, pts[r])))
            s.Add(sgr >= sum(l * p[1] for l, p in zip(lam, pts[r])))
            if prev_cu is not None:
                s.Add(scu >= prev_cu)
                s.Add(sgr >= prev_gr)
            if actions and len(pts[r]) > 1:
                u = s.BoolVar("")
                act[t].append(u)
                who[t].append(r)
                s.Add(scu - (prev_cu if prev_cu is not None else 0) <= m_cu * u)
                s.Add(sgr - (prev_gr if prev_gr is not None else 0) <= m_gr * u)
            prev_cu, prev_gr = scu, sgr
            cu_spend[t] = cu_spend[t] + scu
            gr_spend[t] = gr_spend[t] + sgr
            rate[r, t] = sum(l * p[2] for l, p in zip(lam, pts[r]))
            obj = obj + step * C.REWARD_VEC[items[r]] * rate[r, t]
    # presses and graphite
    P = [(s.IntVar if actions else s.NumVar)(0, inf, "") for _ in range(T)]
    g = [s.NumVar(0, inf, "") for _ in range(T)]
    item_rate = lambda it, t: sum(rate[r, t] for r in range(R) if items[r] == it)
    for t in range(T):
        prev = P[t - 1] if t else 0
        s.Add(P[t] >= prev)
        if actions:
            u = s.BoolVar("")
            act[t].append(u)
            who[t].append("press")
            s.Add(P[t] - prev <= u)
            s.Add(sum(act[t]) <= 1)
        s.Add(g[t] <= PRESS_RATE * P[t])
        s.Add(2 * g[t] <= item_rate(C.ITEM_ID["coal"], t))
    start_cu = C.START_INVENTORY.get("copper", 0)
    for t in range(T):
        before = range(t)
        s.Add(cu_spend[t] + PRESS_CU * P[t] <= start_cu + step * sum(item_rate(C.COPPER, k) for k in before))
        s.Add(PRESS_PB * P[t] <= step * sum(item_rate(C.ITEM_ID["lead"], k) for k in before))
        s.Add(gr_spend[t] <= step * sum(g[k] for k in before))
    # graphite out (value 4) for 2 coal in (value 2 each) is value-neutral, so it is not in obj
    s.Maximize(obj)
    st = s.Solve()
    ok = st in (s.OPTIMAL, s.FEASIBLE)
    status = {s.OPTIMAL: "OPTIMAL", s.FEASIBLE: "FEASIBLE"}.get(st, str(st))
    val = s.Objective().BestBound() if actions else s.Objective().Value()
    detail = {"points": sum(len(p) for p in pts), "presses": P[-1].solution_value() if ok else None,
              "best_plan": s.Objective().Value() if ok else None}
    if actions and ok:  # the relaxed plan's action per step (region id, "press" or None)
        detail["plan"] = [next((w for u, w in zip(act[t], who[t]) if u.solution_value() > 0.5), None)
                          for t in range(T)]
    return float(val), status, detail
