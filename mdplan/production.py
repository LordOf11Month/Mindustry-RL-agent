"""Production lines: schematic library, production-planning LP, steady-state flow LP."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from . import constants as C

SCHEMATIC_FILE = Path(__file__).resolve().parent.parent / "data" / "schematics.json"


def load_schematics(path=SCHEMATIC_FILE) -> dict:
    with open(path) as f:
        return {k: v for k, v in json.load(f).items() if not k.startswith("_")}


def rotate(pos, size, rot):
    """Rotate a [row, col] cell of a (rows, cols) footprint by rot * 90 degrees clockwise."""
    (r, c), (h, w) = pos, size
    for _ in range(rot % 4):
        r, c, h, w = c, h - 1 - r, w, h
    return (r, c)


def footprint(sch: dict, rot: int):
    """Cells of a placeable schematic at a rotation: (block cells, input cell, output cell, size)."""
    size = tuple(sch["size"])
    cells = []
    for b in sch["blocks"]:
        for dy in range(b["size"]):
            for dx in range(b["size"]):
                cells.append(rotate((b["pos"][0] + dy, b["pos"][1] + dx), size, rot))
    rsize = size if rot % 2 == 0 else (size[1], size[0])
    return cells, rotate(tuple(sch["input"]["pos"]), size, rot), rotate(tuple(sch["output"]["pos"]), size, rot), rsize


def plan_production(income: dict, schematics: dict | None = None, weights: dict | None = None,
                    budget: dict | None = None, use=("graphite", "silicon", "combustion-generator")):
    """Production-planning LP (flow balance).

      maximise   sum_k w_k * sold_k
      subject to sold_k + sum_s n_s * (in_sk - out_sk) <= income_k    for every item k
                 sum_s n_s * power_s <= 0                             (generators have power < 0)
                 sum_s n_s * cost_sk <= budget_k                      (optional)
                 n_s, sold_k >= 0

    n_s is the (fractional) number of schematic s running. Returns counts, sales, the objective
    and the dual values: the shadow price of one extra item/s of each resource.
    """
    schematics = schematics or load_schematics()
    weights = dict(C.REWARD_WEIGHT, silicon=8.0) if weights is None else weights  # silicon value: our assumption
    names = [s for s in use if s in schematics]
    items = sorted({k for s in names for part in ("in", "out") for k in schematics[s]["recipe"][part]} | set(income))
    ns, nk = len(names), len(items)
    c = np.zeros(ns + nk)
    c[ns:] = [-weights.get(k, 0.0) for k in items]
    rows, rhs, labels = [], [], []
    for i, k in enumerate(items):
        row = np.zeros(ns + nk)
        row[ns + i] = 1.0
        for j, s in enumerate(names):
            rec = schematics[s]["recipe"]
            row[j] = rec["in"].get(k, 0.0) - rec["out"].get(k, 0.0)
        rows.append(row)
        rhs.append(income.get(k, 0.0))
        labels.append(("item", k))
    row = np.zeros(ns + nk)
    row[:ns] = [schematics[s].get("power", 0.0) for s in names]
    rows.append(row)
    rhs.append(0.0)
    labels.append(("power", "power"))
    for k, bk in (budget or {}).items():
        row = np.zeros(ns + nk)
        row[:ns] = [schematics[s]["cost"].get(k, 0.0) for s in names]
        rows.append(row)
        rhs.append(bk)
        labels.append(("budget", k))
    res = linprog(c, A_ub=np.array(rows), b_ub=np.array(rhs), bounds=(0, None), method="highs")
    if res.status != 0:
        raise RuntimeError(res.message)
    duals = -res.ineqlin.marginals
    return {
        "counts": dict(zip(names, res.x[:ns])),
        "sold": dict(zip(items, res.x[ns:])),
        "value": -res.fun,
        "shadow": {f"{kind}:{name}": float(d) for (kind, name), d in zip(labels, duals)},
        "slack": {f"{kind}:{name}": float(s) for (kind, name), s in zip(labels, res.ineqlin.residual)},
    }


def solve_flow(lines, recipe_in: float, recipe_out: float, capacity: float = C.CONVEYOR_CAPACITY,
               weights=C.REWARD_VEC):
    """Steady-state network flow of the factory (PLAN.md 6.1), as an LP.

    lines: one entry per conveyor line, a dict with
        parent  index of the line it merges into, -1 = straight into the core
        kind    "region" (with item, rate) or "press" (with source = index of the tapped coal line)
    Variables: d_i = flow of region i that reaches the core, c_j = coal flow into press j.
    Constraints: d_i + (coal tapped from i) <= rate_i          (free disposal)
                 flow through every line <= conveyor capacity   (lines that merged share a belt)
    Returns (delivered items/s per item id, coal used per press line index).
    """
    delivered = np.zeros(C.N_ITEMS)
    n = len(lines)
    if n == 0:
        return delivered, {}
    gain = recipe_out / recipe_in
    cvec = np.zeros(n)
    ub = np.zeros(n)
    for i, ln in enumerate(lines):
        if ln["kind"] == "region":
            cvec[i] = -weights[ln["item"]]
            ub[i] = min(ln["rate"], capacity)
        else:
            cvec[i] = -(weights[C.GRAPHITE] * gain + 1e-3)  # tie with selling coal -> make graphite
            ub[i] = min(recipe_in, capacity)
    rows, rhs = [], []
    for i, ln in enumerate(lines):  # source balance
        if ln["kind"] == "region":
            row = np.zeros(n)
            row[i] = 1.0
            for j, lj in enumerate(lines):
                if lj["kind"] == "press" and lj["source"] == i:
                    row[j] = 1.0
            rows.append(row)
            rhs.append(ln["rate"])
    through = np.zeros((n, n))  # through[a, i] = 1 if line i's flow passes along line a
    for i, ln in enumerate(lines):
        coef = 1.0 if ln["kind"] == "region" else gain
        a = i
        while a != -1:
            through[a, i] = coef
            a = lines[a]["parent"]
    for a in range(n):
        if np.count_nonzero(through[a]) > 1:
            rows.append(through[a])
            rhs.append(capacity)
    res = linprog(cvec, A_ub=np.array(rows) if rows else None, b_ub=np.array(rhs) if rows else None,
                  bounds=list(zip(np.zeros(n), ub)), method="highs")
    x = res.x
    use = {}
    for i, ln in enumerate(lines):
        if ln["kind"] == "region":
            delivered[ln["item"]] += x[i]
        else:
            delivered[C.GRAPHITE] += gain * x[i]
            use[i] = float(x[i])
    return delivered, use
