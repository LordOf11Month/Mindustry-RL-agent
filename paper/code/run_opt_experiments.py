"""Optimization experiments (PLAN.md 5.4 and 12.2). Every table and figure of the optimization
paper comes from one sub-command; all use fixed seeds. They do not depend on the DQN.

    python paper/code/run_opt_experiments.py quality     # exact vs greedy vs SA vs Lagrangian; LP gap
    python paper/code/run_opt_experiments.py budget      # budget sensitivity of one region
    python paper/code/run_opt_experiments.py routing     # how often Manhattan is wrong; A* work
    python paper/code/run_opt_experiments.py multinet    # sequential routing vs rip-up-and-reroute
    python paper/code/run_opt_experiments.py production  # production LP, shadow prices
    python paper/code/run_opt_experiments.py figure      # example layouts (graphical-abstract material)
    python paper/code/run_opt_experiments.py all
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from mdplan import constants as C, packing, production, routing  # noqa: E402
from mdplan.mapgen import generate_map  # noqa: E402
from mdplan.regions import extract_regions  # noqa: E402

OUT = Path("results/opt")
MAP_SEEDS = range(100, 104)  # separate from the DQN maps
BUDGETS = [(60, 0), (100, 0), (150, 0), (250, 0), (250, 100), (500, 250)]


def write_csv(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / name, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print(f"wrote {OUT / name} ({len(rows)} rows)")


def instances(seeds=MAP_SEEDS):
    for s in seeds:
        g = generate_map(s)
        regs, _ = extract_regions(g)
        dist = routing.bfs_dist(g.buildable(), routing.core_ports(g))
        res = g.resource()
        for r in regs:
            yield s, r, packing.build_problem(g, r, dist, res=res), res


def exp_quality(time_limit=10.0, workers=4):
    rows = []
    for s, r, base, _ in instances():
        for cu, gr in BUDGETS:
            p = base.with_budget(cu, gr)
            ref = packing.solve_cpsat(p, time_limit=time_limit, workers=workers)
            if ref.empty:
                continue
            lp = packing.lp_bound(p)
            row = {"map": s, "region": r.id, "item": C.ITEMS[r.item], "ore_tiles": r.size,
                   "candidates": len(p.cands), "budget_cu": cu, "budget_gr": gr,
                   "cpsat_rate": ref.rate, "cpsat_cost": ref.total_cu, "cpsat_s": ref.seconds,
                   "cpsat_status": ref.status, "cpsat_bound": ref.bound, "lp_bound": lp}
            for meth in ("greedy", "sa", "lagrangian"):
                lay = packing.solve_region(p, meth)
                assert not packing.check_layout(p, lay), (meth, packing.check_layout(p, lay))
                row[f"{meth}_rate"] = lay.rate
                row[f"{meth}_s"] = lay.seconds
            row["lagrangian_dual"] = lay.bound
            rows.append(row)
        print(f"map {s} region {r.id} done", flush=True)
    write_csv("quality.csv", rows)
    summarize_quality(rows)


def summarize_quality(rows=None):
    if rows is None:
        with open(OUT / "quality.csv") as f:
            rows = [{k: (float(v) if k not in ("item", "cpsat_status") else v) for k, v in r.items()}
                    for r in csv.DictReader(f)]
    A = lambda k: np.array([r[k] for r in rows], dtype=float)
    ref = A("cpsat_rate")
    opt = np.array([r["cpsat_status"] == "OPTIMAL" or r["cpsat_rate"] >= r["cpsat_bound"] - 1e-6 for r in rows])
    out = [{"method": "cpsat (reference)", "mean_ratio_to_cpsat": 1.0, "share_equal_to_cpsat": 1.0,
            "median_seconds": float(np.median(A("cpsat_s"))), "max_seconds": float(A("cpsat_s").max())}]
    for m in ("greedy", "sa", "lagrangian"):
        ratio = A(f"{m}_rate") / ref
        out.append({"method": m, "mean_ratio_to_cpsat": float(ratio.mean()),
                    "share_equal_to_cpsat": float((ratio >= 1 - 1e-9).mean()),
                    "median_seconds": float(np.median(A(f"{m}_s"))), "max_seconds": float(A(f"{m}_s").max())})
    write_csv("quality_summary.csv", out)
    gap = A("lp_bound") / ref - 1
    info = [{"instances": len(rows), "rate_proven_optimal_share": float(opt.mean()),
             "mean_lp_gap": float(gap.mean()), "median_lp_gap": float(np.median(gap)),
             "max_lp_gap": float(gap.max()), "mean_gap_to_cpsat_bound_unproven":
                 float((A("cpsat_bound")[~opt] / ref[~opt] - 1).mean()) if (~opt).any() else 0.0}]
    write_csv("quality_bounds.csv", info)
    for o in out + info:
        print(o)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    for m, c in (("greedy", "C1"), ("sa", "C2"), ("lagrangian", "C3")):
        ax[0].scatter(A(f"{m}_s"), A(f"{m}_rate") / ref, s=8, alpha=0.5, c=c, label=m)
    ax[0].scatter(A("cpsat_s"), np.ones(len(rows)), s=8, alpha=0.5, c="C0", label="CP-SAT")
    ax[0].set_xscale("log")
    ax[0].set_xlabel("solve time [s]")
    ax[0].set_ylabel("rate / CP-SAT rate")
    ax[0].legend(fontsize=7)
    ax[1].hist(gap * 100, bins=30, color="C4")
    ax[1].set_xlabel("LP relaxation bound above CP-SAT rate [%]")
    ax[1].set_ylabel("instances")
    fig.tight_layout()
    fig.savefig(OUT / "quality.png", dpi=160)


def exp_budget(time_limit=10.0, workers=4):
    """Rate of one large region as the copper budget grows, with and without graphite."""
    best = max(instances(range(100, 104)), key=lambda t: t[1].size * (t[1].item == C.COPPER))
    s, r, base, _ = best
    rows = []
    for gr in (0, 250):
        for cu in range(40, 421, 20):
            p = base.with_budget(cu, gr)
            ref = packing.solve_cpsat(p, time_limit=time_limit, workers=workers)
            rows.append({"map": s, "region": r.id, "budget_cu": cu, "budget_gr": gr, "cpsat_rate": ref.rate,
                         "cpsat_status": ref.status, "cpsat_cost": ref.total_cu, "n_drills": len(ref.drills),
                         "greedy_rate": packing.solve_region(p, "greedy").rate,
                         "sa_rate": packing.solve_region(p, "sa").rate,
                         "lagrangian_rate": packing.solve_region(p, "lagrangian").rate,
                         "lp_bound": packing.lp_bound(p)})
            print(rows[-1], flush=True)
    write_csv("budget.csv", rows)
    fig, ax = plt.subplots(figsize=(5, 3.4))
    for gr, ls in ((0, "-"), (250, "--")):
        sub = [x for x in rows if x["budget_gr"] == gr]
        cu = [x["budget_cu"] for x in sub]
        for k, c in (("cpsat_rate", "C0"), ("greedy_rate", "C1"), ("lagrangian_rate", "C3"), ("lp_bound", "0.6")):
            ax.plot(cu, [x[k] for x in sub], ls, c=c, label=f"{k.replace('_rate', '')} (graphite {gr})")
    ax.axhline(C.CONVEYOR_CAPACITY, c="k", lw=0.5)
    ax.set_xlabel("copper budget")
    ax.set_ylabel("items / s")
    ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(OUT / "budget.png", dpi=160)


def exp_routing(n_maps=40, wall_covers=(0.10, 0.20, 0.30)):
    """Exact shortest path vs Manhattan estimate from region boxes to the core, and A* effort."""
    rows = []
    for wc in wall_covers:
        for s in range(200, 200 + n_maps):
            g = generate_map(s, wall_cover=wc)
            regs, _ = extract_regions(g)
            passable = g.buildable()
            ports = routing.core_ports(g)
            dist = routing.bfs_dist(passable, ports)
            occ = np.where(passable, routing.FREE, routing.BLOCKED).astype(np.int8)
            for r in regs:
                y, x = (int(v) for v in r.tiles[np.argmin(dist[r.tiles[:, 0], r.tiles[:, 1]] % 10 ** 6)])
                man = min(abs(y - py) + abs(x - px) for py, px in ports)
                exact = int(dist[y, x])
                mono = any(routing.monotone_path_exists(passable, (y, x), p) for p in ports
                           if abs(y - p[0]) + abs(x - p[1]) == man)
                t0 = time.perf_counter()
                _, _, exp_a = routing.astar(occ, [(y, x)], ports)
                ta = time.perf_counter() - t0
                t0 = time.perf_counter()
                _, _, exp_d = routing.astar(occ, [(y, x)], ports, heuristic=False)
                td = time.perf_counter() - t0
                rows.append({"wall_cover": wc, "map": s, "region": r.id, "manhattan": man, "exact": exact,
                             "reachable": exact >= 0, "monotone_path": mono, "astar_expanded": exp_a,
                             "dijkstra_expanded": exp_d, "astar_s": ta, "dijkstra_s": td})
    write_csv("routing.csv", rows)
    out = []
    for wc in wall_covers:
        sub = [x for x in rows if x["wall_cover"] == wc and x["reachable"]]
        allr = [x for x in rows if x["wall_cover"] == wc]
        wrong = [x for x in sub if x["exact"] != x["manhattan"]]
        out.append({"wall_cover": wc, "regions": len(allr), "unreachable_share": 1 - len(sub) / len(allr),
                    "manhattan_wrong_share": len(wrong) / len(sub),
                    "mean_extra_tiles_when_wrong": float(np.mean([x["exact"] - x["manhattan"] for x in wrong])) if wrong else 0.0,
                    "max_extra_tiles": max([x["exact"] - x["manhattan"] for x in sub]),
                    "monotone_check_agrees": float(np.mean([x["monotone_path"] == (x["exact"] == x["manhattan"]) for x in sub])),
                    "astar_expanded_mean": float(np.mean([x["astar_expanded"] for x in sub])),
                    "dijkstra_expanded_mean": float(np.mean([x["dijkstra_expanded"] for x in sub]))})
        print(out[-1])
    write_csv("routing_summary.csv", out)


def exp_multinet(n_cases=200, n_nets=6, size=20, seed=0):
    """Several lines on a small crowded grid: plain sequential A* vs rip-up-and-reroute."""
    rng = np.random.default_rng(seed)
    rows = []
    for case in range(n_cases):
        occ = np.where(rng.random((size, size)) < 0.22, routing.BLOCKED, routing.FREE).astype(np.int8)
        free = np.argwhere(occ == routing.FREE)
        pick = free[rng.choice(len(free), 2 * n_nets, replace=False)]
        nets = []
        for k in range(n_nets):
            a, b = tuple(int(v) for v in pick[2 * k]), tuple(int(v) for v in pick[2 * k + 1])
            occ[a] = routing.BELT  # the start is an existing belt end
            nets.append(([a], [b]))
        for name, rip in (("sequential", False), ("rip_up", True)):
            paths, cost, rounds = routing.route_nets(occ, nets, rip_up=rip)
            rows.append({"case": case, "method": name, "routed": sum(p is not None for p in paths),
                         "all_routed": all(p is not None for p in paths), "copper": cost, "rounds": rounds})
    write_csv("multinet.csv", rows)
    out = []
    for name in ("sequential", "rip_up"):
        sub = [x for x in rows if x["method"] == name]
        out.append({"method": name, "all_routed_share": float(np.mean([x["all_routed"] for x in sub])),
                    "mean_nets_routed": float(np.mean([x["routed"] for x in sub])),
                    "mean_rounds": float(np.mean([x["rounds"] for x in sub]))})
        print(out[-1])
    write_csv("multinet_summary.csv", out)


def exp_production():
    """Production-planning LP: how the plan and the shadow prices change with coal income."""
    rows = []
    for coal in np.arange(0.0, 6.01, 0.5):
        res = production.plan_production({"coal": float(coal), "sand": 4.0, "copper": 3.0})
        row = {"coal_income": float(coal), "value": res["value"]}
        row.update({f"n_{k}": v for k, v in res["counts"].items()})
        row.update({f"price_{k.split(':')[1]}": v for k, v in res["shadow"].items()})
        rows.append(row)
        print({k: round(v, 3) for k, v in row.items()})
    write_csv("production.csv", rows)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    x = [r["coal_income"] for r in rows]
    for k in ("n_graphite", "n_silicon", "n_combustion-generator"):
        ax[0].plot(x, [r[k] for r in rows], label=k[2:])
    ax[0].set_xlabel("coal income [items/s]")
    ax[0].set_ylabel("schematics running")
    ax[0].legend(fontsize=7)
    for k in ("price_coal", "price_sand", "price_power"):
        ax[1].plot(x, [r[k] for r in rows], label="shadow price " + k[6:])
    ax[1].set_xlabel("coal income [items/s]")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "production.png", dpi=160)


def exp_figure(time_limit=10.0, workers=4):
    """The same region solved by each method, drawn side by side."""
    from mdplan.viz import draw_layout
    s, r, base, res = max(instances(range(100, 102)), key=lambda t: t[1].size * (t[1].item == C.COPPER))
    p = base.with_budget(200, 0)
    fig, ax = plt.subplots(1, 4, figsize=(13, 3.6))
    for a, (meth, kw) in zip(ax, (("greedy", {}), ("sa", {}), ("lagrangian", {}),
                                  ("cpsat", {"time_limit": time_limit, "workers": workers}))):
        lay = packing.solve_region(p, meth, **kw)
        draw_layout(a, p, lay, res)
        a.set_title(f"{meth}: {lay.rate:.2f} items/s, {lay.total_cu} Cu ({lay.status.lower()})", fontsize=8)
    fig.suptitle(f"map {s}, region {r.id} ({C.ITEMS[r.item]}), budget 200 copper", fontsize=9)
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "layouts.png", dpi=160)
    print(f"wrote {OUT / 'layouts.png'}")


EXPS = {"quality": exp_quality, "budget": exp_budget, "routing": exp_routing, "multinet": exp_multinet,
        "production": exp_production, "figure": exp_figure}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", choices=list(EXPS) + ["all", "summary"])
    a = ap.parse_args()
    if a.exp == "summary":
        summarize_quality()
    else:
        for name in (EXPS if a.exp == "all" else [a.exp]):
            print(f"== {name} ==")
            EXPS[name]()
