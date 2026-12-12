"""Extra experiments for the optimization paper (results/paper/). They complement
paper/code/run_opt_experiments.py (results/opt/) and use the same 336 instances.

    python paper/code/paper_experiments.py formulation   # depth labels (MTZ) vs single-commodity flow
    python paper/code/paper_experiments.py timelimit     # re-solve the instances not proven at 10 s with 60 s
    python paper/code/paper_experiments.py sa_seeds      # simulated annealing over 5 seeds
    python paper/code/paper_experiments.py bound_long    # build-order MILP bound with a 600 s limit
"""
import argparse
import csv
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from mdplan import packing  # noqa: E402
from run_opt_experiments import BUDGETS, instances  # noqa: E402

OUT = Path("results/paper")


def write_csv(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / name, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print(f"wrote {OUT / name} ({len(rows)} rows)", flush=True)


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def all_problems():
    for s, r, base, _ in instances():
        for cu, gr in BUDGETS:
            yield s, r, cu, gr, base.with_budget(cu, gr)


def exp_formulation(time_limit=10.0, workers=4):
    rows = []
    for s, r, cu, gr, p in all_problems():
        row = {"map": s, "region": r.id, "budget_cu": cu, "budget_gr": gr}
        for conn in ("depth", "flow"):
            lay = packing.solve_cpsat(p, time_limit=time_limit, workers=workers, conn=conn)
            assert not packing.check_layout(p, lay)
            row.update({f"{conn}_rate": lay.rate, f"{conn}_status": lay.status,
                        f"{conn}_bound": lay.bound, f"{conn}_s": lay.seconds})
        rows.append(row)
        print(row, flush=True)
    write_csv("formulation.csv", rows)


def exp_timelimit(time_limit=60.0, workers=4):
    q = {(int(r["map"]), int(r["region"]), int(r["budget_cu"]), int(r["budget_gr"])): r
         for r in read_csv("results/opt/quality.csv")}
    rows = []
    for s, r, cu, gr, p in all_problems():
        old = q.get((s, r.id, cu, gr))
        if old is None or old["cpsat_status"] == "OPTIMAL":
            continue
        lay = packing.solve_cpsat(p, time_limit=time_limit, workers=workers)
        rows.append({"map": s, "region": r.id, "budget_cu": cu, "budget_gr": gr,
                     "rate_10s": float(old["cpsat_rate"]), "bound_10s": float(old["cpsat_bound"]),
                     "rate_60s": lay.rate, "bound_60s": lay.bound, "status_60s": lay.status,
                     "seconds_60s": lay.seconds, "lp_bound": float(old["lp_bound"])})
        print(rows[-1], flush=True)
    write_csv("timelimit.csv", rows)


def exp_sa_seeds(seeds=range(5)):
    rows = []
    for s, r, cu, gr, p in all_problems():
        row = {"map": s, "region": r.id, "budget_cu": cu, "budget_gr": gr}
        for sd in seeds:
            lay = packing.solve_region(p, "sa", seed=sd)
            row[f"sa{sd}"] = lay.rate
        rows.append(row)
    write_csv("sa_seeds.csv", rows)


def _bound_one(args):
    m, tl = args
    from mdplan.bound import planning_bound
    from mdplan.sim import load_mapdata
    md = load_mapdata(m)
    t0 = time.time()
    val, status, d = planning_bound(md, actions=True, time_limit=tl)
    return {"map": m, "milp_bound": val, "milp_status": status, "best_plan": d.get("best_plan"),
            "seconds": time.time() - t0}


def exp_bound_long(time_limit=600.0, procs=4):
    with Pool(procs) as pool:
        rows = sorted(pool.map(_bound_one, [(m, time_limit) for m in range(48, 64)]), key=lambda r: r["map"])
    write_csv("bound_long.csv", rows)


EXPS = {"formulation": exp_formulation, "timelimit": exp_timelimit, "sa_seeds": exp_sa_seeds,
        "bound_long": exp_bound_long}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", choices=list(EXPS))
    EXPS[ap.parse_args().exp]()
