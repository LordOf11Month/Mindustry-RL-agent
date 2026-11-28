"""Solve every region of every map at all cached budget levels (PLAN.md 5.1), in parallel.

    python scripts/precompute.py --seeds 0-95 --workers 8
"""
import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mdplan.sim import CU_LEVELS, GR_LEVELS, load_mapdata, save_cache  # noqa: E402


def parse_seeds(s):
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def work(args):
    seed, solver, limit, cache_dir, map_kw = args
    t0 = time.time()
    md = load_mapdata(seed, cache_dir, map_kw, solver=solver,
                      solver_kw={"time_limit": limit} if solver.startswith("cpsat") else None)
    for rid in range(len(md.regions)):
        for cu in reversed(CU_LEVELS):  # high budgets first, so smaller ones can reuse them
            for gr in reversed(GR_LEVELS):
                md.layout(rid, cu, gr)
    save_cache(md)
    lays = list({id(l): l for k, l in md.cache.items() if len(k) == 3}.values())
    return seed, len(md.regions), len(lays), sum(l.status == "OPTIMAL" for l in lays), time.time() - t0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0-95")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--solver", default="cpsat_hint")
    ap.add_argument("--time-limit", type=float, default=0.5)
    ap.add_argument("--cache-dir", default="cache")
    ap.add_argument("--no-titanium", action="store_true", help="maps without titanium (hidden-ore training set)")
    a = ap.parse_args()
    map_kw = {"titanium": False} if a.no_titanium else None
    jobs = [(s, a.solver, a.time_limit, a.cache_dir, map_kw) for s in parse_seeds(a.seeds)]
    t0 = time.time()
    with Pool(a.workers) as pool:
        for seed, nreg, nlay, nopt, dt in pool.imap_unordered(work, jobs):
            print(f"map {seed}: {nreg} regions, {nlay} distinct layouts, {nopt} proven optimal, {dt:.0f}s", flush=True)
    print(f"done in {time.time() - t0:.0f}s")
