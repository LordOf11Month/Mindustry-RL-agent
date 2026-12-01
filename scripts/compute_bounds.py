"""Upper bounds on the achievable score (mdplan/bound.py) for a range of maps.

    python scripts/compute_bounds.py --seeds 48-63 --time-limit 120 --out results/bounds.csv
"""
import argparse
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mdplan.bound import planning_bound  # noqa: E402
from mdplan.sim import load_mapdata  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="48-63")
    ap.add_argument("--time-limit", type=float, default=120.0)
    ap.add_argument("--out", default="results/bounds.csv")
    a = ap.parse_args()
    lo, hi = (int(v) for v in a.seeds.split("-"))
    rows = []
    for m in range(lo, hi + 1):
        md = load_mapdata(m)
        t0 = time.time()
        lp = planning_bound(md)[0]
        milp, status, d = planning_bound(md, actions=True, time_limit=a.time_limit)
        rows.append({"map": m, "lp_bound": lp, "milp_bound": milp, "milp_status": status,
                     "relaxed_plan": d.get("best_plan"), "seconds": time.time() - t0})
        print({k: (round(v) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
