"""Evaluate the network-guided search on a range of maps.

    python scripts/eval_search.py --seeds 48-63 --depth 1 --k 3 --playout 0 --out results/search/d1.csv
"""
import argparse
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mdplan.baselines import run_episode  # noqa: E402
from mdplan.dqn import load_agent  # noqa: E402
from mdplan.env import MindustryEnv  # noqa: E402
from mdplan.search import Searcher  # noqa: E402
from mdplan.value import NaiveValue, load_value  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="48-63")
    ap.add_argument("--agent", default="results/dqfd_lookahead/best.pt")
    ap.add_argument("--value", default="results/value/best.pt")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--depth", type=int, default=1)
    ap.add_argument("--playout", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    lo, hi = (int(v) for v in a.seeds.split("-"))
    s = Searcher(load_agent(a.agent), NaiveValue() if a.value == "naive" else load_value(a.value), k=a.k, depth=a.depth, playout=a.playout)
    env = MindustryEnv(range(lo, hi + 1))
    rows = []
    for m in range(lo, hi + 1):
        t0 = time.time()
        v, _ = run_episode(env, s.policy, map_seed=m, seed=0)
        rows.append({"map": m, "value": v, "seconds": time.time() - t0})
        print(rows[-1], flush=True)
    env.save_caches()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
