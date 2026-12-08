"""Score the tuned rule, and optionally a lookahead on top of it, on a range of maps.

    python scripts/eval_tuned.py --params results/tuned_rule.json --maps 40-47 --lookahead --k 3
"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mdplan.baselines import run_episode  # noqa: E402
from mdplan.env import MindustryEnv  # noqa: E402
from mdplan.tuned_rule import make_lookahead, make_rule  # noqa: E402


def play(args):
    params, m, look, k = args
    pol = make_lookahead(params, k) if look else make_rule(params)
    return m, run_episode(MindustryEnv([m]), pol, map_seed=m, seed=0)[0]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", required=True, help="json file with 'best', or inline json")
    ap.add_argument("--maps", default="40-47")
    ap.add_argument("--lookahead", action="store_true")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out")
    a = ap.parse_args()
    params = json.loads(Path(a.params).read_text())["best"] if Path(a.params).exists() else json.loads(a.params)
    lo, hi = (int(v) for v in a.maps.split("-"))
    with Pool(a.workers) as pool:
        res = dict(pool.map(play, [(params, m, a.lookahead, a.k) for m in range(lo, hi + 1)]))
    for m, v in sorted(res.items()):
        print(m, round(v))
    print("params", params, "lookahead" if a.lookahead else "rule", "mean", round(np.mean(list(res.values()))))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text("map,value\n" + "".join(f"{m},{v}\n" for m, v in sorted(res.items())))
