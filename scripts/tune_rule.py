"""Tune the parametrised rule (mdplan/tuned_rule.py) on the training maps by random search plus
local refinement.

    python scripts/tune_rule.py --maps 0-39 --iters 300 --workers 4 --out results/tuned_rule.json
"""
import argparse
import json
import random
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mdplan.baselines import run_episode  # noqa: E402
from mdplan.env import MindustryEnv  # noqa: E402
from mdplan.tuned_rule import DEFAULT, make_rule  # noqa: E402

RANGES = {"a": (0.6, 2.0), "k": (0.0, 1.0), "c0": (0.0, 300.0), "up": (0.3, 2.0),
          "cu_bonus": (0.0, 2.0), "presses": (1, 6)}
_ENV = {}


def score_map(args):
    params, m = args
    env = _ENV.setdefault("env", MindustryEnv(range(64)))
    v, _ = run_episode(env, make_rule(params), map_seed=m, seed=0)
    return v


def sample(rng, around=None, scale=1.0):
    p = {}
    for k, (lo, hi) in RANGES.items():
        if around is None:
            v = rng.uniform(lo, hi)
        else:
            v = around[k] + rng.gauss(0, 0.15 * scale * (hi - lo))
        v = min(max(v, lo), hi)
        p[k] = int(round(v)) if k == "presses" else round(v, 3)
    return p


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps", default="0-39")
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="results/tuned_rule.json")
    a = ap.parse_args()
    lo, hi = (int(v) for v in a.maps.split("-"))
    maps = list(range(lo, hi + 1))
    rng = random.Random(0)
    t0 = time.time()
    hist = []
    with Pool(a.workers) as pool:
        def evaluate(p):
            return float(np.mean(pool.map(score_map, [(p, m) for m in maps])))

        best_p, best_v = dict(DEFAULT), evaluate(DEFAULT)
        print(f"plain rule {best_v:.0f}", flush=True)
        start = {**DEFAULT, "k": 0.3, "presses": 3}  # hand-picked from the lookahead's choices
        v = evaluate(start)
        print(f"hand-picked start {v:.0f}", flush=True)
        if v > best_v:
            best_p, best_v = start, v
        for it in range(a.iters):
            explore = it < a.iters // 3
            p = sample(rng) if explore else sample(rng, best_p, scale=max(0.2, 1 - it / a.iters))
            v = evaluate(p)
            hist.append({"it": it, "value": v, **p})
            if v > best_v:
                best_p, best_v = p, v
                print(f"it {it} new best {v:.0f} {p} ({(time.time() - t0) / 60:.1f} min)", flush=True)
            elif it % 20 == 0:
                print(f"it {it} ({(time.time() - t0) / 60:.1f} min) best {best_v:.0f}", flush=True)
            if it % 20 == 0:
                Path(a.out).write_text(json.dumps({"best": best_p, "value": best_v, "history": hist}, indent=1))
    Path(a.out).write_text(json.dumps({"best": best_p, "value": best_v, "history": hist}, indent=1))
    print("best", best_v, best_p)
