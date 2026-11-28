"""Compare baselines and trained agents on held-out maps (PLAN.md section 8).

    python scripts/eval_agents.py --agents feature=results/dqn_feature/best.pt learned=results/dqn_learned/best.pt
    python scripts/eval_agents.py --no-titanium-trained ... (see --help)
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mdplan.baselines import POLICIES, run_episode, static_optimum  # noqa: E402
from mdplan.env import MindustryEnv  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="48-63")
    ap.add_argument("--agents", nargs="*", default=[], help="name=checkpoint ...")
    ap.add_argument("--out", default="results/eval.csv")
    ap.add_argument("--random-repeats", type=int, default=5)
    a = ap.parse_args()
    lo, hi = (int(v) for v in a.seeds.split("-"))
    seeds = list(range(lo, hi + 1))
    env = MindustryEnv(seeds)
    policies = dict(POLICIES)
    if a.agents:
        from mdplan.dqn import load_agent
        for spec in a.agents:
            name, path = spec.split("=")
            policies["dqn_" + name] = load_agent(path).policy
    rows = []
    for s in seeds:
        row = {"map": s, "regions": len(env.mapdata(s).regions), "static_optimum": static_optimum(env.mapdata(s))}
        for name, pol in policies.items():
            reps = a.random_repeats if name == "random" else 1
            row[name] = float(np.mean([run_episode(env, pol, map_seed=s, seed=k)[0] for k in range(reps)]))
        rows.append(row)
        print({k: round(v) for k, v in row.items()}, flush=True)
    env.save_caches()
    names = [k for k in rows[0] if k not in ("map", "regions")]
    mean = {"map": "mean", "regions": np.mean([r["regions"] for r in rows])}
    mean.update({k: float(np.mean([r[k] for r in rows])) for k in names})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows + [mean])
    print("\nmean total weighted value over", len(seeds), "held-out maps")
    best_rule = max(mean[k] for k in POLICIES)
    for k in names:
        wins = "" if not k.startswith("dqn") else \
            f"   beats cost_ratio on {sum(r[k] > r['cost_ratio'] for r in rows)}/{len(rows)} maps"
        print(f"  {k:16s} {mean[k]:10.0f}   {mean[k] / best_rule:6.2f} x best rule{wins}")
    print("wrote", a.out)
