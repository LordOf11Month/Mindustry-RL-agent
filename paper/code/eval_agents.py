"""Compare baselines and trained agents on held-out maps (PLAN.md section 8).

    python paper/code/eval_agents.py --agents feature=results/dqn_feature/best.pt learned=results/dqn_learned/best.pt
    python paper/code/eval_agents.py --no-titanium-trained ... (see --help)
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mdplan.baselines import POLICIES, run_episode, static_optimum  # noqa: E402
from mdplan.env import MindustryEnv  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="48-63")
    ap.add_argument("--agents", nargs="*", default=[], help="name=checkpoint ...")
    ap.add_argument("--out", default="results/eval.csv")
    ap.add_argument("--random-repeats", type=int, default=5)
    ap.add_argument("--lookahead", action="store_true", help="also run the rollout lookahead teacher (slow)")
    ap.add_argument("--lookahead-agent", default=None, help="name of an agent to use inside the lookahead")
    ap.add_argument("--no-static", action="store_true", help="skip the static reference")
    a = ap.parse_args()
    lo, hi = (int(v) for v in a.seeds.split("-"))
    seeds = list(range(lo, hi + 1))
    env = MindustryEnv(seeds)
    policies = dict(POLICIES)
    if a.lookahead:
        from mdplan.lookahead import lookahead_policy
        policies["lookahead"] = lookahead_policy
    if a.agents:
        from mdplan.dqn import load_agent
        for spec in a.agents:
            name, path = spec.split("=")
            policies["dqn_" + name] = load_agent(path).policy
    if a.lookahead_agent:
        from mdplan.lookahead import agent_lookahead
        policies["lookahead_" + a.lookahead_agent] = agent_lookahead(policies["dqn_" + a.lookahead_agent])
    rows = []
    for s in seeds:
        row = {"map": s, "regions": len(env.mapdata(s).regions)}
        if not a.no_static:
            row["static_optimum"] = static_optimum(env.mapdata(s))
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
        wins = "" if not (k.startswith("dqn") or k.startswith("lookahead")) else \
            f"   beats cost_ratio on {sum(r[k] > r['cost_ratio'] for r in rows)}/{len(rows)} maps"
        print(f"  {k:16s} {mean[k]:10.0f}   {mean[k] / best_rule:6.2f} x best rule{wins}")
    print("wrote", a.out)
