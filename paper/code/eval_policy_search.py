"""Score and time the policy network alone and the network-guided search on a range of maps.

    python paper/code/eval_policy_search.py --agent results/dqfd_tuned/best.pt --maps 40-47 --mode net
    python paper/code/eval_policy_search.py --agent results/dqfd_tuned/best.pt --mode search --depth 2 --beam 2
    python paper/code/eval_policy_search.py --mode rule            # the tuned rule, for comparison

Search candidates: the network's top-k moves + the tuned rule's choice + WAIT + PRESS; leaves are
valued by tuned-rule playouts. --agent none searches over the rule's candidates only.
"""
import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mdplan.baselines import run_episode  # noqa: E402
from mdplan.env import MindustryEnv  # noqa: E402
from mdplan.tuned_rule import make_lookahead, make_rule  # noqa: E402

A = None


def init(args):
    global A
    A = args


def play(m):
    import torch
    torch.set_num_threads(1)
    params = json.loads(Path(A.params).read_text())["best"]
    rule = make_rule(params)
    agent = None
    if A.agent != "none" and A.mode in ("net", "search"):
        from mdplan.dqn import load_agent
        agent = load_agent(A.agent, device="cpu")
    if A.mode == "rule":
        pol = rule
    elif A.mode == "lookahead":
        pol = make_lookahead(params)
    elif A.mode == "net":
        pol = agent.policy
    else:
        from mdplan.search import RolloutSearcher
        pol = RolloutSearcher(agent, rule, k=A.k, depth=A.depth, beam=A.beam).policy
    env = MindustryEnv([m], rule_info=agent is not None, safe=agent is not None,
                       rule_params=agent.rule_params if agent else None)
    run_episode(env, rule, map_seed=m, seed=0)  # warm the layout cache so timings compare fairly
    t = time.time()
    v = run_episode(env, pol, map_seed=m, seed=0)[0]
    return m, v, time.time() - t


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", default="results/dqfd_tuned/best.pt")
    ap.add_argument("--params", default="results/tuned_rule.json")
    ap.add_argument("--mode", default="net", choices=["net", "search", "rule", "lookahead"])
    ap.add_argument("--maps", default="40-47")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--beam", type=int, default=2)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out")
    A = ap.parse_args()
    lo, hi = (int(v) for v in A.maps.split("-"))
    with Pool(A.workers, initializer=init, initargs=(A,)) as pool:
        res = pool.map(play, range(lo, hi + 1))
    for m, v, t in res:
        print(f"{m} {v:.0f} {t:.1f}s")
    vals, times = np.array([r[1] for r in res]), np.array([r[2] for r in res])
    label = A.mode + (f" depth={A.depth} beam={A.beam} k={A.k}" if A.mode == "search" else "")
    print(f"{label}: mean {vals.mean():.0f}  time per game {times.mean():.1f}s")
    if A.out:
        Path(A.out).parent.mkdir(parents=True, exist_ok=True)
        Path(A.out).write_text("map,value,seconds\n" + "".join(f"{m},{v},{t}\n" for m, v, t in res))
