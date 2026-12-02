"""Training data for the value network: game states labelled with the score still to come.

    python scripts/make_value_data.py --seeds 0-39 --out data_value/train_0-39.npz

States come from varied play (the rule with random moves mixed in, the greedy rule, a trained
agent), so the network also sees states that good players would not reach. The label of a state
is the score the cost-ratio rule collects from it to the end of the game: the same number the
lookahead player computes with a full playout, so the network learns to replace that playout.
"""
import argparse
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mdplan.baselines import cost_ratio_policy, greedy_policy  # noqa: E402
from mdplan.dqn import to_env_action, valid_mask  # noqa: E402
from mdplan.env import MindustryEnv  # noqa: E402
from mdplan.lookahead import clone_env  # noqa: E402


def rule_value_to_go(env) -> float:
    e = clone_env(env)
    start, done = e.total_value, e.world.t >= e.horizon - 1e-9
    while not done:
        _, _, done, _, _ = e.step(cost_ratio_policy(e))
    return e.total_value - start


def noisy(policy, p, rng):
    def pol(env):
        if rng.random() < p:
            mask = valid_mask(env, safe=False)
            return to_env_action(env, int(rng.choice(np.nonzero(mask)[0].tolist())))
        return policy(env)
    return pol


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0-39")
    ap.add_argument("--agent", default="results/dqfd_lookahead/best.pt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--siblings", action="store_true",
                    help="at every 3rd state also store the state after each candidate move (same group)")
    a = ap.parse_args()
    lo, hi = (int(v) for v in a.seeds.split("-"))
    rng = random.Random(lo)
    from mdplan.dqn import load_agent
    agent = load_agent(a.agent, device="cpu")
    policies = [("rule+30%random", noisy(cost_ratio_policy, 0.3, rng)),
                ("greedy+20%random", noisy(greedy_policy, 0.2, rng)),
                ("agent+15%random", noisy(agent.policy, 0.15, rng)),
                ("rule+60%random", noisy(cost_ratio_policy, 0.6, rng))]
    env = MindustryEnv(range(lo, hi + 1), rule_info=True, safe=False)
    cols = {k: [] for k in ("seed", "dyn", "sc", "so_far", "to_go", "group")}
    from mdplan.search import Searcher
    cand = Searcher(agent, None, k=3)
    group = 0
    t0 = time.time()
    for s in range(lo, hi + 1):
        for name, pol in policies:
            obs, _ = env.reset(seed=0, options={"map_seed": s})
            done = False
            step = 0
            while not done:
                group += 1
                if not a.siblings:
                    states = [env]
                elif step % 3 == 1:
                    states = []
                    for act in cand.candidates(env):
                        e = clone_env(env)
                        e.rule_info = True
                        e.step(act)
                        if e.world.t < e.horizon - 1e-9:
                            states.append(e)
                else:
                    states = []
                for e in states:
                    o = e.obs_for(True)
                    cols["seed"].append(s)
                    cols["dyn"].append(np.round(o["dyn"] * 255).astype(np.uint8))
                    cols["sc"].append(o["scalars"])
                    cols["so_far"].append(e.total_value)
                    cols["to_go"].append(rule_value_to_go(e))
                    cols["group"].append(group)
                obs, _, done, _, _ = env.step(pol(env))
                step += 1
        print(f"map {s} done ({(time.time() - t0) / 60:.1f} min, {len(cols['seed'])} states)", flush=True)
    env.save_caches()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **{k: np.array(v) for k, v in cols.items()})
    print("wrote", a.out)
