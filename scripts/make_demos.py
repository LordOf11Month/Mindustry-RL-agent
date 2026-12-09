"""Record teacher demonstrations for DQfD training (mdplan.dqn.train(demos=...)).

    python scripts/make_demos.py --teacher lookahead --seeds 0-39 --out demos/lookahead_0-39.npz

With --noise p the executed action is replaced by a random valid one with probability p, so the
demonstrations also cover states the teacher would not reach; the teacher's label is kept.
"""
import argparse
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mdplan.baselines import cost_ratio_policy  # noqa: E402
from mdplan.dqn import from_env_action, to_env_action, valid_mask  # noqa: E402
from mdplan.env import MindustryEnv  # noqa: E402
from mdplan.lookahead import lookahead_policy  # noqa: E402

TEACHERS = {"cost_ratio": cost_ratio_policy, "lookahead": lookahead_policy, "tuned_lookahead": None, "net_search": None}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="lookahead", choices=list(TEACHERS))
    ap.add_argument("--seeds", default="0-39")
    ap.add_argument("--episodes", type=int, default=1, help="episodes per map")
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--driver", default=None,
                    help="DAgger: a checkpoint whose moves are played; the teacher only labels the states")
    ap.add_argument("--rule-params", default="results/tuned_rule.json",
                    help="tuned rule (teacher tuned_lookahead); also used for the rule information")
    ap.add_argument("--search-agent", default="results/dqfd_tuned/best.pt",
                    help="teacher net_search: policy network that proposes the candidates")
    ap.add_argument("--depth", type=int, default=1, help="teacher net_search: search depth")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(1)
    lo, hi = (int(v) for v in a.seeds.split("-"))
    params = None
    if a.teacher == "tuned_lookahead":
        import json
        from mdplan.tuned_rule import make_lookahead
        params = json.loads(Path(a.rule_params).read_text())["best"]
        teacher = make_lookahead(params)
    elif a.teacher == "net_search":  # network-guided search over tuned-rule playouts
        import json
        from mdplan.dqn import load_agent
        from mdplan.search import RolloutSearcher
        from mdplan.tuned_rule import make_rule
        params = json.loads(Path(a.rule_params).read_text())["best"]
        teacher = RolloutSearcher(load_agent(a.search_agent, device="cpu"), make_rule(params), depth=a.depth).policy
    else:
        teacher = TEACHERS[a.teacher]
    env = MindustryEnv(range(lo, hi + 1), rule_info=True, safe=True, rule_params=params)
    rng = random.Random(lo)
    driver = None
    if a.driver:
        from mdplan.dqn import load_agent
        driver = load_agent(a.driver, device="cpu")
    cols = {k: [] for k in ("seed", "dyn", "sc", "mask", "a", "ae", "r", "dyn2", "sc2", "mask2", "d")}
    t0 = time.time()
    for s in range(lo, hi + 1):
        for ep in range(a.episodes):
            obs, _ = env.reset(seed=ep, options={"map_seed": s})
            done = False
            while not done:
                mask = valid_mask(env)
                ae = from_env_action(env, teacher(env))
                if not mask[ae]:  # the teacher may pick what the agent's mask forbids
                    ae = -1
                if rng.random() < a.noise:
                    act = int(rng.choice(np.nonzero(mask)[0].tolist()))
                elif driver is not None:
                    act = driver.act(env, obs)  # obs must carry the driver's rule information
                else:
                    act = ae if ae >= 0 else int(rng.choice(np.nonzero(mask)[0].tolist()))
                obs2, r, done, _, _ = env.step(to_env_action(env, act))
                for k, v in (("seed", s), ("dyn", np.round(obs["dyn"] * 255).astype(np.uint8)), ("sc", obs["scalars"]),
                             ("mask", mask), ("a", act), ("ae", ae), ("r", r),
                             ("dyn2", np.round(obs2["dyn"] * 255).astype(np.uint8)), ("sc2", obs2["scalars"]),
                             ("mask2", valid_mask(env)), ("d", float(done))):
                    cols[k].append(v)
                obs = obs2
            print(f"map {s} episode {ep}: value {env.total_value:.0f}  ({(time.time() - t0) / 60:.1f} min)", flush=True)
    env.save_caches()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **{k: np.array(v) for k, v in cols.items()})
    print("wrote", a.out, len(cols["a"]), "transitions")
