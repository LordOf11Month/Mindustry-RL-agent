"""Does a leaf judge pick the same move as a real playout?

    python scripts/test_value_choice.py results/value/pair.pt

At states visited by the rule with 30% random moves on the validation maps (40-47), every
candidate move of the search is judged three ways: a full rule playout (the truth, as the
lookahead player computes it), the value network, and the simple guess (income x time left).
Reports how often each judge picks the playout's best move and how much score its pick loses.
"""
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mdplan.baselines import cost_ratio_policy  # noqa: E402
from mdplan.dqn import load_agent  # noqa: E402
from mdplan.env import MindustryEnv  # noqa: E402
from mdplan.lookahead import rollout_value  # noqa: E402
from mdplan.search import Searcher, _clone  # noqa: E402
from mdplan.value import NaiveValue, load_value  # noqa: E402

if __name__ == "__main__":
    judges = {"naive": NaiveValue()}
    for path in sys.argv[1:]:
        judges[Path(path).stem] = load_value(path)
    rng = random.Random(1)
    cand = Searcher(load_agent("results/dqfd_lookahead/best.pt"), None, k=3)
    env = MindustryEnv(range(40, 48))
    res = {k: [] for k in judges}
    for m in range(40, 48):
        env.reset(options={"map_seed": m})
        for step in range(60):
            if step % 6 == 3:
                acts = cand.candidates(env)
                if len(acts) > 1:
                    true = np.array([rollout_value(env, a) for a in acts])
                    kids = []
                    for a in acts:
                        e = _clone(env)
                        e.step(a)
                        kids.append(e)
                    so_far = np.array([e.total_value for e in kids])
                    obs = [e.obs_for(True) for e in kids]
                    for k, judge in judges.items():
                        c = int(np.argmax(so_far + judge.predict(env, obs)))
                        res[k].append((c == int(np.argmax(true)), (true.max() - true[c]) / true.max()))
            a = cost_ratio_policy(env) if rng.random() > 0.3 else int(rng.choice(np.nonzero(env.action_masks())[0]))
            env.step(a)
    for k, v in res.items():
        v = np.array(v)
        print(f"{k:8s} states {len(v)}  same best move as playout {v[:, 0].mean():.0%}  "
              f"mean loss vs best {v[:, 1].mean():.2%}  worst {v[:, 1].max():.1%}")
