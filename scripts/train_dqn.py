"""Train the DQN agent.

    python scripts/train_dqn.py --mode feature --out results/dqn_feature
    python scripts/train_dqn.py --mode learned --no-titanium --out results/hidden_learned   # hidden-ore run
    python scripts/train_dqn.py --mode learned --rule-info --safe --demos demos/*.npz --out results/dqfd_learned
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mdplan.dqn import train  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="feature", choices=["feature", "learned", "hybrid", "onehot"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=60000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--envs", type=int, default=8, help="environments stepped in parallel")
    ap.add_argument("--train-seeds", default="0-39")
    ap.add_argument("--val-seeds", default="40-47")
    ap.add_argument("--no-titanium", action="store_true", help="train on maps without titanium")
    ap.add_argument("--rule-info", action="store_true", help="observe the optimizer's layouts per region")
    ap.add_argument("--safe", action="store_true", help="copper-first action mask")
    ap.add_argument("--demos", nargs="*", default=None, help="demonstration files (scripts/make_demos.py)")
    ap.add_argument("--pretrain-steps", type=int, default=5000)
    ap.add_argument("--demo-frac", type=float, default=0.25)
    ap.add_argument("--eps-start", type=float, default=None, help="default 1.0, or 0.2 with demos")
    ap.add_argument("--init", default=None, help="start from this checkpoint")
    ap.add_argument("--augment", action="store_true", help="random rotations / mirrors of the map")
    ap.add_argument("--width", type=int, default=32, help="channels of the convolutional body")
    ap.add_argument("--bc", action="store_true", help="pure behaviour cloning (cross-entropy) on the demos")
    ap.add_argument("--pretrain-eval-every", type=int, default=0,
                    help="also evaluate on the validation maps every N demonstration updates")
    ap.add_argument("--rule-params", default=None,
                    help="json file with 'best' (scripts/tune_rule.py): rule information from the tuned rule")
    a = ap.parse_args()
    def rng(s):  # "0-39" or "0-39,100-219"
        return [m for part in s.split(",") for m in range(int(part.split("-")[0]), int(part.split("-")[-1]) + 1)]
    train(rng(a.train_seeds), rng(a.val_seeds), a.out, mode=a.mode, steps=a.steps, seed=a.seed, n_envs=a.envs,
          map_kw={"titanium": False} if a.no_titanium else None, rule_info=a.rule_info, safe=a.safe,
          demos=a.demos, pretrain_steps=a.pretrain_steps if a.demos else 0, demo_frac=a.demo_frac,
          eps_start=a.eps_start if a.eps_start is not None else (0.2 if a.demos else 1.0), init=a.init, pretrain_eval_every=a.pretrain_eval_every, bc=a.bc, augment=a.augment, width=a.width,
          rule_params=json.loads(Path(a.rule_params).read_text())["best"] if a.rule_params else None)
