"""Train the DQN agent.

    python scripts/train_dqn.py --mode feature --out results/dqn_feature
    python scripts/train_dqn.py --mode learned --no-titanium --out results/hidden_learned   # hidden-ore run
"""
import argparse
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
    a = ap.parse_args()
    rng = lambda s: list(range(int(s.split("-")[0]), int(s.split("-")[1]) + 1))
    train(rng(a.train_seeds), rng(a.val_seeds), a.out, mode=a.mode, steps=a.steps, seed=a.seed, n_envs=a.envs,
          map_kw={"titanium": False} if a.no_titanium else None)
