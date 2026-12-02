"""Train the value network on data from scripts/make_value_data.py.

    python scripts/train_value.py --train data_value/v_0-9.npz ... --val data_value/v_40-47.npz --out results/value/best.pt
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mdplan.value import train_value  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--val", nargs="+", required=True)
    ap.add_argument("--out", default="results/value/best.pt")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--mode", default="learned")
    ap.add_argument("--sib", nargs="*", default=[], help="sibling-state files (make_value_data.py --siblings)")
    ap.add_argument("--pair-weight", type=float, default=1.0)
    a = ap.parse_args()
    train_value(a.train, a.val, a.out, mode=a.mode, epochs=a.epochs, sib_paths=a.sib,
                pair_weight=a.pair_weight)
