"""How well does a network imitate the teacher on held-out states?

    python scripts/imitation_metrics.py results/bc_ce/best.pt ... --demos demos_val/*.npz

Reports agreement with the teacher on all states, and on the states where the teacher does NOT
take the rule's move (the part a network must learn beyond copying the rule), next to the
agreement of simply copying the rule.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mdplan.dqn import A_PRESS, A_WAIT, load_agent  # noqa: E402
from mdplan.env import MindustryEnv  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("agents", nargs="+")
    ap.add_argument("--demos", nargs="+", required=True)
    ap.add_argument("--bias", type=float, nargs="+", default=[0.0])
    a = ap.parse_args()
    data = [np.load(p) for p in a.demos]
    d = {k: np.concatenate([x[k] for x in data]) for k in ("seed", "dyn", "sc", "mask", "ae")}
    keep = d["ae"] >= 0
    d = {k: v[keep] for k, v in d.items()}
    env = MindustryEnv([0])
    rule = []
    for s, dyn, sc in zip(d["seed"], d["dyn"], d["sc"]):
        rm = env.mapdata(int(s)).region_map
        if sc[-2] > 0.5:
            rule.append(A_PRESS)
        elif sc[-1] > 0.5:
            rule.append(A_WAIT)
        else:
            sel = rm[dyn[-1] > 127]
            rule.append(int(sel[0]) if len(sel) else A_WAIT)
    rule = np.array(rule)
    dev = rule != d["ae"]
    print(f"{len(rule)} states, teacher deviates from the rule on {dev.mean():.1%}")
    print(f"{'copy the rule':40s} agree {np.mean(rule == d['ae']):.3f}  on deviations 0.000")
    for path in a.agents:
        ag = load_agent(path, device="cpu")
        pred = []
        with torch.no_grad():
            for i in range(0, len(rule), 256):
                j = slice(i, i + 256)
                st = [ag.static(env, int(s)) for s in d["seed"][j]]
                q, _ = ag.net(torch.stack([t for t, _ in st]), torch.tensor(d["dyn"][j]).float() / 255,
                              torch.tensor(d["sc"][j]), torch.stack([r for _, r in st]))
                q = q.numpy()
                q[~d["mask"][j]] = -1e9
                pred.append(q)
        Q = np.concatenate(pred)
        for bias in a.bias:
            q = Q.copy()
            q[np.arange(len(rule)), rule] += bias  # trust the rule unless the network is confident
            p = q.argmax(1)
            ok = p == d["ae"]
            print(f"{path:40s} bias {bias:5.2f} agree {ok.mean():.3f}  on deviations {ok[dev].mean():.3f}  "
                  f"wrong deviations {np.mean((p != rule) & ~ok):.3f}")
