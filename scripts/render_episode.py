"""Play one episode with a policy and save a picture of the final factory.

    python scripts/render_episode.py --policy cost_ratio --map 48
    python scripts/render_episode.py --policy results/dqn_feature/best.pt --map 48
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from mdplan import constants as C  # noqa: E402
from mdplan.baselines import POLICIES, run_episode  # noqa: E402
from mdplan.env import MindustryEnv  # noqa: E402
from mdplan.viz import map_image  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="cost_ratio")
    ap.add_argument("--map", type=int, default=48)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    env = MindustryEnv([a.map])
    if a.policy in POLICIES:
        pol, name = POLICIES[a.policy], a.policy
    else:
        from mdplan.dqn import load_agent
        pol, name = load_agent(a.policy).policy, "dqn"
    value, log = run_episode(env, pol, map_seed=a.map, seed=0)
    for rec in log:
        if rec["built"] is not None:
            what = "press" if rec["built"] == "press" else f"region {rec['built']} ({C.ITEMS[env.md.regions[rec['built']].item]})"
            print(f"t={rec['t'] - env.step_seconds:5.0f}s  {what:24s} {'ok' if rec['ok'] else 'FAILED'}")
    fig, ax = plt.subplots(1, 2, figsize=(10, 5))
    ax[0].imshow(map_image(env.md.gmap), interpolation="nearest")
    ax[0].set_title(f"map {a.map}")
    ax[1].imshow(map_image(env.md.gmap, env.world), interpolation="nearest")
    ax[1].set_title(f"{name}: value {value:.0f} after {env.horizon / 60:.0f} min")
    for x in ax:
        x.set_xticks([])
        x.set_yticks([])
    fig.tight_layout()
    out = a.out or f"results/episode_{name}_map{a.map}.png"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    print(f"total value {value:.0f}; wrote {out}")
