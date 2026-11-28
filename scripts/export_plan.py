"""Play one episode and export it as a plan the custom Mindustry build can replay.

    python scripts/export_plan.py --policy cost_ratio --map 48
    python scripts/export_plan.py --policy results/dqn_feature/best.pt --map 48 --name dqn_map48

The plan is written to mindustry-src/core/assets/planner/<name>.json and listed in index.txt.
Coordinates are converted to the game's: x = column, y = height - 1 - row (y points up),
rotation 0/1/2/3 = right/up/left/down. A 2x2 block is addressed by its bottom-left tile.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mdplan import constants as C  # noqa: E402
from mdplan.baselines import POLICIES  # noqa: E402
from mdplan.env import MindustryEnv  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "mindustry-src" / "core" / "assets" / "planner"
ROT = {(0, 1): 0, (-1, 0): 1, (0, -1): 2, (1, 0): 3}
SIZE2 = {"mechanical-drill", "pneumatic-drill", "graphite-press"}


def items(vec, digits=1):
    return {C.ITEMS[i]: round(float(v), digits) for i, v in enumerate(vec) if v > 1e-9}


def export(policy: str, map_seed: int, name: str | None = None, out_dir: Path = OUT_DIR):
    env = MindustryEnv([map_seed])
    if policy in POLICIES:
        pol, pname = POLICIES[policy], policy
    else:
        from mdplan.dqn import load_agent
        pol, pname = load_agent(policy).policy, "dqn"
    name = name or f"{pname}_map{map_seed}"
    env.reset(seed=0, options={"map_seed": map_seed})
    g, w = env.md.gmap, env.world
    H, W = g.shape
    gy = lambda r: H - 1 - r

    def block(rec):
        r, c = rec["pos"]
        out = {"b": rec["block"], "x": int(c), "y": int(gy(r) - 1 if rec["block"] in SIZE2 else gy(r))}
        if "dir" in rec:
            out["r"] = ROT[tuple(rec["dir"])]
        return out

    steps, delivered, done, seen = [], np.zeros(C.N_ITEMS), False, 0
    start_inv = items(w.inv, 0)
    while not done:
        t = w.t
        _, _, done, _, info = env.step(pol(env))
        delivered += w.rates * env.step_seconds
        label = "wait"
        if info["built"] is not None:
            what = "graphite press" if info["built"] == "press" else \
                f"region {info['built']} ({C.ITEMS[env.md.regions[info['built']].item]})"
            if info.get("upgrade"):
                what = "upgrade " + what
            label = what if info["ok"] else what + " - not possible"
        steps.append({"t": t, "label": label, "blocks": [block(r) for r in w.placed[seen:]],
                      "sim": {"inventory": items(w.inv), "delivered": items(delivered), "rates": items(w.rates, 3),
                              "value": round(env.total_value, 1)}})
        seen = len(w.placed)
    flip = lambda a: a[::-1].ravel().tolist()  # row 0 of the file is the bottom row of the game map
    cy, cx = g.core_center()
    plan = {"name": name, "policy": pname, "map_seed": map_seed, "width": W, "height": H,
            "step_seconds": env.step_seconds, "horizon": env.horizon, "start_inventory": start_inv,
            "floors": C.FLOORS, "ores": C.ORES, "floor": flip(g.floor), "ore": flip(g.ore),
            "wall": flip((g.block == C.BLOCK_ID["stone-wall"]).astype(int)),
            "core": {"x": int(cx), "y": int(gy(cy))}, "total_value": round(env.total_value, 1), "steps": steps}
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"{name}.json", "w") as f:
        json.dump(plan, f, separators=(",", ":"))
    names = sorted(p.stem for p in out_dir.glob("*.json"))
    (out_dir / "index.txt").write_text("\n".join(names) + "\n")
    env.save_caches()
    n_blocks = sum(len(s["blocks"]) for s in steps)
    print(f"{name}: value {env.total_value:.0f}, {n_blocks} blocks in {sum(bool(s['blocks']) for s in steps)} builds"
          f" -> {out_dir / (name + '.json')}")
    return plan


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="cost_ratio", help="random | greedy | cost_ratio | path to a DQN checkpoint")
    ap.add_argument("--map", type=int, default=48)
    ap.add_argument("--name", default=None)
    a = ap.parse_args()
    export(a.policy, a.map, a.name)
