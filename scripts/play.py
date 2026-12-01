"""Play the planner game yourself, under the same rules as the agents.

    python scripts/play.py            # then open http://localhost:8765

Every 30 game-seconds you choose one action: build or upgrade an ore region, build a graphite
press, or wait. The optimizer places drills and conveyors, exactly as for the agents. There is no
time limit per move. Finished games are saved to results/human/.
"""
import csv
import json
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mdplan import constants as C  # noqa: E402
from mdplan.baselines import cost_ratio_policy, run_episode  # noqa: E402
from mdplan.env import MindustryEnv  # noqa: E402

OUT = ROOT / "results" / "human"
PORT = 8765


def reference_scores(m: int) -> dict:
    """Scores of the other players and the ceiling on this map, where they were computed."""
    ref = {}
    for path, cols in ((ROOT / "results" / "eval.csv", {"cost_ratio": "rule", "dqn_learned": "old DQN"}),):
        if path.exists():
            for row in csv.DictReader(open(path)):
                if row["map"] == str(m):
                    ref.update({name: float(row[c]) for c, name in cols.items() if row.get(c)})
    for path in sorted((ROOT / "results" / "eval_parts").glob("lookahead_*.csv")):
        for row in csv.DictReader(open(path)):
            if row["map"] == str(m):
                ref["lookahead"] = float(row["lookahead"])
    bounds = ROOT / "results" / "bounds.csv"
    if bounds.exists():
        for row in csv.DictReader(open(bounds)):
            if row["map"] == str(m):
                ref["ceiling"] = float(row["milp_bound"])
    return ref


class Game:
    def __init__(self):
        self.env = MindustryEnv(range(64))
        self.new(48)

    def new(self, m: int):
        self.map = m
        self.env.reset(seed=0, options={"map_seed": m})
        self.log = []
        self.done = False
        self.result = None

    # -- state for the page ---------------------------------------------------------------
    def options(self):
        env, w = self.env, self.env.world
        out = []
        mask = env.region_mask()
        for rid in np.nonzero(mask)[0]:
            rid = int(rid)
            item = env.md.regions[rid].item
            if w.built[rid]:
                lay = w.preview_upgrade(rid)
                if lay is None:
                    continue
                gain = lay.rate - w.lines[w.line_of(rid)].rate
                cost, gr, kind = lay.inc_cu, lay.inc_gr, "upgrade"
            else:
                lay = w.preview(rid)
                if lay.empty:
                    continue
                gain = lay.rate
                cost, gr, kind = lay.cost_cu + (w.min_ext(rid) or 0), lay.cost_gr, "new"
            value = gain * C.REWARD_VEC[item]
            out.append({"rid": rid, "kind": kind, "item": C.ITEMS[item], "rate": round(gain, 2),
                        "value": round(value, 2), "copper": int(cost), "graphite": int(gr),
                        "per_copper": round(value / max(cost, 1) * 100, 2),
                        "drills": [[int(y), int(x)] for y, x, _ in lay.drills],
                        "belts": [[int(t[0]), int(t[1])] for t in lay.belts]})
        out.sort(key=lambda o: -o["per_copper"])
        return out

    def state(self):
        env, w, g = self.env, self.env.world, self.env.md.gmap
        res = g.resource()
        regions = []
        for rid, r in enumerate(env.md.regions):
            c = r.tiles.mean(0)  # label on the region tile nearest its centre (never outside it)
            cy, cx = r.tiles[np.argmin(((r.tiles - c) ** 2).sum(1))]
            regions.append({"rid": rid, "item": C.ITEMS[r.item], "cy": float(cy), "cx": float(cx),
                            "built": bool(w.built[rid])})
        placed = [{"b": p["block"], "y": int(p["pos"][0]), "x": int(p["pos"][1])} for p in w.placed]
        return {
            "map": self.map, "h": int(g.shape[0]), "w": int(g.shape[1]),
            "res": res.tolist(), "wall": (g.block == C.BLOCK_ID["stone-wall"]).astype(int).tolist(),
            "water": (g.floor == C.FLOOR_ID["deep-water"]).astype(int).tolist(),
            "core": list(g.core), "region_map": env.md.region_map.tolist(), "regions": regions,
            "placed": placed, "items": C.ITEMS,
            "t": w.t, "horizon": env.horizon, "step": env.step_seconds,
            "inv": {C.ITEMS[i]: round(float(v)) for i, v in enumerate(w.inv) if v >= 0.5},
            "rates": {C.ITEMS[i]: round(float(v), 2) for i, v in enumerate(w.rates) if abs(v) > 1e-6},
            "score": round(env.total_value), "options": [] if self.done else self.options(),
            "press": bool(w.press_possible()) and not self.done, "presses": int(w.n_presses),
            "log": self.log[-12:], "done": self.done, "result": self.result,
        }

    # -- actions ----------------------------------------------------------------------------
    def act(self, a):
        if self.done:
            return
        env = self.env
        if a == "wait":
            act, label = env.WAIT, "wait"
        elif a == "press":
            act, label = env.PRESS, "graphite press"
        else:
            rid = int(a)
            label = ("upgrade " if env.world.built[rid] else "build ") + f"region {rid} ({C.ITEMS[env.md.regions[rid].item]})"
            act = env.region_action(rid)
        t = env.world.t
        _, _, done, _, info = env.step(act)
        self.log.append(f"{int(t // 60)}:{int(t % 60):02d}  {label}" + ("" if info["ok"] else "  (failed)"))
        if done:
            self.finish()

    def finish(self):
        self.done = True
        score = self.env.total_value
        ref = reference_scores(self.map)
        if "rule" not in ref:  # e.g. training maps: play the rule now (well under a second)
            ref["rule"] = run_episode(MindustryEnv([self.map]), cost_ratio_policy, map_seed=self.map, seed=0)[0]
        self.result = {"score": round(score), **{k: round(v) for k, v in ref.items()}}
        OUT.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        with open(OUT / f"map{self.map}_{stamp}.json", "w") as f:
            json.dump({"map": self.map, "score": score, "moves": self.log, "reference": ref}, f, indent=1)
        new = not (OUT / "scores.csv").exists()
        with open(OUT / "scores.csv", "a", newline="") as f:
            wr = csv.writer(f)
            if new:
                wr.writerow(["time", "map", "score"])
            wr.writerow([stamp, self.map, round(score)])


GAME = Game()
PAGE = (Path(__file__).resolve().parent / "play.html").read_text()


class Handler(BaseHTTPRequestHandler):
    def _send(self, body, ctype="application/json"):
        data = body.encode() if isinstance(body, str) else body
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path.startswith("/api/state"):
            self._send(json.dumps(GAME.state()))
        else:
            self._send(PAGE, "text/html; charset=utf-8")

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n) or b"{}")
        if self.path == "/api/act":
            GAME.act(body["a"])
        elif self.path == "/api/new":
            GAME.new(int(body["map"]))
        self._send(json.dumps(GAME.state()))

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else PORT
    print(f"open http://localhost:{port}", flush=True)
    HTTPServer(("127.0.0.1", port), Handler).serve_forever()  # one request at a time: one shared game
