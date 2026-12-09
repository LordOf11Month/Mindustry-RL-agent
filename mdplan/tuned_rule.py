"""A parametrised version of the cost-ratio rule, for tuning on the training maps.

Differences to the plain rule, each controlled by one parameter (the plain rule is
a=1, k=0, c0=0, up=1, cu_bonus=0, presses=1):
  score = (weighted gain)^a * item bonus * (up if upgrade) / (copper cost + c0 + k * copper in stock)
  - a > 1 prefers larger layouts over slightly better ratios.
  - k > 0: when copper piles up, cost matters less and absolute output more.
  - cu_bonus: copper regions count (1 + cu_bonus * time left fraction) times, since copper pays
    for all later building.
  - presses: build a graphite press whenever possible until this many exist.
"""
from __future__ import annotations

import numpy as np

from . import constants as C
from .baselines import _candidates

DEFAULT = {"a": 1.0, "k": 0.0, "c0": 0.0, "up": 1.0, "cu_bonus": 0.0, "presses": 1}


def tuned_ranking(env, p):
    """Options best first: (score, region id, weighted items/s gained, copper cost)."""
    w = env.world
    left = max(env.horizon - w.t, 0.0) / env.horizon
    stock = float(w.inv[C.COPPER])
    out = []

    def score(gain, item, cost, upgrade):
        if gain <= 0:
            return None
        s = gain ** p["a"] / (cost + p["c0"] + p["k"] * stock + 1.0)
        if item == C.COPPER:
            s *= 1.0 + p["cu_bonus"] * left
        if upgrade:
            s *= p["up"]
        return s

    for rid in _candidates(env):
        lay = w.preview(int(rid))
        if lay.empty:
            continue
        cost = lay.cost_cu + w.min_ext(int(rid))
        s = score(lay.rate * C.REWARD_VEC[lay.item], lay.item, cost, False)
        if s:
            out.append((s, int(rid), lay.rate * C.REWARD_VEC[lay.item], cost))
    for rid in np.nonzero(w.upgrade_mask())[0]:
        lay = w.preview_upgrade(int(rid))
        if lay is None:
            continue
        gain = lay.rate - w.lines[w.line_of(int(rid))].rate
        s = score(gain * C.REWARD_VEC[lay.item], lay.item, lay.inc_cu, True)
        if s:
            out.append((s, int(rid), gain * C.REWARD_VEC[lay.item], lay.inc_cu))
    out.sort(key=lambda t: -t[0])
    return out


def make_rule(params=None):
    p = {**DEFAULT, **(params or {})}

    def policy(env):
        w = env.world
        if w.n_presses < p["presses"] and w.press_possible():
            return env.PRESS
        rank = tuned_ranking(env, p)
        return env.WAIT if not rank else env.region_action(rank[0][1])

    policy.params = p
    return policy


def make_lookahead(params=None, k: int = 3):
    """Rollout lookahead (as mdplan/lookahead.py) with the tuned rule proposing the candidates
    and playing every rollout."""
    from .lookahead import rollout_value
    rule = make_rule(params)
    p = rule.params

    def policy(env):
        acts = [env.region_action(r[1]) for r in tuned_ranking(env, p)[:k]]
        if env.world.press_possible():
            acts.append(env.PRESS)
        acts.append(env.WAIT)
        own = rule(env)
        if own not in acts:
            acts.insert(0, own)
        vals = {a: rollout_value(env, a, rule) for a in acts}
        return max(acts, key=lambda a: (vals[a], a == own))

    return policy
