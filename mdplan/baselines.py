"""Baseline policies (PLAN.md section 8). A policy maps an environment to an action."""
from __future__ import annotations

import numpy as np

from . import constants as C
from .sim import World


def _press_rule(env) -> bool:
    """Shared by the rule baselines: build the first press as soon as it is possible."""
    return env.world.n_presses == 0 and env.world.press_possible()


def _candidates(env):
    """Available regions. Safety rule shared by the rule baselines: while there is no copper
    income, only copper regions count (copper pays for everything else)."""
    ids = [int(r) for r in np.nonzero(env.world.region_mask())[0]]
    if env.world.rates[C.COPPER] <= 0:
        ids = [r for r in ids if env.md.regions[r].item == C.COPPER]
    return ids


def random_policy(env, rng=None):
    """Uniform over the currently valid choices: each available region, the press, wait."""
    rng = rng or env.np_random
    choices = [env.region_action(int(r)) for r in np.nonzero(env.region_mask())[0]]
    if env.world.press_possible():
        choices.append(env.PRESS)
    choices.append(env.WAIT)
    return int(rng.choice(choices))


def greedy_policy(env):
    """Always expand the affordable region with the shortest line (nearest the core). If no new
    region is affordable, upgrade the oldest built region that can still grow."""
    if _press_rule(env):
        return env.PRESS
    ids = _candidates(env)
    if len(ids) == 0:
        for ln in env.world.lines:
            if ln.kind == "region" and env.world.upgrade_mask()[ln.rid] and env.world.preview_upgrade(ln.rid):
                return env.region_action(ln.rid)
        return env.WAIT
    rid = min(ids, key=lambda r: env.world.min_ext(int(r)))
    return env.region_action(int(rid))


def cost_ratio_ranking(env):
    """All options the cost-ratio rule considers, best first: list of
    (ratio, region id, weighted items/s gained, copper cost).
    New regions score (weighted output per second) / copper cost of the optimizer's actual layout
    for the current budget; upgrades of built regions score gain / extra copper."""
    out = []
    for rid in _candidates(env):
        lay = env.world.preview(int(rid))
        if lay.empty:
            continue
        ratio = lay.rate * C.REWARD_VEC[lay.item] / max(lay.cost_cu + env.world.min_ext(int(rid)), 1)
        if ratio > 0:
            out.append((ratio, int(rid), lay.rate * C.REWARD_VEC[lay.item], lay.cost_cu + env.world.min_ext(int(rid))))
    for rid in np.nonzero(env.world.upgrade_mask())[0]:  # upgrades compete on the same ratio
        lay = env.world.preview_upgrade(int(rid))
        if lay is None:
            continue
        gain = lay.rate - env.world.lines[env.world.line_of(int(rid))].rate
        ratio = gain * C.REWARD_VEC[lay.item] / max(lay.inc_cu, 1)
        if ratio > 0:
            out.append((ratio, int(rid), gain * C.REWARD_VEC[lay.item], lay.inc_cu))
    out.sort(key=lambda t: -t[0])
    return out


def cost_ratio_policy(env):
    """Build where (weighted output per second) / copper cost is highest, using the optimizer's
    actual layout for the current budget; new regions and upgrades of built ones compete.
    Wait if nothing is affordable."""
    if _press_rule(env):
        return env.PRESS
    rank = cost_ratio_ranking(env)
    return env.WAIT if not rank else env.region_action(rank[0][1])


def static_optimum(md, horizon: float = C.HORIZON_SECONDS, merge: bool = True) -> float:
    """Reference value: build every region at time 0 with unlimited materials (nearest first)
    and run the full horizon. Ignores time and budget, so it is not reachable by any policy."""
    w = World(md, infinite=True, merge=merge)
    order = sorted(range(len(md.regions)), key=lambda r: (w.min_ext(r) is None, w.min_ext(r) or 0))
    for rid in order:
        w.build_region(rid)
    return w.advance(horizon)


def run_episode(env, policy, map_seed=None, seed=None):
    """Play one episode. Returns (total weighted value delivered, list of step records)."""
    obs, info = env.reset(seed=seed, options=None if map_seed is None else {"map_seed": map_seed})
    done, log = False, []
    while not done:
        a = policy(env)
        obs, r, done, _, info = env.step(a)
        log.append({"t": env.world.t, "built": info["built"], "ok": info["ok"], "value": info["value"]})
    return env.total_value, log


POLICIES = {"random": random_policy, "greedy": greedy_policy, "cost_ratio": cost_ratio_policy}
