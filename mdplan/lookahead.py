"""Rollout lookahead on top of the cost-ratio rule (one step of policy iteration).

At each decision the candidate actions are the rule's top-k options, WAIT and PRESS. Each candidate
is played on a copy of the game, then the rule plays to the end; the candidate with the highest
final value is chosen. This measures how far the rule is from optimal and gives a stronger teacher
for imitation learning.
"""
from __future__ import annotations

import copy

from .baselines import _press_rule, cost_ratio_policy, cost_ratio_ranking


def clone_env(env):
    """Copy of the environment that shares the (read-mostly) map data and layout cache."""
    new = copy.copy(env)
    new.rule_info = False  # rollouts do not need the agent's observation extras
    new.world = copy.deepcopy(env.world, memo={id(env.md): env.md, id(env.world.sch): env.world.sch})
    return new


def rollout_value(env, first_action, policy=cost_ratio_policy) -> float:
    """Total value at the end of the episode if `first_action` is taken now and `policy` after."""
    e = clone_env(env)
    _, _, done, _, _ = e.step(first_action)
    while not done:
        _, _, done, _, _ = e.step(policy(e))
    return e.total_value


def candidate_actions(env, k: int = 3):
    acts = [env.region_action(r[1]) for r in cost_ratio_ranking(env)[:k]]
    if env.world.press_possible():
        acts.append(env.PRESS)
    acts.append(env.WAIT)
    rule = env.PRESS if _press_rule(env) else (acts[0] if acts[0] not in (env.PRESS, env.WAIT) else env.WAIT)
    if rule not in acts:
        acts.insert(0, rule)
    return acts, rule


def lookahead_policy(env, k: int = 3, return_values: bool = False, rollout=cost_ratio_policy, own=None):
    """Pick the candidate whose rollout ends highest; ties go to the rule's own choice.

    rollout: the policy that plays the rest of the game after each candidate (default the rule).
    own: optional policy whose choice is added to the candidates (e.g. a trained agent)."""
    acts, rule = candidate_actions(env, k)
    if own is not None:
        a = own(env)
        if a not in acts:
            acts.append(a)
    if len(acts) == 1:
        return (acts[0], {acts[0]: None}) if return_values else acts[0]
    vals = {a: rollout_value(env, a, rollout) for a in acts}
    best = max(acts, key=lambda a: (vals[a], a == rule))
    return (best, vals) if return_values else best


def agent_lookahead(agent_policy, k: int = 3):
    """Lookahead that rolls out with a trained agent instead of the rule, and also tries the
    agent's own choice."""
    return lambda env: lookahead_policy(env, k, rollout=agent_policy, own=agent_policy)
