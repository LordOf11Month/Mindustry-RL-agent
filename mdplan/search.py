"""Network-guided tree search (AlphaGo-style, for a deterministic one-player game).

At a state, the candidate moves are: the agent's k best moves (policy network), the rule's own
choice (so the obvious move is never missed), WAIT and PRESS when possible. Each candidate is
simulated exactly. After `depth` levels the leaf is judged by
    score so far + (optional short rule playout of `playout` steps) + value network.
The move whose best branch is highest is played.
"""
from __future__ import annotations

import copy

import numpy as np

from .baselines import cost_ratio_policy
from .dqn import to_env_action, valid_mask


def _clone(env):
    new = copy.copy(env)
    new.world = copy.deepcopy(env.world, memo={id(env.md): env.md, id(env.world.sch): env.world.sch})
    return new


def _done(env):
    return env.world.t >= env.horizon - 1e-9


class Searcher:
    def __init__(self, agent, value, k: int = 3, depth: int = 1, playout: int = 0):
        self.agent, self.value = agent, value
        self.k, self.depth, self.playout = k, depth, playout
        self.stats = {"leaves": 0}

    def candidates(self, env):
        env.rule_params = self.agent.rule_params
        obs = env.obs_for(True)
        q, _ = self.agent.q_values(env, obs)
        mask = valid_mask(env, self.agent.safe)
        q[~mask] = -np.inf
        top = [int(a) for a in np.argsort(-q)[:self.k] if np.isfinite(q[a])]
        acts = [to_env_action(env, a) for a in top]
        for extra in (cost_ratio_policy(env), env.WAIT, env.PRESS if env.world.press_possible() else None):
            if extra is not None and extra not in acts:
                acts.append(extra)
        return acts

    def _leaves(self, env, depth):
        """All leaf environments below `env` after `depth` more moves (list of (first action, env))."""
        out = []
        for a in self.candidates(env):
            e = _clone(env)
            e.step(a)
            if depth > 1 and not _done(e):
                out += [(a, leaf) for _, leaf in self._leaves(e, depth - 1)]
            else:
                out.append((a, e))
        return out

    def _evaluate(self, leaves):
        """Estimated final score of each leaf."""
        vals = np.zeros(len(leaves))
        need, obs = [], []
        for i, (_, e) in enumerate(leaves):
            for _ in range(self.playout):
                if _done(e):
                    break
                e.step(cost_ratio_policy(e))
            vals[i] = e.total_value
            if not _done(e):
                need.append(i)
                obs.append(e.obs_for(True))
        if need:
            vals[need] += self.value.predict(leaves[0][1], obs)
        self.stats["leaves"] += len(leaves)
        return vals

    def policy(self, env):
        leaves = self._leaves(env, self.depth)
        vals = self._evaluate(leaves)
        best = {}
        for (a, _), v in zip(leaves, vals):
            best[a] = max(best.get(a, -np.inf), v)
        return max(best, key=best.get)


class RolloutSearcher:
    """Policy-network-guided search with exact playouts as the leaf judge.

    At a state the candidates are the network's top-k moves, the rule's own choice, WAIT and PRESS.
    Every candidate is valued by playing the rest of the game with `rule`. With depth > 1 the
    `beam` best candidates are searched again one move later (their children are candidates of
    the next state), and a candidate keeps the best value found below it. Since every playout is
    exact, deeper search can only raise a candidate's value, never lower it.
    """

    def __init__(self, agent, rule, k: int = 3, depth: int = 2, beam: int = 2):
        self.agent, self.rule = agent, rule
        self.k, self.depth, self.beam = k, depth, beam
        self.stats = {"playouts": 0}

    def candidates(self, env):
        acts = []
        if self.agent is not None:
            env.rule_params = self.agent.rule_params
            q, _ = self.agent.q_values(env, env.obs_for(True))
            mask = valid_mask(env, self.agent.safe)
            q[~mask] = -np.inf
            acts = [to_env_action(env, int(a)) for a in np.argsort(-q)[:self.k] if np.isfinite(q[a])]
        for extra in (self.rule(env), env.WAIT, env.PRESS if env.world.press_possible() else None):
            if extra is not None and extra not in acts:
                acts.append(extra)
        return acts

    def _playout(self, env):
        e = _clone(env)
        while not _done(e):
            e.step(self.rule(e))
        self.stats["playouts"] += 1
        return e.total_value

    def values(self, env, depth):
        """{candidate: best final value found below it}."""
        acts = self.candidates(env)
        kids, vals = {}, {}
        for a in acts:
            e = _clone(env)
            e.step(a)
            kids[a] = e
            vals[a] = e.total_value if _done(e) else self._playout(e)
        if depth > 1:
            for a in sorted(acts, key=lambda a: -vals[a])[:self.beam]:
                if not _done(kids[a]):
                    vals[a] = max(vals[a], max(self.values(kids[a], depth - 1).values()))
        return vals

    def policy(self, env):
        vals = self.values(env, self.depth)
        own = self.rule(env)
        return max(vals, key=lambda a: (vals[a], a == own))
