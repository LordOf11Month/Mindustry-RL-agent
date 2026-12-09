"""Gymnasium environment: the agent chooses what/when, the optimizer builds (PLAN.md section 3)."""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from . import constants as C
from .sim import K_BELT, K_DRILL, K_JUNCTION, K_PRESS, MapData, World, load_mapdata, save_cache

OBS_ITEMS = [C.COPPER, C.LEAD, C.GRAPHITE, C.SAND, C.COAL, C.TITANIUM]
N_DYN = 7
N_SCALARS = 2 * len(OBS_ITEMS) + 3
# optional "rule information" (rule_info=True): what the optimizer offers in each region now
N_DYN_RULE = 4  # cost-ratio score / best score, weighted items/s, copper cost, the rule's choice
N_SCALARS_RULE = 2  # the rule would build the press now, the rule would wait now
REWARD_SCALE = 1.0 / 1000.0
MAX_WAIT_STREAK = 3  # safe mask: waits in a row while something could be built (teacher's max is 3)


class MindustryEnv(gym.Env):
    """Actions: tile index y*W+x (build the ore region under that tile, or upgrade it if it is
    already built), H*W = wait,
    H*W+1 = build a graphite press. Invalid or unaffordable actions act as "wait" with a penalty."""

    metadata = {"render_modes": []}

    def __init__(self, seeds, size: int = 48, cache_dir="cache", solver: str = "cpsat_hint",
                 solver_kw: dict | None = None, map_kw: dict | None = None,
                 horizon: float = C.HORIZON_SECONDS, step_seconds: float = C.STEP_SECONDS,
                 fail_penalty: float = 0.05, shuffle: bool = True, merge: bool = True,
                 maps: dict | None = None, rule_info: bool = False, safe: bool = False,
                 rule_params: dict | None = None):
        """maps: optional dict shared by several environments, so they share map data and the
        layout cache (used by vectorized training).
        rule_info: add the cost-ratio rule's view to the observation (optimizer layouts per region).
        safe: copper-first mask for agents: while copper income is zero, only copper regions can
        be newly built (the same safety rule the rule baselines use)."""
        self.rule_info, self.safe = rule_info, safe
        self.rule_params = rule_params  # rule information from the tuned rule (mdplan/tuned_rule.py)
        self.seeds = list(seeds)
        self.size = size
        self.map_kw = dict(map_kw or {}, size=size)
        self.cache_dir, self.solver, self.solver_kw = cache_dir, solver, solver_kw
        self.horizon, self.step_seconds = horizon, step_seconds
        self.fail_penalty, self.shuffle, self.merge = fail_penalty, shuffle, merge
        self._maps: dict[int, MapData] = {} if maps is None else maps
        self._next = 0
        n = size * size
        self.WAIT, self.PRESS = n, n + 1
        self.action_space = spaces.Discrete(n + 2)
        self.observation_space = spaces.Dict({
            "tiles": spaces.Box(0, len(C.VOCAB), (3, size, size), dtype=np.int64),
            "dyn": spaces.Box(0.0, 1.0, (n_dyn(rule_info), size, size), dtype=np.float32),
            "scalars": spaces.Box(0.0, 10.0, (n_scalars(rule_info),), dtype=np.float32),
        })

    # -- maps ---------------------------------------------------------------------------
    def mapdata(self, seed: int) -> MapData:
        if seed not in self._maps:
            map_kw = {k: v for k, v in self.map_kw.items() if k != "size" or v != 48}
            self._maps[seed] = load_mapdata(seed, self.cache_dir, map_kw, solver=self.solver,
                                            solver_kw=self.solver_kw)
        return self._maps[seed]

    def save_caches(self):
        for md in self._maps.values():
            save_cache(md)

    def static_obs(self, seed: int):
        """Token grid (3, H, W): floor / ore / block layer ids in the joint vocabulary."""
        g = self.mapdata(seed).gmap
        return np.stack([g.floor + C.FLOOR_OFFSET, g.ore + C.ORE_OFFSET, g.block + C.BLOCK_OFFSET]).astype(np.int64)

    # -- gym API ------------------------------------------------------------------------
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        if "map_seed" in options:
            self.map_seed = options["map_seed"]
        elif self.shuffle:
            self.map_seed = int(self.np_random.choice(self.seeds))
        else:
            self.map_seed = self.seeds[self._next % len(self.seeds)]
            self._next += 1
        self.md = self.mapdata(self.map_seed)
        self.world = World(self.md, merge=self.merge)
        self.total_value = 0.0
        self.wait_streak = 0  # waits in a row while a region could have been built or upgraded
        self._tiles = self.static_obs(self.map_seed)
        return self._obs(), self._info()

    def step(self, action: int):
        w, n = self.world, self.size * self.size
        action = int(action)
        if action == self.WAIT and self.region_mask().any():
            self.wait_streak += 1
        else:
            self.wait_streak = 0
        ok, built = True, None
        if action == self.PRESS:
            ok = w.build_press()
            built = "press"
        elif action != self.WAIT:
            rid = int(self.md.region_map[action // self.size, action % self.size])
            # a region that is already built is upgraded: the optimizer builds on top of it
            ok = rid >= 0 and (w.upgrade_region(rid) if w.built[rid] else w.build_region(rid))
            built = rid
        value = w.advance(self.step_seconds)
        self.total_value += value
        reward = value * REWARD_SCALE - (0.0 if ok else self.fail_penalty)
        terminated = w.t >= self.horizon - 1e-9
        info = self._info()
        info.update(value=value, ok=ok, built=built, total_value=self.total_value,
                    upgrade=w.last_info.get("type") == "upgrade")
        return self._obs(), reward, terminated, False, info

    # -- helpers ------------------------------------------------------------------------
    def region_mask(self):
        """Regions that can be chosen now: new ones to build, built ones to upgrade."""
        return self.world.region_mask() | self.world.upgrade_mask()

    def agent_region_mask(self, safe: bool | None = None):
        """region_mask, plus the copper-first rule if `safe` (default: the env setting)."""
        mask = self.region_mask()
        if (self.safe if safe is None else safe) and self.world.rates[C.COPPER] <= 0:
            for rid in np.nonzero(mask)[0]:
                if not self.world.built[rid] and self.md.regions[rid].item != C.COPPER:
                    mask[rid] = False
        return mask

    def region_action(self, rid: int) -> int:
        y, x = self.md.regions[rid].tiles[0]
        return int(y) * self.size + int(x)

    def action_masks(self) -> np.ndarray:
        """Tile-level mask over the flat action space."""
        rm = self.md.region_map
        mask = np.zeros(self.size * self.size + 2, dtype=bool)
        ok = np.concatenate([self.region_mask(), [False]])
        mask[:-2] = ok[rm].ravel()  # region -1 -> the False appended at the end
        mask[self.WAIT] = True
        mask[self.PRESS] = self.world.press_possible()
        return mask

    def _info(self):
        return {"region_mask": self.region_mask(), "press_ok": self.world.press_possible(),
                "map_seed": self.map_seed}

    def _obs(self):
        return self.obs_for(self.rule_info)

    def obs_for(self, rule_info: bool):
        w, md = self.world, self.md
        H, W = md.gmap.shape
        dyn = np.zeros((N_DYN, H, W), dtype=np.float32)
        dyn[0] = w.kind == K_DRILL
        dyn[1] = (w.kind == K_BELT) | (w.kind == K_JUNCTION)
        dyn[2] = w.kind == K_PRESS
        rm = md.region_map
        built = np.concatenate([w.built, [False]])
        avail = np.concatenate([self.region_mask(), [False]])
        dyn[3] = built[rm]
        dyn[4] = avail[rm]
        d = w.dist_goal.astype(np.float32)
        dyn[5] = np.where(d >= 0, np.minimum(d / (H + W) * 2, 1.0), 1.0)
        dyn[6] = d < 0
        inv = np.log1p(w.inv[OBS_ITEMS]) / np.log1p(C.CORE_CAPACITY)
        rates = w.rates[OBS_ITEMS] / C.CONVEYOR_CAPACITY / 2
        extra = [w.t / self.horizon, len(w.free_ports()) / 12.0, float(w.press_possible())]
        scalars = np.concatenate([inv, rates, extra]).astype(np.float32)
        if rule_info:
            dyn, scalars = self._rule_obs(dyn, scalars)
        return {"tiles": self._tiles.copy(), "dyn": dyn, "scalars": scalars}

    def _rule_obs(self, dyn, scalars):
        """Append the cost-ratio rule's view: for each region it could build or upgrade now, the
        optimizer's layout (weighted items/s, copper cost), its score relative to the best one, and
        which action the rule itself would take."""
        from .baselines import _press_rule, cost_ratio_ranking
        if self.rule_params is not None:
            from .tuned_rule import DEFAULT, tuned_ranking
            p = {**DEFAULT, **self.rule_params}
            rank = tuned_ranking(self, p)
            press = self.world.n_presses < p["presses"] and self.world.press_possible()
        else:
            rank = cost_ratio_ranking(self)
            press = _press_rule(self)
        H, W = dyn.shape[1:]
        extra = np.zeros((N_DYN_RULE, H, W), dtype=np.float32)
        rm = self.md.region_map
        if rank:
            best = rank[0][0]
            for ratio, rid, wrate, cost in rank:
                m = rm == rid
                extra[0][m] = ratio / best
                extra[1][m] = min(wrate / 25.0, 1.0)
                extra[2][m] = min(cost / 300.0, 1.0)
        if rank and not press:
            extra[3][rm == rank[0][1]] = 1.0
        flags = np.array([float(press), float(not press and not rank)], dtype=np.float32)
        return np.concatenate([dyn, extra]), np.concatenate([scalars, flags])


def n_dyn(rule_info: bool) -> int:
    return N_DYN + (N_DYN_RULE if rule_info else 0)


def n_scalars(rule_info: bool) -> int:
    return N_SCALARS + (N_SCALARS_RULE if rule_info else 0)
