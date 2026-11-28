import numpy as np
import pytest

from mdplan import constants as C, packing, production, routing
from mdplan.env import MindustryEnv
from mdplan.mapgen import generate_map
from mdplan.regions import extract_regions


def test_drill_rates_match_source_table():
    assert C.drill_rate("mechanical-drill", "copper", 4) == pytest.approx(0.369, abs=1e-3)
    assert C.drill_rate("mechanical-drill", "sand", 4) == pytest.approx(0.400, abs=1e-3)
    assert C.drill_rate("pneumatic-drill", "titanium", 4) == pytest.approx(0.436, abs=1e-3)
    assert C.drill_rate("mechanical-drill", "titanium", 4) == 0.0


def test_dominant_item_rule():
    cu, sand, coal = C.COPPER, C.SAND, C.COAL
    assert packing.dominant_item([sand, sand, sand, cu], 2) == (cu, 1)  # sand is low priority
    assert packing.dominant_item([cu, cu, coal, coal], 2) == (coal, 2)  # tie -> higher item id
    assert packing.dominant_item([C.TITANIUM] * 4, 2) == (-1, 0)  # too hard for tier 2


def test_map_is_deterministic_and_regions_small():
    a, b = generate_map(7), generate_map(7)
    assert (a.ore == b.ore).all() and (a.block == b.block).all()
    regs, rmap = extract_regions(a)
    assert regs
    for r in regs:
        y0, x0, y1, x1 = r.bbox
        assert y1 - y0 < C.REGION_MAX and x1 - x0 < C.REGION_MAX
        assert (rmap[r.tiles[:, 0], r.tiles[:, 1]] == r.id).all()


def test_no_titanium_only_removes_titanium():
    a, b = generate_map(3), generate_map(3, titanium=False)
    ti = a.ore == C.ORE_ID["ore-titanium"]
    assert ti.any() and (b.ore[ti] == 0).all() and (a.ore[~ti] == b.ore[~ti]).all()


def _problems(seed=1, n=4):
    g = generate_map(seed)
    regs, _ = extract_regions(g)
    dist = routing.bfs_dist(g.buildable(), routing.core_ports(g))
    return [packing.build_problem(g, r, dist) for r in regs[:n]]


@pytest.mark.parametrize("method", ["greedy", "sa", "lagrangian", "cpsat"])
def test_solvers_return_valid_layouts(method):
    kw = {"time_limit": 3.0} if method == "cpsat" else {}
    for base in _problems():
        for cu, gr in [(20, 0), (80, 0), (300, 100)]:
            p = base.with_budget(cu, gr)
            lay = packing.solve_region(p, method, **kw)
            assert packing.check_layout(p, lay) == []


def test_exact_is_at_least_as_good_and_below_lp_bound():
    for base in _problems(n=3):
        p = base.with_budget(120, 0)
        ref = packing.solve_cpsat(p, time_limit=5.0)
        if ref.status != "OPTIMAL":
            continue
        for m in ("greedy", "sa", "lagrangian"):
            assert packing.solve_region(p, m).rate <= ref.rate + 1e-6
        assert ref.rate <= packing.lp_bound(p) + 1e-6


def test_astar_is_optimal_and_crosses_straight_belts():
    occ = np.zeros((9, 9), dtype=np.int8)
    occ[4, :] = routing.BELT_H  # a trunk across the whole grid
    path, cost, _ = routing.astar(occ, [(0, 4)], [(8, 4)])
    assert [p[:2] for p in path][-1] == (8, 4)
    assert cost == 7 * C.CONVEYOR_COST + C.JUNCTION_COST and sum(j for *_, j in path) == 1
    assert routing.astar(occ, [(0, 4)], [(8, 4)], allow_cross=False)[0] is None
    rng = np.random.default_rng(0)
    for _ in range(20):  # with uniform costs A* must equal BFS
        occ = np.where(rng.random((15, 15)) < 0.25, routing.BLOCKED, routing.FREE).astype(np.int8)
        occ[0, 0] = occ[14, 14] = routing.FREE
        d = routing.bfs_dist(occ == routing.FREE, [(0, 0)])[14, 14]
        path, cost, _ = routing.astar(occ, [(0, 0)], [(14, 14)])
        assert (path is None) == (d < 0)
        if path is not None:
            assert cost == d
            assert routing.monotone_path_exists(occ == routing.FREE, (0, 0), (14, 14)) == (d == 28)


def test_production_lp_and_flow():
    res = production.plan_production({"coal": 4.0})
    assert res["value"] == pytest.approx(8.0, abs=1e-3)  # 4 coal/s is worth 8/s sold or pressed
    assert res["shadow"]["item:coal"] == pytest.approx(2.0, abs=1e-3)
    lines = [{"kind": "region", "parent": -1, "item": C.COAL, "rate": 2.0, "source": -1},
             {"kind": "press", "parent": -1, "item": C.GRAPHITE, "rate": 0.667, "source": 0}]
    d, use = production.solve_flow(lines, 4 / 3, 2 / 3)
    assert d[C.GRAPHITE] == pytest.approx(2 / 3, abs=1e-6) and d[C.COAL] == pytest.approx(2 - 4 / 3, abs=1e-6)
    # two full lines merged into one belt share its capacity
    lines = [{"kind": "region", "parent": -1, "item": C.COPPER, "rate": 4.0, "source": -1},
             {"kind": "region", "parent": 0, "item": C.LEAD, "rate": 4.0, "source": -1}]
    d, _ = production.solve_flow(lines, 4 / 3, 2 / 3)
    assert d.sum() == pytest.approx(C.CONVEYOR_CAPACITY)


def test_env_episode_accounting():
    env = MindustryEnv([1], cache_dir=None, solver="greedy")
    from mdplan.baselines import cost_ratio_policy
    obs, _ = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    done, steps, total = False, 0, 0.0
    while not done:
        inv = env.world.inv.copy()
        obs, r, done, trunc, info = env.step(cost_ratio_policy(env))
        assert (env.world.inv >= -1e-9).all() and (env.world.inv <= C.CORE_CAPACITY).all()
        assert info["value"] >= 0
        total += info["value"]
        steps += 1
    assert steps == 60 and total == pytest.approx(env.total_value) and total > 0
    w = env.world  # nothing overlaps: every drill tile is blocked exactly once
    drill_tiles = sum(4 * len(ln.layout.drills) for ln in w.lines if ln.layout)
    assert drill_tiles == (w.kind == 1).sum()


def test_upgrade_keeps_old_layout_and_gains():
    g = generate_map(1)
    regs, _ = extract_regions(g)
    res = g.resource()
    dist = routing.bfs_dist(g.buildable(), routing.core_ports(g))
    r = regs[3]
    old = packing.solve_cpsat(packing.build_problem(g, r, dist, res=res).with_budget(90, 0), time_limit=2.0)
    for cu, gr in [(10, 0), (60, 0), (150, 100)]:
        p = packing.extension_problem(g, r, dist, None, res, old, C.CONVEYOR_CAPACITY).with_budget(cu, gr)
        new = packing.solve_cpsat(p, time_limit=1.0, hint=old)
        assert packing.check_layout(p, new) == []
        assert new.rate >= old.rate - 1e-9 and new.inc_cu <= cu and new.inc_gr <= gr
        assert set(old.belts) <= set(new.belts)
    assert new.rate > old.rate


def test_env_upgrade_action():
    env = MindustryEnv([1], cache_dir=None, solver="greedy")
    env.reset(seed=0)
    w = env.world
    rid = next(r for r in np.nonzero(w.region_mask())[0] if env.md.regions[r].item == C.COPPER)
    env.step(env.region_action(int(rid)))
    assert w.built[rid]
    rate0 = w.lines[0].rate
    w.inv[C.COPPER] = 300
    assert w.upgrade_mask()[rid]
    _, _, _, _, info = env.step(env.region_action(int(rid)))
    if info["ok"]:
        assert info["upgrade"] and w.lines[0].rate > rate0 and w.inv[C.COPPER] < 300 + w.rates[C.COPPER] * 30
    else:  # nothing to gain: the region must leave the mask until the state changes
        assert not w.upgrade_mask()[rid]
