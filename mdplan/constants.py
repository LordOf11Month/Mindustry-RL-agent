"""Game constants, pinned to Mindustry v160.7.

Everything marked [src] was read from the v160.7 source
(core/src/mindustry/content/{Blocks,Items}.java, world/blocks/production/Drill.java).
Everything marked [model] is a modelling choice of this project, not a game value.
"""
from __future__ import annotations

import numpy as np

TICKS_PER_SECOND = 60.0  # [src]

# --- items -----------------------------------------------------------------
# Order follows Items.java, so the index doubles as the game's item id order
# (used for the drill's tie-break rule).
ITEMS = ["copper", "lead", "graphite", "sand", "coal", "titanium", "thorium"]
ITEM_ID = {n: i for i, n in enumerate(ITEMS)}
N_ITEMS = len(ITEMS)
COPPER, LEAD, GRAPHITE, SAND, COAL, TITANIUM, THORIUM = range(N_ITEMS)

HARDNESS = {"copper": 1, "lead": 1, "graphite": 0, "sand": 0, "coal": 2, "titanium": 3, "thorium": 4}  # [src]
LOW_PRIORITY = {"sand"}  # [src] Items.sand.lowPriority = true

# Reward weight per item delivered to the core. [model] PLAN.md section 3.
REWARD_WEIGHT = {"copper": 1.0, "lead": 1.0, "sand": 1.0, "coal": 2.0, "graphite": 4.0, "titanium": 5.0, "thorium": 0.0}
REWARD_VEC = np.array([REWARD_WEIGHT[n] for n in ITEMS])

# --- blocks ----------------------------------------------------------------
HARDNESS_DRILL_MULTIPLIER = 50.0  # [src] Drill.hardnessDrillMultiplier

DRILLS = {  # [src]
    "mechanical-drill": {"size": 2, "tier": 2, "drill_time": 600.0, "cost": {"copper": 12}},
    "pneumatic-drill": {"size": 2, "tier": 3, "drill_time": 400.0, "cost": {"copper": 18, "graphite": 10}},
}
DRILL_NAMES = list(DRILLS)

CONVEYOR_COST = 1  # [src] copper per tile
CONVEYOR_CAPACITY = 5.0  # [src] displayedSpeed, items/s (not measured in game)
JUNCTION_COST = 3  # [src] copper

CORE_SIZE = 3  # [src] core-shard
CORE_CAPACITY = 4000  # [src] core-shard itemCapacity (per item)

# --- episode defaults [model] ------------------------------------------------
STEP_SECONDS = 30.0
HORIZON_SECONDS = 30 * 60.0
START_INVENTORY = {"copper": 200}
REGION_MAX = 15  # max region block edge, tiles


def drill_rate(drill: str, item: str, n_tiles: int) -> float:
    """Items per second. [src] 60 * n / (drillTime + 50 * hardness); 0 if not minable."""
    d = DRILLS[drill]
    if HARDNESS[item] > d["tier"]:
        return 0.0
    return TICKS_PER_SECOND * n_tiles / (d["drill_time"] + HARDNESS_DRILL_MULTIPLIER * HARDNESS[item])


# --- tile vocabulary ---------------------------------------------------------
# Real Mindustry content names, three layers per tile.
FLOORS = ["stone", "grass", "sand-floor", "darksand", "shallow-water", "deep-water"]
ORES = ["none", "ore-copper", "ore-lead", "ore-coal", "ore-titanium", "ore-thorium"]
BLOCKS = ["air", "stone-wall", "core-shard"]
FLOOR_ID = {n: i for i, n in enumerate(FLOORS)}
ORE_ID = {n: i for i, n in enumerate(ORES)}
BLOCK_ID = {n: i for i, n in enumerate(BLOCKS)}

FLOOR_DROP = {"sand-floor": "sand", "darksand": "sand"}  # [src] Floor.itemDrop
ORE_DROP = {"ore-copper": "copper", "ore-lead": "lead", "ore-coal": "coal",
            "ore-titanium": "titanium", "ore-thorium": "thorium"}
FLOOR_BUILDABLE = {"deep-water": False}  # everything else is buildable
FLOOR_LIQUID = {"shallow-water", "deep-water"}

# Joint vocabulary: one token id per (layer, type).
VOCAB = [("floor", n) for n in FLOORS] + [("ore", n) for n in ORES] + [("block", n) for n in BLOCKS]
VOCAB_ID = {v: i for i, v in enumerate(VOCAB)}
FLOOR_OFFSET, ORE_OFFSET, BLOCK_OFFSET = 0, len(FLOORS), len(FLOORS) + len(ORES)

RECIPE_INPUTS = {"coal"}  # items consumed by an in-scope recipe (graphite press)
BUILD_MATERIALS = {"copper", "lead", "graphite"}  # items spent on buildings

FEATURE_NAMES = ["layer_floor", "layer_ore", "layer_block", "drops_item", "hardness", "min_tier",
                 "minable_t2", "minable_t3", "low_priority", "liquid", "buildable", "solid",
                 "recipe_input", "build_material", "value"]


def tile_features() -> np.ndarray:
    """Game-derived feature vector for every vocabulary entry (rows follow VOCAB)."""
    feats = np.zeros((len(VOCAB), len(FEATURE_NAMES)), dtype=np.float32)
    for i, (layer, name) in enumerate(VOCAB):
        f = dict.fromkeys(FEATURE_NAMES, 0.0)
        f["layer_" + layer] = 1.0
        f["buildable"] = 1.0
        drop = None
        if layer == "floor":
            drop = FLOOR_DROP.get(name)
            f["liquid"] = float(name in FLOOR_LIQUID)
            f["buildable"] = float(FLOOR_BUILDABLE.get(name, True))
        elif layer == "ore":
            drop = ORE_DROP.get(name)
        else:
            f["solid"] = float(name != "air")
            f["buildable"] = float(name == "air")
        if drop is not None:
            h = HARDNESS[drop]
            f["drops_item"] = 1.0
            f["hardness"] = h / 4.0
            f["min_tier"] = h / 4.0  # an ore is minable iff hardness <= drill tier
            f["minable_t2"] = float(h <= 2)
            f["minable_t3"] = float(h <= 3)
            f["low_priority"] = float(drop in LOW_PRIORITY)
            f["recipe_input"] = float(drop in RECIPE_INPUTS)
            f["build_material"] = float(drop in BUILD_MATERIALS)
            f["value"] = REWARD_WEIGHT[drop] / 5.0
        feats[i] = [f[k] for k in FEATURE_NAMES]
    return feats
