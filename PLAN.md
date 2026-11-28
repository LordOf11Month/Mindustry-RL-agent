# Mindustry Factory Layout Planner — Project Plan

A combined term project for two courses: **Deep Learning** and **Optimization Theory**.
The system learns *when* and *where* to expand mining in the game Mindustry, and
uses mathematical optimization to decide *how* to lay out drills and conveyors.

> Scope: mining, production and logistics. Production lines are included (as fixed,
> known-good schematics; see §5.3). No defense, turrets, enemy waves or units.
>
> **Guiding principle: keep it as simple as possible.** A feature is added only if it makes the
> DQN's decisions more interesting or the optimization problem richer in a way we can measure.

---

## 1. Goals

1. Build a system that, given a Mindustry map, decides over time which ore regions
   to develop with the resources currently on hand, and produces an optimized drill
   and conveyor layout for each chosen region.
2. Give each course a clearly separate, gradeable contribution:
   - **Deep Learning:** a DQN agent with a convolutional network over the tile map,
     using learned tile embeddings instead of raw tile IDs.
   - **Optimization Theory:** a budget-constrained drill placement model (ILP / CP)
     plus conveyor routing to the core.
3. Show that the learned agent beats simple baselines. The key hypothesis is that it learns
   time-dependent trade-offs, such as saving up for a rich but distant ore patch
   instead of greedily building next to the core.

## 2. Core idea

Decisions are sequential. Early in the game you cannot afford a long conveyor line to a
rich ore patch on the far side of the map. Later you can. A single "optimize the whole
map once" solution ignores this. A reinforcement learning agent can learn it.

Division of labour:

| Component | Decides | Course |
|---|---|---|
| DQN agent | **what / when**: which region to expand next, or wait | Deep Learning |
| Optimizer | **how**: exact drill positions and conveyor route within a budget | Optimization Theory |
| Simulator | Runs the economy forward in time | Shared infrastructure |

The optimizer acts as part of the RL environment: the agent picks a region, and the
optimizer turns that choice into a concrete build.

## 3. System loop

At every decision step (e.g. every 30 s of game time):

1. **State:** the agent observes
   - the tile map (encoded with tile embeddings, see §4.2)
   - what has already been built
   - the current inventory (copper, lead, …)
   - the elapsed time
2. **Action:** the agent selects an ore region to expand, **places a production schematic**
   (which one and roughly where), or **waits**.
3. **Build:** the optimizer receives the region plus the current budget and returns the best
   affordable drill layout and the conveyor route to the core, or reports that nothing is
   affordable (the action is masked or penalized).
4. **Simulate:** the simulator advances time. Drills mine, conveyors deliver to the core, and
   the inventory updates.
5. **Reward:** items delivered to the core during the step. Items may be weighted by value,
   e.g. titanium > copper.

Episode: fixed game-time horizon (e.g. 30 min). **Objective: maximize the total weighted value
delivered to the core by the horizon.**

Reward weights (initial, tunable): copper 1, lead 1, sand 1, coal 2, graphite 4, titanium 5.

### 3.1 Starting conditions and game rules
- Core at a fixed position on the map, with a fixed starting inventory (e.g. a few hundred copper).
- Building is **instant** (no build time).
- **No hand-mining** by the player's ship; only drills produce items.
- All blocks are available from the start; the only limit is materials (no research tree).

### 3.2 Action details
- Large ore fields are split into blocks of at most **15×15** tiles, so the agent can expand a field
  step by step. Each block is one selectable region.
- The **optimizer** picks the drill type, not the agent.
- For production, the agent only says *what* to build ("build graphite"); the optimizer decides
  *where* it goes and routes it.
- **Upgrade (build on top):** selecting a region that is already built asks the optimizer to keep
  everything standing there and add drills, conveyors and mechanical → pneumatic swaps with the
  current budget (decided 16 Nov 2026). Nothing is deleted or refunded. A layout is optimal only for
  the budget at build time, so an early cheap build can be topped up later; the old conveyor tree
  stays, so the result can be worse than building once with the full budget.
- **Shared trunk lines:** a new line may end in an existing line that has spare capacity instead of
  running to the core (the core has only 12 adjacent tiles).

## 4. Deep Learning part

### 4.1 Agent
- DQN (Mnih et al. style: experience replay, target network). Double DQN or dueling DQN
  are optional extensions.
- **Fully convolutional Q-network** that outputs one Q-value per tile (same H×W as the map),
  plus one scalar Q-value for the **wait** action.
  - Non-ore tiles are masked out. A selected tile maps to the ore region containing it.
  - Works for any map size.
- Scalar state (inventory, time) is broadcast as extra input channels or injected
  after the conv trunk.

### 4.2 Tile embeddings (the DL novelty)
Instead of feeding raw tile IDs or one-hot vectors, each tile type gets an embedding vector,
so the network can represent relations between materials (copper / lead / sand / water / …).

- A Mindustry tile has **three layers**: floor (e.g. sand, water), ore overlay, and
  block/wall. Embed each layer separately and sum or concatenate.
- Note: a plain learned `nn.Embedding` is mathematically equivalent to one-hot + 1×1 conv.
  To make the embeddings meaningful, do at least one of:
  - initialize or condition them on game-derived features: hardness, minimum drill tier,
    liquid or not, which recipes use the item;
  - pretrain them word2vec-style on the recipe graph or on co-occurrence in community
    schematics.
- Deliverable: a t-SNE / PCA visualization of the learned embeddings.

## 5. Optimization part

### 5.1 Drill placement in a region (budget-constrained set packing)
- Variables: `x_p ∈ {0,1}` for each candidate drill position `p` and drill type
  (Tier 0: mechanical / pneumatic 2×2; the 3×3 laser drill needs power, so it is Tier 1+).
- Objective: maximize `Σ rate(p) · x_p`. The rate depends on the number of ore tiles under the
  footprint; a drill mines the most common ore under it.
- Constraints:
  - No two buildings overlap; no building on walls.
  - Every drill is adjacent to a conveyor.
  - Conveyor throughput ≤ capacity.
  - **Total cost (drills + conveyors) ≤ current inventory** (knapsack-like budget).
- **Extension variant (upgrade):** same model with the existing drills and conveyors fixed; the
  budget counts only additions, and the capacity is what the region's line can still carry.
- Solver: OR-Tools CP-SAT, or an ILP solver such as Gurobi or HiGHS. Regions are small, roughly 15×15.
- **Precompute for training speed:** solving an ILP every DQN step is too slow. Before training,
  solve each region at a set of budget levels and cache the results; training looks them up.

### 5.2 Conveyor routing to the core
- Conveyors move only in 4 directions (no diagonals), so the grid is **4-connected** and the
  obstacle-free distance is the **Manhattan distance** `|dx| + |dy|`. With walls, ore and existing
  buildings in the way, the real path is longer, so a shortest-path algorithm is required.
- Algorithm: shortest path on the 4-connected grid, with path cost = conveyor material cost.
  This makes distant regions expensive early on.
  - Uniform tile cost → BFS is already optimal. Weighted costs → Dijkstra.
  - A* with the Manhattan distance as heuristic (admissible, so the path stays optimal) for single
    queries.
  - Possible tile weights: higher cost for covering ore tiles (they are worth more as drill spots),
    a junction cost for crossing an existing belt, impassable walls and buildings.
- **Key observation:** between two points there are many shortest paths (every "staircase" of
  the needed left/down moves; for 50 left + 50 down that is C(100, 50) paths). An obstacle usually
  only changes *which* staircase is used, not the length. The length exceeds Manhattan only when
  obstacles block *every* monotone path, e.g. target straight in line with the core, or a long wall
  across the whole bounding box.
- Consequences (keep it simple):
  - **Estimates** (region cost for the DQN mask, features and greedy baseline): just use
    Manhattan distance. Optionally verify it with a cheap monotone-path check of the bounding box.
  - **Actual build:** run A* with the Manhattan heuristic. When a monotone path exists the
    heuristic is exact, so A* goes almost straight to the goal; it only does real search work in the
    rare blocked case.
  - Among equal-length paths, prefer the one that covers the fewest ore tiles and crosses the fewest
    existing belts (tile weights above). A DP over the bounding box finds the cheapest monotone path.
- Watch out: real sector maps can have many walls, and the area around the core fills up over time,
  so detours become more common late in an episode. Measure how often Manhattan is wrong.
- Optional: one BFS from the core gives the exact distance to every tile at once; use it if the
  Manhattan estimate turns out to be inaccurate on real maps.
- Optional extension: shared trunk lines serving several regions (Steiner tree problem).

### 5.3 Production lines (fixed schematics + routing)
Production lines are **not designed from scratch**. Use known optimal schematics for each
production line (e.g. graphite, silicon) as fixed blocks with known footprint, input/output
ports, input rates, output rates and power draw. The optimization work is to **feed them**.

Schematics are described **by hand in a JSON file** (footprint, input/output tile positions,
recipe rates, build cost, power draw). No `.msch` parsing is needed. Tier 0 needs only the
graphite schematic.

- **Production planning (LP):** given current ore income, choose how many of each schematic to
  build so that input/output rates balance. This is a classic flow-balance LP and a natural theory
  piece: duality, shadow prices = value of each resource, bottleneck analysis.
- **Schematic placement:** position and rotation (4 rotations) of each schematic, avoiding
  overlap with ore, existing buildings and future routes.
- **Item routing:** connect sources (drills, other schematics' outputs) to schematic inputs and
  the core. Several item types share the grid, so this is **multi-commodity routing**.
  Crossings are possible via junctions / bridge conveyors (they have their own cost and range).
  - Exact: multi-commodity flow ILP (small instances only).
  - Practical: sequential A* with rip-up-and-reroute (as in VLSI routing).
  - Mixed belts (several item types on one belt) are allowed. Thanks to the void rule (§6.2),
    they cannot jam, so no sorters, filter ports or other interface blocks are needed.
  - Transport is **plain conveyor belts only** (plus junctions for crossings). No unit-based
    transport, no router chains / "autoban", no mass drivers.
- **Power routing:** power is a network, not an item flow. Power nodes connect by laser within a
  range, so this is a connectivity problem: connect generators to consumers with the fewest
  nodes (Steiner tree / set cover). Generators need fuel (e.g. coal), so they also consume items.
- **Liquids** (e.g. water for some recipes, drill boosting): Tier 2 only; route like items with pipes.

All block sizes, rates, ranges and costs must come from the Mindustry source (unverified so far).

### 5.4 Theory / analysis ideas
- NP-hardness of the set-packing formulation.
- LP relaxation and integrality gap.
- Comparison of exact ILP vs greedy vs simulated annealing (quality vs time).
- **An algorithm implemented by us**, not just a solver call: e.g. Lagrangian relaxation of the
  budget constraint, or our own branch-and-bound. The CP-SAT/ILP solution is the reference.
- Production-planning LP: duality and shadow prices (value of each resource).

## 6. Simulator

- A **custom, simplified Python simulator** of the economy. Do not train against the real game:
  the headless server runs at game speed, and DQN needs millions of steps.
- Exposed as a Gymnasium environment.

### 6.1 Flow model (no ticks)
Items are **not** simulated moving along belts. The factory is a steady-state **network flow**:

- **Nodes:** drill fields (sources), production schematics, the core (sink).
- **Edges:** conveyor lines, each with a **capacity** in items/s. Flow along an edge is instant.
- Several item types may share an edge: `Σ_k f_k(e) ≤ c(e)` (multi-commodity flow).
- The optimizer decides how flow splits (ideal splitting; like water pipes, not an electrical
  circuit where current splits by itself).
- Schematic output is limited by its scarcest input:
  `output = yield · min_k(input_k / need_k)`.
- Time still exists between decision steps: core stock grows by `rate × step length`.
- Optional: a one-time start-up delay of `belt length / belt speed` when a new line is built.
- Each conveyor line still exists **physically** as a path of tiles on the map (it costs material
  per tile and blocks other routes). Routing and placement use this physical view; the simulator and
  production LP use the edge view.

### 6.2 Void rule (no jams)
Rule: **a building that receives an item it cannot use, or that is full, destroys the item
instead of blocking the belt**, the same way the core voids items once it is full.

- With this rule nothing can clog, so the whole factory is a pure flow problem.
- In the flow model, every node has **free disposal**: conservation is `inflow ≥ used`, not
  `inflow = used`. Destroyed items are simply lost, so the optimizer naturally avoids wasting them.
- The simulator implements the rule directly. The real game would need a small mod (Mindustry
  supports Java mods) **only** for the optional real-game validation step.
- Report this honestly as a deviation from the vanilla game rules.

### 6.3 Scope tiers
A tier is started only after the previous one trains and evaluates end to end. Each tier's results
are reported separately, so Tier 0 alone is a complete, submittable project.

- **Tier 0 (minimum, must work):** copper, lead, sand, coal; graphite schematic (unlocks the pneumatic
  drill and therefore titanium); mechanical + pneumatic drills; basic conveyor + junction; no power,
  no liquids. *(Check that the graphite press needs no power.)*
- **Tier 1 (target):** silicon schematic, power (coal generators + power nodes), titanium conveyor.
- **Tier 2 (stretch):** bridge conveyors, liquids / water boost, more schematics.
- **Out:** defense, unit transport, autoban / router chains, mass drivers, Erekir, anything that
  needs tick-level simulation.

### 6.4 Game constants
- **Pin the simulator to Mindustry v160.7** (conveyor speeds changed between versions).
- Verified from source (see `reports/Mindustry RL related work.md`):
  - Drill output = `60 · n_ore_tiles / (drillTime + 50 · hardness)` items/s.
  - Mechanical drill: 2×2, tier 2, drillTime 600, 12 copper. Pneumatic: 2×2, tier 3, drillTime 400,
    18 copper + 10 graphite.
  - Hardness: sand/scrap 0, copper/lead 1, coal 2, titanium 3.
  - Graphite press: 2 coal → 1 graphite per 90 ticks, 2×2, 75 copper + 30 lead, **no power** (Tier 0 OK).
  - Silicon smelter: 1 coal + 2 sand → 1 silicon per 40 ticks, 0.5 power/tick, 2×2, 30 copper + 25 lead.
  - Combustion generator: 1 power/tick (runs two smelters).
  - Conveyors (v160.7): basic ≈ 5 items/s, titanium ≈ 10 items/s (displayed values; not measured).
- Water boost: 2.56× output (derived from code, not measured in game).
- Any other constant must still be read from the source, not guessed.
- To check (unverified): water boosting of drills. If real, water near ore is exactly the
  kind of relation the embeddings should capture.
- Optional validation: load a few final layouts into the real game and compare throughput.

## 7. Data

- **Training maps: our own simple procedural generator in Python** (noise-based ore patches,
  walls, a core). Mindustry's own sector generator is Java inside the game and cannot be called
  from Python, and no Python `.msav` parser exists.
  - Map tile types must use real Mindustry names (floor / ore / wall), so embeddings and results
    carry over to real maps.
- Optional, later: a few real maps exported from the game (community `.msav` maps) for evaluation only.
- File formats: a schematic is base64 of a `msch` header followed by a zlib-compressed payload.
  Existing parsers are in Rust (`mindus`, `plandustry`) and JS/TS
  (`mindustry-schematic-parser`, `msch`). No maintained pure-Python parser was found.
- Hold out a set of maps for evaluation (generalization to unseen maps).

## 8. Evaluation

Baselines:
1. **Random** (masked) policy.
2. **Greedy:** always expand the best affordable region nearest the core.
3. **Cost-ratio rule:** build where (output per second) / cost is highest; wait if nothing is
   affordable. This is the strongest simple baseline and must be included.
4. **Static optimum:** optimize the whole map once, ignoring time and budget, as an upper reference.
5. **DQN agent** (ours).

Metrics: total weighted value delivered by the end of the horizon, optimizer solve time, results on
held-out maps.

Ablations:
- Tile embeddings vs one-hot on normal held-out maps (likely similar; ~20 tile types).
- **Generalization test (main embedding experiment):** train with some ore types hidden, test on
  maps that contain them. Feature-based embeddings can handle unseen ores; one-hot cannot.

Main expected result: the DQN beats greedy because it learns to wait or save for higher-value
distant regions.

## 9. Related work

- DeepMind DQN on Atari (Mnih et al., 2015): the inspiration for the agent.
- [yamakajump/mindustry-ai](https://github.com/yamakajump/mindustry-ai): an RL agent that places
  individual tiles. Its README reports it does **not** beat a masked random policy, because
  connected structures rarely emerge from per-tile actions. Our design avoids this by letting the
  agent choose regions while the optimizer builds connected structures.
  Its later "Decision 15" moved toward a split similar to ours (a GA search finds structures, the
  policy picks where/when), so the split itself is **not** our novelty; see the report for what is.
- [Mindustry_IA](https://github.com/AnotherCreatorAnonymous/Mindustry_IA): an early-stage RL project.
- Full related-work survey, novelty claims, risks and citation list:
  `reports/Mindustry RL related work.md`.
- Learning to optimize / amortized optimization: a possible extension where a network predicts
  optimizer output.

## 10. Open decisions

Decided defaults are in §3 (objective, rewards, starting rules, actions), §5.3 (schematic JSON)
and §7 (map generator). Course deliverables are in §12.

## 10a. Tech stack
- Python, PyTorch, Gymnasium.
- OR-Tools CP-SAT for the integer programs; SciPy (HiGHS) for the LP.
- NumPy for the grid and flow simulation.

## 11. Suggested build order

1. Read game constants from the Mindustry source and write the simplified simulator.
2. Python map generator, and ore region extraction (flood fill + split into ≤15×15 blocks).
3. Optimizer: drill packing with budget + conveyor routing, tested standalone.
4. Production: schematic library, production-planning LP, multi-commodity item routing, power
   routing. Tested standalone.
5. Gymnasium environment combining simulator + optimizer.
6. Baselines (random, greedy, cost-ratio rule).
7. DQN with tile embeddings; training and evaluation on held-out maps.
8. Ablations, embedding visualization, report.

## 12. Course deliverables and timeline

### 12.1 Deep Learning course
| Deadline | Deliverable |
|---|---|
| **Thu 12 Nov 2026** | **One-page proposal**, LaTeX, IEEE conference template: the idea, why it is novel compared with the closest existing work, and a roadmap. |
| Last lecture | Presentation of work in progress (does not need to be finished). |
| Just after the final exam | **4-page paper**, IEEE conference format, LaTeX only (no Word), plus code. |

- **Novelty is required.** Our novelty claims, compared with the closest work:
  - vs. [mindustry-ai](https://github.com/yamakajump/mindustry-ai) (per-tile RL, does not beat
    random): the agent makes *strategic* choices (which region / production, or wait) while an
    optimization oracle builds connected structures. This targets exactly the failure that project
    reports.
  - vs. Atari DQN: a fully convolutional spatial Q-map over a tile world with a budget and time,
    not a pixel screen with a joystick.
  - Tile embeddings grounded in game data (hardness, drill tier, recipes) that **generalize to
    unseen ore types**, tested by the hidden-ore experiment (§8).
  - A new dataset of generated maps labelled with optimizer results (the course most encourages
    "your own dataset").
- The proposal's idea and wording should be the student's own; the course discourages AI-chosen topics.

### 12.2 Optimization Theory course
| Deadline | Deliverable |
|---|---|
| **Sun 13 Dec 2026, 23:59** | (1) Paper, IEEE format, **at most 10 pages**; (2) code that produces **every** result in the paper (GitHub allowed); (3) a **graphical abstract**. |

Graded on four skills: **model** the problem, **choose a method that fits its structure**,
**implement** it, **judge the result critically**.

Suggested paper structure and how this project fills it:
- I. Introduction: frame it as a computer engineering problem. Drill placement + routing is a
  **placement-and-routing** problem, like VLSI physical design and facility layout.
- II. Related work: VLSI placement/routing, facility layout, set packing, multi-commodity flow,
  game-AI planning.
- III. Formulation: decision variables, objective, constraints, and **problem class**:
  - drill placement with budget: integer linear program (set packing + knapsack), NP-hard;
  - production planning: LP;
  - item routing: multi-commodity flow (integer version NP-hard);
  - routing to the core: shortest path on a 4-connected grid (polynomial).
- IV. Method: why each method fits (CP-SAT/ILP for small integer problems, LP + duality for
  production, A* with the Manhattan heuristic for routing) plus **our own algorithm** (e.g.
  Lagrangian relaxation of the budget or branch-and-bound).
- V. Setup: generated maps, parameters, hardware, baselines (greedy, simulated annealing).
- VI. Results: solution quality vs. time, LP-relaxation gap, budget sensitivity, shadow prices,
  how often Manhattan is wrong.
- VII. Conclusion and limitations: void rule, flow model instead of ticks, unverified constants.

**The optimization paper must stand alone and must not depend on the DQN.** Its experiments run the
optimizer on generated regions and budgets directly.

### 12.3 Timeline consequences
- Now → 12 Nov: write the DL proposal (no code needed).
- 12 Nov → 13 Dec: build-order steps 1–4 (simulator, maps, optimizer, production) and the
  optimization experiments; write the optimization paper.
- Code requirement: every figure and table must be regenerated by a script (fixed random seeds, one
  command per experiment).
- After 13 Dec: steps 5–8 (environment, baselines, DQN, ablations) for the DL presentation and paper.
  The presentation only needs work in progress.
