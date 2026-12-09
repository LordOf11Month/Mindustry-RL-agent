# Mindustry Factory Layout Planner — Progress Report

Status as of 2026-12-09 (first version 2026-11-28; sections 5.6–5.10 are new). The plan this implements is [PLAN.md](../PLAN.md); how to install and run
everything is in [README.md](../README.md). This report records what was built, what each
experiment showed, and what is still open. All numbers come from files under `results/`.

---

## 1. Summary

- **Tier 0 of the plan works end to end.** A DQN agent chooses *what* to build and *when*; an
  integer-programming optimizer decides *how* (drill positions, conveyor tree, line to the core); a
  flow simulator runs the economy; a custom Mindustry build replays the result in the real game.
- **Optimization part: complete, results valid.** CP-SAT proves a rate-optimal drill layout on
  84% of 336 test instances within 10 s (median 0.22 s). Our simulated annealing reaches 95.7% of
  the CP-SAT rate, the greedy 85.1%, the Lagrangian heuristic 84.9%.
- **Deep-learning part: the AlphaGo-style agent passes 80k.** A policy network proposes a few
  moves and a depth-2 search with rule playouts picks one. It scores **83.8k on the validation
  maps** and **78.1k on the 16 held-out maps** (81% of the MILP upper bound). It beats the tuned
  rule on all 16 held-out maps.
- **The policy network alone matches the tuned rule (70.3k vs 69.6k held-out), but no more.**
  Imitation, DAgger, 4× more data and augmentation all stop at the rule's level. On held-out
  states it predicts the teacher's moves less well than copying the rule does (section 5.9).
- **First DQN (pure RL, no rule information):** 89% of the plain cost-ratio rule. Learned tile
  embeddings beat hand-made tile features in both test settings (one training seed each).
- **In-game check:** a 30-minute replay delivered 89% of what the simulator predicted
  (earlier build-once plan; the new plans have not been replayed yet).

---

## 2. What the system does

One episode is a 30-minute game (60 decisions, one every 30 s) on a generated 48×48 map. The
player starts with 200 copper and a core.

```
map ──► ore regions ──► agent picks an action ──► optimizer builds it ──► simulator runs 30 s
                              ▲                                                   │
                              └──────────── new state (inventory, rates) ◄───────┘
```

Actions:

| Action | Meaning |
|---|---|
| a tile of an unbuilt region | build that ore region with the current budget |
| a tile of a built region | upgrade it ("build on top": keep everything, add drills/belts, swap drill tiers) |
| PRESS | build a graphite press on a coal line |
| WAIT | do nothing for 30 s |

Score: items delivered to the core over 30 minutes, weighted by value
(copper 1, lead 1, sand 1, coal 2, graphite 4, titanium 5).

---

## 3. Game model and simulator

### 3.1 Constants

Taken from the Mindustry v160.7 source (`mdplan/constants.py`):

| Item | Value |
|---|---|
| Drill output | 60·n / (drillTime + 50·hardness) items/s, n = ore tiles under the drill |
| Mechanical drill | 2×2, 12 copper, tier 2, drillTime 600 |
| Pneumatic drill | 2×2, 18 copper + 10 graphite, tier 3, drillTime 400 |
| Conveyor | 1 copper, 5 items/s |
| Junction | 3 copper |
| Graphite press | 75 copper + 30 lead, 2 coal → 1 graphite every 90 ticks |
| Core shard | 3×3, capacity 4000 per item |

A drill mines the ore it covers most, following the game's own rule (`Drill.countOre`; sand has
low priority).

### 3.2 Maps and regions

- `mdplan/mapgen.py` generates maps from noise: floors, walls, ore fields (copper, lead, sand,
  coal, titanium) and a core. A map can be generated without titanium for the hidden-ore test.
- `mdplan/regions.py` splits each ore field into regions of at most 15×15 tiles. A map has
  13–21 regions.

### 3.3 Simulator (`mdplan/sim.py`)

- **Flow model, no ticks.** Every 30 s a small linear program computes the steady-state flow from
  drills through belts and presses into the core. Belt travel time and drill warm-up are ignored.
- **Void rule.** A crafter destroys items it cannot use, so belts never jam (PLAN.md 6.2). The
  custom game build implements the same rule.
- **Build on top.** Choosing a built region again keeps its layout and solves an *extension
  problem*: existing drills and belts are fixed, new ones are added within the current budget,
  and mechanical drills can be swapped for pneumatic ones. Nothing is ever deleted.
- **Shared trunk lines.** A new line may join an existing line that still has spare capacity.
- **Layout cache.** Layouts are precomputed for each region at fixed budget levels
  (copper 25…500 in 17 steps, graphite 0…250 in 6 steps). A budget is rounded down to the nearest
  level. Layouts that collide with things built later are re-solved on demand (0.3 s limit) and
  memoized.
- **Masking.** Actions that cannot succeed (unaffordable, blocked, failed before, upgrades that gain
  nothing, presses with no place) are removed from the agent's choices.

---

## 4. Optimization part

### 4.1 Drill placement in a region (`mdplan/packing.py`)

An integer program solved with OR-Tools CP-SAT.

**Variables**

- x_p ∈ {0,1} — drill (type and tier) placed at position p
- y_t ∈ {0,1} — conveyor on tile t
- a_tu ∈ {0,1} — conveyor on t feeds tile u
- r_t ∈ {0,1} — t is the root of the region's tree (where the line to the core starts)
- d_t — depth of t in the tree (Miller–Tucker–Zemlin constraints)

**Constraints**

- Set packing: each tile holds at most one block.
- Each placed drill touches a conveyor.
- The conveyors form a tree with exactly one root; every belt has one outgoing arc.
- Belt capacity: total drill output ≤ 5 items/s.
- Budget: copper cost ≤ copper budget, graphite cost ≤ graphite budget.

**Objective:** maximize big·rate − cost (highest rate first, then the cheapest layout with that rate).

**Speed-ups**

- Tiles that cannot reach the root are pruned.
- An upper bound on the number of belts is added.
- A flow-based connectivity model was also tried; it was slower than MTZ and dropped.

**Bound:** the LP relaxation, solved with HiGHS (`lp_bound`).

**Extension variant (upgrades):** the same model with the old drills and belts fixed
(`extension_problem`).

### 4.2 Our own algorithms (`mdplan/heuristics.py`)

| Method | Idea |
|---|---|
| Greedy | Adds the drill with the best rate per copper, then connects it to the tree (`TreeBuilder`). |
| Simulated annealing | Searches over the order in which candidate drills are offered to the greedy builder. |
| Lagrangian relaxation | Restricted to straight "spine" layouts. The budget constraint is relaxed with a multiplier; the subproblem is a dynamic program; the multiplier is updated by subgradient steps. |

### 4.3 Conveyor routing (`mdplan/routing.py`)

- A* over (tile, direction) with a Manhattan-distance heuristic.
- Belts cross existing straight belts with junctions.
- A small penalty (0.5) for routing over ore keeps ore free for drills.
- Also implemented:
  - BFS distance maps
  - a monotone-path check (does a shortest path of Manhattan length exist?)
  - rip-up-and-reroute for several lines at once

### 4.4 Production planning (`mdplan/production.py`)

A linear program chooses how many copies of each fixed schematic to run (graphite press, silicon
smelter, combustion generator) for given ore incomes. It maximizes value and reports shadow prices.
Schematics are in `data/schematics.json`; only the graphite press is placed on the map.

### 4.5 Experiments and results (`results/opt/`)

**Solution quality.** 336 instances (4 maps × their regions × several budgets), 10 s limit, 4 workers:

| Method | Mean rate vs CP-SAT | Same rate as CP-SAT | Median time |
|---|---|---|---|
| CP-SAT | 100% | — | 0.22 s |
| Simulated annealing | 95.7% | 57% | 0.13 s |
| Greedy | 85.1% | 28% | 0.003 s |
| Lagrangian | 84.9% | 21% | 0.002 s |

- CP-SAT proved the best rate on 84% of instances.
- The LP relaxation is weak: its gap to the best rate is mean 22% (median 12%).
- On the 16% of instances CP-SAT did not prove optimal, the bound is on average 60% above the
  best solution found.
- Figure: `quality.png`.

**Budget sweep** (`budget.png`; one copper region, budgets 40–420 copper, 0 or 250 graphite):

- The rate rises almost linearly up to about 220 copper, then saturates at 4.98 items/s, the
  capacity of one belt.
- Under the time limit CP-SAT is not always best. At 80 copper, simulated annealing (1.66) and the
  Lagrangian (1.85) beat CP-SAT (1.57).
- Above saturation the cost is not minimized well: the same rate costs 234–287 copper.
- This is why the simulator uses CP-SAT warm-started with the greedy layout and keeps whichever is
  better.

**Routing** (`routing_summary.csv`; 40 maps per wall density):

| Walls | Manhattan distance wrong | Extra tiles when wrong (mean / max) | Unreachable regions |
|---|---|---|---|
| 10% | 5.7% | 3.7 / 10 | 0.3% |
| 20% | 23.2% | 5.0 / 30 | 1.3% |
| 30% | 31.3% | 9.5 / 55 | 8.8% |

- The monotone-path check agreed with the exact distance in 100% of cases.
- A* expanded about 230–300 nodes per route versus 1,500–1,900 for Dijkstra.

**Several lines at once** (`multinet_summary.csv`; 200 crowded 20×20 grids, 6 lines each):

| Method | All lines routed | Lines routed (mean of 6) |
|---|---|---|
| Sequential A* | 16.5% | 4.6 |
| Rip-up and reroute | 47.5% | 5.2 |

**Production LP** (`production.png`; sand 4/s and copper 3/s fixed, coal 0–6/s):

- Below 2.5 coal/s, all coal goes to silicon smelters and generators; the shadow price of coal
  is about 5.1.
- From 2.5 coal/s the smelters are limited by sand, whose shadow price rises from 1 to 2.83.
- Above that, extra coal goes to graphite presses. The coal price drops to 2.0, exactly the
  graphite value 4 divided by the 2 coal one graphite needs.
- This illustrates how shadow prices guide what to build next.

**Example layouts:** `layouts.png`.

---

## 5. Deep-learning part

### 5.1 Environment (`mdplan/env.py`)

A Gymnasium environment. The observation is a dictionary:

- `tiles` — floor, ore and block of every tile (token ids)
- `dyn` — 7 map channels: drills, belts, presses, built regions, available regions, distance to
  the core, unreachable tiles
- `scalars` — 15 numbers: inventory, income rates, time

Reward per step: delivered value / 1000, minus 0.05 for an action that fails.

Data split: training maps 0–39, validation maps 40–47 (model selection), held-out maps 48–63.

### 5.2 Network and training (`mdplan/dqn.py`)

- **Tile encoder** turns each tile into a vector. Modes:
  - `feature` — hand-made physical features
  - `learned` — trained embeddings (the DL novelty, PLAN.md 4.2)
  - `hybrid` and `onehot` — implemented, not trained
- **Q-network:** fully convolutional, width 32, dilated residual convolutions, one Q-value per
  tile. A region's Q-value is the mean over its tiles. WAIT and PRESS come from a separate head.
- **Training:** Double DQN.

| Setting | Value |
|---|---|
| Replay buffer | 30k |
| γ | 0.99 |
| Learning rate | 3e-4 |
| Batch size | 32 |
| ε | 1 → 0.05 over the first 60% of steps |
| Target network update | every 1,000 steps |
| Training length | 60k environment steps (about 1,000 games) |

- **Vectorized loop:** 8 environments share one process and the layout cache, with mixed
  precision. It works but gave no measurable speedup on an idle machine (32 ms/step versus
  24 ms/step for one environment). One 60k-step run takes about 30 minutes alone.

### 5.3 Baselines (`mdplan/baselines.py`)

| Policy | Rule |
|---|---|
| Random | uniform over valid actions |
| Greedy | build the nearest affordable region; if none, upgrade the oldest region |
| Cost-ratio | build or upgrade whatever gives the most weighted items/s per copper, using the optimizer's actual layout |
| Static reference | build every region at time 0 with unlimited materials |

- Greedy and cost-ratio share two safety rules: copper regions only while copper income is zero,
  and build the first press as soon as possible.
- The static reference ignores budget and time, so no policy can follow it. It is not a strict
  upper bound (map 51, below).

### 5.4 Results on held-out maps 48–63 (`results/eval.csv`)

| Policy | Mean value | vs cost-ratio | Maps where it beats cost-ratio |
|---|---|---|---|
| Static reference | 91,604 | 1.42× | — |
| Cost-ratio rule | 64,563 | 1.00× | — |
| DQN, learned embeddings | 57,401 | 0.89× | 4 / 16 |
| Greedy rule | 53,398 | 0.83× | — |
| DQN, hidden-ore, learned | 52,172 | 0.81× | 2 / 16 |
| DQN, hand-made features | 47,030 | 0.73× | 3 / 16 |
| DQN, hidden-ore, features | 36,116 | 0.56× | 0 / 16 |
| Random | 26,477 | 0.41× | — |

"Hidden-ore" agents were trained on maps without titanium and tested on maps with titanium.

**Findings**

1. **Learned embeddings beat hand-made features**, by 10.4k on normal maps and 16.1k in the
   hidden-ore test. This supports the main DL hypothesis, but with one seed per agent it is an
   indication, not a proven result.
2. **The DQN does not beat the cost-ratio rule.** Reasons:
   - The rule asks the optimizer for the exact rate and cost of every option before choosing.
     The network only sees the map and must estimate them.
   - Always buying the best return per copper is close to ideal in a compounding economy, so the
     rule is a strong opponent.
   - The DQN has no copper-first safety rule.
3. **Bankruptcy.** On maps 56 and 57 the feature agent first built a lead region, had no copper
   income left, and waited for the rest of the game (about 7k value instead of about 50k).
4. **Training is unstable late.** Validation value peaks between 25k and 45k steps and then drops
   in all four runs (`results/dqn_curves.png`). The saved checkpoint is the best one on
   validation.
5. **The learned embeddings** are plotted in `results/embeddings.png`.

### 5.5 Earlier results that are no longer valid

`results/v1_build_once/` holds the first version: regions could only be built once. That version
had a bug: a failed build stayed available, so the rule baselines repeated it all game. On map 61
the cost-ratio rule scored 23,803 before the fix and 56,723 after. The v1 claim that the DQN led
the rules by 6% is therefore withdrawn.

### 5.6 Upper bound on the score (`mdplan/bound.py`, `results/bounds.csv`)

To know how far any player is from the best possible, the build-order problem is written as an
integer program over all precomputed layouts: which layout to build at which step, with copper
and graphite carried between steps. On the 16 held-out maps (124 s limit each):

| Bound | Mean |
|---|---|
| LP relaxation | 101.6k |
| MILP (one action per step, best bound found) | 96.2k |

The MILP was not solved to optimality on any map, so 96.2k is a bound, not a reachable score.

### 5.7 Learning from demonstrations (DQfD), DAgger, wait limit

Changes that help the network:

- **Rule information channels** (`--rule-info`): for every region, the optimizer's rate, cost and
  ratio drawn into the map, and the rule's choice marked.
- **Copper-first mask**, as in the rules.
- **DQfD:** pretrain on teacher games (TD loss plus a large-margin loss that pushes the teacher's
  action above the others), then train with DQN on a mix of own and teacher data.
- **Rollout lookahead teacher** (`mdplan/lookahead.py`): try the rule's top 3 options, PRESS and
  WAIT, play each to the end with the rule, keep the best.
- **Wait limit:** at most 3 waits in a row while a region is affordable (the teacher's own maximum).
- **DAgger** (`make_demos.py --driver`): the trained agent plays, the teacher labels its states.

Held-out maps 48–63 (`results/eval_dqfd.csv`, `eval_waitlimit.csv`, `eval_dagger*.csv`):

| Agent | Mean | vs plain rule (64.6k) |
|---|---|---|
| DQfD, taught by the plain rule | 64.3k | 1.00× (copies the rule) |
| DQfD, taught by the lookahead | 52.5k | 0.81× (stalls by waiting) |
| same, with wait limit | 62.4k | 0.97× |
| DAgger round 1 | 64.5k | 1.00× |
| DAgger round 2 | 61.2k | 0.95× (negative result) |

**Value network (negative result, `results/value/`).** A network trained to predict the remaining
score was used to judge leaves of a search. It picked the same move as an exact playout in only
39–44% of states; the simple estimate "income × time left" agreed 70%. Differences between moves
(about 1% of the score) are smaller than the network's error, so the idea was dropped and leaves
are now judged by exact playouts.

### 5.8 Tuned rule (`mdplan/tuned_rule.py`, `results/tuned_rule.json`)

The cost-ratio rule was given six parameters and tuned by random search plus local refinement
on training maps 0–39 (200 evaluations):

```
score = gain^a · (1 + cu_bonus · time left, copper only) · (up, upgrades only)
        / (copper cost + c0 + k · copper in stock + 1)
build a press whenever possible until `presses` presses exist
```

Best: a = 0.81, k = 0.39, c0 = 9.25, up = 0.98, cu_bonus = 0.10, presses = 3. The main gains come from
building 3 presses instead of 1 and from caring less about cost when copper piles up (k > 0).

| Player | Training 0–39 | Validation 40–47 | Held-out 48–63 |
|---|---|---|---|
| Plain rule | 62.2k | 61.0k | 64.6k |
| Tuned rule | 70.1k | 75.0k | 69.6k |
| Lookahead on tuned rule | — | 81.3k | 77.4k |

### 5.9 Policy network on the tuned rule

The rule-information channels now come from the tuned rule (`MindustryEnv(rule_params=...)`).
Training options added to `scripts/train_dqn.py`:

- `--bc`: pure behaviour cloning (cross-entropy over the masked Q-values used as logits)
  instead of the DQfD losses, which drifted when training only on demonstrations
- `--augment`: random 90° rotations and mirroring of all map inputs
- `--width`: network width
- `--pretrain-eval-every`: validation games during pretraining, keeping the best checkpoint

Validation maps 40–47 (`results/tuned/net_*_val.csv`):

| Network | Teacher data | Validation |
|---|---|---|
| `dqfd_tuned` | tuned lookahead, maps 0–39 | 75.7k |
| `dqfd_tdag1` | + one DAgger round labelled by network + search | 75.8k |
| `bc_big` | + 120 more maps (100–219), DQfD pretraining | 75.9k |
| `bc_ce` | same, behaviour cloning, augmentation | 74.7k |
| tuned rule | — | 75.0k |

Every network lands at the rule's level. **Why** (`scripts/imitation_metrics.py`, 960 held-out
states from validation maps, where the teacher deviates from the rule on 19.4%):

| Predictor | Agrees with teacher |
|---|---|
| Copy the tuned rule | 80.6% |
| `dqfd_tuned`, `dqfd_tdag1` | 78.3% |
| `bc_big` | 77.0% |
| `bc_ce` | 71.3% (catches 21.5% of deviations, but deviates wrongly on 18% of other states) |

No version predicts the teacher better than copying the rule, and no bias towards the rule's move
fixes that. The teacher's deviations depend on how the rest of the game plays out; the network does
not learn to foresee that from the map. It does learn the rule well, so the network alone is a fast
copy of the tuned rule.

### 5.10 AlphaGo-style agent: network + search (`mdplan/search.py`, `RolloutSearcher`)

As in AlphaGo, the policy network narrows the moves and a search decides:

1. Candidates: the network's top 3 moves, the tuned rule's move, WAIT and PRESS.
2. Each candidate is played to the end of the game with the tuned rule (exact simulator playout).
3. Depth 2: for the best 2 candidates (beam), every follow-up candidate is tried as well.
   A node's value is the best of its children, so values can only rise with depth.
4. Ties go to the rule's move.

Network: `results/dqfd_tuned/best.pt`. Evaluation: `scripts/eval_policy_search.py`.

| Player | Validation 40–47 | Held-out 48–63 | Beats tuned rule (held-out) | Time per game |
|---|---|---|---|---|
| **Network + search, depth 2** | **83.8k** | **78.1k** | 16 / 16 | 103–119 s |
| Network + search, depth 1 | 82.0k | 77.3k | — | 52 s |
| Lookahead on tuned rule (no network) | 81.3k | 77.4k | 16 / 16 | ~70 s |
| Network alone | 75.7k | 70.3k | 9 / 16 | 1–3.5 s |
| Tuned rule | 75.0k | 69.6k | — | 0.4 s |
| Plain rule | 61.0k | 64.6k | — | — |
| MILP upper bound | — | 96.2k | — | — |

- Depth 2 reaches 81% of the upper bound on held-out maps; the tuned rule 72%.
- At depth 1 the network's candidates beat the rule's own top 3 on validation (82.0k vs 81.3k)
  and need fewer playouts (52 s vs 70 s). On held-out maps the two are level (77.3k vs 77.4k).
- Uncached layouts are solved with a 0.3 s CP-SAT limit, so repeated evaluations of the same
  player vary by about ±1–2k.

---

## 6. In-game showcase (custom Mindustry build)

`mindustry-src/` is Mindustry v160.7 with:

- One new class, `core/src/mindustry/planner/FactoryPlanner.java` (353 lines), which:
  - adds a **Factory Planner** button to the main menu
  - loads a plan, generates the same map and places every block at its planned time
  - shows game deliveries next to the simulator's prediction, with 1×–8× speed
  - writes a CSV log at the end
- Three small hooks:
  - `UI.java` — menu button
  - `ClientLauncher.java` — game speed
  - `GenericCrafter.java` — void rule

Plans are exported with `scripts/export_plan.py`. Six plans from the current environment are
bundled:

| Plan | Simulator value |
|---|---|
| `dqn_map59` | 66,181 |
| `cost_ratio_map59` | 63,770 |
| `dqn_map61` | 62,997 |
| `cost_ratio_map61` | 68,115 |
| `cost_ratio_map3` | 71,105 |
| `greedy_map3` | 65,166 |

Upgrades show as "upgrade region N" in the in-game panel.

**Replay check** (v1 DQN plan on map 61, 30 minutes at 8×; `results/game/dqn_map61.csv`). The game
delivered 50,403 against the simulator's 56,555, i.e. 89%.

| Item | Game / simulator |
|---|---|
| Copper | 99% |
| Sand | 87% |
| Titanium | 86% |
| Lead | 77% |
| Graphite | 48% |
| Coal | 216% |

The graphite and coal gap has one cause: the simulator splits a coal line ideally, but in the game
a router sends more coal past the press to the core.

---

## 7. Known issues and limitations

- **Simulator vs game:** ideal splitting at presses (above), and no belt travel time or drill
  warm-up.
- **Static reference** is below the cost-ratio rule on map 51 (40,537 vs 57,892). Not investigated.
- **CP-SAT time limits:** cost is not minimized well once the rate saturates, and at some budgets
  the heuristics find better layouts.
- **One seed per agent:** the DQN comparisons need repeated runs before they count as evidence.
- **Evaluation noise:** layouts solved on demand under a 0.3 s limit make scores vary by ±1–2k
  between runs of the same player.
- **The search is slow:** about 2 minutes per game at depth 2, against 0.4 s for the rule. The
  network alone is fast but no better than the rule.
- **Hidden-ore test:** removing titanium only during training is a weak version of "unseen ore".
  The design may need rethinking.
- **Tiers 1 and 2** of the plan (silicon, power, titanium conveyor, liquids, bridges) are not
  implemented. The silicon smelter and generator appear only in the production LP.

---

## 8. Open items

1. ~~Make the DQN competitive~~ — done: rule channels, copper-first mask, DQfD, tuned rule,
   network + search (sections 5.7–5.10).
2. Make the search faster, e.g. fewer playouts on easy states or a cheaper playout policy.
3. Repeat the main DQN runs with several seeds.
4. Replay the new plans (including network + search) in the game.
5. Investigate the static reference on map 51.
6. Write the course reports. The DL proposal text is to be written by the student.

---

## 9. Code map

| Path | Content |
|---|---|
| `mdplan/constants.py` | game constants, items, weights, tile vocabulary |
| `mdplan/mapgen.py`, `regions.py` | map generator, ore regions |
| `mdplan/packing.py` | CP-SAT model, LP bound, extension problem, layout checker |
| `mdplan/heuristics.py` | greedy, simulated annealing, Lagrangian |
| `mdplan/routing.py` | A*, BFS, monotone check, rip-up-and-reroute |
| `mdplan/production.py` | schematics, production LP, flow LP |
| `mdplan/sim.py`, `env.py` | simulator, layout cache, Gymnasium environment |
| `mdplan/baselines.py` | rule policies, static reference |
| `mdplan/dqn.py` | tile encoder, Q-network, Double DQN, DQfD and behaviour-cloning training |
| `mdplan/lookahead.py`, `tuned_rule.py` | rollout lookahead, tuned cost-ratio rule |
| `mdplan/search.py` | network + search agent (`RolloutSearcher`) |
| `mdplan/bound.py` | LP/MILP upper bound on the score |
| `mdplan/value.py` | value network (negative result) |
| `mdplan/viz.py` | map and layout drawings |
| `scripts/` | precompute, optimization experiments, training, demonstrations, rule tuning, evaluation, imitation metrics, bounds, plots, plan export, human play page |
| `tests/test_all.py` | 11 test functions (14 tests with parameters) |
| `mindustry-src/` | custom game build |

About 4,900 lines of Python and 350 lines of Java written for the project.
