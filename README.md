# Mindustry Factory Layout Planner

Term project for two courses (Deep Learning, Optimization Theory). The plan is in [PLAN.md](PLAN.md).
This repository implements **Tier 0** of the plan end to end:

- a **DQN agent** decides *what* to build and *when* (which ore region, a graphite press, or wait);
- an **optimizer** decides *how* (exact drill positions, conveyor tree, line to the core);
- a **flow simulator** runs the economy; a **custom Mindustry build** replays the result in the real game.

## Setup

`mindustry-src/` is a git submodule (branch `factory-planner` of
[LordOf11Month/Mindustry](https://github.com/LordOf11Month/Mindustry)). Clone with it:

```bash
git clone --recurse-submodules <this repository>
```

or, in an existing clone:

```bash
git submodule update --init
```

```bash
python3 -m venv --system-site-packages .venv
```

```bash
.venv/bin/pip install -r requirements.txt
```

```bash
.venv/bin/python -m pytest -q tests
```

## Layout

| Path | What |
|---|---|
| `mdplan/constants.py` | Game constants, pinned to Mindustry v160.7 and read from its source; tile vocabulary and tile features |
| `mdplan/mapgen.py`, `regions.py` | Noise-based map generator; ore regions (flood fill, blocks of at most 15×15) |
| `mdplan/packing.py` | Drill placement integer program (CP-SAT), LP-relaxation bound, layout checker |
| `mdplan/heuristics.py` | Our own algorithms: greedy, simulated annealing, Lagrangian relaxation on spine layouts |
| `mdplan/routing.py` | A* conveyor routing with junction crossings, BFS distances, monotone-path check, rip-up-and-reroute |
| `mdplan/production.py` | Schematic library (`data/schematics.json`), production-planning LP with shadow prices, flow LP |
| `mdplan/sim.py`, `env.py` | Simulator (world state, building, layout cache) and the Gymnasium environment |
| `mdplan/baselines.py` | Random, greedy, cost-ratio policies and the static-optimum reference |
| `mdplan/dqn.py` | Fully convolutional Q-network with tile embeddings, Double DQN training |
| `scripts/` | One command per experiment (below) |
| `mindustry-src/` | Mindustry v160.7 source with the in-game showcase added |

## Optimization experiments (independent of the DQN)

Each sub-command writes CSV files and figures to `results/opt/` with fixed seeds.

```bash
.venv/bin/python paper/code/run_opt_experiments.py quality
```

```bash
.venv/bin/python paper/code/run_opt_experiments.py budget
```

```bash
.venv/bin/python paper/code/run_opt_experiments.py routing
```

```bash
.venv/bin/python paper/code/run_opt_experiments.py multinet
```

```bash
.venv/bin/python paper/code/run_opt_experiments.py production
```

```bash
.venv/bin/python paper/code/run_opt_experiments.py figure
```

## Deep-learning experiments

Maps 0–39 are for training, 40–47 for validation (model selection), 48–63 are held out.

1. Precompute region layouts at all budget levels (slow; uses `--workers` CPU cores):

```bash
.venv/bin/python paper/code/precompute.py --seeds 0-63 --workers 4
```

2. Train (`--mode feature | learned | hybrid | onehot`):

```bash
.venv/bin/python scripts/train_dqn.py --mode feature --out results/dqn_feature
```

3. Compare with the baselines on the held-out maps:

```bash
.venv/bin/python paper/code/eval_agents.py --agents feature=results/dqn_feature/best.pt
```

4. Training curves and the embedding plot:

```bash
.venv/bin/python scripts/plot_dl.py --runs feature=results/dqn_feature learned=results/dqn_learned
```

Hidden-ore test: precompute and train with `--no-titanium`, then evaluate that checkpoint on the
normal held-out maps (which contain titanium).

## In-game showcase (custom Mindustry build)

`mindustry-src/` is Mindustry v160.7 with one new class,
`core/src/mindustry/planner/FactoryPlanner.java`, and three small hooks (`UI.java`,
`ClientLauncher.java`, `GenericCrafter.java`). It adds a **Factory Planner** button to the main
menu. A plan is a JSON file holding the generated map and the timed list of builds; the game
builds the map, places every block at the planned time, and shows the items delivered to the core
next to the simulator's prediction.

Export a plan (a rule baseline or a trained agent):

```bash
.venv/bin/python scripts/export_plan.py --policy cost_ratio --map 48
```

```bash
.venv/bin/python scripts/export_plan.py --policy results/dqn_feature/best.pt --map 48 --name dqn_map48
```

Build and run the game (needs JDK 17; here it lives in the conda environment `mindustry-jdk`):

```bash
cd mindustry-src && conda run -n mindustry-jdk --no-capture-output ./gradlew desktop:dist --no-daemon
```

```bash
conda run -n mindustry-jdk --no-capture-output java -jar mindustry-src/desktop/build/libs/Mindustry.jar
```

In the game: main menu → **Factory Planner** → pick a plan. The panel in the bottom-left corner
shows time, the last build and game/simulator deliveries, with 1×–8× speed buttons. At the end the
comparison is written to `<Mindustry data folder>/planner/logs/<plan>.csv`. Keep the window
visible: the game slows down when it is hidden.

To start a plan directly: add `-Dplanner.autostart=<plan name> -Dplanner.speed=8` before `-jar`.

## Model choices that differ from the vanilla game

- **Void rule** (PLAN.md 6.2): a crafter destroys items it cannot use, so belts never jam. The
  custom build implements it in `GenericCrafter` (switchable in the planner dialog).
- **Flow model instead of ticks**: no belt travel time and no drill warm-up in the simulator, so the
  real game delivers a little less, mostly at the start of each line.
- **Ideal splitting**: where a press taps a coal line, the replay places a router.
- **Build on top**: choosing a built region again keeps its layout and adds drills, conveyors and
  drill-tier swaps with the current budget (`packing.extension_problem`). Nothing is deleted.
  Results from the earlier build-once version are kept in `results/v1_build_once/`.
- **Shared trunk lines**: a new line may merge into an existing one that has spare capacity.
- **Budgets are rounded down** to cache levels (`CU_LEVELS`, `GR_LEVELS` in `sim.py`).
- **Tier 1 and 2** (silicon, power, titanium conveyor, liquids, bridges) are not implemented; the
  silicon smelter and generator appear only in the production-planning LP.
