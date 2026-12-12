# Optimization paper

- `main.tex` (IEEEtran conference format), `refs.bib`
- `figures/`: all figures, including the graphical abstract (`figures/graphical_abstract.png`, also `.pdf`)
- `generated/`: tables and numbers that `main.tex` reads, written by `code/paper_figures.py`
- `code/`: every script that produces a number, table or figure in the paper

The scripts use the game model and solvers in the `mdplan/` package at the repository root
(layout model and CP-SAT: `mdplan/packing.py`; build-order bound: `mdplan/bound.py`; simulator:
`mdplan/sim.py`; tuned rule and look-ahead: `mdplan/tuned_rule.py`).

## Build on Overleaf

Upload `main.tex`, `refs.bib`, `figures/` and `generated/` (zip them) as a new Overleaf project.
IEEEtran is available there; the main file is `main.tex`.

## Reproduce every number, table and figure

Run from the repository root, with the environment from the main README (`.venv`):

```bash
python paper/code/precompute.py --seeds 0-63 --workers 4    # layout cache for the level-2 maps
python paper/code/run_opt_experiments.py all          # level-1 quality, budget, routing (results/opt/)
python paper/code/paper_experiments.py formulation    # MTZ vs flow (results/paper/)
python paper/code/paper_experiments.py timelimit      # 60 s re-solves of unproven cases
python paper/code/paper_experiments.py sa_seeds       # simulated annealing, 5 seeds
python paper/code/compute_bounds.py                   # build-order LP/MILP bounds, 120 s
python paper/code/paper_experiments.py bound_long     # build-order MILP bound, 600 s
python paper/code/tune_rule.py --iters 200            # tuned rule (results/tuned_rule.json)
python paper/code/eval_tuned.py --params results/tuned_rule.json --maps 48-63 --lookahead --out results/tuned/lookahead_test.csv
python paper/code/eval_policy_search.py --mode rule   --maps 48-63 --out results/tuned/test_moderule.csv
python paper/code/eval_policy_search.py --mode net    --maps 48-63 --out results/tuned/test_modenet.csv
python paper/code/eval_policy_search.py --mode search --maps 48-63 --depth 1 --out results/tuned/test_modesearchdepth1.csv
python paper/code/eval_policy_search.py --mode search --maps 48-63 --depth 2 --beam 2 --out results/tuned/test_modesearchdepth2beam2.csv
python paper/code/eval_agents.py --seeds 48-63 --agents learned=results/dqn_learned/best.pt   # random, greedy, value-per-copper rule, DQN (results/eval.csv)
python paper/code/paper_figures.py                    # paper/figures and paper/generated
```

The neural networks (the DQN baseline and the policy network used by the network-guided
look-ahead) were trained in the companion deep-learning part of the project (`scripts/train_dqn.py`,
checkpoints under `results/`); the scripts above only evaluate them.
