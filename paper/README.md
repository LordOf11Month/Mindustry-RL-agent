# Optimization paper

`main.tex` (IEEEtran conference format), `refs.bib`, `figures/`, `generated/`.

## Build on Overleaf

Upload this whole folder (zip it) as a new Overleaf project. IEEEtran is available there; the main
file is `main.tex`. The graphical abstract is `figures/graphical_abstract.png` (also `.pdf`).

## Reproduce every number, table and figure

From the repository root, with the environment from the main README:

```bash
python scripts/run_opt_experiments.py all          # level-1 quality, budget, routing (results/opt/)
python scripts/paper_experiments.py formulation    # MTZ vs flow (results/paper/)
python scripts/paper_experiments.py timelimit      # 60 s re-solves of unproven instances
python scripts/paper_experiments.py sa_seeds       # simulated annealing, 5 seeds
python scripts/compute_bounds.py                   # build-order LP/MILP bounds, 120 s
python scripts/paper_experiments.py bound_long     # build-order MILP bound, 600 s
python scripts/tune_rule.py --iters 200            # tuned index rule (results/tuned_rule.json)
python scripts/eval_tuned.py --params results/tuned_rule.json --maps 48-63 --lookahead --out results/tuned/lookahead_test.csv
python scripts/eval_policy_search.py --mode rule   --maps 48-63 --out results/tuned/test_moderule.csv
python scripts/eval_policy_search.py --mode net    --maps 48-63 --out results/tuned/test_modenet.csv
python scripts/eval_policy_search.py --mode search --maps 48-63 --depth 1 --out results/tuned/test_modesearchdepth1.csv
python scripts/eval_policy_search.py --mode search --maps 48-63 --depth 2 --beam 2 --out results/tuned/test_modesearchdepth2beam2.csv
python scripts/paper_figures.py                    # paper/figures and paper/generated
```

Level-2 baselines (random, greedy, cost-ratio rule, DQN) come from `scripts/eval_agents.py`
(`results/eval.csv`). The layout cache for maps 48–63 must exist first (`scripts/precompute.py`).
