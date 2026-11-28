# AI, RL, LLM Agents and Optimization in Factory-Building, Automation and Crafting Games (prior work for the Mindustry DQN + solver-oracle project)

Notes compiled 2026-11-11. Verification legend: items marked **[verified]** were checked against the primary page (arXiv abstract/HTML, project page or repo) in this session. Items marked **[unverified: from prior knowledge]** were not fetched in this session. The URL is believed correct, but the report writer should spot-check the numbers before quoting them.

Project being compared against: in Mindustry (no combat), a DQN with a fully convolutional spatial Q-map over the tile grid chooses, over time and under a resource budget, which ore region to develop or which production line to build (or to wait). An optimization oracle (ILP/CP-SAT drill placement, LP production planning, A* conveyor routing) builds the layout. A steady-state flow simulator replaces the game. The key hypothesis is that the agent can learn time/budget trade-offs, such as saving up for a rich but distant ore patch.

---

## Q1. Factorio: FLE and its follow-ups, belt-balancer synthesis, blueprint/layout generation, Factorio as an RL benchmark, and LP production planning

### Takeaway
Factorio is the best-studied factory game. The **Factorio Learning Environment (FLE; Hopkins, Bakler, Khan, arXiv Mar 2025)** is the reference LLM-agent benchmark. Its headline finding is that LLM agents "lack spatial reasoning", make placement and connection errors, recover poorly from errors, and set short-sighted objectives. The non-LLM Factorio work splits into three groups, none of which uses learning:
- exact solvers for small sub-problems (SAT belt balancers, a CP blueprint generator limited to about 100 tiles, an IP and metaheuristic belt-routing benchmark);
- a brand-new GPU "Factorio-style" RL simulator (**Factoriax**, Oct 2026), where flat PPO learns to craft and place machines but never to connect them;
- LP-based ratio calculators used by the community.

No found work pairs an RL decision-maker with a solver that does the layout, which is the gap this project fills.

### Cited Findings

**FLE: setup [verified]**
- Paper: "Factorio Learning Environment", Jack Hopkins, Mart Bakler, Akbir Khan. arXiv:2503.09617, v1 submitted 6 Mar 2025, filed under cs.MA/cs.CL/cs.LG. Pitched as testing "long-term planning, program synthesis, and resource optimization". — [arXiv abs](https://arxiv.org/abs/2503.09617)
- Interface: agents write Python that runs in a persistent REPL, and variables and functions persist between steps. The API has about 23 core methods (10 observation, 13 action), such as `get_entities`, `nearest`, `place_entity`, `connect_entities` and `craft_item`. Agents see stdout/stderr and typed exceptions, and can use `assert` to check themselves. Query results are snapshots that go stale. Steps older than 32 are summarized into a 1,024-token report. — [arXiv HTML v1](https://arxiv.org/html/2503.09617v1)
- Note for this project: `connect_entities` routes belts and pipes automatically through a built-in pathfinder, so even FLE hands low-level routing to an algorithm. **[unverified detail: the routing internals were not read in this session; check the repo]** — [GitHub](https://github.com/JackHopkins/factorio-learning-environment)
- **Lab-play** (v1 paper): 24 structured tasks of increasing complexity with fixed resources, each given 128 API calls and run 4 times. A task succeeds if throughput beats the target over a 60 s holdout (16 items for solids, 250 units for fluids). — [arXiv HTML v1](https://arxiv.org/html/2503.09617v1). The abstract describes lab-play as "eight structured tasks", which conflicts with the 24 in the body. The 24-task body text and the later 24-task v0.3.0 evaluation suggest the abstract count is stale or refers to a task subset. — [arXiv abs](https://arxiv.org/abs/2503.09617)
- **Open-play**: an unbounded goal of "building the largest factory" on a procedurally generated map. Results are medians over 8 runs capped at 5,000 steps. — [arXiv HTML v1](https://arxiv.org/html/2503.09617v1)
- **Production Score (PS)**: PS(t) = Σ_i V(i)·(P_i(t) − C_i(t)), where V(i) is an item value taken from Factorio's pricing system, P_i is production and C_i is consumption. It is "a continuous measure of economic activity" that "can vary by multiple orders of magnitude". Milestones (first-time creation of items) are tracked as well. — [arXiv HTML v1](https://arxiv.org/html/2503.09617v1)

**FLE: results (v1, early 2025 models) [verified]**
- Lab-play success rates (mean ± std): Claude (3.5 Sonnet) 21.9±1.3%, GPT-4o 16.6±1.4%, DeepSeek-v3 15.1±1.7%, Gemini-2 13.0±1.3%, Llama-3.3-70B 6.3±1.0%, GPT-4o-mini 5.2±0.6%. The introduction states that Claude 3.5 Sonnet "only completes 7/24 tasks". — [arXiv HTML v1](https://arxiv.org/html/2503.09617v1)
- Open-play: Claude had the best median PS (293,206) and 28 milestones, against Llama-3.3-70B's median PS of 54,998 and 26 milestones. — [arXiv HTML v1](https://arxiv.org/html/2503.09617v1)
- Per the abstract, LLMs found growth-improving automation such as electric-powered drilling but did not reach complex automation such as electronic-circuit manufacturing. — [arXiv abs](https://arxiv.org/abs/2503.09617)

**FLE: stated failure modes [verified]**
- Spatial reasoning: "Agents lack spatial reasoning and are unable to iteratively improve on factories". Agents tried to place "entities too close or on-top of each other, not leaving room for connections". Inserters were placed incorrectly, and factory structures failed to scale. — [arXiv HTML v1](https://arxiv.org/html/2503.09617v1)
- Debugging: agents "did not investigate whether the topology of the whole structure was correct" and "fell into a loop of greedily repeating the same fix". — [arXiv HTML v1](https://arxiv.org/html/2503.09617v1)
- Error rates: about 56% of steps in *successful* lab-play runs raised errors, and 29.7–76.4% of steps did in open-play. One GPT-4o run repeated the same wrong call for 78 consecutive steps. — [arXiv HTML v1](https://arxiv.org/html/2503.09617v1)
- **Long-horizon investment** (directly relevant to this project's hypothesis): agents "often set short-sighted objectives". For example, Gemini-2 hand-crafted more than 300 wooden chests over 100 steps. Only Claude "consistently invests resources into researching new technologies" in open-play, and the authors state that "planning is essential to open-play performance". — [arXiv HTML v1](https://arxiv.org/html/2503.09617v1)
- The FLE scaffolding uses no planners or solvers. The related-work section mentions prior Factorio work using "integer programming models, meta-heuristics and evolutionary reinforcement learning". — [arXiv HTML v1](https://arxiv.org/html/2503.09617v1)

**FLE follow-ups, 2025–2026 [verified unless noted]**
- **v0.2.0 (May 2025)** added vision (map images). — [FLE v0.3.0 release page](https://jackhopkins.github.io/factorio-learning-environment/versions/0.3.0.html); [TSFM.ai blog](https://tsfm.ai/blog/factorio-learning-environment-agents-world-modeling)
- **v0.3.0** (developed in summer 2025, with evaluations reflecting models "as of September 2025"):
  - Runs headless with no game client, and a new renderer gives pixel observations.
  - Follows the OpenAI Gym interface and ships a CLI and W&B logging.
  - Adds Claude Code adapters.
  - Observations are structured (`raw_text`, `entities`, `inventory`, `flows`, optional `map_image`).
  - [FLE v0.3.0](https://jackhopkins.github.io/factorio-learning-environment/versions/0.3.0.html)
- v0.3.0 lab-play results (24 tasks, pass@8, up to 64 steps, 60 s holdout) as reported by a third-party blog: Claude Opus 4.1 solved 16/24, GPT-5 15, Gemini 2.5 Pro 11 and Grok 4 9. Seven of the deepest tasks were solved by no model. — [TSFM.ai blog](https://tsfm.ai/blog/factorio-learning-environment-agents-world-modeling) (secondary source; the official page shows only a heatmap, with no numeric table)
- v0.3.0 mean error rates: Claude Opus 4.1 22.99%, GPT-5 25.05%, Gemini 2.5 Pro 27.29%, Grok 4 40.89%. Claude Opus 4.1 made zero syntactic errors, and about 97.7% of its errors were "pragmatic", meaning it reasoned wrongly about game state. — [FLE v0.3.0](https://jackhopkins.github.io/factorio-learning-environment/versions/0.3.0.html)
- v0.3.0 failure modes:
  - Successful agents often rely on manual shuttling and storage chests instead of real automation, which the authors flag as reward hacking.
  - Grok 4 falls into degenerate debug loops.
  - Agents build few reusable abstractions; only Gemini 2.5 Pro regularly defined helpers.
  - [FLE v0.3.0](https://jackhopkins.github.io/factorio-learning-environment/versions/0.3.0.html); [TSFM.ai](https://tsfm.ai/blog/factorio-learning-environment-agents-world-modeling)
- v0.3.0 stated roadmap: human baselines, fixing reward hacking, open-play and megabases, real-time latency, multi-agent coordination, mods, a computer-use interface and adversarial dynamics. **No RL training is reported; FLE remains an evaluation environment.** — [FLE v0.3.0](https://jackhopkins.github.io/factorio-learning-environment/versions/0.3.0.html)
- Position paper: Neel Kant, "Develop AI Agents for System Engineering in Factorio", arXiv:2502.01492 (Feb 2025). It is conceptual with no experiments. It argues for Factorio as a system-engineering testbed and proposes an "Agent-Evaluator" setup that injects disruptions. It frames layout as a systems-design problem ("Efficient layouts must balance immediate needs with scalability"; main bus vs. city block). — [arXiv HTML](https://arxiv.org/html/2502.01492v1)
- A 2026 search for further FLE follow-up papers (other than Factoriax) found nothing specific. — see Gaps.

**Factoriax (Oct 2026), the closest RL work found [verified]**
- "Factoriax: A GPU-Accelerated Factorio-Style Simulator for Reinforcement Learning", by Mickey Beurskens, Tristan Tomilin and Thiago D. Simão (TU Eindhoven). arXiv:2610.05569, 4 Oct 2026. The authors mention bringing it to EWRL; acceptance is not stated. Code: github.com/mickeybeurskens/factoriax. — [arXiv HTML](https://arxiv.org/html/2610.05569v1)
- What it models: a JAX-style 2D grid with ore patches, miners, two-lane belts, splitters, crossings, arms (inserters), assemblers, pallets and a rocket. The agent is embodied: it mines, hand-crafts and places items. Recipe books are checked to be DAGs. — [arXiv HTML](https://arxiv.org/html/2610.05569v1)
- Interface and agent: a single discrete action head with 85 actions, and observations in x-ray/superficial and global/local variants. Only PPO with a flat 2×256 MLP was tested, with no CNN and no DQN. — [arXiv HTML](https://arxiv.org/html/2610.05569v1)
- "Easy Rocket" task (16×16 grid, 2,000 ticks, 25-achievement curriculum reward):
  - PPO reached 17.7 ± 2.75 of 25 achievements and plateaued around 1.5B steps.
  - No run completed the task, while a scripted baseline solved all 16 test seeds.
  - "The PPO agent never learned a functional factory. It learned to craft and place machines but not to connect them".
  - The authors call Easy Rocket an open problem.
  - Throughput: 1B steps takes about 8 min on an A100 and about 84 min on an RTX 3050 laptop GPU.
  - [arXiv HTML](https://arxiv.org/html/2610.05569v1)
- Factoriax calls FLE the only other benchmark combining embodiment and layout design, and says the real game is too slow for RL at native speed. It does not combine RL with solvers or planners. — [arXiv HTML](https://arxiv.org/html/2610.05569v1)

**Blueprint and layout generation by constraint solving [verified]**
- Patterson, Espasa, Chang, Hoffmann (St Andrews), "Towards Automatic Design of Factorio Blueprints", arXiv:2310.01505 (Oct 2023; venue not confirmed). — [arXiv HTML](https://arxiv.org/html/2310.01505)
  - Problem: given a w×h rectangle, input sources and rates, and one output, place assemblers, inserters and belts to maximise production rate and minimise cost.
  - Method: a unified CP model blew up, so the problem was decomposed into three stages: recipes, then bin-packing, then layout. The authors call this "Benders-like".
  - Tooling: Essence Prime with Savile Row, compiled to various backend solvers.
  - Results: blueprints of about 100 tiles in several minutes, with runtimes "increase rapidly" beyond that.
  - Limitations: the layout stage ignores flow rates (starvation is not modelled), there are no power poles or underground belts, and there is one item type per tile.
- **Cited earlier work** (via Patterson et al.):
  - Leue (2021, TU Darmstadt MSc) verified belt balancers with Petri nets and LTL.
  - Duhan et al. (2019, Purdue undergraduate conference) studied "factory optimisation using deep RL". **[unverified: not located directly]**
  - [arXiv HTML](https://arxiv.org/html/2310.01505)
- Reid, Miralavy, Kelly, Banzhaf, Gondro, "The Factory Must Grow: Automation in Factorio", arXiv:2102.04871 (GECCO 2021 companion). — [arXiv abs](https://arxiv.org/abs/2102.04871); [Patterson et al.](https://arxiv.org/html/2310.01505)
  - Defines a "logistic transport belt problem" (belt routing between two points, within areas up to about 12×12).
  - Formulates it as an integer program.
  - Benchmarks Simulated Annealing, a fast Genetic Programming variant and Evolutionary RL.
  - Provides a language-agnostic interface to Factorio.

**Belt-balancer synthesis with SAT [verified]**
- Factorio-SAT (R_O_C_K_E_T): encodes balancer layout rules as clauses, such as "Belts don't intersect" and "Colour along a belt is consistent". A SAT solver returns a layout or proves none exists at that size, and the tool then grows the size. Difficulty grows exponentially with splitter count. The README claims results within 1 tile of optimal and admits there is no proof that the encoding matches Factorio's rules. — [GitHub (ignaloidas mirror/fork)](https://github.com/ignaloidas/Factorio-SAT); [R-O-C-K-E-T repo mirror](https://github-redirect.dependabot.com/R-O-C-K-E-T/Factorio-SAT)
- Community impact: the tool found a 16-16 balancer one tile shorter than the previous best, and several entries in the community "balancer book" were replaced. — [Factorio forum](https://forums.factorio.com/viewtopic.php?p=566873); [Reddit thread (mirror)](https://reddit.birdcat.cafe/r/factorio/comments/u7zv6d/balancer_book_update_spring_2022/i5j2dsc/?context=3)
- VeriFactory (Rust, z3): verifies belt-balance and equal-drain properties of a blueprint in under 1 s; early-stage. — [GitHub](https://github.com/alegnani/verifactory)

**LP production planning in community tools [unverified: from prior knowledge, not fetched this session]**
- YAFC ("Yet Another Factorio Calculator") solves production chains, including byproducts and loops, as a linear program using Google OR-Tools. — [GitHub (shpaass/yafc-ce)](https://github.com/shpaass/yafc-ce)
- Kirk McDonald's Factorio calculator uses a simplex solver for recipes with byproducts, such as oil processing. — [kirkmcdonald.github.io](https://kirkmcdonald.github.io/)
- The Factory Planner mod offers a "matrix solver" for byproducts. — [mods.factorio.com](https://mods.factorio.com/mod/factoryplanner)
- These confirm that LP is the standard, solved approach to ratio planning; nobody "learns" ratios.

### Inferences
- FLE's failure taxonomy (overlapping placement, no room for connections, topology mistakes, greedy short-term goals) lines up with what this project gives to the oracle: CP-SAT drill placement, A* routing and LP ratios. That leaves the learner only the temporal/economic decision. FLE is therefore a strong motivating citation for the hybrid design.
- FLE's finding that only one model "consistently invests" in research is the closest published evidence that "invest now, unlock later" is hard for agents. It supports the saving-for-a-rich-distant-patch hypothesis.
- Factoriax is the closest RL analogue, and its main result (machines placed but never connected) is direct evidence that end-to-end RL over low-level placement fails even on 16×16. This argues for the project's macro-action and oracle decomposition. Factoriax is also a candidate baseline or environment to contrast against: flat MLP and PPO there, versus a convolutional Q-map and DQN here.
- FLE's PS formula (value-weighted net production) could be reused as the reward in the steady-state flow simulator, giving a defensible metric with a precedent.
- The Patterson CP result (about 100 tiles in minutes, intractable beyond) suggests the oracle should solve small, decomposed sub-problems (per-ore-patch drill placement, point-to-point routing) rather than a whole-base layout. This matches the project's decomposition.

### Gaps
- No 2025–2026 peer-reviewed venue for FLE could be confirmed. It may have appeared at NeurIPS 2025 (Datasets & Benchmarks or a workshop), but this was not verified.
- The v1 lab-play count conflicts between the abstract (eight tasks) and the body (24 tasks); the body figure is used above.
- The original R_O_C_K_E_T Factorio-SAT GitHub URL was seen only via mirrors. The canonical repo is presumably github.com/R-O-C-K-E-T/Factorio-SAT, which was not fetched.
- Duhan et al. (2019) deep-RL factory optimisation was not located, so its contents are unknown.
- I found no paper on RL that *generates Factorio blueprints*, and no paper combining RL or LLMs with SAT/CP/LP solvers inside Factorio.

---

## Q2. Other factory and automation games (Satisfactory, shapez, Opus Magnum/Zachtronics, Dyson Sphere Program, Oxygen Not Included, Captain of Industry, Mindustry)

### Takeaway
I found **no academic AI, RL or optimization papers** for Satisfactory, shapez/shapez.io, Opus Magnum, Dyson Sphere Program, Oxygen Not Included, Captain of Industry or **Mindustry**. Activity in these games is community tooling (LP production calculators, leaderboard-driven hand optimization). As far as these searches show, **Mindustry is untouched as an AI research platform**, which is a novelty point for the proposal.

### Cited Findings
- Targeted searches for RL agent papers on Opus Magnum, shapez, Satisfactory and Mindustry returned no relevant papers; results were unrelated RL topics. — [search result set, e.g. arXiv 2007.01498 (unrelated)](https://arxiv.org/pdf/2007.01498)
- A Mindustry AI/bot/Python environment search returned nothing Mindustry-specific. The closest analogues were game-bridging frameworks for other games:
  - MalmoEnv: a gym-like Python environment for Java Minecraft without native code.
  - python-sc2 for StarCraft II.
  - [MalmoEnv / Malmo](https://awesome.ecosyste.ms/projects/github.com%2Fmicrosoft%2Fmalmo); [python-sc2](https://awesome.ecosyste.ms/projects/github.com%2Fburnysc2%2Fpython-sc2)
- Opus Magnum (Zachtronics) has an active optimization community but no published solver or program-synthesis tool was found:
  - Leaderboards on cost, cycles and area.
  - Community formalisms for cost optimization.
  - Annual tournaments.
  - Blog essays tying instruction minimization to Kolmogorov complexity.
  - [biggieblog: Optimizing Cost](https://biggieblog.com/?p=1272); [biggieblog: Optimizing Instructions](https://biggieblog.com/?p=336); [Wikipedia](https://en.wikipedia.org/wiki/Opus_Magnum)
- Satisfactory has community production planners that solve recipe/alternate-recipe selection as an LP. **[unverified: from prior knowledge, e.g. Satisfactory Tools production planner]** — [satisfactorytools.com](https://www.satisfactorytools.com/)
- Mindustry is open-source (Java, by Anuken), which makes a faithful environment or simulator feasible. **[unverified: from prior knowledge]** — [GitHub Anuken/Mindustry](https://github.com/Anuken/Mindustry)
- shapez.io's original source is open on GitHub. **[unverified: from prior knowledge]** — [GitHub tobspr/shapez.io](https://github.com/tobspr-games/shapez.io)

### Inferences
- The absence of prior Mindustry AI work means the proposal can claim the *first RL/optimization study on Mindustry* (hedged: "to our knowledge"). Because the project uses a simplified flow simulator rather than the game, the claim should be "Mindustry-inspired environment".
- The ubiquity of LP calculators in Satisfactory and Factorio communities justifies treating LP production planning as a solved oracle rather than a learning target.

### Gaps
- Dyson Sphere Program, Oxygen Not Included, Captain of Industry and Anno: no papers found; dedicated searches were not run for each because of the tool budget. Absence is likely but not certain.
- No Mindustry modding/scripting API was checked for an RL bridge (for example a Mindustry Java plugin or Python bridge).

---

## Q3. Crafting and tech-tree games (Crafter, Craftax, Minecraft: MineRL, VPT, DreamerV3, MineDojo, Voyager), and what they say about long-horizon resource and tech-tree planning

### Takeaway
Crafting benchmarks consistently show that **deep tech-tree progression (diamonds; Craftax's harder tiers) is the bottleneck for RL**. Even billions of steps give marginal gains on full Craftax. The successes come from one of three routes:
- world models (DreamerV3 collecting diamonds from scratch);
- large human priors (VPT);
- **LLM planners with explicit skill or code libraries and tech-tree decomposition** (Voyager, DEPS, Plan4MC, GITM).

This supports giving the learner *macro-actions* ("develop region X", "build line Y") instead of primitive actions, and treating "invest now to unlock later" as the core difficulty.

### Cited Findings
- **Craftax** (Matthews et al., ICML 2024), arXiv:2402.16801. — [arXiv](https://arxiv.org/abs/2402.16801); [project page](https://craftaxenv.github.io)
  - A JAX reimplementation of Crafter (Craftax-Classic), plus full Craftax with 65 achievements across 4 difficulty tiers.
  - Craftax-Classic is solved to within 90% of max return by simple PPO at 1B steps; all achievements except diamond and eat-plant are reliable.
  - On full Craftax, PPO and PPO-RNN beat ICM, E3B and RND, but even 10B interactions bring only marginal improvement. The authors attribute this to deep exploration, long-term planning and memory.
- **Crafter** (Hafner, ICLR 2022), arXiv:2109.06780. — [arXiv](https://arxiv.org/abs/2109.06780)
  - A 2D Minecraft-like world with 22 achievements forming a tech tree (wood → stone → iron → diamond), a 1M-step budget and a score equal to the geometric mean of achievement success rates.
  - Reported scores: human experts about 50.5%, DreamerV2 about 10%, PPO about 4.6%.
  - **[unverified: from prior knowledge; numbers need checking]**
- **SPRING** (Wu et al., NeurIPS 2023), arXiv:2305.15486: GPT-4 reads the Crafter paper's LaTeX source and reasons over a question DAG, outperforming RL baselines on Crafter without training. — [arXiv](https://arxiv.org/abs/2305.15486) **[unverified: from prior knowledge]**
- **BALROG** (Paglieri et al., 2024), arXiv:2411.13543: an LLM/VLM agent benchmark including Crafter, BabyAI, NetHack and others. It reports weak long-horizon and spatial/vision-based decision making. — [arXiv](https://arxiv.org/abs/2411.13543) **[unverified: from prior knowledge]**
- **MineRL** (Guss et al., 2019), arXiv:1907.13440: human demonstration data and the ObtainDiamond task. In the 2019 competition, no submitted agent obtained a diamond. — [arXiv](https://arxiv.org/abs/1907.13440) **[unverified: from prior knowledge]**
- **VPT** (Baker et al., OpenAI, NeurIPS 2022), arXiv:2206.11795: an inverse-dynamics model labels about 70k hours of unlabeled gameplay video for behaviour-cloning pretraining. With RL fine-tuning the agent crafts a diamond pickaxe, a sequence of roughly 24k actions (about 20 min of human play). — [arXiv](https://arxiv.org/abs/2206.11795) **[unverified: from prior knowledge]**
- **DreamerV3** (Hafner et al.), arXiv:2301.04104, later Nature 2025: reported as the first algorithm to collect diamonds in Minecraft from scratch without human data or curricula, using a learned world model and fixed hyperparameters. — [arXiv](https://arxiv.org/abs/2301.04104) **[unverified: from prior knowledge]**
- **MineDojo** (Fan et al., NeurIPS 2022 Datasets & Benchmarks), arXiv:2206.08853: thousands of open-ended tasks plus an internet-scale knowledge base (YouTube, wiki, Reddit) and the MineCLIP learned reward. — [arXiv](https://arxiv.org/abs/2206.08853) **[unverified: from prior knowledge]**
- **Voyager** (Wang et al., 2023), arXiv:2305.16291. — [arXiv](https://arxiv.org/abs/2305.16291) **[unverified: from prior knowledge]**
  - A GPT-4 agent with three parts: an automatic curriculum, a growing *skill library of executable code*, and iterative prompting with environment feedback and self-verification.
  - Reports about 3.3× more unique items and tech-tree milestones unlocked up to about 15× faster than prior LLM-agent baselines.
- **Plan4MC** (arXiv:2303.16563), **DEPS** (arXiv:2302.01560) and **GITM / Ghost in the Minecraft** (arXiv:2305.17144): LLM- or graph-based high-level planners that decompose the tech tree into sub-goals or skill graphs and hand execution to learned or scripted low-level skills. — [Plan4MC](https://arxiv.org/abs/2303.16563); [DEPS](https://arxiv.org/abs/2302.01560); [GITM](https://arxiv.org/abs/2305.17144) **[unverified: from prior knowledge]**

### Inferences
- These benchmarks reward *unlocking* (achievements, milestones), not *throughput under a budget over time*. None models the economic question this project asks: wait and save versus spend now, given spatially distributed resources of varying richness and distance. This is a clear gap the project can name.
- The Minecraft LLM-agent successes all rely on hierarchical decomposition (a planner picks sub-goals, and skills or code execute them). This is architecturally parallel to "DQN picks a region or line; the oracle builds it". The difference is that here the high-level policy is learned by RL and the low level is an exact optimizer rather than learned skills.
- Craftax's marginal gains at 10B steps suggest a primitive-action Mindustry agent would be hopeless at student-project scale. The macro-action abstraction plus a fast steady-state simulator is the practical route.

### Gaps
- None of the Q3 numbers were re-fetched this session, beyond Craftax, which was verified via search snippets of the arXiv/project pages. The report writer should treat Crafter, VPT, Voyager and DreamerV3 figures as needing a spot-check.
- I found no crafting benchmark with an explicit resource budget, time discounting of investments, or spatially distributed resource quality.

---

## Q4. City builders and management sims (SimCity/Micropolis, city-layout RL, OpenTTD, Anno)

### Takeaway
The closest spatial-RL precedent is **Earle (2020), "Using Fractal Neural Networks to Play SimCity 1 and Conway's Game of Life at Variable Scales"** (gym-city). It uses fully convolutional, weight-shared fractal networks that act on every tile of a Micropolis map and generalize to larger maps. This is a direct precedent for a per-tile spatial Q-map. **Zheng et al. (Nature Computational Science 2023)** show GNN-based RL beating human planners on urban land-use and road layout. OpenTTD AI work is classical search (A*), not RL, and I found nothing for Anno.

### Cited Findings
- **Earle 2020**, arXiv:2002.03896, AIIDE 2019 workshop paper. Repo: github.com/smearle/gym-city. — [arXiv abs](https://arxiv.org/abs/2002.03896); [GitHub gym-city](https://www.github.com/smearle/gym-city)
  - Builds RL gym environments for Micropolis (open-source SimCity 1) and a 1-player Game of Life at variable map sizes.
  - Networks use recursive (fractal) weight-shared structure, truncated at different depths depending on board size.
  - Agents are rewarded for population and tested on generalization to larger maps than those seen in training.
  - Secondary summaries say the agents learned to place power plants, cluster zones and route roads to avoid traffic. **[unverified against paper text]**
- **PCGRL** (Khalifa, Bontrager, Earle, Togelius, AIIDE 2020), arXiv:2001.09212: frames 2D level/layout generation as an MDP. It compares "narrow", "turtle" and "wide" (choose any tile, which amounts to a full-map action map) action representations. This is a reference for designing tile-grid action spaces. — [arXiv](https://arxiv.org/abs/2001.09212) **[unverified: from prior knowledge]**
- **Zheng, Lin, Zhao, Wu, Jin, Li**, "Spatial planning of urban communities via deep reinforcement learning", *Nature Computational Science* 3:748–762 (Sep 2023), DOI 10.1038/s43588-023-00503-5. — [Nature PDF](https://www.nature.com/articles/s43588-023-00503-5.pdf); [code mirror](https://git.tdem.in/tsinghua-fib-lab/DRL-urban-planning); [Tsinghua news](https://www.tsinghua.edu.cn/en/info/1245/12437.htm)
  - Represents a community as a contiguity graph and plans land use and roads sequentially with a GNN policy and value network.
  - Reports outperforming human-expert plans on objective metrics, and describes a human–AI collaborative workflow.
  - Code is at tsinghua-fib-lab/DRL-urban-planning.
- **OpenTTD**:
  - trAIns (Rios & Chaimowicz, SBGames 2009) is a railway-building AI using adapted A*, with no learning. — [secondary copy (Scribd)](https://www.scribd.com/document/230652601/Artificial-Inteligence)
  - The DTU MSc thesis "Artificial Intelligence for the OpenTTD Game" covers economic strategy for a custom agent and is not RL. — [DTU](https://www2.imm.dtu.dk/pubdb/pubs/6091-full.html)
  - A Czech thesis covers railway network planning for OpenTTD. — [NUSL record](https://invenio.nusl.cz/record/410797?ln=en)
  - OpenTTDLab (Charemza, Edinburgh 2024) is a Python framework for reproducible OpenTTD AI experiments, motivated by reproducibility problems in prior OpenTTD AI studies. — [Edinburgh Research Archive](https://era.ed.ac.uk/items/0cc0327f-e94d-4021-b9be-9e579d4d848a/full)
- **Facility layout RL** (industrial, non-game), as adjacent evidence that RL is being tried for layout:
  - "Facility Layout Generation Using Hierarchical RL" (SciTePress 2025). — [PDF](https://www.scitepress.org/Papers/2025/130982/130982.pdf)
  - "Towards Automatic Facility Layout Design Using RL" (FedCSIS 2022, Annals CSIS vol. 32). — [PDF](https://annals-csis.org/Volume_32/drp/pdf/25.pdf)
  - "An implementation of a RL based algorithm for factory layout planning" (Manufacturing Letters 2021). — [ScienceDirect](https://www.sciencedirect.com/science/article/pii/S2213846321000651)
  - Details were not read this session.

### Inferences
- Earle's fully convolutional, scale-generalizing tile policy is the most direct architectural precedent for the "fully convolutional spatial Q-map" and should be cited as such. A natural experiment to borrow is training on small maps and testing on larger ones.
- OpenTTD's tradition of A*-based route builders mirrors the project's A* conveyor routing. Classical search for routing is standard practice, not a shortcut.
- Neither Earle nor Zheng models a resource budget over time with the option to wait. Their RL places items each step to maximize population or planning metrics, and the "save for later" decision is absent.

### Gaps
- Anno: no AI/RL research found; no dedicated search was run.
- I did not check whether Earle's agents used a per-tile Q/advantage map (DQN-style) or an actor-critic with a spatial action distribution. The paper should be checked; I believe A2C/PPO was used. **[unverified]**
- I found no RL paper on OpenTTD.

---

## Q5. Cross-cutting: is spatial layout hard for learned agents, and what about combining learning with planners/solvers?

### Takeaway
The evidence across games is consistent:
- **learned agents (LLM or RL) fail most at low-level spatial layout and connection**: FLE's spatial-reasoning failures, and Factoriax's PPO placing machines but never connecting them;
- **exact solvers handle small layout sub-problems well but scale poorly**: SAT balancers grow exponentially, and CP blueprints top out at about 100 tiles;
- **successful long-horizon agents use hierarchy**, with a planner choosing sub-goals and skills or code executing them (Voyager, Plan4MC, DEPS, GITM).

No surveyed factory-game work puts RL on top of an exact layout optimizer. That is the precise niche of this project.

### Cited Findings
- LLM agents in Factorio "lack spatial reasoning", place entities overlapping or without room for connections, and don't check whole-structure topology. — [FLE arXiv HTML](https://arxiv.org/html/2503.09617v1)
- Their errors are dominated by wrong reasoning about game state ("pragmatic"), about 97.7% for Claude Opus 4.1. — [FLE v0.3.0](https://jackhopkins.github.io/factorio-learning-environment/versions/0.3.0.html)
- RL (PPO, flat MLP) in a Factorio-style grid "never learned a functional factory … learned to craft and place machines but not to connect them". — [Factoriax](https://arxiv.org/html/2610.05569v1)
- CP-based Factorio blueprint synthesis needed decomposition (recipes → bin-packing → layout) to be tractable and handles about 100 tiles in minutes. — [Patterson et al.](https://arxiv.org/html/2310.01505)
- SAT balancer synthesis gives near-optimal designs, but cost grows exponentially with splitter count. — [Factorio-SAT](https://github.com/ignaloidas/Factorio-SAT)
- Belt routing has been posed as an integer program and attacked with SA, GP and evolutionary RL. — [Reid et al.](https://arxiv.org/abs/2102.04871)
- Adjacent evidence from chip macro placement: Google's RL placement (Mirhoseini et al., Nature 2021) was challenged by Cheng et al. (2023, arXiv:2302.11014), who found classical simulated annealing and commercial tools competitive or better. This is a cautionary precedent for pure-RL spatial placement versus optimization. — [Mirhoseini et al. Nature 2021](https://www.nature.com/articles/s41586-021-03544-w); [Cheng et al. arXiv:2302.11014](https://arxiv.org/abs/2302.11014) **[unverified: from prior knowledge]**
- Hierarchical LLM-planner and skill-executor designs reach deep tech-tree goals in Minecraft. — [Voyager](https://arxiv.org/abs/2305.16291); [Plan4MC](https://arxiv.org/abs/2303.16563); [DEPS](https://arxiv.org/abs/2302.01560) **[unverified: from prior knowledge]**
- GNN-based RL with a value network to prune actions beats human planners on urban spatial planning, but only after reformulating the space as a graph to shrink the action space. — [Zheng et al. 2023](https://www.nature.com/articles/s43588-023-00503-5.pdf)

### Inferences
- **Gap statement for the proposal:** prior factory-game work does one of three things. It (a) evaluates LLMs doing everything end-to-end (FLE), (b) trains RL end-to-end on primitive actions (Factoriax), or (c) solves isolated layout sub-problems exactly, with no temporal or economic decision-making (Factorio-SAT, Patterson CP, Reid IP). None (i) learns the *when/where to invest* policy under a budget while (ii) delegating layout to exact optimizers. This project sits there.
- **Gap on the key hypothesis:** no surveyed work measures whether agents learn to *defer* spending to reach a better, more distant resource. FLE observes short-sightedness qualitatively. Craftax and Crafter measure unlocks, not budgeted timing. An explicit "save for distant rich patch" scenario with an analytic optimum, computable because the simulator is steady-state, would be a novel evaluation.
- Design implications supported by the literature:
  - Use macro-actions with an oracle, as Craftax and Factoriax show primitive-action RL is too slow.
  - Use a fully convolutional per-tile action map, following Earle's precedent and the PCGRL "wide" representation.
  - Use a value-weighted production reward, following FLE's PS precedent.
  - Train on small maps and test on large ones for generalization, following Earle.
  - Compare against a greedy or myopic baseline, motivated by FLE's short-sighted agents, and an LLM-as-planner baseline, motivated by FLE and Voyager.
- **Risk to flag:** with an exact oracle and steady-state simulator, a strong non-learning baseline (greedy by ROI, or MILP over a short horizon) may match DQN. The chip-placement controversy shows reviewers will expect that comparison.

### Gaps
- I found no published Factorio or factory-game work that explicitly combines RL with solvers; the absence is inferred from FLE's related work, Factoriax's related work and the Patterson citations.
- I did not survey general "RL + combinatorial optimization" or "learning to invest" (capacity expansion) literature outside games; that belongs to adjacent research tracks.
- The Minecraft hierarchical-agent claims and the chip-placement debate were not re-verified this session.
