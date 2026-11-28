# Learned investment timing over exact factory builders

**Bottom line:** No peer-reviewed or arXiv paper applies RL or optimization to Mindustry. The field consists of a dozen hobby repositories, and none of their learned agents beats random. The single closest existing work is **yamakajump/mindustry-ai together with its companion mindustry-forge**. Its tile-level PPO agent failed (−9.52 vs −9.25 for masked random, 0/12 held-out worlds solved). In response, its authors adopted almost the same decomposition this project proposes: "search for the structures, learn where to put them" (Decision 15). The project therefore cannot claim the high-level/low-level split as new. Its defensible novelty is narrower and more concrete:

- an *exact, instance-adaptive* optimization oracle (CP-SAT drill set-packing with budget, LP production planning, A*/multi-commodity-flow routing) instead of a GA-discovered template stamped in place;
- an explicit resource budget with a "wait" action, formulated as a semi-MDP;
- a value-based fully convolutional Q-map with a global-pooled wait Q, for which no DQN precedent was found;
- game-feature-grounded tile embeddings tested zero-shot on held-out ores;
- a steady-state simulator in which the optimal investment schedule can be computed, so a learned policy's optimality gap can be measured.

Across factory games (Factorio Learning Environment, Factoriax), learned agents fail at *connecting* structures, not at choosing what to build. Build-order and solver-hybrid research shows that learned high-level selection typically beats heuristics by modest margins (about 1.5–2× in Learning to Delegate). The proposal's main risk is therefore a strong greedy or payback-time baseline, not the learning machinery itself.

## Mindustry has a dozen hobby agents, no papers, and one near-twin

### The academic record is empty; the GitHub record is a graveyard of failed tile-level RL

An arXiv full-text query for "mindustry" returns zero entries ([arXiv API](http://export.arxiv.org/api/query?search_query=all:mindustry)), and Semantic Scholar returns none ([Semantic Scholar API](https://api.semanticscholar.org/graph/v1/paper/search?query=mindustry)). OpenAlex's 159 hits are OCR splits of "industry", with one exception: a 2026 OSF pre-registration whose content is not visible ([OpenAlex](https://api.openalex.org/works?search=mindustry); [OSF](https://doi.org/10.17605/osf.io/bxh4a)). The proposal can safely say "to our knowledge, as of November 2026, no published academic work applies RL or optimization to Mindustry". That claim is **unverified for Google Scholar and non-English thesis repositories (CNKI, Russian, Turkish)**, which were not searched.

Every RL attempt is a 2023–2026 hobby or student repository:

- **RaptorNava/ReinforcementLearning_MindustryMod** is architecturally the second-closest. It has its own pure-Python simulator: 256×256 maps, 2×2 drills at 0.09 copper/s per tile, delivery only through an unbroken drill-to-core chain, and a claimed 500–2,000+ episodes/hour against about 20/hour in the real game. It uses tile-level PPO-LSTM with heavy reward shaping, records instability (val_loss above 900), and reports no result against a baseline ([GitHub](https://github.com/RaptorNava/ReinforcementLearning_MindustryMod)).
- **AnotherCreatorAnonymous/Mindustry_IA** shares only the keyword "DQN". It runs stable-baselines3 `DQN("MlpPolicy")` on a drone-navigates-to-ore task, which has nothing to do with layout ([Entrenar_Agente.py](https://github.com/AnotherCreatorAnonymous/Mindustry_IA/blob/HEAD/Agente/Entrenar_Agente.py)).
- The remaining agents are LLM/MCP bridges, mostly built for combat or for writing mlog. Examples are Mindustry-MCP, mindustry-lab and mindustry-ai-arena ([mindustry-lab](https://github.com/time-to-think/mindustry-lab); [mindustry-ai-arena](https://github.com/rt334/mindustry-ai-arena)).
- The game's own AI (`BaseBuilderAI`, `BaseRegistry`) is rule-based. It stamps schematic "parts" indexed by ore type onto matching ore tiles ([BaseRegistry.java](https://github.com/Anuken/Mindustry/blob/master/core/src/mindustry/ai/BaseRegistry.java)). This is itself a primitive "stamp a template where the ore is" design.

### yamakajump/mindustry-ai documents exactly why tile-level RL fails

The mindustry-ai project is a JVM plugin in the headless server, bridged to a Python Gymnasium environment, pinned to v159.7. It uses a factored, engine-masked action head and 14 spatial observation channels. It trains on 147 procedurally generated Serpulo sectors and holds one fifth out for evaluation ([README](https://github.com/yamakajump/mindustry-ai)). Its PPO-style agent "Beta" trained for about 1.3M steps over 406 generations. On held-out worlds it scored **−9.52 reward with 0.0 machine-delivered ore and 0/12 solved, against −9.25 / 0.0 / 0/12 for masked random**. The authors' summary: "It does not clear the random floor" ([README](https://github.com/yamakajump/mindustry-ai)).

The diagnosis is the most useful sentence in the Mindustry literature for this proposal. Across 177 archived episodes the agent placed 4,481 drills and 5,719 conveyors, yet only **one** episode ever connected drill to core. The authors estimate 0.002 expected complete lines per episode, because "a ten-tile conveyor line is one chance in a million on rotations alone" ([Decision 15](https://github.com/yamakajump/mindustry-ai/blob/HEAD/docs/decisions/0015-search-for-structures-learn-where-to-put-them.md)).

Their Decision 15 (24 Aug 2026) splits the work in two:

- **Discovery by search.** A GA in mindustry-forge evolves layouts scored in the real game. A "parts" genome (whole drills and lines) delivered 30 ore with 17/40 individuals delivering; a "cells" genome delivered 0.
- **A learned policy for the decision** of "which world, which patch, when to expand, when to defend".

The discovered structure becomes a single `stamp` action. Stamped at random tiles it delivers **0**; stamped on ore it delivers **about 195**. The authors read this as "the value is in the decision" ([README](https://github.com/yamakajump/mindustry-ai)). As of 11 Nov 2026, **no result shows the stamp-based learned policy beating random**; the roadmap still lists Beta as not clearing the random floor. The **GA code in mindustry-forge was not read and may no longer be public (unverified)**. The public forge repository is now mainly a schematic analyser ([mindustry-forge](https://github.com/yamakajump/mindustry-forge)).

### Drill-placement optimization already exists, so the ILP oracle is an extension, not an invention

**BryceStansfield/Mindustry-Optimizer (2020)** is a genuine MILP in OR-Tools/CBC. It has binary 2×2-drill variables, per-direction belt variables, flow conservation and overlap constraints, and the objective "maximize flow leaving the square". It is undocumented, with no README, and was tested only on small/medium/big ore squares ([optimizer.py](https://github.com/BryceStansfield/Mindustry-Optimizer/blob/HEAD/optimizer.py)). Two other tools are heuristic:

- chunkily/mindustry-packing states the NP-hard drill-packing problem explicitly ([GitHub](https://github.com/chunkily/mindustry-packing)).
- vai-tv/mindustry-drill-algorithm uses greedy placement plus heap-based conveyor paths ([main.py](https://github.com/vai-tv/mindustry-drill-algorithm/blob/HEAD/main.py)).

The popular in-game mod **Pointifix/AutoDrill** (75 stars) fills a patch with drills and bridges. Its search is ordered by mining rate and has an early-termination "Optimization Quality" knob ([README](https://github.com/Pointifix/AutoDrill)). **Its source was not read, so its exact algorithm is unverified.** AutoDrill-style greedy is the natural baseline to compare the CP-SAT oracle against. Ratio and rate calculators exist (MaxRateCalculator; mindustry-forge's max-flow analyser), and 00000star/mindustry-schematic-maker generates ratio-balanced factory schematics from text prompts ([GitHub](https://github.com/00000star/mindustry-schematic-maker)). Nothing found combines placement optimization with region selection or with time-budgeted production planning.

### Verified game constants: pin v160.7, because conveyor speed changed three times

All values below were read from Anuken/Mindustry source at master commit `1a22b880` (4 Nov 2026), checked against tag v160.7 where noted, with 60 ticks = 1 s ([Blocks.java](https://github.com/Anuken/Mindustry/blob/1a22b880576d2f8f97550280f76bfdd0d0069543/core/src/mindustry/content/Blocks.java); [Drill.java](https://github.com/Anuken/Mindustry/blob/master/core/src/mindustry/world/blocks/production/Drill.java)). Drill output is **60·n_ore / (drillTime + 50·hardness) items/s**, where n_ore is the number of dominant-ore tiles under the drill. An ore is minable iff hardness ≤ drill tier. Hardness values are copper 1, lead 1, coal 2, titanium 3, thorium 4, and sand/scrap 0 ([Items.java](https://github.com/Anuken/Mindustry/blob/master/core/src/mindustry/content/Items.java)).

| Block | Cost | Key constants | Derived steady-state rate |
|---|---|---|---|
| Mechanical drill (2×2, tier 2) | Cu 12 | drillTime 600 | Cu/Pb 0.369/s, coal 0.343/s, sand 0.400/s; titanium not minable |
| Pneumatic drill (2×2, tier 3) | Cu 18, graphite 10 | drillTime 400 | Cu/Pb 0.533/s, coal 0.480/s, Ti 0.436/s |
| Water boost | water 3/s (mech), 3.5/s (pneu) | liquidBoostIntensity 1.6 | ×2.56 output (**derived from code and in-game stat, not measured**) |
| Basic conveyor | Cu 1 | displayedSpeed 5/s (v160.7), 6.5/s (v159.7), 4.2/s (v146) | 1 conveyor ≈ 13.5 full mech Cu drills at 5/s |
| Titanium conveyor | Cu 1, Pb 1, Ti 1 | displayedSpeed 10/s | — |
| Bridge conveyor | Pb 6, Cu 6 | range 4 | — |
| Graphite press (2×2) | Cu 75, Pb 30 | 2 coal → 1 graphite / 90 ticks, **no power** | 1.333 coal/s in, 0.667 graphite/s out |
| Silicon smelter (2×2) | Cu 30, Pb 25 | coal + 2 sand → 1 Si / 40 ticks, 0.5 power/tick | 1.5 coal/s + 3 sand/s → 1.5 Si/s, 30 power/s |
| Combustion generator | Cu 25, Pb 15 | 1 power/tick, burns 0.5 flammable items/s | powers 2 smelters |

**Three caveats.** First, physical conveyor throughput (speed/itemSpace·60 ≈ 5.25/s at v160.7) does not exactly match `displayedSpeed`, and real delivered throughput was **not measured**. Use `displayedSpeed` as the LP capacity and state the version ([v160.7 Blocks.java](https://github.com/Anuken/Mindustry/blob/v160.7/core/src/mindustry/content/Blocks.java); [v159.7](https://github.com/Anuken/Mindustry/blob/v159.7/core/src/mindustry/content/Blocks.java)). Second, block build *time* was not extracted. Third, the official wiki was not cross-checked; source code was treated as authoritative. One modelling consequence: the graphite press needs no power, so a "coal → graphite → pneumatic drill upgrade" line is the cleanest first production line. The silicon smelter drags in power generation.

Maps can be generated faithfully in numpy. Serpulo ore placement uses two thresholded simplex-noise fields per ore. Copper and lead are always present; coal, titanium and thorium appear depending on latitude/noise thresholds; scrap appears with a 25% chance ([SerpuloPlanetGenerator.java L502–547](https://github.com/Anuken/Mindustry/blob/1a22b880576d2f8f97550280f76bfdd0d0069543/core/src/mindustry/maps/planet/SerpuloPlanetGenerator.java#L502-L547)). The editor's `OreFilter` defaults are scale 23, threshold 0.81, 2 octaves ([OreFilter.java](https://github.com/Anuken/Mindustry/blob/master/core/src/mindustry/maps/filters/OreFilter.java)). No Python `.msav` reader was found.

**Gap filled:** no Mindustry work, academic or hobby, (a) uses exact optimization as the builder, (b) plans multi-stage production lines, (c) models a budget and a wait decision, or (d) has a learned agent with a positive result.

## Factory-game agents fail at connecting things, not at choosing them

The **Factorio Learning Environment** (Hopkins, Bakler & Khan, arXiv 2503.09617; NeurIPS 2025 Datasets & Benchmarks) is the reference benchmark. LLM agents write Python against a Factorio API ([arXiv HTML](https://arxiv.org/html/2503.09617v1); [NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2025/hash/75f3a62e55187bc3e5e5961fa2a46bcf-Abstract-Datasets_and_Benchmarks_Track.html)). In v1, lab-play success ranged from **21.9% (Claude 3.5 Sonnet) down to 5.2% (GPT-4o-mini)**. In open-play, Claude's median Production Score was 293,206. The authors conclude agents "lack spatial reasoning": they place entities on top of each other with no room for connections, and fall into loops repeating the same failed fix.

Two findings map directly onto this project. First, agents "often set short-sighted objectives"; Gemini-2 hand-crafted more than 300 wooden chests over 100 steps. Only Claude "consistently invests resources into researching new technologies", and its PS rose about 1.5× after it began deploying electric drills ([arXiv HTML](https://arxiv.org/html/2503.09617v1)). That is the closest published evidence that "invest now, unlock later" is hard for agents. Second, FLE's Production Score, PS = Σ V(i)·(P_i − C_i), is a precedent for a value-weighted throughput reward.

FLE v0.3.0 (models as of September 2025) improved results to **16/24 lab tasks for Claude Opus 4.1**. That figure comes from a third-party blog; the official page shows only a heatmap ([TSFM.ai](https://tsfm.ai/blog/factorio-learning-environment-agents-world-modeling); [FLE v0.3.0](https://jackhopkins.github.io/factorio-learning-environment/versions/0.3.0.html)). FLE still reports no RL training. Its `connect_entities` call hands belt routing to a built-in pathfinder, a detail that is **unverified at the code level**. An abstract-vs-body conflict (8 vs 24 lab tasks) exists in v1; use 24.

**Factoriax** (Beurskens, Tomilin & Simão, arXiv 2610.05569, 4 Oct 2026) is the closest RL analogue. It is a GPU-accelerated JAX Factorio-style grid simulator. PPO with a flat 2×256 MLP reached **17.7 ± 2.75 of 25 achievements** on the 16×16 "Easy Rocket" task and completed no runs, while a scripted baseline solved all 16 test seeds. In the authors' words: "The PPO agent never learned a functional factory. It learned to craft and place machines but not to connect them" ([arXiv HTML](https://arxiv.org/html/2610.05569v1)). The non-learned Factorio work solves isolated layout sub-problems exactly, with no temporal or economic decision:

- Patterson et al.'s CP blueprint generator needed a "Benders-like" decomposition and handles about 100 tiles in minutes ([arXiv 2310.01505](https://arxiv.org/html/2310.01505)).
- Reid et al. posed belt routing as an integer program and attacked it with SA, GP and evolutionary RL ([arXiv 2102.04871](https://arxiv.org/abs/2102.04871)).
- Factorio-SAT synthesizes belt balancers by SAT, with exponential growth in splitter count ([GitHub mirror](https://github.com/ignaloidas/Factorio-SAT)).
- Community calculators solve production ratios by LP (YAFC with OR-Tools, Kirk McDonald's simplex) ([YAFC](https://github.com/shpaass/yafc-ce)). The LP-calculator details are **unverified**.

Crafting and city-builder benchmarks add two lessons. Deep tech-tree progression is the RL bottleneck: on full Craftax, even 10B interactions bring only marginal gains ([Craftax](https://arxiv.org/abs/2402.16801)). The Minecraft successes (Voyager, Plan4MC, DEPS) all use hierarchical decomposition ([Voyager](https://arxiv.org/abs/2305.16291)), and **their numbers were not re-checked**. On the city-builder side, Earle's fractal fully convolutional agents for Micropolis/SimCity are the most direct precedent for a per-tile policy that transfers from 16×16 to 32×32 maps ([arXiv 2002.03896](https://arxiv.org/abs/2002.03896)). **Whether Earle used A2C/PPO and its quantitative results are unverified.** Zheng et al. beat human planners on urban layout with GNN-based RL, after reformulating the space as a graph to shrink the action space ([Nature Comp. Sci. 2023](https://www.nature.com/articles/s43588-023-00503-5.pdf)). No surveyed academic work exists for Satisfactory, shapez, Opus Magnum or Dyson Sphere Program; for several of these, absence is inferred from limited searches.

**Gap filled:** prior factory-game work either (a) has an LLM do everything end-to-end (FLE), (b) trains RL on primitive actions and fails to connect anything (Factoriax), or (c) solves layout sub-problems with no time or budget dimension (Patterson, Reid, Factorio-SAT). None learns *when and where to invest* while delegating layout to exact optimizers.

## Build-order research split strategy from execution fifteen years ago

StarCraft build-order work is the oldest precedent for "economic macro decisions over a simulated economy". **Churchill & Buro's BOSS** (AIIDE 2011) casts build order as scheduling to reach a target set in minimum time, under tech dependencies and resource income. It uses depth-first branch and bound over a simulator of build mechanics ([AAAI OJS](https://ojs.aaai.org/index.php/AIIDE/article/view/12435)). That is the right model for a *planning upper bound* on small Mindustry instances. Its 2019 continuous successor optimizes a strategic objective re-planned during play ([PDF](https://www.cs.mun.ca/~dchurchill/publications/pdf/cog19_buildorder.pdf)). **The recollection that its objective integrates value over a horizon, mirroring "items delivered by horizon", is unverified because the PDF could not be opened.** Other evolutionary and multi-objective work covers the same ground:

- Kuchem et al. evaluate builds bi-objectively on combat strength versus economic power ([Münster](https://www.wi.uni-muenster.de/publication/105438)).
- Blackford & Lamont's MOEA beat an expert scripted player ([AAAI OJS](https://ojs.aaai.org/index.php/AIIDE/article/view/12720)).
- Justesen & Risi's COEP evolves build orders online during play ([ITU](https://pure.itu.dk/en/publications/continual-online-evolutionary-planning-for-in-game-build-order-ad/)).

On the learning side, the shared pattern is a small discrete set of macro actions executed by scripted controllers:

- Justesen & Risi trained a macro network on 789,571 replay state-action pairs (top-1 error 54.6%). They conceded that hand-crafted strategies remained state of the art ([arXiv 1707.03743](https://arxiv.org/pdf/1707.03743)).
- **Pang et al.** (AAAI 2019) mined macro-actions from expert trajectories, shrinking the action space about tenfold. They reached **over 93% win rate against the level-7 built-in AI** ([arXiv 1809.09095](https://arxiv.org/abs/1809.09095v1)).
- **TStarBot1** runs RL over a flat set of macro actions with rule-based executors and beat built-in levels 1–10 ([arXiv 1809.07193](https://arxiv.org/pdf/1809.07193)). The claim that it "always beat" TStarBot2 comes from a **secondary report**.
- AlphaStar conditions on a build-order statistic z ([Nature](https://www.nature.com/articles/s41586-019-1724-z)). **The z and edit-distance pseudo-reward details come from secondary blogs.**
- Gym-μRTS identified action composition and invalid-action masking as the two essential ingredients for full-game DRL ([arXiv 2105.13807](https://arxiv.org/pdf/2105.13807)).

In 4X games, CivRealm found RL agents competent on "development" mini-games but not on the full game ([arXiv 2401.10568](https://arxiv.org/pdf/2401.10568.pdf)). That supports scoping this project to the no-combat economy.

The formal basis for "a DQN action is a temporally extended, oracle-executed option" is the options/semi-MDP framework ([Sutton, Precup & Singh 1999](https://people.cs.umass.edu/~barto/courses/cs687/Sutton-Precup-Singh-AIJ99.pdf)). Its Q-target is r_{t:t+τ} + γ^τ·max Q(s′,·). Spatial Action Maps used the same idea with a duration-scaled discount ([arXiv 2004.09141](https://arxiv.org/pdf/2004.09141)). Operations research frames each region or line as a lumpy, irreversible capacity addition ([Luss 1982](https://ideas.repec.org/a/inm/oropre/v30y1982i5p907-947.html); [Van Mieghem 2003](https://www.kellogg.northwestern.edu/faculty/vanmieghem/htm/pubs/CapacitySurvey_MSOM2003.pdf)). The honest caveat is that Mindustry is deterministic. The value of waiting comes from budget constraints and tech-gated better options, not from the uncertainty that drives real-options theory, so the proposal should avoid real-options language.

**Gap filled:** no paper was found that evaluates a learned "wait/save" action against an always-spend greedy rule with numbers. No paper found defines or tests a payback-time greedy rule for build orders or factories. The project can own that comparison, but it must then build that baseline carefully itself.

## Solver-in-the-loop RL wins modestly, and RL placement loses to optimizers

The closest ML-for-optimization analogues are "learn which sub-problem to hand to a solver" methods. **Learning to Delegate** (Li, Yan & Wu, NeurIPS 2021) trains a Transformer to choose which local cluster of routes to send to LKH-3. Learned selection gave a **1.5–2× speedup over heuristic or random sub-problem selection** ([arXiv 2107.04139](https://arxiv.org/abs/2107.04139)). **RL-guided LNS** (Wu et al., NeurIPS 2021) lets RL choose which variables SCIP re-optimizes, matching SCIP in 1/2–1/5 of the time and transferring from small to large instances ([arXiv 2111.03466](https://arxiv.org/abs/2111.03466)). Funk et al. report that structured MIP+RL beats unstructured end-to-end RL on 3D robot assembly, though with the hierarchy inverted: the MIP sits on top ([TU Darmstadt PDF](https://www.ias.informatik.tu-darmstadt.de/uploads/Team/NiklasFunk/GNN_meets_MILP_v1.pdf)). Clarke & Stellato warn that a bad upper-level choice can make the lower-level problem infeasible ([arXiv 2512.03547](https://arxiv.org/html/2512.03547v1)). That warning applies to an agent picking a region the oracle cannot connect, and argues for masking with cached oracle feasibility. Bengio, Lodi & Prouvost's taxonomy ([arXiv 1811.06128](https://arxiv.org/abs/1811.06128)) places this project in "ML alongside optimization". **That paper's details were not re-checked.**

The chip-placement literature is the cautionary tale reviewers will raise. Mirhoseini et al.'s RL macro placer ([Nature 2021](https://www.nature.com/articles/s41586-021-03544-w)) was challenged by **Cheng, Kahng et al.**, who found:

- simulated annealing beat Circuit Training on proxy cost in **6 of 9 cases** at roughly 20× less compute;
- commercial placers won on routed wirelength ([arXiv 2302.11014](https://arxiv.org/abs/2302.11014)).

Nature attached an editor's note and later replaced it with an authors' addendum. The authors' rebuttal argues the critics skipped pre-training and under-trained ([Retraction Watch](https://retractionwatch.com/?p=127920); [arXiv 2411.10053](https://arxiv.org/abs/2411.10053)), and whether that settles the dispute is itself contested. **WireMask-BBO** showed that a greedy decoder plus simple black-box optimization beats the RL placer MaskPlace in 8 minutes on average ([arXiv 2306.16844](https://arxiv.org/abs/2306.16844)). Facility-layout DRL papers rarely benchmark against strong metaheuristics or MIP ([Ikeda et al. ICAART 2023](https://www.scitepress.org/Papers/2023/116785/116785.pdf)). DQN global routing beats sequential A* only on small synthetic grids ([arXiv 1906.08809](https://arxiv.org/abs/1906.08809)).

The lesson is consistent and supports the design. Once a good non-learned optimizer exists, RL that places primitives one by one struggles to beat it per unit of compute. Putting drills under CP-SAT and conveyors under A*/MCF is the defensible split. The oracle's components rest on standard complexity results:

- set packing and knapsack are NP-complete ([Karp 1972](https://doi.org/10.1007/978-1-4684-2001-2_9));
- integral 2-commodity flow is NP-complete, while fractional MCF is an LP ([Even, Itai & Shamir 1976](https://doi.org/10.1137/0205048));
- A* and maze routing are classical ([Hart, Nilsson & Raphael 1968](https://doi.org/10.1109/TSSC.1968.300136)).

These hardness results justify caching oracle outputs per (region, budget) pair. **The DOIs for Nair 1987 and PathFinder were not resolved.**

**Gap filled:** Learning to Delegate and RL-LNS use solvers to *improve* an existing solution of a static problem. This project uses solvers to *construct* structures inside a sequential economy with budget and time. No paper was found that ablates "RL high-level + exact solver" against "end-to-end RL on primitives" on the same game task. The yamakajump result already supplies the end-to-end failure arm for Mindustry.

## Spatial Q-maps are well precedented; a DQN wait head beside one is not

**Spatial Action Maps** (Wu et al., RSS 2020) is the direct architectural precedent ([arXiv 2004.09141](https://arxiv.org/abs/2004.09141)). Its design:

- a Double DQN with a ResNet-18 fully convolutional network whose output Q-map is pixel-aligned with the overhead state;
- each pixel is a high-level "go and act here" action executed by a fixed primitive;
- gradients flow only through the selected pixel;
- discount γ = 0.99^(0.25·dist) for variable-duration actions.

It beat the same network with an 18-way fully connected head by roughly an order of magnitude: **9.91 vs 1.38 objects in SmallEmpty and 18.29 vs 1.20 in LargeColumns** ([arXiv PDF](https://arxiv.org/pdf/2004.09141)). VPG's pixel-wise push and grasp Q-maps, with a joint argmax across both maps, show how to compare Q-values across action types ([project page](https://vpg.cs.princeton.edu)). SC2LE's FullyConv agent uses resolution-preserving convolutions, a 1×1-conv spatial head and fully connected non-spatial heads, and masks and renormalizes unavailable actions ([ar5iv](https://ar5iv.labs.arxiv.org/html/1708.04782)). It is a policy-gradient agent, and its flattened FC head is tied to one map size.

The precedent for "spatial map + one non-spatial action" is Go. **KataGo** produces the pass logit from "a fully connected linear layer from the globally pooled values". It pools with mean, max and a size-scaled mean so weights "work across multiple board sizes", and trains on board sizes from 9×9 to 19×19 ([ar5iv](https://ar5iv.labs.arxiv.org/html/1902.10565)). The project's wait head should copy this design. Size generalization is supported by per-cell outputs (GridNet, Gym-μRTS, Earle) and global-pooling agents (Griddly's GAP agent). The evidence is mixed, though. Lemos et al. found a multi-size generalist underperformed size-specialists on 2 of 3 μRTS maps (−36.5 points on 16×16) ([Lancaster eprint](https://eprints.lancs.ac.uk/223614/1/ENTCOM_Scale_invariant_Reinforcement_learning.pdf)). Earle built a minigame that local strategies cannot solve at scale ([arXiv 2002.03896](https://arxiv.org/abs/2002.03896)). Distance-to-core input channels, as in Spatial Action Maps, are the cheap fix for receptive-field limits.

On masking:

- Huang & Ontañón prove masked policy gradients are valid, and show masking matters more as the invalid fraction grows while penalty-based alternatives fail ([arXiv 2006.14171](https://arxiv.org/abs/2006.14171)).
- The often-quoted Gym-μRTS figure of **82% vs 0% win rate with versus without masking comes from a secondary source (arXiv 2402.08112) and is unverified** in the original.
- Action elimination (Zahavy et al.) is the learned alternative ([arXiv 1809.02121](https://arxiv.org/abs/1809.02121)).
- Wolpertinger and action branching are unnecessary when an FCN scores every tile in one forward pass.

For DQN, mask at three points: ε-greedy sampling, the online argmax, and the target max over s′. The last uses the s′ mask stored in the replay buffer. Rainbow's ablation ranks prioritized replay and n-step returns as the most valuable DQN extensions and dueling as the most dispensable ([arXiv 1710.02298](https://arxiv.org/abs/1710.02298)). Pohlen et al. show γ = 0.999 needs a transformed Bellman operator ([arXiv 1805.11593](https://arxiv.org/abs/1805.11593)), a warning for slow factory payoffs.

**Gap filled:** no value-based agent was found that combines a spatial Q-map with a scalar no-op/wait Q. KataGo and SC2 are policy or AlphaZero-style. No spatial-action-map paper masks most pixels ("only ore tiles valid") or tests transfer across map sizes. No literature was found on pooling Q-values over variable-size regions. The project must justify region pooling (max or mean of tile Q-values within an ore region) as its own design choice. That choice also fixes the bias toward large regions that ε-uniform-over-tiles exploration introduces.

## Attribute-grounded tile embeddings for unseen ores are an open slot

The default in grid RL is a free lookup embedding per tile or glyph ID, as in the NLE baseline ([arXiv 2006.13760](https://arxiv.org/abs/2006.13760)). A lookup is exactly a bias-free linear layer on a one-hot vector ([Guo & Berkhahn](https://arxiv.org/abs/1604.06737)), so it cannot assign a meaningful vector to an ID never seen in training. The closest precedent to feature-grounded tiles is **Team KakaoBrain's NetHack Challenge encoding**: glyph group, object class, id and is-agent. The team expected game-specific information to help the agent "learn a general behavior" ([Hambro et al., arXiv 2203.11889](https://arxiv.org/abs/2203.11889)). They kept an id channel and never tested on held-out entities, and symbolic bots still beat neural ones by nearly 3× median score.

Zero-shot generalization to unseen entities from side information is established:

- RTFM ([arXiv 1910.08210](https://arxiv.org/abs/1910.08210)) and EMMA ([arXiv 2101.07393](https://arxiv.org/abs/2101.07393)) do it through text manuals. EMMA reaches only about 10% win rate on its hardest stage.
- Jain et al. do it through inferred action representations ([arXiv 2011.01928](https://arxiv.org/abs/2011.01928)).
- DAFT-RL does it through object attributes ([arXiv 2307.09205](https://arxiv.org/abs/2307.09205)).
- Ask Your Humans uses GloVe vectors for crafting items ([arXiv 2011.00517](https://arxiv.org/abs/2011.00517)).

The canonical framing is Lampert et al.'s attribute-based zero-shot classification ([CVPR 2009](https://doi.org/10.1109/CVPR.2009.5206594)). **That citation is from background knowledge and unverified.** Kirk et al.'s ZSG survey argues that "a purely procedural content generation approach to benchmark design is not conducive to progress" ([arXiv 2111.09794](https://arxiv.org/abs/2111.09794)). That supports presenting the map generator as a controllable contextual-MDP sampler with a held-out-ore factor. Procgen ([arXiv 1912.01588](https://arxiv.org/abs/1912.01588)) and Risi & Togelius ([arXiv 1911.13071](https://arxiv.org/abs/1911.13071)) justify training on procedural maps. **Procgen's level-count overfitting numbers, and the details of CoinRun, PLR and PAIRED, are unverified.** No paper was found that trains item2vec or node2vec on a game's recipe graph and feeds it into a spatial RL model.

The project should run three arms: a free embedding with an UNK token for unseen ores, a feature MLP over [hardness, minimum drill tier, liquid flag, recipe usage], and a hybrid in which the residual is zeroed for unseen types. Holding out titanium (hardness 3) tests interpolation; holding out thorium (hardness 4, above every pneumatic-tier ore) tests extrapolation. Tier gating creates a trap here. Thorium is unminable by the mechanical and pneumatic drills in scope, so the correct zero-shot behaviour is to *ignore* it. That makes it a clean test of whether the embedding carries "drill tier" semantics, not a test of exploiting a new resource.

**Gap filled:** no RL work found generalizes zero-shot to unseen terrain or tile types in a grid map from physical attribute vectors.

## The single closest work, and where the line falls

**The closest existing work is yamakajump/mindustry-ai with mindustry-forge (Decision 15).** It shares the domain (Mindustry Serpulo maps), the diagnosis (tile-level RL cannot assemble connected chains), and the decomposition: non-learned structure builder below, learned "which patch, when to expand" policy above. Its stamp experiment (0 vs about 195 delivered) is evidence for the project's premise and should be cited as such. The differences are real but must be stated as differences, not as firsts:

| Dimension | yamakajump mindustry-ai + forge | This project |
|---|---|---|
| Builder | GA-discovered **fixed template**, stamped as one action; evaluated in the real game | **Instance-adaptive exact optimization** per region and budget: CP-SAT set-packing, LP line planning, A*/MCF routing; cached |
| Economy layer | Ore → core only; forge *analyses* chains by max-flow | LP production lines (e.g. coal → graphite → pneumatic upgrade) as first-class actions |
| Budget/time | Not modelled as an explicit budget; "when to expand" stated in plan only | Explicit resource budget, wait action, SMDP discounting, finite horizon |
| Learner | Factored masked PPO-style heads, 14 channels | DQN, fully convolutional per-tile Q-map + global-pooled wait Q, region pooling |
| Tile representation | Named per-ore channels | Game-feature-grounded embeddings; held-out-ore zero-shot test |
| Environment | Real headless server (v159.7), includes waves/combat | Steady-state flow simulator (pin v160.7), no combat |
| Optimum reference | None | Computable on small instances (search/DP over the simulator) |
| Learned-policy result | None beats random as of 11 Nov 2026 | To be shown |

Two warnings follow. First, the stamp result that justifies the premise also arms the strongest objection: if "stamp on ore" is worth 195 and "stamp at random" 0, a trivial "develop the richest/nearest region" heuristic captures most of that value. The learned agent's contribution must be shown in the *timing* and *trade-off* dimension (wait vs build, near-poor vs far-rich, line vs region), not in finding ore. Second, mindustry-forge measured exactly the fidelity weakness of a steady-state simulator. Its max-flow steady-state analysis, which ignores power, agreed with the game within 20% in only **49 of 88** scenarios; throughput was wrong in 27 ([mindustry-forge README](https://github.com/yamakajump/mindustry-forge)). Its tick engine, by contrast, matched a headless bench with 0.00% disagreement over 164 scenarios. That is both a risk and a ready-made validation tool.

## Novelty claims sized for a one-page IEEE proposal

| # | Claim (proposal wording) | Support / hedge |
|---|---|---|
| C1 | "We formulate factory expansion in Mindustry as a semi-MDP in which a learned value-based policy selects *which ore region to develop, which production line to build, or to wait* under a resource budget, while an exact optimization oracle (CP-SAT, LP, A*/MCF) constructs each layout. To our knowledge, no prior work pairs RL with an exact layout optimizer in an automation game." | FLE uses LLMs without optimizers; Factoriax is end-to-end; mindustry-ai uses GA templates and has no positive learned result. Cite Decision 15 explicitly as concurrent work with the same split. |
| C2 | "A fully convolutional DQN outputs a per-tile Q-map with a global-pooled scalar *wait* Q, giving a size-agnostic value-based agent over masked spatial macro-actions." | Spatial Action Maps (DQN, no non-spatial action), KataGo (pass head, policy-based). No DQN precedent found for spatial map + wait. |
| C3 | "Tiles are embedded from game attributes (hardness, drill tier, recipe use) rather than IDs, enabling zero-shot evaluation on held-out ore types." | KakaoBrain (features plus id, untested zero-shot), RTFM/EMMA (text). No attribute-based unseen-tile-type RL found. |
| C4 | "Because the simulator is steady-state, small instances admit an exact optimal investment schedule, so we report the learned policy's optimality gap against random, greedy-ROI and payback-greedy baselines and a search upper bound." | BOSS-style DFBB precedent; no game-RL paper found evaluating learned wait vs greedy with numbers. |

Do **not** claim: first RL on Mindustry (several repositories exist), first ILP drill placement (BryceStansfield 2020), first high/low decomposition for Mindustry (Decision 15), novelty of A* conveyor routing (standard; OpenTTD and VLSI routers), or "real Mindustry" results. Say "Mindustry-grounded simulator with constants from v160.7".

## Reviewer objections to pre-empt

| Risk / objection | Why it is credible | Mitigation |
|---|---|---|
| A strong heuristic matches DQN | Learning to Delegate gains only 1.5–2× over heuristics; the stamp result shows "go to ore" is most of the value | Baseline ladder: random-valid, greedy ΔΦ/cost, payback-greedy (invest only if cost/Δthroughput < remaining time), beam/DFBB search. Build scenarios where greedy is provably suboptimal (far-rich patch, graphite detour) |
| Chip-placement controversy | Cheng et al.: SA beat RL in 6 of 9 cases at about 20× less compute | Report wall-clock and oracle-call compute for every method; include a search baseline using the same oracle |
| Steady-state simulator fidelity | forge's steady-state max-flow was wrong in 27/88 cases versus the game | Restrict to unpowered lines first (graphite press); validate a sample of oracle layouts with forge's tick engine or a headless server; state no transient, build-time or power dynamics |
| "Why a spatial Q-map if there are only ~5–20 regions?" | A per-region MLP/GNN may suffice | Ablate FCN Q-map vs per-region scoring; argue size-agnosticism and zero-shot map transfer |
| Wait vs tile Q miscalibration | Separate heads trained only when chosen | Double DQN, forced wait exploration, dueling only with valid-action mean |
| Delayed payoff / high γ | Saving pays off many steps later; γ ≥ 0.995 destabilizes DQN | Dense per-step delivered reward (equivalent to the terminal count when undiscounted), n-step returns, γ^Δt per transition, remaining-time input |
| Oracle cost and infeasibility | Set packing and integral MCF are NP-hard; a chosen region may be unroutable | Cache per (region, budget); mask actions infeasible per cache; time-limited CP-SAT with gap reporting |
| Weak zero-shot test | Only about 7 ores; tier gating makes thorium unminable | Report interpolation (Ti) vs extrapolation (Th) separately; frame correct ignoring of unminable ore as success |
| Size generalization fails | Receptive field; Lemos et al. found generalist loss | Distance-to-core channels, KataGo pooling, train-small/test-large plus mixed-size arms |
| Version drift | Conveyor speed 4.2 → 6.5 → 5/s across versions | Pin v160.7 and tabulate constants |
| Overlap with concurrent work | Decision 15 is the same split | Cite it prominently; differentiate on oracle, budget/wait, LP lines, learner, optimum reference |
| Scope | Proposal due 12 Nov 2026; three oracles plus DQN plus embeddings is a lot | Stage it: drills + A* + wait first; LP lines and zero-shot as stretch goals |

## Fifteen citations to use, in priority order

| # | Citation | Role in proposal |
|---|---|---|
| 1 | yamakajump, *mindustry-ai* README and Decision 15 (2026) ([GitHub](https://github.com/yamakajump/mindustry-ai); [Decision 15](https://github.com/yamakajump/mindustry-ai/blob/HEAD/docs/decisions/0015-search-for-structures-learn-where-to-put-them.md)) | Closest work; tile-RL failure; same split |
| 2 | Hopkins, Bakler & Khan, Factorio Learning Environment, NeurIPS 2025 D&B ([arXiv 2503.09617](https://arxiv.org/abs/2503.09617)) | Spatial-reasoning and short-sighted-investment failures; PS reward |
| 3 | Beurskens, Tomilin & Simão, Factoriax, 2026 ([arXiv 2610.05569](https://arxiv.org/abs/2610.05569)) | End-to-end RL places but never connects |
| 4 | Wu et al., Spatial Action Maps, RSS 2020 ([arXiv 2004.09141](https://arxiv.org/abs/2004.09141)) | FCN DQN Q-map precedent |
| 5 | Wu, KataGo, 2019 ([arXiv 1902.10565](https://arxiv.org/abs/1902.10565)) | Global-pooled pass/wait head; multi-size |
| 6 | Li, Yan & Wu, Learning to Delegate, NeurIPS 2021 ([arXiv 2107.04139](https://arxiv.org/abs/2107.04139)) | Learned sub-problem selection + solver |
| 7 | Churchill & Buro, Build Order Optimization in StarCraft, AIIDE 2011 ([AAAI](https://ojs.aaai.org/index.php/AIIDE/article/view/12435)) | Economic build-order search; planning baseline |
| 8 | Sutton, Precup & Singh, options/SMDP, AIJ 1999 ([DOI](https://doi.org/10.1016/S0004-3702(99)00052-1)) | Formal basis for macro-actions and wait |
| 9 | Cheng, Kahng et al., Updated Assessment of RL for Macro Placement, ISPD 2023 ([arXiv 2302.11014](https://arxiv.org/abs/2302.11014)) | Why the optimizer places; baseline discipline |
| 10 | Patterson et al., Towards Automatic Design of Factorio Blueprints, 2023 ([arXiv 2310.01505](https://arxiv.org/abs/2310.01505)) | CP layout limits about 100 tiles; decomposition |
| 11 | Reid et al., The Factory Must Grow, GECCO 2021 ([arXiv 2102.04871](https://arxiv.org/abs/2102.04871)) | IP belt routing in Factorio |
| 12 | Huang & Ontañón, Invalid Action Masking, FLAIRS 2022 ([arXiv 2006.14171](https://arxiv.org/abs/2006.14171)) | Masking justification |
| 13 | Hambro et al., NetHack Challenge report (KakaoBrain encoding), 2022 ([arXiv 2203.11889](https://arxiv.org/abs/2203.11889)) | Feature-based tile encoding precedent |
| 14 | Kirk et al., Survey of Zero-shot Generalisation in Deep RL, JAIR 2023 ([arXiv 2111.09794](https://arxiv.org/abs/2111.09794)) | Controlled held-out-factor evaluation |
| 15 | BryceStansfield, Mindustry-Optimizer, 2020 ([GitHub](https://github.com/BryceStansfield/Mindustry-Optimizer)) | Prior MILP drill placement (honesty citation) |

Alternates if space allows are Pang et al. 2019 (macro-actions), Earle 2020 (fully convolutional SimCity agent), and Anuken/Mindustry source at v160.7 (constants). For the later optimization-course paper, add Karp 1972, Even–Itai–Shamir 1976, Hart–Nilsson–Raphael 1968, the OR-Tools CP-SAT documentation, Bengio–Lodi–Prouvost 2021, and Luss 1982.

## Items to verify before citing

Some figures above are flagged inline; the following were **not confirmed against a primary source** by the underlying research and should be checked or cited only qualitatively:

- **Mindustry sources:**
  - the Steam announcement on the built-in AI being schematic-based;
  - AutoDrill's actual algorithm;
  - whether mindustry-forge's GA code is still public;
  - the ×2.56 water boost and real conveyor throughput (derived, not measured);
  - block build times.
- **Factorio sources:**
  - FLE's `connect_entities` routing internals;
  - the FLE v0.3.0 16/24 figure (blog);
  - Duhan et al. 2019 (never located);
  - the YAFC and Kirk McDonald LP details.
- **Crafting and city-builder benchmarks:**
  - the Crafter, VPT, DreamerV3, Voyager, Plan4MC, DEPS, MineRL and SPRING numbers;
  - Earle's algorithm and results;
  - the PCGRL representation names.
- **Strategy-game RL:**
  - the Churchill/Buro/Kelly 2019 objective;
  - AlphaStar z and pseudo-reward details;
  - the TStarBot1-vs-2 comparison;
  - the Gym-μRTS 82%-vs-0% masking figure;
  - the Kanervisto ablation;
  - the Lux AI architectures.
- **Economics and solver-hybrid work:**
  - the Aalto 2026 thesis and arXiv 2512.00243 (both from search summaries);
  - Kool/POMO optimality gaps;
  - Gasse et al. specifics;
  - the Mirhoseini details and the final text of Nature's addendum;
  - the ISQED 2026 PCB example (snippet only);
  - DeepPCB (vendor claims).
- **Bibliographic details:**
  - DOIs for Nair 1987, PathFinder and Meller & Gau;
  - Lampert et al., Procgen level counts, CoinRun, PLR, PAIRED, KG-A2C and item2vec/node2vec details;
  - the NLE glyph count (5,991 vs 5,976);
  - Double DQN, PER and Dueling (standard, not re-fetched).

## Conclusion

The literature reverses the usual worry about this kind of project. The hard part is not proving that RL can play a factory game; three independent efforts (yamakajump, Factoriax, FLE) show that learned agents cannot assemble connected layouts. The hard part is showing that, once layout is delegated to an optimizer, a *learned* timing policy adds anything over a well-designed greedy or search policy using the same oracle. The project's real scientific question is therefore the wait/invest trade-off. The steady-state simulator is what makes that question answerable, because it lets the optimal schedule be computed on small instances and the learned policy's gap be measured. No prior factory or build-order work reports that measurement.

For the proposal, position the work as *concurrent with and complementary to* Decision 15, not as superseding it. Their search-discovered templates and real-game evaluation trade fidelity for flexibility; this project's exact oracle and fast simulator trade fidelity for optimality guarantees and measurable gaps. For the later optimization-course paper, the strongest contribution may be the oracle itself, with the RL agent as its consumer: a CP-SAT set-packing-with-budget formulation for Mindustry drills, benchmarked against BryceStansfield's MILP and AutoDrill-style greedy and validated against forge's tick engine.
