# Build-Order Optimization, Macro-Management and Economic Expansion Decisions (RL, Search, Optimization)

Scope note: prior-work notes for a Mindustry (no combat) term project where a DQN agent picks among {expand ore region k, build production line j, wait} given resources/time, an optimization oracle builds the layout, and reward = weighted items delivered by a fixed horizon. Research performed 11 Nov 2026. Items marked **[UNVERIFIED]** were not confirmed against a primary source in this session (from abstract/snippet only, secondary aggregator, or recalled from background knowledge).

## Q1. StarCraft / StarCraft II build-order optimization and macro learning (BOSS, evolutionary, Justesen & Risi, AlphaStar, TStarBot, macro actions, MicroRTS)

### Takeaway
Build-order work splits into (a) search/optimization over a simulator of the economy (Churchill & Buro's BOSS with depth-first branch and bound; NSGA-II / MOEA evolutionary planners), which is the closest analogue to the project's "oracle + planner" design, and (b) learning approaches (imitation from replays, hierarchical RL over hand-defined or replay-mined macro actions, AlphaStar's build-order-conditioned policy). The common pattern that transfers directly to the project is a small discrete set of **macro actions** executed by scripted or optimized low-level controllers, with an RL policy picking only the high-level economic choice.

### Cited Findings
**Search / optimization (planning over an economic simulator)**
- Churchill & Buro, "Build Order Optimization in StarCraft" (AIIDE 2011, pp. 14–19, DOI 10.1609/aiide.v7i1.12435): treats build order as a scheduling problem. It seeks concurrent action sequences that reach a target set of units/structures in minimum time, subject to tech dependencies and resource availability. Solved with depth-first branch and bound (DFBB) in the Build Order Search System (BOSS), a simulator of StarCraft build mechanics that models resource income and simultaneous actions. Motivation was the pain of hard-coding build orders. — [AAAI OJS](https://ojs.aaai.org/index.php/AIIDE/article/view/12435); [PDF](https://www.cs.mun.ca/~dchurchill/publications/pdf/aiide11-bo.pdf)
- The 2011 paper uses abstractions and heuristics to speed the search toward approximate solutions. — [AAAI OJS](https://ojs.aaai.org/index.php/AIIDE/article/view/12435) (via search summary)
- Churchill, Buro & Kelly, "Robust Continuous Build-Order Optimization in StarCraft" (IEEE CoG 2019, DOI 10.1109/cig.2019.8848109): extends BOSS from "reach a fixed target" to choosing unit compositions that optimize a strategic goal such as overall firepower, re-planned continuously during play. — [McMaster Experts listing](https://experts.mcmaster.ca/scholarly-works/1941873); [PDF](https://www.cs.mun.ca/~dchurchill/publications/pdf/cog19_buildorder.pdf) (PDF host refused connection in this session). **[UNVERIFIED detail]**: my recollection is that the objective is an integral/area-under-curve of army value over a time horizon, rather than a terminal value. If true, it is structurally the same as the project's "weighted items delivered by horizon" objective. Confirm in the PDF before citing.
- Köstler & Gmeiner (KI – Künstliche Intelligenz, 2013): a modified NSGA-II with build lists as chromosomes, using a simulator to estimate build times. It covers tech-pushes and rushes for all three SC2 races and was validated against expert-player data. Tech-tree constraints are encoded in the representation, so no separate rule-check is needed. — [Unpaywall/DOI 10.1007/s13218-013-0263-2](https://unpaywall.org/10.1007%2Fs13218-013-0263-2)
- Gmeiner, Donnert & Köstler (2012): applies the same NSGA-II approach to opening strategies. They note that the active chromosome length is unknown in advance and that objective values show low diversity. — [Springer Professional](https://www.springerprofessional.de/optimizing-opening-strategies-in-a-real-time-strategy-game-by-a-/1784662)
- Kuchem, Preuss & Rudolph (2013): assess pre-optimized SC2 build orders bi-objectively on **combat strength vs. economic power**, i.e., an explicit invest-vs-consume trade-off. The Pareto view rules out weaker openings that a single-objective optimum might still propose. Example used: the Zerg 7-roach opening. — [Uni Münster](https://www.wi.uni-muenster.de/publication/105438)
- Blackford & Lamont, "The RTS Game Multi-Objective Build Order Problem" (AIIDE 2014): solves the problem with a MOEA and presents a 3-D Pareto front. In Spring Engine's Balanced Annihilation, the planner out-performed an expert scripted player. — [AAAI OJS](https://ojs.aaai.org/index.php/AIIDE/article/view/12720); [AFIT thesis](https://scholar.afit.edu/etd/589)
- Justesen & Risi, "Continual Online Evolutionary Planning for In-Game Build Order Adaptation in StarCraft" (GECCO 2017; COEP): keeps evolving build orders during the game instead of searching toward a fixed goal. UAlbertaBot executes the current best plan. The authors claim it was the first in-game adaptive build-order planner for StarCraft. — [ITU Pure](https://pure.itu.dk/en/publications/continual-online-evolutionary-planning-for-in-game-build-order-ad/); [PDF](https://njustesen.github.io/njustesen/publications/justesen2017continual.pdf) (experimental numbers not retrieved)
- Elnabarawy, Arroyo & Wunsch, "StarCraft II Build Order Optimization using Deep RL and MCTS" (arXiv 2006.10525, 2020, no peer-reviewed venue listed): an MCTS agent alone reaches a build-order score similar to a novice human with limited compute. Combining it with a deep RL network is proposed to approach expert level. The abstract gives no quantitative baseline comparison. — [arXiv](https://arxiv.org/abs/2006.10525)
- A FedCSIS 2023 paper proposes a GA for planning and scheduling in SC2 build-order optimization. — [Annals of CSIS vol. 35](https://annals-csis.org/Volume_35/drp/6015.html) **[UNVERIFIED: content not read]**

**Learning macro-management**
- Justesen & Risi, "Learning Macromanagement in StarCraft from Replays using Deep Learning" (IEEE CIG 2017): trained a network on 789,571 state-action pairs from 2,005 skilled-player replays to predict the next build action. Top-1 error was 54.6% and top-3 error 22.9%. Inside UAlbertaBot it clearly beat the built-in Terran bot and was competitive with UAlbertaBot's fixed rush. The authors concede hand-crafted strategies remain state of the art and name deep RL as the next step. — [arXiv 1707.03743](https://arxiv.org/pdf/1707.03743)
- MSC: a dataset for macro-management in StarCraft II (Wu et al., 2017), which notes macro-management was still hard to solve at the time. — [arXiv 1710.03131](https://ar5iv.arxiv.org/html/1710.03131)
- Pang et al., "On RL for Full-Length Game of StarCraft" (AAAI 2019): hierarchical RL with **macro-actions mined from expert trajectories**, which cut the action space by about an order of magnitude, plus a two-layer modular architecture with curriculum transfer. Results: over 99% win rate vs. level-1 built-in AI on a 64×64 restricted map, and over 93% vs. level-7 (hardest non-cheating) with curriculum and a mixture-of-combat model. — [AAAI OJS](https://ojs.aaai.org/index.php/AAAI/article/view/4394); [arXiv 1809.09095](https://arxiv.org/abs/1809.09095v1)
- Sun et al. (Tencent), "TStarBots" (arXiv 1809.07193, 2018):
  - TStarBot1 is an RL agent over a **flat set of macro actions**.
  - TStarBot2 uses a two-tier hierarchy of macro and micro actions, with one controller per action group. Controllers at the same tier act simultaneously, and downstream controllers are conditioned on upstream ones. TStarBot2's controllers are **expert rules**.
  - Both bots beat built-in AI levels 1–10, including the cheating levels, in the full game.
  - A secondary report says TStarBot1 always beat TStarBot2.
  - [arXiv](https://arxiv.org/pdf/1809.07193); [Synced](https://syncedreview.com/2018/09/21/tencent-tstarbots-defeat-starcraft-iis-powerful-builtin-ai-in-the-full-game/amp/)
- Follow-up from the same group: TStarBot-X (league training, full game). — referenced on [arXiv listing for 1809.07193](https://export.arxiv.org/abs/1809.07193) **[UNVERIFIED: paper not opened; believed arXiv 2011.13729]**
- Lee, Tang et al., "Modular Architecture for StarCraft II with Deep RL" (AIIDE 2018): separate modules (build order, tactics, etc.) propose macros, and a central scheduler orders them. Only the build-order and tactics modules were trained with self-play. Win rates were 94% / 87% vs. the "Harder" (level 5) built-in bot (matchup details truncated in snippet). — [arXiv 1811.03555](https://arxiv.org/pdf/1811.03555)
- AlphaStar (Vinyals et al., Nature 2019):
  - The policy is conditioned on a statistic **z summarizing a strategy sampled from human data, e.g. a build order**. [Nature](https://www.nature.com/articles/s41586-019-1724-z)
  - Secondary descriptions say z encodes the first 20 buildings/units built plus cumulative statistics, and is zeroed some of the time during supervised learning. [Yekun's note](https://cyk1337.github.io/notes/2019/07/21/RL/DRL/Decipher-AlphaStar-on-StarCraft-II); [xlnwel blog](https://xlnwel.github.io/blog/reinforcement%20learning/AlphaStar)
  - Secondary sources also describe pseudo-rewards during RL based on the **edit distance between sampled and executed build orders** and the Hamming distance of cumulative statistics, used to keep exploration close to human strategies. **[secondary sources; methods section not read]**
- LLMs for SC2 macro: "Large Language Models Play StarCraft II: Benchmarks and a Chain of Summarization Approach" (Ma et al., NeurIPS 2024):
  - TextStarCraft II, built on python-sc2, exposes macro-strategic actions as language commands while micro is scripted.
  - Chain of Summarization does single-frame then multi-frame summarization.
  - Most of the 10 LLMs tested beat the level-5 built-in AI.
  - [arXiv 2312.11865](https://arxiv.org/abs/2312.11865v3); [NeurIPS PDF](https://proceedings.neurips.cc/paper_files/paper/2024/file/f0ebc318e2df08360b2df559e81602e5-Paper-Conference.pdf)

**MicroRTS**
- Gym-μRTS (Huang et al., IEEE CoG 2021): the two essential augmentations for full-game DRL were **action composition** (per-cell sub-actions: source unit, action type, parameters) and **invalid action masking** (logits of invalid actions set to large negative values). The canonical masking (renormalize, zero gradient) clearly beats naive masking on the full game, although both work on simple tasks. — [arXiv 2105.13807](https://arxiv.org/pdf/2105.13807); [Farama MicroRTS-Py](https://github.com/Farama-Foundation/MicroRTS-Py)
- Hou et al. (Applied Sciences, 2023): train with action masking and execute without it, plus an off-policy masked-sampling algorithm. Experiments use Gym-μRTS. — [DOAJ](https://doaj.org/article/5d5be2880d7a40e9a96d417943c7ad77)

### Inferences
- The project's design (DQN chooses a macro action, an oracle realizes the layout) is the same pattern as TStarBot1 (RL over flat macro actions with scripted executors), Pang et al. (macro-actions), and Lee et al. (modules plus scheduler). It is well precedented and easy to justify in the proposal.
- BOSS-style DFBB or an evolutionary build-order planner over a fast Mindustry economy simulator is a natural **planning baseline or upper bound** for the RL agent on small instances: "RL vs. greedy vs. offline-optimal search." Reaching that comparison would strengthen the "greedy misses trade-offs" claim.
- Unaffordable or locked actions (e.g., titanium drill before graphite) should be handled with invalid action masking, by setting masked Q-values to -inf in DQN. Gym-μRTS evidence shows masking is critical as the action space grows.
- The Kuchem et al. economy-vs-army bi-objective view maps onto "invest in expansion vs. produce deliverable items" in Mindustry.

### Gaps
- Could not open the CoG 2019 Churchill/Buro/Kelly PDF (connection refused), so its exact objective function and quantitative comparisons are unverified.
- COEP (GECCO 2017) and the Köstler/Gmeiner experimental numbers were not retrieved.
- AlphaStar's z / pseudo-reward details come from secondary blogs, not the Nature methods section.
- No source found that reports BOSS-style search vs. a simple greedy build rule head-to-head with numbers.

## Q2. Civilization / Freeciv / Unciv / Age of Empires / 4X expansion decisions with RL or LLMs

### Takeaway
4X benchmarks now exist (CivRealm on Freeciv, ICLR 2024; CivAgent/Digital Player on Unciv, 2025). Both report that RL and LLM agents do reasonably on narrow mini-games (including "development" mini-games about city growth and expansion) but struggle in the full game, especially at balancing expansion against other priorities. No mature RL work on Age of Empires economy was found. The Factorio Learning Environment (NeurIPS 2025 D&B) is the closest domain analogue to Mindustry and shows that LLM agents systematically **under-invest in long-term automation and research**.

### Cited Findings
- CivRealm (Qi et al., BIGAI, ICLR 2024 spotlight):
  - A Freeciv-based, imperfect-information, general-sum environment with a variable number of players.
  - Offers tensor APIs for RL agents and language APIs for LLM agents.
  - Includes mini-games for **development**, battle, and diplomacy.
  - Canonical RL agents perform reasonably in mini-games, but both RL and LLM agents fail to make substantial progress in the full game.
  - Code: github.com/bigai-ai/civrealm.
  - [ICLR proceedings](https://proceedings.iclr.cc/paper_files/paper/2024/hash/76d2f8e328e1081c22a77ca0fa330ca5-Abstract-Conference.html); [arXiv 2401.10568](https://arxiv.org/pdf/2401.10568.pdf)
- In CivRealm, LLM agents reportedly failed to defend against pirate invasions and had limited ability to balance competing priorities such as expansion. — [arXiv 2401.10568](https://arxiv.org/pdf/2401.10568.pdf) (via search summary) **[detail not verified in full text]**
- Digital Player / CivAgent (fuxiAI lab, arXiv 2502.20807, Feb 2025):
  - An Unciv testbed with an LLM agent (CivAgent) as baseline.
  - It stresses numerical reasoning and long-term planning challenges and targets human-like "digital players."
  - Secondary summaries say it uses tool use, RAG, and self-reflection, evaluated on 50 four-player games.
  - Code: github.com/fuxiAIlab/CivAgent.
  - [arXiv HTML](https://arxiv.org/html/2502.20807v1); method detail **[secondary: emergentmind]** [link](https://www.emergentmind.com/topics/civagent)
- Factorio Learning Environment (Hopkins, Bakler & Khan; arXiv 2503.09617; NeurIPS 2025 Datasets & Benchmarks):
  - Setups:
    - Lab-play: 24 tasks with fixed resources, at most 128 API calls per run, success if throughput exceeds the target over a 60 s holdout.
    - Open-play: build the largest factory on a procedurally generated map, up to 5,000 steps.
  - Reward: the **production score** values all produced items, with items from more complex chains worth more. This is close to the project's "weighted items delivered" reward.
  - Open-play results: Claude median PS 293,206 (28 milestones); Llama-3.3-70B 54,998.
  - Lab-play success rates (%): Claude 21.9±1.3, GPT-4o 16.6±1.4, Deepseek-v3 15.1±1.7, Gemini-2 13.0±1.3, Llama-3.3-70B 6.3±1.0, GPT-4o-mini 5.2±0.6.
  - Claude's PS rose about 1.5× (200k to 300k) after it began deploying electric mining drills around step 3k. This is a concrete instance of a tech-upgrade investment paying off.
  - Most models did not meaningfully invest in research. Only Claude "consistently invests resources into researching new technologies." The authors frame research as a short-term cost for long-term throughput.
  - Failure modes: spatial reasoning (overlapping or blocked placements), repeated failed fixes, and breaking working structures.
  - [arXiv HTML](https://arxiv.org/html/2503.09617v1); [NeurIPS 2025](https://proceedings.nips.cc/paper_files/paper/2025/hash/75f3a62e55187bc3e5e5961fa2a46bcf-Abstract-Datasets_and_Benchmarks_Track.html)
  - **Conflict:** The Decoder reported Claude PS 2,456 vs. GPT-4o 1,789 and Claude solving 15/24 lab tasks ([The Decoder](https://the-decoder.com/?p=22044)). The paper v1 text gives PS 293,206 and says Claude "only completes 7/24 tasks." Prefer the paper. The news figures likely reflect a different version or scoring.
- Age of Empires II: no dedicated RL economy benchmark found. The only RL work found is a student REINFORCE project on crossbowman micro ([knutp.github.io](https://knutp.github.io/projects/3_project.html)) and a pyage2 learning-environment repo listing ([relatedrepos](https://relatedrepos.com/gh/kachayev/pyage2)) **[scope unverified]**.
- The AI Economist (Zheng et al.): a "Gather-Trade-Build" grid-world economy with resource gathering, trading, and building, using two-level deep RL. — [arXiv 2108.02755](https://arxiv.org/pdf/2108.02755)
- Settlers of Catan: an LLM-agent paper compares against a strong human-engineered bot. — [arXiv 2506.04651](https://arxiv.org/pdf/2506.04651v2) **[UNVERIFIED: not opened]**
- Craftax (Matthews et al., ICML 2024): a JAX rewrite of Crafter (up to 250× faster) plus a NetHack-inspired extension. Crafter has 22 achievements and a resource tech tree (wood → stone → coal → iron → diamond). Craftax needs deep exploration and long-term planning. PPO with 1B interactions runs in under 1 hour on one GPU. — [PMLR](https://proceedings.mlr.press/v235/matthews24a.html); [arXiv 2402.16801](https://ar5iv.arxiv.org/html/2402.16801)

### Inferences
- FLE is the strongest motivating citation for the project. In a Factorio-like domain, current agents fail precisely at "invest now for later throughput" (research, automation). This motivates a learned investment-timing policy while delegating spatial layout to an optimizer, which addresses FLE's dominant spatial-reasoning failure mode.
- The project can cite FLE's production score as precedent for a value-weighted throughput reward.
- CivRealm's "development" mini-games are the 4X analogue of economic expansion. The general finding that "RL works on narrow sub-problems, not the full game" supports deliberately scoping the project to the economy-only (no-combat) sub-problem.
- Crafter/Craftax tech trees (wood → stone → iron) resemble Mindustry's copper → graphite → titanium unlock chain. They are a precedent for RL on prerequisite-gated progress.

### Gaps
- No RL work on Age of Empires economy/expansion found; none found for Unciv beyond LLM agents.
- No RL (as opposed to LLM) results on Factorio-like factory games found in this session. Mindustry-specific RL literature is out of scope here.

## Q3. Resource-management RL with budgets and investment timing; options/hierarchical RL; "wait" actions; long-horizon / delayed-reward credit assignment

### Takeaway
The theory for "macro action with variable duration" and "wait" is the options/SMDP framework (Sutton, Precup & Singh 1999). Each macro action (expand, build line, wait-until-affordable) is an option with duration τ, so the Q-learning target should discount by γ^τ and sum reward accrued during the option. For delayed reward (items counted at horizon), reward redistribution (RUDDER) and dense reward shaping are the standard remedies. Direct game-RL papers on invest-vs-save timing with heuristic comparisons are scarce. The closest economic-simulation work shows RL beating heuristics on expansion/timing.

### Cited Findings
- Sutton, Precup & Singh, "Between MDPs and semi-MDPs" (Artificial Intelligence 112:181–211, 1999; AIJ Classic Paper Award 2019):
  - Options are closed-loop policies over extended time. A set of options over an MDP forms an SMDP.
  - Further results: interrupting options using planning, intra-option learning from fragments of option execution, and subgoals to improve options.
  - [PDF (UMass)](https://people.cs.umass.edu/~barto/courses/cs687/Sutton-Precup-Singh-AIJ99.pdf); [UMich award news](https://cse.engin.umich.edu/stories/paper-recognized-for-lasting-contributions-to-ai-decision-making)
- RUDDER (Arjona-Medina et al., NeurIPS 2019):
  - Redistributes delayed reward via return decomposition (contribution analysis). The result is a return-equivalent decision process with the same optimal policies and near-zero expected future reward.
  - Faster than MC, MCTS, TD(λ), and reward shaping on artificial delayed-reward tasks, and improved PPO on delayed-reward Atari games.
  - Reviewers noted it underperformed the baseline on a significant number of Atari games and lacked a GAE comparison.
  - [NeurIPS paper](https://proceedings.neurips.cc/paper_files/paper/2019/file/16105fb9cc614fc29e1bda00dab60d41-Paper.pdf); [Reviews](https://papers.nips.cc/paper_files/paper/2019/file/16105fb9cc614fc29e1bda00dab60d41-Reviews.html)
- Pang et al. (AAAI 2019) and TStarBots show macro-action abstraction makes full-game RL tractable (see Q1). — [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/4394); [arXiv](https://arxiv.org/pdf/1809.07193)
- Craftax-MA (2025): existing MARL methods struggle with long-horizon credit assignment and exploration in Craftax. — [arXiv 2511.04904](https://arxiv.org/html/2511.04904v1)
- Economic-simulation RL vs. heuristics (outside games):
  - Aalto master's thesis (2026): an RL firm in a macroeconomic agent-based model learned a scale-expansion strategy. It earned more than 2× the heuristic's mean monthly profit over the first 10 years and survived 15/16 runs vs. 2/320 for matched baseline runs. — [Aalto PDF](https://sal.aalto.fi/publications/pdf-files//theses/mas/tle%2026_public.pdf) **[non-peer-reviewed thesis; via search summary]**
  - Multi-agent DRL for oil-and-gas bidding / investment timing (arXiv 2512.00243): the RL strategy beat traditional heuristics, most in highly competitive auctions. — [arXiv](https://arxiv.org/html/2512.00243v1) **[via search summary, not opened]**

### Inferences
- **Formulation recommendation:**
  - Model the Mindustry agent as an SMDP. "Wait" is either a fixed-Δt option or a "wait until action X is affordable" option. Building actions consume variable time.
  - DQN target: r_{t:t+τ} + γ^τ max_a' Q(s', a').
  - Include remaining time (H − t) in the state so the agent can learn horizon-dependent investment (late in the episode, expansions cannot pay back).
- Reward options for "items by horizon":
  - Dense per-step delivered-item reward. With undiscounted sum to H, the objective is equivalent to the terminal count, so prefer this.
  - Terminal-only reward, which needs RUDDER-style redistribution.
  - Dense reward avoids the credit-assignment problem without changing the optimum.
- The hypothesis "learns to save for a distant expansion" is a classic delayed-payoff credit-assignment test. Expect a need for n-step returns or a sufficiently high γ, and possibly curriculum on horizon length.

### Gaps
- No game-RL paper found that explicitly evaluates a learned **"wait/save" action** vs. always-spend greedy, with numbers.
- No paper found specifically on DQN with SMDP option durations in an economic game, though the theory is standard.

## Q4. Operations-research analogues: dynamic capacity expansion, facility location over time, investment timing, real options (brief)

### Takeaway
"Invest now vs. later" has a long OR/economics literature. Capacity expansion problems (Luss 1982 survey) choose the size, timing, and location of capacity additions over time. Real-options theory (from Pindyck 1988 onward; Van Mieghem 2003 survey) shows that irreversibility plus uncertainty creates value in **waiting**, so naive NPV/payback rules invest too early. In deterministic settings (closer to the project), the trade-off comes from compounding: earlier capacity produces more over the horizon, while cheaper later options may dominate.

### Cited Findings
- Luss, "Operations Research and Capacity Expansion Problems: A Survey," *Operations Research* 30(5):907–947 (1982): unifies capacity-expansion modeling approaches, algorithms, and applications. — [IDEAS/RePEc](https://ideas.repec.org/a/inm/oropre/v30y1982i5p907-947.html)
- Van Mieghem, "Capacity Management, Investment, and Hedging: Review and Recent Developments" (MSOM, 2003): reviews optimal capacity investment under uncertainty with partial irreversibility, dynamic capacity investment, and hedging. — [Kellogg PDF](https://www.kellogg.northwestern.edu/faculty/vanmieghem/htm/pubs/CapacitySurvey_MSOM2003.pdf)
- Models of incremental investment and capacity choice under irreversibility and uncertainty start with Pindyck (1988). — [Lancaster MPhil thesis](https://eprints.lancs.ac.uk/79784/7/2016ChengLuoMphil.pdf)
- Partial irreversibility and expandability are modeled as call/put options on incremental capital. — [realoptions.org paper](https://realoptions.org/papers2004/BoyerGravelLasserre.pdf) (and related [realoptions.org 2010](https://realoptions.org/papers2010/120.pdf)) **[snippets only]**
- Boyer et al.: in competitive industries, firms may delay irreversible investment longer than standard real-options models predict. — [realoptions.org](https://realoptions.org/papers2004/BoyerGravelLasserre.pdf) **[snippet only]**
- Dixit & Pindyck, *Investment under Uncertainty* (Princeton UP, 1994) is the canonical real-options textbook. — [Princeton UP](https://press.princeton.edu/books/hardcover/9780691034102/investment-under-uncertainty) **[UNVERIFIED: from background knowledge; URL not checked]**

### Inferences
- The project can cite capacity-expansion theory to frame each ore-region expansion or production line as a lumpy, irreversible capacity addition with lead time (build time) and an upgrade path (graphite → pneumatic drill → titanium).
- Mindustry is deterministic, so the "value of waiting" comes from budget constraints and tech-gated, cheaper or better options, not from uncertainty. The proposal should say this explicitly and avoid over-claiming real-options analogies.
- A finite horizon makes late investments worthless, a known end-of-horizon effect in capacity-expansion models. This gives a testable prediction: the learned policy should stop expanding near H, whereas a pure cost-ratio greedy rule will not.

### Gaps
- Did not retrieve a specific source on "myopic/greedy policy optimality conditions" in capacity expansion. Such results exist in the inventory/capacity literature but are not verified here.
- Did not find facility-location-over-time (dynamic/multi-period facility location) sources in this session.

## Q5. Strong heuristic baselines for build orders (greedy, payback-time rules) and whether RL beats them

### Takeaway
In RTS build-order research, the strong baselines are **search/optimization planners** (BOSS DFBB, NSGA-II/MOEA) and **expert-scripted bots**. Learned methods have repeatedly matched or beaten built-in or scripted bots, but the learning papers themselves conceded hand-crafted strategies remained state of the art in StarCraft I (2017). No published head-to-head was found between RL and a simple greedy "best output-per-cost" or payback-time rule in a build-order or factory setting. That is a genuine gap the project can occupy, so its own greedy baseline must be carefully designed and clearly specified.

### Cited Findings
- Justesen & Risi (2017): a replay-trained macro network in UAlbertaBot beat the built-in Terran AI and was competitive with UAlbertaBot's scripted rush. The authors state hand-crafted strategies remain the state of the art. — [arXiv 1707.03743](https://arxiv.org/pdf/1707.03743)
- Blackford & Lamont (2014): the MOEA build-order planner out-performed an expert scripted player in Balanced Annihilation. — [AAAI OJS](https://ojs.aaai.org/index.php/AIIDE/article/view/12720)
- TStarBots (2018): the RL agent over flat macro actions (TStarBot1) reportedly always beat the rule-based hierarchical TStarBot2. TStarBot2 lacked anti-rush strategy. — [arXiv 1809.07193](https://arxiv.org/pdf/1809.07193); [Synced](https://syncedreview.com/2018/09/21/tencent-tstarbots-defeat-starcraft-iis-powerful-builtin-ai-in-the-full-game/amp/) **[comparison is informal, secondary report]**
- Elnabarawy et al. (2020): MCTS on SC2 build orders reaches roughly novice-human score. DRL+MCTS was proposed to reach expert level, without reported numbers in the abstract. — [arXiv 2006.10525](https://arxiv.org/abs/2006.10525)
- FLE (2025): the frontier LLM agents (no RL) mostly failed to invest in research and set short-sighted goals (e.g., Gemini-2 crafting 300+ wooden chests over 100 steps). — [arXiv 2503.09617](https://arxiv.org/html/2503.09617v1)
- Economic-simulation evidence that RL can beat heuristics on expansion/timing: Aalto thesis (2026) and arXiv 2512.00243 (see Q3). — [Aalto](https://sal.aalto.fi/publications/pdf-files//theses/mas/tle%2026_public.pdf); [arXiv](https://arxiv.org/html/2512.00243v1) **[via summaries]**

### Inferences
- Suggested baseline ladder for the proposal:
  1. random-valid;
  2. greedy cost-ratio (max Δthroughput / cost among affordable actions, never wait);
  3. greedy with payback horizon (only invest if cost/Δthroughput < remaining time; wait otherwise). This is a stronger heuristic that partially captures the time trade-off, and beating it is the convincing result;
  4. BOSS-style DFBB or beam/evolutionary search over the simulator as a near-optimal reference on small maps;
  5. DQN.
- If DQN only beats (2) but not (3), the "learns time trade-offs" claim weakens. Reviewers familiar with build-order literature will expect a search-based reference point.
- Construct test scenarios where greedy is provably suboptimal, such as a high-value titanium region requiring a graphite detour, to make the hypothesis falsifiable.

### Gaps
- No peer-reviewed source found that defines or evaluates a "payback-time" greedy rule for RTS/factory build orders. Community Factorio ratio-calculator heuristics exist but are not academic sources.
- No quantitative RL-vs-greedy-build-rule comparison in a no-combat economic game found.
