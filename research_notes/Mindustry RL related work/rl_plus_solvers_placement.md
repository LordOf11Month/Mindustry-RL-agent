# RL + Combinatorial Optimization Solvers, and Learning-Based Placement / Layout / Routing

Scope: prior work for a Mindustry term project where a DQN picks high-level actions (which ore region to develop, which production line to build, or wait) and an optimization oracle executes them: ILP set-packing + knapsack drill placement (OR-Tools CP-SAT), production-planning LP, and A* / multi-commodity-flow conveyor routing on a 4-connected grid. Solver outputs are cached. A previous Mindustry RL project that placed individual tiles failed to beat random.

Verification legend: items marked **[verified this session]** had their source page or abstract checked during this research. Items marked **[prior knowledge, URL standard, details not re-checked]** are well-known papers whose arXiv/DOI identifiers I am confident in, but whose specific numbers were not re-read this session. The report writer should treat the numbers in those items as "to verify" before quoting them.

---

## Q1. RL + solver hybrids: which designs exist, and which look most like "agent decides what/when, solver decides how"?

### Takeaway
The closest analogues to the project are "learn to select the subproblem, let a solver solve it" methods. Learning to Delegate (VRP + LKH-3) and learned LNS destroy policies (RL picks variables, SCIP/Gurobi repairs) are the clearest cases, and they beat both the plain solver and naive/random selection. Learning to branch/cut works *inside* the solver, and neural CO (Bello, Kool, POMO) is the end-to-end alternative. On classical problems the end-to-end methods still trail strong solvers such as Concorde/LKH, which argues for keeping the solver in the loop.

### Cited Findings

**Surveys / framing**
- Bengio, Lodi & Prouvost's "Machine learning for combinatorial optimization: a methodological tour d'horizon" (EJOR 2021) sorts ML+CO into three types: end-to-end learning, learning to configure algorithms, and ML "alongside" optimization algorithms (repeatedly called inside the solver). It is the standard citation for the taxonomy. [prior knowledge, URL standard] — [arXiv:1811.06128](https://arxiv.org/abs/1811.06128)
- Mandi et al.'s "Decision-Focused Learning: Foundations, State of the Art, Benchmark and Future Opportunities" (JAIR 81, 2024, pp. 1623–1701) is an experimental survey of 11 DFL methods on 7 problems. It defines "Predict-Then-Optimize" as predicting uncertain parameters and then solving a constrained optimization problem. Code is at github.com/PredOpt/predopt-benchmarks. Note: one bibliographic source lists volume 80 instead of 81. [verified this session] — [arXiv:2307.13565](https://arxiv.org/abs/2307.13565); [MLAnthology](https://mlanthology.org/jair/2024/mandi2024jair-decisionfocused)

**Learning inside the solver (branching / cutting)**
- Gasse et al. (NeurIPS 2019), "Exact Combinatorial Optimization with Graph Convolutional Neural Networks": a GCNN over the bipartite variable–constraint graph is trained by imitation learning of strong branching in SCIP. It improves over SCIP's default branching on set covering, combinatorial auctions, capacitated facility location and max independent set, and generalizes to larger instances than it was trained on. [prior knowledge, URL standard, details not re-checked] — [arXiv:1906.01629](https://arxiv.org/abs/1906.01629)
- Tang, Agrawal & Faenza (ICML 2020), "Reinforcement Learning for Integer Programming: Learning to Cut": RL selects Gomory cuts. [prior knowledge, URL standard] — [arXiv:1906.04859](https://arxiv.org/abs/1906.04859)
- Wang et al., hierarchical sequence/set model for cut selection: a bi-level RL policy in which the higher level picks how many cuts to add and the lower level picks which cuts. This is a solver-internal hierarchy. [verified this session, abstract level] — [arXiv:2404.12638](https://arxiv.org/abs/2404.12638)
- Nair et al. (DeepMind, 2020), "Solving Mixed Integer Programs Using Neural Networks": "Neural Diving" predicts partial assignments that SCIP completes, and "Neural Branching" imitates an ADMM-based expert. [prior knowledge, URL standard] — [arXiv:2012.13349](https://arxiv.org/abs/2012.13349)

**Learning which subproblem to hand to a solver (closest to the project)**
- Li, Yan & Wu (MIT, NeurIPS 2021), "Learning to Delegate for Large-scale Vehicle Routing": the method repeatedly picks a subproblem (a spatially local cluster of routes) and hands it to a black-box subsolver (LKH-3). A Transformer is trained to score candidate subproblems as a regression task, and spatial locality keeps the candidate set linear rather than exponential. Reported results: 10x–100x acceleration of state-of-the-art VRP solvers on 500–3000 customer instances (abstract), 7x–15x less time than LKH-3 (arXiv text), and **1.5x–2x speedup over heuristic or random subproblem selection**. The results generalize across VRP distributions, variants and subsolvers. Speedup figures differ between abstract versions. [verified this session] — [arXiv:2107.04139](https://arxiv.org/abs/2107.04139); [NeurIPS 2021](https://papers.nips.cc/paper/2021/hash/dc9fa5f217a1e57b8a6adeb065560b38-Abstract.html)
- Wu, Song, Cao & Zhang (NeurIPS 2021), "Learning Large Neighborhood Search Policy for Integer Programming": an RL policy acts as the LNS *destroy* operator (chooses which variables to free) and an IP solver (SCIP) repairs. It matches or beats SCIP in about 1/2 to 1/5 of the runtime and beats Gurobi within the same time limit on some benchmarks. The supplement reports smaller gaps than Gurobi on max independent set with a 20 s limit. Policies trained on small instances transfer to larger ones. Tested on 4 NP-hard benchmarks. [verified this session, abstract/supplement level] — [arXiv:2111.03466](https://arxiv.org/abs/2111.03466); [NeurIPS PDF](https://proceedings.neurips.cc/paper/2021/file/fc9e62695def29ccdb9eb3fed5b4c8c8-Paper.pdf)
- Song, Lanka, Yue & Dilkina (NeurIPS 2020), "A General Large Neighborhood Search Framework for Solving Integer Linear Programs": learns (by RL or imitation) how to decompose the variable set into subproblems that are solved by an off-the-shelf solver. [prior knowledge, URL standard] — [arXiv:2004.00422](https://arxiv.org/abs/2004.00422)
- Funk et al., "Graph-based Reinforcement Learning meets Mixed Integer Programs: An application to 3D robot assembly discovery": a 3-level hierarchy in which a MIP chooses block types and final poses, and its output guides the exploration of a lower-level RL policy. The authors report performance and robustness gains compared to an unstructured end-to-end approach. The MIP is on top here, the inverse of the project's design, but it is direct evidence that structured solver+RL beats end-to-end RL on a constructive spatial assembly task. [verified this session, abstract level] — [TU Darmstadt PDF](https://www.ias.informatik.tu-darmstadt.de/uploads/Team/NiklasFunk/GNN_meets_MILP_v1.pdf)
- Clarke & Stellato (Dec 2025): learned hierarchical decomposition of MIPs into higher-level and lower-level problems. Not RL. They warn that a poor choice of higher-level variables can make the lower-level problem infeasible, which also applies to an RL agent picking a region or line the oracle cannot realize. [verified this session, abstract level; arXiv ID from search result] — [arXiv:2512.03547](https://arxiv.org/html/2512.03547v1)
- Cappart et al. (AAAI 2021), "Combining Reinforcement Learning and Constraint Programming for Combinatorial Optimization": a DRL-learned value/policy is used as the branching heuristic inside a CP solver. [prior knowledge, URL standard] — [arXiv:2006.01610](https://arxiv.org/abs/2006.01610)

**End-to-end neural combinatorial optimization (the alternative to solver-in-the-loop)**
- Khalil, Dai et al. (NeurIPS 2017), "Learning Combinatorial Optimization Algorithms over Graphs" (S2V-DQN): DQN with graph embeddings greedily builds solutions to MVC, MaxCut and TSP. This is the DQN precedent for combinatorial construction. [prior knowledge, URL standard] — [arXiv:1704.01665](https://arxiv.org/abs/1704.01665)
- Bello, Pham, Le, Norouzi & Bengio (2016), "Neural Combinatorial Optimization with Reinforcement Learning": a pointer network trained with policy gradient on TSP and knapsack. [prior knowledge, URL standard] — [arXiv:1611.09940](https://arxiv.org/abs/1611.09940)
- Kool, van Hoof & Welling (ICLR 2019), "Attention, Learn to Solve Routing Problems!": a Transformer encoder-decoder trained with REINFORCE and a greedy rollout baseline, on TSP, VRP, OP and PCTSP. On TSP100 it still has an optimality gap of a few percent versus Concorde (roughly 4.5% greedy, 2.3% sampling, from memory; verify). [prior knowledge; numbers not re-checked] — [arXiv:1803.08475](https://arxiv.org/abs/1803.08475)
- Kwon et al. (NeurIPS 2020), POMO: "Policy Optimization with Multiple Optima" uses multiple start nodes as a shared baseline plus instance augmentation. It cut the TSP100 gap to roughly 0.1–0.2% (from memory; verify). [prior knowledge; numbers not re-checked] — [arXiv:2010.16011](https://arxiv.org/abs/2010.16011)
- RL-MILP Solver (2024): an end-to-end RL/GNN method that generates complete feasible MILP solutions without delegating to a solver. It reports optimal solutions on a small dataset and less than 1% gap on larger ones. The authors call the solver-completion approach "partial end-to-end learning". [verified this session, abstract level] — [arXiv:2411.19517](https://arxiv.org/abs/2411.19517)

**Optimization layers / predict-then-optimize**
- Amos & Kolter (ICML 2017), OptNet: differentiable QP layers inside networks. [prior knowledge, URL standard] — [arXiv:1703.00443](https://arxiv.org/abs/1703.00443)
- Elmachtoub & Grigas, "Smart 'Predict, then Optimize'" (SPO+ loss; Management Science 2022). [prior knowledge, URL standard] — [arXiv:1710.08005](https://arxiv.org/abs/1710.08005)
- Wilder, Dilkina & Tambe (AAAI 2019), "Melding the Data-Decisions Pipeline": decision-focused learning for combinatorial problems via LP relaxation. [prior knowledge, URL standard] — [arXiv:1809.05504](https://arxiv.org/abs/1809.05504)
- Vlastelica et al. (ICLR 2020), "Differentiation of Blackbox Combinatorial Solvers": gradients through any black-box solver via interpolation. A natural citation for an "end-to-end through the cached oracle" extension. [prior knowledge, URL standard] — [arXiv:1912.02175](https://arxiv.org/abs/1912.02175)

**Hierarchical RL where options are executed by planners**
- Sutton, Precup & Singh (AIJ 1999), the options framework (semi-MDPs). This is the formal basis for "a DQN action = a temporally extended option executed by the oracle". [prior knowledge, URL standard] — [DOI:10.1016/S0004-3702(99)00052-1](https://doi.org/10.1016/S0004-3702(99)00052-1)
- PEORL (Yang et al., IJCAI 2018): a symbolic planner produces a plan that is mapped to a sequence of options, and HRL learns to execute them. Learned experience feeds back into the planner. It reportedly outperforms RL and HRL agents on tabular domains such as Taxi. [verified this session, abstract/secondary summary] — [arXiv:1804.07779](https://arxiv.org/abs/1804.07779); [IJCAI](https://www.ijcai.org/proceedings/2018/675)
- SDRL (Lyu et al., AAAI 2019): a planner–controller–meta-controller architecture. A symbolic planner sequences subtasks, DRL learns subpolicies, and the learned values are fed back to improve the plan. The baseline is hierarchical DQN. [verified this session, secondary summary] — [AAAI PDF](https://cdn.aaai.org/ojs/5134/5134-13-8197-1-10-20190710.pdf)
- Note the inversion: in PEORL/SDRL the *planner* is on top and RL executes. In the project, RL is on top and an exact solver executes, which matches Learning to Delegate and RL-LNS more closely.

**Games**
- Factorio Learning Environment (Hopkins, Bakler & Khan; NeurIPS 2025 Datasets & Benchmarks): LLM agents write programs against a Factorio API. In open-play they discover strategies such as electric drilling but fail at complex automation (e.g., electronic circuits), and the authors say models lack spatial reasoning. Agents call high-level API primitives (place entity, connect entities with belts) whose pathing is handled programmatically. This is a "high-level decider + programmatic executor" analogue in the closest game genre. [verified this session, abstract level] — [arXiv:2503.09617](https://arxiv.org/abs/2503.09617); [NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/75f3a62e55187bc3e5e5961fa2a46bcf-Abstract-Datasets_and_Benchmarks_Track.html)

### Inferences
- The project's design (DQN chooses region/line/wait, the CP-SAT/LP/A* oracle executes) is structurally a semi-MDP with solver-executed options. The tightest precedents are Learning to Delegate (learned subproblem *selection* + exact/heuristic subsolver) and RL-LNS (learned destroy + solver repair). Both show learned selection beats random/heuristic selection by a meaningful but not huge margin (about 1.5–2x in Learning to Delegate). This gives a realistic expectation for how much a DQN over a random/greedy high-level policy can gain, and suggests including a greedy "develop richest region first" baseline, not just random.
- Evidence that hybrid beats end-to-end RL is mostly indirect. End-to-end neural CO (Kool, POMO) still trails Concorde/LKH on classical problems. Funk et al. report structured MIP+RL beating unstructured end-to-end RL on assembly. The prior Mindustry tile-level RL failing to beat random fits the general finding that end-to-end RL struggles with constructive, sparse-reward structure building.
- Infeasibility of a chosen high-level action (Clarke & Stellato's warning) should be handled explicitly, e.g., by action masking from cached oracle feasibility.

### Gaps
- I found no paper that directly ablates "RL high-level + exact solver low-level" against "end-to-end RL on the same primitive action space" in a game or construction setting. Funk et al. is the nearest, and its hierarchy is inverted.
- I found no published RL work on Mindustry, and no RL (as opposed to LLM) work on Factorio belt/factory layout, in this session's searches.
- Exact numeric gaps for Kool/POMO and the Gasse speedups were not re-read this session.

---

## Q2. Learning for chip placement: Google RL floorplanning and its controversy, MaskPlace, ChiPFormer, DREAMPlace, and what beats what

### Takeaway
RL macro placement (Mirhoseini et al., Nature 2021) is the flagship "RL for layout" result, but it is contested. Independent reassessment (Cheng, Kahng et al.) finds a well-tuned simulated annealing baseline beats Circuit Training on proxy cost in 6 of 9 cases at roughly 20x less compute, and commercial macro placers win on routed wirelength. Simple black-box optimization (WireMask-BBO) beats the RL placer MaskPlace. Analytical placers (DREAMPlace) remain the industrial workhorse. This supports the project's choice to give placement to an optimizer rather than RL.

### Cited Findings
- Mirhoseini et al., "A graph placement methodology for fast chip design", Nature 594 (2021): an RL policy places macros sequentially on a grid and standard cells are placed by force-directed methods. They claim superhuman or comparable floorplans in under 6 hours and use in Google TPU. [prior knowledge for details; URL standard] — [Nature](https://www.nature.com/articles/s41586-021-03544-w)
- Nature put an Editor's Note on the paper in Sept 2023 saying its performance claims had "been called into question". In Sept 2024 the note was removed and an authors' Addendum was published. The authors say Nature's review concluded an Addendum (not a Correction) was appropriate. Critics, including Igor Markov, say "none of the major concerns" were addressed, and a related News & Views commentary was retracted by its author. Whether this counts as vindication is disputed. [verified this session via secondary sources] — [Retraction Watch](https://retractionwatch.com/?p=127920); [CACM, Markov](https://cacm.acm.org/research/reevaluating-googles-reinforcement-learning-for-ic-macro-placement); [arXiv:2411.10053](https://arxiv.org/abs/2411.10053)
- Cheng, Kahng, Kundu, Wang & Wang, "An Updated Assessment of Reinforcement Learning for Macro Placement" (invited ISPD 2023 paper; arXiv v3 Mar 2026 says it was accepted to IEEE TCAD) [verified this session]:
  - SA (with go-with-the-winners and multi-threading) has the best proxy cost in 6 of 9 cases, CT-AC (AlphaChip checkpoint) in 2 of 9, and CT-Scratch in 1 of 9. Example, Ariane NG45 proxy cost: SA 0.801, CT-AC 0.820, CT-Scratch 0.848, Human 1.164, CMP (Cadence concurrent macro placer) 1.270, RePlAce 1.465.
  - CT-AC has better TNS (timing) than SA in 6 of 9 cases. SA gives better routed wirelength than CT-AC in 7 of 9. CMP is generally best on routed wirelength (e.g., 34% lower than CT-AC on BlackParrot GF12). Human experts beat CT-AC on most metrics for the large BlackParrot/MemPool designs.
  - Compute: CT takes 36–188 h on 8 V100 + 576 CPU threads. SA takes about 10–12 h on 80 threads, CMP under 2 h, RePlAce under 1 h on 1 thread. BlackParrot NG45 is about 19–21k CPU-hours for CT versus about 896 for SA and 2.6 for CMP.
  - Pre-training: benefits are shown only in runtime/proxy cost, not PPA, and pre-training convergence is limited by dataset diversity.
  - Data, flows and scripts are public in the MacroPlacement GitHub repo.
  — [arXiv:2302.11014](https://arxiv.org/abs/2302.11014); [HTML v3](https://arxiv.org/html/2302.11014v3)
- Goldie, Mirhoseini & Dean, "That Chip Has Sailed: A Critique of Unfounded Skepticism Around AI for Chip Design" (arXiv Nov 2024) is the rebuttal. It argues Cheng et al. skipped pre-training, used far less compute, did not train to convergence and used unrepresentative test cases. It cites AlphaChip use in three TPU generations and the Axion CPU, and an independent replication inside Google. [verified this session, abstract level] — [arXiv:2411.10053](https://arxiv.org/abs/2411.10053)
- Lai et al. (NeurIPS 2022), MaskPlace: RL placement with pixel-level visual masks (position/wire masks) as state. It reports 60–90% wirelength reduction against prior RL and guarantees zero overlaps (self-reported). [verified this session, via secondary summary] — [arXiv:2211.13382](https://arxiv.org/abs/2211.13382)
- Lai et al. (ICML 2023), ChiPFormer: offline RL with a Decision Transformer pre-trained on fixed placement data and then fine-tuned. On 12 unseen circuits it averages 18 min of placement time, with 65% lower HPWL and 97% lower runtime than GraphPlace. It reports 10–30x runtime reduction on two RTX 3090s. Per a secondary review, ChiPFormer with 300 rollouts beats MaskPlace with 3k rollouts in 10 of 12 tasks. [verified this session, abstract + secondary summary] — [PMLR](https://proceedings.mlr.press/v202/lai23c.html); [arXiv:2306.14744](https://arxiv.org/abs/2306.14744)
- Shi, Xue, Song & Qian (NeurIPS 2023), WireMask-BBO: a wire-mask-guided greedy decoder combined with simple black-box optimizers (random search, Bayesian optimization, a (1+1)-EA). WireMask-EA gives the best placement in 6 of 7 benchmarks and surpasses MaskPlace in 8 minutes on average. It can also refine existing placements, improving HPWL by up to 50%. The authors stress that even simple BBO beats previous RL methods. [verified this session] — [arXiv:2306.16844](https://arxiv.org/abs/2306.16844); [NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/15d6717f8bb33b3a74df26ce1eee0b9a-Abstract.html)
- Lin et al. (DAC 2019), DREAMPlace: casts analytical global placement as neural-network training on GPU (PyTorch), with wirelength + density objectives. It reports large speedups over CPU analytical placers at similar quality. [prior knowledge, details not re-checked] — [DOI:10.1145/3316781.3317803](https://doi.org/10.1145/3316781.3317803); [GitHub](https://github.com/limbo018/DREAMPlace)

### Inferences
- The placement literature's main lesson for the proposal is that once a good non-learned optimizer exists (SA, analytical, BBO with a smart greedy decoder), RL that places primitives one by one has a hard time beating it per unit of compute. That supports giving drill placement to CP-SAT and keeping RL at the "what/when" level.
- WireMask-BBO's design (a greedy decoder handles feasibility and local geometry while an outer optimizer searches over coarse choices) is structurally close to the project's split.
- The controversy itself is citable as a methodological warning: use strong non-learned baselines (greedy, SA, random high-level policy plus the same oracle) and report compute.

### Gaps
- The final text of Nature's 2024 Addendum and Nature's own statement were not read directly. The outcome claims come from the authors and secondary reporting.
- AutoDMP (NVIDIA, DREAMPlace-based macro placement with Bayesian optimization) appears in the MacroPlacement repo but was not verified this session.

---

## Q3. Learning for facility/warehouse layout, routing (VLSI, PCB, maze/path)

### Takeaway
DRL for facility layout is an active but methodologically weak literature: mostly DQN/PPO on grid images with action masking, usually without head-to-head comparisons against strong metaheuristics. DRL for VLSI global routing (Liao et al.) beats a sequential A* baseline only on small synthetic grids. Production routers still rely on maze routing (Lee/A*) with rip-up-and-reroute / negotiated congestion. In PCB tools, RL is often confined to a sub-decision while A* does the routing. Net effect: classical routing should do the "how", which matches the project's A*/MCF oracle.

### Cited Findings
**Facility layout (FLP) with DRL**
- "Deep reinforcement learning for layout planning – An MDP-based approach for the facility layout problem" (Manufacturing Letters, 2023): PPO, A2C and DQN improve layouts for material-handling cost from a layout image + reward, with claimed transfer without retraining. [verified this session, abstract level] — [AMiner record](https://aminer.org/pub/653239bd939a5f40827eb166/deep-reinforcement-learning-for-layout-planning-an-mdp-based-approach-for-the)
- Ikeda et al. (ICAART 2023), "Automatic Facility Layout Design System Using Deep Reinforcement Learning": DQN-based, reporting better unit relationships than a prior RL system. It notes that FLP is NP-hard and traditionally solved with GA/SA. [verified this session, abstract level] — [SciTePress PDF](https://www.scitepress.org/Papers/2023/116785/116785.pdf)
- Zhao & Duan (Processes 2024), "Workshop Facility Layout Optimization Based on Deep Reinforcement Learning": the dual-objective layout is decomposed into subproblems and solved with an improved pointer network and neighborhood parameter transfer. [verified this session, abstract level] — [MDPI](https://mdpi.com/2227-9717/12/1/201)
- Lee et al. (J. Computational Design and Engineering, vol. 13 no. 1): semiconductor fab layout via Double DQN with action masking for manufacturing constraints. [verified this session, abstract level; year 2025/2026 unclear] — [OUP](https://academic.oup.com/jcde/article/13/1/174/8373815)
- Search results did not show head-to-head benchmarks of these DRL FLP methods against strong metaheuristics or exact MIP. [verified this session, absence noted] — same sources as above.

**VLSI routing with RL**
- Liao, Zhang, Dong, Póczos, Shimada & Kara, "A Deep Reinforcement Learning Approach for Global Routing" (arXiv 2019; ASME J. Mechanical Design 2020): a DQN routes nets and pins jointly. It reportedly beats a sequential A* baseline on small parameterized synthetic problem sets and claims to be the first DRL formulation of global routing. Follow-ups with DDQN and Nesterov quasi-Newton training report better wirelength and convergence. [verified this session, abstract level] — [arXiv:1906.08809](https://arxiv.org/abs/1906.08809); [IEICE NOLTA follow-up](https://www.jstage.jst.go.jp/article/nolta/12/3/12_323/_article)

**PCB routing / placement**
- InstaDeep's DeepPCB is a commercial RL-based PCB placement and routing service. Agent actions are trace extensions, vias, completing nets and ripping up traces, and the vendor says reward design is the main difficulty. I found no independent benchmarks against human designers or other tools, and most details are vendor marketing. [verified this session; vendor source] — [DeepPCB explainer](https://deeppcb.ai/reinforcement-learning-pcb-routing-explained/); [PCD&F news](https://www.pcdandf.com/pcdesign/index.php/editorial/menu-new-indust-prod/17292-instadeep-releases-deeppcb-ai-pcb-routing-platform)
- In a 2026 ISQED paper on security-aware PCB routing, RL makes only a sub-decision (test point insertion) while **A\* does the routing**, an "RL decides what, classical planner decides how" split. [verified this session via search snippet only; flag] — [ISQED 2026 session](https://isqed.org/English/Archives/2026/Technical_Sessions/131.html)
- MIT M.Eng. thesis: RL places components on a canvas with no overlaps or crossings, restricted to ring placements. [verified this session, snippet] — [DSpace@MIT](https://dspace.mit.edu/handle/1721.1/139247)
- 2025 SPIE paper: DQN for PCB escape routing, modeled as an MDP. [verified this session, snippet] — [SPIE](https://remotesensing.spiedigitallibrary.org/conference-proceedings-of-spie/13510/135101B/Escape-routing-using-deep-reinforcement-learning/10.1117/12.3058004.full)

### Inferences
- Across FLP, VLSI routing and PCB, end-to-end DRL papers mostly evaluate on small instances or against weak baselines. The stronger engineering pattern is RL for a coarse or sub-decision plus a classical router (A*/maze) for geometry, as in the ISQED example, DeepPCB's rip-up actions, and the FLE API.
- Mindustry conveyor routing on a 4-connected grid with obstacles is essentially VLSI-style single-layer maze routing. It is reasonable to cite Lee/A* plus rip-up-and-reroute / negotiated congestion (PathFinder) as the classical method the oracle implements.

### Gaps
- No RL-for-warehouse-layout paper was verified this session (searches were spent elsewhere). The report writer should not assert specific warehouse-layout RL results without further search.
- Strong 2023–2026 learned routers (e.g., GNN-guided or diffusion-based global routing at ISPD/DAC/ICCAD) were not verified this session.

---

## Q4. Classical OR references to cite (complexity and methods behind the oracle)

### Takeaway
Standard citations exist for every oracle component: set packing and knapsack are NP-complete (Karp 1972), integral multi-commodity flow is NP-complete even with 2 commodities (Even–Itai–Shamir 1976) while fractional MCF is an LP, maze routing and A* are classical, rip-up-and-reroute and negotiated congestion are the VLSI routing standards, and Lagrangian relaxation is the classic decomposition tool. Facility layout has well-known surveys.

### Cited Findings
These are all prior knowledge. DOIs are standard, but the specific DOI strings were not re-resolved this session; flag for a quick check.
- Karp (1972), "Reducibility Among Combinatorial Problems": the 21 NP-complete problems include set packing and knapsack. — [DOI:10.1007/978-1-4684-2001-2_9](https://doi.org/10.1007/978-1-4684-2001-2_9)
- Garey & Johnson (1979), *Computers and Intractability*: the standard NP-completeness reference (book; no free URL). — [WorldCat/Publisher listing via Google Books](https://books.google.com/books?id=fjxGAQAAIAAJ) [URL unverified]
- Even, Itai & Shamir (1976), "On the Complexity of Timetable and Multicommodity Flow Problems", SIAM J. Computing 5(4): integral 2-commodity flow is NP-complete. Fractional MCF is solvable by LP. — [DOI:10.1137/0205048](https://doi.org/10.1137/0205048)
- Lee (1961), "An Algorithm for Path Connections and Its Applications" (maze routing, BFS on a grid). — [DOI:10.1109/TEC.1961.5219222](https://doi.org/10.1109/TEC.1961.5219222)
- Hart, Nilsson & Raphael (1968), "A Formal Basis for the Heuristic Determination of Minimum Cost Paths" (A*). — [DOI:10.1109/TSSC.1968.300136](https://doi.org/10.1109/TSSC.1968.300136)
- Nair (1987), "A Simple Yet Effective Technique for Global Wiring", IEEE TCAD: the classic rip-up-and-reroute reference. — [DOI:10.1109/TCAD.1987.1270243](https://doi.org/10.1109/TCAD.1987.1270243) [DOI unverified]
- McMurchie & Ebeling (1995), "PathFinder: A Negotiation-Based Performance-Driven Router for FPGAs": negotiated congestion, i.e., iterative rip-up with history costs. — [DOI:10.1145/201310.201328](https://doi.org/10.1145/201310.201328) [DOI unverified]
- Fisher (1981), "The Lagrangian Relaxation Method for Solving Integer Programming Problems", Management Science 27(1). — [DOI:10.1287/mnsc.27.1.1](https://doi.org/10.1287/mnsc.27.1.1)
- Drira, Pierreval & Hajri-Gabouj (2007), "Facility layout problems: A survey", Annual Reviews in Control 31(2). — [DOI:10.1016/j.arcontrol.2007.04.001](https://doi.org/10.1016/j.arcontrol.2007.04.001)
- Meller & Gau (1996), "The facility layout problem: recent and emerging trends and perspectives", J. Manufacturing Systems. — [Google Scholar search](https://scholar.google.com/scholar?q=Meller+Gau+1996+facility+layout+problem+recent+and+emerging+trends) [DOI not verified]
- Google OR-Tools CP-SAT solver (the project's ILP engine). — [OR-Tools docs](https://developers.google.com/optimization/cp/cp_solver)

### Inferences
- The proposal can justify the oracle's design and its caching precisely from these results. Drill placement (set packing + budget knapsack) and integral conveyor routing (integral MCF) are NP-hard, so exact solves per RL step are expensive. That motivates (a) precomputing and caching oracle outputs per (region, budget) and (b) using sequential A* with rip-up-and-reroute or an LP relaxation as a heuristic routing fallback.

### Gaps
- The DOIs for Nair 1987, PathFinder and Meller & Gau, and the Garey & Johnson listing, were not resolved this session.

---

## Q5. Which works most resemble "agent decides what/when, solver decides how", and what is the gap relative to the project?

### Takeaway
The closest analogues are Learning to Delegate (learned subproblem choice + LKH-3), RL-guided LNS (RL picks what to re-optimize, SCIP/Gurobi repairs), options-based HRL with planners (PEORL/SDRL, inverted roles), and agentic game environments with programmatic executors (Factorio Learning Environment). None of them combine a value-based RL agent choosing *spatial development projects* in a resource-constrained factory game with *cached exact CP-SAT/LP/MCF* executors, so that combination is the project's novelty.

### Cited Findings
- Learning to Delegate: learned selection of which subproblem to send to a solver, 1.5–2x better than random/heuristic selection. — [arXiv:2107.04139](https://arxiv.org/abs/2107.04139)
- RL-LNS: RL destroy + solver repair beats SCIP at 1/2–1/5 the time and Gurobi within the same time limit on some benchmarks. — [arXiv:2111.03466](https://arxiv.org/abs/2111.03466)
- Funk et al.: structured MIP+RL beats unstructured end-to-end RL on spatial assembly. — [TU Darmstadt PDF](https://www.ias.informatik.tu-darmstadt.de/uploads/Team/NiklasFunk/GNN_meets_MILP_v1.pdf)
- PEORL/SDRL: options/subtasks with planners outperform flat RL/HRL in their (small) domains. — [arXiv:1804.07779](https://arxiv.org/abs/1804.07779); [AAAI PDF](https://cdn.aaai.org/ojs/5134/5134-13-8197-1-10-20190710.pdf)
- Placement: classical/BBO optimizers match or beat RL that places primitives (Cheng et al.; WireMask-BBO). — [arXiv:2302.11014](https://arxiv.org/abs/2302.11014); [arXiv:2306.16844](https://arxiv.org/abs/2306.16844)
- FLE: LLM agents calling high-level placement/connection APIs in Factorio still fail at complex automation and lack spatial reasoning. — [arXiv:2503.09617](https://arxiv.org/abs/2503.09617)

### Inferences
Gaps relative to the project, as positioning points for the proposal:
1. **Domain**: no prior work applies solver-in-the-loop RL to an automation/factory-building game. FLE uses LLMs, not RL, and has no exact optimization oracle.
2. **Granularity**: prior game-RL (including the earlier Mindustry project) acts at tile level. The project acts at project/region level, analogous to the jump from per-primitive RL placement to subproblem-selection methods.
3. **Executor type**: Learning to Delegate and RL-LNS use solvers to *improve an existing solution*. The project uses solvers to *construct* structures (drill sets, conveyor networks) inside a sequential economy with budget and time, a semi-MDP with temporally extended, solver-executed options.
4. **Caching**: solver-result caching for RL training speed is an engineering contribution with no direct precedent found here. Learning to Delegate similarly precomputes subsolver outcomes to build its regression training set, which is a fair citation.
5. **Evaluation recommendation** (drawn from the AlphaChip controversy): compare against random-high-level + oracle, greedy-high-level + oracle, and tile-level RL, and report compute.

### Gaps
- I found no direct empirical comparison in a game of hierarchical RL+exact solver versus end-to-end RL on the same task. The proposal can frame this ablation as one of its own contributions.
- Not checked this session: RL for warehouse layout, recent learned global routers (2024–2026 ISPD/ICCAD), "Search on the Replay Buffer" (Eysenbach et al. 2019, [arXiv:1906.05253](https://arxiv.org/abs/1906.05253), prior knowledge, graph search over RL subgoals), and AutoDMP.
