# Prior work: AI / ML / RL / optimization applied to Mindustry (state as of 11 Nov 2026)

Scope reminder: the project is a DQN with a fully convolutional spatial Q-map that picks *which ore region to develop / which production line to build / wait* under a resource budget. An optimization oracle (ILP/CP-SAT drill placement, LP production planning, A* conveyor routing) builds the layout, and a simplified steady-state flow simulator stands in for the game. Factory side only, no combat.

Method note: GitHub was searched through the public search API (queries "mindustry" + reinforcement / ai / neural / optimizer / schematic generator / drill placement / ratio calculator / rl / agent / mcp / llm), and READMEs plus key code files were read from raw.githubusercontent.com. Academic coverage came from arXiv, Semantic Scholar, OpenAlex and web search. Game facts were read directly from Anuken/Mindustry source at master commit `1a22b880` (4 Nov 2026) and the tags `v160.7` (latest release, 8 Oct 2026), `v159.7` and `v146`. Unauthenticated GitHub search hit rate limits, so three planned queries ("mindustry msav python", "mindustry map generator", "mindustry layout") never ran (see Gaps).

---

## Q1. Which GitHub repos, mods, bots, papers or posts apply RL, ML, search or optimization to Mindustry?

### Takeaway
Every RL attempt on Mindustry is a hobby or student GitHub project from 2023 to 2026, and none has a learned agent that beats a trivial baseline. The most mature is yamakajump/mindustry-ai. Its own measurement is that the trained PPO-style agent ("Beta") does **not** clear a masked-random floor (−9.52 vs −9.25 reward, 0/12 solved on held-out worlds). The authors give the reason as "value lives in connected structures": a policy placing one tile at a time almost never builds a working drill-to-core chain. They responded by splitting the problem: a search (GA in mindustry-forge) finds the structures, and a learned policy only decides *where/when* to stamp them. That split is architecturally the closest thing to this project. It differs in using GA plus real-game evaluation, not ILP/LP/A*, and a factored PPO policy on the real game, not a DQN spatial Q-map on a flow simulator.

### Cited Findings

**A. yamakajump/mindustry-ai (most mature RL work; closest in spirit)**
- Self-description: "Reinforcement learning environment and agents that learn to play Mindustry, with visual training replays". 3 stars, created 23 Aug 2026, last push 26 Aug 2026, GPL-3.0, status badge "early development" — [GitHub](https://github.com/yamakajump/mindustry-ai)
- Architecture: a JVM plugin inside the headless Mindustry server, driven over a socket from a Python Gymnasium env. The action space is factored into dependent heads, each masked to legal choices computed by the engine. Observations are 14 spatial channels plus scalars. Pinned to Mindustry v159.7 — [README](https://github.com/yamakajump/mindustry-ai)
- Measured throughput: 592x realtime per instance on an empty map, 4,806x across 24 instances, 2,247 decisions/s over the bridge, 481 steps/s with an 896 KB observation tensor — [README](https://github.com/yamakajump/mindustry-ai)
- Training worlds: Serpulo has 272 sectors, 194 of them procedurally generated. They train on 147 generated worlds (filtered by the game's threat estimate) and hold back one fifth for evaluation — [README](https://github.com/yamakajump/mindustry-ai)
- Reward design: a "ladder of firsts" (first drill, first conveyor, first machine-delivered ore, ...), each paid once per episode, plus per-unit reward for ore delivered to the core *by machine* (via `handleItem`). Hand-mined ore pays one tenth. This replaced a potential-based shaping that was "provably safe and measurably inert" — [README](https://github.com/yamakajump/mindustry-ai)
- T1 copper task (reach 250 copper in 450 decisions), direct mode: Random 0/5 solved (−1.98), Masked random 0/5 (−2.00), scripted "Alpha" 2/5 (+4.12). Embodied mode: masked random final copper 0, embodied Alpha 192 — [README](https://github.com/yamakajump/mindustry-ai)
- **Headline negative result:** "Beta" trained about 1.3M steps over 406 generations on 147 worlds. On held-out worlds (12 episodes) beta-best scored −9.52 reward, 0.0 delivered by machine, 0/12 solved, against masked random at −9.25, 0.0 and 0/12. "It does not clear the random floor." — [README](https://github.com/yamakajump/mindustry-ai)
- Diagnosis: across 177 archived episodes there were 4,481 drills and 5,719 conveyors placed, but only **1** episode where tiles ever connected end to end from drill to core. "a ten-tile conveyor line is one chance in a million on rotations alone"; expected complete lines per episode is 0.002 — [README](https://github.com/yamakajump/mindustry-ai); [Decision 15](https://github.com/yamakajump/mindustry-ai/blob/HEAD/docs/decisions/0015-search-for-structures-learn-where-to-put-them.md)
- Decision 15, "Search for the structures, learn where to put them" (24 Aug 2026), splits the work into (1) discovery by search in mindustry-forge and (2) a learned policy for "which world, which patch, when to expand, when to defend". It cites Reid et al. 2021 (arXiv 2102.04871), where search beat general-purpose learning on Factorio's transport-belt problem — [Decision 15](https://github.com/yamakajump/mindustry-ai/blob/HEAD/docs/decisions/0015-search-for-structures-learn-where-to-put-them.md)
- Genome comparison inside that search: a "cells" genome (one square at a time) delivered 0 ore after 25 generations (0/40 delivering). A "parts" genome (whole drills and lines, with rotations derived from travel direction) delivered 30 ore, with 17/40 delivering and still climbing — [Decision 15](https://github.com/yamakajump/mindustry-ai/blob/HEAD/docs/decisions/0015-search-for-structures-learn-where-to-put-them.md)
- The searched structures come back as a single `stamp` action. The same structure delivers **0** when stamped at random tiles and about 195 when stamped where the ore is, which the authors read as "the value is in the decision" of where to place — [README](https://github.com/yamakajump/mindustry-ai)
- The forge-discovered layout from "get copper to the edge" was a vertical conveyor trunk fed by drills on both sides. On 3 unseen worlds it beat the hand-written baseline on all three while using half the blocks per unit delivered — [README](https://github.com/yamakajump/mindustry-ai)
- No published result yet shows the stamp-based learned policy beating random. The roadmap still lists "Beta ... does not yet clear the random floor" — [README](https://github.com/yamakajump/mindustry-ai)
- The README's own "Prior art" table: mindustry-ia-inteface-mod (5 days, abandoned), ReinforcementLearning_MindustryMod (1 day), SLAIdustry (empty repo), Mindustry-Mate (dead since 2023), Mindustry-MCP (LLM, no learning) — [README](https://github.com/yamakajump/mindustry-ai)
- Fork: penguiney/1151-mindustry-RL (created 22 Oct 2026) is a Chinese-language fork whose stated goal is training Beta on the Ground Zero `GZ_capture` task (survive past wave 10). That target includes combat — [GitHub](https://github.com/penguiney/1151-mindustry-RL)

**B. yamakajump/mindustry-forge (companion structure search, now a schematic analyser)**
- "Mindustry schematics whose numbers were measured by running the game, not claimed." 2 stars, created 24 Aug 2026, pushed 10 Nov 2026, AGPL-3.0, live at mindustryforge.com — [GitHub](https://github.com/yamakajump/mindustry-forge)
- Decision 15 describes the search: a population of layouts, each stamped into a real game and scored on what it delivers to the core, evolved by selection, crossover and mutation — [Decision 15](https://github.com/yamakajump/mindustry-ai/blob/HEAD/docs/decisions/0015-search-for-structures-learn-where-to-put-them.md)
- The public repo today is mostly a schematic *analyser*. It parses `.msch`, builds a flow graph, solves a steady state "by maximum flow" (`bilan.js`), and has a separate tick-by-tick engine (`engine/`) that is validated against a headless-server bench. "Largest disagreement: 0.00%, over 164 recorded scenarios" (engine against bench, 28 Aug 2026) — [README](https://github.com/yamakajump/mindustry-forge)
- An honest gap that matters directly for this project: the steady-state max-flow report ignores power, and against the measured game "88 scenarios compared ... agree within 20%: 49; the throughput is wrong: 27; right throughput, wrong container: 12" — [README](https://github.com/yamakajump/mindustry-forge)
- The `.msch` parser follows `Schematics.write` / `TypeIO` from v159.7 — [README](https://github.com/yamakajump/mindustry-forge)

**C. AnotherCreatorAnonymous/Mindustry_IA**
- "Desarrollo de un agente de Inteligencia Artificial completamente autónomo para el videojuego Mindustry, basado en Aprendizaje por Refuerzo." Created 11 Aug 2026, last push 21 Sep 2026, 0 stars, README marked WIP — [GitHub](https://github.com/AnotherCreatorAnonymous/Mindustry_IA)
- Architecture: a Java bridge mod (`AgentBridge.java`) in a Dockerized headless server, talking over TCP to a Python Gymnasium env (`Entorno_Mindustry.py`) — [README](https://github.com/AnotherCreatorAnonymous/Mindustry_IA)
- Algorithm: stable-baselines3 `DQN("MlpPolicy", ...)` in `Agente/Entrenar_Agente.py`. The env reward is −1 per step and +1000 on reaching a target, and `info` carries `distancia_restante` and an `objetivo` taken from a minerals list. So the task is a drone navigating to ore, not factory building — [Entrenar_Agente.py](https://github.com/AnotherCreatorAnonymous/Mindustry_IA/blob/HEAD/Agente/Entrenar_Agente.py); [Entorno_Mindustry.py](https://github.com/AnotherCreatorAnonymous/Mindustry_IA/blob/HEAD/Agente/Entorno_Mindustry.py)
- No results or evaluation are reported in the README — [README](https://github.com/AnotherCreatorAnonymous/Mindustry_IA)

**D. RaptorNava/ReinforcementLearning_MindustryMod**
- "AI agent is learning to create effective ways to deliver copper to core using drills and conveyors." PPO with LSTM. Last push 14 May 2026, 1 star — [GitHub](https://github.com/RaptorNava/ReinforcementLearning_MindustryMod)
- It includes a **fast pure-Python simulator** (`mindustry_sim.py`): a 256×256 map regenerated every episode, about 18% water and 12% copper; 2×2 drills at 0.09 copper/s per covered tile; 1×1 conveyors (capacity 3, 4.2 items/s); delivery only through an unbroken drill-to-core chain. Observation is 8×43×43 egocentric; actions are 7 types × relative (rx, ry). It claims 500–2000+ episodes/h in the simulator against about 20/h in the real game over WebSocket — [README](https://github.com/RaptorNava/ReinforcementLearning_MindustryMod)
- The reward is heavily shaped (+2 for a drill on copper, +0.5 for a connected conveyor, +5 per copper delivered, and so on). The README records instability (val_loss above 900) and a v4 rewrite around a "core proximity" signal. No result against a baseline was found — [README](https://github.com/RaptorNava/ReinforcementLearning_MindustryMod)
- The yamakajump prior-art table lists its lifespan as "1 day ... Never went further" — [mindustry-ai README](https://github.com/yamakajump/mindustry-ai)

**E. ZeleniyKustik/NM = GreenBushy/NM ("Neural Module")**
- A Mindustry *schematic* that simulates and trains a neural network inside the game with logic processors. It needs the "infinite Processor V7" mod, trains an MLP with Hinton's Forward-Forward algorithm (arXiv 2212.13345), and supports tanh only. Created 7 Dec 2023, last push 22 Aug 2024, 3 stars — [GitHub](https://github.com/GreenBushy/NM)
- The ZeleniyKustik/NM raw README is byte-identical to GreenBushy/NM, and the API returns no separate repo for ZeleniyKustik, so it is probably a renamed account or a redirect (inference) — [GreenBushy/NM](https://github.com/GreenBushy/NM)
- It does not play the game. It shows ML computation inside mlog — [README](https://github.com/GreenBushy/NM)

**F. Other RL / agent attempts (all early or abandoned)**
- LyeZinho/mindustry-ia-inteface-mod: a TCP socket mod exposing game state to "RL agents and AI systems". The Python package contains `rl/policy_net.py`, `rl/trainer.py`, and behaviour-tree / state-machine / hybrid deciders. Active 1–6 Apr 2026 — [GitHub](https://github.com/LyeZinho/mindustry-ia-inteface-mod)
- QuantumPickleJar/Mindustry-Mate: "will eventually employ reinforcement learning". Only a plan (co-pilot and full-control modes), last push Dec 2023 — [GitHub](https://github.com/QuantumPickleJar/Mindustry-Mate)
- Hirnk/Dusty-Mind: described as "Mindustry Natural Stupidity, an attempt at RL in Mindustry", but the README is the unchanged xpdustry plugin template — [GitHub](https://github.com/Hirnk/Dusty-Mind)
- Sisyph-TC/SLAIdustry: an empty repo, according to yamakajump's prior-art table — [mindustry-ai README](https://github.com/yamakajump/mindustry-ai)

**G. LLM / MCP agents (no learning, mostly combat or logic)**
- DeterMination-Wind/Mindustry-MCP: an MCP server that controls MindustryX through a local AI bridge — [GitHub](https://github.com/DeterMination-Wind/Mindustry-MCP)
- zxsrxt-kebab-case/mindustry-mcp: an MCP server plus mod that lets LLMs write mlog, read game state, and generate `.msch` schematics — [GitHub](https://github.com/zxsrxt-kebab-case/mindustry-mcp)
- time-to-think/mindustry-lab: an LLM-vs-LLM RTS benchmark on v159.7 with a Java bridge and Python model calls. Combat-focused — [GitHub](https://github.com/time-to-think/mindustry-lab)
- rt334/mindustry-ai-arena: a PvP server mod where AIs act over HTTP through the engine's own build pipeline with player-equal fog and range. Combat — [GitHub](https://github.com/rt334/mindustry-ai-arena)
- pranavvatlam-sudo/mindustry-ai-ship: an external Python agent pilots a modded ship. An LLM (Gemini/Groq/OpenRouter/Ollama) or a heuristic proposes plans, and a validator checks them — [GitHub](https://github.com/pranavvatlam-sudo/mindustry-ai-ship)
- DonatoDiaz/mindustry-ai-player: an AI co-pilot mod for v160 using generated and user schematics, "self-learning schematic scoring", and an optional Ollama LLM — [GitHub](https://github.com/DonatoDiaz/mindustry-ai-player)
- Other LLM mods found: ob1-s/mindybot (WIP), GamerDolphin/mindustry (LLM planner for attack-mode AI), EnernalIliary/MAI-MlogAuxIliary (vibe-coding mlog), nosbhghggg/Mindustry-logic-skill (mlog docs packaged as an AI "skill") — [GitHub search results, "mindustry llm"](https://github.com/search?q=mindustry+llm&type=repositories); [Mindustry-logic-skill](https://github.com/nosbhghggg/Mindustry-logic-skill)

**H. The game's own (non-learning) AI**
- `core/src/mindustry/ai/` contains BaseBuilderAI, BaseRegistry, RtsAI, Pathfinder, ControlPathfinder, Astar and unit AIs (MinerAI, BuilderAI, ...). The AI is rule-based, not learned — [Anuken/Mindustry ai/](https://github.com/Anuken/Mindustry/tree/master/core/src/mindustry/ai)
- BaseRegistry keeps schematic "parts" indexed by resource (`forResource`). The Serpulo generator uses it to stamp enemy bases onto ore tiles (`bases.forResource(tile.drop())`) — [BaseRegistry.java](https://github.com/Anuken/Mindustry/blob/master/core/src/mindustry/ai/BaseRegistry.java); [SerpuloPlanetGenerator.java L670](https://github.com/Anuken/Mindustry/blob/1a22b880576d2f8f97550280f76bfdd0d0069543/core/src/mindustry/maps/planet/SerpuloPlanetGenerator.java#L670)
- A web-search summary of a Steam announcement says the built-in AI places structures from a schematic database where they fit, and that a true non-cheating competitive AI is "too difficult". **Not verified first-hand**: the WebFetch was not done — [Steam announcements (search result)](https://store.steampowered.com/news/?appids=1127400&appgroupname=Mindustry&feed=steam_community_announcements)

### Inferences
- **Closest prior work: yamakajump/mindustry-ai together with mindustry-forge.** Both split the problem into "learned high-level placement decision + non-learned structure builder", and both train on Serpulo-generated maps. Differences from this project:
  1. Their builder is a GA evaluated in the real game. This project uses an exact or heuristic optimization oracle (ILP/CP-SAT, LP, A*).
  2. Their policy is a factored-action PPO-style agent (masked heads) in the real headless server. This project uses a DQN with a fully convolutional Q-map on a fast steady-state flow simulator.
  3. Their task includes combat and waves. This project is factory-only.
  4. They have no production-line (LP) layer. The forge only *analyses* production chains (max-flow).
  5. Their learned agent has no positive result yet. Even so, the stamp experiment (0 delivered at random tiles against about 195 at ore) supports the project's premise that *choosing the region* is where value is.
- Their negative result is useful motivation for the proposal: tile-level RL fails because partial structures give zero reward. Raising the action level to "which region / which line / wait" with an oracle builder is the remedy they also converged on.
- Second closest in setup is RaptorNava's: it has its own Python simulator for a drill → conveyor → core economy, but it uses tile-level PPO with no optimizer.
- AnotherCreatorAnonymous/Mindustry_IA shares the "DQN" keyword, but its task (navigate to ore with an MLP) is unrelated to layout or production planning.

### Gaps
- No unauthenticated GitHub code search was possible. Repos whose descriptions do not contain "mindustry" plus a keyword may have been missed.
- Discord-only projects could not be searched.
- The mindustry-forge GA code itself (genome, operators) was not read. The public repo tree shows mainly the analyser, so the search code may live elsewhere or have been removed (unverified).
- No posted result yet shows the yamakajump "stamp" policy beating random after Decision 15.

---

## Q2. Are there schematic generators, layout optimizers, ratio calculators, drill-placement tools, or auto-build mods?

### Takeaway
Drill-placement optimization exists in three forms. **BryceStansfield/Mindustry-Optimizer (2020)** is a genuine MILP (OR-Tools/CBC) that jointly places 2×2 drills and directed belts with flow conservation, very close to this project's ILP oracle but tiny and undocumented. chunkily/mindustry-packing and vai-tv/mindustry-drill-algorithm are small heuristic scripts. Pointifix/AutoDrill is the popular in-game mod: a greedy, quality-limited search that fills an ore patch with drills plus a bridge layout. Rate/ratio calculators exist (MaxRateCalculator mod, mindustry-forge), and image→schematic converters exist. Nobody combines placement optimization with region selection or production-line planning.

### Cited Findings
- **BryceStansfield/Mindustry-Optimizer** ("Optimizes mine placement in mindustry", Python, created and last pushed 29 Jun 2020, 0 stars): `optimizer.py` uses `ortools.linear_solver.pywraplp` with `CBC_MIXED_INTEGER_PROGRAMMING`. It has binary machine variables `M[x,y]`, binary belt variables `B[x,y,f]` per direction, continuous output flows, overlap constraints between belts and 2×2 machines, belt flow conservation, and the objective `solver.Maximize(sum(feeding_outside))`. Test instances are `problems/Small|Medium|BigOreSquare.txt`. There is no README — [GitHub](https://github.com/BryceStansfield/Mindustry-Optimizer); [optimizer.py](https://github.com/BryceStansfield/Mindustry-Optimizer/blob/HEAD/optimizer.py)
- **chunkily/mindustry-packing** (Python, 2019–2022): "place 2x2 tiles on top such that each has a path to the outside and we maximize the number of patches covered while minimizing the number of 2x2 tiles... This problem is NP-hard". Input is an ASCII ore map with an exit tile — [GitHub](https://github.com/chunkily/mindustry-packing)
- **vai-tv/mindustry-drill-algorithm** (Python/numpy, Feb–Mar 2025): "Finds an optimal placement for custom-size drills on a patch of ores". The code has greedy `place_max_safe_drills`, escape checks (`all_drills_have_escape`), heap-based `find_conveyor_path`, and a `score` function. It is heuristic despite the description — [GitHub](https://github.com/vai-tv/mindustry-drill-algorithm); [main.py](https://github.com/vai-tv/mindustry-drill-algorithm/blob/HEAD/main.py)
- **Pointifix/AutoDrill** (Java mod, 75 stars, 2022 to May 2026): fills a resource patch with drills. Mechanical and pneumatic drills get "a bridge layout facing in the picked direction". Laser and airblast drills also get water extractors and power nodes. The "Optimization Quality" setting: the algorithm "iterates the whole possibility space, starting with tiles which yield the highest mining rate", and the parameter "determines how early this search is terminated". Other settings: Max Tiles (flood-fill limit) and Minimum Ores per drill — [README](https://github.com/Pointifix/AutoDrill)
- Daniil15DDD/AutoDrill-Reworked- is a fork updated for v8 build 157.3 — [GitHub](https://github.com/Daniil15DDD/AutoDrill-Reworked-)
- **MaxRateCalculator** (mod, 10 stars, 2021–2022, plus a V6 version): select an area and compute "efficiency, bottle neck and ratios" (Max Rate and Real Rate modes) — [GitHub](https://github.com/L0615T1C5-216AC-9437/MaxRateCalculator)
- **mindustry-forge analyser**: steady-state max-flow over a pasted schematic, bottleneck detection, and a tick engine validated against the real game (see Q1-B). It claims "four sites already do" ratio arithmetic — [README](https://github.com/yamakajump/mindustry-forge)
- **00000star/mindustry-schematic-maker** (Python, stdlib only, targets v7 build 146, created 2026): "Automated closed-loop schematic generation". `msch make "4 silicon smelter"` builds ratio-balanced factory layouts from a text prompt. It adds 3-tier static validation (geometry, links, supply) and a BFS flood-fill supply simulation — [GitHub](https://github.com/00000star/mindustry-schematic-maker)
- **Image → schematic**: Penta0308/MindustrySchematicGenerator (2020, Java/Arc; `generate <imagepath> ...` turns an image into a schematic) — [GitHub](https://github.com/Penta0308/MindustrySchematicGenerator). MikhaelCat/CanvasForge (2026) is an image-to-canvas mod with Bayer and Floyd–Steinberg dithering — [GitHub search, "mindustry schematic generator"](https://github.com/search?q=mindustry+schematic+generator&type=repositories)
- Curated drill schematic collections exist, for example holmes-g/drill-schematics (served through the Schematic Browser mod) — [GitHub](https://github.com/holmes-g/drill-schematics)
- **Caution**: repos such as "Diatonic-architecture7715/mindustry-schematic-pack" ("Download 500+ optimized Mindustry schematics") look like spam or malware-lure repos. They were not opened and should not be cited — [GitHub search, "mindustry optimizer"](https://github.com/search?q=mindustry+optimizer&type=repositories)

### Inferences
- The ILP drill-placement idea has precedent (BryceStansfield 2020). The proposal should cite it and say how it extends it: CP-SAT, mechanical/pneumatic tiers, a budget, and integration with an RL region-selector and LP production planning.
- AutoDrill's greedy, rate-ordered search with early termination is a natural *baseline* for the oracle: ILP optimum vs AutoDrill-style greedy, measured as drills per ore and output rate.
- No tool found does *conveyor routing to the core over terrain* jointly with drill placement, apart from BryceStansfield's MILP, which routes to "outside" a small square, and vai-tv's heap-based path. A* routing is therefore a modest contribution, not a novelty.

### Gaps
- The web ratio calculators mentioned by mindustry-forge ("four sites") were not identified individually.
- AutoDrill's source was not read, so its exact algorithm (beyond the README description) is unverified.

---

## Q3. Are there academic papers that mention Mindustry at all (education, PCG, game AI, logic processors)?

### Takeaway
No peer-reviewed paper, arXiv preprint or thesis applying AI, RL or optimization to Mindustry was found. arXiv full-text search returned 0 hits for "mindustry", Semantic Scholar returned none, and OpenAlex's 159 hits were all OCR noise ("mindustry" = "industry") except one 2026 OSF pre-registration. The space is academically empty, which is good for novelty but means related work has to come from Factorio and other automation-game literature.

### Cited Findings
- arXiv API query `all:mindustry` returned no entries (queried 11 Nov 2026) — [arXiv API](http://export.arxiv.org/api/query?search_query=all:mindustry)
- Semantic Scholar paper search for "mindustry" returned no results — [Semantic Scholar API](https://api.semanticscholar.org/graph/v1/paper/search?query=mindustry)
- OpenAlex search for "mindustry" gives 159 records. Nearly all are OCR splits of "industry" ("software mindustry", "construction ... mindustry"). The one genuine Mindustry item: "Twin Player — Mindustry 103/104 persistence bug: pre-registered, agent-independent analysis plan", an OSF study registration dated 22 Sep 2026 that mentions "agent runs" and code frozen at a private commit. Content and authors not visible — [OpenAlex](https://api.openalex.org/works?search=mindustry); [OSF registration](https://doi.org/10.17605/osf.io/bxh4a)
- Web searches for a Mindustry thesis or paper (education, logic processor, game AI) turned up only wiki pages and fan projects — [Mindustry Encyclopedia: Logic Processor](https://mindustry.miraheze.org/wiki/Logic_Processor)
- Adjacent literature cited by yamakajump: Factorio Learning Environment (arXiv 2503.09617), Reid et al. 2021 on the Factorio logistic transport belt problem (arXiv 2102.04871), microRTS (arXiv 2010.03956), Crafter (arXiv 2109.06780), Procgen (arXiv 1912.01588), CoinRun (arXiv 1812.02341), PLR (arXiv 2010.03934), ACCEL (arXiv 2203.01302) — [mindustry-ai README](https://github.com/yamakajump/mindustry-ai); [Decision 15](https://github.com/yamakajump/mindustry-ai/blob/HEAD/docs/decisions/0015-search-for-structures-learn-where-to-put-them.md)
- yamakajump states: "Factorio has a learning environment ... StarCraft II has pysc2. Mindustry has nothing." — [README](https://github.com/yamakajump/mindustry-ai)

### Inferences
- The proposal can fairly claim that, as far as public sources show, no academic work applies RL or optimization to Mindustry. Hedge it as "to our knowledge, as of Nov 2026".
- The scholarly related-work section should lean on the Factorio papers (FLE, Reid et al. 2021), RL with action masking and spatial action maps, and RL plus combinatorial-optimization hybrids.

### Gaps
- Google Scholar was not queried directly (no API). Theses in non-English repositories (Chinese CNKI, Russian, Turkish) were not searched.
- The OSF "Twin Player" registration is not readable through the API beyond its title and description, so its relation to Mindustry AI is unknown.

---

## Q4. How are Mindustry sector/procedural maps generated, and does any tool export maps to Python/numpy?

### Takeaway
Serpulo procedural sectors come from `SerpuloPlanetGenerator.generate()`: noise-based terrain on a sphere, then "rooms" carved and connected by A* paths, then cellular smoothing and distortion, then ore placement by thresholded 2D noise per ore type. Copper and lead are always present; coal, titanium and thorium depend on noise at the sector's position plus latitude; scrap has a 25% chance. No standalone Python/numpy map exporter was found. The practical routes are (a) a headless-server bridge plugin that dumps tile tensors (yamakajump does exactly this: 14 channels, uint8 `(C,H,W)`), (b) the Rust `mindus` crate, which parses `.msav`/`.msch`, or (c) porting the generator logic.

### Cited Findings
- `generate()` starts at L243. It defines a local `Room` class whose rooms are connected by `pathfind(..., Astar.manhattan)` with noise-weighted costs (L259, L287), then `cells(4)` and `distort(10f, 12f)` (L328–329) — [SerpuloPlanetGenerator.java](https://github.com/Anuken/Mindustry/blob/1a22b880576d2f8f97550280f76bfdd0d0069543/core/src/mindustry/maps/planet/SerpuloPlanetGenerator.java#L243-L329)
- Enemy spawn count is `rand.random(1, max((int)(sector.threat*4), 1))` (L348). Later steps are `cells(1)`, `distort(10f, 6f)`, a ridged-noise pass, `trimDark()`, `median(2)` and `inverseFloodFill` from the spawn (L402–553) — [SerpuloPlanetGenerator.java](https://github.com/Anuken/Mindustry/blob/1a22b880576d2f8f97550280f76bfdd0d0069543/core/src/mindustry/maps/planet/SerpuloPlanetGenerator.java#L348-L553)
- **Ore selection (L502–547):** `ores = [oreCopper, oreLead]` always. Coal is added if `Simplex(sector pos)*0.5 + |lat| > 0.25*1.3`, titanium if `> 0.5*1.3`, thorium if `> 0.7*1.3` (not sector 218), and scrap with `rand.chance(0.25)`. Each tile with a surface floor gets ore `i` when two thresholded noise fields hold: `|0.5 − noise(scale 40+2i)| > 0.22+0.01i` and `|0.5 − noise(scale 30+4i)| > 0.37 + freq_i`, with `freq_i = rand(−0.1, 0.01) − 0.01i + 0.04|lat|`. This produces blob-shaped ore patches — [SerpuloPlanetGenerator.java L502–547](https://github.com/Anuken/Mindustry/blob/1a22b880576d2f8f97550280f76bfdd0d0069543/core/src/mindustry/maps/planet/SerpuloPlanetGenerator.java#L502-L547)
- Enemy bases are placed from `BaseRegistry` parts matched to the ore under them (L670) — [SerpuloPlanetGenerator.java](https://github.com/Anuken/Mindustry/blob/1a22b880576d2f8f97550280f76bfdd0d0069543/core/src/mindustry/maps/planet/SerpuloPlanetGenerator.java#L670)
- Sector size comes from `PlanetGenerator`: `res = (int)(sector.rect.radius * getSizeScl())` — [PlanetGenerator.java](https://github.com/Anuken/Mindustry/blob/master/core/src/mindustry/maps/generators/PlanetGenerator.java)
- Serpulo has 272 sectors, 194 of them procedurally generated (yamakajump's count) — [mindustry-ai README](https://github.com/yamakajump/mindustry-ai)
- yamakajump's bridge returns `obs["spatial"]` as a uint8 array `(channels, height, width)` with named channels such as `ore_copper`, through `gamma.bridge.Bridge` against a headless server — [mindustry-ai README](https://github.com/yamakajump/mindustry-ai)
- The Rust crate `mindus` handles "mindustry logic execution, map- and schematic- parsing and rendering" (a fork of plandustry). Schematics are a ZLIB stream with an `MSCH` header — [mindus on docs.rs](https://docs.rs/crate/mindus/5.0.0/source/README.md); [mindus map.rs](https://git.bendn.org/mindus/tree/src/data/map.rs?h=par)
- mindustry-forge has a `.msch` reader in JavaScript (`schematic.js`) that follows `Schematics.write`/`TypeIO` of v159.7 — [README](https://github.com/yamakajump/mindustry-forge)
- 00000star/mindustry-schematic-maker reads and writes `.msch` in pure Python (zlib, struct, base64). Schematics only, not maps — [README](https://github.com/00000star/mindustry-schematic-maker)
- RaptorNava's Python simulator *generates its own* random maps (rivers/lakes about 18%, copper clusters about 12%) instead of importing Mindustry maps — [README](https://github.com/RaptorNava/ReinforcementLearning_MindustryMod)

### Inferences
- For a student project, the cheapest faithful map source is a port of the ore-placement logic above (two thresholded Simplex fields per ore) into numpy. A simple headless-server plugin that dumps `floor`/`overlay` IDs to `.npy` is the alternative. Either gives Serpulo-like ore blob statistics without depending on yamakajump's bridge.
- Arc's `Simplex.noise2d/3d` would need to be reimplemented exactly to reproduce actual sectors. Approximating with any Simplex/OpenSimplex library gives similar-looking but not identical maps.

### Gaps
- No Python `.msav` (map save) reader was found. Three GitHub searches ("mindustry msav python", "mindustry map generator", "mindustry layout") were blocked by the API rate limit.
- `sector.rect.radius` and `getSizeScl()` values (actual tile dimensions of generated sectors) were not computed.

---

## Q5. What are the key game constants, verified from Mindustry source?

### Takeaway
Verified from source at master `1a22b880` (4 Nov 2026), identical in release `v160.7` where checked. Drill output per item = 60·(ore tiles under drill) / (drillTime + 50·hardness) items/s. A full 2×2 mechanical drill on copper gives about 0.369/s and a pneumatic about 0.533/s. Water boost is ×1.6 on speed, ×2.56 in steady-state output (the game's own stat shows 1.6²). The graphite press needs **no power** (2 coal → 1 graphite every 1.5 s). The silicon smelter needs 0.5 power/tick (30/s) for 1 coal + 2 sand → 1 Si every 40 ticks. **Basic conveyor speed changed between versions** (displayed 4.2/s in v146, 6.5/s in v159.7, 5/s in v160.7/master), so the project must pin a version.

### Cited Findings
All block links are to master commit `1a22b880576d2f8f97550280f76bfdd0d0069543` (`Blocks.java`), the latest commit at the time of writing. 1 second = 60 ticks.

**Drills**
- Mechanical drill: `requirements(copper 12)`, `tier = 2`, `drillTime = 600`, `size = 2`, water booster `consumeLiquid(water, 0.05f).boost()` (0.05/tick = 3/s), disabled in space — [Blocks.java L2884–2894](https://github.com/Anuken/Mindustry/blob/1a22b880576d2f8f97550280f76bfdd0d0069543/core/src/mindustry/content/Blocks.java#L2884-L2894)
- Pneumatic drill: `requirements(copper 18, graphite 10)`, `tier = 3`, `drillTime = 400`, `size = 2`, water booster `3.5f/60f` per tick (3.5/s). In v146 the booster was `0.06f` — [Blocks.java L2896–2903](https://github.com/Anuken/Mindustry/blob/1a22b880576d2f8f97550280f76bfdd0d0069543/core/src/mindustry/content/Blocks.java#L2896-L2903); [v146 Blocks.java](https://github.com/Anuken/Mindustry/blob/v146/core/src/mindustry/content/Blocks.java)
- For reference, laser drill: cost Cu 35 / graphite 30 / Si 30 / Ti 20, `drillTime 280`, `size 3`, `tier 4`, power 1.10/tick, water boost 0.08/tick — [Blocks.java L2905–2916](https://github.com/Anuken/Mindustry/blob/1a22b880576d2f8f97550280f76bfdd0d0069543/core/src/mindustry/content/Blocks.java#L2905-L2916)
- Drill formula: `getDrillTime(item) = (drillTime + hardnessDrillMultiplier * item.hardness) / drillMultipliers.get(item, 1f)` with `hardnessDrillMultiplier = 50f`. Progress per tick is `delta * dominantItems * speed * warmup`, and one item is produced each time progress ≥ delay. `dominantItems` is the count of tiles under the drill carrying the most common ore. Tier rule: an ore is drillable iff `itemDrop.hardness <= tier` — [Drill.java L28, L170–171, L178–181, L296–321](https://github.com/Anuken/Mindustry/blob/master/core/src/mindustry/world/blocks/production/Drill.java)
- Water boost: `liquidBoostIntensity = 1.6f` (default; blast drill overrides to 1.8). `speed = lerp(1, liquidBoostIntensity, optionalEfficiency) * efficiency`, and `warmup` approaches `speed`, so both factors in `speed*warmup` become 1.6 when boosted. The stats screen shows the booster as `liquidBoostIntensity * liquidBoostIntensity` = **2.56×** — [Drill.java L38, L183–189, L301–305](https://github.com/Anuken/Mindustry/blob/master/core/src/mindustry/world/blocks/production/Drill.java)
- Item hardness: copper 1, lead 1, coal 2, titanium 3, thorium 4. Sand and scrap have no explicit hardness, so they take the default `hardness = 0` — [Items.java](https://github.com/Anuken/Mindustry/blob/master/core/src/mindustry/content/Items.java); [Item.java L30](https://github.com/Anuken/Mindustry/blob/master/core/src/mindustry/type/Item.java)

Derived rates (computed from the formula above, assuming all 4 tiles are the same ore, no boost, steady state after warm-up):

| Drill | sand/scrap (h0) | copper/lead (h1) | coal (h2) | titanium (h3) |
|---|---|---|---|---|
| Mechanical (600) | 60·4/600 = 0.400/s | 60·4/650 = **0.369/s** | 60·4/700 = 0.343/s | not minable (tier 2) |
| Pneumatic (400) | 60·4/400 = 0.600/s | 60·4/450 = **0.533/s** | 60·4/500 = 0.480/s | 60·4/550 = 0.436/s |
| With water boost | ×2.56 | ×2.56 | ×2.56 | ×2.56 |

**Conveyors** (version-sensitive)
- master and v160.7: conveyor cost copper 1, `speed = 0.035f`, `displayedSpeed = 5f`. Titanium conveyor cost Cu 1 + Pb 1 + Ti 1, `speed = 0.0801f`, `displayedSpeed = 10f` — [Blocks.java L2070–2083](https://github.com/Anuken/Mindustry/blob/1a22b880576d2f8f97550280f76bfdd0d0069543/core/src/mindustry/content/Blocks.java#L2070-L2083); [v160.7 Blocks.java](https://github.com/Anuken/Mindustry/blob/v160.7/core/src/mindustry/content/Blocks.java)
- v159.7 (the version yamakajump pins): conveyor `speed = 0.046f`, `displayedSpeed = 6.5f`. Titanium `0.0801f` / `10f` — [v159.7 Blocks.java](https://github.com/Anuken/Mindustry/blob/v159.7/core/src/mindustry/content/Blocks.java)
- v146 (v7): conveyor `speed = 0.03f`, `displayedSpeed = 4.2f`. Titanium `0.08f`, `displayedSpeed = 11f` — [v146 Blocks.java](https://github.com/Anuken/Mindustry/blob/v146/core/src/mindustry/content/Blocks.java)
- Conveyor mechanics: `itemSpace = 0.4f` (tile fraction between items), `capacity = 3` items per tile — [Conveyor.java L27–28](https://github.com/Anuken/Mindustry/blob/master/core/src/mindustry/world/blocks/distribution/Conveyor.java)
- Junction cost Cu 3 (`speed 26`, `capacity 6`). Router cost Cu 3. Bridge conveyor cost Pb 6 + Cu 6, `range 4` — [Blocks.java L2099–2143](https://github.com/Anuken/Mindustry/blob/1a22b880576d2f8f97550280f76bfdd0d0069543/core/src/mindustry/content/Blocks.java#L2099-L2143)

**Crafters**
- Graphite press: cost **Cu 75, Pb 30**, `size = 2`, consumes `coal ×2`, outputs `graphite ×1`, `craftTime = 90` ticks (1.5 s). **No `hasPower`/`consumePower`, so no power needed.** That is 1.333 coal/s in and 0.667 graphite/s out. Same in v146 — [Blocks.java L1041–1051](https://github.com/Anuken/Mindustry/blob/1a22b880576d2f8f97550280f76bfdd0d0069543/core/src/mindustry/content/Blocks.java#L1041-L1051)
- Silicon smelter: cost **Cu 30, Pb 25**, `size = 2`, `hasPower = true`, consumes `coal ×1 + sand ×2` and `consumePower(0.50f)` (0.5/tick = 30 power units/s), outputs `silicon ×1`, `craftTime = 40` ticks. That is 1.5 coal/s and 3 sand/s in, 1.5 Si/s out. Same in v146 — [Blocks.java L1070–1084](https://github.com/Anuken/Mindustry/blob/1a22b880576d2f8f97550280f76bfdd0d0069543/core/src/mindustry/content/Blocks.java#L1070-L1084)
- Multi-press (later tier): Ti 100 / Si 25 / Pb 100 / graphite 50, size 3, 3 coal + water 0.1/tick → 2 graphite per 30 ticks, power 1.8/tick — [Blocks.java L1053–1068](https://github.com/Anuken/Mindustry/blob/1a22b880576d2f8f97550280f76bfdd0d0069543/core/src/mindustry/content/Blocks.java#L1053-L1068)

**Power and water support (for the smelter and boosted drills)**
- Combustion generator: cost Cu 25 + Pb 15, `powerProduction = 1f` (per tick = 60/s), `itemDuration = 120` ticks, burns any flammable item (0.5 items/s). One generator powers two smelters (30/s each) — [Blocks.java L2523–2541](https://github.com/Anuken/Mindustry/blob/1a22b880576d2f8f97550280f76bfdd0d0069543/core/src/mindustry/content/Blocks.java#L2523-L2541)
- Mechanical pump: cost Cu 15 + metaglass 10, `pumpAmount = 7/60` per tile per tick (7/s per liquid tile), no power — [Blocks.java L2299–2303](https://github.com/Anuken/Mindustry/blob/1a22b880576d2f8f97550280f76bfdd0d0069543/core/src/mindustry/content/Blocks.java#L2299-L2303)
- Water extractor: cost metaglass 30, graphite 30, lead 30, copper 30; size 2; `pumpAmount = 0.11f`/tick (6.6/s); power 1.5/tick — [Blocks.java L2939–2950](https://github.com/Anuken/Mindustry/blob/1a22b880576d2f8f97550280f76bfdd0d0069543/core/src/mindustry/content/Blocks.java#L2939-L2950)

### Inferences
- **Approximate physical conveyor throughput** = speed / itemSpace × 60. That gives about 5.25/s for the basic conveyor (v160.7), 6.9/s (v159.7), 4.5/s (v146), and about 12.0/s for titanium. These do **not** exactly match `displayedSpeed` (5 / 6.5 / 4.2 / 10–11), because the update loop has extra spacing and transfer details. *Unverified*: use the official `displayedSpeed` values as LP capacities and cite the version. mindustry-forge's bench is the only tool found that measures this empirically.
- Saturation: one basic conveyor at 5/s carries the output of about 13.5 full mechanical copper drills (5/0.369) or about 9.4 pneumatic copper drills (5/0.533). With water boost these numbers fall by 2.56×.
- Ratio for the LP: one graphite press consumes the coal of about 3.9 full mechanical coal drills (1.333/0.343). One silicon smelter needs 1.5 coal/s (about 4.4 mechanical coal drills), 3 sand/s (7.5 mechanical sand drills) and half a combustion generator.
- Since the basic conveyor's speed changed three times between v146 and v160.7, the simulator constants should be pinned to one tag (suggest **v160.7**, the latest release) and stated in the proposal.

### Gaps
- Water boost ×2.56 is derived from reading `Drill.java` (`speed` used in both the progress term and the warmup target) and matches the in-game stat formula. It was not measured in game.
- Real conveyor throughput (items/s actually delivered) was not measured. Only constants and an approximate formula are given.
- Build *time* of blocks (derived from `buildCost`, which is computed from requirements and `buildCostMultiplier`) was not extracted.
- Official wiki (mindustrygame.github.io/wiki) pages were not cross-checked. Source code was treated as authoritative.
