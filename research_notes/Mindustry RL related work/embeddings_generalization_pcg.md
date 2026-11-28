# Entity/Tile Embeddings, Zero-Shot Generalization to Unseen Object Types, and PCG Maps for RL (prior work for the Mindustry project)

Notes compiled 2026-11-11. Verification legend: items marked **[verified]** were checked against the primary source (arXiv abstract page, PDF text, or source code) during this session. Items marked **[unverified, from background knowledge]** are standard citations whose details (numbers, venues, URLs) were not re-fetched this session and should be checked before they go into the proposal.

---

## Q1. How do grid-based RL environments and agents represent entities/tiles (NLE glyph embeddings, MiniHack, Crafter, Griddly, object-centric methods)?

### Takeaway
The default in grid RL is a learned lookup embedding per discrete tile/glyph ID (NLE baseline), which is mathematically a one-hot plus linear layer and carries no prior knowledge about unseen IDs. The strongest neural NetHack Challenge entry (KakaoBrain) **replaced the flat ID with a decomposition into game-semantic features** (glyph group, object class, id, is-agent). That is the closest published precedent to "tile embedding from game attributes", but it was used for performance, not tested for zero-shot transfer to unseen entities.

### Cited Findings
- **NetHack Learning Environment (NLE)**, Küttler et al., NeurIPS 2020. The baseline agent learns a k-dimensional embedding for each glyph (the search snippet says 5,991 glyphs), then runs one ConvNet over the whole glyph-embedding map and another over a 9x9 egocentric crop. — [arXiv 2006.13760](https://arxiv.org/abs/2006.13760) **[verified via search snippet of the PDF]**
- In NeurIPS 2021 NetHack Challenge reporting, the glyph value is described as "an integer between 0 and 5,976". This differs slightly from the 5,991 count above, probably because of NLE/NetHack versions. Flag this discrepancy if citing an exact count. — [Hambro et al. 2022, arXiv 2203.11889](https://arxiv.org/abs/2203.11889) **[verified, PDF text]**
- **TorchBeast challenge baseline:** "The glyphs are factorised and embedded before passing into a CNN". Messages go through a character CNN and blstats through an MLP, then everything feeds an LSTM with policy and baseline heads (IMPALA). — [arXiv 2203.11889](https://arxiv.org/abs/2203.11889) **[verified, PDF text]**
- **Team KakaoBrain** (a top neural team) encoded each screen glyph as its **glyph group, object class, id and is-agent**, using one-hot encoding for group and class and binary encoding for id (their Fig. 4). The authors wrote that they "expect that directly providing game-specific information rather than converting to an RGB image is more helpful for the agent to learn a general behavior." Inventory items were encoded as glyph group, object class, cursed, worn, enchant and count. — [arXiv 2203.11889, Sec. 4 and App. E](https://arxiv.org/abs/2203.11889) **[verified, PDF text]**
- Another challenge baseline (Sample Factory) instead *renders* glyphs to an RGB image rather than embedding them. A follow-up work reported that swapping the pixel rendering for a direct glyph embedding layer plus 2 conv layers cut memory use and gave slightly better performance. — [arXiv 2203.11889](https://arxiv.org/abs/2203.11889) **[verified]**; follow-up claim from search snippet of [arXiv 2402.02868](https://arxiv.org/abs/2402.02868) **[snippet only; attribution of the specific sentence not confirmed]**
- **Challenge outcome:** symbolic agents beat neural ones by a wide margin. The best symbolic bot's median score was "nearly threefold" the best neural bot's, and the winner (AutoAscend, symbolic) reached a median of 5,300. Deep RL bots still improved median score about 5x over the 2020 NLE baseline. — [arXiv 2203.11889](https://arxiv.org/abs/2203.11889) **[verified, PDF text]**
- **MiniHack** (Samvelyan et al., NeurIPS 2021 Datasets & Benchmarks) is a sandbox on top of NLE. Its des-file language defines custom grid tasks, and it reuses the same glyph observation/embedding interface. — [arXiv 2109.13202](https://arxiv.org/abs/2109.13202) **[unverified, from background knowledge]**
- **Crafter** (Hafner, ICLR 2022) is a 2D Minecraft-like open world with procedurally generated maps, 22 achievements and a tech tree (wood, stone, iron, diamond). Observations are 64x64 images, but there is a semantic/local-view variant. — [arXiv 2109.06780](https://arxiv.org/abs/2109.06780) **[unverified, from background knowledge]**
- **Griddly** (Bamford et al.) is a fast grid-world engine configured by YAML (GDY). It provides several observer types (sprite, block, vector/one-hot "entity" layers, and later entity-list observers for entity-based networks). — [arXiv 2011.06363](https://arxiv.org/abs/2011.06363) **[unverified, from background knowledge]**
- **Object-centric / relational RL:** Zambaldi et al. 2019 ("Relational Deep RL", ICLR) treat CNN feature-map cells as entities and apply multi-head self-attention. They showed generalization in Box-World to longer solution paths and unseen distractor configurations. — [arXiv 1806.01830](https://arxiv.org/abs/1806.01830) **[unverified, from background knowledge]**
- **DAFT-RL** (Feng & Magliacane, NeurIPS 2023) extracts objects *and attributes* with object-centric learning and learns per-class graphs of how dynamics and reward depend on attributes. It reports better generalization to **unseen objects with varying attributes** and unseen object combinations. — [arXiv 2307.09205](https://arxiv.org/abs/2307.09205) **[verified via search snippet; venue from background knowledge]**
- **GEM-RL** (Parikh, Horvitz, Srinivasan, Shah, Konidaris; workshop paper, Brown) keeps node embeddings for Minecraft objects and combines them with a graph convolutional encoder, aiming for object representations that transfer across tasks. — [PDF](https://cs.brown.edu/people/gdk/pubs/graph_embed_deeprl_ws.pdf) **[verified via search snippet]**

### Inferences
- The Mindustry project's three-layer tile grid (floor / ore overlay / block) maps naturally onto the NLE "glyph map, then embed, then CNN" pipeline. The novelty would be replacing the free lookup with a feature-derived embedding, which KakaoBrain did partly (categorical attributes rather than physical properties) without testing for held-out entities.
- KakaoBrain's encoding still includes a per-glyph id channel, so it would *not* generalize to unseen ids on its own. A pure-feature encoding (hardness, drill tier, liquid flag, recipe usage) is the cleaner design for the zero-shot experiment.

### Gaps
- I found no published ablation that compares NetHack glyph-ID embeddings with glyph-feature encodings on held-out monsters or items. The NHC report does not run one.
- The exact NLE glyph count (5,991 vs 5,976+1) was not reconciled.
- MiniHack, Crafter and Griddly details are from background knowledge and were not re-fetched.

---

## Q2. Zero-shot generalization to new object types/entities via attributes or language (RTFM, EMMA, Jain et al., Lampert et al., Kirk et al. survey)

### Takeaway
Prior work shows agents *can* generalize zero-shot to unseen entities or actions when each one comes with a side-information vector: text descriptions in RTFM and EMMA, learned action representations in Jain et al., semantic attributes in Lampert et al. The general recipe (train on seen types, test on held-out types, condition on descriptors) is exactly the Mindustry hidden-ore experiment. What differs in the project: the descriptors are structured physical attributes or recipe-graph embeddings, not language, and the task is spatial resource layout rather than combat or navigation.

### Cited Findings
- **RTFM / txt2π** (Zhong, Rocktäschel, Grefenstette, ICLR 2020). In a grid world, the agent reads a goal plus a document describing procedurally generated dynamics (which monsters belong to which team, which items beat which element). txt2π models three-way goal-document-observation interactions and "generalises to new environments with dynamics not seen during training via reading". It beats FiLM and language-conditioned CNN baselines, and curriculum learning was needed for the hardest variants. — [arXiv 1910.08210](https://arxiv.org/abs/1910.08210) **[verified, abstract]** (specific win-rate numbers not retrieved)
- **EMMA / Messenger** (Hanjie, Zhong, Narasimhan, ICML 2021). The agent receives no prior text-to-entity mapping. EMMA uses entity-conditioned attention over manual sentences, trained only from reward. It reports "successful zero-shot generalization to unseen games with new dynamics" with roughly 40% higher win rate than baselines, but only about 10% win rate on the hardest stage. — [arXiv 2101.07393](https://arxiv.org/abs/2101.07393) **[verified, abstract]**
- **Generalization to New Actions in RL** (Jain, Szot, Lim, ICML 2020). This is a two-stage framework: (1) infer action representations from action information gathered separately from the task, (2) train a policy over variable action sets with generalization objectives. Test domains include choosing from unseen tool sets in physical-reasoning puzzles and stacking towers of novel 3D shapes. — [arXiv 2011.01928](https://arxiv.org/abs/2011.01928) **[verified, abstract]**. From background knowledge (unverified): the representations come from a hierarchical VAE over observations or videos of each action's behavior. The environments are CREATE, a grid world, shape stacking and a recommender task.
- **Attribute-based zero-shot learning** (Lampert, Nickisch, Harmeling, CVPR 2009; TPAMI 2014). Direct/Indirect Attribute Prediction classifies unseen classes through a human-specified class-attribute matrix (Animals with Attributes dataset). This is the canonical "describe classes by attributes so unseen classes can be recognized" paper. — [CVPR 2009, DOI 10.1109/CVPR.2009.5206594](https://doi.org/10.1109/CVPR.2009.5206594) **[unverified, from background knowledge]**
- **Survey of Zero-shot Generalisation in Deep RL** (Kirk, Zhang, Grefenstette, Rocktäschel; JAIR vol. 76, pp. 201-264, 2023). It categorises ZSG benchmarks and methods. It argues that "taking a purely procedural content generation approach to benchmark design is not conducive to progress in ZSG", and recommends work on fast online adaptation, offline-RL ZSG and reward-function variation. — [arXiv 2111.09794](https://arxiv.org/abs/2111.09794) **[verified, abstract]**. From background knowledge (unverified): the formalism uses contextual MDPs, and the benchmark taxonomy distinguishes PCG seeds from controllable factors of variation, which allows splits like combinatorial interpolation or extrapolation.
- **Oh et al. 2017** ("Zero-Shot Task Generalization with Multi-Task Deep RL", ICML) use an analogy-making objective in a grid world so instructions about unseen object types/target combinations generalize. — [arXiv 1706.05064](https://arxiv.org/abs/1706.05064) **[unverified, from background knowledge; supplementary confirmed to exist via search: [supp PDF](https://web.eecs.umich.edu/~honglak/icml17_taskGeneralization_supp.pdf)]**
- **Ask Your Humans** (Chen et al. 2021, arXiv 2011.00517), in a Minecraft-like crafting domain, embeds crafting items with 300-d GloVe vectors and other items with one-hot codes. The authors argue crafting items should be handled compositionally. This is a direct example of pretrained semantic item vectors replacing one-hot in crafting RL. — [arXiv 2011.00517](https://arxiv.org/abs/2011.00517) **[verified via search snippet]**
- **PSGI** (Liu et al., AAAI 2022) infers entity attributes such as "pickable" zero-shot and uses them as first-order-logic quantifiers in parameterized subtask graphs, generalizing to unseen subtasks involving new objects that share structure. — [AAAI 2022](https://ojs.aaai.org/index.php/AAAI/article/view/20718/20477) **[verified via search snippet]**
- **COPL** (Jiang & Lu, ECCV 2024) turns instruction-named objects into VLM confidence maps as policy input. It roughly doubles success on *unseen target objects* in Minecraft harvest tasks versus language-embedding baselines. — [ECCV 2024 PDF](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/04314.pdf) **[verified via search snippet]**

### Inferences
- The Mindustry hidden-ore protocol (train with ores {copper, lead, coal...} and test on maps containing held-out ores, e.g. titanium or thorium) is the RL analogue of Lampert's seen/unseen class split, with tile features playing the role of the attribute matrix. A strong framing: "attribute-based zero-shot learning applied to tile types in a factory-game layout task".
- Expected result: a one-hot or nn.Embedding model leaves the held-out ore's row at random initialization (or never trained), so it should behave arbitrarily. A feature MLP maps the unseen ore near similar ores, for example titanium near other hard ores needing tier 3. Prior work (EMMA's hardest stage at about 10%, Kirk's caveats) suggests generalization can be partial, so the project should report it as a gradient (in-distribution, interpolation, extrapolation) rather than as pass/fail.
- A clean extrapolation test is holding out the ore with the highest drill tier (thorium), whose feature values lie outside the training range. Interpolation would be holding out a middle-tier ore (titanium). This distinction comes from Kirk et al.'s interpolation vs extrapolation framing.

### Gaps
- Exact RTFM/EMMA win-rate tables and Jain et al.'s quantitative unseen-action results were not retrieved, so cite qualitatively or check the PDFs.
- I found no RL work that zero-shot generalizes to unseen *tile/terrain types* in a grid map from physical attribute vectors. Language-described entities (RTFM/EMMA) and object-centric attributes (DAFT-RL) are the closest. This appears to be the project's gap.

---

## Q3. Embeddings learned from recipe/crafting graphs or knowledge graphs (Minecraft crafting embeddings, KG-A2C, word2vec/item2vec on items)

### Takeaway
Knowledge graphs have been used in RL mainly in text games (KG-A2C), where they structure state and action space. Minecraft work mostly uses crafting/skill graphs for *planning* (Plan4MC, DECKARD) or GloVe vectors for items (Ask Your Humans), not self-supervised embeddings of the recipe graph itself. Training word2vec/node2vec/item2vec-style embeddings on a factory game's recipe graph and using them as tile embeddings appears unexplored.

### Cited Findings
- **KG-A2C** (Ammanabrolu & Hausknecht, ICLR 2020) builds a knowledge graph of the game state while playing text adventures (Jericho). It uses the graph to encode state and to constrain a template-based combinatorial action space. — [arXiv 2001.08837](https://arxiv.org/abs/2001.08837) **[unverified, from background knowledge]**
- **Plan4MC** (Yuan et al. 2023) trains basic Minecraft skills with RL and intrinsic rewards, then plans over a skill graph pre-generated with LLM help. — [arXiv 2303.16563](https://arxiv.org/abs/2303.16563) **[verified via search snippet]**
- **DECKARD** ("Do Embodied Agents Dream of Pixelated Sheep?", Nottingham et al., ICML 2023) has an LLM hypothesize an abstract world model over the Minecraft crafting tech tree, which is verified and corrected through RL exploration. — [arXiv 2301.12050](https://arxiv.org/abs/2301.12050) **[verified via search snippet; venue from background knowledge]**
- A 2025 paper builds goal-oriented knowledge graphs from the Minecraft Wiki for LLM retrieval of crafting knowledge (not RL). — [arXiv 2505.18607](https://arxiv.org/abs/2505.18607) **[verified via search snippet]**
- **GEM-RL** uses graph-convolutional object embeddings for transfer in Minecraft (see Q1). — [PDF](https://cs.brown.edu/people/gdk/pubs/graph_embed_deeprl_ws.pdf) **[verified via search snippet]**
- **word2vec** (Mikolov et al. 2013), skip-gram/CBOW: — [arXiv 1301.3781](https://arxiv.org/abs/1301.3781) **[unverified, from background knowledge]**
- **item2vec** (Barkan & Koenigstein 2016) applies skip-gram with negative sampling to sets of co-occurring items (baskets), treating items in the same set as context. This directly maps to "items co-occurring in the same recipe". — [arXiv 1603.04259](https://arxiv.org/abs/1603.04259) **[unverified, from background knowledge]**
- **DeepWalk** (Perozzi et al. 2014) and **node2vec** (Grover & Leskovec 2016) produce skip-gram embeddings over random walks on a graph. They are the natural tools for a bipartite item-recipe graph. — [arXiv 1403.6652](https://arxiv.org/abs/1403.6652); [arXiv 1607.00653](https://arxiv.org/abs/1607.00653) **[unverified, from background knowledge]**

### Inferences
- Mindustry's recipe graph is small (tens of items, around 100+ crafting blocks). Random-walk skip-gram embeddings will be noisy at that size, so an attribute vector or a simple graph-derived feature (e.g. normalized adjacency or Laplacian eigenvectors of the item-recipe graph) may be more stable than word2vec. Proposing both and comparing them is defensible.
- Recipe-graph embeddings carry *economic role* (what an ore is used for). Physical features carry *mining feasibility* (hardness, drill tier). For a drill-placement objective, physical features likely matter more, and that is a testable hypothesis.
- An unseen ore still has recipe edges in the graph even if it never appears on training maps. So graph embeddings can be computed for held-out ores without leakage, as long as the graph comes from game data and not from RL training.

### Gaps
- I found no paper that trains item2vec/node2vec on a game's crafting or recipe graph and feeds the result into an RL or spatial model. This is a likely novelty, but the search was not exhaustive (Factorio-specific work was not searched, and other researchers may cover Factorio).
- KG-A2C, item2vec, word2vec, DeepWalk and node2vec details were not re-fetched.

---

## Q4. Equivalence of nn.Embedding and one-hot + linear; feature-conditioned embeddings (embedding = MLP(features))

### Takeaway
An embedding lookup is exactly a bias-free linear layer applied to a one-hot vector, because multiplying a one-hot vector by W selects one row. So a learned ID embedding cannot assign meaningful vectors to IDs never seen in training. Feature-conditioned embeddings (e = MLP(f_type)) share parameters across types through their attributes, which is the standard mechanism for zero-shot / cold-start generalization.

### Cited Findings
- **Entity Embeddings of Categorical Variables** (Guo & Berkhahn 2016) define the embedding as the output of a linear layer on the one-hot input, so the "mapped embeddings are just the weights of this layer" and are trained by standard backpropagation. They report reduced memory and faster training compared with one-hot, and that similar categories map close together. — [arXiv 1604.06737](https://arxiv.org/abs/1604.06737) **[verified via search snippet]**
- PyTorch `nn.Embedding` is "a simple lookup table that stores embeddings of a fixed dictionary and size". Rows for indices never seen in training get no gradient and keep their initialization. — [PyTorch docs](https://pytorch.org/docs/stable/generated/torch.nn.Embedding.html) **[unverified, from background knowledge]**
- **Feature-conditioned embeddings in RL:** Jain et al. 2020 condition the policy on inferred action representations rather than action IDs, so unseen actions get a usable representation (see Q2). — [arXiv 2011.01928](https://arxiv.org/abs/2011.01928) **[verified, abstract]**
- In NetHack, KakaoBrain's encoding (group/class one-hot + id binary) is a hybrid of a feature encoding and an ID encoding (see Q1). — [arXiv 2203.11889](https://arxiv.org/abs/2203.11889) **[verified]**
- In crafting RL, Ask Your Humans uses fixed GloVe vectors for crafting items, a form of externally grounded embedding (see Q2). — [arXiv 2011.00517](https://arxiv.org/abs/2011.00517) **[verified via search snippet]**

### Inferences
- A suggested three-arm ablation for the proposal:
  1. **one-hot / nn.Embedding:** a free row per tile type.
  2. **feature MLP:** e_t = MLP(f_t), with f_t = [hardness, drill tier, is-liquid, recipe-usage bag...].
  3. **hybrid:** e_t = MLP(f_t) + free residual row (zeroed for unseen types).

  The hybrid is the realistic "best of both" design. Zeroing the residual for unseen types makes the zero-shot test fair.
- Arm (1) on held-out ores should be reported with the held-out row at its random initialization, or alternatively mapped to an "unknown ore" token. The UNK-token variant is a stronger and fairer one-hot baseline.
- Because a lookup equals a linear map of the one-hot vector, the "feature" arm is equivalent to replacing the identity input with a feature matrix F (types x attributes). This is a clean one-line mathematical framing for the proposal.

### Gaps
- I did not find a dedicated paper benchmarking "lookup embedding vs attribute-MLP embedding" for unseen categories in RL specifically. The cold-start recommender literature (e.g. DropoutNet) has analogous results, but it was not searched or verified here.

---

## Q5. PCG for RL training and generalization; noise-based terrain; map datasets; curricula; how Mindustry's own generator works

### Takeaway
There is strong evidence that training on procedurally generated levels is needed to avoid overfitting (CoinRun, Procgen, Risi & Togelius). Kirk et al. warn that pure-PCG benchmarks hide *which* factor of variation is being tested, which supports the project's controlled design (procedural maps *plus* a held-out ore factor). Mindustry's own generators are simplex/ridged-noise based. The editor's `OreFilter` places ore where multi-octave simplex noise exceeds a threshold (default scale 23, threshold 0.81, 2 octaves), so a Python noise-threshold generator is a faithful approximation.

### Cited Findings
**PCG for generalization**
- **Procgen Benchmark** (Cobbe, Hesse, Hilton, Schulman) has 16 procedurally generated game-like environments. The authors argue diverse environment distributions are necessary, and found that scaling model size improves both sample efficiency and generalization. — [arXiv 1912.01588](https://arxiv.org/abs/1912.01588) **[verified, abstract]**. The ICML 2020 venue ([PMLR v119](https://proceedings.mlr.press/v119/cobbe20a.html)) and the result that agents overfit badly at 200 to 500 training levels with the gap closing only around 10^4 levels are **[unverified, from background knowledge]**.
- **CoinRun / Quantifying Generalization in RL** (Cobbe et al., ICML 2019) shows agents overfit to surprisingly large training-level sets. Regularization (L2, dropout, data augmentation, batch norm) and deeper IMPALA-style nets help. — [arXiv 1812.02341](https://arxiv.org/abs/1812.02341) **[unverified, from background knowledge]**
- **Risi & Togelius, "Increasing Generality in Machine Learning through Procedural Content Generation"** (Nature Machine Intelligence 2020) argues ML is "susceptible to overfitting" to one task version, and reviews how PCG and randomized parameters improve generality. — [arXiv 1911.13071](https://arxiv.org/abs/1911.13071) **[verified, abstract; the NMI venue is from background knowledge, not shown on the arXiv page]**
- **Justesen et al. 2018** ("Illuminating Generalization in Deep RL through Procedural Level Generation") uses PCG with difficulty adaptation to train GVGAI agents. Agents trained on fixed levels fail on new ones. — [arXiv 1806.10729](https://arxiv.org/abs/1806.10729) **[unverified, from background knowledge]**
- **Kirk et al. 2023:** purely PCG benchmarks are "not conducive to progress in ZSG" because the variation is uncontrolled. — [arXiv 2111.09794](https://arxiv.org/abs/2111.09794) **[verified, abstract]**

**PCG via RL and benchmarks**
- **PCGRL** (Khalifa, Bontrager, Earle, Togelius, AIIDE 2020) frames level design as an MDP and studies three representations (named narrow, turtle and wide in the paper, per background knowledge) across three game environments (binary maze, Zelda-like, Sokoban, per background knowledge). The trained generator is fast and needs few or no training examples. — [arXiv 2001.09212](https://arxiv.org/abs/2001.09212) **[verified abstract; representation and game names unverified]**
- **PCGRL+** (Earle, Jiang, Togelius 2024) studies scaling, controllability and generalization of RL level generators. — [arXiv 2408.12525](https://arxiv.org/abs/2408.12525) **[verified via search snippet]**
- **The PCG Benchmark** (2025) is an open-source benchmark of 12 game-related generation problems with variants. — [arXiv 2503.21474](https://arxiv.org/abs/2503.21474) **[verified via search snippet; authors not confirmed]**

**Curricula over generated environments**
- **PAIRED** (Dennis et al., NeurIPS 2020) uses unsupervised environment design via an adversary/antagonist regret objective. — [arXiv 2012.02096](https://arxiv.org/abs/2012.02096) **[unverified, from background knowledge]**
- **Prioritized Level Replay** (Jiang, Grefenstette, Rocktäschel, ICML 2021) replays PCG seeds with high TD-error, improving Procgen generalization. — [arXiv 2010.03934](https://arxiv.org/abs/2010.03934) **[unverified, from background knowledge]**

**Noise-based terrain and map datasets**
- **Perlin noise:** Perlin 1985, "An Image Synthesizer", SIGGRAPH — [DOI 10.1145/325165.325247](https://doi.org/10.1145/325165.325247); Perlin 2002, "Improving Noise" (the basis of simplex-style improvements) — [DOI 10.1145/566654.566636](https://doi.org/10.1145/566654.566636) **[both unverified, from background knowledge]**
- **Video Game Level Corpus (VGLC)** (Summerville et al. 2016) is a dataset of tile-based levels from classic games in text format, widely used in PCGML. — [arXiv 1606.07487](https://arxiv.org/abs/1606.07487) **[unverified, from background knowledge]**
- **PCG via Machine Learning** survey (Summerville et al. 2018, IEEE ToG): — [arXiv 1702.00539](https://arxiv.org/abs/1702.00539) **[unverified, from background knowledge]**

**Mindustry's own generator (source code, Anuken/Mindustry master)**
- The map editor's "generate" pipeline consists of composable filters: Blend, Clear, CoreSpawn, Distort, EnemySpawn, Logic, Median, Mirror, Noise, Ore, OreMedian, RandomItem, RiverNoise, Scatter, SpawnPath, Terrain. — [GitHub filters dir](https://github.com/Anuken/Mindustry/tree/master/core/src/mindustry/maps/filters) **[verified]**
- `GenerateFilter.noise()` uses **Simplex noise** (`Simplex.noise2d(seed, octaves, persistence, 1/scl, x+10, y+10)`). `rnoise()` uses **Ridged** noise with seed+1. The seed is randomized with `Mathf.random(999999999)`. — [GenerateFilter.java](https://github.com/Anuken/Mindustry/blob/master/core/src/mindustry/maps/filters/GenerateFilter.java) **[verified]**
- `OreFilter` defaults: `scl = 23, threshold = 0.81, octaves = 2, falloff = 0.3, tilt = 0`, `ore = oreCopper`. A tile gets the ore overlay iff noise > threshold, the tile is not a spawn, it matches the optional target floor/overlay, and the floor `hasSurface()`. — [OreFilter.java](https://github.com/Anuken/Mindustry/blob/master/core/src/mindustry/maps/filters/OreFilter.java) **[verified]**
- **Campaign sector generation** (`SerpuloPlanetGenerator`):
  - Terrain and walls: floors are chosen from a 13x13 biome table using temperature/latitude and height noise, and walls come from Ridged noise.
  - Rooms: 2-5 random "rooms" plus a player spawn room are joined by A*-carved, brush-stroked corridors (cave-like).
  - Water and rivers: rivers come from Ridged noise (>0.17 shallow, >0.27 deep), and a map is treated as naval if 19% or more of open tiles are water.
  - Ore set: copper and lead are always present. Coal, titanium and thorium are added depending on noise and the sector's distance from the equator (thresholds 0.25/0.5/0.7, each x1.3), and scrap is added with 25% probability.
  - Ore placement uses two simplex-noise band tests per ore type, each with an offset per ore index.
  - Finishing: median smoothing, then a launch loadout (core) at the spawn, derelict "ruins" chosen by difficulty, and enemy spawns scaled by sector threat.
  - Ore selection does not depend directly on difficulty.
  - [SerpuloPlanetGenerator.java](https://github.com/Anuken/Mindustry/blob/master/core/src/mindustry/maps/planet/SerpuloPlanetGenerator.java) **[verified, summarized from source by fetch tool; re-check exact constants before quoting]**

### Inferences
- The project's Python generator can mirror Mindustry closely:
  - per-ore 2D simplex/Perlin noise with threshold (OreFilter-style, threshold ~0.8, scale ~20-25 tiles, 2 octaves);
  - ridged noise for walls/rivers;
  - a core placed in a guaranteed open area;
  - median smoothing.

  Citing `OreFilter` defaults justifies the generator's parameters as "matching the game's own editor generator". (Python `noise`/`opensimplex` packages are an implementation choice and were not verified here.)
- Mindustry's campaign gates harder ores (titanium, thorium) by map region. That provides a natural, game-faithful justification for a held-out-ore split, because some maps simply lack certain ores.
- Following Kirk et al., the proposal should present the generator as a *controllable* contextual-MDP sampler (ore set, patch size, wall density, map size as explicit context factors). That enables in-distribution, interpolation and extrapolation splits, rather than "random seeds only".
- Curriculum (PLR/PAIRED) is optional for a term project, but PLR is cheap to add if training on generated maps stalls.

### Gaps
- I found no public dataset of Mindustry maps intended for ML. Community maps exist on the Steam Workshop and in in-game map browsing, but they were not searched here, and licensing would need checking.
- Exact Procgen level-count numbers, PCGRL game names and Perlin citations were not re-fetched.
- Other Mindustry/Factorio RL work (e.g. any Factorio Learning Environment) was out of this note's scope and not searched. It likely belongs to another researcher's notes.
