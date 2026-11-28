# Spatial Action Maps, Fully Convolutional Q-Networks, and Action Masking in Large Discrete Action Spaces

Project context (for the report writer): a DQN agent for Mindustry. A fully convolutional network (FCN) over the H×W tile grid takes tile-embedding channels plus broadcast scalars (inventory, time). It outputs one Q-value per tile plus one scalar Q for "wait". Non-ore tiles are masked, and a selected tile maps to the ore region that contains it. The network must work across map sizes.

Verification legend: entries marked **[verified]** were checked this session against the primary source (arXiv abstract, full text, or project page). Entries marked **[prior knowledge, not fetched]** give standard arXiv IDs or venues from background knowledge. Their URLs follow the canonical arXiv pattern but their content was not re-read this session.

---

## Q1. Spatial action maps and pixel-wise Q / affordance maps (Wu et al. 2020 and follow-ups, Zeng et al. 2018, Transporter Networks, Dense Object Nets)

### Takeaway
"Spatial action maps" are the closest direct precedent for the project's design. A DQN (Double DQN) uses an FCN whose output Q-map is pixel-aligned with the overhead state image. Each pixel is a high-level action ("go here / act here"), executed by a fixed motion primitive. The paper reports large gains over a conventional 18-way FC-head DQN. The same "one Q per pixel, executed by a primitive" pattern underlies VPG grasping (Zeng 2018) and Transporter Networks (2020). None of these works use a non-spatial action alongside the map, mask a large fraction of pixels, or test generalization across map sizes.

### Cited Findings
**Spatial Action Maps for Mobile Manipulation (Wu, Sun, Zeng, Song, Lee, Rusinkiewicz, Funkhouser; RSS 2020; arXiv:2004.09141) [verified, full text read]**
- The action space lives in the same image domain as the state. Each pixel is a navigation endpoint, and an FCN scores the actions at every location — [arXiv](https://arxiv.org/abs/2004.09141); [project page](https://spatial-action-maps.cs.princeton.edu/); [RSS 2020 program](https://roboticsconference.org/2020/program/papers/35.html)
- Architecture: an FCN on a ResNet-18 backbone with the AvgPool and FC layers removed, replaced by three 1×1 conv layers interleaved with bilinear 2× upsampling. The output is the same size as the input (96×96 local crop). BatchNorm was removed for stability at small batch sizes. The crop size was chosen so each output's receptive field covers more than a quarter of the input — [arXiv PDF](https://arxiv.org/pdf/2004.09141)
- State: 4 channels (partial overhead scene reconstruction, robot-position mask, shortest-path distance from the agent, shortest-path distance to the receptacle) — [arXiv PDF](https://arxiv.org/pdf/2004.09141)
- RL details: Double DQN objective, Huber (smooth L1) loss, and gradients passed "through only the single pixel ... that corresponds to the selected action". Other settings: replay buffer of 10,000; batch 32; SGD with lr 0.01; target update every 1,000 steps; ε annealed from 1 to 0.01 over 6,000 transitions; 60,000 transitions in total (about 9 h on one Titan Xp). A distance-dependent discount γ = 0.99^(0.25·dist) accounts for actions of different durations — [arXiv PDF](https://arxiv.org/pdf/2004.09141)
- Rewards are +1 per object delivered, plus shaped partial rewards for moving objects closer, plus −0.25 penalties for collisions or non-movement — [arXiv PDF](https://arxiv.org/pdf/2004.09141)
- Results (objects pushed per episode, 5 seeds; Table I):

  | Environment | Spatial action map | 18-way steering-command DQN baseline |
  |---|---|---|
  | SmallEmpty | 9.91 ± 0.11 | 1.38 ± 0.20 |
  | SmallColumns | 9.18 ± 0.14 | 0.82 ± 0.33 |
  | LargeColumns | 18.29 ± 0.45 | 1.20 ± 0.64 |
  | LargeDivider | 18.23 ± 0.92 | 4.14 ± 2.21 |

  The steering baseline used the same network with an FC head. The authors attribute its failure to (a) the harder observation-to-discrete-action mapping and (b) sparse early reward under long sequences of short actions — [arXiv PDF](https://arxiv.org/pdf/2004.09141)
- Ablations: replacing the shortest-path primitive with straight-line movement degraded results, for example LargeColumns fell from 18.29 to 14.70 — [arXiv PDF](https://arxiv.org/pdf/2004.09141)
- Stated limitations: the method relies on high-level motion primitives, and it can only represent "navigating to a spatial location and performing a discrete action there" — [arXiv PDF](https://arxiv.org/pdf/2004.09141)
- One RSS reviewer criticized the experiments as toy-like (as reported in search-result summaries of the RSS review page; not read directly) — [RSS 2020 program](https://roboticsconference.org/2020/program/papers/35.html)

**Spatial Intention Maps for Multi-Agent Mobile Manipulation (Wu et al.; ICRA 2021; arXiv:2103.12710) [verified, abstract level]**
- This is the multi-agent follow-up. Each agent's most recent selected action is rendered into a 2D overhead map aligned with the observations and shared with teammates. It builds on spatial action maps and improves cooperation (object passing, collision avoidance) in heterogeneous teams of lifting, pushing, and throwing robots — [arXiv](https://arxiv.org/abs/2103.12710); [project page](https://spatial-intention-maps.cs.princeton.edu/)

**Learning Synergies between Pushing and Grasping (VPG; Zeng et al.; IROS 2018; arXiv:1803.09956) [verified, method level]**
- Two FCNs (push and grasp) output pixel-wise Q-values over an RGB-D heightmap. Each pixel and orientation corresponds to a motion primitive executed at that 3D location. The heightmap is rotated 16 times (π/8 steps) to cover orientations. The FCNs are trained jointly with Q-learning, self-supervised. Pushing enlarges the set of scenarios in which grasping succeeds — [project page](https://vpg.cs.princeton.edu); [ar5iv](https://ar5iv.arxiv.org/html/1803.09956)
- The precedent relevant here: two primitive types give two spatial Q-maps, and the agent takes an argmax over all maps jointly. This is a "multiple action types × location" layout.

**Transporter Networks (Zeng et al.; CoRL 2020; arXiv:2010.14406) [verified, abstract level]**
- Manipulation is cast as a sequence of spatial displacements. The network attends to a local region (pick) and predicts the target displacement (place) by deep feature template matching. It needs no object poses or keypoints. It reaches >90% success on most of 10 simulated tasks with 100 demonstrations. It is trained by imitation, not RL — [arXiv](https://arxiv.org/abs/2010.14406); [project page](https://transporternets.github.io)

**Dense Object Nets (Florence, Manuelli, Tedrake; CoRL 2018; arXiv:1806.08756) [prior knowledge, not fetched]**
- These are self-supervised dense pixel descriptors for manipulation. They are related to "per-pixel embeddings" but are not an RL action space — [arXiv](https://arxiv.org/abs/1806.08756)

**Q-maps (Pardo et al.; arXiv:1810.02927) [verified, search snippet only]**
- A convolutional network outputs, for every grid cell, the value of reaching that location (an all-goals update). This is a spatial Q-map in a 2D game (navigation) setting — [arXiv](https://arxiv.org/pdf/1810.02927)

### Inferences
- The project's design (FCN → per-tile Q, executed by a "build drills on this ore region" macro) is structurally the same as spatial action maps, with an ore-region macro in place of the motion primitive. SAM's evidence that a pixel-aligned Q-map beats an FC discrete head (≈10–18 vs ≈1–4 objects) is the strongest published justification for the design.
- SAM's "backprop only through the selected pixel" is the standard way to train a spatial Q-map. The project should do the same. With region-level semantics, it could alternatively backprop through a region-pooled Q.
- SAM's duration-dependent discount (γ^k for actions of different lengths) is directly relevant to "wait" vs. "build" actions in Mindustry, which take different amounts of game time. This connects to semi-MDP / options discounting.

### Gaps
- VPG's quantitative results (grasp success, action efficiency) were not retrieved this session. Check [arXiv:1803.09956](https://arxiv.org/abs/1803.09956) Tables if needed.
- No spatial action map paper found evaluates zero-shot transfer to different map/image sizes. SAM uses a fixed 96×96 egocentric crop.
- No paper found combines a spatial action map with a large masked fraction of pixels (e.g., "only ore tiles valid").

---

## Q2. StarCraft II: SC2LE FullyConv and AlphaStar spatial / pointer heads

### Takeaway
SC2LE's FullyConv agent is the canonical game-AI precedent for a resolution-preserving convolutional trunk with spatial action outputs from a 1×1 conv. In the same network, non-spatial outputs (action type, value) come from an FC layer. Unavailable action types are masked and renormalized. AlphaStar adds pointer networks over entities and an upsampled spatial "target location" head, with auto-regressive argument sampling. Both are policy-gradient (A3C/IMPALA-style) agents, not DQN.

### Cited Findings
- **SC2LE (Vinyals et al. 2017; arXiv:1708.04782) [verified, full text via ar5iv]:**
  - FullyConv uses "resolution-preserving" convolutions with no stride and padding everywhere. Screen and minimap each pass through two conv layers (16 and 32 filters, 5×5 and 3×3).
  - Spatial action arguments come from a 1×1 conv with one output channel.
  - Non-spatial outputs (function-identifier policy, categorical arguments, and value baseline) come from linear layers on a 256-unit FC ReLU layer.
  - Unavailable function identifiers are masked and the distribution is renormalized.
  - The RL agents factor arguments independently, π(a|s) = ∏π(aˡ|s). An auto-regressive variant (arFullyConv) appears only in the supervised experiments.
  - Source: [ar5iv](https://ar5iv.labs.arxiv.org/html/1708.04782); [arXiv](https://arxiv.org/abs/1708.04782)
- SC2LE minigame results (best mean): DefeatRoaches FullyConv 100 vs. DeepMind novice 41 vs. GrandMaster 215. CollectMineralShards FullyConv 103 vs. novice 133 vs. GrandMaster 177. On the full game, the agents "are unable to make significant progress" — [ar5iv](https://ar5iv.labs.arxiv.org/html/1708.04782)
- **AlphaStar Unplugged (Mathieu et al. 2023; arXiv:2308.03526) [verified, search snippet]:** Unit selection uses a pointer network sampled auto-regressively (up to 64 times). The first arguments come from vector features, then the pointer heads run, and the "world" (2D point) argument is sampled last from upsampled feature planes. Entity embeddings are "scattered" onto the spatial grid — [arXiv](https://arxiv.org/pdf/2308.03526)
- The original AlphaStar paper (Vinyals et al., Nature 2019) [prior knowledge, not fetched] — [Nature](https://www.nature.com/articles/s41586-019-1724-z). Code reference: [github.com/deepmind/alphastar](https://github.com/deepmind/alphastar)
- The exact layout of AlphaStar's target-location head (deconv/upsampling ResNet) was not confirmed in a primary source this session — [AlphaStar Unplugged](https://arxiv.org/pdf/2308.03526)

### Inferences
- SC2LE's FullyConv shows the "spatial head from 1×1 conv + non-spatial head from FC on flattened features" pattern. The flattened FC is size-specific, so for size generalization the project should replace it with global pooling (see Q3 and Q5, KataGo).
- SC2LE's mask-and-renormalize for policies has a direct DQN analogue: set masked Q-values to −∞ before argmax and before the target max.

### Gaps
- No DQN-based SC2 agent with a spatial Q-map was researched this session. SC2 baselines are policy-gradient.
- I did not verify whether SC2LE trained at 64×64 for the RL experiments. The paper states N, M ≥ 64 suffices.

---

## Q3. Fully convolutional agents for map-size generalization (Earle 2020 fractal nets, Griddly, Neural MMO, μRTS/GridNet, KataGo, Lux AI)

### Takeaway
There are two families of evidence. (1) Per-cell outputs from an FCN or encoder-decoder (GridNet, KataGo's policy head, Earle's fractal nets) are size-agnostic by construction. (2) Any scalar head (value, a non-spatial action) needs a size-agnostic reduction: global average/max pooling (Griddly GAP agent, KataGo) or spatial pyramid pooling (Lemos et al. 2024). The empirical evidence is mixed. Training on mixed sizes helps (KataGo, μRTS). Zero-shot transfer to larger maps is plausible for local strategies but fails for global ones (Earle). Generalist multi-size agents can underperform size-specialists (Lemos et al.).

### Cited Findings
- **Earle 2020, "Using Fractal Neural Networks to Play SimCity 1 and Conway's Game of Life at Variable Scales" (arXiv:2002.03896) [verified, abstract level]:** RL agents play Micropolis (open-source SimCity 1) optimized for population. Fractal nets have recursive weights truncated to depths that depend on board size. The paper tests transfer from 16×16 training to 32×32. It includes a minigame designed to be unsolvable at large scales for strictly local strategies — [arXiv](https://arxiv.org/abs/2002.03896)
- **KataGo (Wu 2019; arXiv:1902.10565) [verified, full text via ar5iv]:**
  - The policy head is a 1×1 conv giving one logit per board point. The pass move is produced by "a fully connected linear layer from the globally pooled values", because "the pass move is not associated with any board location".
  - Global pooling uses mean, max, and a size-scaled mean (mean × (b − 14)/10), which "allows training weights that work across multiple board sizes".
  - An "on-board" input feature marks valid locations. The ownership loss is normalized by 1/b².
  - Training games are randomized over 9×9–19×19, with 37.5% rising to 50% on 19×19.
  - Source: [ar5iv](https://ar5iv.labs.arxiv.org/html/1902.10565)
- **Griddly (Bamford, Huang, Lucas; arXiv:2011.06363) [verified, search snippet]:** The baseline "GAPAgent" uses conv → global average pooling → linear layers, so one network processes any level H×W. Generalization was tested by training on 3 levels and evaluating on 2 unseen ones — [arXiv](https://arxiv.org/abs/2011.06363); [Griddly docs](https://griddly.readthedocs.io/en/latest/rllib/intro/index.html)
- **Grid-wise control / GridNet (Han et al.; ICML 2019) [verified, search snippet]:** An encoder-decoder outputs one action per grid cell. Each agent acts using the action at its own cell, and the design is combinable with Q-learning and actor-critic — [PDF](https://opus.lib.uts.edu.au/bitstream/10453/141479/2/han19a.pdf); [ICML slides](https://ICML.cc/media/icml-2019/Slides/4821.pdf)
- **Gym-μRTS (Huang, Ontañón, Bamford, Grela; CoG 2021; arXiv:2105.13807) [verified, search snippet]:** This is the GridNet-style per-cell action space with per-cell masks for source unit, action type, and parameters. Invalid action masking and action composition were called the two essential augmentations for a competitive 16×16 agent — [arXiv](https://arxiv.org/abs/2105.13807); [MicroRTS-Py repo](https://github.com/Farama-Foundation/MicroRTS-Py)
- **Lemos et al. 2024, "Enhancing Deep RL for Scale Flexibility in RTS Games" (Entertainment Computing preprint, Sep 2024) [verified, full text read; final venue/volume not checked]:**
  - Adds Spatial Pyramid Pooling (SPP) to the GridNet PPO critic, so a single model plays μRTS maps of any size.
  - Size-specialist training: the SPP model beat the Huang et al. 2021 baseline on 8×8 (70 points vs. 0, with the baseline losing all 100 games against CoacAI).
  - Generalist multi-size training: the generalist underperformed size-specialist baselines on 2 of 3 maps (−36.5 points on 16×16, only −3.5 on 24×24). The authors note limitations on very small maps.
  - Source: [Lancaster eprint PDF](https://eprints.lancs.ac.uk/223614/1/ENTCOM_Scale_invariant_Reinforcement_learning.pdf)
- **μRTS competition winner RAISocketAI (Goodfriend; arXiv:2402.08112) [verified, search snippet]:** Handled varied map sizes by training with wall padding and by switching among 7 policy networks by map and compute — [arXiv](https://arxiv.org/abs/2402.08112); [technical description](https://github.com/sgoodfriend/rl-algo-impls/blob/main/rl_algo_impls/microrts/technical-description.md)
- **Lux AI Season 1:** A secondary source reports the winning DRL agent used a GridNet-style action space with an actor-critic — [arXiv:2402.08112](https://arxiv.org/html/2402.08112v1). The Toad Brigade team's policy is confirmed as the 1st-place Lux AI agent in a NeurIPS 2022 Deep RL workshop paper — [arXiv:2301.01609](https://arxiv.org/pdf/2301.01609v2.pdf). Architecture details (fully convolutional, map sizes 12–32) were **not verified** this session.
- **Neural MMO (Suarez et al.; arXiv:1903.00784) [prior knowledge, not fetched]:** A massively multi-agent environment with variable population and map sizes — [arXiv](https://arxiv.org/abs/1903.00784). No size-generalization finding was verified here.
- **Impoola (arXiv:2503.05546) [verified, snippet via Griddly search]:** Replacing the flatten layer in Impala-CNN with global average pooling improves Procgen generalization — [arXiv](https://pdf.arxiv.org/abs/2503.05546)

### Inferences
- The project's per-tile Q-map is size-agnostic if the trunk is fully convolutional without flatten layers. The "wait" Q and any broadcast scalars must go through global pooling (KataGo-style mean + max + size-scaled mean) to stay size-agnostic.
- The receptive field is the main size-generalization risk. A tile's Q on a large map may depend on distant cores and conveyors beyond the FCN's receptive field. Earle's "unsolvable for local strategies" minigame illustrates this. Mitigations: global-pooling bias channels (KataGo), U-Net/dilated convs, or explicit distance-to-core input channels (as SAM uses shortest-path-distance channels).
- Lemos et al. warn that multi-size generalist training can cost per-size performance. A proposal should evaluate both "train on mixed sizes" and "train small, test large".

### Gaps
- No published DQN (value-based) agent was found that is explicitly evaluated for zero-shot transfer across map sizes. All size-generalization evidence found is from policy-gradient agents (PPO/A2C) or AlphaZero-style training.
- Earle's quantitative results were not extracted (abstract level only).
- Lux AI S1/S2/S3 winning architectures were not verified from primary write-ups (Kaggle discussion posts were not found).

---

## Q4. Action masking and large discrete action spaces

### Takeaway
Invalid action masking (logits → −∞, or Q-values → −∞) is theoretically sound for policy gradients (Huang & Ontañón). Masking becomes critical as the fraction of invalid actions grows. Penalizing invalid actions with negative reward fails in that regime. For DQN, the standard practice is to mask both the ε-greedy/argmax action selection and the max in the bootstrap target. A learned alternative is action elimination (Zahavy 2018). Generic large-action-space methods (Wolpertinger, action branching, auto-regressive heads) are less relevant when actions have natural spatial structure an FCN can exploit.

### Cited Findings
- **Huang & Ontañón, "A Closer Look at Invalid Action Masking in Policy Gradient Algorithms" (arXiv:2006.14171; FLAIRS 2022) [verified, abstract level]:** The masked gradient is a valid policy gradient, because masking is a state-dependent differentiable function in the action-distribution computation. Masking matters more as invalid actions increase, and the invalid-action-penalty alternative fails in that regime. The paper also studies removing the mask after training. Code: vwxyzjn/invalid-action-masking — [arXiv](https://arxiv.org/abs/2006.14171); [FLAIRS](https://journals.flvc.org/FLAIRS/article/view/130584)
- **Gym-μRTS masking ablation:** an 82% win rate with masking vs. 0% without at the most basic competence level, as **reported by the secondary source** arXiv:2402.08112. It was not confirmed in the original paper text — [arXiv:2402.08112](https://arxiv.org/html/2402.08112v1); [Gym-μRTS](https://arxiv.org/abs/2105.13807)
- **Kanervisto, Scheller, Hautamäki, "Action Space Shaping in Deep RL" (IEEE CoG 2020; arXiv:2004.00980) [verified, abstract level]:** Domain-specific removal of actions and discretization of continuous actions "can be crucial for successful learning" — [arXiv](https://arxiv.org/abs/2004.00980). The specific claim that its ablations show masking invalid actions is crucial comes from a 2025 secondary citation and is **unverified** — [arXiv:2501.14543](https://arxiv.org/html/2501.14543v1)
- **Zahavy et al., "Learn What Not to Learn: Action Elimination with Deep RL" (NeurIPS 2018; arXiv:1809.02121) [verified, abstract level]:** AE-DQN pairs DQN with an Action Elimination Network trained on an external elimination signal. It gives speedup and robustness over vanilla DQN in text games with >1,000 actions — [arXiv](https://arxiv.org/abs/1809.02121); [NeurIPS listing](https://mlanthology.org/neurips/2018/zahavy2018neurips-learn)
- **Dulac-Arnold et al., "Deep RL in Large Discrete Action Spaces" (Wolpertinger; arXiv:1512.07679) [verified, abstract level]:** An actor proposes a continuous proto-action, k-nearest-neighbour lookup finds candidate discrete actions, and the critic re-ranks them. It is trained with DDPG and demonstrated on up to 1M actions — [arXiv](https://arxiv.org/abs/1512.07679)
- **Carcassonne tile-placement agent (arXiv:2208.09094) [verified, snippet]:** A CNN agent uses a flat action vector of 38,400 actions on a 40×40 board (rotations × placements × meeples), with illegal moves masked. This is a board-game precedent for heavy masking of a spatial action space, though with a flat head — [arXiv](https://arxiv.org/pdf/2208.09094)
- **Action Branching Architectures (Tavakoli, Pardo, Kormushev; AAAI 2018; arXiv:1711.08946) [prior knowledge, not fetched]:** Factorizes a combinatorial action into independent per-dimension Q-heads with a shared trunk (BDQ) — [arXiv](https://arxiv.org/abs/1711.08946)
- SC2LE masks unavailable action types and renormalizes; Gym-μRTS supplies per-cell masks for unit, action type, and parameters — [SC2LE ar5iv](https://ar5iv.labs.arxiv.org/html/1708.04782); [Gym-μRTS](https://arxiv.org/abs/2105.13807)

### Inferences
- For the project's DQN, set masked Q-values to −∞ (or a large negative constant) at three points: (1) ε-greedy exploration, which should sample uniformly among *valid* actions only (valid tiles ∪ {wait}); (2) the argmax for the online action in Double DQN; (3) the evaluation max/argmax on s′, which must use the s′ mask stored in the replay buffer. Forgetting (3) lets the target bootstrap from invalid, never-trained tiles. That is a known source of Q overestimation (inferred from DQN's max-operator overestimation; see van Hasselt et al. 2015 in Q6).
- Because non-ore tiles are always invalid, their Q outputs never receive gradient (single-pixel backprop). Masking therefore costs nothing in learning signal but is essential at selection time.
- Exploration subtlety: ε-uniform over tiles (rather than over regions) biases exploration toward large ore regions. Sampling a region uniformly, then a tile within it, would be unbiased. The same issue applies to choosing between per-tile argmax and region-pooled Q.
- Wolpertinger and action branching suit unstructured large action sets. With a spatial FCN, every action's Q is computed in one forward pass at no extra cost, so those methods are unnecessary. This is an argument to include in the proposal.

### Gaps
- I found no paper that specifically and rigorously analyses invalid-action masking for *value-based* (DQN) methods, analogous to Huang & Ontañón for policy gradients. Masking in DQN is widely used but appears to be folklore or engineering practice in the sources found.
- The original Kanervisto ablation numbers were not retrieved.

---

## Q5. Combining a spatial Q-map with a non-spatial action ("wait") — precedents

### Takeaway
The closest exact precedent is the Go engines. AlphaGo Zero and KataGo output b×b per-point move logits plus one "pass" logit. In KataGo the pass logit comes from a linear layer on globally pooled features, so it is size-agnostic. SC2LE FullyConv is the other precedent: a spatial head from a 1×1 conv with non-spatial heads from an FC layer, joined by an auto-regressive or factored structure. VPG (two spatial maps, joint argmax) shows how to compare Q across action types. No paper was found that does this inside a DQN with a dueling decomposition.

### Cited Findings
- KataGo: "a fully connected linear layer from the globally pooled values ... outputting ... the logits ... for making the pass move", since "the pass move is not associated with any board location". The spatial logits come from a 1×1 conv. Both are concatenated into one softmax of size b²+1 — [ar5iv KataGo](https://ar5iv.labs.arxiv.org/html/1902.10565)
- AlphaGo Zero's policy outputs 19×19+1 move probabilities (including pass) [prior knowledge, not fetched] — [Nature 2017](https://www.nature.com/articles/nature24270)
- SC2LE: the non-spatial action type comes from an FC layer, spatial arguments from a 1×1 conv, and the factored policy is the product of independent heads (auto-regressive only in the supervised variant) — [ar5iv SC2LE](https://ar5iv.labs.arxiv.org/html/1708.04782)
- VPG: separate push and grasp FCNs each produce a pixel-wise Q map, and the executed action is the global argmax across both maps (and 16 rotations) — [project page](https://vpg.cs.princeton.edu); [ar5iv](https://ar5iv.arxiv.org/html/1803.09956)
- Dueling DQN (Wang et al. 2016; arXiv:1511.06581) [prior knowledge, not fetched]: Q(s,a) = V(s) + A(s,a) − mean_a A(s,a); the value stream is a scalar from a separate head — [arXiv](https://arxiv.org/abs/1511.06581)

### Inferences
- The recommended design for the project, synthesized from KataGo + SC2LE + Dueling, has four parts:
  1. FCN trunk → 1×1 conv → per-tile Q map.
  2. Global pool (mean, max, optionally mean×size-scale) → small MLP → Q_wait.
  3. Concatenate into a vector of length H·W+1, apply the mask (wait is always valid), and take the argmax.
  4. Optional dueling form: a pooled V(s) plus per-tile and wait advantages. The mean-subtraction must run over *valid* actions only, otherwise masked tiles distort the baseline, and the denominator varies with map size.
- Calibration risk: Q_wait and the tile Qs come from different heads and are trained only when chosen. If one head is systematically over-estimated, the argmax collapses to it. Double DQN and ensuring "wait" is explored are mitigations. VPG's two-map joint argmax faces the same issue and works in practice.
- Region semantics: since a tile maps to its ore region, all tiles in a region are effectively duplicate actions. Two options:
  - (a) Pool per-tile Q within each region (mean or max) to produce one Q per region. This is closer to the action's semantics and fixes the exploration bias.
  - (b) Keep per-tile actions but train all tiles in the region toward the same target.

  No direct precedent was found for either, though (a) resembles "segment-pooling" and is a project-specific design choice to justify.

### Gaps
- No precedent found for a value-based (DQN) agent combining a spatial Q-map with a scalar "no-op/wait" Q head. KataGo and SC2 are policy/AlphaZero-style. This is a genuine gap the project can claim.
- No literature found on pooling Q-values over variable-size regions or superpixels as an action-abstraction layer.

---

## Q6. DQN improvements likely needed (Double DQN, Dueling, PER, n-step, Rainbow) and high discount factors / delayed reward

### Takeaway
Rainbow's ablation identifies prioritized replay and multi-step (n-step) returns as the most impactful DQN extensions, with distributional RL next. Dueling was the most dispensable. Long-horizon, delayed reward (a drill placement pays off after many ticks) argues for n-step returns, possibly SAM-style duration-aware discounting, and care at γ ≥ 0.99. Pohlen et al. show γ = 0.999 is achievable with a transformed Bellman operator plus a temporal-consistency loss.

### Cited Findings
- **Rainbow (Hessel et al.; AAAI 2018; arXiv:1710.02298) [verified, search-level]:** Combines Double DQN, PER, dueling, n-step, distributional, and noisy nets. In ablation, removing prioritized replay or multi-step caused the largest median drops, with distributional next — [arXiv](https://arxiv.org/abs/1710.02298); [ar5iv](https://ar5iv.labs.arxiv.org/html/1710.02298). A survey notes dueling was the component removable without a noticeable loss — [arXiv:1906.10025](https://arxiv.org/pdf/1906.10025)
- **Pohlen et al., "Observe and Look Further" (arXiv:1805.11593) [verified, abstract level]:** A transformed Bellman operator (handles unclipped rewards of varying scale) plus a temporal-consistency loss enables γ = 0.999 instead of 0.99. The authors identify DQN over-generalization between successive states as the destabilizer at high γ. The agent exceeds average human performance on 40 of 42 Atari games and solves Montezuma's Revenge level 1 — [arXiv](https://arxiv.org/abs/1805.11593)
- **Spatial action maps** used Double DQN with a duration-scaled discount γ = 0.99^(0.25·dist) for variable-length macro actions — [arXiv PDF](https://arxiv.org/pdf/2004.09141)
- Double DQN (van Hasselt, Guez, Silver; arXiv:1509.06461) [prior knowledge, not fetched] — [arXiv](https://arxiv.org/abs/1509.06461)
- Prioritized Experience Replay (Schaul et al.; arXiv:1511.05952) [prior knowledge, not fetched] — [arXiv](https://arxiv.org/abs/1511.05952)
- Dueling Network Architectures (Wang et al.; arXiv:1511.06581) [prior knowledge, not fetched] — [arXiv](https://arxiv.org/abs/1511.06581)

### Inferences
- Minimal recommended stack for the project: Double DQN + n-step returns (n ≈ 3–10 environment decisions) + Huber loss + target network. Add prioritized replay if sample efficiency matters. Dueling is optional, with the caveat about masked means. Distributional and noisy nets are probably out of scope for a term project.
- If "wait" advances the game by a variable number of ticks, use γ^Δt discounting per transition (SAM precedent, semi-MDP style). Otherwise the agent's effective horizon depends on how often it waits.
- High γ (≥0.995) for slow factory payoffs may destabilize DQN (Pohlen). Alternatives are reward shaping (SAM used partial shaped rewards) or the h-transform.

### Gaps
- No DQN-specific study was found of n-step choice under masked spatial action spaces.
- Rainbow's exact per-component median numbers were not extracted.
- No literature found on DQN in factory or automation games (Factorio/Mindustry) using spatial action maps. This appears to be an open niche, but a dedicated search for Factorio RL was outside this scope.
