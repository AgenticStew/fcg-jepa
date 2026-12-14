# Hydrogen Agent 3 — JEPA Breakthrough Novelty & Prior-Art Audit (2024–2026 arXiv)

**Date:** 2026-12-13  
**Scope:** Exhaustive prior-art audit across 2024–2026 arXiv/OpenReview literature for four candidate JEPA world-model breakthrough directions **(A–D)**, identifying exact paper overlaps, crowded neighborhoods, and defensible white space so we do not reinvent existing work.

---

## Executive Summary & Novelty Risk Matrix

The 2026 JEPA world-model ecosystem exploded following **DINO-WM** (`arXiv:2411.04983`), **PLDM** (`arXiv:2502.14819`), **V-JEPA 2** (`arXiv:2506.09985`), **LeJEPA / SIGReg** (`arXiv:2511.08544`), and **LeWorldModel (LeWM)** (`arXiv:2603.19312`). Several exact sub-problems targeted by (A)–(D) already have 2026 preprints addressing pieces of them—especially action-contrastive inverse dynamics in (C) and anti-isotropy / backbone rank collapse in (D).

| Candidate Direction | Prior-Art Saturation | Highest-Overlap Papers | Defensible White Space / Pivot Requirement |
| :--- | :--- | :--- | :--- |
| **(A) End-to-End Quasimetric / Geodesic / Triangle-Inequality JEPA from Offline Pixels+Actions** | **HIGH OVERLAP** | Destrade et al. (`arXiv:2601.00844`), Kobanda & Radji (`arXiv:2602.12245`), SpecWM (`arXiv:2610.15429`), Mylonas & Spyropoulos (`arXiv:2611.17529`) | Must avoid generic "quasimetric/value-shaped JEPA" framing; white space is **strictly offline, reward-free, suboptimal-trajectory stitching** where an asymmetric IQE/geodesic planning metric is decoupled from forward transition prediction without frozen backbones or post-hoc adapters. |
| **(B) Surprise-Weighted / Interaction-Gated / Conditional-Variance Regularization (No Manual Channel Splits)** | **LOW OVERLAP (HIGH NOVELTY)** | Ren et al. Slow SVReg (`arXiv:2611.35007`), TI-JEPA (`arXiv:2610.04585`), HPI-JEPA (`arXiv:2609.33497`), MotionJEPA (`arXiv:2609.23881`), Causal-JEPA (`arXiv:2602.11389`) | **Strongest greenfield opportunity.** All major 2026 solutions to resting-object / rare-contact erasure use **manual channel splits** (slow vs. fast channels, pose vs. motion codes, perception vs. control slices) or **object slots**. Dynamic, channel-agnostic **surprise-weighted / interaction-gated conditional-variance** regularization in a monolithic pixel JEPA is unaddressed. |
| **(C) Counterfactual Action-Sensitivity / Null-Action Anchor / Jacobian Conditioning for Progress Stalls** | **MODERATE–HIGH OVERLAP (CROWDED IDM NEIGHBORHOOD)** | Contrastive Action Grounding (Deng & Carvalho, OpenReview), Delta-JEPA (`arXiv:2606.31232`), AC-MTM (`arXiv:2608.17542`), CALI (`arXiv:2612.07779`), Counterfactual WMs (`arXiv:2611.24778`), Jacobian Centroids (`arXiv:2609.33940`), Curvature Reg (`arXiv:2611.30064`) | Plain IDM / Action-NCE / `GT-Zero` gap is **already claimed**. White space is specifically **training-time null-action fixed-point anchoring** ($P(z_t, 0) \approx z_t$ modulo passive drift) **coupled with explicit action-Jacobian ($\partial \hat{z}_{t+1}/\partial a_t$) conditioning** to eliminate *hallucinated progress stalls* during MPC optimization. |
| **(D) Bi-Lipschitz / Local Isometry / Spectral-Entropic Anti-Collapse Defeating EP Blind Spots + BN Hidden Collapse + Isotropic Distortion** | **MODERATE–HIGH OVERLAP (INDIVIDUAL SYMPTOMS CLAIMED)** | PolarReg (`arXiv:2611.31216`), $\lambda$-JEPA / SACReg (`arXiv:2609.35288`), HamJEPA (`arXiv:2605.20107`), SVReg (`arXiv:2611.35007`), Decision-Metric Alignment (`arXiv:2608.18746`), Weak-SIGReg (`arXiv:2603.05924`) | Anti-isotropy (`PolarReg`, `HamJEPA`) and backbone rank collapse (`SACReg`) are already published in SSL/JEPA. Novelty holds **only** if a single geometric objective (local bi-Lipschitz / isometry + spectral-entropic floor) is proven to defeat **all three pathologies simultaneously inside action-conditioned pixel world models**, beating `PolarReg`, `SACReg`, `SVReg`, and `AC-MTM` on planning. |

---

## Anchor Baseline Literature (2024–2026)

1. **DINO-WM** — Gaoyue Zhou, Hengkai Pan, Yann LeCun, Lerrel Pinto. *"DINO-WM: World Models on Pre-trained Visual Features enable Zero-shot Planning."* [`arXiv:2411.04983`](https://arxiv.org/abs/2411.04983) (Nov 2024). Frozen DINOv2 patch dynamics + MPC planning without pixel reconstruction.
2. **PLDM** — Vlad Sobal et al. *"Learning from Reward-Free Offline Data: A Case for Planning with Latent Dynamics Models."* [`arXiv:2502.14819`](https://arxiv.org/abs/2502.14819) (Feb 2025). Reward-free offline JEPA planning benchmarked against offline RL.
3. **V-JEPA 2 / V-JEPA 2-AC** — Mido Assran, Adrien Bardes, Yann LeCun et al. *"V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning."* [`arXiv:2506.09985`](https://arxiv.org/abs/2506.09985) (Jun 2025). Internet-scale video JEPA + action-conditioned robot planning.
4. **LeJEPA / SIGReg** — Randall Balestriero, Yann LeCun. *"LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics."* [`arXiv:2511.08544`](https://arxiv.org/abs/2511.08544) (Nov 2025). Replaces EMA/stop-grad with Sketched Isotropic Gaussian Regularization (**SIGReg**) via random 1D projections and the Epps–Pulley characteristic-function test.
5. **What Drives Success in Physical Planning with JEPAs** — Basile Terver, Tsung-Yen Yang, Jean Ponce, Adrien Bardes, Yann LeCun. *"What Drives Success in Physical Planning with Joint-Embedding Predictive World Models?"* [`arXiv:2512.24497`](https://arxiv.org/abs/2512.24497) (Dec 2025). Systematic ablation of architecture, objectives, and planners vs. DINO-WM and V-JEPA 2-AC.
6. **LeWorldModel (LeWM)** — Lucas Maes, Quentin Le Lidec, Damien Scieur, Yann LeCun, Randall Balestriero. *"LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels."* [`arXiv:2603.19312`](https://arxiv.org/abs/2603.19312) (Mar 2026). Stable end-to-end pixel JEPA using a two-term loss (latent prediction + SIGReg).

---

## Detailed Audit by Direction

### (A) Geodesic / Shortest-Path / Temporal-Triangle-Inequality / Quasimetric Geometry from Offline Pixels+Actions Inside End-to-End JEPA

#### Exact Prior Art
1. **QRL & IQE (Pre-JEPA Quasimetric Foundations):**
   - Tongzhou Wang, Phillip Isola. *"Improved Representation of Asymmetrical Distances with Interval Quasimetric Embeddings."* [`arXiv:2211.15120`](https://arxiv.org/abs/2211.15120) (NeurIPS 2022 NeurReps Workshop). Introduces **IQE** parameterizing asymmetric distances satisfying the triangle inequality.
   - Tongzhou Wang, Antonio Torralba, Phillip Isola, Amy Zhang. *"Optimal Goal-Reaching Reinforcement Learning via Quasimetric Learning."* [`arXiv:2304.01203`](https://arxiv.org/abs/2304.01203) (ICML 2023). Establishes **QRL** via quasimetric triangle-inequality optimization for goal-reaching value functions.
2. **Value-Guided Action Planning with JEPA World Models (DIRECT OVERLAP):**
   - Matthieu Destrade, Oumayma Bounou, Quentin Le Lidec, Jean Ponce, Yann LeCun. [`arXiv:2601.00844`](https://arxiv.org/abs/2601.00844) (Jan 2026).
   - **What it does:** Explicitly shapes the JEPA representation space during training so that an embedding distance (or **quasi-distance**) approximates the negative goal-conditioned value function for a reaching cost, enforcing quasimetric / directed triangle-inequality constraints during training to eliminate flat/misleading local minima in MPC planning.
3. **Intrinsic-Energy JEPAs Induce Quasimetric Spaces (THEORETICAL OVERLAP):**
   - Anthony Kobanda, Waris Radji. *"Intrinsic-Energy Joint Embedding Predictive Architectures Induce Quasimetric Spaces."* [`arXiv:2602.12245`](https://arxiv.org/abs/2602.12245) (Feb 2026).
   - **What it does:** Proves that if a JEPA's compatibility energy is defined intrinsically via a least-action principle (infimum of accumulated effort along admissible trajectories), it satisfies the temporal triangle inequality and induces a quasimetric space, bridging JEPA energies with QRL.
   - **Critical distinction:** Purely theoretical/structural; the authors explicitly state they *"do not propose planners or additional experiments"* and perform no pixel-level training.
4. **World Modeling through Spectral Alignment (SpecWM):**
   - Stanford / ETH Zürich / Randall Balestriero. *"World Modeling through Spectral Alignment."* [`arXiv:2610.15429`](https://arxiv.org/abs/2610.15429) (Oct 2026).
   - **What it does:** Trains pixel-based JEPA world models end-to-end by matching embedding geometry to a target similarity kernel, including **fully self-supervised temporal ordering kernels** (no state labels) mapped to behavioral successor measures. Beats LeWM substantially on OGBench Cube (52% $\to$ 68%), OGBench Scene (49% $\to$ 77%), and CALVIN (29% $\to$ 51%).
5. **Learning Latent Goal Costs for Visual World-Model Planning with an Expanding Curriculum:**
   - Konstantinos Mylonas, Thrasyvoulos Spyropoulos. [`arXiv:2611.17529`](https://arxiv.org/abs/2611.17529) (Nov 2026).
   - **What it does:** Fits a small residual adapter over **frozen** I-JEPA embeddings using trajectory ordering (from an expanding online planning curriculum with failed + successful rollouts) to align latent costs with shortest legal-path orderings around obstacles (DotWall, PointMaze), without retraining the encoder or world model.
6. **H-JEPA (Hierarchical World Models):**
   - Wancong Zhang, Basile Terver, Michael Rabbat, Yann LeCun, Randall Balestriero. *"H-JEPA: End-to-End Learning of Hierarchical World Models for Visual Planning."* [`arXiv:2610.06805`](https://arxiv.org/abs/2610.06805) (Oct 2026). End-to-end multi-level action-conditioned JEPA where higher levels learn smooth costs tracking shortest paths around walls via temporal abstraction, rather than an explicit quasimetric/triangle-inequality loss.
7. **TD-JEPA:**
   - Marco Bagatella, Matteo Pirotta, Ahmed Touati, Alessandro Lazaric, Andrea Tirinzoni. *"TD-JEPA: Latent-predictive Representations for Zero-Shot Reinforcement Learning."* [`arXiv:2510.00739`](https://arxiv.org/abs/2510.00739) (Oct 2025). Uses temporal-difference latent prediction from offline reward-free data (including ExoRL/OGBench pixels) to recover successor features for zero-shot RL, not shortest-path quasimetric geometry inside an MPC world model.
8. **Decision-Metric Alignment (DA-LeWM):**
   - Jiawei Wang, Ke Rui, Yushen Zuo, Yichun Feng, Minglei Li. [`arXiv:2608.18746`](https://arxiv.org/abs/2608.18746) (Aug 2026). Diagnoses Euclidean cost vs. real progress rank mismatch (Plan-Real Spearman, CEM-stage Spearman) and augments LeWM with IDM + goal-action heads rather than quasimetric geometry.

#### Audit Verdict for (A)
- **Do NOT pitch** "quasimetric / triangle-inequality / shortest-path cost shaping in JEPA" as novel in general—**Destrade et al. (`arXiv:2601.00844`)** already enforces quasi-distance / reaching-cost geometry in JEPA training, **Kobanda & Radji (`arXiv:2602.12245`)** already proved the intrinsic-energy quasimetric theorem, **SpecWM (`arXiv:2610.15429`)** already aligns pixel JEPA geometry via self-supervised temporal kernels, and **Mylonas & Spyropoulos (`arXiv:2611.17529`)** already aligns frozen JEPA goal costs to shortest legal paths.
- **Surviving White Space (Narrow):** An end-to-end pixel+action JEPA that **decouples** the forward rollout latent (for accurate local physics prediction) from a jointly trained **IQE/quasimetric geodesic head** learned *purely offline without state labels, rewards, or online curriculum rollouts*, specifically demonstrating **cross-trajectory shortest-path stitching** on asymmetric/one-way obstacle tasks where both `2601.00844` (if reliant on reaching value approximations) and `2610.15429` (symmetric/kernel-based spectral alignment) fail to enforce directed triangle-inequality stitching. Must directly baseline against `2601.00844` and `SpecWM`.

---

### (B) Surprise-Weighted / Interaction-Gated / Conditional-Variance Regularization to Preserve Rare-Contact Resting Objects Without Manual Slow/Fast Channel Splits

#### Exact Prior Art
1. **The Content–Geometry Tradeoff in World Models: When JEPA Learns Latent Maps (CLOSEST PRIOR ART):**
   - Mengye Ren, Ying Wang, Chris Hoang, Yilun Kuang, Yann LeCun. [`arXiv:2611.35007`](https://arxiv.org/abs/2611.35007) (Nov 2026).
   - **What it does:** Explicitly identifies the exact failure mode: variance-floor geometry regularizers (**SVReg**, Sliced Variance Regularization) create smooth navigation maps but **discard slowly changing / rare-contact resting objects** (e.g., the pushed block pose in **PushT**).
   - **How it solves it (and its exact limitation):** Proposes **Slow SVReg**, which manually designates a subset of **slow channels** (penalized by variance-normalized slowness) paired with a **gated residual predictor** (initialized near 0.1 to copy unchanged states cheaply). This is a *manual channel split* plus architectural residual bias, not a dynamic surprise/interaction-gated regularizer.
2. **Frozen in a Frame: The Velocity Blind Spot in JEPA World Models (TI-JEPA):**
   - Tinghe Zhang, Chunyu Liu, Yu Leon Liu, Zerui Zhao, Jiaheng Chen, Yucheng Xiao, Jiaxing Li, Yunlong Wang, Alex Lamb. [`arXiv:2610.04585`](https://arxiv.org/abs/2610.04585) (Oct 2026).
   - **What it does:** Proves single-frame JEPA embeddings encode zero velocity; fixes it via **TI-JEPA**, which manually splits the latent into a **pose code** and an explicit **finite-difference motion code**. Again, a manual architectural split.
3. **Hamiltonian JEPA (HPI-JEPA):**
   - Tamim Zoabi, Ameen Ali, Lior Wolf. *"Hamiltonian JEPA: Action-Conditioned World Models with an Inherited Control State."* [`arXiv:2609.33497`](https://arxiv.org/abs/2609.33497) (Sep 2026).
   - **What it does:** Manually partitions a wide perceptual code (Bures-Wasserstein regularized) from a fixed orthonormal slice serving as the Port-Hamiltonian control state. Again, a manual structural split.
4. **MotionJEPA (DISReg):**
   - Markus Karmann, Shile Li, Christian Internò, Bruno Andreis, David Klindt, Randall Balestriero, Jindong Gu, Philip Torr, et al. *"MotionJEPA: Preventing Temporal Feature Collapse by Capturing Visual Changes in Latent Space."* [`arXiv:2609.23881`](https://arxiv.org/abs/2609.23881) (Sep 2026).
   - **What it does:** Addresses the *opposite* failure mode—standard JEPA's slow-feature bias suppressing fast/dynamic changes—using **DISReg** (Difference Image and Single image embedding Regularization) without action labels. Does not solve rare-contact resting-object retention via interaction/surprise gating.
5. **Causal-JEPA (C-JEPA):**
   - Heejeong Nam, Quentin Le Lidec, Lucas Maes, Yann LeCun, Randall Balestriero. *"Causal-JEPA: Learning World Models through Object-Level Latent Masking."* [`arXiv:2602.11389`](https://arxiv.org/abs/2602.11389) (Feb 2026).
   - **What it does:** Enforces interaction-dependent dynamics via object-level masking, but requires **object-centric slot/segmentation decompositions** rather than operating on unstructured pixel JEPA embeddings.
6. **Conditional Variance & Rare-Contact Context:**
   - **H-JEPA** (`arXiv:2610.06805`) logs conditional trace variance $\text{Tr}\operatorname{Var}(z_{t+1}|z_t, a_t)$ diagnostically, and **The SIGReg Objective as Variational Free Energy** (`arXiv:2607.13612`, Jul 2026) connects SIGReg to active inference, while **Physical AI through Touch** (`arXiv:2612.02242`, Dec 2026) benchmarks rare contact transitions. None propose surprise-weighted or interaction-gated conditional-variance regularization to preserve resting objects in JEPA.

#### Audit Verdict for (B)
- **HIGH NOVELTY / STRONGEST GREENFIELD CANDIDATE.**
- Every 2026 JEPA solution to the slow/static-content vs. fast-dynamics/geometry dilemma either **manually partitions channels** (`Slow SVReg` `2611.35007`, `TI-JEPA` `2610.04585`, `HPI-JEPA` `2609.33497`), requires **object slots** (`Causal-JEPA` `2602.11389`), or targets fast motion rather than rare-contact resting objects (`MotionJEPA` `2609.23881`).
- **Clear White Space:** A channel-agnostic regularizer in a unified pixel JEPA that uses **prediction surprise / transition residual energy** or **action-interaction gating** to selectively boost variance/information preservation on rare-contact, sparse-interaction events (and prevent resting-object erasure during long idle intervals) **without any manual slow/fast channel splits**. Direct baseline to beat: **Slow SVReg (`arXiv:2611.35007`)** on PushT and OGBench manipulation tasks.

---

### (C) Counterfactual Action-Sensitivity / Zero-Action-Invariance / Null-Action-Anchor or Jacobian Conditioning to Prevent Hallucinated Progress Stalls at Training Time

#### Exact Prior Art
1. **Contrastive Action Grounding for Object-Centric World Models (DIRECT OVERLAP ON ZERO-ACTION GAP):**
   - Thomas Deng, Zubin Carvalho (OpenReview, 2025/2026, LIBERO-100 / VideoSAUR).
   - **What it does:** Diagnoses action collapse in JEPA world models via the **$\text{GT}-\text{Zero}$ gap** (prediction difference between ground-truth actions and zeroed/null actions), showing standard objectives collapse this gap to ~0. Fixes it with a **contrastive action loss** forcing predictions under distinct action sequences to diverge.
2. **Delta-JEPA:**
   - Zhenghao Zhang et al. *"Delta-JEPA: Learning Action-Sensitive World Models via Latent Difference Decoding."* [`arXiv:2606.31232`](https://arxiv.org/abs/2606.31232) (Jun 2026).
   - **What it does:** Adds a Latent Difference Action Decoder (LDAD) predicting $a_t$ from $\Delta z_t = z_{t+1} - z_t$ to force different actions to induce distinguishable latent changes.
3. **No Gaussian Required (AC-MTM):**
   - Jack Boylan, Chris Hokamp. *"No Gaussian Required: Contrastive Inverse Dynamics for JEPA World Models."* [`arXiv:2608.17542`](https://arxiv.org/abs/2608.17542) (Aug 2026).
   - **What it does:** Replaces SIGReg with a training-only inverse-dynamics head trained with **Action-NCE** (batch contrastive action identification from latent transitions), beating SIGReg on OGBench Visual Scene ($80.0 \pm 2.0\%$ vs. $58.0 \pm 2.0\%$).
4. **Invariance Is Not Enough (CALI):**
   - Jing Li, Ziying Song. *"Invariance Is Not Enough: Action-Grounding for Distractor-Robust Planning with JEPA World Models."* [`arXiv:2612.07779`](https://arxiv.org/abs/2612.07779) (Dec 2026). Combines cross-view predictive equivalence with a training-only inverse-dynamics objective on latent changes to preserve action-conditioned planning costs under distractors.
5. **Counterfactual World Models: JEPAs That Reason About "What If":**
   - Randall Balestriero, Yann LeCun, Kerda Varaku. [`arXiv:2611.24778`](https://arxiv.org/abs/2611.24778) (Nov 2026).
   - **What it does:** Inference-time residual reuse $\hat{y}(a') = y + \mu(H, a') - \mu(H, a)$ exploiting $O(h^2)$ smoothness of action-disturbance interactions. **No training-time regularization, no Jacobian conditioning, no progress-stall fix.**
   - *(Also note **WhatIf**, Xu Yang, Kailai Sun, Qianchuan Zhao, [`arXiv:2611.33745`](https://arxiv.org/abs/2611.33745), Nov 2026: counterfactual advantage planning over action-grounded causal graphs, not pixel JEPA Jacobian/null-action training.)*
6. **Behavioral Monitoring of JEPA World Models with Jacobian Centroids:**
   - Thomas Walker, Randall Balestriero, Richard Baraniuk. [`arXiv:2609.33940`](https://arxiv.org/abs/2609.33940) (Sep 2026).
   - **What it does:** Uses JVP-computed Jacobian row-sums at **test time** to detect when the predictor is behaviorally unresponsive to actions/goals before executing plans. Does **not** condition or regularize the action Jacobian during training.
7. **How Latent Transition Geometry Matters for Planning in World Models:**
   - Xuanya Zhu, Da Li, Xiatian Zhu. [`arXiv:2611.30064`](https://arxiv.org/abs/2611.30064) (Nov 2026). Investigates **curvature regularization** on latent transition fields, decomposing them into affine/non-affine terms and showing curvature regularization dampens non-affine action sensitivity while preserving goal-directed divergence.
8. **Verify then Steer (PHAR):**
   - Jiewen Hou, Guanxiang Qi, Meina Kan, Shiguang Shan, Xilin Chen. *"Verify then Steer: Progress Hallucination-Aware Recovery for Continuous Vision-and-Language Navigation."* [`arXiv:2611.32400`](https://arxiv.org/abs/2611.32400) (Nov 2026). Studies "progress hallucination" in test-time VLN via VLM residual-stream probes + bandit rewinding; outside JEPA continuous control.

#### Audit Verdict for (C)
- **CROWDED ON INVERSE DYNAMICS / CONTRASTIVE ACTION LOSSES; WHITE SPACE REMAINS ON TRAINING-TIME NULL-ACTION ANCHORING + ACTION-JACOBIAN CONDITIONING FOR PROGRESS STALLS.**
- **Do NOT pitch** Action-NCE, latent-difference inverse dynamics, or measuring the $\text{GT}-\text{Zero}$ gap as novel—`Delta-JEPA` (`2606.31232`), `AC-MTM` (`2608.17542`), `CALI` (`2612.07779`), `DA-LeWM` (`2608.18746`), and Deng & Carvalho already own that space.
- **Surviving White Space:** Two specific mechanisms remain unowned at training time inside pixel JEPAs:
  1. **Explicit Null-Action / Zero-Action Anchor Consistency** ($P(z_t, a_{\text{null}}) \approx z_t$ or bounded passive-dynamics residual) to prevent the predictor from **hallucinating goalward progress when action is zero or blocked** (wall/contact stalls where CEM exploits optimistic predictor drift). Note that Action-NCE/IDM do *not* anchor $a=0$ to physical stasis—an encoder/predictor can still separate actions in batch while hallucinating forward drift at $a=0$ or near obstacles!
  2. **Training-Time Action-Jacobian Conditioning** (penalizing vanishing singular values or pathological rank/ill-conditioning of $J_a = \partial P(z_t, a)/\partial a$ rather than merely monitoring it at test time as in `2609.33940` or damping non-affine curvature as in `2611.30064`).

---

### (D) Bi-Lipschitz / Local Isometry / Spectral-Entropic or Energy-Based Anti-Collapse Defeating Epps–Pulley Blind Spots, BatchNorm Hidden Collapse, and Isotropic Distortion

#### Exact Prior Art
1. **LeJEPA Features Are Not Isotropic, and Should Not Be (DIRECT OVERLAP ON EPPS–PULLEY FAILURE & ISOTROPIC DISTORTION):**
   - Richeek Das, Pratik Chaudhari. [`arXiv:2611.31216`](https://arxiv.org/abs/2611.31216) (Nov 2026).
   - **What it proves:** (i) SIGReg (Epps–Pulley) fails in practice to enforce its isotropic Gaussian target; (ii) isotropic Gaussian targets are fundamentally wrong because JEPA alignment inherently couples embedding magnitude and direction (**isotropic distortion**). Proposes **PolarReg** (independent marginal regularization on magnitude and direction), matching ImageNet-1k accuracy in $4.7\times$ fewer epochs (+1.8 points).
2. **Beyond Isotropy in JEPAs: Hamiltonian Geometry and Symplectic Prediction (HamJEPA):**
   - Robert Jenkinson Alvarez. [`arXiv:2605.20107`](https://arxiv.org/abs/2605.20107) (May 2026).
   - **What it proves:** Derives a closed-form **"price of isotropy"** for non-Euclidean/structured geometries; replaces fixed isotropic marginal targets with symplectic leapfrog prediction plus **scale and spectral floors**.
3. **$\lambda$-JEPA: Spectral Anti-Collapse Regularization for Self-Supervised Learning (DIRECT OVERLAP ON HIDDEN COLLAPSE BEHIND PROJECTORS/NORMALIZERS):**
   - Berker Demirel et al. [`arXiv:2609.35288`](https://arxiv.org/abs/2609.35288) (Sep 2026).
   - **What it proves:** Even when projection-head anti-collapse regularizers prevent collapse at the output, the **backbone** suffers hidden dimensional collapse (low effective rank). Proposes **SACReg** (Spectral Anti-Collapse Regularization) derived from layer-wise $\lambda$-balance applied directly to backbone representation covariance.
4. **The Content–Geometry Tradeoff (`SIGReg-BN` & `SVReg`):**
   - Mengye Ren et al. [`arXiv:2611.35007`](https://arxiv.org/abs/2611.35007) (Nov 2026). Explicitly evaluates **SIGReg-BN** (SIGReg after a BatchNorm MLP projector) vs. **SVReg** (sliced variance floor) in world models.
5. **Other SIGReg Alternatives & Manifold Variants:**
   - **Rectified LpJEPA / RDMReg** — Yilun Kuang et al. [`arXiv:2602.01456`](https://arxiv.org/abs/2602.01456) (Feb 2026). Replaces isotropic Gaussian with Rectified Generalized Gaussian for sparse max-entropy representations.
   - **Weak-SIGReg** — [`arXiv:2603.05924`](https://arxiv.org/abs/2603.05924) (Mar 2026). Sketched covariance regularization acting as "Soft Batch Normalization".
   - **LocaLeJEPA** — Kartik Tandon et al. [`arXiv:2610.28458`](https://arxiv.org/abs/2610.28458) (Oct 2026). Locally Euclidean distribution matching (`LocaLeReg`) on Riemannian/hyperbolic manifolds.
   - **No Gaussian Required (`AC-MTM`)** — Jack Boylan, Chris Hokamp [`arXiv:2608.17542`](https://arxiv.org/abs/2608.17542) (Aug 2026). Replaces Gaussian priors altogether with contrastive inverse dynamics, exposing SIGReg's bottleneck on multi-object OGBench Scene.
6. **Bi-Lipschitz & Local Isometry in JEPA World Models:**
   - **When Does LeJEPA Learn a World Model?** — David Klindt, Yann LeCun, Randall Balestriero [`arXiv:2605.26379`](https://arxiv.org/abs/2605.26379) (May 2026). Proves linear identifiability of LeJEPA up to orthogonal transforms and discusses local diffeomorphism / local isometry connections.
   - **Decision-Metric Alignment** — Jiawei Wang et al. [`arXiv:2608.18746`](https://arxiv.org/abs/2608.18746) (Aug 2026). Explicitly analyzes **bi-Lipschitz encoder bounds** ($\mu_f \|s - s'\| \le \|f_\theta(s) - f_\theta(s')\| \le L_f \|s - s'\|$) as sufficient conditions for MPC rank alignment, but does not propose a bi-Lipschitz/spectral-entropic regularizer.
   - **JEPA-Bisim** — [`arXiv:2602.18639`](https://arxiv.org/abs/2602.18639) (Feb 2026). Uses Lipschitz bounds / Kantorovich-Rubinstein duality for bisimulation equivalence under distractors.

#### Audit Verdict for (D)
- **HIGH RISK OF INCREMENTAL OVERLAP UNLESS UNIFIED AROUND WORLD-MODEL GEOMETRY.**
- Claiming *"isotropic Gaussian targets distort JEPA features"* is already scooped by **Das & Chaudhari (`arXiv:2611.31216`)** and **Alvarez (`arXiv:2605.20107`)**. Claiming *"projector anti-collapse hides backbone rank collapse"* is already scooped by **Demirel et al. (`arXiv:2609.35288`)**.
- **Surviving White Space:** Neither `PolarReg` (evaluated on ImageNet SSL) nor `SACReg` (evaluated on SSL/video classification) enforces **local bi-Lipschitz / local isometry** between observation/transition neighborhoods and latent embeddings in **action-conditioned JEPA world models**. A unified **local bi-Lipschitz + spectral-entropic (non-isotropic) regularizer** applied directly to the world-model encoder (no BatchNorm hiding, no Epps–Pulley 1D-slice blind spots, no forced spherical isotropy) is defensible **if and only if** it beats `SIGReg-BN`, `SVReg`, `PolarReg`, `SACReg`, and `AC-MTM` on downstream MPC control while mathematically proving immunity to all three failure modes.

---

## Strategic Recommendation for Breakthrough Selection

1. **Highest-Novelty / Cleanest White Space: Direction (B) — Surprise-Weighted / Interaction-Gated Conditional-Variance Regularization (Channel-Agnostic).** Directly attacks the core limitation left open by Ren et al. (`arXiv:2611.35007`, Slow SVReg) without manual slow/fast channel splits, TI-JEPA pose/motion splits, or Causal-JEPA object slots.
2. **Strong Second Pillar / Natural Partner to (B): Direction (C) Narrowed — Null-Action Fixed-Point Anchoring + Training-Time Action-Jacobian Conditioning.** Avoid generic IDM/Action-NCE (already saturated by `Delta-JEPA`, `AC-MTM`, `CALI`, `DA-LeWM`) and focus strictly on preventing *hallucinated progress stalls* under $a=0$ and ill-conditioned $\partial \hat{z}_{t+1}/\partial a_t$.
3. **Direction (D) Narrowed:** Position strictly as a **control-manifold bi-Lipschitz + spectral-entropic replacement for `SIGReg-BN` / `SVReg`**, directly ablating against `PolarReg` (`2611.31216`), `SACReg` (`2609.35288`), and `AC-MTM` (`2608.17542`).
4. **Direction (A) Caution:** Highest prior-art collision (`2601.00844`, `2602.12245`, `2610.15429`, `2611.17529`). Pursue only if strictly scoped to **offline, reward-free, suboptimal-trajectory cross-stitching** via a decoupled IQE quasimetric head benchmarked directly against `Destrade et al. (2601.00844)` and `SpecWM (2610.15429)`.
