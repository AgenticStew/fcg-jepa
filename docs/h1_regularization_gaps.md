# Late-2025 & 2026 JEPA Regularization and World-Model Literature Survey: Mechanisms, Failure Modes, and Open Gaps

**Author:** Hydrogen Agent 1 (ML Research Analyst)  
**Date:** December 13, 2026  
**Scope:** Critical technical synthesis of `Slow SVReg` (`arXiv:2611.35007`), `PolarReg` (`arXiv:2611.31216`), `SADL` (`arXiv:2611.21596`), `SCALE` (`arXiv:2608.16287`), `AVL-JEPA` (`arXiv:2610.03587`), `MotionJEPA` (`arXiv:2609.23881`), `C-JEPA` (`arXiv:2602.11389`), and `LeWorldModel` (`arXiv:2603.19312`), alongside late-2026 companion works (`CALI` `arXiv:2612.07779`, `LRC-JEPA` `arXiv:2609.34375`, `QQWorld` `arXiv:2607.28415`).

---

## 1. Executive Summary

Between early and late 2026, end-to-end Joint-Embedding Predictive Architectures (JEPAs) shifted from heuristic stabilization (stop-gradients, target EMAs, multi-term losses) toward explicit distributional and geometric regularizers anchored by **LeWorldModel (LeWM)** (`arXiv:2603.19312`). However, four distinct failure modes immediately fractured the field:

1. **Collapse in the Encoder Despite Healthy Projectors** (`SADL`): Batch-normalized projectors place shared encoder directions in the Jacobian null space, starving encoders of gradients even when endpoint regularizers look satisfied.
2. **Isotropy–Alignment Conflict** (`PolarReg`, `QQWorld`): Forcing $\mathcal{N}(0, I)$ via Epps–Pulley (`SIGReg`) fights alignment coupling between feature norm and direction and suffers vanishing tail gradients.
3. **The Content–Geometry Tradeoff** (`Slow SVReg`, `SCALE`): Smooth, planner-friendly Euclidean latent maps systematically discard slow, hard-to-predict object poses (`SVReg`), while decodable latent states (`LeWM`) often sit in low-variance directions that misrank planning trajectories.
4. **Distractor & Causal Collapse** (`MotionJEPA`, `AVL-JEPA`, `C-JEPA`, `CALI`, `LRC-JEPA`): Vanilla JEPAs either ignore fast small objects (slow-feature bias), discard action consequences under perturbation, or let predictable background distractors displace control state and invert plan rankings.

**Core Verdict:** **No published paper** simultaneously unifies (i) anti-collapse, (ii) smooth planning geometry, (iii) resting/contact object retention, and (iv) predictable-distractor resistance **without** relying on manual channel/pathway splits or ground-truth/privileged supervision (simulator states, paired distractor views, or action labels).

---

## 2. Exact Mechanisms & What Still Breaks per Method

### 2.1 LeWorldModel (`arXiv:2603.19312`, Maes et al., Mar 2026) — *Baseline Anchor*

* **Mechanism & Math:** Trains a ~15M-parameter world model end-to-end from pixels using **only two loss terms** (cutting PLDM's 6 tunable loss weights down to 1, with no stop-gradient, target EMA, or pixel decoder):
  $$\mathcal{L}_{\text{LeWM}} = \mathcal{L}_{\text{pred}} + \lambda\,\mathcal{L}_{\text{SIGReg}}$$
  where $\mathcal{L}_{\text{pred}}$ is next-embedding MSE and **SIGReg** (Sketched-Isotropic-Gaussian Regularizer) enforces $\mathbf{z} \sim \mathcal{N}(0, I)$ via the Cramér–Wold theorem across $M = 1024$ random unit directions $\mathbf{u}^{(m)}$, applying the **Epps–Pulley (EP)** characteristic-function normality test to each 1D projection $h$:
  $$T(h) = \int_{-\infty}^{\infty} w(t) \left| \varphi_N(t; h) - \varphi_0(t) \right|^2 dt, \qquad \varphi_0(t) = e^{-t^2/2}$$
  where $\varphi_N(t; h)$ is the empirical characteristic function of the batch projection and $w(t)$ is a weighting kernel.
* **What Still Breaks:**
  1. **Vanishing tail gradients:** As shown by `QQWorld` (`arXiv:2607.28415`), EP corrective gradients decay rapidly for isolated tail samples, leaving heavy-tailed outliers unregularized.
  2. **Over-constrained global isotropy:** Enforcing $\mathcal{N}(0,I)$ degrades low-complexity topological tasks (e.g., Two-Room navigation) relative to multi-term baselines and conflicts with alignment (`PolarReg`).
  3. **Decodable-but-unusable planning geometry:** `SCALE` (`arXiv:2608.16287`) shows task-critical states remain linearly decodable in LeWM while having negligible leverage on Euclidean latent distance.
  4. **Distractor & seed collapse fragility:** `CALI` (`arXiv:2612.07779`) reports LeWM PushT planning success collapsing from ~92% to ~17% (or lower) under unseen distractors; `SADL` (`arXiv:2611.21596`) documents ~50% seed-level encoder collapse in tested LeWM/INTACT configurations.

---

### 2.2 Slow SVReg / Content–Geometry Tradeoff (`arXiv:2611.35007`, Ren et al., Nov 2026)

* **Mechanism & Math:** Formalizes the **Content–Geometry Tradeoff**: planning requires *geometry* (latent distances smoothly tracking task progress) and *content* (decodable task factors such as object pose).
  * **Plain SVReg** imposes a variance floor on random 1D latent projections to prevent collapse and produce smooth navigation maps, but discards slowly changing, hard-to-predict object states (e.g., the T-block in PushT).
  * **Slow SVReg** rescues slow content via three coupled design choices:
    1. **Manual channel partition:** Designates a fixed subset of latent dimensions $\mathbf{b}_t$ as *slow channels*.
    2. **Variance-normalized slowness penalty** on $\mathbf{b}_t$:
       $$\mathcal{R}_{\mathrm{slow}}(\mathbf{b}) = \frac{\mathbb{E}_{t}\|\mathbf{b}_{t+1}-\mathbf{b}_{t}\|^{2}}{2\,\mathrm{tr}\,\mathrm{Var}(\mathbf{b})}$$
    3. **Gated residual predictor** (temporal LayerScale):
       $$\mathbf{z}_{t+1} = \mathbf{z}_t + \mathbf{c} \odot f(\mathbf{z}_t, \mathbf{a}_t)$$
       where $\mathbf{c}$ is a learned per-dimension gate initialized small ($c_0 = 0.1$), making persistent/resting states default to identity copy at near-zero prediction cost (raising PushT success from ~77% for plain SVReg to ~87%–98% depending on task configuration).
* **What Still Breaks in Slow SVReg:**
  1. **Manual channel split & brittle hyperparameter coupling:** Requires fixing the slow-channel subset $\mathbf{b}_t$ a priori and jointly tuning encoder learning rates and slowness weights across environments; overly strong $\mathcal{R}_{\mathrm{slow}}$ penalizes fast reactive dynamics.
  2. **Vulnerability to slow or static predictable distractors:** $\mathcal{R}_{\mathrm{slow}}(\mathbf{b})$ is purely kinematic and unsupervised with respect to controllability. Any slowly drifting background texture, camera pan, or static nuisance also minimizes $\|\mathbf{b}_{t+1} - \mathbf{b}_t\|^2 / \mathrm{tr}\,\mathrm{Var}(\mathbf{b})$ and will actively occupy $\mathbf{b}_t$.
  3. **No causal distinction between resting manipulanda and static clutter:** Because slowness rewards temporal persistence indiscriminately, it cannot prioritize a *resting, contact-capable object* over an *inert background fixture* of equal temporal smoothness.
  4. **Sparse contact / impact resistance:** The gated residual ($c_0=0.1$) and slowness penalty resist abrupt state jumps at the exact instant of contact/collision unless fast channels and gates adapt without washing out pre-contact state.

---

### 2.3 PolarReg (`arXiv:2611.31216`, Das & Chaudhari, Nov 2026)

* **Mechanism & Math:** Proves empirically and theoretically that LeJEPA/SIGReg features **are not isotropic Gaussian and should not be**. An isotropic Gaussian forces statistical independence between embedding magnitude $\|z\|$ and unit direction $\hat{z} = z/\|z\|$, whereas alignment/prediction losses inherently couple magnitude and direction.
  * **PolarReg** relaxes the joint $\mathcal{N}(0, I)$ target to **independent marginal constraints in polar coordinates**—*without* enforcing statistical independence between norm and angle:
    * **Radial marginal ($\|z\| \sim \chi_d$):** Sorts batch vector magnitudes $\|z_i\|$ and rescales each embedding along its ray to match theoretical $\chi_d$ quantiles ($\rho^*_i$).
    * **Directional marginal ($\hat{z} \in \mathcal{S}^{d-1}$):** Shifts mean embedding directions along the unit-sphere tangent plane toward target uniform hyperspherical directions ($\mathbf{m}^*_i$) before re-normalizing onto the ray.
  * Eliminates SIGReg's hyperparameter fragility across batch sizes and dimensions $d$; on ImageNet-1k, matches LeJEPA accuracy in **$4.7\times$ fewer epochs** and gains **+1.8 top-1 points**.
* **What Still Breaks in PolarReg:**
  1. **No world-model / temporal planning geometry:** PolarReg is formulated and evaluated solely on static image SSL (ImageNet-1k/100, ViT-B/L transfer to CIFAR). Matching single-frame $\chi_d$ and $\mathcal{S}^{d-1}$ marginals provides **zero guarantee** that latent distances along rollouts track task progress or rank candidate action plans cleanly.
  2. **Allows distractors to exploit coupled magnitude–direction:** Preserving norm–angle coupling is beneficial for semantic confidence in SSL, but in a world model without causal filtering, high-contrast predictable distractors can monopolize high-norm rays ($\|z\|$) and dominate Euclidean planning costs.
  3. **No resting/contact object retention mechanism:** Provides no temporal persistence, slowness prior, or contact sensitivity; small resting objects can still be marginalized out of dominant directions.
  4. **Endpoint-only vulnerability:** If attached after a batch-normalized projector, it does not directly cure encoder-side gradient starvation (`SADL`).

---

### 2.4 SADL (`arXiv:2611.21596`, Nov 2026)

* **Mechanism & Math:** Explains why applying a Demand Regularizer $\mathcal{D}(Z)$ (e.g., SIGReg) to projector outputs $Z$ fails to prevent collapse in encoder representations $H$: at initialization, $H$ is dominated by an input-agnostic shared direction, and BatchNorm inside the projector subtracts the batch mean, placing that shared direction into the **null space of the projector's Jacobian**—zeroing gradients of both $\mathcal{L}_{\text{task}}$ and $\mathcal{D}(Z)$ into $H$.
  * **SADL (Supply And Demand Loss)** introduces a one-sided **Supply Regularizer** directly on $H$:
    $$\mathcal{L} = \mathcal{L}_{\mathrm{task}} + \lambda_D \mathcal{D}(Z) + \lambda_S \mathcal{S}\bigl(H, \operatorname{sg}(Z)\bigr)$$
    $$\mathcal{S}\bigl(H, \operatorname{sg}(Z)\bigr) = \left[\log \frac{q + \epsilon}{k + \epsilon}\right]_+^2, \qquad [x]_+ = \max(x, 0)$$
    * **Demand capacity** $q = \sqrt{q_{\mathrm{reg}} \cdot q_{\mathrm{exc}}}$ is read from detached $\operatorname{sg}(Z)$ ($q_{\mathrm{reg}}$ rises with $\mathcal{D}(Z)$ satisfaction; $q_{\mathrm{exc}}$ measures sample variation at $Z$).
    * **Supply capacity** $k = \min\{k_{\mathrm{exc}}, k_{\mathrm{tr}}\}$ evaluates encoder excitation $k_{\mathrm{exc}} = F_{\mathrm{exc}}(H)$ (linked to $\mathrm{eRank}(H) = \exp(-\sum_i p_i \log p_i)$) and encoder-to-projector transmission $k_{\mathrm{tr}} = F_{\mathrm{tr}}(H, \operatorname{sg}(Z))$ (via regularized canonical correlations / cross-covariance).
  * Boosts encoder effective rank $3.4\text{–}6.4\times$ after 1 epoch and reduces collapse rates from 50% to 0% in reported LeWM/INTACT benchmarks.
* **What Still Breaks in SADL:**
  1. **Residual seed failures & non-monotonic $\lambda_S$ sensitivity:** The paper reports checkpoint-dependent failures where native supply regularization fails completely on specific seeds (e.g., LeWM seed 42, INTACT seed 0), and while specific $\lambda_S$ values ($0.03, 0.10$) rescue LeWM seed 42, intermediate or larger doses fail again.
  2. **Geometry-agnostic (inherits $\mathcal{D}(Z)$'s metric flaws):** SADL only enforces $k \ge q$ relative to $\mathcal{D}(Z)$. When $\mathcal{D}(Z)$ is SIGReg, SADL guarantees non-collapsed supply *into* a latent space whose Euclidean distances can still misrank action plans (`SCALE`, `Slow SVReg`).
  3. **Content-indiscriminate variance preservation:** Maximizing $\mathrm{eRank}(H)$ and cross-covariance transmission $k_{\mathrm{tr}}$ rewards *all* sample-to-sample variations equally—actively preserving predictable visual distractors while giving no preference to low-variance resting/contact objects.
  4. **Cross-covariance estimation cost/variance:** Computing $F_{\mathrm{tr}}(H, \operatorname{sg}(Z))$ via canonical correlations/cross-covariance matrices degrades under small batch sizes or high embedding dimensions.

---

### 2.5 SCALE (`arXiv:2608.16287`, Aug 2026)

* **Mechanism & Math:** Demonstrates that in LeWM, even an auxiliary state-regression head (`Aux`) matching full state decodability fails to improve planning because Euclidean planning costs are dominated by high-variance directions. **SCALE** calibrates pairwise latent distances $x_k = \|z_i - z_j\|_2$ against privileged task-state distances $y_k$ over $K$ sampled pairs via a standardized Pearson correlation loss:
  $$\tilde{x}_k = \frac{x_k - \bar{x}}{s_x + \varepsilon}, \quad \tilde{y}_k = \frac{y_k - \bar{y}}{s_y + \varepsilon}, \qquad \mathcal{L}_{\mathrm{corr}} = 1 - \frac{1}{K}\sum_{k=1}^K \tilde{x}_k \tilde{y}_k$$
  Requires privileged state **only during training** (zero inference overhead); improves PushT, Reacher, Cube, Two-Room, and PointMaze over LeWM.
* **What Still Breaks:**
  1. **Requires ground-truth privileged simulator state labels $y_k$ during training:** Incompatible with unlabeled pixel-only datasets or unstructured real-world video.
  2. **Metric/rank mismatch & sampling dependence:** Sensitivity to state-space scaling/completeness and batch pair sampling; optimizes linear Pearson distance correlation rather than ordinal rank correlation (Spearman $\rho_S$) used by trajectory selectors.

---

### 2.6 MotionJEPA (`arXiv:2609.23881`, Karmann et al., Sep 2026)

* **Mechanism & Math:** Addresses *temporal feature collapse* (standard JEPA's slow-feature bias dropping fast small objects like a Pong ball) via **DISReg** without action labels or pixel reconstruction. Introduces a pixel-difference encoder $\mathrm{DiffEnc}_\alpha(o_{t+1} - o_t) \to d_t$ and latent difference predictor $\hat{d}_t = \mathrm{DiffPred}_\beta(z_t, z_{t+1})$:
  $$\mathcal{L}_{\mathrm{DISReg}} = \lambda_z \mathcal{L}_{\mathrm{static}}(z) + \lambda_{\mathrm{pred}} \mathcal{L}_{\mathrm{prediction}} + \lambda_d \mathcal{L}_{\mathrm{dynamic}}, \qquad \mathcal{L}_{\mathrm{dynamic}} = \|\mathrm{DiffPred}_\beta(z_t, z_{t+1}) - \mathrm{DiffEnc}_\alpha(o_{t+1} - o_t)\|_2^2$$
* **What Still Breaks:**
  1. **Zero signal for resting objects, positive signal for moving distractors:** When a manipulable object is at rest, $o_{t+1} - o_t = 0$ on that object, so $\mathcal{L}_{\mathrm{dynamic}}$ provides no retention pressure; conversely, camera ego-motion or predictable dynamic background distractors produce large $o_{t+1} - o_t$, forcing $z$ to encode distractors.
  2. **Loss-weight balancing sensitivity** across $(\lambda_z, \lambda_{\mathrm{pred}}, \lambda_d)$ and no planning-metric calibration.

---

### 2.7 AVL-JEPA (`arXiv:2610.03587`, Qiao et al., Oct 2026) & Companion CALI (`arXiv:2612.07779`)

* **Mechanism & Math:** Targets *causal dynamics information collapse* (preserving visual pixels while dropping physical action consequences):
  $$\mathcal{L}_{\mathrm{AVL}} = \mathcal{L}_{\mathrm{pred}} + \lambda_1 \mathcal{L}_{\mathrm{SIGReg}} + \lambda_2 \mathcal{L}_{\mathrm{action}}$$
  with $\mathcal{L}_{\mathrm{pred}} = \|g_\theta(z_t, a_{t:t+H-1}) - z^+_{t+H}\|_2^2$ and $\mathcal{L}_{\mathrm{action}} = \mathrm{SmoothL1}(\hat{a}_{t:t+H-1}, a_{t:t+H-1})$ from a transition-attributed action head (subtracting a zero-transition baseline), paired with a vision-invariance pathway aligning clean and perturbed $\Delta z$ transitions. (Closely related **CALI**, `arXiv:2612.07779`, pairs cross-view predictive equivalence across paired distractor views with a training-only inverse-dynamics loss on latent changes.)
* **What Still Breaks:**
  1. **Requires action labels and paired perturbed/distractor views:** Cannot learn from passive/unlabeled video; `CALI` requires paired distractor augmentations/views during training.
  2. **Pre-contact / resting-object blind spot:** Transition-attributed inverse dynamics only anchors features that explain the executed action $a_t$ over horizon $H$. A resting object outside immediate contact causes zero transition delta during approach steps and receives weak/no grounding until contact occurs.
  3. **Inherits SIGReg geometry flaws & perturbation tradeoff:** Overly strong vision invariance risks erasing subtle contact boundaries; relies on `SIGReg` for anti-collapse.

---

### 2.8 C-JEPA / Causal-JEPA (`arXiv:2602.11389`, Nam et al., ICML 2026)

* **Mechanism & Math:** Moves masked prediction from spatial patches to **object-centric latent slots** $Z$. Masks entire object trajectories over a history window while retaining a minimal initial identity anchor $z_{t_0}^i$, forcing a bidirectional transformer predictor to reconstruct masked slots via physical interactions with visible entities:
  $$\mathcal{L}_{\mathrm{C\text{-}JEPA}} = \mathcal{L}_{\mathrm{history\text{-}completion}}(Z_{\mathrm{masked}}, \hat{Z}_{\mathrm{masked}}) + \gamma\,\mathcal{L}_{\mathrm{future\text{-}prediction}}(Z_{t+\mathrm{forecast}}, \hat{Z}_{t+\mathrm{forecast}})$$
* **What Still Breaks:**
  1. **Hard architectural split & upstream slot-extractor fragility:** Depends on frozen/upstream object-centric slot extractors (e.g., SAVi-style encoders); segmentation errors or tracking ID switches degrade masking, and moving distractors still consume slots.
  2. **Clutter & audit fragility:** Independent reproductions report hyperparameter sensitivity reversals and inconsistent superiority over dense patch baselines in cluttered scenes; lacks intrinsic Euclidean metric calibration.

---

## 3. Unification Matrix: Does Any Paper Solve All Four Desiderata?

**Question:** *Does ANY late-2025 or 2026 paper unify (1) anti-collapse, (2) smooth planning geometry, (3) resting/contact object retention, and (4) predictable-distractor resistance without manual channel splits or ground-truth state labels?*

**Answer:** **No.** Every method solves at most 1–2 desiderata, and the two papers that come closest on geometry (`Slow SVReg`, `SCALE`) or distractor robustness (`AVL-JEPA`, `CALI`, `LRC-JEPA`) explicitly violate the no-split or no-privileged-labels constraint.

| Method (arXiv) | Anti-Collapse | Smooth Planning Geometry | Resting / Contact Object Retention | Predictable-Distractor Resistance | No Manual Channel / Pathway Splits | No GT State / Paired Views / Action Labels |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **LeWorldModel** (`2603.19312`) | Partial (tail/seed issues) | Weak | Weak | **No** (~92% $\to$ ~17% PushT) | **Yes** | **Yes** |
| **QQWorld** (`2607.28415`) | **Yes** (fixes EP tails) | Weak | Weak | **No** | **Yes** | **Yes** |
| **PolarReg** (`2611.31216`) | **Yes** (static SSL) | Untested / **No** | **No** | **No** | **Yes** | **Yes** (static SSL) |
| **SADL** (`2611.21596`) | **Yes*** (some seed sensitivity) | **No** (inherits $\mathcal{D}(Z)$) | **No** | **No** | **Yes** | **Yes** |
| **SCALE** (`2608.16287`) | Via LeWM | **Yes** | Via GT state | Via GT state | **Yes** | **No** (GT state $y_k$) |
| **Slow SVReg** (`2611.35007`) | **Yes** | **Yes** | **Yes** (slow channels) | **No** (retains slow distractors) | **No** (fixed $\mathbf{b}_t$ split) | Uses actions $\mathbf{a}_t$ |
| **MotionJEPA** (`2609.23881`) | **Yes** (fast + static) | Partial (low curvature) | **No** ($\Delta o = 0$ at rest) | **No** (encodes $\Delta o$ distractors) | **Yes** (dual enc.) | **Yes** (action-free) |
| **AVL-JEPA** (`2610.03587`) | Via SIGReg | Partial | **No** (zero pre-contact $\Delta z$) | Partial (perturbation inv.) | **Yes** | **No** (actions + perturbations) |
| **CALI** (`2612.07779`) | Via LeWM | Partial | **No** (pre-contact blind spot) | **Yes** (paired views) | **Yes** | **No** (paired distractor views + actions) |
| **C-JEPA** (`2602.11389`) | Via slot predictor | **No** | Partial (if segmented) | **No** (distractor slots) | **No** (object slots) | **Yes** (or pre-trained slots) |
| **LRC-JEPA** (`2609.34375`) | Via LeWM | Improved | Partial | Static only (fails dynamic) | **No** ($\mathbf{z}$ vs. $\mathbf{u}$ split) | Uses actions |

*\*Note: `SADL` still exhibits isolated checkpoint/seed and $\lambda_S$ sensitivity on LeWM seed 42 and INTACT seed 0.*

---

## 4. Top 3 Genuinely Open Publishable Gaps

### Gap 1: Unsupervised, Split-Free Content–Geometry Unification (Bridging `Slow SVReg` $\times$ `SCALE` $\times$ `PolarReg`)
* **The Exact Tension:** `SCALE` achieves smooth planning geometry only by regressing pairwise latent distances against privileged simulator state distances $y_k$. `Slow SVReg` avoids privileged state labels only by manually partitioning slow channels $\mathbf{b}_t$, imposing a fixed slowness penalty $\mathcal{R}_{\mathrm{slow}}$, and adding a gated residual predictor—which still breaks when timescales mix or slow distractors appear. Meanwhile, `PolarReg` shows that non-isotropic polar marginalization removes `SIGReg`'s isotropy–alignment conflict, but has never been lifted to temporal world-model geometry.
* **Open Publishable Problem:** Formulate a **label-free, split-free sequential geometric regularizer** where temporal trajectory progress (e.g., local geodesic/reachability or multi-horizon action-distance consistency) calibrates latent metric leverage *without* simulator state $y_k$ or hardcoded $\mathbf{b}_t$ partitions, while respecting non-isotropic magnitude–direction coupling (`PolarReg`).

### Gap 2: Resolving the "Resting-Object vs. Predictable-Distractor" Paradox Without Paired Views or Slots (Bridging `MotionJEPA` $\times$ `Slow SVReg` $\times$ `AVL-JEPA`/`CALI`)
* **The Exact Tension:** Every unsupervised or action-grounded mechanism in 2026 fails on one half of this pair:
  * **Slowness** (`Slow SVReg`) preserves resting objects ($\|\mathbf{b}_{t+1}-\mathbf{b}_t\| \approx 0$), **but** equally preserves static or slowly drifting predictable distractors.
  * **Pixel-difference** (`MotionJEPA` `DISReg`) suppresses slow-feature bias on fast objects, **but** gives zero gradient for resting objects ($o_{t+1}-o_t=0$) while forcing moving predictable distractors into $z$.
  * **Inverse-dynamics action grounding** (`AVL-JEPA`, `CALI`) filters predictable distractors when paired distractor views are available, **but** gives zero signal for resting objects prior to contact (zero $\Delta z$ caused by $a_t$) and fails without paired views or action labels.
* **Open Publishable Problem:** Define a **single-stream, unpaired-view controllability / affordance criterion** that retains dormant, contact-capable objects across long pre-contact horizons while suppressing deterministic exogenous motion (e.g., via conditional predictability / empowerment-like or sparse-interaction attribution over rollouts rather than 1-step $\Delta z$ or raw $\Delta o$).

### Gap 3: Supply-Aware, Tail-Robust, Non-Isotropic Sequential Regularization (Bridging `SADL` $\times$ `PolarReg` $\times$ `QQWorld`)
* **The Exact Tension:** `SADL` proves that endpoint-only regularizers ($\mathcal{D}(Z)$) suffer null-space gradient starvation in $H$ under BN projectors, yet `SADL` (i) still leaves seed-42/seed-0 and $\lambda_S$ fragility, (ii) boosts indiscriminate variance ($\mathrm{eRank}(H)$) that amplifies distractors, and (iii) inherits the flawed isotropic geometry of `SIGReg`. Simultaneously, `QQWorld` exposes vanishing tail gradients in `SIGReg`'s Epps–Pulley test, and `PolarReg` exposes the flaw of $\mathcal{N}(0,I)$ independence itself.
* **Open Publishable Problem:** Design a **joint encoder–projector (`H` + `Z`) non-isotropic, tail-bounded regularizer** that guarantees gradient transmission from $H$ to $Z$ (eliminating `SADL`'s seed/$\lambda_S$ dead zones) while enforcing polar marginal well-posedness and task-relevant metric geometry rather than isotropic Gaussianity.
