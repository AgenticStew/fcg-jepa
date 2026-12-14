# Hydrogen Agent 4 — Mathematical Audit & Prior-Art Skeptic Critique (Pre-GPU Gate)

**Author:** Hydrogen Agent 4 (Mathematical Theorist & Prior-Art Skeptic)  
**Date:** December 13, 2026  
**Target Under Audit:** Proposed 4-Mechanism End-to-End Pixel+Action JEPA World Model (no state labels, no paired distractor views, no object slots, no manual slow/fast channel splits)  
**Verdict:** **REJECT AS FORMULATED (MAJOR REVISIONS REQUIRED BEFORE GPU RUNS).**  
Mechanisms (1), (2), and (3) each collide with unacknowledged July–November 2026 arXiv preprints (`TC-LeWM`, `Dueling World Models`, `Temporal Straightening`, `How Latent Transition Geometry Matters`) missed in earlier lab surveys, and **the mathematical assumptions linking Mechanisms (1)–(4) fail under five provable edge cases** (zero-contact episodes, unilateral pushing, passive momentum/gravity, U-maze topology vs. 2-DOF linearization, and contact-bifurcation contraction vs. flat-gradient stasis).

---

## Executive Summary

| Mechanism | Prior-Art Overlap (2024–2026) | Mathematical Soundness | Fatal Failure Mode if Run Unchanged |
| :--- | :--- | :--- | :--- |
| **(1) Within-Episode Variance / Spectral Reg (Law of Total Variance)** | **SEVERE OVERLAP** (`TC-LeWM` `arXiv:2607.26924`, `H-JEPA` `arXiv:2610.06805`, `SACReg` `arXiv:2609.35288`) | **Flawed sufficiency** | Zero-contact episodes give **zero** variance credit to resting blocks; static distractors still leak freely into unconstrained episode means $\bar{z}_e$, corrupting cross-episode goal distances. |
| **(2) Null-Action Residual + Counterfactual Drift Suppression** | **HIGH OVERLAP** (`Dueling World Models` `arXiv:2608.06706`, `Counterfactual WMs` `arXiv:2611.24778`, `AVL-JEPA` `arXiv:2610.03587`, `Slow SVReg` `arXiv:2611.35007`) | **Algebraically broken** for contact & 2nd-order physics | Penalizes $\mathbb{E}_{a'}[\Delta] \neq 0$ on **unilateral pushing** (PushT) and **walls**; hard-wiring $\hat{z}_{t+1}(z_t, 0) \equiv z_t$ makes **momentum, gravity, and PointMaze velocity** unrepresentable. |
| **(3) Action-Aligned Straightening / 2-DOF Linear Rank Budget** | **MODERATE–HIGH OVERLAP** (`Temporal Straightening` `arXiv:2603.12231`, `Transition Geometry` `arXiv:2611.30064`) | **Non-sequitur + topological obstruction** | Rank budget $K > 2$ does **not** force resting objects into orthogonal dims (noise/boundaries fill it); straightening a U-maze requires $>2$ dims; curvature penalty punishes the **contact onset kink** of a pushed block. |
| **(4) Calibrated Stasis / Action-Lyapunov Multi-Step Contraction** | **MODERATE OVERLAP** (`ControlJEPA` `arXiv:2610.24951`, `Stuck in Place` `arXiv:2611.25415`) | **Bifurcation conflict** | Contraction ($\gamma < 1$) blurs contact corners where real physics diverges (positive Lyapunov exponent); exact stasis calibration turns hallucinated-progress stalls into **zero-gradient stasis traps**. |
| **Unified 4-Mechanism Combination** | **NOVEL** (no exact 4-way match published) | **Self-contradictory gradients** | Mechanisms (2), (3), and (4) actively fight the rare-contact object representations that Mechanism (1)+(3) purports to rescue. |

---

## Part A: Prior-Art & Scoop Audit (2024–2026 Literature)

While **no single published paper** combines all four mechanisms end-to-end without state labels, paired views, object slots, or manual slow/fast splits, **three major 2026 preprints**—two of which (`arXiv:2607.26924` and `arXiv:2608.06706`) were **missing** from `h1_regularization_gaps.md`, `h2_planning_rollout_gaps.md`, and `h3_novelty_audit.md`—claim huge portions of Mechanisms (1) and (2).

### 1. Mechanism (1): Within-Episode Centering & Law of Total Variance
* **Direct Near-Scoop — `TC-LeWM` (`arXiv:2607.26924`, Jul 2026):** Chang Liu, Fei Suo, Yanzhou Jin, Zeyu Ping, Yusuke Iwasawa, Yutaka Matsuo, Yaonan Zhu, *"Temporally Centered SIGReg Improves LeWorldModel Representations for Robot Policy Learning."*
  * **Exact Overlap:** Explicitly invokes the **Law of Total Variance** decomposition $\mathbf{z}_t = \bar{\mathbf{z}}_t + \mathbf{r}_t$ (persistent local temporal mean $\bar{\mathbf{z}}_t$ plus temporally centered residual $\mathbf{r}_t$), proves that raw batch-wide `SIGReg` suppresses $\mathbf{r}_t$ in favor of persistent trajectory identity, and applies `SIGReg` exclusively to the centered residuals $\mathbf{r}_t$ (`EP(w^T r_t)`), boosting LIBERO success from 63.6% to 83.8%.
  * **Difference from Proposed Mech (1):** `TC-LeWM` uses a *local temporal window* $\bar{\mathbf{z}}_t$ and `SIGReg` (Epps–Pulley), whereas Mechanism (1) proposes *episode-wide centering* $\mathbf{z}_{e,t} - \bar{\mathbf{z}}_e$ (the $W = T_{\text{ep}}$ limit of `TC-LeWM`) paired with spectral/variance regularization.
* **Direct Diagnostic Overlap — `H-JEPA` (`arXiv:2610.06805`, Oct 2026):** Wancong Zhang, Basile Terver, Michael Rabbat, Yann LeCun, Randall Balestriero, *"H-JEPA: End-to-End Learning of Hierarchical World Models for Visual Planning."*
  * **Exact Overlap:** Explicitly decomposes latent variance into **within-episode variance** $\chi(E)$ and **between-episode variance**, documenting that multi-scene datasets like DROID trap ~75% of variance between episodes (vs. 28% in Cube), causing flat `LeWM` (`arXiv:2603.19312`) to collapse onto static scene/background identity.
* **Related Regularizers Already Published:**
  * **`SACReg` / $\lambda$-JEPA (`arXiv:2609.35288`, Sep 2026):** Spectral Anti-Collapse Regularization on backbone covariance.
  * **`VISReg` (`arXiv:2606.02572`, Jun 2026):** Decouples VICReg variance scale hinge from Sliced-Wasserstein shape sketching.
* **Reviewer #2 Novelty Verdict on (1):** **Do NOT claim "within-episode centering via Law of Total Variance" as novel.** It is the $W = T_{\text{ep}}$ special case of `TC-LeWM` (`2607.26924`), motivated by the exact variance decomposition analyzed in `H-JEPA` (`2610.06805`). You *must* cite and benchmark against `TC-LeWM` directly.

### 2. Mechanism (2): Null-Action Residual Predictor + Autonomous-Drift Suppression
* **Direct Overlap on $\mathbb{E}_{a'}[\Delta(z_t, a')]$ — `Dueling World Models` (`arXiv:2608.06706`, Aug 2026):** Jia-Zhuo Li, Yi-Ming Fei, Zhi-Ruo Zhou, Heikichi Hayashi, *"Dueling World Models: Advantage-Style Action Channels for Common-Mode Distractor Rejection."*
  * **Exact Overlap:** Diagnoses action-blindness under uncontrolled moving distractors and isolates controllable dynamics using **mean-action subtraction**:
    $$\Delta_{\text{isolated}}(z_t, a_t) = \hat{z}(z_t, a_t) - \mathbb{E}_{a'}\left[\hat{z}(z_t, a')\right]$$
    canceling common-mode autonomous/distractor drift without rewards, pixel decoders, or distractor labels.
  * **Difference from Proposed Mech (2):** `Dueling World Models` performs mean-action subtraction **post-hoc at readout time** (keeping the encoder unchanged), whereas Mechanism (2) turns $\|\mathbb{E}_{a'}[\Delta(z_t, a')]\|^2$ (or an action-blind predictor $\|B_{\text{blind}}(z_t) - z_t\|^2$) into a **training-time encoder penalty**.
* **Direct Overlap on Null-Action / Residual Parameterization:**
  * **`Slow SVReg` (`arXiv:2611.35007`, Nov 2026):** Already parameterizes the predictor in residual form $z_{t+1} = z_t + c \odot f(z_t, a_t)$.
  * **`Counterfactual World Models` (`arXiv:2611.24778`, Nov 2026):** Balestriero, LeCun, Varaku already use difference-of-predictions residual reuse $\hat{y}(a') = y + \mu(H, a') - \mu(H, a)$ to cancel unobserved environmental drift/disturbances.
  * **`AVL-JEPA` (`arXiv:2610.03587`, Oct 2026):** Already subtracts a state-only **zero-transition baseline** inside its transition-attributed action head.
  * **Contrastive Action Grounding (Deng & Carvalho, OpenReview 2025/2026):** Already diagnoses collapse via the $\text{GT}-\text{Zero}$ prediction gap.
* **Reviewer #2 Novelty Verdict on (2):** The *components* (residual prediction, zero-transition baseline, $\mathbb{E}_{a'}$ common-mode subtraction) are already published. The **only** novel claim is enforcing $z_t + \Phi(z_t, a_t) - \Phi(z_t, 0)$ **jointly with a training-time penalty on $\|\mathbb{E}_{a'}[\Delta(z_t, a')]\|^2$** to actively push moving distractors out of the encoder—and as shown in Part B, that exact training-time penalty breaks contact physics and passive dynamics.

### 3. Mechanism (3): Action-Aligned Trajectory Straightening / Curvature Regularization
* **Direct Overlap on Curvature Regularization in JEPA:**
  * **`Temporal Straightening for Latent Planning` (`arXiv:2603.12231`, ICML 2026):** Ying Wang, Oumayma Bounou, Gaoyue Zhou, Randall Balestriero, Tim G. J. Rudner, Yann LeCun, Mengye Ren. Adds an explicit trajectory curvature regularizer directly to joint encoder–predictor JEPA training so latent trajectories straighten and Euclidean distances approximate geodesics.
  * **`How Latent Transition Geometry Matters for Planning in World Models` (`arXiv:2611.30064`, Nov 2026):** Xuanya Zhu, Da Li, Xiatian Zhu. Decomposes latent transition fields under curvature regularization into **affine** and **non-affine** components, proving that curvature regularization dampens non-affine action sensitivity and *degrades* planning when over-regularized.
  * **Linear Identifiability (`arXiv:2605.26379`, May 2026):** Klindt, LeCun, Balestriero analyze linear identifiability and local isometry of LeJEPA world models.
* **Unpublished (and Mathematically Unsound) Sub-Claim:** The specific hypothesis that *"restricting a 2-DOF agent to ~2 linear dims under a fixed within-episode rank budget forces the encoder to allocate orthogonal linear dims to rare-contact resting manipulable objects"* is **not** in the literature—because, as proved in Flaw 1 and Flaw 4, it is mathematically false.

### 4. Mechanism (4): Calibrated Stasis / Action-Lyapunov Multi-Step Contraction
* **Partial Overlap:** `ControlJEPA` (`arXiv:2610.24951`, NeurIPS 2026) introduces discrete-time ISS Lyapunov Tube Loss ($V_{t+1} \le \gamma V_t + \tau$) on LLM hidden-state trajectories; `Stuck in Place` (`arXiv:2611.25415`, Nov 2026) diagnoses $\ge 96\%$ hallucinated-progress stalls in physical pushing and remedies them only at test time (*Unstick*).
* **Reviewer #2 Novelty Verdict on (4):** Training-time stasis calibration and action-conditioned Lyapunov stability in pixel world models remain **open white space** (`h2_planning_rollout_gaps.md` Gap 1), **provided** the contraction criterion respects contact bifurcations and does not produce flat-gradient deadlocks.

---

## Part B: Harsh NeurIPS Reviewer #2 Audit — Top 5 Mathematical Flaws & Failure Modes

### Flaw 1: The Zero-Contact Singularity, Episode-Mean Distractor Leakage, and the Rank-Budget Fallacy (Mechanisms 1 & 3)

**1A. Zero-Contact & Rare-Contact Erasure in Mechanism (1):**  
Let episode $e$ have length $T$, and suppose a resting manipulable object (e.g., T-block in PushT, cube in OGBench) has initial pose $p_e^{\text{obj}}$. Let $z_{e,t} = E_\theta(o_{e,t})$ and $\tilde{z}_{e,t} = z_{e,t} - \bar{z}_e$, where $\bar{z}_e = \frac{1}{T}\sum_{\tau=1}^T z_{e,\tau}$.
* **Case 1 (No-contact episode):** If the agent does not touch the block during episode $e$, then for every feature coordinate $f_{\text{obj}}(o_{e,t})$ encoding the block's static pose $p_e^{\text{obj}}$, $f_{\text{obj}}(o_{e,t}) = c_e$ is constant across $t = 1, \dots, T$. Hence:
  $$\tilde{f}_{\text{obj}}(o_{e,t}) = c_e - \frac{1}{T}\sum_{\tau=1}^T c_e = \mathbf{0} \quad \forall t.$$
  The resting block receives **identically zero within-episode variance credit**—making it mathematically indistinguishable from an episode-level static background distractor!
* **Case 2 (Rare-contact episode):** Suppose the block sits stationary for $(1-\alpha)T$ steps and moves by displacement $\delta$ during the remaining $\alpha T$ steps ($\alpha \ll 1$, e.g., $5\%$ of frames). Its within-episode variance contribution is:
  $$\operatorname{Var}_t\big(f_{\text{obj}}(o_{e,t})\big) = \alpha(1 - \alpha)\|\delta\|^2 \approx \alpha \|\delta\|^2 \ll \|\delta\|^2.$$
  Meanwhile, encoding $p_e^{\text{obj}}$ creates *prediction error* at the discontinuous impact step $t_c$. Because the regularizer acts on $\tilde{z}_{e,t}$ with weight $\alpha \to 0$ in the rare-contact limit, the encoder lowers total loss by attenuating $\|f_{\text{obj}}\| \to 0$.

**1B. Static Distractors Still Leak Into Unconstrained Episode Means $\bar{z}_e$:**  
Giving static episode-level distractors *"zero variance credit"* only removes the variance *reward* for encoding them—it imposes **zero penalty** against encoding them in the episode mean $\bar{z}_e$:
* Replacing $E_\theta(o_{e,t}) \leftarrow E_\theta(o_{e,t}) + g(s_e^{\text{dist}})$ leaves $\tilde{z}_{e,t} = z_{e,t} - \bar{z}_e$ **100% invariant** and leaves 1-step residual prediction $\hat{z}_{e,t+1} - z_{e,t+1}$ **100% invariant** (since $g(s_e^{\text{dist}})$ cancels across $t$ and $t+1$).
* Yet during MPC planning toward a goal image $o_g$ from a **different** episode $e' \neq e$ (standard zero-shot evaluation in PushT/OGBench/Two-Room), the planning cost is:
  $$\|z_{e,t} - z_{e',g}\|_2^2 = \|\tilde{z}_{e,t} - \tilde{z}_{e',g} + (\bar{z}_e - \bar{z}_{e'})\|_2^2.$$
  Any unpenalized static-distractor or initial-scene offset leaked into $\bar{z}_e - \bar{z}_{e'}$ directly corrupts the Euclidean cost landscape!

**1C. The Rank-Budget Fallacy in Mechanism (3):**  
Claiming that *"restricting a 2-DOF agent to ~2 linear dims forces the within-episode spectral rank budget to allocate orthogonal linear dims to rare-contact resting objects"* is a mathematical **non-sequitur**. Suppose latent dimension $d > 2$ and Mechanism (1) enforces rank $r \ge K > 2$ on $\operatorname{Cov}(\tilde{z})$. Any *within-episode varying* signal with smaller combined prediction+curvature loss than rare block collisions will fill those $K - 2$ dimensions instead:
1. **Soft curvature leaks:** Under any finite curvature weight $\lambda_{\text{curv}} < \infty$, low-amplitude nonlinear harmonics of the agent state $\epsilon \sin(\omega x_t)$ incur curvature penalty $O(\epsilon^2)$, which a variance floor ($\sigma_j \ge 1$) will simply rescale by $1/\epsilon$ unless the curvature penalty is scale-invariant (and if it *is* scale-invariant, see Flaw 4).
2. **Episode clock, wall proximity, and pixel artifacts:** Agent-to-wall distance, shadow changes, or monotonic episode progress $t/T$ (curvature $\equiv 0$!) vary linearly within every single episode (100% of episodes, vs. $\alpha \ll 1$ for rare block contact). A linear ramp $t/T$ has **zero curvature** and **zero blind/counterfactual unpredictability if correlated with policy progress**—it will happily absorb rank budget before a rare resting block ever does.

---

### Flaw 2: Unilateral Contact Asymmetry ($\mathbb{E}_{a'}[\Delta] \neq 0$) and Policy-Bias Confounding (Mechanism 2)

Mechanism (2) sets $\hat{z}_{t+1} = z_t + \Delta(z_t, a_t)$ with $\Delta(z_t, a) := \Phi(z_t, a) - \Phi(z_t, 0)$ and penalizes either $\|\mathbb{E}_{a'}[\Delta(z_t, a')]\|^2$ or $\|B_{\text{blind}}(z_t) - z_t\|^2$ to suppress moving distractors. **Both forms mathematically break contact physics:**

**2A. Proof that $\mathbb{E}_{a'}[\Delta(z_t, a')] \neq 0$ for Resting/Manipulable Objects and Walls:**  
Consider PushT (or any pushing/manipulation task) at state $z_t$ where the pusher is adjacent to the left face of a resting block along unit normal $\mathbf{n} = (+1, 0)$. For any symmetric action distribution $p(a') = p(-a')$ (e.g., $\text{Uniform}([-1,1]^2)$ or $\mathcal{N}(0, I)$):
* Pushing **into** the block ($a' \cdot \mathbf{n} > 0$) displaces the block by $\delta(a') \propto +(a' \cdot \mathbf{n})\mathbf{n} \neq 0$.
* Pulling **away** from the block ($a' \cdot \mathbf{n} \le 0$) breaks contact; because pushing is **unilateral** (no suction/magnetic pull), the block stays at rest: $\Delta_{\text{obj}}(z_t, a') = \mathbf{0}$.
Integrating over all $a'$ yields a strictly nonzero mean counterfactual displacement:
$$\mathbb{E}_{a'}[\Delta_{\text{obj}}(z_t, a')] = \int_{a'\cdot \mathbf{n} > 0} \Delta_{\text{obj}}(z_t, a')\, p(a')\, da' \neq \mathbf{0}!$$
Identically, when the **agent** itself touches an impassable **wall** with inward normal $\mathbf{n}$, $\Delta_{\text{agent}}(z_t, a') = 0$ for $a'\cdot\mathbf{n} < 0$ and $\neq 0$ for $a'\cdot\mathbf{n} > 0$, so $\mathbb{E}_{a'}[\Delta_{\text{agent}}(z_t, a')] \neq \mathbf{0}$ at every wall boundary!

**Consequence:** Minimizing $\|\mathbb{E}_{a'}[\Delta(z_t, a')]\|^2$ forces the model into a lose-lose dilemma:
1. **Object erasure:** Shrink $\Delta_{\text{obj}}(z_t, a') \to 0$ even during active pushing (destroying manipulation planning), OR
2. **Ghost pulling:** Hallucinate $\Delta_{\text{obj}}(z_t, -a') = -\Delta_{\text{obj}}(z_t, +a')$ so the symmetric mean cancels to zero (predicting that moving *away* from the block pulls it backward!).

**2B. Action-Blind Confounding Under Non-Zero-Mean Offline Policies ($\|B_{\text{blind}}(z_t) - z_t\|^2$):**  
The Bayes-optimal action-blind predictor satisfies $B^*_{\text{blind}}(z_t) = \mathbb{E}_{a_t \sim \pi_{\text{data}}(\cdot | z_t)}[\hat{z}_{t+1} \mid z_t]$. Whenever offline demonstrations or biased exploration policies have $\mathbb{E}_{\pi_{\text{data}}}[a_t \mid z_t] \neq 0$ (e.g., expert trajectories consistently moving toward a room exit or block), $\|B^*_{\text{blind}}(z_t) - z_t\|^2 > 0$ **even for the controllable 2-DOF agent in empty space!** Thus $\|B_{\text{blind}}(z_t) - z_t\|^2$ actively suppresses controllable agent progress wherever behavior is goal-directed.

**2C. The Measure-Zero $a=0$ Loophole on Moving Distractors:**  
In continuous action spaces ($\mathcal{A} \subset \mathbb{R}^m$), exact $a_t = 0$ has Lebesgue measure zero in typical datasets. A high-capacity $\Phi(z_t, a)$ can easily fit a moving distractor shift $v_t$ via $\Phi(z_t, a) \approx v_t + G(z_t)a$ for $\|a\| > \epsilon$ while snapping $\Phi(z_t, 0) = 0$ at a sharp cusp—bypassing the null-action anchor whenever $\lambda_{\text{pred}}$ dominates $\lambda_{\text{drift}}$. Conversely, raising $\lambda_{\text{drift}}$ enough to kill $v_t$ triggers Failure 2A on every contact and wall state.

---

### Flaw 3: Hard Mathematical Incompatibility with Passive Dynamics (Momentum, Gravity, Velocity, Friction) (Mechanism 2)

By definition, Mechanism (2) parameterizes:
$$\hat{z}_{t+1} = z_t + \Phi(z_t, a_t) - \Phi(z_t, 0) \implies \hat{z}_{t+1}\big|_{a_t = 0} \equiv z_t \quad \forall z_t.$$
Consider **any** physical system with second-order / passive dynamics:
$$\dot{q} = v, \qquad m\dot{v} = F_{\text{passive}}(q, v) + B(q)a_t.$$
This includes not only robotics with gravity/inertia (Reacher, Hopper, Walker, Ant, Pendulum, CartPole) and sliding blocks with momentum, but **even 2D `PointMaze`** (which integrates force/acceleration $a_t$ into damped velocity $v_{t+1} = \gamma_{\text{damp}} v_t + \Delta t\, a_t$, $q_{t+1} = q_t + \Delta t\, v_{t+1}$!).
1. When $a_t = 0$, physical position changes by $q_{t+1} - q_t = \Delta t\, \gamma_{\text{damp}} v_t \neq 0$ and velocity decays by $( \gamma_{\text{damp}} - 1 ) v_t \neq 0$.
2. Because $\hat{z}_{t+1}(z_t, 0) \equiv z_t$ is hard-coded, the predictor has **zero representational capacity** to predict any passive state evolution under $a_t = 0$. Every state with $v_t \neq 0$ or $F_{\text{passive}}(q_t, v_t) \neq 0$ suffers an irreducible prediction floor:
   $$\mathcal{L}_{\text{pred}}(a_t=0) = \|z_{t+1} - z_t\|_2^2 \propto \|\dot{s}_{\text{passive}}\|^2 > 0.$$
3. Moreover, the autonomous-drift penalty $\|\mathbb{E}_{a'}[\Delta(z_t, a')]\|^2$ equals $\|\Phi_{\text{passive}}(z_t)\|^2 > 0$ even when $a_t \neq 0$!
4. **Result:** To minimize prediction + drift loss, the encoder **actively collapses all velocity, momentum, and gravity-sensitive features**, reducing the world model to a purely kinematic, memoryless first-order approximation that fails completely whenever coasting, inertia, or falling matters.

---

### Flaw 4: Topological Obstruction in U-Mazes & The Contact-Kink Paradox (Mechanism 3)

**4A. Differential-Geometric Impossibility of Straightening a U-Maze in ~2 Linear Dims:**  
Mechanism (3) simultaneously requires:
1. Restricting a 2-DOF agent to ~2 linear dims ($d_{\text{agent}} \approx 2$), AND
2. Straightening trajectories ($\mathcal{L}_{\text{curv}} = \|z_{t+2} - 2z_{t+1} + z_t\|^2$ small) so Euclidean distance tracks geodesic progress.

In a **U-Maze**, **Two-Room**, or **Four-Room** maze (non-convex / non-simply-connected configuration space $\mathcal{C} \subset \mathbb{R}^2$):
* **If the 2 dims are globally linear in physical $(x,y)$** ($z^{\text{agent}}_t \approx A(x_t, y_t)^\top$):
  * Straight-line segments inside corridors have zero curvature, **except** around the $180^\circ$ U-turn and at wall collisions where curvature spikes.
  * Worse, Euclidean distance $\|z_t - z_g\|_2$ cuts **straight across the U-maze wall**, creating the exact **Euclidean Wall Trap** (`H-JEPA` `2610.06805`, `Value-Guided` `2601.00844`): the MPC planner drives the agent directly into the central barrier because going around the U-turn temporarily *increases* $\|z_t - z_g\|_2$.
* **If the encoder instead minimizes $\mathcal{L}_{\text{curv}}$ along legal trajectories around the U-turn or loop:**
  * Unbending a $180^\circ$ U-turn (or a closed loop of genus $\ge 1$, where Gauss–Bonnet / total turning angle satisfies $\oint \kappa(s)\, ds = 2\pi$ in $\mathbb{R}^2$) into low-curvature Euclidean chords requires lifting the 2D maze into **higher-dimensional nonlinear coordinates** ($d_{\text{agent}} > 2$, e.g., spectral/Laplacian eigenfunctions or geodesic charts).
  * Doing so **consumes the extra orthogonal dimensions** that Mechanism (3) claims to reserve for resting manipulable objects—**breaking the 2-dim budget**!
  * Furthermore, as Zhu et al. (`arXiv:2611.30064`) already demonstrated, aggressive curvature regularization suppresses **non-affine action sensitivity**—the exact mathematical term encoding how wall contact deflects or blocks an action.

**4B. The Contact-Kink Paradox (Straightening Erases Impact Events):**  
Suppose a resting manipulable block sits still for $t < t_c$ and is struck/pushed by the agent at $t = t_c$, acquiring velocity $v \neq 0$ for $t \ge t_c$. Look at the block's discrete second difference at the contact step $t_c$:
$$\| z^{\text{obj}}_{t_c+1} - 2z^{\text{obj}}_{t_c} + z^{\text{obj}}_{t_c-1} \|^2 = \| (z^{\text{obj}}_{t_c+1} - z^{\text{obj}}_{t_c}) - \mathbf{0} \|^2 = \|\Delta z^{\text{obj}}_{t_c}\|^2 > 0.$$
Every contact onset is a **non-differentiable kink** with high trajectory curvature! Applying trajectory-straightening curvature regularization globally (without channel splits) **explicitly penalizes sudden motion onset** of the resting block, biasing the encoder either to ignore the block's displacement or smear out the contact event temporally.

---

### Flaw 5: Contraction vs. Contact Bifurcations & The Stasis Flat-Gradient Trap (Mechanism 4 + Global Conflict)

**5A. Lyapunov Contraction ($\gamma < 1$) Breaks at Contact Bifurcations:**  
Suppose Mechanism (4) enforces multi-step contraction of rollout deviations ($V_{t+k} \le \gamma V_{t+k-1}$ with $\gamma < 1$) or contractive action-rollout Lipschitz constants.
* Near the corner of a T-block or cube, physical dynamics are **chaotic / discontinuous (positive local Lyapunov exponent)**: a sub-pixel perturbation $\delta x_0$ determines whether the pusher slips left (rotating the block counter-clockwise), slips right (clockwise), or hits dead-center (translating).
* True trajectories **diverge** exponentially across this contact separatrix (`MoP-JEPA`, `arXiv:2607.05238`).
* Enforcing multi-step contraction across a bifurcation forces the predictor to collapse distinct post-contact outcomes toward their **conditional mean** (a physically impossible "ghost" state) or forces the encoder to **destroy sub-pixel edge precision** at the block boundary so nearby states map identically.

**5B. Calibrated Stasis Converts Hallucinated-Progress Stalls into Vanishing-Gradient Stasis Traps:**  
Mechanism (4) aims to cure the $\ge 96\%$ hallucinated-progress stall (`Stuck in Place`, `arXiv:2611.25415`) by calibrating stasis on wall/contact boundaries so $\hat{z}_{t+1}(z_t, a) \approx z_t$ when blocked.
* Suppose the calibration succeeds *perfectly* when the agent is pressed against a U-maze wall or a jammed block. Then across the entire half-space of wall-pushing actions $\{a : a \cdot \mathbf{n} < 0\}$, the predicted rollout is stationary: $\hat{z}_{t+k}(z_t, a_{t:t+k-1}) \equiv z_t$.
* Consequently, for gradient-based MPC (Adam/GD) warm-started at the wall—or CEM with moderate sampling radius—the cost gradient vanishes identically:
  $$\nabla_{a_{t:t+H-1}} \|\hat{z}_{t+H} - z_g\|_2^2 = \mathbf{0}!$$
* You have merely replaced a **hallucinated-progress stall** (false gradient into the wall) with a **true-stasis flat-gradient plateau** (zero gradient at the wall). Escaping a wall *still* requires either global geodesic non-Euclidean costs (blocked by Flaw 4) or an explicit exploration/subgoal mechanism (`InJePA`, `H-JEPA`, `Unstick`).

**5C. 4-Way Multi-Objective Gradient Conflict:**  
Taken together on a single monolithic embedding $z_t$ without channel splits, the four losses pull resting-object dimensions in **opposite directions**:
- **(1) Within-episode spectral rank** rewards variance **only** when the object moves frequently within episodes (fails on zero-contact episodes; leaks static distractors into $\bar{z}_e$).
- **(2) Drift suppression** penalizes $\mathbb{E}_{a'}[\Delta_{\text{obj}}] \neq 0$ during unilateral pushing and forbids passive coasting.
- **(3) Curvature regularization** penalizes the contact-onset kink $\|\Delta z^{\text{obj}}_{t_c}\|^2$ when the block begins moving and cannot simultaneously keep U-maze trajectories straight in 2 dims.
- **(4) Multi-step contraction** smooths out contact-corner sensitivity where fine manipulation precision lives.

---

## Part C: Constructive Salvage Plan & Mandatory Pre-GPU Falsification Checks

Do **not** launch full GPU sweeps on this 4-mechanism formulation as currently written. Before scaling up on the RTX 5090, apply these four mathematical repairs and pass three cheap diagnostic gates:

1. **Fix Mechanism (1) — Differentiate from `TC-LeWM` (`2607.26924`) & Plug Episode-Mean Leakage:**
   * Replace unpenalized episode means $\bar{z}_e$ with an explicit **cross-episode consistency / mean-anchor bottleneck** (or information/norm penalty on $\bar{z}_e$ modulated by goal/action relevance), otherwise static distractors still dominate cross-episode planning $\|z_{e,t} - z_{e',g}\|^2$.
   * Explicitly benchmark against `TC-LeWM` (`2607.26924`) so reviewers see what episode-level + spectral regularization adds beyond windowed temporal centering.
2. **Fix Mechanism (2) — Replace $\mathbb{E}_{a'}[\Delta] = 0$ and Hard $\Delta(0)=0$:**
   * Do **not** hard-code $\hat{z}_{t+1}(z_t, 0) \equiv z_t$ (it breaks 2nd-order physics / `PointMaze` / coasting). Instead, decompose $\hat{z}_{t+1} = z_t + f_{\text{passive}}(z_t) + \Delta(z_t, a_t)$ where $f_{\text{passive}}$ is capacity-bottlenecked / sparse-regularized—or use **action-sensitivity contrast** $\operatorname{Var}_{a'}(\Delta(z_t, a'))$ (variance across counterfactual actions, which is **strictly positive** for unilateral pushing even when $\mathbb{E}_{a'}[\Delta] \neq 0$, and **strictly zero** for action-independent moving distractors!) rather than penalizing the mean $\|\mathbb{E}_{a'}[\Delta]\|^2$.
   * Note: $\operatorname{Var}_{a'}(\Delta(z_t, a'))$ directly relates to `Dueling World Models` (`2608.06706`); be transparent about this connection and test whether training-time variance-ratio maximization $\frac{\operatorname{Var}_{a'}(\Delta)}{\|\Delta - \Delta_{\text{mean}}\|^2 + \|\text{autonomous drift}\|^2}$ avoids erasing unilateral pushes.
3. **Fix Mechanism (3) — Drop the "2-DOF Linear Rank Budget" Fallacy:**
   * Do **not** assume global 2D linearity handles U-mazes or forces resting objects into orthogonal dims. Instead of global curvature penalties that crush contact kinks, use **local action-aligned bi-Lipschitz / contact-gated smoothness** (or separate a *quasimetric planning distance* from local Euclidean step predictions as in `h3` Direction A/B).
4. **Three Mandatory Fast Pre-Flight Tests (<15 min on RTX 5090 before full benchmarks):**
   * **Test 1 (Zero-Contact PushT Probe):** Train with 50% zero-contact episodes; verify linear probe $R^2$ for resting block pose $(x_{\text{obj}}, y_{\text{obj}}, \theta_{\text{obj}})$ at $t=0$ does **not** collapse, and verify cross-episode goal distance $\rho_{\text{Spearman}}(\|z_{e,t} - z_{e',g}\|, d_{\text{true}})$ under swapped static distractors.
   * **Test 2 (Unilateral Push + PointMaze Velocity Probe):** Verify PushT block displacement probe under directional pushes (does pushing move $z^{\text{obj}}$ without predicting backward motion when pulling away?) and verify PointMaze velocity $(v_x, v_y)$ decodability at $a_t = 0$.
   * **Test 3 (U-Maze Wall-Stasis Gradient Norm):** Measure $\|\nabla_a \|P(z_t, a) - z_g\|^2\|$ when the agent is initialized pressed against the U-maze barrier; confirm neither hallucinated progress nor zero-gradient deadlock occurs.
