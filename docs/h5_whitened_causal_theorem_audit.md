# Hydrogen Agent 5 — Mathematical Theorem Audit & Prior-Art Check (Cycle 2 Pre-Execution Gate)

**Author:** Hydrogen Agent 5 (Mathematical Theorem Auditor & Prior-Art Checker)  
**Date:** December 14, 2026  
**Target Under Audit:** **Theorem (Whitened Causal-Innovation Subspace Identifiability)** — Claims 1–4 for Cycle 2 JEPA World Model Research  
**Verdict:** **CONDITIONALLY SOUND CORE WITH CRITICAL REVISIONS REQUIRED.**  
Claims 1–3 contain a **genuinely valid, high-leverage linear-algebraic core** (and **NO exact 2022–2026 prior-art scoop**), **but** the theorem as stated is **false** under four advertised clauses: (i) **"or locally linear"** (global nonlinearity breaks Claims 1–3), (ii) **noisy / Tikhonov-whitened / rank-deficient backbones** ($\Sigma_H + \lambda I$ breaks Claim 2 exact orthogonality by $O(\lambda \cos\theta)$), (iii) **strictly 1-step $\Delta_{\text{causal}}$ on relative-degree $\ge 2$ systems** (e.g., position–velocity physics where 1-step innovation vanishes on position $q$), and (iv) **Claim 4's singular-value equalization claim** (scalar leverage weighting $w_t$ cancels the $p=0.08$ frequency factor to $\Theta(\delta_2^2)$ but does **not** equalize heavy-object amplitude $\delta_2 \ll \delta_1$, and row-normalized Gram does not even cancel $p$). All four have exact, constructive fixes provided in Part D.

---

## Executive Audit Matrix

| Component | Verdict | Exact Condition Where It Holds | Exact Breakdown / Counterexample |
| :--- | :--- | :--- | :--- |
| **Claim 1** ($\Delta_{\text{causal}} \in \operatorname{col}(A_{\text{wh}})$) | **CONDITIONAL PASS** | Linear mixture $h_t = A s_{\text{ctrl}, t} + B s_{\text{exog}, t}$, $[A,B]$ full column rank ($\sigma(h_t)=\sigma(s_t)$), Markovian $s_{\text{exog}, t+1} \perp\!\!\!\perp a_t \mid s_t$, exact expectations. | Breaks if $\dim(s_c)+\dim(s_e) > d_h$, if $h$ omits distractor velocity/phase correlated with $a_t$, if $h$ has nonlinear $s_c$–$s_e$ coupling (occlusion), or under finite-capacity predictor shortcutting. |
| **Claim 2** ($\operatorname{col}(A_{\text{wh}}) \perp \operatorname{col}(B_{\text{wh}})$) | **CONDITIONAL PASS (FRAGILE)** | Exact noiseless whitening ($\Sigma_\eta = 0, \lambda = 0$) onto $\operatorname{range}(\Sigma_H)$ of rank $d_c + d_e$, $\Sigma_{\text{ctrl}}, \Sigma_{\text{exog}} \succ 0$, and **exact** $\Sigma_{ce} = \operatorname{Cov}(s_{\text{ctrl}}, s_{\text{exog}}) = 0$. | Fails if $d_c + d_e < d_h$ ($\Sigma_H$ singular!), fails by $O(\lambda \cos\theta)$ under Tikhonov $(\Sigma_H + \lambda I)^{-1/2}$ or noise $\Sigma_\eta = \lambda I$, and fails by $A_{\text{wh}}^T B_{\text{wh}} = (\Sigma_s^{-1})_{ce} \neq 0$ if $\Sigma_{ce} \neq 0$ (e.g. finite samples or policy-induced correlation). |
| **Claim 3** (100%-frame recovery via $P_{\Delta} h_{\text{wh}}(t)$) | **CONDITIONAL PASS (STRONGEST INSIGHT)** | Linear global map, Claims 1–2 hold, and $\operatorname{span}\{\Delta_{\text{causal}}(t)\} = \operatorname{col}(A_{\text{wh}})$ across the dataset. Pre-contact & zero-contact frames **are** recovered! | Fails under **"locally linear"** (nonlinear) $h$, fails on 2nd-order position $q$ under 1-step $\Delta_{\text{causal}}^{(1)}$ (relative degree $\ge 2$), and discards exogenous control-relevant cues (Pendharkar, `arXiv:2606.30068`). |
| **Claim 4** (Leverage weighting $w_t$ equalizes singular values) | **OVERSTATED / PARTIALLY FALSE** | Cancels rarity factor $p=0.08$ in solo-innovation variance ($p\delta_2^2 \to \delta_2^2$) and gives $\sim 4\times$ kurtosis SNR boost vs. Gaussian noise when $\sigma_2^2 \gg \epsilon$. | Does **not** equalize heavy-object step amplitude $\delta_2 \ll \delta_1$; co-activation with agent inflates agent & cross-terms by $1/p$; row-normalized Gram retains $p$ factor; sensitive to $\epsilon$ vs. finite-sample noise floor. |
| **Prior-Art Novelty (2022–2026)** | **CLEAR WHITE SPACE (HIGH NOVELTY)** | No published paper combines $\Sigma_H^{-1/2}$ whitening orthogonality + $\mathbb{E}[h_{t+1}|h_t,a_t]-\mathbb{E}[h_{t+1}|h_t]$ subspace projection + rare-contact leverage weighting. | Must cite & differentiate `Dueling World Models` (`2608.06706`), `Why Latent Actions Fail` (`2605.20223`), `CF-JEPA` (`2610.00727`), `SCALE` (`2608.16287`), `A Control Theory of Predictability` (`2607.10362`), and `2605.26379`. |

---

## Part A: Rigorous Mathematical Verification of Claims 1–4

### Setup & Notation Precision
Let $s_t = (s_{\text{ctrl}, t}, s_{\text{exog}, t}) \in \mathbb{R}^{d_c} \times \mathbb{R}^{d_e}$, with centered variables $\tilde{s}_{\text{ctrl}, t} = s_{\text{ctrl}, t} - \mathbb{E}[s_{\text{ctrl}}]$ and $\tilde{s}_{\text{exog}, t} = s_{\text{exog}, t} - \mathbb{E}[s_{\text{exog}}]$, covariance blocks $\Sigma_{\text{ctrl}} = \operatorname{Cov}(s_{\text{ctrl}}) \succeq 0$, $\Sigma_{\text{exog}} = \operatorname{Cov}(s_{\text{exog}}) \succeq 0$, and $\Sigma_{ce} = \operatorname{Cov}(s_{\text{ctrl}}, s_{\text{exog}})$. Under the linear mixture $h_t = \mu_0 + A s_{\text{ctrl}, t} + B s_{\text{exog}, t}$ ($A \in \mathbb{R}^{d_h \times d_c}$, $B \in \mathbb{R}^{d_h \times d_e}$), whitening yields:
$$h_{\text{wh}, t} = \Sigma_H^{-1/2}(h_t - \mathbb{E}[h]) = A_{\text{wh}} \tilde{s}_{\text{ctrl}, t} + B_{\text{wh}} \tilde{s}_{\text{exog}, t}, \qquad A_{\text{wh}} := \Sigma_H^{-1/2} A, \quad B_{\text{wh}} := \Sigma_H^{-1/2} B.$$
*(Note: Projection of $h_{\text{wh}, t}$ recovers $A_{\text{wh}} \tilde{s}_{\text{ctrl}, t}$, i.e., centered controllable state; the constant shift $-A_{\text{wh}}\mathbb{E}[s_{\text{ctrl}}]$ cancels identically in pairwise planning distances $\|z_t - z_g\|_2$.)*

---

### Audit of Claim 1: $\Delta_{\text{causal}}(t) \in \operatorname{col}(A_{\text{wh}})$

**Proof (Under Exact Assumptions):**  
If $C := [A, B] \in \mathbb{R}^{d_h \times (d_c + d_e)}$ has full column rank $d_c + d_e \le d_h$ and $\Sigma_H$ is nonsingular (or restricted to $\operatorname{range}(\Sigma_H)$ when $\Sigma_{\text{ctrl}}, \Sigma_{\text{exog}} \succ 0$), then $C_{\text{wh}} := [A_{\text{wh}}, B_{\text{wh}}]$ is injective. Hence $h_{\text{wh}, t}$ and $s_t = (s_{\text{ctrl}, t}, s_{\text{exog}, t})$ generate the **same $\sigma$-algebra**: $\sigma(h_{\text{wh}, t}) = \sigma(s_t)$. Therefore:
$$M_{\text{act}}(h_{\text{wh}, t}, a_t) = \mathbb{E}[h_{\text{wh}, t+1} \mid s_t, a_t] = A_{\text{wh}} \mathbb{E}[\tilde{s}_{\text{ctrl}, t+1} \mid s_t, a_t] + B_{\text{wh}} \mathbb{E}[\tilde{s}_{\text{exog}, t+1} \mid s_t, a_t],$$
$$M_{\text{blind}}(h_{\text{wh}, t}) = \mathbb{E}[h_{\text{wh}, t+1} \mid s_t] = A_{\text{wh}} \mathbb{E}[\tilde{s}_{\text{ctrl}, t+1} \mid s_t] + B_{\text{wh}} \mathbb{E}[\tilde{s}_{\text{exog}, t+1} \mid s_t].$$
Subtracting gives:
$$\Delta_{\text{causal}}(t) = A_{\text{wh}}\Big(\mathbb{E}[s_{\text{ctrl}, t+1} \mid s_t, a_t] - \mathbb{E}[s_{\text{ctrl}, t+1} \mid s_t]\Big) + B_{\text{wh}}\Big(\mathbb{E}[s_{\text{exog}, t+1} \mid s_t, a_t] - \mathbb{E}[s_{\text{exog}, t+1} \mid s_t]\Big).$$
Under the Markovian exogenous conditional independence $s_{\text{exog}, t+1} \perp\!\!\!\perp a_t \mid s_t$, the second bracket is **identically zero**, so $\Delta_{\text{causal}}(t) \in \operatorname{col}(A_{\text{wh}})$. $\blacksquare$

**Critical Hidden Caveats in Claim 1:**
1. **"Zero component in $\operatorname{col}(B_{\text{wh}})$"** holds in two senses: (a) *direct-sum* sense $\Delta_{\text{causal}}(t) = A_{\text{wh}} u + B_{\text{wh}} \cdot 0$ (requires $\operatorname{col}(A_{\text{wh}}) \cap \operatorname{col}(B_{\text{wh}}) = \{0\}$), and (b) *orthogonal-projection* sense $P_{\operatorname{col}(B_{\text{wh}})} \Delta_{\text{causal}}(t) = 0$, which **depends on Claim 2**.
2. **Observation Markovianity of $h_t$:** If $s_{\text{exog}}$ has second-order state (e.g., velocity/angular momentum of an orbiting orb not captured in a single-frame $o_t \mapsto h_t$), then $s_{\text{exog}, t+1} \not\perp\!\!\!\perp a_t \mid h_t$ whenever $a_t$ correlates with the unobserved exogenous phase, breaking Claim 1 directly.

---

### Audit of Claim 2: $\operatorname{col}(A_{\text{wh}}) \perp \operatorname{col}(B_{\text{wh}})$

**Exact Proof (Only When $d_{\text{eff}} = d_c + d_e$, No Noise, and $\Sigma_{ce} = 0$):**  
Suppose $\operatorname{Cov}(s_{\text{ctrl}}, s_{\text{exog}}) = 0$, $\Sigma_{\text{ctrl}} \succ 0$, $\Sigma_{\text{exog}} \succ 0$, and $h_t = A s_{\text{ctrl}, t} + B s_{\text{exog}, t}$ is **noiseless** with $[A, B]$ full column rank $d_c + d_e$.
- **First, check dimensions:** $\operatorname{rank}(\Sigma_H) = \operatorname{rank}(A \Sigma_{\text{ctrl}} A^T + B \Sigma_{\text{exog}} B^T) = d_c + d_e$. If $d_c + d_e < d_h$, $\Sigma_H$ is **singular** and $\Sigma_H^{-1/2}$ does not exist; one must project onto the $(d_c + d_e)$-dimensional PCA subspace $\operatorname{range}(\Sigma_H)$ (reduced whitening $\Sigma_H^{+1/2}$), working in $\mathbb{R}^d$ with $d := d_c + d_e$.
- In $\mathbb{R}^d$, let $M_A := A_{\text{wh}} \Sigma_{\text{ctrl}} A_{\text{wh}}^T \succeq 0$ and $M_B := B_{\text{wh}} \Sigma_{\text{exog}} B_{\text{wh}}^T \succeq 0$. Then $U := \operatorname{im}(M_A) = \operatorname{col}(A_{\text{wh}})$ ($\dim d_c$), $V := \operatorname{im}(M_B) = \operatorname{col}(B_{\text{wh}})$ ($\dim d_e$), and $M_A + M_B = I_d$.
- For any $v \in V^\perp = \ker(M_B)$ (symmetry of $M_B$), $v = (M_A + M_B) v = M_A v \in U$. Thus $V^\perp \subseteq U$. Since $\dim(V^\perp) = d - d_e = d_c = \dim(U)$, we obtain $U = V^\perp$, i.e., **$\operatorname{col}(A_{\text{wh}}) \perp \operatorname{col}(B_{\text{wh}})$**, with $M_A = P_U$ and $M_B = P_V = I_d - P_U$. $\blacksquare$

**Two Exact Counterexamples Where Claim 2 Fails:**
1. **Counterexample 2A (Tikhonov-Regularized Whitening $(\Sigma_H + \lambda I)^{-1/2}$ or Isotropic Noise $\Sigma_\eta = \lambda I$):**  
   Let $d_h = 2$, $d_c = d_e = 1$, $A = [1, 0]^T$, $B = [\cos\theta, \sin\theta]^T$ ($\theta \notin \{0, \pi/2, \pi\}$), $\Sigma_{\text{ctrl}} = \Sigma_{\text{exog}} = 1$, and $\Sigma_H = A A^T + B B^T + \lambda I_2$ with $\lambda > 0$ (representing either Tikhonov damping or additive noise $\eta_t \sim \mathcal{N}(0, \lambda I_2)$). Diagonalizing $A A^T + B B^T$ in $u_\pm = (\cos\frac{\theta}{2}, \pm \sin\frac{\theta}{2})^T$ (orthonormal) with eigenvalues $1 \pm \cos\theta$ gives the **exact** inner product:
   $$A_{\text{wh}}^T B_{\text{wh}} = A^T (\Sigma_H)^{-1} B = \frac{\cos^2(\theta/2)}{1 + \cos\theta + \lambda} - \frac{\sin^2(\theta/2)}{1 - \cos\theta + \lambda} = \frac{\lambda \cos\theta}{(1 + \cos\theta + \lambda)(1 - \cos\theta + \lambda)} \neq 0!$$
   Exact orthogonality holds **if and only if** $\lambda = 0$ (zero noise, zero Tikhonov damping).
2. **Counterexample 2B (Any Non-Zero Cross-Covariance $\Sigma_{ce} = \operatorname{Cov}(s_{\text{ctrl}}, s_{\text{exog}}) \neq 0$):**  
   In $\mathbb{R}^{d_c + d_e}$, let $C_{\text{wh}} = \Sigma_H^{-1/2}[A, B]$ (square invertible). Since $C_{\text{wh}} \Sigma_s C_{\text{wh}}^T = I$, taking inverses yields $C_{\text{wh}}^T C_{\text{wh}} = \Sigma_s^{-1}$. Its off-diagonal block is:
   $$A_{\text{wh}}^T B_{\text{wh}} = (\Sigma_s^{-1})_{ce} = -\Sigma_{\text{ctrl}}^{-1} \Sigma_{ce} \big(\Sigma_{\text{exog}} - \Sigma_{ce}^T \Sigma_{\text{ctrl}}^{-1} \Sigma_{ce}\big)^{-1} \neq 0.$$
   Thus, **any** population or finite-sample empirical correlation $\hat{\Sigma}_{ce} = O_p(1/\sqrt{N})$ breaks exact orthogonality proportionally to $\|\Sigma_{ce}\|$.

---

### Audit of Claim 3: 100%-Frame Recovery via Projection onto $\operatorname{span}\{\Delta_{\text{causal}}(t)\}$

*(Clarifying notation: $\operatorname{span}\{\Delta_{\text{causal}}(t)\}$ denotes the dataset-wide span $\mathcal{S}_{\text{causal}} := \operatorname{span}\{\Delta_{\text{causal}}(t) : (h_t, a_t) \in \mathcal{D}\}$, not a single frame's 1D vector.)*

**What Is Genuinely Sound (and Valuable):**  
If Claims 1–2 hold **and** $\mathcal{S}_{\text{causal}} = \operatorname{col}(A_{\text{wh}})$ across the dataset $\mathcal{D}$, then the orthogonal projector $P_{\mathcal{S}_{\text{causal}}}$ satisfies $P_{\mathcal{S}_{\text{causal}}} A_{\text{wh}} = A_{\text{wh}}$ and $P_{\mathcal{S}_{\text{causal}}} B_{\text{wh}} = 0$. Consequently, for **every frame $t$**—including pre-contact resting frames and zero-contact episodes where $\Delta_{\text{causal}}(t)$ has zero component along the resting object—
$$P_{\mathcal{S}_{\text{causal}}} h_{\text{wh}}(t) = A_{\text{wh}} \tilde{s}_{\text{ctrl}, t},$$
with **exact zero distractor leakage**. Unlike within-episode centering (`TC-LeWM`) or frame-level action-difference gating, a *global subspace projector* decouples where the controllable subspace is *identified* (the 8% contact transitions) from where it is *evaluated* (100% of frames).

**Three Exact Cases Where Claim 3 Fails ($\mathcal{S}_{\text{causal}} \subsetneq \operatorname{col}(A_{\text{wh}})$ or $P_{\mathcal{S}_{\text{causal}}} B_{\text{wh}} \neq 0$):**
1. **Relative Degree $\ge 2$ / Second-Order Physics (Position $q$ Missing in 1-Step $\Delta_{\text{causal}}$):**  
   Consider a second-order system (e.g., `PointMaze` with velocity, or inertial sliding) $s_{\text{ctrl}, t} = (q_t, v_t)$ with symplectic/Euler update:
   $$q_{t+1} = q_t + \Delta t \cdot v_t, \qquad v_{t+1} = (1 - \gamma) v_t + B_v a_t.$$
   Here $q_{t+1}$ is **conditionally independent of $a_t$ given $(q_t, v_t)$**! Thus $\mathbb{E}[q_{t+1} \mid s_t, a_t] - \mathbb{E}[q_{t+1} \mid s_t] \equiv 0$ identically for all $t$! The 1-step innovation $\Delta_{\text{causal}}^{(1)}(t)$ spans **only velocity $v$** and **zeroes out position $q$**! More generally, for linear controllable dynamics $s_{t+1} = F s_t + G a_t$, 1-step $\Delta_{\text{causal}}^{(1)}$ only spans $\operatorname{col}(G)$, whereas full controllability requires the Kalman controllability span $\operatorname{col}([G, FG, \dots, F^{k-1}G])$, which necessitates **multi-step causal innovations** $\Delta_{\text{causal}}^{(k)}(t) := \mathbb{E}[h_{\text{wh}, t+k} \mid h_{\text{wh}, t}, a_t] - \mathbb{E}[h_{\text{wh}, t+k} \mid h_{\text{wh}, t}]$ (or conditioning on $a_{t:t+k-1}$) for $k \ge 2$!
2. **Unexcited / Exogenous Control-Relevant Modes:**  
   Any state variable that never experiences an action-induced transition in the offline dataset (e.g., a block untouched across the entire dataset, or fixed/episode-constant walls/goal cues) has zero projection in $\mathcal{S}_{\text{causal}}$. As proved in Pendharkar (`arXiv:2606.30068`), purely reward-free controllability projections discard *exogenous control-relevant* cues (e.g., per-episode varying maze walls or traffic signals).
3. **Nonlinear / "Locally Linear" $h_t = f(s_{\text{ctrl}, t}, s_{\text{exog}, t})$:**  
   As proved in Part B (Assumption 2), global linear projection fails completely if $h_t$ is merely *locally linear* rather than globally affine in $s_t$.

---

### Audit of Claim 4: Leverage-Score / Mahalanobis Upweighting ($w_t$)

Let $\Sigma_{\text{causal}} := \mathbb{E}[\Delta_{\text{causal}}(t) \Delta_{\text{causal}}(t)^T]$. In the eigenbasis $\{u_i\}$ of $\Sigma_{\text{causal}}$ with $\Delta(t) = \sum_i z_i(t) u_i$ and eigenvalues $\sigma_i^2$:
- Mode $1$ (100%-moving agent): $z_1(t)$ active on $100\%$ of frames, $\mathbb{E}[z_1^2] = \sigma_1^2$, $\mathbb{E}[z_1^4] = \kappa_1 \sigma_1^4$.
- Mode $2$ (8%-contact heavy resting object): $z_2(t) = b_t \xi_2(t)$ with $b_t \sim \operatorname{Bernoulli}(p)$ ($p = 0.08$), $\mathbb{E}[\xi_2^2] = \delta_2^2$, so $\sigma_2^2 = p \delta_2^2$ and $\mathbb{E}[z_2^4] = p \kappa_\xi \delta_2^4 = \frac{\kappa_\xi}{p} \sigma_2^4$.

Assume for simplicity independent $z_1, z_2$ and $\epsilon \ll \sigma_2^2$. Computing the leverage-weighted second moment $M_w := \mathbb{E}[w_t \, \Delta(t)\Delta(t)^T]$ with $w_t = \Delta(t)^T (\Sigma_{\text{causal}} + \epsilon I)^{-1} \Delta(t) = \frac{z_1^2}{\sigma_1^2 + \epsilon} + \frac{z_2^2}{\sigma_2^2 + \epsilon}$:
$$(M_w)_{11} = \frac{\mathbb{E}[z_1^4]}{\sigma_1^2 + \epsilon} + \frac{\sigma_2^2}{\sigma_2^2 + \epsilon}\sigma_1^2 \approx (\kappa_1 + 1)\sigma_1^2,$$
$$(M_w)_{22} = \frac{\sigma_1^2}{\sigma_1^2 + \epsilon}\sigma_2^2 + \frac{\mathbb{E}[z_2^4]}{\sigma_2^2 + \epsilon} \approx p\delta_2^2 + \kappa_\xi \delta_2^2 = (\kappa_\xi + p)\delta_2^2.$$

**Four Exact Mathematical Conclusions on Claim 4:**
1. **What $w_t$ actually equalizes (frequency only, not amplitude):** $w_t$ boosts the 8%-contact object by $1/p \approx 12.5\times$ (canceling the rarity factor $p$ from $p\delta_2^2 \to \delta_2^2$). **However, it does NOT equalize singular values when the heavy object has smaller step displacement $\delta_2 < \delta_1$:** $(M_w)_{22} / (M_w)_{11} \approx (\delta_2 / \delta_1)^2 \ll 1$!
2. **Co-activation distortion during pushing:** In `PushT` / `MultiObject-Contact`, the block moves *only* when the agent moves ($z_1, z_2$ co-occur on the $8\%$ contact frames). On those frames, $w_t \approx 1/p = 12.5$ scales the **entire** outer product $\Delta(t)\Delta(t)^T$, boosting the *agent's* variance along $u_1$ by $p \cdot \frac{1}{p} \delta_1^2 = \delta_1^2$ as well as inflating the cross-term $u_1 u_2^T$!
3. **Comparison with Iterative Spectral Balancing & Row-Normalized Gram:**
   - **Iterative $w_t$-reweighting** $\Sigma^{(k+1)} = \mathbb{E}[(\Delta^T (\Sigma^{(k)})^{-1} \Delta) \Delta \Delta^T]$ has fixed point $s_1^*/s_2^* \propto (\sigma_1/\sigma_2) p^{1/4}$ — it STILL fails to equalize $s_1^* = s_2^*$!
   - **Row-normalized Gram** ($\hat{u}_t = \Delta(t)/\|\Delta(t)\|_2$, forming $\mathbb{E}[\hat{u}_t \hat{u}_t^T]$) divides by $\|\Delta(t)\|_2^2 \approx z_1^2 + z_2^2$, which **fails to cancel the $p=0.08$ frequency factor** (8% frames only contribute trace $p = 0.08$ vs. $0.92$ for the agent!) and during co-activation suppresses the block further by $(\delta_2/\delta_1)^2$.
   - **Actual singular-value equalization** is achieved ONLY by **vector-level innovation whitening** $\tilde{\Delta}(t) := (\Sigma_{\text{causal}} + \epsilon I)^{-1/2} \Delta(t)$ (giving $\mathbb{E}[\tilde{\Delta}\tilde{\Delta}^T] = \operatorname{diag}(\frac{\sigma_i^2}{\sigma_i^2 + \epsilon}) \approx I_{d_c}$), OR by hard subspace projection $P_r = V_r V_r^T$ (whose nonzero singular values are already identically $1$!).
4. **Why $w_t$ is still useful — Kurtosis-Based SNR Amplification vs. $\epsilon$-Noise Trap:**  
   When $\sigma_2^2 \approx \sigma_{\text{noise}}^2 \gg \epsilon$, an 8%-contact object has excess kurtosis $\sim 1/p = 12.5$ vs. $3$ for Gaussian estimation error $\xi(t)$, so $w_t$ yields an exact $\approx \frac{\kappa_\xi / p}{3} \approx 4\times$ variance boost over Gaussian noise of equal second moment. Conversely, if $\epsilon \le \sigma_{\text{noise}}^2$, $w_t$ amplifies estimation noise in all $(d_h - d_c)$ null directions to $\Theta(1)$!

---

## Part B: Explicit Assumption Stress-Tests & Edge Cases

### 1. What if $\dim(s_{\text{ctrl}}) + \dim(s_{\text{exog}}) > d_h$ (or $< d_h$)?
- **Over-complete latent world ($\dim(s_{\text{ctrl}}) + \dim(s_{\text{exog}}) > d_h$):** $[A, B]$ cannot have full column rank. By rank–nullity, $\dim(\operatorname{col}(A_{\text{wh}}) \cap \operatorname{col}(B_{\text{wh}})) \ge \operatorname{rank}(A) + \operatorname{rank}(B) - d_h > 0$ (assuming full-rank $A, B$). Both Claim 1 ($\sigma(h_t) \subsetneq \sigma(s_t)$) and Claim 2 ($\operatorname{col}(A_{\text{wh}}) \not\perp \operatorname{col}(B_{\text{wh}})$) fail simultaneously: projecting onto $\operatorname{col}(A_{\text{wh}})$ guarantees non-zero distractor leakage.
- **Under-complete / over-parameterized backbone ($\dim(s_{\text{ctrl}}) + \dim(s_{\text{exog}}) < d_h$, e.g., $d_h = 128$):** $\Sigma_H$ is rank-deficient ($\operatorname{rank} \le d_c + d_e < d_h$), so $\Sigma_H^{-1/2}$ does not exist. Using $(\Sigma_H + \lambda I)^{-1/2}$ breaks Claim 2 orthogonality (Counterexample 2A); one **must** perform truncated SVD whitening onto $\operatorname{range}(\Sigma_H)$ (or $\operatorname{rank} >$ noise floor) rather than full-rank $\mathbb{R}^{d_h}$ whitening.

### 2. What if $h$ is nonlinear ("or locally linear") in $s$?
The theorem **does NOT hold** for merely "locally linear" (smooth nonlinear) encoders $h_t = f(s_{\text{ctrl}, t}, s_{\text{exog}, t})$ under a global whitened projection:
1. **Non-separable interactions (occlusion / shading):** If $f(s_c, s_e)$ has mixed partials $\frac{\partial^2 f}{\partial s_c \partial s_e} \neq 0$, then $J_c(s_c, s_e)$ varies with $s_e$, injecting exogenous dependence directly into $\Delta_{\text{causal}}(t)$ and rotating $\operatorname{span}\{\Delta_{\text{causal}}(t)\}$ across frames.
2. **Curved manifold ambient blowup:** Even for additively separable $h_t = f_c(s_c) + f_e(s_e)$, nonlinear curves embed into $> d_c$ and $> d_e$ ambient linear dimensions, generically forcing $\operatorname{span}\{f_c\} \cap \operatorname{span}\{f_e\} \neq \{0\}$ and destroying Claim 2 orthogonality.
3. **Jensen curvature bias:** For stochastic transitions, $\mathbb{E}[f_c(s_{c, t+1}) \mid s_t, a_t] \neq f_c(\mathbb{E}[s_{c, t+1} \mid s_t, a_t])$.
- **Actionable link:** The theorem requires **global affine identifiability** $h_t \approx \mu_0 + A s_{\text{ctrl}, t} + B s_{\text{exog}, t}$ (cf. Klindt, LeCun & Balestriero `arXiv:2605.26379` on LeJEPA linear identifiability), OR a **trainable projector $Z = W_\phi(H)$** initialized/guided by $\Delta_{\text{causal}}$ rather than a purely frozen linear projection of a nonlinear $H$.

### 3. What if $a_t$ correlates with $s_{\text{exog}}$ in offline data?
Three distinct sub-regimes must be separated:
1. **Markovian policy confounding ($\pi(a_t \mid s_{\text{ctrl}, t}, s_{\text{exog}, t})$ depends on $s_{\text{exog}, t}$, with $\sigma(h_t)=\sigma(s_t)$ and $s_{\text{exog}, t+1} \perp\!\!\!\perp a_t \mid s_t$):**
   - Claim 1 holds for exact conditional expectations because conditioning on $h_t$ already blocks $a_t \leftarrow s_{\text{exog}, t} \to s_{\text{exog}, t+1}$.
   - **HOWEVER, Claim 2 breaks over time!** Whenever $\pi$ reacts to $s_{\text{exog}, t}$, $s_{\text{ctrl}, t+1}$ depends on $s_{\text{exog}, t}$ via $a_t$, inducing $\Sigma_{ce} = \operatorname{Cov}(s_{\text{ctrl}}, s_{\text{exog}}) \neq 0$ even if independent at $t=0$. By Counterexample 2B, $A_{\text{wh}}^T B_{\text{wh}} = (\Sigma_s^{-1})_{ce} \neq 0$!
   - Also, if $\pi$ is deterministic ($a_t = \pi(s_t)$), positivity fails and $\Delta_{\text{causal}}(t) \equiv 0$.
2. **Unobserved exogenous state (hidden distractor velocity/phase missing from $h_t$):**  
   If $h_t$ omits $v_{\text{exog}, t}$ and $a_t$ correlates with $v_{\text{exog}, t}$, then $s_{\text{exog}, t+1} \not\perp\!\!\!\perp a_t \mid h_t$, so Claim 1 fails directly: $M_{\text{act}}(h_{\text{wh}, t}, a_t)$ exploits $a_t$ as a proxy to predict $v_{\text{exog}, t}$.
3. **Constructive Fix for $M_{\text{blind}}$ Under Policy Bias:**  
   Instead of fitting a separate $M_{\text{blind}}(h_t)$ (which tracks $\pi(a_t \mid s_t)$ and accumulates mismatch error $e_{\text{act}} - e_{\text{blind}}$), compute:
   $$\Delta_{\text{causal}}^{\text{unif}}(t) := M_{\text{act}}(h_{\text{wh}, t}, a_t) - \frac{1}{K}\sum_{k=1}^K M_{\text{act}}(h_{\text{wh}, t}, a'_k), \qquad a'_k \sim q(a') \text{ (e.g., marginal batch actions)}.$$
   Since the $B_{\text{wh}} \mathbb{E}[s_{\text{exog}, t+1} \mid s_t]$ term is independent of $a'$, it cancels **identically** under any $q(a')$ (provided $M_{\text{act}}$ has support coverage), eliminating both two-model mismatch error and policy-bias distortion of $M_{\text{blind}}$.

### 4. What if $M_{\text{act}}$ and $M_{\text{blind}}$ have finite-sample error?
Let $\hat{\Delta}_{\text{causal}}(t) = \Delta_{\text{causal}}^*(t) + e(t)$, where $e(t) = e_{\text{act}}(t) - e_{\text{blind}}(t)$.
- On the $92\%$ non-contact frames, $\Delta_{\text{causal}, \text{obj}}^*(t) = 0$, whereas $e(t)$ injects error variance $\sigma_{\text{err}}^2$ isotropically across **all $d_h$ dimensions** (including $\operatorname{col}(B_{\text{wh}})$).
- Empirical whitening $\hat{\Sigma}_H^{-1/2}$ incurs error $O(\sqrt{d_h/N} / \lambda_{\min}(\Sigma_H))$ (amplified on low-variance resting objects!) and empirical sample cross-covariance $\hat{\Sigma}_{ce} = O_p(1/\sqrt{N})$ introduces $O(1/\sqrt{N})$ leakage angle between $\hat{A}_{\text{wh}}$ and $\hat{B}_{\text{wh}}$.
- Therefore, $\hat{\Sigma}_{\text{causal}} = \Sigma_{\text{causal}}^* + \Sigma_{\text{err}} + O_p(N^{-1/2})$: any rare-contact mode with $\sigma_{\text{heavy}}^2 = p \delta_2^2 \lesssim \sigma_{\text{err}}^2$ is **swamped** by finite-sample distractor noise unless noise floor estimation is used.

### 5. How should projection threshold / rank $r$ be chosen without knowing $\dim(s_{\text{ctrl}})$?
- **Never use cumulative explained variance (e.g., 95%/99%) or naive RankMe:** A 100%-moving 2-DOF agent easily accounts for $> 99.5\%$ of $\operatorname{Tr}(\Sigma_{\text{causal}})$, truncating an 8%-contact heavy object in the $< 0.5\%$ tail!
- **Principled, Label-Free Rank & Soft-Projection Protocol (Split-Half Disagreement Noise Calibration):**
  1. **Empirical Noise Covariance $\hat{\Sigma}_{\text{err}}$:** Train two predictors $M_{\text{act}}^{(1)}, M_{\text{act}}^{(2)}$ on disjoint data splits (or bootstrap ensembles) and compute half-difference $\tilde{e}(t) = \frac{1}{\sqrt{2}}(\hat{\Delta}^{(1)}(t) - \hat{\Delta}^{(2)}(t))$, whose sample covariance $\hat{\Sigma}_{\text{err}} = \frac{1}{N} \sum_t \tilde{e}(t)\tilde{e}(t)^T$ cancels true signal $\Delta_{\text{causal}}^*(t)$ and directly measures finite-sample + optimization error! (Complement with an **action-permutation null** $\Delta_{\text{perm}}(t) = M_{\text{act}}(h_{\text{wh}, t}, a_{\pi(t)}) - \bar{M}_{\text{act}}$ or paired split-half singular-vector cosine $|\langle v_i^{(1)}, v_i^{(2)} \rangle|$.)
  2. **Generalized SNR Eigenvalue Selection (or Soft Empirical Wiener Filter):**  
     Diagonalize $\hat{\Sigma}_{\text{err}}^{-1/2} \hat{\Sigma}_{\text{causal}} \hat{\Sigma}_{\text{err}}^{-1/2}$ (or test held-out directional SNR $\lambda_i^{\text{SNR}} = \frac{v_i^T \hat{\Sigma}_{\text{causal}}^{\text{val}} v_i}{v_i^T \hat{\Sigma}_{\text{err}}^{\text{val}} v_i}$). Retain directions exceeding the Marchenko–Pastur / Gavish–Donoho bulk edge $(1 + \sqrt{d_h / N_{\text{eff}}})^2$ (plus split-half cosine consistency $|\langle v_i^{(1)}, v_i^{(2)} \rangle| > \tau_{\text{rep}}$), **or** avoid hard rank-$r$ truncation altogether via the **Empirical Wiener Subspace Shrinkage**:
     $$P_{\text{Wiener}} = \hat{\Sigma}_{\text{causal}}^{1/2} \big(\hat{\Sigma}_{\text{causal}} + c \, \hat{\Sigma}_{\text{err}}\big)^{-1} \hat{\Sigma}_{\text{causal}}^{1/2} \quad \text{or} \quad U \operatorname{diag}\!\left(\max\!\left(0, 1 - \frac{c \, v_i^T \hat{\Sigma}_{\text{err}} v_i}{v_i^T \hat{\Sigma}_{\text{causal}} v_i}\right)\right) U^T.$$
     This annihilates noise-dominated distractor directions to **exact zero** while smoothly preserving rare-contact modes without requiring prior knowledge of $\dim(s_{\text{ctrl}})$.

---

## Part C: Exhaustive 2022–2026 Prior-Art & Scoop Audit

*(Beyond `AC-MTM` `arXiv:2608.17542`, `Dueling World Models` `arXiv:2608.06706`, `TIA`, `Iso-Dream`, `Denoised MDPs`, and `Ex-BMDPs` / `PPE` / `ACRO`)*

### Novelty Verdict: **ZERO EXACT SCOOP — GENUINELY NOVEL SYNTHESIS**
No published 2022–2026 paper on arXiv or OpenReview derives or implements the full pipeline: (1) $\Sigma_H^{-1/2}$ whitening-induced orthogonality of controllable vs. exogenous linear mixtures ($A_{\text{wh}} \perp B_{\text{wh}}$), (2) extracting the controllable subspace via $\operatorname{span}\{\mathbb{E}[h_{\text{wh}, t+1}|h_{\text{wh}, t}, a_t] - \mathbb{E}[h_{\text{wh}, t+1}|h_{\text{wh}, t}]\}$ and projecting static states $h_{\text{wh}}(t)$ onto it to rescue rare-contact resting objects on 100% of frames, and (3) leverage-score / spectral upweighting for rare-contact modes.

However, **six 2025–2026 papers** touch adjacent pieces and **must be cited and contrasted**:

| Paper / Method (2022–2026) | Closest Overlap With Our Theorem | Exact Gap / Why It Does Not Scoop Us |
| :--- | :--- | :--- |
| **`Why Latent Actions Fail, and How to Prevent It`** (Lee, Cho, Zhao, Lee, `arXiv:2605.20223`) | **Closest whitening math:** Whitens latent transition variables ($\Sigma_{uu}=\Sigma_{\tilde{u}\tilde{u}}=I$) and proves exogenous-swap reconstruction reduces to CCA, isolating endogenous subspace. | Requires **paired/swapped exogenous states** $(\xi, \tilde{\xi})$ on **action-free** videos to learn *latent actions*; does not use $\mathbb{E}[h_{t+1}|h_t,a_t] - \mathbb{E}[h_{t+1}|h_t]$ or project static state $h_{\text{wh}}(t)$. |
| **`A Control Theory of Predictability in Latent World Models`** (`arXiv:2607.10362`, Jul 2026) | **Closest projection/whitening formalism:** Whitens encoder features $\phi$ (isometry to $H_0$) and treats conditional expectations $\mathbb{E}[m_x|z_t]$ as orthogonal projections. | Analyzes on-manifold vs. off-manifold planner cost bounds and non-normal pseudospectra; does **not** separate controllable vs. exogenous subspaces via $\Delta_{\text{causal}}$. |
| **`CF-JEPA`** (Byrd, Wright, Ha, `arXiv:2610.00727`, Oct 2026) | **Closest JEPA goal:** Explicitly splits JEPA latent space into controllable vs. uncontrollable subspaces under visual distractors. | Uses explicit **architectural subspace partitioning + adversarial/independence losses** during training, not closed-form whitened $\Delta_{\text{causal}}$ projection or rare-contact leverage weighting. |
| **`Dueling World Models`** (Li et al., `arXiv:2608.06706`, Aug 2026) | **Exact formula overlap on $\Delta_{\text{causal}}$:** Computes $\hat{z}(z_t, a_t) - \mathbb{E}_{a'}[\hat{z}(z_t, a')]$ to cancel common-mode distractors. | Applied **only to transition deltas at planning readout**; never whitens $H$, never proves $A_{\text{wh}} \perp B_{\text{wh}}$, and never projects state $h_{\text{wh}}(t)$ onto $\operatorname{span}\{\Delta\}$ (fails on static resting objects). |
| **`SCALE` (Metric Leverage)** (Hu, Zheng, Wang et al., `arXiv:2608.16287`, Aug 2026) | **Closest rare-object geometry diagnosis:** Defines **"metric leverage"** and shows low-variance task states (resting object poses) vanish in planning distances. | Fixes metric leverage via **privileged ground-truth state labels** during training; our approach is 100% label-free. |
| **`When Does LeJEPA Learn a World Model?`** (Klindt, LeCun, Balestriero, `arXiv:2605.26379`, May 2026) | Proves **linear identifiability** of true latent states $s_t$ from pixels in LeJEPA. | Provides theoretical justification for $h_t = A s_t$, but does **not** split $s_{\text{ctrl}}$ vs. $s_{\text{exog}}$ or address rare-contact suppression. |
| **`Predictive Objectives Discard Exogenous Control-Relevant Features`** (Pendharkar, `arXiv:2606.30068`, Jun 2026) | Mechanistic proof that **all** reward-free predictive/controllability objectives drop uncontrollable yet control-relevant cues. | Confirms fundamental boundary condition on Claim 3 (fixed/exogenous task cues require reward or goal grounding). |
| **`LRC-JEPA`** (`arXiv:2609.34375`), **`JEPA-Anything`** (`arXiv:2609.20800`), **`Sub-JEPA`** (`arXiv:2605.09241`), **`AVL-JEPA`** (`arXiv:2610.03587`), **`Counterfactual WMs`** (`arXiv:2611.24778`), **`CausalWAM`** (`arXiv:2610.42096`), **`A-JEPA`** (`arXiv:2609.31161`) | Various orthogonal target factorizations (`JEPA-Anything`), random-subspace Gaussian priors (`Sub-JEPA`), dual-stream context splitting (`LRC-JEPA`), zero-transition/counterfactual baselines (`AVL-JEPA`, `Counterfactual WMs`), sparse action routing (`CausalWAM`). | None combine backbone whitening $\Sigma_H^{-1/2}$ + $\Delta_{\text{causal}}$ subspace projection + unsupervised rare-contact spectral/leverage balancing. |
| **Ex-BMDP (`STEEL` Levine et al. ICLR 2025; `CRAFT` `2503.21018`; `2409.14557`), `DMDc` / Koopman (Ruiz-Morales et al. AAAI 2026), Interventional CRL (`2209.11924`; `Logarithmic Interventions Suffice`)** | `STEEL`/`CRAFT` learn Ex-BMDP representations from single/multi-agent trajectories; `DMDc`/Koopman isolate linear controllable modes; `Logarithmic Interventions` uses whitening + orthogonal reduction for interventional targets. | `STEEL`/`CRAFT` rely on multi-step inverse dynamics without whitened subspace projection; `DMDc` lacks $\Sigma_H^{-1/2}$ orthogonalization + conditional-expectation subtraction; `CRL` requires multi-environment interventional shifts. |

---

## Part D: Actionable Revisions for Cycle 2 (Making Theorem & Method Bulletproof)

1. **Restate the Theorem Precisely (Drop "or locally linear", Specify Multi-Horizon & Subspace Whitening):**
   - Replace *"linear (or locally linear)"* with **globally affine mixture** $h_t = \mu_0 + A s_{\text{ctrl}, t} + B s_{\text{exog}, t} + \eta_t$ (justifying affine $H$ via `arXiv:2605.26379` or via end-to-end $H \to Z$ distillation/alignment), and explicitly state the small-noise / small-cross-covariance perturbation bound $\|P_{\operatorname{col}(A_{\text{wh}})} B_{\text{wh}}\| = O(\lambda / \lambda_{\min} + \|\Sigma_{ce}\|)$ when $\lambda > 0$ or $\Sigma_{ce} \neq 0$.
   - Use **reduced PCA/ZCA whitening** onto $\operatorname{range}(\Sigma_H)$ (or $\sigma_i(\Sigma_H) > \tau_{\text{enc}}$) when $d_c + d_e < d_h$.
   - Replace 1-step $\Delta_{\text{causal}}^{(1)}$ with **multi-horizon causal innovations** $\Delta_{\text{causal}}^{(k)}(t) = M_{\text{act}}^{(k)}(h_{\text{wh}, t}, a_{t:t+k-1}) - \mathbb{E}_{a'_{t:t+k-1} \sim q}[M_{\text{act}}^{(k)}(h_{\text{wh}, t}, a'_{t:t+k-1})]$ for $k \in \{1, 2, \dots, K\}$ to capture relative-degree $\ge 2$ states (e.g., position $q$ in second-order physics).
2. **Use Single-Model Uniform Action Counterfactuals for $\Delta_{\text{causal}}$:**
   - Compute $M_{\text{blind}}$ via $\frac{1}{K}\sum_{k=1}^K M_{\text{act}}(h_{\text{wh}, t}, a'_k)$ with $a'_k$ drawn from the marginal action distribution $q(a')$ rather than a separate $M_{\text{blind}}$ network—eliminating two-model mismatch error and $\pi(a|s_{\text{exog}})$ policy confounding in $M_{\text{blind}}$.
3. **Fix Claim 4 (Separate SNR Detection from Spectral Equalization):**
   - Use **leverage weighting $w_t$** (or high-kurtosis surprise gating) specifically to **boost the SNR** of rare-contact frames ($p=0.08$) above the finite-sample error floor $\hat{\Sigma}_{\text{err}}$ when identifying the basis $U_r$.
   - Once the controllable subspace $U_r$ is identified (using **split-half disagreement $\hat{\Sigma}_{\text{err}}$ + Empirical Wiener shrinkage** instead of raw variance thresholds!), achieve true singular-value equalization across agent vs. heavy resting object via **projection/whitening inside $U_r$** (e.g., $P_r = U_r U_r^T$ or regularized whitening within $U_r$ rather than expecting scalar $w_t$ to equalize $\delta_2 \ll \delta_1$).
4. **End-to-End Nonlinear Caveat:**
   - Because a real pixel backbone $H = E(o_t)$ is only *approximately* affine in $s_t$, **do not rely solely on a frozen linear projection of $H$**. Either (a) use the whitened multi-horizon $\Delta_{\text{causal}}$ subspace / Wiener projector as the **adaptive distillation target** for a nonlinear projector $H \to Z$ (which can flatten nonlinearities in $H$!), or (b) combine linear subspace projection in $H$ with an end-to-end controllable-subspace regularizer.
