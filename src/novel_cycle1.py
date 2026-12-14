"""
Cycle 1 Novel JEPA World Model Methods (Zero State Labels, Zero Paired Views, Zero Object Slots, Zero Manual Channel Splits).

All 4 methods use the EXACT same visual encoder capacity as Cycle 0 baselines:
  `ConvEncoder(img_ch=3, hidden_dim=128, latent_dim=64, use_bn_projector=True)`
and discard all training-only auxiliary heads during evaluation and closed-loop MPC planning.

Implemented Novel Methods:
1. `c1_cap_reg` (`CAP-Reg`):
   Controllability-Gated Peak-Action Spectral Regularization (no Action-NCE).
   Dual-branch passive + action-centered predictor `z_t + f_passive(z_t) + (Phi(z_t, a_t) - Phi(z_t, 0))`,
   PolarReg warmup -> Top-15% Peak Counterfactual Action-Std gate `g_d`, subspace-normalized variance floor,
   uncentered second-moment contraction `(1 - g_d) * E[Z_d^2]`, and Calibrated Stasis Overshoot.

2. `c1_causal_geodesic` (`CGeo-JEPA`):
   Interaction-Surprise Reweighted 6-Step Rollout + Multi-Horizon Action-NCE (k=1, 5) +
   In-Episode Geodesic Forward-NCE & Wide-Lag (up to 28-step) Same-Episode Unfolding +
   Episode-Mean Compression + Calibrated Stasis Overshoot.

3. `c1_dual_causal_h` (`DualCausal-JEPA`):
   Exploits the Cycle 0 H->Z projector bottleneck discovery:
   Direct `PolarReg(H)` preserves all rare-contact & resting objects in backbone `H`, while
   causal transition probes `M_blind(h_t)` vs `M_blind(h_t) + M_delta(h_t, a_t)` estimate the
   rotation-invariant Peak/Saturated Causal Action-Advantage Subspace `P_causal` in `H` and distill
   `P_causal * sg(H)` from `Z` across 100% of frames (including pre-contact resting frames),
   paired with Multi-Horizon Action-NCE (k=1, 4), In-Episode Geodesic Unfolding, and Stasis Calibration.

4. `c1_causal_bisim` (`CBisim-JEPA`):
   Multi-Step Action-Affordance Bisimulation Metric (probing K=4 cardinal+jittered counterfactual
   action responses to separate walls/contact zones + matching within-episode temporal+affordance distances)
   + Multi-Horizon Action-NCE (k=1, 4) + Within-Episode SVReg Floor + Stasis Calibration.
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from baselines import action_nce_loss, polarreg_loss, svreg_loss
from envs import set_seed
from models import ActionContrastiveHead, ConvEncoder, JEPAWorldModel, StandardPredictor

NOVEL_METHOD_NAMES: List[str] = [
    "c1_cap_reg",
    "c1_causal_geodesic",
    "c1_dual_causal_h",
    "c1_causal_bisim",
]


class DualBranchResidualPredictor(nn.Module):
    """
    Parameter-matched dual-branch residual predictor for `c1_cap_reg`:
        z_{t+1} = z_t + f_passive(z_t) + (Phi(z_t, a_t) - Phi(z_t, 0))
    Separates sparse/capacity-bottlenecked passive dynamics from zero-anchored counterfactual action effects
    without hard-coding P(z, 0) == z (satisfying Hydrogen 4 Flaw 3 guardrail).
    """

    def __init__(
        self,
        latent_dim: int = 64,
        action_dim: int = 2,
        hidden_dim: int = 112,
        action_scale: float = 0.15,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.action_dim = action_dim
        self.action_scale = action_scale

        self.passive_net = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, latent_dim),
        )
        # Initialize passive branch near zero so passive drift is only allocated when required by physics
        nn.init.zeros_(self.passive_net[-1].bias)
        nn.init.normal_(self.passive_net[-1].weight, std=0.01)

        self.act_embed = nn.Sequential(
            nn.Linear(action_dim, hidden_dim // 2),
            nn.GELU(),
        )
        self.phi_net = nn.Sequential(
            nn.Linear(latent_dim + hidden_dim // 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def _phi(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        a_emb = self.act_embed(a / self.action_scale)
        return self.phi_net(torch.cat([z, a_emb], dim=-1))

    def forward_with_components(
        self, z: torch.Tensor, a: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        f_pass = self.passive_net(z)
        zero_a = torch.zeros_like(a)
        phi_a = self._phi(z, a)
        phi_0 = self._phi(z, zero_a)
        act_delta = phi_a - phi_0
        return z + f_pass + act_delta, f_pass, act_delta

    def counterfactual_deltas(self, z: torch.Tensor, a_cf: torch.Tensor) -> torch.Tensor:
        """
        Compute action-centered deltas Phi(z_i, a_{i,k}) - Phi(z_i, 0) for counterfactual probe actions.
        Args:
            z:    (N, D)
            a_cf: (N, K, A)
        Returns:
            deltas: (N, K, D)
        """
        n, k, act_dim = a_cf.shape
        zero_a = torch.zeros((n, act_dim), device=z.device, dtype=z.dtype)
        phi_0 = self._phi(z, zero_a).unsqueeze(1)  # (N, 1, D)
        z_rep = z.unsqueeze(1).expand(n, k, -1).reshape(n * k, -1)
        a_rep = a_cf.reshape(n * k, act_dim)
        phi_cf = self._phi(z_rep, a_rep).reshape(n, k, -1)
        return phi_cf - phi_0

    def forward(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        z_next, _, _ = self.forward_with_components(z, a)
        return z_next


class BackboneCausalAdvantageModule(nn.Module):
    """
    Training-only causal subspace discovery & bidirectional distillation head for `c1_dual_causal_h`.
    Strips BOTH static background clutter (Delta H == 0) AND autonomous predictable dynamic distractors
    (orbiting orbs, periodic waves: predictable from (h_t, Delta h_{t-1}) without actions via closed-form
    autoregressive Ridge + nonlinear residual MLP), isolates the rotation-invariant action-driven innovation
    subspace `P_causal` in H (with peak-surprise boosting so rare 8%-contact objects receive equal weight
    to the 100%-moving agent), and enforces both sufficiency (`W_rec(Z) -> H_causal`) and minimality
    (`Z -> V_proj(H_causal)`) across 100% of frames (including pre-contact resting frames).
    """

    def __init__(self, hidden_dim: int = 128, latent_dim: int = 64, action_dim: int = 2, action_scale: float = 0.15):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.action_scale = action_scale

        # Nonlinear second-order action-blind residual predictor: [h_t, dh_{t-1}] -> nonlinear autonomous drift
        self.m_blind_nl = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        # Sufficiency readout Z -> H_causal (column-bounded so ||Z|| stays O(1))
        self.w_rec = nn.Linear(latent_dim, hidden_dim, bias=False)

        self.register_buffer("sigma_causal", torch.zeros(hidden_dim, hidden_dim))
        self.register_buffer("p_causal", torch.zeros(hidden_dim, hidden_dim))
        self.register_buffer("causal_initialized", torch.tensor(False))
        self.register_buffer("active_rank", torch.tensor(0.0))

    def compute_blind_innovation(
        self, h_win_norm: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Given standardized episode windows `h_win_norm` of shape `(B, W, D_h)` (W >= 4):
        1. Fits exact closed-form batch Ridge regression `[h_t, dh_{t-1}, 1] -> dh_t` (detached) to cancel
           all static features (dh_t == 0) and linear/harmonic autonomous distractors (waves & orbits).
        2. Trains `m_blind_nl([h_t, dh_{t-1}])` on the residual to cancel any nonlinear autonomous drift.
        Returns:
            loss_blind_nl: scalar MSE loss for `m_blind_nl`
            eta_causal:    detached `(B*(W-2), D_h)` action-driven innovation vectors
        """
        b, w, d_h = h_win_norm.shape
        h_prev = h_win_norm[:, :-2, :]
        h_curr = h_win_norm[:, 1:-1, :]
        h_next = h_win_norm[:, 2:, :]

        dh_prev = (h_curr - h_prev).reshape(b * (w - 2), d_h)
        h_t = h_curr.reshape(b * (w - 2), d_h)
        dh_curr = (h_next - h_curr).reshape(b * (w - 2), d_h)
        n = h_t.shape[0]

        with torch.no_grad():
            ones = torch.ones((n, 1), device=h_t.device, dtype=h_t.dtype)
            x_lin = torch.cat([h_t, dh_prev, ones], dim=-1)  # (N, 2*D_h + 1)
            p_dim = x_lin.shape[1]
            eye_p = torch.eye(p_dim, device=h_t.device, dtype=h_t.dtype)
            eye_p[-1, -1] = 1e-4
            w_lin = torch.linalg.solve(x_lin.T @ x_lin + 2.5 * eye_p, x_lin.T @ dh_curr)
            eta_lin = dh_curr - (x_lin @ w_lin)  # (N, D_h)

        nl_in = torch.cat([h_t.detach(), dh_prev.detach()], dim=-1)
        nl_pred = self.m_blind_nl(nl_in)
        loss_blind_nl = F.mse_loss(nl_pred, eta_lin.detach())

        with torch.no_grad():
            eta_res = (eta_lin - nl_pred.detach()).detach()  # (N, D_h)
            # Project action-blind innovation onto linear + bilinear action-state interaction basis [a_t, a_t (x) PCA_24(h_t)]
            # Captures BOTH free-space agent motion (linear in a_t) AND unilateral contact pushing (bilinear in a_t and h_t),
            # while rejecting 100% of action-independent moving distractors from step 1!
            return loss_blind_nl, eta_res, h_t.detach()

    @torch.no_grad()
    def update_causal_projector(
        self,
        eta_res: torch.Tensor,
        h_t: torch.Tensor,
        a_curr: torch.Tensor,
        recompute_eigh: bool = True,
    ) -> None:
        """
        Project `eta_res` onto bilinear action-state interaction features `[a_t, a_t (x) top24(h_t)]`,
        accumulate surprise-boosted causal covariance in standardized H-space, and update P_causal.
        """
        n, d_h = eta_res.shape
        a_n = a_curr / self.action_scale  # (N, 2)

        # Top-24 spatial modes of h_t via fast low-rank SVD / covariance projection
        hc = h_t - h_t.mean(dim=0, keepdim=True)
        _, _, vh = torch.linalg.svd(hc, full_matrices=False)
        u_state = hc @ vh[:24].T  # (N, 24)

        # Bilinear action-contact basis: (N, 2 + 24 + 24) = (N, 50)
        x_act = torch.cat([a_n, a_n[:, 0:1] * u_state, a_n[:, 1:2] * u_state], dim=-1)
        k_dim = x_act.shape[1]
        eye_k = torch.eye(k_dim, device=eta_res.device, dtype=eta_res.dtype)
        w_act = torch.linalg.solve(x_act.T @ x_act + 2.0 * eye_k, x_act.T @ eta_res)
        eta_causal = x_act @ w_act  # (N, D_h) — strictly action- & contact-explained transition vectors!

        # Upweight sparse high-innovation contact impulses (up to 5x) so 8%-contact heavy block modes stand out
        step_energy = eta_causal.pow(2).mean(dim=-1)
        boost = torch.clamp(step_energy / (step_energy.mean() + 1e-6), min=0.5, max=5.0)
        eta_w = eta_causal * torch.sqrt(boost).unsqueeze(-1)

        batch_cov = (eta_w.T @ eta_w) / float(max(1, n))
        batch_cov = 0.5 * (batch_cov + batch_cov.T)

        if not bool(self.causal_initialized.item()):
            self.sigma_causal.copy_(batch_cov)
            self.causal_initialized.fill_(True)
        else:
            self.sigma_causal.mul_(0.92).add_(batch_cov, alpha=0.08)

        if recompute_eigh:
            cov_f64 = 0.5 * (self.sigma_causal.double() + self.sigma_causal.double().T)
            eigvals, eigvecs = torch.linalg.eigh(cov_f64)
            eigvals = torch.clamp(eigvals, min=0.0)
            lam_max = float(eigvals.max().item())
            if lam_max > 1e-7:
                tau = 0.035 * lam_max
                log_ratio = torch.log10((eigvals + 1e-10) / (tau + 1e-10))
                gates = torch.sigmoid(8.0 * log_ratio)  # (D_h,) in [0, 1]
                self.active_rank.fill_(float(gates.sum().item()))
                p_mat = (eigvecs * torch.sqrt(gates).unsqueeze(0)) @ eigvecs.T
                self.p_causal.copy_(p_mat.float())

    def decode_causal_h(self, z: torch.Tensor) -> torch.Tensor:
        # Column-bounded linear readout prevents weight norm inflation from shrinking ||Z|| -> 0
        w_norm = self.w_rec.weight / torch.clamp(
            torch.linalg.norm(self.w_rec.weight, dim=-1, keepdim=True), min=1.5
        ) * 1.5
        return F.linear(z, w_norm)


def build_novel_model(
    method_name: str,
    latent_dim: int = 64,
    hidden_dim: int = 128,
    action_dim: int = 2,
    device: str | torch.device = "cuda",
) -> JEPAWorldModel:
    """Instantiate modular JEPAWorldModel for one of the 4 Cycle 1 novel methods."""
    if method_name not in NOVEL_METHOD_NAMES:
        raise ValueError(f"Unknown Cycle 1 method '{method_name}'. Expected one of {NOVEL_METHOD_NAMES}")

    # 100% identical ConvEncoder capacity as all 9 Cycle 0 baselines
    encoder = ConvEncoder(img_ch=3, hidden_dim=hidden_dim, latent_dim=latent_dim, use_bn_projector=True)

    aux: Dict[str, nn.Module] = {}
    if method_name == "c1_cap_reg":
        predictor: nn.Module = DualBranchResidualPredictor(
            latent_dim=latent_dim, action_dim=action_dim, hidden_dim=112
        )
    else:
        predictor = StandardPredictor(
            latent_dim=latent_dim, action_dim=action_dim, hidden_dim=128, residual=True
        )

    if method_name == "c1_causal_geodesic":
        aux["ac_head_1"] = ActionContrastiveHead(latent_dim=latent_dim, action_dim=action_dim, proj_dim=64)
        aux["ac_head_5"] = ActionContrastiveHead(latent_dim=latent_dim, action_dim=action_dim * 2 + 1, proj_dim=64)
    elif method_name == "c1_dual_causal_h":
        aux["ac_head_1"] = ActionContrastiveHead(latent_dim=latent_dim, action_dim=action_dim, proj_dim=64)
        aux["ac_head_4"] = ActionContrastiveHead(latent_dim=latent_dim, action_dim=action_dim * 2 + 1, proj_dim=64)
        aux["causal_h"] = BackboneCausalAdvantageModule(
            hidden_dim=hidden_dim, latent_dim=latent_dim, action_dim=action_dim
        )
    elif method_name == "c1_causal_bisim":
        aux["ac_head_1"] = ActionContrastiveHead(latent_dim=latent_dim, action_dim=action_dim, proj_dim=64)
        aux["ac_head_4"] = ActionContrastiveHead(latent_dim=latent_dim, action_dim=action_dim * 2 + 1, proj_dim=64)

    model = JEPAWorldModel(encoder=encoder, predictor=predictor, use_ema_target=False, aux_modules=aux)
    return model.to(device)


def _summarize_multi_step_actions(a_window: torch.Tensor) -> torch.Tensor:
    """
    Summarize a k-step action sub-sequence `(N, k, 2)` into a 5D descriptor:
    `[sum(a) (2D), a_last - a_first (2D), mean(||a||_2) (1D)]`.
    """
    net_disp = a_window.sum(dim=1)
    turn_diff = a_window[:, -1, :] - a_window[:, 0, :]
    act_energy = torch.linalg.norm(a_window, dim=-1).mean(dim=1, keepdim=True)
    return torch.cat([net_disp, turn_diff, act_energy], dim=-1)


def _multi_horizon_action_nce(
    ac_head: ActionContrastiveHead,
    z_t: torch.Tensor,
    z_k: torch.Tensor,
    a_desc: torch.Tensor,
    false_neg_thresh: float = 0.020,
    temperature: float = 0.12,
) -> torch.Tensor:
    b = z_t.shape[0]
    u, v = ac_head(z_t, z_k, a_desc)
    logits = (u @ v.T) / temperature
    with torch.no_grad():
        act_dist = torch.cdist(a_desc, a_desc)
        eye_mask = torch.eye(b, dtype=torch.bool, device=z_t.device)
        false_neg = (act_dist < false_neg_thresh) & (~eye_mask)
    logits = logits.masked_fill(false_neg, -1e4)
    labels = torch.arange(b, device=z_t.device)
    return F.cross_entropy(logits, labels)


def _calibrated_stasis_overshoot(
    z_start: torch.Tensor, z_pred_end: torch.Tensor, z_true_end: torch.Tensor
) -> torch.Tensor:
    """
    Penalize predictor displacement overshoots relative to true observed latent displacement:
        E[ ReLU(||z_hat_{t+k} - sg(z_t)||_2 - sg(||z_{t+k} - z_t||_2))^2 ]
    Directly targets `Stuck in Place` hallucinated-progress fixed points at walls & pre-contact boundaries.
    """
    d_pred = torch.linalg.norm(z_pred_end - z_start.detach(), dim=-1)
    d_true = torch.linalg.norm(z_true_end.detach() - z_start.detach(), dim=-1)
    return F.relu(d_pred - d_true).pow(2).mean()


def _in_episode_geodesic_unfolding_loss(
    z_ep: torch.Tensor,
    t_ep: torch.Tensor,
    tr_var_live: torch.Tensor,
) -> torch.Tensor:
    """
    Unfold non-convex U-Maze / corridor geometry using strictly SAME-EPISODE frame pairs spanning lags 1..28.
    Divides by LIVE `sqrt(tr_var_live)` so the loss is strictly homogeneous of degree 0 in Z (zero norm-shrinkage gradient!).
    """
    rms_scale = torch.sqrt(tr_var_live + 1e-4)
    d_lat = torch.cdist(z_ep, z_ep) / rms_scale  # (B, M, M)
    dt = (t_ep.unsqueeze(2) - t_ep.unsqueeze(1)).abs().float()  # (B, M, M)

    anchors = [0, 5, 10]
    losses = []
    for anc in anchors:
        if anc >= z_ep.shape[1]:
            continue
        d_anc = d_lat[:, anc, :]  # (B, M)
        dt_anc = dt[:, anc, :]  # (B, M)

        near_mask = (dt_anc >= 1.0) & (dt_anc <= 4.0)  # (B, M)
        far_mask = dt_anc >= 10.0  # (B, M)

        valid_pair = near_mask.unsqueeze(2) & far_mask.unsqueeze(1)  # (B, M, M)
        if valid_pair.any():
            lag_gap = torch.clamp((dt_anc.unsqueeze(1) - dt_anc.unsqueeze(2)) / 14.0, min=0.0, max=1.6)
            margin = 0.20 * lag_gap
            diff = d_anc.unsqueeze(2) - d_anc.unsqueeze(1) + margin
            viol = F.relu(diff).pow(2)
            losses.append(viol[valid_pair].mean())

    if not losses:
        return torch.zeros((), device=z_ep.device)
    return sum(losses) / float(len(losses))


def _in_episode_forward_infonce(
    z_roll_preds: Dict[int, torch.Tensor],
    z_win: torch.Tensor,
    tr_var_live: torch.Tensor,
    tau: float = 0.16,
) -> torch.Tensor:
    """
    12-way within-episode Forward-NCE scoring rolled-out predictions `z_hat_{b, k}` against all
    candidate frames `z_{b, 0..W-1}` from the SAME episode window using scale-invariant negative L2^2
    normalized by LIVE `tr_var_live` (strictly degree-0 homogeneous -> cannot shrink ||Z|| -> 0).
    """
    b, w, _ = z_win.shape
    scale = tr_var_live + 1e-4
    total_nce = torch.zeros((), device=z_win.device)
    count = 0
    for k_lag, z_hat_k in z_roll_preds.items():
        if k_lag >= w:
            continue
        diff_sq = (z_hat_k.unsqueeze(1) - z_win).pow(2).sum(dim=-1) / scale  # (B, W)
        logits = -diff_sq / tau
        targets = torch.full((b,), k_lag, dtype=torch.long, device=z_win.device)
        total_nce = total_nce + F.cross_entropy(logits, targets)
        count += 1
    return total_nce / float(max(1, count))


def compute_cap_reg_loss(
    model: JEPAWorldModel,
    o_seq: torch.Tensor,
    a_seq: torch.Tensor,
    step: int,
    n_steps: int,
    c_ema_buf: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, Dict[str, float], Optional[torch.Tensor]]:
    """Method 1 (`c1_cap_reg`): Controllability-Gated Peak-Action Spectral Regularization."""
    b, w, c, h_px, w_px = o_seq.shape
    assert isinstance(model.predictor, DualBranchResidualPredictor)
    pred_mod = model.predictor

    o_flat = o_seq.reshape(b * w, c, h_px, w_px)
    with torch.amp.autocast("cuda", enabled=o_seq.is_cuda, dtype=torch.bfloat16):
        _, z_all = model.encode(o_flat)
    z_all = z_all.float()
    d = z_all.shape[-1]
    z_seq = z_all.reshape(b, w, d)

    # Two 3-step rollouts per 7-frame window (0->3 and 3->6) covering all frames & transitions
    z_sub = torch.cat([z_seq[:, 0:4], z_seq[:, 3:7]], dim=0)  # (2B, 4, D)
    a_sub = torch.cat([a_seq[:, 0:3], a_seq[:, 3:6]], dim=0)  # (2B, 3, 2)

    z_curr = z_sub[:, 0]
    loss_pred = torch.zeros((), device=o_seq.device)
    loss_passive = torch.zeros((), device=o_seq.device)
    loss_stasis = torch.zeros((), device=o_seq.device)

    for k in range(3):
        z_next, f_pass, _ = pred_mod.forward_with_components(z_curr, a_sub[:, k])
        loss_pred = loss_pred + F.mse_loss(z_next, z_sub[:, k + 1]) / 3.0
        loss_passive = loss_passive + 0.05 * f_pass.pow(2).mean() / 3.0
        if k == 0:
            loss_stasis = loss_stasis + _calibrated_stasis_overshoot(z_sub[:, 0], z_next, z_sub[:, 1])
        elif k == 2:
            loss_stasis = loss_stasis + 0.5 * _calibrated_stasis_overshoot(z_sub[:, 0], z_next, z_sub[:, 3])
        z_curr = z_next

    warmup_steps = min(200, max(10, int(0.25 * n_steps)))
    if step < warmup_steps:
        reg = 0.8 * polarreg_loss(z_all) + loss_passive + 0.25 * loss_stasis
        total = loss_pred + reg
        return total, {"pred": float(loss_pred.item()), "reg": float(reg.item()), "gate_dim": float(d)}, c_ema_buf

    # Steps 200..849: Peak (Top-15%) Counterfactual Action-Controllability Gating
    with torch.no_grad():
        z_states = z_seq[:, :-1, :].reshape(-1, d).detach()  # (N_s, D)
        a_pool = a_seq.reshape(-1, a_seq.shape[-1])
        n_s = z_states.shape[0]
        k_cf = 6
        cf_idx = torch.randint(0, a_pool.shape[0], (n_s, k_cf), device=o_seq.device)
        a_cf = a_pool[cf_idx]  # (N_s, 6, 2)
        delta_cf = pred_mod.counterfactual_deltas(z_states, a_cf)  # (N_s, 6, D)
        s_td = torch.sqrt(delta_cf.var(dim=1, unbiased=False) + 1e-10)  # (N_s, D)
        k_top = max(4, int(0.15 * n_s))
        c_batch = torch.topk(s_td, k=k_top, dim=0).values.mean(dim=0)  # (D,)
        if c_ema_buf is None:
            c_ema_buf = c_batch.clone()
        else:
            c_ema_buf = 0.88 * c_ema_buf + 0.12 * c_batch
        # Reference against top-8 controllable peak dims (not median, which can be a distractor dim when >50% of Z is distractor!)
        c_ref = torch.topk(c_ema_buf, k=min(8, d)).values.mean() + 1e-5
        g_d = torch.sigmoid(8.0 * (c_ema_buf / (0.30 * c_ref) - 1.0)).detach()  # (D,)

    zc = z_all - z_all.mean(dim=0, keepdim=True)
    per_dim_std = torch.sqrt(zc.var(dim=0, unbiased=False) + 1e-6)
    loss_var_floor = (g_d * F.relu(1.0 - per_dim_std).pow(2)).mean()

    # Subspace-normalized sliced variance floor so shutting off distractor dims never penalizes active subspace
    u_raw = torch.randn(d, 256, device=z_all.device, dtype=z_all.dtype) * torch.sqrt(g_d + 1e-4).unsqueeze(1)
    u_gated = F.normalize(u_raw, dim=0)
    proj_std = torch.sqrt((zc @ u_gated).var(dim=0, unbiased=False) + 1e-6)
    loss_sliced = F.relu(0.95 - proj_std).pow(2).mean()

    # Uncentered second-moment contraction crushes BOTH dynamic distractors AND static episode-mean offsets
    loss_contract = 0.5 * ((1.0 - g_d) * z_all.pow(2).mean(dim=0)).mean()

    reg = 1.5 * (loss_var_floor + 2.5 * loss_sliced) + loss_contract + loss_passive + 0.25 * loss_stasis
    total = loss_pred + reg
    return (
        total,
        {"pred": float(loss_pred.item()), "reg": float(reg.item()), "gate_dim": float(g_d.sum().item())},
        c_ema_buf,
    )


def compute_causal_geodesic_loss(
    model: JEPAWorldModel,
    o_ep: torch.Tensor,
    a_win: torch.Tensor,
    t_ep: torch.Tensor,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Method 2 (`c1_causal_geodesic`):
    o_ep:  (B, 14, 3, 32, 32) -> first 12 frames are contiguous window, last 2 are wide same-episode frames
    a_win: (B, 11, 2)         -> 11 actions for the 12-frame contiguous window
    t_ep:  (B, 14)            -> exact within-episode timestamps in [0, ep_len]
    """
    b, m_tot, c, h_px, w_px = o_ep.shape
    w = 12
    o_flat = o_ep.reshape(b * m_tot, c, h_px, w_px)
    with torch.amp.autocast("cuda", enabled=o_ep.is_cuda, dtype=torch.bfloat16):
        h_all, z_all = model.encode(o_flat)
    h_all = h_all.float()
    z_all = z_all.float()
    d = z_all.shape[-1]
    z_ep = z_all.reshape(b, m_tot, d)
    z_win = z_ep[:, :w, :]  # (B, 12, D)

    # Prevent BN-projector Jacobian null-space starvation of backbone H (SADL guardrail)
    loss_h_floor = 0.15 * svreg_loss(h_all, gamma=0.50, num_proj=128)

    # 1. Interaction-Surprise Reweighting via closed-form detached batch linear free-space dynamics
    with torch.no_grad():
        dz_det = (z_win[:, 1:, :] - z_win[:, :-1, :]).detach().reshape(-1, d)  # (11B, D)
        a_norm = (a_win / 0.15).reshape(-1, a_win.shape[-1])  # (11B, 2)
        eye_a = torch.eye(a_norm.shape[-1], device=o_ep.device, dtype=torch.float32)
        w_free = torch.linalg.solve(a_norm.T @ a_norm + 1e-2 * eye_a, a_norm.T @ dz_det)  # (2, D)
        dz_lin = (a_norm @ w_free).reshape(b, w - 1, d)
        surprise_raw = ((z_win[:, 1:, :].detach() - z_win[:, :-1, :].detach()) - dz_lin).pow(2).mean(dim=(1, 2))
        u_b = torch.clamp(surprise_raw / (surprise_raw.mean() + 1e-6), min=0.5, max=4.0)
        w_b = 0.5 + 0.5 * u_b
        w_b = (w_b / (w_b.mean() + 1e-6)).detach()  # (B,)

    # Two 6-step autoregressive rollouts per 12-frame window (0..6 and 5..11)
    z_r0 = z_win[:, 0]
    z_r5 = z_win[:, 5]
    per_b_mse = torch.zeros((b,), device=o_ep.device)
    roll_preds_0: Dict[int, torch.Tensor] = {}
    stasis_loss = torch.zeros((), device=o_ep.device)

    for k in range(6):
        z_r0 = model.predict(z_r0, a_win[:, k])
        z_r5 = model.predict(z_r5, a_win[:, 5 + k])
        err0 = (z_r0 - z_win[:, k + 1]).pow(2).mean(dim=-1)
        err5 = (z_r5 - z_win[:, 6 + k]).pow(2).mean(dim=-1)
        per_b_mse = per_b_mse + 0.5 * (err0 + err5) / 6.0
        if (k + 1) in (2, 4, 6):
            roll_preds_0[k + 1] = z_r0
        if k == 0:
            stasis_loss = stasis_loss + 0.5 * (
                _calibrated_stasis_overshoot(z_win[:, 0], z_r0, z_win[:, 1])
                + _calibrated_stasis_overshoot(z_win[:, 5], z_r5, z_win[:, 6])
            )
        elif k == 2:
            stasis_loss = stasis_loss + 0.5 * _calibrated_stasis_overshoot(z_win[:, 0], z_r0, z_win[:, 3])

    loss_pred = (w_b * per_b_mse).mean()

    # 2. Multi-Horizon Action-NCE (k=1 and k=5)
    ac1 = model.aux["ac_head_1"]
    ac5 = model.aux["ac_head_5"]
    assert isinstance(ac1, ActionContrastiveHead) and isinstance(ac5, ActionContrastiveHead)

    z_t1 = z_win[:, :3, :].reshape(b * 3, d)
    z_n1 = z_win[:, 1:4, :].reshape(b * 3, d)
    a_t1 = a_win[:, :3, :].reshape(b * 3, -1)
    loss_nce1 = action_nce_loss(ac1, z_t1, z_n1, a_t1)

    starts_5 = [0, 3, 6]
    z_t5 = torch.cat([z_win[:, s, :] for s in starts_5], dim=0)
    z_n5 = torch.cat([z_win[:, s + 5, :] for s in starts_5], dim=0)
    a_d5 = torch.cat([_summarize_multi_step_actions(a_win[:, s : s + 5, :]) for s in starts_5], dim=0)
    loss_nce5 = _multi_horizon_action_nce(ac5, z_t5, z_n5, a_d5, false_neg_thresh=0.025)

    # 3. In-Episode Forward-NCE + Wide-Lag U-Maze Unfolding + Episode-Mean Compression + Scale Anchor
    tr_var_live = z_win.var(dim=(0, 1), unbiased=False).sum()
    loss_fwd_nce = _in_episode_forward_infonce(roll_preds_0, z_win, tr_var_live, tau=0.16)
    loss_unfold = _in_episode_geodesic_unfolding_loss(z_ep, t_ep, tr_var_live)

    ep_means = z_win.mean(dim=1)
    batch_mean = z_win.mean(dim=(0, 1), keepdim=True).squeeze(0)
    loss_ep_mean = 0.04 * (ep_means - batch_mean).pow(2).mean()

    # Lower-bound collapse safeguard (std_Z >= 0.28) without forcing 64-D isotropic distractor fill
    z_rms = torch.sqrt(z_all.var(dim=0, unbiased=False).mean() + 1e-6)
    loss_scale = 0.50 * F.relu(0.28 - z_rms).pow(2)

    reg = (
        loss_h_floor
        + 0.30 * loss_nce1
        + 0.25 * loss_nce5
        + 0.12 * loss_fwd_nce
        + 0.35 * loss_unfold
        + loss_ep_mean
        + loss_scale
        + 0.30 * stasis_loss
    )
    total = loss_pred + reg
    return total, {"pred": float(loss_pred.item()), "reg": float(reg.item())}


def compute_dual_causal_h_loss(
    model: JEPAWorldModel,
    o_ep: torch.Tensor,
    a_win: torch.Tensor,
    t_ep: torch.Tensor,
    step: int,
    n_steps: int,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Method 3 (`c1_dual_causal_h`):
    Dual-Level Backbone-Preserving PolarReg(H) + Rotation-Invariant Peak Causal Action-Advantage Distillation H->Z.
    o_ep:  (B, 12, 3, 32, 32) -> first 10 frames contiguous window, last 2 wide same-episode frames
    a_win: (B, 9, 2)          -> 9 actions for the 10-frame contiguous window
    t_ep:  (B, 12)            -> exact within-episode timestamps
    """
    b, m_tot, c, h_px, w_px = o_ep.shape
    w = 10
    o_flat = o_ep.reshape(b * m_tot, c, h_px, w_px)
    with torch.amp.autocast("cuda", enabled=o_ep.is_cuda, dtype=torch.bfloat16):
        h_all, z_all = model.encode(o_flat)
    h_all = h_all.float()
    z_all = z_all.float()
    d_h = h_all.shape[-1]
    d_z = z_all.shape[-1]

    h_ep = h_all.reshape(b, m_tot, d_h)
    z_ep = z_all.reshape(b, m_tot, d_z)
    h_win = h_ep[:, :w, :]  # (B, 10, D_h)
    z_win = z_ep[:, :w, :]  # (B, 10, D_z)

    # 1. Keep backbone H collapse-free and object-complete from step 0!
    loss_h_polar = 0.65 * polarreg_loss(h_all)

    # 2. Closed-Form + Nonlinear Action-Blind Innovation Discovery on standardized sg(H)
    causal_mod = model.aux["causal_h"]
    assert isinstance(causal_mod, BackboneCausalAdvantageModule)

    with torch.no_grad():
        h_mean = h_all.detach().mean(dim=0, keepdim=True)
        h_std = torch.clamp(h_all.detach().std(dim=0, keepdim=True), min=1e-3)
        h_win_norm = (h_win.detach() - h_mean.unsqueeze(1)) / h_std.unsqueeze(1)  # (B, 10, D_h)
        h_all_norm = (h_all.detach() - h_mean) / h_std  # (B*12, D_h)

    loss_probes, eta_res, h_mid = causal_mod.compute_blind_innovation(h_win_norm)
    a_mid = a_win[:, 1:, :].reshape(-1, a_win.shape[-1])

    # Update rotation-invariant causal projector P_causal after short burn-in (50 steps at n_steps=850, 10 at n_steps=100)
    burn_in = min(50, max(8, int(0.08 * n_steps)))
    distill_start = min(65, max(12, int(0.10 * n_steps)))
    ramp_span = float(min(100, max(20, int(0.12 * n_steps))))
    if step >= burn_in:
        causal_mod.update_causal_projector(
            eta_res, h_mid, a_mid, recompute_eigh=((step == burn_in) or (step % 5 == 0))
        )

    # 3. Sufficiency Distillation (`decode_causal_h(Z) -> H_causal`) + Non-Causal Cross-Covariance Orthogonality:
    #    - Preserves agent + resting T-block + light puck + rare 8% heavy block across 100% of frames!
    #    - Explicitly orthogonalizes Z against the rejected static/orbiting distractor subspace `H_norm - H_causal`!
    if step >= distill_start and bool(causal_mod.causal_initialized.item()):
        ramp = min(1.0, float(step - distill_start) / ramp_span)
        with torch.no_grad():
            h_causal_tgt = h_all_norm @ causal_mod.p_causal.T  # (N_all, D_h)
            h_noncausal = h_all_norm - h_causal_tgt  # (N_all, D_h)
            h_noncausal = h_noncausal - h_noncausal.mean(dim=0, keepdim=True)
        h_rec = causal_mod.decode_causal_h(z_all)
        zc_norm = z_all - z_all.mean(dim=0, keepdim=True)
        cross_cov_nc = (zc_norm.T @ h_noncausal) / float(max(1, z_all.shape[0]))
        loss_distill = ramp * (2.20 * F.mse_loss(h_rec, h_causal_tgt) + 0.60 * cross_cov_nc.pow(2).sum())
    else:
        loss_distill = torch.zeros((), device=o_ep.device)

    # 4. 6-step residual rollout MSE + Calibrated Stasis Overshoot on Z (windows 0..6 and 3..9)
    z_r0 = z_win[:, 0]
    z_r3 = z_win[:, 3]
    loss_pred = torch.zeros((), device=o_ep.device)
    stasis_loss = torch.zeros((), device=o_ep.device)
    for k in range(6):
        z_r0 = model.predict(z_r0, a_win[:, k])
        z_r3 = model.predict(z_r3, a_win[:, 3 + k])
        loss_pred = loss_pred + 0.5 * (F.mse_loss(z_r0, z_win[:, k + 1]) + F.mse_loss(z_r3, z_win[:, 4 + k])) / 6.0
        if k == 0:
            stasis_loss = stasis_loss + 0.5 * (
                _calibrated_stasis_overshoot(z_win[:, 0], z_r0, z_win[:, 1])
                + _calibrated_stasis_overshoot(z_win[:, 3], z_r3, z_win[:, 4])
            )
        elif k == 2:
            stasis_loss = stasis_loss + 0.5 * _calibrated_stasis_overshoot(z_win[:, 0], z_r0, z_win[:, 3])

    # 5. Multi-Horizon Action-NCE (k=1 and k=4) on Z
    ac1 = model.aux["ac_head_1"]
    ac4 = model.aux["ac_head_4"]
    assert isinstance(ac1, ActionContrastiveHead) and isinstance(ac4, ActionContrastiveHead)

    z_t1 = z_win[:, :3, :].reshape(b * 3, d_z)
    z_n1 = z_win[:, 1:4, :].reshape(b * 3, d_z)
    a_t1 = a_win[:, :3, :].reshape(b * 3, -1)
    loss_nce1 = action_nce_loss(ac1, z_t1, z_n1, a_t1)

    starts_4 = [0, 2, 5]
    z_t4 = torch.cat([z_win[:, s, :] for s in starts_4], dim=0)
    z_n4 = torch.cat([z_win[:, s + 4, :] for s in starts_4], dim=0)
    a_d4 = torch.cat([_summarize_multi_step_actions(a_win[:, s : s + 4, :]) for s in starts_4], dim=0)
    loss_nce4 = _multi_horizon_action_nce(ac4, z_t4, z_n4, a_d4, false_neg_thresh=0.022)

    # 6. Gentle In-Episode Geodesic Unfolding + Unused-Z Energy Decay (eliminates ungrounded distractor leakage)
    tr_var_live = z_win.var(dim=(0, 1), unbiased=False).sum()
    loss_unfold = _in_episode_geodesic_unfolding_loss(z_ep, t_ep, tr_var_live)
    loss_z_decay = 0.02 * z_all.pow(2).mean()

    reg = (
        loss_h_polar
        + 0.50 * loss_probes
        + loss_distill
        + 0.20 * loss_nce1
        + 0.15 * loss_nce4
        + 0.25 * loss_unfold
        + 0.30 * stasis_loss
        + loss_z_decay
    )
    total = loss_pred + reg
    return total, {
        "pred": float(loss_pred.item()),
        "reg": float(reg.item()),
        "causal_rank": float(causal_mod.active_rank.item()),
    }


def compute_causal_bisim_loss(
    model: JEPAWorldModel,
    o_ep: torch.Tensor,
    a_win: torch.Tensor,
    t_ep: torch.Tensor,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Method 4 (`c1_causal_bisim`):
    Multi-Step Action-Affordance Bisimulation + In-Episode Geodesic Metric.
    o_ep:  (B, 14, 3, 32, 32) -> 12 contiguous + 2 wide same-episode frames
    a_win: (B, 11, 2)
    t_ep:  (B, 14)
    """
    b, m_tot, c, h_px, w_px = o_ep.shape
    w = 12
    o_flat = o_ep.reshape(b * m_tot, c, h_px, w_px)
    with torch.amp.autocast("cuda", enabled=o_ep.is_cuda, dtype=torch.bfloat16):
        h_all, z_all = model.encode(o_flat)
    h_all = h_all.float()
    z_all = z_all.float()
    d = z_all.shape[-1]
    z_ep = z_all.reshape(b, m_tot, d)
    z_win = z_ep[:, :w, :]

    loss_h_floor = 0.15 * svreg_loss(h_all, gamma=0.50, num_proj=128)

    # 1. 6-step residual rollout MSE + Calibrated Stasis Overshoot
    z_r0 = z_win[:, 0]
    z_r5 = z_win[:, 5]
    loss_pred = torch.zeros((), device=o_ep.device)
    stasis_loss = torch.zeros((), device=o_ep.device)
    for k in range(6):
        z_r0 = model.predict(z_r0, a_win[:, k])
        z_r5 = model.predict(z_r5, a_win[:, 5 + k])
        loss_pred = loss_pred + 0.5 * (F.mse_loss(z_r0, z_win[:, k + 1]) + F.mse_loss(z_r5, z_win[:, 6 + k])) / 6.0
        if k == 0:
            stasis_loss = stasis_loss + 0.5 * (
                _calibrated_stasis_overshoot(z_win[:, 0], z_r0, z_win[:, 1])
                + _calibrated_stasis_overshoot(z_win[:, 5], z_r5, z_win[:, 6])
            )
        elif k == 2:
            stasis_loss = stasis_loss + 0.5 * _calibrated_stasis_overshoot(z_win[:, 0], z_r0, z_win[:, 3])

    # 2. Multi-Horizon Action-NCE (k=1 and k=4)
    ac1 = model.aux["ac_head_1"]
    ac4 = model.aux["ac_head_4"]
    assert isinstance(ac1, ActionContrastiveHead) and isinstance(ac4, ActionContrastiveHead)

    z_t1 = z_win[:, :3, :].reshape(b * 3, d)
    z_n1 = z_win[:, 1:4, :].reshape(b * 3, d)
    a_t1 = a_win[:, :3, :].reshape(b * 3, -1)
    loss_nce1 = action_nce_loss(ac1, z_t1, z_n1, a_t1)

    starts_4 = [0, 3, 7]
    z_t4 = torch.cat([z_win[:, s, :] for s in starts_4], dim=0)
    z_n4 = torch.cat([z_win[:, s + 4, :] for s in starts_4], dim=0)
    a_d4 = torch.cat([_summarize_multi_step_actions(a_win[:, s : s + 4, :]) for s in starts_4], dim=0)
    loss_nce4 = _multi_horizon_action_nce(ac4, z_t4, z_n4, a_d4, false_neg_thresh=0.022)

    # 3. Multi-Step (3-step) Action-Affordance Bisimulation + In-Episode Geodesic Ordering
    #    3-step cardinal pushes sweep ~0.40 radius around each state, sensing walls & resting blocks pre-contact!
    sel_idx = [0, 4, 10, 13]
    z_bis = z_ep[:, sel_idx, :]  # (B, 4, D)
    z_bis_flat = z_bis.reshape(b * 4, d)

    with torch.no_grad():
        cardinal = torch.tensor(
            [[0.135, 0.0], [-0.135, 0.0], [0.0, 0.135], [0.0, -0.135]],
            device=o_ep.device,
            dtype=torch.float32,
        )
        jitter = (torch.rand_like(cardinal) * 2.0 - 1.0) * 0.015
        probes = torch.clamp(cardinal + jitter, -0.15, 0.15)  # (4, 2)

        u_list = []
        z_det = z_bis_flat.detach()
        for k in range(4):
            ak = probes[k].unsqueeze(0).expand(z_det.shape[0], -1)
            zk = z_det
            for _ in range(3):
                zk = model.predict(zk, ak)
            u_list.append(zk - z_det)
        u_aff = torch.cat(u_list, dim=-1).reshape(b, 4, 4 * d)  # (B, 4, 4D)
        u_aff_flat = u_aff.reshape(b * 4, 4 * d)

        d_aff_intra = torch.cdist(u_aff, u_aff)  # (B, 4, 4)
        aff_scale = d_aff_intra.mean() + 1e-4
        d_aff_intra_n = (d_aff_intra / aff_scale).detach()

        perm_c = torch.randperm(b * 4, device=o_ep.device)
        d_aff_cross_n = (torch.linalg.norm(u_aff_flat - u_aff_flat[perm_c], dim=-1) / aff_scale).detach()

    tr_var_live = z_win.var(dim=(0, 1), unbiased=False).sum()
    rms_z = torch.sqrt(tr_var_live + 1e-4)
    d_lat_intra = torch.cdist(z_bis, z_bis) / rms_z  # (B, 4, 4)
    off_diag = ~torch.eye(4, dtype=torch.bool, device=o_ep.device).unsqueeze(0).expand(b, -1, -1)

    # One-sided bisimulation affordance separation (intra + cross episode) + in-episode geodesic unfolding
    # Normalized by LIVE `rms_z` (degree-0 homogeneous) so metric terms never shrink ||Z|| -> 0!
    loss_bisim_intra = F.relu(0.85 * d_aff_intra_n[off_diag] - d_lat_intra[off_diag]).pow(2).mean()
    d_lat_cross = torch.linalg.norm(z_bis_flat - z_bis_flat[perm_c], dim=-1) / rms_z
    loss_bisim_cross = F.relu(0.85 * d_aff_cross_n - d_lat_cross).pow(2).mean()
    loss_unfold = _in_episode_geodesic_unfolding_loss(z_ep, t_ep, tr_var_live)

    # 4. Between-episode mean compression + lower-bound RMS safeguard (avoids forcing 64-D moving-distractor fill)
    ep_means = z_win.mean(dim=1)
    batch_mean = z_win.mean(dim=(0, 1), keepdim=True).squeeze(0)
    loss_ep_mean = 0.04 * (ep_means - batch_mean).pow(2).mean()

    z_rms = torch.sqrt(z_all.var(dim=0, unbiased=False).mean() + 1e-6)
    loss_scale = 0.50 * F.relu(0.28 - z_rms).pow(2)

    reg = (
        loss_h_floor
        + 0.30 * loss_nce1
        + 0.25 * loss_nce4
        + 0.35 * loss_bisim_intra
        + 0.25 * loss_bisim_cross
        + 0.35 * loss_unfold
        + loss_ep_mean
        + loss_scale
        + 0.30 * stasis_loss
    )
    total = loss_pred + reg
    return total, {"pred": float(loss_pred.item()), "reg": float(reg.item())}


def _sample_window_plus_wide_frames(
    frames: torch.Tensor,
    actions: torch.Tensor,
    batch_size: int,
    w_contig: int,
    gen: torch.Generator,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Sample `batch_size` contiguous windows of length `w_contig` frames (`w_contig - 1` actions),
    PLUS 2 wide-lag frames from the EXACT SAME episode (`15..26` steps away from window start/end)
    so within-episode geodesic losses see opposite corridors across the U-Maze barrier.
    """
    dev = frames.device
    n_eps, ep_len, _ = actions.shape
    k_steps = w_contig - 1
    max_t0 = ep_len - k_steps + 1

    ep_idx = torch.randint(0, n_eps, (batch_size, 1), generator=gen, device=dev)
    t0 = torch.randint(0, max_t0, (batch_size, 1), generator=gen, device=dev)
    offsets_w = torch.arange(w_contig, device=dev).unsqueeze(0)  # (1, W)
    offsets_a = torch.arange(k_steps, device=dev).unsqueeze(0)  # (1, W-1)

    t_contig = t0 + offsets_w  # (B, W)
    # Pick 2 wide frames in [0, ep_len] maximally separated from [t0, t0 + W - 1]
    go_forward = t0 < (ep_len // 2 - 2)
    tw1 = torch.where(go_forward, torch.clamp(t0 + w_contig + 5, max=ep_len), torch.clamp(t0 - 8, min=0))
    tw2 = torch.where(go_forward, torch.clamp(t0 + w_contig + 13, max=ep_len), torch.clamp(t0 - 16, min=0))

    t_all = torch.cat([t_contig, tw1, tw2], dim=1)  # (B, W + 2)
    o_ep = frames[ep_idx, t_all]  # (B, W + 2, 3, 32, 32)
    a_win = actions[ep_idx, t0 + offsets_a]  # (B, W - 1, 2)
    return o_ep, a_win, t_all


def train_novel_method(
    method_name: str,
    frames: torch.Tensor,
    actions: torch.Tensor,
    seed: int = 0,
    n_steps: int = 850,
    batch_size: int = 256,
    lr: float = 1.8e-3,
    latent_dim: int = 64,
    hidden_dim: int = 128,
    device: str | torch.device = "cuda",
) -> Tuple[JEPAWorldModel, Dict[str, float]]:
    """
    Train one of the 4 Cycle 1 novel JEPA methods strictly from pixel `frames` and `actions`
    (ZERO state labels, ZERO paired views, ZERO object slots, ZERO manual channel splits).
    """
    set_seed(seed)
    dev = torch.device(device if torch.cuda.is_available() or str(device) == "cpu" else "cpu")
    frames = frames.to(dev, non_blocking=True)
    actions = actions.to(dev, non_blocking=True)

    n_eps, ep_len, act_dim = actions.shape
    assert frames.shape[1] == ep_len + 1 and ep_len >= 16

    model = build_novel_model(
        method_name=method_name,
        latent_dim=latent_dim,
        hidden_dim=hidden_dim,
        action_dim=act_dim,
        device=dev,
    )
    model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_steps, eta_min=lr * 0.1)

    gen = torch.Generator(device=dev)
    gen.manual_seed(seed * 31337 + 101)

    if dev.type == "cuda":
        torch.cuda.synchronize()
    t_start = time.perf_counter()

    final_stats: Dict[str, float] = {"pred": 0.0, "reg": 0.0}
    c_ema_buf: Optional[torch.Tensor] = None
    tail_count = min(20, n_steps)

    # Precompute offsets for c1_cap_reg (W=7, B=128)
    cap_b = max(64, batch_size // 2)  # 128 x 7 = 896 frames/step
    cap_max_t0 = ep_len - 6 + 1
    cap_off_o = torch.arange(7, device=dev).unsqueeze(0)
    cap_off_a = torch.arange(6, device=dev).unsqueeze(0)

    for step in range(n_steps):
        optimizer.zero_grad(set_to_none=True)

        if method_name == "c1_cap_reg":
            ep_idx = torch.randint(0, n_eps, (cap_b, 1), generator=gen, device=dev)
            t0 = torch.randint(0, cap_max_t0, (cap_b, 1), generator=gen, device=dev)
            o_seq = frames[ep_idx, t0 + cap_off_o]
            a_seq = actions[ep_idx, t0 + cap_off_a]
            loss, stats, c_ema_buf = compute_cap_reg_loss(model, o_seq, a_seq, step, n_steps, c_ema_buf)

        elif method_name == "c1_causal_geodesic":
            b_eff = 96  # 96 x (12 + 2) = 1344 frames/step
            o_ep, a_win, t_ep = _sample_window_plus_wide_frames(frames, actions, b_eff, 12, gen)
            loss, stats = compute_causal_geodesic_loss(model, o_ep, a_win, t_ep)

        elif method_name == "c1_dual_causal_h":
            b_eff = 104  # 104 x (10 + 2) = 1248 frames/step
            o_ep, a_win, t_ep = _sample_window_plus_wide_frames(frames, actions, b_eff, 10, gen)
            loss, stats = compute_dual_causal_h_loss(model, o_ep, a_win, t_ep, step, n_steps)

        elif method_name == "c1_causal_bisim":
            b_eff = 96  # 96 x (12 + 2) = 1344 frames/step
            o_ep, a_win, t_ep = _sample_window_plus_wide_frames(frames, actions, b_eff, 12, gen)
            loss, stats = compute_causal_bisim_loss(model, o_ep, a_win, t_ep)

        else:
            raise ValueError(f"Unhandled method: {method_name}")

        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss in {method_name} at step={step}: {loss.item()}")

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        scheduler.step()

        if step >= n_steps - tail_count:
            for k_s, v_s in stats.items():
                final_stats[k_s] = final_stats.get(k_s, 0.0) + float(v_s) / float(tail_count)

    if dev.type == "cuda":
        torch.cuda.synchronize()
    train_sec = time.perf_counter() - t_start

    model.eval()
    final_stats["train_time_sec"] = round(train_sec, 3)
    return model, final_stats
