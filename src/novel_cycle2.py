"""
Cycle 2 Unified Method: `WCS-JEPA` (Whitened Causal-Subspace Wiener Distillation + Dual-Branch CAP-Reg).

Implements Hydrogen 5's audited Whitened Causal-Innovation Subspace Identifiability Theorem
(`research/h5_whitened_causal_theorem_audit.md` Part D) and unifies Cycle 1's two complementary breakthroughs:
  - Stage 1 (`WhitenedCausalDiscovery`):
      1A. Training-only visual discovery encoder `E_disc` (`PolarReg(H_disc)` + multi-step rollout + `k=1,3` Action-NCE,
          ZERO deletion gradients, discarded before evaluation/MPC -> zero extra test-time parameters!).
      1B. Reduced-Rank ZCA/PCA Whitening onto `range(Sigma_H)` (`lambda > 0.003 * lambda_max`) so `Cov(H_wh) == I_{d_eff}`
          without Tikhonov orthogonality leakage (`col(A_wh) _|_ col(B_wh)`).
      1C. Multi-horizon (`k in {1, 3}`) second-order autonomous-drift cancellation + cross-fitted nonlinear contact MLP
          with single-model uniform action counterfactuals (`Delta_causal(t) = M_act(h_wh, a_t) - E_{a'}[M_act(h_wh, a')]`),
          Mahalanobis kurtosis/leverage SNR boosting (`w_t`), cross-fitted Action-Permutation + Split-Half Disagreement
          null covariance `Sigma_null`, and Generalized-SNR Empirical Wiener Subspace Shrinkage yielding equalized
          controllable targets `Y_ctrl` and raw-energy-weighted non-causal complement `Y_nc`.
  - Stage 2 (Main `ConvEncoder` `E_theta` + `DualBranchResidualPredictor`, 100% parameter-matched to Cycle 0):
      1. `c2_wcs_cap` (`WCS-CAP`): Nonlinear residual sufficiency head `MLP_rec(Z) -> Y_ctrl` + Non-Causal Correlation
         Orthogonality `||Corr(Z, Y_nc)||_F^2` + `DualBranchResidualPredictor` + Stasis Overshoot + `SVReg(Z)` + `k=1` Action-NCE.
      2. `c2_wcs_geo` (`WCS-Geo`): `WCS-CAP` + Unsupervised Controllable Metric Leverage Correlation (`SCALE`-style Pearson
         distance correlation against `||y_ctrl_i - y_ctrl_j||_2`, ZERO state labels!) + Live-Normalized Same-Episode
         Wide-Lag Geodesic Unfolding + `k=1, 4` Multi-Horizon Action-NCE.
      3. `c2_wcs_inv` (`WCS-Inv`): `WCS-Geo` + Direct Backbone Non-Causal Orthogonality `||Corr(H_theta, Y_nc)||_F^2` +
         domain-agnostic smooth linear spatial illumination/color-ramp invariance (`o_t + a*x + b*y + c -> Y_ctrl(o_t)`).
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from baselines import action_nce_loss, polarreg_loss, svreg_loss
from envs import BaseVisualEnv, MultiObjectEnv, PointMazeEnv, PushTEnv, set_seed
from eval_mpc import encode_dataset_batched, fit_eval_ridge_r2
from models import (
    ActionContrastiveHead,
    ConvEncoder,
    GatedResidualPredictor,
    JEPAWorldModel,
    StandardPredictor,
)
from novel_cycle1 import (
    DualBranchResidualPredictor,
    _calibrated_stasis_overshoot,
    _in_episode_geodesic_unfolding_loss,
    _multi_horizon_action_nce,
    _sample_window_plus_wide_frames,
    _summarize_multi_step_actions,
)

CYCLE2_METHOD_NAMES: List[str] = [
    "c2_wcs_cap",
    "c2_wcs_geo",
    "c2_wcs_inv",
]


@dataclass
class Stage1CausalCache:
    """Precomputed Stage-1 Whitened Empirical-Wiener targets on the training dataset (`E_disc` discarded!)."""

    y_ctrl: torch.Tensor  # (N_eps, T + 1, r_active) float32 on GPU
    y_nc: torch.Tensor  # (N_eps, T + 1, k_nc) float32 exact orthonormal non-causal complement on GPU (0-dim if clean!)
    r_active: int
    k_nc: int
    d_eff: int
    stage1_sec: float
    diagnostics: Dict[str, float]


class SpatialMomentDiscoveryBackbone(nn.Module):
    """
    Training-only Stage-1 Unsupervised Gaussian-Keypoint Discovery Backbone (100% discarded before Stage 2!):
    Hydrogen 5 Part B.2 proved that exact whitened orthogonality (`col(A_wh) _|_ col(B_wh)`) requires a
    globally affine representation `h_t ≈ mu_0 + A s_ctrl + B s_exog` rather than curved 2x2-pooled conv
    harmonics. Using V1 Divisive Local Contrast Normalization (`x_LCN`, which gives dim/muted resting objects
    like the amber T-block and heavy block equal ~O(1) boundary contrast to bright neon agents/orbs while
    canceling smooth background gradients) paired with a training-only Differentiable Gaussian-Splat Keypoint
    bottleneck + within-frame keypoint spatial repulsion + Action-NCE, dedicated channels place explicit 2D
    centroids `(E_x, E_y)` linearly on EVERY visual object in the scene — with ZERO state labels, ZERO paired
    views, and ZERO extra test-time parameters!
    """

    def __init__(self, n_maps: int = 32, proj_dim: int = 64):
        super().__init__()
        self.n_maps = n_maps
        self.feat_dim = n_maps * 5  # [E_x, E_y, app_0, app_1, app_2] -> 160-D bounded [-1, 1] affine chart

        # 32x32 (in_ch=6: RGB + V1 Divisive Local Contrast x_LCN) -> 16x16 keypoint heatmaps + 3-ch appearance
        self.stem = nn.Sequential(
            nn.Conv2d(6, 48, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(8, 48),
            nn.SiLU(inplace=True),
            nn.Conv2d(48, 64, kernel_size=4, stride=2, padding=1),  # (B, 64, 16, 16)
            nn.GroupNorm(8, 64),
            nn.SiLU(inplace=True),
        )
        self.kp_head = nn.Conv2d(64, n_maps, kernel_size=3, stride=1, padding=1)
        self.app_head = nn.Conv2d(64, 3, kernel_size=1, stride=1, padding=0)
        self.log_temp = nn.Parameter(torch.full((1, n_maps, 1), 2.0))

        coords16 = torch.linspace(-1.0 + 1.0 / 16.0, 1.0 - 1.0 / 16.0, 16)
        gy, gx = torch.meshgrid(coords16, coords16, indexing="ij")
        self.register_buffer("grid_x", gx.reshape(1, 1, 256))
        self.register_buffer("grid_y", (-gy).reshape(1, 1, 256))

        # Training-only Gaussian-Splat decoder (`(E_x, E_y, app)` -> 16x16 Gaussian blobs -> 32x32 `x_LCN` + RGB):
        # Architecturally forces `(E_x, E_y)` to be exact affine 2D coordinates of every object in the scene!
        self.splat_dec = nn.Sequential(
            nn.Conv2d(n_maps * 4, 48, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(8, 48),
            nn.SiLU(inplace=True),
            nn.ConvTranspose2d(48, 24, kernel_size=4, stride=2, padding=1),  # 32x32
            nn.GroupNorm(6, 24),
            nn.SiLU(inplace=True),
            nn.Conv2d(24, 3, kernel_size=3, stride=1, padding=1),
        )

        # Training-only projector head for Action-NCE discovery grounding
        self.proj_fast = nn.Sequential(
            nn.Linear(self.feat_dim, 128, bias=False),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Linear(128, proj_dim),
        )

    @staticmethod
    def compute_lcn(x: torch.Tensor) -> torch.Tensor:
        """
        V1 Divisive Local Contrast Normalization (`7x7` symmetric box):
        Cancels constant + first-order linear spatial background ramps while equalizing muted vs bright objects!
        """
        mean_l = F.avg_pool2d(x, kernel_size=7, stride=1, padding=3)
        diff = x - mean_l
        std_l = torch.sqrt(F.avg_pool2d(diff.pow(2), kernel_size=7, stride=1, padding=3).mean(dim=1, keepdim=True) + 0.035**2)
        return torch.clamp(diff / std_l, -3.5, 3.5)

    def extract_keypoints_and_splat(
        self, x: torch.Tensor, decode_splat: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        x_lcn = self.compute_lcn(x)
        feat16 = self.stem(torch.cat([x, x_lcn * 0.80], dim=1))  # (B, 64, 16, 16) full RGB + crisp V1 LCN!
        b = feat16.shape[0]
        c = self.n_maps

        kp_logits = self.kp_head(feat16).reshape(b, c, 256)
        temp = torch.exp(torch.clamp(self.log_temp, 0.5, 3.0))
        prob = F.softmax(kp_logits * temp, dim=-1)  # (B, C, 256)

        ex = (prob * self.grid_x).sum(dim=-1)  # (B, C)
        ey = (prob * self.grid_y).sum(dim=-1)  # (B, C)

        app_map = torch.tanh(self.app_head(feat16)).reshape(b, 3, 256)  # (B, 3, 256) in [-1, 1]
        app0 = (prob * app_map[:, 0:1, :]).sum(dim=-1)  # (B, C)
        app1 = (prob * app_map[:, 1:2, :]).sum(dim=-1)  # (B, C)
        app2 = (prob * app_map[:, 2:3, :]).sum(dim=-1)  # (B, C)

        h_moments = torch.cat([ex, ey, app0, app1, app2], dim=-1)  # (B, 160) bounded [-1, 1] affine chart!
        z_fast = self.proj_fast(h_moments)

        splat_rec: Optional[torch.Tensor] = None
        if decode_splat:
            dx = self.grid_x - ex.unsqueeze(-1)  # (B, C, 256)
            dy = self.grid_y - ey.unsqueeze(-1)  # (B, C, 256)
            gauss = torch.exp(-(dx.pow(2) + dy.pow(2)) / (2.0 * (0.095**2)))  # (B, C, 256) crisp 1.5px radius
            splat_in = torch.cat(
                [gauss, gauss * app0.unsqueeze(-1), gauss * app1.unsqueeze(-1), gauss * app2.unsqueeze(-1)], dim=1
            ).reshape(b, c * 4, 16, 16)
            splat_rec = self.splat_dec(splat_in)  # (B, 3, 32, 32)

        return h_moments, z_fast, splat_rec, x_lcn

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h_moments, z_fast, _, _ = self.extract_keypoints_and_splat(x, decode_splat=False)
        return h_moments.float(), z_fast.float()


class ResidualSufficiencyHead(nn.Module):
    """
    Training-only 2-layer GELU MLP + gentle linear skip `Z -> y_ctrl`:
    Lets `Z` retain 100% of `y_ctrl` (agent + resting T-block + light puck + rare 8%-contact heavy block)
    without forcing `Z` to linearly copy high-frequency backbone harmonics, leaving `Z` geometrically free
    to unfold U-Maze geodesics under `DualBranchResidualPredictor` + `SVReg`.
    """

    def __init__(self, latent_dim: int, target_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.lin_skip = nn.Linear(latent_dim, target_dim)
        self.mlp = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, target_dim),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return 0.90 * self.lin_skip(z) + 0.10 * self.mlp(z)


class _ActionContactProbeMLP(nn.Module):
    """Compact 2-layer GELU MLP `M_act(h_wh, a_desc) -> eta_res` capturing localized nonlinear contact physics."""

    def __init__(self, d_in: int, d_act: int, d_out: int, hidden: int = 160):
        super().__init__()
        self.act_fc = nn.Sequential(
            nn.Linear(d_act, 48),
            nn.GELU(),
        )
        self.net = nn.Sequential(
            nn.Linear(d_in + 48, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, d_out),
        )

    def forward(self, h_in: torch.Tensor, a_in: torch.Tensor) -> torch.Tensor:
        ae = self.act_fc(a_in)
        return self.net(torch.cat([h_in, ae], dim=-1))

    @torch.no_grad()
    def counterfactual_innovation(
        self, h_in: torch.Tensor, a_true: torch.Tensor, a_pool: torch.Tensor, k_cf: int = 8
    ) -> torch.Tensor:
        """
        Hydrogen 5 Part B.3 / Part D.2 Single-Model Uniform Action Counterfactual:
            Delta_causal(t) = M_act(h_wh_t, a_t) - (1/K) sum_{m=1}^K M_act(h_wh_t, a'_m)
        Cancels any autonomous state-dependent component identically without two-model mismatch error!
        """
        n = h_in.shape[0]
        pred_true = self.forward(h_in, a_true)  # (N, D)
        idx = torch.randint(0, a_pool.shape[0], (n, k_cf), device=h_in.device)
        a_cf = a_pool[idx].reshape(n * k_cf, -1)
        h_rep = h_in.unsqueeze(1).expand(n, k_cf, -1).reshape(n * k_cf, -1)
        pred_cf = self.forward(h_rep, a_cf).reshape(n, k_cf, -1).mean(dim=1)
        return pred_true - pred_cf


def _train_fast_probe_mlp(
    h_tr: torch.Tensor,
    a_tr: torch.Tensor,
    y_tr: torch.Tensor,
    steps: int = 150,
    batch_size: int = 1024,
    lr: float = 3.0e-3,
    gen: Optional[torch.Generator] = None,
) -> _ActionContactProbeMLP:
    """Train `_ActionContactProbeMLP` on one split of episodes in ~0.12s on RTX 5090."""
    n, d_in = h_tr.shape
    d_act = a_tr.shape[1]
    d_out = y_tr.shape[1]
    probe = _ActionContactProbeMLP(d_in=d_in, d_act=d_act, d_out=d_out, hidden=160).to(h_tr.device)
    probe.train()
    opt = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)

    for _ in range(steps):
        idx = torch.randint(0, n, (min(batch_size, n),), generator=gen, device=h_tr.device)
        opt.zero_grad(set_to_none=True)
        pred = probe(h_tr[idx], a_tr[idx])
        # Weight high-energy contact transitions up gently (1.0 + norm_y) so 8%-contact pushes fit sharply
        with torch.no_grad():
            e_row = y_tr[idx].pow(2).mean(dim=-1)
            w_row = torch.clamp(0.7 + 0.6 * (e_row / (e_row.mean() + 1e-6)), min=0.7, max=4.0)
        loss = (w_row.unsqueeze(-1) * (pred - y_tr[idx]).pow(2)).mean()
        loss.backward()
        opt.step()
        sched.step()

    probe.eval()
    return probe


def _cancel_autonomous_drift_whitened(
    h_wh_full: torch.Tensor,
    h_dyn: torch.Tensor,
    k_horizon: int,
    gen: torch.Generator,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Predict autonomous component of `dh_dyn_k = h_dyn[:, t+k] - h_dyn[:, t]` (`t in 2 .. T - k`)
    from full whitened state history `[h_wh_full[t], dh_wh_{t-1}, dh_wh_{t-2}]` (ZERO actions!)
    via exact closed-form float64 Ridge + 90-step nonlinear residual MLP.
    Returns:
        h_curr_dyn_3d: (N_eps, T_valid, d_dyn)
        eta_res_3d:    (N_eps, T_valid, d_dyn) detached action-driven innovation residuals
    """
    n_eps, t_plus_1, d_full = h_wh_full.shape
    d_dyn = h_dyn.shape[-1]
    t_end = t_plus_1 - k_horizon

    hw_tm2 = h_wh_full[:, 0 : t_end - 2, :]
    hw_tm1 = h_wh_full[:, 1 : t_end - 1, :]
    hw_t = h_wh_full[:, 2:t_end, :]

    hd_t = h_dyn[:, 2:t_end, :]
    hd_tpk = h_dyn[:, 2 + k_horizon : t_end + k_horizon, :]

    t_valid = hd_t.shape[1]
    n_tot = n_eps * t_valid

    dh_prev1 = (hw_t - hw_tm1).reshape(n_tot, d_full)
    dh_prev2 = (hw_tm1 - hw_tm2).reshape(n_tot, d_full)
    hwt_flat = hw_t.reshape(n_tot, d_full)
    dh_dyn_k = (hd_tpk - hd_t).reshape(n_tot, d_dyn)

    with torch.no_grad():
        ones = torch.ones((n_tot, 1), device=h_dyn.device, dtype=torch.float64)
        x_lin = torch.cat([hwt_flat.double(), dh_prev1.double(), dh_prev2.double(), ones], dim=-1)
        p_dim = x_lin.shape[1]
        eye_p = torch.eye(p_dim, device=h_dyn.device, dtype=torch.float64)
        eye_p[-1, -1] = 1e-6
        w_lin = torch.linalg.solve(x_lin.T @ x_lin + 6.0 * eye_p, x_lin.T @ dh_dyn_k.double())
        eta_lin = (dh_dyn_k.double() - x_lin @ w_lin).float()

    nl_in = torch.cat([hwt_flat, dh_prev1, dh_prev2], dim=-1)
    blind_mlp = nn.Sequential(
        nn.Linear(d_full * 3, 128),
        nn.LayerNorm(128),
        nn.GELU(),
        nn.Linear(128, d_dyn),
    ).to(h_dyn.device)
    opt = torch.optim.AdamW(blind_mlp.parameters(), lr=3.0e-3, weight_decay=2e-3)
    for _ in range(90):
        idx = torch.randint(0, n_tot, (min(1024, n_tot),), generator=gen, device=h_dyn.device)
        opt.zero_grad(set_to_none=True)
        loss_b = F.mse_loss(blind_mlp(nl_in[idx]), eta_lin[idx])
        loss_b.backward()
        opt.step()

    blind_mlp.eval()
    with torch.no_grad():
        eta_res = (eta_lin - blind_mlp(nl_in)).reshape(n_eps, t_valid, d_dyn)

    return hd_t, eta_res


@torch.no_grad()
def evaluate_stage1_yctrl_probes(
    disc_model: JEPAWorldModel,
    mu_h: torch.Tensor,
    w_wh: torch.Tensor,
    u_ctrl: torch.Tensor,
    g_active: torch.Tensor,
    env: BaseVisualEnv,
    seed: int,
) -> Dict[str, float]:
    """
    Evaluate held-out linear Ridge probes strictly on Stage-1 `y_ctrl` across disjoint test episodes
    (`7000 + seed` fit, `8000 + seed` eval — exact match to `eval_mpc.py`!) to verify the
    Whitened Causal-Innovation Subspace Identifiability Theorem directly on pixel data.
    """
    mode = env.distractor_mode
    f_fit, _, s_fit = env.generate_offline_dataset(n_eps=80, ep_len=40, seed=7000 + seed, distractor_mode=mode)
    f_tst, _, s_tst = env.generate_offline_dataset(n_eps=40, ep_len=40, seed=8000 + seed, distractor_mode=mode)

    h_fit_seq, _ = encode_dataset_batched(disc_model, f_fit)
    h_tst_seq, _ = encode_dataset_batched(disc_model, f_tst)

    h_fit = h_fit_seq.reshape(-1, h_fit_seq.shape[-1])
    h_tst = h_tst_seq.reshape(-1, h_tst_seq.shape[-1])
    s_fit_f = s_fit.reshape(-1, s_fit.shape[-1])
    s_tst_f = s_tst.reshape(-1, s_tst.shape[-1])

    scale_g = (torch.pow(g_active, 0.25)).unsqueeze(0)
    y_fit = ((h_fit - mu_h) @ w_wh @ u_ctrl) * scale_g
    y_tst = ((h_tst - mu_h) @ w_wh @ u_ctrl) * scale_g

    # Also probe raw unprojected H_disc so we see exact before/after causal projection!
    probes: Dict[str, float] = {}

    def _p(key: str, y_tr: torch.Tensor, y_te: torch.Tensor, m_tr=None, m_te=None) -> None:
        if m_tr is not None and m_te is not None:
            r2_y = fit_eval_ridge_r2(y_fit[m_tr], y_tr[m_tr], y_tst[m_te], y_te[m_te])
            r2_h = fit_eval_ridge_r2(h_fit[m_tr], y_tr[m_tr], h_tst[m_te], y_te[m_te])
        else:
            r2_y = fit_eval_ridge_r2(y_fit, y_tr, y_tst, y_te)
            r2_h = fit_eval_ridge_r2(h_fit, y_tr, h_tst, y_te)
        probes[f"stage1_yctrl_{key}"] = round(r2_y, 4)
        probes[f"stage1_hdisc_{key}"] = round(r2_h, 4)

    if isinstance(env, PushTEnv):
        _p("agent_r2", s_fit_f[:, 0:2], s_tst_f[:, 0:2])
        _p("block_all_r2", s_fit_f[:, 2:4], s_tst_f[:, 2:4])
        r_tr = s_fit_f[:, 5] == 0.0
        r_te = s_tst_f[:, 5] == 0.0
        _p("block_resting_r2", s_fit_f[:, 2:4], s_tst_f[:, 2:4], r_tr, r_te)
        if mode != "clean":
            d_tr = torch.stack([torch.cos(s_fit_f[:, 6]), torch.sin(s_fit_f[:, 6])], dim=-1)
            d_te = torch.stack([torch.cos(s_tst_f[:, 6]), torch.sin(s_tst_f[:, 6])], dim=-1)
            _p("dDyn_r2", d_tr, d_te)
            _p("dSt_r2", s_fit_f[:, 8:12], s_tst_f[:, 8:12])

    elif isinstance(env, MultiObjectEnv):
        _p("agent_r2", s_fit_f[:, 0:2], s_tst_f[:, 0:2])
        _p("light_puck_r2", s_fit_f[:, 2:4], s_tst_f[:, 2:4])
        _p("heavy_block_r2", s_fit_f[:, 6:8], s_tst_f[:, 6:8])
        r_tr = s_fit_f[:, 8] == 0.0
        r_te = s_tst_f[:, 8] == 0.0
        _p("heavy_resting_r2", s_fit_f[:, 6:8], s_tst_f[:, 6:8], r_tr, r_te)
        if mode != "clean":
            d_tr = torch.stack([torch.cos(s_fit_f[:, 9]), torch.sin(s_fit_f[:, 9])], dim=-1)
            d_te = torch.stack([torch.cos(s_tst_f[:, 9]), torch.sin(s_tst_f[:, 9])], dim=-1)
            _p("dDyn_r2", d_tr, d_te)
            _p("dSt_r2", s_fit_f[:, 11:15], s_tst_f[:, 11:15])

    elif isinstance(env, PointMazeEnv):
        _p("agent_r2", s_fit_f[:, 0:2], s_tst_f[:, 0:2])
        if mode != "clean":
            d_tr = torch.stack(
                [torch.cos(s_fit_f[:, 3]), torch.sin(s_fit_f[:, 3]), torch.cos(s_fit_f[:, 5]), torch.sin(s_fit_f[:, 5])],
                dim=-1,
            )
            d_te = torch.stack(
                [torch.cos(s_tst_f[:, 3]), torch.sin(s_tst_f[:, 3]), torch.cos(s_tst_f[:, 5]), torch.sin(s_tst_f[:, 5])],
                dim=-1,
            )
            _p("dDyn_r2", d_tr, d_te)
            _p("dSt_r2", s_fit_f[:, 6:8], s_tst_f[:, 6:8])

    return probes


def run_stage1_whitened_causal_discovery(
    frames: torch.Tensor,
    actions: torch.Tensor,
    seed: int = 0,
    disc_steps: int = 380,
    c_wiener: float = 1.65,
    max_modes: int = 44,
    env_for_diag: Optional[BaseVisualEnv] = None,
    device: str | torch.device = "cuda",
) -> Stage1CausalCache:
    """
    Execute Stage 1 (Whitened Empirical-Wiener Causal Subspace Discovery) strictly from `(frames, actions)`
    (ZERO state labels, ZERO paired views, ZERO manual splits), and discard `E_disc` upon completion.
    """
    set_seed(seed + 5000)
    dev = torch.device(device if torch.cuda.is_available() or str(device) == "cpu" else "cpu")
    frames = frames.to(dev, non_blocking=True)
    actions = actions.to(dev, non_blocking=True)
    n_eps, ep_len, act_dim = actions.shape

    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    gen = torch.Generator(device=dev)
    gen.manual_seed(seed * 7919 + 313)

    # -------------------------------------------------------------------------
    # Step 1A: Train Unsupervised Gaussian-Keypoint Discovery Backbone `E_disc` (discarded after Stage 1!)
    # -------------------------------------------------------------------------
    dual_enc = SpatialMomentDiscoveryBackbone(n_maps=32, proj_dim=64).to(dev)
    pred_fast = StandardPredictor(latent_dim=64, action_dim=act_dim, hidden_dim=128, residual=False).to(dev)
    ac_f1 = ActionContrastiveHead(latent_dim=64, action_dim=act_dim, proj_dim=64).to(dev)
    ac_f3 = ActionContrastiveHead(latent_dim=64, action_dim=act_dim * 2 + 1, proj_dim=64).to(dev)

    disc_model = JEPAWorldModel(
        encoder=dual_enc,  # type: ignore[arg-type]
        predictor=pred_fast,
        use_ema_target=False,
        aux_modules={"ac_f1": ac_f1, "ac_f3": ac_f3},
    ).to(dev)
    disc_model.train()

    opt_d = torch.optim.AdamW(disc_model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=disc_steps, eta_min=2.5e-4)

    w_disc = 4  # frames t, t+1, t+2, t+3 (4 * 160 = 640 frames/step -> ~3.5s on RTX 5090!)
    b_disc = 160
    max_t0 = ep_len - (w_disc - 1) + 1
    off_o = torch.arange(w_disc, device=dev).unsqueeze(0)
    off_a = torch.arange(w_disc - 1, device=dev).unsqueeze(0)
    eye_kp = torch.eye(dual_enc.n_maps, device=dev, dtype=torch.bool).unsqueeze(0)

    for _ in range(disc_steps):
        ep_i = torch.randint(0, n_eps, (b_disc, 1), generator=gen, device=dev)
        t_i = torch.randint(0, max_t0, (b_disc, 1), generator=gen, device=dev)
        o_s = frames[ep_i, t_i + off_o]  # (B, 4, 3, 32, 32)
        a_s = actions[ep_i, t_i + off_a]  # (B, 3, 2)
        o_flat = o_s.reshape(-1, 3, 32, 32)

        opt_d.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=o_s.is_cuda, dtype=torch.bfloat16):
            hm_flat, zf_flat, splat_flat, lcn_flat = dual_enc.extract_keypoints_and_splat(o_flat, decode_splat=True)
        assert splat_flat is not None
        hm_flat = hm_flat.float()
        zf_flat = zf_flat.float()
        splat_flat = splat_flat.float()
        lcn_flat = lcn_flat.float()

        zf_seq = zf_flat.reshape(b_disc, w_disc, 64)
        splat_seq = splat_flat.reshape(b_disc, w_disc, 3, 32, 32)
        lcn_seq = lcn_flat.reshape(b_disc, w_disc, 3, 32, 32)

        # 1. Object-salient V1 LCN Gaussian-Splat discovery + 3-step temporal change focus:
        #    Forces dedicated keypoints onto EVERY resting AND moving object (agent, T-block, puck, heavy block, orb)!
        w_obj = 1.0 + 3.5 * lcn_flat.abs().mean(dim=1, keepdim=True)
        loss_splat_static = (w_obj * (splat_flat - lcn_flat).pow(2)).mean()

        dlcn_3 = lcn_seq[:, 3] - lcn_seq[:, 0]
        dsplat_3 = splat_seq[:, 3] - splat_seq[:, 0]
        w_chg = 1.0 + 6.0 * dlcn_3.abs().mean(dim=1, keepdim=True)
        loss_splat_delta = (w_chg * (dsplat_3 - dlcn_3).pow(2)).mean()

        # 2. Within-frame spatial keypoint repulsion so keypoints partition across distinct objects rather than piling up
        c_kp = dual_enc.n_maps
        pts = torch.stack([hm_flat[:, :c_kp], hm_flat[:, c_kp : 2 * c_kp]], dim=-1)  # (N, C, 2)
        dist_sq = (pts.unsqueeze(2) - pts.unsqueeze(1)).pow(2).sum(dim=-1)  # (N, C, C)
        repel_mat = torch.exp(-dist_sq / (2.0 * (0.17**2))).masked_fill(eye_kp, 0.0)
        loss_repel = repel_mat.sum(dim=(1, 2)).mean() / float(c_kp * (c_kp - 1))

        # 3. Fast controllable Action-NCE (`k=1, 3`) + 3-step latent rollout grounding
        zf_c = zf_seq[:, 0]
        loss_pf = torch.zeros((), device=dev)
        for k in range(3):
            zf_c = pred_fast(zf_c, a_s[:, k])
            loss_pf = loss_pf + F.mse_loss(zf_c, zf_seq[:, k + 1]) / 3.0
        loss_n1 = action_nce_loss(ac_f1, zf_seq[:, 0], zf_seq[:, 1], a_s[:, 0])
        a_d3 = _summarize_multi_step_actions(a_s[:, 0:3])
        loss_n3 = _multi_horizon_action_nce(ac_f3, zf_seq[:, 0], zf_seq[:, 3], a_d3, false_neg_thresh=0.020)
        loss_fast = 0.50 * loss_pf + 0.22 * loss_n1 + 0.18 * loss_n3 + 0.30 * polarreg_loss(zf_flat)

        loss_disc = 1.50 * loss_splat_static + 1.20 * loss_splat_delta + 0.80 * loss_repel + loss_fast
        loss_disc.backward()
        torch.nn.utils.clip_grad_norm_(disc_model.parameters(), max_norm=5.0)
        opt_d.step()
        sched_d.step()

    disc_model.eval()
    for p in disc_model.parameters():
        p.requires_grad_(False)

    # -------------------------------------------------------------------------
    # Step 1B: Reduced-Rank ZCA/PCA Whitening on Bounded `H_disc` (`Cov(H_wh) == I_{d_eff}`)
    #          (NO per-coordinate division: `ex, ey, tanh(app)` are ALL natively in `[-1, 1]`, so
    #           `eigvals_h > 0.004 * lam_h_max` keeps 100% of macro-object modes while dropping sub-pixel noise!)
    # -------------------------------------------------------------------------
    with torch.no_grad():
        h_all_seq, _ = encode_dataset_batched(disc_model, frames, batch_size=2048)  # (N_eps, T+1, 160)
        d_h_tot = h_all_seq.shape[-1]
        h_all_flat = h_all_seq.reshape(-1, d_h_tot)
        mu_h = h_all_flat.mean(dim=0, keepdim=True)
        hc = (h_all_flat - mu_h).double()
        sigma_h = (hc.T @ hc) / float(max(1, hc.shape[0] - 1))
        sigma_h = 0.5 * (sigma_h + sigma_h.T)
        eigvals_h, eigvecs_h = torch.linalg.eigh(sigma_h)
        eigvals_h = torch.clamp(eigvals_h, min=0.0)

        lam_h_max = float(eigvals_h.max().item())
        active_mask = eigvals_h > (0.004 * lam_h_max)
        if int(active_mask.sum().item()) < 8:
            active_mask = torch.ones_like(eigvals_h, dtype=torch.bool)
            active_mask[:-20] = False

        eig_act = eigvals_h[active_mask]  # (d_eff,)
        vec_act = eigvecs_h[:, active_mask]  # (160, d_eff)
        d_eff = int(eig_act.shape[0])

        w_wh = (vec_act / torch.sqrt(eig_act + 1e-12).unsqueeze(0)).float()  # (160, d_eff)
        raw_energy_weights = torch.sqrt(torch.clamp(eig_act / (lam_h_max + 1e-12), min=1e-4)).float()  # (d_eff,)
        h_wh_seq = ((h_all_seq - mu_h.unsqueeze(1)) @ w_wh).contiguous()  # (N_eps, T+1, d_eff)

        # Stage 1B-1: Exact Within-Episode ANOVA Orthogonal Projection (`Sigma_total = I = Sigma_between + Sigma_within`):
        #   Eliminates per-episode static wallpaper modes (`evals_within <= 0.024`, i.e., >97.6% across-episode static!)
        #   in their OWN exact eigenbasis BEFORE AR(2) innovation eigendecomposition, preventing near-degenerate
        #   small innovation eigenvalues from mixing static wallpaper with rare 8%-contact object modes!
        h_ep_centered = (h_wh_seq - h_wh_seq.mean(dim=1, keepdim=True)).reshape(-1, d_eff).double()
        sigma_within = (h_ep_centered.T @ h_ep_centered) / float(max(1, h_ep_centered.shape[0]))
        sigma_within = 0.5 * (sigma_within + sigma_within.T)
        evals_within, evecs_within = torch.linalg.eigh(sigma_within)
        nonstatic_mask = evals_within > 0.024
        if int(nonstatic_mask.sum().item()) < 5:
            nonstatic_mask = torch.zeros_like(evals_within, dtype=torch.bool)
            nonstatic_mask[-min(10, d_eff) :] = True
        u_nonstatic = evecs_within[:, nonstatic_mask]  # (d_eff, d_ns) exact orthonormal in H_wh!
        d_ns = int(u_nonstatic.shape[1])
        h_ns_seq = (h_wh_seq @ u_nonstatic.float()).contiguous()  # (N_eps, T+1, d_ns), exact Cov == I_{d_ns}!

        # Stage 1B-2: Held-Out Cross-Fitted AR(2) Innovation Prefilter inside Non-Static Subspace `H_ns`:
        #   Eliminates autonomous deterministic moving distractors (orbiting orb, lighting wave), whose 3-step
        #   transitions on held-out episodes are >88% predictable from past state `[h_t, dh_{t-1}, dh_{t-2}]` alone!
        half_eps = n_eps // 2
        hw_s1 = h_ns_seq[:half_eps]
        hw_s2 = h_ns_seq[half_eps:]

        def _make_ar_xy(seq: torch.Tensor, k_lag: int = 3):
            te = seq.shape[1] - k_lag
            tm2, tm1, tcur, tpk = seq[:, 0 : te - 2], seq[:, 1 : te - 1], seq[:, 2:te], seq[:, 2 + k_lag : te + k_lag]
            nt = seq.shape[0] * tcur.shape[1]
            df = seq.shape[-1]
            ones = torch.ones((nt, 1), device=seq.device, dtype=torch.float64)
            x_ar = torch.cat(
                [tcur.reshape(nt, df).double(), (tcur - tm1).reshape(nt, df).double(), (tm1 - tm2).reshape(nt, df).double(), ones],
                dim=-1,
            )
            y_ar = (tpk - tcur).reshape(nt, df).double()
            return x_ar, y_ar

        x_ar1, y_ar1 = _make_ar_xy(hw_s1, k_lag=3)
        x_ar2, y_ar2 = _make_ar_xy(hw_s2, k_lag=3)
        eye_ar = torch.eye(x_ar1.shape[1], device=dev, dtype=torch.float64)
        eye_ar[-1, -1] = 1e-6
        w_ar1 = torch.linalg.solve(x_ar1.T @ x_ar1 + 6.0 * eye_ar, x_ar1.T @ y_ar1)
        w_ar2 = torch.linalg.solve(x_ar2.T @ x_ar2 + 6.0 * eye_ar, x_ar2.T @ y_ar2)

        res_lin_2 = (y_ar2 - x_ar2 @ w_ar1).float()
        res_lin_1 = (y_ar1 - x_ar1 @ w_ar2).float()

    d_ar_in = x_ar1.shape[1] - 1
    nl_b1 = nn.Sequential(nn.Linear(d_ar_in, 128), nn.LayerNorm(128), nn.GELU(), nn.Linear(128, d_ns)).to(dev)
    nl_b2 = nn.Sequential(nn.Linear(d_ar_in, 128), nn.LayerNorm(128), nn.GELU(), nn.Linear(128, d_ns)).to(dev)
    opt_b = torch.optim.AdamW(list(nl_b1.parameters()) + list(nl_b2.parameters()), lr=3.0e-3, weight_decay=2e-3)
    x1_f, x2_f = x_ar1[:, :-1].float(), x_ar2[:, :-1].float()
    for _ in range(75):
        i1 = torch.randint(0, x1_f.shape[0], (min(1024, x1_f.shape[0]),), generator=gen, device=dev)
        i2 = torch.randint(0, x2_f.shape[0], (min(1024, x2_f.shape[0]),), generator=gen, device=dev)
        opt_b.zero_grad(set_to_none=True)
        lb = F.mse_loss(nl_b1(x1_f[i1]), res_lin_1[i1]) + F.mse_loss(nl_b2(x2_f[i2]), res_lin_2[i2])
        lb.backward()
        opt_b.step()
    nl_b1.eval()
    nl_b2.eval()

    with torch.no_grad():
        eta_ar_all = torch.cat([(res_lin_1 - nl_b2(x1_f)).double(), (res_lin_2 - nl_b1(x2_f)).double()], dim=0)
        y_ar_all = torch.cat([y_ar1, y_ar2], dim=0)
        del nl_b1, nl_b2

        # Unweighted innovation eigenbasis inside `H_ns` (static wallpaper already orthogonally projected out!)
        cov_eta_raw = (eta_ar_all.T @ eta_ar_all) / float(max(1, eta_ar_all.shape[0]))
        cov_eta_raw = 0.5 * (cov_eta_raw + cov_eta_raw.T)
        _, evecs_u = torch.linalg.eigh(cov_eta_raw)

        eta_u = eta_ar_all @ evecs_u
        y3_u = y_ar_all @ evecs_u
        var_dh3_dir = y3_u.pow(2).mean(dim=0)
        var_eta_dir = eta_u.pow(2).mean(dim=0)
        nir_dir = var_eta_dir / (var_dh3_dir + 1e-8)

        # Keep directions that are NOT autonomous distractors (`nir > 0.28`)!
        cand_mask = nir_dir > 0.28
        if int(cand_mask.sum().item()) < 4:
            top_cand = torch.argsort(var_eta_dir, descending=True)[: min(10, d_ns)]
            cand_mask = torch.zeros_like(var_dh3_dir, dtype=torch.bool)
            cand_mask[top_cand] = True
        u_dyn = u_nonstatic @ evecs_u[:, cand_mask]  # (d_eff, d_dyn) exact orthonormal in H_wh!
        d_dyn = int(u_dyn.shape[1])
        h_dyn_seq = (h_wh_seq @ u_dyn.float()).contiguous()  # (N_eps, T+1, d_dyn), exact Cov == I_{d_dyn}!

    # -------------------------------------------------------------------------
    # Step 1C: Innovation-Equalized Multi-Horizon (`k in {1, 3}`) Cross-Fitted Contact MLP
    #          (Standardizes each candidate mode's innovation `eta_i / std(eta_i)` to unit variance 1.0
    #           so rare 8%-contact heavy blocks & 17%-contact T-blocks receive equal MLP capacity & SNR
    #           to 100%-moving agent modes, evaluated against 16 same-timestep episode permutations!)
    # -------------------------------------------------------------------------
    n_perm_evals = 16
    c_cross_tot = torch.zeros((d_dyn, d_dyn), device=dev, dtype=torch.float64)
    c_null_runs = torch.zeros((n_perm_evals, d_dyn, d_dyn), device=dev, dtype=torch.float64)
    cov_delta_tot = torch.zeros((d_dyn, d_dyn), device=dev, dtype=torch.float64)
    cov_eta_tot = torch.zeros((d_dyn, d_dyn), device=dev, dtype=torch.float64)

    for k_hor in (1, 3):
        h_curr_3d, eta_res_3d = _cancel_autonomous_drift_whitened(
            h_wh_full=h_wh_seq, h_dyn=h_dyn_seq, k_horizon=k_hor, gen=gen
        )
        t_valid = h_curr_3d.shape[1]

        # Equalize per-mode innovation scale so sparse 8%-contact modes have unit target variance (=12x contact impulses!)
        with torch.no_grad():
            eta_flat_all = eta_res_3d.reshape(-1, d_dyn)
            eta_mode_std = torch.sqrt(eta_flat_all.var(dim=0, keepdim=True, unbiased=False) + 1e-6)
            eta_norm_3d = (eta_res_3d / eta_mode_std.unsqueeze(0)).clamp(-8.0, 8.0)

        if k_hor == 1:
            a_aligned = actions[:, 2 : 2 + t_valid, :] / 0.15
        else:
            a_list = []
            for s_off in range(t_valid):
                a_list.append(_summarize_multi_step_actions(actions[:, 2 + s_off : 2 + s_off + 3, :]) / 0.15)
            a_aligned = torch.stack(a_list, dim=1)

        d_act_k = a_aligned.shape[-1]
        h_s1 = h_curr_3d[:half_eps].reshape(-1, d_dyn)
        a_s1 = a_aligned[:half_eps].reshape(-1, d_act_k)
        y_s1 = eta_norm_3d[:half_eps].reshape(-1, d_dyn)

        h_s2 = h_curr_3d[half_eps:].reshape(-1, d_dyn)
        a_s2 = a_aligned[half_eps:].reshape(-1, d_act_k)
        y_s2 = eta_norm_3d[half_eps:].reshape(-1, d_dyn)

        m_real_1 = _train_fast_probe_mlp(h_s1, a_s1, y_s1, steps=240, gen=gen)
        m_real_2 = _train_fast_probe_mlp(h_s2, a_s2, y_s2, steps=240, gen=gen)

        with torch.no_grad():
            delta_on_2 = m_real_1.counterfactual_innovation(h_s2, a_s2, a_s2, k_cf=8)
            delta_on_1 = m_real_2.counterfactual_innovation(h_s1, a_s1, a_s1, k_cf=8)
            delta_real = torch.cat([delta_on_1, delta_on_2], dim=0).double()
            eta_true = torch.cat([y_s1, y_s2], dim=0).double()
            n_tot_k = float(max(1, eta_true.shape[0]))

            # Per-coordinate kurtosis weighting so rare 8%-contact bursts are sharply scored on their own active frames!
            w_coord = torch.clamp(eta_true.pow(2), min=0.5, max=9.0)
            eta_weighted = eta_true * w_coord

            c_k = 0.5 * ((delta_real.T @ eta_weighted) + (eta_weighted.T @ delta_real)) / n_tot_k
            c_cross_tot = c_cross_tot + 0.5 * c_k
            cov_delta_tot = cov_delta_tot + 0.5 * ((delta_real.T @ delta_real) / n_tot_k)
            cov_eta_tot = cov_eta_tot + 0.5 * ((eta_weighted.T @ eta_weighted) / n_tot_k)

            a_s1_ep = a_aligned[:half_eps]
            a_s2_ep = a_aligned[half_eps:]
            for r_i in range(n_perm_evals):
                ep_p1 = torch.randperm(half_eps, generator=gen, device=dev)
                ep_p2 = torch.randperm(n_eps - half_eps, generator=gen, device=dev)
                ap1_flat = a_s1_ep[ep_p1].reshape(-1, d_act_k)
                ap2_flat = a_s2_ep[ep_p2].reshape(-1, d_act_k)
                dp_2 = m_real_1.counterfactual_innovation(h_s2, ap2_flat, a_s2, k_cf=6)
                dp_1 = m_real_2.counterfactual_innovation(h_s1, ap1_flat, a_s1, k_cf=6)
                dp_all = torch.cat([dp_1, dp_2], dim=0).double()
                cn_r = 0.5 * ((dp_all.T @ eta_weighted) + (eta_weighted.T @ dp_all)) / n_tot_k
                c_null_runs[r_i] = c_null_runs[r_i] + 0.5 * cn_r

        del m_real_1, m_real_2

    # -------------------------------------------------------------------------
    # Step 1D: Diagonal + Subspace Permutation Z-Score Wiener Filter in Orthonormal `U_dyn`
    #          (Evaluates per-mode causal SNR directly on the orthonormal innovation eigenbasis `U_dyn`
    #           so fast agent harmonics cannot rotate or drown out rare-contact object eigenvectors!)
    # -------------------------------------------------------------------------
    with torch.no_grad():
        c_null_mean = c_null_runs.mean(dim=0)
        diag_real = torch.diag(c_cross_tot - c_null_mean)  # (d_dyn,)
        diag_null = torch.diagonal(c_null_runs - c_null_mean.unsqueeze(0), dim1=1, dim2=2)  # (R, d_dyn)
        null_std = diag_null.std(dim=0, unbiased=True)
        null_floor = 0.05 * float(null_std.median().item()) + 1e-8
        z_snr = torch.clamp(diag_real, min=0.0) / (null_std + null_floor)

        var_d = torch.clamp(torch.diag(cov_delta_tot), min=1e-10)
        var_e = torch.clamp(torch.diag(cov_eta_tot), min=1e-10)
        rho_act = torch.clamp(diag_real, min=0.0) / torch.sqrt(var_d * var_e)
        eff_snr = z_snr * torch.sigmoid(25.0 * (rho_act - 0.030))

        idx_desc = torch.argsort(eff_snr, descending=True)
        snr_sorted = eff_snr[idx_desc]
        v_dyn_sorted = torch.eye(d_dyn, device=dev, dtype=torch.float64)[:, idx_desc]

        wiener_gates = torch.clamp(1.0 - c_wiener / torch.clamp(snr_sorted, min=1e-6), min=0.0, max=1.0)
        keep_mask = wiener_gates > 0.05
        n_keep = int(keep_mask.sum().item())
        if n_keep < 4:
            n_keep = min(6, d_dyn)
            g_kept = torch.clamp(snr_sorted[:n_keep] / (snr_sorted[0] + 1e-6), min=0.25, max=1.0).float()
        else:
            n_keep = min(n_keep, max_modes)
            g_kept = wiener_gates[:n_keep].float()

        # Lift orthonormal `V_dyn_kept` back to `H_wh`: `U_ctrl = U_dyn @ V_dyn_kept` is exact orthonormal in H_wh!
        u_ctrl_wh = (u_dyn @ v_dyn_sorted[:, :n_keep]).float().contiguous()  # (d_eff, r_active)

        proj_ctrl = h_wh_seq @ u_ctrl_wh  # (N_eps, T+1, r_active)
        # Equalize every verified controllable mode (`wiener_gate > 0.05`) to unit variance (1.0) with gentle
        # `g_kept^0.25` confidence tapering so 8%-contact heavy blocks & 17%-contact T-blocks get full equal
        # Euclidean planning leverage alongside 100%-moving agent modes in Stage 2!
        p_flat = proj_ctrl.reshape(-1, n_keep)
        p_std = torch.sqrt(p_flat.var(dim=0, unbiased=False) + 1e-6)
        col_scale = (torch.pow(g_kept, 0.25) / p_std).view(1, 1, -1)
        y_ctrl = (proj_ctrl * col_scale).contiguous()

        # Extract exact orthonormal basis `U_nc` of the `(d_eff - r_active)` non-causal complement in `H_wh`:
        #   - On clean environments (`r_active == d_eff`), `k_nc == 0` -> ZERO orthogonality penalty!
        #   - On distractor environments, `y_nc = H_wh @ U_nc` (`Cov(y_nc) == I_{k_nc}`) isolates 100% of
        #     static background + autonomous dynamic distractors with unit variance per mode!
        k_nc = max(0, int(d_eff - n_keep))
        if k_nc > 0:
            proj_op_nc = torch.eye(d_eff, device=dev, dtype=torch.float64) - (u_ctrl_wh.double() @ u_ctrl_wh.double().T)
            evals_nc, evecs_nc = torch.linalg.eigh(0.5 * (proj_op_nc + proj_op_nc.T))
            u_nc_wh = evecs_nc[:, -k_nc:].float().contiguous()  # (d_eff, k_nc)
            y_nc = (h_wh_seq @ u_nc_wh).contiguous()
        else:
            y_nc = torch.zeros((n_eps, h_wh_seq.shape[1], 0), device=dev, dtype=torch.float32)

        diag: Dict[str, float] = {
            "stage1_d_eff": int(d_eff),
            "stage1_d_dyn": int(d_dyn),
            "stage1_r_active": int(n_keep),
            "stage1_k_nc": int(k_nc),
            "stage1_max_snr": round(float(snr_sorted[0].item()), 3),
            "stage1_min_kept_snr": round(float(snr_sorted[n_keep - 1].item()), 3),
            "stage1_next_dropped_snr": round(float(snr_sorted[min(n_keep, d_dyn - 1)].item()), 3),
            "stage1_median_snr": round(float(torch.median(snr_sorted).item()), 3),
        }

        if env_for_diag is not None:
            probe_diag = evaluate_stage1_yctrl_probes(
                disc_model=disc_model,
                mu_h=mu_h,
                w_wh=w_wh,
                u_ctrl=u_ctrl_wh,
                g_active=g_kept,
                env=env_for_diag,
                seed=seed,
            )
            diag.update(probe_diag)

    if dev.type == "cuda":
        torch.cuda.synchronize()
    stage1_sec = round(time.perf_counter() - t0, 3)
    diag["stage1_time_sec"] = stage1_sec

    # Discard training-only discovery model completely before Stage 2 & evaluation!
    del disc_model, dual_enc, pred_fast, ac_f1, ac_f3

    return Stage1CausalCache(
        y_ctrl=y_ctrl,
        y_nc=y_nc,
        r_active=n_keep,
        k_nc=k_nc,
        d_eff=d_eff,
        stage1_sec=stage1_sec,
        diagnostics=diag,
    )


def build_cycle2_model(
    method_name: str,
    r_active: int,
    latent_dim: int = 64,
    hidden_dim: int = 128,
    action_dim: int = 2,
    device: str | torch.device = "cuda",
) -> JEPAWorldModel:
    """
    Instantiate test-time parameter-matched `JEPAWorldModel`:
    EXACT same `ConvEncoder(3, 128, 64, use_bn_projector=True)` + `DualBranchResidualPredictor`
    (all `aux` heads are training-only and unused during `evaluate_model`).
    """
    if method_name not in CYCLE2_METHOD_NAMES:
        raise ValueError(f"Unknown Cycle 2 method '{method_name}'. Expected one of {CYCLE2_METHOD_NAMES}")

    encoder = ConvEncoder(img_ch=3, hidden_dim=hidden_dim, latent_dim=latent_dim, use_bn_projector=True)
    predictor = DualBranchResidualPredictor(latent_dim=latent_dim, action_dim=action_dim, hidden_dim=112)

    aux: Dict[str, nn.Module] = {
        "rec_head": ResidualSufficiencyHead(latent_dim=latent_dim, target_dim=r_active, hidden_dim=128),
        "h_rec_head": nn.Linear(hidden_dim, r_active),
        "ac_head_1": ActionContrastiveHead(latent_dim=latent_dim, action_dim=action_dim, proj_dim=64),
    }
    if method_name in ("c2_wcs_geo", "c2_wcs_inv"):
        aux["ac_head_4"] = ActionContrastiveHead(latent_dim=latent_dim, action_dim=action_dim * 2 + 1, proj_dim=64)

    model = JEPAWorldModel(encoder=encoder, predictor=predictor, use_ema_target=False, aux_modules=aux)
    return model.to(device)


def _noncausal_correlation_orthogonality(feat: torch.Tensor, y_nc: torch.Tensor) -> torch.Tensor:
    """
    Degree-0 homogeneous Parseval squared correlation penalty against orthonormal non-causal subspace `y_nc`:
    Live `f_std` makes `f_norm` scale-invariant (gradient is strictly orthogonal to `fc`: `(I - u u^T) / ||fc||`),
    while `0.15 * svreg_loss(h_all, gamma=0.50)` in Stage 2 prevents any channel from approaching the `1e-4` floor.
    Automatically returns 0.0 when `k_nc == 0` (clean environments).
    """
    k_nc = y_nc.shape[1]
    if k_nc == 0:
        return torch.zeros((), device=feat.device)
    n = feat.shape[0]
    fc = feat - feat.mean(dim=0, keepdim=True)
    f_std = torch.sqrt(fc.var(dim=0, unbiased=False) + 1e-4)
    f_norm = fc / f_std.unsqueeze(0)  # (N, D_f)

    yc = (y_nc - y_nc.mean(dim=0, keepdim=True)).detach()
    y_std = torch.sqrt(yc.var(dim=0, unbiased=False) + 1e-4)
    y_norm = yc / y_std.unsqueeze(0)  # (N, k_nc)

    cross = (f_norm.T @ y_norm) / float(max(1, n))  # (D_f, k_nc)
    return cross.pow(2).sum() / float(k_nc)


def _controllable_metric_correlation_loss(z_flat: torch.Tensor, y_ctrl_flat: torch.Tensor, n_pairs: int = 1024) -> torch.Tensor:
    """
    Unsupervised SCALE-style (`arXiv:2608.16287`) standardized Pearson distance correlation loss against
    Stage-1 Wiener-equalized controllable target distances `||y_ctrl_i - y_ctrl_j||_2` (100% label-free!).
    Gives rare 8%-contact resting objects direct Euclidean leverage in `||z - z_g||_2`.
    """
    n = z_flat.shape[0]
    idx1 = torch.randint(0, n, (n_pairs,), device=z_flat.device)
    idx2 = torch.randint(0, n, (n_pairs,), device=z_flat.device)
    neq = idx1 != idx2
    idx1, idx2 = idx1[neq], idx2[neq]
    if idx1.shape[0] < 16:
        return torch.zeros((), device=z_flat.device)

    dz = torch.linalg.norm(z_flat[idx1] - z_flat[idx2], dim=-1)
    with torch.no_grad():
        dy = torch.linalg.norm(y_ctrl_flat[idx1] - y_ctrl_flat[idx2], dim=-1)
        dy_std = dy.std()
        if float(dy_std.item()) < 1e-5:
            return torch.zeros((), device=z_flat.device)
        dy_n = (dy - dy.mean()) / (dy_std + 1e-6)

    dz_n = (dz - dz.mean()) / (dz.std() + 1e-6)
    corr = (dz_n * dy_n).mean()
    return 1.0 - corr


def _apply_generic_smooth_illumination_jitter(
    o_batch: torch.Tensor, gen: torch.Generator
) -> torch.Tensor:
    """
    Domain-agnostic low-frequency illumination / shading jitter for `c2_wcs_inv` (ZERO simulator pairing!):
    Adds a random smooth linear spatial RGB lighting gradient `a*x + b*y + c` (`±0.14`) to 60% of frames so
    Conv1 learns invariance to unseen background color casts and diagonal shading shifts (`PushT-OOD-Distractor`).
    """
    n, c, h, w = o_batch.shape
    dev = o_batch.device
    coords = torch.linspace(-1.0, 1.0, h, device=dev, dtype=o_batch.dtype)
    gy, gx = torch.meshgrid(coords, coords, indexing="ij")  # (H, W)

    apply_mask = (torch.rand((n, 1, 1, 1), generator=gen, device=dev) < 0.65).to(o_batch.dtype)
    ax = (torch.rand((n, c, 1, 1), generator=gen, device=dev) * 2.0 - 1.0) * 0.13
    by = (torch.rand((n, c, 1, 1), generator=gen, device=dev) * 2.0 - 1.0) * 0.13
    dc = (torch.rand((n, c, 1, 1), generator=gen, device=dev) * 2.0 - 1.0) * 0.10
    ramp = ax * gx.view(1, 1, h, w) + by * gy.view(1, 1, h, w) + dc
    return torch.clamp(o_batch + apply_mask * ramp, 0.0, 1.0)


def train_cycle2_variant(
    method_name: str,
    frames: torch.Tensor,
    actions: torch.Tensor,
    stage1_cache: Stage1CausalCache,
    seed: int = 0,
    n_steps: int = 850,
    batch_size: int = 256,
    lr: float = 1.8e-3,
    latent_dim: int = 64,
    hidden_dim: int = 128,
    device: str | torch.device = "cuda",
) -> Tuple[JEPAWorldModel, Dict[str, float]]:
    """
    Stage 2 training of `c2_wcs_cap`, `c2_wcs_geo`, or `c2_wcs_inv` using cached Stage-1 `(y_ctrl, y_nc)`.
    """
    set_seed(seed)
    dev = torch.device(device if torch.cuda.is_available() or str(device) == "cpu" else "cpu")
    frames = frames.to(dev, non_blocking=True)
    actions = actions.to(dev, non_blocking=True)
    y_ctrl_all = stage1_cache.y_ctrl.to(dev, non_blocking=True)
    y_nc_all = stage1_cache.y_nc.to(dev, non_blocking=True)

    n_eps, ep_len, act_dim = actions.shape
    model = build_cycle2_model(
        method_name=method_name,
        r_active=stage1_cache.r_active,
        latent_dim=latent_dim,
        hidden_dim=hidden_dim,
        action_dim=act_dim,
        device=dev,
    )
    model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_steps, eta_min=lr * 0.1)

    gen = torch.Generator(device=dev)
    gen.manual_seed(seed * 31337 + 211)

    if dev.type == "cuda":
        torch.cuda.synchronize()
    t_start = time.perf_counter()

    final_stats: Dict[str, float] = {"pred": 0.0, "reg": 0.0, "distill": 0.0, "orth": 0.0}
    tail_count = min(20, n_steps)

    # Contiguous window W=10 (+ 2 wide same-episode frames = 12 frames/ep), B=96 -> 1152 frames/step
    w_contig = 10
    b_eff = 96

    assert isinstance(model.predictor, DualBranchResidualPredictor)
    pred_mod = model.predictor
    rec_head = model.aux["rec_head"]
    h_rec_head = model.aux["h_rec_head"]
    ac1 = model.aux["ac_head_1"]
    assert isinstance(ac1, ActionContrastiveHead)

    for step in range(n_steps):
        optimizer.zero_grad(set_to_none=True)

        # Sample episode indices + window timestamps once and gather frames, actions, y_ctrl, y_nc identically!
        k_steps = w_contig - 1
        max_t0 = ep_len - k_steps + 1
        ep_idx = torch.randint(0, n_eps, (b_eff, 1), generator=gen, device=dev)
        t0 = torch.randint(0, max_t0, (b_eff, 1), generator=gen, device=dev)
        off_w = torch.arange(w_contig, device=dev).unsqueeze(0)
        off_a = torch.arange(k_steps, device=dev).unsqueeze(0)

        t_contig = t0 + off_w
        go_fwd = t0 < (ep_len // 2 - 2)
        tw1 = torch.where(go_fwd, torch.clamp(t0 + w_contig + 5, max=ep_len), torch.clamp(t0 - 8, min=0))
        tw2 = torch.where(go_fwd, torch.clamp(t0 + w_contig + 13, max=ep_len), torch.clamp(t0 - 16, min=0))
        t_all = torch.cat([t_contig, tw1, tw2], dim=1)  # (B, 12)
        m_tot = t_all.shape[1]

        o_ep = frames[ep_idx, t_all]  # (B, 12, 3, 32, 32)
        a_win = actions[ep_idx, t0 + off_a]  # (B, 9, 2)
        yc_flat = y_ctrl_all[ep_idx, t_all].reshape(b_eff * m_tot, -1)
        ync_flat = y_nc_all[ep_idx, t_all].reshape(b_eff * m_tot, -1)

        o_flat = o_ep.reshape(b_eff * m_tot, 3, 32, 32)
        if method_name == "c2_wcs_inv":
            o_enc_in = _apply_generic_smooth_illumination_jitter(o_flat, gen)
        else:
            o_enc_in = o_flat

        with torch.amp.autocast("cuda", enabled=o_enc_in.is_cuda, dtype=torch.bfloat16):
            h_all, z_all = model.encode(o_enc_in)
        h_all = h_all.float()
        z_all = z_all.float()
        d_z = z_all.shape[-1]

        z_ep = z_all.reshape(b_eff, m_tot, d_z)
        z_win = z_ep[:, :w_contig, :]  # (B, 10, D_z)

        # 1. Dual-Branch Residual 4-Step Rollouts (`0..4` and `5..9`) + Passive Bottleneck + Stasis Overshoot
        z_sub = torch.cat([z_win[:, 0:5], z_win[:, 5:10]], dim=0)  # (2B, 5, D_z)
        a_sub = torch.cat([a_win[:, 0:4], a_win[:, 5:9]], dim=0)  # (2B, 4, 2)

        z_curr = z_sub[:, 0]
        loss_pred = torch.zeros((), device=dev)
        loss_passive = torch.zeros((), device=dev)
        loss_stasis = torch.zeros((), device=dev)

        for k in range(4):
            z_next, f_pass, _ = pred_mod.forward_with_components(z_curr, a_sub[:, k])
            loss_pred = loss_pred + F.mse_loss(z_next, z_sub[:, k + 1]) / 4.0
            loss_passive = loss_passive + 0.05 * f_pass.pow(2).mean() / 4.0
            if k == 0:
                loss_stasis = loss_stasis + _calibrated_stasis_overshoot(z_sub[:, 0], z_next, z_sub[:, 1])
            elif k == 3:
                loss_stasis = loss_stasis + 0.5 * _calibrated_stasis_overshoot(z_sub[:, 0], z_next, z_sub[:, 4])
            z_curr = z_next

        # 2. Stage-1 Whitened Wiener Sufficiency (`Z -> y_ctrl` + `H_theta -> y_ctrl`) & Non-Causal Orthogonality
        yc_pred_z = rec_head(z_all)
        yc_pred_h = h_rec_head(h_all)
        loss_distill = 1.65 * F.mse_loss(yc_pred_z, yc_flat) + 1.15 * F.mse_loss(yc_pred_h, yc_flat)

        loss_orth = 0.70 * _noncausal_correlation_orthogonality(z_all, ync_flat) + 0.68 * _noncausal_correlation_orthogonality(
            h_all, ync_flat
        )
        if method_name == "c2_wcs_inv":
            # Stronger pre-projector backbone H_theta purification against non-causal subspace for OOD transfer
            loss_orth = loss_orth + 0.18 * _noncausal_correlation_orthogonality(h_all, ync_flat)

        # 3. Smooth `CAP-Reg` Isotropic Geodesic-Contact Geometry (`SVReg(Z)`) + Gentle `SVReg(H_theta)` Anti-Collapse
        loss_sv = 1.25 * svreg_loss(z_all, gamma=1.0, num_proj=256)
        loss_h_anti_dead = 0.15 * svreg_loss(h_all, gamma=0.50, num_proj=128)

        # 4. Action-NCE Grounding (`k=1` for `c2_wcs_cap`; `k=1, 4` for `c2_wcs_geo` & `c2_wcs_inv`)
        z_t1 = z_win[:, :3, :].reshape(b_eff * 3, d_z)
        z_n1 = z_win[:, 1:4, :].reshape(b_eff * 3, d_z)
        a_t1 = a_win[:, :3, :].reshape(b_eff * 3, -1)
        loss_nce = 0.22 * action_nce_loss(ac1, z_t1, z_n1, a_t1)

        loss_geo_extra = torch.zeros((), device=dev)
        if method_name in ("c2_wcs_geo", "c2_wcs_inv"):
            ac4 = model.aux["ac_head_4"]
            assert isinstance(ac4, ActionContrastiveHead)
            starts_4 = [0, 2, 5]
            z_t4 = torch.cat([z_win[:, s, :] for s in starts_4], dim=0)
            z_n4 = torch.cat([z_win[:, s + 4, :] for s in starts_4], dim=0)
            a_d4 = torch.cat([_summarize_multi_step_actions(a_win[:, s : s + 4, :]) for s in starts_4], dim=0)
            loss_nce = loss_nce + 0.16 * _multi_horizon_action_nce(ac4, z_t4, z_n4, a_d4, false_neg_thresh=0.022)

            # Unsupervised Controllable Metric Leverage Correlation + Gentle Same-Episode Wide-Lag Unfolding
            loss_mcorr = 0.32 * _controllable_metric_correlation_loss(z_all, yc_flat, n_pairs=1024)
            tr_var_live = z_win.var(dim=(0, 1), unbiased=False).sum()
            loss_unfold = 0.04 * _in_episode_geodesic_unfolding_loss(z_ep, t_all, tr_var_live)
            loss_geo_extra = loss_mcorr + loss_unfold

        reg = (
            loss_passive
            + 0.30 * loss_stasis
            + loss_distill
            + loss_orth
            + loss_sv
            + loss_h_anti_dead
            + loss_nce
            + loss_geo_extra
        )
        total = loss_pred + reg

        if not torch.isfinite(total):
            raise RuntimeError(f"Non-finite loss in {method_name} at step={step}: {total.item()}")

        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        scheduler.step()

        if step >= n_steps - tail_count:
            final_stats["pred"] += float(loss_pred.item()) / float(tail_count)
            final_stats["reg"] += float(reg.item()) / float(tail_count)
            final_stats["distill"] += float(loss_distill.item()) / float(tail_count)
            final_stats["orth"] += float(loss_orth.item()) / float(tail_count)

    if dev.type == "cuda":
        torch.cuda.synchronize()
    stage2_sec = round(time.perf_counter() - t_start, 3)

    model.eval()
    final_stats["stage1_time_sec"] = stage1_cache.stage1_sec
    final_stats["stage2_time_sec"] = stage2_sec
    final_stats["train_time_sec"] = round(stage2_sec + stage1_cache.stage1_sec / 3.0, 3)
    return model, final_stats
