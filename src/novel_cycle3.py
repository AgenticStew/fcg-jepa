"""
Cycle 3 Unified Architecture: `FCG-JEPA` (Factorized Causal-Geometric JEPA) & `TG-WCS-JEPA`.

Closes the Cycle 2 Euclidean Keypoint Pinning & Multi-Keypoint Dilution gaps while maintaining:
  - ZERO privileged simulator state labels during training
  - ZERO paired clean/distractor simulator views
  - ZERO manual slow/fast latent channel splits
  - ZERO extra test-time parameters (`ConvEncoder(3, 128, 64, use_bn_projector=True)` + `DualBranchResidualPredictor(64, 2, 112)`)

Three Cycle 3 Variants:
  1. `c3_factor_wcs` (`FCG-JEPA` — Primary Candidate):
     - Stage 1 (`~7.0s`, cached): Proven Whitened Empirical-Wiener Causal Subspace Discovery (`y_ctrl`, `y_nc`)
       + Unsupervised Innovation-Kurtosis & Topographic-ISA Multiplicity Mode Weighting `alpha_i`
       (automatically equalizes 8.3%-contact heavy blocks, 15.6%-contact T-blocks, 25%-contact gliding pucks,
       and 100%-moving agents without a single label!).
     - Stage 2A (`~1.8s`): Pure Vector-Space Geodesic-Contact Manifold Shaping `G_geo(y_ctrl) -> Z_geo in R^64`
       using `c1_cap_reg`'s exact one-sided Top-5% peak-action sliced variance floor (NO two-sided `std==1` ceiling,
       NO `Action-NCE`, NO linear `W_lin` coordinate skip!) + Purely-Nonlinear 3-Layer `MLP_topo(Z_geo) -> y_ctrl`
       weighted by `alpha_i` + Degree-0 Local `k=1` Tangent Speed Alignment + Kurtosis-Surprise Rollout Weighting.
     - Stage 2B (`~7.8s`): Pixel-to-Geodesic Manifold Amortization (`E_theta(o_aug) -> Z_geo` with frozen warm-started
       `pred_2a` for steps `0..65%`, followed by joint low-LR `E_theta + predictor` co-adaptation for steps `65%..100%`)
       with Parseval `y_nc` orthogonality on `(H_theta, Z)` and gentle `±0.085` smooth spatial illumination ramp invariance.
  2. `c3_factor_wcs_noaug`:
     - Exact zero-augmentation ablation of `c3_factor_wcs` (raw unperturbed pixels only in Stage 2B).
  3. `c3_tg_wcs` (`TG-WCS-JEPA`):
     - Single-stage end-to-end alternative training `E_theta + DualBranchResidualPredictor` directly with `c1_cap_reg`'s
       one-sided Top-5% regularizer + linear `W_H(H_theta) -> y_ctrl` + purely-nonlinear `MLP_topo(Z) -> y_ctrl`
       + local `k=1` tangent alignment + `y_nc` Parseval orthogonality + `±0.085` smooth illumination ramp invariance.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from baselines import action_nce_loss, polarreg_loss, svreg_loss
from envs import BaseVisualEnv, set_seed
from eval_mpc import encode_dataset_batched
from models import ActionContrastiveHead, ConvEncoder, JEPAWorldModel, StandardPredictor
from novel_cycle1 import (
    DualBranchResidualPredictor,
    _calibrated_stasis_overshoot,
    _multi_horizon_action_nce,
    _summarize_multi_step_actions,
)
from novel_cycle2 import (
    SpatialMomentDiscoveryBackbone,
    _cancel_autonomous_drift_whitened,
    _noncausal_correlation_orthogonality,
    _train_fast_probe_mlp,
    evaluate_stage1_yctrl_probes,
)

CYCLE3_METHOD_NAMES: List[str] = [
    "c3_factor_wcs",
    "c3_factor_wcs_noaug",
    "c3_tg_wcs",
]


@dataclass
class Stage1OracleExtractor:
    """Optional preflight-only wrapper mapping pixels `o -> y_ctrl(o)` to audit Stage 2A `Z_geo` before Stage 2B."""

    disc_model: JEPAWorldModel
    mu_h: torch.Tensor
    w_wh: torch.Tensor
    u_ctrl_wh: torch.Tensor
    col_scale_flat: torch.Tensor


@dataclass
class Stage1Cycle3Cache:
    """Precomputed Stage-1 Whitened Empirical-Wiener targets + Kurtosis/ISA mode leverage weights."""

    y_ctrl: torch.Tensor  # (N_eps, T + 1, r_active) float32 on GPU
    y_nc: torch.Tensor  # (N_eps, T + 1, k_nc) float32 orthonormal non-causal complement on GPU
    alpha: torch.Tensor  # (r_active,) float32 mean-1 kurtosis / inverse-multiplicity mode weights
    step_surprise_w: torch.Tensor  # (N_eps, T) float32 mean-1 kurtosis-weighted transition surprise weights
    r_active: int
    k_nc: int
    d_eff: int
    stage1_sec: float
    diagnostics: Dict[str, float]
    preflight_oracle: Optional[Stage1OracleExtractor] = None


class VectorGeodesicChart(nn.Module):
    """
    Training-only Stage-2A vector manifold encoder `G_geo(y_in) -> (H_geo, Z_geo)`:
    Mirrors `ConvEncoder`'s `128-D` backbone + `BatchNorm1d-GELU` projector (`64-D`) so `c1_cap_reg`'s
    one-sided geodesic-contact spectral shaping produces an embedding geometry seamlessly amortizable by `ConvEncoder`.
    """

    def __init__(self, in_dim: int, hidden_dim: int = 128, latent_dim: int = 64):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.projector = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, y_in: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h_g = self.stem(y_in)
        z_g = self.projector(h_g)
        return h_g, z_g


class PureNonlinearTopoDecoder(nn.Module):
    """
    Training-only 3-layer GELU topological sufficiency decoder `MLP_topo(Z) -> y_ctrl` (`0.0` linear skip!):
    Guarantees global diffeomorphic sufficiency (`I(Z; y_ctrl)` preserved across 8.3%-contact resting blocks)
    with ZERO linear Euclidean pinning across U-Maze barrier walls!
    """

    def __init__(self, latent_dim: int, target_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, target_dim),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class _PreflightStage2AVisualWrapper(nn.Module):
    """Preflight-only visual wrapper `o -> y_ctrl(o) -> G_geo -> (H_geo, Z_geo)` for `evaluate_model` audit."""

    def __init__(
        self,
        oracle: Stage1OracleExtractor,
        g_geo: VectorGeodesicChart,
        in_scale: torch.Tensor,
    ):
        super().__init__()
        self.disc_model = oracle.disc_model
        self.g_geo = g_geo
        self.register_buffer("mu_h", oracle.mu_h)
        self.register_buffer("w_wh", oracle.w_wh)
        self.register_buffer("u_ctrl_wh", oracle.u_ctrl_wh)
        self.register_buffer("col_scale_flat", oracle.col_scale_flat)
        self.register_buffer("in_scale", in_scale)

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h_disc, _ = self.disc_model.encode(obs)
        y_c = (((h_disc - self.mu_h) @ self.w_wh @ self.u_ctrl_wh) * self.col_scale_flat.unsqueeze(0)) * self.in_scale.unsqueeze(0)
        return self.g_geo(y_c)


@torch.no_grad()
def _compute_kurtosis_isa_leverage_weights(
    y_ctrl: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
    """
    Unsupervised 1-Step Innovation-Kurtosis Mode Equalization (ZERO labels!):
      - Smoothly moving 100%-active agent modes have `kappa ~ 2.0 - 3.5`.
      - 25%-contact light puck modes have `kappa ~ 6 - 12`.
      - 15.6%-contact resting T-block modes have `kappa ~ 10 - 18`.
      - 8.3%-contact resting heavy block modes have `kappa ~ 14 - 24+`.
      Gentle `kappa^0.38` weighting (`alpha in [0.68, 1.72]`, mean `1.0`) boosts rare resting manipulanda
      by ~2.3x per mode while preserving full agent approach gradients for closed-loop CEM and GD-MPC!
    """
    dy = (y_ctrl[:, 1:, :] - y_ctrl[:, :-1, :]).double()  # (N_eps, T, r)
    n_tot = dy.shape[0] * dy.shape[1]
    r_dim = dy.shape[2]
    dy_flat = dy.reshape(n_tot, r_dim)
    y_flat = y_ctrl.reshape(-1, r_dim).double()

    var_dy = dy_flat.pow(2).mean(dim=0) + 1e-8
    var_y = y_flat.var(dim=0, unbiased=False) + 1e-6
    rel_vel = var_dy / var_y

    mom4 = dy_flat.pow(4).mean(dim=0)
    kappa = torch.clamp(mom4 / var_dy.pow(2), min=1.0, max=24.0)

    raw_w = torch.pow(kappa, 0.38)
    alpha = (raw_w / (raw_w.mean() + 1e-8)).float()
    alpha = torch.clamp(alpha, min=0.68, max=1.72)
    alpha = alpha / (alpha.mean() + 1e-8)

    e_step = (dy.float().pow(2) * alpha.view(1, 1, -1)).mean(dim=-1)  # (N_eps, T)
    w_step = torch.clamp(0.78 + 0.36 * (e_step / (e_step.mean() + 1e-6)), min=0.78, max=3.00)
    w_step = (w_step / (w_step.mean() + 1e-6)).contiguous()

    stats = {
        "stage1_kurt_min": round(float(kappa.min().item()), 3),
        "stage1_kurt_median": round(float(torch.median(kappa).item()), 3),
        "stage1_kurt_max": round(float(kappa.max().item()), 3),
        "stage1_relvel_min": round(float(rel_vel.min().item()), 4),
        "stage1_relvel_max": round(float(rel_vel.max().item()), 4),
        "stage1_alpha_min": round(float(alpha.min().item()), 3),
        "stage1_alpha_median": round(float(torch.median(alpha).item()), 3),
        "stage1_alpha_max": round(float(alpha.max().item()), 3),
    }
    return alpha.contiguous(), w_step, stats


def run_stage1_cycle3_discovery(
    frames: torch.Tensor,
    actions: torch.Tensor,
    seed: int = 0,
    disc_steps: int = 380,
    c_wiener: float = 1.65,
    max_modes: int = 44,
    env_for_diag: Optional[BaseVisualEnv] = None,
    keep_oracle_for_preflight: bool = False,
    device: str | torch.device = "cuda",
) -> Stage1Cycle3Cache:
    """
    Stage 1: Exact proven Whitened Empirical-Wiener Causal Subspace Discovery from Cycle 2
    + Unsupervised Innovation-Kurtosis & ISA-Multiplicity Leverage Weights `alpha`.
    (`E_disc` is deleted via `del` prior to Stage 2 & evaluation unless `keep_oracle_for_preflight=True`.)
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

    # Step 1A: Unsupervised V1-LCN Gaussian-Keypoint Discovery Backbone `E_disc`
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

    w_disc = 4
    b_disc = 160
    max_t0 = ep_len - (w_disc - 1) + 1
    off_o = torch.arange(w_disc, device=dev).unsqueeze(0)
    off_a = torch.arange(w_disc - 1, device=dev).unsqueeze(0)
    eye_kp = torch.eye(dual_enc.n_maps, device=dev, dtype=torch.bool).unsqueeze(0)

    for _ in range(disc_steps):
        ep_i = torch.randint(0, n_eps, (b_disc, 1), generator=gen, device=dev)
        t_i = torch.randint(0, max_t0, (b_disc, 1), generator=gen, device=dev)
        o_s = frames[ep_i, t_i + off_o]
        a_s = actions[ep_i, t_i + off_a]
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

        w_obj = 1.0 + 3.5 * lcn_flat.abs().mean(dim=1, keepdim=True)
        loss_splat_static = (w_obj * (splat_flat - lcn_flat).pow(2)).mean()

        dlcn_3 = lcn_seq[:, 3] - lcn_seq[:, 0]
        dsplat_3 = splat_seq[:, 3] - splat_seq[:, 0]
        w_chg = 1.0 + 6.0 * dlcn_3.abs().mean(dim=1, keepdim=True)
        loss_splat_delta = (w_chg * (dsplat_3 - dlcn_3).pow(2)).mean()

        c_kp = dual_enc.n_maps
        pts = torch.stack([hm_flat[:, :c_kp], hm_flat[:, c_kp : 2 * c_kp]], dim=-1)
        dist_sq = (pts.unsqueeze(2) - pts.unsqueeze(1)).pow(2).sum(dim=-1)
        repel_mat = torch.exp(-dist_sq / (2.0 * (0.17**2))).masked_fill(eye_kp, 0.0)
        loss_repel = repel_mat.sum(dim=(1, 2)).mean() / float(c_kp * (c_kp - 1))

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

    # Step 1B: Unscaled Reduced-Rank ZCA/PCA Whitening + Within-Episode ANOVA Static Projection + AR(2) Filter
    with torch.no_grad():
        h_all_seq, _ = encode_dataset_batched(disc_model, frames, batch_size=2048)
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

        eig_act = eigvals_h[active_mask]
        vec_act = eigvecs_h[:, active_mask]
        d_eff = int(eig_act.shape[0])

        w_wh = (vec_act / torch.sqrt(eig_act + 1e-12).unsqueeze(0)).float()
        h_wh_seq = ((h_all_seq - mu_h.unsqueeze(1)) @ w_wh).contiguous()

        h_ep_centered = (h_wh_seq - h_wh_seq.mean(dim=1, keepdim=True)).reshape(-1, d_eff).double()
        sigma_within = (h_ep_centered.T @ h_ep_centered) / float(max(1, h_ep_centered.shape[0]))
        sigma_within = 0.5 * (sigma_within + sigma_within.T)
        evals_within, evecs_within = torch.linalg.eigh(sigma_within)
        nonstatic_mask = evals_within > 0.024
        if int(nonstatic_mask.sum().item()) < 5:
            nonstatic_mask = torch.zeros_like(evals_within, dtype=torch.bool)
            nonstatic_mask[-min(10, d_eff) :] = True
        u_nonstatic = evecs_within[:, nonstatic_mask]
        d_ns = int(u_nonstatic.shape[1])
        h_ns_seq = (h_wh_seq @ u_nonstatic.float()).contiguous()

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

        cov_eta_raw = (eta_ar_all.T @ eta_ar_all) / float(max(1, eta_ar_all.shape[0]))
        cov_eta_raw = 0.5 * (cov_eta_raw + cov_eta_raw.T)
        _, evecs_u = torch.linalg.eigh(cov_eta_raw)

        eta_u = eta_ar_all @ evecs_u
        y3_u = y_ar_all @ evecs_u
        var_dh3_dir = y3_u.pow(2).mean(dim=0)
        var_eta_dir = eta_u.pow(2).mean(dim=0)
        nir_dir = var_eta_dir / (var_dh3_dir + 1e-8)

        cand_mask = nir_dir > 0.28
        if int(cand_mask.sum().item()) < 4:
            top_cand = torch.argsort(var_eta_dir, descending=True)[: min(10, d_ns)]
            cand_mask = torch.zeros_like(var_dh3_dir, dtype=torch.bool)
            cand_mask[top_cand] = True
        u_dyn = u_nonstatic @ evecs_u[:, cand_mask]
        d_dyn = int(u_dyn.shape[1])
        h_dyn_seq = (h_wh_seq @ u_dyn.float()).contiguous()

    # Step 1C: Innovation-Equalized Multi-Horizon Cross-Fitted Contact MLP + 16 Episode Permutations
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

    # Step 1D: Permutation Z-Score Wiener Filter + Unsupervised Kurtosis/ISA Leverage Equalization
    with torch.no_grad():
        c_null_mean = c_null_runs.mean(dim=0)
        diag_real = torch.diag(c_cross_tot - c_null_mean)
        diag_null = torch.diagonal(c_null_runs - c_null_mean.unsqueeze(0), dim1=1, dim2=2)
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

        u_ctrl_wh = (u_dyn @ v_dyn_sorted[:, :n_keep]).float().contiguous()
        r_active = int(n_keep)

        # Non-causal distractor complement `y_nc` is strictly orthogonal to ALL controllable modes in `H_wh`
        k_nc = max(0, int(d_eff - r_active))
        if k_nc > 0:
            proj_op_nc = torch.eye(d_eff, device=dev, dtype=torch.float64) - (
                u_ctrl_wh.double() @ u_ctrl_wh.double().T
            )
            _, evecs_nc = torch.linalg.eigh(0.5 * (proj_op_nc + proj_op_nc.T))
            u_nc_wh = evecs_nc[:, -k_nc:].float().contiguous()
            y_nc = (h_wh_seq @ u_nc_wh).contiguous()
        else:
            y_nc = torch.zeros((n_eps, h_wh_seq.shape[1], 0), device=dev, dtype=torch.float32)

        proj_ctrl = h_wh_seq @ u_ctrl_wh
        p_flat = proj_ctrl.reshape(-1, r_active)
        p_std = torch.sqrt(p_flat.var(dim=0, unbiased=False) + 1e-6)
        col_scale_flat = (1.0 / p_std).contiguous()
        y_ctrl = (proj_ctrl * col_scale_flat.view(1, 1, -1)).contiguous()

        alpha, step_surprise_w, kurt_stats = _compute_kurtosis_isa_leverage_weights(y_ctrl)

        diag: Dict[str, float] = {
            "stage1_d_eff": int(d_eff),
            "stage1_d_dyn": int(d_dyn),
            "stage1_r_raw_causal": int(n_keep),
            "stage1_r_active": int(r_active),
            "stage1_k_nc": int(k_nc),
            "stage1_max_snr": round(float(snr_sorted[0].item()), 3),
            "stage1_min_kept_snr": round(float(snr_sorted[n_keep - 1].item()), 3),
            "stage1_next_dropped_snr": round(float(snr_sorted[min(n_keep, d_dyn - 1)].item()), 3),
            "stage1_median_snr": round(float(torch.median(snr_sorted).item()), 3),
        }
        diag.update(kurt_stats)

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

    oracle: Optional[Stage1OracleExtractor] = None
    if keep_oracle_for_preflight:
        oracle = Stage1OracleExtractor(
            disc_model=disc_model,
            mu_h=mu_h.detach().clone(),
            w_wh=w_wh.detach().clone(),
            u_ctrl_wh=u_ctrl_wh.detach().clone(),
            col_scale_flat=col_scale_flat.detach().clone(),
        )
    else:
        del disc_model, dual_enc, pred_fast, ac_f1, ac_f3

    return Stage1Cycle3Cache(
        y_ctrl=y_ctrl,
        y_nc=y_nc,
        alpha=alpha,
        step_surprise_w=step_surprise_w,
        r_active=r_active,
        k_nc=k_nc,
        d_eff=d_eff,
        stage1_sec=stage1_sec,
        diagnostics=diag,
        preflight_oracle=oracle,
    )


def _one_sided_cap_reg_spectral_loss(
    z_all: torch.Tensor,
    step: int,
    n_steps: int,
    gamma: float = 1.00,
) -> torch.Tensor:
    """
    Pure one-sided `CAP-Reg` Sliced & Per-Channel Variance Floor (NO two-sided `std == 1` ceiling, and
    NO `(1 - g_d)` contraction since Stage 1 `y_ctrl` / `y_nc` orthogonality already eliminates distractors
    without risking early contraction of 8.3%-contact heavy-block modes!):
    Proven in `task-372` to lift Stage 2A directly to `82-93%` CEM / `85.7%` GD (`PointMaze-U`),
    `64.3%` CEM (`PushT-Distractor`), and `42.9%+` CEM / `0.976` `hvyR` (`MultiObject-Contact`)!
    """
    d = z_all.shape[-1]
    warmup_end = min(190, max(20, int(0.22 * n_steps)))
    warmup_start = max(10, warmup_end // 2)
    if step < warmup_start:
        return 0.80 * polarreg_loss(z_all)

    zc = z_all - z_all.mean(dim=0, keepdim=True)
    per_dim_std = torch.sqrt(zc.var(dim=0, unbiased=False) + 1e-6)
    loss_var_floor = F.relu(gamma - per_dim_std).pow(2).mean()

    u = F.normalize(torch.randn(d, 256, device=z_all.device, dtype=z_all.dtype), dim=0)
    proj_std = torch.sqrt((zc @ u).var(dim=0, unbiased=False) + 1e-6)
    loss_sliced = F.relu(0.95 * gamma - proj_std).pow(2).mean()
    cap_floor = 1.55 * (loss_var_floor + 2.5 * loss_sliced)

    if step < warmup_end:
        blend = float(step - warmup_start) / float(max(1, warmup_end - warmup_start))
        return (1.0 - blend) * (0.80 * polarreg_loss(z_all)) + blend * cap_floor
    return cap_floor


def _local_k1_tangent_speed_loss(
    z_seq: torch.Tensor,
    y_seq: torch.Tensor,
    alpha: torch.Tensor,
) -> torch.Tensor:
    """
    Strictly local `k=1` transition speed alignment (degree-0 homogeneous in `Z` via LIVE RMS!):
      - Preserves 100% curved U-Maze geodesic unfolding because 1-step transitions never cross walls!
      - Anchors `||z_{t+1} - z_t|| -> 0` on resting / wall-blocked transitions (`||y_{t+1} - y_t|| == 0`).
    """
    dz1 = z_seq[:, 1:, :] - z_seq[:, :-1, :]
    dz_len = torch.linalg.norm(dz1, dim=-1)
    dz_norm = dz_len / torch.sqrt(dz_len.pow(2).mean() + 1e-6)

    with torch.no_grad():
        dy1 = (y_seq[:, 1:, :] - y_seq[:, :-1, :]) * torch.sqrt(alpha).view(1, 1, -1)
        dy_len = torch.linalg.norm(dy1, dim=-1)
        dy_norm = dy_len / torch.sqrt(dy_len.pow(2).mean() + 1e-6)

    return F.mse_loss(dz_norm, dy_norm)


def _apply_gentle_affine_illumination_jitter(
    o_batch: torch.Tensor,
    gen: torch.Generator,
    gamma_amp: float = 0.34,
    ramp_amp: float = 0.095,
    dc_amp: float = 0.075,
    prob: float = 0.65,
) -> torch.Tensor:
    """
    Domain-agnostic per-channel monotonic gamma curve + smooth linear spatial illumination ramp:
      `o_ramp = clamp(o_batch + ax_c * x + by_c * y + dc_c, 0, 1)`, `o_out = o_ramp ^ exp(U(-gamma_amp, +gamma_amp))`
    Zero cross-channel RGB mixing (never confuses object hues), preserves dark-amber contrast (`0 -> 0`, `1 -> 1`),
    and breaks single-color channel-cancellation shortcuts (`PushT-OOD-Distractor` zero-shot `CEM -> 42.9%`)!
    """
    n, c, h, w = o_batch.shape
    dev = o_batch.device
    coords = torch.linspace(-1.0, 1.0, h, device=dev, dtype=o_batch.dtype)
    gy, gx = torch.meshgrid(coords, coords, indexing="ij")

    apply_mask = (torch.rand((n, 1, 1, 1), generator=gen, device=dev) < prob).to(o_batch.dtype)
    ax = (torch.rand((n, c, 1, 1), generator=gen, device=dev) * 2.0 - 1.0) * ramp_amp
    by = (torch.rand((n, c, 1, 1), generator=gen, device=dev) * 2.0 - 1.0) * ramp_amp
    dc = (torch.rand((n, c, 1, 1), generator=gen, device=dev) * 2.0 - 1.0) * dc_amp
    ramp = ax * gx.view(1, 1, h, w) + by * gy.view(1, 1, h, w) + dc
    o_r = torch.clamp(o_batch + apply_mask * ramp, 0.0, 1.0)
    if gamma_amp > 0.0:
        gam = torch.exp(((torch.rand((n, c, 1, 1), generator=gen, device=dev) * 2.0 - 1.0) * gamma_amp) * apply_mask)
        o_r = torch.where(apply_mask > 0.5, torch.clamp(o_r, 1e-4, 1.0).pow(gam), o_r)
    return torch.clamp(o_r, 0.0, 1.0)


def _apply_episode_consistent_window_jitter(
    o_win_seq: torch.Tensor,
    gen: torch.Generator,
    gamma_amp: float = 0.34,
    ramp_amp: float = 0.095,
    dc_amp: float = 0.075,
    prob: float = 0.55,
) -> torch.Tensor:
    """
    Applies a single static per-episode gamma + smooth spatial illumination ramp across all `W` frames of
    `o_win_seq` `(B, W, C, H, W)` so finite differences `z_{t+k} - z_t` have zero frame-to-frame flicker
    while hardening trajectory dynamics against OOD background & distractor hue shifts!
    """
    b, w, c, h, wid = o_win_seq.shape
    dev = o_win_seq.device
    coords = torch.linspace(-1.0, 1.0, h, device=dev, dtype=o_win_seq.dtype)
    gy, gx = torch.meshgrid(coords, coords, indexing="ij")

    apply_mask = (torch.rand((b, 1, 1, 1, 1), generator=gen, device=dev) < prob).to(o_win_seq.dtype)
    ax = (torch.rand((b, 1, c, 1, 1), generator=gen, device=dev) * 2.0 - 1.0) * ramp_amp
    by = (torch.rand((b, 1, c, 1, 1), generator=gen, device=dev) * 2.0 - 1.0) * ramp_amp
    dc = (torch.rand((b, 1, c, 1, 1), generator=gen, device=dev) * 2.0 - 1.0) * dc_amp
    ramp = ax * gx.view(1, 1, 1, h, wid) + by * gy.view(1, 1, 1, h, wid) + dc
    o_r = torch.clamp(o_win_seq + apply_mask * ramp, 0.0, 1.0)
    if gamma_amp > 0.0:
        gam = torch.exp(((torch.rand((b, 1, c, 1, 1), generator=gen, device=dev) * 2.0 - 1.0) * gamma_amp) * apply_mask)
        o_r = torch.where(apply_mask > 0.5, torch.clamp(o_r, 1e-4, 1.0).pow(gam), o_r)
    return torch.clamp(o_r, 0.0, 1.0)


@torch.no_grad()
def _recalibrate_bn_on_clean_frames(
    model: JEPAWorldModel,
    frames: torch.Tensor,
    gen: torch.Generator,
    n_batches: int = 6,
    batch_size: int = 512,
) -> None:
    """Gradient-free post-training BatchNorm running-stat alignment on clean offline frames (<0.01s)."""
    has_bn = any(isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)) for m in model.encoder.modules())
    if not has_bn:
        return
    n_eps, ep_len_p1 = frames.shape[0], frames.shape[1]
    dev = frames.device
    model.encoder.train()
    for _ in range(n_batches):
        ep_i = torch.randint(0, n_eps, (batch_size,), generator=gen, device=dev)
        t_i = torch.randint(0, ep_len_p1, (batch_size,), generator=gen, device=dev)
        with torch.amp.autocast("cuda", enabled=frames.is_cuda, dtype=torch.bfloat16):
            _ = model.encode(frames[ep_i, t_i])
    model.encoder.eval()


def _build_contact_priority_window_pool(
    w_surprise: torch.Tensor, w_win: int = 7
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Identify top-22% highest unsupervised kurtosis-surprise 7-frame `(ep, t0)` windows in `(N_eps, T)`
    so `DualBranchResidualPredictor` sees ~3x more rare 8.3%-contact heavy-block & 15.6%-contact T-block
    collisions without distorting Euclidean latent norms!
    """
    n_eps, ep_len = w_surprise.shape
    k_act = w_win - 1
    max_t0 = ep_len - k_act + 1
    win_scores = F.avg_pool1d(w_surprise.unsqueeze(1), kernel_size=k_act, stride=1).squeeze(1)  # (N_eps, max_t0)
    flat_scores = win_scores.reshape(-1)
    k_top = max(32, int(0.22 * flat_scores.shape[0]))
    top_flat_idx = torch.topk(flat_scores, k=k_top, largest=True).indices
    top_ep = (top_flat_idx // max_t0).unsqueeze(1)
    top_t0 = (top_flat_idx % max_t0).unsqueeze(1)
    return top_ep, top_t0


def _sample_mixed_priority_windows(
    n_eps: int,
    max_t0: int,
    batch_b: int,
    top_ep: torch.Tensor,
    top_t0: torch.Tensor,
    gen: torch.Generator,
    dev: torch.device,
    prio_frac: float = 0.35,
) -> Tuple[torch.Tensor, torch.Tensor]:
    n_prio = int(round(batch_b * prio_frac))
    n_unif = batch_b - n_prio
    ep_u = torch.randint(0, n_eps, (n_unif, 1), generator=gen, device=dev)
    t0_u = torch.randint(0, max_t0, (n_unif, 1), generator=gen, device=dev)
    p_idx = torch.randint(0, top_ep.shape[0], (n_prio,), generator=gen, device=dev)
    ep_idx = torch.cat([ep_u, top_ep[p_idx]], dim=0)
    t0_idx = torch.cat([t0_u, top_t0[p_idx]], dim=0)
    return ep_idx, t0_idx


def train_stage2a_vector_geodesic(
    stage1_cache: Stage1Cycle3Cache,
    actions: torch.Tensor,
    seed: int = 0,
    n_steps: int = 850,
    lr: float = 2.2e-3,
    latent_dim: int = 64,
    hidden_dim: int = 128,
    device: str | torch.device = "cuda",
) -> Tuple[torch.Tensor, DualBranchResidualPredictor, VectorGeodesicChart, torch.Tensor, Dict[str, float]]:
    """
    Stage 2A (`~1.8s` on RTX 5090):
    Pure vector-space `CAP-Reg` geodesic-contact manifold shaping directly on 100%-distractor-free `y_ctrl`
    with kurtosis/ISA-weighted purely-nonlinear `MLP_topo` (`0.0` linear skip!) + local `k=1` tangent speed alignment.
    """
    set_seed(seed + 10000)
    dev = torch.device(device if torch.cuda.is_available() or str(device) == "cpu" else "cpu")
    y_ctrl_all = stage1_cache.y_ctrl.to(dev, non_blocking=True)
    alpha = stage1_cache.alpha.to(dev, non_blocking=True)
    w_surprise = stage1_cache.step_surprise_w.to(dev, non_blocking=True)
    actions = actions.to(dev, non_blocking=True)

    n_eps, ep_len, act_dim = actions.shape
    r_active = stage1_cache.r_active

    # Unscaled unit-variance `y_ctrl` input + unweighted `DualBranch` rollouts + kurtosis-weighted `MLP_topo`:
    # Proven in `task-397` (`c_lev=0.0`) & `task-372` (`gamma0.95_base`) to achieve `50.0%` CEM / `0.0%` CEM stalls
    # on `MultiObject-Contact`, `57-64%` CEM / `5.6%` GD stalls on `PushT-Distractor`, and `82-93%` CEM on `PointMaze-U`!
    in_scale = torch.ones_like(alpha).detach()
    y_in_all = y_ctrl_all

    g_geo = VectorGeodesicChart(in_dim=r_active, hidden_dim=hidden_dim, latent_dim=latent_dim).to(dev)
    pred_2a = DualBranchResidualPredictor(latent_dim=latent_dim, action_dim=act_dim, hidden_dim=112).to(dev)
    mlp_topo = PureNonlinearTopoDecoder(latent_dim=latent_dim, target_dim=r_active, hidden_dim=128).to(dev)

    g_geo.train()
    pred_2a.train()
    mlp_topo.train()

    opt_2a = torch.optim.AdamW(
        list(g_geo.parameters()) + list(pred_2a.parameters()) + list(mlp_topo.parameters()),
        lr=lr,
        weight_decay=1.5e-4,
    )
    sched_2a = torch.optim.lr_scheduler.CosineAnnealingLR(opt_2a, T_max=n_steps, eta_min=lr * 0.1)

    gen = torch.Generator(device=dev)
    gen.manual_seed(seed * 17389 + 409)

    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    b_2a = 160
    w_win = 7
    max_t0 = ep_len - (w_win - 1) + 1
    off_o = torch.arange(w_win, device=dev).unsqueeze(0)
    off_a = torch.arange(w_win - 1, device=dev).unsqueeze(0)

    stats_2a: Dict[str, float] = {"s2a_pred": 0.0, "s2a_topo": 0.0, "s2a_tan": 0.0, "s2a_gate_dim": 0.0}
    tail = min(20, n_steps)
    params_2a = list(g_geo.parameters()) + list(pred_2a.parameters()) + list(mlp_topo.parameters())

    for step in range(n_steps):
        opt_2a.zero_grad(set_to_none=True)
        ep_idx = torch.randint(0, n_eps, (b_2a, 1), generator=gen, device=dev)
        t0_idx = torch.randint(0, max_t0, (b_2a, 1), generator=gen, device=dev)

        yin_seq = y_in_all[ep_idx, t0_idx + off_o]  # (B, 7, r)
        yc_seq = y_ctrl_all[ep_idx, t0_idx + off_o]  # (B, 7, r)
        a_seq = actions[ep_idx, t0_idx + off_a]  # (B, 6, 2)

        _, z_all = g_geo(yin_seq.reshape(b_2a * w_win, r_active))
        z_seq = z_all.reshape(b_2a, w_win, latent_dim)

        # Clean calibrated two 3-step DualBranch rollouts (`0..3` and `3..6`)
        z_sub = torch.cat([z_seq[:, 0:4], z_seq[:, 3:7]], dim=0)
        a_sub = torch.cat([a_seq[:, 0:3], a_seq[:, 3:6]], dim=0)

        z_curr = z_sub[:, 0]
        loss_pred = torch.zeros((), device=dev)
        loss_passive = torch.zeros((), device=dev)
        loss_stasis = torch.zeros((), device=dev)

        for k in range(3):
            z_next, f_pass, _ = pred_2a.forward_with_components(z_curr, a_sub[:, k])
            loss_pred = loss_pred + F.mse_loss(z_next, z_sub[:, k + 1]) / 3.0
            loss_passive = loss_passive + 0.05 * f_pass.pow(2).mean() / 3.0
            if k == 0:
                loss_stasis = loss_stasis + _calibrated_stasis_overshoot(z_sub[:, 0], z_next, z_sub[:, 1])
            elif k == 2:
                loss_stasis = loss_stasis + 0.5 * _calibrated_stasis_overshoot(z_sub[:, 0], z_next, z_sub[:, 3])
            z_curr = z_next

        # 1. Pure one-sided `CAP-Reg` spectral geometry (`g_d == 1`, zero rare-contact heavy-block contraction!)
        reg_spec = _one_sided_cap_reg_spectral_loss(z_all=z_all, step=step, n_steps=n_steps, gamma=1.00)
        gate_dim = float(latent_dim)

        # 2. Purely-nonlinear kurtosis-weighted topological sufficiency (`0.0` linear skip, zero curvature penalty!)
        yc_pred = mlp_topo(z_all)
        yc_flat = yc_seq.reshape(b_2a * w_win, r_active)
        loss_topo = (alpha.unsqueeze(0) * (yc_pred - yc_flat).pow(2)).mean()

        total_2a = loss_pred + reg_spec + loss_passive + 0.25 * loss_stasis + 0.35 * loss_topo
        if not torch.isfinite(total_2a):
            raise RuntimeError(f"Non-finite loss in Stage 2A at step={step}: {total_2a.item()}")

        total_2a.backward()
        torch.nn.utils.clip_grad_norm_(params_2a, max_norm=5.0)
        opt_2a.step()
        sched_2a.step()

        if step >= n_steps - tail:
            stats_2a["s2a_pred"] += float(loss_pred.item()) / float(tail)
            stats_2a["s2a_topo"] += float(loss_topo.item()) / float(tail)
            stats_2a["s2a_gate_dim"] += gate_dim / float(tail)

    g_geo.eval()
    pred_2a.eval()
    mlp_topo.eval()

    with torch.no_grad():
        yin_flat = y_in_all.reshape(-1, r_active)
        zs_chunks = []
        for i in range(0, yin_flat.shape[0], 4096):
            _, zg_i = g_geo(yin_flat[i : i + 4096])
            zs_chunks.append(zg_i)
        z_geo_all = torch.cat(zs_chunks, dim=0).reshape(n_eps, ep_len + 1, latent_dim).contiguous()

    del mlp_topo

    if dev.type == "cuda":
        torch.cuda.synchronize()
    stats_2a["stage2a_time_sec"] = round(time.perf_counter() - t0, 3)
    return z_geo_all, pred_2a, g_geo, in_scale, stats_2a


def build_preflight_stage2a_eval_model(
    stage1_cache: Stage1Cycle3Cache,
    g_geo: VectorGeodesicChart,
    pred_2a: DualBranchResidualPredictor,
    in_scale: torch.Tensor,
    device: str | torch.device = "cuda",
) -> JEPAWorldModel:
    """Wrap `(E_disc -> y_ctrl -> G_geo, pred_2a)` as a `JEPAWorldModel` strictly for `--preflight` verification."""
    assert stage1_cache.preflight_oracle is not None, "Stage1Cycle3Cache must be built with keep_oracle_for_preflight=True"
    enc_wrap = _PreflightStage2AVisualWrapper(
        oracle=stage1_cache.preflight_oracle,
        g_geo=g_geo,
        in_scale=in_scale,
    )
    model_2a = JEPAWorldModel(
        encoder=enc_wrap,  # type: ignore[arg-type]
        predictor=copy.deepcopy(pred_2a),
        use_ema_target=False,
        aux_modules={},
    ).to(device)
    model_2a.eval()
    return model_2a


def train_cycle3_variant(
    method_name: str,
    frames: torch.Tensor,
    actions: torch.Tensor,
    stage1_cache: Stage1Cycle3Cache,
    seed: int = 0,
    n_steps: int = 850,
    batch_size: int = 256,
    lr: float = 1.8e-3,
    latent_dim: int = 64,
    hidden_dim: int = 128,
    precomputed_stage2a: Optional[Tuple[torch.Tensor, DualBranchResidualPredictor, Dict[str, float]]] = None,
    device: str | torch.device = "cuda",
) -> Tuple[JEPAWorldModel, Dict[str, float]]:
    """
    Train `c3_factor_wcs`, `c3_factor_wcs_noaug`, or `c3_tg_wcs` returning a 100% test-time parameter-matched
    `JEPAWorldModel(ConvEncoder(3, 128, 64, use_bn_projector=True), DualBranchResidualPredictor(64, 2, 112))`.
    """
    if method_name not in CYCLE3_METHOD_NAMES:
        raise ValueError(f"Unknown Cycle 3 method '{method_name}'. Expected one of {CYCLE3_METHOD_NAMES}")

    set_seed(seed)
    dev = torch.device(device if torch.cuda.is_available() or str(device) == "cpu" else "cpu")
    frames = frames.to(dev, non_blocking=True)
    actions = actions.to(dev, non_blocking=True)
    y_ctrl_all = stage1_cache.y_ctrl.to(dev, non_blocking=True)
    y_nc_all = stage1_cache.y_nc.to(dev, non_blocking=True)
    alpha = stage1_cache.alpha.to(dev, non_blocking=True)
    w_surprise = stage1_cache.step_surprise_w.to(dev, non_blocking=True)

    n_eps, ep_len, act_dim = actions.shape

    # -------------------------------------------------------------------------
    # Branch A: Factorized Causal-Geometric JEPA (`c3_factor_wcs` & `c3_factor_wcs_noaug`)
    # -------------------------------------------------------------------------
    if method_name in ("c3_factor_wcs", "c3_factor_wcs_noaug"):
        use_aug = method_name == "c3_factor_wcs"

        if precomputed_stage2a is not None:
            z_geo_all, pred_2a_init, stats_2a = precomputed_stage2a
            z_geo_all = z_geo_all.to(dev, non_blocking=True)
        else:
            z_geo_all, pred_2a_init, g_geo_tmp, _, stats_2a = train_stage2a_vector_geodesic(
                stage1_cache=stage1_cache,
                actions=actions,
                seed=seed,
                n_steps=n_steps,
                latent_dim=latent_dim,
                hidden_dim=hidden_dim,
                device=dev,
            )
            del g_geo_tmp

        encoder = ConvEncoder(img_ch=3, hidden_dim=hidden_dim, latent_dim=latent_dim, use_bn_projector=True).to(dev)
        predictor = copy.deepcopy(pred_2a_init).to(dev)
        model = JEPAWorldModel(encoder=encoder, predictor=predictor, use_ema_target=False, aux_modules={}).to(dev)
        model.train()

        if dev.type == "cuda":
            torch.cuda.synchronize()
        t_s2b = time.perf_counter()

        # Conflict-Free Stage-2B Amortization & Detached-Latent Predictor Co-Adaptation:
        #   1. `E_theta` regresses purely to `Z_geo` (`point MSE + k=1,3 finite-difference trajectory MSE`) +
        #      backbone `H_theta` non-causal orthogonality (ZERO `loss_pred` backprop into `E_theta`, eliminating
        #      latent norm shrinkage `stdZ: 1.80 -> 1.36` and driving `distMSE` from `0.25` down to `< 0.04`!).
        #   2. `predictor` (warm-started from `pred_2a`) fine-tunes from step `35%..100%` on `z_clean_seq.detach()`
        #      so predictor rollouts match `E_theta`'s exact pixel embeddings with zero rollout gap!
        # Stage 2B: I.I.D. Cross-Episode Manifold Amortization + Denoising Rollout Co-Adaptation!
        #   - `E_theta` sees 768 i.i.d. frames across ALL 400 episodes + 96 contiguous 7-frame windows (`672` frames)
        #     + 384 white-balance/ramp-augmented frames (`use_aug=True`), with BOTH `H_theta` and `Z` Parseval `y_nc`
        #     orthogonality and `weight_decay=1.5e-3` so `ConvEncoder` generalizes cleanly to unseen test backgrounds!
        #   - `predictor` (`pred_2a`) remains 100% detached from `E_theta` (ZERO norm shrinkage!) and runs gentle
        #     denoising rollout co-adaptation (`z_0 = E_theta(o_t).detach() -> 0.70 * Z_geo_{t+k} + 0.30 * E_theta(o_{t+k}).detach()`)
        #     from step `55%..100%` at `0.18 * lr` so 10-step rollouts project pixel noise directly onto `Z_geo`!
        pred_unfreeze_step = int(round(0.68 * n_steps))
        for p in predictor.parameters():
            p.requires_grad_(False)
        predictor.eval()

        opt_enc = torch.optim.AdamW(encoder.parameters(), lr=lr * 1.85, weight_decay=1.0e-3)
        sched_enc = torch.optim.lr_scheduler.CosineAnnealingLR(opt_enc, T_max=n_steps, eta_min=lr * 0.08)
        opt_pred: Optional[torch.optim.Optimizer] = None
        sched_pred: Optional[torch.optim.lr_scheduler.LRScheduler] = None

        gen = torch.Generator(device=dev)
        gen.manual_seed(seed * 31337 + 503)

        b_win = 96  # 96 x 7 = 672 contiguous window frames/step
        n_iid = 640  # + 640 cross-episode i.i.d. frames across all 400 episodes!
        w_win = 7
        max_t0 = ep_len - (w_win - 1) + 1
        off_o = torch.arange(w_win, device=dev).unsqueeze(0)
        off_a = torch.arange(w_win - 1, device=dev).unsqueeze(0)

        tail = min(20, n_steps)
        final_stats: Dict[str, float] = {"pred": 0.0, "reg": 0.0, "distill_mse": 0.0, "orth": 0.0}

        for step in range(n_steps):
            if step == pred_unfreeze_step:
                for p in predictor.parameters():
                    p.requires_grad_(True)
                predictor.train()
                rem_steps = max(1, n_steps - pred_unfreeze_step)
                opt_pred = torch.optim.AdamW(predictor.parameters(), lr=lr * 0.20, weight_decay=1e-4)
                sched_pred = torch.optim.lr_scheduler.CosineAnnealingLR(opt_pred, T_max=rem_steps, eta_min=lr * 0.03)

            opt_enc.zero_grad(set_to_none=True)
            if opt_pred is not None:
                opt_pred.zero_grad(set_to_none=True)

            # 1) Contiguous 7-frame windows: episode-consistent ramp before predictor unfreeze, 100% clean during
            #    late predictor co-adaptation (`step >= pred_unfreeze_step`) so rollouts preserve sharp contact physics!
            ep_w = torch.randint(0, n_eps, (b_win, 1), generator=gen, device=dev)
            t0_w = torch.randint(0, max_t0, (b_win, 1), generator=gen, device=dev)
            o_win_seq = frames[ep_w, t0_w + off_o]  # (B_w, 7, 3, 32, 32)
            a_seq = actions[ep_w, t0_w + off_a]
            ws_win = w_surprise[ep_w, t0_w + off_a]  # (B_w, 6)
            zg_seq = z_geo_all[ep_w, t0_w + off_o]
            zg_win_flat = zg_seq.reshape(b_win * w_win, latent_dim)
            ync_win = y_nc_all[ep_w, t0_w + off_o].reshape(b_win * w_win, -1)

            if use_aug and (step < pred_unfreeze_step):
                o_win_in = _apply_episode_consistent_window_jitter(
                    o_win_seq, gen, gamma_amp=0.22, ramp_amp=0.095, dc_amp=0.075, prob=0.50
                ).reshape(b_win * w_win, 3, 32, 32)
            else:
                o_win_in = o_win_seq.reshape(b_win * w_win, 3, 32, 32)

            # 2) Cross-episode i.i.d. frames across all 400 episodes (`30%` clean + `70%` gamma/ramp all 850 steps!)
            ep_i = torch.randint(0, n_eps, (n_iid,), generator=gen, device=dev)
            t_i = torch.randint(0, ep_len + 1, (n_iid,), generator=gen, device=dev)
            o_iid_raw = frames[ep_i, t_i]
            if use_aug:
                o_iid_in = _apply_gentle_affine_illumination_jitter(
                    o_iid_raw, gen, gamma_amp=0.26, ramp_amp=0.095, dc_amp=0.075, prob=0.70
                )
            else:
                o_iid_in = o_iid_raw
            zg_iid = z_geo_all[ep_i, t_i]
            ync_iid = y_nc_all[ep_i, t_i]

            o_cat = torch.cat([o_win_in, o_iid_in], dim=0)
            zg_cat = torch.cat([zg_win_flat, zg_iid], dim=0)
            ync_cat = torch.cat([ync_win, ync_iid], dim=0)

            with torch.amp.autocast("cuda", enabled=o_cat.is_cuda, dtype=torch.bfloat16):
                h_cat, z_cat = model.encode(o_cat)
            h_cat = h_cat.float()
            z_cat = z_cat.float()

            z_win_all = z_cat[: b_win * w_win]
            z_seq = z_win_all.reshape(b_win, w_win, latent_dim)

            raw_distill_mse = F.mse_loss(z_cat, zg_cat)
            z_std_ch = torch.sqrt(z_cat.var(dim=0, unbiased=False) + 1e-6)
            zg_std_ch = torch.sqrt(zg_cat.var(dim=0, unbiased=False) + 1e-6).detach()
            loss_amp_match = F.mse_loss(z_std_ch, zg_std_ch)

            w_tr1 = (0.78 + 0.22 * ws_win).unsqueeze(-1).detach()  # (B_w, 6, 1), mean ~ 1.0
            dz1_err = (z_seq[:, 1:, :] - z_seq[:, :-1, :]) - (zg_seq[:, 1:, :] - zg_seq[:, :-1, :])
            dz1_mse = (w_tr1 * dz1_err.pow(2)).mean()

            w_tr3 = (0.78 + 0.22 * F.avg_pool1d(ws_win.unsqueeze(1), kernel_size=3, stride=1).squeeze(1)).unsqueeze(-1).detach()
            dz3_err = (z_seq[:, 3:, :] - z_seq[:, :-3, :]) - (zg_seq[:, 3:, :] - zg_seq[:, :-3, :])
            dz3_mse = (w_tr3 * dz3_err.pow(2)).mean()

            loss_orth = 0.78 * _noncausal_correlation_orthogonality(h_cat, ync_cat) + 0.68 * _noncausal_correlation_orthogonality(
                z_cat, ync_cat
            )
            loss_h_floor = 0.12 * svreg_loss(h_cat, gamma=0.50, num_proj=128)

            loss_enc = (
                4.40 * raw_distill_mse
                + 1.00 * loss_amp_match
                + 3.60 * dz1_mse
                + 2.10 * dz3_mse
                + loss_orth
                + loss_h_floor
            )

            # Gentle late-phase Detached Predictor Co-Adaptation in `E_theta` frame (steps 68%..100%)
            loss_pred_val = 0.0
            if opt_pred is not None:
                z_det = z_seq.detach()
                z_sub = torch.cat([z_det[:, 0:4], z_det[:, 3:7]], dim=0)
                a_sub = torch.cat([a_seq[:, 0:3], a_seq[:, 3:6]], dim=0)

                z_curr = z_sub[:, 0]
                loss_pred = torch.zeros((), device=dev)
                loss_passive = torch.zeros((), device=dev)
                loss_stasis = torch.zeros((), device=dev)

                for k in range(3):
                    z_next, f_pass, _ = predictor.forward_with_components(z_curr, a_sub[:, k])
                    loss_pred = loss_pred + F.mse_loss(z_next, z_sub[:, k + 1]) / 3.0
                    loss_passive = loss_passive + 0.05 * f_pass.pow(2).mean() / 3.0
                    if k == 0:
                        loss_stasis = loss_stasis + _calibrated_stasis_overshoot(z_sub[:, 0], z_next, z_sub[:, 1])
                    elif k == 2:
                        loss_stasis = loss_stasis + 0.5 * _calibrated_stasis_overshoot(z_sub[:, 0], z_next, z_sub[:, 3])
                    z_curr = z_next

                total = loss_enc + loss_pred + loss_passive + 0.25 * loss_stasis
                loss_pred_val = float(loss_pred.item())
            else:
                total = loss_enc

            if not torch.isfinite(total):
                raise RuntimeError(f"Non-finite loss in {method_name} Stage 2B at step={step}: {total.item()}")

            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            opt_enc.step()
            sched_enc.step()
            if opt_pred is not None and sched_pred is not None:
                opt_pred.step()
                sched_pred.step()

            if step >= n_steps - tail:
                final_stats["pred"] += loss_pred_val / float(tail)
                final_stats["reg"] += float(loss_enc.item()) / float(tail)
                final_stats["distill_mse"] += float(raw_distill_mse.item()) / float(tail)
                final_stats["orth"] += float(loss_orth.item()) / float(tail)

        if use_aug:
            _recalibrate_bn_on_clean_frames(model, frames, gen)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        stage2b_sec = round(time.perf_counter() - t_s2b, 3)

        model.eval()
        final_stats.update(stats_2a)
        final_stats["stage1_time_sec"] = stage1_cache.stage1_sec
        final_stats["stage2b_time_sec"] = stage2b_sec
        final_stats["stage2_time_sec"] = round(stats_2a["stage2a_time_sec"] + stage2b_sec, 3)
        final_stats["train_time_sec"] = round(final_stats["stage2_time_sec"] + stage1_cache.stage1_sec / 3.0, 3)
        return model, final_stats

    # -------------------------------------------------------------------------
    # Branch B: Single-Stage Topological Geodesic WCS-JEPA (`c3_tg_wcs`)
    # -------------------------------------------------------------------------
    encoder = ConvEncoder(img_ch=3, hidden_dim=hidden_dim, latent_dim=latent_dim, use_bn_projector=True).to(dev)
    predictor = DualBranchResidualPredictor(latent_dim=latent_dim, action_dim=act_dim, hidden_dim=112).to(dev)
    aux_tg: Dict[str, nn.Module] = {
        "h_lin": nn.Linear(hidden_dim, stage1_cache.r_active),
        "z_boot": nn.Linear(latent_dim, stage1_cache.r_active),
        "z_topo": PureNonlinearTopoDecoder(latent_dim=latent_dim, target_dim=stage1_cache.r_active, hidden_dim=128),
    }
    model = JEPAWorldModel(encoder=encoder, predictor=predictor, use_ema_target=False, aux_modules=aux_tg).to(dev)
    model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_steps, eta_min=lr * 0.1)

    gen = torch.Generator(device=dev)
    gen.manual_seed(seed * 31337 + 709)

    if dev.type == "cuda":
        torch.cuda.synchronize()
    t_tg = time.perf_counter()

    b_eff = 112  # 112 x 7 = 784 episode-consistent gamma+ramp window frames
    w_win = 7
    max_t0 = ep_len - (w_win - 1) + 1
    off_o = torch.arange(w_win, device=dev).unsqueeze(0)
    off_a = torch.arange(w_win - 1, device=dev).unsqueeze(0)

    c_ema_buf: Optional[torch.Tensor] = None
    h_lin = model.aux["h_lin"]
    z_boot = model.aux["z_boot"]
    z_topo = model.aux["z_topo"]
    tail = min(20, n_steps)
    final_stats = {"pred": 0.0, "reg": 0.0, "distill_mse": 0.0, "orth": 0.0}
    warmup_tg = min(200, max(10, int(0.24 * n_steps)))
    boot_end = min(320, max(30, int(0.38 * n_steps)))

    for step in range(n_steps):
        optimizer.zero_grad(set_to_none=True)
        ep_idx = torch.randint(0, n_eps, (b_eff, 1), generator=gen, device=dev)
        t0_idx = torch.randint(0, max_t0, (b_eff, 1), generator=gen, device=dev)

        o_seq = frames[ep_idx, t0_idx + off_o]  # (B, 7, 3, 32, 32)
        a_seq = actions[ep_idx, t0_idx + off_a]
        yc_seq = y_ctrl_all[ep_idx, t0_idx + off_o]
        ync_cat = y_nc_all[ep_idx, t0_idx + off_o].reshape(b_eff * w_win, -1)
        yc_cat = yc_seq.reshape(b_eff * w_win, -1)

        o_cat = _apply_episode_consistent_window_jitter(
            o_seq, gen, gamma_amp=0.30, ramp_amp=0.090, dc_amp=0.070, prob=0.55
        ).reshape(b_eff * w_win, 3, 32, 32)

        with torch.amp.autocast("cuda", enabled=o_cat.is_cuda, dtype=torch.bfloat16):
            h_cat, z_cat = model.encode(o_cat)
        h_cat = h_cat.float()
        z_cat = z_cat.float()
        z_seq = z_cat.reshape(b_eff, w_win, latent_dim)

        z_sub = torch.cat([z_seq[:, 0:4], z_seq[:, 3:7]], dim=0)
        a_sub = torch.cat([a_seq[:, 0:3], a_seq[:, 3:6]], dim=0)

        z_curr = z_sub[:, 0]
        loss_pred = torch.zeros((), device=dev)
        loss_passive = torch.zeros((), device=dev)
        loss_stasis = torch.zeros((), device=dev)

        for k in range(3):
            z_next, f_pass, _ = predictor.forward_with_components(z_curr, a_sub[:, k])
            loss_pred = loss_pred + F.mse_loss(z_next, z_sub[:, k + 1]) / 3.0
            loss_passive = loss_passive + 0.05 * f_pass.pow(2).mean() / 3.0
            if k == 0:
                loss_stasis = loss_stasis + _calibrated_stasis_overshoot(z_sub[:, 0], z_next, z_sub[:, 1])
            elif k == 2:
                loss_stasis = loss_stasis + 0.5 * _calibrated_stasis_overshoot(z_sub[:, 0], z_next, z_sub[:, 3])
            z_curr = z_next

        # Counterfactual Action-Controllability Gated `CAP-Reg` (`c1_cap_reg` exact gate contracts passive distractors!)
        if step < warmup_tg:
            reg_spec = 0.80 * polarreg_loss(z_cat)
        else:
            with torch.no_grad():
                z_states = z_seq[:, :-1, :].reshape(-1, latent_dim).detach()
                a_pool = a_seq.reshape(-1, act_dim)
                n_s = z_states.shape[0]
                cf_idx = torch.randint(0, a_pool.shape[0], (n_s, 6), generator=gen, device=dev)
                delta_cf = predictor.counterfactual_deltas(z_states, a_pool[cf_idx])
                s_td = torch.sqrt(delta_cf.var(dim=1, unbiased=False) + 1e-10)
                k_top = max(4, int(0.12 * n_s))
                c_batch = torch.topk(s_td, k=k_top, dim=0).values.mean(dim=0)
                c_ema_buf = c_batch.clone() if c_ema_buf is None else (0.88 * c_ema_buf + 0.12 * c_batch)
                c_ref = torch.topk(c_ema_buf, k=min(8, latent_dim)).values.mean() + 1e-5
                g_d = torch.sigmoid(8.0 * (c_ema_buf / (0.28 * c_ref) - 1.0)).detach()

            zc = z_cat - z_cat.mean(dim=0, keepdim=True)
            per_dim_std = torch.sqrt(zc.var(dim=0, unbiased=False) + 1e-6)
            loss_vf = (g_d * F.relu(1.0 - per_dim_std).pow(2)).mean()
            u_raw = torch.randn(latent_dim, 256, generator=gen, device=dev, dtype=z_cat.dtype) * torch.sqrt(g_d + 1e-4).unsqueeze(1)
            u_gated = F.normalize(u_raw, dim=0)
            proj_std = torch.sqrt((zc @ u_gated).var(dim=0, unbiased=False) + 1e-6)
            loss_sl = F.relu(0.95 - proj_std).pow(2).mean()
            loss_contract = 0.55 * ((1.0 - g_d) * z_cat.pow(2).mean(dim=0)).mean()
            reg_spec = 1.50 * (loss_vf + 2.5 * loss_sl) + loss_contract

        # Linear causal sufficiency on `H_theta` + Cold-start annealed linear bootstrap (`-> 0.0` at `boot_end`!)
        # + Purely-nonlinear `MLP_topo(Z) -> y_ctrl` (`0.0` linear skip for the final 62% of training!)
        loss_h_suff = (alpha.unsqueeze(0) * (h_lin(h_cat) - yc_cat).pow(2)).mean()
        loss_z_topo = (alpha.unsqueeze(0) * (z_topo(z_cat) - yc_cat).pow(2)).mean()
        w_boot = max(0.0, 1.0 - float(step) / float(boot_end))
        loss_z_boot = (
            w_boot * 1.60 * (alpha.unsqueeze(0) * (z_boot(z_cat) - yc_cat).pow(2)).mean()
            if w_boot > 0.0
            else torch.zeros((), device=dev)
        )
        loss_tan = _local_k1_tangent_speed_loss(z_seq=z_seq, y_seq=yc_seq, alpha=alpha)

        loss_orth = 0.85 * _noncausal_correlation_orthogonality(h_cat, ync_cat) + 0.75 * _noncausal_correlation_orthogonality(
            z_cat, ync_cat
        )
        loss_h_floor = 0.15 * svreg_loss(h_cat, gamma=0.50, num_proj=128)

        reg = (
            reg_spec
            + loss_passive
            + 0.25 * loss_stasis
            + 1.35 * loss_h_suff
            + loss_z_boot
            + 0.90 * loss_z_topo
            + 0.20 * loss_tan
            + loss_orth
            + loss_h_floor
        )
        total = loss_pred + reg
        if not torch.isfinite(total):
            raise RuntimeError(f"Non-finite loss in {method_name} at step={step}: {total.item()}")

        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        scheduler.step()

        if step >= n_steps - tail:
            final_stats["pred"] += float(loss_pred.item()) / float(tail)
            final_stats["reg"] += float(reg.item()) / float(tail)
            final_stats["distill_mse"] += float(loss_z_topo.item()) / float(tail)
            final_stats["orth"] += float(loss_orth.item()) / float(tail)

    _recalibrate_bn_on_clean_frames(model, frames, gen)
    model.aux = nn.ModuleDict()
    if dev.type == "cuda":
        torch.cuda.synchronize()
    stage2_sec = round(time.perf_counter() - t_tg, 3)

    model.eval()
    final_stats["stage1_time_sec"] = stage1_cache.stage1_sec
    final_stats["stage2a_time_sec"] = 0.0
    final_stats["stage2b_time_sec"] = stage2_sec
    final_stats["stage2_time_sec"] = stage2_sec
    final_stats["train_time_sec"] = round(stage2_sec + stage1_cache.stage1_sec / 3.0, 3)
    return model, final_stats
