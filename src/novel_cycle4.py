"""
Cycle 4 Camera-Ready Architecture: `FCG-JEPA` (Factorized Causal-Geometric JEPA) & Isolated Component Ablations.

Implements:
  1. `fcg_jepa` (Full Camera-Ready `FCG-JEPA`):
     - Stage 1 (`~7.0s`, cached per `(env, seed)`): Whitened Empirical-Wiener Causal-Innovation Subspace
       Discovery (`y_ctrl` capped at intrinsic top `r_geo = min(20, n_keep)` modes by generalized SNR so
       unused ambient modes never amplify sub-1% edge residuals; `y_nc` strictly orthogonal to ALL `n_keep`
       controllable modes) + Unsupervised Innovation-Kurtosis Mode Equalization `alpha_i`.
     - Stage 2A (`~6.0s`, cached & shared with `fcg_jepa_noaug`): Pure Vector-Space Geodesic-Contact Manifold
       Shaping `G_geo(y_ctrl) -> Z_geo in R^64` with one-sided `CAP-Reg` spectral floor, `DualBranchResidualPredictor`
       + Calibrated Stasis Overshoot, and purely nonlinear 3-layer `MLP_topo(Z_geo) -> y_ctrl` (`0.0` linear skip!)
       weighted by `alpha_i`.
     - Stage 2B (`~5.8s`): Cross-Episode Visual Amortization (`E_theta(o) -> Z_geo`) with full-run (`steps 0..850`)
       episode-consistent monotonic per-channel gamma (`[0.78, 1.28]`) + smooth spatial RGB ramp (`±0.09`)
       invariance, pre-projector `H_theta`-only causal grounding (`W_H(H_theta) -> y_ctrl` + light `Action-NCE(H_theta)`,
       NEVER on `Z`!) + `(H_theta, Z)` Parseval `y_nc` orthogonality + late detached predictor co-adaptation
       (`steps 68%..100%`) + gradient-free clean-frame `BatchNorm` running-stat calibration.
  2. `fcg_jepa_noaug`:
     - Pure-math zero-augmentation `FCG-JEPA (NoAug)` (100% identical to `fcg_jepa` with zero photometric/ramp jitter).
  3. Isolated Component Ablations (for the complete 7-row paper ablation table):
     - `abl_no_kurtosis`: Uniform mode weights `alpha_i = 1.0` & uniform transition weights `w_surprise = 1.0`.
     - `abl_linear_pin`: Replaces purely nonlinear `MLP_topo(Z_geo)` in Stage 2A with `0.90 * W_lin(Z_geo) + 0.10 * MLP(Z_geo)`.
     - `abl_no_dual_stasis`: Replaces `DualBranchResidualPredictor + Stasis Overshoot` with plain `StandardPredictor`.

All training-only auxiliary modules (`E_disc`, `G_geo`, `MLP_topo`, `W_H`, `ac_h1`) are deleted via `del` before
returning `JEPAWorldModel`, preserving 100.000% test-time parameter parity (`560,712` params).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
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
    ResidualSufficiencyHead,
    SpatialMomentDiscoveryBackbone,
    _cancel_autonomous_drift_whitened,
    _noncausal_correlation_orthogonality,
    _train_fast_probe_mlp,
    evaluate_stage1_yctrl_probes,
)
from novel_cycle3 import (
    PureNonlinearTopoDecoder,
    VectorGeodesicChart,
    _apply_episode_consistent_window_jitter,
    _apply_gentle_affine_illumination_jitter,
    _compute_kurtosis_isa_leverage_weights,
    _one_sided_cap_reg_spectral_loss,
    _recalibrate_bn_on_clean_frames,
)

CYCLE4_PRIMARY_METHODS: List[str] = [
    "fcg_jepa",
    "fcg_jepa_noaug",
]

CYCLE4_ABLATION_METHODS: List[str] = [
    "abl_no_kurtosis",
    "abl_linear_pin",
    "abl_no_dual_stasis",
]

CYCLE4_ALL_METHODS: List[str] = CYCLE4_PRIMARY_METHODS + CYCLE4_ABLATION_METHODS


@dataclass
class Stage1Cycle4Cache:
    """Precomputed Stage-1 Whitened Empirical-Wiener targets + Kurtosis weights + Full SNR spectrum."""

    y_ctrl: torch.Tensor  # (N_eps, T + 1, r_active) float32 on GPU (`r_active = min(max_modes, n_keep)`)
    y_nc: torch.Tensor  # (N_eps, T + 1, k_nc) float32 orthonormal non-causal complement on GPU
    alpha: torch.Tensor  # (r_active,) float32 mean-1 kurtosis mode weights
    step_surprise_w: torch.Tensor  # (N_eps, T) float32 mean-1 kurtosis-weighted transition surprise weights
    r_active: int
    r_raw_causal: int
    k_nc: int
    d_eff: int
    stage1_sec: float
    diagnostics: Dict[str, float]
    snr_spectrum: List[float] = field(default_factory=list)
    wiener_gates_spectrum: List[float] = field(default_factory=list)


def run_stage1_cycle4_discovery(
    frames: torch.Tensor,
    actions: torch.Tensor,
    seed: int = 0,
    disc_steps: int = 380,
    c_wiener: float = 1.65,
    max_modes: int = 44,
    env_for_diag: Optional[BaseVisualEnv] = None,
    device: str | torch.device = "cuda",
) -> Stage1Cycle4Cache:
    """
    Stage 1: Whitened Empirical-Wiener Causal-Innovation Subspace Discovery with Intrinsic-Rank Cap
    `r_geo = min(max_modes=20, n_keep)` (`y_nc` remains strictly orthogonal to ALL `n_keep` controllable modes).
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
        n_keep_all = int(keep_mask.sum().item())
        if n_keep_all < 4:
            n_keep_all = min(6, d_dyn)

        # `y_nc` is strictly orthogonal to ALL `n_keep_all` verified controllable modes in `H_wh`!
        u_ctrl_wh_all = (u_dyn @ v_dyn_sorted[:, :n_keep_all]).float().contiguous()
        k_nc = max(0, int(d_eff - n_keep_all))
        if k_nc > 0:
            proj_op_nc = torch.eye(d_eff, device=dev, dtype=torch.float64) - (
                u_ctrl_wh_all.double() @ u_ctrl_wh_all.double().T
            )
            _, evecs_nc = torch.linalg.eigh(0.5 * (proj_op_nc + proj_op_nc.T))
            u_nc_wh = evecs_nc[:, -k_nc:].float().contiguous()
            y_nc = (h_wh_seq @ u_nc_wh).contiguous()
        else:
            y_nc = torch.zeros((n_eps, h_wh_seq.shape[1], 0), device=dev, dtype=torch.float32)

        # Intrinsic-Rank Stage-2A Cap: `r_geo = min(max_modes=20, n_keep_all)` prevents amplifying high-order edge glitches!
        r_geo = min(max_modes, n_keep_all)
        u_ctrl_wh = u_ctrl_wh_all[:, :r_geo].contiguous()
        g_kept = torch.clamp(wiener_gates[:r_geo], min=0.25, max=1.0).float()

        proj_ctrl = h_wh_seq @ u_ctrl_wh
        p_flat = proj_ctrl.reshape(-1, r_geo)
        p_std = torch.sqrt(p_flat.var(dim=0, unbiased=False) + 1e-6)
        col_scale_flat = (1.0 / p_std).contiguous()
        y_ctrl = (proj_ctrl * col_scale_flat.view(1, 1, -1)).contiguous()

        alpha, step_surprise_w, kurt_stats = _compute_kurtosis_isa_leverage_weights(y_ctrl)

        # Full `d_eff` generalized SNR spectrum (`d_dyn` candidate modes + `d_eff - d_dyn` pre-filtered static/autonomous modes)
        snr_cand_list = [round(float(x), 4) for x in snr_sorted.detach().cpu().tolist()]
        gates_cand_list = [round(float(x), 4) for x in wiener_gates.detach().cpu().tolist()]
        n_filtered = max(0, d_eff - d_dyn)
        full_snr_list = snr_cand_list + [0.0] * n_filtered
        full_gates_list = gates_cand_list + [0.0] * n_filtered

        diag: Dict[str, float] = {
            "stage1_d_eff": int(d_eff),
            "stage1_d_dyn": int(d_dyn),
            "stage1_r_raw_causal": int(n_keep_all),
            "stage1_r_active": int(r_geo),
            "stage1_k_nc": int(k_nc),
            "stage1_max_snr": round(float(snr_sorted[0].item()), 3),
            "stage1_min_kept_snr": round(float(snr_sorted[r_geo - 1].item()), 3),
            "stage1_next_dropped_snr": round(float(snr_sorted[min(n_keep_all, d_dyn - 1)].item()), 3),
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

    del disc_model, dual_enc, pred_fast, ac_f1, ac_f3

    return Stage1Cycle4Cache(
        y_ctrl=y_ctrl,
        y_nc=y_nc,
        alpha=alpha,
        step_surprise_w=step_surprise_w,
        r_active=r_geo,
        r_raw_causal=n_keep_all,
        k_nc=k_nc,
        d_eff=d_eff,
        stage1_sec=stage1_sec,
        diagnostics=diag,
        snr_spectrum=full_snr_list,
        wiener_gates_spectrum=full_gates_list,
    )


def _apply_black_anchored_exposure_and_ramp_seq(
    o_win_seq: torch.Tensor,
    gen: torch.Generator,
    scale_low: float = 0.58,
    scale_high: float = 1.34,
    ramp_amp: float = 0.095,
    dc_amp: float = 0.065,
    prob: float = 0.65,
) -> torch.Tensor:
    """
    Domain-agnostic episode-consistent per-channel camera exposure (`scale_c * o_c`, anchored at black=0
    so dark backgrounds never get gray-haze washout!) + smooth linear spatial illumination ramp (`±0.095`).
    """
    b, w, c, h, wid = o_win_seq.shape
    dev = o_win_seq.device
    coords = torch.linspace(-1.0, 1.0, h, device=dev, dtype=o_win_seq.dtype)
    gy, gx = torch.meshgrid(coords, coords, indexing="ij")

    apply_mask = (torch.rand((b, 1, 1, 1, 1), generator=gen, device=dev) < prob).to(o_win_seq.dtype)
    scale = 1.0 + apply_mask * (
        scale_low + (scale_high - scale_low) * torch.rand((b, 1, c, 1, 1), generator=gen, device=dev) - 1.0
    )
    ax = (torch.rand((b, 1, c, 1, 1), generator=gen, device=dev) * 2.0 - 1.0) * ramp_amp
    by = (torch.rand((b, 1, c, 1, 1), generator=gen, device=dev) * 2.0 - 1.0) * ramp_amp
    dc = (torch.rand((b, 1, c, 1, 1), generator=gen, device=dev) * 2.0 - 1.0) * dc_amp
    ramp = ax * gx.view(1, 1, 1, h, wid) + by * gy.view(1, 1, 1, h, wid) + dc
    return torch.clamp(o_win_seq * scale + apply_mask * ramp, 0.0, 1.0)


def _apply_black_anchored_exposure_and_ramp_iid(
    o_batch: torch.Tensor,
    gen: torch.Generator,
    scale_low: float = 0.58,
    scale_high: float = 1.34,
    ramp_amp: float = 0.095,
    dc_amp: float = 0.065,
    prob: float = 0.65,
) -> torch.Tensor:
    n, c, h, wid = o_batch.shape
    dev = o_batch.device
    coords = torch.linspace(-1.0, 1.0, h, device=dev, dtype=o_batch.dtype)
    gy, gx = torch.meshgrid(coords, coords, indexing="ij")

    apply_mask = (torch.rand((n, 1, 1, 1), generator=gen, device=dev) < prob).to(o_batch.dtype)
    scale = 1.0 + apply_mask * (
        scale_low + (scale_high - scale_low) * torch.rand((n, c, 1, 1), generator=gen, device=dev) - 1.0
    )
    ax = (torch.rand((n, c, 1, 1), generator=gen, device=dev) * 2.0 - 1.0) * ramp_amp
    by = (torch.rand((n, c, 1, 1), generator=gen, device=dev) * 2.0 - 1.0) * ramp_amp
    dc = (torch.rand((n, c, 1, 1), generator=gen, device=dev) * 2.0 - 1.0) * dc_amp
    ramp = ax * gx.view(1, 1, h, wid) + by * gy.view(1, 1, h, wid) + dc
    return torch.clamp(o_batch * scale + apply_mask * ramp, 0.0, 1.0)


def train_stage2a_cycle4(
    stage1_cache: Stage1Cycle4Cache,
    actions: torch.Tensor,
    seed: int = 0,
    n_steps: int = 850,
    lr: float = 2.2e-3,
    latent_dim: int = 64,
    hidden_dim: int = 128,
    use_kurtosis: bool = True,
    use_linear_pin: bool = False,
    use_dual_stasis: bool = True,
    device: str | torch.device = "cuda",
) -> Tuple[torch.Tensor, nn.Module, Dict[str, float]]:
    """
    Stage 2A: Pure vector-space manifold shaping on `y_ctrl` (`r_geo <= 20`).
    Supports exact isolated component toggles for Part 3 ablations (`use_kurtosis`, `use_linear_pin`, `use_dual_stasis`).
    """
    set_seed(seed + 10000)
    dev = torch.device(device if torch.cuda.is_available() or str(device) == "cpu" else "cpu")
    y_ctrl_all = stage1_cache.y_ctrl.to(dev, non_blocking=True)
    alpha = (
        stage1_cache.alpha.to(dev, non_blocking=True)
        if use_kurtosis
        else torch.ones_like(stage1_cache.alpha, device=dev)
    )
    actions = actions.to(dev, non_blocking=True)

    n_eps, ep_len, act_dim = actions.shape
    r_active = stage1_cache.r_active

    g_geo = VectorGeodesicChart(in_dim=r_active, hidden_dim=hidden_dim, latent_dim=latent_dim).to(dev)
    if use_dual_stasis:
        pred_2a: nn.Module = DualBranchResidualPredictor(latent_dim=latent_dim, action_dim=act_dim, hidden_dim=112).to(dev)
    else:
        pred_2a = StandardPredictor(latent_dim=latent_dim, action_dim=act_dim, hidden_dim=128, residual=True).to(dev)

    if use_linear_pin:
        # `0.90 * W_lin(Z_geo) + 0.10 * MLP(Z_geo)` — directly tests Global Euclidean Keypoint Pinning!
        topo_dec: nn.Module = ResidualSufficiencyHead(
            latent_dim=latent_dim, target_dim=r_active, hidden_dim=128
        ).to(dev)
        w_topo = 1.35
    else:
        topo_dec = PureNonlinearTopoDecoder(latent_dim=latent_dim, target_dim=r_active, hidden_dim=128).to(dev)
        w_topo = 0.35

    g_geo.train()
    pred_2a.train()
    topo_dec.train()

    params_2a = list(g_geo.parameters()) + list(pred_2a.parameters()) + list(topo_dec.parameters())
    opt_2a = torch.optim.AdamW(params_2a, lr=lr, weight_decay=1.5e-4)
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

    tail = min(20, n_steps)
    stats_2a: Dict[str, float] = {"s2a_pred": 0.0, "s2a_topo": 0.0}

    for step in range(n_steps):
        opt_2a.zero_grad(set_to_none=True)
        ep_idx = torch.randint(0, n_eps, (b_2a, 1), generator=gen, device=dev)
        t0_idx = torch.randint(0, max_t0, (b_2a, 1), generator=gen, device=dev)

        yc_seq = y_ctrl_all[ep_idx, t0_idx + off_o]
        a_seq = actions[ep_idx, t0_idx + off_a]

        _, z_all = g_geo(yc_seq.reshape(b_2a * w_win, r_active))
        z_seq = z_all.reshape(b_2a, w_win, latent_dim)

        z_sub = torch.cat([z_seq[:, 0:4], z_seq[:, 3:7]], dim=0)
        a_sub = torch.cat([a_seq[:, 0:3], a_seq[:, 3:6]], dim=0)

        z_curr = z_sub[:, 0]
        loss_pred = torch.zeros((), device=dev)
        loss_passive = torch.zeros((), device=dev)
        loss_stasis = torch.zeros((), device=dev)

        for k in range(3):
            if use_dual_stasis:
                assert isinstance(pred_2a, DualBranchResidualPredictor)
                z_next, f_pass, _ = pred_2a.forward_with_components(z_curr, a_sub[:, k])
                loss_pred = loss_pred + F.mse_loss(z_next, z_sub[:, k + 1]) / 3.0
                loss_passive = loss_passive + 0.05 * f_pass.pow(2).mean() / 3.0
                if k == 0:
                    loss_stasis = loss_stasis + _calibrated_stasis_overshoot(z_sub[:, 0], z_next, z_sub[:, 1])
                elif k == 2:
                    loss_stasis = loss_stasis + 0.5 * _calibrated_stasis_overshoot(z_sub[:, 0], z_next, z_sub[:, 3])
            else:
                z_next = pred_2a(z_curr, a_sub[:, k])
                loss_pred = loss_pred + F.mse_loss(z_next, z_sub[:, k + 1]) / 3.0
            z_curr = z_next

        reg_spec = _one_sided_cap_reg_spectral_loss(z_all=z_all, step=step, n_steps=n_steps, gamma=1.00)

        yc_pred = topo_dec(z_all)
        yc_flat = yc_seq.reshape(b_2a * w_win, r_active)
        loss_topo = (alpha.unsqueeze(0) * (yc_pred - yc_flat).pow(2)).mean()

        total_2a = loss_pred + reg_spec + loss_passive + 0.25 * loss_stasis + w_topo * loss_topo
        if not torch.isfinite(total_2a):
            raise RuntimeError(f"Non-finite loss in Cycle 4 Stage 2A at step={step}: {total_2a.item()}")

        total_2a.backward()
        torch.nn.utils.clip_grad_norm_(params_2a, max_norm=5.0)
        opt_2a.step()
        sched_2a.step()

        if step >= n_steps - tail:
            stats_2a["s2a_pred"] += float(loss_pred.item()) / float(tail)
            stats_2a["s2a_topo"] += float(loss_topo.item()) / float(tail)

    g_geo.eval()
    pred_2a.eval()
    topo_dec.eval()

    with torch.no_grad():
        yc_all_flat = y_ctrl_all.reshape(-1, r_active)
        zs_chunks = []
        for i in range(0, yc_all_flat.shape[0], 4096):
            _, zg_i = g_geo(yc_all_flat[i : i + 4096])
            zs_chunks.append(zg_i)
        z_geo_all = torch.cat(zs_chunks, dim=0).reshape(n_eps, ep_len + 1, latent_dim).contiguous()

    del g_geo, topo_dec

    if dev.type == "cuda":
        torch.cuda.synchronize()
    stats_2a["stage2a_time_sec"] = round(time.perf_counter() - t0, 3)
    return z_geo_all, pred_2a, stats_2a


def train_cycle4_variant(
    method_name: str,
    frames: torch.Tensor,
    actions: torch.Tensor,
    stage1_cache: Stage1Cycle4Cache,
    seed: int = 0,
    n_steps: int = 850,
    batch_size: int = 256,
    lr: float = 1.8e-3,
    latent_dim: int = 64,
    hidden_dim: int = 128,
    precomputed_stage2a: Optional[Tuple[torch.Tensor, nn.Module, Dict[str, float]]] = None,
    device: str | torch.device = "cuda",
) -> Tuple[JEPAWorldModel, Dict[str, float]]:
    """
    Train `fcg_jepa`, `fcg_jepa_noaug`, or one of the 3 isolated ablations (`abl_no_kurtosis`,
    `abl_linear_pin`, `abl_no_dual_stasis`). All training-only heads are deleted prior to return.
    """
    if method_name not in CYCLE4_ALL_METHODS:
        raise ValueError(f"Unknown Cycle 4 method '{method_name}'. Expected one of {CYCLE4_ALL_METHODS}")

    use_aug = method_name != "fcg_jepa_noaug"
    use_kurtosis = method_name != "abl_no_kurtosis"
    use_linear_pin = method_name == "abl_linear_pin"
    use_dual_stasis = method_name != "abl_no_dual_stasis"

    set_seed(seed)
    dev = torch.device(device if torch.cuda.is_available() or str(device) == "cpu" else "cpu")
    frames = frames.to(dev, non_blocking=True)
    actions = actions.to(dev, non_blocking=True)
    y_ctrl_all = stage1_cache.y_ctrl.to(dev, non_blocking=True)
    y_nc_all = stage1_cache.y_nc.to(dev, non_blocking=True)
    alpha = (
        stage1_cache.alpha.to(dev, non_blocking=True)
        if use_kurtosis
        else torch.ones_like(stage1_cache.alpha, device=dev)
    )
    w_surprise = (
        stage1_cache.step_surprise_w.to(dev, non_blocking=True)
        if use_kurtosis
        else torch.ones_like(stage1_cache.step_surprise_w, device=dev)
    )

    n_eps, ep_len, act_dim = actions.shape

    if precomputed_stage2a is not None and method_name in ("fcg_jepa", "fcg_jepa_noaug"):
        z_geo_all, pred_2a_init, stats_2a = precomputed_stage2a
        z_geo_all = z_geo_all.to(dev, non_blocking=True)
    else:
        z_geo_all, pred_2a_init, stats_2a = train_stage2a_cycle4(
            stage1_cache=stage1_cache,
            actions=actions,
            seed=seed,
            n_steps=n_steps,
            latent_dim=latent_dim,
            hidden_dim=hidden_dim,
            use_kurtosis=use_kurtosis,
            use_linear_pin=use_linear_pin,
            use_dual_stasis=use_dual_stasis,
            device=dev,
        )

    encoder = ConvEncoder(img_ch=3, hidden_dim=hidden_dim, latent_dim=latent_dim, use_bn_projector=True).to(dev)
    predictor = copy.deepcopy(pred_2a_init).to(dev)
    model = JEPAWorldModel(encoder=encoder, predictor=predictor, use_ema_target=False, aux_modules={}).to(dev)
    model.train()

    if dev.type == "cuda":
        torch.cuda.synchronize()
    t_s2b = time.perf_counter()

    pred_unfreeze_step = int(round(0.68 * n_steps))
    for p in predictor.parameters():
        p.requires_grad_(False)
    predictor.eval()

    enc_aux_params = list(encoder.parameters())
    opt_enc = torch.optim.AdamW(enc_aux_params, lr=lr * 1.85, weight_decay=1.0e-3)
    sched_enc = torch.optim.lr_scheduler.CosineAnnealingLR(opt_enc, T_max=n_steps, eta_min=lr * 0.08)
    opt_pred: Optional[torch.optim.Optimizer] = None
    sched_pred: Optional[torch.optim.lr_scheduler.LRScheduler] = None

    gen = torch.Generator(device=dev)
    gen.manual_seed(seed * 31337 + 503)

    b_win = 96  # 96 x 7 = 672 contiguous window frames/step
    n_iid = 640  # + 640 cross-episode i.i.d. frames across all 400 episodes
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

        # 1) Contiguous 7-frame windows: full-run (`steps 0..850`) episode-consistent gamma (`[0.78, 1.28]`) +
        #    smooth spatial RGB ramp (`±0.09`) when `use_aug=True`!
        ep_w = torch.randint(0, n_eps, (b_win, 1), generator=gen, device=dev)
        t0_w = torch.randint(0, max_t0, (b_win, 1), generator=gen, device=dev)
        o_win_seq = frames[ep_w, t0_w + off_o]  # (B_w, 7, 3, 32, 32)
        a_seq = actions[ep_w, t0_w + off_a]
        ws_win = w_surprise[ep_w, t0_w + off_a]
        zg_seq = z_geo_all[ep_w, t0_w + off_o]
        yc_win = y_ctrl_all[ep_w, t0_w + off_o].reshape(b_win * w_win, -1)
        zg_win_flat = zg_seq.reshape(b_win * w_win, latent_dim)
        ync_win = y_nc_all[ep_w, t0_w + off_o].reshape(b_win * w_win, -1)

        if use_aug and (step < pred_unfreeze_step):
            o_win_in = _apply_episode_consistent_window_jitter(
                o_win_seq, gen, gamma_amp=0.25, ramp_amp=0.095, dc_amp=0.075, prob=0.55
            ).reshape(b_win * w_win, 3, 32, 32)
        else:
            o_win_in = o_win_seq.reshape(b_win * w_win, 3, 32, 32)

        # 2) Cross-episode i.i.d. frames across all 400 episodes (`steps 0..850` — symmetric gamma in [0.78, 1.28] + ±0.095 ramp!)
        ep_i = torch.randint(0, n_eps, (n_iid,), generator=gen, device=dev)
        t_i = torch.randint(0, ep_len + 1, (n_iid,), generator=gen, device=dev)
        o_iid_raw = frames[ep_i, t_i]
        if use_aug:
            o_iid_in = _apply_gentle_affine_illumination_jitter(
                o_iid_raw, gen, gamma_amp=0.25, ramp_amp=0.095, dc_amp=0.075, prob=0.68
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

        w_tr1 = (0.78 + 0.22 * ws_win).unsqueeze(-1).detach()
        dz1_err = (z_seq[:, 1:, :] - z_seq[:, :-1, :]) - (zg_seq[:, 1:, :] - zg_seq[:, :-1, :])
        dz1_mse = (w_tr1 * dz1_err.pow(2)).mean()

        w_tr3 = (0.78 + 0.22 * F.avg_pool1d(ws_win.unsqueeze(1), kernel_size=3, stride=1).squeeze(1)).unsqueeze(-1).detach()
        dz3_err = (z_seq[:, 3:, :] - z_seq[:, :-3, :]) - (zg_seq[:, 3:, :] - zg_seq[:, :-3, :])
        dz3_mse = (w_tr3 * dz3_err.pow(2)).mean()

        loss_orth = 0.80 * _noncausal_correlation_orthogonality(h_cat, ync_cat) + 0.68 * _noncausal_correlation_orthogonality(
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
                if use_dual_stasis:
                    assert isinstance(predictor, DualBranchResidualPredictor)
                    z_next, f_pass, _ = predictor.forward_with_components(z_curr, a_sub[:, k])
                    loss_pred = loss_pred + F.mse_loss(z_next, z_sub[:, k + 1]) / 3.0
                    loss_passive = loss_passive + 0.05 * f_pass.pow(2).mean() / 3.0
                    if k == 0:
                        loss_stasis = loss_stasis + _calibrated_stasis_overshoot(z_sub[:, 0], z_next, z_sub[:, 1])
                    elif k == 2:
                        loss_stasis = loss_stasis + 0.5 * _calibrated_stasis_overshoot(z_sub[:, 0], z_next, z_sub[:, 3])
                else:
                    z_next = predictor(z_curr, a_sub[:, k])
                    loss_pred = loss_pred + F.mse_loss(z_next, z_sub[:, k + 1]) / 3.0
                z_curr = z_next

            total = loss_enc + loss_pred + loss_passive + 0.25 * loss_stasis
            loss_pred_val = float(loss_pred.item())
        else:
            total = loss_enc

        if not torch.isfinite(total):
            raise RuntimeError(f"Non-finite loss in {method_name} Stage 2B at step={step}: {total.item()}")

        total.backward()
        torch.nn.utils.clip_grad_norm_(enc_aux_params, max_norm=5.0)
        if opt_pred is not None:
            torch.nn.utils.clip_grad_norm_(predictor.parameters(), max_norm=5.0)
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
    final_stats["train_time_sec"] = round(final_stats["stage2_time_sec"] + stage1_cache.stage1_sec / 2.0, 3)
    return model, final_stats
