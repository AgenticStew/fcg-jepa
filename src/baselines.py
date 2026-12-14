"""
Faithful 2026 JEPA World Model Baseline Objectives and GPU Training Loop.

Implemented Baselines:
1. `ema_stopgrad`: EMA target encoder (tau=0.99) + stop-gradient prediction MSE.
2. `sigreg`:       LeWorldModel (arXiv:2603.19312) — MSE + Epps-Pulley SIGReg (M=256 projections).
3. `sigreg_sadl`:  SIGReg + SADL (arXiv:2611.21596) — one-sided demand-supply penalty on encoder H.
4. `polarreg`:     PolarReg (arXiv:2611.31216) — decoupled radial chi_d quantile matching + S^{d-1} directional uniformity.
5. `svreg`:        Plain SVReg (arXiv:2611.35007) — one-sided sliced variance floor ReLU(gamma - std(Z @ u))^2.
6. `slow_svreg`:   Slow SVReg (arXiv:2611.35007) — SVReg + 50% slow-channel partition + R_slow + GatedResidualPredictor(c0=0.1).
7. `ac_mtm`:       AC-MTM (arXiv:2608.17542) — prediction MSE + training-only contrastive inverse dynamics (Action-NCE).
8. `motion_jepa`:  MotionJEPA / DISReg (arXiv:2609.23881) — SVReg + pixel-diff encoder DiffEnc(o_{t+1}-o_t) matched by DiffPred(z_t, z_{t+1}).
9. `tc_lewm`:      TC-LeWM (arXiv:2607.26924) — Temporally Centered SIGReg on local trajectory window residuals r_t = z_t - mean_W(z).
"""

from __future__ import annotations

import time
from typing import Dict, List, Tuple

import numpy as np
from scipy.stats import chi as scipy_chi
import torch
import torch.nn as nn
import torch.nn.functional as F

from envs import set_seed
from models import (
    ActionContrastiveHead,
    ConvEncoder,
    GatedResidualPredictor,
    JEPAWorldModel,
    MotionDiffModule,
    StandardPredictor,
)

BASELINE_NAMES: List[str] = [
    "ema_stopgrad",
    "sigreg",
    "sigreg_sadl",
    "polarreg",
    "svreg",
    "slow_svreg",
    "ac_mtm",
    "motion_jepa",
    "tc_lewm",
]

_CHI_QUANTILE_CACHE: Dict[Tuple[int, int, str], torch.Tensor] = {}


def _get_chi_quantiles(n: int, d: int, device: torch.device) -> torch.Tensor:
    key = (n, d, str(device))
    if key not in _CHI_QUANTILE_CACHE:
        probs = (np.arange(n, dtype=np.float64) + 0.5) / float(n)
        q = scipy_chi.ppf(probs, df=d).astype(np.float32)
        _CHI_QUANTILE_CACHE[key] = torch.from_numpy(q).to(device)
    return _CHI_QUANTILE_CACHE[key]


def epps_pulley_sigreg_loss(z: torch.Tensor, num_proj: int = 256) -> torch.Tensor:
    """
    Epps-Pulley Sketched Isotropic Gaussian Regularizer (SIGReg, Balestriero & LeCun / LeWorldModel arXiv:2603.19312).
    Projects Z onto M=256 random unit directions and integrates squared characteristic-function deviation
    from N(0, 1) weighted by w(t) = exp(-t^2 / 2).
    """
    _, d = z.shape
    u = F.normalize(torch.randn(d, num_proj, device=z.device, dtype=z.dtype), dim=0)
    proj = z @ u  # (N, M)

    t = torch.linspace(0.2, 3.0, 16, device=z.device, dtype=z.dtype)  # (16,)
    w = torch.exp(-0.5 * t.pow(2))
    phi_0 = torch.exp(-0.5 * t.pow(2))

    pt = proj.unsqueeze(-1) * t  # (N, M, 16)
    cos_emp = torch.cos(pt).mean(dim=0)  # (M, 16)
    sin_emp = torch.sin(pt).mean(dim=0)  # (M, 16)

    cf_err = (cos_emp - phi_0).pow(2) + sin_emp.pow(2)
    return (w * cf_err).sum(dim=-1).mean()


def tc_sigreg_loss(z_seq: torch.Tensor, num_proj: int = 256) -> torch.Tensor:
    """
    Temporally Centered SIGReg (TC-LeWM, Liu et al., arXiv:2607.26924, Jul 2026):
    Decomposes z_{e,t} = z_bar_e + r_{e,t} over a contiguous trajectory window W >= 8 and applies
    Epps-Pulley SIGReg exclusively to the temporally centered residuals r_{e,t} = z_{e,t} - mean_W(z_e).
    """
    assert z_seq.ndim == 3 and z_seq.shape[1] >= 8, f"tc_sigreg_loss expects window W>=8, got {z_seq.shape}"
    r_seq = z_seq - z_seq.mean(dim=1, keepdim=True)
    r_flat = r_seq.reshape(-1, z_seq.shape[-1])
    return epps_pulley_sigreg_loss(r_flat, num_proj=num_proj)


def sadl_supply_loss(
    h: torch.Tensor,
    z_detached: torch.Tensor,
    sigreg_val_detached: torch.Tensor,
    eps: float = 1e-4,
) -> torch.Tensor:
    """
    Supply And Demand Loss (SADL, arXiv:2611.21596):
        S(H, sg(Z)) = [log((q + eps) / (k + eps))]_+^2
    where demand capacity q = sqrt(q_reg * q_exc) is measured on sg(Z), and supply capacity
    k = min(k_exc(H), k_tr(H, sg(Z))) combines encoder effective rank/excitation and H->Z canonical transmission.
    """
    n, d_h = h.shape
    d_z = z_detached.shape[1]
    denom = float(max(1, n - 1))

    z_sg = z_detached.detach()
    zc = z_sg - z_sg.mean(dim=0, keepdim=True)
    cz = (zc.T @ zc) / denom
    tr_cz = torch.trace(cz)
    erank_z = tr_cz.pow(2) / (cz.pow(2).sum() + 1e-8)
    std_gate_z = torch.tanh(torch.sqrt(tr_cz / float(d_z) + 1e-8))
    q_exc = erank_z * std_gate_z
    q_reg = float(d_z) * torch.exp(-0.5 * sigreg_val_detached.detach())
    q = torch.sqrt(torch.clamp(q_reg * q_exc, min=1e-8))

    hc = h - h.mean(dim=0, keepdim=True)
    ch = (hc.T @ hc) / denom
    tr_ch = torch.trace(ch)
    erank_h = tr_ch.pow(2) / (ch.pow(2).sum() + 1e-8)
    mean_var_h = tr_ch / float(d_h)
    # Cap excitation capacity in bottleneck units [0, d_z] and gate by variance scale
    k_exc = torch.clamp(erank_h, max=float(d_z)) * (mean_var_h / (mean_var_h + 0.05))

    eye_h = torch.eye(d_h, device=h.device, dtype=h.dtype)
    eye_z = torch.eye(d_z, device=h.device, dtype=h.dtype)
    chz = (hc.T @ zc) / denom
    a_mat = torch.linalg.solve(ch + 1e-2 * eye_h, chz)  # (d_h, d_z)
    b_mat = torch.linalg.solve(cz + 1e-2 * eye_z, chz.T)  # (d_z, d_h)
    k_tr = torch.clamp((a_mat * b_mat.T).sum(), min=0.0, max=float(d_z))

    k = torch.minimum(k_exc, k_tr)
    ratio_log = torch.log((q + eps) / (k + eps))
    return F.relu(ratio_log).pow(2)


def polarreg_loss(z: torch.Tensor) -> torch.Tensor:
    """
    PolarReg (Das & Chaudhari, arXiv:2611.31216):
    Decoupled polar marginals without forcing norm-direction statistical independence:
      1. Radial marginal: sorted ||z_i||_2 matched to theoretical chi_d quantiles.
      2. Directional marginal: unit directions z_hat = z / ||z|| uniform on S^{d-1}.
    """
    n, d = z.shape
    norms = torch.linalg.norm(z, dim=-1)
    norms_sorted, _ = torch.sort(norms)
    target_q = _get_chi_quantiles(n, d, z.device)
    loss_radial = F.mse_loss(norms_sorted, target_q) / float(d)

    z_hat = z / (norms.unsqueeze(-1) + 1e-6)
    mean_dir = z_hat.mean(dim=0).pow(2).sum()
    cov_dir = (float(d) / float(n)) * (z_hat.T @ z_hat)
    eye_d = torch.eye(d, device=z.device, dtype=z.dtype)
    cov_unif = (cov_dir - eye_d).pow(2).mean()

    # Subsample up to 256 vectors for fast O(N^2) hyperspherical Wang-Isola potential
    z_sub = z_hat[:256]
    m = z_sub.shape[0]
    sq_dist = torch.cdist(z_sub, z_sub).pow(2)
    mask = ~torch.eye(m, dtype=torch.bool, device=z.device)
    unif_pot = torch.log(torch.exp(-2.0 * sq_dist[mask]).mean() + 1e-8)

    loss_dir = mean_dir + cov_unif + 0.25 * (unif_pot + 2.0)
    return loss_radial + loss_dir


def svreg_loss(z: torch.Tensor, gamma: float = 1.0, num_proj: int = 512) -> torch.Tensor:
    """
    Plain Sliced Variance Regularization (SVReg, Ren et al., arXiv:2611.35007):
        E_u [ ReLU(gamma - std(Z @ u))^2 ]
    with unit per-channel scale anchoring so low-rank subspaces cannot satisfy the 1D variance
    floor via norm inflation across random projections on S^{d-1}.
    """
    _, d = z.shape
    zc = z - z.mean(dim=0, keepdim=True)
    u = F.normalize(torch.randn(d, num_proj, device=z.device, dtype=z.dtype), dim=0)
    proj = zc @ u
    proj_std = torch.sqrt(proj.var(dim=0, unbiased=False) + 1e-6)
    floor_loss = F.relu(gamma - proj_std).pow(2).mean()

    per_dim_std = torch.sqrt(zc.var(dim=0, unbiased=False) + 1e-6)
    scale_loss = (per_dim_std - gamma).pow(2).mean() + 0.05 * z.mean(dim=0).pow(2).mean()
    return 6.0 * floor_loss + scale_loss


def slow_channel_loss(b_t: torch.Tensor, b_next: torch.Tensor) -> torch.Tensor:
    """
    Variance-normalized slowness penalty on manual slow-channel partition b (Ren et al., arXiv:2611.35007):
        R_slow(b) = E_t ||b_{t+1} - b_t||^2 / (2 * tr Var(b))
    with clamped per-channel variance denominator to prevent outlier-norm gaming.
    """
    diff_sq = (b_next - b_t).pow(2).sum(dim=-1).mean()
    b_all = torch.cat([b_t, b_next], dim=0)
    per_ch_var = torch.clamp(b_all.var(dim=0, unbiased=False), max=1.35)
    tr_var = per_ch_var.sum()
    return diff_sq / (2.0 * tr_var + 1e-6)


def action_nce_loss(
    ac_head: ActionContrastiveHead,
    z_t: torch.Tensor,
    z_next: torch.Tensor,
    a_t: torch.Tensor,
    temperature: float = 0.12,
) -> torch.Tensor:
    """
    Action-NCE contrastive inverse dynamics loss (AC-MTM, Boylan & Hokamp, arXiv:2608.17542).
    Identifies executed action a_t from transition (z_t, z_{t+1}) across batch negatives.
    """
    b = z_t.shape[0]
    u, v = ac_head(z_t, z_next, a_t)
    logits = (u @ v.T) / temperature

    # Mask near-identical continuous actions from acting as false negatives
    with torch.no_grad():
        act_dist = torch.cdist(a_t, a_t)
        eye_mask = torch.eye(b, dtype=torch.bool, device=z_t.device)
        false_neg = (act_dist < 0.008) & (~eye_mask)
    logits = logits.masked_fill(false_neg, -1e4)

    labels = torch.arange(b, device=z_t.device)
    return F.cross_entropy(logits, labels)


def motion_disreg_loss(
    motion_mod: MotionDiffModule,
    o_t: torch.Tensor,
    o_next: torch.Tensor,
    z_t: torch.Tensor,
    z_next: torch.Tensor,
) -> torch.Tensor:
    """
    MotionJEPA / DISReg dynamic pixel-difference loss (Karmann et al., arXiv:2609.23881):
    Matches DiffPred(z_t, z_{t+1}) to non-collapsed DiffEnc(o_{t+1} - o_t).
    """
    d_pix = motion_mod.encode_pixel_diff(o_t, o_next)
    d_lat = motion_mod.predict_latent_diff(z_t, z_next)
    loss_diff_reg = svreg_loss(d_pix, gamma=1.0, num_proj=128)
    loss_align = F.mse_loss(d_lat, d_pix.detach()) + 0.25 * F.mse_loss(d_lat.detach(), d_pix)
    return loss_align + loss_diff_reg


def build_baseline_model(
    baseline_name: str,
    latent_dim: int = 64,
    hidden_dim: int = 128,
    action_dim: int = 2,
    device: str | torch.device = "cuda",
) -> JEPAWorldModel:
    """Instantiate modular JEPAWorldModel configured for one of the 9 Cycle 0 baselines."""
    if baseline_name not in BASELINE_NAMES:
        raise ValueError(f"Unknown baseline '{baseline_name}'. Expected one of {BASELINE_NAMES}")

    encoder = ConvEncoder(img_ch=3, hidden_dim=hidden_dim, latent_dim=latent_dim, use_bn_projector=True)

    if baseline_name == "slow_svreg":
        predictor: nn.Module = GatedResidualPredictor(
            latent_dim=latent_dim, action_dim=action_dim, hidden_dim=128, c0=0.1
        )
    else:
        predictor = StandardPredictor(
            latent_dim=latent_dim, action_dim=action_dim, hidden_dim=128, residual=False
        )

    use_ema = baseline_name == "ema_stopgrad"
    aux: Dict[str, nn.Module] = {}
    if baseline_name == "ac_mtm":
        aux["ac_head"] = ActionContrastiveHead(latent_dim=latent_dim, action_dim=action_dim, proj_dim=64)
    elif baseline_name == "motion_jepa":
        aux["motion_mod"] = MotionDiffModule(img_ch=3, latent_dim=latent_dim, diff_dim=32)

    model = JEPAWorldModel(encoder=encoder, predictor=predictor, use_ema_target=use_ema, aux_modules=aux)
    return model.to(device)


def compute_baseline_loss(
    baseline_name: str,
    model: JEPAWorldModel,
    o_seq: torch.Tensor,
    a_seq: torch.Tensor,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Compute 3-step autoregressive rollout prediction loss + baseline-specific regularization.
    Args:
        o_seq: (B, 4, 3, 32, 32)
        a_seq: (B, 3, 2)
    """
    b, k_plus_1, c, h_px, w_px = o_seq.shape
    k_steps = k_plus_1 - 1

    if baseline_name == "ema_stopgrad":
        with torch.amp.autocast("cuda", enabled=o_seq.is_cuda, dtype=torch.bfloat16):
            _, z_0 = model.encode(o_seq[:, 0])
        z_0 = z_0.float()
        with torch.no_grad():
            o_tgt = o_seq[:, 1:].reshape(b * k_steps, c, h_px, w_px)
            with torch.amp.autocast("cuda", enabled=o_seq.is_cuda, dtype=torch.bfloat16):
                _, z_tgt = model.encode_target(o_tgt)
            z_tgt = z_tgt.float().reshape(b, k_steps, -1)
        z_pred = z_0
        loss_pred = torch.zeros((), device=o_seq.device)
        for k in range(k_steps):
            z_pred = model.predict(z_pred, a_seq[:, k])
            loss_pred = loss_pred + F.mse_loss(z_pred, z_tgt[:, k]) / float(k_steps)
        return loss_pred, {"pred": float(loss_pred.item()), "reg": 0.0}

    # End-to-end baselines: fused single-batch encoding of all K+1 frames (bfloat16 Tensor Cores -> float32 losses)
    o_flat = o_seq.reshape(b * k_plus_1, c, h_px, w_px)
    with torch.amp.autocast("cuda", enabled=o_seq.is_cuda, dtype=torch.bfloat16):
        h_all, z_all = model.encode(o_flat)
    h_all = h_all.float()
    z_all = z_all.float()
    z_seq = z_all.reshape(b, k_plus_1, -1)

    if baseline_name == "tc_lewm" and k_plus_1 >= 8:
        # Match 3-step rollout horizon across overlapping 4-frame sub-windows covering all W frames/actions
        starts = list(range(0, k_plus_1 - 3, 2))
        if starts[-1] != k_plus_1 - 4:
            starts.append(k_plus_1 - 4)
        z_sub = torch.cat([z_seq[:, s : s + 4] for s in starts], dim=0)
        a_sub = torch.cat([a_seq[:, s : s + 3] for s in starts], dim=0)
        z_pred = z_sub[:, 0]
        loss_pred = torch.zeros((), device=o_seq.device)
        for k in range(3):
            z_pred = model.predict(z_pred, a_sub[:, k])
            loss_pred = loss_pred + F.mse_loss(z_pred, z_sub[:, k + 1]) / 3.0
    else:
        z_pred = z_seq[:, 0]
        loss_pred = torch.zeros((), device=o_seq.device)
        for k in range(k_steps):
            z_pred = model.predict(z_pred, a_seq[:, k])
            loss_pred = loss_pred + F.mse_loss(z_pred, z_seq[:, k + 1]) / float(k_steps)

    if baseline_name == "sigreg":
        reg = 6.0 * epps_pulley_sigreg_loss(z_all, num_proj=256)
        total = loss_pred + reg

    elif baseline_name == "tc_lewm":
        reg = 6.0 * tc_sigreg_loss(z_seq, num_proj=256)
        total = loss_pred + reg

    elif baseline_name == "sigreg_sadl":
        sig_val = epps_pulley_sigreg_loss(z_all, num_proj=256)
        sadl_val = sadl_supply_loss(h_all, z_all.detach(), (6.0 * sig_val).detach())
        reg = 6.0 * sig_val + 0.25 * sadl_val
        total = loss_pred + reg

    elif baseline_name == "polarreg":
        reg = 1.0 * polarreg_loss(z_all)
        total = loss_pred + reg

    elif baseline_name == "svreg":
        reg = 1.5 * svreg_loss(z_all, gamma=1.0, num_proj=512)
        total = loss_pred + reg

    elif baseline_name == "slow_svreg":
        sv_val = svreg_loss(z_all, gamma=1.0, num_proj=512)
        slow_dim = z_seq.shape[-1] // 2
        b_t = z_seq[:, :-1, :slow_dim].reshape(-1, slow_dim)
        b_next = z_seq[:, 1:, :slow_dim].reshape(-1, slow_dim)
        r_slow = slow_channel_loss(b_t, b_next)
        reg = 1.5 * sv_val + 0.75 * r_slow
        total = loss_pred + reg

    elif baseline_name == "ac_mtm":
        ac_head = model.aux["ac_head"]
        assert isinstance(ac_head, ActionContrastiveHead)
        z_t_flat = z_seq[:, :-1, :].reshape(b * k_steps, -1)
        z_n_flat = z_seq[:, 1:, :].reshape(b * k_steps, -1)
        a_flat = a_seq.reshape(b * k_steps, -1)
        nce = action_nce_loss(ac_head, z_t_flat[:b], z_n_flat[:b], a_flat[:b])
        reg = 0.25 * nce
        total = loss_pred + reg

    elif baseline_name == "motion_jepa":
        motion_mod = model.aux["motion_mod"]
        assert isinstance(motion_mod, MotionDiffModule)
        sv_val = svreg_loss(z_all, gamma=1.0, num_proj=512)
        dyn_01 = motion_disreg_loss(motion_mod, o_seq[:, 0], o_seq[:, 1], z_seq[:, 0], z_seq[:, 1])
        reg = 1.5 * sv_val + 0.8 * dyn_01
        total = loss_pred + reg

    else:
        raise ValueError(f"Unhandled baseline: {baseline_name}")

    return total, {"pred": float(loss_pred.item()), "reg": float(reg.item())}


def train_baseline(
    baseline_name: str,
    frames: torch.Tensor,
    actions: torch.Tensor,
    seed: int = 0,
    n_steps: int = 1200,
    batch_size: int = 256,
    lr: float = 1.5e-3,
    latent_dim: int = 64,
    hidden_dim: int = 128,
    device: str | torch.device = "cuda",
) -> Tuple[JEPAWorldModel, Dict[str, float]]:
    """
    Train a JEPA baseline strictly from pixel `frames` and `actions` (NO privileged `states`!).
    Args:
        frames:  (N_eps, T + 1, 3, 32, 32) float32 on GPU/CPU
        actions: (N_eps, T, 2) float32 on GPU/CPU
    Returns:
        (trained_model, train_info_dict)
    """
    set_seed(seed)
    dev = torch.device(device if torch.cuda.is_available() or str(device) == "cpu" else "cpu")
    frames = frames.to(dev, non_blocking=True)
    actions = actions.to(dev, non_blocking=True)

    n_eps, ep_len, act_dim = actions.shape
    # TC-LeWM (arXiv:2607.26924) requires contiguous trajectory windows W=8 (k_steps=7) for non-degenerate temporal centering
    if baseline_name == "tc_lewm":
        k_steps = 7
        eff_batch_size = max(64, batch_size // 2)  # 128 x 8 = 1024 frames/step (matches 256 x 4 = 1024 frames/step)
    else:
        k_steps = 3
        eff_batch_size = batch_size
    assert frames.shape[1] == ep_len + 1 and ep_len >= k_steps

    model = build_baseline_model(
        baseline_name=baseline_name,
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

    final_stats = {"pred": 0.0, "reg": 0.0}
    max_t0 = ep_len - k_steps + 1  # valid start indices 0 .. ep_len - 3
    t_offsets_o = torch.arange(k_steps + 1, device=dev).unsqueeze(0)  # (1, 4)
    t_offsets_a = torch.arange(k_steps, device=dev).unsqueeze(0)  # (1, 3)

    for step in range(n_steps):
        ep_idx = torch.randint(0, n_eps, (eff_batch_size, 1), generator=gen, device=dev)
        t_idx = torch.randint(0, max_t0, (eff_batch_size, 1), generator=gen, device=dev)

        o_seq = frames[ep_idx, t_idx + t_offsets_o]  # (B_eff, K+1, 3, 32, 32)
        a_seq = actions[ep_idx, t_idx + t_offsets_a]  # (B_eff, K, 2)

        optimizer.zero_grad(set_to_none=True)
        loss, stats = compute_baseline_loss(baseline_name, model, o_seq, a_seq)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        scheduler.step()

        if baseline_name == "ema_stopgrad":
            model.update_ema(tau=0.99)

        if step >= n_steps - 20:
            final_stats["pred"] += stats["pred"] / 20.0
            final_stats["reg"] += stats["reg"] / 20.0

    if dev.type == "cuda":
        torch.cuda.synchronize()
    train_sec = time.perf_counter() - t_start

    model.eval()
    final_stats["train_time_sec"] = round(train_sec, 3)
    return model, final_stats
