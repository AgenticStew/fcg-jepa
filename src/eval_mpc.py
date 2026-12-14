"""
Rigorous Evaluation, Linear Probing, Spectral Health, and Closed-Loop CEM / GD-MPC Planning Suite.

Metrics computed for every trained JEPAWorldModel:
1. Held-out Ridge Regression Linear Probes (R^2 on disjoint test episodes, on BOTH Z and H):
   - PushT: agent_r2, block_all_r2, block_resting_r2 (strictly pre-contact!), block_theta_r2,
            distractor_dyn_r2, distractor_static_r2
   - MultiObject: agent_r2, light_puck_r2, heavy_block_r2, heavy_resting_r2 (strictly pre-contact!),
                  distractor_dyn_r2, distractor_static_r2
   - PointMaze: agent_r2, geodesic_spearman, euclid_spearman, rollout_1step_mse, rollout_10step_mse
2. Collapse & Spectral Health:
   - rankme_H, rankme_Z, std_H, std_Z, collapsed (rankme_H < 4.0 or std_H < 0.02)
3. Zero-Action Hallucination:
   - null_action_drift on resting/static states
4. Closed-Loop MPC Planning (32 diverse real-physics test tasks per seed):
   - CEM-MPC (H=10, 128 samples, 4 iters, replan every 2 steps for 30 env steps)
   - GD-MPC  (warm-started Adam on action sequence, H=10, replan every 2 steps for 30 env steps)
   - cem_success_rate, gd_success_rate, cem_stall_rate, gd_stall_rate
"""

from __future__ import annotations

import time
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.stats import spearmanr
import torch

from envs import BaseVisualEnv, MultiObjectEnv, PointMazeEnv, PushTEnv
from models import JEPAWorldModel


@torch.no_grad()
def compute_rankme(x: torch.Tensor) -> float:
    """
    Exact Shannon effective rank (RankMe, Garrido et al., ICML 2023) of centered representations.
    x: (N, D)
    """
    xc = x.to(torch.float32) - x.to(torch.float32).mean(dim=0, keepdim=True)
    if xc.abs().max().item() < 1e-9:
        return 1.0
    s = torch.linalg.svdvals(xc)
    s_sum = s.sum()
    if s_sum.item() < 1e-9:
        return 1.0
    p = s / (s_sum + 1e-12)
    entropy = -(p * torch.log(p + 1e-12)).sum()
    return float(torch.exp(entropy).item())


@torch.no_grad()
def fit_eval_ridge_r2(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
) -> float:
    """
    Closed-form GPU Ridge regression R^2 evaluated on disjoint held-out episodes,
    with automatic alpha selection on an internal 75/25 episode validation split of x_train.
    """
    x_train = x_train.to(torch.float32)
    y_train = y_train.to(torch.float32)
    x_test = x_test.to(torch.float32)
    y_test = y_test.to(torch.float32)

    if y_train.ndim == 1:
        y_train = y_train.unsqueeze(-1)
        y_test = y_test.unsqueeze(-1)

    if x_train.shape[0] < 16 or x_test.shape[0] < 8:
        return 0.0

    feat_std = x_train.std(dim=0, keepdim=True)
    if feat_std.max().item() < 1e-6:
        return 0.0

    feat_mean = x_train.mean(dim=0, keepdim=True)
    feat_scale = torch.clamp(feat_std, min=1e-5)

    def _prep(x: torch.Tensor) -> torch.Tensor:
        xn = (x - feat_mean) / feat_scale
        ones = torch.ones((xn.shape[0], 1), device=xn.device, dtype=xn.dtype)
        return torch.cat([xn, ones], dim=-1)

    xt_all = _prep(x_train)
    xe = _prep(x_test)
    d_aug = xt_all.shape[1]
    eye = torch.eye(d_aug, device=xt_all.device, dtype=xt_all.dtype)
    eye[-1, -1] = 1e-6  # do not regularize intercept

    # Internal episode-contiguous 75/25 split for alpha selection
    n_tr = int(0.75 * xt_all.shape[0])
    xt_sub, xv_sub = xt_all[:n_tr], xt_all[n_tr:]
    yt_sub, yv_sub = y_train[:n_tr], y_train[n_tr:]

    xtx_sub = xt_sub.T @ xt_sub
    xty_sub = xt_sub.T @ yt_sub
    best_alpha = 1.0
    best_val_r2 = -1e9
    scale_n = float(n_tr) / float(d_aug)

    for raw_alpha in (1e-3, 1e-2, 1e-1, 1.0, 10.0):
        alpha = raw_alpha * scale_n
        w = torch.linalg.solve(xtx_sub + alpha * eye, xty_sub)
        yv_pred = xv_sub @ w
        ss_res = (yv_sub - yv_pred).pow(2).sum(dim=0)
        ss_tot = (yv_sub - yv_sub.mean(dim=0, keepdim=True)).pow(2).sum(dim=0) + 1e-8
        val_r2 = float((1.0 - ss_res / ss_tot).mean().item())
        if val_r2 > best_val_r2:
            best_val_r2 = val_r2
            best_alpha = raw_alpha * (float(xt_all.shape[0]) / float(d_aug))

    w_full = torch.linalg.solve(xt_all.T @ xt_all + best_alpha * eye, xt_all.T @ y_train)
    y_pred = xe @ w_full
    ss_res_test = (y_test - y_pred).pow(2).sum(dim=0)
    ss_tot_test = (y_test - y_test.mean(dim=0, keepdim=True)).pow(2).sum(dim=0) + 1e-8
    r2 = float((1.0 - ss_res_test / ss_tot_test).mean().item())
    return float(max(-1.0, min(1.0, r2)))


@torch.no_grad()
def encode_dataset_batched(
    model: JEPAWorldModel, frames: torch.Tensor, batch_size: int = 1024
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Encode (N_eps, T, 3, 32, 32) frames into (N_eps, T, D_h) and (N_eps, T, D_z)."""
    model.eval()
    n_eps, t_len, c, h, w = frames.shape
    flat = frames.reshape(n_eps * t_len, c, h, w)
    hs, zs = [], []
    for i in range(0, flat.shape[0], batch_size):
        hi, zi = model.encode(flat[i : i + batch_size])
        hs.append(hi)
        zs.append(zi)
    h_out = torch.cat(hs, dim=0).reshape(n_eps, t_len, -1)
    z_out = torch.cat(zs, dim=0).reshape(n_eps, t_len, -1)
    return h_out, z_out


def _safe_spearman(x: torch.Tensor, y: torch.Tensor) -> float:
    x_np = x.detach().cpu().numpy()
    y_np = y.detach().cpu().numpy()
    if np.std(x_np) < 1e-8 or np.std(y_np) < 1e-8:
        return 0.0
    corr, _ = spearmanr(x_np, y_np)
    if np.isnan(corr):
        return 0.0
    return float(corr)


def _physical_target_distance(env: BaseVisualEnv, state: torch.Tensor, goal_state: torch.Tensor) -> torch.Tensor:
    """Compute physical task distance to goal for success and stall diagnostics."""
    if isinstance(env, PushTEnv):
        return torch.linalg.norm(state[:, 2:4] - goal_state[:, 2:4], dim=-1)
    if isinstance(env, PointMazeEnv):
        return env.geodesic_distance(state[:, 0:2], goal_state[:, 0:2])
    if isinstance(env, MultiObjectEnv):
        return torch.linalg.norm(state[:, 6:8] - goal_state[:, 6:8], dim=-1)
    raise TypeError(f"Unsupported env type: {type(env)}")


def _success_threshold(env: BaseVisualEnv) -> float:
    if isinstance(env, PointMazeEnv):
        return 0.20
    return 0.18


@torch.no_grad()
def run_cem_mpc(
    model: JEPAWorldModel,
    env: BaseVisualEnv,
    init_states: torch.Tensor,
    goal_states: torch.Tensor,
    goal_obs: torch.Tensor,
    eval_mode: Optional[str] = None,
    horizon: int = 10,
    n_samples: int = 128,
    n_iters: int = 4,
    n_elites: int = 16,
    replan_every: int = 2,
    total_steps: int = 30,
    seed: int = 0,
) -> Dict[str, float]:
    """
    Batched closed-loop Cross-Entropy Method (CEM) MPC across all `B` test tasks in parallel on GPU.
    """
    model.eval()
    dev = init_states.device
    b = init_states.shape[0]
    act_dim = env.ACTION_DIM
    max_a = env.MAX_ACTION
    mode = eval_mode if eval_mode is not None else env.distractor_mode

    gen = torch.Generator(device=dev)
    gen.manual_seed(seed * 4099 + 19)

    _, z_goal = model.encode(goal_obs)  # (B, D)
    z_goal_exp = z_goal.unsqueeze(1).expand(b, n_samples, -1)  # (B, S, D)

    state = init_states.clone()
    d_phys_0 = _physical_target_distance(env, state, goal_states)
    min_d_phys = d_phys_0.clone()

    lat_decreases = []
    n_rounds = total_steps // replan_every

    for _ in range(n_rounds):
        obs_curr = env.render_obs(state, distractor_mode=mode)
        _, z_curr = model.encode(obs_curr)  # (B, D)
        d_lat_0 = torch.linalg.norm(z_curr - z_goal, dim=-1)  # (B,)

        mu = torch.zeros((b, horizon, act_dim), device=dev)
        std = torch.full((b, horizon, act_dim), max_a, device=dev)

        best_term_dist = d_lat_0.clone()

        for _ in range(n_iters):
            eps = torch.randn((b, n_samples, horizon, act_dim), generator=gen, device=dev)
            cand_a = torch.clamp(mu.unsqueeze(1) + std.unsqueeze(1) * eps, -max_a, max_a)

            z = z_curr.unsqueeze(1).expand(b, n_samples, -1).reshape(b * n_samples, -1)
            running_cost = torch.zeros((b, n_samples), device=dev)
            for h in range(horizon):
                ah = cand_a[:, :, h, :].reshape(b * n_samples, act_dim)
                z = model.predict(z, ah)
                zh = z.reshape(b, n_samples, -1)
                dist_h = torch.linalg.norm(zh - z_goal_exp, dim=-1)
                if h < horizon - 1:
                    running_cost = running_cost + dist_h / float(horizon - 1)
                else:
                    term_dist = dist_h

            total_cost = 0.15 * running_cost + 0.85 * term_dist
            elite_idx = torch.topk(total_cost, k=n_elites, dim=1, largest=False).indices  # (B, E)
            gather_idx = elite_idx.unsqueeze(-1).unsqueeze(-1).expand(b, n_elites, horizon, act_dim)
            elites = torch.gather(cand_a, dim=1, index=gather_idx)

            mu = elites.mean(dim=1)
            std = torch.clamp(elites.std(dim=1, unbiased=False), min=0.01)

        # Evaluate deterministic planned trajectory under chosen mean action plan `mu`
        z_plan = z_curr
        for h in range(horizon):
            z_plan = model.predict(z_plan, mu[:, h, :])
        best_term_dist = torch.linalg.norm(z_plan - z_goal, dim=-1)
        rel_dec = torch.where(
            d_lat_0 > 1e-4,
            (d_lat_0 - best_term_dist) / (d_lat_0 + 1e-8),
            torch.zeros_like(d_lat_0),
        )
        lat_decreases.append(rel_dec)

        # Execute first `replan_every` actions in true simulator
        for k in range(replan_every):
            state = env.step_sim(state, mu[:, k, :])
            d_now = _physical_target_distance(env, state, goal_states)
            min_d_phys = torch.minimum(min_d_phys, d_now)

    thresh = _success_threshold(env)
    succeeded = min_d_phys <= thresh
    failed = ~succeeded
    phys_progress = (d_phys_0 - min_d_phys) / (d_phys_0 + 1e-8)
    mean_lat_dec = torch.stack(lat_decreases, dim=1).mean(dim=1)

    stalled = failed & (phys_progress < 0.15) & (mean_lat_dec > 0.25)
    n_failed = int(failed.sum().item())
    stall_rate = float(stalled.sum().item() / n_failed) if n_failed > 0 else 0.0

    return {
        "cem_success_rate": float(succeeded.to(torch.float32).mean().item()),
        "cem_stall_rate": stall_rate,
        "cem_mean_final_dist": float(min_d_phys.mean().item()),
    }


def run_gd_mpc(
    model: JEPAWorldModel,
    env: BaseVisualEnv,
    init_states: torch.Tensor,
    goal_states: torch.Tensor,
    goal_obs: torch.Tensor,
    eval_mode: Optional[str] = None,
    horizon: int = 10,
    gd_iters: int = 15,
    gd_lr: float = 0.04,
    replan_every: int = 2,
    total_steps: int = 30,
    seed: int = 0,
) -> Dict[str, float]:
    """
    Batched closed-loop warm-started Adam Gradient-Descent MPC across all `B` test tasks in parallel.
    Warm-starts each replanning step with the 2-step shifted previous plan to test `Stuck in Place`
    (arXiv:2611.25415) hallucinated-progress fixed-point stalls.
    """
    model.eval()
    dev = init_states.device
    b = init_states.shape[0]
    act_dim = env.ACTION_DIM
    max_a = env.MAX_ACTION
    mode = eval_mode if eval_mode is not None else env.distractor_mode

    gen = torch.Generator(device=dev)
    gen.manual_seed(seed * 5101 + 29)

    # Freeze model weights during action sequence optimization so autograd only computes dCost/dActions
    prev_grad_flags = [p.requires_grad for p in model.parameters()]
    for p in model.parameters():
        p.requires_grad_(False)

    try:
        with torch.no_grad():
            _, z_goal = model.encode(goal_obs)  # (B, D)

        state = init_states.clone()
        with torch.no_grad():
            d_phys_0 = _physical_target_distance(env, state, goal_states)
            min_d_phys = d_phys_0.clone()

        # Initial warm-start buffer near zero
        warm_actions = (torch.randn((b, horizon, act_dim), generator=gen, device=dev) * 0.015).clamp(-max_a, max_a)
        lat_decreases = []
        n_rounds = total_steps // replan_every

        for r in range(n_rounds):
            with torch.no_grad():
                obs_curr = env.render_obs(state, distractor_mode=mode)
                _, z_curr = model.encode(obs_curr)
                d_lat_0 = torch.linalg.norm(z_curr - z_goal, dim=-1)
                if r > 0:
                    warm_actions = torch.cat(
                        [warm_actions[:, replan_every:, :], warm_actions[:, -1:, :].expand(b, replan_every, act_dim)],
                        dim=1,
                    ).detach()

            act_param = nn.Parameter(warm_actions.clone())
            opt = torch.optim.Adam([act_param], lr=gd_lr)

            for _ in range(gd_iters):
                opt.zero_grad(set_to_none=True)
                a_clamped = torch.clamp(act_param, -max_a, max_a)
                # Straight-through clamp gradient so boundary actions can still move inward cleanly
                a_seq = act_param + (a_clamped - act_param).detach()

                z = z_curr
                run_cost = torch.zeros((b,), device=dev)
                for h in range(horizon):
                    z = model.predict(z, a_seq[:, h, :])
                    dist_h = torch.linalg.norm(z - z_goal, dim=-1)
                    if h < horizon - 1:
                        run_cost = run_cost + dist_h / float(horizon - 1)
                    else:
                        term_dist = dist_h

                loss = (0.15 * run_cost + 0.85 * term_dist).sum()
                loss.backward()
                opt.step()
                with torch.no_grad():
                    act_param.clamp_(-max_a, max_a)

            with torch.no_grad():
                warm_actions = act_param.detach().clamp(-max_a, max_a)
                z_plan = z_curr
                for h in range(horizon):
                    z_plan = model.predict(z_plan, warm_actions[:, h, :])
                plan_term_dist = torch.linalg.norm(z_plan - z_goal, dim=-1)
                rel_dec = torch.where(
                    d_lat_0 > 1e-4,
                    (d_lat_0 - plan_term_dist) / (d_lat_0 + 1e-8),
                    torch.zeros_like(d_lat_0),
                )
                lat_decreases.append(rel_dec)

                for k in range(replan_every):
                    state = env.step_sim(state, warm_actions[:, k, :])
                    d_now = _physical_target_distance(env, state, goal_states)
                    min_d_phys = torch.minimum(min_d_phys, d_now)

        with torch.no_grad():
            thresh = _success_threshold(env)
            succeeded = min_d_phys <= thresh
            failed = ~succeeded
            phys_progress = (d_phys_0 - min_d_phys) / (d_phys_0 + 1e-8)
            mean_lat_dec = torch.stack(lat_decreases, dim=1).mean(dim=1)

            stalled = failed & (phys_progress < 0.15) & (mean_lat_dec > 0.25)
            n_failed = int(failed.sum().item())
            stall_rate = float(stalled.sum().item() / n_failed) if n_failed > 0 else 0.0

        return {
            "gd_success_rate": float(succeeded.to(torch.float32).mean().item()),
            "gd_stall_rate": stall_rate,
            "gd_mean_final_dist": float(min_d_phys.mean().item()),
        }
    finally:
        for p, flag in zip(model.parameters(), prev_grad_flags):
            p.requires_grad_(flag)


import torch.nn as nn  # noqa: E402


def evaluate_model(
    model: JEPAWorldModel,
    env: BaseVisualEnv,
    seed: int = 0,
    eval_mode: Optional[str] = None,
    n_planning_tasks: int = 32,
) -> Dict[str, object]:
    """
    Run the complete Cycle 0 evaluation suite on a trained `JEPAWorldModel`:
      - Disjoint-episode linear probes on BOTH Z and H
      - Spectral health & collapse diagnostics (RankMe(H), RankMe(Z), std(H), std(Z), collapsed)
      - Multi-step rollout accuracy (1-step & 10-step)
      - Null-action drift on resting states
      - Closed-loop CEM-MPC & warm-started GD-MPC across 32 diverse tasks
    """
    model.eval()
    dev = env.device
    mode = eval_mode if eval_mode is not None else env.distractor_mode

    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    # 1. Generate disjoint held-out probe-fit (80 eps) and probe-eval (40 eps) datasets
    f_fit, _, s_fit = env.generate_offline_dataset(n_eps=80, ep_len=40, seed=7000 + seed, distractor_mode=mode)
    f_tst, a_tst, s_tst = env.generate_offline_dataset(n_eps=40, ep_len=40, seed=8000 + seed, distractor_mode=mode)

    h_fit_seq, z_fit_seq = encode_dataset_batched(model, f_fit)
    h_tst_seq, z_tst_seq = encode_dataset_batched(model, f_tst)

    h_fit = h_fit_seq.reshape(-1, h_fit_seq.shape[-1])
    z_fit = z_fit_seq.reshape(-1, z_fit_seq.shape[-1])
    s_fit_flat = s_fit.reshape(-1, s_fit.shape[-1])

    h_tst = h_tst_seq.reshape(-1, h_tst_seq.shape[-1])
    z_tst = z_tst_seq.reshape(-1, z_tst_seq.shape[-1])
    s_tst_flat = s_tst.reshape(-1, s_tst.shape[-1])

    # 2. Collapse & Spectral Health
    rankme_h = compute_rankme(h_tst)
    rankme_z = compute_rankme(z_tst)
    std_h = float(h_tst.std(dim=0).mean().item())
    std_z = float(z_tst.std(dim=0).mean().item())
    collapsed = bool(rankme_h < 4.0 or std_h < 0.02)

    results: Dict[str, object] = {
        "rankme_H": round(rankme_h, 3),
        "rankme_Z": round(rankme_z, 3),
        "std_H": round(std_h, 4),
        "std_Z": round(std_z, 4),
        "collapsed": collapsed,
    }

    # 3. Environment-specific Linear Probes on BOTH Z and H
    probes_z: Dict[str, float] = {}
    probes_h: Dict[str, float] = {}

    def _add_probe(name: str, y_tr: torch.Tensor, y_te: torch.Tensor, mask_tr=None, mask_te=None) -> None:
        if mask_tr is not None and mask_te is not None:
            r2_z = fit_eval_ridge_r2(z_fit[mask_tr], y_tr[mask_tr], z_tst[mask_te], y_te[mask_te])
            r2_h = fit_eval_ridge_r2(h_fit[mask_tr], y_tr[mask_tr], h_tst[mask_te], y_te[mask_te])
        else:
            r2_z = fit_eval_ridge_r2(z_fit, y_tr, z_tst, y_te)
            r2_h = fit_eval_ridge_r2(h_fit, y_tr, h_tst, y_te)
        probes_z[name] = round(r2_z, 4)
        probes_h[name] = round(r2_h, 4)
        results[name] = round(r2_z, 4)
        results[f"{name}_H"] = round(r2_h, 4)

    if isinstance(env, PushTEnv):
        _add_probe("agent_r2", s_fit_flat[:, 0:2], s_tst_flat[:, 0:2])
        _add_probe("block_all_r2", s_fit_flat[:, 2:4], s_tst_flat[:, 2:4])
        rest_tr = s_fit_flat[:, 5] == 0.0
        rest_te = s_tst_flat[:, 5] == 0.0
        _add_probe("block_resting_r2", s_fit_flat[:, 2:4], s_tst_flat[:, 2:4], rest_tr, rest_te)
        th_tr = torch.stack([torch.cos(s_fit_flat[:, 4]), torch.sin(s_fit_flat[:, 4])], dim=-1)
        th_te = torch.stack([torch.cos(s_tst_flat[:, 4]), torch.sin(s_tst_flat[:, 4])], dim=-1)
        _add_probe("block_theta_r2", th_tr, th_te)
        if mode in ("distractor", "ood_distractor"):
            dyn_tr = torch.stack([torch.cos(s_fit_flat[:, 6]), torch.sin(s_fit_flat[:, 6])], dim=-1)
            dyn_te = torch.stack([torch.cos(s_tst_flat[:, 6]), torch.sin(s_tst_flat[:, 6])], dim=-1)
            _add_probe("distractor_dyn_r2", dyn_tr, dyn_te)
            _add_probe("distractor_static_r2", s_fit_flat[:, 8:12], s_tst_flat[:, 8:12])
        z_rest_states = z_tst[rest_te] if rest_te.sum().item() >= 16 else z_tst

    elif isinstance(env, MultiObjectEnv):
        _add_probe("agent_r2", s_fit_flat[:, 0:2], s_tst_flat[:, 0:2])
        _add_probe("light_puck_r2", s_fit_flat[:, 2:4], s_tst_flat[:, 2:4])
        _add_probe("heavy_block_r2", s_fit_flat[:, 6:8], s_tst_flat[:, 6:8])
        rest_tr = s_fit_flat[:, 8] == 0.0
        rest_te = s_tst_flat[:, 8] == 0.0
        _add_probe("heavy_resting_r2", s_fit_flat[:, 6:8], s_tst_flat[:, 6:8], rest_tr, rest_te)
        if mode != "clean":
            dyn_tr = torch.stack([torch.cos(s_fit_flat[:, 9]), torch.sin(s_fit_flat[:, 9])], dim=-1)
            dyn_te = torch.stack([torch.cos(s_tst_flat[:, 9]), torch.sin(s_tst_flat[:, 9])], dim=-1)
            _add_probe("distractor_dyn_r2", dyn_tr, dyn_te)
            _add_probe("distractor_static_r2", s_fit_flat[:, 11:15], s_tst_flat[:, 11:15])
        z_rest_states = z_tst[rest_te] if rest_te.sum().item() >= 16 else z_tst

    elif isinstance(env, PointMazeEnv):
        _add_probe("agent_r2", s_fit_flat[:, 0:2], s_tst_flat[:, 0:2])
        if mode != "clean":
            dyn_tr = torch.stack(
                [
                    torch.cos(s_fit_flat[:, 3]),
                    torch.sin(s_fit_flat[:, 3]),
                    torch.cos(s_fit_flat[:, 5]),
                    torch.sin(s_fit_flat[:, 5]),
                ],
                dim=-1,
            )
            dyn_te = torch.stack(
                [
                    torch.cos(s_tst_flat[:, 3]),
                    torch.sin(s_tst_flat[:, 3]),
                    torch.cos(s_tst_flat[:, 5]),
                    torch.sin(s_tst_flat[:, 5]),
                ],
                dim=-1,
            )
            _add_probe("distractor_dyn_r2", dyn_tr, dyn_te)
            _add_probe("distractor_static_r2", s_fit_flat[:, 6:8], s_tst_flat[:, 6:8])

        # Geodesic vs Euclidean Spearman correlation on 4096 uniform free-space pairs across the U-Maze
        with torch.no_grad():
            gen_geo = torch.Generator(device=dev)
            gen_geo.manual_seed(9500 + seed)
            s_geo = env.sample_initial_states(512, gen_geo)
            obs_geo = env.render_obs(s_geo, distractor_mode=mode)
            h_geo, z_geo = model.encode(obs_geo)
            idx1 = torch.randint(0, 512, (4096,), generator=gen_geo, device=dev)
            idx2 = torch.randint(0, 512, (4096,), generator=gen_geo, device=dev)
            neq = idx1 != idx2
            idx1, idx2 = idx1[neq], idx2[neq]

            xy1, xy2 = s_geo[idx1, 0:2], s_geo[idx2, 0:2]
            d_geo = env.geodesic_distance(xy1, xy2)
            d_euc = torch.linalg.norm(xy1 - xy2, dim=-1)
            d_lat_z = torch.linalg.norm(z_geo[idx1] - z_geo[idx2], dim=-1)
            d_lat_h = torch.linalg.norm(h_geo[idx1] - h_geo[idx2], dim=-1)

            results["geodesic_spearman"] = round(_safe_spearman(d_lat_z, d_geo), 4)
            results["euclid_spearman"] = round(_safe_spearman(d_lat_z, d_euc), 4)
            results["geodesic_spearman_H"] = round(_safe_spearman(d_lat_h, d_geo), 4)
            results["euclid_spearman_H"] = round(_safe_spearman(d_lat_h, d_euc), 4)
        z_rest_states = z_tst
    else:
        raise TypeError(f"Unsupported env: {type(env)}")

    results["probes_Z"] = probes_z
    results["probes_H"] = probes_h

    # 4. 1-step and 10-step rollout MSE on held-out test trajectories (variance-normalized + raw)
    with torch.no_grad():
        # Evaluate 10-step rollouts starting from t = 0, 10, 20, 30 across 40 test episodes (160 rollouts)
        starts = [0, 10, 20, 30]
        z0_list, z_true_list, a_seq_list = [], [], []
        for st in starts:
            z0_list.append(z_tst_seq[:, st, :])
            z_true_list.append(z_tst_seq[:, st + 1 : st + 11, :])
            a_seq_list.append(a_tst[:, st : st + 10, :])
        z0_cat = torch.cat(z0_list, dim=0)  # (160, D)
        z_true_cat = torch.cat(z_true_list, dim=0)  # (160, 10, D)
        a_seq_cat = torch.cat(a_seq_list, dim=0)  # (160, 10, 2)

        z_roll = model.rollout(z0_cat, a_seq_cat)[:, 1:, :]  # (160, 10, D)
        var_z = float(z_tst.var(dim=0, unbiased=False).mean().item())
        raw_1 = float((z_roll[:, 0, :] - z_true_cat[:, 0, :]).pow(2).mean().item())
        raw_10 = float((z_roll[:, 9, :] - z_true_cat[:, 9, :]).pow(2).mean().item())

        if var_z < 1e-6:
            nmse_1, nmse_10 = 1.0, 1.0
        else:
            nmse_1 = raw_1 / (var_z + 1e-6)
            nmse_10 = raw_10 / (var_z + 1e-6)

        results["rollout_1step_mse"] = round(nmse_1, 4)
        results["rollout_10step_mse"] = round(nmse_10, 4)
        results["rollout_1step_raw_mse"] = round(raw_1, 5)
        results["rollout_10step_raw_mse"] = round(raw_10, 5)

        # 5. Null-Action Drift: E[||P(z_t, 0) - z_t|| / (std(z) + 1e-6)] on resting/static states
        zero_act = torch.zeros((z_rest_states.shape[0], env.ACTION_DIM), device=dev)
        z_null_next = model.predict(z_rest_states, zero_act)
        l2_drift = float(torch.linalg.norm(z_null_next - z_rest_states, dim=-1).mean().item())
        # Note: spec defines E[||P(z_t, 0) - z_t|| / (std(z) + 1e-6)]; we also log dimension-normalized RMS ratio
        z_rest_std = float(z_rest_states.std(dim=0).mean().item())
        results["null_action_drift"] = round(l2_drift / (z_rest_std + 1e-6), 4) if z_rest_std > 1e-5 else 0.0
        results["null_action_rms_ratio"] = (
            round((l2_drift / np.sqrt(z_rest_states.shape[1])) / (z_rest_std + 1e-6), 4)
            if z_rest_std > 1e-5
            else 0.0
        )

    # 6. Closed-Loop MPC Planning (CEM-MPC and Warm-Started GD-MPC across 32 diverse tasks)
    init_s, goal_s, goal_obs = env.sample_planning_tasks(n_tasks=n_planning_tasks, seed=900 + seed, eval_mode=mode)
    cem_metrics = run_cem_mpc(
        model, env, init_s, goal_s, goal_obs, eval_mode=mode, seed=1100 + seed
    )
    gd_metrics = run_gd_mpc(
        model, env, init_s, goal_s, goal_obs, eval_mode=mode, seed=1200 + seed
    )
    results.update({k: round(v, 4) for k, v in cem_metrics.items()})
    results.update({k: round(v, 4) for k, v in gd_metrics.items()})

    if dev.type == "cuda":
        torch.cuda.synchronize()
    results["eval_time_sec"] = round(time.perf_counter() - t0, 3)
    return results
