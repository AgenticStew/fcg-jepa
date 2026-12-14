"""
Vectorized 32x32 RGB Visual Physics Environments for Cycle 0 JEPA World Model Benchmarks.

Environments:
1. PushTEnv: Continuous 2D unilateral-contact T-block manipulation (clean, distractor, ood_distractor).
2. PointMazeEnv: Top-down U-Maze with solid interior barrier wall, sliding collisions, exact geodesic metric.
3. MultiObjectEnv: Two-timescale contact arena (agent + light puck + heavy block + static & orbiting distractors).

All physics (`step_sim`) and anti-aliased SDF rendering (`render_obs`) run natively in vectorized PyTorch
on CPU or CUDA without disk I/O, supporting both single states `(D,)` and batched states `(B, D)`.
"""

from __future__ import annotations

import math
import random
from typing import Dict, Optional, Tuple

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch/CUDA."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def wrap_angle(theta: torch.Tensor) -> torch.Tensor:
    """Wrap angle tensor into (-pi, pi]."""
    return torch.atan2(torch.sin(theta), torch.cos(theta))


def _box_sdf_and_normal(
    p_local: torch.Tensor,
    center: Tuple[float, float],
    half_extents: Tuple[float, float],
    corner_radius: float = 0.012,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute exact signed distance and outward unit normal for an axis-aligned rounded 2D box.
    p_local: (..., 2)
    Returns:
        sdf: (...,)
        normal: (..., 2)
    """
    cx, cy = center
    hx, hy = half_extents
    rel_x = p_local[..., 0] - cx
    rel_y = p_local[..., 1] - cy
    rel = torch.stack([rel_x, rel_y], dim=-1)

    abs_rel_x = rel_x.abs()
    abs_rel_y = rel_y.abs()
    qx = abs_rel_x - hx
    qy = abs_rel_y - hy
    q = torch.stack([qx, qy], dim=-1)

    q_pos = torch.clamp(q, min=0.0)
    out_dist = torch.linalg.norm(q_pos, dim=-1)
    in_dist = torch.clamp(torch.maximum(qx, qy), max=0.0)
    sdf = out_dist + in_dist - corner_radius

    # Outward normal when outside the inner core box
    sign_rel = torch.where(rel >= 0.0, torch.ones_like(rel), -torch.ones_like(rel))
    out_normal = (q_pos * sign_rel) / (out_dist.unsqueeze(-1) + 1e-8)

    # Outward normal when inside the inner core box (push toward nearest face)
    choose_x = (qx >= qy).unsqueeze(-1)
    in_normal_x = torch.stack([sign_rel[..., 0], torch.zeros_like(rel_x)], dim=-1)
    in_normal_y = torch.stack([torch.zeros_like(rel_y), sign_rel[..., 1]], dim=-1)
    in_normal = torch.where(choose_x, in_normal_x, in_normal_y)

    normal = torch.where((out_dist > 1e-6).unsqueeze(-1), out_normal, in_normal)
    return sdf, normal


class BaseVisualEnv:
    """Shared pixel grid utilities for 32x32 vectorized anti-aliased rendering."""

    IMG_SIZE = 32
    ACTION_DIM = 2
    MAX_ACTION = 0.15

    def __init__(self, distractor_mode: str = "clean", device: str | torch.device = "cuda"):
        self.distractor_mode = distractor_mode
        self.device = torch.device(device if torch.cuda.is_available() or str(device) == "cpu" else "cpu")
        coords = torch.linspace(-1.0 + 1.0 / self.IMG_SIZE, 1.0 - 1.0 / self.IMG_SIZE, self.IMG_SIZE, device=self.device)
        gy, gx = torch.meshgrid(coords, coords, indexing="ij")
        # Flip gy so +y is top of image and +x is right of image
        self.gx = gx  # (32, 32)
        self.gy = -gy  # (32, 32)
        self.grid = torch.stack([self.gx, self.gy], dim=-1)  # (32, 32, 2)

    def _ensure_batch(self, state: torch.Tensor, action: Optional[torch.Tensor] = None):
        is_1d = state.ndim == 1
        state = state.to(self.device, dtype=torch.float32)
        if is_1d:
            state = state.unsqueeze(0)
        if action is not None:
            action = action.to(self.device, dtype=torch.float32)
            if action.ndim == 1:
                action = action.unsqueeze(0)
            action = torch.clamp(action, -self.MAX_ACTION, self.MAX_ACTION)
            return state, action, is_1d
        return state, is_1d

    def _render_static_patch_bg(self, bg_params: torch.Tensor, mode: str) -> torch.Tensor:
        """
        Synthesize deterministic per-episode static colored patch background from 4 parameters.
        Uses smooth spatial quadrant/band basis patches linearly modulated by `bg_params` so static
        background leakage is cleanly measurable via linear probes (`distractor_static_r2`) without
        generating high-frequency chaotic spatial hashes.
        bg_params: (B, 4) in [-1, 1]
        Returns: (B, 3, 32, 32)
        """
        B = bg_params.shape[0]
        base = torch.tensor([0.06, 0.07, 0.10], device=self.device).view(1, 3, 1, 1).expand(B, 3, 32, 32).clone()
        if mode == "clean":
            return base

        u1 = bg_params[:, 0].view(B, 1, 1)
        u2 = bg_params[:, 1].view(B, 1, 1)
        u3 = bg_params[:, 2].view(B, 1, 1)
        u4 = bg_params[:, 3].view(B, 1, 1)
        gx = self.gx.unsqueeze(0)  # (1, 32, 32)
        gy = self.gy.unsqueeze(0)  # (1, 32, 32)

        # 4 smooth spatial quadrant masks in [0, 1]
        sx = torch.sigmoid(4.0 * gx)
        sy = torch.sigmoid(4.0 * gy)
        q_tl = (1.0 - sx) * sy
        q_tr = sx * sy
        q_bl = (1.0 - sx) * (1.0 - sy)
        q_br = sx * (1.0 - sy)

        if mode == "distractor":
            r = 0.12 + 0.11 * (u1 * q_tl + u2 * q_tr - 0.6 * u3 * q_bl + 0.5 * u4 * q_br)
            g = 0.09 + 0.09 * (-0.5 * u1 * q_tl + u3 * q_bl + 0.7 * u4 * q_br)
            b = 0.18 + 0.13 * (u2 * q_tr + u3 * q_bl - 0.7 * u1 * q_tl + u4 * q_br)
        elif mode == "ood_distractor":
            # OOD static background: rotated diagonal patch basis + unseen warm/olive-crimson palette
            d1 = torch.sigmoid(4.0 * (gx + gy))
            d2 = torch.sigmoid(4.0 * (gx - gy))
            p_a = d1 * d2
            p_b = d1 * (1.0 - d2)
            p_c = (1.0 - d1) * d2
            p_d = (1.0 - d1) * (1.0 - d2)
            r = 0.20 + 0.14 * (u1 * p_a - u2 * p_b + 0.8 * u3 * p_c)
            g = 0.14 + 0.12 * (u2 * p_b + u4 * p_d - 0.5 * u1 * p_a)
            b = 0.09 + 0.11 * (u3 * p_c - u4 * p_d + 0.6 * u2 * p_b)
        else:
            raise ValueError(f"Unknown distractor_mode: {mode}")

        img = torch.stack([r, g, b], dim=1)
        return torch.clamp(img, 0.0, 1.0)


class PushTEnv(BaseVisualEnv):
    """
    Continuous 2D PushT environment rendered at 32x32 RGB.

    State vector (dim = 12):
        0:2  -> (ax, ay) agent position in [-0.89, 0.89]^2
        2:4  -> (bx, by) T-block center-of-mass position in [-0.76, 0.76]^2
        4    -> theta    T-block orientation in (-pi, pi]
        5    -> has_moved (0.0 strictly pre-contact, 1.0 once any contact has occurred)
        6    -> phi      orbiting distractor phase
        7    -> omega    orbiting distractor angular velocity
        8:12 -> bg_params (4 static per-episode background parameters in [-1, 1])
    """

    STATE_DIM = 12
    AGENT_RADIUS = 0.125
    STEM_CENTER = (0.0, -0.058)
    STEM_HALF = (0.034, 0.066)
    CROSS_CENTER = (0.0, 0.038)
    CROSS_HALF = (0.102, 0.034)
    CORNER_R = 0.008
    AA_WIDTH = 0.020

    def _tblock_sdf_and_normal(
        self, p_world: torch.Tensor, b_pos: torch.Tensor, theta: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute T-block SDF and outward unit normal in world frame.
        p_world: (..., 2), b_pos: (..., 2), theta: (...,)
        Returns: (sdf, normal_world, p_local)
        """
        rel = p_world - b_pos
        c = torch.cos(theta)
        s = torch.sin(theta)
        # Rotate world -> local by -theta
        lx = c * rel[..., 0] + s * rel[..., 1]
        ly = -s * rel[..., 0] + c * rel[..., 1]
        p_local = torch.stack([lx, ly], dim=-1)

        sdf_stem, n_stem = _box_sdf_and_normal(p_local, self.STEM_CENTER, self.STEM_HALF, self.CORNER_R)
        sdf_cross, n_cross = _box_sdf_and_normal(p_local, self.CROSS_CENTER, self.CROSS_HALF, self.CORNER_R)

        use_stem = sdf_stem <= sdf_cross
        sdf = torch.where(use_stem, sdf_stem, sdf_cross)
        n_local = torch.where(use_stem.unsqueeze(-1), n_stem, n_cross)

        # Rotate local -> world by +theta
        nx = c * n_local[..., 0] - s * n_local[..., 1]
        ny = s * n_local[..., 0] + c * n_local[..., 1]
        n_world = torch.stack([nx, ny], dim=-1)
        return sdf, n_world, p_local

    @torch.no_grad()
    def step_sim(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        state, action, is_1d = self._ensure_batch(state, action)

        a_pos = state[:, 0:2]
        b_pos = state[:, 2:4]
        theta = state[:, 4]
        has_moved = state[:, 5]
        phi = state[:, 6]
        omega = state[:, 7]
        bg_params = state[:, 8:12]

        a_prop = torch.clamp(a_pos + action, -0.89, 0.89)
        sdf, n_world, p_local = self._tblock_sdf_and_normal(a_prop, b_pos, theta)
        pen = torch.clamp(self.AGENT_RADIUS - sdf, min=0.0)
        in_contact = (pen > 0.0).to(torch.float32)

        # Unilateral contact push + torque (strictly zero when pen == 0)
        push_gain = 1.05
        torque_gain = 3.80
        delta_b = -push_gain * pen.unsqueeze(-1) * n_world
        b_next = torch.clamp(b_pos + delta_b, -0.76, 0.76)

        # Contact point lever arm around T-block COM
        c = torch.cos(theta)
        s = torch.sin(theta)
        # Reconstruct local normal from world normal
        nl_x = c * n_world[:, 0] + s * n_world[:, 1]
        nl_y = -s * n_world[:, 0] + c * n_world[:, 1]
        r_local_x = p_local[:, 0] - self.AGENT_RADIUS * nl_x
        r_local_y = p_local[:, 1] - self.AGENT_RADIUS * nl_y
        rw_x = c * r_local_x - s * r_local_y
        rw_y = s * r_local_x + c * r_local_y

        fx = -pen * n_world[:, 0]
        fy = -pen * n_world[:, 1]
        torque = rw_x * fy - rw_y * fx
        theta_pushed = wrap_angle(theta + torque_gain * torque)
        theta_next = torch.where(pen > 0.0, theta_pushed, theta)
        b_next = torch.where((pen > 0.0).unsqueeze(-1), b_next, b_pos)

        # Resolve remaining agent-block overlap so agent rests cleanly on block surface
        sdf_after, n_after, _ = self._tblock_sdf_and_normal(a_prop, b_next, theta_next)
        pen_rem = torch.clamp(self.AGENT_RADIUS - sdf_after, min=0.0)
        a_next = torch.clamp(a_prop + pen_rem.unsqueeze(-1) * n_after, -0.89, 0.89)

        has_moved_next = torch.maximum(has_moved, in_contact)
        phi_next = wrap_angle(phi + omega)

        next_state = torch.cat(
            [
                a_next,
                b_next,
                theta_next.unsqueeze(-1),
                has_moved_next.unsqueeze(-1),
                phi_next.unsqueeze(-1),
                omega.unsqueeze(-1),
                bg_params,
            ],
            dim=-1,
        )
        return next_state.squeeze(0) if is_1d else next_state

    @torch.no_grad()
    def render_obs(self, state: torch.Tensor, distractor_mode: Optional[str] = None) -> torch.Tensor:
        mode = distractor_mode if distractor_mode is not None else self.distractor_mode
        state, is_1d = self._ensure_batch(state)
        B = state.shape[0]

        img = self._render_static_patch_bg(state[:, 8:12], mode)  # (B, 3, 32, 32)
        grid = self.grid.unsqueeze(0)  # (1, 32, 32, 2)

        # Dynamic orbiting distractor orb (rendered behind manipulanda so block is never occluded)
        if mode in ("distractor", "ood_distractor"):
            phi = state[:, 6]
            orb_x = 0.72 * torch.cos(phi)
            orb_y = 0.64 * torch.sin(phi)
            orb_pos = torch.stack([orb_x, orb_y], dim=-1).view(B, 1, 1, 2)
            sdf_orb = torch.linalg.norm(grid - orb_pos, dim=-1) - 0.13
            alpha_orb = torch.sigmoid(-sdf_orb / self.AA_WIDTH).unsqueeze(1)  # (B, 1, 32, 32)
            if mode == "distractor":
                orb_color = torch.tensor([0.96, 0.14, 0.88], device=self.device).view(1, 3, 1, 1)
            else:
                # OOD distractor: unseen bright crimson-coral orb color
                orb_color = torch.tensor([0.98, 0.18, 0.18], device=self.device).view(1, 3, 1, 1)
            img = img * (1.0 - alpha_orb) + orb_color * alpha_orb

        # T-Block rendering (amber rigid T-shape + subtle crossbar orientation pip)
        b_pos = state[:, 2:4].view(B, 1, 1, 2)
        theta = state[:, 4].view(B, 1, 1)
        rel = grid - b_pos
        c = torch.cos(theta)
        s = torch.sin(theta)
        lx = c * rel[..., 0] + s * rel[..., 1]
        ly = -s * rel[..., 0] + c * rel[..., 1]

        qx_s = lx.abs() - self.STEM_HALF[0]
        qy_s = (ly - self.STEM_CENTER[1]).abs() - self.STEM_HALF[1]
        sdf_s = torch.hypot(torch.clamp(qx_s, min=0.0), torch.clamp(qy_s, min=0.0)) + torch.clamp(
            torch.maximum(qx_s, qy_s), max=0.0
        ) - self.CORNER_R

        qx_c = lx.abs() - self.CROSS_HALF[0]
        qy_c = (ly - self.CROSS_CENTER[1]).abs() - self.CROSS_HALF[1]
        sdf_c = torch.hypot(torch.clamp(qx_c, min=0.0), torch.clamp(qy_c, min=0.0)) + torch.clamp(
            torch.maximum(qx_c, qy_c), max=0.0
        ) - self.CORNER_R

        sdf_t = torch.minimum(sdf_s, sdf_c)
        alpha_t = torch.sigmoid(-sdf_t / self.AA_WIDTH).unsqueeze(1)
        t_color = torch.tensor([0.55, 0.38, 0.14], device=self.device).view(1, 3, 1, 1)
        img = img * (1.0 - alpha_t) + t_color * alpha_t

        # Crossbar marker pip for orientation visibility
        sdf_pip = torch.hypot(lx, ly - self.CROSS_CENTER[1]) - 0.022
        alpha_pip = (torch.sigmoid(-sdf_pip / self.AA_WIDTH) * 0.60).unsqueeze(1)
        pip_color = torch.tensor([0.72, 0.54, 0.22], device=self.device).view(1, 3, 1, 1)
        img = img * (1.0 - alpha_pip) + pip_color * alpha_pip

        # Cyan Agent circle
        a_pos = state[:, 0:2].view(B, 1, 1, 2)
        sdf_a = torch.linalg.norm(grid - a_pos, dim=-1) - self.AGENT_RADIUS
        alpha_a = torch.sigmoid(-sdf_a / self.AA_WIDTH).unsqueeze(1)
        a_color = torch.tensor([0.10, 0.95, 1.00], device=self.device).view(1, 3, 1, 1)
        img = img * (1.0 - alpha_a) + a_color * alpha_a

        img = torch.clamp(img, 0.0, 1.0)
        return img.squeeze(0) if is_1d else img

    @torch.no_grad()
    def sample_initial_states(
        self, n_eps: int, generator: torch.Generator, distractor_mode: Optional[str] = None
    ) -> torch.Tensor:
        mode = distractor_mode if distractor_mode is not None else self.distractor_mode
        b_pos = (torch.rand((n_eps, 2), generator=generator, device=self.device) * 2.0 - 1.0) * 0.52
        theta = (torch.rand((n_eps,), generator=generator, device=self.device) * 2.0 - 1.0) * math.pi

        # Sample agent strictly outside initial contact distance (> 0.35 away from block COM)
        a_pos = (torch.rand((n_eps, 2), generator=generator, device=self.device) * 2.0 - 1.0) * 0.80
        for _ in range(8):
            too_close = torch.linalg.norm(a_pos - b_pos, dim=-1) < 0.38
            if not too_close.any():
                break
            resample = (torch.rand((n_eps, 2), generator=generator, device=self.device) * 2.0 - 1.0) * 0.80
            a_pos = torch.where(too_close.unsqueeze(-1), resample, a_pos)

        has_moved = torch.zeros((n_eps,), device=self.device)
        phi = (torch.rand((n_eps,), generator=generator, device=self.device) * 2.0 - 1.0) * math.pi
        # Positive angular velocity in standard distractor, reversed negative in ood_distractor
        speed = 0.16 + 0.10 * torch.rand((n_eps,), generator=generator, device=self.device)
        if mode == "ood_distractor":
            omega = -speed
        else:
            omega = speed
        bg_params = torch.rand((n_eps, 4), generator=generator, device=self.device) * 2.0 - 1.0

        return torch.cat(
            [
                a_pos,
                b_pos,
                theta.unsqueeze(-1),
                has_moved.unsqueeze(-1),
                phi.unsqueeze(-1),
                omega.unsqueeze(-1),
                bg_params,
            ],
            dim=-1,
        )

    @torch.no_grad()
    def generate_offline_dataset(
        self,
        n_eps: int = 400,
        ep_len: int = 40,
        seed: int = 0,
        distractor_mode: Optional[str] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Generate vectorized offline dataset in memory/GPU.
        Calibrated so ~16-19% of steps involve block contact, ~81-84% are resting steps,
        and ~10% are near-zero actions.
        Returns:
            frames:  (n_eps, ep_len + 1, 3, 32, 32) float32 in [0, 1]
            actions: (n_eps, ep_len, 2) float32 in [-0.15, 0.15]
            states:  (n_eps, ep_len + 1, 12) float32 (ONLY for post-hoc evaluation!)
        """
        mode = distractor_mode if distractor_mode is not None else self.distractor_mode
        gen = torch.Generator(device=self.device)
        gen.manual_seed(seed * 10007 + 17)

        state = self.sample_initial_states(n_eps, gen, distractor_mode=mode)
        states_list = [state]
        frames_list = [self.render_obs(state, distractor_mode=mode)]
        actions_list = []

        # ~48% of episodes approach & push cleanly through the block after a random delay; ~52% do smooth exploration
        is_push_ep = torch.rand((n_eps,), generator=gen, device=self.device) < 0.48
        push_start = torch.randint(6, max(7, ep_len - 14), (n_eps,), generator=gen, device=self.device)
        # Fixed target push direction per push-episode so contacts produce genuine multi-step block displacements
        ep_push_ang = (torch.rand((n_eps,), generator=gen, device=self.device) * 2.0 - 1.0) * math.pi
        ep_push_dir = torch.stack([torch.cos(ep_push_ang), torch.sin(ep_push_ang)], dim=-1)
        vel = torch.zeros((n_eps, 2), device=self.device)

        for t in range(ep_len):
            noise = (torch.rand((n_eps, 2), generator=gen, device=self.device) * 2.0 - 1.0) * 0.14
            vel = 0.65 * vel + 0.55 * noise
            rand_act = torch.clamp(vel, -self.MAX_ACTION, self.MAX_ACTION)

            # Directed approach-and-push action (approaches block COM and pushes along ep_push_dir once near)
            to_block = state[:, 2:4] - state[:, 0:2]
            dist = torch.linalg.norm(to_block, dim=-1, keepdim=True) + 1e-6
            dir_to_b = to_block / dist
            near_b = (dist < 0.26).to(torch.float32)
            steer = F.normalize_2d((1.0 - 0.45 * near_b) * dir_to_b + (0.45 * near_b) * ep_push_dir)
            push_act = torch.clamp(steer * 0.135 + 0.02 * noise, -self.MAX_ACTION, self.MAX_ACTION)

            active_push = is_push_ep & (t >= push_start) & (t < push_start + 15)
            act = torch.where(active_push.unsqueeze(-1), push_act, rand_act)

            # ~10% near-zero / micro actions
            idle_mask = torch.rand((n_eps,), generator=gen, device=self.device) < 0.10
            micro_act = (torch.rand((n_eps, 2), generator=gen, device=self.device) * 2.0 - 1.0) * 0.008
            act = torch.where(idle_mask.unsqueeze(-1), micro_act, act)
            act = torch.clamp(act, -self.MAX_ACTION, self.MAX_ACTION)

            state = self.step_sim(state, act)
            actions_list.append(act)
            states_list.append(state)
            frames_list.append(self.render_obs(state, distractor_mode=mode))

        frames = torch.stack(frames_list, dim=1)
        actions = torch.stack(actions_list, dim=1)
        states = torch.stack(states_list, dim=1)
        return frames, actions, states

    @torch.no_grad()
    def sample_planning_tasks(
        self, n_tasks: int = 32, seed: int = 123, eval_mode: Optional[str] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Generate `n_tasks` guaranteed physically solvable pushing tasks via expert rollouts.
        Returns:
            init_states: (n_tasks, 12)
            goal_states: (n_tasks, 12)
            goal_obs:    (n_tasks, 3, 32, 32)
        """
        mode = eval_mode if eval_mode is not None else self.distractor_mode
        gen = torch.Generator(device=self.device)
        gen.manual_seed(seed * 9973 + 53)

        collected_init = []
        collected_goal = []
        batch_pool = max(128, n_tasks * 4)
        max_attempts = 40
        attempts = 0

        while sum(x.shape[0] for x in collected_init) < n_tasks and attempts < max_attempts:
            attempts += 1
            s0 = self.sample_initial_states(batch_pool, gen, distractor_mode=mode)
            # Keep initial block inside [-0.36, 0.36]^2 so pushes have plenty of room
            s0[:, 2:4] = (torch.rand((batch_pool, 2), generator=gen, device=self.device) * 2.0 - 1.0) * 0.36
            # Place agent 0.30 - 0.38 away from block at a random approach angle (strictly non-contact at t=0)
            ang = (torch.rand((batch_pool,), generator=gen, device=self.device) * 2.0 - 1.0) * math.pi
            rad = 0.30 + 0.08 * torch.rand((batch_pool,), generator=gen, device=self.device)
            s0[:, 0] = torch.clamp(s0[:, 2] + rad * torch.cos(ang), -0.85, 0.85)
            s0[:, 1] = torch.clamp(s0[:, 3] + rad * torch.sin(ang), -0.85, 0.85)

            # Simulate clean 11-step expert push along push_dir (comfortably reachable within H=10 / 30-step MPC)
            push_dir = F.normalize_2d(s0[:, 2:4] - s0[:, 0:2])
            s = s0.clone()
            for _ in range(11):
                to_b = s[:, 2:4] - s[:, 0:2]
                d_b = torch.linalg.norm(to_b, dim=-1, keepdim=True) + 1e-6
                steer = 0.75 * (to_b / d_b) + 0.25 * push_dir
                steer = steer / (torch.linalg.norm(steer, dim=-1, keepdim=True) + 1e-6)
                act = torch.clamp(steer * 0.11, -self.MAX_ACTION, self.MAX_ACTION)
                s = self.step_sim(s, act)

            disp = torch.linalg.norm(s[:, 2:4] - s0[:, 2:4], dim=-1)
            agent_near_block = torch.linalg.norm(s[:, 0:2] - s[:, 2:4], dim=-1) < 0.28
            not_jammed = (s[:, 2:4].abs().max(dim=-1).values < 0.68)
            disp_max = 0.52 if attempts < max_attempts else 0.85
            valid = (disp >= 0.26) & (disp <= disp_max) & agent_near_block & not_jammed
            if valid.any():
                collected_init.append(s0[valid])
                collected_goal.append(s[valid])

        n_collected = sum(x.shape[0] for x in collected_init)
        if n_collected < n_tasks:
            raise RuntimeError(
                f"PushTEnv.sample_planning_tasks collected only {n_collected}/{n_tasks} tasks in {max_attempts} attempts"
            )

        init_states = torch.cat(collected_init, dim=0)[:n_tasks].clone()
        goal_states = torch.cat(collected_goal, dim=0)[:n_tasks].clone()

        # In distractor / ood_distractor modes, goal observation is captured at an independent distractor draw
        if mode in ("distractor", "ood_distractor"):
            goal_states[:, 6] = (torch.rand((n_tasks,), generator=gen, device=self.device) * 2.0 - 1.0) * math.pi
            goal_states[:, 8:12] = torch.rand((n_tasks, 4), generator=gen, device=self.device) * 2.0 - 1.0

        goal_obs = self.render_obs(goal_states, distractor_mode=mode)
        return init_states, goal_states, goal_obs


class F:
    @staticmethod
    def normalize_2d(v: torch.Tensor) -> torch.Tensor:
        return v / (torch.linalg.norm(v, dim=-1, keepdim=True) + 1e-8)


class PointMazeEnv(BaseVisualEnv):
    """
    Top-down 32x32 RGB U-Maze with a solid impassable central horizontal barrier wall.
    Central barrier wall rectangle: x in [-1.0, 0.35], y in [-0.18, 0.18].
    Opening on the right side (x in [0.35, 1.0]).

    State vector (dim = 8):
        0:2 -> (ax, ay) agent position in free space
        2   -> collided (1.0 if blocked/clamped by wall on last step, else 0.0)
        3   -> phi_orb  orbiting exogenous dot phase
        4   -> omega_orb orbiting exogenous dot angular speed
        5   -> psi_wave drifting background lighting wave phase
        6:8 -> wave_dir / static bg orientation parameters
    """

    STATE_DIM = 8
    AGENT_RADIUS = 0.10
    WALL_X_MIN = -1.02
    WALL_X_MAX = 0.35
    WALL_Y_MIN = -0.18
    WALL_Y_MAX = 0.18
    AA_WIDTH = 0.022

    # Reflex vertices of expanded obstacle [-1.0, 0.45] x [-0.28, 0.28] for exact shortest-path geodesic
    CORNER_BOT = (0.452, -0.282)
    CORNER_TOP = (0.452, 0.282)

    def _resolve_wall_collision(self, pos: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Push agent circle (radius 0.10) outside central barrier [-1.02, 0.35] x [-0.18, 0.18]."""
        cx = 0.5 * (self.WALL_X_MIN + self.WALL_X_MAX)
        cy = 0.5 * (self.WALL_Y_MIN + self.WALL_Y_MAX)
        hx = 0.5 * (self.WALL_X_MAX - self.WALL_X_MIN)
        hy = 0.5 * (self.WALL_Y_MAX - self.WALL_Y_MIN)

        sdf, normal = _box_sdf_and_normal(pos, (cx, cy), (hx, hy), corner_radius=0.0)
        pen = torch.clamp(self.AGENT_RADIUS - sdf, min=0.0)
        collided = (pen > 1e-5).to(torch.float32)
        resolved = pos + pen.unsqueeze(-1) * normal
        resolved = torch.clamp(resolved, -0.90, 0.90)
        return resolved, collided

    @torch.no_grad()
    def step_sim(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        state, action, is_1d = self._ensure_batch(state, action)
        pos = state[:, 0:2]
        phi_orb = state[:, 3]
        omega_orb = state[:, 4]
        psi_wave = state[:, 5]
        wave_params = state[:, 6:8]

        # Axis-separated sliding collision resolution so agent slides along wall surface or stalls if pushing normal
        pos_x = torch.stack([torch.clamp(pos[:, 0] + action[:, 0], -0.90, 0.90), pos[:, 1]], dim=-1)
        pos_x, col_x = self._resolve_wall_collision(pos_x)
        pos_xy = torch.stack([pos_x[:, 0], torch.clamp(pos_x[:, 1] + action[:, 1], -0.90, 0.90)], dim=-1)
        pos_next, col_y = self._resolve_wall_collision(pos_xy)
        collided = torch.maximum(col_x, col_y)

        phi_next = wrap_angle(phi_orb + omega_orb)
        psi_next = wrap_angle(psi_wave + 0.12)

        next_state = torch.cat(
            [
                pos_next,
                collided.unsqueeze(-1),
                phi_next.unsqueeze(-1),
                omega_orb.unsqueeze(-1),
                psi_next.unsqueeze(-1),
                wave_params,
            ],
            dim=-1,
        )
        return next_state.squeeze(0) if is_1d else next_state

    @staticmethod
    def _segment_intersects_open_box(
        p1: torch.Tensor, p2: torch.Tensor, xmin: float, xmax: float, ymin: float, ymax: float
    ) -> torch.Tensor:
        """
        Vectorized Liang-Barsky slab intersection test between segments [p1, p2] and open box (xmin, xmax) x (ymin, ymax).
        p1, p2: (..., 2) -> returns bool tensor (...,)
        """
        d = p2 - p1
        dx = d[..., 0]
        dy = d[..., 1]

        # Handle near-zero dx or dy safely
        eps = 1e-9
        inv_dx = torch.where(dx.abs() > eps, 1.0 / torch.where(dx.abs() > eps, dx, torch.ones_like(dx)), torch.zeros_like(dx))
        inv_dy = torch.where(dy.abs() > eps, 1.0 / torch.where(dy.abs() > eps, dy, torch.ones_like(dy)), torch.zeros_like(dy))

        tx1 = (xmin - p1[..., 0]) * inv_dx
        tx2 = (xmax - p1[..., 0]) * inv_dx
        tmin_x = torch.where(dx.abs() > eps, torch.minimum(tx1, tx2), torch.where((p1[..., 0] > xmin) & (p1[..., 0] < xmax), torch.full_like(dx, -1e9), torch.full_like(dx, 1e9)))
        tmax_x = torch.where(dx.abs() > eps, torch.maximum(tx1, tx2), torch.where((p1[..., 0] > xmin) & (p1[..., 0] < xmax), torch.full_like(dx, 1e9), torch.full_like(dx, -1e9)))

        ty1 = (ymin - p1[..., 1]) * inv_dy
        ty2 = (ymax - p1[..., 1]) * inv_dy
        tmin_y = torch.where(dy.abs() > eps, torch.minimum(ty1, ty2), torch.where((p1[..., 1] > ymin) & (p1[..., 1] < ymax), torch.full_like(dy, -1e9), torch.full_like(dy, 1e9)))
        tmax_y = torch.where(dy.abs() > eps, torch.maximum(ty1, ty2), torch.where((p1[..., 1] > ymin) & (p1[..., 1] < ymax), torch.full_like(dy, 1e9), torch.full_like(dy, -1e9)))

        t_enter = torch.maximum(torch.maximum(tmin_x, tmin_y), torch.zeros_like(dx))
        t_exit = torch.minimum(torch.minimum(tmax_x, tmax_y), torch.ones_like(dx))
        return t_exit > (t_enter + 1e-6)

    def geodesic_distance(self, xy1: torch.Tensor, xy2: torch.Tensor) -> torch.Tensor:
        """
        Exact analytical shortest-path geodesic distance around the U-maze central wall
        via the 2-reflex-vertex visibility graph {CORNER_BOT, CORNER_TOP}.
        xy1, xy2: (..., 2) -> returns (...,)
        """
        dev = xy1.device
        xy1 = xy1.to(dtype=torch.float32)
        xy2 = xy2.to(dtype=torch.float32)
        w0 = torch.tensor(self.CORNER_BOT, device=dev, dtype=torch.float32).expand_as(xy1)
        w1 = torch.tensor(self.CORNER_TOP, device=dev, dtype=torch.float32).expand_as(xy1)

        # Open obstacle interior expanded by agent radius (0.45, +-0.28)
        bx0, bx1, by0, by1 = -1.05, 0.448, -0.278, 0.278
        inf = torch.full(xy1.shape[:-1], 1e6, device=dev, dtype=torch.float32)

        los_12 = ~self._segment_intersects_open_box(xy1, xy2, bx0, bx1, by0, by1)
        los_1_w0 = ~self._segment_intersects_open_box(xy1, w0, bx0, bx1, by0, by1)
        los_1_w1 = ~self._segment_intersects_open_box(xy1, w1, bx0, bx1, by0, by1)
        los_w0_2 = ~self._segment_intersects_open_box(w0, xy2, bx0, bx1, by0, by1)
        los_w1_2 = ~self._segment_intersects_open_box(w1, xy2, bx0, bx1, by0, by1)

        d_12 = torch.linalg.norm(xy1 - xy2, dim=-1)
        d_1_w0 = torch.linalg.norm(xy1 - w0, dim=-1)
        d_1_w1 = torch.linalg.norm(xy1 - w1, dim=-1)
        d_w0_2 = torch.linalg.norm(w0 - xy2, dim=-1)
        d_w1_2 = torch.linalg.norm(w1 - xy2, dim=-1)
        d_w0_w1 = float(self.CORNER_TOP[1] - self.CORNER_BOT[1])

        c0 = torch.where(los_12, d_12, inf)
        c1 = torch.where(los_1_w0 & los_w0_2, d_1_w0 + d_w0_2, inf)
        c2 = torch.where(los_1_w1 & los_w1_2, d_1_w1 + d_w1_2, inf)
        c3 = torch.where(los_1_w0 & los_w1_2, d_1_w0 + d_w0_w1 + d_w1_2, inf)
        c4 = torch.where(los_1_w1 & los_w0_2, d_1_w1 + d_w0_w1 + d_w0_2, inf)

        return torch.minimum(torch.minimum(torch.minimum(c0, c1), torch.minimum(c2, c3)), c4)

    @torch.no_grad()
    def render_obs(self, state: torch.Tensor, distractor_mode: Optional[str] = None) -> torch.Tensor:
        mode = distractor_mode if distractor_mode is not None else self.distractor_mode
        state, is_1d = self._ensure_batch(state)
        B = state.shape[0]
        gx = self.gx.unsqueeze(0)
        gy = self.gy.unsqueeze(0)
        grid = self.grid.unsqueeze(0)

        if mode == "clean":
            img = torch.tensor([0.06, 0.07, 0.10], device=self.device).view(1, 3, 1, 1).expand(B, 3, 32, 32).clone()
        else:
            # Smooth drifting background lighting wave + linear static spatial gradient tint
            psi = state[:, 5].view(B, 1, 1)
            u1 = state[:, 6].view(B, 1, 1)
            u2 = state[:, 7].view(B, 1, 1)
            wave = torch.cos(psi) * gx + torch.sin(psi) * gy
            r = 0.11 + 0.07 * wave + 0.08 * u1 * gx - 0.05 * u2 * gy
            g = 0.09 - 0.05 * wave + 0.07 * u2 * gy
            b = 0.16 + 0.08 * wave - 0.07 * u1 * gx + 0.06 * u2
            img = torch.clamp(torch.stack([r, g, b], dim=1), 0.0, 1.0)

            # Orbiting exogenous magenta dot
            phi = state[:, 3]
            orb_pos = torch.stack([0.74 * torch.cos(phi), 0.68 * torch.sin(phi)], dim=-1).view(B, 1, 1, 2)
            sdf_orb = torch.linalg.norm(grid - orb_pos, dim=-1) - 0.11
            alpha_orb = torch.sigmoid(-sdf_orb / self.AA_WIDTH).unsqueeze(1)
            orb_color = torch.tensor([0.94, 0.16, 0.86], device=self.device).view(1, 3, 1, 1)
            img = img * (1.0 - alpha_orb) + orb_color * alpha_orb

        # Solid central barrier wall [-1.0, 0.35] x [-0.18, 0.18]
        w_cx = 0.5 * (self.WALL_X_MIN + self.WALL_X_MAX)
        w_cy = 0.5 * (self.WALL_Y_MIN + self.WALL_Y_MAX)
        w_hx = 0.5 * (self.WALL_X_MAX - self.WALL_X_MIN)
        w_hy = 0.5 * (self.WALL_Y_MAX - self.WALL_Y_MIN)
        qx = (gx - w_cx).abs() - w_hx
        qy = (gy - w_cy).abs() - w_hy
        sdf_wall = torch.hypot(torch.clamp(qx, min=0.0), torch.clamp(qy, min=0.0)) + torch.clamp(
            torch.maximum(qx, qy), max=0.0
        )
        alpha_wall = torch.sigmoid(-sdf_wall / 0.018).unsqueeze(1)
        wall_color = torch.tensor([0.52, 0.56, 0.64], device=self.device).view(1, 3, 1, 1)
        img = img * (1.0 - alpha_wall) + wall_color * alpha_wall

        # Cyan Agent circle
        a_pos = state[:, 0:2].view(B, 1, 1, 2)
        sdf_a = torch.linalg.norm(grid - a_pos, dim=-1) - self.AGENT_RADIUS
        alpha_a = torch.sigmoid(-sdf_a / self.AA_WIDTH).unsqueeze(1)
        a_color = torch.tensor([0.10, 0.90, 0.95], device=self.device).view(1, 3, 1, 1)
        img = img * (1.0 - alpha_a) + a_color * alpha_a

        img = torch.clamp(img, 0.0, 1.0)
        return img.squeeze(0) if is_1d else img

    @torch.no_grad()
    def sample_free_positions(self, n: int, generator: torch.Generator) -> torch.Tensor:
        """Sample uniform valid agent positions across bottom corridor, top corridor, and right U-bend."""
        region = torch.randint(0, 3, (n,), generator=generator, device=self.device)
        u = torch.rand((n, 2), generator=generator, device=self.device)
        # Region 0: bottom corridor [-0.88, 0.42] x [-0.88, -0.30]
        p0 = torch.stack([-0.88 + 1.30 * u[:, 0], -0.88 + 0.58 * u[:, 1]], dim=-1)
        # Region 1: top corridor [-0.88, 0.42] x [0.30, 0.88]
        p1 = torch.stack([-0.88 + 1.30 * u[:, 0], 0.30 + 0.58 * u[:, 1]], dim=-1)
        # Region 2: right U-bend corridor [0.46, 0.88] x [-0.88, 0.88]
        p2 = torch.stack([0.46 + 0.42 * u[:, 0], -0.88 + 1.76 * u[:, 1]], dim=-1)
        pos = torch.where((region == 0).unsqueeze(-1), p0, torch.where((region == 1).unsqueeze(-1), p1, p2))
        pos, _ = self._resolve_wall_collision(pos)
        return pos

    @torch.no_grad()
    def sample_initial_states(self, n_eps: int, generator: torch.Generator) -> torch.Tensor:
        pos = self.sample_free_positions(n_eps, generator)
        collided = torch.zeros((n_eps, 1), device=self.device)
        phi = ((torch.rand((n_eps, 1), generator=generator, device=self.device) * 2.0 - 1.0) * math.pi)
        omega = 0.16 + 0.10 * torch.rand((n_eps, 1), generator=generator, device=self.device)
        psi = ((torch.rand((n_eps, 1), generator=generator, device=self.device) * 2.0 - 1.0) * math.pi)
        wave_params = torch.rand((n_eps, 2), generator=generator, device=self.device) * 2.0 - 1.0
        return torch.cat([pos, collided, phi, omega, psi, wave_params], dim=-1)

    @torch.no_grad()
    def generate_offline_dataset(
        self,
        n_eps: int = 400,
        ep_len: int = 40,
        seed: int = 0,
        distractor_mode: Optional[str] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Generate offline dataset covering smooth exploration, wall collisions, resting steps,
        and full U-bend traversals between bottom and top corridors.
        """
        mode = distractor_mode if distractor_mode is not None else self.distractor_mode
        gen = torch.Generator(device=self.device)
        gen.manual_seed(seed * 10009 + 31)

        state = self.sample_initial_states(n_eps, gen)
        states_list = [state]
        frames_list = [self.render_obs(state, distractor_mode=mode)]
        actions_list = []

        # Half of episodes follow multi-waypoint U-bend traversal + noise; half do smooth random walk (including wall hits)
        guided = torch.rand((n_eps,), generator=gen, device=self.device) < 0.50
        start_bottom = state[:, 1] < 0.0
        vel = torch.zeros((n_eps, 2), device=self.device)

        for t in range(ep_len):
            noise = (torch.rand((n_eps, 2), generator=gen, device=self.device) * 2.0 - 1.0) * 0.14
            vel = 0.65 * vel + 0.55 * noise
            rand_act = torch.clamp(vel, -self.MAX_ACTION, self.MAX_ACTION)

            # Waypoint sequence around the U-bend
            pos = state[:, 0:2]
            if t < ep_len // 2:
                wp_x = torch.full((n_eps,), 0.66, device=self.device)
                wp_y = torch.where(
                    start_bottom,
                    torch.full((n_eps,), -0.45, device=self.device),
                    torch.full((n_eps,), 0.45, device=self.device),
                )
            elif t < int(0.72 * ep_len):
                wp_x = torch.full((n_eps,), 0.66, device=self.device)
                wp_y = torch.where(
                    start_bottom,
                    torch.full((n_eps,), 0.55, device=self.device),
                    torch.full((n_eps,), -0.55, device=self.device),
                )
            else:
                wp_x = torch.full((n_eps,), -0.55, device=self.device)
                wp_y = torch.where(
                    start_bottom,
                    torch.full((n_eps,), 0.55, device=self.device),
                    torch.full((n_eps,), -0.55, device=self.device),
                )
            wp_bend = torch.stack([wp_x, wp_y], dim=-1)
            dir_wp = F.normalize_2d(wp_bend - pos)
            guided_act = torch.clamp(dir_wp * 0.13 + 0.04 * noise, -self.MAX_ACTION, self.MAX_ACTION)

            act = torch.where(guided.unsqueeze(-1), guided_act, rand_act)
            idle = torch.rand((n_eps,), generator=gen, device=self.device) < 0.08
            act = torch.where(idle.unsqueeze(-1), noise * 0.05, act)
            act = torch.clamp(act, -self.MAX_ACTION, self.MAX_ACTION)

            state = self.step_sim(state, act)
            actions_list.append(act)
            states_list.append(state)
            frames_list.append(self.render_obs(state, distractor_mode=mode))

        frames = torch.stack(frames_list, dim=1)
        actions = torch.stack(actions_list, dim=1)
        states = torch.stack(states_list, dim=1)
        return frames, actions, states

    @torch.no_grad()
    def sample_planning_tasks(
        self, n_tasks: int = 32, seed: int = 123, eval_mode: Optional[str] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Generate 32 U-Maze navigation tasks:
        - 75% (24 tasks): Euclidean-vs-Geodesic cross-wall traps (bottom-left <-> top-left around U-bend, geodesic in [1.45, 2.75]).
        - 25% (8 tasks): Single-corner U-bend tasks (corridor <-> right bend, geodesic in [0.95, 1.55]).
        All tasks are 100% reachable well within 30 steps.
        """
        mode = eval_mode if eval_mode is not None else self.distractor_mode
        gen = torch.Generator(device=self.device)
        gen.manual_seed(seed * 9967 + 71)

        n_cross = int(round(0.75 * n_tasks))
        n_corner = n_tasks - n_cross

        init_states = self.sample_initial_states(n_tasks, gen)
        goal_states = init_states.clone()

        # Cross-wall tasks: x in [-0.68, -0.14], opposite sides of central barrier
        u_init = torch.rand((n_cross, 2), generator=gen, device=self.device)
        u_goal = torch.rand((n_cross, 2), generator=gen, device=self.device)
        flip = torch.rand((n_cross,), generator=gen, device=self.device) < 0.5

        x_i = -0.68 + 0.54 * u_init[:, 0]
        y_i_bot = -0.72 + 0.36 * u_init[:, 1]
        y_i_top = 0.36 + 0.36 * u_init[:, 1]
        y_i = torch.where(flip, y_i_top, y_i_bot)

        x_g = -0.68 + 0.54 * u_goal[:, 0]
        y_g = torch.where(flip, -0.72 + 0.36 * u_goal[:, 1], 0.36 + 0.36 * u_goal[:, 1])

        init_states[:n_cross, 0] = x_i
        init_states[:n_cross, 1] = y_i
        goal_states[:n_cross, 0] = x_g
        goal_states[:n_cross, 1] = y_g

        # Single-corner tasks: corridor to right bend around one corner
        uc_i = torch.rand((n_corner, 2), generator=gen, device=self.device)
        uc_g = torch.rand((n_corner, 2), generator=gen, device=self.device)
        flip_c = torch.rand((n_corner,), generator=gen, device=self.device) < 0.5
        init_states[n_cross:, 0] = -0.35 + 0.55 * uc_i[:, 0]
        init_states[n_cross:, 1] = torch.where(flip_c, -0.68 + 0.30 * uc_i[:, 1], 0.38 + 0.30 * uc_i[:, 1])
        goal_states[n_cross:, 0] = 0.52 + 0.28 * uc_g[:, 0]
        goal_states[n_cross:, 1] = torch.where(flip_c, 0.20 + 0.38 * uc_g[:, 1], -0.58 + 0.38 * uc_g[:, 1])

        if mode != "clean":
            goal_states[:, 3] = (torch.rand((n_tasks,), generator=gen, device=self.device) * 2.0 - 1.0) * math.pi
            goal_states[:, 5] = (torch.rand((n_tasks,), generator=gen, device=self.device) * 2.0 - 1.0) * math.pi
            goal_states[:, 6:8] = torch.rand((n_tasks, 2), generator=gen, device=self.device) * 2.0 - 1.0

        goal_obs = self.render_obs(goal_states, distractor_mode=mode)
        return init_states, goal_states, goal_obs


class MultiObjectEnv(BaseVisualEnv):
    """
    Two-Timescale Contact Arena + Static & Orbiting Distractors (32x32 RGB).
    Contains:
      - Cyan Agent (circle r=0.10, moves every step)
      - Green Light Puck (circle r=0.11, moves easily on contact + short momentum glide, ~25% of offline steps)
      - Amber Heavy Block (rounded square half=0.115, moves ONLY on strong sustained contact > stiction threshold, ~8% of offline steps)
      - Static background clutter + Orbiting magenta predictable distractor

    State vector (dim = 15):
        0:2   -> (ax, ay)   cyan agent position
        2:4   -> (px, py)   green light puck position
        4:6   -> (pvx, pvy) light puck glide velocity
        6:8   -> (hx, hy)   amber heavy block position
        8     -> heavy_has_moved (0.0 strictly pre-contact, 1.0 once heavy block has moved)
        9     -> phi        orbiting magenta distractor phase
        10    -> omega      orbiting magenta distractor angular velocity
        11:15 -> bg_params  4 static per-episode background clutter parameters
    """

    STATE_DIM = 15
    AGENT_RADIUS = 0.120
    PUCK_RADIUS = 0.092
    HEAVY_HALF = (0.074, 0.074)
    HEAVY_CORNER = 0.014
    STICTION_PEN = 0.022
    AA_WIDTH = 0.020

    @torch.no_grad()
    def step_sim(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        state, action, is_1d = self._ensure_batch(state, action)

        a_pos = state[:, 0:2]
        p_pos = state[:, 2:4]
        p_vel = state[:, 4:6]
        h_pos = state[:, 6:8]
        h_moved = state[:, 8]
        phi = state[:, 9]
        omega = state[:, 10]
        bg_params = state[:, 11:15]

        a_prop = torch.clamp(a_pos + action, -0.89, 0.89)

        # 1. Agent -> Light Puck contact (zero stiction, imparts push + momentum glide)
        diff_ap = p_pos - a_prop
        dist_ap = torch.linalg.norm(diff_ap, dim=-1)
        min_ap = self.AGENT_RADIUS + self.PUCK_RADIUS
        pen_ap = torch.clamp(min_ap - dist_ap, min=0.0)
        n_ap = diff_ap / (dist_ap.unsqueeze(-1) + 1e-8)

        p_vel_next = 0.48 * p_vel + 0.85 * pen_ap.unsqueeze(-1) * n_ap
        # Clamp tiny residual glide below noise floor so resting steps truly come to rest
        p_vel_next = torch.where(
            (torch.linalg.norm(p_vel_next, dim=-1, keepdim=True) < 0.004),
            torch.zeros_like(p_vel_next),
            p_vel_next,
        )
        p_next = torch.clamp(p_pos + p_vel_next, -0.86, 0.86)
        a_prop = torch.clamp(a_prop - 0.20 * pen_ap.unsqueeze(-1) * n_ap, -0.89, 0.89)

        # 2. Agent -> Heavy Block contact (requires overcoming static stiction threshold!)
        rel_ah = a_prop - h_pos
        sdf_h, n_ah = _box_sdf_and_normal(rel_ah, (0.0, 0.0), self.HEAVY_HALF, self.HEAVY_CORNER)
        pen_ah = torch.clamp(self.AGENT_RADIUS - sdf_h, min=0.0)
        eff_push = torch.clamp(pen_ah - self.STICTION_PEN, min=0.0)
        heavy_pushed = (eff_push > 0.0).to(torch.float32)

        h_next = torch.clamp(h_pos - 0.75 * eff_push.unsqueeze(-1) * n_ah, -0.80, 0.80)
        # Resolve remaining agent-heavy block overlap
        sdf_h2, n_ah2 = _box_sdf_and_normal(a_prop - h_next, (0.0, 0.0), self.HEAVY_HALF, self.HEAVY_CORNER)
        pen_rem = torch.clamp(self.AGENT_RADIUS - sdf_h2, min=0.0)
        a_next = torch.clamp(a_prop + pen_rem.unsqueeze(-1) * n_ah2, -0.89, 0.89)

        # 3. Light Puck <-> Heavy Block non-penetration (light puck bounces off heavy block without moving it)
        sdf_ph, n_ph = _box_sdf_and_normal(p_next - h_next, (0.0, 0.0), self.HEAVY_HALF, self.HEAVY_CORNER)
        pen_ph = torch.clamp(self.PUCK_RADIUS - sdf_ph, min=0.0)
        p_next = torch.clamp(p_next + pen_ph.unsqueeze(-1) * n_ph, -0.86, 0.86)

        h_moved_next = torch.maximum(h_moved, heavy_pushed)
        phi_next = wrap_angle(phi + omega)

        next_state = torch.cat(
            [
                a_next,
                p_next,
                p_vel_next,
                h_next,
                h_moved_next.unsqueeze(-1),
                phi_next.unsqueeze(-1),
                omega.unsqueeze(-1),
                bg_params,
            ],
            dim=-1,
        )
        return next_state.squeeze(0) if is_1d else next_state

    @torch.no_grad()
    def render_obs(self, state: torch.Tensor, distractor_mode: Optional[str] = None) -> torch.Tensor:
        mode = distractor_mode if distractor_mode is not None else (
            "distractor" if self.distractor_mode == "clean" else self.distractor_mode
        )
        # MultiObjectEnv defaults to distractors active unless explicitly passed "clean"
        if distractor_mode == "clean":
            mode = "clean"
        state, is_1d = self._ensure_batch(state)
        B = state.shape[0]
        grid = self.grid.unsqueeze(0)

        img = self._render_static_patch_bg(state[:, 11:15], mode)

        if mode != "clean":
            phi = state[:, 9]
            orb_pos = torch.stack([0.74 * torch.cos(phi), 0.66 * torch.sin(phi)], dim=-1).view(B, 1, 1, 2)
            sdf_orb = torch.linalg.norm(grid - orb_pos, dim=-1) - 0.12
            alpha_orb = torch.sigmoid(-sdf_orb / self.AA_WIDTH).unsqueeze(1)
            orb_color = torch.tensor([0.95, 0.14, 0.88], device=self.device).view(1, 3, 1, 1)
            img = img * (1.0 - alpha_orb) + orb_color * alpha_orb

        # Amber Heavy Block (rounded square)
        h_pos = state[:, 6:8].view(B, 1, 1, 2)
        rel_h = (grid - h_pos).abs()
        qx = rel_h[..., 0] - self.HEAVY_HALF[0]
        qy = rel_h[..., 1] - self.HEAVY_HALF[1]
        sdf_h = torch.hypot(torch.clamp(qx, min=0.0), torch.clamp(qy, min=0.0)) + torch.clamp(
            torch.maximum(qx, qy), max=0.0
        ) - self.HEAVY_CORNER
        alpha_h = torch.sigmoid(-sdf_h / self.AA_WIDTH).unsqueeze(1)
        h_color = torch.tensor([0.46, 0.32, 0.13], device=self.device).view(1, 3, 1, 1)
        img = img * (1.0 - alpha_h) + h_color * alpha_h

        # Green Light Puck
        p_pos = state[:, 2:4].view(B, 1, 1, 2)
        sdf_p = torch.linalg.norm(grid - p_pos, dim=-1) - self.PUCK_RADIUS
        alpha_p = torch.sigmoid(-sdf_p / self.AA_WIDTH).unsqueeze(1)
        p_color = torch.tensor([0.16, 0.78, 0.28], device=self.device).view(1, 3, 1, 1)
        img = img * (1.0 - alpha_p) + p_color * alpha_p

        # Cyan Agent
        a_pos = state[:, 0:2].view(B, 1, 1, 2)
        sdf_a = torch.linalg.norm(grid - a_pos, dim=-1) - self.AGENT_RADIUS
        alpha_a = torch.sigmoid(-sdf_a / self.AA_WIDTH).unsqueeze(1)
        a_color = torch.tensor([0.10, 0.95, 1.00], device=self.device).view(1, 3, 1, 1)
        img = img * (1.0 - alpha_a) + a_color * alpha_a

        img = torch.clamp(img, 0.0, 1.0)
        return img.squeeze(0) if is_1d else img

    @torch.no_grad()
    def sample_initial_states(self, n_eps: int, generator: torch.Generator) -> torch.Tensor:
        h_pos = (torch.rand((n_eps, 2), generator=generator, device=self.device) * 2.0 - 1.0) * 0.54
        p_pos = (torch.rand((n_eps, 2), generator=generator, device=self.device) * 2.0 - 1.0) * 0.68
        for _ in range(8):
            overlap_hp = torch.linalg.norm(p_pos - h_pos, dim=-1) < 0.34
            if not overlap_hp.any():
                break
            p_pos = torch.where(
                overlap_hp.unsqueeze(-1),
                (torch.rand((n_eps, 2), generator=generator, device=self.device) * 2.0 - 1.0) * 0.68,
                p_pos,
            )

        a_pos = (torch.rand((n_eps, 2), generator=generator, device=self.device) * 2.0 - 1.0) * 0.80
        for _ in range(10):
            too_close = (torch.linalg.norm(a_pos - h_pos, dim=-1) < 0.32) | (
                torch.linalg.norm(a_pos - p_pos, dim=-1) < 0.28
            )
            if not too_close.any():
                break
            a_pos = torch.where(
                too_close.unsqueeze(-1),
                (torch.rand((n_eps, 2), generator=generator, device=self.device) * 2.0 - 1.0) * 0.80,
                a_pos,
            )

        p_vel = torch.zeros((n_eps, 2), device=self.device)
        h_moved = torch.zeros((n_eps, 1), device=self.device)
        phi = (torch.rand((n_eps, 1), generator=generator, device=self.device) * 2.0 - 1.0) * math.pi
        omega = 0.17 + 0.10 * torch.rand((n_eps, 1), generator=generator, device=self.device)
        bg_params = torch.rand((n_eps, 4), generator=generator, device=self.device) * 2.0 - 1.0
        return torch.cat([a_pos, p_pos, p_vel, h_pos, h_moved, phi, omega, bg_params], dim=-1)

    def __init__(self, distractor_mode: str = "distractor", device: str | torch.device = "cuda"):
        super().__init__(distractor_mode=distractor_mode, device=device)

    @torch.no_grad()
    def generate_offline_dataset(
        self,
        n_eps: int = 400,
        ep_len: int = 40,
        seed: int = 0,
        distractor_mode: Optional[str] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Generate offline dataset calibrated for two-timescale interaction:
        - Cyan agent moves ~92% of steps
        - Green light puck moves ~25% of steps
        - Amber heavy block moves ~8% of steps (rare sustained strong contact!)
        """
        mode = distractor_mode if distractor_mode is not None else self.distractor_mode
        gen = torch.Generator(device=self.device)
        gen.manual_seed(seed * 10037 + 89)

        state = self.sample_initial_states(n_eps, gen)
        states_list = [state]
        frames_list = [self.render_obs(state, distractor_mode=mode)]
        actions_list = []

        # Episode behavioral mixture calibrated to hit ~25% puck motion and ~8-9% heavy-block motion
        u_role = torch.rand((n_eps,), generator=gen, device=self.device)
        chase_puck = u_role < 0.60
        push_heavy = (u_role >= 0.60) & (u_role < 0.95)
        heavy_start = torch.randint(8, max(9, ep_len - 14), (n_eps,), generator=gen, device=self.device)
        puck_start = torch.randint(2, max(3, ep_len - 18), (n_eps,), generator=gen, device=self.device)
        vel = torch.zeros((n_eps, 2), device=self.device)

        for t in range(ep_len):
            noise = (torch.rand((n_eps, 2), generator=gen, device=self.device) * 2.0 - 1.0) * 0.14
            vel = 0.65 * vel + 0.55 * noise
            rand_act = torch.clamp(vel, -self.MAX_ACTION, self.MAX_ACTION)

            dir_puck = F.normalize_2d(state[:, 2:4] - state[:, 0:2])
            puck_act = torch.clamp(dir_puck * 0.125 + 0.03 * noise, -self.MAX_ACTION, self.MAX_ACTION)

            dir_heavy = F.normalize_2d(state[:, 6:8] - state[:, 0:2])
            heavy_act = torch.clamp(dir_heavy * 0.145 + 0.015 * noise, -self.MAX_ACTION, self.MAX_ACTION)

            act = rand_act
            active_puck = chase_puck & (t >= puck_start) & (t < puck_start + 16)
            active_heavy = push_heavy & (t >= heavy_start) & (t < heavy_start + 16)
            act = torch.where(active_puck.unsqueeze(-1), puck_act, act)
            act = torch.where(active_heavy.unsqueeze(-1), heavy_act, act)

            idle = torch.rand((n_eps,), generator=gen, device=self.device) < 0.08
            act = torch.where(idle.unsqueeze(-1), noise * 0.04, act)
            act = torch.clamp(act, -self.MAX_ACTION, self.MAX_ACTION)

            state = self.step_sim(state, act)
            actions_list.append(act)
            states_list.append(state)
            frames_list.append(self.render_obs(state, distractor_mode=mode))

        frames = torch.stack(frames_list, dim=1)
        actions = torch.stack(actions_list, dim=1)
        states = torch.stack(states_list, dim=1)
        return frames, actions, states

    @torch.no_grad()
    def sample_planning_tasks(
        self, n_tasks: int = 32, seed: int = 123, eval_mode: Optional[str] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Generate 32 guaranteed physically solvable Heavy-Block pushing tasks via expert rollouts.
        """
        mode = eval_mode if eval_mode is not None else self.distractor_mode
        gen = torch.Generator(device=self.device)
        gen.manual_seed(seed * 9949 + 97)

        collected_init = []
        collected_goal = []
        batch_pool = max(128, n_tasks * 4)
        max_attempts = 40
        attempts = 0

        while sum(x.shape[0] for x in collected_init) < n_tasks and attempts < max_attempts:
            attempts += 1
            s0 = self.sample_initial_states(batch_pool, gen)
            s0[:, 6:8] = (torch.rand((batch_pool, 2), generator=gen, device=self.device) * 2.0 - 1.0) * 0.34
            ang = (torch.rand((batch_pool,), generator=gen, device=self.device) * 2.0 - 1.0) * math.pi
            rad = 0.30 + 0.08 * torch.rand((batch_pool,), generator=gen, device=self.device)
            s0[:, 0] = torch.clamp(s0[:, 6] + rad * torch.cos(ang), -0.85, 0.85)
            s0[:, 1] = torch.clamp(s0[:, 7] + rad * torch.sin(ang), -0.85, 0.85)

            # Ensure light puck does not start directly between agent and heavy block
            puck_side_ang = ang + 1.4 + 0.8 * torch.rand((batch_pool,), generator=gen, device=self.device)
            s0[:, 2] = torch.clamp(s0[:, 6] + 0.52 * torch.cos(puck_side_ang), -0.80, 0.80)
            s0[:, 3] = torch.clamp(s0[:, 7] + 0.52 * torch.sin(puck_side_ang), -0.80, 0.80)

            push_dir = F.normalize_2d(s0[:, 6:8] - s0[:, 0:2])
            s = s0.clone()
            for _ in range(8):
                to_h = s[:, 6:8] - s[:, 0:2]
                steer = F.normalize_2d(0.75 * F.normalize_2d(to_h) + 0.25 * push_dir)
                act = torch.clamp(steer * 0.105, -self.MAX_ACTION, self.MAX_ACTION)
                s = self.step_sim(s, act)

            disp = torch.linalg.norm(s[:, 6:8] - s0[:, 6:8], dim=-1)
            agent_near_h = torch.linalg.norm(s[:, 0:2] - s[:, 6:8], dim=-1) < 0.28
            not_jammed = s[:, 6:8].abs().max(dim=-1).values < 0.68
            disp_max = 0.55 if attempts < max_attempts else 0.75
            valid = (disp >= 0.24) & (disp <= disp_max) & agent_near_h & not_jammed
            if valid.any():
                collected_init.append(s0[valid])
                collected_goal.append(s[valid])

        n_collected = sum(x.shape[0] for x in collected_init)
        if n_collected < n_tasks:
            raise RuntimeError(
                f"MultiObjectEnv.sample_planning_tasks collected only {n_collected}/{n_tasks} tasks in {max_attempts} attempts"
            )

        init_states = torch.cat(collected_init, dim=0)[:n_tasks].clone()
        goal_states = torch.cat(collected_goal, dim=0)[:n_tasks].clone()

        if mode != "clean":
            goal_states[:, 9] = (torch.rand((n_tasks,), generator=gen, device=self.device) * 2.0 - 1.0) * math.pi
            goal_states[:, 11:15] = torch.rand((n_tasks, 4), generator=gen, device=self.device) * 2.0 - 1.0

        goal_obs = self.render_obs(goal_states, distractor_mode=mode)
        return init_states, goal_states, goal_obs


def make_env(env_name: str, device: str | torch.device = "cuda") -> BaseVisualEnv:
    """Factory for named benchmark environments."""
    mapping: Dict[str, Tuple[type, str]] = {
        "PushT-Clean": (PushTEnv, "clean"),
        "PushT-Distractor": (PushTEnv, "distractor"),
        "PushT-OOD-Distractor": (PushTEnv, "ood_distractor"),
        "PointMaze-Clean": (PointMazeEnv, "clean"),
        "PointMaze-U": (PointMazeEnv, "distractor"),
        "MultiObject-Contact": (MultiObjectEnv, "distractor"),
    }
    if env_name not in mapping:
        raise ValueError(f"Unknown env_name '{env_name}'. Valid: {list(mapping.keys())}")
    cls, mode = mapping[env_name]
    return cls(distractor_mode=mode, device=device)
