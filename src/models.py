"""
Clean, Modular JEPA World Model Architecture for Cycle 0 and Cycles 1-N Extensions.

Components:
- ConvEncoder: 4-layer strided Conv2d + SiLU -> Linear -> H (128) -> BN Projector -> Z (64), returning (H, Z).
- StandardPredictor: MLP [z_t, a_t] -> z_{t+1} (direct or un-gated residual).
- GatedResidualPredictor: Slow SVReg predictor z_{t+1} = z_t + c * f(z_t, a_t) with learned per-dim gate c0=0.1.
- JEPAWorldModel: Unified world-model container supporting EMA target encoders, rollouts, and plug-in heads.
"""

from __future__ import annotations

import copy
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvEncoder(nn.Module):
    """
    Visual Encoder mapping 32x32 RGB frames to BOTH pre-projector backbone representation H
    and post-projector latent Z.
    """

    def __init__(
        self,
        img_ch: int = 3,
        hidden_dim: int = 128,
        latent_dim: int = 64,
        use_bn_projector: bool = True,
    ):
        super().__init__()
        self.img_ch = img_ch
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.use_bn_projector = use_bn_projector

        # 32x32 -> 16x16 -> 8x8 -> 4x4 -> 2x2
        self.conv = nn.Sequential(
            nn.Conv2d(img_ch, 32, kernel_size=4, stride=2, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=4, stride=2, padding=1),
            nn.SiLU(inplace=True),
            nn.Flatten(),
        )
        self.backbone_fc = nn.Linear(128 * 2 * 2, hidden_dim)

        if use_bn_projector:
            self.projector = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim, bias=False),
                nn.BatchNorm1d(hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, latent_dim),
            )
        else:
            self.projector = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, latent_dim),
            )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (B, 3, 32, 32) float32 in [0, 1]
        Returns:
            H: (B, hidden_dim) pre-projector backbone features
            Z: (B, latent_dim) projected latent embeddings
        """
        feat = self.conv(x)
        h = self.backbone_fc(feat)
        z = self.projector(h)
        return h, z


class StandardPredictor(nn.Module):
    """
    Action-conditioned latent predictor: [z_t, a_t] -> z_{t+1} (direct MLP or un-gated residual).
    Normalizes action scale and embeds a_t before fusion so low-dimensional continuous actions
    in [-0.15, 0.15]^2 are not drowned out by 64-D latent vectors at initialization.
    """

    def __init__(
        self,
        latent_dim: int = 64,
        action_dim: int = 2,
        hidden_dim: int = 128,
        residual: bool = False,
        action_scale: float = 0.15,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.action_dim = action_dim
        self.residual = residual
        self.action_scale = action_scale

        self.act_embed = nn.Sequential(
            nn.Linear(action_dim, hidden_dim // 2),
            nn.GELU(),
        )
        self.net = nn.Sequential(
            nn.Linear(latent_dim + hidden_dim // 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        a_emb = self.act_embed(a / self.action_scale)
        out = self.net(torch.cat([z, a_emb], dim=-1))
        if self.residual:
            return z + out
        return out


class GatedResidualPredictor(nn.Module):
    """
    Slow SVReg gated residual predictor (Ren et al., arXiv:2611.35007):
        z_{t+1} = z_t + c * f(z_t, a_t)
    with learned per-dimension gate `c` initialized to `c0 = 0.1`.
    """

    def __init__(
        self,
        latent_dim: int = 64,
        action_dim: int = 2,
        hidden_dim: int = 128,
        c0: float = 0.1,
        action_scale: float = 0.15,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.action_dim = action_dim
        self.c0 = c0
        self.action_scale = action_scale

        self.act_embed = nn.Sequential(
            nn.Linear(action_dim, hidden_dim // 2),
            nn.GELU(),
        )
        self.net = nn.Sequential(
            nn.Linear(latent_dim + hidden_dim // 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.gate = nn.Parameter(torch.full((latent_dim,), float(c0)))

    def forward(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        a_emb = self.act_embed(a / self.action_scale)
        delta = self.net(torch.cat([z, a_emb], dim=-1))
        return z + self.gate * delta


class ActionContrastiveHead(nn.Module):
    """Training-only inverse dynamics head for AC-MTM (Boylan & Hokamp, arXiv:2608.17542)."""

    def __init__(self, latent_dim: int = 64, action_dim: int = 2, proj_dim: int = 64):
        super().__init__()
        self.trans_net = nn.Sequential(
            nn.Linear(latent_dim * 3, 128),
            nn.GELU(),
            nn.Linear(128, proj_dim),
        )
        self.act_net = nn.Sequential(
            nn.Linear(action_dim, 64),
            nn.GELU(),
            nn.Linear(64, proj_dim),
        )

    def forward(self, z_t: torch.Tensor, z_next: torch.Tensor, a_t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        u = F.normalize(self.trans_net(torch.cat([z_t, z_next, z_next - z_t], dim=-1)), dim=-1)
        v = F.normalize(self.act_net(a_t), dim=-1)
        return u, v


class MotionDiffModule(nn.Module):
    """Training-only pixel-difference encoder & latent-difference predictor for MotionJEPA (arXiv:2609.23881)."""

    def __init__(self, img_ch: int = 3, latent_dim: int = 64, diff_dim: int = 32):
        super().__init__()
        self.diff_enc = nn.Sequential(
            nn.Conv2d(img_ch, 16, kernel_size=4, stride=2, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(16, 32, kernel_size=4, stride=2, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.SiLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(64, diff_dim),
        )
        self.diff_pred = nn.Sequential(
            nn.Linear(latent_dim * 2, 128),
            nn.GELU(),
            nn.Linear(128, diff_dim),
        )

    def encode_pixel_diff(self, o_t: torch.Tensor, o_next: torch.Tensor) -> torch.Tensor:
        return self.diff_enc(o_next - o_t)

    def predict_latent_diff(self, z_t: torch.Tensor, z_next: torch.Tensor) -> torch.Tensor:
        return self.diff_pred(torch.cat([z_t, z_next], dim=-1))


class JEPAWorldModel(nn.Module):
    """
    Extensible JEPA World Model container wrapping encoder, predictor, optional EMA target encoder,
    and optional training-only auxiliary modules.
    """

    def __init__(
        self,
        encoder: ConvEncoder,
        predictor: nn.Module,
        use_ema_target: bool = False,
        aux_modules: Optional[Dict[str, nn.Module]] = None,
    ):
        super().__init__()
        self.encoder = encoder
        self.predictor = predictor
        self.aux = nn.ModuleDict(aux_modules or {})

        if use_ema_target:
            self.target_encoder: Optional[ConvEncoder] = copy.deepcopy(encoder)
            for p in self.target_encoder.parameters():
                p.requires_grad_(False)
        else:
            self.target_encoder = None

    def encode(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.encoder(obs)

    @torch.no_grad()
    def encode_target(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        assert self.target_encoder is not None
        self.target_encoder.eval()
        return self.target_encoder(obs)

    @torch.no_grad()
    def update_ema(self, tau: float = 0.99) -> None:
        if self.target_encoder is None:
            return
        for p_t, p_o in zip(self.target_encoder.parameters(), self.encoder.parameters()):
            p_t.data.mul_(tau).add_(p_o.data, alpha=1.0 - tau)
        for b_t, b_o in zip(self.target_encoder.buffers(), self.encoder.buffers()):
            b_t.data.copy_(b_o.data)

    def predict(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return self.predictor(z, a)

    def rollout(self, z0: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """
        Autoregressive latent rollout.
        Args:
            z0:      (B, D) initial latent embedding
            actions: (B, H, A) sequence of H actions
        Returns:
            z_seq:   (B, H + 1, D) sequence [z0, z_hat_1, ..., z_hat_H]
        """
        zs = [z0]
        z = z0
        horizon = actions.shape[1]
        for h in range(horizon):
            z = self.predictor(z, actions[:, h])
            zs.append(z)
        return torch.stack(zs, dim=1)
