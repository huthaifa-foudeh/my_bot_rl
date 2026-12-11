"""
Encoders of the v3 stack (stereo depth + 1-D circular polar CNN + residual MLP):

  * VisualEncoder (318,976 params): Z_tilde (1, 32, 32) -> three stride-2 3x3 convs 1->32->64->64 with GroupNorm +
    GELU (32 -> 16 -> 8 -> 4) -> Linear(1024 -> 256) + LayerNorm + GELU. Replaces the two 4x4 average pools of the
    v2 DepthEncoder that blurred 128x128 depth into 8x8 tokens.
  * PolarEncoder (136,992 params): LiDAR, goal and tilt on the same 256-bin ring stacked into (3, 256), four circular
    1-D convs (3->32 k7, ->64 k5, ->64 k5, ->32 k3, all stride 2, GroupNorm + GELU) -> 32 x 16 = 512 ->
    Linear(512 -> 192) + LayerNorm + GELU. Circular padding removes the v2 octant seam at 0 deg (rays 127|128) and
    the wrap at +-180 deg.
  * DynamicsEncoder (5,504 params): the 16-D proprio vector -> 64 -> 64 (Linear + LayerNorm + GELU, twice). The
    optional inputs (6 visit features, the log goal distance) add 64 parameters per input to its first Linear.
  * ActionEncoder (576 params, critic only): a_exec (6) -> 64 (Linear + LayerNorm + GELU).

Ring convention as in v2: bin j is at angle -pi + 2*pi*j/256, so bin 128 is dead ahead.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

PROPRIO_DIM = 16
VISIT_DIM = 6                 # optional explicit-memory inputs, built by env/nav_env_v3.py:visit_features
N_BINS = 256
GN_GROUPS = 8


def _ring_dirs(device=None):
    a = torch.linspace(-math.pi, math.pi * (255.0 / 256.0), N_BINS, device=device)
    return torch.stack([torch.cos(a), torch.sin(a)], -1)


def ring_gaussian(vec_xy: torch.Tensor, sigma: torch.Tensor, dirs: torch.Tensor, k_idx: torch.Tensor) -> torch.Tensor:
    """Circular Gaussian on the 256-bin ring, peaked at the bin closest to the direction of vec_xy."""
    k_star = torch.argmax(vec_xy @ dirs.t(), dim=-1, keepdim=True).float()
    diff = torch.abs(k_idx.unsqueeze(0) - k_star)
    d_circ = torch.minimum(diff, float(N_BINS) - diff)
    return torch.exp(-(d_circ * d_circ) / (2.0 * sigma * sigma))


class PolarInput(nn.Module):
    """Builds S_polar (B, 3, 256): [exp(-0.5 r) LiDAR, goal Gaussian, tilt Gaussian]. No parameters."""

    def __init__(self, alpha_lidar: float = 0.5, c_goal: float = 4.0, k_tilt: float = 10.0):
        super().__init__()
        self.alpha_lidar, self.c_goal, self.k_tilt = float(alpha_lidar), float(c_goal), float(k_tilt)
        self.register_buffer("dirs", _ring_dirs(), persistent=False)
        self.register_buffer("k_idx", torch.arange(N_BINS, dtype=torch.float32), persistent=False)

    def forward(self, lidar: torch.Tensor, goal: torch.Tensor, tilt: torch.Tensor = None) -> torch.Tensor:
        lid = torch.exp(-self.alpha_lidar * torch.clamp(lidar.float(), min=0.0))
        if goal.shape[-1] == 2:
            sig_g = torch.clamp(self.c_goal * torch.linalg.norm(goal, dim=-1, keepdim=True), 2.0, 64.0)
            goal = ring_gaussian(goal.float(), sig_g, self.dirs, self.k_idx)
        if tilt is None:
            tilt = torch.zeros(lidar.shape[0], 2, device=lidar.device)
        if tilt.shape[-1] == 2:
            theta = torch.asin(torch.clamp(torch.linalg.norm(tilt, dim=-1, keepdim=True), 0.0, 1.0))
            eps = self.k_tilt / 350.0
            sig_t = torch.clamp(self.k_tilt / (theta + eps), 2.0, 350.0)
            tilt = ring_gaussian(tilt.float(), sig_t, self.dirs, self.k_idx)
        return torch.stack([lid, goal.float(), tilt.float()], 1)


class PolarEncoder(nn.Module):
    def __init__(self, out_dim: int = 192):
        super().__init__()
        chans = [(3, 32, 7), (32, 64, 5), (64, 64, 5), (64, 32, 3)]
        layers = []
        for cin, cout, k in chans:
            layers += [nn.Conv1d(cin, cout, k, stride=2, padding=k // 2, padding_mode="circular"),
                       nn.GroupNorm(GN_GROUPS, cout), nn.GELU()]
        self.convs = nn.Sequential(*layers)
        self.proj = nn.Sequential(nn.Linear(32 * 16, out_dim), nn.LayerNorm(out_dim), nn.GELU())

    def forward(self, s_polar: torch.Tensor) -> torch.Tensor:
        return self.proj(self.convs(s_polar).flatten(1))


class VisualEncoder(nn.Module):
    def __init__(self, out_dim: int = 256):
        super().__init__()
        layers, cin = [], 1
        for cout in (32, 64, 64):
            layers += [nn.Conv2d(cin, cout, 3, stride=2, padding=1), nn.GroupNorm(GN_GROUPS, cout), nn.GELU()]
            cin = cout
        self.convs = nn.Sequential(*layers)
        self.proj = nn.Sequential(nn.Linear(64 * 4 * 4, out_dim), nn.LayerNorm(out_dim), nn.GELU())

    def forward(self, z_tilde: torch.Tensor) -> torch.Tensor:
        """z_tilde: (B, 32, 32) uint8 (255 * exp(-0.5 Z)) or float in [0, 1], optionally (B, 1, 32, 32)."""
        if z_tilde.dim() == 3:
            z_tilde = z_tilde.unsqueeze(1)
        if z_tilde.dtype == torch.uint8:
            z_tilde = z_tilde.float() * (1.0 / 255.0)
        return self.proj(self.convs(z_tilde.float()).flatten(1))


class DynamicsEncoder(nn.Module):
    def __init__(self, in_dim: int = PROPRIO_DIM, out_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, out_dim), nn.LayerNorm(out_dim), nn.GELU(),
                                 nn.Linear(out_dim, out_dim), nn.LayerNorm(out_dim), nn.GELU())

    def forward(self, p: torch.Tensor) -> torch.Tensor:
        return self.net(p.float())


class ActionEncoder(nn.Module):
    def __init__(self, in_dim: int = 6, out_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, out_dim), nn.LayerNorm(out_dim), nn.GELU())

    def forward(self, a: torch.Tensor) -> torch.Tensor:
        return self.net(a.float())


def depth_to_z_tilde_u8(depth_m: torch.Tensor, pct: float = 0.25) -> torch.Tensor:
    """
    Ground-truth metric depth (B, 128, 128) -> the 32x32 uint8 Z_tilde the v3 policy reads, using foreground-biased
    4x4 pooling (25th percentile, so wall edges never bleed into far corridor). Used for Stage-0 labels and as an
    oracle input while the stereo network is not trained yet.
    """
    if depth_m.dim() == 4:
        depth_m = depth_m[:, 0]
    d = torch.nan_to_num(depth_m.float(), nan=10.0, posinf=10.0).clamp(0.10, 10.0)
    b = d.shape[0]
    blocks = d.view(b, 32, 4, 32, 4).permute(0, 1, 3, 2, 4).reshape(b, 32, 32, 16)
    z = torch.quantile(blocks, pct, dim=-1)
    return torch.round(255.0 * torch.exp(-0.5 * z)).clamp(0, 255).to(torch.uint8)
