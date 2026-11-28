"""
Convolutional Depth Feature Extractor and 92-Token Multimodal Conditioning Embeddings (v2):
  - 64 Visual tokens (128x128 Depth CNN)
  - 8 Exponential LADAR octant tokens
  - 8 Circular Gaussian Goal octant tokens (sigma_max=64 for 30x18m arena)
  - 8 Circular Gaussian Tilt octant tokens
  - 4 Actuator & Joint Proprioception tokens (all actuator commands/states + 4 wheel omegas + 2 front steer angles)
(Followed by 4 Recurrent Memory tokens in transformer.py -> 96 tokens total.)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


PROPRIO_DIM = 16


class DepthEncoder(nn.Module):
    """
    - Conv1: 1 -> 16 (3x3, P=1, S=1) -> 128x128x16
    - AvgPool1: 4x4, S=4 -> 32x32x16
    - Conv2: 16 -> 256 (3x3, P=1, S=1) -> 32x32x256
    - AvgPool2: 4x4, S=4 -> 8x8x256
    - Row-major spatial tokenization -> (B, 64, 256)
    """

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1, bias=True)
        self.pool1 = nn.AvgPool2d(kernel_size=4, stride=4)
        self.conv2 = nn.Conv2d(16, 256, kernel_size=3, stride=1, padding=1, bias=True)
        self.pool2 = nn.AvgPool2d(kernel_size=4, stride=4)

    def forward(self, depth: torch.Tensor) -> torch.Tensor:
        if depth.dim() == 3:
            depth = depth.unsqueeze(1)
        if depth.dtype == torch.uint8:
            depth = depth.float() * (1.0 / 255.0)

        z1 = F.gelu(self.conv1(depth))     # (B, 16, 128, 128)
        p1 = self.pool1(z1)                # (B, 16, 32, 32)
        z2 = F.gelu(self.conv2(p1))        # (B, 256, 32, 32)
        p2 = self.pool2(z2)                # (B, 256, 8, 8)
        return p2.permute(0, 2, 3, 1).reshape(depth.shape[0], 64, 256)


class LidarOctantEmbedding(nn.Module):
    def __init__(self, alpha: float = 0.50):
        super().__init__()
        self.alpha = float(alpha)
        self.proj = nn.Linear(32, 256, bias=True)

    def forward(self, lidar_ranges: torch.Tensor, already_exp: bool = False) -> torch.Tensor:
        if already_exp:
            r_tilde = lidar_ranges
        else:
            r_tilde = torch.exp(-self.alpha * torch.clamp(lidar_ranges, min=0.0))
        octants = r_tilde.reshape(lidar_ranges.shape[0], 8, 32)
        return self.proj(octants)


class GoalOctantEmbedding(nn.Module):
    def __init__(self, c_scale: float = 4.0, sigma_min: float = 2.0, sigma_max: float = 64.0):
        super().__init__()
        self.c_scale = float(c_scale)
        self.sigma_min = float(sigma_min)
        self.sigma_max = float(sigma_max)
        self.proj = nn.Linear(32, 256, bias=True)

        angles = torch.linspace(-math.pi, math.pi * (255.0 / 256.0), 256)
        u_dirs = torch.stack([torch.cos(angles), torch.sin(angles)], dim=-1)
        self.register_buffer("u_dirs", u_dirs, persistent=False)
        self.register_buffer("k_indices", torch.arange(256, dtype=torch.float32), persistent=False)

    def compute_gaussian_256(self, goal_xy: torch.Tensor, goal_smoothing: float = 0.0) -> torch.Tensor:
        dots = goal_xy @ self.u_dirs.t()
        k_star = torch.argmax(dots, dim=-1, keepdim=True).float()

        diff = torch.abs(self.k_indices.unsqueeze(0) - k_star)
        d_circ = torch.minimum(diff, 256.0 - diff)

        goal_dist = torch.linalg.norm(goal_xy, dim=-1, keepdim=True)
        sigma_base = torch.clamp(self.c_scale * goal_dist, min=self.sigma_min, max=self.sigma_max)
        if goal_smoothing > 0.0:
            s = float(goal_smoothing)
            sigma_t = sigma_base * (1.0 + 1.5 * s) + 28.0 * s
        else:
            sigma_t = sigma_base

        return torch.exp(-(d_circ * d_circ) / (2.0 * sigma_t * sigma_t))

    def forward(self, goal_input: torch.Tensor, goal_smoothing: float = 0.0) -> torch.Tensor:
        if goal_input.shape[-1] == 2:
            p_goal = self.compute_gaussian_256(goal_input, goal_smoothing=goal_smoothing)
        else:
            p_goal = goal_input
        octants = p_goal.reshape(p_goal.shape[0], 8, 32)
        return self.proj(octants)


class TiltOctantEmbedding(nn.Module):
    def __init__(self, k_tilt: float = 10.0, sigma_min: float = 2.0, sigma_max: float = 350.0):
        super().__init__()
        self.k_tilt = float(k_tilt)
        self.sigma_min = float(sigma_min)
        self.sigma_max = float(sigma_max)
        self.eps = self.k_tilt / self.sigma_max
        self.proj = nn.Linear(32, 256, bias=True)

        angles = torch.linspace(-math.pi, math.pi * (255.0 / 256.0), 256)
        u_dirs = torch.stack([torch.cos(angles), torch.sin(angles)], dim=-1)
        self.register_buffer("u_dirs", u_dirs, persistent=False)
        self.register_buffer("k_indices", torch.arange(256, dtype=torch.float32), persistent=False)

    def compute_gaussian_256(self, tilt_xy: torch.Tensor) -> torch.Tensor:
        dots = tilt_xy @ self.u_dirs.t()
        k_star = torch.argmax(dots, dim=-1, keepdim=True).float()

        diff = torch.abs(self.k_indices.unsqueeze(0) - k_star)
        d_circ = torch.minimum(diff, 256.0 - diff)

        sin_theta = torch.clamp(torch.linalg.norm(tilt_xy, dim=-1, keepdim=True), min=0.0, max=1.0)
        theta_tilt = torch.asin(sin_theta)
        sigma_t = torch.clamp(
            self.k_tilt / (theta_tilt + self.eps),
            min=self.sigma_min,
            max=self.sigma_max,
        )
        return torch.exp(-(d_circ * d_circ) / (2.0 * sigma_t * sigma_t))

    def forward(self, tilt_input: torch.Tensor) -> torch.Tensor:
        if tilt_input.shape[-1] == 2:
            p_tilt = self.compute_gaussian_256(tilt_input)
        else:
            p_tilt = tilt_input
        octants = p_tilt.reshape(p_tilt.shape[0], 8, 32)
        return self.proj(octants)


class ActuatorProprioceptionEmbedding(nn.Module):
    """
    Projects the 16-D Actuator + Wheel Angular Velocity + Front Steering Angle vector
    onto 4 tokens (indices 88..91 of 96), discarded after Layer-2 attention alongside tokens 64..87.
    """

    def __init__(self, in_dim: int = PROPRIO_DIM, num_tokens: int = 4, d_model: int = 256):
        super().__init__()
        self.in_dim = int(in_dim)
        self.num_tokens = int(num_tokens)
        self.d_model = int(d_model)
        self.fc1 = nn.Linear(self.in_dim, 128, bias=True)
        self.fc2 = nn.Linear(128, self.num_tokens * self.d_model, bias=True)

    def forward(self, proprio_vec: torch.Tensor) -> torch.Tensor:
        """
        proprio_vec: (B, 16) float tensor.
        Returns 4 tokens x_{89..92} of shape (B, 4, 256).
        """
        h = F.gelu(self.fc1(proprio_vec))
        out = self.fc2(h)
        return out.view(proprio_vec.shape[0], self.num_tokens, self.d_model)
