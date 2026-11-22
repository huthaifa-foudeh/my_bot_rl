"""
Section 2.1 & 2.2: Convolutional Depth Feature Extractor and 80-Token Multimodal Embeddings.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class DepthEncoder(nn.Module):
    """
    Section 2.1 (Eqs. 2-6):
    - Conv1: 1 -> 16 (3x3, P=1, S=1) -> 128x128x16 (160 params)
    - AvgPool1: 4x4, S=4 -> 32x32x16
    - Conv2: 16 -> 256 (full 3x3x16, P=1, S=1) -> 32x32x256 (37,120 params)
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
        """
        depth: (B, 1, 128, 128) or (B, 128, 128) float32 tensor (or uint8 in [0, 255]).
        Returns visual tokens x_{1..64} of shape (B, 64, 256).
        """
        if depth.dim() == 3:
            depth = depth.unsqueeze(1)
        if depth.dtype == torch.uint8:
            depth = depth.float() * (1.0 / 255.0)

        z1 = F.gelu(self.conv1(depth))     # (B, 16, 128, 128)
        p1 = self.pool1(z1)                # (B, 16, 32, 32)
        z2 = F.gelu(self.conv2(p1))        # (B, 256, 32, 32)
        p2 = self.pool2(z2)                # (B, 256, 8, 8)

        # Row-major tokenization n = 8*(i-1) + j -> (B, 64, 256)
        tokens = p2.permute(0, 2, 3, 1).reshape(depth.shape[0], 64, 256)
        return tokens


class LidarOctantEmbedding(nn.Module):
    """
    Section 2.2 (Eqs. 7-8):
    - Exponential proximity transform: r_tilde = exp(-alpha * r) in (0, 1]^256
    - Partition into 8 contiguous 45-deg octants of 32 rays each: (B, 8, 32)
    - Shared linear embedding W_lidar in R^{256x32}, b_lidar in R^256 (8,448 params)
    """

    def __init__(self, alpha: float = 0.50):
        super().__init__()
        self.alpha = float(alpha)
        self.proj = nn.Linear(32, 256, bias=True)

    def forward(self, lidar_ranges: torch.Tensor, already_exp: bool = False) -> torch.Tensor:
        """
        lidar_ranges: (B, 256) raw range measurements > 0 (or pre-exponentiated if already_exp=True).
        Returns 8 LADAR octant tokens x_{65..72} of shape (B, 8, 256).
        """
        if already_exp:
            r_tilde = lidar_ranges
        else:
            r_tilde = torch.exp(-self.alpha * torch.clamp(lidar_ranges, min=0.0))
        octants = r_tilde.reshape(lidar_ranges.shape[0], 8, 32)
        return self.proj(octants)


class GoalOctantEmbedding(nn.Module):
    """
    Section 2.2 (Eqs. 9-12):
    - Ray unit directions u_k for k in {1..256} uniformly spanning [-pi, pi)
    - Best aligned ray k* = argmax_k (u_k^T g_t) / (||u_k|| ||g_t||)
    - Circular distance d_circ(k, k*) = min(|k - k*|, 256 - |k - k*|)
    - Spread sigma_t = clip(c * ||g_t||_2, sigma_min, sigma_max)
    - Unit-peak circular Gaussian p_k^goal = exp(-d_circ(k, k*)^2 / (2 * sigma_t^2))
    - Partition into 8 octants (B, 8, 32) and project via shared W_goal (8,448 params)
    """

    def __init__(self, c_scale: float = 4.0, sigma_min: float = 2.0, sigma_max: float = 48.0):
        super().__init__()
        self.c_scale = float(c_scale)
        self.sigma_min = float(sigma_min)
        self.sigma_max = float(sigma_max)
        self.proj = nn.Linear(32, 256, bias=True)

        # Precompute 256 unit ray vectors u_k in robot frame: angles [-pi, pi*(255/256)]
        angles = torch.linspace(-math.pi, math.pi * (255.0 / 256.0), 256)
        u_dirs = torch.stack([torch.cos(angles), torch.sin(angles)], dim=-1)  # (256, 2)
        self.register_buffer("u_dirs", u_dirs, persistent=False)
        self.register_buffer("k_indices", torch.arange(256, dtype=torch.float32), persistent=False)

    def compute_gaussian_256(self, goal_xy: torch.Tensor, goal_smoothing: float = 0.0) -> torch.Tensor:
        """
        goal_xy: (B, 2) relative goal displacement g_t = p_goal - p_t in robot frame.
        goal_smoothing: exploration smoothing factor in [0, 1].
            - 1.0 = heavily smoothed/wide goal Gaussian encouraging exploration
            - 0.0 = baseline sharp goal Gaussian (sigma_t = clip(c * ||g_t||_2, sigma_min, sigma_max))
        Returns p_t^goal of shape (B, 256) in (0, 1].
        """
        # Cosine similarity dots: (B, 2) @ (2, 256) -> (B, 256)
        dots = goal_xy @ self.u_dirs.t()
        k_star = torch.argmax(dots, dim=-1, keepdim=True).float()  # (B, 1)

        diff = torch.abs(self.k_indices.unsqueeze(0) - k_star)     # (B, 256)
        d_circ = torch.minimum(diff, 256.0 - diff)                 # (B, 256)

        goal_dist = torch.linalg.norm(goal_xy, dim=-1, keepdim=True)  # (B, 1)
        sigma_base = torch.clamp(self.c_scale * goal_dist, min=self.sigma_min, max=self.sigma_max)
        if goal_smoothing > 0.0:
            s = float(goal_smoothing)
            sigma_t = sigma_base * (1.0 + 1.5 * s) + 28.0 * s
        else:
            sigma_t = sigma_base

        p_goal = torch.exp(-(d_circ * d_circ) / (2.0 * sigma_t * sigma_t))
        return p_goal

    def forward(self, goal_input: torch.Tensor, goal_smoothing: float = 0.0) -> torch.Tensor:
        """
        goal_input: either (B, 2) relative displacement g_t OR (B, 256) precomputed Gaussian.
        Returns 8 Goal octant tokens x_{73..80} of shape (B, 8, 256).
        """
        if goal_input.shape[-1] == 2:
            p_goal = self.compute_gaussian_256(goal_input, goal_smoothing=goal_smoothing)
        else:
            p_goal = goal_input
        octants = p_goal.reshape(p_goal.shape[0], 8, 32)
        return self.proj(octants)


class TiltOctantEmbedding(nn.Module):
    """
    Circular Gaussian Tilt Octant Tokenization (8 Tokens, x_{81..88}):
    Encodes the robot's 2D body-frame tilt vector t_t = [-sin(pitch), sin(roll)*cos(pitch)] in R^2
    as a 256-bin circular Gaussian with sigma inversely proportional to the tilt angle theta:
    - theta_tilt = arcsin(clip(||t_t||_2, 0, 1)) in [0, pi/2]
    - eps = k_tilt / sigma_max  (smooth floor so theta=0 -> sigma=sigma_max with zero singularity)
    - sigma_tilt = clip(k_tilt / (theta_tilt + eps), sigma_min, sigma_max)
      * Flat ground (0 deg):  sigma = 350.0 -> practically featureless ([0.935, 1.00] across all bins)
      * Mild hill (10 deg):   sigma =  49.2 -> clear directional slope cue
      * Steep slope (30 deg): sigma =  18.1 -> sharp directional warning
      * Rollover (45..90 deg): sigma = 12.3 -> 6.3 -> razor-sharp directional peak
    - Partition into 8 contiguous 45-deg octants (B, 8, 32) and project via shared W_tilt (8,448 params).
    """

    def __init__(self, k_tilt: float = 10.0, sigma_min: float = 2.0, sigma_max: float = 350.0):
        super().__init__()
        self.k_tilt = float(k_tilt)
        self.sigma_min = float(sigma_min)
        self.sigma_max = float(sigma_max)
        self.eps = self.k_tilt / self.sigma_max
        self.proj = nn.Linear(32, 256, bias=True)

        angles = torch.linspace(-math.pi, math.pi * (255.0 / 256.0), 256)
        u_dirs = torch.stack([torch.cos(angles), torch.sin(angles)], dim=-1)  # (256, 2)
        self.register_buffer("u_dirs", u_dirs, persistent=False)
        self.register_buffer("k_indices", torch.arange(256, dtype=torch.float32), persistent=False)

    def compute_gaussian_256(self, tilt_xy: torch.Tensor) -> torch.Tensor:
        """
        tilt_xy: (B, 2) body-frame tilt vector t_t = [-sin(pitch), sin(roll)*cos(pitch)].
        Returns p_t^tilt of shape (B, 256) in (0, 1].
        """
        dots = tilt_xy @ self.u_dirs.t()
        k_star = torch.argmax(dots, dim=-1, keepdim=True).float()  # (B, 1)

        diff = torch.abs(self.k_indices.unsqueeze(0) - k_star)     # (B, 256)
        d_circ = torch.minimum(diff, 256.0 - diff)                 # (B, 256)

        sin_theta = torch.clamp(torch.linalg.norm(tilt_xy, dim=-1, keepdim=True), min=0.0, max=1.0)
        theta_tilt = torch.asin(sin_theta)  # [0, pi/2] radians
        sigma_t = torch.clamp(
            self.k_tilt / (theta_tilt + self.eps),
            min=self.sigma_min,
            max=self.sigma_max,
        )

        p_tilt = torch.exp(-(d_circ * d_circ) / (2.0 * sigma_t * sigma_t))
        return p_tilt

    def forward(self, tilt_input: torch.Tensor) -> torch.Tensor:
        """
        tilt_input: either (B, 2) body-frame tilt vector t_t OR (B, 256) precomputed Gaussian.
        Returns 8 Tilt octant tokens x_{81..88} of shape (B, 8, 256).
        """
        if tilt_input.shape[-1] == 2:
            p_tilt = self.compute_gaussian_256(tilt_input)
        else:
            p_tilt = tilt_input
        octants = p_tilt.reshape(p_tilt.shape[0], 8, 32)
        return self.proj(octants)
