"""
3-Vector Decomposed Twin Critic Network Architecture (Q_phi1, Q_phi2).

- Transformer Layer 2 FFN outputs a 3-dimensional vector per visual token: (B, 64, 3).
- Rearranged into three 64-dimensional vectors:
    s_goal in R^64,  s_tilt in R^64,  s_prox in R^64.
- Each 64-D vector is concatenated with a_exec in R^6 (-> R^70) and routed through
  its own 5-hidden-layer perceptron producing a compact 16-D value vector:
    Q_goal in R^16,  Q_tilt in R^16,  Q_prox in R^16.
- Concatenated into a 48-D vector per twin critic: Q_{phi_k}(o_t, a_exec) in R^48.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .transformer import MultimodalPerceptionBackbone


class CriticMLPHead(nn.Module):
    """
    5 hidden layers of uniform width W_Q mapping z_t = [s_m; a_exec] in R^70 -> R^{out_dim} (16).
    """

    def __init__(self, width: int = 256, out_dim: int = 16):
        super().__init__()
        self.width = width
        self.out_dim = int(out_dim)
        self.fc1 = nn.Linear(70, width, bias=True)
        self.hidden = nn.ModuleList([nn.Linear(width, width, bias=True) for _ in range(4)])
        self.fc_out = nn.Linear(width, self.out_dim, bias=True)

    def forward(self, s_t: torch.Tensor, a_exec: torch.Tensor) -> torch.Tensor:
        z_t = torch.cat([s_t, a_exec], dim=-1)  # (B, 70)
        g = F.gelu(self.fc1(z_t))
        for layer in self.hidden:
            g = F.gelu(layer(g))
        return self.fc_out(g)                   # (B, 16)


class DecomposedCriticBranch(nn.Module):
    """
    Three independent 5-layer perceptrons mapping the three 64-D vectors
    (s_goal, s_tilt, s_prox) + a_exec -> (Q_goal in R^16, Q_tilt in R^16, Q_prox in R^16),
    concatenated to R^48.
    """

    def __init__(self, width: int = 256, vec_dim: int = 16):
        super().__init__()
        self.vec_dim = int(vec_dim)
        self.head_goal = CriticMLPHead(width=width, out_dim=vec_dim)
        self.head_tilt = CriticMLPHead(width=width, out_dim=vec_dim)
        self.head_prox = CriticMLPHead(width=width, out_dim=vec_dim)

    def forward(self, s_three: torch.Tensor, a_exec: torch.Tensor) -> torch.Tensor:
        """
        s_three: (B, 3, 64) -> s_goal = s_three[:, 0], s_tilt = s_three[:, 1], s_prox = s_three[:, 2].
        Returns Q vector of shape (B, 3 * vec_dim) = (B, 48).
        """
        q_goal = self.head_goal(s_three[:, 0, :], a_exec)  # (B, 16)
        q_tilt = self.head_tilt(s_three[:, 1, :], a_exec)  # (B, 16)
        q_prox = self.head_prox(s_three[:, 2, :], a_exec)  # (B, 16)
        return torch.cat([q_goal, q_tilt, q_prox], dim=-1) # (B, 48)


class TwinCriticNetwork(nn.Module):
    """
    Twin 3-Vector Decomposed Critic Network (Q_phi1, Q_phi2 in R^48).
    """

    def __init__(
        self,
        mlp_width: int = 256,
        shared_backbone: bool = True,
        alpha_lidar: float = 0.50,
        c_goal: float = 4.0,
        vec_dim: int = 16,
    ):
        super().__init__()
        self.shared_backbone = shared_backbone
        self.vec_dim = int(vec_dim)
        self.backbone1 = MultimodalPerceptionBackbone(
            alpha_lidar=alpha_lidar, c_goal=c_goal, ffn2_out_dim=3
        )
        self.backbone2 = None if shared_backbone else MultimodalPerceptionBackbone(
            alpha_lidar=alpha_lidar, c_goal=c_goal, ffn2_out_dim=3
        )
        self.branch1 = DecomposedCriticBranch(width=mlp_width, vec_dim=vec_dim)
        self.branch2 = DecomposedCriticBranch(width=mlp_width, vec_dim=vec_dim)

    def forward(
        self,
        depth: torch.Tensor,
        lidar_ranges: torch.Tensor,
        goal_input: torch.Tensor,
        a_exec: torch.Tensor,
        tilt_input: torch.Tensor = None,
    ):
        s1 = self.backbone1(depth, lidar_ranges, goal_input, tilt_input=tilt_input)  # (B, 3, 64)
        s2 = s1 if self.shared_backbone else self.backbone2(
            depth, lidar_ranges, goal_input, tilt_input=tilt_input
        )
        q1 = self.branch1(s1, a_exec)  # (B, 48)
        q2 = self.branch2(s2, a_exec)  # (B, 48)
        return q1, q2

    def q1_only(
        self,
        depth: torch.Tensor,
        lidar_ranges: torch.Tensor,
        goal_input: torch.Tensor,
        a_exec: torch.Tensor,
        tilt_input: torch.Tensor = None,
    ) -> torch.Tensor:
        s1 = self.backbone1(depth, lidar_ranges, goal_input, tilt_input=tilt_input)
        return self.branch1(s1, a_exec)  # (B, 48)
