"""
3-Vector Decomposed Twin Critic Network Architecture (Q_phi1, Q_phi2) — v2 (96 Tokens, 64 Vis + 4 Actor Mem).

- Receives the Actor's 4 recurrent memory embeddings at token slots 92..95 (plus 4 actuator/proprio tokens at 88..91).
- After Layer-2 MHA, tokens 64..91 are discarded while all 68 tokens (64 visual + 4 memory) pass through FFN2 -> (B, 3, 68):
    s_goal in R^68,  s_tilt in R^68,  s_prox in R^68.
- Each 68-D vector is concatenated with a_exec in R^6 (-> R^74) and routed through its own 5-hidden-layer
  perceptron producing Q_goal in R^16, Q_tilt in R^16, Q_prox in R^16 -> Q in R^48.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .transformer import MultimodalPerceptionBackbone


CRITIC_STATE_DIM = 64  # 64 visual tokens only (mirrors Actor; memory tokens discarded after Layer-2 MHA)


class CriticMLPHead(nn.Module):
    """
    3 hidden layers of uniform width W_Q mapping z_t = [s_m(64); a_exec(6)] in R^70 -> R^{16}.
    """

    def __init__(self, state_dim: int = CRITIC_STATE_DIM, width: int = 256, out_dim: int = 16):
        super().__init__()
        self.state_dim = int(state_dim)
        self.width = width
        self.out_dim = int(out_dim)
        self.fc1 = nn.Linear(self.state_dim + 6, width, bias=True)
        self.hidden = nn.ModuleList([nn.Linear(width, width, bias=True) for _ in range(2)])
        self.fc_out = nn.Linear(width, self.out_dim, bias=True)

    def forward(self, s_t: torch.Tensor, a_exec: torch.Tensor) -> torch.Tensor:
        z_t = torch.cat([s_t, a_exec], dim=-1)  # (B, 74)
        g = F.gelu(self.fc1(z_t))
        for layer in self.hidden:
            g = F.gelu(layer(g))
        return self.fc_out(g)                   # (B, 16)


class DecomposedCriticBranch(nn.Module):
    def __init__(self, width: int = 256, vec_dim: int = 16):
        super().__init__()
        self.vec_dim = int(vec_dim)
        self.head_goal = CriticMLPHead(state_dim=CRITIC_STATE_DIM, width=width, out_dim=vec_dim)
        self.head_tilt = CriticMLPHead(state_dim=CRITIC_STATE_DIM, width=width, out_dim=vec_dim)
        self.head_prox = CriticMLPHead(state_dim=CRITIC_STATE_DIM, width=width, out_dim=vec_dim)

    def forward(self, s_three: torch.Tensor, a_exec: torch.Tensor) -> torch.Tensor:
        q_goal = self.head_goal(s_three[:, 0, :], a_exec)  # (B, 16)
        q_tilt = self.head_tilt(s_three[:, 1, :], a_exec)  # (B, 16)
        q_prox = self.head_prox(s_three[:, 2, :], a_exec)  # (B, 16)
        return torch.cat([q_goal, q_tilt, q_prox], dim=-1) # (B, 48)


class TwinCriticNetwork(nn.Module):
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
        proprio_input: torch.Tensor = None,
        mem_in: torch.Tensor = None,
    ):
        s1 = self.backbone1(
            depth, lidar_ranges, goal_input,
            tilt_input=tilt_input, proprio_input=proprio_input, mem_in=mem_in
        )  # (B, 3, 68)
        s2 = s1 if self.shared_backbone else self.backbone2(
            depth, lidar_ranges, goal_input,
            tilt_input=tilt_input, proprio_input=proprio_input, mem_in=mem_in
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
        proprio_input: torch.Tensor = None,
        mem_in: torch.Tensor = None,
    ) -> torch.Tensor:
        s1 = self.backbone1(
            depth, lidar_ranges, goal_input,
            tilt_input=tilt_input, proprio_input=proprio_input, mem_in=mem_in
        )
        return self.branch1(s1, a_exec)  # (B, 48)
