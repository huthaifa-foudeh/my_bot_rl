"""
Section 2.4: Actor Network mu_theta with 5-Hidden-Layer MLP and Receding-Horizon Output
(0.3s executed action a_t^exec in R^6 + 0.7s predicted lookahead a_{t+0.3}^pred in R^14).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .transformer import MultimodalPerceptionBackbone


class ActorMLPHead(nn.Module):
    """
    Equations (25)-(28):
    5 hidden layers of uniform width W mapping s_t in R^64 -> y_t in R^20.
    Exact parameter count = 4*W^2 + 89*W + 20.
    """

    def __init__(self, width: int = 256, max_motor: float = 1.0, max_steer: float = 0.62):
        super().__init__()
        self.width = width
        self.fc1 = nn.Linear(64, width, bias=True)
        self.hidden = nn.ModuleList([nn.Linear(width, width, bias=True) for _ in range(4)])
        self.fc_out = nn.Linear(width, 20, bias=True)

        # Action bounds for each (motor, steering) pair across the 10 steps (0.1s each)
        # Motor command m in [-max_motor, +max_motor], steering angle delta in [-max_steer, +max_steer]
        scale = torch.tensor([max_motor, max_steer] * 10, dtype=torch.float32)
        self.register_buffer("action_scale", scale, persistent=False)

    def forward(self, s_t: torch.Tensor):
        h = F.gelu(self.fc1(s_t))
        for layer in self.hidden:
            h = F.gelu(layer(h))
        logits = self.fc_out(h)
        self.last_pre_tanh = logits
        y_t = torch.tanh(logits) * self.action_scale  # (B, 20)

        # Eq. (28): Partition into 10 steps u_t in (B, 10, 2)
        # First 3 steps (0.3s) = a_exec in R^6; remaining 7 steps (0.7s) = a_pred in R^14
        a_exec = y_t[:, :6]
        a_pred = y_t[:, 6:20]
        return y_t, a_exec, a_pred


class ActorNetwork(nn.Module):
    def __init__(
        self,
        mlp_width: int = 256,
        max_motor: float = 1.0,
        max_steer: float = 0.62,
        alpha_lidar: float = 0.50,
        c_goal: float = 4.0,
    ):
        super().__init__()
        self.backbone = MultimodalPerceptionBackbone(
            alpha_lidar=alpha_lidar, c_goal=c_goal, ffn2_out_dim=1
        )
        self.head = ActorMLPHead(width=mlp_width, max_motor=max_motor, max_steer=max_steer)

    def forward(
        self,
        depth: torch.Tensor,
        lidar_ranges: torch.Tensor,
        goal_input: torch.Tensor,
        tilt_input: torch.Tensor = None,
        save_attn: bool = False,
        goal_smoothing: float = 0.0,
    ):
        s_t = self.backbone(
            depth,
            lidar_ranges,
            goal_input,
            tilt_input=tilt_input,
            save_attn=save_attn,
            goal_smoothing=goal_smoothing,
        )
        y_t, a_exec, a_pred = self.head(s_t)
        return y_t, a_exec, a_pred
