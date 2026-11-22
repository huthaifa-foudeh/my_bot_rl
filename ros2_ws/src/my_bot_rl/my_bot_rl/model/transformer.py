"""
Section 2.2 & 2.3: 80-Token Multimodal Assembly and Two-Layer Transformer Encoder
with Attention-Forced Conditioning Readout (dropping tokens 65..80 after Layer 2 MHA).
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoders import DepthEncoder, GoalOctantEmbedding, LidarOctantEmbedding, TiltOctantEmbedding


class MultiHeadAttentionSpec(nn.Module):
    """
    Equations (14)-(16) and (20)-(21):
    H = 6 parallel heads, d_model = 256, d_q = d_k = d_v = 128, bias-free W_Q, W_K, W_V, W_O.
    Total trainable parameters = 4 * (256 * 768) = 786,432.
    """

    def __init__(self, d_model: int = 256, num_heads: int = 6, d_head: int = 128):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = d_head
        inner_dim = num_heads * d_head  # 768

        self.w_q = nn.Linear(d_model, inner_dim, bias=False)
        self.w_k = nn.Linear(d_model, inner_dim, bias=False)
        self.w_v = nn.Linear(d_model, inner_dim, bias=False)
        self.w_o = nn.Linear(inner_dim, d_model, bias=False)
        self.scale = 1.0 / math.sqrt(float(d_head))
        self.last_attn = None

    def forward(self, x_q: torch.Tensor, x_kv: torch.Tensor, save_attn: bool = False) -> torch.Tensor:
        b, n_q, _ = x_q.shape
        n_k = x_kv.shape[1]

        q = self.w_q(x_q).view(b, n_q, self.num_heads, self.d_head).transpose(1, 2)   # (B, 6, N_q, 128)
        k = self.w_k(x_kv).view(b, n_k, self.num_heads, self.d_head).transpose(1, 2)  # (B, 6, N_k, 128)
        v = self.w_v(x_kv).view(b, n_k, self.num_heads, self.d_head).transpose(1, 2)  # (B, 6, N_k, 128)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale                    # (B, 6, N_q, N_k)
        attn = torch.softmax(scores, dim=-1)
        if save_attn:
            self.last_attn = attn

        ctx = torch.matmul(attn, v)                                                   # (B, 6, N_q, 128)
        ctx = ctx.transpose(1, 2).contiguous().view(b, n_q, self.num_heads * self.d_head)
        return self.w_o(ctx)


class PositionWiseFFN(nn.Module):
    """
    Equation (18) (256 -> 320 -> 320 -> 256, 267,136 params) and
    Equation (23) (256 -> 320 -> 320 -> 1,   185,281 params).
    """

    def __init__(self, in_dim: int = 256, hidden_dim: int = 320, out_dim: int = 256):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim, bias=True)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.fc3 = nn.Linear(hidden_dim, out_dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.fc1(x))
        h = F.gelu(self.fc2(h))
        return self.fc3(h)


class MultimodalPerceptionBackbone(nn.Module):
    """
    Complete 88-token perception backbone:
    - 64 visual tokens from 128x128 depth frame (tokens 1..64)
    - 8 exponential LADAR octant tokens from 256-ray scan (tokens 65..72)
    - 8 circular Gaussian goal octant tokens from relative target vector g_t (tokens 73..80)
    - 8 circular Gaussian tilt octant tokens from body-frame tilt vector t_t (tokens 81..88)
    - 88 learnable positional embeddings E_pos in R^{88x256}
    - Layer 1: full 88-token MHA + FFN(1)
    - Layer 2: 64 visual queries x 88 keys/values MHA + FFN(2) scalar reduction -> s_t in R^64
      (Tokens 65..88 — LADAR, Goal, and Tilt — are discarded at Layer 2 readout to force
      cross-modal attention routing into the 64 visual tokens).
    """

    def __init__(self, alpha_lidar: float = 0.50, c_goal: float = 4.0, ffn2_out_dim: int = 1):
        super().__init__()
        self.ffn2_out_dim = int(ffn2_out_dim)
        self.depth_encoder = DepthEncoder()
        self.lidar_encoder = LidarOctantEmbedding(alpha=alpha_lidar)
        self.goal_encoder = GoalOctantEmbedding(c_scale=c_goal)
        self.tilt_encoder = TiltOctantEmbedding(k_tilt=10.0, sigma_min=2.0, sigma_max=350.0)

        self.pos_embed = nn.Parameter(torch.randn(1, 88, 256) * 0.02)

        # Layer 1
        self.mha1 = MultiHeadAttentionSpec(d_model=256, num_heads=6, d_head=128)
        self.ln1_attn = nn.LayerNorm(256)
        self.ffn1 = PositionWiseFFN(in_dim=256, hidden_dim=320, out_dim=256)
        self.ln1_ffn = nn.LayerNorm(256)

        # Layer 2 (Visual-Query Readout, discards tokens 65..88)
        # Actor: ffn2_out_dim = 1 -> (B, 64)
        # Critic: ffn2_out_dim = 3 -> (B, 64, 3) rearranged to (B, 3, 64) = three 64-D vectors
        self.mha2 = MultiHeadAttentionSpec(d_model=256, num_heads=6, d_head=128)
        self.ln2_attn = nn.LayerNorm(256)
        self.ffn2 = PositionWiseFFN(in_dim=256, hidden_dim=320, out_dim=self.ffn2_out_dim)

    def forward(
        self,
        depth: torch.Tensor,
        lidar_ranges: torch.Tensor,
        goal_input: torch.Tensor,
        tilt_input: torch.Tensor = None,
        save_attn: bool = False,
        goal_smoothing: float = 0.0,
    ) -> torch.Tensor:
        if tilt_input is None:
            tilt_input = torch.zeros((depth.shape[0], 2), dtype=torch.float32, device=depth.device)

        x_vis = self.depth_encoder(depth)                                         # (B, 64, 256)
        x_lid = self.lidar_encoder(lidar_ranges)                                  # (B,  8, 256)
        x_gol = self.goal_encoder(goal_input, goal_smoothing=goal_smoothing)      # (B,  8, 256)
        x_tlt = self.tilt_encoder(tilt_input)                                     # (B,  8, 256)

        # Stack 88 tokens and add learnable positional embeddings E_pos
        x0 = torch.cat([x_vis, x_lid, x_gol, x_tlt], dim=1) + self.pos_embed      # (B, 88, 256)

        # Layer 1 (full 88-token self-attention)
        u1 = self.ln1_attn(x0 + self.mha1(x0, x0, save_attn=save_attn))
        x1 = self.ln1_ffn(u1 + self.ffn1(u1))                                     # (B, 88, 256)

        # Layer 2: Only visual tokens 1..64 issue queries; tokens 65..88 (LADAR, Goal, Tilt) discarded
        x1_vis = x1[:, :64, :]                                                    # (B, 64, 256)
        u2_vis = self.ln2_attn(x1_vis + self.mha2(x1_vis, x1, save_attn=save_attn))
        out = self.ffn2(u2_vis)                                                   # (B, 64, ffn2_out_dim)
        if self.ffn2_out_dim == 1:
            return out.squeeze(-1)                                                # (B, 64)
        # Rearrange (B, 64, 3) -> (B, 3, 64): three 64-D vectors (Goal, Tilt, Proximity)
        return out.transpose(1, 2).contiguous()                                   # (B, 3, 64)

    def count_table1_parameters(self) -> int:
        """Count trainable parameters excluding LayerNorm affine weights."""
        total = 0
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if "ln1_" in name or "ln2_" in name:
                continue
            total += p.numel()
        return total


def load_compatible_state_dict(module: nn.Module, state_dict: dict) -> dict:
    """
    Seamlessly loads either an 80-token checkpoint (e.g. Episode 188 best_actor.pt)
    or a full 88-token checkpoint into module:
    - All matching-shape tensors copy verbatim.
    - Any (1, 80, 256) pos_embed copies into pos_embed[:, :80, :], preserving all
      learned visual/LADAR/goal positional embeddings while keeping tokens 80..88
      and tilt_encoder initialized.
    """
    current = module.state_dict()
    loaded_keys = []
    partial_keys = []
    skipped_keys = []

    for k, v in state_dict.items():
        if k not in current:
            skipped_keys.append(k)
            continue
        cur_v = current[k]
        if cur_v.shape == v.shape:
            current[k] = v.to(device=cur_v.device, dtype=cur_v.dtype)
            loaded_keys.append(k)
        elif k.endswith("pos_embed") and cur_v.dim() == 3 and v.dim() == 3 and cur_v.shape[2] == v.shape[2]:
            n_copy = min(cur_v.shape[1], v.shape[1])
            new_pe = cur_v.clone()
            new_pe[:, :n_copy, :] = v[:, :n_copy, :].to(device=cur_v.device, dtype=cur_v.dtype)
            current[k] = new_pe
            partial_keys.append(f"{k}[:{n_copy}]")
        else:
            skipped_keys.append(k)

    module.load_state_dict(current, strict=True)
    return {
        "loaded": len(loaded_keys),
        "partial": partial_keys,
        "skipped": skipped_keys,
    }
