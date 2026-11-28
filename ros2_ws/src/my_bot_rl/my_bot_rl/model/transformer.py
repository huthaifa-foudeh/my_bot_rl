"""
96-Token Multimodal Recurrent Memory Transformer Backbone (v2):
  - Tokens  0..63 (64): Visual tokens from 128x128 Depth CNN
  - Tokens 64..71  (8): Exponential LADAR octant tokens       [discarded after Layer-2 MHA]
  - Tokens 72..79  (8): Circular Gaussian Goal octant tokens  [discarded after Layer-2 MHA]
  - Tokens 80..87  (8): Circular Gaussian Tilt octant tokens  [discarded after Layer-2 MHA]
  - Tokens 88..91  (4): Actuator & Joint Proprioception       [discarded after Layer-2 MHA]
  - Tokens 92..95  (4): Recurrent Memory tokens:
      * Actor (ffn2_out_dim=1): takes its own previous step memory output M_{t-1} in R^{B x 4 x 256};
        after Layer-2 MHA, visual tokens 0..63 pass through FFN2 -> s_t in R^{64}, while memory tokens
        92..95 pass through mem_mlp (256 -> 320 -> 320 -> 256) + LayerNorm -> M_t in R^{B x 4 x 256}.
      * Critic (ffn2_out_dim=3): takes the Actor's memory embeddings M_{t-1} at slots 92..95; after
        Layer-2 MHA, all 68 tokens (64 visual + 4 memory) pass through FFN2 -> (B, 3, 68), contributing
        directly to the 3 decomposed R/Q evaluation perceptrons!
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoders import (
    PROPRIO_DIM,
    ActuatorProprioceptionEmbedding,
    DepthEncoder,
    GoalOctantEmbedding,
    LidarOctantEmbedding,
    TiltOctantEmbedding,
)

NUM_MEM_TOKENS = 4
TOTAL_TOKENS = 96
MEM_AUX_DIM = 19  # 2 next_goal_xy + 1 next_wheel_speed + 16 next_lidar_sector_prox


class MultiHeadAttentionSpec(nn.Module):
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

        q = self.w_q(x_q).view(b, n_q, self.num_heads, self.d_head).transpose(1, 2)
        k = self.w_k(x_kv).view(b, n_k, self.num_heads, self.d_head).transpose(1, 2)
        v = self.w_v(x_kv).view(b, n_k, self.num_heads, self.d_head).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = torch.softmax(scores, dim=-1)
        if save_attn:
            self.last_attn = attn

        ctx = torch.matmul(attn, v)
        ctx = ctx.transpose(1, 2).contiguous().view(b, n_q, self.num_heads * self.d_head)
        return self.w_o(ctx)


class PositionWiseFFN(nn.Module):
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
    def __init__(self, alpha_lidar: float = 0.50, c_goal: float = 4.0, ffn2_out_dim: int = 1):
        super().__init__()
        self.ffn2_out_dim = int(ffn2_out_dim)
        self.depth_encoder = DepthEncoder()
        self.lidar_encoder = LidarOctantEmbedding(alpha=alpha_lidar)
        self.goal_encoder = GoalOctantEmbedding(c_scale=c_goal, sigma_max=64.0)
        self.tilt_encoder = TiltOctantEmbedding(k_tilt=10.0, sigma_min=2.0, sigma_max=350.0)
        self.act_encoder = ActuatorProprioceptionEmbedding(
            in_dim=PROPRIO_DIM, num_tokens=4, d_model=256
        )

        self.pos_embed = nn.Parameter(torch.randn(1, TOTAL_TOKENS, 256) * 0.02)
        # Pre-attention LayerNorm across all 96 tokens: eliminates the 15x cross-modality
        # scale imbalance (Vis vs Lid/Goal/Tilt/Act/Mem) and burn-in vs rollout memory norm drift!
        self.ln_in = nn.LayerNorm(256)

        # Layer 1: full 96-token self-attention
        self.mha1 = MultiHeadAttentionSpec(d_model=256, num_heads=6, d_head=128)
        self.ln1_attn = nn.LayerNorm(256)
        self.ffn1 = PositionWiseFFN(in_dim=256, hidden_dim=320, out_dim=256)
        self.ln1_ffn = nn.LayerNorm(256)

        # Layer 2: 68 queries (64 visual + 4 memory) attend to all 96 keys/values;
        # tokens 64..91 (LADAR, Goal, Tilt, Actuator/Proprioception) are discarded!
        self.mha2 = MultiHeadAttentionSpec(d_model=256, num_heads=6, d_head=128)
        self.ln2_attn = nn.LayerNorm(256)
        self.ffn2 = PositionWiseFFN(in_dim=256, hidden_dim=320, out_dim=self.ffn2_out_dim)

        if self.ffn2_out_dim == 1:
            # Actor recurrent memory head: GRU-style gated update (float32 gate, bias=-0.85 -> z_t ~ 0.30)
            # Non-zero init (std=0.5) avoids LayerNorm 1/sqrt(eps) gradient spike at t=0.
            self.mem_init = nn.Parameter(torch.randn(1, NUM_MEM_TOKENS, 256) * 0.5)
            self.mem_mlp = PositionWiseFFN(in_dim=256, hidden_dim=320, out_dim=256)
            self.ln2_mem = nn.LayerNorm(256)
            self.mem_gate = nn.Linear(512, 256, bias=True)
            nn.init.constant_(self.mem_gate.bias, -0.85)
            # Training-only self-supervised auxiliary head on M_t (forces spatial/snag memory encoding!)
            self.mem_aux_head = nn.Sequential(
                nn.Linear(256, 128, bias=True),
                nn.GELU(),
                nn.Linear(128, MEM_AUX_DIM, bias=True),
            )
        else:
            self.mem_init = None
            self.mem_mlp = None
            self.ln2_mem = None
            self.mem_gate = None
            self.mem_aux_head = None

    def predict_mem_aux(self, mem_out: torch.Tensor) -> torch.Tensor:
        """Predict 19-D next-step spatial/kinematic state from mean-pooled Actor memory M_t."""
        pooled = mem_out.float().mean(dim=1)
        return self.mem_aux_head(pooled)

    def get_init_memory(self, batch_size: int, device: torch.device = None, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        if self.mem_init is not None:
            m = self.mem_init.expand(batch_size, -1, -1).contiguous()
            if device is not None or dtype is not None:
                m = m.to(device=device or m.device, dtype=dtype)
            return m
        return torch.zeros((batch_size, NUM_MEM_TOKENS, 256), dtype=dtype, device=device)

    def forward(
        self,
        depth: torch.Tensor,
        lidar_ranges: torch.Tensor,
        goal_input: torch.Tensor,
        tilt_input: torch.Tensor = None,
        proprio_input: torch.Tensor = None,
        mem_in: torch.Tensor = None,
        save_attn: bool = False,
        goal_smoothing: float = 0.0,
    ):
        b = depth.shape[0]
        dev = depth.device
        if tilt_input is None:
            tilt_input = torch.zeros((b, 2), dtype=torch.float32, device=dev)
        if proprio_input is None:
            proprio_input = torch.zeros((b, PROPRIO_DIM), dtype=torch.float32, device=dev)

        x_vis = self.depth_encoder(depth)                                         # (B, 64, 256)
        x_lid = self.lidar_encoder(lidar_ranges)                                  # (B,  8, 256)
        x_gol = self.goal_encoder(goal_input, goal_smoothing=goal_smoothing)      # (B,  8, 256)
        x_tlt = self.tilt_encoder(tilt_input)                                     # (B,  8, 256)
        x_act = self.act_encoder(proprio_input)                                   # (B,  4, 256)

        if mem_in is None:
            x_mem = self.get_init_memory(b, device=dev, dtype=x_vis.dtype)
        else:
            x_mem = mem_in.to(device=dev, dtype=x_vis.dtype)                      # (B,  4, 256)

        # Normalize all 96 modality tokens to equal RMS scale before adding positional embeddings
        x0 = self.ln_in(torch.cat([x_vis, x_lid, x_gol, x_tlt, x_act, x_mem], dim=1)) + self.pos_embed  # (B, 96, 256)

        # Layer 1: full 96x96 self-attention + FFN1
        u1 = self.ln1_attn(x0 + self.mha1(x0, x0, save_attn=save_attn))
        x1 = self.ln1_ffn(u1 + self.ffn1(u1))                                     # (B, 96, 256)

        if self.ffn2_out_dim == 1:
            # Actor Layer 2: 68 queries (64 visual + 4 memory) attend to all 96 keys/values;
            # tokens 64..91 (LADAR, Goal, Tilt, Actuators) are discarded.
            x1_keep = torch.cat([x1[:, :64, :], x1[:, 92:96, :]], dim=1)          # (B, 68, 256)
            u2_keep = self.ln2_attn(x1_keep + self.mha2(x1_keep, x1, save_attn=save_attn))
            u2_vis = u2_keep[:, :64, :]                                           # (B, 64, 256)
            u2_mem = u2_keep[:, 64:68, :]                                         # (B,  4, 256)
            s_t = self.ffn2(u2_vis).squeeze(-1)                                   # (B, 64)
            # GRU-style gated memory update in float32 (bias=-0.85 -> z_t ~ 0.30 at init)
            gate_in = torch.cat([u2_mem.float(), x_mem.float()], dim=-1)          # (B,  4, 512)
            z_t = torch.sigmoid(self.mem_gate(gate_in)).to(dtype=u2_mem.dtype)    # (B,  4, 256)
            cand_t = self.ln2_mem(self.mem_mlp(u2_mem))                           # (B,  4, 256)
            mem_out = (1.0 - z_t) * x_mem + z_t * cand_t                          # (B,  4, 256)
            return s_t, mem_out

        # Critic mirrors Actor: only 64 visual queries attend to all 96 keys/values (including M_{t-1} at 92..95);
        # tokens 64..95 (LADAR, Goal, Tilt, Actuators, Memory) are discarded after Layer-2 MHA -> (B, 3, 64)!
        x1_vis = x1[:, :64, :]                                                    # (B, 64, 256)
        u2_vis = self.ln2_attn(x1_vis + self.mha2(x1_vis, x1, save_attn=save_attn))
        out = self.ffn2(u2_vis)                                                   # (B, 64, 3)
        return out.transpose(1, 2).contiguous()                                   # (B, 3, 64)

    def count_table1_parameters(self) -> int:
        total = 0
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if "ln1_" in name or "ln2_" in name:
                continue
            total += p.numel()
        return total


def load_compatible_state_dict(module: nn.Module, state_dict: dict) -> dict:
    """Seamlessly loads matching or partial checkpoints into the 96-token architecture."""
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
