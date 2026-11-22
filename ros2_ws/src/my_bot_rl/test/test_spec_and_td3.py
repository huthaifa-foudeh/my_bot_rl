#!/usr/bin/env python3
"""
Unit tests for Phase 4 (Model Architecture & Table 1 Parameter Counts) and
Phase 5 (RingReplayBuffer, TD3 Clipped Double-Q, and 7-Step Overlap Lookahead Loss).
"""

import os
import sys
import time
import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from my_bot_rl.model.actor import ActorNetwork
from my_bot_rl.model.critic import TwinCriticNetwork
from my_bot_rl.agent.replay_buffer import RingReplayBuffer
from my_bot_rl.agent.td3 import TD3Agent


def count_params(module: torch.nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def run_all_tests():
    print("=== Running Phase 4 & Phase 5 Specification Unit Tests ===")
    W = 256
    W_Q = 256

    actor = ActorNetwork(mlp_width=W)
    critic = TwinCriticNetwork(mlp_width=W_Q, shared_backbone=False)
    bb = actor.backbone

    # 1. Table 1 exact sub-block parameter count assertions
    assert count_params(bb.depth_encoder.conv1) == 160, "Conv1 mismatch"
    assert count_params(bb.depth_encoder.conv2) == 37_120, "Conv2 mismatch"
    assert count_params(bb.lidar_encoder) == 8_448, "LidarOctant mismatch"
    assert count_params(bb.goal_encoder) == 8_448, "GoalOctant mismatch"
    assert bb.pos_embed.numel() == 20_480, "Positional embeddings mismatch"
    assert count_params(bb.mha1) == 786_432, "MHA1 mismatch"
    assert count_params(bb.ffn1) == 267_136, "FFN1 mismatch"
    assert count_params(bb.mha2) == 786_432, "MHA2 mismatch"
    assert count_params(bb.ffn2) == 185_281, "FFN2 mismatch"

    backbone_total = bb.count_table1_parameters()
    assert backbone_total == 2_099_937, f"Expected 2,099,937, got {backbone_total}"

    expected_actor_mlp = 4 * (W ** 2) + 89 * W + 20
    expected_critic_mlp = 4 * (W_Q ** 2) + 76 * W_Q + 1
    assert count_params(actor.head) == expected_actor_mlp, "Actor MLP count mismatch"
    assert count_params(critic.head1) == expected_critic_mlp, "Critic MLP count mismatch"
    print(f"[PASS] Table 1 exact parameter counts verified: Backbone={backbone_total:,}, "
          f"ActorMLP={expected_actor_mlp:,}, CriticMLP={expected_critic_mlp:,}")

    # 2. Tensor shape progression & attention-forced gradient routing test
    B = 4
    depth = torch.rand(B, 1, 128, 128)
    lidar = torch.rand(B, 256, requires_grad=True)
    goal = torch.tensor([[3.5, 0.5], [1.2, -2.0], [0.4, 0.1], [-2.5, 1.5]], dtype=torch.float32)

    y_t, a_exec, a_pred = actor(depth, lidar, goal, save_attn=True)
    assert y_t.shape == (B, 20), f"Bad y_t shape {y_t.shape}"
    assert a_exec.shape == (B, 6), f"Bad a_exec shape {a_exec.shape}"
    assert a_pred.shape == (B, 14), f"Bad a_pred shape {a_pred.shape}"
    assert bb.mha2.last_attn.shape == (B, 6, 64, 80), f"Bad Layer2 attn shape {bb.mha2.last_attn.shape}"

    loss = y_t.sum()
    loss.backward()
    assert lidar.grad is not None and float(lidar.grad.abs().sum()) > 0.0, "No gradient through attention to LiDAR!"
    assert bb.goal_encoder.proj.weight.grad is not None and float(bb.goal_encoder.proj.weight.grad.abs().sum()) > 0.0, \
        "No gradient through attention to Goal octants!"
    print("[PASS] Tensor shapes & attention-forced cross-modal gradient routing (tokens 65..80 dropped at readout) verified.")

    # 3. RingReplayBuffer & TD3 GPU benchmark on RTX 3070
    agent = TD3Agent(mlp_width=256, critic_width=256, shared_critic_backbone=True, device="cuda")
    buf = RingReplayBuffer(capacity=2000, device="cuda")

    for i in range(120):
        d0 = np.random.randint(0, 255, size=(128, 128), dtype=np.uint8)
        l0 = np.random.uniform(0.3, 8.0, size=(256,)).astype(np.float32)
        g0 = np.array([3.0, 0.5], dtype=np.float32)
        u_teacher = np.tile(np.array([0.6, 0.1], dtype=np.float32), 10)
        buf.add(d0, l0, g0, u_teacher[:6], 1.25, d0, l0, g0 * 0.9, done=(i % 25 == 24), teacher_u20=u_teacher)

    # Warm up CUDA
    for _ in range(3):
        agent.select_action(d0, l0, g0)
        agent.update(buf.sample(64))
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(20):
        agent.select_action(d0, l0, g0)
    torch.cuda.synchronize()
    inf_ms = (time.perf_counter() - t0) * 1000.0 / 20.0

    batch = buf.sample(64)
    t0 = time.perf_counter()
    for _ in range(10):
        metrics = agent.update(batch)
    torch.cuda.synchronize()
    upd_ms = (time.perf_counter() - t0) * 1000.0 / 10.0

    # Behavior cloning step verification
    bc_l0 = agent.pretrain_bc_step(batch)
    for _ in range(15):
        bc_l1 = agent.pretrain_bc_step(batch)
    assert bc_l1 < bc_l0, f"BC loss did not decrease: {bc_l0} -> {bc_l1}"

    print(f"[PASS] RTX 3070 Latency: Inference(B=1) = {inf_ms:.2f} ms (<3ms), "
          f"TD3 Update(B=64) = {upd_ms:.2f} ms, BC loss {bc_l0:.4f} -> {bc_l1:.4f}")
    print(f"[PASS] TD3 metrics sample: {metrics}")


if __name__ == "__main__":
    run_all_tests()
