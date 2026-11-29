#!/usr/bin/env python3
"""
Comprehensive Unit, Autograd, GPU & 8-Phase Curriculum Verification Suite for ros2_gazebo_v2.4:
  1. 96-Token Pre-LN Actor (balanced modality token norms ~1.0, GRU gate init bias=-0.85 -> z~0.30)
     & Mirrored 64+6=70 Critic (3-hidden-layer MLPs)
  2. Strict Attention-Only Proof + 1-Step-Ahead BPTT Autograd Proof + Sync-Free Masked BC MSE Proof
  3. RingReplayBuffer Wrap-Around Safety + Burn-In=4 + Terminal Transition Inclusion (done[5] == 1.0)
  4. RTX 3070 Zero-State R2D2 Burn-In(4) + seq_batch_size=64 (128 Critic trans/step) TD3 & BC Benchmark
  5. Exact v1 Rewards (no stall/halting penalty) + Dual Teachers (v1 C-space & v2 SLAM+A*)
  6. 8-Phase Curriculum Map Generator (P1-P2 exact v1 20x12m, P3-P8 14x14m 6x6 maze, dynamic SDF
     perimeter walls, orientation/distance schedule, and BFS-verified pool reuse)
"""

import math
import os
import sys
import tempfile
import time
import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from my_bot_rl.env.heuristic_teacher import (
    PheromoneTeacher,
    WallEscapeReflexTeacher,
    compute_v1_teacher_trajectory_20d,
)
from my_bot_rl.env.nav_env import PROPRIO_DIM
from my_bot_rl.env.reward import compute_step_reward
from my_bot_rl.model.actor import ActorNetwork
from my_bot_rl.model.critic import CRITIC_STATE_DIM, TwinCriticNetwork
from my_bot_rl.agent.replay_buffer import RingReplayBuffer
from my_bot_rl.agent.td3 import TD3Agent
from my_bot_rl.terrain.perlin import (
    MAX_CURRICULUM_PHASE,
    generate_perlin_terrain_episode,
    phase_dead_end_prob,
    phase_max_steps,
)


def _ang_diff(a: float, b: float) -> float:
    return abs((a - b + math.pi) % (2.0 * math.pi) - math.pi)


def run_all_tests():
    print("=== Running ros2_gazebo_v2.4 Full Architecture, Burn-In(4), Batch-64 & 8-Phase Verification ===")
    actor = ActorNetwork(mlp_width=256)
    critic = TwinCriticNetwork(mlp_width=256, shared_backbone=True)

    # 1. Architecture, Pre-LN token scale balance, and GRU gate init checks
    assert actor.backbone.pos_embed.shape == (1, 96, 256)
    assert actor.backbone.mem_init.shape == (1, 4, 256)
    assert hasattr(actor.backbone, "ln_in") and hasattr(critic.backbone1, "ln_in")
    assert len(actor.head.hidden) == 2
    assert CRITIC_STATE_DIM == 64
    for h_name in ("head_goal", "head_tilt", "head_prox"):
        head = getattr(critic.branch1, h_name)
        assert head.fc1.in_features == 70
        assert len(head.hidden) == 2
    assert abs(float(actor.backbone.mem_gate.bias.mean().item()) - (-0.85)) < 1e-5
    z_init = float(torch.sigmoid(actor.backbone.mem_gate.bias.mean()).item())
    assert 0.29 < z_init < 0.31, f"Unexpected initial GRU gate z_t={z_init}"

    B = 4
    depth = torch.randint(0, 255, (B, 128, 128), dtype=torch.uint8)
    lidar = torch.rand(B, 256, requires_grad=True)
    goal = torch.randn(B, 2) * 4.0
    tilt = torch.randn(B, 2) * 0.1
    proprio = torch.randn(B, PROPRIO_DIM, requires_grad=True)
    m_in = actor.init_memory(B)

    # Verify Pre-LN balances all 6 modality token RMS norms to ~1.0 (even with huge 15x raw mem norm!)
    with torch.no_grad():
        bb = actor.backbone
        raw_cat = torch.cat([
            bb.depth_encoder(depth),
            bb.lidar_encoder(lidar),
            bb.goal_encoder(goal),
            bb.tilt_encoder(tilt),
            bb.act_encoder(proprio),
            m_in * 15.0,  # simulate large rollout memory norm!
        ], dim=1)
        normed = bb.ln_in(raw_cat)
        mod_rms = {
            "Vis": float(normed[:, :64].pow(2).mean().sqrt()),
            "Lid": float(normed[:, 64:72].pow(2).mean().sqrt()),
            "Gol": float(normed[:, 72:80].pow(2).mean().sqrt()),
            "Tlt": float(normed[:, 80:88].pow(2).mean().sqrt()),
            "Act": float(normed[:, 88:92].pow(2).mean().sqrt()),
            "Mem": float(normed[:, 92:96].pow(2).mean().sqrt()),
        }
        for k, v in mod_rms.items():
            assert 0.95 <= v <= 1.05, f"Modality {k} RMS norm unbalanced after ln_in: {v}"

    y0, a0, ap0, m0 = actor(depth, lidar, goal, tilt_input=tilt, proprio_input=proprio, mem_in=m_in, save_attn=True)
    assert y0.shape == (B, 20) and a0.shape == (B, 6) and ap0.shape == (B, 14) and m0.shape == (B, 4, 256)
    assert actor.backbone.mha2.last_attn.shape == (B, 6, 68, 96)

    s_c = critic.backbone1(depth, lidar.detach(), goal, tilt_input=tilt, proprio_input=proprio.detach(), mem_in=m_in, save_attn=True)
    assert s_c.shape == (B, 3, 64)
    assert critic.backbone1.mha2.last_attn.shape == (B, 6, 64, 96)
    q1, q2 = critic(depth, lidar.detach(), goal, a0.detach(), tilt_input=tilt, proprio_input=proprio.detach(), mem_in=m_in)
    assert q1.shape == (B, 48) and q2.shape == (B, 48)
    print(f"[PASS 1] Pre-LN 96-Token Actor & 64+6=70 Critic verified (z0={z_init:.3f}, RMS={mod_rms}).")

    # 2. Strict attention-only, 1-step-ahead BPTT autograd, & sync-free masked BC MSE proofs
    actor.zero_grad()
    m_init = actor.init_memory(B)
    d0, d1 = torch.randint(0, 255, (B, 128, 128), dtype=torch.uint8), torch.randint(0, 255, (B, 128, 128), dtype=torch.uint8)
    l0, l1 = torch.rand(B, 256), torch.rand(B, 256)
    g0, g1 = torch.randn(B, 2), torch.randn(B, 2)
    t0, t1 = torch.randn(B, 2), torch.randn(B, 2)
    p0 = torch.randn(B, PROPRIO_DIM, requires_grad=True)
    p1 = torch.randn(B, PROPRIO_DIM)

    y_0, _, _, M_0 = actor(d0, l0, g0, tilt_input=t0, proprio_input=p0, mem_in=m_init)
    M_0.retain_grad()
    grad_y0_m0 = torch.autograd.grad(y_0.sum(), M_0, retain_graph=True, allow_unused=True)[0]
    assert grad_y0_m0 is None or float(grad_y0_m0.abs().max().item()) == 0.0

    y_1, _, _, M_1 = actor(d1, l1, g1, tilt_input=t1, proprio_input=p1, mem_in=M_0)
    (y_1 ** 2).mean().backward()

    g_m0 = float(M_0.grad.norm().item())
    g_gate = float(actor.backbone.mem_gate.weight.grad.norm().item())
    g_mlp = float(actor.backbone.mem_mlp.fc1.weight.grad.norm().item())
    g_minit = float(actor.backbone.mem_init.grad.norm().item())
    assert g_m0 > 0 and g_gate > 0 and g_mlp > 0 and np.isfinite(g_minit) and g_minit < 10.0

    # Sync-free masked BC MSE proof: ignores zero_teacher rows completely!
    y_test = torch.ones(4, 20)
    tu_all_zero = torch.zeros(4, 20)
    assert float(TD3Agent._masked_bc_mse(y_test, tu_all_zero).item()) == 0.0
    tu_mixed = torch.zeros(4, 20)
    tu_mixed[0] = 0.5
    tu_mixed[2] = 0.5
    # Only rows 0 and 2 have non-zero teacher: (1.0 - 0.5)^2 = 0.25 exactly!
    assert abs(float(TD3Agent._masked_bc_mse(y_test, tu_mixed).item()) - 0.25) < 1e-6
    print(
        f"[PASS 2] Attention-Only & 1-Step BPTT (||dL1/dM0||={g_m0:.3e}, ||dL1/dMemInit||={g_minit:.3e}) "
        f"& Masked BC MSE (zero-row immune) verified."
    )

    # 3. RingReplayBuffer wrap-around safety + burn_in=4 + terminal transition inclusion at seq[5]
    buf_small = RingReplayBuffer(capacity=40, device="cpu")
    for step in range(95):
        is_done = (step % 15 == 14)
        buf_small.add(
            np.zeros((128, 128), dtype=np.uint8), np.ones(256, dtype=np.float32),
            np.zeros(2, dtype=np.float32), np.zeros(2, dtype=np.float32),
            np.zeros(PROPRIO_DIM, dtype=np.float32), np.zeros((4, 256), dtype=np.float32),
            np.zeros(6, dtype=np.float32), np.full(48, 12.0 if is_done else 0.1, dtype=np.float32),
            np.zeros((128, 128), dtype=np.uint8), np.ones(256, dtype=np.float32),
            np.zeros(2, dtype=np.float32), np.zeros(2, dtype=np.float32),
            np.zeros(PROPRIO_DIM, dtype=np.float32), np.zeros((4, 256), dtype=np.float32),
            done=is_done, teacher_u20=np.zeros(20, dtype=np.float32),
        )
    seq_chk = buf_small.sample_seq4(256)
    bi = seq_chk["burn_in"]
    ts = seq_chk["train_steps"]
    assert bi == 3 and ts == 4 and seq_chk["depth"].shape[0] == 7
    assert float(seq_chk["done"][:bi + ts - 1].max().item()) == 0.0
    term_frac = float(seq_chk["done"][bi + ts - 1].mean().item())
    assert term_frac > 0.01
    print(f"[PASS 3] Ring Buffer Burn-In(3)+4-Step BPTT Wrap-Around Safe & Terminal Included (done_frac={term_frac:.3f}).")

    # 4. RTX 3070 CUDA Zero-State Burn-In(3) + 4-Step BPTT (seq_batch_size=32 -> 128 Critic trans) + L_mem_aux
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    agent = TD3Agent(mlp_width=256, critic_width=256, shared_critic_backbone=True, device=dev)
    assert len(agent.actor_opt.param_groups) == 2
    assert abs(agent.actor_opt.param_groups[1]["lr"] - 3.0 * agent.lr_actor) < 1e-8
    buf = RingReplayBuffer(capacity=2000, device=dev)
    agent.reset_episode_memory()
    for i in range(240):
        d_s = np.random.randint(0, 255, size=(128, 128), dtype=np.uint8)
        l_s = np.random.uniform(0.4, 8.0, size=(256,)).astype(np.float32)
        g_s = np.array([4.0, 1.0], dtype=np.float32)
        t_s = np.array([0.02, -0.01], dtype=np.float32)
        p_s = np.random.uniform(-0.5, 0.5, size=(PROPRIO_DIM,)).astype(np.float32)
        _, _, _, m_in_s, m_out_s = agent.select_action(d_s, l_s, g_s, tilt_xy=t_s, proprio_vec=p_s)
        u_teacher = np.tile(np.array([0.65, 0.12], dtype=np.float32), 10)
        is_done = (i % 20 == 19)
        r_vec = np.full((48,), 12.0 if is_done else 0.25, dtype=np.float32)
        buf.add(
            d_s, l_s, g_s, t_s, p_s, m_in_s,
            u_teacher[:6], r_vec,
            d_s, l_s, g_s * 0.95, t_s, p_s, m_out_s,
            done=is_done, teacher_u20=u_teacher,
        )
        if is_done:
            agent.reset_episode_memory()

    bc0 = agent.pretrain_bc_step(buf.sample_seq4(32))
    # Strict autocast-cache guard + strong memory gradient guard!
    for check_p in (
        agent.actor.backbone.depth_encoder.conv1.weight,
        agent.actor.backbone.mha1.w_q.weight,
        agent.actor.backbone.ffn2.fc3.weight,
        agent.actor.backbone.mem_gate.weight,
        agent.actor.backbone.mem_gate.bias,
        agent.actor.backbone.mem_mlp.fc1.weight,
        agent.actor.backbone.mem_aux_head[0].weight,
        agent.actor.head.fc1.weight,
        agent.actor.head.fc_out.weight,
        agent.actor.head.fc_out.bias,
    ):
        assert check_p.grad is not None and float(check_p.grad.norm().item()) > 0.0, "Zero/None Actor grad in pretrain_bc_step!"
    for _ in range(20):
        bc1 = agent.pretrain_bc_step(buf.sample_seq4(32))
    assert bc1 < 0.65 * bc0, f"BC loss did not drop sharply (autocast cache bug?): {bc0:.4f} -> {bc1:.4f}"

    t_gpu0 = time.perf_counter()
    for _ in range(6):
        metrics = agent.update(batch=None, seq4=buf.sample_seq4(32), dagger_weight=0.10)
    if dev == "cuda":
        torch.cuda.synchronize()
    ms_per_upd = (time.perf_counter() - t_gpu0) * 1000.0 / 6.0
    peak_mib = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0) if dev == "cuda" else 0.0
    g_mem_gate = float(agent.actor.backbone.mem_gate.bias.grad.norm().item())
    g_mem_mlp = float(agent.actor.backbone.mem_mlp.fc1.weight.grad.norm().item())
    assert "actor_loss" in metrics and "mem_aux_loss" in metrics and np.isfinite(metrics["mem_aux_loss"])
    assert g_mem_gate > 1e-5 and g_mem_mlp > 1e-3, f"Memory grads still starving! gate={g_mem_gate}, mlp={g_mem_mlp}"
    assert all(p.requires_grad for p in agent.critic.parameters())
    assert agent.actor.head.fc_out.bias.grad is not None and float(agent.actor.head.fc_out.bias.grad.norm().item()) > 0.0
    assert agent.critic.branch1.head_goal.fc_out.weight.grad is not None and float(agent.critic.branch1.head_goal.fc_out.weight.grad.norm().item()) > 0.0
    print(
        f"[PASS 4] RTX 3070 Burn-In(3)+4-Step BPTT Batch-32 (128 Critic trans): {ms_per_upd:.2f} ms/upd, "
        f"peak VRAM={peak_mib:.0f} MiB, BC {bc0:.4f}->{bc1:.4f}, L_mem={metrics['mem_aux_loss']:.4f}, "
        f"||d/dGateBias||={g_mem_gate:.3e}, ||d/dMemMLP||={g_mem_mlp:.3e}"
    )

    # 5. Exact v1 Rewards & Dual Teachers check
    lid_open = np.full(256, 3.0, dtype=np.float32)
    r_stay, d_stay, inf_stay = compute_step_reward(5.0, 5.0, 1.0, 1.0, lid_open, 0.0, 0.0, step_idx=10, max_steps=140)
    assert not d_stay and abs(float(r_stay[:16].mean()) - (-0.03)) < 1e-5, "Unexpected non-v1 halting penalty!"
    r_win, d_win, inf_win = compute_step_reward(0.8, 0.5, 1.0, 1.0, lid_open, 0.0, 0.0, step_idx=20, max_steps=140)
    assert d_win and inf_win["reason"] == "goal_reached" and float(r_win[:16].mean()) > 11.5
    u_v1 = compute_v1_teacher_trajectory_20d(lid_open, np.array([5.0, 0.5], dtype=np.float32))
    v2_t = PheromoneTeacher()
    u_v2 = v2_t.compute_trajectory_20d(lid_open, np.array([5.0, 0.5], dtype=np.float32), robot_x=-2.0, robot_y=0.0, robot_yaw=0.0)
    assert u_v1.shape == (20,) and np.all(np.isfinite(u_v1)) and u_v1[0] > 0.3
    assert u_v2.shape == (20,) and np.all(np.isfinite(u_v2)) and u_v2[0] > 0.3

    # 3rd Teacher: WallEscapeReflexTeacher (wall-hit + Ackermann reverse sign + wheel-snag trigger!)
    ref = WallEscapeReflexTeacher(reverse_macro_steps=2)
    lid_hit_right = np.full(256, 2.0, dtype=np.float32)
    lid_hit_right[120:136] = 0.20  # front wall hit!
    lid_hit_right[40:95] = 0.40    # right side cramped -> left side is open -> nose must swing LEFT -> delta < 0!
    ok1, u_r1 = ref.maybe_override(lid_hit_right)
    ok2, u_r2 = ref.maybe_override(lid_open)  # 2nd macro-step continues reverse!
    ok3, _ = ref.maybe_override(lid_open)     # 3rd step hands back to Student!
    assert ok1 and ok2 and (not ok3)
    assert u_r1[0] < -0.5 and u_r1[1] < -0.5 and u_r2[0] < -0.5 and u_r2[1] < -0.5
    # Sensor-blind wheel-snag trigger (open LiDAR, motor>0.25, wheels stuck for 2 consecutive steps)
    ref.reset()
    p_jam = np.zeros(PROPRIO_DIM, dtype=np.float32)
    p_jam[6] = 0.60  # prev_motor
    p_jam[10:14] = 0.05  # 0.5 rad/s -> jammed!
    j1, _ = ref.maybe_override(lid_open, p_jam)
    j2, u_j2 = ref.maybe_override(lid_open, p_jam)
    assert (not j1) and j2 and u_j2[0] < -0.5
    print("[PASS 5] Exact v1 Rewards & Triple Teachers (v1 C-space + v2 SLAM+A* + 3rd Wall-Escape Reflex) verified.")

    # 6. 8-Phase Curriculum Map Generator + Dynamic Perimeter Walls + Verified Pool Reuse
    assert MAX_CURRICULUM_PHASE == 8
    assert [phase_max_steps(p) for p in range(1, 9)] == [140, 140, 360, 360, 360, 360, 360, 360]
    assert phase_max_steps(7, path_m=10.0) == 393
    assert phase_max_steps(7, path_m=17.0) == 540
    assert phase_max_steps(7, path_m=30.0) == 600
    assert [phase_dead_end_prob(p) for p in range(1, 9)] == [0.0, 0.0, 0.42, 0.54, 0.65, 0.76, 0.85, 0.93]

    with tempfile.TemporaryDirectory() as tmpd:
        m1 = generate_perlin_terrain_episode(episode_id=1, out_dir=tmpd, seed=101, pool_size=2, phase=1)
        assert m1["arena_dims"] == (20.0, 12.0) and abs(m1["direct_dist_m"] - 8.41) < 0.05
        assert m1["goal_x"] == 0.0 and m1["goal_y"] == 0.0 and len(m1["path_xy"]) > 15
        sdf1 = open(m1["sdf_path"]).read()
        assert "-10.10 0.0 0.45" in sdf1 and "0.0 -6.10 0.45" in sdf1, "Phase 1 SDF missing 20x12 walls!"

        m3 = generate_perlin_terrain_episode(episode_id=1, out_dir=tmpd, seed=303, pool_size=2, phase=3)
        assert m3["arena_dims"] == (14.0, 14.0) and m3["maze_dims"] == (6, 6) and m3["p_punch"] == 0.58
        assert m3["floor_max_z"] >= 0.08, f"Phase 3 floor too flat! floor_max_z={m3['floor_max_z']}"
        assert 6.0 <= m3["direct_dist_m"] <= 9.5 and m3["num_verified_nodes"] >= 12
        assert m3["graph_path_m"] <= 1.70 * m3["direct_dist_m"], f"Phase 3 detour too long! {m3['graph_path_m']}m vs {m3['direct_dist_m']}m"
        gdir3 = math.atan2(m3["goal_y"] - m3["start_y"], m3["goal_x"] - m3["start_x"])
        assert _ang_diff(m3["start_yaw"], gdir3) <= math.radians(56.0), "Phase 3 must spawn facing goal!"
        sdf3 = open(m3["sdf_path"]).read()
        assert "-7.10 0.0 0.45" in sdf3 and "0.0 -7.10 0.45" in sdf3, "Phase 3 SDF missing 14x14 walls!"

        # Test pool reuse on slot 0 (episode_id=3 -> (3-1)%2 == 0) across Phase 3, 4, 5, 8!
        m3_re = generate_perlin_terrain_episode(episode_id=3, out_dir=tmpd, seed=309, pool_size=2, phase=3)
        assert m3_re.get("reused_pool_slot") == 0 and 6.0 <= m3_re["direct_dist_m"] <= 9.5

        m4 = generate_perlin_terrain_episode(episode_id=1, out_dir=tmpd, seed=404, pool_size=1, phase=4)
        away_cnt = 0
        for k in range(25):
            mr = generate_perlin_terrain_episode(episode_id=2 + k, out_dir=tmpd, seed=410 + k, pool_size=1, phase=4)
            gd = math.atan2(mr["goal_y"] - mr["start_y"], mr["goal_x"] - mr["start_x"])
            if _ang_diff(mr["start_yaw"], gd) >= math.radians(90.0):
                away_cnt += 1
        assert away_cnt >= 3, f"Phase 4 should occasionally spawn facing away (got {away_cnt}/25)"

        m8 = generate_perlin_terrain_episode(episode_id=1, out_dir=tmpd, seed=808, pool_size=0, phase=8)
        assert m8["arena_dims"] == (14.0, 14.0) and m8["maze_dims"] == (6, 6) and m8["p_punch"] == 0.07
        assert m8["floor_max_z"] >= 0.12, f"Phase 8 floor too flat! floor_max_z={m8['floor_max_z']}"
        assert len(m8["path_xy"]) > 10
        print(
            f"[PASS 6] 8-Phase Rough-Floor Map Generator & Dynamic Walls Verified: "
            f"P1(20x12 tris={m1['num_triangles']:,}), P3(14x14 6x6 floor_z={m3['floor_max_z']:.2f}m verified={m3['num_verified_nodes']}/36), "
            f"P4(away={away_cnt}/25), P8(p_punch=0.07 floor_z={m8['floor_max_z']:.2f}m tris={m8['num_triangles']:,})."
        )


if __name__ == "__main__":
    run_all_tests()
