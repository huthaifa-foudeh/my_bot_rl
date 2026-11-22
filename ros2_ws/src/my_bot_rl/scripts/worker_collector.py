#!/usr/bin/env python3
"""
Parallel Headless Gazebo Rollout Collector Worker (w1..w4) — 4x Arena, 48-D Vector Rewards, Teacher + Action Noise.

- Before best_actor.pt exists (Stage 1): collects diverse noisy Teacher trajectories across all 4 start pads.
- After best_actor.pt exists (Stage 2+): mixes pure neural Actor + Teacher + Eq. 33 action-space Gaussian noise
  (diverse noise scales across workers) for rich action coverage around mu_theta(o).
"""

import argparse
import os
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import torch
import rclpy

from my_bot_rl.model.actor import ActorNetwork
from my_bot_rl.model.transformer import load_compatible_state_dict
from my_bot_rl.env.heuristic_teacher import compute_teacher_trajectory_20d
from my_bot_rl.env.nav_env import GazeboPerlinNavEnv
from my_bot_rl.paths import CKPT_DIR


CHUNK_DIR = "/tmp/rl_shared_chunks"
PHASE_FILE = os.path.join(CHUNK_DIR, "curriculum_phase.txt")
DEFAULT_CKPT = os.path.join(CKPT_DIR, "best_actor.pt")


def read_curriculum_phase() -> int:
    try:
        with open(PHASE_FILE, "r", encoding="utf-8") as pf:
            return max(1, min(5, int(pf.read().strip())))
    except Exception:
        return 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker-id", type=int, default=1)
    parser.add_argument("--max-episodes", type=int, default=5000)
    parser.add_argument("--max-steps", type=int, default=140)
    args, _ = parser.parse_known_args()

    os.environ["GZ_WORKER_ID"] = str(args.worker_id)
    os.makedirs(CHUNK_DIR, exist_ok=True)
    torch.set_num_threads(1)

    rclpy.init()
    env = GazeboPerlinNavEnv(max_steps_per_ep=args.max_steps)

    # Run rollout Actor inference on RTX 3070 GPU (BF16) instead of saturating CPU cores
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    actor = ActorNetwork(mlp_width=256).to(device)
    actor.eval()
    last_ckpt_mtime = 0.0
    env.get_logger().info(f"[Worker w{args.worker_id}] Actor inference device={device} (BF16 AMP={use_amp}, CPU threads=1)")

    # Diverse per-worker action-space exploration noise scales (Eq. 33)
    noise_table = [0.06, 0.12, 0.18, 0.24]
    worker_noise = noise_table[(args.worker_id - 1) % len(noise_table)]
    zero_teacher = np.zeros(20, dtype=np.float32)

    try:
        for ep in range(1, args.max_episodes + 1):
            phase = read_curriculum_phase()
            if os.path.exists(DEFAULT_CKPT):
                try:
                    mtime = os.path.getmtime(DEFAULT_CKPT)
                    if mtime > last_ckpt_mtime:
                        ckpt = torch.load(DEFAULT_CKPT, map_location=device, weights_only=False)
                        state = ckpt["actor"] if "actor" in ckpt else ckpt
                        load_compatible_state_dict(actor, state)
                        last_ckpt_mtime = mtime
                except Exception:
                    pass

            max_h = float(np.random.uniform(0.08, 0.18))
            obs = env.reset(max_terrain_height=max_h, phase=phase)

            (
                depths,
                lidars,
                goals,
                tilts,
                actions,
                teachers,
                rewards,
                next_depths,
                next_lidars,
                next_goals,
                next_tilts,
                dones,
            ) = ([], [], [], [], [], [], [], [], [], [], [], [])

            for step in range(1, args.max_steps + 1):
                # Strict rule: Teacher is NEVER used past Phase 2!
                use_teacher = (phase <= 2)
                u_teacher = compute_teacher_trajectory_20d(obs[1], obs[2]) if use_teacher else zero_teacher

                if last_ckpt_mtime > 0.0 or not use_teacher:
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                        d_t = torch.from_numpy(obs[0]).unsqueeze(0).to(device, non_blocking=True)
                        l_t = torch.from_numpy(obs[1].astype(np.float32)).unsqueeze(0).to(device, non_blocking=True)
                        g_t = torch.from_numpy(obs[2].astype(np.float32)).unsqueeze(0).to(device, non_blocking=True)
                        t_t = torch.from_numpy(obs[3].astype(np.float32)).unsqueeze(0).to(device, non_blocking=True)
                        _, a_nn, _ = actor(d_t, l_t, g_t, tilt_input=t_t, goal_smoothing=0.0)
                        a_nn_np = a_nn.float().squeeze(0).cpu().numpy().astype(np.float32)
                    if phase == 1:
                        a_base = a_nn_np if (ep % 3 != 0) else (0.65 * a_nn_np + 0.35 * u_teacher[:6])
                    elif phase == 2:
                        a_base = a_nn_np if (ep % 5 != 0) else (0.80 * a_nn_np + 0.20 * u_teacher[:6])
                    else:
                        # Phases 3, 4, 5: 100% pure neural + Eq. 33 action noise (zero teacher!)
                        a_base = a_nn_np
                else:
                    a_base = u_teacher[:6]

                # Eq. 33 action-space Gaussian exploration noise
                eps = np.random.normal(0.0, worker_noise, size=6).astype(np.float32)
                eps[1::2] *= 0.62
                a_exec = np.clip(a_base + eps, -1.0, 1.0)
                a_exec[1::2] = np.clip(a_exec[1::2], -0.62, 0.62)

                next_obs, reward_vec, done, info = env.step(a_exec)

                depths.append(obs[0])
                lidars.append(obs[1].astype(np.float16))
                goals.append(obs[2])
                tilts.append(obs[3])
                actions.append(a_exec)
                teachers.append(u_teacher)
                rewards.append(reward_vec)
                next_depths.append(next_obs[0])
                next_lidars.append(next_obs[1].astype(np.float16))
                next_goals.append(next_obs[2])
                next_tilts.append(next_obs[3])
                dones.append(done)

                obs = next_obs
                if done:
                    break

            tmp_file = os.path.join(CHUNK_DIR, f".tmp_w{args.worker_id}_ep{ep}.npz")
            final_file = os.path.join(CHUNK_DIR, f"chunk_w{args.worker_id}_ep{ep}_{int(time.time()*1000)}.npz")
            np.savez(
                tmp_file,
                depth=np.asarray(depths, dtype=np.uint8),
                lidar=np.asarray(lidars, dtype=np.float16),
                goal=np.asarray(goals, dtype=np.float32),
                tilt=np.asarray(tilts, dtype=np.float32),
                action=np.asarray(actions, dtype=np.float32),
                teacher=np.asarray(teachers, dtype=np.float32),
                reward=np.asarray(rewards, dtype=np.float32),
                next_depth=np.asarray(next_depths, dtype=np.uint8),
                next_lidar=np.asarray(next_lidars, dtype=np.float16),
                next_goal=np.asarray(next_goals, dtype=np.float32),
                next_tilt=np.asarray(next_tilts, dtype=np.float32),
                done=np.asarray(dones, dtype=bool),
            )
            os.replace(tmp_file, final_file)

    except KeyboardInterrupt:
        pass
    finally:
        env.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
