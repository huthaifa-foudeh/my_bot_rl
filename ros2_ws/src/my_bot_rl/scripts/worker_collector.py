#!/usr/bin/env python3
"""
Parallel Headless Gazebo Rollout Collector Worker (w1..wN) — ros2_gazebo_v2.4 (8-Phase Curriculum):
  - Phase 1: Exact v1 worker behavior (pure v1 Teacher before best_actor.pt exists; then 1-in-3
             0.65*Student + 0.35*v1_Teacher blend, + Eq. 33 noise).
  - Phase 2: Exact v1 worker behavior (1-in-5 0.80*Student + 0.20*v1_Teacher blend, + Eq. 33 noise).
  - Phase 3: Mostly v1 Teacher (1-in-4 0.75*Student + 0.25*v1_Teacher blend) + occasional v2 SLAM+A*
             Teacher demos (1-in-10 pure v2 demo with zero_teacher mask to avoid K-turn MSE averaging).
  - Phase 4: v1 Teacher OFF; 1-in-4 pure v2 SLAM+A* Teacher demo + 3-in-4 pure Student + noise.
  - Phase 5: v1 Teacher OFF; v2 SLAM+A* Teacher demo sampled at live tapered teacher_freq -> 0%.
  - Phases 6-8: 100% pure Student + Eq. 33 exploration noise (0% Teacher).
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
from my_bot_rl.env.heuristic_teacher import (
    PheromoneTeacher,
    WallEscapeReflexTeacher,
    compute_v1_teacher_trajectory_20d,
)
from my_bot_rl.env.nav_env import GazeboPerlinNavEnv
from my_bot_rl.terrain.perlin import MAX_CURRICULUM_PHASE
from my_bot_rl.paths import CKPT_DIR


CHUNK_DIR = "/tmp/rl_v2_shared_chunks"
PHASE_FILE = os.path.join(CHUNK_DIR, "curriculum_phase.txt")
TEACHER_FREQ_FILE = os.path.join(CHUNK_DIR, "teacher_freq.txt")
REFLEX_FILE = os.path.join(CHUNK_DIR, "wall_reflex_active.txt")
DEFAULT_CKPT = os.path.join(CKPT_DIR, "best_actor.pt")


def read_curriculum_phase() -> int:
    try:
        with open(PHASE_FILE, "r", encoding="utf-8") as pf:
            return max(1, min(MAX_CURRICULUM_PHASE, int(pf.read().strip())))
    except Exception:
        return 1


def read_teacher_freq(phase: int) -> float:
    if phase >= 6:
        return 0.0
    try:
        with open(TEACHER_FREQ_FILE, "r", encoding="utf-8") as tf:
            return float(np.clip(float(tf.read().strip()), 0.0, 0.50))
    except Exception:
        return 0.0


def read_wall_reflex_active(phase: int) -> bool:
    if phase != 3:
        return False
    try:
        with open(REFLEX_FILE, "r", encoding="utf-8") as rf:
            return rf.read().strip() == "1"
    except Exception:
        return False


def next_worker_global_ep(worker_id: int) -> int:
    """Persist monotonic per-worker episode index across 5-episode Gazebo recycles."""
    os.makedirs(CHUNK_DIR, exist_ok=True)
    path = os.path.join(CHUNK_DIR, f"worker_{worker_id}_ep_count.txt")
    val = 0
    try:
        with open(path, "r", encoding="utf-8") as f:
            val = int(f.read().strip())
    except Exception:
        val = 0
    val += 1
    tmp = path + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(f"{val}\n")
        os.replace(tmp, path)
    except OSError:
        pass
    return val


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker-id", type=int, default=1)
    parser.add_argument("--max-episodes", type=int, default=5)
    parser.add_argument("--max-steps", type=int, default=240)
    args, _ = parser.parse_known_args()

    os.environ["GZ_WORKER_ID"] = str(args.worker_id)
    os.makedirs(CHUNK_DIR, exist_ok=True)
    torch.set_num_threads(1)

    rclpy.init()
    env = GazeboPerlinNavEnv(max_steps_per_ep=args.max_steps)
    v2_teacher = PheromoneTeacher()
    wall_reflex = WallEscapeReflexTeacher(reverse_macro_steps=2)

    # Run batch-1 worker inference strictly on CPU (1 thread -> scales cleanly across 3 workers on 6 cores!)
    device = torch.device("cpu")
    use_amp = False
    actor = ActorNetwork(mlp_width=256).to(device)
    actor.eval()
    last_ckpt_mtime = 0.0
    env.get_logger().info(f"[Worker w{args.worker_id}] 96-Token Pre-LN Memory Actor device={device} (threads=1)")

    # Exploration noise per worker. The old table started at 0.06, so with 2 workers (w0 = learner, w1 = this) all
    # collected data came from an almost noise-free copy of the policy: MY_BOT_RL_WORKER_NOISE overrides.
    noise_table = [0.14, 0.20, 0.26, 0.32]
    worker_noise = float(os.environ.get("MY_BOT_RL_WORKER_NOISE", noise_table[(args.worker_id - 1) % len(noise_table)]))
    # Stuck rescue (phases >= 3, student episodes): after RESCUE_AFTER stalled steps in a row, the SLAM+A* teacher
    # drives for RESCUE_STEPS steps, so the buffer gets the escape the policy cannot find on its own (wall-pinned
    # freezes were the main failure at phase 5). MY_BOT_RL_RESCUE=0 turns it off.
    rescue_on = os.environ.get("MY_BOT_RL_RESCUE", "1") != "0"
    RESCUE_AFTER, RESCUE_STEPS = 6, 12
    zero_teacher = np.zeros(20, dtype=np.float32)

    try:
        for ep in range(1, args.max_episodes + 1):
            phase = read_curriculum_phase()
            t_freq = read_teacher_freq(phase)
            reflex_active = read_wall_reflex_active(phase)
            g_ep = next_worker_global_ep(args.worker_id)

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

            # Select exact per-phase rollout controller mode:
            #   "v1_pure"  : Stage 1 warmup before best_actor.pt exists
            #   "v1_blend" : Student + v1 Teacher blend (exact v1 P1/P2 + mostly-v1 P3)
            #   "v2_demo"  : Pure v2 SLAM+A* Teacher demo (occasional P3, P4, tapering P5; zero_teacher label!)
            #   "student"  : Pure RL Student + Eq. 33 exploration noise
            blend_alpha = 0.0
            if phase <= 2 and last_ckpt_mtime == 0.0:
                ep_mode = "v1_pure"
            elif phase == 1:
                if g_ep % 3 == 0:
                    ep_mode, blend_alpha = "v1_blend", 0.35  # exact v1: 0.65*Student + 0.35*v1_Teacher
                else:
                    ep_mode = "student"
            elif phase == 2:
                if g_ep % 5 == 0:
                    ep_mode, blend_alpha = "v1_blend", 0.20  # exact v1: 0.80*Student + 0.20*v1_Teacher
                else:
                    ep_mode = "student"
            elif phase == 3:
                ep_mode = "v2_demo" if (g_ep % 5 == 0) else "student"
            elif phase == 4:
                ep_mode = "v2_demo" if (g_ep % 5 == 0) else "student"
            elif phase == 5:
                ep_mode = "v2_demo" if (t_freq > 0.0 and np.random.random() < t_freq) else "student"
            else:
                ep_mode = "student"

            max_h = float(np.random.uniform(0.08, 0.18))
            obs = env.reset(max_terrain_height=max_h, phase=phase)
            v2_teacher.reset()
            wall_reflex.reset()
            with torch.no_grad():
                mem_curr = actor.init_memory(batch_size=1, device=device).float()

            (
                depths, lidars, goals, tilts, proprios, mems,
                actions, teachers, rewards,
                next_depths, next_lidars, next_goals, next_tilts, next_proprios, next_mems,
                dones,
            ) = ([], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [])

            use_rescue = rescue_on and ep_mode == "student" and phase >= 3
            stall_run, rescue_left, n_rescues = 0, 0, 0
            for step in range(1, env.active_max_steps + 1):
                with torch.no_grad():
                    mem_in_np = mem_curr.squeeze(0).cpu().numpy().astype(np.float16)
                    d_t = torch.from_numpy(obs[0]).unsqueeze(0).to(device)
                    l_t = torch.from_numpy(obs[1].astype(np.float32)).unsqueeze(0).to(device)
                    g_t = torch.from_numpy(obs[2].astype(np.float32)).unsqueeze(0).to(device)
                    t_t = torch.from_numpy(obs[3].astype(np.float32)).unsqueeze(0).to(device)
                    p_t = torch.from_numpy(obs[4].astype(np.float32)).unsqueeze(0).to(device)
                    _, a_nn, _, mem_out = actor(
                        d_t, l_t, g_t, tilt_input=t_t, proprio_input=p_t, mem_in=mem_curr, goal_smoothing=0.0
                    )
                    a_nn_np = a_nn.float().squeeze(0).cpu().numpy().astype(np.float32)
                    mem_curr = mem_out.float().detach()
                    mem_out_np = mem_curr.squeeze(0).cpu().numpy().astype(np.float16)

                # the teacher maps from LiDAR every step, so it must see the whole episode to rescue well
                u_v2 = (
                    v2_teacher.compute_trajectory_20d(
                        obs[1], obs[2], robot_x=env.robot_x, robot_y=env.robot_y, robot_yaw=env.robot_yaw
                    )
                    if (ep_mode == "v2_demo" or use_rescue)
                    else None
                )
                if use_rescue and rescue_left > 0:
                    rescue_left -= 1
                    u_teacher_label = zero_teacher
                    eps = np.random.normal(0.0, 0.03, size=6).astype(np.float32)
                    eps[1::2] *= 0.62
                    a_exec = np.clip(u_v2[:6] + eps, -0.98, 0.98)
                elif ep_mode == "v2_demo":
                    # Store zero_teacher so masked DAgger skips bimodal K-turns while Critic learns from +12 wins!
                    u_teacher_label = zero_teacher
                    eps = np.random.normal(0.0, 0.03, size=6).astype(np.float32)
                    eps[1::2] *= 0.62
                    a_exec = np.clip(u_v2[:6] + eps, -0.98, 0.98)
                else:
                    # Compute v1 Teacher label ONLY on Phases 1-2 (unimodal, exact v1); strictly zero on Phases 3-8!
                    u_v1 = compute_v1_teacher_trajectory_20d(obs[1], obs[2]) if phase <= 2 else zero_teacher
                    u_teacher_label = u_v1
                    if ep_mode == "v1_pure":
                        a_base = u_v1[:6]
                    elif ep_mode == "v1_blend":
                        a_base = (1.0 - blend_alpha) * a_nn_np + blend_alpha * u_v1[:6]
                    else:
                        a_base = a_nn_np
                    if reflex_active:
                        is_ref, u_ref = wall_reflex.maybe_override(obs[1], obs[4])
                        if is_ref:
                            a_base = u_ref[:6]
                            u_teacher_label = u_ref
                    eps = np.random.normal(0.0, worker_noise, size=6).astype(np.float32)
                    eps[1::2] *= 0.62
                    a_exec = np.clip(a_base + eps, -1.0, 1.0)
                a_exec[1::2] = np.clip(a_exec[1::2], -0.62, 0.62)

                next_obs, reward_vec, done, info = env.step(a_exec)
                if use_rescue:
                    stall_run = stall_run + 1 if info.get("is_stalled") else 0
                    if rescue_left == 0 and stall_run >= RESCUE_AFTER:
                        rescue_left, stall_run = RESCUE_STEPS, 0
                        n_rescues += 1

                depths.append(obs[0])
                lidars.append(obs[1].astype(np.float16))
                goals.append(obs[2])
                tilts.append(obs[3])
                proprios.append(obs[4])
                mems.append(mem_in_np)
                actions.append(a_exec)
                teachers.append(u_teacher_label)
                rewards.append(reward_vec)
                next_depths.append(next_obs[0])
                next_lidars.append(next_obs[1].astype(np.float16))
                next_goals.append(next_obs[2])
                next_tilts.append(next_obs[3])
                next_proprios.append(next_obs[4])
                next_mems.append(mem_out_np)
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
                proprio=np.asarray(proprios, dtype=np.float32),
                mem=np.asarray(mems, dtype=np.float16),
                action=np.asarray(actions, dtype=np.float32),
                teacher=np.asarray(teachers, dtype=np.float32),
                reward=np.asarray(rewards, dtype=np.float32),
                next_depth=np.asarray(next_depths, dtype=np.uint8),
                next_lidar=np.asarray(next_lidars, dtype=np.float16),
                next_goal=np.asarray(next_goals, dtype=np.float32),
                next_tilt=np.asarray(next_tilts, dtype=np.float32),
                next_proprio=np.asarray(next_proprios, dtype=np.float32),
                next_mem=np.asarray(next_mems, dtype=np.float16),
                done=np.asarray(dones, dtype=bool),
            )
            os.replace(tmp_file, final_file)
            env.get_logger().info(
                f"[Worker w{args.worker_id} Ep #{g_ep} | P{phase} | {ep_mode:8s}] "
                f"steps={step:3d} reason={info['reason']:12s} dist={info['goal_dist']:.2f}m"
                + (f" rescues={n_rescues}" if use_rescue else "")
            )

    except KeyboardInterrupt:
        pass
    finally:
        env.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
