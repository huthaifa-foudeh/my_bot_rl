#!/usr/bin/env python3
"""
Master RTX 3070 GPU Learner & Pure-Neural Worker (w0) — ros2_gazebo_v2.4 (8-Phase Curriculum):
  - Phases 1-2: Exact v1 20m x 12m smooth/wavy arches, exact v1 rewards, exact v1 Teacher BC/DAgger + blends.
  - Phase 3:    14m x 14m (6x6) wild Perlin maze (p_punch=0.35, half_w=0.58), fixed ~8m dist, facing goal;
                mostly v1 Teacher (light masked DAgger + blends) + occasional v2 SLAM+A* Teacher demos.
  - Phase 4:    14m x 14m (6x6) maze (p_punch=0.28, half_w=0.55), fixed ~8m dist, 35% facing away;
                v1 Teacher OFF (dagger_w=0.0), v2 SLAM+A* Teacher demos only.
  - Phase 5:    14m x 14m (6x6) maze (p_punch=0.22, half_w=0.52), 50% random dist, 50% facing away;
                v2 SLAM+A* Teacher smoothly tapers to 0% before Phase 5 promotion!
  - Phases 6-8: 14m x 14m (6x6) tightest mazes (p_punch=0.16->0.11->0.07), ALWAYS random pos & yaw,
                100% pure autonomous RL (0% Teacher).
"""

import argparse
import glob
import json
import os
import threading
import time
import numpy as np
import torch
import rclpy

from my_bot_rl.agent.replay_buffer import RingReplayBuffer
from my_bot_rl.agent.td3 import TD3Agent
from my_bot_rl.env.heuristic_teacher import WallEscapeReflexTeacher, compute_v1_teacher_trajectory_20d
from my_bot_rl.env.nav_env import GazeboPerlinNavEnv
from my_bot_rl.model.actor import ActorNetwork
from my_bot_rl.terrain.perlin import MAX_CURRICULUM_PHASE, phase_dead_end_prob
from my_bot_rl.paths import CKPT_DIR


DEFAULT_CKPT_DIR = CKPT_DIR
CHUNK_DIR = "/tmp/rl_v2_shared_chunks"
PHASE_FILE = os.path.join(CHUNK_DIR, "curriculum_phase.txt")
TEACHER_FREQ_FILE = os.path.join(CHUNK_DIR, "teacher_freq.txt")
REFLEX_FILE = os.path.join(CHUNK_DIR, "wall_reflex_active.txt")
STATUS_PATH = "/tmp/training_status_v2.json"
PHASE_PROMOTE_WINDOW = 100
PHASE_PROMOTE_SR = 0.50
PHASE3_REFLEX_OFF_SR = 0.60


def write_curriculum_phase(phase: int) -> None:
    os.makedirs(CHUNK_DIR, exist_ok=True)
    tmp_path = PHASE_FILE + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as pf:
        pf.write(f"{int(phase)}\n")
    os.replace(tmp_path, PHASE_FILE)


def write_teacher_freq(freq: float) -> None:
    os.makedirs(CHUNK_DIR, exist_ok=True)
    tmp_path = TEACHER_FREQ_FILE + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as tf:
        tf.write(f"{float(freq):.4f}\n")
    os.replace(tmp_path, TEACHER_FREQ_FILE)


def write_wall_reflex_active(active: bool) -> None:
    os.makedirs(CHUNK_DIR, exist_ok=True)
    tmp_path = REFLEX_FILE + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as rf:
        rf.write("1\n" if active else "0\n")
    os.replace(tmp_path, REFLEX_FILE)


def write_live_status(payload: dict) -> None:
    tmp_p = STATUS_PATH + ".tmp"
    try:
        with open(tmp_p, "w", encoding="utf-8") as sf:
            json.dump(payload, sf, indent=2)
        os.replace(tmp_p, STATUS_PATH)
    except OSError:
        pass


def ingest_worker_chunks(replay: RingReplayBuffer, replay_lock: threading.Lock = None) -> tuple[int, int]:
    if not os.path.exists(CHUNK_DIR):
        return 0, 0
    files = sorted(glob.glob(os.path.join(CHUNK_DIR, "chunk_w*.npz")))
    chunks_read = 0
    steps_added = 0
    for fpath in files:
        try:
            with np.load(fpath) as data:
                depths = data["depth"]
                lidars = data["lidar"]
                goals = data["goal"]
                tilts = data["tilt"]
                proprios = data["proprio"]
                mems = data["mem"]
                actions = data["action"]
                teachers = data["teacher"]
                rewards = data["reward"]
                next_depths = data["next_depth"]
                next_lidars = data["next_lidar"]
                next_goals = data["next_goal"]
                next_tilts = data["next_tilt"]
                next_proprios = data["next_proprio"]
                next_mems = data["next_mem"]
                dones = data["done"]
                n = len(dones)
                if replay_lock is not None:
                    replay_lock.acquire()
                try:
                    for i in range(n):
                        replay.add(
                            depths[i],
                            lidars[i].astype(np.float32),
                            goals[i],
                            tilts[i].astype(np.float32),
                            proprios[i].astype(np.float32),
                            mems[i],
                            actions[i],
                            rewards[i].astype(np.float32),
                            next_depths[i],
                            next_lidars[i].astype(np.float32),
                            next_goals[i],
                            next_tilts[i].astype(np.float32),
                            next_proprios[i].astype(np.float32),
                            next_mems[i],
                            bool(dones[i]),
                            teacher_u20=teachers[i],
                        )
                finally:
                    if replay_lock is not None:
                        replay_lock.release()
                chunks_read += 1
                steps_added += n
            os.remove(fpath)
        except Exception:
            try:
                os.remove(fpath)
            except OSError:
                pass
    return chunks_read, steps_added


def compute_conditioning_attention_share(agent: TD3Agent, batch: dict) -> dict:
    with torch.no_grad():
        n = min(16, batch["depth"].shape[0])
        agent.actor(
            batch["depth"][:n],
            batch["lidar"][:n],
            batch["goal"][:n],
            tilt_input=batch["tilt"][:n],
            proprio_input=batch["proprio"][:n],
            mem_in=batch["mem"][:n],
            save_attn=True,
        )
        attn = agent.actor.backbone.mha2.last_attn
        if attn is None:
            return {
                "visual_share": 1.0,
                "lidar_share": 0.0,
                "goal_share": 0.0,
                "tilt_share": 0.0,
                "actuator_share": 0.0,
                "memory_share": 0.0,
            }
        return {
            "visual_share": float(attn[:, :, :, :64].sum(dim=-1).mean().item()),
            "lidar_share": float(attn[:, :, :, 64:72].sum(dim=-1).mean().item()),
            "goal_share": float(attn[:, :, :, 72:80].sum(dim=-1).mean().item()),
            "tilt_share": float(attn[:, :, :, 80:88].sum(dim=-1).mean().item()),
            "actuator_share": float(attn[:, :, :, 88:92].sum(dim=-1).mean().item()),
            "memory_share": float(attn[:, :, :, 92:96].sum(dim=-1).mean().item()),
        }


def compute_phase_schedules(phase: int, phase_ep_count: int, phase_recent_25: list) -> tuple[float, float, str]:
    """
    Returns (dagger_w, worker_teacher_freq, teacher_label) for the active phase:
      - Phase 1: Exact v1 DAgger (0.60 -> 0.20) + 1-in-3 v1 worker blend (33.3%)
      - Phase 2: Exact v1 DAgger (0.15 -> 0.02) + 1-in-5 v1 worker blend (20.0%)
      - Phase 3: v1 & Reflex OFF (dagger_w=0.0, pure TD3+L_mem_aux), v2 SLAM+A* worker demos (20%, zero_teacher)
      - Phase 4: v1 OFF (dagger_w=0.0), v2 SLAM+A* worker demos (20%, zero_teacher)
      - Phase 5: v1 OFF (dagger_w=0.0), v2 SLAM+A* holds 30% while SR100 <= 40%, then tapers 30% -> 0% over 40%..48%
      - Phases 6-8: 100% pure autonomous RL (dagger_w=0.0, teacher_freq=0.0)
    """
    if phase == 1:
        dw = max(0.20, 0.60 * (1.0 - min(1.0, phase_ep_count / 120.0)))
        return dw, 0.333, "v1"
    if phase == 2:
        dw = max(0.02, 0.15 * (1.0 - min(1.0, phase_ep_count / 100.0)))
        return dw, 0.20, "v1"
    if phase == 3:
        return 0.0, 0.20, "v2"
    if phase == 4:
        return 0.0, 0.20, "v2"
    if phase == 5:
        sr_win = (sum(phase_recent_25) / float(len(phase_recent_25))) if phase_recent_25 else 0.0
        if len(phase_recent_25) < 40 or sr_win <= 0.40:
            tf = 0.30
        else:
            sr_factor = max(0.0, min(1.0, (0.48 - sr_win) / 0.08))
            tf = 0.30 * sr_factor
        if tf < 0.03:
            tf = 0.0
        return 0.0, tf, ("v2->0" if tf > 0.0 else "none")
    return 0.0, 0.0, "none"


def main():
    parser = argparse.ArgumentParser(description="Master RTX 3070 96-Token Memory TD3 Trainer (v2.4 — 8 Phases)")
    parser.add_argument("--warmup-episodes", type=int, default=10, help="Stage 1 v1-Teacher warmup episodes")
    parser.add_argument("--bc-updates", type=int, default=600, help="Stage 1 Burn-In + 1-step BPTT BC updates (v1 exact)")
    parser.add_argument("--critic-warmup-updates", type=int, default=300, help="Critic-only calibration steps (v1 exact)")
    parser.add_argument("--td3-episodes", type=int, default=50000, help="Max TD3 episodes")
    parser.add_argument("--seq-batch-size", type=int, default=32, help="R2D2 Burn-In(3)+4-step BPTT batch (4x32=128 Critic!)")
    parser.add_argument("--max-steps", type=int, default=240, help="Default max macro-steps (auto-set per phase: 140 P1-2, 240 P3-8)")
    parser.add_argument("--max-wall-sec", type=int, default=43050, help="Wall-clock limit in seconds")
    parser.add_argument("--stop-at-td3-ep", type=int, default=int(os.environ.get("RL_STOP_AT_TD3_EP", "0")), help="Optional absolute TD3 episode target to save & stop cleanly (0=disabled)")
    parser.add_argument("--ckpt-dir", type=str, default=DEFAULT_CKPT_DIR)
    args, _ = parser.parse_known_args()

    os.environ["GZ_WORKER_ID"] = "0"
    torch.set_num_threads(2)
    os.makedirs(args.ckpt_dir, exist_ok=True)
    os.makedirs(CHUNK_DIR, exist_ok=True)
    ckpt_path = os.path.join(args.ckpt_dir, "best_actor.pt")
    best_sr_path = os.path.join(args.ckpt_dir, "best_verified_actor.pt")
    report_path = os.path.join(args.ckpt_dir, "training_report.json")
    replay_dir = os.path.join(args.ckpt_dir, "replay_buffer")
    ring_dir = os.path.join(args.ckpt_dir, "recent_ring")
    os.makedirs(ring_dir, exist_ok=True)

    t_start_wall = time.time()
    rclpy.init()
    env = GazeboPerlinNavEnv(max_steps_per_ep=args.max_steps, pool_size=0)
    wall_reflex = WallEscapeReflexTeacher(reverse_macro_steps=2)
    # The critic used to be frozen (it was trained on Perlin terrain only). On box mazes and real maps its values are
    # off, and the actor plateaued at ~38% in phase 5, so the critic now trains by default and is calibrated on the
    # replay buffer after a resume (MY_BOT_RL_CRITIC_CALIB updates) before the actor follows it.
    train_critic = os.environ.get("MY_BOT_RL_TRAIN_CRITIC", "1") != "0"
    lr_actor = float(os.environ.get("MY_BOT_RL_LR_ACTOR", "4e-5"))
    lr_critic = float(os.environ.get("MY_BOT_RL_LR_CRITIC", "1e-4"))
    critic_calib_updates = int(os.environ.get("MY_BOT_RL_CRITIC_CALIB", "2000"))
    agent = TD3Agent(
        mlp_width=256,
        critic_width=256,
        shared_critic_backbone=True,
        lr_actor=lr_actor,
        lr_critic=lr_critic,
        mem_lr_mult=2.0,
        lambda_pred=0.02,
        lambda_smooth=0.04,
        lambda_sat=0.08,
        lambda_mem_aux=0.25,
        lambda_win_bc=0.25,
        freeze_critic=not train_critic,
        freeze_actor=False,
        sat_thresh=1.8,
        lidar_dropout_prob=0.0,
        device="cuda",
        use_amp=True,
    )
    replay = RingReplayBuffer(capacity=45_000, device="cuda")

    resumed_from_ckpt = False
    resumed_ep_offset = 0
    global_ep_counter = 0
    curriculum_phase = 1
    phase_recent_25 = []
    phase_ep_count = 0
    phase3_reflex_graduated = True
    history = {
        "curriculum_phase": curriculum_phase,
        "max_curriculum_phase": MAX_CURRICULUM_PHASE,
        "phase_ep_count": 0,
        "global_ep_counter": 0,
        "phase3_reflex_graduated": True,
        "phase_recent_25": [],
        "phase_transitions": [],
        "warmup_episodes": [],
        "bc_initial_loss": 0.0,
        "bc_final_loss": 0.0,
        "td3_episodes": [],
    }
    if os.path.exists(ckpt_path):
        try:
            load_info = agent.load(ckpt_path, load_optimizers=True)
            # Ensure configured fine-tuning LRs override any higher LR persisted in old optimizer state
            if len(agent.actor_opt.param_groups) >= 2:
                agent.actor_opt.param_groups[0]["lr"] = agent.lr_actor
                agent.actor_opt.param_groups[1]["lr"] = agent.lr_actor * agent.mem_lr_mult
            else:
                for pg in agent.actor_opt.param_groups:
                    pg["lr"] = agent.lr_actor
            for pg in agent.critic_opt.param_groups:
                pg["lr"] = agent.lr_critic
            resumed_from_ckpt = True
            buf_loaded = replay.load(replay_dir)
            env.get_logger().info(
                f"Loaded v2.4 checkpoint {ckpt_path} (it={load_info['total_it']}, opts={load_info['opts_loaded']}, "
                f"replay={buf_loaded:,} transitions) — ZERO warmup needed!"
            )
            if os.path.exists(report_path):
                with open(report_path, "r", encoding="utf-8") as rf:
                    prev_hist = json.load(rf)
                if isinstance(prev_hist, dict) and prev_hist.get("td3_episodes"):
                    history = prev_hist
                    resumed_ep_offset = int(prev_hist["td3_episodes"][-1].get("ep", len(prev_hist["td3_episodes"])))
                    global_ep_counter = int(
                        prev_hist.get("global_ep_counter", resumed_ep_offset + len(prev_hist.get("warmup_episodes", [])))
                    )
                    curriculum_phase = max(1, min(MAX_CURRICULUM_PHASE, int(prev_hist.get("curriculum_phase", 1))))
                    phase_ep_count = int(prev_hist.get("phase_ep_count", 0))
                    phase3_reflex_graduated = True
                    phase_recent_25 = [int(x) for x in prev_hist.get("phase_recent_25", [])][-PHASE_PROMOTE_WINDOW:]
                    history.setdefault("phase_transitions", [])
                    env.get_logger().info(
                        f"Resuming seamlessly from TD3 Ep #{resumed_ep_offset} (Global #{global_ep_counter}, "
                        f"Phase {curriculum_phase}/{MAX_CURRICULUM_PHASE}, Phase Ep #{phase_ep_count}, "
                        f"Student SR25={100.0*sum(phase_recent_25)/max(1,len(phase_recent_25)):.1f}%)"
                    )
        except Exception as exc:
            env.get_logger().warn(f"Starting fresh randomized 96-token weights ({exc})")
    else:
        env.get_logger().info(
            "Initialized freshly randomized 96-token Pre-LN Recurrent-Memory Actor & 3-Head 48-D Twin Critic "
            f"(8-Phase Curriculum: Phase {curriculum_phase}/{MAX_CURRICULUM_PHASE}, Episode 0 -> 1)."
        )

    write_curriculum_phase(curriculum_phase)
    _, init_tf, _ = compute_phase_schedules(curriculum_phase, phase_ep_count, phase_recent_25)
    write_teacher_freq(init_tf)
    write_wall_reflex_active((curriculum_phase == 3) and (not phase3_reflex_graduated))
    zero_teacher = np.zeros(20, dtype=np.float32)

    recent_10 = []
    if resumed_from_ckpt and history.get("td3_episodes"):
        for prev_e in history["td3_episodes"][-10:]:
            recent_10.append({
                "ep": int(prev_e.get("ep", 0)),
                "global_ep": int(prev_e.get("global_ep", 0)),
                "phase": int(prev_e.get("phase", curriculum_phase)),
                "phase_ep": int(prev_e.get("phase_ep", 0)),
                "start_idx": int(prev_e.get("start_idx", 0)),
                "num_dead_ends": int(prev_e.get("num_dead_ends", 0)),
                "success": 1 if prev_e.get("reason") == "goal_reached" else 0,
                "sim_time_s": float(prev_e.get("sim_time_s", 0.0)),
                "rollout_wall_s": 0.0,
                "steps": int(prev_e.get("steps", 0)),
                "dist": float(prev_e.get("dist", 0.0)),
                "reason": str(prev_e.get("reason", "timeout")),
            })
    running_metrics = {
        "actor_loss": 0.0,
        "q1_mean": 0.0,
        "q_goal_mean": 0.0,
        "q_tilt_mean": 0.0,
        "q_prox_mean": 0.0,
        "critic_loss": 0.0,
        "l_pred": 0.0,
        "l_smooth": 0.0,
        "l_sat": 0.0,
        "bc_loss": 0.0,
        "mem_aux_loss": 0.0,
    }
    attn_info = {
        "visual_share": 0.67,
        "lidar_share": 0.08,
        "goal_share": 0.08,
        "tilt_share": 0.08,
        "actuator_share": 0.04,
        "memory_share": 0.05,
    }

    def build_status(
        controller_mode: str,
        controller_detail: str,
        td3_ep: int,
        active_phase: int,
        active_phase_ep: int,
        dagger_w: float,
        teacher_freq: float,
    ) -> dict:
        sr = (sum(r["success"] for r in recent_10) / float(len(recent_10))) if recent_10 else 0.0
        succ_times = [r["sim_time_s"] for r in recent_10 if r["success"] == 1]
        avg_all_sim_s = (sum(r["sim_time_s"] for r in recent_10) / float(len(recent_10))) if recent_10 else 0.0
        avg_succ_sim_s = (sum(succ_times) / float(len(succ_times))) if succ_times else None
        sr25_pct = (sum(phase_recent_25) / float(len(phase_recent_25))) * 100.0 if phase_recent_25 else 0.0
        return {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "elapsed_wall_sec": round(time.time() - t_start_wall, 1),
            "controller_mode": controller_mode,
            "controller_detail": controller_detail,
            "global_episode": global_ep_counter,
            "td3_episode": td3_ep,
            "curriculum_phase": active_phase,
            "max_curriculum_phase": MAX_CURRICULUM_PHASE,
            "dead_end_prob_pct": int(round(phase_dead_end_prob(active_phase) * 100.0)),
            "current_has_dead_end": bool(env.current_has_dead_end),
            "current_num_dead_ends": int(env.current_num_dead_ends),
            "current_start_idx": int(env.current_start_idx),
            "goal_x": float(env.goal_x),
            "goal_y": float(env.goal_y),
            "phase_ep_count": active_phase_ep,
            "phase_sr25_count": len(phase_recent_25),
            "phase_sr25_pct": round(sr25_pct, 1),
            "phase_promote_window": PHASE_PROMOTE_WINDOW,
            "phase_promote_sr_pct": int(round(PHASE_PROMOTE_SR * 100.0)),
            "teacher_enabled": bool(teacher_freq > 0.0 or dagger_w > 0.0),
            "teacher_freq_pct": round(teacher_freq * 100.0, 1),
            "buffer_transitions": replay.count_valid(),
            "buffer_capacity": replay.capacity,
            "grad_updates": agent.total_it,
            "dagger_weight": round(dagger_w, 3),
            "last_10_count": len(recent_10),
            "last_10_success_rate_pct": round(sr * 100.0, 1),
            "last_10_avg_sim_time_all_s": round(avg_all_sim_s, 2),
            "last_10_avg_sim_time_completed_s": round(avg_succ_sim_s, 2) if avg_succ_sim_s is not None else None,
            "last_10_episodes": recent_10,
            "attention": {
                "visual_pct": round(attn_info["visual_share"] * 100.0, 1),
                "lidar_pct": round(attn_info["lidar_share"] * 100.0, 1),
                "goal_pct": round(attn_info["goal_share"] * 100.0, 1),
                "tilt_pct": round(attn_info["tilt_share"] * 100.0, 1),
                "actuator_pct": round(attn_info["actuator_share"] * 100.0, 1),
                "memory_pct": round(attn_info["memory_share"] * 100.0, 1),
            },
            "last_metrics": {
                "actor_loss": round(float(running_metrics.get("actor_loss", 0.0)), 4),
                "q1_mean": round(float(running_metrics.get("q1_mean", 0.0)), 3),
                "q_goal_mean": round(float(running_metrics.get("q_goal_mean", 0.0)), 3),
                "q_tilt_mean": round(float(running_metrics.get("q_tilt_mean", 0.0)), 3),
                "q_prox_mean": round(float(running_metrics.get("q_prox_mean", 0.0)), 3),
                "critic_loss": round(float(running_metrics.get("critic_loss", 0.0)), 4),
                "l_pred": round(float(running_metrics.get("l_pred", 0.0)), 4),
                "l_smooth": round(float(running_metrics.get("l_smooth", 0.0)), 4),
                "l_sat": round(float(running_metrics.get("l_sat", 0.0)), 4),
                "bc_loss": round(float(running_metrics.get("bc_loss", 0.0)), 4),
                "mem_aux_loss": round(float(running_metrics.get("mem_aux_loss", 0.0)), 4),
            },
        }

    try:
        # ==================== STAGE 1: EXACT v1 SCRATCH WARMUP (SKIPPED ON RESUME!) ====================
        warmup_eps = args.warmup_episodes if (not resumed_from_ckpt and curriculum_phase <= 2) else 0
        for ep in range(1, warmup_eps + 1):
            if time.time() - t_start_wall > args.max_wall_sec:
                break
            global_ep_counter += 1
            max_h = float(np.random.uniform(0.08, 0.16))
            obs = env.reset(max_terrain_height=max_h, phase=curriculum_phase)
            agent.reset_episode_memory()

            write_live_status(
                build_status(
                    controller_mode="TEACHER",
                    controller_detail="TEACHER (v1 Warmup)",
                    td3_ep=0,
                    active_phase=curriculum_phase,
                    active_phase_ep=ep,
                    dagger_w=1.0,
                    teacher_freq=1.0,
                )
            )

            ep_ret = 0.0
            t0 = time.time()
            for step in range(1, env.active_max_steps + 1):
                _, _, _, mem_in_np, mem_out_np = agent.select_action(
                    obs[0], obs[1], obs[2], tilt_xy=obs[3], proprio_vec=obs[4], expl_noise=0.0
                )
                u_teacher = compute_v1_teacher_trajectory_20d(obs[1], obs[2])
                noise_std = 0.0 if (ep % 3 == 1) else 0.12
                a_exec = np.clip(
                    u_teacher[:6] + np.random.normal(0.0, noise_std, size=6).astype(np.float32),
                    -0.95,
                    0.95,
                )
                a_exec[1::2] = np.clip(a_exec[1::2], -0.62, 0.62)

                next_obs, reward_vec, done, info = env.step(a_exec)
                replay.add(
                    obs[0], obs[1], obs[2], obs[3], obs[4], mem_in_np,
                    a_exec, reward_vec,
                    next_obs[0], next_obs[1], next_obs[2], next_obs[3], next_obs[4], mem_out_np,
                    done, teacher_u20=u_teacher,
                )
                obs = next_obs
                ep_ret += info["scalar_reward"]
                if done:
                    break

            env._publish_cmd_vel(0.0, 0.0)
            c_cnt, s_cnt = ingest_worker_chunks(replay)
            env.get_logger().info(
                f"[Stage 1 Warmup {ep}/{warmup_eps} | P{curriculum_phase}/{MAX_CURRICULUM_PHASE} | S#{env.current_start_idx}] "
                f"steps={step} ({step*0.3:.1f}s sim, {time.time()-t0:.1f}s wall) ret={ep_ret:+.2f} "
                f"reason={info['reason']} dist={info['goal_dist']:.2f}m | buf={replay.count_valid()} (+{s_cnt} from {c_cnt} w)"
            )
            history["warmup_episodes"].append({
                "ep": ep,
                "phase": curriculum_phase,
                "start_idx": env.current_start_idx,
                "steps": step,
                "return": round(ep_ret, 3),
                "reason": info["reason"],
                "dist": round(float(info["goal_dist"]), 2),
            })

        if not resumed_from_ckpt and replay.count_valid() >= 64 and args.bc_updates > 0 and curriculum_phase <= 2:
            bs_seq = min(args.seq_batch_size, replay.count_valid())
            t_bc = time.time()
            l0 = agent.pretrain_bc_step(replay.sample_seq4(bs_seq))
            l_end = l0
            for _ in range(args.bc_updates - 1):
                l_end = agent.pretrain_bc_step(replay.sample_seq4(bs_seq))
            torch.cuda.synchronize()
            history["bc_initial_loss"] = l0
            history["bc_final_loss"] = l_end
            agent.save(ckpt_path)
            env.get_logger().info(
                f"[Stage 1 Burn-In(4)+1-Step BPTT BC Pretrain] {args.bc_updates} batch-{bs_seq} updates in "
                f"{time.time()-t_bc:.2f}s: BC MSE {l0:.4f} -> {l_end:.4f}"
            )

        if not resumed_from_ckpt and replay.count_valid() >= 128 and args.critic_warmup_updates > 0:
            bs_seq = min(args.seq_batch_size, replay.count_valid())
            t_cw = time.time()
            cw_m = {}
            for _ in range(args.critic_warmup_updates):
                cw_m = agent.update(batch=None, seq4=replay.sample_seq4(bs_seq), critic_only=True)
            running_metrics.update(cw_m)
            torch.cuda.synchronize()
            agent.save(ckpt_path)
            env.get_logger().info(
                f"[Critic Calibration Warmup] {args.critic_warmup_updates} critic-only updates (2x{bs_seq}={2*bs_seq} trans) "
                f"in {time.time()-t_cw:.2f}s: L_Q={cw_m.get('critic_loss', 0.0):.4f} "
                f"Q(G={cw_m.get('q_goal_mean', 0.0):+.2f}, T={cw_m.get('q_tilt_mean', 0.0):+.2f}, "
                f"P={cw_m.get('q_prox_mean', 0.0):+.2f})"
            )

        # Resumed with a newly trainable critic: fit it to the current maps' replay data once, before the actor
        # starts following its gradients (history["critic_calibrated"] keeps later resumes from repeating it).
        if (
            resumed_from_ckpt and train_critic and critic_calib_updates > 0
            and not history.get("critic_calibrated") and replay.count_valid() >= 512
        ):
            bs_seq = min(args.seq_batch_size, replay.count_valid())
            t_cc = time.time()
            cc_m = {}
            for i in range(critic_calib_updates):
                cc_m = agent.update(batch=None, seq4=replay.sample_seq4(bs_seq), critic_only=True)
                if (i + 1) % 500 == 0:
                    env.get_logger().info(
                        f"[Critic Calibration on resume] {i + 1}/{critic_calib_updates} L_Q={cc_m.get('critic_loss', 0.0):.4f}"
                    )
            running_metrics.update(cc_m)
            torch.cuda.synchronize()
            history["critic_calibrated"] = True
            agent.save(ckpt_path)
            env.get_logger().info(
                f"[Critic Calibration on resume] {critic_calib_updates} critic-only updates on "
                f"{replay.count_valid():,d} transitions in {time.time()-t_cc:.1f}s: L_Q={cc_m.get('critic_loss', 0.0):.4f} "
                f"Q(G={cc_m.get('q_goal_mean', 0.0):+.2f}, T={cc_m.get('q_tilt_mean', 0.0):+.2f}, "
                f"P={cc_m.get('q_prox_mean', 0.0):+.2f})"
            )

        # ==================== STAGE 2+: 8-PHASE CURRICULUM + ASYNC RTX 3070 TD3 LEARNER ====================
        best_sr = -1.0

        # Dedicated CPU rollout mirror so w0 rolls out with ZERO CUDA contention while the RTX 3070
        # learner thread runs 4-step BPTT TD3 updates continuously in the background!
        rollout_actor = ActorNetwork(mlp_width=256).to("cpu").eval()
        rollout_actor.load_state_dict({k: v.detach().cpu() for k, v in agent.actor.state_dict().items()})
        replay_lock = threading.Lock()
        cuda_lock = threading.Lock()
        learner_event = threading.Event()
        stop_learner = threading.Event()
        actor_unfrozen = (replay.count_valid() >= 6000)
        if agent.freeze_actor:
            target_str = f"until TD3 Ep #{args.stop_at_td3_ep}" if args.stop_at_td3_ep > 0 else "(no episode cap)"
            env.get_logger().info(
                f"[Frozen Actor · Critic-Only Training] Actor & Actor Target FROZEN bit-for-bit; "
                f"training Twin Critics (lr={agent.lr_critic:.1e}) {target_str}."
            )
        elif agent.freeze_critic:
            env.get_logger().info(
                f"[Frozen Critic · Actor Training] Critic & Critic Target FROZEN bit-for-bit; "
                f"training Actor (lr={agent.lr_actor:.1e}, TD3+BC={agent.lambda_win_bc:.2f})."
            )
        if not actor_unfrozen:
            env.get_logger().info(
                f"[Buffer Fill Hold] Replay buffer has {replay.count_valid():,d} < 6,000 transitions — "
                f"collecting clean Phase data before starting updates."
            )
        learner_state = {
            "credit": 0,
            "dagger_w": 0.0,
            "critic_only": bool(agent.freeze_actor),
            "updates_done": 0,
        }
        state_lock = threading.Lock()

        def _async_learner_loop():
            nonlocal attn_info
            local_cnt = 0
            while not stop_learner.is_set():
                with state_lock:
                    cred = learner_state["credit"]
                    dw_cur = learner_state["dagger_w"]
                    co_cur = learner_state["critic_only"]
                if cred <= 0:
                    learner_event.wait(timeout=0.15)
                    learner_event.clear()
                    continue
                with replay_lock:
                    n_valid = replay.count_valid()
                    if n_valid < 512:
                        s_win = None
                    else:
                        bs_seq = min(args.seq_batch_size, n_valid)
                        s_win = replay.sample_seq4(bs_seq)
                if s_win is None:
                    time.sleep(0.05)
                    continue
                with cuda_lock:
                    m = agent.update(batch=None, seq4=s_win, dagger_weight=dw_cur, critic_only=co_cur)
                    running_metrics.update(m)
                    local_cnt += 1
                    if local_cnt % 16 == 0:
                        with replay_lock:
                            attn_batch = replay.sample(min(16, replay.count_valid()))
                        attn_info = compute_conditioning_attention_share(agent, attn_batch)
                with state_lock:
                    learner_state["credit"] = max(0, learner_state["credit"] - 1)
                    learner_state["updates_done"] += 1

        learner_thread = threading.Thread(target=_async_learner_loop, name="async_td3_learner", daemon=True)
        learner_thread.start()

        def _sync_rollout_actor():
            with cuda_lock:
                cpu_sd = {k: v.detach().cpu() for k, v in agent.actor.state_dict().items()}
            rollout_actor.load_state_dict(cpu_sd)

        def _rollout_select_action(d_u8, lid_256, goal_xy, tilt_xy, proprio_vec, mem_curr_cpu):
            with torch.no_grad():
                mem_in_np = mem_curr_cpu.squeeze(0).numpy().astype(np.float16)
                d_t = torch.from_numpy(d_u8).unsqueeze(0)
                l_t = torch.from_numpy(lid_256.astype(np.float32)).unsqueeze(0)
                g_t = torch.from_numpy(goal_xy.astype(np.float32)).unsqueeze(0)
                t_t = torch.from_numpy(tilt_xy.astype(np.float32)).unsqueeze(0)
                p_t = torch.from_numpy(proprio_vec.astype(np.float32)).unsqueeze(0)
                _, a_exec_t, _, mem_out_t = rollout_actor(
                    d_t, l_t, g_t, tilt_input=t_t, proprio_input=p_t, mem_in=mem_curr_cpu, goal_smoothing=0.0
                )
                a_exec_np = a_exec_t.float().squeeze(0).numpy().astype(np.float32)
                mem_next = mem_out_t.float().detach()
                mem_out_np = mem_next.squeeze(0).numpy().astype(np.float16)
            return a_exec_np, mem_in_np, mem_out_np, mem_next

        target_reached = False
        target_ep_done = resumed_ep_offset
        if args.stop_at_td3_ep > 0 and resumed_ep_offset >= args.stop_at_td3_ep:
            env.get_logger().info(
                f"*** Already at TD3 Ep #{resumed_ep_offset} >= target #{args.stop_at_td3_ep} — exiting cleanly. ***"
            )
            target_reached = True
        for ep_local in ([] if target_reached else range(1, args.td3_episodes + 1)):
            ep = resumed_ep_offset + ep_local
            elapsed_wall = time.time() - t_start_wall
            if elapsed_wall > args.max_wall_sec:
                env.get_logger().info("Reached wall-clock limit; finishing training cleanly.")
                break

            global_ep_counter += 1
            ep_phase = curriculum_phase
            phase_ep_count += 1

            dagger_w, teacher_freq, t_label = compute_phase_schedules(ep_phase, phase_ep_count, phase_recent_25)
            ep_reflex_active = False
            write_curriculum_phase(ep_phase)
            write_teacher_freq(teacher_freq)
            write_wall_reflex_active(False)

            max_h = float(np.random.uniform(0.10, 0.18))
            obs = env.reset(max_terrain_height=max_h, phase=ep_phase)
            _sync_rollout_actor()
            with torch.no_grad():
                mem_curr_cpu = rollout_actor.init_memory(batch_size=1, device=torch.device("cpu")).float()
            wall_reflex.reset()

            ctrl_mode = "STUDENT"
            reflex_tag = ""
            if agent.freeze_actor:
                target_tag = f" {ep}/{args.stop_at_td3_ep}" if args.stop_at_td3_ep > 0 else ""
                ctrl_detail = f"STUDENT (P{ep_phase}/{MAX_CURRICULUM_PHASE} · CRITIC-ONLY{target_tag})"
            else:
                ctrl_detail = f"STUDENT (P{ep_phase}/{MAX_CURRICULUM_PHASE} · T={t_label})"
            write_live_status(
                build_status(
                    controller_mode=ctrl_mode,
                    controller_detail=ctrl_detail,
                    td3_ep=ep,
                    active_phase=ep_phase,
                    active_phase_ep=phase_ep_count,
                    dagger_w=dagger_w,
                    teacher_freq=teacher_freq,
                )
            )

            ep_ret = 0.0
            t0 = time.time()
            for step in range(1, env.active_max_steps + 1):
                # Evolve Actor's 4 recurrent memory tokens on CPU while RTX 3070 trains concurrently!
                a_exec, mem_in_np, mem_out_np, mem_curr_cpu = _rollout_select_action(
                    obs[0], obs[1], obs[2], obs[3], obs[4], mem_curr_cpu
                )
                # v1 Teacher label stored ONLY on Phases 1-2; strictly zero_teacher on Phases 3-8!
                u_teacher = (
                    compute_v1_teacher_trajectory_20d(obs[1], obs[2])
                    if ep_phase <= 2
                    else zero_teacher
                )

                next_obs, reward_vec, done, info = env.step(a_exec)
                with replay_lock:
                    replay.add(
                        obs[0], obs[1], obs[2], obs[3], obs[4], mem_in_np,
                        a_exec, reward_vec,
                        next_obs[0], next_obs[1], next_obs[2], next_obs[3], next_obs[4], mem_out_np,
                        done, teacher_u20=u_teacher,
                    )
                obs = next_obs
                ep_ret += info["scalar_reward"]
                if done:
                    break

            env._publish_cmd_vel(0.0, 0.0)
            rollout_wall_s = round(time.time() - t0, 2)
            c_cnt, s_cnt = ingest_worker_chunks(replay, replay_lock=replay_lock)

            # Enqueue TD3 update credit for the async RTX 3070 learner thread (0.0s blocking wait!)
            t_gpu = time.time()
            with replay_lock:
                n_buf_now = replay.count_valid()
            if n_buf_now >= 6000:
                if not actor_unfrozen:
                    actor_unfrozen = True
                    env.get_logger().info(
                        f"*** Replay buffer ready (buf={n_buf_now:,d} >= 6,000) — starting gentle joint TD3+BC updates! ***"
                    )
                burst_steps = min(48, max(24, ((step + s_cnt) // 6) * 2))
                with state_lock:
                    learner_state["credit"] = min(144, learner_state["credit"] + burst_steps)
                    learner_state["dagger_w"] = dagger_w
                    learner_state["critic_only"] = bool(agent.freeze_actor)
                learner_event.set()
            gpu_wall_s = round(time.time() - t_gpu, 2)

            is_succ = 1 if info["reason"] == "goal_reached" else 0
            sim_time_s = round(step * 0.3, 2)

            recent_10.append({
                "ep": ep,
                "global_ep": global_ep_counter,
                "phase": ep_phase,
                "phase_ep": phase_ep_count,
                "start_idx": env.current_start_idx,
                "num_dead_ends": int(env.current_num_dead_ends),
                "success": is_succ,
                "sim_time_s": sim_time_s,
                "rollout_wall_s": rollout_wall_s,
                "steps": step,
                "dist": round(float(info["goal_dist"]), 2),
                "reason": info["reason"],
            })
            if len(recent_10) > 10:
                recent_10.pop(0)

            phase_recent_25.append(is_succ)
            if len(phase_recent_25) > PHASE_PROMOTE_WINDOW:
                phase_recent_25.pop(0)

            phase_sr25 = (sum(phase_recent_25) / float(len(phase_recent_25))) if phase_recent_25 else 0.0
            sr = (sum(r["success"] for r in recent_10) / float(len(recent_10))) if recent_10 else 0.0
            succ_times = [r["sim_time_s"] for r in recent_10 if r["success"] == 1]
            avg_succ_sim_s = (sum(succ_times) / float(len(succ_times))) if succ_times else None

            if actor_unfrozen and n_buf_now >= 6000:
                if ep % 10 == 0 or ep_local == args.td3_episodes:
                    with cuda_lock:
                        agent.save(ckpt_path)
                if len(recent_10) >= 5 and sr >= best_sr and (ep % 10 == 0):
                    best_sr = sr
                    with cuda_lock:
                        agent.save(best_sr_path)
                if ep % 10 == 0:
                    ring_ckpt = os.path.join(ring_dir, f"ep_{ep:04d}.pt")
                    with cuda_lock:
                        agent.save(ring_ckpt)
                    ring_files = sorted(glob.glob(os.path.join(ring_dir, "ep_*.pt")), key=os.path.getmtime)
                    for old_f in ring_files[:-8]:
                        try:
                            os.remove(old_f)
                        except OSError:
                            pass

            # 3rd Teacher Graduation Gate: turn Wall-Escape Reflex permanently OFF at SR25 >= 60% in Phase 3
            # and reset SR25 window so the pure Student must earn 80% SR25 solo before promoting to Phase 4!
            reflex_graduated_now = False
            if (
                curriculum_phase == 3
                and not phase3_reflex_graduated
                and len(phase_recent_25) >= PHASE_PROMOTE_WINDOW
                and phase_sr25 >= PHASE3_REFLEX_OFF_SR
            ):
                phase3_reflex_graduated = True
                history["phase3_reflex_graduated"] = True
                phase_recent_25.clear()
                best_sr = -1.0
                write_wall_reflex_active(False)
                reflex_graduated_now = True
                env.get_logger().info(
                    f"*** PHASE 3 WALL-ESCAPE REFLEX GRADUATED at Ep {ep} (SR25={phase_sr25*100:.1f}% >= 60%) — "
                    f"REFLEX PERMANENTLY OFF! Resetting SR25 window for pure-Student 80% promotion to Phase 4. ***"
                )

            # Promotion check: Phase 3 requires Reflex OFF; Phase 5 requires v2 Teacher tapered to 0.0%!
            teacher_gate_ok = (
                ((curriculum_phase != 3) or phase3_reflex_graduated)
                and ((curriculum_phase != 5) or (teacher_freq <= 0.0))
            )
            promoted = False
            if (
                curriculum_phase < MAX_CURRICULUM_PHASE
                and teacher_gate_ok
                and len(phase_recent_25) >= PHASE_PROMOTE_WINDOW
                and phase_sr25 >= PHASE_PROMOTE_SR
            ):
                passed_ckpt = os.path.join(
                    args.ckpt_dir,
                    f"phase{curriculum_phase}_passed_{int(round(PHASE_PROMOTE_SR * 100))}pct.pt",
                )
                with cuda_lock:
                    agent.save(passed_ckpt)
                history["phase_transitions"].append({
                    "from_phase": curriculum_phase,
                    "to_phase": curriculum_phase + 1,
                    "ep": ep,
                    "global_ep": global_ep_counter,
                    "phase_ep_count": phase_ep_count,
                    "sr_window": PHASE_PROMOTE_WINDOW,
                    "sr_target_pct": int(round(PHASE_PROMOTE_SR * 100)),
                    "sr25_pct": round(phase_sr25 * 100.0, 1),
                    "elapsed_wall_sec": round(time.time() - t_start_wall, 1),
                    "checkpoint": passed_ckpt,
                })
                env.get_logger().info(
                    f"*** CURRICULUM PROMOTED: Phase {curriculum_phase} -> Phase {curriculum_phase + 1}/{MAX_CURRICULUM_PHASE} "
                    f"at Ep {ep} (Student SR{PHASE_PROMOTE_WINDOW}={phase_sr25*100:.1f}% >= {PHASE_PROMOTE_SR*100:.0f}%, saved {passed_ckpt}) ***"
                )
                curriculum_phase += 1
                history["curriculum_phase"] = curriculum_phase
                phase_recent_25.clear()
                phase_ep_count = 0
                best_sr = -1.0
                write_curriculum_phase(curriculum_phase)
                _, next_tf, _ = compute_phase_schedules(curriculum_phase, phase_ep_count, phase_recent_25)
                write_teacher_freq(next_tf)
                write_wall_reflex_active((curriculum_phase == 3) and (not phase3_reflex_graduated))
                promoted = True
            else:
                _, next_tf, _ = compute_phase_schedules(curriculum_phase, phase_ep_count, phase_recent_25)
                write_teacher_freq(next_tf)
                write_wall_reflex_active((curriculum_phase == 3) and (not phase3_reflex_graduated))

            write_live_status(
                build_status(
                    controller_mode=ctrl_mode,
                    controller_detail=ctrl_detail,
                    td3_ep=ep,
                    active_phase=curriculum_phase,
                    active_phase_ep=phase_ep_count,
                    dagger_w=dagger_w,
                    teacher_freq=next_tf,
                )
            )

            env.get_logger().info(
                f"[TD3 Ep {ep} (Tot #{global_ep_counter}) | {ctrl_mode:7s}{reflex_tag} (T={t_label}:{teacher_freq*100:.0f}% Ref={wall_reflex.trigger_count}) | "
                f"P{ep_phase}/{MAX_CURRICULUM_PHASE} (PEp #{phase_ep_count}) | S#{env.current_start_idx} DE={env.current_num_dead_ends} | "
                f"SR{PHASE_PROMOTE_WINDOW}={phase_sr25*100:.0f}%({PHASE_PROMOTE_WINDOW if (promoted or reflex_graduated_now) else len(phase_recent_25)}/{PHASE_PROMOTE_WINDOW}) | "
                f"SR10={sr*100:.0f}% | AvgDone={avg_succ_sim_s if avg_succ_sim_s is not None else -1:.1f}s] "
                f"steps={step} ({sim_time_s:.1f}s sim, {rollout_wall_s:.1f}s wall, {gpu_wall_s:.1f}s GPU) "
                f"ret={ep_ret:+.2f} reason={info['reason']} dist={info['goal_dist']:.2f}m | "
                f"buf={replay.count_valid()} (+{s_cnt} w) it={agent.total_it} dw={dagger_w:.2f} | "
                f"Q(G={running_metrics['q_goal_mean']:+.2f}, T={running_metrics['q_tilt_mean']:+.2f}, "
                f"P={running_metrics['q_prox_mean']:+.2f}) L_Q={running_metrics['critic_loss']:.3f} "
                f"L_sm={running_metrics['l_smooth']:.4f} L_sat={running_metrics['l_sat']:.4f} "
                f"L_BC={running_metrics['bc_loss']:.4f} L_mem={running_metrics['mem_aux_loss']:.4f} | "
                f"Attn(V={attn_info['visual_share']*100:.0f}%, L={attn_info['lidar_share']*100:.0f}%, "
                f"G={attn_info['goal_share']*100:.0f}%, T={attn_info['tilt_share']*100:.0f}%, "
                f"Act={attn_info['actuator_share']*100:.0f}%, Mem={attn_info['memory_share']*100:.0f}%)"
            )

            history["td3_episodes"].append({
                "ep": ep,
                "global_ep": global_ep_counter,
                "controller": ctrl_mode,
                "teacher_mode": t_label,
                "teacher_freq_pct": round(teacher_freq * 100.0, 1),
                "reflex_active": bool(ep_reflex_active),
                "reflex_triggers": int(wall_reflex.trigger_count),
                "phase": ep_phase,
                "phase_ep": phase_ep_count,
                "start_idx": env.current_start_idx,
                "num_dead_ends": int(env.current_num_dead_ends),
                "steps": step,
                "sim_time_s": sim_time_s,
                "return": round(ep_ret, 3),
                "reason": info["reason"],
                "dist": round(float(info["goal_dist"]), 2),
                "sr10_pct": round(sr * 100.0, 1),
                "sr25_pct": round(phase_sr25 * 100.0, 1),
                "dagger_weight": round(dagger_w, 3),
                "grad_updates": agent.total_it,
                "q1_mean": round(float(running_metrics.get("q1_mean", 0.0)), 3),
                "q_goal_mean": round(float(running_metrics.get("q_goal_mean", 0.0)), 3),
                "q_tilt_mean": round(float(running_metrics.get("q_tilt_mean", 0.0)), 3),
                "q_prox_mean": round(float(running_metrics.get("q_prox_mean", 0.0)), 3),
                "critic_loss": round(float(running_metrics.get("critic_loss", 0.0)), 4),
                "actor_loss": round(float(running_metrics.get("actor_loss", 0.0)), 4),
                "bc_loss": round(float(running_metrics.get("bc_loss", 0.0)), 4),
                "mem_aux_loss": round(float(running_metrics.get("mem_aux_loss", 0.0)), 4),
                "l_pred": round(float(running_metrics.get("l_pred", 0.0)), 4),
                "l_smooth": round(float(running_metrics.get("l_smooth", 0.0)), 4),
                "l_sat": round(float(running_metrics.get("l_sat", 0.0)), 4),
                "attn_vis": round(attn_info["visual_share"] * 100.0, 1),
                "attn_lid": round(attn_info["lidar_share"] * 100.0, 1),
                "attn_gol": round(attn_info["goal_share"] * 100.0, 1),
                "attn_tlt": round(attn_info["tilt_share"] * 100.0, 1),
                "attn_act": round(attn_info["actuator_share"] * 100.0, 1),
                "attn_mem": round(attn_info["memory_share"] * 100.0, 1),
            })
            if ep % 10 == 0 or promoted or reflex_graduated_now or (args.stop_at_td3_ep > 0 and ep >= args.stop_at_td3_ep):
                history["curriculum_phase"] = curriculum_phase
                history["max_curriculum_phase"] = MAX_CURRICULUM_PHASE
                history["phase_ep_count"] = phase_ep_count
                history["phase3_reflex_graduated"] = phase3_reflex_graduated
                history["global_ep_counter"] = global_ep_counter
                history["phase_recent_25"] = list(phase_recent_25)
                with open(report_path, "w", encoding="utf-8") as rf:
                    json.dump(history, rf, indent=2)

            if args.stop_at_td3_ep > 0 and ep >= args.stop_at_td3_ep:
                target_reached = True
                target_ep_done = ep
                env.get_logger().info(
                    f"*** Target TD3 Ep #{args.stop_at_td3_ep} reached! "
                    f"Finishing Critic-only phase and saving final checkpoint cleanly. ***"
                )
                break

    except KeyboardInterrupt:
        pass
    finally:
        if "stop_learner" in locals():
            stop_learner.set()
            learner_event.set()
            learner_thread.join(timeout=15.0)
        if replay.count_valid() >= (512 if resumed_from_ckpt else 2500):
            agent.save(ckpt_path)
        if replay.count_valid() >= 512:
            saved_n = replay.save(replay_dir)
            env.get_logger().info(f"Persisted {saved_n:,} replay transitions to {replay_dir}.")
        history["curriculum_phase"] = curriculum_phase
        history["max_curriculum_phase"] = MAX_CURRICULUM_PHASE
        history["phase_ep_count"] = phase_ep_count
        history["phase3_reflex_graduated"] = phase3_reflex_graduated
        history["global_ep_counter"] = global_ep_counter
        history["phase_recent_25"] = list(phase_recent_25)
        history["summary"] = {
            "total_wall_time_sec": round(time.time() - t_start_wall, 1),
            "total_episodes": len(history["td3_episodes"]),
            "global_episodes_including_warmup": global_ep_counter,
            "total_replay_transitions": replay.count_valid(),
            "total_gradient_updates": agent.total_it,
        }
        with open(report_path, "w", encoding="utf-8") as rf:
            json.dump(history, rf, indent=2)
        if locals().get("target_reached", False):
            done_ep = locals().get("target_ep_done", resumed_ep_offset)
            final_ckpt = os.path.join(args.ckpt_dir, f"phase8_critic_trained_200ep_ep{done_ep}.pt")
            final_rep = os.path.join(args.ckpt_dir, f"phase8_critic_trained_200ep_ep{done_ep}_report.json")
            agent.save(final_ckpt)
            with open(final_rep, "w", encoding="utf-8") as rf:
                json.dump(history, rf, indent=2)
            with open("/tmp/rl_v2_target_reached", "w", encoding="utf-8") as tf:
                tf.write(f"ep={done_ep}\nit={agent.total_it}\nckpt={final_ckpt}\n")
            env.get_logger().info(
                f"*** Saved Critic-trained checkpoint to {final_ckpt} and signaled clean stop! ***"
            )
        try:
            env._prefetch_pool.shutdown(wait=False)
        except Exception:
            pass
        env.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
