#!/usr/bin/env python3
"""
Master RTX 3070 GPU Learner & Pure-Neural Worker (w0) — 3-Vector Decomposed TD3 (48-D Critic).

- 4x larger high-resolution 20m x 12m Perlin arena, 4 random quadrant start positions -> Goal (0, 0).
- Unchanged 88-token Actor (64 visual + 8 LADAR + 8 Goal + 8 cos^8-Tilt, tokens 65..88 discarded at Layer 2).
- 3-Head 48-D Twin Critics (Transformer Layer 2 FFN -> 3x64 -> three 5-layer MLPs -> 16 Goal + 16 Tilt + 16 Prox).
- Analytical 10-step jitter minimization loss (L_smooth) + 7-step lookahead (L_pred) + Teacher BC/DAgger.
- Strictly synchronized to simulation /clock; GPU updates run only between episodes while car is stopped.
"""

import argparse
import glob
import json
import os
import time
import numpy as np
import torch
import rclpy

from my_bot_rl.agent.replay_buffer import RingReplayBuffer
from my_bot_rl.agent.td3 import TD3Agent
from my_bot_rl.env.heuristic_teacher import compute_teacher_trajectory_20d
from my_bot_rl.env.nav_env import GazeboPerlinNavEnv
from my_bot_rl.paths import CKPT_DIR


DEFAULT_CKPT_DIR = CKPT_DIR
CHUNK_DIR = "/tmp/rl_shared_chunks"
PHASE_FILE = os.path.join(CHUNK_DIR, "curriculum_phase.txt")
MAX_CURRICULUM_PHASE = 5
PHASE_PROMOTE_WINDOW = 25
PHASE_PROMOTE_SR = 0.80


def write_curriculum_phase(phase: int) -> None:
    os.makedirs(CHUNK_DIR, exist_ok=True)
    tmp_path = PHASE_FILE + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as pf:
        pf.write(f"{int(phase)}\n")
    os.replace(tmp_path, PHASE_FILE)


def ingest_worker_chunks(replay: RingReplayBuffer) -> tuple[int, int]:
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
                actions = data["action"]
                teachers = data["teacher"]
                rewards = data["reward"]  # (T, 48)
                next_depths = data["next_depth"]
                next_lidars = data["next_lidar"]
                next_goals = data["next_goal"]
                next_tilts = data["next_tilt"]
                dones = data["done"]
                n = len(dones)
                for i in range(n):
                    replay.add(
                        depths[i],
                        lidars[i].astype(np.float32),
                        goals[i],
                        tilts[i].astype(np.float32),
                        actions[i],
                        rewards[i].astype(np.float32),
                        next_depths[i],
                        next_lidars[i].astype(np.float32),
                        next_goals[i],
                        next_tilts[i].astype(np.float32),
                        bool(dones[i]),
                        teacher_u20=teachers[i],
                    )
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
        agent.actor(
            batch["depth"][:16],
            batch["lidar"][:16],
            batch["goal"][:16],
            tilt_input=batch["tilt"][:16],
            save_attn=True,
        )
        attn = agent.actor.backbone.mha2.last_attn  # (B, 6, 64, 88)
        if attn is None:
            return {"visual_share": 1.0, "lidar_share": 0.0, "goal_share": 0.0, "tilt_share": 0.0}
        vis_share = float(attn[:, :, :, :64].sum(dim=-1).mean().item())
        lid_share = float(attn[:, :, :, 64:72].sum(dim=-1).mean().item())
        gol_share = float(attn[:, :, :, 72:80].sum(dim=-1).mean().item())
        tlt_share = float(attn[:, :, :, 80:88].sum(dim=-1).mean().item())
        return {
            "visual_share": vis_share,
            "lidar_share": lid_share,
            "goal_share": gol_share,
            "tilt_share": tlt_share,
        }


def main():
    parser = argparse.ArgumentParser(description="Master RTX 3070 3-Vector Decomposed TD3 Trainer")
    parser.add_argument("--warmup-episodes", type=int, default=10, help="Stage 1 Teacher warmup episodes")
    parser.add_argument("--bc-updates", type=int, default=600, help="Stage 1 BC + Lookahead + Jitter updates")
    parser.add_argument("--critic-warmup-updates", type=int, default=300, help="Critic-only calibration steps")
    parser.add_argument("--td3-episodes", type=int, default=5000, help="Max TD3 episodes")
    parser.add_argument("--batch-size", type=int, default=128, help="Mini-batch size on RTX 3070")
    parser.add_argument("--max-steps", type=int, default=140, help="Max 0.3s macro-steps per episode (42s sim)")
    parser.add_argument("--max-wall-sec", type=int, default=10650, help="Hard <3 hour wall-clock limit")
    parser.add_argument("--ckpt-dir", type=str, default=DEFAULT_CKPT_DIR)
    args, _ = parser.parse_known_args()

    os.environ["GZ_WORKER_ID"] = "0"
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
    # Fixed rotating pool of 4 high-res meshes per phase x 4 random quadrant starts (= 16 routes/phase) on w0
    # so w0's Gazebo MeshManager RAM stays low and zero-swap across all 5 phases.
    env = GazeboPerlinNavEnv(max_steps_per_ep=args.max_steps, pool_size=4)
    agent = TD3Agent(
        mlp_width=256,
        critic_width=256,
        shared_critic_backbone=True,
        lr_actor=1.0e-4,
        lambda_pred=0.02,
        lambda_smooth=0.04,
        lambda_sat=0.02,
        lidar_dropout_prob=0.20,
        device="cuda",
        use_amp=True,
    )
    replay = RingReplayBuffer(capacity=60_000, device="cuda")

    resumed_from_ckpt = False
    resumed_ep_offset = 0
    curriculum_phase = 1
    phase_recent_25 = []
    phase_ep_count = 0
    history = {
        "curriculum_phase": curriculum_phase,
        "phase_ep_count": 0,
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
            resumed_from_ckpt = True
            buf_loaded = replay.load(replay_dir)
            env.get_logger().info(
                f"Loaded checkpoint {ckpt_path} (it={load_info['total_it']}, opts={load_info['opts_loaded']}, "
                f"replay={buf_loaded:,} transitions) — ZERO warmup needed!"
            )
            if os.path.exists(report_path):
                with open(report_path, "r", encoding="utf-8") as rf:
                    prev_hist = json.load(rf)
                if isinstance(prev_hist, dict) and prev_hist.get("td3_episodes"):
                    history = prev_hist
                    resumed_ep_offset = int(prev_hist["td3_episodes"][-1].get("ep", len(prev_hist["td3_episodes"])))
                    curriculum_phase = max(1, min(MAX_CURRICULUM_PHASE, int(prev_hist.get("curriculum_phase", 1))))
                    phase_ep_count = int(prev_hist.get("phase_ep_count", 0))
                    phase_recent_25 = [int(x) for x in prev_hist.get("phase_recent_25", [])][-PHASE_PROMOTE_WINDOW:]
                    history.setdefault("phase_transitions", [])
                    env.get_logger().info(
                        f"Resuming seamlessly from Episode #{resumed_ep_offset} "
                        f"(Phase {curriculum_phase}/{MAX_CURRICULUM_PHASE}, phase_ep={phase_ep_count}, "
                        f"SR25 window={len(phase_recent_25)}/25)"
                    )
        except Exception as exc:
            env.get_logger().warn(f"Starting fresh randomized weights ({exc})")
    else:
        env.get_logger().info(
            "Initialized freshly randomized 88-token Actor & 3-Head 48-D Twin Critic weights "
            f"(Curriculum Phase {curriculum_phase}/{MAX_CURRICULUM_PHASE}, Episode 1)."
        )

    write_curriculum_phase(curriculum_phase)
    zero_teacher = np.zeros(20, dtype=np.float32)

    try:
        # ==================== STAGE 1: INITIAL SCRATCH WARMUP ONLY (SKIPPED ON PAUSE/RESUME!) ====================
        warmup_eps = args.warmup_episodes if (not resumed_from_ckpt and curriculum_phase <= 2) else 0
        for ep in range(1, warmup_eps + 1):
            if time.time() - t_start_wall > args.max_wall_sec:
                break
            max_h = float(np.random.uniform(0.08, 0.16))
            obs = env.reset(max_terrain_height=max_h, phase=curriculum_phase)
            ep_ret = 0.0
            t0 = time.time()

            for step in range(1, args.max_steps + 1):
                u_teacher = compute_teacher_trajectory_20d(obs[1], obs[2])
                noise_std = 0.0 if (ep % 3 == 1) else 0.12
                a_exec = np.clip(
                    u_teacher[:6] + np.random.normal(0.0, noise_std, size=6).astype(np.float32),
                    -0.95,
                    0.95,
                )
                a_exec[1::2] = np.clip(a_exec[1::2], -0.62, 0.62)

                next_obs, reward_vec, done, info = env.step(a_exec)
                replay.add(
                    obs[0], obs[1], obs[2], obs[3],
                    a_exec, reward_vec,
                    next_obs[0], next_obs[1], next_obs[2], next_obs[3],
                    done, teacher_u20=u_teacher,
                )
                obs = next_obs
                ep_ret += info["scalar_reward"]
                if done:
                    break

            env._publish_cmd_vel(0.0, 0.0)
            c_cnt, s_cnt = ingest_worker_chunks(replay)
            env.get_logger().info(
                f"[Stage 1 Warmup {ep}/{warmup_eps} | Phase {curriculum_phase}/5 | Start #{env.current_start_idx}] "
                f"steps={step} ({step*0.3:.1f}s sim, {time.time()-t0:.1f}s wall) ret={ep_ret:+.2f} "
                f"reason={info['reason']} dist={info['goal_dist']:.2f}m | "
                f"buf={replay.count_valid()} (+{s_cnt} from {c_cnt} w)"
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
            bs = min(args.batch_size, replay.count_valid())
            t_bc = time.time()
            l0 = agent.pretrain_bc_step(replay.sample(bs))
            l_end = l0
            for _ in range(args.bc_updates - 1):
                l_end = agent.pretrain_bc_step(replay.sample(bs))
            torch.cuda.synchronize()
            history["bc_initial_loss"] = l0
            history["bc_final_loss"] = l_end
            agent.save(ckpt_path)
            env.get_logger().info(
                f"[Stage 1 BC + Lookahead + Jitter Pretrain] {args.bc_updates} batch-{bs} updates in "
                f"{time.time()-t_bc:.2f}s: BC MSE {l0:.4f} -> {l_end:.4f}"
            )

        # Critic-only calibration warmup runs ONLY on a fresh scratch start (never on pause/resume!)
        if not resumed_from_ckpt and replay.count_valid() >= 128 and args.critic_warmup_updates > 0:
            bs = min(args.batch_size, replay.count_valid())
            t_cw = time.time()
            cw_m = {}
            for _ in range(args.critic_warmup_updates):
                cw_m = agent.update(replay.sample(bs), critic_only=True)
            torch.cuda.synchronize()
            env.get_logger().info(
                f"[Critic Calibration Warmup] {args.critic_warmup_updates} critic-only updates in "
                f"{time.time()-t_cw:.2f}s: L_Q={cw_m.get('critic_loss', 0.0):.4f} "
                f"Q(G={cw_m.get('q_goal_mean', 0.0):+.2f}, T={cw_m.get('q_tilt_mean', 0.0):+.2f}, "
                f"P={cw_m.get('q_prox_mean', 0.0):+.2f})"
            )

        # ==================== STAGE 2+: 5-PHASE AUTOMATIC CURRICULUM + 3-VECTOR TD3 ====================
        best_sr = -1.0
        recent_10 = []
        running_metrics = {
            "q1_mean": 0.0,
            "q_goal_mean": 0.0,
            "q_tilt_mean": 0.0,
            "q_prox_mean": 0.0,
            "critic_loss": 0.0,
            "l_pred": 0.0,
            "l_smooth": 0.0,
            "bc_loss": 0.0,
        }

        for ep_local in range(1, args.td3_episodes + 1):
            ep = resumed_ep_offset + ep_local
            elapsed_wall = time.time() - t_start_wall
            if elapsed_wall > args.max_wall_sec:
                env.get_logger().info("Reached wall-clock limit; finishing training cleanly.")
                break

            ep_phase = curriculum_phase
            phase_ep_count += 1
            max_h = float(np.random.uniform(0.10, 0.18))
            obs = env.reset(max_terrain_height=max_h, phase=ep_phase)
            ep_ret = 0.0
            t0 = time.time()

            for step in range(1, args.max_steps + 1):
                # 100% pure deterministic neural actor on w0 (zero teacher blending, zero noise)
                a_exec, a_pred, y_full = agent.select_action(
                    obs[0], obs[1], obs[2], tilt_xy=obs[3], expl_noise=0.0
                )
                # Strict rule: Teacher is NEVER used past Phase 2!
                u_teacher = (
                    compute_teacher_trajectory_20d(obs[1], obs[2])
                    if ep_phase <= 2
                    else zero_teacher
                )

                next_obs, reward_vec, done, info = env.step(a_exec)
                replay.add(
                    obs[0], obs[1], obs[2], obs[3],
                    a_exec, reward_vec,
                    next_obs[0], next_obs[1], next_obs[2], next_obs[3],
                    done, teacher_u20=u_teacher,
                )
                obs = next_obs
                ep_ret += info["scalar_reward"]
                if done:
                    break

            # STOP robot cleanly BEFORE running RTX 3070 GPU gradient updates!
            env._publish_cmd_vel(0.0, 0.0)
            rollout_wall_s = round(time.time() - t0, 2)

            c_cnt, s_cnt = ingest_worker_chunks(replay)

            # Tuned phase-gated DAgger schedule: Teacher strictly disabled (dagger_w = 0.0) past Phase 2!
            t_gpu = time.time()
            if ep_phase == 1:
                dagger_w = max(0.20, 0.60 * (1.0 - min(1.0, phase_ep_count / 120.0)))
            elif ep_phase == 2:
                dagger_w = max(0.02, 0.15 * (1.0 - min(1.0, phase_ep_count / 100.0)))
            else:
                dagger_w = 0.0

            if replay.count_valid() >= 512:
                bs = min(args.batch_size, replay.count_valid())
                burst_steps = min(96, max(32, ((step + s_cnt) // 4) * 2))
                # Zero critic-only warmup lockout when resuming from an existing checkpoint!
                critic_only = (not resumed_from_ckpt) and (replay.count_valid() < 3000)
                for _ in range(burst_steps):
                    m = agent.update(replay.sample(bs), dagger_weight=dagger_w, critic_only=critic_only)
                    running_metrics.update(m)
            gpu_wall_s = round(time.time() - t_gpu, 2)

            attn_info = compute_conditioning_attention_share(
                agent, replay.sample(min(16, replay.count_valid()))
            )

            is_succ = 1 if info["reason"] == "goal_reached" else 0
            sim_time_s = round(step * 0.3, 2)
            recent_10.append({
                "ep": ep,
                "phase": ep_phase,
                "start_idx": env.current_start_idx,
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
            phase_sr25 = sum(phase_recent_25) / float(len(phase_recent_25))

            sr = sum(r["success"] for r in recent_10) / float(len(recent_10))
            succ_times = [r["sim_time_s"] for r in recent_10 if r["success"] == 1]
            avg_all_sim_s = sum(r["sim_time_s"] for r in recent_10) / float(len(recent_10))
            avg_succ_sim_s = (sum(succ_times) / float(len(succ_times))) if succ_times else None

            # Save latest checkpoint + rolling 10-episode ring for instant rollbacks
            min_save_buf = 512 if resumed_from_ckpt else 3000
            if replay.count_valid() >= min_save_buf:
                agent.save(ckpt_path)
                if len(recent_10) >= 5 and sr >= best_sr:
                    best_sr = sr
                    agent.save(best_sr_path)
                if ep % 10 == 0:
                    ring_ckpt = os.path.join(ring_dir, f"ep_{ep:04d}.pt")
                    agent.save(ring_ckpt)
                    ring_files = sorted(glob.glob(os.path.join(ring_dir, "ep_*.pt")))
                    for old_f in ring_files[:-6]:
                        try:
                            os.remove(old_f)
                        except OSError:
                            pass
                if ep % 25 == 0:
                    replay.save(replay_dir)

            # Automatic seamless promotion to next phase when past-25 SR >= 80% (zero warmup!)
            promoted = False
            if (
                curriculum_phase < MAX_CURRICULUM_PHASE
                and len(phase_recent_25) >= PHASE_PROMOTE_WINDOW
                and phase_sr25 >= PHASE_PROMOTE_SR
            ):
                passed_ckpt = os.path.join(args.ckpt_dir, f"phase{curriculum_phase}_passed_80pct.pt")
                agent.save(passed_ckpt)
                history["phase_transitions"].append({
                    "from_phase": curriculum_phase,
                    "to_phase": curriculum_phase + 1,
                    "ep": ep,
                    "phase_ep_count": phase_ep_count,
                    "sr25_pct": round(phase_sr25 * 100.0, 1),
                    "elapsed_wall_sec": round(time.time() - t_start_wall, 1),
                    "checkpoint": passed_ckpt,
                })
                env.get_logger().info(
                    f"*** CURRICULUM PROMOTED: Phase {curriculum_phase} -> Phase {curriculum_phase + 1}/{MAX_CURRICULUM_PHASE} "
                    f"at Ep {ep} (SR25={phase_sr25*100:.1f}% >= 80%, saved {passed_ckpt}; seamless switch, no warmup!) ***"
                )
                curriculum_phase += 1
                history["curriculum_phase"] = curriculum_phase
                phase_recent_25.clear()
                phase_ep_count = 0
                best_sr = -1.0
                write_curriculum_phase(curriculum_phase)
                promoted = True

            status_payload = {
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "elapsed_wall_sec": round(time.time() - t_start_wall, 1),
                "td3_episode": ep,
                "curriculum_phase": curriculum_phase,
                "max_curriculum_phase": MAX_CURRICULUM_PHASE,
                "phase_ep_count": phase_ep_count,
                "phase_sr25_count": len(phase_recent_25),
                "phase_sr25_pct": round((sum(phase_recent_25) / float(len(phase_recent_25))) * 100.0, 1) if phase_recent_25 else 0.0,
                "teacher_enabled": bool(curriculum_phase <= 2),
                "buffer_transitions": replay.count_valid(),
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
                },
                "last_metrics": {
                    "q1_mean": round(float(running_metrics.get("q1_mean", 0.0)), 3),
                    "q_goal_mean": round(float(running_metrics.get("q_goal_mean", 0.0)), 3),
                    "q_tilt_mean": round(float(running_metrics.get("q_tilt_mean", 0.0)), 3),
                    "q_prox_mean": round(float(running_metrics.get("q_prox_mean", 0.0)), 3),
                    "critic_loss": round(float(running_metrics.get("critic_loss", 0.0)), 4),
                    "l_pred": round(float(running_metrics.get("l_pred", 0.0)), 4),
                    "l_smooth": round(float(running_metrics.get("l_smooth", 0.0)), 4),
                    "bc_loss": round(float(running_metrics.get("bc_loss", 0.0)), 4),
                },
            }
            with open("/tmp/training_status_8h.json", "w", encoding="utf-8") as sf:
                json.dump(status_payload, sf, indent=2)

            env.get_logger().info(
                f"[TD3 Ep {ep} | P{ep_phase}/5 | S#{env.current_start_idx} | "
                f"SR25={phase_sr25*100:.0f}%({PHASE_PROMOTE_WINDOW if promoted else len(phase_recent_25)}/25) | "
                f"SR10={sr*100:.0f}% | AvgDone={avg_succ_sim_s if avg_succ_sim_s is not None else -1:.1f}s] "
                f"steps={step} ({sim_time_s:.1f}s sim, {rollout_wall_s:.1f}s wall, {gpu_wall_s:.1f}s GPU) "
                f"ret={ep_ret:+.2f} reason={info['reason']} dist={info['goal_dist']:.2f}m | "
                f"buf={replay.count_valid()} (+{s_cnt} w) it={agent.total_it} dw={dagger_w:.2f} | "
                f"Q(G={running_metrics['q_goal_mean']:+.2f}, T={running_metrics['q_tilt_mean']:+.2f}, "
                f"P={running_metrics['q_prox_mean']:+.2f}) L_Q={running_metrics['critic_loss']:.3f} "
                f"L_pred={running_metrics['l_pred']:.4f} L_sm={running_metrics['l_smooth']:.4f} "
                f"L_BC={running_metrics['bc_loss']:.4f} | "
                f"Attn(V={attn_info['visual_share']*100:.0f}%, L={attn_info['lidar_share']*100:.0f}%, "
                f"G={attn_info['goal_share']*100:.0f}%, T={attn_info['tilt_share']*100:.0f}%)"
            )

            history["td3_episodes"].append({
                "ep": ep,
                "phase": ep_phase,
                "start_idx": env.current_start_idx,
                "steps": step,
                "sim_time_s": sim_time_s,
                "return": round(ep_ret, 3),
                "reason": info["reason"],
                "dist": round(float(info["goal_dist"]), 2),
                "sr10_pct": round(sr * 100.0, 1),
                "sr25_pct": round(phase_sr25 * 100.0, 1),
                "dagger_weight": round(dagger_w, 3),
                "grad_updates": agent.total_it,
            })
            if ep % 10 == 0 or promoted:
                history["curriculum_phase"] = curriculum_phase
                history["phase_ep_count"] = phase_ep_count
                history["phase_recent_25"] = list(phase_recent_25)
                with open(report_path, "w", encoding="utf-8") as rf:
                    json.dump(history, rf, indent=2)

    except KeyboardInterrupt:
        pass
    finally:
        if replay.count_valid() >= (512 if resumed_from_ckpt else 3000):
            agent.save(ckpt_path)
        if replay.count_valid() >= 512:
            saved_n = replay.save(replay_dir)
            env.get_logger().info(f"Persisted {saved_n:,} replay transitions to {replay_dir} for zero-warmup resume.")
        history["curriculum_phase"] = curriculum_phase
        history["phase_ep_count"] = phase_ep_count
        history["phase_recent_25"] = list(phase_recent_25)
        history["summary"] = {
            "total_wall_time_sec": round(time.time() - t_start_wall, 1),
            "total_episodes": len(history["td3_episodes"]),
            "total_replay_transitions": replay.count_valid(),
            "total_gradient_updates": agent.total_it,
        }
        with open(report_path, "w", encoding="utf-8") as rf:
            json.dump(history, rf, indent=2)
        env.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
