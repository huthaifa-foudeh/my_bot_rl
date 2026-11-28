#!/usr/bin/env python3
"""
Evaluate one condition (baseline | teacher | zero_camera | zero_lidar | zero_tilt)
across the 25 unseen terrains in /tmp/ablation_meshes/manifest.json with frozen weights.
"""

import argparse
import json
import math
import os
import time
import numpy as np
import torch
import rclpy

from my_bot_rl.model.actor import ActorNetwork
from my_bot_rl.model.transformer import load_compatible_state_dict
from my_bot_rl.env.heuristic_teacher import compute_teacher_trajectory_20d
from my_bot_rl.env.nav_env import (
    COURSE_MODEL_NAME,
    GazeboPerlinNavEnv,
    ROBOT_NAME,
    START_Z,
    WORLD_NAME,
    run_gz_service,
)
from my_bot_rl.env.reward import GOAL_X, GOAL_Y
from my_bot_rl.paths import CKPT_DIR


DEFAULT_CKPT = os.path.join(CKPT_DIR, "best_actor.pt")
MANIFEST_PATH = "/tmp/ablation_meshes/manifest.json"
RESULTS_DIR = "/tmp/ablation_results"


def reset_to_manifest_entry(env: GazeboPerlinNavEnv, entry: dict, is_first: bool):
    env.wait_until_ready()

    for _ in range(4):
        env._publish_cmd_vel(0.0, 0.0)
        env._spin_for_sim_dt(0.04, max_wall_sec=0.5)

    if not is_first:
        run_gz_service(
            f"/world/{WORLD_NAME}/remove",
            "gz.msgs.Entity",
            "gz.msgs.Boolean",
            f'name: "{COURSE_MODEL_NAME}" type: MODEL',
        )
        env._spin_for_sim_dt(0.10, max_wall_sec=0.5)

    run_gz_service(
        f"/world/{WORLD_NAME}/create",
        "gz.msgs.EntityFactory",
        "gz.msgs.Boolean",
        f'sdf_filename: "{entry["sdf_path"]}"',
    )

    sx, sy, syaw = entry["start_x"], entry["start_y"], entry["start_yaw"]
    qz = math.sin(0.5 * syaw)
    qw = math.cos(0.5 * syaw)
    req = (
        f'name: "{ROBOT_NAME}" '
        f'position {{ x: {sx:.4f} y: {sy:.4f} z: {START_Z} }} '
        f'orientation {{ x: 0.0 y: 0.0 z: {qz:.6f} w: {qw:.6f} }}'
    )
    for _ in range(2):
        run_gz_service(f"/world/{WORLD_NAME}/set_pose", "gz.msgs.Pose", "gz.msgs.Boolean", req)
        env._publish_cmd_vel(0.0, 0.0)
        env._spin_for_sim_dt(0.15, max_wall_sec=1.0)

    s0, d0 = env.scan_seq, env.depth_seq
    t_w = time.time()
    while rclpy.ok() and (env.scan_seq <= s0 or env.depth_seq <= d0) and (time.time() - t_w < 2.0):
        rclpy.spin_once(env, timeout_sec=0.01)

    env.step_idx = 0
    env.prev_goal_dist = float(math.hypot(GOAL_X - env.robot_x, GOAL_Y - env.robot_y))
    env.prev_cos_tilt = env._get_cos_tilt()
    return env._get_obs()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--condition",
        required=True,
        choices=["baseline", "teacher", "zero_camera", "zero_lidar", "zero_tilt"],
    )
    parser.add_argument("--ckpt", default=DEFAULT_CKPT)
    parser.add_argument("--max-steps", type=int, default=120)
    args, _ = parser.parse_known_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(MANIFEST_PATH, "r", encoding="utf-8") as mf:
        manifest = json.load(mf)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    actor = None
    if args.condition != "teacher":
        actor = ActorNetwork(mlp_width=256).to(device)
        ckpt = torch.load(args.ckpt, map_location=device, weights_only=True)
        state = ckpt["actor"] if "actor" in ckpt else ckpt
        load_compatible_state_dict(actor, state)
        actor.eval()
        for p in actor.parameters():
            p.requires_grad_(False)

    rclpy.init()
    env = GazeboPerlinNavEnv(max_steps_per_ep=args.max_steps)

    episodes = []
    t_all = time.time()
    try:
        for idx, entry in enumerate(manifest):
            obs = reset_to_manifest_entry(env, entry, is_first=(idx == 0))
            t0 = time.time()

            for step in range(1, args.max_steps + 1):
                if args.condition == "teacher":
                    a_exec = compute_teacher_trajectory_20d(obs[1], obs[2])[:6]
                else:
                    depth_in = obs[0]
                    lidar_in = obs[1]
                    goal_in = obs[2]
                    tilt_in = obs[3]

                    if args.condition == "zero_camera":
                        depth_in = np.zeros_like(depth_in)
                    elif args.condition == "zero_lidar":
                        # exp(-0.5 * 1e6) == 0.0 -> zeroed LADAR proximity vector (not 0m wall-contact)
                        lidar_in = np.full_like(lidar_in, 1e6, dtype=np.float32)
                    elif args.condition == "zero_tilt":
                        # Zeroed tilt sensor reading -> featureless flat-ground tilt Gaussian
                        tilt_in = np.zeros_like(tilt_in)

                    with torch.no_grad():
                        d_t = torch.from_numpy(depth_in).unsqueeze(0).to(device)
                        l_t = torch.from_numpy(lidar_in.astype(np.float32)).unsqueeze(0).to(device)
                        g_t = torch.from_numpy(goal_in.astype(np.float32)).unsqueeze(0).to(device)
                        t_t = torch.from_numpy(tilt_in.astype(np.float32)).unsqueeze(0).to(device)
                        _, a_t, _ = actor(d_t, l_t, g_t, tilt_input=t_t, goal_smoothing=0.0)
                        a_exec = a_t.squeeze(0).cpu().numpy().astype(np.float32)

                obs, _, done, info = env.step(a_exec)
                if done:
                    break

            env._publish_cmd_vel(0.0, 0.0)
            is_win = 1 if info["reason"] == "goal_reached" else 0
            rec = {
                "ep": entry["ep"],
                "seed": entry["seed"],
                "start_idx": entry["start_idx"],
                "success": is_win,
                "reason": info["reason"],
                "steps": step,
                "sim_time_s": round(step * 0.3, 2),
                "wall_time_s": round(time.time() - t0, 2),
                "final_dist_m": round(float(info["goal_dist"]), 2),
            }
            episodes.append(rec)
            wins_so_far = sum(e["success"] for e in episodes)
            print(
                f"[{args.condition:11s}] Ep {entry['ep']:02d}/25 (seed={entry['seed']} S#{entry['start_idx']}) "
                f"-> {info['reason']:12s} t={rec['sim_time_s']:4.1f}s dist={rec['final_dist_m']:4.2f}m | "
                f"SR={100.0*wins_so_far/len(episodes):5.1f}% ({wins_so_far}/{len(episodes)})",
                flush=True,
            )
    finally:
        env._publish_cmd_vel(0.0, 0.0)
        env.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

    wins = [e for e in episodes if e["success"] == 1]
    rollovers = sum(1 for e in episodes if e["reason"] == "rollover")
    timeouts = sum(1 for e in episodes if e["reason"] == "timeout")
    summary = {
        "condition": args.condition,
        "num_episodes": len(episodes),
        "wins": len(wins),
        "success_rate_pct": round(100.0 * len(wins) / max(1, len(episodes)), 1),
        "rollovers": rollovers,
        "timeouts": timeouts,
        "avg_sim_time_completed_s": round(sum(e["sim_time_s"] for e in wins) / len(wins), 2) if wins else None,
        "avg_sim_time_all_s": round(sum(e["sim_time_s"] for e in episodes) / max(1, len(episodes)), 2),
        "avg_final_dist_m": round(sum(e["final_dist_m"] for e in episodes) / max(1, len(episodes)), 2),
        "total_wall_s": round(time.time() - t_all, 1),
        "episodes": episodes,
    }
    out_path = os.path.join(RESULTS_DIR, f"{args.condition}.json")
    with open(out_path, "w", encoding="utf-8") as of:
        json.dump(summary, of, indent=2)
    print(f"=== [{args.condition}] DONE: SR={summary['success_rate_pct']}% ({summary['wins']}/25), avg_done={summary['avg_sim_time_completed_s']}s, rollovers={rollovers} ===", flush=True)


if __name__ == "__main__":
    main()
