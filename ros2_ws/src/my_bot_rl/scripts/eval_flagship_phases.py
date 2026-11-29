#!/usr/bin/env python3
"""
5-Phase Curriculum Benchmark Evaluator for 96-Token Memory Actor Policy (ros2_gazebo_v2).
"""

import argparse
import json
import math
import os
import statistics
import time
import numpy as np
import torch

import rclpy
from std_msgs.msg import Int32

from my_bot_rl.env.nav_env import GazeboPerlinNavEnv
from my_bot_rl.model.actor import ActorNetwork
from my_bot_rl.model.transformer import load_compatible_state_dict
from my_bot_rl.paths import CKPT_DIR


DEFAULT_FLAGSHIP_CKPT = (
    os.path.join(CKPT_DIR, "best_actor.pt")
)
LIVE_META_PATH = "/tmp/flagship_eval_v2_live.json"
DEFAULT_REPORT_PATH = "/tmp/flagship_eval_v2_5phases_report.json"


def _write_json_atomic(path: str, payload: dict):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, path)


def main():
    parser = argparse.ArgumentParser(description="5-Phase 96-Token Memory Benchmark Evaluator (v2)")
    parser.add_argument("--ckpt", type=str, default=DEFAULT_FLAGSHIP_CKPT)
    parser.add_argument("--trials-per-phase", type=int, default=5)
    parser.add_argument("--max-steps", type=int, default=220)
    parser.add_argument("--report-path", type=str, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--pause-between-sec", type=float, default=1.0)
    args = parser.parse_args()

    torch.set_num_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    actor = ActorNetwork(mlp_width=256).to(device)
    actor.eval()
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    state = ckpt["actor"] if "actor" in ckpt else ckpt
    info_load = load_compatible_state_dict(actor, state)
    total_it = int(ckpt.get("total_it", -1)) if isinstance(ckpt, dict) else -1

    rclpy.init()
    env = GazeboPerlinNavEnv(max_steps_per_ep=args.max_steps, pool_size=0)
    ep_pub = env.create_publisher(Int32, "/course/episode_id", 10)

    env.get_logger().info(
        f"Loaded v2 96-Token Actor from {args.ckpt} on {device} "
        f"(loaded={info_load['loaded']}, partial={info_load['partial']}, total_it={total_it})"
    )

    results = []
    t_bench_start = time.time()
    global_ep = 0
    ckpt_name = os.path.basename(args.ckpt)

    try:
        env.wait_until_ready()
        time.sleep(1.5)

        for phase in range(1, 6):
            for trial in range(1, args.trials_per_phase + 1):
                global_ep += 1
                max_h = float(np.random.uniform(0.08, 0.16))
                obs = env.reset(max_terrain_height=max_h, phase=phase)
                with torch.no_grad():
                    mem_curr = actor.init_memory(batch_size=1, device=device).float()

                ep_msg = Int32()
                ep_msg.data = global_ep
                ep_pub.publish(ep_msg)

                _write_json_atomic(
                    LIVE_META_PATH,
                    {
                        "phase": phase,
                        "trial": trial,
                        "trials_per_phase": args.trials_per_phase,
                        "global_ep": global_ep,
                        "start_idx": int(env.current_start_idx),
                        "has_dead_end": bool(env.current_has_dead_end),
                        "ckpt_name": ckpt_name,
                        "status": "running",
                        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                    },
                )

                ep_ret = 0.0
                min_dist = float(env.prev_goal_dist)
                max_tilt_deg = 0.0
                min_lidar = 12.0
                rev_steps = 0
                attn_m = []

                t_ep_wall0 = time.time()
                t_ep_sim0 = float(env.sim_time)
                last_info = {"reason": "timeout", "goal_dist": env.prev_goal_dist}
                steps_taken = 0

                for step in range(1, args.max_steps + 1):
                    steps_taken = step
                    depth_u8, lidar_256, goal_xy, tilt_xy, proprio_vec = obs
                    with torch.no_grad():
                        d_t = torch.from_numpy(depth_u8).unsqueeze(0).to(device)
                        l_t = torch.from_numpy(lidar_256).unsqueeze(0).to(device)
                        g_t = torch.from_numpy(goal_xy).unsqueeze(0).to(device)
                        t_t = torch.from_numpy(tilt_xy).unsqueeze(0).to(device)
                        p_t = torch.from_numpy(proprio_vec).unsqueeze(0).to(device)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False))):
                            _, a_exec_t, _, mem_out = actor(
                                d_t, l_t, g_t, tilt_input=t_t, proprio_input=p_t, mem_in=mem_curr, save_attn=True
                            )
                        mem_curr = mem_out.float().detach()
                        a_exec = a_exec_t.float().squeeze(0).cpu().numpy()

                        attn = actor.backbone.mha2.last_attn
                        if attn is not None:
                            attn_m.append(float(attn[:, :, :, 92:96].sum(dim=-1).mean().item()) * 100.0)

                    if float(a_exec[0]) < 0.0:
                        rev_steps += 1

                    obs, reward_vec, done, info = env.step(a_exec)
                    last_info = info
                    ep_ret += float(info["scalar_reward"])
                    gd = float(info["goal_dist"])
                    if gd < min_dist:
                        min_dist = gd
                    cos_t = max(-1.0, min(1.0, math.cos(env.robot_roll) * math.cos(env.robot_pitch)))
                    td = math.degrees(math.acos(cos_t))
                    if td > max_tilt_deg:
                        max_tilt_deg = td
                    ml = float(np.min(obs[1]))
                    if ml < min_lidar:
                        min_lidar = ml

                    if done:
                        break

                env._publish_cmd_vel(0.0, 0.0)
                wall_s = time.time() - t_ep_wall0
                sim_s = max(steps_taken * 0.3, float(env.sim_time) - t_ep_sim0)
                rtf = (sim_s / wall_s) if wall_s > 0.01 else 0.0

                rec = {
                    "global_ep": global_ep,
                    "phase": phase,
                    "trial": trial,
                    "start_idx": int(env.current_start_idx),
                    "has_dead_end": bool(env.current_has_dead_end),
                    "reason": str(last_info["reason"]),
                    "success": bool(last_info["reason"] == "goal_reached"),
                    "steps": steps_taken,
                    "sim_time_s": round(sim_s, 2),
                    "wall_time_s": round(wall_s, 2),
                    "rtf": round(rtf, 2),
                    "final_dist_m": round(float(last_info["goal_dist"]), 2),
                    "min_dist_m": round(min_dist, 2),
                    "return": round(ep_ret, 2),
                    "max_tilt_deg": round(max_tilt_deg, 1),
                    "min_lidar_m": round(min_lidar, 2),
                    "reverse_pct": round(100.0 * rev_steps / max(1, steps_taken), 1),
                    "attn_mem_pct": round(statistics.mean(attn_m), 1) if attn_m else 0.0,
                }
                results.append(rec)

                _write_json_atomic(
                    args.report_path,
                    {
                        "checkpoint": args.ckpt,
                        "total_it": total_it,
                        "trials_per_phase": args.trials_per_phase,
                        "completed_episodes": len(results),
                        "total_planned": 5 * args.trials_per_phase,
                        "elapsed_wall_sec": round(time.time() - t_bench_start, 1),
                        "finished": (len(results) == 5 * args.trials_per_phase),
                        "episodes": results,
                    },
                )
                if args.pause_between_sec > 0:
                    time.sleep(args.pause_between_sec)

    finally:
        env._publish_cmd_vel(0.0, 0.0)
        if os.path.exists(LIVE_META_PATH):
            try:
                os.remove(LIVE_META_PATH)
            except OSError:
                pass
        env.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
