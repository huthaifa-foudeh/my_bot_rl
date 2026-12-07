#!/usr/bin/env python3
"""
Short end-to-end episodes on the new maps (no training): the training env (GazeboPerlinNavEnv) on a map source,
driven by a trained actor checkpoint. Needs Gazebo + bridge running (tools/native_maps/sim_only.launch.py).

    source environment/activate_rl.sh
    ros2 launch tools/native_maps/sim_only.launch.py &                       # wait ~1 min for the sensors
    python3 tools/native_maps/run_episode.py --source boxmaze --phase 7 --steps 80
    python3 tools/native_maps/run_episode.py --source real --map willow_garage_a --steps 80
    python3 tools/native_maps/run_episode.py --source mix --episodes 4

Prints the episode log line from the env (map kind, start/goal, path length), a line every 10 steps and the
result; --out writes the same as JSON.
"""

import argparse
import json
import math
import os
import time


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="boxmaze", choices=["perlin", "boxmaze", "real", "mix"])
    ap.add_argument("--map", default="", help="real map name(s), comma separated (MY_BOT_RL_REAL_MAPS)")
    ap.add_argument("--phase", type=int, default=7)
    ap.add_argument("--steps", type=int, default=80, help="max macro steps (0.3 s each)")
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--ckpt", default="", help="actor checkpoint (default: CKPT_DIR/phase7_passed_50pct.pt)")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    os.environ["MY_BOT_RL_MAP_SOURCE"] = a.source            # read by the env's map dispatcher at every reset
    if a.map:
        os.environ["MY_BOT_RL_REAL_MAPS"] = a.map

    import numpy as np
    import rclpy
    import torch
    from my_bot_rl.env.nav_env import GazeboPerlinNavEnv
    from my_bot_rl.model.actor import ActorNetwork
    from my_bot_rl.model.transformer import load_compatible_state_dict
    from my_bot_rl.paths import CKPT_DIR

    ckpt_path = a.ckpt or os.path.join(CKPT_DIR, "phase7_passed_50pct.pt")
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    actor = ActorNetwork(mlp_width=256).to(device).eval()
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state = ckpt["actor"] if isinstance(ckpt, dict) and "actor" in ckpt else ckpt
    info_load = load_compatible_state_dict(actor, state)
    print(f"actor {os.path.basename(ckpt_path)} on {device}: loaded={info_load.get('loaded')} "
          f"partial={info_load.get('partial')}")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)

    rclpy.init()
    env = GazeboPerlinNavEnv(max_steps_per_ep=a.steps, pool_size=0)
    results = []
    try:
        env.wait_until_ready()
        for ep in range(a.episodes):
            t0 = time.time()
            obs = env.reset(phase=a.phase, seed=(a.seed + ep) if a.seed is not None else None)
            reset_s = time.time() - t0
            with torch.no_grad():
                mem = actor.init_memory(batch_size=1, device=device).float()
            ret, d0 = 0.0, float(env.prev_goal_dist)
            min_d, max_tilt, min_lidar = d0, 0.0, 99.0
            info = {"reason": "running", "goal_dist": d0}
            t_sim0, t_wall0 = float(env.sim_time), time.time()
            steps = 0
            for step in range(1, a.steps + 1):
                steps = step
                depth_u8, lidar_256, goal_xy, tilt_xy, proprio_vec = obs
                with torch.no_grad():
                    args = [torch.from_numpy(x).unsqueeze(0).to(device)
                            for x in (depth_u8, lidar_256, goal_xy, tilt_xy, proprio_vec)]
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        _, a_exec_t, _, mem_out = actor(args[0], args[1], args[2], tilt_input=args[3],
                                                        proprio_input=args[4], mem_in=mem)
                    mem = mem_out.float().detach()
                    a_exec = a_exec_t.float().squeeze(0).cpu().numpy()
                obs, _, done, info = env.step(a_exec)
                ret += float(info["scalar_reward"])
                gd = float(info["goal_dist"])
                min_d = min(min_d, gd)
                cos_t = max(-1.0, min(1.0, math.cos(env.robot_roll) * math.cos(env.robot_pitch)))
                max_tilt = max(max_tilt, math.degrees(math.acos(cos_t)))
                min_lidar = min(min_lidar, float(np.min(obs[1])))
                if step % 10 == 0 or done:
                    print(f"  step {step:3d}: pos ({env.robot_x:+.2f},{env.robot_y:+.2f}) goal dist {gd:.2f} m, "
                          f"return {ret:+.2f}, reason {info.get('reason')}")
                if done:
                    break
            env._publish_cmd_vel(0.0, 0.0)
            wall_s, sim_s = time.time() - t_wall0, float(env.sim_time) - t_sim0
            rec = {"episode": ep + 1, "source": a.source, "phase": a.phase, "steps": steps,
                   "reason": str(info.get("reason")), "success": info.get("reason") == "goal_reached",
                   "start_goal_dist_m": round(d0, 2), "final_dist_m": round(float(info.get("goal_dist", -1)), 2),
                   "min_dist_m": round(min_d, 2), "return": round(ret, 2), "max_tilt_deg": round(max_tilt, 1),
                   "min_lidar_m": round(min_lidar, 2), "reset_s": round(reset_s, 2), "sim_s": round(sim_s, 1),
                   "wall_s": round(wall_s, 1), "rtf": round(sim_s / wall_s, 2) if wall_s > 0 else None,
                   "graph_path_m": round(float(env.current_graph_path_m), 2), "max_steps": int(env.active_max_steps)}
            results.append(rec)
            print("  result:", json.dumps(rec))
    finally:
        env._publish_cmd_vel(0.0, 0.0)
        env.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump({"checkpoint": os.path.basename(ckpt_path), "episodes": results}, f, indent=1)


if __name__ == "__main__":
    main()
