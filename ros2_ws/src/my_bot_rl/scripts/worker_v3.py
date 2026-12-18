#!/usr/bin/env python3
"""
v3 rollout worker (w1..wN): its own Gazebo, the frozen stereo network and a copy of the actor on the CPU. Runs
--max-episodes episodes, writes each finished episode to the shared chunk directory, and exits so the launcher can
recycle Gazebo. The learner's state file says which phase to run and whether the stage-1 warm-up (teacher episodes)
is still on; the actor is reloaded whenever the learner writes a new actor_v3.pt. MY_BOT_RL_V3_VISIT_FEATURES must
match the learner's; with it on, an actor file from before the switch loads with zero visit columns (same actions).
"""

import argparse
import os
import random
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import rclpy
import torch

from my_bot_rl.agent import v3_common as v3
from my_bot_rl.agent.td3_v3 import RolloutPolicyV3
from my_bot_rl.env.heuristic_teacher import PheromoneTeacher
from my_bot_rl.env.nav_env_v3 import CKPT_DIR_V3, GazeboStereoNavEnvV3

ACTOR_FILE = os.path.join(CKPT_DIR_V3, "actor_v3.pt")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker-id", type=int, default=1)
    parser.add_argument("--max-episodes", type=int, default=5)
    parser.add_argument("--max-steps", type=int, default=240)
    args, _ = parser.parse_known_args()
    wid = int(args.worker_id)
    os.environ["GZ_WORKER_ID"] = str(wid)
    torch.set_num_threads(1)
    rng = random.Random(time.time_ns() ^ (wid * 7919))
    noise = float(os.environ.get("MY_BOT_RL_WORKER_NOISE", v3.WORKER_NOISE[(wid - 1) % len(v3.WORKER_NOISE)]))

    rclpy.init()
    env = GazeboStereoNavEnvV3(max_steps_per_ep=args.max_steps, stereo_threads=1)
    policy = RolloutPolicyV3(goal_dist_feature=True, visit_features=v3.VISIT_FEATURES)
    astar = PheromoneTeacher()
    log = env.get_logger()
    last_mtime = 0.0
    log.info(f"[v3 worker w{wid}] stereo={env.stereo_ckpt} noise={noise:.2f}"
             + (" visit_features=on" if v3.VISIT_FEATURES else ""))
    try:
        for ep_i in range(1, args.max_episodes + 1):
            st = v3.read_state()
            if os.path.exists(ACTOR_FILE):
                try:
                    mtime = os.path.getmtime(ACTOR_FILE)
                    if mtime > last_mtime and policy.load_checkpoint(ACTOR_FILE):
                        last_mtime = mtime
                except Exception as exc:                  # a file being replaced: keep the current weights
                    log.warn(f"actor reload failed ({exc})")
            v3.apply_path_cap(st)
            stage4 = bool(st.get("stage4", False))
            phase = v3.next_balanced_phase(wid, rng) if stage4 else int(st.get("phase", 1))
            mode = v3.worker_mode(st, phase, have_actor=last_mtime > 0.0, u=rng.random())
            ep, summ = v3.run_episode(
                env, policy, phase, mode, noise=noise, max_h=rng.uniform(0.08, 0.18),
                teacher_noise=(0.0 if ep_i % 3 == 0 else 0.12), astar_teacher=astar, assist=v3.ASSIST)
            summ["worker"] = wid
            v3.save_episode_chunk(ep, summ, wid)
            log.info(
                f"[v3 w{wid} ep {ep_i}/{args.max_episodes} | P{phase} {mode:13s}] steps={summ['steps']:3d} "
                f"reason={summ['reason']}{'/' + summ['cut'] if summ.get('cut') else ''} dist={summ['dist']:.2f}m "
                f"wall={summ['wall_s']:.0f}s stereo={env.stereo_ms:.0f}ms"
                + (f" assist={summ['assists']}x{summ['assist_steps']}" if summ.get("assists") else "")
                + (f" stuck_labels={summ['stuck_labels']}" if summ.get("stuck_labels") else ""))
    except KeyboardInterrupt:
        pass
    finally:
        env.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
