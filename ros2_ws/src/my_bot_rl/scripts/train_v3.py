#!/usr/bin/env python3
"""
v3 learner (w0). Runs its own Gazebo for deterministic student episodes (the success rates the curriculum uses),
owns the episode replay, and trains TD3AgentV3 on the GPU in a background thread while it drives. Worker episodes
arrive as chunk files. After --episodes episodes it saves the agent, the replay and the history to CKPT_DIR_V3 and
exits; tools/training/run_parallel_training_v3.sh recycles Gazebo and starts the next cycle, which resumes.

Stage-1 order (spec + review 2.3): 12 teacher episodes -> 2,000 BC steps -> student episodes with critic-only
updates (at least --critic-warmup updates on at least --student-warmup student transitions) -> TD3.
The curriculum is described in my_bot_rl/agent/v3_common.py.
"""

import argparse
import json
import os
import random
import signal
import threading
import time

import numpy as np
import rclpy
import torch

from my_bot_rl.agent import v3_common as v3
from my_bot_rl.agent.replay_v3 import EpisodeReplayV3
from my_bot_rl.agent.td3_v3 import RolloutPolicyV3, TD3AgentV3
from my_bot_rl.env.nav_env_v3 import CKPT_DIR_V3, GazeboStereoNavEnvV3
from my_bot_rl.terrain.perlin import MAX_CURRICULUM_PHASE

STATUS_PATH = "/tmp/training_status_v3.json"


def _atomic_json(path: str, payload: dict):
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=1)
    os.replace(tmp, path)


def _sr(results, n):
    r = results[-n:]
    return (sum(x["success"] for x in r) / len(r)) if r else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=25, help="w0 episodes per Gazebo cycle")
    ap.add_argument("--max-steps", type=int, default=240)
    ap.add_argument("--max-wall-sec", type=int, default=36000)
    ap.add_argument("--utd", type=float, default=float(os.environ.get("MY_BOT_RL_V3_UTD", "1.0")),
                    help="gradient updates per new transition (TD3's usual 1; v2 ran ~0.3 with a slower learner)")
    ap.add_argument("--critic-batch", type=int, default=128)
    ap.add_argument("--actor-batch", type=int, default=32)
    ap.add_argument("--critic-warmup", type=int, default=int(os.environ.get("MY_BOT_RL_V3_CRITIC_WARMUP", "3000")))
    ap.add_argument("--student-warmup", type=int, default=int(os.environ.get("MY_BOT_RL_V3_STUDENT_WARMUP", "3000")))
    ap.add_argument("--actor-ramp", type=int, default=int(os.environ.get("MY_BOT_RL_V3_ACTOR_RAMP", "1000")),
                    help="actor updates over which the actor LR ramps up after BC (fresh Adam moments); 0 = off")
    ap.add_argument("--stage3-teacher", type=int, default=int(os.environ.get("MY_BOT_RL_V3_STAGE3_TEACHER", "0")),
                    help="1 = the workers also run A* teacher episodes in stage 3, at the stage-4 share on the current "
                         "phase's SR100 (as v2's demos in phases 3-5); 0 = the spec (no teacher in stage 3). Tried in "
                         "phase 4 for 3 h with no clear effect (EXPERIMENTS_V3.md 5.2), so off by default")
    # 66,000 held only ~2 h of data (32,500 steps/h); 400,000 (~0.9 GB RAM) keeps ~12 h, the rescues included
    # (EXPERIMENTS_V3, project review 2026-12-17). A smaller saved replay is grown into it (replay_v3.load).
    ap.add_argument("--replay-capacity", type=int, default=int(os.environ.get("MY_BOT_RL_V3_REPLAY", "400000")))
    ap.add_argument("--lr-actor", type=float, default=float(os.environ.get("MY_BOT_RL_LR_ACTOR", "1e-4")))
    ap.add_argument("--lr-critic", type=float, default=float(os.environ.get("MY_BOT_RL_LR_CRITIC", "3e-4")))
    args, _ = ap.parse_known_args()

    os.environ["GZ_WORKER_ID"] = "0"
    torch.set_num_threads(2)
    rng = random.Random()
    os.makedirs(CKPT_DIR_V3, exist_ok=True)
    os.makedirs(v3.CHUNK_DIR, exist_ok=True)
    latest_path = os.path.join(CKPT_DIR_V3, "latest.pt")
    actor_path = os.path.join(CKPT_DIR_V3, "actor_v3.pt")
    report_path = os.path.join(CKPT_DIR_V3, "training_report_v3.json")
    replay_dir = os.path.join(CKPT_DIR_V3, "replay_v3")
    t_start = time.time()

    rclpy.init()

    def _stop_signal(signum, frame):
        # one request is enough, and the save in `finally` must not be interrupted by a second one
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        raise KeyboardInterrupt

    # Detached launchers start this process with SIGINT ignored, and rclpy's own handlers would only shut ROS down:
    # SIGINT and SIGTERM both end the run through `finally`, which saves the agent and the replay buffer.
    signal.signal(signal.SIGINT, _stop_signal)
    signal.signal(signal.SIGTERM, _stop_signal)
    env = GazeboStereoNavEnvV3(max_steps_per_ep=args.max_steps, stereo_threads=0)
    log = env.get_logger()
    agent = TD3AgentV3(lr_actor=args.lr_actor, lr_critic=args.lr_critic, visit_features=v3.VISIT_FEATURES,
                       device="cuda")
    replay = EpisodeReplayV3(capacity=args.replay_capacity, device="cuda")
    if v3.VISIT_FEATURES:
        log.info("[v3] visit features ON (MY_BOT_RL_V3_VISIT_FEATURES=1): actor and critic read the 6 visit features")

    H = {
        "phase": 1, "stage4": False, "stage4_eps": 0, "bc_done": False, "bc_loss": None, "teacher_eps": 0,
        "actor_enabled": False, "critic_updates_at_bc": 0, "w0_eps": 0, "worker_eps": 0, "transitions": 0,
        "phase_results": [], "stage4_results": {str(p): [] for p in v3.STAGE4_PHASES}, "promotions": [],
        "episodes": [], "cycles": 0,
    }
    if os.path.exists(report_path):
        try:
            with open(report_path, "r", encoding="utf-8") as fh:
                H.update(json.load(fh))
        except (OSError, ValueError) as exc:
            log.warn(f"report not readable ({exc}); keeping defaults")
    if os.path.exists(latest_path):
        info = agent.load(latest_path, ramp_updates=args.actor_ramp)
        n_loaded = replay.load(replay_dir)
        log.info(f"[v3] resumed agent it={info['total_it']} opts={info['opts_loaded']} replay={n_loaded:,} "
                 f"phase={H['phase']} stage4={H['stage4']} bc_done={H['bc_done']} actor_on={H['actor_enabled']}")
        if info["migrated"]:
            log.warn(f"[v3] visit features: latest.pt had no visit inputs; migrated (zero visit columns in the "
                     f"dynamics encoders of actor, critic and both targets, same outputs), fresh optimisers, actor LR "
                     f"ramp over {args.actor_ramp} actor updates")
    else:
        log.info("[v3] fresh agent (no latest.pt)")
    H["cycles"] = int(H.get("cycles", 0)) + 1

    policy = RolloutPolicyV3(goal_dist_feature=True, visit_features=v3.VISIT_FEATURES)
    policy.load_state(agent.actor_state_cpu())
    metrics = {}
    lock_replay, lock_cuda, lock_state = threading.Lock(), threading.Lock(), threading.Lock()
    credit = {"n": 0.0}
    min_student = min(512, args.student_warmup)        # fewest student transitions the critic samples from
    burst_done = False                                  # per process: a resumed cycle re-issues what is left
    stop = threading.Event()
    wake = threading.Event()

    def stage() -> int:
        return v3.stage_of(int(H["phase"]), bool(H["stage4"]))

    def apply_stage_settings():
        s = stage()
        agent.lidar_dropout_prob = v3.lidar_dropout(s)
        agent.w_prox = v3.w_prox(s)
        if s == 4:
            agent.set_lrs(lr_actor=v3.stage4_lr_actor(int(H["stage4_eps"])), lr_critic=1e-4)

    pub = {"teacher_freq": 0.0}

    def publish_state():
        s = stage()
        sr100 = (float(np.mean([_sr(H["stage4_results"][str(p)], 100) for p in v3.STAGE4_PHASES])) if s == 4
                 else _sr(H["phase_results"], 100))
        freq = v3.teacher_freq(s, sr100, bool(args.stage3_teacher)) if H["bc_done"] else 0.0
        pub["teacher_freq"] = freq
        if "p5_part" not in H:                                  # first start with the split: part 1 from scratch
            H["p5_part"] = 1
            if int(H["phase"]) == 5:
                H["phase_results"] = []
        if "p6_part" not in H:                                  # first start with the P6 split: part 1 from scratch
            H["p6_part"] = 1
            if int(H["phase"]) == 6:
                H["phase_results"] = []
        cap = None if s == 4 else v3.p5_path_cap(H["phase"], H["p5_part"])
        rules = None if s == 4 else v3.p6_start_rules(H["phase"], H["p6_part"])
        v3.apply_path_cap({"p5_max_path": cap, "p6_start_rules": rules})   # w0 runs in this process
        v3.write_state({
            "phase": int(H["phase"]), "stage4": s == 4, "p5_max_path": cap, "p6_start_rules": rules,
            "teacher_mode": "warmup" if not H["bc_done"] else (f"stage{s}" if s == 4 or freq > 0 else "off"),
            "teacher_freq": freq,
            "time": time.strftime("%H:%M:%S"),
        })

    def save_actor_file():
        with lock_cuda:
            payload = {"format": "td3_v3", "actor": agent.actor_state_cpu(), "total_it": agent.total_it,
                       "phase": int(H["phase"]), "visit_features": agent.visit_features}
        tmp = actor_path + ".tmp"
        torch.save(payload, tmp)
        os.replace(tmp, actor_path)

    def learner_loop():
        while not stop.is_set():
            with lock_state:
                have = credit["n"] >= 1.0
            if not have:
                wake.wait(timeout=0.2)
                wake.clear()
                continue
            actor_on = bool(H["actor_enabled"])
            with lock_replay:
                cw = (replay.sample_windows(args.critic_batch, 3, 1, rows="student")
                      if replay.count_student() >= min_student else None)
                aw = (replay.sample_windows(args.actor_batch, 3, 4)
                      if actor_on and (agent.total_it + 1) % agent.policy_delay == 0 else None)
            if cw is None and aw is None:
                time.sleep(0.2)
                continue
            with lock_cuda:
                m = agent.update(cw, aw, critic_only=not actor_on)
            metrics.update(m)
            with lock_state:
                credit["n"] -= 1.0

    def add_credit(n_transitions: int):
        if not H["bc_done"]:
            return
        with lock_state:
            credit["n"] = min(credit["n"] + args.utd * n_transitions, 4000.0)
        wake.set()

    def record(summ: dict, source: str):
        summ = dict(summ)
        summ["src"] = source
        summ["t"] = round(time.time() - t_start, 1)
        H["episodes"].append(summ)
        H["episodes"] = H["episodes"][-400:]

    def ingest():
        n_ep, n_tr, summs = v3.ingest_chunks(replay, lock_replay)
        for s in summs:
            if "error" in s:
                log.warn(f"chunk error: {s['error']}")
                continue
            H["worker_eps"] += 1
            H["transitions"] += int(s.get("steps", 0))
            if str(s.get("mode", "")).startswith("teacher"):
                H["teacher_eps"] += 1
            record(s, f"w{s.get('worker', '?')}")
        add_credit(n_tr)
        return n_ep, n_tr

    publish_state()
    apply_stage_settings()
    thread = threading.Thread(target=learner_loop, name="v3_learner", daemon=True)
    thread.start()

    try:
        for ep_local in range(1, args.episodes + 1):
            if time.time() - t_start > args.max_wall_sec:
                log.info("[v3] wall-clock limit reached")
                break
            ingest()

            # ---------------- stage-1 warm-up: teacher episodes, then BC
            if not H["bc_done"] and H["teacher_eps"] >= v3.WARMUP_TEACHER_EPISODES:
                t_bc = time.time()
                with lock_replay:
                    n_teach = replay.count_teacher()
                bc_first = bc_last = None
                for i in range(v3.BC_STEPS):
                    with lock_replay:
                        aw = replay.sample_windows(args.actor_batch, 3, 4, rows="teacher")
                    with lock_cuda:
                        bc_last = agent.pretrain_bc_step(aw)
                    bc_first = bc_last if bc_first is None else bc_first
                    if (i + 1) % 500 == 0:
                        log.info(f"[v3 BC] {i + 1}/{v3.BC_STEPS} BC={bc_last:.4f}")
                H["bc_done"], H["bc_loss"] = True, bc_last
                H["critic_updates_at_bc"] = int(agent.critic_updates)
                log.info(f"[v3 BC] {v3.BC_STEPS} steps on {n_teach:,} teacher transitions in {time.time() - t_bc:.0f}s: "
                         f"BC {bc_first:.4f} -> {bc_last:.4f} (gate < {v3.BC_GATE}: "
                         f"{'PASS' if bc_last < v3.BC_GATE else 'NOT MET'})")
                save_actor_file()
                with lock_cuda:
                    policy.load_state(agent.actor_state_cpu())
                    agent.save(latest_path)
                publish_state()

            # ---------------- review 2.3: enable the actor after the critic-only warm-up
            if H["bc_done"] and not H["actor_enabled"]:
                n_stud = replay.count_student()
                done_cw = agent.critic_updates - int(H["critic_updates_at_bc"])
                if n_stud >= args.student_warmup and not burst_done:
                    burst_done = True                                      # one burst of critic-only updates
                    with lock_state:
                        credit["n"] = min(credit["n"] + max(0, args.critic_warmup - done_cw), 4000.0)
                    wake.set()
                if n_stud >= args.student_warmup and done_cw >= args.critic_warmup:
                    if args.actor_ramp > 0:
                        with lock_cuda:                                    # fresh Adam moments + LR ramp (td3_v3)
                            agent.start_actor_phase(ramp_updates=args.actor_ramp)
                    H["actor_enabled"] = True
                    log.info(f"[v3] critic warm-up done ({done_cw} critic-only updates on {n_stud:,} student "
                             f"transitions): actor updates ON (LR ramp over {args.actor_ramp} actor updates)")

            # ---------------- w0 episode
            s4 = bool(H["stage4"])
            phase = v3.next_balanced_phase(0, rng) if s4 else int(H["phase"])
            mode = "student" if H["bc_done"] else ("teacher_v1" if phase <= 2 else "teacher_astar")
            with lock_cuda:
                policy.load_state(agent.actor_state_cpu())
            ep, summ = v3.run_episode(env, policy, phase, mode, noise=0.0,
                                      max_h=float(np.random.uniform(0.10, 0.18)),
                                      teacher_noise=(0.0 if ep_local % 3 == 1 else 0.12))
            with lock_replay:
                n_tr = replay.add_episode(ep)
            H["w0_eps"] += 1
            H["transitions"] += n_tr
            if mode.startswith("teacher"):
                H["teacher_eps"] += 1
            add_credit(n_tr)
            record(summ, "w0")

            # ---------------- curriculum (w0 student episodes only)
            promoted = ""
            if mode == "student":
                res = {"success": summ["success"], "rollover": summ["rollover"]}
                if s4:
                    lst = H["stage4_results"][str(phase)]
                    lst.append(res)
                    H["stage4_results"][str(phase)] = lst[-100:]
                    H["stage4_eps"] += 1
                else:
                    H["phase_results"].append(res)
                    H["phase_results"] = H["phase_results"][-100:]
                    pr = H["phase_results"]
                    if stage() == 1:
                        roll50 = sum(x["rollover"] for x in pr[-50:]) / max(1, len(pr[-50:]))
                        ok = len(pr) >= 25 and _sr(pr, 25) >= 0.80 and roll50 <= 0.02
                    else:
                        ok = len(pr) >= 100 and _sr(pr, 100) >= 0.50
                    if ok and int(H["phase"]) == 5 and H.get("p5_part", 1) == 1:
                        with lock_cuda:                             # short paths passed: now all lengths
                            agent.save(os.path.join(CKPT_DIR_V3, "phase5a_passed.pt"))
                        H["promotions"].append({"from": "5a", "w0_ep": H["w0_eps"], "it": agent.total_it,
                                                "time_s": round(time.time() - t_start, 1)})
                        H["p5_part"] = 2
                        promoted = "P5a (paths <= 12 m) passed -> P5b (all lengths)"
                        H["phase_results"] = []
                        publish_state()
                    elif ok and int(H["phase"]) == 6 and H.get("p6_part", 1) == 1:
                        with lock_cuda:                             # P6 maze passed with P5 starts: now P6 starts
                            agent.save(os.path.join(CKPT_DIR_V3, "phase6a_passed.pt"))
                        H["promotions"].append({"from": "6a", "w0_ep": H["w0_eps"], "it": agent.total_it,
                                                "time_s": round(time.time() - t_start, 1)})
                        H["p6_part"] = 2
                        promoted = "P6a (phase-5 starts) passed -> P6b (phase-6 starts)"
                        H["phase_results"] = []
                        publish_state()
                    elif ok:
                        old = int(H["phase"])
                        with lock_cuda:
                            agent.save(os.path.join(CKPT_DIR_V3, f"phase{old}_passed.pt"))
                        H["promotions"].append({"from": old, "w0_ep": H["w0_eps"], "it": agent.total_it,
                                                "time_s": round(time.time() - t_start, 1)})
                        if old >= 7:
                            H["stage4"] = True
                            promoted = f"P{old} passed -> stage 4 (balanced P5-P8)"
                        else:
                            H["phase"] = old + 1
                            promoted = f"P{old} passed -> P{old + 1}"
                        H["phase_results"] = []
                        apply_stage_settings()
                        publish_state()
            if s4:
                apply_stage_settings()
            if s4 or (args.stage3_teacher and stage() == 3):
                publish_state()                                 # the teacher share follows the SR100

            # ---------------- saving and logging
            if H["bc_done"] and ep_local % 2 == 0:
                save_actor_file()
            if ep_local % 5 == 0:
                with lock_cuda:
                    agent.save(latest_path)
                _atomic_json(report_path, H)
            pr = H["phase_results"]
            status = {
                "time": time.strftime("%Y-%m-%d %H:%M:%S"), "elapsed_s": round(time.time() - t_start, 1),
                "phase": H["phase"], "stage": stage(), "stage4": H["stage4"], "bc_done": H["bc_done"],
                "actor_enabled": H["actor_enabled"], "w0_eps": H["w0_eps"], "worker_eps": H["worker_eps"],
                "teacher_eps": H["teacher_eps"], "replay": replay.count_valid(), "student": replay.count_student(),
                "it": agent.total_it, "critic_updates": agent.critic_updates, "actor_updates": agent.actor_updates,
                "utd_eff": round(agent.total_it / max(1, int(H["transitions"])), 3),
                "sr25": round(_sr(pr, 25), 3), "sr100": round(_sr(pr, 100), 3), "n_phase_eps": len(pr),
                "metrics": {k: round(float(v), 4) for k, v in metrics.items()},
                "last": summ,
                # the keys scripts/live_monitor.py reads (v2 names)
                "curriculum_phase": int(phase), "max_curriculum_phase": 8, "dead_end_prob_pct": 0,
                "global_episode": int(H["w0_eps"] + H["worker_eps"]), "td3_episode": int(H["w0_eps"]),
                "phase_ep_count": len(pr), "current_start_idx": 0, "current_num_dead_ends": 0,
                "controller_mode": "TEACHER" if mode.startswith("teacher") else "STUDENT",
                "controller_detail": ({"teacher_v1": "TEACHER (v1 cave expert)", "teacher_astar": "TEACHER (A* expert)"}
                                      .get(mode, f"STUDENT v3 stereo (stage {stage()}, it {agent.total_it:,})")),
                "phase_sr25_pct": round(100.0 * _sr(pr, 25), 1),
                "phase_sr25_count": int(sum(x["success"] for x in pr[-25:])), "phase_promote_window": 25,
                "teacher_enabled": pub["teacher_freq"] > 0.0, "teacher_freq_pct": round(100.0 * pub["teacher_freq"], 1),
            }
            _atomic_json(STATUS_PATH, status)
            log.info(
                f"[v3 w0 ep {H['w0_eps']} | P{phase} S{stage()} {mode}] steps={summ['steps']} "
                f"reason={summ['reason']}{'/' + summ['cut'] if summ.get('cut') else ''} dist={summ['dist']:.2f}m "
                f"ret={summ['return']:+.2f} wall={summ['wall_s']:.0f}s | SR25={_sr(pr, 25) * 100:.0f}% "
                f"SR100={_sr(pr, 100) * 100:.0f}% ({len(pr)}) | buf={replay.count_valid():,} "
                f"(stud {replay.count_student():,}) w_eps={H['worker_eps']} it={agent.total_it} "
                f"actor={'on' if H['actor_enabled'] else 'off'}"
                + (f" teacher={100 * pub['teacher_freq']:.0f}%" if pub["teacher_freq"] > 0 else "")
                + f" | L_Q={metrics.get('critic_loss', 0):.3f} "
                f"Q={metrics.get('q1_mean', 0):+.2f} L_A={metrics.get('actor_loss', 0):+.3f} "
                f"BC={metrics.get('bc_loss', 0):.4f} aux={metrics.get('mem_aux_loss', 0):.4f} "
                f"geo={metrics.get('mem_geo_loss', 0):.3f} stereo={env.stereo_ms:.0f}ms"
                + (f" | *** {promoted} ***" if promoted else ""))
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        wake.set()
        thread.join(timeout=30.0)
        try:
            ingest()
        except Exception:
            pass
        if H["bc_done"] or replay.count_valid() > 0:
            agent.save(latest_path)
            if H["bc_done"]:
                save_actor_file()
            n_saved = replay.save(replay_dir)
            log.info(f"[v3] saved agent (it={agent.total_it}) and {n_saved:,} replay transitions")
        _atomic_json(report_path, H)
        try:
            env._prefetch_pool.shutdown(wait=False)
        except Exception:
            pass
        env.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
