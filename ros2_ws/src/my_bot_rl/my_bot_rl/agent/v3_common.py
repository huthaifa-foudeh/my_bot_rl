"""
Shared pieces of the v3 training loop (learner scripts/train_v3.py and rollout workers scripts/worker_v3.py).

Curriculum (spec section 4, mapped onto this repo's 8 phases: P1-P2 are the V1 20x12 m caves, P3-P8 the V2 14x14 m
6x6 mazes; the spec's Stage 2 runs on V1 braided S-curve maps this repo does not have, so its rule that applies to all
later stages, the 20% actor-only LiDAR dropout, starts with the mazes):

  stage 1  P1-P2   12 teacher episodes (v1 heuristic teacher, whole-episode is_teacher) -> 2,000 BC steps ->
                   student episodes with critic-only updates (review 2.3) -> TD3. wP = 0.50.
                   Promotion: SR25 >= 80% and rollovers <= 2% (last 50 episodes).
  stage 3  P3-P7   RL, geodesic shaping in the env, LiDAR dropout 0.20. Promotion: SR100 >= 50% per phase.
                   The spec has no teacher here; with --stage3-teacher 1 (a v3 deviation, as v2's A* demos in phases
                   3-5) the workers also run A* teacher episodes, at the stage-4 share on the current phase's SR100.
  stage 4  P5-P8   balanced phases (per-worker shuffled bags, persisted), A* teacher episodes at
                   20% * clip(1 - SR100 / 0.70, 0, 1), proportional BC 0.25, wP = 0.40, lr_actor 1e-5 -> 3e-6.

Success rates count w0's deterministic student episodes only (as v2); workers add exploration noise.
Teacher episodes never enter the TD loss; the actor imitates them through the BC term on teacher rows.

Assist (MY_BOT_RL_V3_ASSIST=1, the default; workers only, so w0 and the promotion gate stay pure student): in a
student episode the A* teacher builds its map from every scan, and after ASSIST_AFTER steps without spatial novelty it
drives for ASSIST_STEPS steps (its K-turn and the way on), then hands back. In phase 5 the student ended 85% of its
episodes stuck in one 1 m cell: a car-like robot that must turn round in a 1 m corridor needs a K-turn, and noise does
not find one (docs/EXPERIMENTS_V3.md, 5.3). The teacher's rows stay student rows (TD loss and RL term, so the critic
learns what a K-turn is worth) and carry ep["assist"] = 1, which adds BC towards the teacher's plan at
lambda_bc_assist.

Visit features (MY_BOT_RL_V3_VISIT_FEATURES=1, default 0): the actor and critic also read the env's 6 visit features
(env/nav_env_v3.py:visit_features). Episodes always carry them (ep["visit"]), so the replay holds real ones whenever
the flag is switched on; the learner and every worker must run with the same value.
"""

import glob
import json
import os
import random
import time

import numpy as np

CHUNK_DIR = "/tmp/rl_v3_shared_chunks"
STATE_FILE = os.path.join(CHUNK_DIR, "v3_state.json")
WARMUP_TEACHER_EPISODES = int(os.environ.get("MY_BOT_RL_V3_WARMUP_EPS", "12"))   # overrides for smoke tests
BC_STEPS = int(os.environ.get("MY_BOT_RL_V3_BC_STEPS", "2000"))
VISIT_FEATURES = os.environ.get("MY_BOT_RL_V3_VISIT_FEATURES", "0").strip() == "1"
ASSIST = os.environ.get("MY_BOT_RL_V3_ASSIST", "1").strip() == "1"
ASSIST_AFTER = 30          # steps without novelty before the teacher takes over (the novelty cut comes at 90)
ASSIST_STEPS = 30          # ~3 K-turn cycles of 4 reverse + 5 forward steps (~70 deg each), then the way on
ASSIST_GAP = 20            # student steps between two takeovers
ASSIST_MAX = 4             # takeovers per episode
# DAgger: on the student's own steps of an assisted (worker) episode the teacher still computes its plan, stored as
# the label with this weight in ep["assist"] (takeover rows weigh 1). The student then learns what the teacher would
# do in the states the student itself reaches, not only in the stuck ones. 0 turns it off: off by default since six
# hours at 0.25 gave no gain (EXPERIMENTS_V3, 2026-12-13).
DAGGER_W = float(os.environ.get("MY_BOT_RL_V3_DAGGER_W", "0"))
# Stuck labels (2026-12-18). In P6a, 94 % of the cut episodes ended stuck in one place: nose to a wall at a corner,
# rocking forward and back with half the steering lock instead of a K-turn. The teacher's takeovers show the K-turn,
# and the actor copies those rows (BC 0.0005), but each takeover has only one row that says where to start it. So on
# the workers' own student steps, once the robot has gone STUCK_FROM steps without novelty with a wall within
# STUCK_FRONT_M ahead, the teacher's plan becomes that row's label at weight STUCK_W (takeover rows weigh 1). The
# teacher's controller starts fresh at each stuck stretch, so its first label there starts a K-turn, and its K-turn
# legs then run on. Normal driving keeps no label (the DAgger try labelled it all and gave no gain).
STUCK_W = float(os.environ.get("MY_BOT_RL_V3_STUCK_W", "1.0"))
STUCK_FROM = 10
STUCK_FRONT_M = 0.60
_RING_ANG = np.linspace(-np.pi, np.pi * (255.0 / 256.0), 256)
_FRONT_RAYS = np.abs(_RING_ANG) <= 0.52                  # +-30 deg, the teacher's front_min cone


def front_min(lidar_256) -> float:
    r = np.asarray(lidar_256, dtype=np.float32)[_FRONT_RAYS]
    return float(np.where(np.isfinite(r) & (r >= 0.05), r, 12.0).min())


def is_stuck_row(since: int, lidar_256) -> bool:
    return int(since) >= STUCK_FROM and front_min(lidar_256) < STUCK_FRONT_M


# K-turn rule for the stuck labels (2026-12-19). The A* teacher's labels on stuck rows did not take: with the wall
# 0.34-0.60 m ahead (84 % of the stuck rows) it said reverse in 40 % and forward in 60 % of states that look alike to
# the robot, because it decides from its own map, path and K-turn leg; MSE imitation learned their mean, a motor near
# zero, the rocking itself. This rule reads only what the actor sees (the LiDAR ring and its own last motor, proprio
# [0]), so one state always gets one label:
#   * nose to the wall (< KT_REV_M), or already reversing and still < KT_SWITCH_M: reverse at full lock;
#   * otherwise (or no room behind): forward at full lock the other way.
# Both legs turn the nose towards the more open side (mean range over 11-115 deg on each side), as a K-turn does.
# MY_BOT_RL_V3_STUCK_RULE=astar goes back to the A* teacher's labels.
STUCK_RULE = os.environ.get("MY_BOT_RL_V3_STUCK_RULE", "kturn").strip()
KT_REV_M, KT_SWITCH_M, KT_REAR_M = 0.40, 0.55, 0.34
KT_REV_MOTOR, KT_FWD_MOTOR, KT_LOCK = -0.55, 0.40, 0.62
_LEFT_RAYS = (_RING_ANG > 0.2) & (_RING_ANG < 2.0)
_RIGHT_RAYS = (_RING_ANG < -0.2) & (_RING_ANG > -2.0)
_REAR_RAYS = np.abs(_RING_ANG) >= 2.5


def _clean(lidar_256):
    r = np.asarray(lidar_256, dtype=np.float32)
    return np.clip(np.where(np.isfinite(r) & (r >= 0.05), r, 12.0), 0.05, 4.0)


def kturn_label_20d(lidar_256, prev_motor: float) -> np.ndarray:
    """The 20-D plan of the K-turn rule (see above) for one stuck state."""
    from ..env.heuristic_teacher import PheromoneTeacher
    r = _clean(lidar_256)
    front, rear = float(r[_FRONT_RAYS].min()), float(r[_REAR_RAYS].min())
    side = 1.0 if r[_LEFT_RAYS].mean() >= r[_RIGHT_RAYS].mean() else -1.0     # +1: left is more open
    reverse = (front < KT_REV_M or (float(prev_motor) < -0.05 and front < KT_SWITCH_M)) and rear >= KT_REAR_M
    if reverse:          # v < 0 with steer -side*lock turns the nose towards `side`
        return PheromoneTeacher._rollout_from_pair(KT_REV_MOTOR, -side * KT_LOCK)
    return PheromoneTeacher._rollout_from_pair(KT_FWD_MOTOR, side * KT_LOCK, decay_steer=0.0)
P5_SHORT_PATH_M = 12.0    # phase 5 part 1: start-goal paths up to this; part 2 (after its own 50 % gate): all lengths


def p5_path_cap(phase: int, part: int):
    return P5_SHORT_PATH_M if (int(phase) == 5 and int(part) == 1) else None


def p6_start_rules(phase: int, part: int):
    """P6a (part 1): the phase-6 maze with phase-5 start rules. In phase 6, w0 fell from 40 % to 24 % and its Q from
    -1.8 to -5.8: all four phase-6 changes came at once, and the random starts with long detours were the hardest."""
    return 5 if (int(phase) == 6 and int(part) == 1) else None


def apply_path_cap(st: dict):
    """Set this process's maze overrides from the published state (perlin.MAX_PATH_M, perlin.START_RULES_FROM)."""
    from my_bot_rl.terrain import perlin
    perlin.MAX_PATH_M.clear()
    cap = st.get("p5_max_path")
    if cap:
        perlin.MAX_PATH_M[5] = float(cap)
    perlin.START_RULES_FROM.clear()
    rules = st.get("p6_start_rules")
    if rules:
        perlin.START_RULES_FROM[6] = int(rules)


BC_GATE = 0.07
STAGE4_PHASES = (5, 6, 7, 8)
WORKER_NOISE = (0.14, 0.20, 0.26, 0.32)


def stage_of(phase: int, stage4: bool) -> int:
    if stage4:
        return 4
    return 1 if phase <= 2 else 3


def lidar_dropout(stage: int) -> float:
    return 0.20 if stage >= 3 else 0.0


def w_prox(stage: int) -> float:
    return 0.40 if stage == 4 else 0.50


def stage4_teacher_freq(sr100: float) -> float:
    return 0.20 * float(np.clip(1.0 - sr100 / 0.70, 0.0, 1.0))


def teacher_freq(stage: int, sr100: float, stage3_teacher: bool) -> float:
    """Share of the worker episodes the A* teacher drives after the warm-up: in stage 4 (spec), and in stage 3 only
    when stage3_teacher is on, with the same formula. 0 = no teacher."""
    if stage == 4 or (stage == 3 and stage3_teacher):
        return stage4_teacher_freq(sr100)
    return 0.0


def worker_mode(state: dict, phase: int, have_actor: bool, u: float) -> str:
    """Mode of a worker episode: the warm-up teacher until the learner's first actor file, then the A* teacher with
    the share the learner publishes (0 unless a teacher stage is on), else the student. u is a U(0, 1) draw."""
    if not have_actor or state.get("teacher_mode") == "warmup":
        return "teacher_v1" if phase <= 2 else "teacher_astar"
    if u < float(state.get("teacher_freq", 0.0)):
        return "teacher_astar"
    return "student"


def stage4_lr_actor(stage4_eps: int, span: int = 2000) -> float:
    f = min(1.0, max(0.0, stage4_eps / float(span)))
    return 1e-5 + (3e-6 - 1e-5) * f


# ------------------------------------------------------------------ learner -> worker state (one JSON file)
def write_state(state: dict):
    os.makedirs(CHUNK_DIR, exist_ok=True)
    tmp = f"{STATE_FILE}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(state, fh)
    os.replace(tmp, STATE_FILE)


def read_state() -> dict:
    try:
        with open(STATE_FILE, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return {"phase": 1, "stage4": False, "teacher_mode": "warmup", "teacher_freq": 0.0}


def next_balanced_phase(worker_id: int, rng: random.Random) -> int:
    """Per-worker shuffled bag of the stage-4 phases, persisted so Gazebo recycles keep the balance."""
    path = os.path.join(CHUNK_DIR, f"phase_bag_w{worker_id}.json")
    try:
        with open(path, "r", encoding="utf-8") as fh:
            bag = [int(p) for p in json.load(fh)]
    except (OSError, ValueError):
        bag = []
    if not bag:
        bag = list(STAGE4_PHASES)
        rng.shuffle(bag)
    phase = bag.pop(0)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(bag, fh)
    os.replace(tmp, path)
    return phase


# ------------------------------------------------------------------ one episode
def run_episode(env, policy, phase: int, mode: str, noise: float = 0.0, max_h: float = 0.14,
                teacher_noise: float = 0.0, astar_teacher=None, assist: bool = False):
    """
    mode: "student" (policy + Gaussian noise), "teacher_v1" (v1 heuristic teacher drives, its 20-D plan is the
    label), "teacher_astar" (SLAM + A* teacher drives, label = its plan). The policy runs every step in all modes, so
    the stored memory h_t is what the actor would carry along this trajectory. It also gets the visit features of each
    observation (env.current_visit_feat after the reset, info["visit_feat"] after a step), read if its flag is on.
    assist (student mode with an astar_teacher): the teacher takes over when the student is stuck (module docstring);
    ep["assist"] marks the rows it drove.
    Returns (episode dict for EpisodeReplayV3.add_episode, summary dict).
    """
    from ..env.heuristic_teacher import compute_v1_teacher_trajectory_20d

    t0 = time.time()
    obs = env.reset(max_terrain_height=max_h, phase=phase)
    h0 = policy.reset()
    visit = np.asarray(env.current_visit_feat, dtype=np.float32)
    o_depth, o_lidar, o_goal, o_tilt, o_prop = [obs[0]], [obs[1]], [obs[2]], [obs[3]], [obs[4]]
    o_mem, o_geo, o_visit = [h0], [np.asarray(env.current_geo_dir, dtype=np.float32)], [visit]
    acts, labels, rews, terms = [], [], [], []
    if astar_teacher is not None:
        astar_teacher.reset()
    zero = np.zeros(20, dtype=np.float32)
    zero_visit = np.zeros_like(visit)
    ret, info, step = 0.0, {"reason": "running", "goal_dist": float("nan"), "terminal": False}, 0
    assist_on = bool(assist) and mode == "student" and astar_teacher is not None
    novelty = getattr(env, "_novelty", None)
    drive_left, last_end, n_assist, assisted_rows = 0, -10 ** 6, 0, []
    n_drove, n_stuck, was_stuck = 0, 0, False
    for step in range(1, env.active_max_steps + 1):
        stuck = False
        a_pol, _, _, h_out = policy.act(obs, visit=visit)
        if (assist_on and drive_left == 0 and n_assist < ASSIST_MAX and novelty is not None
                and novelty.since >= ASSIST_AFTER and step - last_end > ASSIST_GAP):
            drive_left, n_assist = ASSIST_STEPS, n_assist + 1
            astar_teacher.reset_controller()
        assisted = drive_left > 0
        if mode == "teacher_v1":
            label = compute_v1_teacher_trajectory_20d(obs[1], obs[2]).astype(np.float32)
            a = label[:6] + np.random.normal(0.0, teacher_noise, size=6).astype(np.float32)
            a = np.clip(a, -0.95, 0.95)
        elif mode == "teacher_astar" or assisted:
            label = astar_teacher.compute_trajectory_20d(obs[1], obs[2], robot_x=env.robot_x, robot_y=env.robot_y,
                                                         robot_yaw=env.robot_yaw).astype(np.float32)
            eps = np.random.normal(0.0, 0.03, size=6).astype(np.float32)
            eps[1::2] *= 0.62
            a = np.clip(label[:6] + eps, -0.98, 0.98)
        else:
            label = zero
            stuck = (assist_on and STUCK_W > 0.0 and novelty is not None and is_stuck_row(novelty.since, obs[1]))
            if stuck and STUCK_RULE == "kturn":
                label = kturn_label_20d(obs[1], float(obs[4][0]))
                astar_teacher.observe(obs[1], env.robot_x, env.robot_y, env.robot_yaw)   # keeps the map for takeovers
            elif assist_on and (DAGGER_W > 0.0 or stuck):
                if stuck and not was_stuck:
                    astar_teacher.reset_controller()     # a fresh decision at the start of a stuck stretch
                label = astar_teacher.compute_trajectory_20d(obs[1], obs[2], robot_x=env.robot_x, robot_y=env.robot_y,
                                                             robot_yaw=env.robot_yaw).astype(np.float32)
            elif assist_on:
                astar_teacher.observe(obs[1], env.robot_x, env.robot_y, env.robot_yaw)
            eps = np.random.normal(0.0, noise, size=6).astype(np.float32) if noise > 0.0 else np.zeros(6, np.float32)
            eps[1::2] *= 0.62
            a = np.clip(a_pol + eps, -1.0, 1.0)
        if assisted:
            drive_left -= 1
            if drive_left == 0:
                last_end = step
        was_stuck = stuck
        n_drove += int(assisted)
        n_stuck += int(stuck)
        assisted_rows.append(1.0 if assisted else (STUCK_W if stuck else (DAGGER_W if assist_on else 0.0)))
        a = a.astype(np.float32)
        a[1::2] = np.clip(a[1::2], -0.62, 0.62)
        obs, r, done, info = env.step(a)
        visit = np.asarray(info.get("visit_feat", zero_visit), dtype=np.float32)
        acts.append(a)
        labels.append(label)
        rews.append(np.asarray(r, dtype=np.float32))
        terms.append(1.0 if info.get("terminal", False) else 0.0)
        o_depth.append(obs[0])
        o_lidar.append(obs[1])
        o_goal.append(obs[2])
        o_tilt.append(obs[3])
        o_prop.append(obs[4])
        o_mem.append(h_out)
        o_geo.append(np.asarray(info.get("geo_dir", (1.0, 0.0)), dtype=np.float32))
        o_visit.append(visit)
        ret += float(info.get("scalar_reward", 0.0))
        if done:
            break
    env._publish_cmd_vel(0.0, 0.0)
    ep = {
        "depth": np.asarray(o_depth, dtype=np.uint8),
        "lidar": np.asarray(o_lidar, dtype=np.float16),
        "goal": np.asarray(o_goal, dtype=np.float32),
        "tilt": np.asarray(o_tilt, dtype=np.float32),
        "proprio": np.asarray(o_prop, dtype=np.float32),
        "mem": np.asarray(o_mem, dtype=np.float16),
        "geo_dir": np.asarray(o_geo, dtype=np.float32),
        "visit": np.asarray(o_visit, dtype=np.float32),
        "action": np.asarray(acts, dtype=np.float32),
        "teacher_u": np.asarray(labels, dtype=np.float32),
        "reward": np.asarray(rews, dtype=np.float32),
        "terminal": np.asarray(terms, dtype=np.float32),
        "assist": np.asarray(assisted_rows, dtype=np.float32),
        "is_teacher": mode.startswith("teacher"),
        "phase": int(phase),
    }
    summary = {
        "phase": int(phase), "mode": mode, "steps": int(step), "reason": info.get("reason", "?"),
        "assists": int(n_assist), "assist_steps": int(n_drove), "stuck_labels": int(n_stuck),
        "cut": info.get("cut"), "success": int(info.get("reason") == "goal_reached"),
        "rollover": int(info.get("reason") == "rollover"), "dist": round(float(info.get("goal_dist", 0.0)), 2),
        "return": round(ret, 3), "sim_s": round(0.3 * step, 1), "wall_s": round(time.time() - t0, 1),
        "lights": {k: round(float(v), 2) for k, v in (env.current_lights or {}).items()
                   if k in ("sun", "fill", "sun_el_deg")},
    }
    return ep, summary


# ------------------------------------------------------------------ chunk files (worker -> learner)
def save_episode_chunk(ep: dict, summary: dict, worker_id: int) -> str:
    os.makedirs(CHUNK_DIR, exist_ok=True)
    stamp = int(time.time() * 1000)
    tmp = os.path.join(CHUNK_DIR, f".tmp_w{worker_id}_{stamp}.npz")
    final = os.path.join(CHUNK_DIR, f"ep_w{worker_id}_{stamp}.npz")
    arrays = {k: v for k, v in ep.items() if isinstance(v, np.ndarray)}
    np.savez(tmp, is_teacher=np.array(bool(ep["is_teacher"])), phase=np.array(int(ep["phase"])),
             summary=np.array(json.dumps(summary)), **arrays)
    os.replace(tmp, final)
    return final


def ingest_chunks(replay, lock=None, max_files: int = 64):
    """Add every finished worker episode to the replay. Returns (n_episodes, n_transitions, summaries)."""
    files = sorted(glob.glob(os.path.join(CHUNK_DIR, "ep_w*.npz")))[:max_files]
    n_ep, n_tr, summaries = 0, 0, []
    for path in files:
        try:
            with np.load(path, allow_pickle=False) as z:
                ep = {k: z[k] for k in z.files if k not in ("is_teacher", "phase", "summary")}
                ep["is_teacher"] = bool(z["is_teacher"])
                ep["phase"] = int(z["phase"])
                summ = json.loads(str(z["summary"]))
            if lock is not None:
                with lock:
                    n = replay.add_episode(ep)
            else:
                n = replay.add_episode(ep)
            n_ep += 1
            n_tr += n
            summ["worker_file"] = os.path.basename(path)
            summaries.append(summ)
        except Exception as exc:                          # a broken chunk must not stop the learner
            summaries.append({"error": f"{os.path.basename(path)}: {exc}"})
        try:
            os.remove(path)
        except OSError:
            pass
    return n_ep, n_tr, summaries
