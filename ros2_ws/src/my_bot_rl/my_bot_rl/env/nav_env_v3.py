"""
v3 environment: the same courses, robot, controller and reward core as GazeboPerlinNavEnv (v2), but the policy sees
the world through the stereo pair instead of the depth camera.

Observation (same 5-tuple as v2, first entry changed):
  obs[0]  Z_tilde (32, 32) uint8 = round(255 * exp(-0.5 Z)) from the frozen stereo network (CPU), computed from the
          two L16 images of /stereo/left/image and /stereo/right/image (same sim stamp) through the camera response
          of env/stereo_camera.py
  obs[1..4] LiDAR 256, goal 2, tilt 2, proprio 16 (unchanged)

Per episode: a random sun and fill light (terrain/lighting.py); textured courses come from the terrain generators
when MY_BOT_RL_V3=1.

Reward and episode end (spec section 4 and invariant 3, with the review's time-out fix):
  * proximity: 2.5x in front and behind (sectors 6..9 and 0, 1, 14, 15);
  * mazes (phase >= 3): + 0.35 * delta cos(theta_geo) on r_goal, theta_geo being the angle between the heading and
    the geodesic descent direction;
  * death loops are cut by spatial novelty: 90 steps without entering a new 1 m cell or gaining 0.5 m of geodesic
    distance, while the current cell has been visited at least 3 times. This replaces v2's 80-step stuck window. The
    cut and the step limit are truncations: info["terminal"] is False, so the learner bootstraps through them, and
    they carry no reward of their own (CUT_PENALTY; v2's -3 until 2026-12-11).
  * info["geo_dir"]: unit geodesic descent direction in the robot frame at the new state (training-only target of
    L_mem,geo); env.current_geo_dir holds it for the first observation of an episode.
  * info["visit_feat"]: the 6 visit features of the new observation (visit_features below), computed after the novelty
    counter has counted the new cell; env.current_visit_feat holds the latest (after reset: the first observation's).
    The 6th, the novelty timer, is kept at 0 (VISIT_TIMER). The env always computes the features; the network reads
    them only with MY_BOT_RL_V3_VISIT_FEATURES=1.
"""

import collections
import math
import os
import random
import time

import numpy as np
import rclpy
import torch
from sensor_msgs.msg import Image
from std_msgs.msg import Float32MultiArray

from . import stereo_camera
from .nav_env import GazeboPerlinNavEnv, run_gz_service
from .reward import apply_deliberate_control, compute_step_reward
from ..model_v3.encoders import VISIT_DIM
from ..model_v3.stereo import StereoDepthEstimator
from ..paths import CKPT_DIR
from ..terrain import lighting

CKPT_DIR_V3 = os.path.abspath(os.path.expanduser(os.environ.get("MY_BOT_RL_CKPT_DIR_V3",
                                                                os.path.join(CKPT_DIR, "v3"))))
STEREO_CKPT = os.environ.get("MY_BOT_RL_STEREO_CKPT", os.path.join(CKPT_DIR_V3, "stereo_v3.pt"))
GEO_SHAPING = 0.35
NOVELTY_CELL_M = 1.0
NOVELTY_PATIENCE = 90
# Long paths get more patience. In P5b (2026-12-13) 69 % of w0 episodes ended in a novelty cut and none hit max_steps,
# while w0 reached the goal on 8-13 % of paths over 14 m: a long maze needs longer backtracking runs through visited
# cells. Patience grows 6 steps per metre past 11 m. The cap was 150 (20 m); in phase 6 a third of the paths are over
# 18 m and w0 plateaued at 23 % with 72 % novelty cuts, so since 2026-12-15 the cap is 240 (36 m and more).
NOVELTY_LONG_FROM_M = 11.0
NOVELTY_PER_M = 6.0
NOVELTY_PATIENCE_MAX = 240


def novelty_patience(path_m) -> int:
    try:
        p = float(path_m)
    except (TypeError, ValueError):
        return NOVELTY_PATIENCE
    if not math.isfinite(p) or p <= NOVELTY_LONG_FROM_M:
        return NOVELTY_PATIENCE
    return int(min(NOVELTY_PATIENCE_MAX, round(NOVELTY_PATIENCE + NOVELTY_PER_M * (p - NOVELTY_LONG_FROM_M))))

NOVELTY_MIN_VISITS = 3
NOVELTY_GEO_GAIN_M = 0.5
VISIT_PROBE_M = 1.0                                       # neighbour probes: one novelty cell away
VISIT_PROBE_ANGLES = (0.0, 0.5 * math.pi, -0.5 * math.pi, math.pi)   # ahead, left, right, behind (robot frame)
# NoveltyCut counts the steps spent in a cell, not the entries, and a straight pass through a 1 m cell at the 0.35 m/s
# reference speed takes ~10 macro-steps. A cap of 100 steps (~8 passes) keeps "how often was I there" (Tremaux: take
# the least-used way); a cap near one pass would only say "was I there".
VISIT_COUNT_CAP = 100
VISIT_LOG_CAP = math.log1p(VISIT_COUNT_CAP)
# The 6th feature, the novelty timer (steps without novelty / patience), stays 0. It reaches 1 only in the state where
# a novelty cut ends the episode. The learner bootstraps from that state (the cut is a truncation), but no transition
# ever starts there, so the critic can only extrapolate its value. With the timer as an input, the critic's Q fell from
# about -6.5 to -18 in 2.5 hours while the episode returns stayed flat (docs/EXPERIMENTS_V3.md, 5.2). An input that
# says how close a truncation is should not be observed when the learner bootstraps through it (Pardo et al. 2018,
# "Time Limits in Reinforcement Learning"). The slot stays, so the network shapes and the checkpoints do not change.
# (What made the timer pull Q down was the -3 cut penalty below: the timer told the critic exactly when it comes.)
VISIT_TIMER = False
# A truncation carries no reward of its own. v2 subtracted 3 from r_goal at a time-out or stuck cut, which fits a
# terminal time-out. Since the review the learner bootstraps through the cut, and the review kept the -3 because nothing
# in the observation said when the cut comes. The visit features say it: a high count in the current cell means the
# cut is near. The critic then expects the -3 from such states, and the bootstrap from the cut state, which looks the
# same, adds it again and again. Without the timer, Q still fell from -6.7 to -10.7 in 3 hours, most of it in the goal
# head and on the episodes that ended in a cut (docs/EXPERIMENTS_V3.md, 5.2). With no penalty the cut changes no
# target: the step before it is learned like any other step. Phases 1-5 ran with 3.0 until the evening of 2026-12-11.
CUT_PENALTY = 0.0


def load_stereo(path: str = STEREO_CKPT, threads: int = 1) -> StereoDepthEstimator:
    """Frozen stereo network on the CPU (eval, no gradients)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck.get("model", ck) if isinstance(ck, dict) else ck
    net = StereoDepthEstimator(variant="fixed")
    try:
        net.load_state_dict(sd, strict=True)
    except RuntimeError:
        net.load_stage0_state_dict(sd)
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    if threads > 0:
        torch.set_num_threads(int(threads))
    return net


class NoveltyCut:
    def __init__(self, cell=NOVELTY_CELL_M, patience=NOVELTY_PATIENCE, min_visits=NOVELTY_MIN_VISITS,
                 geo_gain=NOVELTY_GEO_GAIN_M):
        self.cell, self.patience, self.min_visits, self.geo_gain = cell, patience, min_visits, geo_gain
        self.reset(0.0, 0.0, 0.0)

    def reset(self, x: float, y: float, d_geo: float):
        self.visits = collections.Counter()
        self.visits[self._key(x, y)] += 1
        self.geo_ref = float(d_geo)
        self.since = 0

    def _key(self, x, y):
        return (int(math.floor(x / self.cell)), int(math.floor(y / self.cell)))

    def update(self, x: float, y: float, d_geo: float) -> bool:
        k = self._key(x, y)
        self.visits[k] += 1
        novel = self.visits[k] == 1
        if d_geo <= self.geo_ref - self.geo_gain:
            self.geo_ref = float(d_geo)
            novel = True
        self.since = 0 if novel else self.since + 1
        return self.since >= self.patience and self.visits[k] >= self.min_visits


def visit_features(novelty: NoveltyCut, x: float, y: float, yaw: float) -> np.ndarray:
    """
    The (6,) float32 explicit memory of where the robot has been, from the novelty counter's 1 m cells: the actor's
    GRU (4-step BPTT) cannot learn it, and most maze failures are novelty cuts while circling through visited cells.
      [0]    log1p(steps spent in the current cell) / log1p(VISIT_COUNT_CAP), at most 1
      [1..4] the same for the cell 1 m ahead, left, right and behind (heading yaw + 0, +pi/2, -pi/2, pi)
      [5]    0. With VISIT_TIMER: min(steps without novelty / patience, 1), how close the novelty cut is (see above)
    All six lie in [0, 1]. A cell never entered reads 0, and the current cell at least log1p(1) / log1p(100) = 0.15,
    so the all-zero rows of episodes recorded without the features stay recognisable.
    """
    v = novelty.visits

    def level(px, py):
        return min(math.log1p(v.get(novelty._key(px, py), 0)), VISIT_LOG_CAP) / VISIT_LOG_CAP

    f = [level(x, y)]
    for th in VISIT_PROBE_ANGLES:
        f.append(level(x + VISIT_PROBE_M * math.cos(yaw + th), y + VISIT_PROBE_M * math.sin(yaw + th)))
    f.append(min(novelty.since / float(novelty.patience), 1.0) if VISIT_TIMER else 0.0)
    return np.asarray(f, dtype=np.float32)


class GazeboStereoNavEnvV3(GazeboPerlinNavEnv):
    def __init__(self, max_steps_per_ep: int = 240, pool_size: int = 0, stereo_ckpt: str = STEREO_CKPT,
                 light_seed: int = None, stereo_threads: int = 1):
        super().__init__(max_steps_per_ep=max_steps_per_ep, pool_size=pool_size)
        self.destroy_subscription(self.depth_sub)           # no depth camera on the v3 robot
        self.stereo = load_stereo(stereo_ckpt, threads=stereo_threads)
        self.stereo_ckpt = stereo_ckpt
        self.left_sub = self.create_subscription(Image, "/stereo/left/image", lambda m: self._stereo_cb(0, m), 5)
        self.right_sub = self.create_subscription(Image, "/stereo/right/image", lambda m: self._stereo_cb(1, m), 5)
        self._frames = ({}, {})
        self._pair = None                                     # (stamp_ns, left bytes, right bytes)
        self._z_cache = (None, np.zeros((32, 32), dtype=np.uint8))
        self.latest_depth_u8 = np.zeros((32, 32), dtype=np.uint8)
        self.last_gain = 1.0
        self._light_rng = random.Random(light_seed)
        self.current_lights = None
        self.current_phase = 1
        self.current_geo_dir = np.array([1.0, 0.0], dtype=np.float32)
        self._prev_cos_geo = 1.0
        self._novelty = NoveltyCut()
        self.current_visit_feat = np.zeros(VISIT_DIM, dtype=np.float32)
        self.stereo_ms = 0.0
        self.z_pub = self.create_publisher(Image, "/rl/z_tilde", 2)   # what the policy sees (live monitor)

    # ------------------------------------------------------------------ stereo input
    def _stereo_cb(self, side: int, msg: Image):
        if msg.height == 0 or msg.width == 0:
            return
        stamp = int(msg.header.stamp.sec) * 1_000_000_000 + int(msg.header.stamp.nanosec)
        frames = self._frames[side]
        frames[stamp] = (bytes(msg.data), int(msg.height), int(msg.width))
        while len(frames) > 6:
            frames.pop(min(frames))
        other = self._frames[1 - side]
        if stamp in other and (self._pair is None or stamp > self._pair[0]):
            left, right = (frames[stamp], other[stamp]) if side == 0 else (other[stamp], frames[stamp])
            self._pair = (stamp, left, right)
            self.depth_seq += 1

    def _z_tilde(self) -> np.ndarray:
        if self._pair is None:
            return self._z_cache[1]
        if self._z_cache[0] == self._pair[0]:
            return self._z_cache[1]
        stamp, (ld, h, w), (rd, _, _) = self._pair
        il, ir, gain = stereo_camera.to_u8(stereo_camera.from_bytes_l16(ld, h, w),
                                           stereo_camera.from_bytes_l16(rd, h, w))
        t0 = time.perf_counter()
        with torch.no_grad():
            z = self.stereo.z_tilde_u8(torch.from_numpy(il).unsqueeze(0), torch.from_numpy(ir).unsqueeze(0))
        self.stereo_ms = 1000.0 * (time.perf_counter() - t0)
        z = z[0].numpy().copy()
        self._z_cache = (stamp, z)
        self.last_gain = float(gain)
        self.latest_depth_u8 = z
        msg = Image()
        msg.header.stamp.sec, msg.header.stamp.nanosec = int(stamp // 1_000_000_000), int(stamp % 1_000_000_000)
        msg.height, msg.width, msg.encoding, msg.step = 32, 32, "mono8", 32
        msg.data = z.tobytes()
        self.z_pub.publish(msg)
        return z

    def _get_obs(self):
        return (
            self._z_tilde().copy(),
            self.latest_lidar_256.copy(),
            self._get_goal_body_xy(),
            self._get_tilt_body_xy(),
            self._get_proprio_vec(),
        )

    # ------------------------------------------------------------------ geodesic direction
    def _geo_dir_body(self) -> np.ndarray:
        x, y, e = float(self.robot_x), float(self.robot_y), 0.15
        gx = (self._get_geo_dist(x + e, y) - self._get_geo_dist(x - e, y)) / (2.0 * e)
        gy = (self._get_geo_dist(x, y + e) - self._get_geo_dist(x, y - e)) / (2.0 * e)
        n = math.hypot(gx, gy)
        if not math.isfinite(n) or n < 1e-3:
            g = self._get_goal_body_xy()
            ng = float(np.linalg.norm(g))
            return (g / ng).astype(np.float32) if ng > 1e-6 else np.array([1.0, 0.0], dtype=np.float32)
        dxw, dyw = -gx / n, -gy / n
        c, s = math.cos(-self.robot_yaw), math.sin(-self.robot_yaw)
        return np.array([c * dxw - s * dyw, s * dxw + c * dyw], dtype=np.float32)

    # ------------------------------------------------------------------ episode
    def apply_random_lights(self) -> dict:
        p = lighting.random_lights(self._light_rng)
        ok = all(run_gz_service(svc, req_t, rep_t, req, timeout_ms=3000)
                 for svc, req_t, rep_t, req in lighting.cli_requests(p))
        p["applied"] = bool(ok)
        self.current_lights = p
        return p

    def reset(self, max_terrain_height: float = 0.14, phase: int = 1, seed: int = None, start_idx: int = None):
        self.apply_random_lights()                          # before the course: the first frame already has them
        self._pair = None
        obs = super().reset(max_terrain_height=max_terrain_height, phase=phase, seed=seed, start_idx=start_idx)
        self.current_phase = int(phase)
        self.current_geo_dir = self._geo_dir_body()
        self._prev_cos_geo = float(self.current_geo_dir[0])
        self._novelty.reset(self.robot_x, self.robot_y, self.prev_geo_dist)
        self._novelty.patience = novelty_patience(getattr(self, "current_graph_path_m", None))
        self.current_visit_feat = visit_features(self._novelty, self.robot_x, self.robot_y, self.robot_yaw)
        return obs

    def step(self, a_exec: np.ndarray):
        """3 fine (motor, steer) pairs at sim dt = 0.1 s over the 0.3 s macro-step (as v2), v3 reward and cuts."""
        self.step_idx += 1
        s0, d0 = self.scan_seq, self.depth_seq
        t_step_sim0 = self.sim_time
        self.prev_a_exec = np.asarray(a_exec[:6], dtype=np.float32).copy()
        act_msg = Float32MultiArray()
        act_msg.data = [float(x) for x in self.prev_a_exec]
        self.act_pub.publish(act_msg)
        for j in range(3):
            v_j, w_j, self.prev_motor, self.prev_steer = apply_deliberate_control(
                float(a_exec[2 * j]), float(a_exec[2 * j + 1]), self.prev_motor, self.prev_steer,
                self._get_cos_tilt())
            self._publish_cmd_vel(v_j, w_j)
            target_sim = t_step_sim0 + 0.10 * (j + 1)
            t_wall0 = time.time()
            while rclpy.ok():
                rclpy.spin_once(self, timeout_sec=0.005)
                if self.sim_time >= target_sim or (time.time() - t_wall0) >= 2.0:
                    break
        t_sync = time.time()
        while rclpy.ok() and (self.scan_seq <= s0 or self.depth_seq <= d0) and (time.time() - t_sync < 0.30):
            rclpy.spin_once(self, timeout_sec=0.005)

        curr_obs = self._get_obs()
        curr_goal_dist = float(math.hypot(self.goal_x - self.robot_x, self.goal_y - self.robot_y))
        curr_geo_dist = self._get_geo_dist(self.robot_x, self.robot_y)
        curr_cos_tilt = self._get_cos_tilt()
        geo_dir = self._geo_dir_body()
        cos_geo = float(geo_dir[0])

        self._pos_hist.append((float(self.robot_x), float(self.robot_y)))
        is_stalled = False
        if self.step_idx >= 6 and len(self._pos_hist) >= 6:
            ox, oy = self._pos_hist[0]
            is_stalled = math.hypot(self.robot_x - ox, self.robot_y - oy) < 0.12
        novelty_cut = self._novelty.update(self.robot_x, self.robot_y, curr_geo_dist)
        visit_feat = visit_features(self._novelty, self.robot_x, self.robot_y, self.robot_yaw)
        shaping = GEO_SHAPING * (cos_geo - self._prev_cos_geo) if self.current_phase >= 3 else 0.0

        reward_vec, done, info = compute_step_reward(
            prev_goal_dist=self.prev_goal_dist,
            curr_goal_dist=curr_goal_dist,
            prev_cos_tilt=self.prev_cos_tilt,
            curr_cos_tilt=curr_cos_tilt,
            curr_lidar_256=curr_obs[1],
            roll=self.robot_roll,
            pitch=self.robot_pitch,
            step_idx=self.step_idx,
            max_steps=self.active_max_steps,
            prev_geo_dist=self.prev_geo_dist,
            curr_geo_dist=curr_geo_dist,
            is_stalled=is_stalled,
            stuck_timeout=novelty_cut,
            rear_emphasis=True,
            goal_shaping=shaping,
            timeout_penalty=CUT_PENALTY,
        )
        if info["reason"] == "timeout":
            info["cut"] = "novelty" if (novelty_cut and self.step_idx < self.active_max_steps) else "max_steps"
        info["has_dead_end"] = self.current_has_dead_end
        info["geo_dir"] = geo_dir
        info["geo_shaping"] = float(shaping)
        info["visit_feat"] = visit_feat
        self.current_geo_dir = geo_dir
        self.current_visit_feat = visit_feat
        self._prev_cos_geo = cos_geo
        self.prev_goal_dist = curr_goal_dist
        self.prev_geo_dist = curr_geo_dist
        self.prev_cos_tilt = curr_cos_tilt
        return curr_obs, reward_vec, done, info
