"""
Gym-Style ROS 2 Environment Node (GazeboPerlinNavEnv v2 — 30m x 18m Arena, Dead Ends, Joint Proprioception).

- Subscribes to /joint_states to observe live 4-wheel angular velocities and 2 front wheel steering angles.
- Builds a 16-D Actuator + Proprioception vector (PROPRIO_DIM = 16):
    [0..5]  : previous macro-step executed actuator commands [m0, d0/0.62, m1, d1/0.62, m2, d2/0.62]
    [6..9]  : low-pass actuator state [prev_motor, prev_steer/0.62, last_v_cmd/0.48, last_w_cmd/1.50]
    [10..13]: 4 wheel angular velocities [w_FL, w_FR, w_RL, w_RR] / 10.0
    [14..15]: 2 front steering joint angles [steer_FL, steer_FR] / 0.65
- Strictly synchronized to simulation /clock.
"""

import collections
import concurrent.futures
import json
import math
import os
import subprocess
import time
import numpy as np

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Pose, Twist
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Image, Imu, JointState, LaserScan
from std_msgs.msg import Float32MultiArray
from tf2_msgs.msg import TFMessage

from .reward import (
    GOAL_X,
    GOAL_Y,
    MAX_STEER_RAD,
    MAX_VELOCITY,
    apply_deliberate_control,
    compute_step_reward,
    quat_to_rpy,
)
from ..terrain.map_source import generate_terrain_episode   # MY_BOT_RL_MAP_SOURCE=perlin|boxmaze|real|mix
from ..terrain.perlin import (
    MAX_CURRICULUM_PHASE,
    START_POSITIONS,
    phase_max_steps,
)


WORLD_NAME = "obstacle_course"
ROBOT_NAME = "my_bot"
COURSE_MODEL_NAME = "course_obstacles"
START_Z = 0.10

NEAR_M = 0.1
FAR_M = 10.0
EXP_DECAY = 0.80
PROPRIO_DIM = 16

WHEEL_JOINT_NAMES = (
    "front_left_wheel_joint",
    "front_right_wheel_joint",
    "rear_left_wheel_joint",
    "rear_right_wheel_joint",
)
STEER_JOINT_NAMES = (
    "front_left_wheel_steering_joint",
    "front_right_wheel_steering_joint",
)


def run_gz_service(service: str, reqtype: str, reptype: str, req: str, timeout_ms: int = 5000) -> bool:
    cmd = [
        "gz", "service",
        "-s", service,
        "--reqtype", reqtype,
        "--reptype", reptype,
        "--timeout", str(timeout_ms),
        "--req", req,
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_ms / 1000.0 + 3.0)
        return res.returncode == 0 and ("data: true" in res.stdout or res.stdout.strip() == "")
    except Exception:
        return False


class GazeboPerlinNavEnv(Node):
    def __init__(self, max_steps_per_ep: int = 240, pool_size: int = 0):
        super().__init__("gazebo_perlin_nav_env")
        self.max_steps_per_ep = int(max_steps_per_ep)
        self.active_max_steps = int(max_steps_per_ep)
        self.pool_size = int(pool_size)
        self._prefetch_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        self._prefetch_future = None
        self._prefetch_key = None

        self.cmd_pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.act_pub = self.create_publisher(Float32MultiArray, "/rl/action_exec", 10)
        self.scan_sub = self.create_subscription(LaserScan, "/scan", self._scan_cb, 10)
        self.depth_sub = self.create_subscription(Image, "/depth_camera", self._depth_cb, 5)
        self.imu_sub = self.create_subscription(Imu, "/imu", self._imu_cb, 10)
        self.joint_sub = self.create_subscription(JointState, "/joint_states", self._joint_cb, 10)
        self.pose_sub = self.create_subscription(Pose, "/sim/robot_pose", self._pose_cb, 10)
        self.dyn_sub = self.create_subscription(TFMessage, "/sim/ground_truth_poses", self._dyn_cb, 10)
        self.clock_sub = self.create_subscription(Clock, "/clock", self._clock_cb, 10)

        self.latest_depth_u8 = np.zeros((128, 128), dtype=np.uint8)
        self.latest_lidar_256 = np.full((256,), 12.0, dtype=np.float32)
        self.wheel_omega = np.zeros((4,), dtype=np.float32)
        self.front_steer_ang = np.zeros((2,), dtype=np.float32)
        self.prev_a_exec = np.zeros((6,), dtype=np.float32)
        self.prev_motor = 0.0
        self.prev_steer = 0.0
        self.last_v_cmd = 0.0
        self.last_w_cmd = 0.0

        self.depth_seq = 0
        self.scan_seq = 0
        self.joint_seq = 0

        self.robot_x = START_POSITIONS[0][0]
        self.robot_y = START_POSITIONS[0][1]
        self.robot_z = START_Z
        self.robot_roll = 0.0
        self.robot_pitch = 0.0
        self.robot_yaw = START_POSITIONS[0][2]
        self.pose_seen = False

        self.sim_time = 0.0
        self.episode_id = 0
        self.step_idx = 0
        self.goal_x = float(GOAL_X)
        self.goal_y = float(GOAL_Y)
        self.prev_goal_dist = 12.61
        self.prev_geo_dist = 12.61
        self.prev_cos_tilt = 1.0
        self._geo_xs = None
        self._geo_ys = None
        self._geo_grid = None
        self._pos_hist = collections.deque(maxlen=6)
        self._stuck_hist = collections.deque(maxlen=80)
        self.current_start_idx = 0
        self.current_has_dead_end = False
        self.current_num_dead_ends = 0
        self.current_graph_path_m = 12.61
        self.current_direct_dist_m = 12.61

    def _clock_cb(self, msg: Clock):
        self.sim_time = float(msg.clock.sec) + float(msg.clock.nanosec) * 1e-9

    def _joint_cb(self, msg: JointState):
        name_to_idx = {nm: i for i, nm in enumerate(msg.name)}
        n_pos = len(msg.position)
        n_vel = len(msg.velocity)
        for k, jn in enumerate(WHEEL_JOINT_NAMES):
            idx = name_to_idx.get(jn, -1)
            if 0 <= idx < n_vel and math.isfinite(msg.velocity[idx]):
                self.wheel_omega[k] = float(msg.velocity[idx])
        for k, jn in enumerate(STEER_JOINT_NAMES):
            idx = name_to_idx.get(jn, -1)
            if 0 <= idx < n_pos and math.isfinite(msg.position[idx]):
                self.front_steer_ang[k] = float(msg.position[idx])
        self.joint_seq += 1

    def _scan_cb(self, msg: LaserScan):
        raw = np.asarray(msg.ranges, dtype=np.float32)
        if len(raw) != 256:
            idx = np.linspace(0, len(raw) - 1, 256).astype(np.int32)
            raw = raw[idx]
        too_close = np.isneginf(raw) | (np.isfinite(raw) & (raw < msg.range_min))
        valid = np.isfinite(raw) & (raw >= msg.range_min) & (raw <= msg.range_max)
        self.latest_lidar_256 = np.where(
            valid, raw, np.where(too_close, float(msg.range_min), float(msg.range_max))
        ).astype(np.float32)
        self.scan_seq += 1

    def _depth_cb(self, msg: Image):
        h, w = msg.height, msg.width
        if h == 0 or w == 0:
            return
        depth = np.frombuffer(msg.data, dtype=np.float32).reshape((h, w))
        too_close = np.isneginf(depth) | (np.isfinite(depth) & (depth < NEAR_M))
        valid = np.isfinite(depth) & (depth >= NEAR_M) & (depth <= FAR_M)
        exp_img = np.zeros((h, w), dtype=np.float32)
        exp_img[valid] = np.exp(-EXP_DECAY * (depth[valid] - NEAR_M))
        exp_img[too_close] = 1.0
        gray = np.clip(exp_img * 255.0, 0.0, 255.0).astype(np.uint8)
        if (h, w) != (128, 128):
            ys = np.linspace(0, h - 1, 128).astype(np.int32)
            xs = np.linspace(0, w - 1, 128).astype(np.int32)
            gray = gray[np.ix_(ys, xs)]
        self.latest_depth_u8 = gray
        self.depth_seq += 1

    def _imu_cb(self, msg: Imu):
        q = msg.orientation
        if (q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w) > 0.5:
            self.robot_roll, self.robot_pitch, _ = quat_to_rpy(q.x, q.y, q.z, q.w)

    def _pose_cb(self, msg: Pose):
        self.robot_x = float(msg.position.x)
        self.robot_y = float(msg.position.y)
        self.robot_z = float(msg.position.z)
        q = msg.orientation
        self.robot_roll, self.robot_pitch, self.robot_yaw = quat_to_rpy(q.x, q.y, q.z, q.w)
        self.pose_seen = True

    def _dyn_cb(self, msg: TFMessage):
        if self.pose_seen or not msg.transforms:
            return
        tf0 = msg.transforms[0]
        if abs(tf0.transform.translation.z) > 0.01:
            self.robot_x = float(tf0.transform.translation.x)
            self.robot_y = float(tf0.transform.translation.y)
            self.robot_z = float(tf0.transform.translation.z)
            q = tf0.transform.rotation
            self.robot_roll, self.robot_pitch, self.robot_yaw = quat_to_rpy(q.x, q.y, q.z, q.w)
            self.pose_seen = True

    def _spin_for_sim_dt(self, dt_sim: float, max_wall_sec: float = 2.5):
        rclpy.spin_once(self, timeout_sec=0.005)
        t_sim_target = self.sim_time + dt_sim
        t_wall_start = time.time()
        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.005)
            if self.sim_time > 0.0 and self.sim_time >= t_sim_target:
                break
            if (time.time() - t_wall_start) >= max_wall_sec:
                break

    def _publish_cmd_vel(self, v: float, w: float):
        self.last_v_cmd = float(v)
        self.last_w_cmd = float(w)
        msg = Twist()
        msg.linear.x = float(v)
        msg.angular.z = float(w)
        self.cmd_pub.publish(msg)

    def _get_goal_body_xy(self) -> np.ndarray:
        dx_w = self.goal_x - self.robot_x
        dy_w = self.goal_y - self.robot_y
        c = math.cos(-self.robot_yaw)
        s = math.sin(-self.robot_yaw)
        gx_b = c * dx_w - s * dy_w
        gy_b = s * dx_w + c * dy_w
        return np.array([gx_b, gy_b], dtype=np.float32)

    def _get_tilt_body_xy(self) -> np.ndarray:
        tx = -math.sin(self.robot_pitch)
        ty = math.sin(self.robot_roll) * math.cos(self.robot_pitch)
        return np.array([tx, ty], dtype=np.float32)

    def _get_cos_tilt(self) -> float:
        return float(max(0.0, math.cos(self.robot_roll) * math.cos(self.robot_pitch)))

    def _get_geo_dist(self, x: float, y: float) -> float:
        """Smooth bilinear lookup on the 2D geodesic shortest-path distance field (training reward only)."""
        euc = float(math.hypot(self.goal_x - x, self.goal_y - y))
        if self._geo_grid is None or self._geo_xs is None or self._geo_ys is None:
            return euc
        xs = self._geo_xs
        ys = self._geo_ys
        dx = float(xs[1] - xs[0])
        dy = float(ys[1] - ys[0])
        fx = float(np.clip((x - float(xs[0])) / dx, 0.0, len(xs) - 1.0001))
        fy = float(np.clip((y - float(ys[0])) / dy, 0.0, len(ys) - 1.0001))
        ix = int(fx)
        iy = int(fy)
        tx = fx - ix
        ty = fy - iy
        g = self._geo_grid
        d00 = float(g[ix, iy])
        d10 = float(g[ix + 1, iy])
        d01 = float(g[ix, iy + 1])
        d11 = float(g[ix + 1, iy + 1])
        val = (1.0 - tx) * (1.0 - ty) * d00 + tx * (1.0 - ty) * d10 + (1.0 - tx) * ty * d01 + tx * ty * d11
        if not math.isfinite(val):
            return euc
        # Near the goal (<0.9m), blend cleanly to exact Euclidean distance
        if euc < 0.90:
            w = max(0.0, min(1.0, (euc - 0.30) / 0.60))
            return w * val + (1.0 - w) * euc
        return max(euc, val)

    def _get_proprio_vec(self) -> np.ndarray:
        """
        16-D vector containing all actuator commands/states, 4 wheel angular velocities,
        and 2 front wheel steering angles, scaled cleanly to O(1).
        """
        vec = np.array([
            self.prev_a_exec[0],
            self.prev_a_exec[1] / MAX_STEER_RAD,
            self.prev_a_exec[2],
            self.prev_a_exec[3] / MAX_STEER_RAD,
            self.prev_a_exec[4],
            self.prev_a_exec[5] / MAX_STEER_RAD,
            self.prev_motor,
            self.prev_steer / MAX_STEER_RAD,
            self.last_v_cmd / MAX_VELOCITY,
            self.last_w_cmd / 1.50,
            self.wheel_omega[0] / 10.0,
            self.wheel_omega[1] / 10.0,
            self.wheel_omega[2] / 10.0,
            self.wheel_omega[3] / 10.0,
            self.front_steer_ang[0] / 0.65,
            self.front_steer_ang[1] / 0.65,
        ], dtype=np.float32)
        return np.clip(vec, -3.0, 3.0)

    def _get_obs(self):
        return (
            self.latest_depth_u8.copy(),
            self.latest_lidar_256.copy(),
            self._get_goal_body_xy(),
            self._get_tilt_body_xy(),
            self._get_proprio_vec(),
        )

    def wait_until_ready(self):
        self.get_logger().info("Waiting for Gazebo sensors (/scan, /depth_camera, /joint_states, /sim/robot_pose, /clock)...")
        t0 = time.time()
        while rclpy.ok() and (
            not self.pose_seen
            or self.scan_seq == 0
            or self.depth_seq == 0
            or self.sim_time <= 0.0
            or (self.joint_seq == 0 and (time.time() - t0) < 6.0)
        ):
            rclpy.spin_once(self, timeout_sec=0.05)
        self.get_logger().info(f"Gazebo sensors ready (joint_seq={self.joint_seq}).")

    def reset(self, max_terrain_height: float = 0.14, phase: int = 1, seed: int = None, start_idx: int = None):
        self.wait_until_ready()

        # 1. Stop robot cleanly
        for _ in range(2):
            self._publish_cmd_vel(0.0, 0.0)
            self._spin_for_sim_dt(0.03, max_wall_sec=0.3)

        # 2. Remove old terrain model. Also on this process's first episode: a previous process (a restarted
        #    collector, a test script) may have left its course in the still-running Gazebo, and gz refuses to
        #    create a model whose name already exists, so the robot would silently drive in the stale course.
        #    Removing a model that does not exist only logs a harmless "not found" in gz.
        run_gz_service(
            f"/world/{WORLD_NAME}/remove",
            "gz.msgs.Entity",
            "gz.msgs.Boolean",
            f'name: "{COURSE_MODEL_NAME}" type: MODEL',
        )
        self._spin_for_sim_dt(0.06, max_wall_sec=0.3)

        # 3. Use background-prefetched 3D Perlin terrain mesh if ready for this phase (0s meshgen wait!)
        self.episode_id += 1
        meta = None
        if (
            self._prefetch_future is not None
            and self._prefetch_key == (self.episode_id, int(phase))
            and seed is None
            and start_idx is None
        ):
            try:
                meta = self._prefetch_future.result(timeout=30.0)
            except Exception:
                meta = None
        self._prefetch_future = None
        self._prefetch_key = None
        if meta is None:
            meta = generate_terrain_episode(
                episode_id=self.episode_id,
                max_height=max_terrain_height,
                seed=seed,
                start_idx=start_idx,
                pool_size=self.pool_size,
                phase=phase,
            )
        # 4. Teleport the robot to the new start BEFORE the new course exists: its old position may lie inside a
        #    wall of the new map, and the physics would fling it out (episode-start rollovers, robot in walls).
        sx, sy, syaw = meta["start_x"], meta["start_y"], meta["start_yaw"]
        qz = math.sin(0.5 * syaw)
        qw = math.cos(0.5 * syaw)
        req = (
            f'name: "{ROBOT_NAME}" '
            f'position {{ x: {sx:.4f} y: {sy:.4f} z: {START_Z} }} '
            f'orientation {{ x: 0.0 y: 0.0 z: {qz:.6f} w: {qw:.6f} }}'
        )
        run_gz_service(
            f"/world/{WORLD_NAME}/set_pose",
            "gz.msgs.Pose",
            "gz.msgs.Boolean",
            req,
        )
        run_gz_service(
            f"/world/{WORLD_NAME}/create",
            "gz.msgs.EntityFactory",
            "gz.msgs.Boolean",
            f'sdf_filename: "{meta["sdf_path"]}"',
        )

        # Kick off background mesh pre-generation for episode N+1 while episode N rolls out!
        if seed is None and start_idx is None and self.pool_size == 0:
            next_ep = self.episode_id + 1
            self._prefetch_key = (next_ep, int(phase))
            self._prefetch_future = self._prefetch_pool.submit(
                generate_terrain_episode,
                episode_id=next_ep,
                max_height=max_terrain_height,
                seed=None,
                start_idx=None,
                pool_size=self.pool_size,
                phase=int(phase),
            )

        # 5. Teleport green Goal marker to randomized (goal_x, goal_y) (the robot is already at its start)
        self.goal_x = float(meta.get("goal_x", GOAL_X))
        self.goal_y = float(meta.get("goal_y", GOAL_Y))
        self.current_start_idx = meta["start_idx"]
        self.current_has_dead_end = bool(meta.get("has_dead_end", False))
        self.current_num_dead_ends = int(meta.get("num_dead_end_tunnels", int(self.current_has_dead_end)))
        self.current_graph_path_m = float(meta.get("graph_path_m", math.hypot(self.goal_x - sx, self.goal_y - sy)))
        self.current_direct_dist_m = float(meta.get("direct_dist_m", math.hypot(self.goal_x - sx, self.goal_y - sy)))

        run_gz_service(
            f"/world/{WORLD_NAME}/set_pose",
            "gz.msgs.Pose",
            "gz.msgs.Boolean",
            f'name: "point_b_marker" position {{ x: {self.goal_x:.4f} y: {self.goal_y:.4f} z: 0.003 }}',
        )

        self._publish_cmd_vel(0.0, 0.0)
        self._spin_for_sim_dt(0.18, max_wall_sec=1.0)

        s0, d0 = self.scan_seq, self.depth_seq
        t_w = time.time()
        while rclpy.ok() and (self.scan_seq <= s0 or self.depth_seq <= d0) and (time.time() - t_w < 2.0):
            rclpy.spin_once(self, timeout_sec=0.01)
        # The pose topic can lag behind the teleport (one callback per spin_once, /clock floods the executor):
        # wait for a pose at the new start, or the first step's progress/tilt rewards use the previous episode's pose.
        t_w = time.time()
        while rclpy.ok() and math.hypot(self.robot_x - sx, self.robot_y - sy) > 0.35 and (time.time() - t_w < 3.0):
            rclpy.spin_once(self, timeout_sec=0.01)
        if math.hypot(self.robot_x - sx, self.robot_y - sy) > 0.35:
            self.get_logger().warn(
                f"robot pose ({self.robot_x:+.2f},{self.robot_y:+.2f}) is not at the start ({sx:+.2f},{sy:+.2f}) "
                "after the teleport")

        self.step_idx = 0
        self.active_max_steps = phase_max_steps(phase, path_m=self.current_graph_path_m)
        self.prev_a_exec.fill(0.0)
        self.prev_motor = 0.0
        self.prev_steer = 0.0
        self.last_v_cmd = 0.0
        self.last_w_cmd = 0.0
        self._geo_xs = meta.get("geo_xs", None)
        self._geo_ys = meta.get("geo_ys", None)
        self._geo_grid = meta.get("geo_dist_grid", None)
        self._pos_hist.clear()
        self._pos_hist.append((float(self.robot_x), float(self.robot_y)))
        self._stuck_hist.clear()
        self._stuck_hist.append((float(self.robot_x), float(self.robot_y)))
        self.prev_goal_dist = float(math.hypot(self.goal_x - self.robot_x, self.goal_y - self.robot_y))
        self.prev_geo_dist = self._get_geo_dist(self.robot_x, self.robot_y)
        self.prev_cos_tilt = self._get_cos_tilt()
        aw, ah = meta.get("arena_dims", (20.0, 12.0) if int(phase) <= 2 else (14.0, 14.0))
        map_kind = meta.get("map_kind") or ("v1 Perlin Arch" if int(phase) <= 2 else "v2 Organic Maze")
        geom = (f"boxes={meta['num_boxes']}" if meta.get("num_boxes") else f"tris={meta.get('num_triangles', 0)}")
        if os.environ.get("GZ_WORKER_ID", "0") == "0":
            try:
                topo_payload = {
                    "episode_id": int(self.episode_id),
                    "phase": int(phase),
                    "arena_dims": [float(aw), float(ah)],
                    "nodes_xy": meta.get("nodes_xy", []),
                    "adj_idx": meta.get("adj_idx", []),
                    "start_idx": int(self.current_start_idx),
                    "goal_idx": int(meta.get("goal_idx", -1)),
                    "start_xy": [round(float(sx), 3), round(float(sy), 3)],
                    "goal_xy": [round(float(self.goal_x), 3), round(float(self.goal_y), 3)],
                    "shortest_path_idx": meta.get("shortest_path_idx", []),
                    "graph_path_m": round(float(self.current_graph_path_m), 2),
                    "direct_dist_m": round(float(self.current_direct_dist_m), 2),
                    "max_steps": int(self.active_max_steps),
                    "num_dead_ends": int(self.current_num_dead_ends),
                    "ts": round(time.time(), 3),
                }
                tmp_topo = "/tmp/live_maze_topo_v2.json.tmp"
                with open(tmp_topo, "w", encoding="utf-8") as tf:
                    json.dump(topo_payload, tf)
                os.replace(tmp_topo, "/tmp/live_maze_topo_v2.json")
            except OSError:
                pass
        self.get_logger().info(
            f"[Episode #{self.episode_id} | Phase {int(phase)}/{MAX_CURRICULUM_PHASE} | "
            f"Start ({sx:+.1f},{sy:+.1f}) -> Goal ({self.goal_x:+.1f},{self.goal_y:+.1f}) | "
            f"d={self.current_direct_dist_m:.1f}m path={self.current_graph_path_m:.1f}m "
            f"max_steps={self.active_max_steps} DE_nodes={self.current_num_dead_ends}] "
            f"Spawned {aw:.0f}x{ah:.0f}m {map_kind} ({geom}, max_z={meta['max_elevation_m']:.2f}m)"
        )
        return self._get_obs()

    def step(self, a_exec: np.ndarray):
        """
        Execute 3 fine (motor, steer) pairs spaced at exact sim-time dt = 0.1s over macro-step dT = 0.3s.
        """
        self.step_idx += 1
        s0, d0 = self.scan_seq, self.depth_seq
        t_step_sim0 = self.sim_time
        self.prev_a_exec = np.asarray(a_exec[:6], dtype=np.float32).copy()
        act_msg = Float32MultiArray()
        act_msg.data = [float(x) for x in self.prev_a_exec]
        self.act_pub.publish(act_msg)

        for j in range(3):
            m_j = float(a_exec[2 * j])
            d_j = float(a_exec[2 * j + 1])
            v_j, w_j, self.prev_motor, self.prev_steer = apply_deliberate_control(
                m_j, d_j, self.prev_motor, self.prev_steer, self._get_cos_tilt()
            )
            self._publish_cmd_vel(v_j, w_j)
            target_sim = t_step_sim0 + 0.10 * (j + 1)
            t_wall0 = time.time()
            while rclpy.ok():
                rclpy.spin_once(self, timeout_sec=0.005)
                if self.sim_time >= target_sim:
                    break
                if (time.time() - t_wall0) >= 2.0:
                    break

        t_sync = time.time()
        while rclpy.ok() and (self.scan_seq <= s0 or self.depth_seq <= d0) and (time.time() - t_sync < 0.25):
            rclpy.spin_once(self, timeout_sec=0.005)

        curr_obs = self._get_obs()
        curr_goal_dist = float(math.hypot(self.goal_x - self.robot_x, self.goal_y - self.robot_y))
        curr_geo_dist = self._get_geo_dist(self.robot_x, self.robot_y)
        curr_cos_tilt = self._get_cos_tilt()

        self._pos_hist.append((float(self.robot_x), float(self.robot_y)))
        self._stuck_hist.append((float(self.robot_x), float(self.robot_y)))
        is_stalled = False
        if self.step_idx >= 6 and len(self._pos_hist) >= 6:
            ox, oy = self._pos_hist[0]
            if math.hypot(self.robot_x - ox, self.robot_y - oy) < 0.12:
                is_stalled = True
        stuck_timeout = False
        if self.step_idx >= 80 and len(self._stuck_hist) >= 80:
            xs_s = [p[0] for p in self._stuck_hist]
            ys_s = [p[1] for p in self._stuck_hist]
            if (max(xs_s) - min(xs_s)) < 0.25 and (max(ys_s) - min(ys_s)) < 0.25:
                stuck_timeout = True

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
            stuck_timeout=stuck_timeout,
        )
        info["has_dead_end"] = self.current_has_dead_end
        self.prev_goal_dist = curr_goal_dist
        self.prev_geo_dist = curr_geo_dist
        self.prev_cos_tilt = curr_cos_tilt
        return curr_obs, reward_vec, done, info
