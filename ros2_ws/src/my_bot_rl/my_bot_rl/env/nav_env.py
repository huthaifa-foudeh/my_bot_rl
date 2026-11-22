"""
Gym-Style ROS 2 Environment Node (GazeboPerlinNavEnv) — 4x Arena, 4 Random Starts, 3-Vector Rewards.

Strictly synchronized to simulation /clock so simulation time and network decision time
never drift out of sync (even when Gazebo GUI + depth camera viewer are open at sim speed).
"""

import math
import subprocess
import time
import numpy as np

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Pose, Twist
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Image, Imu, LaserScan
from tf2_msgs.msg import TFMessage

from .reward import (
    GOAL_X,
    GOAL_Y,
    apply_deliberate_control,
    compute_step_reward,
    motor_steer_to_cmd_vel,
    quat_to_rpy,
)
from ..terrain.perlin import START_POSITIONS, generate_perlin_terrain_episode


WORLD_NAME = "obstacle_course"
ROBOT_NAME = "my_bot"
COURSE_MODEL_NAME = "course_obstacles"
START_Z = 0.10

NEAR_M = 0.1
FAR_M = 10.0
EXP_DECAY = 0.80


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
    def __init__(self, max_steps_per_ep: int = 140, pool_size: int = 0):
        super().__init__("gazebo_perlin_nav_env")
        self.max_steps_per_ep = int(max_steps_per_ep)
        self.pool_size = int(pool_size)

        self.cmd_pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.scan_sub = self.create_subscription(LaserScan, "/scan", self._scan_cb, 10)
        self.depth_sub = self.create_subscription(Image, "/depth_camera", self._depth_cb, 5)
        self.imu_sub = self.create_subscription(Imu, "/imu", self._imu_cb, 10)
        self.pose_sub = self.create_subscription(Pose, "/sim/robot_pose", self._pose_cb, 10)
        self.dyn_sub = self.create_subscription(TFMessage, "/sim/ground_truth_poses", self._dyn_cb, 10)
        self.clock_sub = self.create_subscription(Clock, "/clock", self._clock_cb, 10)

        self.latest_depth_u8 = np.zeros((128, 128), dtype=np.uint8)
        self.latest_lidar_256 = np.full((256,), 12.0, dtype=np.float32)
        self.depth_seq = 0
        self.scan_seq = 0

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
        self.prev_goal_dist = 8.4
        self.prev_cos_tilt = 1.0
        self.current_start_idx = 0

    def _clock_cb(self, msg: Clock):
        self.sim_time = float(msg.clock.sec) + float(msg.clock.nanosec) * 1e-9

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
        """
        Strictly spin rclpy until simulation /clock advances by dt_sim.
        Uses generous max_wall_sec (2.5s) so sim time and network time never slip out of sync.
        """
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
        msg = Twist()
        msg.linear.x = float(v)
        msg.angular.z = float(w)
        self.cmd_pub.publish(msg)

    def _get_goal_body_xy(self) -> np.ndarray:
        dx_w = GOAL_X - self.robot_x
        dy_w = GOAL_Y - self.robot_y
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

    def _get_obs(self):
        return (
            self.latest_depth_u8.copy(),
            self.latest_lidar_256.copy(),
            self._get_goal_body_xy(),
            self._get_tilt_body_xy(),
        )

    def wait_until_ready(self):
        self.get_logger().info("Waiting for Gazebo sensors (/scan, /depth_camera, /sim/robot_pose, /clock)...")
        while rclpy.ok() and (not self.pose_seen or self.scan_seq == 0 or self.depth_seq == 0 or self.sim_time <= 0.0):
            rclpy.spin_once(self, timeout_sec=0.05)
        self.get_logger().info("Gazebo sensors ready.")

    def reset(self, max_terrain_height: float = 0.14, phase: int = 5):
        self.wait_until_ready()

        # 1. Stop robot cleanly
        for _ in range(4):
            self._publish_cmd_vel(0.0, 0.0)
            self._spin_for_sim_dt(0.04, max_wall_sec=0.5)

        # 2. Remove old terrain model
        if self.episode_id > 0:
            run_gz_service(
                f"/world/{WORLD_NAME}/remove",
                "gz.msgs.Entity",
                "gz.msgs.Boolean",
                f'name: "{COURSE_MODEL_NAME}" type: MODEL',
            )
            self._spin_for_sim_dt(0.10, max_wall_sec=0.5)

        # 3. Generate & spawn new high-res 20m x 12m 3D Perlin terrain mesh + pick 1 of 4 random starts
        self.episode_id += 1
        meta = generate_perlin_terrain_episode(
            episode_id=self.episode_id,
            max_height=max_terrain_height,
            pool_size=self.pool_size,
            phase=phase,
        )
        run_gz_service(
            f"/world/{WORLD_NAME}/create",
            "gz.msgs.EntityFactory",
            "gz.msgs.Boolean",
            f'sdf_filename: "{meta["sdf_path"]}"',
        )

        # 4. Teleport robot to the chosen quadrant start position facing the central Goal (0, 0)
        sx, sy, syaw = meta["start_x"], meta["start_y"], meta["start_yaw"]
        self.current_start_idx = meta["start_idx"]
        qz = math.sin(0.5 * syaw)
        qw = math.cos(0.5 * syaw)
        req = (
            f'name: "{ROBOT_NAME}" '
            f'position {{ x: {sx:.4f} y: {sy:.4f} z: {START_Z} }} '
            f'orientation {{ x: 0.0 y: 0.0 z: {qz:.6f} w: {qw:.6f} }}'
        )
        for _ in range(2):
            run_gz_service(
                f"/world/{WORLD_NAME}/set_pose",
                "gz.msgs.Pose",
                "gz.msgs.Boolean",
                req,
            )
            self._publish_cmd_vel(0.0, 0.0)
            self._spin_for_sim_dt(0.15, max_wall_sec=1.0)

        # Wait for fresh /scan and /depth_camera frames on the new terrain
        s0, d0 = self.scan_seq, self.depth_seq
        t_w = time.time()
        while rclpy.ok() and (self.scan_seq <= s0 or self.depth_seq <= d0) and (time.time() - t_w < 2.0):
            rclpy.spin_once(self, timeout_sec=0.01)

        self.step_idx = 0
        self.prev_motor = 0.0
        self.prev_steer = 0.0
        self.prev_goal_dist = float(math.hypot(GOAL_X - self.robot_x, GOAL_Y - self.robot_y))
        self.prev_cos_tilt = self._get_cos_tilt()
        self.get_logger().info(
            f"[Episode #{self.episode_id} | Phase {int(phase)}/5 | Start #{self.current_start_idx} ({sx:+.1f},{sy:+.1f})] "
            f"Spawned 20x12m Perlin mesh (tris={meta['num_triangles']}, max_z={meta['max_elevation_m']:.2f}m, "
            f"de={meta['dead_end_ratio']:.3f})"
        )
        return self._get_obs()

    def step(self, a_exec: np.ndarray):
        """
        Execute 3 fine (motor, steer) pairs spaced at exact sim-time dt = 0.1s over macro-step dT = 0.3s.
        """
        self.step_idx += 1
        s0, d0 = self.scan_seq, self.depth_seq
        t_step_sim0 = self.sim_time

        for j in range(3):
            m_j = float(a_exec[2 * j])
            d_j = float(a_exec[2 * j + 1])
            v_j, w_j, self.prev_motor, self.prev_steer = apply_deliberate_control(
                m_j, d_j, self.prev_motor, self.prev_steer, self._get_cos_tilt()
            )
            self._publish_cmd_vel(v_j, w_j)
            # Lock strictly to sim /clock (cumulative target so zero drift accumulates across the 3 sub-steps)
            target_sim = t_step_sim0 + 0.10 * (j + 1)
            t_wall0 = time.time()
            while rclpy.ok():
                rclpy.spin_once(self, timeout_sec=0.005)
                if self.sim_time >= target_sim:
                    break
                if (time.time() - t_wall0) >= 2.0:
                    break

        # Ensure at least one fresh LiDAR and depth frame arrived during the 0.3s macro-step
        t_sync = time.time()
        while rclpy.ok() and (self.scan_seq <= s0 or self.depth_seq <= d0) and (time.time() - t_sync < 0.25):
            rclpy.spin_once(self, timeout_sec=0.005)

        curr_obs = self._get_obs()
        curr_goal_dist = float(math.hypot(GOAL_X - self.robot_x, GOAL_Y - self.robot_y))
        curr_cos_tilt = self._get_cos_tilt()

        reward_vec, done, info = compute_step_reward(
            prev_goal_dist=self.prev_goal_dist,
            curr_goal_dist=curr_goal_dist,
            prev_cos_tilt=self.prev_cos_tilt,
            curr_cos_tilt=curr_cos_tilt,
            curr_lidar_256=curr_obs[1],
            roll=self.robot_roll,
            pitch=self.robot_pitch,
            step_idx=self.step_idx,
            max_steps=self.max_steps_per_ep,
        )
        self.prev_goal_dist = curr_goal_dist
        self.prev_cos_tilt = curr_cos_tilt
        return curr_obs, reward_vec, done, info
