#!/usr/bin/env python3
"""
Deployed Receding-Horizon 96-Token Recurrent-Memory Actor Policy Node (v2).
"""

import math
import os
import time
import numpy as np
import torch

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from geometry_msgs.msg import Pose, Twist
from sensor_msgs.msg import Image, Imu, JointState, LaserScan
from std_msgs.msg import Int32
from tf2_msgs.msg import TFMessage

from my_bot_rl.model.actor import ActorNetwork
from my_bot_rl.model.transformer import load_compatible_state_dict
from my_bot_rl.env.reward import (
    GOAL_X,
    GOAL_Y,
    MAX_STEER_RAD,
    MAX_VELOCITY,
    apply_deliberate_control,
    quat_to_rpy,
)
from my_bot_rl.env.nav_env import EXP_DECAY, FAR_M, NEAR_M, STEER_JOINT_NAMES, WHEEL_JOINT_NAMES
from my_bot_rl.paths import CKPT_DIR


DEFAULT_CKPT = os.path.join(CKPT_DIR, "best_actor.pt")


class RecedingHorizonPolicyNode(Node):
    def __init__(self, ckpt_path: str = None):
        super().__init__("receding_horizon_policy_node")
        self.declare_parameter("ckpt_path", DEFAULT_CKPT)
        if ckpt_path is None:
            ckpt_path = str(self.get_parameter("ckpt_path").value)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.actor = ActorNetwork(mlp_width=256).to(self.device)
        self.actor.eval()

        if os.path.exists(ckpt_path):
            ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
            state = ckpt["actor"] if "actor" in ckpt else ckpt
            info = load_compatible_state_dict(self.actor, state)
            self.get_logger().info(
                f"Loaded 96-token Memory Actor policy from {ckpt_path} on {self.device} "
                f"(loaded={info['loaded']}, partial={info['partial']})"
            )
        else:
            self.get_logger().warn(f"Checkpoint {ckpt_path} not found; running initialized weights.")

        self.cmd_pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.scan_sub = self.create_subscription(LaserScan, "/scan", self._scan_cb, 10)
        self.depth_sub = self.create_subscription(Image, "/depth_camera", self._depth_cb, 5)
        self.imu_sub = self.create_subscription(Imu, "/imu", self._imu_cb, 10)
        self.joint_sub = self.create_subscription(JointState, "/joint_states", self._joint_cb, 10)
        self.pose_sub = self.create_subscription(Pose, "/sim/robot_pose", self._pose_cb, 10)
        self.dyn_sub = self.create_subscription(TFMessage, "/sim/ground_truth_poses", self._dyn_cb, 10)
        self.ep_sub = self.create_subscription(Int32, "/course/episode_id", self._ep_cb, 10)

        self.depth_u8 = np.zeros((128, 128), dtype=np.uint8)
        self.lidar_256 = np.full((256,), 12.0, dtype=np.float32)
        self.wheel_omega = np.zeros((4,), dtype=np.float32)
        self.front_steer_ang = np.zeros((2,), dtype=np.float32)
        self.prev_a_exec = np.zeros((6,), dtype=np.float32)

        self.robot_x = -11.25
        self.robot_y = -5.70
        self.robot_roll = 0.0
        self.robot_pitch = 0.0
        self.robot_yaw = 0.0
        self.active = False
        self.current_ep = 0

        self.pending_substeps = []
        self.prev_motor = 0.0
        self.prev_steer = 0.0
        self.last_v_cmd = 0.0
        self.last_w_cmd = 0.0
        self.mem_curr = self.actor.init_memory(batch_size=1, device=self.device).float()
        self.last_log_time = 0.0

        self.timer = self.create_timer(0.10, self._control_tick)

    def _ep_cb(self, msg: Int32):
        if msg.data == 0:
            self.active = False
            self.pending_substeps.clear()
            self._pub_cmd(0.0, 0.0)
        elif msg.data != self.current_ep:
            self.current_ep = msg.data
            self.pending_substeps.clear()
            self.prev_a_exec.fill(0.0)
            self.prev_motor = 0.0
            self.prev_steer = 0.0
            with torch.no_grad():
                self.mem_curr = self.actor.init_memory(batch_size=1, device=self.device).float()
            self.active = True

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

    def _scan_cb(self, msg: LaserScan):
        raw = np.asarray(msg.ranges, dtype=np.float32)
        if len(raw) != 256:
            raw = raw[np.linspace(0, len(raw) - 1, 256).astype(np.int32)]
        too_close = np.isneginf(raw) | (np.isfinite(raw) & (raw < msg.range_min))
        valid = np.isfinite(raw) & (raw >= msg.range_min) & (raw <= msg.range_max)
        self.lidar_256 = np.where(
            valid, raw, np.where(too_close, float(msg.range_min), float(msg.range_max))
        ).astype(np.float32)

    def _depth_cb(self, msg: Image):
        h, w = msg.height, msg.width
        if h == 0 or w == 0:
            return
        d = np.frombuffer(msg.data, dtype=np.float32).reshape((h, w))
        too_close = np.isneginf(d) | (np.isfinite(d) & (d < NEAR_M))
        valid = np.isfinite(d) & (d >= NEAR_M) & (d <= FAR_M)
        exp_img = np.zeros((h, w), dtype=np.float32)
        exp_img[valid] = np.exp(-EXP_DECAY * (d[valid] - NEAR_M))
        exp_img[too_close] = 1.0
        self.depth_u8 = np.clip(exp_img * 255.0, 0.0, 255.0).astype(np.uint8)

    def _imu_cb(self, msg: Imu):
        q = msg.orientation
        if (q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w) > 0.5:
            self.robot_roll, self.robot_pitch, _ = quat_to_rpy(q.x, q.y, q.z, q.w)

    def _pose_cb(self, msg: Pose):
        self.robot_x = float(msg.position.x)
        self.robot_y = float(msg.position.y)
        q = msg.orientation
        self.robot_roll, self.robot_pitch, self.robot_yaw = quat_to_rpy(q.x, q.y, q.z, q.w)

    def _dyn_cb(self, msg: TFMessage):
        if not msg.transforms:
            return
        tf0 = msg.transforms[0]
        if abs(tf0.transform.translation.z) > 0.01:
            self.robot_x = float(tf0.transform.translation.x)
            self.robot_y = float(tf0.transform.translation.y)
            q = tf0.transform.rotation
            self.robot_roll, self.robot_pitch, self.robot_yaw = quat_to_rpy(q.x, q.y, q.z, q.w)

    def _pub_cmd(self, v: float, w: float):
        if not rclpy.ok():
            return
        self.last_v_cmd = float(v)
        self.last_w_cmd = float(w)
        cmd = Twist()
        cmd.linear.x = float(v)
        cmd.angular.z = float(w)
        self.cmd_pub.publish(cmd)

    def _build_proprio(self) -> np.ndarray:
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

    @torch.no_grad()
    def _control_tick(self):
        if not self.active:
            return

        if not self.pending_substeps:
            dx_w = GOAL_X - self.robot_x
            dy_w = GOAL_Y - self.robot_y
            c, s = math.cos(-self.robot_yaw), math.sin(-self.robot_yaw)
            g_body = np.array([c * dx_w - s * dy_w, s * dx_w + c * dy_w], dtype=np.float32)
            t_body = np.array(
                [-math.sin(self.robot_pitch), math.sin(self.robot_roll) * math.cos(self.robot_pitch)],
                dtype=np.float32,
            )
            p_vec = self._build_proprio()

            d_t = torch.from_numpy(self.depth_u8).unsqueeze(0).to(self.device)
            l_t = torch.from_numpy(self.lidar_256).unsqueeze(0).to(self.device)
            g_t = torch.from_numpy(g_body).unsqueeze(0).to(self.device)
            t_t = torch.from_numpy(t_body).unsqueeze(0).to(self.device)
            p_t = torch.from_numpy(p_vec).unsqueeze(0).to(self.device)

            _, a_exec, _, mem_out = self.actor(
                d_t, l_t, g_t, tilt_input=t_t, proprio_input=p_t, mem_in=self.mem_curr, save_attn=True
            )
            self.mem_curr = mem_out.float().detach()
            a_exec_np = a_exec.squeeze(0).cpu().numpy()
            self.prev_a_exec = a_exec_np[:6].astype(np.float32).copy()

            self.pending_substeps = [
                (float(a_exec_np[0]), float(a_exec_np[1])),
                (float(a_exec_np[2]), float(a_exec_np[3])),
                (float(a_exec_np[4]), float(a_exec_np[5])),
            ]

            now = time.time()
            if now - self.last_log_time >= 2.0:
                self.last_log_time = now
                dist = math.hypot(dx_w, dy_w)
                self.get_logger().info(
                    f"[Ep {self.current_ep}] pos=({self.robot_x:+.2f},{self.robot_y:+.2f}) goal_dist={dist:.2f}m "
                    f"a_exec[0]=(m={self.pending_substeps[0][0]:+.2f}, delta={self.pending_substeps[0][1]:+.2f})"
                )

        m_j, delta_j = self.pending_substeps.pop(0)
        cos_tilt = max(0.0, math.cos(self.robot_roll) * math.cos(self.robot_pitch))
        v_j, w_j, self.prev_motor, self.prev_steer = apply_deliberate_control(
            m_j, delta_j, self.prev_motor, self.prev_steer, cos_tilt
        )
        self._pub_cmd(v_j, w_j)


def main(args=None):
    rclpy.init(args=args)
    node = RecedingHorizonPolicyNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node._pub_cmd(0.0, 0.0)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
