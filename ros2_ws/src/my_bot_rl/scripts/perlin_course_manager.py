#!/usr/bin/env python3
"""
Procedural 3D Perlin-Noise Terrain Manager for Live GUI Evaluation (eval.launch.py).
Spawns a fresh 3D Perlin-noise terrain mesh (.obj) + rock outcrops & overhangs on startup
and whenever my_bot reaches Point B (+4.0, 0.0).
"""

import math
import random
import threading
import time

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from geometry_msgs.msg import Pose, Twist
from std_msgs.msg import Int32
from tf2_msgs.msg import TFMessage

from my_bot_rl.env.nav_env import COURSE_MODEL_NAME, ROBOT_NAME, START_Z, WORLD_NAME, run_gz_service
from my_bot_rl.env.reward import GOAL_TOLERANCE, GOAL_X, GOAL_Y, quat_to_rpy

# Same termination rules as v2 training (nav_env + reward.py): 260 macro-steps x 0.3 s = 78.0 s sim, 46 deg rollover
EVAL_TIMEOUT_SIM_S = 260 * 0.3
ROLLOVER_RAD = math.radians(46.0)
from my_bot_rl.terrain.perlin import START_X, START_Y, generate_perlin_terrain_episode


class PerlinCourseManager(Node):
    def __init__(self):
        super().__init__("perlin_course_manager")
        self.episode_pub = self.create_publisher(Int32, "/course/episode_id", 10)
        self.cmd_pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.pose_sub = self.create_subscription(Pose, "/sim/robot_pose", self._pose_cb, 10)
        self.dyn_sub = self.create_subscription(TFMessage, "/sim/ground_truth_poses", self._dyn_cb, 10)

        self.robot_x = None
        self.robot_y = None
        self.robot_seen = False

        self.episode_id = 0
        self.active_episode = 0
        self.episode_start_time = 0.0
        self.resetting = True
        self.roll = 0.0
        self.pitch = 0.0
        self.results = []  # (success, sim_time_s, reason)

        self.create_timer(0.2, self._publish_state)
        self.create_timer(0.15, self._check_goal)
        threading.Thread(target=self._initial_setup, daemon=True).start()

    def _pose_cb(self, msg: Pose):
        self.robot_x = float(msg.position.x)
        self.robot_y = float(msg.position.y)
        self.robot_seen = True
        q = msg.orientation
        self.roll, self.pitch, _ = quat_to_rpy(q.x, q.y, q.z, q.w)

    def _dyn_cb(self, msg: TFMessage):
        if self.robot_seen or not msg.transforms:
            return
        tf0 = msg.transforms[0]
        if abs(tf0.transform.translation.z) > 0.01:
            self.robot_x = float(tf0.transform.translation.x)
            self.robot_y = float(tf0.transform.translation.y)
            self.robot_seen = True

    def _publish_state(self):
        if not rclpy.ok():
            return
        msg = Int32()
        msg.data = 0 if self.resetting else self.active_episode
        self.episode_pub.publish(msg)

    def _stop_robot(self, duration: float = 0.4):
        zero = Twist()
        t_end = time.time() + duration
        while time.time() < t_end and rclpy.ok():
            self.cmd_pub.publish(zero)
            time.sleep(0.05)

    def _initial_setup(self):
        while rclpy.ok() and not self.robot_seen:
            time.sleep(0.2)
        if not rclpy.ok():
            return
        time.sleep(0.6)
        self.start_new_episode(initial=True)

    def start_new_episode(self, initial: bool = False):
        self.resetting = True
        self._publish_state()
        self._stop_robot(0.4 if not initial else 0.2)
        if not initial:
            run_gz_service(
                f"/world/{WORLD_NAME}/remove",
                "gz.msgs.Entity",
                "gz.msgs.Boolean",
                f'name: "{COURSE_MODEL_NAME}" type: MODEL',
            )
            time.sleep(0.2)

        meta = generate_perlin_terrain_episode(episode_id=self.episode_id + 1, max_height=random.uniform(0.10, 0.18))
        run_gz_service(
            f"/world/{WORLD_NAME}/create",
            "gz.msgs.EntityFactory",
            "gz.msgs.Boolean",
            f'sdf_filename: "{meta["sdf_path"]}"',
        )
        sx, sy, syaw = meta["start_x"], meta["start_y"], meta["start_yaw"]
        qz = math.sin(0.5 * syaw)
        qw = math.cos(0.5 * syaw)
        req = (
            f'name: "{ROBOT_NAME}" '
            f'position {{ x: {sx:.4f} y: {sy:.4f} z: {START_Z} }} '
            f'orientation {{ x: 0.0 y: 0.0 z: {qz:.6f} w: {qw:.6f} }}'
        )
        for _ in range(2):
            run_gz_service(f"/world/{WORLD_NAME}/set_pose", "gz.msgs.Pose", "gz.msgs.Boolean", req)
            self._stop_robot(0.2)

        self.episode_id += 1
        self.active_episode = self.episode_id
        self.roll = 0.0
        self.pitch = 0.0
        self.episode_start_time = self._sim_now()
        self.resetting = False
        self._publish_state()
        self.get_logger().info(
            f"=== Perlin 3D Terrain Episode #{self.active_episode} STARTED "
            f"(max_z={meta['max_elevation_m']:.2f}m, dead_end_ratio={meta['dead_end_ratio']:.3f}) ==="
        )

    def _sim_now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _finish(self, success: bool, elapsed: float, reason: str, dist: float):
        self.results.append((success, elapsed, reason))
        n = len(self.results)
        tot = sum(r[0] for r in self.results)
        last = self.results[-10:]
        done_t = [r[1] for r in self.results if r[0]]
        avg_t = sum(done_t) / len(done_t) if done_t else float("nan")
        self.get_logger().info(
            f"[EVAL Ep {self.active_episode}] {reason.upper()} t={elapsed:.1f}s(sim) dist={dist:.2f}m | "
            f"pure-NN SR all={100.0*tot/n:.1f}% ({tot}/{n}) last10={100.0*sum(r[0] for r in last)/len(last):.0f}% "
            f"| avg completion={avg_t:.1f}s"
        )
        self.resetting = True
        threading.Thread(target=self.start_new_episode, args=(False,), daemon=True).start()

    def _check_goal(self):
        if self.resetting or not self.robot_seen:
            return
        dist = math.hypot(self.robot_x - GOAL_X, self.robot_y - GOAL_Y)
        elapsed = self._sim_now() - self.episode_start_time
        if dist <= GOAL_TOLERANCE:
            self._finish(True, elapsed, "goal_reached", dist)
        elif abs(self.roll) > ROLLOVER_RAD or abs(self.pitch) > ROLLOVER_RAD:
            self._finish(False, elapsed, "rollover", dist)
        elif elapsed > EVAL_TIMEOUT_SIM_S:
            self._finish(False, elapsed, "timeout", dist)


def main(args=None):
    rclpy.init(args=args)
    node = PerlinCourseManager()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
