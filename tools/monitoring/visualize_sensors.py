#!/usr/bin/env python3
"""
Live Multimodal Sensor Input Visualizer (LADAR, Goal Gaussian, Tilt Gaussian)
with live Episode Number & Controller Indicator (STUDENT vs TEACHER).

Displays the exact 256-ray polar & 8-octant signals fed into the 88-token Actor/Critic:
  1. Exponential LADAR proximity: r_tilde_k = exp(-0.5 * r_k)
  2. Circular Gaussian Goal:      p_goal_k  = exp(-d_circ^2 / (2 * sigma_goal^2))
  3. Circular Gaussian Tilt:      p_tilt_k  = exp(-d_circ^2 / (2 * sigma_tilt^2)), sigma = clip(350*cos^8(theta), 2, 350)

Run via:
  tools/monitoring/visualize_sensors.sh          # auto-detects training (domain 50) vs eval (domain 0)
"""

import json
import math
import os
import re
import subprocess
import time
import tkinter as tk
import numpy as np

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from geometry_msgs.msg import Pose
from sensor_msgs.msg import Imu, LaserScan
from std_msgs.msg import Int32
from tf2_msgs.msg import TFMessage

from my_bot_rl.env.reward import GOAL_X, GOAL_Y, quat_to_rpy


STATUS_PATH = "/tmp/training_status_8h.json"
LOG_CANDIDATES = ("/tmp/full_training_3h.log", "/tmp/resume_training.log", "/tmp/full_training_88tok.log")

ANGLES = np.linspace(-math.pi, math.pi * (255.0 / 256.0), 256, dtype=np.float32)
U_DIRS = np.stack([np.cos(ANGLES), np.sin(ANGLES)], axis=-1)  # (256, 2)
K_IDX = np.arange(256, dtype=np.float32)

ALPHA_LIDAR = 0.50
C_GOAL = 4.0
SIGMA_GOAL_MIN, SIGMA_GOAL_MAX = 2.0, 48.0
K_TILT, SIGMA_TILT_MIN, SIGMA_TILT_MAX = 10.0, 2.0, 350.0
TILT_EPS = K_TILT / SIGMA_TILT_MAX

_RE_SPAWN = re.compile(r"\[Episode #(\d+)(?:\s*\|\s*Start #(\d+))?\]")


def _tail_text(path: str, max_bytes: int = 8192) -> str:
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            sz = f.tell()
            f.seek(max(0, sz - max_bytes))
            return f.read().decode("utf-8", errors="ignore")
    except OSError:
        return ""


def _train_running() -> bool:
    try:
        out = subprocess.check_output(["pgrep", "-f", "my_bot_rl/train.py"], text=True)
        return bool(out.strip())
    except Exception:
        return False


class SensorVisualizerNode(Node):
    def __init__(self):
        super().__init__("sensor_input_visualizer")
        self.scan_sub = self.create_subscription(LaserScan, "/scan", self._scan_cb, 10)
        self.imu_sub = self.create_subscription(Imu, "/imu", self._imu_cb, 10)
        self.pose_sub = self.create_subscription(Pose, "/sim/robot_pose", self._pose_cb, 10)
        self.dyn_sub = self.create_subscription(TFMessage, "/sim/ground_truth_poses", self._dyn_cb, 10)
        self.ep_sub = self.create_subscription(Int32, "/course/episode_id", self._ep_cb, 10)

        self.lidar_256 = np.full((256,), 12.0, dtype=np.float32)
        self.robot_x = -7.5
        self.robot_y = -3.8
        self.robot_roll = 0.0
        self.robot_pitch = 0.0
        self.robot_yaw = 0.0
        self.pose_seen = False
        self.scan_count = 0
        self.eval_ep = 0

        self._last_meta_poll = 0.0
        self.ep_label = "Episode: --"
        self.controller_mode = "IDLE"  # "STUDENT", "TEACHER", "IDLE"
        self.controller_detail = "Waiting..."

    def _ep_cb(self, msg: Int32):
        self.eval_ep = int(msg.data)

    def _scan_cb(self, msg: LaserScan):
        raw = np.asarray(msg.ranges, dtype=np.float32)
        if len(raw) != 256:
            raw = raw[np.linspace(0, len(raw) - 1, 256).astype(np.int32)]
        valid = np.isfinite(raw) & (raw >= msg.range_min) & (raw <= msg.range_max)
        self.lidar_256 = np.where(valid, raw, float(msg.range_max)).astype(np.float32)
        self.scan_count += 1

    def _imu_cb(self, msg: Imu):
        q = msg.orientation
        if (q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w) > 0.5:
            self.robot_roll, self.robot_pitch, _ = quat_to_rpy(q.x, q.y, q.z, q.w)

    def _pose_cb(self, msg: Pose):
        self.robot_x = float(msg.position.x)
        self.robot_y = float(msg.position.y)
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
            q = tf0.transform.rotation
            self.robot_roll, self.robot_pitch, self.robot_yaw = quat_to_rpy(q.x, q.y, q.z, q.w)
            self.pose_seen = True

    def poll_episode_and_controller(self):
        now = time.time()
        if now - self._last_meta_poll < 0.5:
            return
        self._last_meta_poll = now

        # Case 0: Live Flagship Benchmark Eval (/tmp/flagship_eval_live.json)
        eval_meta_path = "/tmp/flagship_eval_live.json"
        if os.path.exists(eval_meta_path) and (now - os.path.getmtime(eval_meta_path)) < 60.0 and not _train_running():
            try:
                with open(eval_meta_path, "r", encoding="utf-8") as ef:
                    em = json.load(ef)
                self.ep_label = (
                    f"Phase {em.get('phase','?')}/5 · Run {em.get('trial','?')}/{em.get('trials_per_phase',5)} "
                    f"(#{em.get('global_ep','?')}/25 · S#{em.get('start_idx','?')})"
                )
                self.controller_mode = "STUDENT"
                self.controller_detail = f"FLAGSHIP ({em.get('ckpt_name','flagship_actor.pt')})"
                return
            except Exception:
                pass

        # Case 1: Live eval.launch.py (publishes /course/episode_id)
        if self.eval_ep > 0 and not _train_running():
            self.ep_label = f"Eval Episode #{self.eval_ep}"
            self.controller_mode = "STUDENT"
            self.controller_detail = "STUDENT (Pure Neural)"
            return

        # Case 2: Live training w0 (check training_status_8h.json + freshest training log)
        train_alive = _train_running()
        latest_log = None
        latest_mtime = 0.0
        for cand in LOG_CANDIDATES:
            if os.path.exists(cand):
                mt = os.path.getmtime(cand)
                if mt > latest_mtime:
                    latest_mtime = mt
                    latest_log = cand

        tail = _tail_text(latest_log) if latest_log else ""
        spawn_matches = _RE_SPAWN.findall(tail)
        env_ep_str = ""
        start_str = ""
        if spawn_matches:
            last_env_ep, last_start = spawn_matches[-1]
            env_ep_str = last_env_ep
            if last_start:
                start_str = f" · Start #{last_start}"

        st = None
        if os.path.exists(STATUS_PATH):
            try:
                with open(STATUS_PATH, "r", encoding="utf-8") as f:
                    st = json.load(f)
            except Exception:
                st = None

        if train_alive:
            # If training_status_8h.json has been written for this run (or TD3 Ep / Critic Calibration seen),
            # master w0 is in Stage 2+ where w0 runs 100% pure deterministic Student (neural actor).
            in_td3 = (
                (st is not None and (now - os.path.getmtime(STATUS_PATH)) < 180.0)
                or ("[TD3 Ep" in tail)
                or ("[Critic Calibration" in tail)
            )
            if in_td3:
                td3_ep = int(st.get("td3_episode", 0)) + 1 if st else (int(env_ep_str) if env_ep_str else 1)
                sr10 = st.get("last_10_success_rate_pct", None) if st else None
                sr_str = f" · SR10={sr10:.0f}%" if sr10 is not None else ""
                self.ep_label = f"TD3 Episode #{td3_ep}{start_str}{sr_str}"
                self.controller_mode = "STUDENT"
                self.controller_detail = "STUDENT (Pure Neural)"
            elif "[Stage 1 BC" in tail:
                self.ep_label = f"Stage 1 BC Pretrain (Ep #{env_ep_str or '?'})"
                self.controller_mode = "IDLE"
                self.controller_detail = "GPU PRETRAIN (Car Stopped)"
            else:
                self.ep_label = f"Warmup Episode #{env_ep_str or '1'}{start_str}"
                self.controller_mode = "TEACHER"
                self.controller_detail = "TEACHER (Warmup)"
        else:
            if self.scan_count > 0:
                self.ep_label = f"Episode #{self.eval_ep or env_ep_str or '--'}"
                self.controller_mode = "STUDENT"
                self.controller_detail = "STUDENT (Live)"
            else:
                self.ep_label = "Episode: --"
                self.controller_mode = "IDLE"
                self.controller_detail = "IDLE (Waiting for sim)"

    def compute_signals(self):
        lidar_exp = np.exp(-ALPHA_LIDAR * np.clip(self.lidar_256, 0.0, 12.0))
        min_r = float(np.min(self.lidar_256))

        dx_w = GOAL_X - self.robot_x
        dy_w = GOAL_Y - self.robot_y
        c, s = math.cos(-self.robot_yaw), math.sin(-self.robot_yaw)
        g_xy = np.array([c * dx_w - s * dy_w, s * dx_w + c * dy_w], dtype=np.float32)
        goal_dist = float(math.hypot(g_xy[0], g_xy[1]))
        goal_bearing_deg = math.degrees(math.atan2(g_xy[1], g_xy[0]))

        k_star_g = float(np.argmax(U_DIRS @ g_xy))
        diff_g = np.abs(K_IDX - k_star_g)
        d_circ_g = np.minimum(diff_g, 256.0 - diff_g)
        sigma_g = float(np.clip(C_GOAL * goal_dist, SIGMA_GOAL_MIN, SIGMA_GOAL_MAX))
        p_goal = np.exp(-(d_circ_g * d_circ_g) / (2.0 * sigma_g * sigma_g))

        t_xy = np.array(
            [-math.sin(self.robot_pitch), math.sin(self.robot_roll) * math.cos(self.robot_pitch)],
            dtype=np.float32,
        )
        sin_theta = min(1.0, math.hypot(float(t_xy[0]), float(t_xy[1])))
        tilt_rad = math.asin(sin_theta)
        tilt_deg = math.degrees(tilt_rad)

        k_star_t = float(np.argmax(U_DIRS @ t_xy))
        diff_t = np.abs(K_IDX - k_star_t)
        d_circ_t = np.minimum(diff_t, 256.0 - diff_t)
        sigma_t = float(np.clip(K_TILT / (tilt_rad + TILT_EPS), SIGMA_TILT_MIN, SIGMA_TILT_MAX))
        p_tilt = np.exp(-(d_circ_t * d_circ_t) / (2.0 * sigma_t * sigma_t))

        return {
            "lidar_exp": lidar_exp,
            "min_r": min_r,
            "p_goal": p_goal,
            "goal_dist": goal_dist,
            "goal_bearing_deg": goal_bearing_deg,
            "sigma_g": sigma_g,
            "p_tilt": p_tilt,
            "roll_deg": math.degrees(self.robot_roll),
            "pitch_deg": math.degrees(self.robot_pitch),
            "tilt_deg": tilt_deg,
            "sigma_t": sigma_t,
        }


def polar_points(cx: float, cy: float, radius: float, values: np.ndarray):
    r = values * radius
    xs = cx - r * np.sin(ANGLES)
    ys = cy - r * np.cos(ANGLES)
    pts = np.empty(512, dtype=np.float32)
    pts[0::2] = xs
    pts[1::2] = ys
    return pts.tolist()


def draw_polar_grid(canvas: tk.Canvas, cx: float, cy: float, radius: float, title: str, accent: str, title_y: float):
    for frac in (0.25, 0.50, 0.75, 1.0):
        rr = radius * frac
        color = "#3b4252" if frac < 1.0 else "#566074"
        canvas.create_oval(cx - rr, cy - rr, cx + rr, cy + rr, outline=color, width=1)

    for m in range(8):
        ang = -math.pi + m * (math.pi / 4.0)
        ex = cx - radius * math.sin(ang)
        ey = cy - radius * math.cos(ang)
        canvas.create_line(cx, cy, ex, ey, fill="#2e3440", dash=(2, 3))

    canvas.create_text(cx, cy - radius - 11, text="FRONT (0°)", fill="#d8dee9", font=("Monospace", 8, "bold"))
    canvas.create_text(cx, cy + radius + 11, text="REAR (±180°)", fill="#7b88a1", font=("Monospace", 8))
    canvas.create_text(cx - radius - 14, cy, text="L", fill="#7b88a1", font=("Monospace", 8, "bold"))
    canvas.create_text(cx + radius + 14, cy, text="R", fill="#7b88a1", font=("Monospace", 8, "bold"))
    canvas.create_text(cx, title_y, text=title, fill=accent, font=("Monospace", 10, "bold"))


def main():
    rclpy.init()
    node = SensorVisualizerNode()

    root = tk.Tk()
    root.title("my_bot_rl Live Neural Inputs: LADAR · Goal Gaussian · Tilt Gaussian")
    root.configure(bg="#15181e")
    root.resizable(False, False)

    W, H = 960, 602
    canvas = tk.Canvas(root, width=W, height=H, bg="#15181e", highlightthickness=0)
    canvas.pack()

    # Top Header Bar: Episode Number + Controller Badge (STUDENT vs TEACHER)
    canvas.create_rectangle(14, 8, W - 14, 44, fill="#1f242e", outline="#3b4252", width=1)
    txt_episode = canvas.create_text(
        30, 26, anchor="w", text="Episode: --", fill="#eceff4", font=("Monospace", 11, "bold")
    )
    badge_rect = canvas.create_rectangle(W - 290, 13, W - 24, 39, fill="#2e3440", outline="#4c566a", width=1)
    txt_controller = canvas.create_text(
        W - 157, 26, text="CONTROLLER: IDLE", fill="#d8dee9", font=("Monospace", 10, "bold")
    )

    # 3 polar panels across top row
    y_off = 42.0
    radius = 110.0
    cy = 166.0 + y_off
    title_y = 16.0 + y_off
    centers = [165.0, 480.0, 795.0]
    draw_polar_grid(canvas, centers[0], cy, radius, "1. Exponential LADAR exp(-0.5r)", "#ff9f43", title_y)
    draw_polar_grid(canvas, centers[1], cy, radius, "2. Goal Circular Gaussian", "#2ecc71", title_y)
    draw_polar_grid(canvas, centers[2], cy, radius, "3. Tilt Circular Gaussian (10 / θ)", "#38bdf8", title_y)

    poly_lidar = canvas.create_polygon([0, 0, 0, 0], fill="#4a2c10", outline="#ff9f43", width=2)
    poly_goal = canvas.create_polygon([0, 0, 0, 0], fill="#113b24", outline="#2ecc71", width=2)
    poly_tilt = canvas.create_polygon([0, 0, 0, 0], fill="#0f2f44", outline="#38bdf8", width=2)

    txt_lidar = canvas.create_text(centers[0], 302 + y_off, text="", fill="#ffcf99", font=("Monospace", 9))
    txt_goal = canvas.create_text(centers[1], 302 + y_off, text="", fill="#9be7bc", font=("Monospace", 9))
    txt_tilt = canvas.create_text(centers[2], 302 + y_off, text="", fill="#99e2ff", font=("Monospace", 9))

    # Bottom 1D 256-bin strip chart (8 octants aligned left-to-right)
    sx0, sy0, sw, sh = 50.0, 344.0 + y_off, 860.0, 172.0
    canvas.create_rectangle(sx0, sy0, sx0 + sw, sy0 + sh, fill="#1b1f27", outline="#4c566a")
    canvas.create_text(
        sx0 + sw * 0.5, sy0 - 12,
        text="Aligned 256-Ray / 8-Octant Input Vectors (-180° -> 0° Front -> +180°)  |  Orange=LADAR  Green=Goal  Cyan=Tilt",
        fill="#d8dee9",
        font=("Monospace", 9, "bold"),
    )
    for frac in (0.25, 0.50, 0.75):
        yy = sy0 + sh * (1.0 - frac)
        canvas.create_line(sx0, yy, sx0 + sw, yy, fill="#282e3a")
    canvas.create_text(sx0 - 18, sy0 + 4, text="1.0", fill="#7b88a1", font=("Monospace", 8))
    canvas.create_text(sx0 - 18, sy0 + sh * 0.5, text="0.5", fill="#7b88a1", font=("Monospace", 8))
    canvas.create_text(sx0 - 18, sy0 + sh - 4, text="0.0", fill="#7b88a1", font=("Monospace", 8))

    for m in range(9):
        xx = sx0 + (m / 8.0) * sw
        canvas.create_line(xx, sy0, xx, sy0 + sh, fill="#353c4c", dash=(2, 3))
        if m < 8:
            canvas.create_text(
                sx0 + ((m + 0.5) / 8.0) * sw,
                sy0 + sh + 13,
                text=f"Oct {m + 1}",
                fill="#8892a6",
                font=("Monospace", 8),
            )

    line_tilt = canvas.create_line(0, 0, 0, 0, fill="#38bdf8", width=2)
    line_goal = canvas.create_line(0, 0, 0, 0, fill="#2ecc71", width=2)
    line_lidar = canvas.create_line(0, 0, 0, 0, fill="#ff9f43", width=2)
    status_txt = canvas.create_text(W * 0.5, H - 12, text="Waiting for ROS 2 topics...", fill="#9aa5b8", font=("Monospace", 9))

    strip_xs = sx0 + (K_IDX / 255.0) * sw
    running = [True]

    badge_colors = {
        "STUDENT": ("#124529", "#2ecc71", "#a3f7c4"),
        "TEACHER": ("#5c330a", "#ff9f43", "#ffd8a8"),
        "IDLE": ("#2e3440", "#566074", "#d8dee9"),
    }

    def to_strip_pts(vals: np.ndarray):
        ys = sy0 + sh * (1.0 - np.clip(vals, 0.0, 1.0))
        pts = np.empty(512, dtype=np.float32)
        pts[0::2] = strip_xs
        pts[1::2] = ys
        return pts.tolist()

    def on_close():
        running[0] = False
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_close)

    def refresh():
        if not running[0] or not rclpy.ok():
            try:
                root.destroy()
            except Exception:
                pass
            return

        try:
            for _ in range(8):
                rclpy.spin_once(node, timeout_sec=0.0)
        except (KeyboardInterrupt, ExternalShutdownException):
            on_close()
            return

        node.poll_episode_and_controller()
        bg_c, out_c, fg_c = badge_colors.get(node.controller_mode, badge_colors["IDLE"])
        canvas.itemconfigure(txt_episode, text=node.ep_label)
        canvas.itemconfigure(badge_rect, fill=bg_c, outline=out_c)
        canvas.itemconfigure(txt_controller, text=f"CONTROL: {node.controller_detail}", fill=fg_c)

        sig = node.compute_signals()
        canvas.coords(poly_lidar, *polar_points(centers[0], cy, radius, sig["lidar_exp"]))
        canvas.coords(poly_goal, *polar_points(centers[1], cy, radius, sig["p_goal"]))
        canvas.coords(poly_tilt, *polar_points(centers[2], cy, radius, sig["p_tilt"]))

        canvas.coords(line_tilt, *to_strip_pts(sig["p_tilt"]))
        canvas.coords(line_goal, *to_strip_pts(sig["p_goal"]))
        canvas.coords(line_lidar, *to_strip_pts(sig["lidar_exp"]))

        canvas.itemconfigure(
            txt_lidar,
            text=f"min_r={sig['min_r']:.2f}m  max_prox={float(sig['lidar_exp'].max()):.2f}",
        )
        canvas.itemconfigure(
            txt_goal,
            text=f"dist={sig['goal_dist']:.2f}m  ang={sig['goal_bearing_deg']:+.0f}°  σ={sig['sigma_g']:.1f}",
        )
        canvas.itemconfigure(
            txt_tilt,
            text=f"tilt={sig['tilt_deg']:.1f}° (R={sig['roll_deg']:+.1f}° P={sig['pitch_deg']:+.1f}°) σ={sig['sigma_t']:.1f}",
        )
        canvas.itemconfigure(
            status_txt,
            text=(
                f"pos=({node.robot_x:+.2f}, {node.robot_y:+.2f})  yaw={math.degrees(node.robot_yaw):+.0f}°  "
                f"scans={node.scan_count}"
            ),
        )
        root.after(33, refresh)

    root.after(33, refresh)
    try:
        root.mainloop()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
