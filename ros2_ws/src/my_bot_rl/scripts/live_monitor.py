#!/usr/bin/env python3
"""
Unified Live Monitoring Tool (live_monitor.py) — Resizable, High-Readability Dashboard for ros2_gazebo_v2.

- Freely resizable / maximizable window (Tkinter grid + dynamic canvas redraw + dynamic font scaling).
- Integrates:
    1. Top Banner: Active Curriculum Phase (+ Dead-End %), Global/TD3 Episode #, Active Phase Episode #,
       Start Quadrant & Dead-End status, and TEACHER vs STUDENT badge.
    2. Left Column: Live 128x128 Exponential Grayscale Depth Camera (smoothly scaled via Pillow) +
       Live /joint_states Proprioception & Actuator Telemetry (steering gauge, 4 wheel omegas, cmd_vel).
    3. Center Column: 3 Resizable Polar Sensor Rings (Exp LADAR, Goal Gaussian, Tilt Gaussian) +
       Resizable 256-Ray / 8-Octant Waveform Strip Chart.
    4. Right Column: Phase SR25 -> 80% Promotion Bar, Rolling Performance, Replay/Optimizer Health,
       3-Head 48-D Critic Q & Losses, 6-Way Layer-2 Cross-Modal Attention Bars, and Host RAM / GPU VRAM.
"""

import json
import math
import os
import subprocess
import time
import tkinter as tk
import tkinter.font as tkfont
import numpy as np

try:
    from PIL import Image as PilImage
    from PIL import ImageTk as PilImageTk
    HAS_PIL = True
except Exception:
    HAS_PIL = False

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from geometry_msgs.msg import Pose, Twist
from sensor_msgs.msg import Image, Imu, JointState, LaserScan
from std_msgs.msg import Float32MultiArray, Int32
from tf2_msgs.msg import TFMessage

from my_bot_rl.env.nav_env import EXP_DECAY, FAR_M, NEAR_M, STEER_JOINT_NAMES, WHEEL_JOINT_NAMES
from my_bot_rl.env.reward import (
    GOAL_X,
    GOAL_Y,
    MAX_STEER_RAD,
    MAX_VELOCITY,
    WHEEL_BASE,
    quat_to_rpy,
)


# v3 (stereo) training sets MY_BOT_RL_STATUS_PATH=/tmp/training_status_v3.json and
# MY_BOT_RL_MONITOR_DEPTH_TOPIC=/rl/z_tilde (the 32x32 stereo depth the policy sees, mono8).
STATUS_PATH = os.environ.get("MY_BOT_RL_STATUS_PATH", "/tmp/training_status_v2.json")
DEPTH_TOPIC = os.environ.get("MY_BOT_RL_MONITOR_DEPTH_TOPIC", "/depth_camera")
TOPO_PATH = "/tmp/live_maze_topo_v2.json"

ANGLES = np.linspace(-math.pi, math.pi * (255.0 / 256.0), 256, dtype=np.float32)
U_DIRS = np.stack([np.cos(ANGLES), np.sin(ANGLES)], axis=-1)
K_IDX = np.arange(256, dtype=np.float32)

ALPHA_LIDAR = 0.50
C_GOAL = 4.0
SIGMA_GOAL_MIN, SIGMA_GOAL_MAX = 2.0, 64.0
K_TILT, SIGMA_TILT_MIN, SIGMA_TILT_MAX = 10.0, 2.0, 350.0
TILT_EPS = K_TILT / SIGMA_TILT_MAX

BG_ROOT = "#12151b"
BG_CARD = "#191e28"
BG_WELL = "#101319"
BORDER = "#363f50"
FG_MAIN = "#eceff4"
FG_DIM = "#a5b1c5"


def _read_host_ram_gib() -> tuple[float, float]:
    try:
        mem_tot, mem_avail = 0.0, 0.0
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    mem_tot = float(line.split()[1]) / (1024.0 * 1024.0)
                elif line.startswith("MemAvailable:"):
                    mem_avail = float(line.split()[1]) / (1024.0 * 1024.0)
                if mem_tot > 0 and mem_avail > 0:
                    break
        return max(0.0, mem_tot - mem_avail), mem_tot
    except Exception:
        return 0.0, 0.0


def _read_gpu_and_gz() -> tuple[int, int, int, int]:
    vram_used, vram_tot, gpu_util, gz_cnt = 0, 8192, 0, 0
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"],
            text=True,
            timeout=0.4,
        ).strip()
        if out:
            parts = [p.strip() for p in out.splitlines()[0].split(",")]
            vram_used = int(parts[0])
            vram_tot = int(parts[1])
            gpu_util = int(parts[2])
    except Exception:
        pass
    try:
        p_out = subprocess.check_output(["pgrep", "-fc", "[g]z sim -r"], text=True, timeout=0.3).strip()
        gz_cnt = int(p_out)
    except Exception:
        gz_cnt = 0
    return vram_used, vram_tot, gpu_util, gz_cnt


class LiveMonitorNode(Node):
    def __init__(self):
        super().__init__("live_monitor_v2")
        self.depth_sub = self.create_subscription(Image, DEPTH_TOPIC, self._depth_cb, 5)
        self.chase_depth_sub = self.create_subscription(Image, "/chase_depth_camera", self._chase_depth_cb, 5)
        self.scan_sub = self.create_subscription(LaserScan, "/scan", self._scan_cb, 10)
        self.imu_sub = self.create_subscription(Imu, "/imu", self._imu_cb, 10)
        self.joint_sub = self.create_subscription(JointState, "/joint_states", self._joint_cb, 10)
        self.cmd_sub = self.create_subscription(Twist, "/cmd_vel", self._cmd_cb, 10)
        self.act_sub = self.create_subscription(Float32MultiArray, "/rl/action_exec", self._act_cb, 10)
        self.pose_sub = self.create_subscription(Pose, "/sim/robot_pose", self._pose_cb, 10)
        self.dyn_sub = self.create_subscription(TFMessage, "/sim/ground_truth_poses", self._dyn_cb, 10)
        self.ep_sub = self.create_subscription(Int32, "/course/episode_id", self._ep_cb, 10)

        self.latest_gray = np.zeros((128, 128), dtype=np.uint8)
        self.depth_stats = f"Waiting for {DEPTH_TOPIC}..."
        self.depth_frames = 0

        self.latest_chase_gray = np.zeros((128, 128), dtype=np.uint8)
        self.chase_depth_stats = "Waiting for /chase_depth_camera..."
        self.chase_depth_frames = 0

        self.lidar_256 = np.full((256,), 12.0, dtype=np.float32)
        self.scan_count = 0

        self.wheel_omega = np.zeros((4,), dtype=np.float32)
        self.front_steer = np.zeros((2,), dtype=np.float32)
        self.joint_count = 0
        self.cmd_v = 0.0
        self.cmd_w = 0.0
        self.action_seq6 = np.zeros((6,), dtype=np.float32)  # [m0, d0, m1, d1, m2, d2]
        self.has_raw_action_topic = False

        self.robot_x = -11.25
        self.robot_y = -5.70
        self.robot_roll = 0.0
        self.robot_pitch = 0.0
        self.robot_yaw = 0.0
        self.pose_seen = False
        self.eval_ep = 0

        self._last_poll = 0.0
        self._last_sys_poll = 0.0
        self.status_data = {}
        self.topo_data = {}
        self._topo_mtime = 0.0
        self.topo_ver = 0
        self.robot_trail = []
        self.header_left = "PHASE: --/8  |  EPISODE: #--  |  PHASE EP: #--"
        self.controller_mode = "IDLE"
        self.controller_detail = "Waiting for training / eval..."
        self.sys_health = (0.0, 14.0, 0, 8192, 0, 0)

    def _ep_cb(self, msg: Int32):
        self.eval_ep = int(msg.data)

    def _act_cb(self, msg: Float32MultiArray):
        if len(msg.data) >= 6:
            self.action_seq6[:] = np.asarray(msg.data[:6], dtype=np.float32)
            self.has_raw_action_topic = True

    def _cmd_cb(self, msg: Twist):
        v = float(msg.linear.x)
        w = float(msg.angular.z)
        self.cmd_v = v
        self.cmd_w = w
        if not self.has_raw_action_topic:
            cos_t = max(0.0, min(1.0, math.cos(self.robot_roll) * math.cos(self.robot_pitch)))
            theta = math.acos(cos_t)
            tilt_scale = max(0.50, min(1.0, 1.0 - theta))
            m_est = max(-1.0, min(1.0, v / max(1e-4, MAX_VELOCITY * tilt_scale)))
            if abs(v) > 1e-3:
                d_est = math.atan((w * WHEEL_BASE) / v)
            else:
                d_est = 0.5 * float(self.front_steer[0] + self.front_steer[1])
            d_est = max(-MAX_STEER_RAD, min(MAX_STEER_RAD, d_est))
            self.action_seq6[0:4] = self.action_seq6[2:6]
            self.action_seq6[4] = m_est
            self.action_seq6[5] = d_est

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
                self.front_steer[k] = float(msg.position[idx])
        self.joint_count += 1

    def _depth_cb(self, msg: Image):
        h, w = msg.height, msg.width
        if h == 0 or w == 0:
            return
        if msg.encoding in ("32FC1", ""):
            depth = np.frombuffer(msg.data, dtype=np.float32).reshape((h, w))
            too_close = np.isneginf(depth) | (np.isfinite(depth) & (depth < NEAR_M))
            valid = np.isfinite(depth) & (depth >= NEAR_M) & (depth <= FAR_M)
            exp_img = np.zeros((h, w), dtype=np.float32)
            exp_img[valid] = np.exp(-EXP_DECAY * (depth[valid] - NEAR_M))
            exp_img[too_close] = 1.0
            gray = np.clip(exp_img * 255.0, 0.0, 255.0).astype(np.uint8)
            if np.any(valid):
                d_min = float(np.min(depth[valid]))
                d_max = float(np.max(depth[valid]))
                c_val = depth[h // 2, w // 2]
                c_str = f"{c_val:.2f}m" if np.isfinite(c_val) else "inf"
                self.depth_stats = f"Min:{d_min:.2f}m  Ctr:{c_str}  Max:{d_max:.2f}m  (#{self.depth_frames + 1})"
            else:
                self.depth_stats = f"128x128 | No valid returns (#{self.depth_frames + 1})"
        else:
            gray = np.frombuffer(msg.data, dtype=np.uint8)[: h * w].reshape((h, w))
            self.depth_stats = f"{w}x{h} ({msg.encoding}) (#{self.depth_frames + 1})"

        if gray.shape != (128, 128):
            ys = np.linspace(0, gray.shape[0] - 1, 128).astype(np.int32)
            xs = np.linspace(0, gray.shape[1] - 1, 128).astype(np.int32)
            gray = gray[np.ix_(ys, xs)]
        self.latest_gray = gray
        self.depth_frames += 1

    def _chase_depth_cb(self, msg: Image):
        h, w = msg.height, msg.width
        if h == 0 or w == 0:
            return
        if msg.encoding in ("32FC1", ""):
            depth = np.frombuffer(msg.data, dtype=np.float32).reshape((h, w))
            too_close = np.isneginf(depth) | (np.isfinite(depth) & (depth < 0.30))
            valid = np.isfinite(depth) & (depth >= 0.30) & (depth <= FAR_M)
            exp_img = np.zeros((h, w), dtype=np.float32)
            exp_img[valid] = np.exp(-0.75 * (depth[valid] - 0.30))
            exp_img[too_close] = 1.0
            gray = np.clip(exp_img * 255.0, 0.0, 255.0).astype(np.uint8)
            if np.any(valid):
                d_min = float(np.min(depth[valid]))
                c_val = depth[h // 2, w // 2]
                c_str = f"{c_val:.2f}m" if np.isfinite(c_val) else "inf"
                self.chase_depth_stats = f"Min:{d_min:.2f}m Ctr:{c_str} (#{self.chase_depth_frames + 1})"
            else:
                self.chase_depth_stats = f"No returns (#{self.chase_depth_frames + 1})"
        else:
            gray = np.frombuffer(msg.data, dtype=np.uint8)[: h * w].reshape((h, w))
            self.chase_depth_stats = f"{w}x{h} (#{self.chase_depth_frames + 1})"

        if gray.shape != (128, 128):
            ys = np.linspace(0, gray.shape[0] - 1, 128).astype(np.int32)
            xs = np.linspace(0, gray.shape[1] - 1, 128).astype(np.int32)
            gray = gray[np.ix_(ys, xs)]
        self.latest_chase_gray = gray
        self.chase_depth_frames += 1

    def _scan_cb(self, msg: LaserScan):
        raw = np.asarray(msg.ranges, dtype=np.float32)
        if len(raw) != 256:
            raw = raw[np.linspace(0, len(raw) - 1, 256).astype(np.int32)]
        too_close = np.isneginf(raw) | (np.isfinite(raw) & (raw < msg.range_min))
        valid = np.isfinite(raw) & (raw >= msg.range_min) & (raw <= msg.range_max)
        self.lidar_256 = np.where(
            valid, raw, np.where(too_close, float(msg.range_min), float(msg.range_max))
        ).astype(np.float32)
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
        if not self.robot_trail:
            self.robot_trail.append((self.robot_x, self.robot_y))
        else:
            lx, ly = self.robot_trail[-1]
            d_step = math.hypot(self.robot_x - lx, self.robot_y - ly)
            if d_step > 2.5:
                # Episode teleport reset
                self.robot_trail = [(self.robot_x, self.robot_y)]
            elif d_step >= 0.14:
                self.robot_trail.append((self.robot_x, self.robot_y))
                if len(self.robot_trail) > 450:
                    self.robot_trail = self.robot_trail[-450:]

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

    def poll_telemetry(self):
        now = time.time()
        if now - self._last_sys_poll >= 2.0:
            self._last_sys_poll = now
            ram_u, ram_t = _read_host_ram_gib()
            vu, vt, gu, gzc = _read_gpu_and_gz()
            self.sys_health = (ram_u, ram_t, vu, vt, gu, gzc)

        if now - self._last_poll < 0.45:
            return
        self._last_poll = now

        if os.path.exists(TOPO_PATH):
            try:
                tm = os.path.getmtime(TOPO_PATH)
                if tm > self._topo_mtime:
                    with open(TOPO_PATH, "r", encoding="utf-8") as tf:
                        self.topo_data = json.load(tf)
                    self._topo_mtime = tm
                    self.topo_ver += 1
                    self.robot_trail = [(self.robot_x, self.robot_y)] if self.pose_seen else []
            except Exception:
                pass

        if os.path.exists(STATUS_PATH):
            try:
                mtime = os.path.getmtime(STATUS_PATH)
                if (now - mtime) < 600.0:
                    with open(STATUS_PATH, "r", encoding="utf-8") as sf:
                        st = json.load(sf)
                    self.status_data = st
                    ph = st.get("curriculum_phase", 1)
                    max_ph = st.get("max_curriculum_phase", 8)
                    de_pct = st.get("dead_end_prob_pct", ph * 10)
                    glob_ep = st.get("global_episode", 0)
                    td3_ep = st.get("td3_episode", 0)
                    ph_ep = st.get("phase_ep_count", 0)
                    n_de = st.get("current_num_dead_ends", 1 if st.get("current_has_dead_end", False) else 0)
                    s_idx = st.get("current_start_idx", 0)
                    ep_disp = f"#{td3_ep} (Abs #{glob_ep})" if td3_ep > 0 else f"Warmup #{glob_ep}"
                    self.header_left = (
                        f"PHASE: {ph}/{max_ph} (DE {de_pct}%/tun)  |  "
                        f"EPISODE: {ep_disp}  |  "
                        f"PHASE EP: #{ph_ep} (in P{ph})  |  "
                        f"S#{s_idx} · DE_tunnels={n_de}"
                    )
                    self.controller_mode = st.get("controller_mode", "STUDENT")
                    self.controller_detail = st.get("controller_detail", "STUDENT (96-Tok Memory RL)")
                    return
            except Exception:
                pass

        if self.eval_ep > 0:
            self.header_left = f"PHASE: 5/5 (EVAL)  |  EPISODE: #{self.eval_ep}  |  PHASE EP: #{self.eval_ep}"
            self.controller_mode = "STUDENT"
            self.controller_detail = "STUDENT (96-Tok Eval)"
        elif self.scan_count > 0:
            self.header_left = "PHASE: LIVE  |  EPISODE: #1  |  PHASE EP: #1"
            self.controller_mode = "STUDENT"
            self.controller_detail = "LIVE SIM"

    def compute_signals(self):
        lidar_exp = np.exp(-ALPHA_LIDAR * np.clip(self.lidar_256, 0.0, 12.0))
        min_r = float(np.min(self.lidar_256))

        dx_w = float(self.status_data.get("goal_x", GOAL_X)) - self.robot_x
        dy_w = float(self.status_data.get("goal_y", GOAL_Y)) - self.robot_y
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


def main(args=None):
    rclpy.init(args=args)
    node = LiveMonitorNode()

    root = tk.Tk()
    root.title("my_bot_rl v2 Unified Live Monitor — Depth Camera · 96-Token Sensors · Phase & Health Metrics")
    root.configure(bg=BG_ROOT)
    root.geometry("1480x840")
    root.minsize(1120, 680)
    root.resizable(True, True)

    # Dynamic font objects that scale cleanly as the user resizes/maximizes the window
    f_header = tkfont.Font(family="DejaVu Sans Mono", size=12, weight="bold")
    f_badge = tkfont.Font(family="DejaVu Sans Mono", size=11, weight="bold")
    f_title = tkfont.Font(family="DejaVu Sans Mono", size=11, weight="bold")
    f_body = tkfont.Font(family="DejaVu Sans Mono", size=10)
    f_body_bold = tkfont.Font(family="DejaVu Sans Mono", size=10, weight="bold")
    f_small = tkfont.Font(family="DejaVu Sans Mono", size=9, weight="bold")

    root.columnconfigure(0, weight=1)
    root.rowconfigure(0, weight=0)
    root.rowconfigure(1, weight=1)

    # ==================== TOP BANNER ====================
    hdr_frame = tk.Frame(root, bg="#1d2330", highlightbackground=BORDER, highlightthickness=1)
    hdr_frame.grid(row=0, column=0, sticky="ew", padx=10, pady=(10, 6))
    hdr_frame.columnconfigure(0, weight=1)
    hdr_frame.columnconfigure(1, weight=0)

    lbl_header = tk.Label(
        hdr_frame, text="PHASE: --/8  |  EPISODE: #--  |  PHASE EP: #--",
        bg="#1d2330", fg=FG_MAIN, font=f_header, anchor="w", padx=14, pady=8,
    )
    lbl_header.grid(row=0, column=0, sticky="ew")

    badge_frame = tk.Frame(hdr_frame, bg="#2e3440", highlightbackground="#566074", highlightthickness=2)
    badge_frame.grid(row=0, column=1, sticky="e", padx=12, pady=5)
    lbl_badge = tk.Label(
        badge_frame, text="MODE: WAITING", bg="#2e3440", fg="#d8dee9", font=f_badge, padx=12, pady=4,
    )
    lbl_badge.pack()

    # ==================== MAIN 3-COLUMN RESPONSIVE GRID ====================
    main_frame = tk.Frame(root, bg=BG_ROOT)
    main_frame.grid(row=1, column=0, sticky="nsew", padx=10, pady=(0, 10))
    main_frame.columnconfigure(0, weight=30, uniform="cols")
    main_frame.columnconfigure(1, weight=40, uniform="cols")
    main_frame.columnconfigure(2, weight=30, uniform="cols")
    main_frame.rowconfigure(0, weight=1)

    # -------------------- COLUMN 0: DEPTH CAMERAS (FRONT + CHASE) + PROPRIOCEPTION --------------------
    col0 = tk.Frame(main_frame, bg=BG_ROOT)
    col0.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
    col0.columnconfigure(0, weight=1)
    col0.rowconfigure(0, weight=40)
    col0.rowconfigure(1, weight=60)

    depth_card = tk.Frame(col0, bg=BG_CARD, highlightbackground=BORDER, highlightthickness=1)
    depth_card.grid(row=0, column=0, sticky="nsew", pady=(0, 6))
    depth_card.columnconfigure(0, weight=1, uniform="cams")
    depth_card.columnconfigure(1, weight=1, uniform="cams")
    depth_card.rowconfigure(1, weight=1)

    tk.Label(
        depth_card, text="Front Depth (Policy)",
        bg=BG_CARD, fg="#a3be8c", font=f_body_bold, pady=4,
    ).grid(row=0, column=0, sticky="ew")

    tk.Label(
        depth_card, text="Chase Depth (Overhead)",
        bg=BG_CARD, fg="#88c0d0", font=f_body_bold, pady=4,
    ).grid(row=0, column=1, sticky="ew")

    depth_canvas = tk.Canvas(depth_card, bg="#000000", highlightthickness=1, highlightbackground="#4c566a")
    depth_canvas.grid(row=1, column=0, sticky="nsew", padx=(8, 4), pady=2)
    depth_img_item = depth_canvas.create_image(64, 64, anchor="center")

    chase_canvas = tk.Canvas(depth_card, bg="#000000", highlightthickness=1, highlightbackground="#4c566a")
    chase_canvas.grid(row=1, column=1, sticky="nsew", padx=(4, 8), pady=2)
    chase_img_item = chase_canvas.create_image(64, 64, anchor="center")

    lbl_depth_stats = tk.Label(
        depth_card, text="Waiting...",
        bg=BG_CARD, fg="#d8dee9", font=f_small, pady=4,
    )
    lbl_depth_stats.grid(row=2, column=0, sticky="ew")

    lbl_chase_stats = tk.Label(
        depth_card, text="Waiting...",
        bg=BG_CARD, fg="#88c0d0", font=f_small, pady=4,
    )
    lbl_chase_stats.grid(row=2, column=1, sticky="ew")

    prop_card = tk.Frame(col0, bg=BG_CARD, highlightbackground=BORDER, highlightthickness=1)
    prop_card.grid(row=1, column=0, sticky="nsew")
    prop_card.columnconfigure(0, weight=1)
    prop_card.rowconfigure(3, weight=1)

    tk.Label(
        prop_card, text="Actuators, 6-D Decision & Proprioception",
        bg=BG_CARD, fg="#ebcb8b", font=f_title, pady=4,
    ).grid(row=0, column=0, sticky="ew")

    steer_canvas = tk.Canvas(prop_card, height=30, bg=BG_CARD, highlightthickness=0)
    steer_canvas.grid(row=1, column=0, sticky="ew", padx=10, pady=(0, 2))

    action_canvas = tk.Canvas(prop_card, height=136, bg=BG_CARD, highlightthickness=0)
    action_canvas.grid(row=2, column=0, sticky="ew", padx=10, pady=(2, 2))

    lbl_proprio = tk.Label(
        prop_card, text="", bg=BG_CARD, fg=FG_MAIN, font=f_body, justify="left", anchor="nw", padx=10, pady=2,
    )
    lbl_proprio.grid(row=3, column=0, sticky="nsew")

    # -------------------- COLUMN 1: 3 POLAR RINGS + 256-RAY STRIP CHART --------------------
    col1 = tk.Frame(main_frame, bg=BG_CARD, highlightbackground=BORDER, highlightthickness=1)
    col1.grid(row=0, column=1, sticky="nsew", padx=4)
    col1.columnconfigure(0, weight=1)
    col1.rowconfigure(0, weight=52)
    col1.rowconfigure(1, weight=48)

    polar_canvas = tk.Canvas(col1, bg=BG_CARD, highlightthickness=0)
    polar_canvas.grid(row=0, column=0, sticky="nsew", padx=6, pady=(6, 2))

    strip_canvas = tk.Canvas(col1, bg=BG_CARD, highlightthickness=0)
    strip_canvas.grid(row=1, column=0, sticky="nsew", padx=6, pady=(2, 6))

    # -------------------- COLUMN 2: PHASE BAR + BASE MAZE MAP + ATTENTION --------------------
    col2 = tk.Frame(main_frame, bg=BG_CARD, highlightbackground=BORDER, highlightthickness=1)
    col2.grid(row=0, column=2, sticky="nsew", padx=(6, 0))
    col2.columnconfigure(0, weight=1)
    col2.rowconfigure(2, weight=1)
    col2.rowconfigure(4, weight=0)

    tk.Label(
        col2, text="Live Progress & Base Maze Map",
        bg=BG_CARD, fg="#88c0d0", font=f_title, pady=5,
    ).grid(row=0, column=0, sticky="ew")

    sr25_canvas = tk.Canvas(col2, height=44, bg=BG_CARD, highlightthickness=0)
    sr25_canvas.grid(row=1, column=0, sticky="ew", padx=12, pady=(2, 4))

    topo_canvas = tk.Canvas(col2, bg=BG_CARD, highlightthickness=0)
    topo_canvas.grid(row=2, column=0, sticky="nsew", padx=8, pady=2)

    tk.Label(
        col2, text="96-Token Layer-2 Attention Share",
        bg=BG_CARD, fg="#b48ead", font=f_body_bold, anchor="w", padx=12, pady=2,
    ).grid(row=3, column=0, sticky="ew", pady=(4, 0))

    attn_canvas = tk.Canvas(col2, height=156, bg=BG_CARD, highlightthickness=0)
    attn_canvas.grid(row=4, column=0, sticky="ew", padx=12, pady=2)

    lbl_sys = tk.Label(
        col2, text="", bg=BG_CARD, fg=FG_DIM, font=f_body, justify="left", anchor="nw", padx=12, pady=4,
    )
    lbl_sys.grid(row=5, column=0, sticky="ew", pady=(0, 6))

    # ==================== DYNAMIC REDRAW HELPERS ====================
    polar_state = {
        "w": 0, "h": 0, "centers": [100.0, 300.0, 500.0], "cy": 130.0, "r": 80.0,
        "poly_lidar": None, "poly_goal": None, "poly_tilt": None,
        "txt_lidar": None, "txt_goal": None, "txt_tilt": None,
    }
    strip_state = {
        "w": 0, "h": 0, "sx0": 42.0, "sy0": 26.0, "sw": 400.0, "sh": 200.0,
        "xs": None, "line_tilt": None, "line_goal": None, "line_lidar": None,
    }
    topo_state = {
        "w": 0, "h": 0, "ver": -1,
        "ox": 10.0, "oy": 24.0, "mw": 200.0, "mh": 200.0,
        "aw": 14.0, "ah": 14.0,
        "trail_line": None, "robot_poly": None,
    }
    attn_specs = [
        ("Vis (64)", "#a3be8c", "visual_pct"),
        ("LADAR(8)", "#ff9f43", "lidar_pct"),
        ("Goal (8)", "#2ecc71", "goal_pct"),
        ("Tilt (8)", "#38bdf8", "tilt_pct"),
        ("Act  (4)", "#ebcb8b", "actuator_pct"),
        ("Mem  (4)", "#b48ead", "memory_pct"),
    ]
    attn_state = {"w": 0, "h": 0, "bars": []}
    sr25_state = {"w": 0, "h": 0, "fill": None, "txt": None, "x0": 4, "y0": 20, "bw": 200, "bh": 20}
    steer_state = {"w": 0, "h": 0, "bar": None, "cx": 150.0, "half": 100.0}
    action_specs = [
        ("m0", "motor", 1.0),
        ("δ0", "steer", MAX_STEER_RAD),
        ("m1", "motor", 1.0),
        ("δ1", "steer", MAX_STEER_RAD),
        ("m2", "motor", 1.0),
        ("δ2", "steer", MAX_STEER_RAD),
    ]
    action_state = {"w": 0, "h": 0, "bars": []}

    def rebuild_polar():
        w = max(300, polar_canvas.winfo_width())
        h = max(180, polar_canvas.winfo_height())
        if w == polar_state["w"] and h == polar_state["h"]:
            return
        polar_state["w"], polar_state["h"] = w, h
        polar_canvas.delete("all")

        col_w = w / 3.0
        centers = [col_w * 0.5, col_w * 1.5, col_w * 2.5]
        r = max(38.0, min(col_w * 0.38, (h - 78.0) * 0.44))
        cy = 34.0 + r + 14.0
        title_y = 14.0
        readout_y = min(h - 14.0, cy + r + 24.0)

        titles = [
            ("1. Exp LADAR", "#ff9f43"),
            ("2. Goal Gaussian", "#2ecc71"),
            ("3. Tilt Gaussian", "#38bdf8"),
        ]
        for idx, (ttl, acc) in enumerate(titles):
            cx = centers[idx]
            for frac in (0.25, 0.50, 0.75, 1.0):
                rr = r * frac
                col = "#333a48" if frac < 1.0 else "#566074"
                polar_canvas.create_oval(cx - rr, cy - rr, cx + rr, cy + rr, outline=col, width=1)
            for m in range(8):
                ang = -math.pi + m * (math.pi / 4.0)
                polar_canvas.create_line(
                    cx, cy, cx - r * math.sin(ang), cy - r * math.cos(ang), fill="#292f3b", dash=(2, 3)
                )
            polar_canvas.create_text(cx, cy - r - 10, text="FRONT", fill="#d8dee9", font=f_small)
            polar_canvas.create_text(cx, title_y, text=ttl, fill=acc, font=f_body_bold)

        polar_state["centers"] = centers
        polar_state["cy"] = cy
        polar_state["r"] = r
        polar_state["poly_lidar"] = polar_canvas.create_polygon([0, 0, 0, 0], fill="#4a2c10", outline="#ff9f43", width=2)
        polar_state["poly_goal"] = polar_canvas.create_polygon([0, 0, 0, 0], fill="#113b24", outline="#2ecc71", width=2)
        polar_state["poly_tilt"] = polar_canvas.create_polygon([0, 0, 0, 0], fill="#0f2f44", outline="#38bdf8", width=2)
        polar_state["txt_lidar"] = polar_canvas.create_text(centers[0], readout_y, text="", fill="#ffcf99", font=f_small)
        polar_state["txt_goal"] = polar_canvas.create_text(centers[1], readout_y, text="", fill="#9be7bc", font=f_small)
        polar_state["txt_tilt"] = polar_canvas.create_text(centers[2], readout_y, text="", fill="#99e2ff", font=f_small)

    def rebuild_strip():
        w = max(300, strip_canvas.winfo_width())
        h = max(140, strip_canvas.winfo_height())
        if w == strip_state["w"] and h == strip_state["h"]:
            return
        strip_state["w"], strip_state["h"] = w, h
        strip_canvas.delete("all")

        sx0, sy0 = 44.0, 28.0
        sw = max(100.0, w - 58.0)
        sh = max(60.0, h - 56.0)
        strip_canvas.create_rectangle(sx0, sy0, sx0 + sw, sy0 + sh, fill=BG_WELL, outline="#4c566a")
        strip_canvas.create_text(
            sx0 + sw * 0.5, 13.0,
            text="Aligned 256-Ray / 8-Octant (-180° -> 0° Front -> +180°) | Orange=LADAR  Green=Goal  Cyan=Tilt",
            fill=FG_MAIN, font=f_small,
        )
        for frac, lbl in ((1.0, "1.0"), (0.5, "0.5"), (0.0, "0.0")):
            yy = sy0 + sh * (1.0 - frac)
            strip_canvas.create_text(sx0 - 8, yy, text=lbl, anchor="e", fill=FG_DIM, font=f_small)
        for frac in (0.25, 0.50, 0.75):
            yy = sy0 + sh * (1.0 - frac)
            strip_canvas.create_line(sx0, yy, sx0 + sw, yy, fill="#242936")
        for m in range(9):
            xx = sx0 + (m / 8.0) * sw
            strip_canvas.create_line(xx, sy0, xx, sy0 + sh, fill="#2f3646", dash=(2, 3))
            if m < 8:
                strip_canvas.create_text(
                    sx0 + ((m + 0.5) / 8.0) * sw, sy0 + sh + 14,
                    text=f"Oct {m + 1}", fill=FG_DIM, font=f_small,
                )

        strip_state["sx0"], strip_state["sy0"], strip_state["sw"], strip_state["sh"] = sx0, sy0, sw, sh
        strip_state["xs"] = sx0 + (K_IDX / 255.0) * sw
        strip_state["line_tilt"] = strip_canvas.create_line(0, 0, 0, 0, fill="#38bdf8", width=2)
        strip_state["line_goal"] = strip_canvas.create_line(0, 0, 0, 0, fill="#2ecc71", width=2)
        strip_state["line_lidar"] = strip_canvas.create_line(0, 0, 0, 0, fill="#ff9f43", width=2)

    def _world_to_topo_xy(wx: float, wy: float) -> tuple[float, float]:
        aw = max(1.0, topo_state["aw"])
        ah = max(1.0, topo_state["ah"])
        px = topo_state["ox"] + ((wx + 0.5 * aw) / aw) * topo_state["mw"]
        py = topo_state["oy"] + ((0.5 * ah - wy) / ah) * topo_state["mh"]
        return px, py

    def rebuild_topo():
        w = max(180, topo_canvas.winfo_width())
        h = max(180, topo_canvas.winfo_height())
        if w == topo_state["w"] and h == topo_state["h"] and node.topo_ver == topo_state["ver"]:
            return
        topo_state["w"], topo_state["h"], topo_state["ver"] = w, h, node.topo_ver
        topo_canvas.delete("all")

        td = node.topo_data
        adims = td.get("arena_dims", [14.0, 14.0])
        aw = float(adims[0]) if len(adims) >= 2 else 14.0
        ah = float(adims[1]) if len(adims) >= 2 else 14.0
        topo_state["aw"], topo_state["ah"] = aw, ah

        pad_top, pad_bot, pad_side = 24.0, 22.0, 10.0
        avail_w = max(80.0, w - 2.0 * pad_side)
        avail_h = max(80.0, h - pad_top - pad_bot)
        scale = min(avail_w / aw, avail_h / ah)
        mw = aw * scale
        mh = ah * scale
        ox = 0.5 * (w - mw)
        oy = pad_top + 0.5 * (avail_h - mh)
        topo_state["ox"], topo_state["oy"], topo_state["mw"], topo_state["mh"] = ox, oy, mw, mh

        if td:
            ttl = (
                f"Base Maze Map (P{td.get('phase', '?')} · path={td.get('graph_path_m', 0):.1f}m · "
                f"DE={td.get('num_dead_ends', 0)})"
            )
        else:
            ttl = "Base Maze Topological Map (waiting for episode...)"
        topo_canvas.create_text(w * 0.5, 12.0, text=ttl, fill="#fbbf24", font=f_small)
        topo_canvas.create_rectangle(ox, oy, ox + mw, oy + mh, fill=BG_WELL, outline="#4c566a", width=1.5)

        # Subtle reference grid
        for k in range(1, 6):
            gx = ox + (k / 6.0) * mw
            gy = oy + (k / 6.0) * mh
            topo_canvas.create_line(gx, oy, gx, oy + mh, fill="#1b2130")
            topo_canvas.create_line(ox, gy, ox + mw, gy, fill="#1b2130")

        nodes_xy = td.get("nodes_xy", [])
        adj_idx = td.get("adj_idx", [])
        sp_idx = td.get("shortest_path_idx", [])
        s_idx = int(td.get("start_idx", -1))
        g_idx = int(td.get("goal_idx", -1))

        sp_edges = set()
        for a, b in zip(sp_idx[:-1], sp_idx[1:]):
            sp_edges.add((min(a, b), max(a, b)))

        # Draw all non-path edges first, then shortest path edges on top
        if nodes_xy and adj_idx:
            drawn = set()
            for u, nbrs in enumerate(adj_idx):
                if u >= len(nodes_xy):
                    continue
                x0, y0 = _world_to_topo_xy(nodes_xy[u][0], nodes_xy[u][1])
                for v in nbrs:
                    if v >= len(nodes_xy):
                        continue
                    ek = (min(u, v), max(u, v))
                    if ek in drawn:
                        continue
                    drawn.add(ek)
                    if ek in sp_edges:
                        continue
                    x1, y1 = _world_to_topo_xy(nodes_xy[v][0], nodes_xy[v][1])
                    topo_canvas.create_line(x0, y0, x1, y1, fill="#5b6b84", width=3, capstyle=tk.ROUND)

            for a, b in zip(sp_idx[:-1], sp_idx[1:]):
                if a < len(nodes_xy) and b < len(nodes_xy):
                    x0, y0 = _world_to_topo_xy(nodes_xy[a][0], nodes_xy[a][1])
                    x1, y1 = _world_to_topo_xy(nodes_xy[b][0], nodes_xy[b][1])
                    topo_canvas.create_line(x0, y0, x1, y1, fill="#fbbf24", width=4, capstyle=tk.ROUND)

            # Draw nodes (S=blue, G=green, Dead-End=red, Junction=purple, Bend=slate)
            sp_set = set(sp_idx)
            for idx_n, (nx_w, ny_w) in enumerate(nodes_xy):
                px, py = _world_to_topo_xy(nx_w, ny_w)
                deg = len(adj_idx[idx_n]) if idx_n < len(adj_idx) else 0
                if idx_n == s_idx:
                    r_n, fc, ec, lbl = 8.0, "#3b82f6", "#ffffff", "S"
                elif idx_n == g_idx:
                    r_n, fc, ec, lbl = 8.0, "#22c55e", "#ffffff", "G"
                elif deg == 1:
                    r_n, fc, ec, lbl = 6.5, "#ef4444", "#fca5a5", "D"
                elif deg >= 3:
                    r_n, fc, ec, lbl = 5.0, "#a855f7", "#e9d5ff", ""
                elif idx_n in sp_set:
                    r_n, fc, ec, lbl = 4.5, "#f59e0b", "#fef3c7", ""
                else:
                    r_n, fc, ec, lbl = 3.5, "#334155", "#94a3b8", ""
                topo_canvas.create_oval(px - r_n, py - r_n, px + r_n, py + r_n, fill=fc, outline=ec, width=1.5)
                if lbl:
                    topo_canvas.create_text(px, py, text=lbl, fill="#ffffff", font=f_small)
        elif td:
            # Phase 1-2 fallback: just show Start and Goal markers
            sxy = td.get("start_xy")
            gxy = td.get("goal_xy")
            if sxy:
                px, py = _world_to_topo_xy(sxy[0], sxy[1])
                topo_canvas.create_oval(px - 7, py - 7, px + 7, py + 7, fill="#3b82f6", outline="#ffffff", width=1.5)
                topo_canvas.create_text(px, py, text="S", fill="#ffffff", font=f_small)
            if gxy:
                px, py = _world_to_topo_xy(gxy[0], gxy[1])
                topo_canvas.create_oval(px - 7, py - 7, px + 7, py + 7, fill="#22c55e", outline="#ffffff", width=1.5)
                topo_canvas.create_text(px, py, text="G", fill="#ffffff", font=f_small)

        topo_canvas.create_text(
            w * 0.5, h - 10.0,
            text="S=Start  G=Goal  D=DeadEnd  Gold=Path  Cyan=Bot",
            fill=FG_DIM, font=f_small,
        )

        # Dynamic overlays: driven path trail + live robot heading arrow
        topo_state["trail_line"] = topo_canvas.create_line(0, 0, 0, 0, fill="#38bdf8", width=2, capstyle=tk.ROUND)
        topo_state["robot_poly"] = topo_canvas.create_polygon(
            0, 0, 0, 0, 0, 0, fill="#00f5d4", outline="#ffffff", width=1.5
        )

    def rebuild_sr25():
        w = max(180, sr25_canvas.winfo_width())
        h = max(40, sr25_canvas.winfo_height())
        if w == sr25_state["w"] and h == sr25_state["h"]:
            return
        sr25_state["w"], sr25_state["h"] = w, h
        sr25_canvas.delete("all")
        sr25_canvas.create_text(2, 9, anchor="w", text="Phase SR100 Promotion Gate (Target >= 50%):", fill="#d8dee9", font=f_small)
        x0, y0, bw, bh = 2, 20, w - 4, max(18, h - 22)
        sr25_canvas.create_rectangle(x0, y0, x0 + bw, y0 + bh, fill=BG_WELL, outline="#4c566a")
        fill_id = sr25_canvas.create_rectangle(x0, y0, x0, y0 + bh, fill="#2ecc71", outline="")
        gx = x0 + 0.50 * bw
        sr25_canvas.create_line(gx, y0 - 2, gx, y0 + bh + 2, fill="#ef4444", width=2)
        txt_id = sr25_canvas.create_text(x0 + bw * 0.5, y0 + bh * 0.5, text="0.0% (0/100)", fill=FG_MAIN, font=f_small)
        sr25_state.update({"fill": fill_id, "txt": txt_id, "x0": x0, "y0": y0, "bw": bw, "bh": bh})

    def rebuild_steer():
        w = max(160, steer_canvas.winfo_width())
        h = max(30, steer_canvas.winfo_height())
        if w == steer_state["w"] and h == steer_state["h"]:
            return
        steer_state["w"], steer_state["h"] = w, h
        steer_canvas.delete("all")
        steer_canvas.create_text(w * 0.5, 8, text="Front Steering (L  <--  0°  -->  R)", fill=FG_DIM, font=f_small)
        x0, x1, y0, y1 = 8, w - 8, 17, h - 3
        cx = 0.5 * (x0 + x1)
        steer_canvas.create_rectangle(x0, y0, x1, y1, fill=BG_WELL, outline="#4c566a")
        steer_canvas.create_line(cx, y0 - 2, cx, y1 + 2, fill="#88c0d0", width=2)
        bar_id = steer_canvas.create_rectangle(cx, y0 + 2, cx, y1 - 2, fill="#ebcb8b", outline="")
        steer_state.update({"bar": bar_id, "cx": cx, "half": (x1 - x0) * 0.48, "y0": y0 + 2, "y1": y1 - 2})

    def rebuild_action_seq():
        w = max(180, action_canvas.winfo_width())
        h = max(124, action_canvas.winfo_height())
        if w == action_state["w"] and h == action_state["h"]:
            return
        action_state["w"], action_state["h"] = w, h
        action_canvas.delete("all")
        action_canvas.create_text(
            w * 0.5, 8,
            text="6-D Decision Seq (m: Rev<-0->Fwd | δ: L<-0->R)",
            fill=FG_DIM, font=f_small,
        )
        top_y = 18.0
        row_h = (h - top_y - 2.0) / float(len(action_specs))
        x0 = 32.0
        x1 = max(x0 + 60.0, w - 52.0)
        cx = 0.5 * (x0 + x1)
        half = (x1 - x0) * 0.48
        bars = []
        for idx, (lbl, kind, scale_max) in enumerate(action_specs):
            yc = top_y + (idx + 0.5) * row_h
            bh = max(9.0, row_h * 0.62)
            y0, y1 = yc - bh * 0.5, yc + bh * 0.5
            lbl_col = "#a3be8c" if kind == "motor" else "#ebcb8b"
            action_canvas.create_text(2, yc, anchor="w", text=lbl, fill=lbl_col, font=f_small)
            action_canvas.create_rectangle(x0, y0, x1, y1, fill=BG_WELL, outline="#4c566a")
            action_canvas.create_line(cx, y0 - 1, cx, y1 + 1, fill="#88c0d0", width=2)
            init_col = "#2ecc71" if kind == "motor" else "#ebcb8b"
            bar_id = action_canvas.create_rectangle(cx, y0 + 1, cx, y1 - 1, fill=init_col, outline="")
            txt_id = action_canvas.create_text(x1 + 6, yc, anchor="w", text="+0.00", fill=FG_MAIN, font=f_small)
            bars.append((idx, kind, scale_max, cx, half, y0 + 1, y1 - 1, bar_id, txt_id))
        action_state["bars"] = bars

    def rebuild_attn():
        w = max(180, attn_canvas.winfo_width())
        h = max(140, attn_canvas.winfo_height())
        if w == attn_state["w"] and h == attn_state["h"]:
            return
        attn_state["w"], attn_state["h"] = w, h
        attn_canvas.delete("all")
        row_h = h / float(len(attn_specs))
        bx0 = 84
        bw = max(60, w - bx0 - 58)
        bars = []
        for idx, (lbl, col, key_a) in enumerate(attn_specs):
            yc = (idx + 0.5) * row_h
            bh = max(12, row_h * 0.56)
            y0, y1 = yc - bh * 0.5, yc + bh * 0.5
            attn_canvas.create_text(2, yc, anchor="w", text=lbl, fill="#d8dee9", font=f_small)
            attn_canvas.create_rectangle(bx0, y0, bx0 + bw, y1, fill=BG_WELL, outline="#353d4f")
            bfill = attn_canvas.create_rectangle(bx0, y0, bx0, y1, fill=col, outline="")
            btxt = attn_canvas.create_text(bx0 + bw + 8, yc, anchor="w", text="0.0%", fill=FG_MAIN, font=f_small)
            bars.append((key_a, bx0, bw, y0, y1, bfill, btxt))
        attn_state["bars"] = bars

    last_font_scale = [0.0]

    def on_root_configure(event):
        if event.widget is not root:
            return
        scale = max(0.88, min(1.38, event.width / 1460.0))
        if abs(scale - last_font_scale[0]) >= 0.06:
            last_font_scale[0] = scale
            f_header.configure(size=max(10, int(round(12 * scale))))
            f_badge.configure(size=max(10, int(round(11 * scale))))
            f_title.configure(size=max(10, int(round(11 * scale))))
            f_body.configure(size=max(9, int(round(10 * scale))))
            f_body_bold.configure(size=max(9, int(round(10 * scale))))
            f_small.configure(size=max(8, int(round(9 * scale))))
            attn_canvas.configure(height=int(round(156 * scale)))

    root.bind("<Configure>", on_root_configure)

    photo_ref = [None, None]
    running = [True]

    badge_colors = {
        "STUDENT": ("#124529", "#2ecc71", "#a3f7c4"),
        "TEACHER": ("#5c330a", "#ff9f43", "#ffd8a8"),
        "IDLE": ("#2e3440", "#566074", "#d8dee9"),
    }

    def to_strip_pts(vals: np.ndarray):
        ys = strip_state["sy0"] + strip_state["sh"] * (1.0 - np.clip(vals, 0.0, 1.0))
        pts = np.empty(512, dtype=np.float32)
        pts[0::2] = strip_state["xs"]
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

        node.poll_telemetry()

        rebuild_polar()
        rebuild_strip()
        rebuild_topo()
        rebuild_sr25()
        rebuild_steer()
        rebuild_action_seq()
        rebuild_attn()

        # 1. Top Banner
        bg_c, out_c, fg_c = badge_colors.get(node.controller_mode, badge_colors["IDLE"])
        lbl_header.configure(text=node.header_left)
        badge_frame.configure(bg=bg_c, highlightbackground=out_c)
        lbl_badge.configure(text=f"MODE: {node.controller_detail}", bg=bg_c, fg=fg_c)

        # 2. Depth Cameras (Front Policy + Overhead Chase, smoothly scaled inside canvases)
        dw = max(96, depth_canvas.winfo_width())
        dh = max(96, depth_canvas.winfo_height())
        side = max(96, min(dw - 4, dh - 4))
        if HAS_PIL:
            pil_im = PilImage.fromarray(node.latest_gray, mode="L").resize((side, side), PilImage.NEAREST)
            photo = PilImageTk.PhotoImage(pil_im)
        else:
            z = max(1, side // 128)
            photo = tk.PhotoImage(data=b"P5\n128 128\n255\n" + node.latest_gray.tobytes()).zoom(z, z)
        photo_ref[0] = photo
        depth_canvas.coords(depth_img_item, dw * 0.5, dh * 0.5)
        depth_canvas.itemconfigure(depth_img_item, image=photo)
        lbl_depth_stats.configure(text=node.depth_stats)

        cw = max(96, chase_canvas.winfo_width())
        ch = max(96, chase_canvas.winfo_height())
        cside = max(96, min(cw - 4, ch - 4))
        if HAS_PIL:
            pil_chase = PilImage.fromarray(node.latest_chase_gray, mode="L").resize((cside, cside), PilImage.NEAREST)
            cphoto = PilImageTk.PhotoImage(pil_chase)
        else:
            cz = max(1, cside // 128)
            cphoto = tk.PhotoImage(data=b"P5\n128 128\n255\n" + node.latest_chase_gray.tobytes()).zoom(cz, cz)
        photo_ref[1] = cphoto
        chase_canvas.coords(chase_img_item, cw * 0.5, ch * 0.5)
        chase_canvas.itemconfigure(chase_img_item, image=cphoto)
        lbl_chase_stats.configure(text=node.chase_depth_stats)

        # 3. Steering Gauge, 6-D Decision Sequence Sliders & Proprioception Readouts
        mean_steer = 0.5 * float(node.front_steer[0] + node.front_steer[1])
        steer_norm = max(-1.0, min(1.0, mean_steer / 0.65))
        cx = steer_state["cx"]
        sx_end = cx - steer_norm * steer_state["half"]
        steer_canvas.coords(
            steer_state["bar"],
            min(cx, sx_end), steer_state["y0"], max(cx, sx_end), steer_state["y1"],
        )

        seq6 = node.action_seq6
        for idx, kind, scale_max, acx, ahalf, ay0, ay1, bar_id, txt_id in action_state["bars"]:
            val = float(seq6[idx])
            norm = max(-1.0, min(1.0, val / scale_max))
            if kind == "motor":
                # Positive motor -> Right (green), Reverse -> Left (coral red)
                ax_end = acx + norm * ahalf
                col = "#2ecc71" if val >= 0.0 else "#ff6b6b"
            else:
                # Positive steer -> Left, Negative steer -> Right (matches Front Steering slider!)
                ax_end = acx - norm * ahalf
                col = "#ebcb8b"
            action_canvas.coords(bar_id, min(acx, ax_end), ay0, max(acx, ax_end), ay1)
            action_canvas.itemconfigure(bar_id, fill=col)
            action_canvas.itemconfigure(txt_id, text=f"{val:+.2f}")

        sig = node.compute_signals()
        prop_lines = [
            f"Steer FL/FR: {node.front_steer[0]:+.2f} / {node.front_steer[1]:+.2f} rad",
            f"Wheel F L/R: {node.wheel_omega[0]:+5.1f} / {node.wheel_omega[1]:+5.1f} rad/s",
            f"Wheel R L/R: {node.wheel_omega[2]:+5.1f} / {node.wheel_omega[3]:+5.1f} rad/s",
            f"Cmd Twist  : v={node.cmd_v:+.2f} m/s  w={node.cmd_w:+.2f}",
            f"Pose / Goal: ({node.robot_x:+.1f},{node.robot_y:+.1f}) d={sig['goal_dist']:.2f}m",
            f"Attitude   : R={sig['roll_deg']:+4.1f}° P={sig['pitch_deg']:+4.1f}° Y={math.degrees(node.robot_yaw):+5.1f}°",
        ]
        lbl_proprio.configure(text="\n".join(prop_lines))

        # 4. Polar Rings & 256-Ray Strip
        c0, c1, c2 = polar_state["centers"]
        cy_p, r_p = polar_state["cy"], polar_state["r"]
        polar_canvas.coords(polar_state["poly_lidar"], *polar_points(c0, cy_p, r_p, sig["lidar_exp"]))
        polar_canvas.coords(polar_state["poly_goal"], *polar_points(c1, cy_p, r_p, sig["p_goal"]))
        polar_canvas.coords(polar_state["poly_tilt"], *polar_points(c2, cy_p, r_p, sig["p_tilt"]))
        polar_canvas.itemconfigure(polar_state["txt_lidar"], text=f"min={sig['min_r']:.2f}m prox={float(sig['lidar_exp'].max()):.2f}")
        polar_canvas.itemconfigure(polar_state["txt_goal"], text=f"d={sig['goal_dist']:.1f}m ang={sig['goal_bearing_deg']:+.0f}° σ={sig['sigma_g']:.1f}")
        polar_canvas.itemconfigure(polar_state["txt_tilt"], text=f"θ={sig['tilt_deg']:.1f}° σ={sig['sigma_t']:.1f}")

        strip_canvas.coords(strip_state["line_tilt"], *to_strip_pts(sig["p_tilt"]))
        strip_canvas.coords(strip_state["line_goal"], *to_strip_pts(sig["p_goal"]))
        strip_canvas.coords(strip_state["line_lidar"], *to_strip_pts(sig["lidar_exp"]))

        # 4b. Live Robot Trail & Heading Arrow on Base Maze Topological Map
        if topo_state["trail_line"] is not None:
            if len(node.robot_trail) >= 2:
                t_pts = []
                for tx, ty in node.robot_trail:
                    px, py = _world_to_topo_xy(tx, ty)
                    t_pts.extend((px, py))
                topo_canvas.coords(topo_state["trail_line"], *t_pts)
            else:
                topo_canvas.coords(topo_state["trail_line"], 0, 0, 0, 0)
        if topo_state["robot_poly"] is not None and node.pose_seen:
            rx, ry = _world_to_topo_xy(node.robot_x, node.robot_y)
            cy_r = math.cos(node.robot_yaw)
            sy_r = -math.sin(node.robot_yaw)  # screen Y points down, world +Y points up
            px_l, py_l = -sy_r, cy_r
            tip = (rx + 9.0 * cy_r, ry + 9.0 * sy_r)
            left_b = (rx - 6.0 * cy_r + 5.5 * px_l, ry - 6.0 * sy_r + 5.5 * py_l)
            right_b = (rx - 6.0 * cy_r - 5.5 * px_l, ry - 6.0 * sy_r - 5.5 * py_l)
            topo_canvas.coords(topo_state["robot_poly"], tip[0], tip[1], left_b[0], left_b[1], right_b[0], right_b[1])

        # 5. Live Health Metrics & Attention Bars
        st = node.status_data
        sr25_pct = float(st.get("phase_sr25_pct", 0.0))
        sr25_cnt = int(st.get("phase_sr25_count", 0))
        sr_win = int(st.get("phase_promote_window", 100))
        fill_w = max(0.0, min(1.0, sr25_pct / 100.0)) * sr25_state["bw"]
        sr25_canvas.coords(
            sr25_state["fill"],
            sr25_state["x0"], sr25_state["y0"], sr25_state["x0"] + fill_w, sr25_state["y0"] + sr25_state["bh"],
        )
        sr25_canvas.itemconfigure(sr25_state["txt"], text=f"{sr25_pct:.1f}% ({sr25_cnt}/{sr_win})")

        attn = st.get("attention", {})
        for key_a, bx0, bw_a, y0, y1, bfill, btxt in attn_state["bars"]:
            pct = float(attn.get(key_a, 0.0))
            w_px = max(0.0, min(1.0, pct / 100.0)) * bw_a
            attn_canvas.coords(bfill, bx0, y0, bx0 + w_px, y1)
            attn_canvas.itemconfigure(btxt, text=f"{pct:4.1f}%")

        ram_u, ram_t, vu, vt, gu, gzc = node.sys_health
        sys_lines = [
            f"Host RAM   : {ram_u:4.1f} / {ram_t:4.1f} GiB",
            f"GPU VRAM   : {vu:4d} / {vt:4d} MiB ({gu:2d}% util)",
            f"Gazebo Sims: {gzc} active (Domain {os.environ.get('ROS_DOMAIN_ID', '0')})",
        ]
        lbl_sys.configure(text="\n".join(sys_lines))

        root.after(100, refresh)

    root.after(100, refresh)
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
