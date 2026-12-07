#!/usr/bin/env python3
"""
Phone-side control loop for the real robot: ESP32 sensor packets in, motor commands out, and the v2
policy (actor_numpy.NumpyActor, NumPy only) in the middle. Runs in Termux on the phone.

STATUS: UNTESTED on the real phone, ESP32, LiDAR and motors. Only `--link sim` (a fake ESP32 with a
kinematic car in a small room, inside this process) has been run, on a PC. Read README.md first.

    python phone_brain.py --link sim --goal 3 0 --seconds 40          # no hardware at all
    python phone_brain.py --link udp --esp32-ip 192.168.43.50 --goal 3 0
    termux-usb -r -e ./run_usb.sh /dev/bus/usb/001/002                # USB-OTG, see run_usb.sh
    python phone_brain.py --link serial --port /dev/ttyUSB0 --goal 1 0 --speed-scale 0.5   # ESP32 on a laptop

--goal is in metres relative to the pose the robot has when the program starts (x forward, y left).
The robot's pose comes from wheel odometry only (dead reckoning), so it drifts: see README "what's missing".

Timing (same as training, see nav_env.step and policy_node._control_tick):
  * every 0.1 s one control sub-step: (motor, steer) -> slew/tilt governor -> CMD frame to the ESP32;
  * every 3rd sub-step (0.3 s) one policy step: 5 inputs + memory -> 3 new (motor, steer) pairs.
"""

import argparse
import csv
import ctypes
import ctypes.util
import json
import math
import os
import socket
import struct
import subprocess
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import brain_protocol as bp  # noqa: E402

# ---- constants copied from my_bot_rl (keep in sync: env/reward.py, env/nav_env.py, description/*.xacro) ----
WHEEL_BASE = 0.28            # m
KINGPIN_WIDTH = 0.30         # m (distance between the two front steering pivots)
WHEEL_RADIUS = 0.055         # m
MAX_VELOCITY = 0.48          # m/s at motor = 1
MAX_STEER_RAD = 0.62
MAX_MOTOR_SLEW = 0.35        # per 0.1 s sub-step
MAX_STEER_SLEW = 0.25        # rad per 0.1 s sub-step
GOAL_TOLERANCE = 0.62        # m
NEAR_M, FAR_M, EXP_DECAY = 0.1, 10.0, 0.80          # depth encoding
LIDAR_MIN, LIDAR_MAX = 0.15, 12.0                   # LiDAR clipping
CAM_HFOV, CAM_X, CAM_H = 1.05, 0.175, 0.13          # depth camera: fov (rad), x offset from LiDAR (m), height (m)
SUBSTEP_S = 0.1


def apply_deliberate_control(motor, steer_delta, prev_motor, prev_steer, cos_tilt):
    """Same as my_bot_rl.env.reward.apply_deliberate_control, but returns (v, steer) for the real car
    instead of (v, w) for Gazebo's AckermannSteering plugin (steer = d_lim gives the same w = v*tan(d)/L)."""
    m = max(-1.0, min(1.0, float(motor)))
    d = max(-MAX_STEER_RAD, min(MAX_STEER_RAD, float(steer_delta)))
    m_lim = max(prev_motor - MAX_MOTOR_SLEW, min(prev_motor + MAX_MOTOR_SLEW, m))
    d_lim = max(prev_steer - MAX_STEER_SLEW, min(prev_steer + MAX_STEER_SLEW, d))
    theta = math.acos(max(0.0, min(1.0, float(cos_tilt))))
    tilt_scale = max(0.50, min(1.0, 1.0 - 1.0 * theta))
    v = m_lim * tilt_scale * MAX_VELOCITY
    w = v * math.tan(d_lim) / WHEEL_BASE
    return v, d_lim, w, m_lim


def ackermann_wheel_angles(delta):
    """Left / right front wheel angles for a centre (bicycle) steering angle delta (what Gazebo's joints show)."""
    if abs(delta) < 1e-6:
        return 0.0, 0.0
    r = WHEEL_BASE / math.tan(delta)                          # signed turning radius, + = left
    return math.atan(WHEEL_BASE / (r - KINGPIN_WIDTH / 2.0)), math.atan(WHEEL_BASE / (r + KINGPIN_WIDTH / 2.0))


def encode_depth(z):
    """Metric Z-depth image -> uint8 exactly like nav_env._depth_cb (NaN/inf/too far -> 0, too near -> 255)."""
    z = np.asarray(z, dtype=np.float32)
    out = np.zeros(z.shape, dtype=np.float32)
    valid = np.isfinite(z) & (z >= NEAR_M) & (z <= FAR_M)
    out[valid] = np.exp(-EXP_DECAY * (z[valid] - NEAR_M))
    out[np.isfinite(z) & (z < NEAR_M)] = 1.0
    return np.clip(out * 255.0, 0, 255).astype(np.uint8)


def depth_from_lidar(ranges, wall_h=1.0, size=128):
    """EXPERIMENTAL stand-in for the missing depth camera: renders the 128x128 depth image the simulated camera
    would see if every LiDAR return were a vertical wall `wall_h` metres tall on a flat floor (true in the
    box-wall training maps, only roughly true elsewhere). Untested against real data."""
    ang = np.array([bp.ray_angle(k) for k in range(bp.N_RAYS)])
    px, py = ranges * np.cos(ang) - CAM_X, ranges * np.sin(ang)           # points seen from the camera
    front = px > 0.05
    bear, dist = np.arctan2(py[front], px[front]), np.hypot(px[front], py[front])
    order = np.argsort(bear)
    f = (size / 2.0) / math.tan(CAM_HFOV / 2.0)
    c = (size - 1) / 2.0
    xc = (np.arange(size) - c) / f                            # image x to the right
    col_bear = np.arctan(-xc)                                 # robot bearing of each column (+ = left)
    if order.size >= 2:
        r_col = np.interp(col_bear, bear[order], dist[order])
    else:
        r_col = np.full(size, LIDAR_MAX)
    z_wall = r_col / np.sqrt(1.0 + xc * xc)                   # Z-depth of the wall in each column
    yc = ((np.arange(size) - c) / f)[:, None]                 # image y downwards
    with np.errstate(divide="ignore", invalid="ignore"):
        z_floor = np.where(yc > 0, CAM_H / yc, np.inf)
        hit_h = CAM_H - yc * z_wall[None, :]                  # height where the ray meets the wall
    z = np.where(hit_h <= wall_h, np.broadcast_to(z_wall, (size, size)), np.inf)
    z = np.minimum(z, z_floor)
    z = np.where(r_col[None, :] >= LIDAR_MAX - 1e-3, np.minimum(z_floor, np.inf), z)   # no return: floor or sky
    return encode_depth(z)


# ------------------------------------------------------------------------------------------------ links
class UdpLink:
    """Wi-Fi fallback: one frame per datagram. ESP32 listens on 9750 and answers to the sender's port 9751."""

    def __init__(self, esp32_ip, tx_port=9750, rx_port=9751):
        self.addr = (esp32_ip, tx_port)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("0.0.0.0", rx_port))
        self.sock.setblocking(False)

    def send(self, data):
        self.sock.sendto(data, self.addr)

    def recv(self):
        chunks = []
        while True:
            try:
                data, src = self.sock.recvfrom(2048)
            except BlockingIOError:
                break
            if src[0] == self.addr[0]:                        # ignore anyone but our ESP32
                chunks.append(data)
        return b"".join(chunks)

    def close(self):
        self.sock.close()


class SerialLink:
    """Plain serial port (pyserial) for bringing up the ESP32 from a laptop before the phone is involved:
    same frames as the USB-OTG link. UNTESTED (no ESP32 was available)."""

    def __init__(self, port, baud=921600):
        import serial                                         # pip install pyserial
        self.ser = serial.Serial()
        self.ser.port, self.ser.baudrate, self.ser.timeout = port, baud, 0
        self.ser.dtr = self.ser.rts = False                   # set before open: keeps the ESP32 auto-reset idle
        self.ser.open()

    def send(self, data):
        self.ser.write(data)

    def recv(self):
        return self.ser.read(4096)

    def close(self):
        self.ser.close()


def _load_libusb():
    names = [os.path.join(os.environ.get("PREFIX", "/data/data/com.termux/files/usr"), "lib", "libusb-1.0.so"),
             ctypes.util.find_library("usb-1.0") or "", "libusb-1.0.so", "libusb-1.0.so.0"]
    for n in names:
        if not n:
            continue
        try:
            return ctypes.CDLL(n)
        except OSError:
            pass
    raise OSError("libusb-1.0 not found (Termux: pkg install libusb)")


class UsbCp210xLink:
    """USB-OTG link to an ESP32 DevKit with a CP2102 USB-UART chip, without root: Termux's `termux-usb -e`
    gives this program an open file descriptor for the device, libusb wraps it (libusb_wrap_sys_device), and the
    few CP210x vendor requests below set 921600 8N1. UNTESTED on a phone."""
    REQ_OUT = 0x41                                            # vendor | host-to-device | interface
    IFC_ENABLE, SET_LINE_CTL, SET_MHS, PURGE, SET_BAUDRATE = 0x00, 0x03, 0x07, 0x12, 0x1E
    EP_OUT, EP_IN = 0x01, 0x81
    LIBUSB_OPTION_NO_DEVICE_DISCOVERY = 2
    LIBUSB_ERROR_TIMEOUT = -7

    def __init__(self, fd, baud=921600):
        self.lib = lib = _load_libusb()
        lib.libusb_set_option.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.libusb_init.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        lib.libusb_wrap_sys_device.argtypes = [ctypes.c_void_p, ctypes.c_ssize_t, ctypes.POINTER(ctypes.c_void_p)]
        lib.libusb_claim_interface.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.libusb_release_interface.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.libusb_close.argtypes = [ctypes.c_void_p]
        lib.libusb_exit.argtypes = [ctypes.c_void_p]
        lib.libusb_control_transfer.argtypes = [ctypes.c_void_p, ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint16,
                                                ctypes.c_uint16, ctypes.c_char_p, ctypes.c_uint16, ctypes.c_uint]
        lib.libusb_bulk_transfer.argtypes = [ctypes.c_void_p, ctypes.c_ubyte, ctypes.c_char_p, ctypes.c_int,
                                             ctypes.POINTER(ctypes.c_int), ctypes.c_uint]
        lib.libusb_set_option(None, self.LIBUSB_OPTION_NO_DEVICE_DISCOVERY)  # Android: no /dev/bus/usb scan
        self.ctx, self.h = ctypes.c_void_p(), ctypes.c_void_p()
        self._ok(lib.libusb_init(ctypes.byref(self.ctx)), "libusb_init")
        self._ok(lib.libusb_wrap_sys_device(self.ctx, int(fd), ctypes.byref(self.h)), "libusb_wrap_sys_device")
        self._ok(lib.libusb_claim_interface(self.h, 0), "claim_interface")
        self._ctrl(self.IFC_ENABLE, 0x0001)
        self._ctrl(self.SET_BAUDRATE, 0, struct.pack("<I", int(baud)))
        self._ctrl(self.SET_LINE_CTL, 0x0800)                 # 8 data bits, no parity, 1 stop bit
        self._ctrl(self.SET_MHS, 0x0300)                      # DTR and RTS both inactive: ESP32 auto-reset stays idle
        self._ctrl(self.PURGE, 0x000F)
        self._buf = ctypes.create_string_buffer(4096)

    @staticmethod
    def _ok(rc, what):
        if rc < 0:
            raise OSError(f"{what} failed: libusb error {rc}")

    def _ctrl(self, req, value, data=b""):
        rc = self.lib.libusb_control_transfer(self.h, self.REQ_OUT, req, value, 0, data or None, len(data), 500)
        self._ok(rc, f"CP210x request 0x{req:02x}")

    def send(self, data):
        n = ctypes.c_int(0)
        self._ok(self.lib.libusb_bulk_transfer(self.h, self.EP_OUT, data, len(data), ctypes.byref(n), 100),
                 "bulk OUT")

    def recv(self):
        n = ctypes.c_int(0)
        rc = self.lib.libusb_bulk_transfer(self.h, self.EP_IN, self._buf, len(self._buf), ctypes.byref(n), 5)
        if rc < 0 and rc != self.LIBUSB_ERROR_TIMEOUT:
            raise OSError(f"bulk IN failed: libusb error {rc}")
        return self._buf.raw[:n.value]

    def close(self):
        self.lib.libusb_release_interface(self.h, 0)
        self.lib.libusb_close(self.h)
        self.lib.libusb_exit(self.ctx)


class SimLink:
    """Fake ESP32 for testing the loop without hardware: kinematic car in an 8 x 6 m room with two boxes,
    STATE at 50 Hz, a 256-ray SCAN at 10 Hz, the 0.5 s motor watchdog. Speaks the real protocol."""
    BOXES = [(-4.0, -3.0, 4.0, -2.9), (-4.0, 2.9, 4.0, 3.0), (-4.0, -3.0, -3.9, 3.0), (3.9, -3.0, 4.0, 3.0),
             (0.6, -1.4, 1.2, 0.3), (-1.6, 0.9, -1.0, 2.9)]           # (x0, y0, x1, y1) walls and obstacles

    def __init__(self, x=-2.8, y=-1.0, yaw=0.0):
        self.x, self.y, self.yaw, self.v, self.delta = x, y, yaw, 0.0, 0.0
        self.cmd_v, self.cmd_d, self.armed = 0.0, 0.0, False
        self.t0 = time.monotonic()
        self.t_sim = 0.0
        self.last_cmd_t = -1.0
        self.watchdog = False
        self.last_seq = 0
        self.parser = bp.FrameParser()
        self.out = bytearray()
        self.seq = 0
        self.next_state = 0.0
        self.next_scan = 0.0
        self.collisions = 0

    def send(self, data):
        for typ, seq, payload in self.parser.feed(data):
            if typ == bp.MSG_CMD:
                c = bp.unpack_cmd(payload)
                self.last_cmd_t, self.last_seq = self.t_sim, seq
                if c["estop"] or not c["arm"]:
                    self.armed, self.cmd_v, self.cmd_d = False, 0.0, 0.0
                elif self.watchdog and abs(c["v_mps"]) > 1e-3:
                    pass                                      # after a watchdog trip: re-arm only with v = 0
                else:
                    self.watchdog = False
                    self.armed, self.cmd_v, self.cmd_d = True, c["v_mps"], c["steer_rad"]

    def _blocked(self, x, y, r=0.2):
        return any(x0 - r < x < x1 + r and y0 - r < y < y1 + r for x0, y0, x1, y1 in self.BOXES)

    def _scan(self):
        ang = self.yaw + np.array([bp.ray_angle(k) for k in range(bp.N_RAYS)])
        dx, dy = np.cos(ang), np.sin(ang)
        best = np.full(bp.N_RAYS, np.inf)
        with np.errstate(divide="ignore", invalid="ignore"):
            for x0, y0, x1, y1 in self.BOXES:                  # ray / axis-aligned box slab test
                tx0, tx1 = (x0 - self.x) / dx, (x1 - self.x) / dx
                ty0, ty1 = (y0 - self.y) / dy, (y1 - self.y) / dy
                tmin = np.maximum(np.minimum(tx0, tx1), np.minimum(ty0, ty1))
                tmax = np.minimum(np.maximum(tx0, tx1), np.maximum(ty0, ty1))
                hit = (tmax >= np.maximum(tmin, 0.0)) & np.isfinite(tmin)
                best = np.where(hit, np.minimum(best, np.maximum(tmin, 0.0)), best)
        return [0.0 if not np.isfinite(r) or r > LIDAR_MAX else float(r) for r in best]

    def recv(self):
        t = time.monotonic() - self.t0
        while self.t_sim < t:                                  # 10 ms physics steps
            dt = 0.01
            self.t_sim += dt
            if self.last_cmd_t >= 0 and self.t_sim - self.last_cmd_t > bp.WATCHDOG_S and self.armed:
                self.armed, self.watchdog, self.cmd_v = False, True, 0.0
            tv = self.cmd_v if self.armed else 0.0
            self.v += max(-2.0 * dt, min(2.0 * dt, tv - self.v))           # 2 m/s^2 like the Gazebo plugin
            self.delta += max(-4.0 * dt, min(4.0 * dt, self.cmd_d - self.delta))
            nx = self.x + self.v * math.cos(self.yaw) * dt
            ny = self.y + self.v * math.sin(self.yaw) * dt
            if self._blocked(nx, ny):
                self.v = 0.0
                self.collisions += 1
            else:
                self.x, self.y = nx, ny
                self.yaw += self.v * math.tan(self.delta) / WHEEL_BASE * dt
            if self.t_sim >= self.next_state:
                self.next_state += 1.0 / bp.STATE_HZ
                dl, dr = ackermann_wheel_angles(self.delta)
                w = self.v / WHEEL_RADIUS
                status = (bp.ST_ARMED if self.armed else 0) | (bp.ST_WATCHDOG if self.watchdog else 0) | bp.ST_LIDAR_OK
                self._emit(bp.MSG_STATE, bp.pack_state(int(self.t_sim * 1000), [w, w, w, w], [dl, dr], self.v, 7.6,
                                                       status, self.last_seq))
            if self.t_sim >= self.next_scan:
                self.next_scan += 0.1
                self._emit(bp.MSG_SCAN, bp.pack_scan(int(self.t_sim * 1000), self._scan()))
        out, self.out = bytes(self.out), bytearray()
        return out

    def _emit(self, typ, payload):
        self.out += bp.encode_frame(typ, self.seq, payload)
        self.seq = (self.seq + 1) & 0xFF

    def close(self):
        pass


# ------------------------------------------------------------------------------------------------ sensors
class TiltSensor:
    """Tilt from the phone's gravity sensor via Termux:API (`termux-sensor`). Returns the policy's tilt input
    [-sin(pitch), sin(roll)*cos(pitch)] and cos(roll)*cos(pitch), which for a gravity vector g in robot axes
    (x forward, y left, z up) are simply g_x/|g|, g_y/|g| and g_z/|g|. Falls back to 'flat' if unavailable."""
    MOUNTS = {
        # phone axes (x right, y up the screen, z out of the screen) -> robot axes
        "flat": lambda g: (g[1], -g[0], g[2]),                # screen up, top edge towards the robot's front
        "upright": lambda g: (-g[2], -g[0], g[1]),            # standing, screen facing backwards (camera forward)
    }

    def __init__(self, mount="flat", sensor="gravity", enabled=True):
        self.map = self.MOUNTS[mount]
        self.g = None                                         # no reading yet -> flat ground
        self.t = 0.0
        self.proc = None
        if enabled:
            try:
                self.proc = subprocess.Popen(["termux-sensor", "-s", sensor, "-d", "50"], stdout=subprocess.PIPE,
                                             stderr=subprocess.DEVNULL, text=True)
                threading.Thread(target=self._reader, daemon=True).start()
            except OSError:
                print("[tilt] termux-sensor not found: using flat ground (install Termux:API)")

    def _reader(self):
        depth, chunk = 0, []
        for line in self.proc.stdout:                         # termux-sensor prints pretty JSON objects
            depth += line.count("{") - line.count("}")
            chunk.append(line)
            if depth == 0 and chunk:
                try:
                    obj = json.loads("".join(chunk))
                    vals = next(iter(obj.values()))["values"]
                    self.g, self.t = (float(vals[0]), float(vals[1]), float(vals[2])), time.monotonic()
                except (ValueError, StopIteration, KeyError, IndexError, TypeError, AttributeError):
                    pass
                chunk = []

    def read(self):
        if self.g is None:
            return np.zeros(2, dtype=np.float32), 1.0
        gx, gy, gz = self.map(self.g)
        n = math.sqrt(gx * gx + gy * gy + gz * gz) or 1.0
        return np.array([gx / n, gy / n], dtype=np.float32), max(0.0, gz / n)

    def close(self):
        if self.proc is not None:
            self.proc.terminate()


class Odometry:
    """Dead reckoning from the ESP32's measured speed and steering (bicycle model). Drifts; see README."""

    def __init__(self):
        self.x = self.y = self.yaw = 0.0
        self.t_ms = None

    def update(self, st):
        if self.t_ms is not None:
            dt = ((st["t_ms"] - self.t_ms) & 0xFFFFFFFF) / 1000.0
            if 0.0 < dt < 0.5:
                d = math.atan(0.5 * (math.tan(st["steer_rad"][0]) + math.tan(st["steer_rad"][1])))
                v = st["v_mps"]
                self.x += v * math.cos(self.yaw) * dt
                self.y += v * math.sin(self.yaw) * dt
                self.yaw += v * math.tan(d) / WHEEL_BASE * dt
        self.t_ms = st["t_ms"]

    def goal_in_body(self, gx, gy):
        dx, dy = gx - self.x, gy - self.y
        c, s = math.cos(-self.yaw), math.sin(-self.yaw)
        return np.array([c * dx - s * dy, s * dx + c * dy], dtype=np.float32)


# ------------------------------------------------------------------------------------------------ main loop
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--link", choices=["usb", "udp", "serial", "sim"], default="sim")
    ap.add_argument("--esp32-ip", default="192.168.43.50")
    ap.add_argument("--port", default="/dev/ttyUSB0", help="serial port for --link serial (COM5 on Windows)")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--speed-scale", type=float, default=1.0,
                    help="multiply every speed command (e.g. 0.5 for the first runs on the floor)")
    ap.add_argument("--goal", type=float, nargs=2, default=[3.0, 0.0], metavar=("X", "Y"))
    ap.add_argument("--weights", default=os.path.join(HERE, "actor_weights.npz"))
    ap.add_argument("--depth", choices=["lidar", "none"], default="lidar",
                    help="lidar: render depth from the LiDAR (experimental); none: all-zero image")
    ap.add_argument("--mount", choices=list(TiltSensor.MOUNTS), default="flat")
    ap.add_argument("--no-tilt", action="store_true", help="assume flat ground (no termux-sensor)")
    ap.add_argument("--seconds", type=float, default=120.0)
    ap.add_argument("--log", default="brain_log.csv")
    ap.add_argument("usb_fd", nargs="?", type=int, help="file descriptor appended by `termux-usb -e`")
    args = ap.parse_args()

    from actor_numpy import NumpyActor
    actor = NumpyActor(args.weights)
    mem = actor.init_memory()

    if args.link == "usb":
        fd = args.usb_fd if args.usb_fd is not None else int(os.environ.get("TERMUX_USB_FD", "-1"))
        if fd < 0:
            sys.exit("no USB file descriptor: start with termux-usb -e (see README)")
        link = UsbCp210xLink(fd, args.baud)
    elif args.link == "udp":
        link = UdpLink(args.esp32_ip)
    elif args.link == "serial":
        link = SerialLink(args.port, args.baud)
    else:
        link = SimLink()
    tilt = TiltSensor(args.mount, enabled=(args.link != "sim" and not args.no_tilt))
    parser, odo = bp.FrameParser(), Odometry()
    state, state_t, scan, scan_t = None, -1.0, np.full(bp.N_RAYS, LIDAR_MAX, np.float32), -1.0
    prev_a = np.zeros(6, np.float32)
    prev_motor = prev_steer = last_v = last_w = 0.0
    pending, seq, step_ms = [], 0, []
    reason = "time_limit"
    log = open(args.log, "w", newline="")
    wr = csv.writer(log)
    wr.writerow(["t", "x", "y", "yaw", "goal_bx", "goal_by", "v_cmd", "steer_cmd", "policy_ms", "scan_age",
                 "state_age"])

    def send_cmd(v, steer, arm=True, estop=False):
        nonlocal seq
        if abs(v) < 1e-3:
            steer = 0.0                                       # Gazebo's plugin keeps the wheels straight at v = 0
        link.send(bp.encode_frame(bp.MSG_CMD, seq, bp.pack_cmd(v, steer, arm=arm, estop=estop)))
        seq = (seq + 1) & 0xFF

    t0 = time.monotonic()
    next_tick = t0
    print(f"[brain] link={args.link} goal=({args.goal[0]:+.2f}, {args.goal[1]:+.2f}) m depth={args.depth}")
    try:
        while True:
            now = time.monotonic()
            for typ, _, payload in parser.feed(link.recv()):
                if typ == bp.MSG_STATE:
                    state, state_t = bp.unpack_state(payload), now
                    odo.update(state)
                elif typ == bp.MSG_SCAN:
                    _, scan = bp.unpack_scan(payload, LIDAR_MIN, LIDAR_MAX)
                    scan_t = now
                elif typ == bp.MSG_TEXT:
                    print("[esp32]", payload.decode("utf-8", "replace"))
            if now < next_tick:
                time.sleep(min(0.002, next_tick - now))
                continue
            next_tick += SUBSTEP_S
            if now - t0 > args.seconds:
                break
            scan_age = now - scan_t if scan_t >= 0 else 99.0
            state_age = now - state_t if state_t >= 0 else 99.0
            goal_b = odo.goal_in_body(*args.goal)
            if np.hypot(*goal_b) <= GOAL_TOLERANCE:
                reason = "goal_reached"
                break
            if scan_age > 0.5 or state_age > 0.3:             # stale sensors: stop, do not drive blind
                send_cmd(0.0, 0.0, arm=False)
                pending.clear()
                if now - t0 > 3.0 and int((now - t0) * 10) % 20 == 0:
                    print(f"[brain] waiting for sensors (scan {scan_age:.1f}s, state {state_age:.1f}s old)")
                continue
            if state["status"] & bp.ST_WATCHDOG:              # ESP32 stopped the motors: re-arm with v = 0 first
                send_cmd(0.0, 0.0, arm=True)
                pending.clear()
                prev_motor = 0.0
                continue
            tilt_xy, cos_tilt = tilt.read()
            if not pending:
                wheel = np.array(state["wheel_rad_s"], np.float32)
                steer_meas = np.array(state["steer_rad"], np.float32)
                proprio = np.clip(np.array([
                    prev_a[0], prev_a[1] / MAX_STEER_RAD, prev_a[2], prev_a[3] / MAX_STEER_RAD,
                    prev_a[4], prev_a[5] / MAX_STEER_RAD, prev_motor, prev_steer / MAX_STEER_RAD,
                    last_v / MAX_VELOCITY, last_w / 1.50, *(wheel / 10.0), *(steer_meas / 0.65)],
                    dtype=np.float32), -3.0, 3.0)
                depth = depth_from_lidar(scan) if args.depth == "lidar" else np.zeros((128, 128), np.uint8)
                t_a = time.perf_counter()
                a_exec, mem = actor.step(depth, scan, goal_b, tilt_xy, proprio, mem)
                step_ms.append((time.perf_counter() - t_a) * 1000.0)
                prev_a = a_exec.astype(np.float32).copy()
                pending = [(float(a_exec[0]), float(a_exec[1])), (float(a_exec[2]), float(a_exec[3])),
                           (float(a_exec[4]), float(a_exec[5]))]
            m_j, d_j = pending.pop(0)
            v, steer, w, prev_motor = apply_deliberate_control(m_j, d_j, prev_motor, prev_steer, cos_tilt)
            prev_steer = steer
            last_v, last_w = v, w
            v *= max(0.0, min(1.0, args.speed_scale))
            send_cmd(v, steer)
            wr.writerow([f"{now - t0:.2f}", f"{odo.x:.3f}", f"{odo.y:.3f}", f"{odo.yaw:.3f}", f"{goal_b[0]:.2f}",
                         f"{goal_b[1]:.2f}", f"{v:.3f}", f"{steer:.3f}", f"{step_ms[-1]:.1f}" if step_ms else "",
                         f"{scan_age:.2f}", f"{state_age:.2f}"])
    except KeyboardInterrupt:
        reason = "ctrl_c"
    finally:
        for _ in range(3):
            send_cmd(0.0, 0.0, arm=False)
            time.sleep(0.02)
        tilt.close()
        link.close()
        log.close()
    ms = np.array(step_ms) if step_ms else np.array([np.nan])
    print(f"[brain] stop: {reason} after {time.monotonic() - t0:.1f} s | odometry ({odo.x:+.2f}, {odo.y:+.2f}) "
          f"| policy steps {len(step_ms)}, median {np.median(ms):.1f} ms, worst {np.max(ms):.1f} ms | "
          f"parser CRC errors {parser.crc_errors} | log {args.log}")
    if isinstance(link, SimLink):
        print(f"[sim] true pose ({link.x:+.2f}, {link.y:+.2f}, yaw {math.degrees(link.yaw):+.0f} deg), "
              f"wall contacts {link.collisions}, watchdog tripped {link.watchdog}")
    return reason


if __name__ == "__main__":
    main()
