#!/usr/bin/env python3
"""
Stage 0 of v3: stereo pairs with ground-truth depth, rendered in Gazebo on the training courses.

Each course (perlin phases 1-8, textured with textures that no other course uses, random sun and fill light) is loaded
into a headless Gazebo server together with a static camera rig carrying the robot's stereo cameras (128x128 L16
through the camera response of env/stereo_camera.py, hfov 1.05, baseline 0.14 m) and a depth camera at the left camera. The rig is teleported to sampled poses and the paused
simulation is stepped until the three images of a new frame arrive.

The spec collects the pairs along teacher trajectories, with +-28 deg pitch/roll jitter and close-wall approaches at
0.25-0.60 m. Teleporting a rig gives the same kind of views without driving: poses lie on the course's verified path or
in its robot-traversable free space, at the robot's camera height (0.13 m), aligned with the floor slope; 35 % of them
get a uniform +-28 deg pitch/roll jitter; and 40 % of the usable views are followed by a close-wall view, where the rig
moves forward along its axis until the wall in the image centre is 0.25-0.60 m away.

Output: OUT/{split}_p{phase}_{seed}.npz with il, ir (N,128,128) uint8, z32 (N,32,32) float16 (25th-percentile pooled
metric depth, non-finite values sanitised), pose (N,6) float32 [x y z roll pitch yaw], close (N,) bool.
Split 80/10/10 by course seed.

    python3 scripts/collect_stereo_v3.py --out ~/my_bot_rl/stereo_data/gazebo --pairs 50000 --servers 2
    python3 scripts/collect_stereo_v3.py --out /tmp/stereo_smoke --smoke        # one course, PNGs + geometry check
"""

import argparse
import concurrent.futures as cf
import glob
import json
import math
import multiprocessing as mp
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import threading
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from my_bot_rl.env import stereo_camera as camera  # noqa: E402

WORLD = "obstacle_course"
RIG = "stereo_rig"
RIG_RATE_HZ = 30                     # sim-time rate of the rig cameras (the robot's run at 6 Hz; only geometry matters)
STEP_ITERS = 12                      # 12 x 4 ms > one 33 ms camera period
STEP_NS = 4_000_000                  # max_step_size of worlds/terrain_fast.sdf
CAM_HEIGHT = 0.13                    # wheel radius 0.055 + camera 0.075 above the axle
HALF_BASELINE = 0.07
FOCAL_PX = 64.0 / math.tan(0.525)


def _sensor(name, y, typ, fmt, topic):
    return (f'<sensor name="{name}" type="{typ}"><pose>0 {y} 0 0 0 0</pose><always_on>1</always_on>'
            f"<visualize>false</visualize><update_rate>{RIG_RATE_HZ}</update_rate><topic>{topic}</topic>"
            f"<camera><horizontal_fov>1.05</horizontal_fov><image><width>128</width><height>128</height>"
            f"<format>{fmt}</format></image><clip><near>0.1</near><far>10.0</far></clip></camera></sensor>")


# Same intrinsics, format and placement as description/stereo_camera.xacro (left camera at +y, right at -y).
RIG_SDF = f"""<?xml version="1.0" ?>
<sdf version="1.9"><model name="{RIG}"><static>true</static><pose>0 0 -5 0 0 0</pose><link name="rig">
{_sensor("rig_left", HALF_BASELINE, "camera", "L16", "/rig/left")}
{_sensor("rig_right", -HALF_BASELINE, "camera", "L16", "/rig/right")}
{_sensor("rig_depth", HALF_BASELINE, "depth_camera", "R_FLOAT32", "/rig/depth")}
</link></model></sdf>"""


def split_of(seed: int) -> str:
    h = (int(seed) * 2654435761) % 1000
    return "train" if h < 800 else ("val" if h < 900 else "test")


def pool_depth_25(depth_m: np.ndarray) -> np.ndarray:
    d = np.nan_to_num(np.asarray(depth_m, dtype=np.float32), nan=10.0, posinf=10.0, neginf=0.10)
    d = np.clip(d, 0.10, 10.0)
    n = d.shape[0]
    blocks = d.reshape(n, 32, 4, 32, 4).transpose(0, 1, 3, 2, 4).reshape(n, 32, 32, 16)
    return np.percentile(blocks, 25, axis=-1).astype(np.float32)


def quat_from_rpy(roll, pitch, yaw):
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return (cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy)          # w, x, y, z


def forward_axis(roll, pitch, yaw):
    return np.array([math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), -math.sin(pitch)])


# ------------------------------------------------------------------------------------------------ course generation
def _gen_init(tex_dir):
    os.environ["MY_BOT_RL_V3"] = "1"
    os.environ["MY_BOT_RL_TEXTURE_UNIQUE"] = "1"
    os.environ["MY_BOT_RL_TEXTURE_DIR"] = tex_dir
    from my_bot_rl.terrain import perlin, textures
    textures.TEXTURE_DIR = tex_dir
    perlin.ATTACH_FLOOR_META = True


def gen_course(task):
    idx, phase, seed, out_dir = task
    from my_bot_rl.terrain import perlin
    t0 = time.time()
    max_h = random.Random(seed).uniform(0.08, 0.18)           # what the RL workers pass to env.reset()
    meta = perlin.generate_perlin_terrain_episode(episode_id=1, out_dir=out_dir, max_height=max_h, seed=seed,
                                                  worker_id=50_000 + idx, phase=phase)
    meta["gen_sec"] = time.time() - t0
    meta["task"] = (idx, phase, seed)
    return meta


def visual_only_sdf(src: str) -> str:
    with open(src, "r", encoding="utf-8") as fh:
        text = fh.read()
    text = re.sub(r"<collision\b.*?</collision>", "", text, flags=re.S)
    dst = src[:-4] + "_visonly.sdf"
    with open(dst, "w", encoding="utf-8") as fh:
        fh.write(text)
    return dst


def remove_course_files(meta: dict, tex_dir: str):
    base = meta["obj_path"][:-4]
    for p in glob.glob(base + "*") + glob.glob(meta["sdf_path"][:-4] + "*"):
        try:
            os.remove(p)
        except OSError:
            pass
    seed = int(meta["course_seed"])
    for p in (os.path.join(tex_dir, f"wall_s{10_000_000 + seed}.png"), os.path.join(tex_dir, f"floor_s{20_000_000 + seed}.png")):
        try:
            os.remove(p)
        except OSError:
            pass


# ------------------------------------------------------------------------------------------------ pose sampling
class PoseSampler:
    def __init__(self, meta: dict, rng: np.random.Generator):
        fl = meta["floor"]
        self.xs, self.ys = fl["xs"].astype(np.float64), fl["ys"].astype(np.float64)
        self.zf = fl["z_floor"].astype(np.float64)
        self.trav = fl["trav"]
        self.gx, self.gy = np.gradient(self.zf, self.xs[1] - self.xs[0], self.ys[1] - self.ys[0])
        self.cells = np.argwhere(self.trav)
        self.path = np.asarray(meta.get("path_xy") or [], dtype=np.float64).reshape(-1, 2)
        self.rng = rng

    def _idx(self, x, y):
        i = int(np.clip(np.searchsorted(self.xs, x), 1, len(self.xs) - 1))
        j = int(np.clip(np.searchsorted(self.ys, y), 1, len(self.ys) - 1))
        return i, j

    def floor(self, x, y):
        i, j = self._idx(x, y)
        tx = (x - self.xs[i - 1]) / (self.xs[i] - self.xs[i - 1])
        ty = (y - self.ys[j - 1]) / (self.ys[j] - self.ys[j - 1])
        z = ((1 - tx) * (1 - ty) * self.zf[i - 1, j - 1] + tx * (1 - ty) * self.zf[i, j - 1]
             + (1 - tx) * ty * self.zf[i - 1, j] + tx * ty * self.zf[i, j])
        return float(z), float(self.gx[i, j]), float(self.gy[i, j]), bool(self.trav[i, j] or self.trav[i - 1, j - 1])

    def sample(self):
        rng = self.rng
        for _ in range(50):
            if len(self.path) >= 4 and rng.random() < 0.5:
                k = int(rng.integers(len(self.path)))
                a, b = self.path[max(k - 3, 0)], self.path[min(k + 3, len(self.path) - 1)]
                heading = math.atan2(b[1] - a[1], b[0] - a[0])
                if rng.random() < 0.25:
                    heading += math.pi
                yaw = heading + rng.normal(0.0, math.radians(25.0))
                x, y = self.path[k] + rng.uniform(-0.12, 0.12, 2)
            else:
                c = self.cells[int(rng.integers(len(self.cells)))]
                x = self.xs[c[0]] + rng.uniform(-0.04, 0.04)
                y = self.ys[c[1]] + rng.uniform(-0.04, 0.04)
                yaw = rng.uniform(-math.pi, math.pi)
            z0, gx, gy, ok = self.floor(x, y)
            if not ok:
                continue
            s_fwd = gx * math.cos(yaw) + gy * math.sin(yaw)
            s_left = -gx * math.sin(yaw) + gy * math.cos(yaw)
            pitch, roll = -math.atan(s_fwd), math.atan(s_left)
            if rng.random() < 0.35:
                pitch += math.radians(rng.uniform(-28.0, 28.0))
                roll += math.radians(rng.uniform(-28.0, 28.0))
            else:
                pitch += math.radians(rng.normal(0.0, 3.0))
                roll += math.radians(rng.normal(0.0, 3.0))
            lim = math.radians(38.0)
            pitch, roll = float(np.clip(pitch, -lim, lim)), float(np.clip(roll, -lim, lim))
            z = z0 + CAM_HEIGHT + rng.uniform(-0.01, 0.02)
            yaw = math.atan2(math.sin(yaw), math.cos(yaw))
            return [float(x), float(y), float(z), roll, pitch, float(yaw)]
        return None


# ------------------------------------------------------------------------------------------------ Gazebo session
def _request_worker(conn, partition):
    """
    Makes the service requests for GzSession in a process of its own. The gz-transport Python binding keeps the GIL
    while Node.request() waits, so in a process that also has subscriptions an image callback arriving during a
    request blocks the transport thread that should deliver the reply: every request then runs into its timeout.
    """
    import importlib
    os.environ["GZ_PARTITION"] = partition
    from gz.transport13 import Node
    node = Node()
    while True:
        item = conn.recv()
        if item is None:
            return
        service, req_mod, req_cls, req_bytes, rep_mod, rep_cls, timeout = item
        Req = getattr(importlib.import_module(req_mod), req_cls)
        Rep = getattr(importlib.import_module(rep_mod), rep_cls)
        req = Req()
        req.ParseFromString(req_bytes)
        try:
            ok, rep = node.request(service, req, Req, Rep, int(timeout))
            conn.send((bool(ok), rep.SerializeToString() if ok else b""))
        except Exception:
            conn.send((False, b""))


class _RequestProxy:
    def __init__(self, partition: str):
        ctx = mp.get_context("spawn")
        self.conn, child = ctx.Pipe()
        self.proc = ctx.Process(target=_request_worker, args=(child, partition), daemon=True)
        self.proc.start()

    def request(self, service, req, rep_cls, timeout_ms):
        self.conn.send((service, type(req).__module__, type(req).__name__, req.SerializeToString(),
                        rep_cls.__module__, rep_cls.__name__, timeout_ms))
        if not self.conn.poll(timeout_ms / 1000.0 + 10.0):
            raise RuntimeError(f"request helper stuck on {service}")
        ok, data = self.conn.recv()
        rep = rep_cls()
        if ok:
            rep.ParseFromString(data)
        return ok, rep

    def close(self):
        try:
            self.conn.send(None)
            self.proc.join(timeout=5)
        except Exception:
            pass
        if self.proc.is_alive():
            self.proc.kill()


class GzSession:
    def __init__(self, world_path: str, partition: str, log_path: str):
        self.world_path, self.partition, self.log_path = world_path, partition, log_path
        self.proc = None
        self.node = None
        self.proxy = None
        self.lock = threading.Lock()
        self.frames = {"l": {}, "r": {}, "d": {}}
        self.sim_ns = -1                     # latest /clock (published while paused too)

    # -- server
    def start(self):
        from gz.transport13 import Node
        os.environ["GZ_PARTITION"] = self.partition
        env = dict(os.environ)
        env.setdefault("__EGL_VENDOR_LIBRARY_DIRS", "/usr/share/glvnd/egl_vendor.d")
        self.log = open(self.log_path, "a")
        self.proc = subprocess.Popen(["gz", "sim", "-s", self.world_path], env=env, stdout=self.log,
                                     stderr=subprocess.STDOUT, start_new_session=True)
        if self.proxy is None:
            self.proxy = _RequestProxy(self.partition)
        if self.node is None:
            self.node = Node()
            from gz.msgs10.clock_pb2 import Clock
            from gz.msgs10.image_pb2 import Image
            for key, topic in (("l", "/rig/left"), ("r", "/rig/right"), ("d", "/rig/depth")):
                self.node.subscribe(Image, topic, self._cb(key))
            self.node.subscribe(Clock, f"/world/{WORLD}/clock", self._clock_cb)
        t0 = time.time()
        while time.time() - t0 < 90:
            if self.proc.poll() is not None:
                raise RuntimeError(f"gz sim exited with {self.proc.returncode}, see {self.log_path}")
            if self.control(pause=True, timeout=1000):
                break
            time.sleep(0.5)
        else:
            raise RuntimeError("gz sim did not answer within 90 s")
        with self.lock:
            for d in self.frames.values():
                d.clear()
            self.sim_ns = -1
        if not self.create_sdf(RIG_SDF):
            raise RuntimeError("could not spawn the camera rig")
        self.capture([0.0, 0.0, 3.0, 0.0, 0.0, 0.0], first_timeout=60.0)       # first render compiles the shaders

    def stop(self):
        if self.proc is not None and self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGINT)
                self.proc.wait(timeout=15)
            except Exception:
                try:
                    os.killpg(self.proc.pid, signal.SIGKILL)
                except Exception:
                    pass
        self.proc = None

    # -- transport helpers
    def _cb(self, key):
        def cb(msg):
            st = int(msg.header.stamp.sec) * 1_000_000_000 + int(msg.header.stamp.nsec)
            with self.lock:
                d = self.frames[key]
                d[st] = bytes(msg.data)
                if len(d) > 8:
                    for old in sorted(d)[:-8]:
                        del d[old]
        return cb

    def _clock_cb(self, msg):
        ns = int(msg.sim.sec) * 1_000_000_000 + int(msg.sim.nsec)
        with self.lock:
            if ns > self.sim_ns:
                self.sim_ns = ns

    def _req(self, service, req, rep_type, timeout=5000):
        ok, rep = self.proxy.request(service, req, rep_type, timeout)
        return bool(ok) and bool(getattr(rep, "data", True))

    def close(self):
        self.stop()
        if self.proxy is not None:
            self.proxy.close()
            self.proxy = None

    def control(self, pause=True, multi_step=0, timeout=3000):
        from gz.msgs10.boolean_pb2 import Boolean
        from gz.msgs10.world_control_pb2 import WorldControl
        req = WorldControl()
        req.pause = pause
        if multi_step:
            req.multi_step = int(multi_step)
        return self._req(f"/world/{WORLD}/control", req, Boolean, timeout)

    def create_sdf(self, sdf_text=None, sdf_filename=None):
        from gz.msgs10.boolean_pb2 import Boolean
        from gz.msgs10.entity_factory_pb2 import EntityFactory
        req = EntityFactory()
        if sdf_text is not None:
            req.sdf = sdf_text
        else:
            req.sdf_filename = sdf_filename
        req.allow_renaming = False
        return self._req(f"/world/{WORLD}/create/blocking", req, Boolean, 60000)

    def remove_model(self, name):
        from gz.msgs10.boolean_pb2 import Boolean
        from gz.msgs10.entity_pb2 import Entity
        req = Entity()
        req.name = name
        req.type = Entity.MODEL
        return self._req(f"/world/{WORLD}/remove/blocking", req, Boolean, 20000)

    def set_lights(self, params):
        from gz.msgs10.boolean_pb2 import Boolean
        from my_bot_rl.terrain import lighting
        return all(self._req(f"/world/{WORLD}/light_config/blocking", m, Boolean, 5000) for m in lighting.light_msgs(params))

    def set_rig_pose(self, pose):
        """Queued by the server and applied at the start of the next iteration (the blocking variant never answers
        while the world is paused)."""
        from gz.msgs10.boolean_pb2 import Boolean
        from gz.msgs10.pose_pb2 import Pose
        req = Pose()
        req.name = RIG
        req.position.x, req.position.y, req.position.z = pose[0], pose[1], pose[2]
        w, x, y, z = quat_from_rpy(pose[3], pose[4], pose[5])
        req.orientation.w, req.orientation.x, req.orientation.y, req.orientation.z = w, x, y, z
        return self._req(f"/world/{WORLD}/set_pose", req, Boolean, 3000)

    def _sim_ns(self):
        with self.lock:
            return self.sim_ns

    def _wait_sim(self, target_ns, timeout):
        t_end = time.time() + timeout
        while time.time() < t_end:
            if self._sim_ns() >= target_ns:
                return True
            time.sleep(0.001)
        return False

    def capture(self, pose, first_timeout=3.0):
        """
        Teleport the rig and return (il, ir, depth) of a frame rendered after the move. The world is paused between
        captures and only this process steps it, so a frame belongs to the new pose iff its stamp is later than the
        sim time at which the pose was queued.
        """
        t_set = self._sim_ns()
        if not self.set_rig_pose(pose):
            return None
        for attempt in range(4):
            t0 = self._sim_ns()
            self.control(pause=True, multi_step=STEP_ITERS, timeout=500)
            self._wait_sim(t0 + (STEP_ITERS - 1) * STEP_NS, timeout=first_timeout if attempt == 0 else 5.0)
            t_end = time.time() + (first_timeout if attempt == 0 else 5.0)
            while time.time() < t_end:
                with self.lock:
                    common = set(self.frames["l"]) & set(self.frames["r"]) & set(self.frames["d"])
                    cands = [s for s in common if s > t_set]
                    if cands:
                        s = max(cands)
                        l, r, d = self.frames["l"][s], self.frames["r"][s], self.frames["d"][s]
                    else:
                        s = None
                if s is not None:
                    # let this multi-step finish before the next pose is queued
                    self._wait_sim(t0 + STEP_ITERS * STEP_NS, timeout=2.0)
                    il, ir, _ = camera.to_u8(camera.from_bytes_l16(l), camera.from_bytes_l16(r))
                    return il, ir, np.frombuffer(d, np.float32).reshape(128, 128).copy()
                time.sleep(0.002)
        return None


# ------------------------------------------------------------------------------------------------ collection
def usable(il, ir, z32):
    valid = float(((z32 >= 0.24) & (z32 <= 10.0)).mean())
    return valid >= 0.35 and float(il.std()) >= 3.0 and float(ir.std()) >= 3.0


def collect_course(gz: GzSession, meta: dict, n_views: int, rng: np.random.Generator, close_prob: float):
    sampler = PoseSampler(meta, rng)
    il_l, ir_l, z_l, pose_l, close_l = [], [], [], [], []
    stats = {"tries": 0, "rejected": 0, "timeouts": 0}
    first = True
    while len(pose_l) < n_views and stats["tries"] < 3 * n_views:
        stats["tries"] += 1
        pose = sampler.sample()
        if pose is None:
            break
        got = gz.capture(pose, first_timeout=15.0 if first else 1.5)
        first = False
        if got is None:
            stats["timeouts"] += 1
            continue
        il, ir, dep = got
        z32 = pool_depth_25(dep[None])[0]
        if not usable(il, ir, z32):
            stats["rejected"] += 1
            continue
        il_l.append(il), ir_l.append(ir), z_l.append(z32), pose_l.append(pose), close_l.append(False)
        if rng.random() < close_prob:
            c = dep[48:80, 48:80]
            c = c[np.isfinite(c)]
            zc = float(np.median(c)) if c.size > 100 else float("nan")
            if 0.62 < zc < 4.0:
                fwd = forward_axis(pose[3], pose[4], pose[5])
                p2 = list(pose)
                p2[0:3] = list(np.asarray(pose[0:3]) + fwd * (zc - rng.uniform(0.25, 0.60)))
                got = gz.capture(p2)
                if got is not None:
                    il, ir, dep = got
                    z32 = pool_depth_25(dep[None])[0]
                    if usable(il, ir, z32):
                        il_l.append(il), ir_l.append(ir), z_l.append(z32), pose_l.append(p2), close_l.append(True)
    if not pose_l:
        return None, stats
    return {"il": np.stack(il_l), "ir": np.stack(ir_l), "z32": np.stack(z_l).astype(np.float16),
            "pose": np.asarray(pose_l, np.float32), "close": np.asarray(close_l)}, stats


def _raise_exit(signum, frame):
    raise SystemExit(128 + signum)


def run_shard(args, shard: int):
    signal.signal(signal.SIGTERM, _raise_exit)          # so the finally below stops this shard's Gazebo server
    out = os.path.expanduser(args.out)
    work = os.path.join(args.work, f"shard{shard}")
    tex_dir = os.path.join(work, "textures")
    course_dir = os.path.join(work, "courses")
    for d in (out, tex_dir, course_dir):
        os.makedirs(d, exist_ok=True)
    from my_bot_rl.terrain import lighting
    pkg = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    src_world = os.path.join(pkg, "worlds", "terrain_fast.sdf")
    if not os.path.exists(src_world):
        from ament_index_python.packages import get_package_share_directory
        src_world = os.path.join(get_package_share_directory("my_bot_rl"), "worlds", "terrain_fast.sdf")
    world = lighting.make_v3_world(src_world, os.path.join(work, "terrain_v3.sdf"))

    rng_py = random.Random(args.seed * 1000 + shard)
    rng = np.random.default_rng(args.seed * 1000 + shard)
    phases = [1, 2, 3, 4, 5, 6, 7, 8]
    target = args.pairs // args.servers + (1 if shard < args.pairs % args.servers else 0)
    status_path = os.path.join(out, f"progress_shard{shard}.json")
    n_pairs, n_courses, t_start = 0, 0, time.time()
    done_files = glob.glob(os.path.join(out, f"*_s{shard}c*.npz"))
    for f in done_files:                                   # resume: count what this shard already wrote
        with np.load(f) as z:
            n_pairs += int(z["il"].shape[0])
        n_courses += 1

    gz = GzSession(world, f"stereo_collect_{os.getpid()}_{shard}", os.path.join(work, "gz_server.log"))
    ctx = mp.get_context("spawn")
    pool = cf.ProcessPoolExecutor(max_workers=args.gen_workers, mp_context=ctx, initializer=_gen_init,
                                  initargs=(tex_dir,))
    task_i = n_courses

    def submit():
        nonlocal task_i
        phase = phases[(task_i + shard * 3) % len(phases)] if args.phase == 0 else args.phase
        seed = rng_py.randint(1, 2_000_000_000)
        fut = pool.submit(gen_course, (shard * 100_000 + task_i, phase, seed, course_dir))
        task_i += 1
        return fut

    pending = [submit() for _ in range(args.gen_workers + 1)]
    courses_on_server = 0
    try:
        gz.start()
        while n_pairs < target and pending:
            meta = pending.pop(0).result()
            pending.append(submit())
            if courses_on_server >= args.courses_per_server:
                gz.stop()
                gz.start()
                courses_on_server = 0
            t0 = time.time()
            vis_sdf = visual_only_sdf(meta["sdf_path"])
            if not gz.create_sdf(sdf_filename=vis_sdf):
                print(f"[shard {shard}] course create failed, restarting the server", flush=True)
                gz.stop()
                gz.start()
                courses_on_server = 0
                remove_course_files(meta, tex_dir)
                continue
            courses_on_server += 1
            lp = lighting.random_lights(rng_py)
            gz.set_lights(lp)
            t_load = time.time() - t0
            n_views = args.views_per_course if not args.smoke else 12
            data, st = collect_course(gz, meta, n_views, rng, args.close_prob)
            gz.remove_model("course_obstacles")
            t_cap = time.time() - t0 - t_load
            idx, phase, seed = meta["task"]
            if data is not None:
                split = split_of(seed)
                name = f"{split}_p{phase}_{seed}_s{shard}c{n_courses}.npz"
                tmp = os.path.join(out, name + ".tmp.npz")
                np.savez_compressed(tmp, phase=np.int16(phase), seed=np.int64(seed), lights=json.dumps(lp), **data)
                os.replace(tmp, os.path.join(out, name))
                n_pairs += int(data["il"].shape[0])
                if args.smoke:
                    smoke_report(data, out)
            n_courses += 1
            if not args.smoke:
                remove_course_files(meta, tex_dir)
            rate = n_pairs / max((time.time() - t_start) / 60.0, 1e-6)
            rec = {"shard": shard, "pairs": n_pairs, "target": target, "courses": n_courses,
                   "pairs_per_min": round(rate, 1), "last": {"phase": phase, "seed": seed,
                   "n": 0 if data is None else int(data["il"].shape[0]), "gen_s": round(meta["gen_sec"], 1),
                   "load_s": round(t_load, 1), "capture_s": round(t_cap, 1), **st}, "time": time.strftime("%H:%M:%S")}
            with open(status_path + ".tmp", "w") as fh:
                json.dump(rec, fh)
            os.replace(status_path + ".tmp", status_path)
            print(f"[shard {shard}] {json.dumps(rec)}", flush=True)
            if args.smoke:
                break
    finally:
        gz.close()
        for f in pending:
            f.cancel()
        pool.shutdown(wait=False, cancel_futures=True)
    return n_pairs


def probe(args):
    """Capture timing and consistency on the empty world (no course): --probe."""
    from my_bot_rl.terrain import lighting
    work = os.path.join(args.work, "probe")
    os.makedirs(work, exist_ok=True)
    pkg = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    world = lighting.make_v3_world(os.path.join(pkg, "worlds", "terrain_fast.sdf"), os.path.join(work, "terrain_v3.sdf"))
    gz = GzSession(world, f"stereo_probe_{os.getpid()}", os.path.join(work, "gz_server.log"))
    try:
        t0 = time.time()
        gz.start()
        print(f"start + rig + first render: {time.time() - t0:.1f} s", flush=True)
        t0 = time.time()
        print("lights:", gz.set_lights(lighting.random_lights(random.Random(1))), f"{1000 * (time.time() - t0):.0f} ms")
        deps, t0 = [], time.time()
        for i in range(40):
            got = gz.capture([0.4 * (i % 6) - 1.0, 0.3 * (i % 4), 0.3 + 0.05 * (i % 3), 0.0, 0.25, 0.7 * i])
            if got is not None:
                deps.append(np.nan_to_num(got[2], posinf=10.0, neginf=0.1))
        dt = time.time() - t0
        print(f"40 captures: ok={len(deps)} in {dt:.1f} s ({40 / dt:.1f}/s)", flush=True)
        print("depth change between consecutive captures (m):",
              [round(float(np.abs(deps[i] - deps[i - 1]).mean()), 2) for i in range(1, len(deps))])
        a = gz.capture([0.5, 0.5, 0.3, 0.0, 0.3, 1.0])
        b = gz.capture([0.5, 0.5, 0.3, 0.0, 0.3, 1.0])
        if a is not None and b is not None:
            print("same pose twice, max |depth diff| (m):",
                  float(np.abs(np.nan_to_num(a[2], posinf=10) - np.nan_to_num(b[2], posinf=10)).max()))
    finally:
        gz.close()


def smoke_report(data: dict, out: str):
    """PNGs of the first views and the geometry check: the right image shifted by the ground-truth disparity must
    match the left image much better than the unshifted one (and than a shift the wrong way)."""
    from PIL import Image
    sm = os.path.join(out, "smoke")
    os.makedirs(sm, exist_ok=True)
    errs = {"shift_x-d": [], "no_shift": [], "shift_x+d": []}
    for k in range(min(len(data["il"]), 12)):
        il, ir, z = data["il"][k].astype(np.float32), data["ir"][k].astype(np.float32), data["z32"][k].astype(np.float32)
        zf = np.kron(z, np.ones((4, 4), np.float32))
        d = FOCAL_PX * 2 * HALF_BASELINE / zf
        valid = (zf >= 0.3) & (zf <= 6.0)
        xs = np.arange(128, dtype=np.float32)[None, :].repeat(128, 0)
        for key, sgn in (("shift_x-d", -1.0), ("no_shift", 0.0), ("shift_x+d", 1.0)):
            xr = xs + sgn * d
            ok = valid & (xr >= 0) & (xr <= 126)
            x0 = np.clip(np.floor(xr).astype(int), 0, 126)
            t = xr - x0
            rows = np.arange(128)[:, None].repeat(128, 1)
            warped = (1 - t) * ir[rows, x0] + t * ir[rows, x0 + 1]
            if ok.sum() > 200:
                errs[key].append(float(np.abs(warped - il)[ok].mean()))
        vis = np.concatenate([data["il"][k], data["ir"][k],
                              (255 * np.exp(-0.5 * np.kron(z, np.ones((4, 4))))).astype(np.uint8)], 1)
        Image.fromarray(vis).resize((768, 256), Image.NEAREST).save(os.path.join(sm, f"view_{k:02d}.png"))
    print("SMOKE photometric error (gray levels, mean over views):",
          {k: round(float(np.mean(v)), 2) if v else None for k, v in errs.items()}, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default="/tmp/stereo_collect_work")
    ap.add_argument("--pairs", type=int, default=50_000)
    ap.add_argument("--servers", type=int, default=2)
    ap.add_argument("--gen-workers", type=int, default=3)
    ap.add_argument("--views-per-course", type=int, default=170)
    ap.add_argument("--close-prob", type=float, default=0.4)
    ap.add_argument("--courses-per-server", type=int, default=8)
    ap.add_argument("--phase", type=int, default=0, help="0 = cycle phases 1..8")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--shard", type=int, default=-1, help=argparse.SUPPRESS)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--probe", action="store_true")
    args = ap.parse_args()
    if args.probe:
        probe(args)
        return
    if args.smoke:
        args.servers, args.pairs, args.gen_workers = 1, 1, 1
        args.phase = args.phase or 3
        run_shard(args, 0)
        return
    if args.shard >= 0:
        run_shard(args, args.shard)
        return
    procs = []
    os.makedirs(os.path.expanduser(args.out), exist_ok=True)
    for s in range(args.servers):
        cmd = [sys.executable, os.path.abspath(__file__)] + sys.argv[1:] + ["--shard", str(s)]
        log = open(os.path.join(os.path.expanduser(args.out), f"collect_shard{s}.txt"), "a")
        procs.append(subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT))
        time.sleep(5)

    def _term(signum, frame):
        for p in procs:
            if p.poll() is None:
                p.send_signal(signal.SIGTERM)
    signal.signal(signal.SIGTERM, _term)
    codes = [p.wait() for p in procs]
    print("shards finished with", codes, flush=True)
    sys.exit(max(codes) if codes else 0)


if __name__ == "__main__":
    main()
