#!/usr/bin/env python3
"""
Headless Gazebo wall test: drive the real robot model straight into walls at the policy's top speed (0.48 m/s)
and at the Ackermann plugin's full speed (1.2 m/s), keep pushing for 2 s after contact, and check that it never
ends up inside, through or on top of a wall. Same physics settings as training (worlds/terrain_fast.sdf: DART,
4 ms steps); the Sensors system is left out (physics only, starts in seconds).

Maps: a phase-8 box maze and real places (native box walls, this branch) and a phase-8 Perlin mesh (old maps).

    source environment/activate_rl.sh
    python3 tools/native_maps/wall_test.py                         # all maps -> docs/native_maps/wall_test.{json,png}
    python3 tools/native_maps/wall_test.py --maps boxmaze perlin --setups 3

Per trial: max penetration of the robot footprint (0.39 x 0.34 m) into a wall (exact for box maps, +/-0.05 m on
the Perlin grid), robot centre inside a wall, passed through (centre beyond the wall's far face), climbed (base
more than 0.20 m above the floor), max tilt, impact speed. PASS = reached the wall, penetration < 3 cm, never
inside / through / on top.
"""

import argparse
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np
from scipy import ndimage

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PKG = os.path.join(REPO, "ros2_ws", "src", "my_bot_rl")
sys.path.insert(0, PKG)

from my_bot_rl.terrain import boxworld as bw                                  # noqa: E402

WORLD = "obstacle_course"
HALF_L, HALF_W = 0.195, 0.17             # robot collision footprint half sizes (front wheels at +/-0.195 m)
REST_Z = 0.055                           # base_link height when standing on its wheels (wheel radius)
SPEEDS = (0.48, 1.2)
PUSH_S = 2.0
PEN_TOL = 0.03


# ------------------------------------------------------------------------------------------------ geometry
class BoxGeom:
    """Exact geometry of box/cylinder primitives."""

    def __init__(self, prims):
        self.boxes = [p for p in prims if p["type"] == "box"]
        self.cyls = [p for p in prims if p["type"] == "cyl"]

    def depth(self, px, py):
        """Penetration depth of points into the nearest solid (> 0 inside, < 0 = clearance, capped at -1)."""
        px, py = np.asarray(px, float), np.asarray(py, float)
        d = np.full(px.shape, -1.0)
        for b in self.boxes:
            c, s = math.cos(b["yaw"]), math.sin(b["yaw"])
            dx, dy = px - b["x"], py - b["y"]
            u, v = np.abs(c * dx + s * dy) - 0.5 * b["sx"], np.abs(-s * dx + c * dy) - 0.5 * b["sy"]
            outside = np.hypot(np.maximum(u, 0), np.maximum(v, 0))
            inside = np.minimum(np.maximum(u, v), 0)
            d = np.maximum(d, -(outside + inside))
        for cy in self.cyls:
            d = np.maximum(d, cy["r"] - np.hypot(px - cy["x"], py - cy["y"]))
        return d

    def ray(self, x, y, th):
        """Distance to the first wall along the ray and that wall's thickness along the ray."""
        dx, dy = math.cos(th), math.sin(th)
        best = (math.inf, 0.0)
        for b in self.boxes:
            c, s = math.cos(b["yaw"]), math.sin(b["yaw"])
            ox, oy = c * (x - b["x"]) + s * (y - b["y"]), -s * (x - b["x"]) + c * (y - b["y"])
            ux, uy = c * dx + s * dy, -s * dx + c * dy
            t0, t1 = -math.inf, math.inf
            for o, u, h in ((ox, ux, 0.5 * b["sx"]), (oy, uy, 0.5 * b["sy"])):
                if abs(u) < 1e-12:
                    if abs(o) > h:
                        t0, t1 = 1.0, 0.0
                        break
                    continue
                a1, a2 = (-h - o) / u, (h - o) / u
                t0, t1 = max(t0, min(a1, a2)), min(t1, max(a1, a2))
            if t0 <= t1 and t0 > 0 and t0 < best[0]:
                best = (t0, t1 - t0)
        for cy in self.cyls:
            fx, fy = x - cy["x"], y - cy["y"]
            bq = fx * dx + fy * dy
            disc = bq * bq - (fx * fx + fy * fy - cy["r"] ** 2)
            if disc > 0:
                t0 = -bq - math.sqrt(disc)
                if 0 < t0 < best[0]:
                    best = (t0, 2 * math.sqrt(disc))
        return best

    def floor(self, x, y):
        return 0.0

    def subset(self, x, y, radius):
        """Only the primitives that can matter within radius of (x, y) (speed: real maps have ~900 boxes)."""
        keep = [p for p in self.boxes + self.cyls
                if math.hypot(p["x"] - x, p["y"] - y) - 0.5 * math.hypot(p.get("sx", 2 * p.get("r", 0)),
                                                                          p.get("sy", 2 * p.get("r", 0))) <= radius]
        return BoxGeom(keep)


class GridGeom:
    """Approximate geometry from a 2D solid grid (Perlin: car-band solid), +/- half a cell."""

    def __init__(self, solid, xs, ys, z_floor=None):
        self.solid, self.xs, self.ys, self.zf = solid, xs, ys, z_floor
        self.res = float(xs[1] - xs[0])
        self.d_in = ndimage.distance_transform_edt(solid) * self.res
        self.d_out = ndimage.distance_transform_edt(np.pad(~solid, 1, constant_values=False))[1:-1, 1:-1] * self.res

    def _ij(self, px, py):
        i = np.clip(np.rint((np.asarray(px) - self.xs[0]) / self.res).astype(int), 0, len(self.xs) - 1)
        j = np.clip(np.rint((np.asarray(py) - self.ys[0]) / self.res).astype(int), 0, len(self.ys) - 1)
        return i, j

    def depth(self, px, py):
        i, j = self._ij(px, py)
        return np.where(self.solid[i, j], self.d_in[i, j] - 0.5 * self.res, -(self.d_out[i, j] - 0.5 * self.res))

    def ray(self, x, y, th, step=0.01, max_t=4.0):
        ts = np.arange(step, max_t, step)
        i, j = self._ij(x + ts * math.cos(th), y + ts * math.sin(th))
        hit = self.solid[i, j]
        if not hit.any():
            return math.inf, 0.0
        k = int(np.argmax(hit))
        after = ~hit[k:]
        thick = (int(np.argmax(after)) if after.any() else len(after)) * step
        return float(ts[k] - 0.5 * self.res), thick

    def floor(self, x, y):
        if self.zf is None:
            return 0.0
        i, j = self._ij(x, y)
        return self.zf[i, j]

    def subset(self, x, y, radius):
        return self


def footprint(x, y, yaw, n=10):
    """Points on the robot's rectangular footprint outline; x, y, yaw may be arrays (-> shape (len, 4n))."""
    us = np.r_[np.linspace(-HALF_L, HALF_L, n), np.full(n, HALF_L), np.linspace(-HALF_L, HALF_L, n), np.full(n, -HALF_L)]
    vs = np.r_[np.full(n, HALF_W), np.linspace(-HALF_W, HALF_W, n), np.full(n, -HALF_W), np.linspace(-HALF_W, HALF_W, n)]
    x, y, yaw = (np.atleast_1d(np.asarray(v, float))[:, None] for v in (x, y, yaw))
    c, s = np.cos(yaw), np.sin(yaw)
    return x + c * us - s * vs, y + s * us + c * vs


def pick_setups(geom, free_mask, clear, xs, ys, n, dirs, rng, dist=(1.15, 1.8)):
    """Start poses facing a wall dist m ahead (centre to face), with a clear lane for the robot body.
    clear = grid distance to the nearest wall (pre-filter, the exact checks follow)."""
    cells = np.argwhere(free_mask & (clear >= 0.40))
    order = list(range(len(cells)))
    rng.shuffle(order)
    out = []
    for i, j in (cells[k] for k in order[:20000]):
        x, y = float(xs[i]), float(ys[j])
        if any(math.hypot(x - o["x"], y - o["y"]) < 2.0 for o in out):
            continue
        geom_l = geom.subset(x, y, 3.0)
        for th in rng.sample(dirs, len(dirs)):
            L, thick = geom_l.ray(x, y, th)
            if not (dist[0] <= L <= dist[1]) or thick < 0.12:
                continue
            ts = np.arange(0.0, L - HALF_L - 0.05, 0.05)
            c, s = math.cos(th), math.sin(th)
            side = []
            for off in (-(HALF_W + 0.06), 0.0, HALF_W + 0.06):
                side.append(geom_l.depth(x + ts * c - off * s, y + ts * s + off * c))
            if max(a.max() for a in side) > -0.03:
                continue
            # the face must be roughly square to the ray: rays 0.12 m left/right hit within 0.12 m of L
            Ll, _ = geom_l.ray(x - 0.12 * s, y + 0.12 * c, th)
            Lr, _ = geom_l.ray(x + 0.12 * s, y - 0.12 * c, th)
            if abs(Ll - L) > 0.12 or abs(Lr - L) > 0.12:
                continue
            out.append({"x": x, "y": y, "yaw": th, "wall_dist": round(L, 3), "wall_thick": round(thick, 3)})
            break
        if len(out) >= n:
            break
    return out


# ------------------------------------------------------------------------------------------------ gazebo
class Sim:
    def __init__(self, world_sdf, partition):
        os.environ["GZ_PARTITION"] = partition
        os.environ.setdefault("GZ_IP", "127.0.0.1")
        from gz.transport13 import Node
        from gz.msgs10.clock_pb2 import Clock
        from gz.msgs10.pose_pb2 import Pose
        from gz.msgs10.twist_pb2 import Twist
        self.log = open(os.path.join(tempfile.gettempdir(), f"wall_test_gz_{partition}.log"), "w")
        self.proc = subprocess.Popen(["gz", "sim", "-s", "-r", "-v", "2", world_sdf], stdout=self.log,
                                     stderr=subprocess.STDOUT, env=dict(os.environ))
        self.node = Node()
        self.lock = threading.Lock()
        self.sim_t = 0.0
        self.samples = None
        self.last_pose = None
        self.node.subscribe(Clock, f"/world/{WORLD}/clock", self._on_clock)
        self.node.subscribe(Pose, "/model/my_bot/pose", self._on_pose)
        self.cmd = self.node.advertise("/cmd_vel", Twist)
        self.Twist = Twist
        t_end = time.time() + 60
        while time.time() < t_end and self.sim_t <= 0.0:
            time.sleep(0.1)
        if self.sim_t <= 0.0:
            raise RuntimeError("gz sim server did not start (see the log in /tmp)")

    def _on_clock(self, msg):
        self.sim_t = msg.sim.sec + 1e-9 * msg.sim.nsec

    def _on_pose(self, msg):
        if msg.name and msg.name != "my_bot":
            return
        q = msg.orientation
        roll = math.atan2(2 * (q.w * q.x + q.y * q.z), 1 - 2 * (q.x * q.x + q.y * q.y))
        pitch = math.asin(max(-1.0, min(1.0, 2 * (q.w * q.y - q.z * q.x))))
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        t = msg.header.stamp.sec + 1e-9 * msg.header.stamp.nsec
        s = (t, msg.position.x, msg.position.y, msg.position.z, roll, pitch, yaw)
        with self.lock:
            self.last_pose = s
            if self.samples is not None:
                self.samples.append(s)

    def request(self, service, req_type, req_text, timeout_ms=20000, quiet=False):
        """Service call through the gz CLI: a blocking Node.request() in this process holds the GIL while the
        transport thread waits for it to run our clock/pose callbacks, so the reply never arrives (timeout)."""
        cmd = ["gz", "service", "-s", service, "--reqtype", req_type, "--reptype", "gz.msgs.Boolean",
               "--timeout", str(timeout_ms), "--req", req_text]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_ms / 1000.0 + 15)
        ok = "data: true" in r.stdout
        if not ok and not quiet:
            print(f"   [service {service} failed: {r.stdout.strip()[:200]} {r.stderr.strip()[:200]}]")
        return ok

    def create(self, sdf_filename, name="", pose=None):
        req = f'sdf_filename: "{sdf_filename}", allow_renaming: false'
        if name:
            req += f', name: "{name}"'
        if pose is not None:
            req += ", pose: {position: {x: %.4f, y: %.4f, z: %.4f}}" % tuple(pose)
        return self.request(f"/world/{WORLD}/create", "gz.msgs.EntityFactory", req)

    def remove(self, name):
        return self.request(f"/world/{WORLD}/remove", "gz.msgs.Entity", f'name: "{name}", type: MODEL', quiet=True)

    def set_pose(self, x, y, z, yaw, name="my_bot"):
        req = (f'name: "{name}", position: {{x: {x:.4f}, y: {y:.4f}, z: {z:.4f}}}, '
               f'orientation: {{x: 0, y: 0, z: {math.sin(0.5 * yaw):.6f}, w: {math.cos(0.5 * yaw):.6f}}}')
        return self.request(f"/world/{WORLD}/set_pose", "gz.msgs.Pose", req)

    def drive(self, v):
        m = self.Twist()
        m.linear.x = float(v)
        self.cmd.publish(m)

    def run_for(self, dt, v=None, timeout=120.0):
        """Wait dt seconds of sim time, re-sending the drive command every few ms."""
        t_goal = self.sim_t + dt
        t_end = time.time() + timeout
        while self.sim_t < t_goal and time.time() < t_end:
            if v is not None:
                self.drive(v)
            time.sleep(0.003)

    def close(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.log.close()


def make_world():
    with open(os.path.join(PKG, "worlds", "terrain_fast.sdf"), "r", encoding="utf-8") as f:
        sdf = f.read()
    a = sdf.index('<plugin filename="gz-sim-sensors-system"')
    b = sdf.index("</plugin>", a) + len("</plugin>")
    sdf = sdf[:a] + "<!-- Sensors system removed: physics-only wall test -->" + sdf[b:]
    g0, g1 = sdf.index("<gui"), sdf.index("</gui>") + len("</gui>")
    sdf = sdf[:g0] + sdf[g1:]
    path = os.path.join(tempfile.gettempdir(), "wall_test_world.sdf")
    with open(path, "w", encoding="utf-8") as f:
        f.write(sdf)
    return path


def robot_urdf():
    """The training robot (xacro), written to a file for the create service."""
    import xacro
    doc = xacro.process_file(os.path.join(PKG, "description", "robot.urdf.xacro"),
                             mappings={"enable_chase_cam": "false"})
    urdf = doc.toxml()
    # denser pose samples for the measurement (training uses 20 Hz)
    urdf = urdf.replace("<update_frequency>20</update_frequency>", "<update_frequency>250</update_frequency>")
    path = os.path.join(tempfile.gettempdir(), "wall_test_robot.urdf")
    with open(path, "w", encoding="utf-8") as f:
        f.write(urdf)
    return path


# ------------------------------------------------------------------------------------------------ maps
def _grid_clear(occ, res):
    return ndimage.distance_transform_edt(np.pad(~occ, 1, constant_values=False))[1:-1, 1:-1] * res


def load_map(kind, seed):
    """-> (meta, geometry, free mask, clearance grid, xs, ys, directions)"""
    out_dir = os.path.join(tempfile.gettempdir(), "wall_test_maps")
    axis_dirs = [0.0, math.pi / 2, math.pi, -math.pi / 2]
    if kind == "boxmaze" or kind.startswith("real:"):
        if kind == "boxmaze":
            from my_bot_rl.terrain.box_maze import generate_box_maze_episode
            meta = generate_box_maze_episode(1, out_dir=out_dir, seed=seed, worker_id=97, phase=8)
        else:
            from my_bot_rl.terrain.real_places import generate_real_place_episode
            meta = generate_real_place_episode(1, out_dir=out_dir, seed=seed, worker_id=97, phase=8,
                                               map_name=kind[5:])
        hx, hy = 0.5 * meta["arena_dims"][0], 0.5 * meta["arena_dims"][1]
        geom = BoxGeom(meta["prims"] + bw.perimeter_walls(hx, hy))
        xs, ys = np.asarray(meta["geo_xs"], float), np.asarray(meta["geo_ys"], float)
        occ = np.asarray(meta["occupancy"], bool)
        res = float(xs[1] - xs[0])
        free = bw.largest_component(bw.eroded_free(occ, res))
        rotated = any(abs(p.get("yaw", 0.0)) > 1e-3 for p in meta["prims"])
        dirs = [k * math.pi / 4 for k in range(8)] if rotated else axis_dirs
        return meta, geom, free, _grid_clear(occ, res), xs, ys, dirs
    if kind == "perlin":
        from my_bot_rl.terrain import perlin
        cap = {}
        orig = perlin._compute_geodesic_dist_grid

        def spy(field, z_floor, xs, ys, zs, gx, gy):
            cap.update(field=field, z_floor=z_floor, xs=np.asarray(xs), ys=np.asarray(ys), zs=np.asarray(zs))
            return orig(field, z_floor, xs, ys, zs, gx, gy)

        perlin._compute_geodesic_dist_grid = spy
        try:
            meta = perlin.generate_perlin_terrain_episode(1, out_dir=out_dir, seed=seed, worker_id=97, phase=8)
        finally:
            perlin._compute_geodesic_dist_grid = orig
        f, zf, xs, ys, zs = cap["field"], cap["z_floor"], cap["xs"], cap["ys"], cap["zs"]
        z = zs[None, None, :]
        band = (z >= zf[:, :, None] + 0.035) & (z <= zf[:, :, None] + 0.38)
        solid = np.where(band, f, 10.0).min(axis=2) <= 0.0
        solid[0, :] = solid[-1, :] = solid[:, 0] = solid[:, -1] = True     # perimeter walls just outside the grid
        geom = GridGeom(solid, xs, ys, zf)
        free = perlin._compute_eroded_traversable(f, zf, xs, ys, zs)
        return meta, geom, free, geom.d_out, xs, ys, [k * math.pi / 4 for k in range(8)]
    raise ValueError(kind)


# ------------------------------------------------------------------------------------------------ test
def run_trial(sim, geom, st, v):
    x0, y0, th = st["x"], st["y"], st["yaw"]
    sim.drive(0.0)
    sim.run_for(0.8, v=0.0)                       # stop whatever was moving
    sim.set_pose(x0, y0, float(geom.floor(x0, y0)) + REST_Z + 0.03, th)
    sim.run_for(0.6, v=0.0)                       # settle on the wheels
    travel = st["wall_dist"] - HALF_L
    t_drive = travel / v + v / 2.0 + PUSH_S       # approach (+ acceleration) and push
    with sim.lock:
        sim.samples = []
    w0, s0 = time.time(), sim.sim_t
    sim.run_for(t_drive, v=v)
    sim.drive(0.0)
    with sim.lock:
        smp, sim.samples = sim.samples, None
    wall_s, sim_s = time.time() - w0, sim.sim_t - s0
    if len(smp) < 5:
        return {"error": "no pose samples"}
    a = np.array(smp)
    t, x, y, z, roll, pitch, yaw = a.T
    g = geom.subset(x0, y0, st["wall_dist"] + 2.5)
    fx, fy = footprint(x, y, yaw)
    pen = g.depth(fx, fy).max(axis=1)
    centre = g.depth(x, y)
    along = (x - x0) * math.cos(th) + (y - y0) * math.sin(th)
    floor = np.broadcast_to(np.asarray(g.floor(x, y), float), x.shape)
    contact = np.where(pen > -0.03)[0]
    k_hit = int(contact[0]) if len(contact) else None
    v_imp = None
    if k_hit is not None and k_hit >= 3:
        dt = t[k_hit] - t[k_hit - 3]
        v_imp = float(math.hypot(x[k_hit] - x[k_hit - 3], y[k_hit] - y[k_hit - 3]) / dt) if dt > 0 else None
    r = {
        "speed_cmd": v,
        "reached_wall": k_hit is not None,
        "impact_speed": round(v_imp, 3) if v_imp is not None else None,
        "max_penetration_m": round(float(max(0.0, pen.max())), 4),
        "centre_in_wall": bool((centre > 0).any()),
        "passed_through": bool(along.max() > st["wall_dist"] + st["wall_thick"]),
        "climbed": bool(((z - floor) > 0.20).any()),
        "max_rise_m": round(float((z - floor).max() - REST_Z), 3),
        "max_tilt_deg": round(float(np.degrees(np.maximum(np.abs(roll), np.abs(pitch))).max()), 1),
        "final_gap_m": round(float(-pen[-1]), 3),
        "samples": int(len(a)),
        "rtf": round(sim_s / wall_s, 2) if wall_s > 0 else None,
        "path": [[round(float(x[k]), 3), round(float(y[k]), 3)] for k in range(0, len(a), max(1, len(a) // 60))],
    }
    r["pass"] = bool(r["reached_wall"] and r["max_penetration_m"] < PEN_TOL and not r["centre_in_wall"]
                     and not r["passed_through"] and not r["climbed"])
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--maps", nargs="+", default=["boxmaze", "real:willow_garage_a", "real:hampton_court_maze", "perlin"])
    ap.add_argument("--setups", type=int, default=5, help="wall approaches per map (each at both speeds)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=os.path.join(REPO, "docs", "native_maps", "wall_test"))
    a = ap.parse_args()

    world = make_world()
    sim = Sim(world, f"wall_test_{os.getpid()}")
    report = {"world": "terrain_fast.sdf physics (DART, 4 ms steps), Sensors system removed",
              "speeds": list(SPEEDS), "push_s": PUSH_S, "penetration_tolerance_m": PEN_TOL, "maps": {}}
    try:
        t0 = time.time()
        ok = sim.create(robot_urdf(), name="my_bot", pose=(40.0, 40.0, 0.1))
        print(f"robot spawned: {ok} ({time.time() - t0:.1f} s)")
        if not ok:
            raise RuntimeError("could not spawn the robot")
        sim.run_for(0.5)
        for kind in a.maps:
            print(f"\n== {kind}")
            tg = time.time()
            meta, geom, free, clear, xs, ys, dirs = load_map(kind, a.seed)
            gen_s = time.time() - tg
            sim.set_pose(40.0, 40.0, 0.1, 0.0)
            sim.run_for(0.3, v=0.0)
            sim.remove("course_obstacles")
            sim.run_for(0.2)
            tc = time.time()
            ok = sim.create(meta["sdf_path"])
            sim.run_for(0.2)
            create_s = time.time() - tc
            print(f"   map: {meta.get('map_kind', kind)}, generated in {gen_s:.2f} s, spawned in Gazebo in "
                  f"{create_s:.2f} s ({'ok' if ok else 'FAILED'}); boxes {meta.get('num_boxes', 0)}, "
                  f"triangles {meta.get('num_triangles', 0)}")
            setups = pick_setups(geom, free, clear, xs, ys, a.setups, dirs, random.Random(a.seed))
            if len(setups) < a.setups:
                print(f"   note: only {len(setups)} wall approaches found")
            trials = []
            for st in setups:
                for v in SPEEDS:
                    r = run_trial(sim, geom, st, v)
                    r["setup"] = st
                    trials.append(r)
                    print(f"   wall {st['wall_dist']:.2f} m ahead ({st['wall_thick']:.2f} m thick), cmd {v:.2f} m/s: "
                          f"{'PASS' if r.get('pass') else 'FAIL'} | impact {r.get('impact_speed')} m/s, "
                          f"penetration {r.get('max_penetration_m')} m, inside {r.get('centre_in_wall')}, "
                          f"through {r.get('passed_through')}, climbed {r.get('climbed')} (rise {r.get('max_rise_m')} m), "
                          f"tilt {r.get('max_tilt_deg')} deg, RTF {r.get('rtf')}")
            n_pass = sum(1 for r in trials if r.get("pass"))
            report["maps"][kind] = {
                "map_kind": meta.get("map_kind", kind), "sdf": os.path.basename(meta["sdf_path"]),
                "num_boxes": int(meta.get("num_boxes", 0)), "num_triangles": int(meta.get("num_triangles", 0)),
                "generate_s": round(gen_s, 2), "gazebo_spawn_s": round(create_s, 2),
                "trials": trials, "passed": n_pass, "total": len(trials),
                "median_rtf": float(np.median([r["rtf"] for r in trials if r.get("rtf")])) if trials else None,
                "occupancy_png": None,
            }
            report["maps"][kind]["_plot"] = (meta, geom, xs, ys)
            print(f"   -> {n_pass}/{len(trials)} passed, median RTF {report['maps'][kind]['median_rtf']}")
    finally:
        sim.close()

    plot(report, a.out + ".png")
    for k in report["maps"]:
        report["maps"][k].pop("_plot", None)
        report["maps"][k].pop("occupancy_png", None)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out + ".json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
    total = sum(m["total"] for m in report["maps"].values())
    passed = sum(m["passed"] for m in report["maps"].values())
    print(f"\n== RESULT: {passed}/{total} trials passed -> {a.out}.json, {a.out}.png")


def plot(report, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    maps = list(report["maps"].items())
    if not maps:
        return
    fig, axes = plt.subplots(1, len(maps), figsize=(5.2 * len(maps), 5.4))
    axes = np.atleast_1d(axes)
    for ax, (kind, m) in zip(axes, maps):
        meta, geom, xs, ys = m["_plot"]
        if isinstance(geom, GridGeom):
            solid = geom.solid
        else:
            solid = np.asarray(meta["occupancy"], bool)
        ax.imshow(solid.T, origin="lower", cmap="Greys", alpha=0.75,
                  extent=[xs[0], xs[-1], ys[0], ys[-1]], interpolation="nearest")
        for r in m["trials"]:
            p = np.array(r.get("path") or [[np.nan, np.nan]])
            col = "#2a9d3c" if r.get("pass") else "#d62828"
            ax.plot(p[:, 0], p[:, 1], "-", color=col, lw=1.6 if r["speed_cmd"] > 1 else 0.9)
            ax.plot(p[-1, 0], p[-1, 1], "o", color=col, ms=3)
        ax.set_title(f"{kind}\n{m['passed']}/{m['total']} passed, max pen. "
                     f"{max([r.get('max_penetration_m', 0) for r in m['trials']] + [0]) * 100:.1f} cm", fontsize=9)
        ax.set_aspect("equal")
        ax.tick_params(labelsize=7)
    fig.suptitle("Wall test: robot driven into walls at 0.48 m/s (thin) and 1.2 m/s (thick); green = pass",
                 fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
