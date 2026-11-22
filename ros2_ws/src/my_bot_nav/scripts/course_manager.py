#!/usr/bin/env python3
"""
3-Dimensional Procedural Maze Generator & Simulator Referee.

Generates a fresh randomized 3D multi-level maze inside the 10m x 6m arena on every episode:
- Tilted / non-perpendicular maze walls (leaning 12-26 deg, canyon & A-frame corridors)
- Vaulted & pitched-roof 3D tunnels
- Multi-story 2nd-tier maze architecture (skybridges, upper-level walls, steep 25-32 deg ramps)
- Non-fitting 3D elements (low crawlspace overhangs 0.15-0.19m, narrow 0.22m slit baffles,
  diagonal cross-beams, and steep dead-end shafts that do not fit the robot)
- Navigable 3D ground-tier terrain (gentle <= 8.5 deg elevated bridges/slopes and 6 deg bumps)
  along a guaranteed path from Point A (-4.0, 0.0) to Point B (+4.0, 0.0) with real dead-ends.
"""

import collections
import math
import random
import subprocess
import threading
import time

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from geometry_msgs.msg import Pose, Twist
from std_msgs.msg import Int32
from tf2_msgs.msg import TFMessage


WORLD_NAME = "obstacle_course"
ROBOT_NAME = "my_bot"
COURSE_MODEL_NAME = "course_obstacles"
COURSE_SDF_PATH = "/tmp/my_bot_nav_course.sdf"

ARENA_X_MIN, ARENA_X_MAX = -5.0, 5.0
ARENA_Y_MIN, ARENA_Y_MAX = -3.0, 3.0

COLS, ROWS = 5, 3
CELL_SIZE = 2.0
START_CELL = (0, 1)  # (-4.0, 0.0)
GOAL_CELL = (4, 1)   # (+4.0, 0.0)

START_X, START_Y, START_Z = -4.0, 0.0, 0.08
GOAL_X, GOAL_Y = 4.0, 0.0
GOAL_TOLERANCE = 0.58
EPISODE_TIMEOUT_SEC = 180.0


def cell_center(c: int, r: int):
    x = ARENA_X_MIN + (c + 0.5) * CELL_SIZE
    y = ARENA_Y_MIN + (r + 0.5) * CELL_SIZE
    return x, y


def run_gz_service(logger, service: str, reqtype: str, reptype: str, req: str, timeout_ms: int = 4000) -> bool:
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
        ok = res.returncode == 0 and ("data: true" in res.stdout or res.stdout.strip() == "")
        if not ok and logger is not None:
            logger.warn(f"gz service {service} returned rc={res.returncode} out={res.stdout.strip()} err={res.stderr.strip()}")
        return ok
    except Exception as exc:
        if logger is not None:
            logger.warn(f"gz service {service} exception: {exc}")
        return False


def generate_maze_graph():
    """Generate a random spanning-tree maze on the 5x3 grid with guaranteed bends and dead-ends."""
    for _attempt in range(80):
        visited = {START_CELL}
        open_edges = set()
        stack = [START_CELL]

        while stack:
            c, r = stack[-1]
            neighbors = []
            for dc, dr in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nc, nr = c + dc, r + dr
                if 0 <= nc < COLS and 0 <= nr < ROWS and (nc, nr) not in visited:
                    neighbors.append((nc, nr))
            if neighbors:
                nxt = random.choice(neighbors)
                edge = tuple(sorted([(c, r), nxt]))
                open_edges.add(edge)
                visited.add(nxt)
                stack.append(nxt)
            else:
                stack.pop()

        parent = {START_CELL: None}
        q = collections.deque([START_CELL])
        while q:
            cur = q.popleft()
            if cur == GOAL_CELL:
                break
            c, r = cur
            for dc, dr in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nxt = (c + dc, r + dr)
                if 0 <= nxt[0] < COLS and 0 <= nxt[1] < ROWS and nxt not in parent:
                    if tuple(sorted([cur, nxt])) in open_edges:
                        parent[nxt] = cur
                        q.append(nxt)

        path = []
        cur = GOAL_CELL
        while cur is not None:
            path.append(cur)
            cur = parent.get(cur)
        path.reverse()

        degrees = {(c, r): 0 for c in range(COLS) for r in range(ROWS)}
        for a, b in open_edges:
            degrees[a] += 1
            degrees[b] += 1
        dead_ends = [cell for cell, deg in degrees.items() if deg == 1 and cell not in (START_CELL, GOAL_CELL)]

        if len(path) >= 7 and len(dead_ends) >= 2:
            return open_edges, path, dead_ends

    return open_edges, path, dead_ends


def box_link_xml(name: str, x: float, y: float, z: float, sx: float, sy: float, sz: float,
                 roll: float = 0.0, pitch: float = 0.0, yaw: float = 0.0,
                 ambient: str = "0.5 0.5 0.5 1", diffuse: str = "0.6 0.6 0.6 1",
                 mu: float = 1.0) -> str:
    return f"""
    <link name="{name}">
      <pose>{x:.4f} {y:.4f} {z:.4f} {roll:.4f} {pitch:.4f} {yaw:.4f}</pose>
      <collision name="col">
        <geometry><box><size>{sx:.4f} {sy:.4f} {sz:.4f}</size></box></geometry>
        <surface><friction><ode><mu>{mu}</mu><mu2>{mu}</mu2></ode></friction></surface>
      </collision>
      <visual name="vis">
        <geometry><box><size>{sx:.4f} {sy:.4f} {sz:.4f}</size></box></geometry>
        <material>
          <ambient>{ambient}</ambient>
          <diffuse>{diffuse}</diffuse>
          <specular>0.15 0.15 0.15 1</specular>
        </material>
      </visual>
    </link>"""


def build_3d_maze_sdf(open_edges, path, dead_ends, sdf_path: str):
    """Build a rich 3-dimensional maze SDF with tilted walls, vaulted tunnels, 2nd-story
    architecture, non-fitting crawlspaces/baffles/steep shafts, and navigable <=8.5deg slopes/bumps."""
    links = []
    wall_t = 0.15
    counts = {
        "tilted_walls": 0,
        "vertical_walls": 0,
        "vaulted_tunnels": 0,
        "overhangs": 0,
        "upper_decks": 0,
        "narrow_or_low": 0,
        "bumps": 0,
        "slopes": 0,
    }

    # 1. Ground-tier maze walls: ~65% tilted (non-perpendicular, 12-24 deg lean!)
    wall_idx = 0
    for c in range(COLS):
        for r in range(ROWS):
            if c + 1 < COLS:
                edge = ((c, r), (c + 1, r))
                if edge not in open_edges:
                    wx = ARENA_X_MIN + (c + 1) * CELL_SIZE
                    wy = ARENA_Y_MIN + (r + 0.5) * CELL_SIZE
                    wall_h = random.uniform(0.95, 1.45)
                    # Lean along X (pitch tilts vertical Z around Y axis)
                    if random.random() < 0.65:
                        lean = random.choice([-1.0, 1.0]) * math.radians(random.uniform(12.0, 22.0))
                        counts["tilted_walls"] += 1
                        amb, dif = "0.42 0.48 0.58 1", "0.52 0.60 0.72 1"
                    else:
                        lean = 0.0
                        counts["vertical_walls"] += 1
                        amb, dif = "0.48 0.50 0.55 1", "0.60 0.62 0.68 1"
                    # Shift center so base edge stays anchored on the cell boundary at z=0
                    half_h = wall_h * 0.5
                    cx_shift = half_h * math.sin(lean)
                    cz = half_h * math.cos(lean) - 0.02
                    links.append(box_link_xml(
                        f"wall_v_{wall_idx}", wx + cx_shift, wy, cz,
                        wall_t, CELL_SIZE + 0.14, wall_h,
                        pitch=lean, ambient=amb, diffuse=dif,
                    ))
                    wall_idx += 1

            if r + 1 < ROWS:
                edge = ((c, r), (c, r + 1))
                if edge not in open_edges:
                    wx = ARENA_X_MIN + (c + 0.5) * CELL_SIZE
                    wy = ARENA_Y_MIN + (r + 1) * CELL_SIZE
                    wall_h = random.uniform(0.95, 1.45)
                    # Lean along Y (roll tilts vertical Z around X axis)
                    if random.random() < 0.65:
                        lean = random.choice([-1.0, 1.0]) * math.radians(random.uniform(12.0, 22.0))
                        counts["tilted_walls"] += 1
                        amb, dif = "0.42 0.48 0.58 1", "0.52 0.60 0.72 1"
                    else:
                        lean = 0.0
                        counts["vertical_walls"] += 1
                        amb, dif = "0.48 0.50 0.55 1", "0.60 0.62 0.68 1"
                    half_h = wall_h * 0.5
                    cy_shift = -half_h * math.sin(lean)
                    cz = half_h * math.cos(lean) - 0.02
                    links.append(box_link_xml(
                        f"wall_h_{wall_idx}", wx, wy + cy_shift, cz,
                        CELL_SIZE + 0.14, wall_t, wall_h,
                        roll=lean, ambient=amb, diffuse=dif,
                    ))
                    wall_idx += 1

    # Also add dramatic leaning buttress walls along sections of the outer perimeter
    for b_idx, (bx, by, sx, sy, roll, pitch) in enumerate([
        (-2.0, -2.85, 2.2, 0.14, math.radians(-22.0), 0.0),
        (2.0, 2.85, 2.2, 0.14, math.radians(22.0), 0.0),
    ]):
        links.append(box_link_xml(
            f"buttress_{b_idx}", bx, by, 0.65, sx, sy, 1.35,
            roll=roll, pitch=pitch,
            ambient="0.36 0.40 0.48 1", diffuse="0.46 0.50 0.60 1",
        ))

    def cell_dirs(cell):
        c, r = cell
        res = []
        for name, (dc, dr) in [("E", (1, 0)), ("W", (-1, 0)), ("N", (0, 1)), ("S", (0, -1))]:
            nc, nr = c + dc, r + dr
            if 0 <= nc < COLS and 0 <= nr < ROWS and tuple(sorted([cell, (nc, nr)])) in open_edges:
                res.append(name)
        return res

    path_set = set(path)
    straight_ew, straight_ns, other_cells = [], [], []
    for c in range(COLS):
        for r in range(ROWS):
            cell = (c, r)
            if cell in (START_CELL, GOAL_CELL):
                continue
            d = set(cell_dirs(cell))
            if d == {"E", "W"}:
                straight_ew.append(cell)
            elif d == {"N", "S"}:
                straight_ns.append(cell)
            else:
                other_cells.append(cell)

    random.shuffle(straight_ew)
    random.shuffle(straight_ns)
    random.shuffle(other_cells)

    used_floor_cells = set()
    used_overhead_cells = set()

    # 2. Navigable 3D Slopes / Elevated Bridges (6.5 deg <= 10 deg) on straight cells
    slope_candidates = [(cell, 0.0) for cell in straight_ew] + [(cell, math.pi * 0.5) for cell in straight_ns]
    random.shuffle(slope_candidates)
    for cell, yaw in slope_candidates[:2]:
        cx, cy = cell_center(*cell)
        used_floor_cells.add(cell)
        idx = counts["slopes"]
        counts["slopes"] += 1

        ang = math.radians(6.5)
        ramp_len = 0.64
        deck_len = 0.48
        slab_t = 0.04
        width = 1.58
        top_z = ramp_len * math.sin(ang)
        off = deck_len * 0.5 + ramp_len * 0.5 * math.cos(ang)
        z_ramp = ramp_len * 0.5 * math.sin(ang) - slab_t * 0.5 * math.cos(ang)
        c_y, s_y = math.cos(yaw), math.sin(yaw)

        links.append(box_link_xml(
            f"slope_{idx}_up", cx - off * c_y, cy - off * s_y, z_ramp,
            ramp_len, width, slab_t, pitch=-ang, yaw=yaw,
            ambient="0.72 0.52 0.16 1", diffuse="0.86 0.64 0.22 1", mu=1.35,
        ))
        links.append(box_link_xml(
            f"slope_{idx}_deck", cx, cy, top_z - slab_t * 0.5,
            deck_len + 0.04, width, slab_t, yaw=yaw,
            ambient="0.72 0.52 0.16 1", diffuse="0.86 0.64 0.22 1", mu=1.35,
        ))
        links.append(box_link_xml(
            f"slope_{idx}_down", cx + off * c_y, cy + off * s_y, z_ramp,
            ramp_len, width, slab_t, pitch=+ang, yaw=yaw,
            ambient="0.72 0.52 0.16 1", diffuse="0.86 0.64 0.22 1", mu=1.35,
        ))

    # 3. Small Bumps (6.0 deg <= 10 deg) on other straight/corridor cells
    bump_candidates = []
    for cell in straight_ew:
        if cell not in used_floor_cells:
            bump_candidates.append((cell, 0.0))
    for cell in straight_ns:
        if cell not in used_floor_cells:
            bump_candidates.append((cell, math.pi * 0.5))
    if len(bump_candidates) < 2:
        for cell in other_cells:
            if cell not in used_floor_cells and cell not in dead_ends:
                d = cell_dirs(cell)
                yaw = 0.0 if ("E" in d or "W" in d) else math.pi * 0.5
                bump_candidates.append((cell, yaw))
    random.shuffle(bump_candidates)

    for cell, yaw in bump_candidates[:3]:
        cx, cy = cell_center(*cell)
        used_floor_cells.add(cell)
        idx = counts["bumps"]
        counts["bumps"] += 1

        ang = math.radians(6.0)
        r_len = 0.36
        slab_t = 0.03
        width = 1.54
        off = r_len * 0.5 * math.cos(ang)
        z_r = r_len * 0.5 * math.sin(ang) - slab_t * 0.5 * math.cos(ang)
        c_y, s_y = math.cos(yaw), math.sin(yaw)

        links.append(box_link_xml(
            f"bump_{idx}_up", cx - off * c_y, cy - off * s_y, z_r,
            r_len, width, slab_t, pitch=-ang, yaw=yaw,
            ambient="0.85 0.36 0.12 1", diffuse="0.95 0.45 0.18 1", mu=1.35,
        ))
        links.append(box_link_xml(
            f"bump_{idx}_down", cx + off * c_y, cy + off * s_y, z_r,
            r_len, width, slab_t, pitch=+ang, yaw=yaw,
            ambient="0.85 0.36 0.12 1", diffuse="0.95 0.45 0.18 1", mu=1.35,
        ))

    # 4. Vaulted / Angled 3D Tunnels (gabled A-frame roofs + slanted side ribs)
    tunnel_candidates = [c for c in (straight_ew + straight_ns + other_cells) if c not in used_overhead_cells]
    random.shuffle(tunnel_candidates)
    for cell in tunnel_candidates[:3]:
        cx, cy = cell_center(*cell)
        used_overhead_cells.add(cell)
        idx = counts["vaulted_tunnels"]
        counts["vaulted_tunnels"] += 1

        # Two pitched roof panels meeting in a 3D gable/vault at z=1.05m
        vault_yaw = 0.0 if cell in straight_ew else (math.pi * 0.5 if cell in straight_ns else random.choice([0.0, math.pi * 0.5]))
        pitch_ang = math.radians(24.0)
        panel_w = 1.15
        panel_l = 1.94
        c_y, s_y = math.cos(vault_yaw), math.sin(vault_yaw)

        for side_i, sgn in enumerate([-1.0, 1.0]):
            # Offset laterally in tunnel's local Y
            lat = sgn * 0.46
            px = cx - lat * s_y
            py = cy + lat * c_y
            # Local roll tilts the roof panel toward the ridge
            roll_v = -sgn * pitch_ang if vault_yaw == 0.0 else 0.0
            pitch_v = sgn * pitch_ang if vault_yaw != 0.0 else 0.0
            sx = panel_l if vault_yaw == 0.0 else panel_w
            sy = panel_w if vault_yaw == 0.0 else panel_l
            links.append(box_link_xml(
                f"vault_{idx}_panel_{side_i}", px, py, 0.88,
                sx, sy, 0.10, roll=roll_v, pitch=pitch_v,
                ambient="0.62 0.28 0.18 1", diffuse="0.76 0.36 0.24 1",
            ))

        # Corner support posts tucked tightly into cell corners (leaves 1.72m clear width)
        p_off = 0.91
        for pi, (ox, oy) in enumerate([(-p_off, -p_off), (p_off, -p_off), (-p_off, p_off), (p_off, p_off)]):
            links.append(box_link_xml(
                f"vault_{idx}_post_{pi}", cx + ox, cy + oy, 0.34,
                0.10, 0.10, 0.68,
                ambient="0.28 0.32 0.40 1", diffuse="0.38 0.42 0.52 1",
            ))

    # 5. Second-Story 3D Maze Tier (elevated skybridges, upper walls, angled canopies, z=0.85..1.75m)
    upper_candidates = [c for c in (other_cells + straight_ew + straight_ns) if c not in used_overhead_cells]
    random.shuffle(upper_candidates)
    for cell in upper_candidates[:4]:
        cx, cy = cell_center(*cell)
        used_overhead_cells.add(cell)
        idx = counts["upper_decks"]
        counts["upper_decks"] += 1

        deck_z = random.uniform(0.82, 1.05)
        deck_tilt = math.radians(random.uniform(-8.0, 8.0))
        # Upper-level maze floor / skybridge (clearly visible 2nd story!)
        links.append(box_link_xml(
            f"upper_{idx}_floor", cx, cy, deck_z,
            1.88, 1.45, 0.10, roll=deck_tilt,
            ambient="0.14 0.56 0.60 1", diffuse="0.18 0.70 0.75 1",
        ))
        # Upper-level 3D maze walls standing on the 2nd story (tilted!)
        u_wall_lean = random.choice([-1.0, 1.0]) * math.radians(random.uniform(14.0, 26.0))
        links.append(box_link_xml(
            f"upper_{idx}_wall_a", cx, cy + 0.65, deck_z + 0.38,
            1.80, 0.12, 0.68, roll=u_wall_lean,
            ambient="0.18 0.46 0.54 1", diffuse="0.24 0.58 0.68 1",
        ))
        links.append(box_link_xml(
            f"upper_{idx}_wall_b", cx + random.choice([-0.75, 0.75]), cy - 0.10, deck_z + 0.36,
            0.12, 1.25, 0.64, pitch=-u_wall_lean,
            ambient="0.20 0.42 0.56 1", diffuse="0.26 0.54 0.70 1",
        ))

    # 6. Cantilevered Angled Overhangs (protruding diagonally from walls at z=0.48..0.60m)
    overhang_candidates = [c for c in (other_cells + straight_ew + straight_ns) if c not in used_overhead_cells]
    random.shuffle(overhang_candidates)
    for cell in overhang_candidates[:3]:
        cx, cy = cell_center(*cell)
        used_overhead_cells.add(cell)
        idx = counts["overhangs"]
        counts["overhangs"] += 1

        open_d = set(cell_dirs(cell))
        closed_sides = [s for s in ["N", "S", "E", "W"] if s not in open_d]
        side = random.choice(closed_sides) if closed_sides else "N"
        protrude = random.uniform(1.10, 1.40)
        span = 1.50
        beam_z = random.uniform(0.52, 0.64)
        tilt = math.radians(random.uniform(10.0, 18.0))

        if side == "N":
            ox, oy, sx, sy, r_a, p_a = cx, cy + (CELL_SIZE * 0.5 - protrude * 0.5), span, protrude, tilt, 0.0
        elif side == "S":
            ox, oy, sx, sy, r_a, p_a = cx, cy - (CELL_SIZE * 0.5 - protrude * 0.5), span, protrude, -tilt, 0.0
        elif side == "E":
            ox, oy, sx, sy, r_a, p_a = cx + (CELL_SIZE * 0.5 - protrude * 0.5), cy, protrude, span, 0.0, -tilt
        else:
            ox, oy, sx, sy, r_a, p_a = cx - (CELL_SIZE * 0.5 - protrude * 0.5), cy, protrude, span, 0.0, tilt

        links.append(box_link_xml(
            f"overhang_{idx}", ox, oy, beam_z, sx, sy, 0.12,
            roll=r_a, pitch=p_a,
            ambient="0.58 0.22 0.68 1", diffuse="0.72 0.30 0.84 1",
        ))

    # 7. Non-Fitting 3D Maze Parts (placed in dead-end branches & off-path alcoves so they
    #    enrich the 3D maze without blocking the navigable A->B solution path):
    #    - Narrow 0.22m slit baffles (robot is 0.34m wide -> cannot fit!)
    #    - Low 0.16m crawlspace overhangs (robot is 0.27m tall -> cannot fit!)
    #    - Steep 28 deg 3D shaft ramps climbing toward the 2nd story (too steep for car!)
    off_path_cells = [c for c in dead_ends] + [
        (col, row) for col in range(COLS) for row in range(ROWS)
        if (col, row) not in path_set and (col, row) not in dead_ends
    ]
    random.shuffle(off_path_cells)

    for nf_idx, cell in enumerate(off_path_cells[:4]):
        cx, cy = cell_center(*cell)
        counts["narrow_or_low"] += 1
        kind = nf_idx % 3

        if kind == 0:
            # Narrow slit baffle wall with a 0.22m vertical gap (too narrow for the 0.34m car!)
            links.append(box_link_xml(
                f"narrow_slit_{nf_idx}_l", cx - 0.50, cy, 0.45,
                0.76, 0.14, 0.90, pitch=math.radians(10.0),
                ambient="0.78 0.16 0.22 1", diffuse="0.90 0.22 0.28 1",
            ))
            links.append(box_link_xml(
                f"narrow_slit_{nf_idx}_r", cx + 0.50, cy, 0.45,
                0.76, 0.14, 0.90, pitch=math.radians(-10.0),
                ambient="0.78 0.16 0.22 1", diffuse="0.90 0.22 0.28 1",
            ))
        elif kind == 1:
            # Low crawlspace overhang (0.16m clearance -> too low for the 0.27m-tall car!)
            links.append(box_link_xml(
                f"low_crawl_{nf_idx}", cx, cy, 0.24,
                1.40, 1.40, 0.16, roll=math.radians(8.0),
                ambient="0.70 0.18 0.45 1", diffuse="0.84 0.24 0.55 1",
            ))
        else:
            # Steep 28 deg 3D ramp climbing from ground floor up to 2nd-story tier (too steep for car!)
            steep_ang = math.radians(28.0)
            links.append(box_link_xml(
                f"steep_shaft_{nf_idx}", cx, cy, 0.46,
                1.55, 0.72, 0.10, pitch=-steep_ang, yaw=random.choice([0.0, math.pi * 0.5]),
                ambient="0.82 0.44 0.10 1", diffuse="0.95 0.54 0.15 1",
            ))

    sdf = f"""<?xml version="1.0" ?>
<sdf version="1.9">
  <model name="{COURSE_MODEL_NAME}">
    <static>true</static>
{''.join(links)}
  </model>
</sdf>
"""
    with open(sdf_path, "w", encoding="utf-8") as f:
        f.write(sdf)

    return counts


class CourseManager(Node):
    def __init__(self):
        super().__init__("course_manager")
        self.episode_pub = self.create_publisher(Int32, "/course/episode_id", 10)
        self.cmd_pub = self.create_publisher(Twist, "/cmd_vel", 10)

        self.model_pose_sub = self.create_subscription(
            Pose, "/sim/robot_pose", self.model_pose_callback, 10
        )
        self.dyn_pose_sub = self.create_subscription(
            TFMessage, "/sim/ground_truth_poses", self.dyn_pose_callback, 10
        )

        self.robot_x = None
        self.robot_y = None
        self.robot_seen = False

        self.episode_id = 0
        self.active_episode = 0
        self.episode_start_time = 0.0
        self.resetting = True

        self.heartbeat_timer = self.create_timer(0.2, self.publish_state)
        self.check_timer = self.create_timer(0.15, self.check_goal)

        self.worker = threading.Thread(target=self.initial_setup, daemon=True)
        self.worker.start()

    def model_pose_callback(self, msg: Pose):
        self.robot_x = msg.position.x
        self.robot_y = msg.position.y
        self.robot_seen = True

    def dyn_pose_callback(self, msg: TFMessage):
        if not msg.transforms:
            return
        for tf in msg.transforms:
            if tf.child_frame_id == ROBOT_NAME:
                self.robot_x = tf.transform.translation.x
                self.robot_y = tf.transform.translation.y
                self.robot_seen = True
                return
        tf0 = msg.transforms[0]
        if abs(tf0.transform.translation.z) > 0.01:
            self.robot_x = tf0.transform.translation.x
            self.robot_y = tf0.transform.translation.y
            self.robot_seen = True

    def publish_state(self):
        if not rclpy.ok():
            return
        msg = Int32()
        msg.data = 0 if self.resetting else self.active_episode
        self.episode_pub.publish(msg)

    def stop_robot(self, duration: float = 0.5):
        zero = Twist()
        t_end = time.time() + duration
        while time.time() < t_end and rclpy.ok():
            self.cmd_pub.publish(zero)
            time.sleep(0.05)

    def reset_robot_to_start(self):
        req = (
            f'name: "{ROBOT_NAME}" '
            f'position {{ x: {START_X} y: {START_Y} z: {START_Z} }} '
            f'orientation {{ x: 0.0 y: 0.0 z: 0.0 w: 1.0 }}'
        )
        for _attempt in range(3):
            run_gz_service(
                self.get_logger(),
                f"/world/{WORLD_NAME}/set_pose",
                "gz.msgs.Pose",
                "gz.msgs.Boolean",
                req,
            )
            self.stop_robot(0.25)
            if self.robot_x is not None and math.hypot(self.robot_x - START_X, self.robot_y - START_Y) < 0.35:
                break

    def remove_old_course(self):
        run_gz_service(
            None,
            f"/world/{WORLD_NAME}/remove",
            "gz.msgs.Entity",
            "gz.msgs.Boolean",
            f'name: "{COURSE_MODEL_NAME}" type: MODEL',
        )

    def spawn_new_course(self):
        open_edges, path, dead_ends = generate_maze_graph()
        counts = build_3d_maze_sdf(open_edges, path, dead_ends, COURSE_SDF_PATH)
        ok = run_gz_service(
            self.get_logger(),
            f"/world/{WORLD_NAME}/create",
            "gz.msgs.EntityFactory",
            "gz.msgs.Boolean",
            f'sdf_filename: "{COURSE_SDF_PATH}"',
        )
        self.get_logger().info(
            f"Spawned 3D MAZE (ok={ok}) for Episode #{self.episode_id + 1}: "
            f"{counts['tilted_walls']} tilted + {counts['vertical_walls']} vertical walls, "
            f"path_len={len(path)}, {len(dead_ends)} dead-ends, "
            f"{counts['vaulted_tunnels']} vaulted tunnels, {counts['upper_decks']} 2nd-story decks, "
            f"{counts['overhangs']} angled overhangs, {counts['narrow_or_low']} non-fitting parts, "
            f"{counts['bumps']} bumps, {counts['slopes']} slopes"
        )

    def initial_setup(self):
        self.get_logger().info("Waiting for my_bot to spawn in Gazebo...")
        while rclpy.ok() and not self.robot_seen:
            time.sleep(0.2)
        if not rclpy.ok():
            return
        self.get_logger().info(f"Detected my_bot at ({self.robot_x:+.2f}, {self.robot_y:+.2f}). Setting up 3D Maze #1...")
        time.sleep(0.6)
        self.start_new_episode(initial=True)

    def start_new_episode(self, initial: bool = False):
        self.resetting = True
        self.publish_state()
        self.stop_robot(0.5 if not initial else 0.2)
        if not initial:
            self.remove_old_course()
            time.sleep(0.20)
        self.reset_robot_to_start()
        self.spawn_new_course()
        time.sleep(0.5)
        self.episode_id += 1
        self.active_episode = self.episode_id
        self.episode_start_time = time.time()
        self.resetting = False
        self.publish_state()
        self.get_logger().info(
            f"=== Episode #{self.active_episode} STARTED: Navigate 3D Maze Point A ({START_X}, {START_Y}) -> Point B ({GOAL_X}, {GOAL_Y}) ==="
        )

    def check_goal(self):
        if self.resetting or not self.robot_seen:
            return
        dist = math.hypot(self.robot_x - GOAL_X, self.robot_y - GOAL_Y)
        elapsed = time.time() - self.episode_start_time
        if dist <= GOAL_TOLERANCE:
            self.get_logger().info(
                f"*** 3D MAZE SOLVED! TARGET REACHED in {elapsed:.1f}s (true_pos=({self.robot_x:+.2f},{self.robot_y:+.2f}), dist={dist:.2f}m)! "
                f"Restarting with new random 3D maze... ***"
            )
            self.resetting = True
            threading.Thread(target=self.start_new_episode, args=(False,), daemon=True).start()
        elif elapsed > EPISODE_TIMEOUT_SEC:
            self.get_logger().warn(
                f"Episode #{self.active_episode} timed out after {elapsed:.0f}s (dist={dist:.2f}m). Generating new 3D maze..."
            )
            self.resetting = True
            threading.Thread(target=self.start_new_episode, args=(False,), daemon=True).start()


def main(args=None):
    rclpy.init(args=args)
    node = CourseManager()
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
