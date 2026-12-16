"""
8-Phase Progressive Volumetric 3D Perlin-Noise Terrain & Maze Generator (ros2_gazebo_v2.4):

  - Phases 1 & 2 (Exact v1 Bootstrapping Runway):
      * 20m x 12m arena (x in [-10, 10], y in [-6, 6]), central Goal at (0, 0).
      * 4 quadrant starts at (+/-7.5, +/-3.8) (~8.41m from Goal), always facing Goal.
      * Exact v1 Phase 1 (2 wide 0.62m smooth arches) and Phase 2 (2 gentle 0.57m wavy arches).
      * Dynamic 20m x 12m perimeter walls emitted inside course_obstacles SDF.

  - Phases 3 through 8 (6x6 Hybrid Rat-and-Maze + Wild 3D Perlin Caves):
      * 14m x 14m square arena (x, y in [-7, 7]), dynamic 14m x 14m perimeter walls inside course_obstacles SDF.
      * Smooth gentle floor + flat-bottomed horseshoe arched tunnels + skylights + rock arches.
      * Progressive difficulty:
          - Phase 3: 6x6 (p_punch=0.35, half_w=0.58), fixed ~7.0-8.8m dist, always faces goal down open corridor.
          - Phase 4: 6x6 (p_punch=0.28, half_w=0.55), fixed ~7.0-8.8m dist, 35% facing away from goal.
          - Phase 5: 6x6 (p_punch=0.22, half_w=0.52), 50% random dist, 50% facing away from goal.
          - Phase 6: 6x6 (p_punch=0.16, half_w=0.49), 100% random positions & orientations.
          - Phase 7: 6x6 (p_punch=0.11, half_w=0.47), 100% random positions & orientations.
          - Phase 8: 6x6 (p_punch=0.07, half_w=0.45), 100% random positions & orientations.
      * Pool reuse bug FIXED: single eroded-BFS flood-fill saves verified_nodes so 100% of reused
        (Start, Goal) pairs are mathematically guaranteed to have a robot-width traversable path!
"""

import collections
import glob
import heapq
import json
import math
import os
import random
import re
import numpy as np
from skimage.measure import marching_cubes

from . import textures


MAX_CURRICULUM_PHASE = 8

# Stage-0 stereo data collection (scripts/collect_stereo_v3.py) sets this to get the floor height map and the eroded
# traversable mask in the episode meta ("floor": {"xs", "ys", "z_floor", "trav"}), to place the camera rig.
ATTACH_FLOOR_META = False

# Exact v1 arena dimensions (Phases 1 & 2)
V1_ARENA_X_MIN, V1_ARENA_X_MAX = -10.0, 10.0
V1_ARENA_Y_MIN, V1_ARENA_Y_MAX = -6.0, 6.0
V1_GOAL_X, V1_GOAL_Y = 0.0, 0.0
V1_START_POSITIONS = [
    (-7.5, -3.8, math.atan2(V1_GOAL_Y - (-3.8), V1_GOAL_X - (-7.5))),  # SW
    (-7.5,  3.8, math.atan2(V1_GOAL_Y - ( 3.8), V1_GOAL_X - (-7.5))),  # NW
    ( 7.5, -3.8, math.atan2(V1_GOAL_Y - (-3.8), V1_GOAL_X - ( 7.5))),  # SE
    ( 7.5,  3.8, math.atan2(V1_GOAL_Y - ( 3.8), V1_GOAL_X - ( 7.5))),  # NE
]

# v2 square maze arena dimensions (Phases 3..8)
ARENA_X_MIN, ARENA_X_MAX = -7.0, 7.0
ARENA_Y_MIN, ARENA_Y_MAX = -7.0, 7.0

# Legacy exports
GOAL_X, GOAL_Y = 0.0, 0.0
START_POSITIONS = V1_START_POSITIONS
START_X, START_Y = START_POSITIONS[0][0], START_POSITIONS[0][1]
DEFAULT_OUT_DIR = "/tmp/perlin_terrain_v2"

# Exact v1 configs for Phases 1 & 2
V1_PHASE_CFG = {
    1: {"half_w": 0.62, "half_h": 0.36, "floor_scale": 0.90, "floor_min": 0.12, "floor_max": 0.16, "oct": 3, "bump_w": 0.00},
    2: {"half_w": 0.57, "half_h": 0.35, "floor_scale": 1.25, "floor_min": 0.16, "floor_max": 0.22, "oct": 3, "bump_w": 0.04},
}

# 6-Tier v2 Organic Maze configs for Phases 3..8 (all 6x6 on 14m x 14m, strictly harder than Phase 2!)
# Keeps real 3D Perlin floor roughness (oct=3..4, 0.15->0.33m) and tighter tunnels (half_w: 0.54->0.44m),
# while stepping maze connectivity smoothly (p_punch: 0.58->0.07) and capping early-phase detour ratios.
PHASE_MAZE_CFG = {
    3: {
        "dx": 6, "dy": 6, "p_punch": 0.58, "max_detour_ratio": 1.65,
        "half_w": 0.54, "half_h": 0.60,
        "floor_scale": 2.20, "floor_min": 0.24, "floor_max": 0.42, "oct": 4, "bump_w": 0.16,
        "random_dist_prob": 0.00, "face_away_prob": 0.00,
    },
    4: {
        "dx": 6, "dy": 6, "p_punch": 0.46, "max_detour_ratio": 2.20,
        "half_w": 0.52, "half_h": 0.60,
        "floor_scale": 2.20, "floor_min": 0.24, "floor_max": 0.42, "oct": 4, "bump_w": 0.16,
        "random_dist_prob": 0.00, "face_away_prob": 0.35,
    },
    5: {
        "dx": 6, "dy": 6, "p_punch": 0.35, "max_detour_ratio": None,
        "half_w": 0.50, "half_h": 0.60,
        "floor_scale": 2.20, "floor_min": 0.24, "floor_max": 0.42, "oct": 4, "bump_w": 0.16,
        "random_dist_prob": 0.50, "face_away_prob": 0.50,
    },
    6: {
        "dx": 6, "dy": 6, "p_punch": 0.24, "max_detour_ratio": None,
        "half_w": 0.48, "half_h": 0.58,
        "floor_scale": 2.20, "floor_min": 0.24, "floor_max": 0.42, "oct": 4, "bump_w": 0.16,
        "random_dist_prob": 1.00, "face_away_prob": 1.00,
    },
    7: {
        "dx": 6, "dy": 6, "p_punch": 0.15, "max_detour_ratio": None,
        "half_w": 0.46, "half_h": 0.58,
        "floor_scale": 2.20, "floor_min": 0.24, "floor_max": 0.42, "oct": 4, "bump_w": 0.16,
        "random_dist_prob": 1.00, "face_away_prob": 1.00,
    },
    8: {
        "dx": 6, "dy": 6, "p_punch": 0.07, "max_detour_ratio": None,
        "half_w": 0.44, "half_h": 0.56,
        "floor_scale": 2.20, "floor_min": 0.24, "floor_max": 0.42, "oct": 4, "bump_w": 0.16,
        "random_dist_prob": 1.00, "face_away_prob": 1.00,
    },
}


def phase_max_steps(phase: int, path_m: float | None = None) -> int:
    """
    140 macro-steps (42s sim) for v1 Phases 1-2.
    For v2 Maze Phases 3-8, scales generously with shortest-path length to allow wrong-branch detours & backtracking:
        sim_sec = (path_m / 0.35) * 2.2 + 55.0, clamped to [360, 600] macro-steps (108s - 180s sim).
    """
    if int(phase) <= 2:
        return 140
    if path_m is None or not math.isfinite(float(path_m)) or float(path_m) <= 0.0:
        return 360
    sim_sec = (float(path_m) / 0.35) * 2.2 + 55.0
    steps = int(round(sim_sec / 0.30))
    return max(360, min(600, steps))


def phase_dead_end_prob(phase: int) -> float:
    """Returns 0.0 for non-crossing v1 arches (P1-P2) and (1 - p_punch) for maze Phases 3-8."""
    p = int(max(1, min(MAX_CURRICULUM_PHASE, phase)))
    if p <= 2:
        return 0.0
    return round(1.0 - PHASE_MAZE_CFG[p]["p_punch"], 2)


def _ang_diff(a: float, b: float) -> float:
    return abs((a - b + math.pi) % (2.0 * math.pi) - math.pi)


def _fade(t: np.ndarray) -> np.ndarray:
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def perlin_2d(x: np.ndarray, y: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(256)
    p = np.concatenate([perm, perm])
    angles = np.linspace(0.0, 2.0 * math.pi, 8, endpoint=False)
    grads = np.stack([np.cos(angles), np.sin(angles)], axis=-1)

    xi = np.floor(x).astype(np.int32) & 255
    yi = np.floor(y).astype(np.int32) & 255
    xf = x - np.floor(x)
    yf = y - np.floor(y)
    u = _fade(xf)
    v = _fade(yf)

    aa = p[p[xi] + yi] & 7
    ab = p[p[xi] + yi + 1] & 7
    ba = p[p[xi + 1] + yi] & 7
    bb = p[p[xi + 1] + yi + 1] & 7

    g_aa = grads[aa, 0] * xf + grads[aa, 1] * yf
    g_ba = grads[ba, 0] * (xf - 1.0) + grads[ba, 1] * yf
    g_ab = grads[ab, 0] * xf + grads[ab, 1] * (yf - 1.0)
    g_bb = grads[bb, 0] * (xf - 1.0) + grads[bb, 1] * (yf - 1.0)

    x1 = g_aa + u * (g_ba - g_aa)
    x2 = g_ab + u * (g_bb - g_ab)
    return x1 + v * (x2 - x1)


def perlin_3d(x: np.ndarray, y: np.ndarray, z: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(256)
    p = np.concatenate([perm, perm])

    grads = np.array([
        [1, 1, 0], [-1, 1, 0], [1, -1, 0], [-1, -1, 0],
        [1, 0, 1], [-1, 0, 1], [1, 0, -1], [-1, 0, -1],
        [0, 1, 1], [0, -1, 1], [0, 1, -1], [0, -1, -1],
        [1, 1, 0], [-1, 1, 0], [0, -1, 1], [0, -1, -1],
    ], dtype=np.float64) / math.sqrt(2.0)

    xi = np.floor(x).astype(np.int32) & 255
    yi = np.floor(y).astype(np.int32) & 255
    zi = np.floor(z).astype(np.int32) & 255
    xf = x - np.floor(x)
    yf = y - np.floor(y)
    zf = z - np.floor(z)

    u = _fade(xf)
    v = _fade(yf)
    w = _fade(zf)

    def grad_dot(ix, iy, iz, dx, dy, dz):
        h = p[p[p[ix] + iy] + iz] & 15
        return grads[h, 0] * dx + grads[h, 1] * dy + grads[h, 2] * dz

    n000 = grad_dot(xi,     yi,     zi,     xf,     yf,     zf)
    n100 = grad_dot(xi + 1, yi,     zi,     xf - 1, yf,     zf)
    n010 = grad_dot(xi,     yi + 1, zi,     xf,     yf - 1, zf)
    n110 = grad_dot(xi + 1, yi + 1, zi,     xf - 1, yf - 1, zf)
    n001 = grad_dot(xi,     yi,     zi + 1, xf,     yf,     zf - 1)
    n101 = grad_dot(xi + 1, yi,     zi + 1, xf - 1, yf,     zf - 1)
    n011 = grad_dot(xi,     yi + 1, zi + 1, xf,     yf - 1, zf - 1)
    n111 = grad_dot(xi + 1, yi + 1, zi + 1, xf - 1, yf - 1, zf - 1)

    nx00 = n000 + u * (n100 - n000)
    nx10 = n010 + u * (n110 - n010)
    nx01 = n001 + u * (n101 - n001)
    nx11 = n011 + u * (n111 - n011)

    nxy0 = nx00 + v * (nx10 - nx00)
    nxy1 = nx01 + v * (nx11 - nx01)
    return nxy0 + w * (nxy1 - nxy0)


def fbm_perlin_2d(x, y, seed: int, octaves: int = 3, persistence: float = 0.5) -> np.ndarray:
    total = np.zeros_like(x, dtype=np.float64)
    amp, freq, max_amp = 1.0, 1.0, 0.0
    for i in range(octaves):
        total += amp * perlin_2d(x * freq, y * freq, seed + i * 97)
        max_amp += amp
        amp *= persistence
        freq *= 2.0
    return total / max(max_amp, 1e-6)


def fbm_perlin_3d(x, y, z, seed: int, octaves: int = 3, persistence: float = 0.48) -> np.ndarray:
    total = np.zeros_like(x, dtype=np.float64)
    amp, freq, max_amp = 1.0, 1.0, 0.0
    for i in range(octaves):
        total += amp * perlin_3d(x * freq, y * freq, z * freq, seed + i * 131)
        max_amp += amp
        amp *= persistence
        freq *= 2.0
    return total / max(max_amp, 1e-6)


def smooth_min(a: np.ndarray, b: np.ndarray, k: float = 0.14) -> np.ndarray:
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b * (1.0 - h) + a * h - k * h * (1.0 - h)


def smooth_max(a: np.ndarray, b: np.ndarray, k: float = 0.16) -> np.ndarray:
    return -smooth_min(-a, -b, k=k)


def write_marching_cubes_obj(verts: np.ndarray, faces: np.ndarray, normals: np.ndarray, obj_path: str):
    lines = ["# Volumetric 3D Perlin-Noise Marching Cubes Mesh (v2.4)"]
    lines.extend(f"v {v[0]:.4f} {v[1]:.4f} {v[2]:.4f}" for v in verts)
    lines.extend(f"vn {vn[0]:.4f} {vn[1]:.4f} {vn[2]:.4f}" for vn in normals)
    f1 = faces + 1
    lines.extend(f"f {tri[0]}//{tri[0]} {tri[1]}//{tri[1]} {tri[2]}//{tri[2]}" for tri in f1)
    with open(obj_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def _textured_course_visuals(verts, faces, vnormals, obj_path: str, half_x: float, half_y: float, seed: int):
    """v3 stereo: textured floor/wall visuals of the cave mesh and of the perimeter walls (None when disabled)."""
    if not textures.textures_enabled():
        return None
    prefix = obj_path[:-4] + "_vis"
    m = re.search(r"_w(\d+)_ep(\d+)$", obj_path[:-4])
    if m:                                    # drop this worker's visual meshes of older episodes
        wid, ep = m.group(1), int(m.group(2))
        for p in glob.glob(os.path.join(os.path.dirname(obj_path), f"perlin_mesh_w{wid}_ep*_vis_*.obj")):
            m2 = re.search(r"_ep(\d+)_vis_", os.path.basename(p))
            if m2 and int(m2.group(1)) < ep - 1:
                try:
                    os.remove(p)
                except OSError:
                    pass
    tex = textures.pick_course_textures(seed)
    cave = textures.write_textured_cave_meshes(verts, faces, vnormals, prefix)
    perim = textures.write_course_meshes(textures.perimeter_prims(half_x, half_y), prefix)["perimeter"]
    mesh_xml = []
    if "wall" in cave:
        mesh_xml.append(textures.mesh_visual("vis_wall", cave["wall"], tex["wall_png"], tex["wall_tint"]))
    if "floor" in cave:
        mesh_xml.append(textures.mesh_visual("vis_floor", cave["floor"], tex["floor_png"], tex["floor_tint"]))
    return {"mesh_visuals": "\n      ".join(mesh_xml),
            "perimeter_visual": textures.mesh_visual("vis", perim, tex["wall_png"], tex["perim_tint"]),
            "textures": tex}


def _floor_meta(field, z_floor, xs, ys, zs) -> dict:
    return {"xs": np.asarray(xs, np.float32), "ys": np.asarray(ys, np.float32),
            "z_floor": np.asarray(z_floor, np.float32),
            "trav": _compute_eroded_traversable(field, z_floor, xs, ys, zs)}


def _build_course_sdf(obj_path: str, half_x: float, half_y: float, include_v1_start_pads: bool = False,
                      textured: dict = None) -> str:
    """
    Build course_obstacles SDF containing BOTH the 3D Perlin mesh AND exact phase-matched
    perimeter walls (20m x 12m in P1-P2, 14m x 14m in P3-P8) so arena resizing is seamless.
    textured (from _textured_course_visuals): the visuals become textured meshes, the collisions do not change.
    """
    wx_pose = half_x + 0.1
    wy_pose = half_y + 0.1
    len_y = 2.0 * half_y + 0.4
    len_x = 2.0 * half_x + 0.4
    if textured is not None:
        sdf = _build_course_sdf(obj_path, half_x, half_y, include_v1_start_pads, textured=None)
        sdf = re.sub(r'<visual name="vis">\s*<geometry>\s*<mesh>.*?</visual>', textured["mesh_visuals"], sdf,
                     count=1, flags=re.S)
        sdf = re.sub(r'\s*<visual name="vis">\s*<geometry><box>.*?</visual>', "", sdf, flags=re.S)
        perim_link = f'    <link name="perimeter_visual">\n      {textured["perimeter_visual"]}\n    </link>\n  </model>'
        return sdf.replace("  </model>", perim_link, 1)

    pads_xml = ""
    if include_v1_start_pads:
        pad_links = []
        for idx, (sx, sy, _) in enumerate(V1_START_POSITIONS):
            pad_links.append(
                f"""    <link name="start_pad_{idx}">
      <pose>{sx:.2f} {sy:.2f} 0.003 0 0 0</pose>
      <visual name="pad">
        <geometry><cylinder><radius>0.48</radius><length>0.006</length></cylinder></geometry>
        <material><ambient>0.1 0.45 0.95 1</ambient><diffuse>0.15 0.55 1.0 1</diffuse><emissive>0.05 0.2 0.5 1</emissive></material>
      </visual>
    </link>"""
            )
        pads_xml = "\n" + "\n".join(pad_links)

    return f"""<?xml version="1.0" ?>
<sdf version="1.9">
  <model name="course_obstacles">
    <static>true</static>
    <link name="perlin_3d_isosurface">
      <pose>0 0 0 0 0 0</pose>
      <collision name="col">
        <geometry>
          <mesh>
            <uri>file://{obj_path}</uri>
          </mesh>
        </geometry>
        <surface>
          <friction>
            <ode>
              <mu>1.4</mu>
              <mu2>1.4</mu2>
            </ode>
          </friction>
        </surface>
      </collision>
      <visual name="vis">
        <geometry>
          <mesh>
            <uri>file://{obj_path}</uri>
          </mesh>
        </geometry>
        <material>
          <ambient>0.46 0.36 0.28 1</ambient>
          <diffuse>0.64 0.50 0.38 1</diffuse>
          <specular>0.12 0.10 0.08 1</specular>
        </material>
      </visual>
    </link>
    <link name="west_wall">
      <pose>-{wx_pose:.2f} 0.0 0.45 0 0 0</pose>
      <collision name="col"><geometry><box><size>0.2 {len_y:.2f} 0.9</size></box></geometry></collision>
      <visual name="vis">
        <geometry><box><size>0.2 {len_y:.2f} 0.9</size></box></geometry>
        <material><ambient>0.55 0.58 0.62 1</ambient><diffuse>0.65 0.68 0.72 1</diffuse></material>
      </visual>
    </link>
    <link name="east_wall">
      <pose>{wx_pose:.2f} 0.0 0.45 0 0 0</pose>
      <collision name="col"><geometry><box><size>0.2 {len_y:.2f} 0.9</size></box></geometry></collision>
      <visual name="vis">
        <geometry><box><size>0.2 {len_y:.2f} 0.9</size></box></geometry>
        <material><ambient>0.55 0.58 0.62 1</ambient><diffuse>0.65 0.68 0.72 1</diffuse></material>
      </visual>
    </link>
    <link name="south_wall">
      <pose>0.0 -{wy_pose:.2f} 0.45 0 0 0</pose>
      <collision name="col"><geometry><box><size>{len_x:.2f} 0.2 0.9</size></box></geometry></collision>
      <visual name="vis">
        <geometry><box><size>{len_x:.2f} 0.2 0.9</size></box></geometry>
        <material><ambient>0.55 0.58 0.62 1</ambient><diffuse>0.65 0.68 0.72 1</diffuse></material>
      </visual>
    </link>
    <link name="north_wall">
      <pose>0.0 {wy_pose:.2f} 0.45 0 0 0</pose>
      <collision name="col"><geometry><box><size>{len_x:.2f} 0.2 0.9</size></box></geometry></collision>
      <visual name="vis">
        <geometry><box><size>{len_x:.2f} 0.2 0.9</size></box></geometry>
        <material><ambient>0.55 0.58 0.62 1</ambient><diffuse>0.65 0.68 0.72 1</diffuse></material>
      </visual>
    </link>{pads_xml}
  </model>
</sdf>
"""


def _compute_eroded_traversable(field: np.ndarray, z_floor: np.ndarray, xs, ys, zs):
    nx, ny, _ = field.shape
    dx = float(xs[1] - xs[0])
    dy = float(ys[1] - ys[0])
    dz_dx, dz_dy = np.gradient(z_floor, dx, dy)
    slope_deg = np.degrees(np.arctan(np.hypot(dz_dx, dz_dy)))

    z_grid = zs[None, None, :]
    in_car_band = (z_grid >= z_floor[:, :, None] + 0.035) & (z_grid <= z_floor[:, :, None] + 0.38)
    masked = np.where(in_car_band, field, 10.0)
    min_sdf_in_band = np.min(masked, axis=2)

    trav = (slope_deg <= 24.0) & (min_sdf_in_band > 0.02)
    r_erode = max(1, int(round(0.24 / max(dx, dy))))
    r2 = r_erode * r_erode
    eroded = trav.copy()
    for di in range(-r_erode, r_erode + 1):
        for dj in range(-r_erode, r_erode + 1):
            if di * di + dj * dj <= r2:
                eroded &= np.roll(np.roll(trav, di, axis=0), dj, axis=1)
    pad = r_erode + 1
    eroded[0:pad, :] = False
    eroded[nx - pad:nx, :] = False
    eroded[:, 0:pad] = False
    eroded[:, ny - pad:ny] = False
    return eroded


def _eval_v1_traversable_all_starts(field: np.ndarray, z_floor: np.ndarray, xs, ys, zs, active_start_idx: int):
    """Verify 2D BFS traversability from ALL 4 quadrant starts to central Goal (0, 0) in v1 arena."""
    nx, ny, _ = field.shape
    eroded = _compute_eroded_traversable(field, z_floor, xs, ys, zs)
    trav_cnt = int(np.count_nonzero(eroded))
    if trav_cnt < 80:
        return False, 1.0, []

    nbrs = (
        np.roll(eroded, 1, axis=0).astype(int)
        + np.roll(eroded, -1, axis=0).astype(int)
        + np.roll(eroded, 1, axis=1).astype(int)
        + np.roll(eroded, -1, axis=1).astype(int)
    )
    dead_ends = int(np.count_nonzero(eroded & (nbrs <= 1)))
    dead_end_ratio = dead_ends / float(trav_cnt)

    def to_idx(x, y):
        return int(np.argmin(np.abs(xs - x))), int(np.argmin(np.abs(ys - y)))

    g_rc = to_idx(V1_GOAL_X, V1_GOAL_Y)
    if not eroded[g_rc]:
        return False, dead_end_ratio, []

    # Single flood-fill outward from Goal verifies all 4 quadrant starts simultaneously!
    parent = {g_rc: None}
    q = collections.deque([g_rc])
    dirs = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
    while q:
        cx, cy = q.popleft()
        for dxi, dyi in dirs:
            nxi, nyi = cx + dxi, cy + dyi
            if 0 <= nxi < nx and 0 <= nyi < ny and eroded[nxi, nyi] and (nxi, nyi) not in parent:
                parent[(nxi, nyi)] = (cx, cy)
                q.append((nxi, nyi))

    active_path = []
    for idx, (sx, sy, _) in enumerate(V1_START_POSITIONS):
        s_rc = to_idx(sx, sy)
        hit = None
        for dxi in range(-2, 3):
            for dyi in range(-2, 3):
                cand = (s_rc[0] + dxi, s_rc[1] + dyi)
                if cand in parent:
                    hit = cand
                    break
            if hit is not None:
                break
        if hit is None:
            return False, dead_end_ratio, []
        if idx == active_start_idx:
            cur = hit
            while cur is not None:
                active_path.append((float(xs[cur[0]]), float(ys[cur[1]])))
                cur = parent.get(cur)

    return True, dead_end_ratio, active_path


def _generate_v1_terrain_episode(
    episode_id: int,
    out_dir: str,
    max_height: float,
    base_seed: int,
    worker_id: int,
    start_idx: int,
    pool_size: int,
    phase: int,
) -> dict:
    """Exact v1 Phase 1 & 2 generator: 20m x 12m arena, fixed ~8.41m distance, always faces (0, 0)."""
    pick_rng = random.Random(base_seed + 7)
    if start_idx is None:
        start_idx = pick_rng.randint(0, len(V1_START_POSITIONS) - 1)
    start_x, start_y, start_yaw = V1_START_POSITIONS[start_idx]
    direct_d = math.hypot(V1_GOAL_X - start_x, V1_GOAL_Y - start_y)

    if pool_size > 0:
        slot = (episode_id - 1) % int(pool_size)
        obj_path = os.path.join(out_dir, f"perlin_mesh_v25_w{worker_id}_p{phase}_pool{slot}.obj")
        sdf_path = os.path.join(out_dir, f"perlin_course_v25_w{worker_id}_p{phase}_pool{slot}.sdf")
        if os.path.exists(obj_path) and os.path.exists(sdf_path):
            return {
                "obj_path": obj_path,
                "sdf_path": sdf_path,
                "phase": phase,
                "arena_dims": (20.0, 12.0),
                "maze_dims": (0, 0),
                "p_punch": 1.0,
                "dead_end_prob": 0.0,
                "has_dead_end": False,
                "num_dead_end_tunnels": 0,
                "start_idx": start_idx,
                "goal_idx": 0,
                "start_x": float(start_x),
                "start_y": float(start_y),
                "start_yaw": float(start_yaw),
                "goal_x": float(V1_GOAL_X),
                "goal_y": float(V1_GOAL_Y),
                "direct_dist_m": round(direct_d, 2),
                "graph_path_m": round(direct_d * 1.12, 2),
                "max_elevation_m": 1.70,
                "floor_max_z": float(max_height),
                "dead_end_ratio": 0.006,
                "num_vertices": 0,
                "num_triangles": 0,
                "path_xy": [],
                "reused_pool_slot": slot,
            }
    else:
        for old_ep in range(max(1, episode_id - 3), max(1, episode_id - 1)):
            for ext, prefix in [(".obj", "perlin_mesh"), (".sdf", "perlin_course")]:
                p_old = os.path.join(out_dir, f"{prefix}_w{worker_id}_ep{old_ep}{ext}")
                if os.path.exists(p_old):
                    try:
                        os.remove(p_old)
                    except OSError:
                        pass
        obj_path = os.path.join(out_dir, f"perlin_mesh_w{worker_id}_ep{episode_id}.obj")
        sdf_path = os.path.join(out_dir, f"perlin_course_w{worker_id}_ep{episode_id}.sdf")

    phase_cfg = V1_PHASE_CFG[phase]
    nx, ny, nz = 211, 127, 33
    xs = np.linspace(V1_ARENA_X_MIN + 0.08, V1_ARENA_X_MAX - 0.08, nx)
    ys = np.linspace(V1_ARENA_Y_MIN + 0.08, V1_ARENA_Y_MAX - 0.08, ny)
    zs = np.linspace(-0.14, 1.78, nz)
    dx, dy, dz = float(xs[1] - xs[0]), float(ys[1] - ys[0]), float(zs[1] - zs[0])

    xx2, yy2 = np.meshgrid(xs, ys, indexing="ij")
    xx, yy, zz = np.meshgrid(xs, ys, zs, indexing="ij")

    flat_env = np.clip((np.hypot(xx2 - V1_GOAL_X, yy2 - V1_GOAL_Y) - 1.05) / 0.85, 0.0, 1.0)
    for sx, sy, _ in V1_START_POSITIONS:
        flat_env *= np.clip((np.hypot(xx2 - sx, yy2 - sy) - 1.00) / 0.85, 0.0, 1.0)

    margin_x = np.minimum(xx - xs[0], xs[-1] - xx)
    margin_y = np.minimum(yy - ys[0], ys[-1] - yy)
    top_cap = np.clip((zz - 1.38) / 0.28, 0.0, 1.0)

    best_field = None
    best_z_floor = None
    best_de = 0.0
    best_path = []

    for attempt in range(10):
        cur_seed = base_seed + attempt * 29
        rng = random.Random(cur_seed)

        n_floor = fbm_perlin_2d(xx2 * 0.48, yy2 * 0.48, seed=cur_seed, octaves=phase_cfg["oct"], persistence=0.56)
        n_bumps = perlin_2d(xx2 * 0.95, yy2 * 0.95, seed=cur_seed + 53) if phase_cfg["bump_w"] > 0.0 else 0.0
        floor_amp = max(phase_cfg["floor_min"], min(phase_cfg["floor_max"], max_height * phase_cfg["floor_scale"]))
        z_floor = np.clip(((n_floor + 0.42) * 0.68 + phase_cfg["bump_w"] * n_bumps), 0.0, 1.0) * floor_amp * flat_env
        s_floor = zz - z_floor[:, :, None]

        n3d = fbm_perlin_3d(xx * 0.38, yy * 0.38, zz * 0.60, seed=cur_seed + 401, octaves=3, persistence=0.48)
        rock_thresh = -0.04 + 0.54 * top_cap
        s_rock = (rock_thresh - n3d) * 1.15

        for sx, sy, _ in V1_START_POSITIONS:
            mx = 0.5 * (sx + V1_GOAL_X) + rng.uniform(-0.7, 0.7)
            my = 0.5 * (sy + V1_GOAL_Y) + rng.uniform(-0.5, 0.5)
            d_mass = np.hypot((xx - mx) / 1.35, (yy - my) / 1.05)
            s_massif = (d_mass - 1.0 + 0.35 * n3d) * 0.95 + 0.55 * top_cap
            s_rock = smooth_min(s_rock, s_massif, k=0.18)

        s_clear = 1.15 - np.hypot(xx - V1_GOAL_X, yy - V1_GOAL_Y)
        for sx, sy, _ in V1_START_POSITIONS:
            s_clear = np.maximum(s_clear, 1.10 - np.hypot(xx - sx, yy - sy))
        s_rock = smooth_max(s_rock, s_clear, k=0.18)

        z_center = z_floor[:, :, None] + 0.27
        t_norm = np.linspace(0.0, 1.0, 44)
        arch_env = np.sin(math.pi * t_norm)

        all_px = []
        all_py = []
        for sx, sy, _ in V1_START_POSITIONS:
            dx_sg = V1_GOAL_X - sx
            dy_sg = V1_GOAL_Y - sy
            dist_sg = math.hypot(dx_sg, dy_sg)
            nx_u = -dy_sg / dist_sg
            ny_u = dx_sg / dist_sg
            base_x = sx + t_norm * dx_sg
            base_y = sy + t_norm * dy_sg

            side_sgn = rng.choice([-1.0, 1.0])
            if phase == 1:
                amp_a = rng.uniform(1.35, 2.05)
                amp_b = rng.uniform(1.35, 2.05)
                lat_a = side_sgn * amp_a * arch_env
                lat_b = -side_sgn * amp_b * arch_env
            else:
                amp_a = rng.uniform(1.45, 2.15)
                amp_b = rng.uniform(1.45, 2.15)
                wig_a = rng.uniform(0.15, 0.30) * np.sin(3.0 * math.pi * t_norm + rng.uniform(0, 6.28))
                wig_b = rng.uniform(0.15, 0.30) * np.sin(3.0 * math.pi * t_norm + rng.uniform(0, 6.28))
                lat_a = (side_sgn * amp_a + wig_a) * arch_env
                lat_b = (-side_sgn * amp_b + wig_b) * arch_env

            px_a = np.clip(base_x + nx_u * lat_a, V1_ARENA_X_MIN + 0.9, V1_ARENA_X_MAX - 0.9)
            py_a = np.clip(base_y + ny_u * lat_a, V1_ARENA_Y_MIN + 0.9, V1_ARENA_Y_MAX - 0.9)
            px_b = np.clip(base_x + nx_u * lat_b, V1_ARENA_X_MIN + 0.9, V1_ARENA_X_MAX - 0.9)
            py_b = np.clip(base_y + ny_u * lat_b, V1_ARENA_Y_MIN + 0.9, V1_ARENA_Y_MAX - 0.9)
            all_px.extend([px_a, px_b])
            all_py.extend([py_a, py_b])

        px_cat = np.concatenate(all_px)
        py_cat = np.concatenate(all_py)
        d_lat_sq = np.full((nx, ny), 1e6, dtype=np.float64)
        for c0 in range(0, len(px_cat), 64):
            cx = px_cat[c0:c0 + 64][None, None, :]
            cy = py_cat[c0:c0 + 64][None, None, :]
            d2 = (xx2[:, :, None] - cx) ** 2 + (yy2[:, :, None] - cy) ** 2
            d_lat_sq = np.minimum(d_lat_sq, np.min(d2, axis=2))
        d_lat = np.sqrt(d_lat_sq)

        ellip = np.sqrt(
            (d_lat[:, :, None] / phase_cfg["half_w"]) ** 2
            + ((zz - z_center) / phase_cfg["half_h"]) ** 2
        )
        carve_sdf = (1.0 - ellip) * 0.65

        s_rock_carved = smooth_max(s_rock, carve_sdf, k=0.14)
        field = smooth_min(s_floor, s_rock_carved, k=0.12)

        field[:, :, 0] = -0.25
        field[:, :, -1] = np.maximum(field[:, :, -1], 0.20)
        edge_air = np.clip(0.12 - np.minimum(margin_x, margin_y), 0.0, 1.0)
        field = np.where(zz > z_floor[:, :, None] + 0.06, np.maximum(field, edge_air), field)

        ok, de_ratio, path_xy = _eval_v1_traversable_all_starts(field, z_floor, xs, ys, zs, start_idx)
        best_field, best_z_floor, best_de, best_path = field, z_floor, de_ratio, path_xy
        if ok and de_ratio <= 0.08:
            break

    verts, faces, normals, _ = marching_cubes(
        best_field, level=0.0, spacing=(dx, dy, dz), gradient_direction="descent"
    )
    verts[:, 0] += xs[0]
    verts[:, 1] += ys[0]
    verts[:, 2] += zs[0]
    write_marching_cubes_obj(verts, faces, -normals, obj_path)

    textured = _textured_course_visuals(verts, faces, -normals, obj_path, 10.0, 6.0, base_seed)
    sdf = _build_course_sdf(obj_path, half_x=10.0, half_y=6.0, include_v1_start_pads=True, textured=textured)
    with open(sdf_path, "w", encoding="utf-8") as f:
        f.write(sdf)

    max_mesh_z = float(np.max(verts[:, 2])) if len(verts) > 0 else 0.0
    meta = {
        "obj_path": obj_path,
        "sdf_path": sdf_path,
        "phase": phase,
        "arena_dims": (20.0, 12.0),
        "maze_dims": (0, 0),
        "p_punch": 1.0,
        "dead_end_prob": 0.0,
        "has_dead_end": False,
        "num_dead_end_tunnels": 0,
        "start_idx": start_idx,
        "goal_idx": 0,
        "start_x": float(start_x),
        "start_y": float(start_y),
        "start_yaw": float(start_yaw),
        "goal_x": float(V1_GOAL_X),
        "goal_y": float(V1_GOAL_Y),
        "direct_dist_m": round(direct_d, 2),
        "graph_path_m": round(direct_d * 1.12, 2),
        "max_elevation_m": max_mesh_z,
        "floor_max_z": float(np.max(best_z_floor)),
        "dead_end_ratio": best_de,
        "num_vertices": int(len(verts)),
        "num_triangles": int(len(faces)),
        "path_xy": best_path,
        "course_seed": int(base_seed),
    }
    if ATTACH_FLOOR_META:
        meta["floor"] = _floor_meta(best_field, best_z_floor, xs, ys, zs)
    return meta


def _generate_rat_maze_graph(dx: int, dy: int, p_punch: float, rng: random.Random):
    dirs = [(0, -1), (1, 0), (0, 1), (-1, 0)]
    visited = [[False] * dy for _ in range(dx)]
    adj = {(x, y): set() for x in range(dx) for y in range(dy)}
    edges = set()

    tip_x = rng.randrange(dx)
    tip_y = rng.randrange(dy)
    tip_rot = rng.randrange(4)
    visited[tip_x][tip_y] = True
    visited_cnt = 1
    total_nodes = dx * dy

    while True:
        r_roll = rng.random()
        rot = tip_rot
        if r_roll < (1.0 / 3.0):
            rot = (rot + 1) % 4
        elif r_roll < (2.0 / 3.0):
            rot = (rot - 1) % 4

        turn_step = 1 if rng.random() < 0.5 else -1
        moved = False
        for _ in range(4):
            ddx, ddy = dirs[rot]
            nx, ny = tip_x + ddx, tip_y + ddy
            if 0 <= nx < dx and 0 <= ny < dy:
                e = tuple(sorted(((tip_x, tip_y), (nx, ny))))
                if (not visited[nx][ny]) or (e not in edges and rng.random() < p_punch):
                    edges.add(e)
                    adj[(tip_x, tip_y)].add((nx, ny))
                    adj[(nx, ny)].add((tip_x, tip_y))
                    if not visited[nx][ny]:
                        visited[nx][ny] = True
                        visited_cnt += 1
                    tip_x, tip_y, tip_rot = nx, ny, rot
                    moved = True
                    break
            rot = (rot + turn_step) % 4

        if not moved:
            if visited_cnt >= total_nodes:
                break
            found_hunt = False
            xs_scan = list(range(dx))
            ys_scan = list(range(dy))
            rng.shuffle(xs_scan)
            rng.shuffle(ys_scan)
            for sx in xs_scan:
                for sy in ys_scan:
                    if visited[sx][sy]:
                        for ddx, ddy in dirs:
                            nx, ny = sx + ddx, sy + ddy
                            if 0 <= nx < dx and 0 <= ny < dy and not visited[nx][ny]:
                                tip_x, tip_y = sx, sy
                                found_hunt = True
                                break
                    if found_hunt:
                        break
                if found_hunt:
                    break
            if not found_hunt:
                break

    return adj, sorted(edges)


def _graph_all_shortest_from(adj_idx: list, nodes_xy: list, s_i: int) -> dict:
    pq = [(0.0, s_i)]
    dist = {s_i: 0.0}
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist.get(u, 1e9):
            continue
        ux, uy = nodes_xy[u]
        for v in adj_idx[u]:
            vx, vy = nodes_xy[v]
            nd = d + math.hypot(vx - ux, vy - uy)
            if nd < dist.get(v, 1e9):
                dist[v] = nd
                heapq.heappush(pq, (nd, v))
    return dist


# Optional cap on the start-goal graph path (m) per phase, set at run time by the v3 curriculum (phase 5 first trains
# on paths up to 12 m, then on all lengths). Empty = no cap.
MAX_PATH_M: dict = {}
# Optional start rules borrowed from another phase: {6: 5} keeps the phase-6 maze but picks start, goal and yaw as in
# phase 5 (half random distance, half facing away). Set at run time by the v3 curriculum (P6a). Empty = own rules.
START_RULES_FROM: dict = {}


def _graph_shortest_path_len(adj_idx: list, nodes_xy: list, s_i: int, g_i: int) -> float:
    return float(_graph_all_shortest_from(adj_idx, nodes_xy, s_i).get(g_i, float("inf")))


def _pick_maze_start_goal_yaw(
    nodes_xy: list,
    adj_idx: list,
    phase: int,
    rng: random.Random,
    allowed_indices: list = None,
) -> tuple[int, int, float]:
    """
    Phase-aware (start_idx, goal_idx, start_yaw) selection for Phases 3..8:
      - Phase 3: fixed ~7.0-8.8m distance, ALWAYS faces goal down an open carved corridor,
                 detour ratio capped at <= 1.65x direct distance (few dead ends, smooth organic curves).
      - Phase 4: fixed ~7.0-8.8m distance, 35% facing away (>=105 deg), 65% facing goal,
                 detour ratio capped at <= 2.20x direct distance.
      - Phase 5: 50% random distance (>=2.2m) / 50% fixed ~7.0-8.8m, 50% facing away / 50% facing goal, uncapped.
      - Phases 6-8: 100% random positions (>=2.2m) AND 100% random corridor orientations, uncapped!
    """
    cfg = PHASE_MAZE_CFG[phase]
    cand_nodes = list(allowed_indices) if allowed_indices is not None else list(range(len(nodes_xy)))
    if len(cand_nodes) < 2:
        cand_nodes = list(range(len(nodes_xy)))

    rule_phase = int(START_RULES_FROM.get(phase, phase))
    rules = PHASE_MAZE_CFG[rule_phase]
    use_random_dist = (rng.random() < rules["random_dist_prob"])
    use_full_random_yaw = (rule_phase >= 6)
    want_face_away = (not use_full_random_yaw) and (rng.random() < rules["face_away_prob"])
    cfg_detour_cap = cfg.get("max_detour_ratio")
    path_cap = MAX_PATH_M.get(phase)
    sp_cache = (
        {s_i: _graph_all_shortest_from(adj_idx, nodes_xy, s_i) for s_i in cand_nodes}
        if cfg_detour_cap is not None or path_cap is not None
        else None
    )

    def _collect_pairs(
        d_lo: float,
        d_hi: float,
        angle_mode: str,
        max_fwd_rad: float,
        min_away_rad: float,
        detour_cap: float = None,
        p_cap: float = None,
    ):
        out = []
        for s_i in cand_nodes:
            nbrs = adj_idx[s_i]
            if not nbrs:
                continue
            sx, sy = nodes_xy[s_i]
            exit_angs = [math.atan2(nodes_xy[nb][1] - sy, nodes_xy[nb][0] - sx) for nb in nbrs]
            sp_s = sp_cache[s_i] if ((detour_cap is not None or p_cap is not None) and sp_cache is not None) else None
            for g_i in cand_nodes:
                if g_i == s_i:
                    continue
                gx, gy = nodes_xy[g_i]
                d = math.hypot(gx - sx, gy - sy)
                if d < d_lo or d > d_hi:
                    continue
                if sp_s is not None:
                    gp = sp_s.get(g_i, float("inf"))
                    if detour_cap is not None and gp > detour_cap * d:
                        continue
                    if p_cap is not None and gp > p_cap:
                        continue
                goal_dir = math.atan2(gy - sy, gx - sx)
                if angle_mode == "random":
                    out.append((s_i, g_i, rng.choice(exit_angs)))
                elif angle_mode == "forward":
                    best_a = min(exit_angs, key=lambda a: _ang_diff(a, goal_dir))
                    if _ang_diff(best_a, goal_dir) <= max_fwd_rad:
                        out.append((s_i, g_i, best_a))
                else:  # "away"
                    best_a = max(exit_angs, key=lambda a: _ang_diff(a, goal_dir))
                    if _ang_diff(best_a, goal_dir) >= min_away_rad:
                        out.append((s_i, g_i, best_a))
        return out

    if use_full_random_yaw:
        angle_mode = "random"
    elif want_face_away:
        angle_mode = "away"
    else:
        angle_mode = "forward"

    if not use_random_dist:
        # Fixed ~7.5-8.5m distance matching v1's 8.41m runway (gradual fallback only if rare graph lacks one)
        tiers = [
            (7.0, 8.8, math.radians(38.0), math.radians(105.0)),
            (6.4, 9.4, math.radians(55.0), math.radians(95.0)),
            (5.5, 10.5, math.radians(85.0), math.radians(75.0)),
        ]
    else:
        tiers = [
            (2.2, 20.0, math.radians(45.0), math.radians(100.0)),
            (2.0, 20.0, math.radians(90.0), math.radians(75.0)),
        ]

    detour_passes = [cfg_detour_cap, None] if cfg_detour_cap is not None else [None]
    for p_cap in ([path_cap, None] if path_cap is not None else [None]):     # the path cap gives way last
        for d_cap in detour_passes:
            for d_lo, d_hi, fwd_r, away_r in tiers:
                pairs = _collect_pairs(d_lo, d_hi, angle_mode, fwd_r, away_r, detour_cap=d_cap, p_cap=p_cap)
                if pairs:
                    return rng.choice(pairs)

    # Ultimate safe fallback
    s_i = rng.choice(cand_nodes)
    others = [j for j in cand_nodes if j != s_i]
    g_i = rng.choice(others)
    sx, sy = nodes_xy[s_i]
    nbrs = adj_idx[s_i]
    nb = rng.choice(nbrs) if nbrs else g_i
    syaw = math.atan2(nodes_xy[nb][1] - sy, nodes_xy[nb][0] - sx)
    return s_i, g_i, syaw


def _eval_maze_verified_component(
    field: np.ndarray,
    z_floor: np.ndarray,
    xs,
    ys,
    zs,
    nodes_xy: list,
    s_i: int,
    g_i: int,
):
    """
    Single eroded-BFS flood-fill from s_i:
      1. Verifies g_i is reachable from s_i with robot-width clearance.
      2. Returns the exact list of ALL maze node indices lying in the same traversable connected
         component so reused pool slots can pick ANY pair from verified_nodes with 100% guarantee!
    """
    nx, ny, _ = field.shape
    eroded = _compute_eroded_traversable(field, z_floor, xs, ys, zs)
    trav_cnt = int(np.count_nonzero(eroded))
    if trav_cnt < 100:
        return False, 1.0, [], []

    nbrs = (
        np.roll(eroded, 1, axis=0).astype(int)
        + np.roll(eroded, -1, axis=0).astype(int)
        + np.roll(eroded, 1, axis=1).astype(int)
        + np.roll(eroded, -1, axis=1).astype(int)
    )
    dead_ends = int(np.count_nonzero(eroded & (nbrs <= 1)))
    dead_end_ratio = dead_ends / float(trav_cnt)

    def to_idx(x, y):
        return int(np.argmin(np.abs(xs - x))), int(np.argmin(np.abs(ys - y)))

    s_rc = to_idx(nodes_xy[s_i][0], nodes_xy[s_i][1])
    g_rc = to_idx(nodes_xy[g_i][0], nodes_xy[g_i][1])
    if not eroded[s_rc] or not eroded[g_rc]:
        return False, dead_end_ratio, [], []

    parent = {s_rc: None}
    q = collections.deque([s_rc])
    dirs = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
    while q:
        cx, cy = q.popleft()
        for dxi, dyi in dirs:
            nxi, nyi = cx + dxi, cy + dyi
            if 0 <= nxi < nx and 0 <= nyi < ny and eroded[nxi, nyi] and (nxi, nyi) not in parent:
                parent[(nxi, nyi)] = (cx, cy)
                q.append((nxi, nyi))

    # Find exact hit near g_rc
    found_goal = None
    for dxi in range(-2, 3):
        for dyi in range(-2, 3):
            cand = (g_rc[0] + dxi, g_rc[1] + dyi)
            if cand in parent:
                found_goal = cand
                break
        if found_goal is not None:
            break
    if found_goal is None:
        return False, dead_end_ratio, [], []

    path_xy = []
    cur = found_goal
    while cur is not None:
        path_xy.append((float(xs[cur[0]]), float(ys[cur[1]])))
        cur = parent.get(cur)
    path_xy.reverse()

    # Every node whose center cell is eroded-clear AND visited in this BFS component is 100% pairwise reachable!
    verified_nodes = []
    for idx, (px, py) in enumerate(nodes_xy):
        rc = to_idx(px, py)
        if eroded[rc] and (rc in parent):
            verified_nodes.append(idx)

    return True, dead_end_ratio, path_xy, verified_nodes


def _compute_geodesic_dist_grid(
    field: np.ndarray,
    z_floor: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    zs: np.ndarray,
    goal_x: float,
    goal_y: float,
) -> np.ndarray:
    """
    Fast 2-pass 8-connected Dijkstra shortest-path distance field d_geo(x, y) from (goal_x, goal_y).
      - Pass 1: shortest walkable path through open corridor cells (car-band SDF > 0.0).
      - Pass 2: smooth outward continuation into wall-adjacent / dent pixels so d_geo is 100% finite
        everywhere and strictly increases when moving deeper into any wall dent or dead end!
    """
    nx, ny, _ = field.shape
    dx = float(xs[1] - xs[0])
    dy = float(ys[1] - ys[0])
    dd = math.hypot(dx, dy)

    # Pass 1 MUST use robot-width eroded traversability so Dijkstra NEVER shortcuts through narrow rock cracks!
    open_mask = _compute_eroded_traversable(field, z_floor, xs, ys, zs).copy()

    gx_i = int(np.argmin(np.abs(xs - goal_x)))
    gy_i = int(np.argmin(np.abs(ys - goal_y)))
    open_mask[gx_i, gy_i] = True

    dist = np.full((nx, ny), np.inf, dtype=np.float32)
    dist[gx_i, gy_i] = 0.0
    pq = [(0.0, gx_i, gy_i)]
    dirs = [(-1, 0, dx), (1, 0, dx), (0, -1, dy), (0, 1, dy),
            (-1, -1, dd), (-1, 1, dd), (1, -1, dd), (1, 1, dd)]

    # Pass 1: Dijkstra strictly over open corridor cells
    while pq:
        d0, cx, cy = heapq.heappop(pq)
        if d0 > float(dist[cx, cy]) + 1e-6:
            continue
        for dxi, dyi, w in dirs:
            nx_i, ny_i = cx + dxi, cy + dyi
            if 0 <= nx_i < nx and 0 <= ny_i < ny and open_mask[nx_i, ny_i]:
                nd = d0 + w
                if nd < float(dist[nx_i, ny_i]):
                    dist[nx_i, ny_i] = nd
                    heapq.heappush(pq, (nd, nx_i, ny_i))

    # Pass 2: Extend smoothly into wall-edge / narrow-dent cells so lookup is always finite & continuous
    pq2 = []
    reached = np.isfinite(dist)
    for cx in range(nx):
        for cy in range(ny):
            if reached[cx, cy]:
                if (
                    (cx > 0 and not reached[cx - 1, cy])
                    or (cx + 1 < nx and not reached[cx + 1, cy])
                    or (cy > 0 and not reached[cx, cy - 1])
                    or (cy + 1 < ny and not reached[cx, cy + 1])
                ):
                    heapq.heappush(pq2, (float(dist[cx, cy]), cx, cy))

    while pq2:
        d0, cx, cy = heapq.heappop(pq2)
        if d0 > float(dist[cx, cy]) + 1e-6:
            continue
        for dxi, dyi, w in dirs:
            nx_i, ny_i = cx + dxi, cy + dyi
            if 0 <= nx_i < nx and 0 <= ny_i < ny and not reached[nx_i, ny_i]:
                nd = d0 + w
                if nd < float(dist[nx_i, ny_i]):
                    dist[nx_i, ny_i] = nd
                    heapq.heappush(pq2, (nd, nx_i, ny_i))

    return dist


def _generate_v2_maze_episode(
    episode_id: int,
    out_dir: str,
    max_height: float,
    base_seed: int,
    worker_id: int,
    pool_size: int,
    phase: int,
) -> dict:
    """Phases 3..8: 14m x 14m (6x6) Hybrid Rat-and-Maze + Wild 3D Perlin Cave generator."""
    cfg = PHASE_MAZE_CFG[phase]
    maze_dx, maze_dy, p_punch = cfg["dx"], cfg["dy"], cfg["p_punch"]
    pick_rng = random.Random(base_seed + 19)

    if pool_size > 0:
        slot = (episode_id - 1) % int(pool_size)
        obj_path = os.path.join(out_dir, f"perlin_mesh_v28_w{worker_id}_p{phase}_pool{slot}.obj")
        sdf_path = os.path.join(out_dir, f"perlin_course_v28_w{worker_id}_p{phase}_pool{slot}.sdf")
        meta_path = os.path.join(out_dir, f"perlin_meta_v28_w{worker_id}_p{phase}_pool{slot}.json")
        if os.path.exists(obj_path) and os.path.exists(sdf_path) and os.path.exists(meta_path):
            try:
                with open(meta_path, "r", encoding="utf-8") as mf:
                    cm = json.load(mf)
                nodes_list = cm["nodes_xy"]
                adj_idx = cm["adj_idx"]
                verified_nodes = cm.get("verified_nodes", [])
                if len(verified_nodes) >= 6:
                    s_i, g_i, syaw = _pick_maze_start_goal_yaw(
                        nodes_list, adj_idx, phase, pick_rng, allowed_indices=verified_nodes
                    )
                    sx, sy = float(nodes_list[s_i][0]), float(nodes_list[s_i][1])
                    gx, gy = float(nodes_list[g_i][0]), float(nodes_list[g_i][1])
                    direct_d = math.hypot(gx - sx, gy - sy)
                    g_path = _graph_shortest_path_len(adj_idx, nodes_list, s_i, g_i)
                    return {
                        "obj_path": obj_path,
                        "sdf_path": sdf_path,
                        "phase": phase,
                        "arena_dims": (14.0, 14.0),
                        "maze_dims": (maze_dx, maze_dy),
                        "p_punch": p_punch,
                        "dead_end_prob": round(1.0 - p_punch, 2),
                        "has_dead_end": bool(cm.get("num_dead_end_nodes", 0) > 0),
                        "num_dead_end_tunnels": int(cm.get("num_dead_end_nodes", 0)),
                        "start_idx": int(s_i),
                        "goal_idx": int(g_i),
                        "start_x": sx,
                        "start_y": sy,
                        "start_yaw": float(syaw),
                        "goal_x": gx,
                        "goal_y": gy,
                        "direct_dist_m": round(direct_d, 2),
                        "graph_path_m": round(g_path if math.isfinite(g_path) else direct_d * 1.35, 2),
                        "max_elevation_m": 1.70,
                        "floor_max_z": float(max_height),
                        "dead_end_ratio": float(cm.get("dead_end_ratio", 0.01)),
                        "num_vertices": 0,
                        "num_triangles": 0,
                        "path_xy": [],
                        "reused_pool_slot": slot,
                    }
            except Exception:
                pass
    else:
        meta_path = None
        for old_ep in range(max(1, episode_id - 3), max(1, episode_id - 1)):
            for ext, prefix in [(".obj", "perlin_mesh"), (".sdf", "perlin_course")]:
                p_old = os.path.join(out_dir, f"{prefix}_w{worker_id}_ep{old_ep}{ext}")
                if os.path.exists(p_old):
                    try:
                        os.remove(p_old)
                    except OSError:
                        pass
        obj_path = os.path.join(out_dir, f"perlin_mesh_w{worker_id}_ep{episode_id}.obj")
        sdf_path = os.path.join(out_dir, f"perlin_course_w{worker_id}_ep{episode_id}.sdf")

    nx, ny, nz = 115, 115, 29
    xs = np.linspace(ARENA_X_MIN + 0.08, ARENA_X_MAX - 0.08, nx)
    ys = np.linspace(ARENA_Y_MIN + 0.08, ARENA_Y_MAX - 0.08, ny)
    zs = np.linspace(-0.14, 2.10, nz)
    dx_v, dy_v, dz_v = float(xs[1] - xs[0]), float(ys[1] - ys[0]), float(zs[1] - zs[0])

    xx2, yy2 = np.meshgrid(xs, ys, indexing="ij")
    xx, yy, zz = np.meshgrid(xs, ys, zs, indexing="ij")

    margin_x = np.minimum(xx - xs[0], xs[-1] - xx)
    margin_y = np.minimum(yy - ys[0], ys[-1] - yy)

    best_pack = None

    for attempt in range(8):
        cur_seed = base_seed + attempt * 31
        rng = random.Random(cur_seed)

        adj, edges = _generate_rat_maze_graph(maze_dx, maze_dy, p_punch, rng)
        all_nodes = sorted(adj.keys())
        node_to_i = {nd: i for i, nd in enumerate(all_nodes)}

        x_margin, y_margin = 1.25, 1.25
        grid_xs = np.linspace(ARENA_X_MIN + x_margin, ARENA_X_MAX - x_margin, maze_dx)
        grid_ys = np.linspace(ARENA_Y_MIN + y_margin, ARENA_Y_MAX - y_margin, maze_dy)
        pitch_x = float(grid_xs[1] - grid_xs[0]) if maze_dx > 1 else 2.3
        pitch_y = float(grid_ys[1] - grid_ys[0]) if maze_dy > 1 else 2.3

        node_xy = {}
        for ix, iy in all_nodes:
            jx = rng.uniform(-0.16, 0.16) * pitch_x
            jy = rng.uniform(-0.16, 0.16) * pitch_y
            px = float(np.clip(grid_xs[ix] + jx, ARENA_X_MIN + 0.95, ARENA_X_MAX - 0.95))
            py = float(np.clip(grid_ys[iy] + jy, ARENA_Y_MIN + 0.95, ARENA_Y_MAX - 0.95))
            node_xy[(ix, iy)] = (px, py)

        nodes_list = [node_xy[nd] for nd in all_nodes]
        adj_idx = [[node_to_i[nb] for nb in sorted(adj[nd])] for nd in all_nodes]

        s_i, g_i, syaw = _pick_maze_start_goal_yaw(nodes_list, adj_idx, phase, rng)
        s_node, g_node = all_nodes[s_i], all_nodes[g_i]
        sx, sy = nodes_list[s_i]
        gx, gy = nodes_list[g_i]

        # Smoothly flatten ONLY Start & Goal pads with a wide 1.20m smoothstep ramp (max edge slope <= 11 deg!)
        # If pool_size > 0, use gentle local pads so corridors stay undulating without sharp edges.
        flat_env = np.ones((nx, ny), dtype=np.float64)
        for nd in (s_node, g_node):
            px, py = node_xy[nd]
            u = np.clip((np.hypot(xx2 - px, yy2 - py) - 0.45) / 1.20, 0.0, 1.0)
            flat_env *= u * u * (3.0 - 2.0 * u)
        if pool_size > 0:
            for nd, (px, py) in node_xy.items():
                if nd not in (s_node, g_node):
                    u = np.clip((np.hypot(xx2 - px, yy2 - py) - 0.30) / 0.65, 0.0, 1.0)
                    flat_env *= u * u * (3.0 - 2.0 * u)

        # Exact v1 Phase 5 bumpy 3D Perlin terrain floor (freq=0.48, oct=4, persistence=0.56 + 0.16*bump@0.95 -> ~12-24 deg hills!)
        n_floor = fbm_perlin_2d(xx2 * 0.48, yy2 * 0.48, seed=cur_seed, octaves=cfg["oct"], persistence=0.56)
        n_bumps = perlin_2d(xx2 * 0.95, yy2 * 0.95, seed=cur_seed + 53) if cfg["bump_w"] > 0.0 else 0.0
        floor_amp = max(cfg["floor_min"], min(cfg["floor_max"], max_height * cfg["floor_scale"]))
        z_floor = np.clip(((n_floor + 0.42) * 0.68 + cfg["bump_w"] * n_bumps), 0.0, 1.0) * floor_amp * flat_env
        s_floor = zz - z_floor[:, :, None]

        # Wild Volumetric 3D Perlin Rock Field
        n3d_macro = fbm_perlin_3d(xx * 0.36, yy * 0.36, zz * 0.58, seed=cur_seed + 401, octaves=3, persistence=0.52)
        n3d_crag = perlin_3d(xx * 0.78, yy * 0.78, zz * 0.95, seed=cur_seed + 523)
        n3d = n3d_macro + 0.30 * n3d_crag

        n_sky = fbm_perlin_2d(xx2 * 0.22, yy2 * 0.22, seed=cur_seed + 613, octaves=3, persistence=0.55)
        roof_h = 1.52 + 0.40 * n_sky
        top_sculpt = np.clip((zz - roof_h[:, :, None]) / 0.28, 0.0, 1.0)

        n_open = fbm_perlin_2d(xx2 * 0.17, yy2 * 0.17, seed=cur_seed + 677, octaves=2, persistence=0.50)
        open_boost = np.clip((n_open - 0.20) / 0.22, 0.0, 1.0) * 0.54

        wall_bias = -0.22
        rock_thresh = wall_bias + 0.92 * top_sculpt + open_boost[:, :, None]
        s_rock = (rock_thresh - 0.98 * n3d) * 1.08

        # Smooth Ackermann-friendly Bezier corridors + rounded corner fillets (eliminates sharp 90-deg boxes!)
        # 1. Identify pure degree-2 L-corner bends (not Start/Goal): trim incident edges back by 45% and
        #    replace the sharp corner vertex with a sweeping quadratic Bezier curve (both inner & outer walls curve!)
        # 2. At degree-3/4 junctions & Start/Goal corners: keep the junction chamber and carve rounded 42%
        #    Bezier fillets between every perpendicular branch pair to remove sharp inner rock prows.
        fillet_deg2 = 0.45
        fillet_junc = 0.42
        deg2_bend_nodes = set()
        for nd in all_nodes:
            if nd in (s_node, g_node):
                continue
            nbrs = sorted(adj[nd])
            if len(nbrs) == 2:
                vx, vy = node_xy[nd]
                ax, ay = node_xy[nbrs[0]]
                bx, by = node_xy[nbrs[1]]
                ua_x, ua_y = ax - vx, ay - vy
                ub_x, ub_y = bx - vx, by - vy
                na = max(1e-6, math.hypot(ua_x, ua_y))
                nb = max(1e-6, math.hypot(ub_x, ub_y))
                cos_ab = (ua_x * ub_x + ua_y * ub_y) / (na * nb)
                if cos_ab > -0.75:
                    deg2_bend_nodes.add(nd)

        t_edge = np.linspace(0.0, 1.0, 22)
        env_t = np.sin(math.pi * t_edge)
        t_arc = np.linspace(0.0, 1.0, 20)
        all_px = []
        all_py = []

        for u, v in edges:
            ux, uy = node_xy[u]
            vx, vy = node_xy[v]
            # Trim back endpoints that belong to smoothed degree-2 L-corners
            t0 = fillet_deg2 if (u in deg2_bend_nodes) else 0.0
            t1 = (1.0 - fillet_deg2) if (v in deg2_bend_nodes) else 1.0
            if t1 <= t0 + 0.05:
                continue
            p0x = ux + t0 * (vx - ux)
            p0y = uy + t0 * (vy - uy)
            p1x = ux + t1 * (vx - ux)
            p1y = uy + t1 * (vy - uy)
            ex, ey = p1x - p0x, p1y - p0y
            elen = max(1e-4, math.hypot(ex, ey))
            nx_u, ny_u = -ey / elen, ex / elen

            bow = rng.uniform(-0.10, 0.10) * elen
            mx = 0.5 * (p0x + p1x) + bow * nx_u
            my = 0.5 * (p0y + p1y) + bow * ny_u

            bx = (1.0 - t_edge) ** 2 * p0x + 2.0 * (1.0 - t_edge) * t_edge * mx + (t_edge ** 2) * p1x
            by = (1.0 - t_edge) ** 2 * p0y + 2.0 * (1.0 - t_edge) * t_edge * my + (t_edge ** 2) * p1y

            wx = 0.10 * perlin_2d(bx * 0.52, by * 0.52, seed=cur_seed + 701) * env_t
            wy = 0.10 * perlin_2d(bx * 0.52, by * 0.52, seed=cur_seed + 809) * env_t
            cx_e = np.clip(bx + wx, ARENA_X_MIN + 0.80, ARENA_X_MAX - 0.80)
            cy_e = np.clip(by + wy, ARENA_Y_MIN + 0.80, ARENA_Y_MAX - 0.80)
            all_px.append(cx_e)
            all_py.append(cy_e)

        # Carve smooth quadratic Bezier corner-fillet arcs at every turning node
        node_eval_xy = dict(node_xy)
        for nd in all_nodes:
            nbrs = sorted(adj[nd])
            if len(nbrs) < 2:
                continue
            vx, vy = node_xy[nd]
            f_frac = fillet_deg2 if (nd in deg2_bend_nodes) else fillet_junc
            for i_a in range(len(nbrs)):
                ax, ay = node_xy[nbrs[i_a]]
                ua_x, ua_y = ax - vx, ay - vy
                na = max(1e-6, math.hypot(ua_x, ua_y))
                for i_b in range(i_a + 1, len(nbrs)):
                    bx, by = node_xy[nbrs[i_b]]
                    ub_x, ub_y = bx - vx, by - vy
                    nb = max(1e-6, math.hypot(ub_x, ub_y))
                    cos_ab = (ua_x * ub_x + ua_y * ub_y) / (na * nb)
                    if cos_ab <= -0.65:
                        continue  # straight-through (~180 deg) needs no fillet
                    pax = vx + f_frac * ua_x
                    pay = vy + f_frac * ua_y
                    pbx = vx + f_frac * ub_x
                    pby = vy + f_frac * ub_y
                    arc_x = (1.0 - t_arc) ** 2 * pax + 2.0 * (1.0 - t_arc) * t_arc * vx + (t_arc ** 2) * pbx
                    arc_y = (1.0 - t_arc) ** 2 * pay + 2.0 * (1.0 - t_arc) * t_arc * vy + (t_arc ** 2) * pby
                    all_px.append(np.clip(arc_x, ARENA_X_MIN + 0.80, ARENA_X_MAX - 0.80))
                    all_py.append(np.clip(arc_y, ARENA_Y_MIN + 0.80, ARENA_Y_MAX - 0.80))
                    if nd in deg2_bend_nodes:
                        # Update node verification center to sit right on the swept Bezier apex
                        node_eval_xy[nd] = (
                            float(np.clip(0.25 * pax + 0.50 * vx + 0.25 * pbx, ARENA_X_MIN + 0.85, ARENA_X_MAX - 0.85)),
                            float(np.clip(0.25 * pay + 0.50 * vy + 0.25 * pby, ARENA_Y_MIN + 0.85, ARENA_Y_MAX - 0.85)),
                        )

        px_cat = np.concatenate(all_px)
        py_cat = np.concatenate(all_py)
        d_lat_sq = np.full((nx, ny), 1e6, dtype=np.float64)
        for c0 in range(0, len(px_cat), 64):
            cx_b = px_cat[c0:c0 + 64][None, None, :]
            cy_b = py_cat[c0:c0 + 64][None, None, :]
            d2 = (xx2[:, :, None] - cx_b) ** 2 + (yy2[:, :, None] - cy_b) ** 2
            d_lat_sq = np.minimum(d_lat_sq, np.min(d2, axis=2))
        d_lat = np.sqrt(d_lat_sq)

        # High-ceiling horseshoe arched tunnels (vertical walls up to z_floor+0.46m, airy ~0.95-1.05m arch!)
        z_center = z_floor[:, :, None] + 0.46
        dz_arch = np.maximum(0.0, zz - z_center)
        eff_hw = np.clip(
            cfg["half_w"] + 0.14 * n3d_macro + 0.05 * n3d_crag,
            max(0.40, cfg["half_w"] - 0.05),
            cfg["half_w"] + 0.24,
        )
        eff_hh = np.clip(
            cfg["half_h"] - 0.12 * n3d_macro + 0.05 * n3d_crag,
            cfg["half_h"] - 0.03,
            cfg["half_h"] + 0.38,
        )
        ellip = np.sqrt((d_lat[:, :, None] / eff_hw) ** 2 + (dz_arch / eff_hh) ** 2)
        carve_sdf = (1.0 - ellip) * 0.85

        # Collapsed roof skylights
        skylight_mask = np.clip((-n3d_macro - 0.14) / 0.18, 0.0, 1.0)
        sky_cyl = (cfg["half_w"] * 0.92 - d_lat[:, :, None]) * skylight_mask * np.clip((zz - z_center) / 0.20, 0.0, 1.0)
        carve_sdf = np.maximum(carve_sdf, sky_cyl * 0.95)

        # Carve chambers at Start/Goal, T/+-junctions, and dead-end turnaround bulbs (skip sharp deg-2 outer corners!)
        dead_end_nodes = [nd for nd in all_nodes if len(adj[nd]) == 1]
        for nd, (px, py) in node_xy.items():
            deg = len(adj[nd])
            if nd in (s_node, g_node):
                s_open = 0.94 - np.hypot(xx - px, yy - py)
                s_rock = smooth_max(s_rock, s_open, k=0.16)
            elif nd in deg2_bend_nodes:
                # Outer wall already follows the smooth Bezier arc; do NOT re-carve the sharp corner pocket!
                continue
            else:
                chamber_r = 0.86 if deg == 1 else (0.78 if deg >= 3 else 0.68)
                d_b = np.hypot(xx2 - px, yy2 - py)[:, :, None]
                b_ellip = np.sqrt((d_b / chamber_r) ** 2 + (dz_arch / 0.68) ** 2)
                carve_sdf = np.maximum(carve_sdf, (1.0 - b_ellip) * 0.85)

        nodes_list = [node_eval_xy[nd] for nd in all_nodes]

        s_rock_carved = smooth_max(s_rock, carve_sdf, k=0.14)
        field = smooth_min(s_floor, s_rock_carved, k=0.05)

        field[:, :, 0] = -0.25
        field[:, :, -1] = np.maximum(field[:, :, -1], 0.22)
        edge_air = np.clip(0.14 - np.minimum(margin_x, margin_y), 0.0, 1.0)
        field = np.where(zz > z_floor[:, :, None] + 0.06, np.maximum(field, edge_air), field)

        ok, de_ratio, path_xy, verified_nodes = _eval_maze_verified_component(
            field, z_floor, xs, ys, zs, nodes_list, s_i, g_i
        )
        g_path_m = _graph_shortest_path_len(adj_idx, nodes_list, s_i, g_i)
        best_pack = (
            field, z_floor, de_ratio, path_xy, nodes_list, adj_idx, verified_nodes,
            s_i, g_i, sx, sy, syaw, gx, gy, len(dead_end_nodes), g_path_m,
        )
        if ok and len(verified_nodes) >= 12:
            break

    (
        best_field, best_z_floor, best_de, best_path, nodes_list, adj_idx, verified_nodes,
        s_i, g_i, sx, sy, syaw, gx, gy, num_de_nodes, graph_path_m,
    ) = best_pack

    verts, faces, normals, _ = marching_cubes(
        best_field, level=0.0, spacing=(dx_v, dy_v, dz_v), gradient_direction="descent"
    )
    verts[:, 0] += xs[0]
    verts[:, 1] += ys[0]
    verts[:, 2] += zs[0]
    write_marching_cubes_obj(verts, faces, -normals, obj_path)

    textured = _textured_course_visuals(verts, faces, -normals, obj_path, 7.0, 7.0, base_seed)
    sdf = _build_course_sdf(obj_path, half_x=7.0, half_y=7.0, include_v1_start_pads=False, textured=textured)
    with open(sdf_path, "w", encoding="utf-8") as f:
        f.write(sdf)

    if meta_path is not None:
        try:
            with open(meta_path, "w", encoding="utf-8") as mf:
                json.dump(
                    {
                        "phase": phase,
                        "maze_dims": [maze_dx, maze_dy],
                        "p_punch": p_punch,
                        "num_dead_end_nodes": num_de_nodes,
                        "dead_end_ratio": best_de,
                        "nodes_xy": [[p[0], p[1]] for p in nodes_list],
                        "adj_idx": adj_idx,
                        "verified_nodes": verified_nodes,
                    },
                    mf,
                )
        except OSError:
            pass

    direct_d = math.hypot(gx - sx, gy - sy)
    max_mesh_z = float(np.max(verts[:, 2])) if len(verts) > 0 else 0.0
    geo_dist_grid = _compute_geodesic_dist_grid(best_field, best_z_floor, xs, ys, zs, gx, gy)

    # Compute exact shortest-path node index sequence on the base 6x6 maze graph for live_monitor display
    sp_dist = {int(s_i): 0.0}
    sp_prev = {int(s_i): None}
    sp_pq = [(0.0, int(s_i))]
    while sp_pq:
        d_cur, u_i = heapq.heappop(sp_pq)
        if d_cur > sp_dist.get(u_i, 1e9):
            continue
        if u_i == int(g_i):
            break
        ux, uy = nodes_list[u_i]
        for v_i in adj_idx[u_i]:
            vx, vy = nodes_list[v_i]
            nd = d_cur + math.hypot(vx - ux, vy - uy)
            if nd < sp_dist.get(v_i, 1e9):
                sp_dist[v_i] = nd
                sp_prev[v_i] = u_i
                heapq.heappush(sp_pq, (nd, v_i))
    sp_idx = []
    if int(g_i) in sp_prev:
        c_i = int(g_i)
        while c_i is not None:
            sp_idx.append(int(c_i))
            c_i = sp_prev.get(c_i)
        sp_idx.reverse()

    meta = {
        "obj_path": obj_path,
        "sdf_path": sdf_path,
        "phase": phase,
        "arena_dims": (14.0, 14.0),
        "maze_dims": (maze_dx, maze_dy),
        "p_punch": p_punch,
        "dead_end_prob": round(1.0 - p_punch, 2),
        "has_dead_end": bool(num_de_nodes > 0),
        "num_dead_end_tunnels": int(num_de_nodes),
        "start_idx": int(s_i),
        "goal_idx": int(g_i),
        "start_x": float(sx),
        "start_y": float(sy),
        "start_yaw": float(syaw),
        "goal_x": float(gx),
        "goal_y": float(gy),
        "direct_dist_m": round(direct_d, 2),
        "graph_path_m": round(graph_path_m if math.isfinite(graph_path_m) else direct_d * 1.35, 2),
        "max_elevation_m": max_mesh_z,
        "floor_max_z": float(np.max(best_z_floor)),
        "dead_end_ratio": best_de,
        "num_vertices": int(len(verts)),
        "num_triangles": int(len(faces)),
        "path_xy": best_path,
        "nodes_xy": [[round(float(p[0]), 3), round(float(p[1]), 3)] for p in nodes_list],
        "adj_idx": adj_idx,
        "shortest_path_idx": sp_idx,
        "num_verified_nodes": len(verified_nodes),
        "geo_xs": xs.astype(np.float32),
        "geo_ys": ys.astype(np.float32),
        "geo_dist_grid": geo_dist_grid,
        "course_seed": int(base_seed),
    }
    if ATTACH_FLOOR_META:
        meta["floor"] = _floor_meta(best_field, best_z_floor, xs, ys, zs)
    return meta


def generate_perlin_terrain_episode(
    episode_id: int,
    out_dir: str = DEFAULT_OUT_DIR,
    max_height: float = 0.16,
    seed: int = None,
    worker_id: int = None,
    start_idx: int = None,
    pool_size: int = 0,
    phase: int = 1,
) -> dict:
    """
    Dispatch terrain generation across all 8 curriculum phases:
      - Phases 1-2: Exact v1 20m x 12m smooth/wavy Perlin arches (fixed ~8.4m dist, facing goal).
      - Phases 3-8: v2 14m x 14m (6x6) Hybrid Organic Rat-and-Maze + Wild 3D Perlin Caves.
    """
    phase = int(max(1, min(MAX_CURRICULUM_PHASE, phase)))
    os.makedirs(out_dir, exist_ok=True)
    if worker_id is None:
        worker_id = int(os.environ.get("GZ_WORKER_ID", "0"))
    base_seed = seed if seed is not None else random.randint(1, 10_000_000) + worker_id * 100_003

    if phase <= 2:
        return _generate_v1_terrain_episode(
            episode_id=episode_id,
            out_dir=out_dir,
            max_height=max_height,
            base_seed=base_seed,
            worker_id=worker_id,
            start_idx=start_idx,
            pool_size=pool_size,
            phase=phase,
        )
    return _generate_v2_maze_episode(
        episode_id=episode_id,
        out_dir=out_dir,
        max_height=max_height,
        base_seed=base_seed,
        worker_id=worker_id,
        pool_size=pool_size,
        phase=phase,
    )
