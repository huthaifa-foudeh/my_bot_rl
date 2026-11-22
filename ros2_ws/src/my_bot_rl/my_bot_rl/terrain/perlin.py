"""
True Volumetric 3D Perlin-Noise Terrain Mesh Generator (Marching Cubes Isosurface).

- 4x larger traversable arena: 20m x 12m (x in [-10, 10], y in [-6, 6]), central Goal at (0, 0).
- 4 randomly chosen start positions in the 4 quadrants (~8.4m from Goal), facing toward Goal.
- Simpler, reliable organic 2-branch non-crossing arch/tunnel routes from each start quadrant
  curving around Perlin rock massifs into the central Goal pad (wider 0.58m half-width bore).
- High-resolution 3D Marching Cubes mesh (~0.11m XY, ~0.075m Z) so slopes & arches are smooth
  and the robot never snags on low-poly terrain ledges.
"""

import collections
import math
import os
import random
import numpy as np
from skimage.measure import marching_cubes


ARENA_X_MIN, ARENA_X_MAX = -10.0, 10.0
ARENA_Y_MIN, ARENA_Y_MAX = -6.0, 6.0

# Central Goal pad
GOAL_X, GOAL_Y = 0.0, 0.0

# 4 randomly chosen quadrant start positions (x, y, initial_yaw toward center)
START_POSITIONS = [
    (-7.5, -3.8, math.atan2(GOAL_Y - (-3.8), GOAL_X - (-7.5))),  # SW
    (-7.5,  3.8, math.atan2(GOAL_Y - ( 3.8), GOAL_X - (-7.5))),  # NW
    ( 7.5, -3.8, math.atan2(GOAL_Y - (-3.8), GOAL_X - ( 7.5))),  # SE
    ( 7.5,  3.8, math.atan2(GOAL_Y - ( 3.8), GOAL_X - ( 7.5))),  # NE
]
START_X, START_Y = START_POSITIONS[0][0], START_POSITIONS[0][1]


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
    """Vectorized true 3D gradient Perlin noise over 3D coordinate grids (x, y, z)."""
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


def _eval_traversable_2d(
    field: np.ndarray,
    z_floor: np.ndarray,
    xs,
    ys,
    zs,
    start_x: float,
    start_y: float,
):
    """Evaluate 2D traversability from (start_x, start_y) to central Goal (GOAL_X, GOAL_Y)."""
    nx, ny, nz = field.shape
    dx = float(xs[1] - xs[0])
    dy = float(ys[1] - ys[0])
    dz_dx, dz_dy = np.gradient(z_floor, dx, dy)
    slope_deg = np.degrees(np.arctan(np.hypot(dz_dx, dz_dy)))

    z_grid = zs[None, None, :]
    in_car_band = (z_grid >= z_floor[:, :, None] + 0.07) & (z_grid <= z_floor[:, :, None] + 0.38)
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

    def to_idx(x, y):
        return int(np.argmin(np.abs(xs - x))), int(np.argmin(np.abs(ys - y)))

    s_rc = to_idx(start_x, start_y)
    g_rc = to_idx(GOAL_X, GOAL_Y)
    if not eroded[s_rc] or not eroded[g_rc]:
        return False, 1.0, []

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

    parent = {s_rc: None}
    q = collections.deque([s_rc])
    dirs = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
    found = False
    while q:
        cx, cy = q.popleft()
        if abs(cx - g_rc[0]) <= 2 and abs(cy - g_rc[1]) <= 2:
            g_rc = (cx, cy)
            found = True
            break
        for dxi, dyi in dirs:
            nxi, nyi = cx + dxi, cy + dyi
            if 0 <= nxi < nx and 0 <= nyi < ny and eroded[nxi, nyi] and (nxi, nyi) not in parent:
                parent[(nxi, nyi)] = (cx, cy)
                q.append((nxi, nyi))

    if not found:
        return False, dead_end_ratio, []

    path_xy = []
    cur = g_rc
    while cur is not None:
        path_xy.append((float(xs[cur[0]]), float(ys[cur[1]])))
        cur = parent.get(cur)
    path_xy.reverse()
    return True, dead_end_ratio, path_xy


def write_marching_cubes_obj(verts: np.ndarray, faces: np.ndarray, normals: np.ndarray, obj_path: str):
    """Write smooth-shaded 3D triangle mesh (.obj) from Marching Cubes output."""
    lines = ["# Volumetric 3D Perlin-Noise Marching Cubes Mesh (20m x 12m)"]
    lines.extend(f"v {v[0]:.4f} {v[1]:.4f} {v[2]:.4f}" for v in verts)
    lines.extend(f"vn {vn[0]:.4f} {vn[1]:.4f} {vn[2]:.4f}" for vn in normals)
    f1 = faces + 1
    lines.extend(f"f {tri[0]}//{tri[0]} {tri[1]}//{tri[1]} {tri[2]}//{tri[2]}" for tri in f1)
    with open(obj_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def generate_perlin_terrain_episode(
    episode_id: int,
    out_dir: str = "/tmp",
    max_height: float = 0.16,
    seed: int = None,
    worker_id: int = None,
    start_idx: int = None,
    pool_size: int = 0,
    phase: int = 5,
) -> dict:
    """
    Generate a high-resolution volumetric 3D Perlin-noise Marching Cubes mesh (.obj) + SDF
    across the 4x larger (20m x 12m) arena, supporting a 5-phase complexity curriculum:
      - Phase 1: Wide (0.62m) simple 2-branch non-crossing arches, gentle smooth floor (~5-10 deg)
      - Phase 2: Moderate (0.57m) gentle wavy arches, mild bumps (~8-14 deg)
      - Phase 3: Tighter (0.53m) S-curve + smooth arch + 1 diagonal cross-link, medium hills (~10-17 deg)
      - Phase 4: Narrow (0.49m) 2 counter-phase braided S-curves + 1-2 cross-links, steeper bumps (~12-21 deg)
      - Phase 5: Full complex cave (0.46m bore, 4-oct bumpy 12-24 deg floor, braided 2pi/3pi S-curves,
                 1-2 diagonal cross-connectors, and full mid-arena elliptical ring tunnel)

    When pool_size > 0, reuses a fixed rotating pool per phase (w{wid}_p{phase}_pool{slot}.obj) so
    switching phases automatically generates new phase terrains with zero warmup or restart.
    """
    phase = int(max(1, min(5, phase)))
    os.makedirs(out_dir, exist_ok=True)
    if worker_id is None:
        worker_id = int(os.environ.get("GZ_WORKER_ID", "0"))

    base_seed = seed if seed is not None else random.randint(1, 10_000_000) + worker_id * 100_003
    pick_rng = random.Random(base_seed + 7)
    if start_idx is None:
        start_idx = pick_rng.randint(0, len(START_POSITIONS) - 1)
    start_x, start_y, start_yaw = START_POSITIONS[start_idx]

    if pool_size > 0:
        slot = (episode_id - 1) % int(pool_size)
        obj_path = os.path.join(out_dir, f"perlin_mesh_w{worker_id}_p{phase}_pool{slot}.obj")
        sdf_path = os.path.join(out_dir, f"perlin_course_w{worker_id}_p{phase}_pool{slot}.sdf")
        if os.path.exists(obj_path) and os.path.exists(sdf_path):
            return {
                "obj_path": obj_path,
                "sdf_path": sdf_path,
                "phase": phase,
                "start_idx": start_idx,
                "start_x": start_x,
                "start_y": start_y,
                "start_yaw": start_yaw,
                "max_elevation_m": 1.70,
                "floor_max_z": max_height,
                "dead_end_ratio": 0.006,
                "num_vertices": 0,
                "num_triangles": 0,
                "num_rocks": 0,
                "num_overhangs": 0,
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

    # Phase-indexed terrain parameters (1 = simple Stage 1 -> 5 = full complex braided cave)
    phase_cfg = {
        1: {"half_w": 0.62, "half_h": 0.36, "floor_scale": 0.90, "floor_min": 0.12, "floor_max": 0.16, "oct": 3, "bump_w": 0.00},
        2: {"half_w": 0.57, "half_h": 0.35, "floor_scale": 1.25, "floor_min": 0.16, "floor_max": 0.22, "oct": 3, "bump_w": 0.04},
        3: {"half_w": 0.53, "half_h": 0.34, "floor_scale": 1.55, "floor_min": 0.20, "floor_max": 0.28, "oct": 4, "bump_w": 0.08},
        4: {"half_w": 0.49, "half_h": 0.33, "floor_scale": 1.85, "floor_min": 0.22, "floor_max": 0.35, "oct": 4, "bump_w": 0.12},
        5: {"half_w": 0.46, "half_h": 0.32, "floor_scale": 2.20, "floor_min": 0.24, "floor_max": 0.42, "oct": 4, "bump_w": 0.16},
    }[phase]

    # Ultra-smooth high-resolution 3D voxel volume spanning 20m x 12m x 1.92m (~0.094m XY, ~0.060m Z; ~225k tris)
    nx, ny, nz = 211, 127, 33
    xs = np.linspace(ARENA_X_MIN + 0.08, ARENA_X_MAX - 0.08, nx)
    ys = np.linspace(ARENA_Y_MIN + 0.08, ARENA_Y_MAX - 0.08, ny)
    zs = np.linspace(-0.14, 1.78, nz)
    dx, dy, dz = float(xs[1] - xs[0]), float(ys[1] - ys[0]), float(zs[1] - zs[0])

    xx2, yy2 = np.meshgrid(xs, ys, indexing="ij")
    xx, yy, zz = np.meshgrid(xs, ys, zs, indexing="ij")

    # Smooth flat envelopes around all 4 Start pads and the central Goal pad
    flat_env = np.clip((np.hypot(xx2 - GOAL_X, yy2 - GOAL_Y) - 1.05) / 0.85, 0.0, 1.0)
    for sx, sy, _ in START_POSITIONS:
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

        # 1. Curriculum-scaled 3D Perlin terrain floor (Phase 1 gentle ~5-10 deg -> Phase 5 bumpy ~12-24 deg)
        n_floor = fbm_perlin_2d(xx2 * 0.48, yy2 * 0.48, seed=cur_seed, octaves=phase_cfg["oct"], persistence=0.56)
        n_bumps = perlin_2d(xx2 * 0.95, yy2 * 0.95, seed=cur_seed + 53) if phase_cfg["bump_w"] > 0.0 else 0.0
        floor_amp = max(phase_cfg["floor_min"], min(phase_cfg["floor_max"], max_height * phase_cfg["floor_scale"]))
        z_floor = np.clip(((n_floor + 0.42) * 0.68 + phase_cfg["bump_w"] * n_bumps), 0.0, 1.0) * floor_amp * flat_env
        s_floor = zz - z_floor[:, :, None]

        # 2. Volumetric 3D Perlin rock field F(x, y, z)
        n3d = fbm_perlin_3d(xx * 0.38, yy * 0.38, zz * 0.60, seed=cur_seed + 401, octaves=3, persistence=0.48)
        rock_thresh = -0.04 + 0.54 * top_cap
        s_rock = (rock_thresh - n3d) * 1.15

        # Place Perlin rock massifs midway between each quadrant start and the central Goal to block direct LOS
        for sx, sy, _ in START_POSITIONS:
            mx = 0.5 * (sx + GOAL_X) + rng.uniform(-0.7, 0.7)
            my = 0.5 * (sy + GOAL_Y) + rng.uniform(-0.5, 0.5)
            d_mass = np.hypot((xx - mx) / 1.35, (yy - my) / 1.05)
            s_massif = (d_mass - 1.0 + 0.35 * n3d) * 0.95 + 0.55 * top_cap
            s_rock = smooth_min(s_rock, s_massif, k=0.18)

        # Keep central Goal and all 4 Start pads open to the sky
        s_clear = 1.15 - np.hypot(xx - GOAL_X, yy - GOAL_Y)
        for sx, sy, _ in START_POSITIONS:
            s_clear = np.maximum(s_clear, 1.10 - np.hypot(xx - sx, yy - sy))
        s_rock = smooth_max(s_rock, s_clear, k=0.18)

        # 3. 5-Phase Progressive Cave Topology (Phase 1 simple 2-arch -> Phase 5 braided S-curves + cross-links + ring)
        carve_sdf = np.full_like(s_rock, -10.0)
        z_center = z_floor[:, :, None] + 0.27
        t_norm = np.linspace(0.0, 1.0, 44)
        arch_env = np.sin(math.pi * t_norm)

        all_px = []
        all_py = []
        for sx, sy, _ in START_POSITIONS:
            dx_sg = GOAL_X - sx
            dy_sg = GOAL_Y - sy
            dist_sg = math.hypot(dx_sg, dy_sg)
            nx_u = -dy_sg / dist_sg
            ny_u = dx_sg / dist_sg
            base_x = sx + t_norm * dx_sg
            base_y = sy + t_norm * dy_sg

            side_sgn = rng.choice([-1.0, 1.0])

            if phase == 1:
                # Phase 1: Simple non-crossing 2-branch organic arches around the Perlin massif
                amp_a = rng.uniform(1.35, 2.05)
                amp_b = rng.uniform(1.35, 2.05)
                lat_a = side_sgn * amp_a * arch_env
                lat_b = -side_sgn * amp_b * arch_env
            elif phase == 2:
                # Phase 2: 2 non-crossing arches with mild organic meander
                amp_a = rng.uniform(1.45, 2.15)
                amp_b = rng.uniform(1.45, 2.15)
                wig_a = rng.uniform(0.15, 0.30) * np.sin(3.0 * math.pi * t_norm + rng.uniform(0, 6.28))
                wig_b = rng.uniform(0.15, 0.30) * np.sin(3.0 * math.pi * t_norm + rng.uniform(0, 6.28))
                lat_a = (side_sgn * amp_a + wig_a) * arch_env
                lat_b = (-side_sgn * amp_b + wig_b) * arch_env
            elif phase == 3:
                # Phase 3: Route A becomes an S-curve, Route B stays a wavy arch (+ 1 cross-link below)
                amp_a = rng.uniform(1.45, 2.10)
                off_a = rng.uniform(-0.35, 0.35)
                wig_a = rng.uniform(0.20, 0.40) * np.sin(3.5 * math.pi * t_norm + rng.uniform(0, 6.28))
                lat_a = (side_sgn * amp_a * np.sin(2.0 * math.pi * t_norm) + off_a + wig_a) * arch_env
                amp_b = rng.uniform(1.50, 2.10)
                wig_b = rng.uniform(0.18, 0.35) * np.sin(3.0 * math.pi * t_norm + rng.uniform(0, 6.28))
                lat_b = (-side_sgn * amp_b + wig_b) * arch_env
            else:
                # Phase 4 & 5: Counter-phase braided S-curves (Phase 5 adds 3*pi option)
                amp_a = rng.uniform(1.55, 2.25)
                off_a = rng.uniform(-0.50, 0.50)
                wig_a = rng.uniform(0.28, 0.58) * np.sin(4.0 * math.pi * t_norm + rng.uniform(0, 6.28))
                lat_a = (side_sgn * amp_a * np.sin(2.0 * math.pi * t_norm) + off_a + wig_a) * arch_env

                freq_b = 2.0 if phase == 4 else rng.choice([2.0, 3.0])
                amp_b = rng.uniform(1.45, 2.15)
                off_b = rng.uniform(-0.45, 0.45)
                wig_b = rng.uniform(0.22, 0.50) * np.sin(3.5 * math.pi * t_norm + rng.uniform(0, 6.28))
                lat_b = (-side_sgn * amp_b * np.sin(freq_b * math.pi * t_norm) + off_b + wig_b) * arch_env

            px_a = np.clip(base_x + nx_u * lat_a, ARENA_X_MIN + 0.9, ARENA_X_MAX - 0.9)
            py_a = np.clip(base_y + ny_u * lat_a, ARENA_Y_MIN + 0.9, ARENA_Y_MAX - 0.9)
            px_b = np.clip(base_x + nx_u * lat_b, ARENA_X_MIN + 0.9, ARENA_X_MAX - 0.9)
            py_b = np.clip(base_y + ny_u * lat_b, ARENA_Y_MIN + 0.9, ARENA_Y_MAX - 0.9)
            all_px.extend([px_a, px_b])
            all_py.extend([py_a, py_b])

            # Diagonal cross-connectors: 0 in Phases 1-2, 1 in Phase 3, 1-2 in Phases 4-5
            if phase >= 3:
                n_links = 1 if phase == 3 else rng.choice([1, 2])
                for lt in sorted(rng.sample([0.24, 0.40, 0.56, 0.72], n_links)):
                    ia = int(np.clip(round(lt * (len(t_norm) - 1)), 4, len(t_norm) - 5))
                    ib = int(np.clip(ia + rng.randint(-6, 6), 4, len(t_norm) - 5))
                    s_l = np.linspace(0.0, 1.0, 16)
                    lx = (1.0 - s_l) * px_a[ia] + s_l * px_b[ib] + rng.uniform(-0.4, 0.4) * np.sin(math.pi * s_l)
                    ly = (1.0 - s_l) * py_a[ia] + s_l * py_b[ib] + rng.uniform(-0.4, 0.4) * np.sin(math.pi * s_l)
                    all_px.append(np.clip(lx, ARENA_X_MIN + 0.9, ARENA_X_MAX - 0.9))
                    all_py.append(np.clip(ly, ARENA_Y_MIN + 0.9, ARENA_Y_MAX - 0.9))

        # Organic elliptical mid-arena ring tunnel (full ring in Phase 5)
        if phase >= 5:
            ring_ang = np.linspace(0.0, 2.0 * math.pi, 64, endpoint=False)
            ring_mod = 1.0 + 0.14 * np.sin(3.0 * ring_ang + rng.uniform(0, 6.28))
            ring_x = np.clip(4.3 * ring_mod * np.cos(ring_ang), ARENA_X_MIN + 1.0, ARENA_X_MAX - 1.0)
            ring_y = np.clip(2.4 * ring_mod * np.sin(ring_ang), ARENA_Y_MIN + 1.0, ARENA_Y_MAX - 1.0)
            all_px.append(ring_x)
            all_py.append(ring_y)

        # Vectorized min distance from every (x, y) grid cell to all tunnel centerline samples
        px_cat = np.concatenate(all_px)
        py_cat = np.concatenate(all_py)
        d_lat_sq = np.full((nx, ny), 1e6, dtype=np.float64)
        for c0 in range(0, len(px_cat), 64):
            cx = px_cat[c0:c0 + 64][None, None, :]
            cy = py_cat[c0:c0 + 64][None, None, :]
            d2 = (xx2[:, :, None] - cx) ** 2 + (yy2[:, :, None] - cy) ** 2
            d_lat_sq = np.minimum(d_lat_sq, np.min(d2, axis=2))
        d_lat = np.sqrt(d_lat_sq)

        # Phase-scaled elliptical tunnel bore (0.62x0.36m in Phase 1 -> 0.46x0.32m in Phase 5)
        ellip = np.sqrt(
            (d_lat[:, :, None] / phase_cfg["half_w"]) ** 2
            + ((zz - z_center) / phase_cfg["half_h"]) ** 2
        )
        carve_sdf = (1.0 - ellip) * 0.65

        s_rock_carved = smooth_max(s_rock, carve_sdf, k=0.14)
        field = smooth_min(s_floor, s_rock_carved, k=0.12)

        # Watertight bottom and clean top/perimeter rim
        field[:, :, 0] = -0.25
        field[:, :, -1] = np.maximum(field[:, :, -1], 0.20)
        edge_air = np.clip(0.12 - np.minimum(margin_x, margin_y), 0.0, 1.0)
        field = np.where(zz > z_floor[:, :, None] + 0.06, np.maximum(field, edge_air), field)

        ok, de_ratio, path_xy = _eval_traversable_2d(field, z_floor, xs, ys, zs, start_x, start_y)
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

    sdf = f"""<?xml version="1.0" ?>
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
  </model>
</sdf>
"""
    with open(sdf_path, "w", encoding="utf-8") as f:
        f.write(sdf)

    max_mesh_z = float(np.max(verts[:, 2])) if len(verts) > 0 else 0.0
    return {
        "obj_path": obj_path,
        "sdf_path": sdf_path,
        "start_idx": start_idx,
        "start_x": start_x,
        "start_y": start_y,
        "start_yaw": start_yaw,
        "max_elevation_m": max_mesh_z,
        "floor_max_z": float(np.max(best_z_floor)),
        "dead_end_ratio": best_de,
        "num_vertices": int(len(verts)),
        "num_triangles": int(len(faces)),
        "num_rocks": 0,
        "num_overhangs": 0,
        "path_xy": best_path,
    }
