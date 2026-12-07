"""
Box-wall mazes (MY_BOT_RL_MAP_SOURCE=boxmaze): the same maze graph generator, phases, start/goal rules and meta
dict as perlin.py, but every wall is a <box> primitive and the floor is the world's flat ground plane.

  * Phases 3-8: 14 m x 14 m, 6x6 rat-maze graph from perlin._generate_rat_maze_graph (same p_punch per phase),
    start/goal/yaw from perlin._pick_maze_start_goal_yaw. Corridors are axis-aligned and 2*half_w + 0.05..0.35 m
    wide (half_w from PHASE_MAZE_CFG, so they narrow with the phase like the Perlin tunnels); whole rows and
    columns of nodes are shifted by up to +/-0.18 m so no two mazes have the same spacing; every node gets a
    square chamber (bigger at start/goal, junctions and dead ends) so the Ackermann car can turn.
  * Phases 1-2: the v1 20 m x 12 m runway (4 quadrant starts, goal at the centre). Each start gets a rock block on
    the straight line to the goal, two bowed lanes around it (same bow amplitudes as the v1 arches) and loose
    blocks elsewhere. No roofs: the Perlin arches have no box equivalent.

The solid cells are merged into a few dozen boxes, plus the same four perimeter walls as perlin.py.
Generation takes well under a second, so the Perlin pool/prefetch tricks are not needed (pool_size is ignored).
"""

import heapq
import math
import os
import random

import numpy as np

from . import boxworld as bw
from .perlin import (
    ARENA_X_MAX,
    MAX_CURRICULUM_PHASE,
    PHASE_MAZE_CFG,
    V1_ARENA_X_MAX,
    V1_ARENA_Y_MAX,
    V1_GOAL_X,
    V1_GOAL_Y,
    V1_PHASE_CFG,
    V1_START_POSITIONS,
    _generate_rat_maze_graph,
    _graph_shortest_path_len,
    _pick_maze_start_goal_yaw,
)

DEFAULT_OUT_DIR = "/tmp/box_maze_v1"
RES = bw.DEFAULT_RES_M
NODE_SHIFT_M = 0.18


def _carve(free, xs, ys, x0, x1, y0, y1):
    ix = (xs >= x0) & (xs <= x1)
    iy = (ys >= y0) & (ys <= y1)
    free[np.ix_(ix, iy)] = True


def _shortest_path_idx(adj_idx, nodes_xy, s_i, g_i):
    dist, prev, pq = {s_i: 0.0}, {s_i: None}, [(0.0, s_i)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist.get(u, 1e9):
            continue
        if u == g_i:
            break
        for v in adj_idx[u]:
            nd = d + math.hypot(nodes_xy[v][0] - nodes_xy[u][0], nodes_xy[v][1] - nodes_xy[u][1])
            if nd < dist.get(v, 1e9):
                dist[v], prev[v] = nd, u
                heapq.heappush(pq, (nd, v))
    if g_i not in prev:
        return []
    out, c = [], g_i
    while c is not None:
        out.append(int(c))
        c = prev[c]
    return out[::-1]


def _maze_layout(phase, base_seed):
    """Phases 3-8. Returns everything needed for the meta dict."""
    cfg = PHASE_MAZE_CFG[phase]
    half = float(ARENA_X_MAX)
    xs, ys = bw.grid_axes(half, half, RES)
    best = None
    for attempt in range(8):
        rng = random.Random(base_seed + attempt * 31)
        adj, edges = _generate_rat_maze_graph(cfg["dx"], cfg["dy"], cfg["p_punch"], rng)
        all_nodes = sorted(adj.keys())
        node_to_i = {nd: i for i, nd in enumerate(all_nodes)}
        col = np.linspace(-half + 1.25, half - 1.25, cfg["dx"]) + [rng.uniform(-NODE_SHIFT_M, NODE_SHIFT_M)
                                                                    for _ in range(cfg["dx"])]
        row = np.linspace(-half + 1.25, half - 1.25, cfg["dy"]) + [rng.uniform(-NODE_SHIFT_M, NODE_SHIFT_M)
                                                                    for _ in range(cfg["dy"])]
        node_xy = {nd: (round(float(col[nd[0]]), 3), round(float(row[nd[1]]), 3)) for nd in all_nodes}
        nodes_list = [node_xy[nd] for nd in all_nodes]
        adj_idx = [[node_to_i[nb] for nb in sorted(adj[nd])] for nd in all_nodes]
        s_i, g_i, syaw = _pick_maze_start_goal_yaw(nodes_list, adj_idx, phase, rng)

        free = np.zeros((len(xs), len(ys)), dtype=bool)
        for u, v in edges:
            w = 2.0 * cfg["half_w"] + rng.uniform(0.05, 0.35)
            (ux, uy), (vx, vy) = node_xy[u], node_xy[v]
            _carve(free, xs, ys, min(ux, vx) - 0.5 * w, max(ux, vx) + 0.5 * w,
                   min(uy, vy) - 0.5 * w, max(uy, vy) + 0.5 * w)
        for i, nd in enumerate(all_nodes):
            deg = len(adj[nd])
            side = 1.70 if i in (s_i, g_i) else (1.60 if deg == 1 else (1.50 if deg >= 3 else 1.30))
            side += rng.uniform(-0.05, 0.10)
            x, y = node_xy[nd]
            _carve(free, xs, ys, x - 0.5 * side, x + 0.5 * side, y - 0.5 * side, y + 0.5 * side)
        occ = ~free
        eroded = bw.eroded_free(occ, RES)
        lab, _ = bw.components(eroded)
        cells = [bw.cell_of(x, y, xs, ys) for x, y in nodes_list]
        s_lab = lab[cells[s_i]]
        verified = [i for i, c in enumerate(cells) if s_lab > 0 and lab[c] == s_lab]
        best = (occ, eroded, nodes_list, adj_idx, s_i, g_i, syaw, verified,
                sum(1 for nd in all_nodes if len(adj[nd]) == 1))
        if s_lab > 0 and g_i in verified:
            break
    return xs, ys, best


def _v1_layout(phase, base_seed, start_idx):
    """Phases 1-2: v1 runway with rock blocks instead of Perlin arches."""
    cfg = V1_PHASE_CFG[phase]
    half_x, half_y = float(V1_ARENA_X_MAX), float(V1_ARENA_Y_MAX)
    xs, ys = bw.grid_axes(half_x, half_y, RES)
    goal = (V1_GOAL_X, V1_GOAL_Y)
    best = None
    for attempt in range(10):
        rng = random.Random(base_seed + attempt * 29)
        clear = np.zeros((len(xs), len(ys)), dtype=bool)
        bw.rasterize([bw.cyl(goal[0], goal[1], 1.15)], xs, ys, clear)
        lane_hw = cfg["half_w"] + 0.15
        prims = []
        for sx, sy, _ in V1_START_POSITIONS:
            bw.rasterize([bw.cyl(sx, sy, 1.10)], xs, ys, clear)
            dxg, dyg = goal[0] - sx, goal[1] - sy
            dist = math.hypot(dxg, dyg)
            nxu, nyu = -dyg / dist, dxg / dist
            side = rng.choice([-1.0, 1.0])
            lo, hi = (1.35, 2.05) if phase == 1 else (1.45, 2.15)
            amps = (side * rng.uniform(lo, hi), -side * rng.uniform(lo, hi))
            t = np.linspace(0.0, 1.0, 44)
            for amp in amps:
                lat = amp * np.sin(math.pi * t)
                px, py = sx + t * dxg + nxu * lat, sy + t * dyg + nyu * lat
                lane = [bw.segment_box((px[k], py[k]), (px[k + 1], py[k + 1]), 2.0 * lane_hw, 1.0, "maze")
                        for k in range(len(t) - 1)]
                bw.rasterize(lane, xs, ys, clear)
            # the block sits on the straight line (shifted along it only) and is as wide as the lanes allow
            t_mid = 0.5 + rng.uniform(-0.07, 0.07)
            mx, my = sx + t_mid * dxg, sy + t_mid * dyg
            along = rng.uniform(1.6, 2.4)
            dt = 0.5 * along / dist + abs(t_mid - 0.5)
            room = min(abs(a) for a in amps) * math.cos(math.pi * min(0.5, dt)) - lane_hw - 0.10
            across = max(0.4, min(2.0, 2.0 * room))
            for _ in range(12):                       # shrink the block until both lanes stay open
                blk = bw.box(mx, my, along, across, math.atan2(dyg, dxg), bw.WALL_HEIGHT_M, "maze")
                if not (bw.rasterize([blk], xs, ys) & clear).any():
                    prims.append(blk)
                    break
                along, across = along * 0.85, across * 0.85
        target = 0.16 * (2 * half_x) * (2 * half_y)
        area = 0.0
        for _ in range(600):                          # loose rock blocks, never on a lane or pad
            if area >= target:
                break
            b = bw.box(rng.uniform(-half_x + 0.4, half_x - 0.4), rng.uniform(-half_y + 0.4, half_y - 0.4),
                       rng.uniform(0.4, 1.4), rng.uniform(0.4, 1.4), rng.uniform(0.0, math.pi), bw.WALL_HEIGHT_M,
                       "maze")
            if (bw.rasterize([b], xs, ys) & clear).any():
                continue
            prims.append(b)
            area += b["sx"] * b["sy"]
        occ = bw.rasterize(prims, xs, ys)
        eroded = bw.eroded_free(occ, RES)
        lab, _ = bw.components(eroded)
        g_lab = lab[bw.cell_of(goal[0], goal[1], xs, ys)]
        ok = g_lab > 0 and all(lab[bw.cell_of(sx, sy, xs, ys)] == g_lab for sx, sy, _ in V1_START_POSITIONS)
        best = (prims, occ, eroded)
        if ok:
            break
    return xs, ys, best


def generate_box_maze_episode(
    episode_id: int,
    out_dir: str = DEFAULT_OUT_DIR,
    max_height: float = 0.16,
    seed: int = None,
    worker_id: int = None,
    start_idx: int = None,
    pool_size: int = 0,
    phase: int = 1,
) -> dict:
    """Same signature and meta keys as perlin.generate_perlin_terrain_episode."""
    del max_height, pool_size                         # flat floor; generation is fast, no pool needed
    phase = int(max(1, min(MAX_CURRICULUM_PHASE, phase)))
    os.makedirs(out_dir, exist_ok=True)
    if worker_id is None:
        worker_id = int(os.environ.get("GZ_WORKER_ID", "0"))
    base_seed = seed if seed is not None else random.randint(1, 10_000_000) + worker_id * 100_003
    for old_ep in range(max(1, episode_id - 3), max(1, episode_id - 1)):
        p_old = os.path.join(out_dir, f"box_course_w{worker_id}_ep{old_ep}.sdf")
        if os.path.exists(p_old):
            try:
                os.remove(p_old)
            except OSError:
                pass
    sdf_path = os.path.join(out_dir, f"box_course_w{worker_id}_ep{episode_id}.sdf")

    if phase <= 2:
        xs, ys, (prims, occ, eroded) = _v1_layout(phase, base_seed, start_idx)
        rng = random.Random(base_seed + 7)
        s_i = int(start_idx) if start_idx is not None else rng.randrange(len(V1_START_POSITIONS))
        sx, sy, syaw = V1_START_POSITIONS[s_i]
        gx, gy = V1_GOAL_X, V1_GOAL_Y
        half_x, half_y = float(V1_ARENA_X_MAX), float(V1_ARENA_Y_MAX)
        nodes_list, adj_idx, sp_idx, g_i, verified, n_de = [], [], [], 0, [], 0
        map_kind = "v1 box runway"
    else:
        xs, ys, best = _maze_layout(phase, base_seed)
        occ, eroded, nodes_list, adj_idx, s_i, g_i, syaw, verified, n_de = best
        prims = bw.merge_boxes(occ, xs, ys, bw.WALL_HEIGHT_M, "maze")
        (sx, sy), (gx, gy) = nodes_list[s_i], nodes_list[g_i]
        sp_idx = _shortest_path_idx(adj_idx, nodes_list, s_i, g_i)
        half_x = half_y = float(ARENA_X_MAX)
        map_kind = "box maze"

    lab, _ = bw.components(eroded)
    s_lab, g_lab = lab[bw.cell_of(sx, sy, xs, ys)], lab[bw.cell_of(gx, gy, xs, ys)]
    geo = bw.geodesic_grid(eroded, xs, ys, (gx, gy))
    route = bw.descend(geo, xs, ys, (sx, sy))
    if phase <= 2:
        graph_path_m = float(geo[bw.cell_of(sx, sy, xs, ys)])
    else:
        graph_path_m = _graph_shortest_path_len(adj_idx, nodes_list, s_i, g_i)
    direct_d = math.hypot(gx - sx, gy - sy)
    all_prims = prims + bw.perimeter_walls(half_x, half_y)
    with open(sdf_path, "w", encoding="utf-8") as f:
        f.write(bw.course_sdf(all_prims, comment=f"{map_kind}, phase {phase}, seed {base_seed}"))

    return {
        "map_source": "boxmaze",
        "map_kind": map_kind,
        "obj_path": "",
        "sdf_path": sdf_path,
        "phase": phase,
        "arena_dims": (2.0 * half_x, 2.0 * half_y),
        "maze_dims": (6, 6) if phase >= 3 else (0, 0),
        "p_punch": PHASE_MAZE_CFG[phase]["p_punch"] if phase >= 3 else 1.0,
        "dead_end_prob": round(1.0 - PHASE_MAZE_CFG[phase]["p_punch"], 2) if phase >= 3 else 0.0,
        "has_dead_end": bool(n_de > 0),
        "num_dead_end_tunnels": int(n_de),
        "start_idx": int(s_i),
        "goal_idx": int(g_i),
        "start_x": float(sx),
        "start_y": float(sy),
        "start_yaw": float(syaw),
        "goal_x": float(gx),
        "goal_y": float(gy),
        "direct_dist_m": round(direct_d, 2),
        "graph_path_m": round(max(graph_path_m, direct_d) if math.isfinite(graph_path_m) else direct_d * 1.35, 2),
        "max_elevation_m": bw.WALL_HEIGHT_M,
        "floor_max_z": 0.0,
        "dead_end_ratio": 0.0,
        "num_vertices": 0,
        "num_triangles": 0,
        "num_boxes": len(all_prims),
        "path_xy": route,
        "nodes_xy": [[float(p[0]), float(p[1])] for p in nodes_list],
        "adj_idx": adj_idx,
        "shortest_path_idx": sp_idx,
        "num_verified_nodes": len(verified),
        "start_goal_connected": bool(s_lab > 0 and s_lab == g_lab),
        "geo_xs": xs.astype(np.float32),
        "geo_ys": ys.astype(np.float32),
        "geo_dist_grid": geo,
        "occupancy": occ,
        "prims": all_prims,
    }
