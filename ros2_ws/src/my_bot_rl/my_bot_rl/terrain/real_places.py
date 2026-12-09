"""
Maps of real places (MY_BOT_RL_MAP_SOURCE=real): 15-25 m crops of real buildings (indoor, from occupancy-grid
images) and real outdoor areas (from OpenStreetMap), converted offline by tools/native_maps/convert_osm.py and
tools/native_maps/convert_occupancy.py into maps/real/<name>.json (+ <name>.png preview).

A map file holds the primitives (boxes, cylinders), the occupancy grid, a roadmap of free space (nodes + links,
used like the maze graph for start/goal/yaw selection) and its source + licence. Every episode picks a map
(MY_BOT_RL_REAL_MAPS=name1,name2 to restrict), a start and a goal on the roadmap with the same phase rules as the
mazes (perlin._pick_maze_start_goal_yaw), and computes the geodesic distance grid to the goal.
"""

import hashlib
import json
import math
import os
import random

import numpy as np

from . import boxworld as bw
from .perlin import MAX_CURRICULUM_PHASE, _graph_shortest_path_len, _pick_maze_start_goal_yaw

DEFAULT_OUT_DIR = "/tmp/real_places_v1"
REAL_MAPS_ENV = "MY_BOT_RL_REAL_MAPS"
REAL_MAPS_DIR_ENV = "MY_BOT_RL_REAL_MAPS_DIR"
FORMAT_VERSION = 1
_CACHE = {}


def real_maps_dir() -> str:
    explicit = os.environ.get(REAL_MAPS_DIR_ENV)
    if explicit:
        return os.path.abspath(os.path.expanduser(explicit))
    candidates = []
    root = os.environ.get("MY_BOT_RL_ROOT")
    if root:
        candidates.append(os.path.join(os.path.expanduser(root), "ros2_ws", "src", "my_bot_rl", "maps", "real"))
    try:
        from ament_index_python.packages import get_package_share_directory
        candidates.append(os.path.join(get_package_share_directory("my_bot_rl"), "maps", "real"))
    except Exception:
        pass
    candidates.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "maps", "real"))
    for c in candidates:
        if os.path.isdir(c):
            return os.path.abspath(c)
    return os.path.abspath(candidates[0])


def list_real_maps(maps_dir: str = None) -> list:
    d = maps_dir or real_maps_dir()
    if not os.path.isdir(d):
        return []
    names = sorted(f[:-5] for f in os.listdir(d) if f.endswith(".json"))
    wanted = [n.strip() for n in os.environ.get(REAL_MAPS_ENV, "").split(",") if n.strip()]
    return [n for n in names if n in wanted] if wanted else names


def build_map_record(name, title, kind, prims, occ, xs, ys, source, license_, attribution, notes="",
                     extra=None, roadmap_spacing=1.5):
    """Everything a converter needs to save: free space, roadmap, a reachability check of a far start/goal pair."""
    res = float(xs[1] - xs[0])
    eroded = bw.eroded_free(occ, res)
    main = bw.largest_component(eroded)
    # nodes (episode starts and goals) need more room than the paths between them: see bw.NODE_CLEARANCE_M
    node_mask = main & bw.eroded_free(occ, res, bw.NODE_CLEARANCE_M)
    nodes, adj = bw.roadmap(main, xs, ys, roadmap_spacing, node_mask=node_mask)
    check = {"reachable": False}
    if len(nodes) >= 2:
        # the far pair: farthest node from node 0, then farthest from that (2 geodesic sweeps)
        a = nodes[0]
        geo_a = bw.geodesic_grid(main, xs, ys, a)
        far = max(range(len(nodes)), key=lambda i: geo_a[bw.cell_of(nodes[i][0], nodes[i][1], xs, ys)])
        geo_f = bw.geodesic_grid(main, xs, ys, nodes[far])
        far2 = max(range(len(nodes)), key=lambda i: geo_f[bw.cell_of(nodes[i][0], nodes[i][1], xs, ys)])
        s, g = nodes[far2], nodes[far]
        route = bw.descend(geo_f, xs, ys, s)
        reached = bw.cell_of(route[-1][0], route[-1][1], xs, ys) == bw.cell_of(g[0], g[1], xs, ys)
        check = {"start": list(s), "goal": list(g), "reachable": bool(reached),
                 "geodesic_m": round(float(geo_f[bw.cell_of(s[0], s[1], xs, ys)]), 2),
                 "straight_m": round(math.hypot(g[0] - s[0], g[1] - s[1]), 2), "route": route}
    rec = {
        "format": FORMAT_VERSION, "name": name, "title": title, "kind": kind,
        "source": source, "license": license_, "attribution": attribution, "notes": notes,
        "half_x": round(float(-xs[0] + 0.5 * res), 3), "half_y": round(float(-ys[0] + 0.5 * res), 3),
        "res": round(res, 4), "robot_radius_m": bw.ROBOT_RADIUS_M,
        "prims": prims, "occupancy": bw.pack_grid(occ),
        "free_fraction": round(float((~occ).mean()), 3),
        "robot_free_fraction": round(float(main.mean()), 3),
        "nodes_xy": [list(p) for p in nodes], "adj_idx": adj,
        "check": {k: v for k, v in check.items() if k != "route"},
    }
    if extra:
        rec.update(extra)
    return rec, eroded, main, check.get("route")


def write_map(rec, out_dir, occ, xs, ys, eroded=None, route=None):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{rec['name']}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rec, f, separators=(",", ":"))
    chk = rec["check"]
    title = (f"{rec['title']}\n{2 * rec['half_x']:.0f} m x {2 * rec['half_y']:.0f} m, "
             f"{len(rec['prims'])} primitives, check: {'reachable' if chk.get('reachable') else 'NOT reachable'}"
             + (f", geodesic {chk['geodesic_m']} m" if 'geodesic_m' in chk else ""))
    bw.save_preview(os.path.join(out_dir, f"{rec['name']}.png"), occ, xs, ys, rec["prims"], eroded=eroded,
                    start=chk.get("start"), goal=chk.get("goal"), route=route, nodes=rec["nodes_xy"],
                    adj=rec["adj_idx"], title=title, note=f"{rec['attribution']} ({rec['license']})")
    return path


def load_real_map(name_or_path: str) -> dict:
    path = name_or_path if name_or_path.endswith(".json") else os.path.join(real_maps_dir(), name_or_path + ".json")
    key = (os.path.abspath(path), os.path.getmtime(path))
    if key in _CACHE:
        return _CACHE[key]
    with open(path, "r", encoding="utf-8") as f:
        rec = json.load(f)
    xs, ys = bw.grid_axes(rec["half_x"], rec["half_y"], rec["res"])
    occ = bw.unpack_grid(rec["occupancy"])
    eroded = bw.eroded_free(occ, rec["res"])
    main = bw.largest_component(eroded)
    m = dict(rec, path=path, xs=xs, ys=ys, occ=occ, main=main)
    _CACHE[key] = m
    return m


def clearance_grid(m: dict) -> np.ndarray:
    """Distance (m) from each cell centre to the nearest solid cell, cached on the loaded map."""
    if "_clear" not in m:
        from scipy.ndimage import distance_transform_edt
        padded = np.pad(m["occ"], 1, constant_values=True)
        m["_clear"] = (distance_transform_edt(~padded)[1:-1, 1:-1] * m["res"] - 0.5 * m["res"]).astype(np.float32)
    return m["_clear"]


def _turnable_start_yaw(m, sx, sy, syaw, route, rng):
    """
    The maze rules start 35-50% of phase 4+ episodes facing away from the goal. In a maze the start chamber leaves
    room for the 3-point turn that needs, but real-map nodes only guarantee bw.NODE_CLEARANCE_M (0.32 m): the robot
    (turning radius ~0.39 m) then faces a wall with no way to turn round. Where the start has less than
    TURN_ROOM_M of clearance, face along the route instead (with some jitter), so every start can be driven out of.
    """
    TURN_ROOM_M = 0.60
    if not route or len(route) < 2:
        return syaw
    clear = clearance_grid(m)[bw.cell_of(sx, sy, m["xs"], m["ys"])]
    if clear >= TURN_ROOM_M:
        return syaw
    ahead = route[-1]
    for p in route[1:]:                                  # first route point ~1 m away gives the way out
        if math.hypot(p[0] - sx, p[1] - sy) >= 1.0:
            ahead = p
            break
    route_yaw = math.atan2(ahead[1] - sy, ahead[0] - sx)
    off = (syaw - route_yaw + math.pi) % (2.0 * math.pi) - math.pi
    if abs(off) <= math.radians(60.0):
        return syaw
    return route_yaw + rng.uniform(-0.35, 0.35)


def generate_real_place_episode(
    episode_id: int,
    out_dir: str = DEFAULT_OUT_DIR,
    max_height: float = 0.16,
    seed: int = None,
    worker_id: int = None,
    start_idx: int = None,
    pool_size: int = 0,
    phase: int = 1,
    map_name: str = None,
) -> dict:
    """Same signature and meta keys as perlin.generate_perlin_terrain_episode (plus map_name)."""
    del max_height, pool_size, start_idx
    os.makedirs(out_dir, exist_ok=True)
    if worker_id is None:
        worker_id = int(os.environ.get("GZ_WORKER_ID", "0"))
    base_seed = seed if seed is not None else random.randint(1, 10_000_000) + worker_id * 100_003
    rng = random.Random(base_seed)
    names = list_real_maps()
    if map_name is None:
        if not names:
            raise FileNotFoundError(f"no real maps in {real_maps_dir()} (see tools/native_maps/README)")
        map_name = rng.choice(names)
    m = load_real_map(map_name)
    xs, ys, main = m["xs"], m["ys"], m["main"]
    nodes, adj = [tuple(p) for p in m["nodes_xy"]], m["adj_idx"]
    pick_phase = int(max(3, min(MAX_CURRICULUM_PHASE, phase)))      # maze rules; phases 1-2 behave like 3
    s_i, g_i, syaw = _pick_maze_start_goal_yaw(nodes, adj, pick_phase, rng)
    (sx, sy), (gx, gy) = nodes[s_i], nodes[g_i]
    geo = bw.geodesic_grid(main, xs, ys, (gx, gy))
    route = bw.descend(geo, xs, ys, (sx, sy))
    syaw = _turnable_start_yaw(m, sx, sy, syaw, route, rng)
    geo_start = float(geo[bw.cell_of(sx, sy, xs, ys)])
    g_path = _graph_shortest_path_len(adj, nodes, s_i, g_i)
    path_m = geo_start if math.isfinite(geo_start) else g_path

    if "_sdf_text" not in m:                       # once per loaded map; the name carries a content hash, so a
        prims = m["prims"] + bw.perimeter_walls(m["half_x"], m["half_y"])        # changed map or SDF writer
        m["_sdf_text"] = bw.course_sdf(prims, comment=f"{m['title']} | {m['attribution']} ({m['license']})")
        m["_sdf_tag"] = hashlib.sha1(m["_sdf_text"].encode("utf-8")).hexdigest()[:10]   # never reuses a stale file
    sdf_path = os.path.join(out_dir, f"real_{m['name']}_{m['_sdf_tag']}.sdf")
    if not os.path.exists(sdf_path):
        tmp = f"{sdf_path}.{os.getpid()}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(m["_sdf_text"])
        os.replace(tmp, sdf_path)
    n_de = sum(1 for a in adj if len(a) == 1)
    direct_d = math.hypot(gx - sx, gy - sy)
    return {
        "map_source": "real",
        "map_kind": f"real place '{m['name']}' ({m['kind']})",
        "map_name": m["name"],
        "map_title": m["title"],
        "attribution": m["attribution"],
        "license": m["license"],
        "obj_path": "",
        "sdf_path": sdf_path,
        "phase": int(phase),
        "arena_dims": (2.0 * m["half_x"], 2.0 * m["half_y"]),
        "maze_dims": (0, 0),
        "p_punch": 1.0,
        "dead_end_prob": 0.0,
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
        # geodesic on 0.1 m cells can come out a few cm under the exact straight line: never report less
        "graph_path_m": round(max(path_m, direct_d) if math.isfinite(path_m) else direct_d * 1.35, 2),
        "max_elevation_m": max([p["h"] for p in m["prims"]] + [bw.PERIMETER_HEIGHT_M]),
        "floor_max_z": 0.0,
        "dead_end_ratio": 0.0,
        "num_vertices": 0,
        "num_triangles": 0,
        "num_boxes": len(m["prims"]) + 4,
        "path_xy": route,
        "nodes_xy": [[float(p[0]), float(p[1])] for p in nodes],
        "adj_idx": adj,
        "shortest_path_idx": [],
        "num_verified_nodes": len(nodes),
        "start_goal_connected": bool(main[bw.cell_of(sx, sy, xs, ys)] and main[bw.cell_of(gx, gy, xs, ys)]),
        "geo_xs": xs.astype(np.float32),
        "geo_ys": ys.astype(np.float32),
        "geo_dist_grid": geo,
        "occupancy": m["occ"],
        "prims": m["prims"],
    }
