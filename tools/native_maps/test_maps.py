#!/usr/bin/env python3
"""
Offline checks for the Gazebo-native maps (no Gazebo needed, a few seconds):

    source environment/activate_rl.sh
    python3 tools/native_maps/test_maps.py                      # box mazes (phases 1-8) + every real map
    python3 tools/native_maps/test_maps.py --previews docs/native_maps   # also write one preview PNG per phase

For every generated episode it checks:
  * the meta dict has every key the Perlin generator returns for the same phase (nav_env compatibility);
  * start and goal are in the same robot-width free component, and the steepest-descent path on the geodesic
    grid really ends at the goal; the grid is finite everywhere;
  * the SDF is one static course_obstacles model whose collisions are only <box>/<cylinder> (no <mesh>);
  * start and goal cells are free with robot clearance;
  * exact geometry (no grid): the robot's 0.39 x 0.34 m footprint, turned to any of 16 yaws, keeps at least
    MIN_GAP_M off every primitive (perimeter walls included) at the start, the goal and, for real maps, at every
    roadmap node (every possible start/goal).
"""

import argparse
import math
import os
import sys
import time
import xml.etree.ElementTree as ET

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO, "ros2_ws", "src", "my_bot_rl"))       # test the working tree, not install/
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from my_bot_rl.terrain import boxworld as bw                                 # noqa: E402
from my_bot_rl.terrain.box_maze import generate_box_maze_episode            # noqa: E402
from my_bot_rl.terrain.perlin import generate_perlin_terrain_episode        # noqa: E402
from my_bot_rl.terrain.real_places import generate_real_place_episode, list_real_maps  # noqa: E402
from wall_test import BoxGeom, footprint                                     # noqa: E402

FAILS = []
MIN_GAP_M = 0.02
YAWS = np.arange(16) * (math.pi / 8)


def check(cond, msg):
    if not cond:
        FAILS.append(msg)
        print("   FAIL:", msg)
    return cond


def footprint_gap(geom, x, y):
    """Exact smallest gap (m) between the robot footprint at (x, y), over 16 yaws, and the primitives
    (< 0: the robot would start inside a wall)."""
    fx, fy = footprint(np.full(len(YAWS), x), np.full(len(YAWS), y), YAWS)
    return -float(geom.subset(x, y, 1.0).depth(fx, fy).max())


def check_gaps(meta, tag, points):
    hx, hy = 0.5 * meta["arena_dims"][0], 0.5 * meta["arena_dims"][1]
    geom = BoxGeom(meta["prims"] + bw.perimeter_walls(hx, hy))
    gaps = [(footprint_gap(geom, x, y), name, x, y) for name, x, y in points]
    bad = [g for g in gaps if g[0] < MIN_GAP_M]
    check(not bad, f"{tag}: footprint closer than {MIN_GAP_M} m to a wall at {len(bad)}/{len(gaps)} points, "
                   f"e.g. " + ", ".join(f"{n} ({x:+.2f},{y:+.2f}) gap {g:+.3f} m" for g, n, x, y in sorted(bad)[:3]))
    return min(g[0] for g in gaps)


def check_sdf(path):
    root = ET.parse(path).getroot()
    models = root.findall("model")
    check(len(models) == 1 and models[0].get("name") == "course_obstacles", f"{path}: model name")
    check(models[0].findtext("static") == "true", f"{path}: not static")
    shapes = [g[0].tag for g in root.iter("geometry") if len(g)]
    check(set(shapes) <= {"box", "cylinder"}, f"{path}: shapes {set(shapes)}")
    check(not list(root.iter("mesh")), f"{path}: has a mesh")
    return len([c for c in root.iter("collision")])


def check_meta(meta, ref_keys, tag):
    missing = sorted(set(ref_keys) - set(meta))
    check(not missing, f"{tag}: meta keys missing vs Perlin: {missing}")
    xs, ys, geo, occ = meta["geo_xs"], meta["geo_ys"], meta["geo_dist_grid"], meta["occupancy"]
    check(geo.shape == (len(xs), len(ys)), f"{tag}: geo grid shape")
    check(bool(np.isfinite(geo).all()), f"{tag}: geo grid not finite")
    check(meta["start_goal_connected"], f"{tag}: start/goal not connected")
    res = float(xs[1] - xs[0])
    er = bw.eroded_free(occ, res)
    for name, (x, y) in (("start", (meta["start_x"], meta["start_y"])), ("goal", (meta["goal_x"], meta["goal_y"]))):
        check(bool(er[bw.cell_of(x, y, xs, ys)]), f"{tag}: {name} cell has no robot clearance")
    end = meta["path_xy"][-1]
    check(math.hypot(end[0] - meta["goal_x"], end[1] - meta["goal_y"]) <= 1.5 * res,
          f"{tag}: geodesic path stops {math.hypot(end[0] - meta['goal_x'], end[1] - meta['goal_y']):.2f} m "
          "from the goal")
    check(meta["graph_path_m"] >= meta["direct_dist_m"] - 0.05, f"{tag}: path shorter than straight line")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=12, help="episodes per phase / per real map")
    ap.add_argument("--previews", default="", help="folder for one preview PNG per box-maze phase")
    ap.add_argument("--out", default="/tmp/native_maps_test")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.previews:
        os.makedirs(args.previews, exist_ok=True)

    print("== reference: Perlin meta keys (phase 1 and phase 3, one episode each)")
    ref = {}
    for ph in (1, 3):
        t0 = time.time()
        m = generate_perlin_terrain_episode(episode_id=1, out_dir=os.path.join(args.out, "perlin"), seed=11,
                                            worker_id=99, phase=ph)
        ref[ph] = set(m)
        print(f"   phase {ph}: {len(m)} keys, {m['num_triangles']:,} triangles, {time.time() - t0:.1f} s")

    print("== box mazes")
    for ph in range(1, 9):
        times, boxes, paths, gaps = [], [], [], []
        for s in range(args.seeds):
            t0 = time.time()
            meta = generate_box_maze_episode(episode_id=s + 1, out_dir=os.path.join(args.out, "box"),
                                             seed=1000 * ph + s, worker_id=99, phase=ph)
            times.append(time.time() - t0)
            tag = f"boxmaze p{ph} seed {1000 * ph + s}"
            check_meta(meta, ref[1 if ph <= 2 else 3], tag)
            gaps.append(check_gaps(meta, tag, [("start", meta["start_x"], meta["start_y"]),
                                               ("goal", meta["goal_x"], meta["goal_y"])]))
            n_col = check_sdf(meta["sdf_path"])
            check(n_col == meta["num_boxes"], f"{tag}: {n_col} collisions vs num_boxes {meta['num_boxes']}")
            boxes.append(meta["num_boxes"])
            paths.append(meta["graph_path_m"])
            if s == 0 and args.previews:
                bw.save_preview(os.path.join(args.previews, f"boxmaze_phase{ph}.png"), meta["occupancy"],
                                meta["geo_xs"], meta["geo_ys"], meta["prims"],
                                eroded=bw.eroded_free(meta["occupancy"], float(meta["geo_xs"][1] - meta["geo_xs"][0])),
                                start=(meta["start_x"], meta["start_y"], meta["start_yaw"]),
                                goal=(meta["goal_x"], meta["goal_y"]), route=meta["path_xy"],
                                nodes=meta["nodes_xy"] or None, adj=meta["adj_idx"] or None,
                                title=f"box maze, phase {ph} (seed {1000 * ph}): {meta['num_boxes']} boxes, "
                                      f"start->goal path {meta['graph_path_m']:.1f} m")
        print(f"   phase {ph}: {args.seeds} mazes checked | boxes {min(boxes)}-{max(boxes)} | "
              f"path {min(paths):.1f}-{max(paths):.1f} m | start/goal footprint gap >= {100 * min(gaps):.1f} cm | "
              f"gen {1000 * np.median(times):.0f} ms median, {1000 * max(times):.0f} ms max")

    print("== real maps")
    names = list_real_maps()
    if not names:
        print("   (none found)")
    for name in names:
        times, paths = [], []
        for s in range(args.seeds):
            ph = 3 + s % 6
            t0 = time.time()
            meta = generate_real_place_episode(episode_id=s + 1, out_dir=os.path.join(args.out, "real"),
                                               seed=500 + s, worker_id=99, phase=ph, map_name=name)
            times.append(time.time() - t0)
            check_meta(meta, ref[3], f"real {name} seed {500 + s}")
            check_sdf(meta["sdf_path"])
            paths.append(meta["graph_path_m"])
        # every roadmap node is a possible start and goal: check them all once (exact footprint vs primitives)
        gap = check_gaps(meta, f"real {name} roadmap", [(f"node {i}", x, y) for i, (x, y) in
                                                         enumerate(meta["nodes_xy"])])
        print(f"   {name}: {args.seeds} episodes | path {min(paths):.1f}-{max(paths):.1f} m | "
              f"{meta['num_boxes']} primitives | {len(meta['nodes_xy'])} nodes, footprint gap >= {100 * gap:.1f} cm | "
              f"{1000 * np.median(times):.0f} ms median per episode")

    print("== RESULT:", "ALL CHECKS PASSED" if not FAILS else f"{len(FAILS)} FAILURES")
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(main())
