#!/usr/bin/env python3
"""
Occupancy-grid image of a real building -> Gazebo-native map (boxes + occupancy grid + roadmap), indoor.

    source environment/activate_rl.sh
    # a ROS map_server / slam_toolbox / nav2 map_saver map (YAML with image, resolution, origin, negate, thresholds):
    python3 tools/native_maps/convert_occupancy.py --yaml ~/maps/lab.yaml --name our_lab --center 12.0 8.5 --size 20
    # let the tool pick the N most interesting crops (rooms + corridors, connected floor):
    python3 tools/native_maps/convert_occupancy.py --yaml ~/maps/lab.yaml --name our_lab --auto 3
    # an image without YAML (give --res; origin = lower-left corner):
    python3 tools/native_maps/convert_occupancy.py --image plan.png --res 0.05 --name plan --auto 1
    # the bundled example (Willow Garage office, see PRESETS; fetch the image first, see docs/NATIVE_MAPS.md):
    python3 tools/native_maps/convert_occupancy.py --preset willow_garage

Pixel classes (map_server "trinary" rules): p = (255 - v) / 255, or v / 255 with negate: 1.
p > occupied_thresh -> wall, p < free_thresh -> floor, anything in between (unknown / grey) -> wall too:
unexplored space is closed, so a crop never opens into the void.
Conversion: crop a size x size m square around a centre given in map metres (snapped to the pixel grid),
resample to 0.10 m (a cell is wall if any pixel in it is wall or unknown), fill gaps narrower than 0.4 m between
walls (--close; the robot needs 0.48 m, so no route is lost and clutter becomes fewer boxes), drop wall specks
smaller than --min-blob cells (scan noise) unless they touch the crop edge, close floor pockets smaller than
--min-hole cells, optionally snap the walls to a coarser grid where no robot floor is lost (--wall-cell 0.2:
about half the boxes, faster physics), then merge the wall cells into as few axis-aligned boxes as possible
(greedy rectangles, the better of the two scan directions), 2.0 m high.
Output: ros2_ws/src/my_bot_rl/maps/real/<name>.json + <name>.png (same format as convert_osm.py).
"""

import argparse
import hashlib
import math
import os
import sys

import numpy as np
from scipy import ndimage

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO, "ros2_ws", "src", "my_bot_rl"))

from my_bot_rl.terrain import boxworld as bw                                  # noqa: E402
from my_bot_rl.terrain.real_places import build_map_record, write_map        # noqa: E402

OUT_DIR = os.path.join(REPO, "ros2_ws", "src", "my_bot_rl", "maps", "real")
DATA_DIR = os.path.expanduser(os.environ.get("MY_BOT_RL_MAP_DATA", "~/native_maps_data"))
WALL_H = 2.0

PRESETS = {
    # Willow Garage office building (68 Willow Road, Menlo Park), laser map shipped with ROS Stage as a 0.1 m/px
    # bitmap (54.0 x 58.7 m = 540 x 587 px, see willow-erratic.world). Black = wall, white = floor, grey = unknown.
    "willow_garage": dict(
        image="stage_ros_willow/willow-full.pgm", res=0.10, origin=[0.0, 0.0, 0.0], negate=0,
        occupied_thresh=0.65, free_thresh=0.10, size=20.0, auto=2, wall_cell=0.2,
        title="Willow Garage office building (Menlo Park, CA), indoor",
        license="BSD (ros-simulation/stage_ros)",
        attribution="Willow Garage office map from ros-simulation/stage_ros (BSD)",
        url="https://raw.githubusercontent.com/ros-simulation/stage_ros/lunar-devel/world/willow-full.pgm"),
}


# ------------------------------------------------------------------------------------------------ input
def read_yaml(path):
    try:
        import yaml
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    except ImportError:                                   # map_server YAML is flat "key: value"
        out = {}
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.split("#", 1)[0].strip()
                if ":" not in line:
                    continue
                k, v = (t.strip() for t in line.split(":", 1))
                if v.startswith("["):
                    out[k] = [float(t) for t in v.strip("[]").split(",") if t.strip()]
                else:
                    try:
                        out[k] = float(v)
                    except ValueError:
                        out[k] = v
        return out


def load_solid(image, negate, occupied_thresh, free_thresh):
    """Image -> boolean grid indexed [ix, iy] (iy upwards): True = wall or unknown."""
    from PIL import Image
    img = np.asarray(Image.open(image).convert("L"), dtype=np.float32)
    p = img / 255.0 if negate else (255.0 - img) / 255.0
    free = p < free_thresh
    wall = p > occupied_thresh
    solid = ~free                                          # wall + unknown
    stats = {"pixels": int(img.size), "wall_px": int(wall.sum()), "free_px": int(free.sum()),
             "unknown_px": int((~free & ~wall).sum())}
    return solid[::-1, :].T.copy(), stats                 # image row 0 is the top (max y)


def crop_resample(solid, res_img, origin, cx, cy, size, res_out=bw.DEFAULT_RES_M):
    """size x size crop centred at (cx, cy) map metres, resampled to res_out. Outside the image = solid."""
    h = 0.5 * size
    xs, ys = bw.grid_axes(h, h, res_out)
    nx, ny = len(xs), len(ys)
    W, H = solid.shape
    if res_img <= res_out + 1e-9:
        # every pixel votes into the cell holding its centre: any solid pixel -> solid cell
        px = origin[0] + (np.arange(W) + 0.5) * res_img - cx
        py = origin[1] + (np.arange(H) + 0.5) * res_img - cy
        ix = np.floor((px + h) / (2 * h / nx) + 1e-9).astype(int)
        iy = np.floor((py + h) / (2 * h / ny) + 1e-9).astype(int)
        mx, my = (ix >= 0) & (ix < nx), (iy >= 0) & (iy < ny)
        if not mx.any() or not my.any():
            return np.ones((nx, ny), bool), xs, ys
        IX, IY = np.meshgrid(ix[mx], iy[my], indexing="ij")
        any_solid = np.zeros((nx, ny), bool)
        any_px = np.zeros((nx, ny), bool)
        np.logical_or.at(any_solid, (IX.ravel(), IY.ravel()), solid[np.ix_(mx, my)].ravel())
        any_px[IX.ravel(), IY.ravel()] = True
        return any_solid | ~any_px, xs, ys
    X, Y = np.meshgrid(xs + cx, ys + cy, indexing="ij")    # coarser image: the pixel under each cell centre
    ix = np.floor((X - origin[0]) / res_img).astype(int)
    iy = np.floor((Y - origin[1]) / res_img).astype(int)
    inside = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
    out = np.ones((nx, ny), bool)
    out[inside] = solid[ix[inside], iy[inside]]
    return out, xs, ys


def clean(occ, min_blob, min_hole, close_m=0.0, res=bw.DEFAULT_RES_M):
    """Drop isolated wall specks (scan noise, not touching the crop edge), close gaps narrower than 2*close_m between
    walls (the robot cannot pass < 0.48 m anyway; fewer boxes) and close tiny floor pockets."""
    occ = occ.copy()
    k = int(round(close_m / res))
    if k > 0:
        yy, xx = np.mgrid[-k:k + 1, -k:k + 1]
        disk = (xx * xx + yy * yy) <= k * k
        padded = np.pad(occ, k + 1, mode="edge")
        occ = ndimage.binary_closing(padded, structure=disk)[k + 1:-k - 1, k + 1:-k - 1] | occ
    lab, n = ndimage.label(occ, structure=np.ones((3, 3), int))
    if n:
        sizes = np.bincount(lab.ravel())
        edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
        small = sizes < min_blob
        small[0] = False
        small[edge] = False
        occ &= ~small[lab]
    lab, n = ndimage.label(~occ)
    if n:
        sizes = np.bincount(lab.ravel())
        small = sizes < min_hole
        small[0] = False
        occ |= small[lab]
    return occ


def merge_best(occ, xs, ys):
    """Greedy rectangle merge along y-then-x and along x-then-y; keep the one with fewer boxes."""
    a = bw.merge_boxes(occ, xs, ys, WALL_H, "indoor_wall")
    b = [dict(p, x=p["y"], y=p["x"], sx=p["sy"], sy=p["sx"])
         for p in bw.merge_boxes(occ.T, ys, xs, WALL_H, "indoor_wall")]
    return a if len(a) <= len(b) else b


def coarse_walls(occ, xs, ys, factor, res=bw.DEFAULT_RES_M, min_lost_m2=0.4):
    """Snap walls to a grid `factor` times coarser where that loses no robot floor: the jagged edges of a laser map
    then merge into far fewer boxes, which makes the physics faster (Willow: ~870 -> ~400 boxes at 0.2 m).
    A coarse cell is wall when at least half of its fine cells are (a 1-cell-thick straight wall survives; "any"
    would grow every wall and close doors). Where snapping would cut off floor the robot could reach before (a
    narrow door or corridor), the original fine walls are kept around it. Returns the boxes and the fine grid that
    matches them exactly, so the roadmap, node clearance and geodesic distances use the walls the robot meets."""
    if factor <= 1:
        return merge_best(occ, xs, ys), occ
    nx, ny = occ.shape
    px, py = (-nx) % factor, (-ny) % factor
    padded = np.pad(occ, ((0, px), (0, py)), mode="edge")
    count = padded.reshape(padded.shape[0] // factor, factor, padded.shape[1] // factor, factor).sum(axis=(1, 3))
    c = count >= max(1, (factor * factor + 1) // 2)
    c[0, :] |= count[0, :] > 0                       # keep the crop edge closed
    c[-1, :] |= count[-1, :] > 0
    c[:, 0] |= count[:, 0] > 0
    c[:, -1] |= count[:, -1] > 0
    snapped = np.repeat(np.repeat(c, factor, axis=0), factor, axis=1)[:nx, :ny]

    reach0 = bw.largest_component(bw.eroded_free(occ, res))
    keep_fine = np.zeros_like(occ)
    grow = int(math.ceil((bw.ROBOT_RADIUS_M + 0.3) / res))
    disk = np.add.outer(np.arange(-grow, grow + 1) ** 2, np.arange(-grow, grow + 1) ** 2) <= grow * grow
    mixed = snapped
    for _ in range(6):
        lost = reach0 & ~bw.largest_component(bw.eroded_free(mixed, res))
        lab, n = ndimage.label(lost, structure=np.ones((3, 3), int))
        if n == 0:
            break
        sizes = np.bincount(lab.ravel())
        sizes[0] = 0
        lost = (sizes >= int(min_lost_m2 / (res * res)))[lab]    # a room or corridor, not a sliver along a wall
        if not lost.any():
            break
        keep_fine |= ndimage.binary_dilation(lost, structure=disk)
        # widen to whole coarse cells so the snapped part stays aligned to the coarse grid
        kc = np.pad(keep_fine, ((0, px), (0, py))).reshape(c.shape[0], factor, c.shape[1], factor).any(axis=(1, 3))
        keep_fine = np.repeat(np.repeat(kc, factor, axis=0), factor, axis=1)[:nx, :ny]
        mixed = np.where(keep_fine, occ, snapped)
    return merge_best(mixed, xs, ys), mixed


# ------------------------------------------------------------------------------------------------ crop search
def crop_score(occ, res):
    """Cheap 'interesting indoor crop' score: connected robot floor (not too open, not too closed), lots of it near
    walls (rooms, doors, corridors), spanning most of the crop."""
    er = bw.eroded_free(occ, res)
    main = bw.largest_component(er)
    f = float(main.mean())
    if f < 0.12 or main.sum() == 0:
        return 0.0, f
    d = ndimage.distance_transform_edt(~occ) * res
    near = float(((d < 1.0 + bw.ROBOT_RADIUS_M) & main).sum() / main.sum())
    idx = np.argwhere(main)
    span = float((idx.max(0) - idx.min(0)).min() + 1) / occ.shape[0]
    score = f * near * min(1.0, span / 0.8) * (1.0 if 0.22 <= f <= 0.65 else 0.5)
    return score, f


def auto_centres(solid, res_img, origin, size, n, step=2.0):
    W, H = solid.shape
    x0, x1 = origin[0] + 0.5 * size, origin[0] + W * res_img - 0.5 * size
    y0, y1 = origin[1] + 0.5 * size, origin[1] + H * res_img - 0.5 * size
    cands = []
    for cx in np.arange(x0, x1 + 1e-6, step):
        for cy in np.arange(y0, y1 + 1e-6, step):
            occ, _, _ = crop_resample(solid, res_img, origin, cx, cy, size)
            s, f = crop_score(occ, bw.DEFAULT_RES_M)
            if s > 0:
                cands.append((s, f, float(cx), float(cy)))
    cands.sort(reverse=True)
    picked = []
    for s, f, cx, cy in cands:
        if all(math.hypot(cx - px, cy - py) >= 0.8 * size for _, _, px, py in picked):
            picked.append((s, f, cx, cy))
        if len(picked) >= n:
            break
    return picked, len(cands)


# ------------------------------------------------------------------------------------------------ convert
def convert(name, title, image, res_img, origin, negate, occ_t, free_t, cx, cy, size, license_, attribution,
            url="", min_blob=6, min_hole=30, close_m=0.2, solid=None, img_stats=None, wall_cell=0.1):
    if solid is None:
        solid, img_stats = load_solid(image, negate, occ_t, free_t)
    # snap the centre so that output cells line up with image pixels
    cx = origin[0] + round((cx - origin[0]) / res_img) * res_img
    cy = origin[1] + round((cy - origin[1]) / res_img) * res_img
    occ, xs, ys = crop_resample(solid, res_img, origin, cx, cy, size)
    occ = clean(occ, min_blob, min_hole, close_m)
    prims, occ = coarse_walls(occ, xs, ys, max(1, int(round(wall_cell / bw.DEFAULT_RES_M))))
    with open(image, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()[:16]
    source = (f"occupancy-grid image {os.path.basename(image)} (sha256 {sha}..., {res_img:g} m/px)"
              + (f" from {url}" if url else "") + f", crop centre ({cx:.2f}, {cy:.2f}) m in map frame, {size:.0f} m square")
    rec, eroded, main, route = build_map_record(
        name, title, "indoor", prims, occ, xs, ys, source, license_, attribution,
        notes="Unknown (grey) map pixels and the crop edges are walls; walls are 2.0 m boxes.",
        extra={"image_center_m": [round(cx, 3), round(cy, 3)], "size_m": size, "image_res_m": res_img,
               "image_stats": img_stats or {}})
    path = write_map(rec, OUT_DIR, occ, xs, ys, eroded=main, route=route)
    chk = rec["check"]
    print(f"  wrote {path}: {len(prims)} boxes, free {rec['free_fraction']:.0%}, robot-free "
          f"{rec['robot_free_fraction']:.0%}, {len(rec['nodes_xy'])} roadmap nodes, check {chk}")
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", choices=sorted(PRESETS))
    ap.add_argument("--yaml", help="map_server YAML (image, resolution, origin, negate, occupied/free_thresh)")
    ap.add_argument("--image", help="image (PGM/PNG) if there is no YAML; needs --res")
    ap.add_argument("--res", type=float, help="metres per pixel (without YAML)")
    ap.add_argument("--origin", type=float, nargs=2, help="map frame position of the lower-left corner (m)")
    ap.add_argument("--negate", type=int, choices=(0, 1))
    ap.add_argument("--occupied-thresh", type=float)
    ap.add_argument("--free-thresh", type=float)
    ap.add_argument("--name")
    ap.add_argument("--title", default="")
    ap.add_argument("--license", default="")
    ap.add_argument("--attribution", default="")
    ap.add_argument("--center", type=float, nargs=2, help="crop centre in map metres")
    ap.add_argument("--size", type=float, help="crop side in metres (15-25)")
    ap.add_argument("--auto", type=int, help="pick this many non-overlapping crops automatically")
    ap.add_argument("--min-blob", type=int, default=6, help="drop wall specks smaller than this many 0.1 m cells")
    ap.add_argument("--min-hole", type=int, default=30, help="close floor pockets smaller than this many cells")
    ap.add_argument("--close", type=float, default=0.2,
                    help="fill gaps narrower than 2x this (m) between walls; the robot needs 0.48 m (0 = off)")
    ap.add_argument("--wall-cell", type=float, default=None,
                    help="snap walls to this grid (m) where no robot floor is lost; 0.2 about halves the boxes "
                         "of a jagged laser map (faster physics). Default: the preset's value, else 0.1 (off)")
    a = ap.parse_args()

    p = dict(PRESETS.get(a.preset, {}))
    if p.get("image") and not os.path.isabs(p["image"]):
        p["image"] = os.path.join(DATA_DIR, p["image"])
    if a.yaml:
        y = read_yaml(a.yaml)
        img = y["image"] if os.path.isabs(y["image"]) else os.path.join(os.path.dirname(os.path.abspath(a.yaml)),
                                                                        y["image"])
        p.update(image=img, res=float(y["resolution"]), origin=list(y.get("origin", [0, 0, 0])),
                 negate=int(y.get("negate", 0)), occupied_thresh=float(y.get("occupied_thresh", 0.65)),
                 free_thresh=float(y.get("free_thresh", 0.196)))
        if len(p["origin"]) > 2 and abs(p["origin"][2]) > 1e-6:
            print("  note: the map origin has a yaw; the crop is taken in the image axes")
    for key, val in (("image", a.image), ("res", a.res), ("negate", a.negate), ("occupied_thresh", a.occupied_thresh),
                     ("free_thresh", a.free_thresh), ("size", a.size), ("auto", a.auto), ("title", a.title or None),
                     ("license", a.license or None), ("attribution", a.attribution or None)):
        if val is not None:
            p[key] = val
    if a.origin:
        p["origin"] = list(a.origin)
    name = a.name or a.preset
    if not name or not p.get("image") or not p.get("res"):
        ap.error("give --preset, or --name with --yaml (or --image and --res)")
    if not os.path.exists(p["image"]):
        sys.exit(f"image not found: {p['image']}" + (f"\nfetch it first: {p['url']}" if p.get("url") else ""))
    size = float(p.get("size", 20.0))
    if not 15.0 <= size <= 25.0:
        print("  note: the plan asks for 15-25 m crops")
    origin = [float(v) for v in p.get("origin", [0.0, 0.0])[:2]]
    negate, occ_t, free_t = int(p.get("negate", 0)), float(p.get("occupied_thresh", 0.65)), float(p.get("free_thresh", 0.196))
    solid, stats = load_solid(p["image"], negate, occ_t, free_t)
    print(f"== {name}: {p['image']} ({solid.shape[0]} x {solid.shape[1]} px, {p['res']:g} m/px, "
          f"{solid.shape[0] * p['res']:.1f} x {solid.shape[1] * p['res']:.1f} m), pixels {stats}")
    common = dict(title=p.get("title") or name, image=p["image"], res_img=float(p["res"]), origin=origin, negate=negate,
                  occ_t=occ_t, free_t=free_t, size=size, license_=p.get("license") or "see source",
                  attribution=p.get("attribution") or os.path.basename(p["image"]), url=p.get("url", ""),
                  min_blob=a.min_blob, min_hole=a.min_hole, close_m=a.close, solid=solid, img_stats=stats,
                  wall_cell=float(a.wall_cell if a.wall_cell is not None else p.get("wall_cell", 0.1)))
    if a.center:
        convert(name, cx=a.center[0], cy=a.center[1], **common)
        return
    n = int(p.get("auto") or 1)
    picked, total = auto_centres(solid, float(p["res"]), origin, size, n)
    print(f"  auto: {total} candidate crops scored, picked {len(picked)}")
    for k, (s, f, cx, cy) in enumerate(picked):
        sub = name if n == 1 else f"{name}_{chr(ord('a') + k)}"
        print(f"  crop {sub}: centre ({cx:.1f}, {cy:.1f}) m, score {s:.3f}, robot floor {f:.0%}")
        title = common["title"] + ("" if n == 1 else f", part {chr(ord('A') + k)}")
        convert(sub, cx=cx, cy=cy, **dict(common, title=title))


if __name__ == "__main__":
    main()
