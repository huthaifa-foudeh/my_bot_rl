"""
Gazebo-native maps built only from <box> and <cylinder> primitives (branch native-maps).

Why: the Perlin maps use one marching-cubes mesh (~140k triangles in phase 8, some of them degenerate) as the
<collision> of the whole course. A triangle soup has no inside: once a wheel slips past a face, the robot can end
up inside the rock. Boxes and cylinders are closed primitives with exact contact normals.

Shared helpers for box_maze.py (procedural mazes) and real_places.py (maps of real places):
  * a 2D occupancy grid occ[ix, iy] (True = solid) on cell centres xs[ix], ys[iy], with the same [ix, iy]
    indexing as perlin.py's geo_dist_grid, so nav_env._get_geo_dist() works unchanged;
  * rasterisers for oriented boxes, cylinders, polygons and thick polylines;
  * a greedy merge of solid cells into few axis-aligned boxes;
  * robot-radius erosion, connected components and a roadmap of free space;
  * the 2-pass geodesic distance grid (same idea as perlin._compute_geodesic_dist_grid);
  * the course_obstacles SDF writer and a preview PNG.

A primitive is a dict:
  {"type": "box", "x", "y", "yaw", "sx", "sy", "h", "kind"}   (sx along the box's own x axis, rotated by yaw)
  {"type": "cyl", "x", "y", "r", "h", "kind"}
"""

import base64
import math

import numpy as np

ROBOT_RADIUS_M = 0.24          # robot-width clearance: same erosion radius as perlin._compute_eroded_traversable
NODE_CLEARANCE_M = 0.32        # roadmap nodes = episode starts/goals: the footprint corner is 0.26 m from the centre
                               # (0.39 x 0.34 m) and grid distances can be ~2 cm optimistic, so 0.32 m keeps a robot
                               # placed at a node >= 4 cm off every wall, whatever its yaw
WALL_HEIGHT_M = 1.0
PERIMETER_HEIGHT_M = 0.9       # same as the Perlin arena's perimeter walls
DEFAULT_RES_M = 0.10

MATERIALS = {                  # kind -> (ambient, diffuse)
    "maze": ("0.46 0.36 0.28 1", "0.64 0.50 0.38 1"),
    "perimeter": ("0.55 0.58 0.62 1", "0.65 0.68 0.72 1"),
    "building": ("0.62 0.56 0.46 1", "0.80 0.74 0.62 1"),
    "wall": ("0.50 0.48 0.45 1", "0.68 0.66 0.62 1"),
    "indoor_wall": ("0.62 0.62 0.60 1", "0.86 0.86 0.84 1"),
    "hedge": ("0.12 0.30 0.10 1", "0.20 0.45 0.18 1"),
    "fence": ("0.35 0.27 0.18 1", "0.50 0.38 0.26 1"),
    "tree": ("0.28 0.20 0.12 1", "0.40 0.28 0.16 1"),
    "water": ("0.10 0.25 0.45 1", "0.15 0.35 0.60 1"),
    "block": ("0.45 0.45 0.45 1", "0.60 0.60 0.60 1"),
}
PREVIEW_COLORS = {
    "maze": "#8a6a4f", "perimeter": "#7b8088", "building": "#c9b48f", "wall": "#9a958d", "indoor_wall": "#6f6f6f",
    "hedge": "#3c7a34", "fence": "#7a5a3a", "tree": "#5a3d20", "water": "#3f6fb5", "block": "#808080",
}


# ------------------------------------------------------------------------------------------------ primitives
def box(x, y, sx, sy, yaw=0.0, h=WALL_HEIGHT_M, kind="maze"):
    return {"type": "box", "x": round(float(x), 4), "y": round(float(y), 4), "yaw": round(float(yaw), 5),
            "sx": round(float(sx), 4), "sy": round(float(sy), 4), "h": round(float(h), 3), "kind": kind}


def cyl(x, y, r, h=WALL_HEIGHT_M, kind="tree"):
    return {"type": "cyl", "x": round(float(x), 4), "y": round(float(y), 4), "r": round(float(r), 4),
            "h": round(float(h), 3), "kind": kind}


def segment_box(p0, p1, thickness, h, kind):
    """Thin box covering the segment p0-p1 (walls, fences, hedges, building outlines)."""
    (x0, y0), (x1, y1) = p0, p1
    length = math.hypot(x1 - x0, y1 - y0)
    return box(0.5 * (x0 + x1), 0.5 * (y0 + y1), length + thickness, thickness, math.atan2(y1 - y0, x1 - x0),
               h, kind)


def perimeter_walls(half_x, half_y, h=PERIMETER_HEIGHT_M):
    """Same four walls as perlin._build_course_sdf: inner faces at +/-half, 0.2 m thick."""
    wx, wy = half_x + 0.1, half_y + 0.1
    lx, ly = 2.0 * half_x + 0.4, 2.0 * half_y + 0.4
    return [box(-wx, 0.0, 0.2, ly, 0.0, h, "perimeter"), box(wx, 0.0, 0.2, ly, 0.0, h, "perimeter"),
            box(0.0, -wy, lx, 0.2, 0.0, h, "perimeter"), box(0.0, wy, lx, 0.2, 0.0, h, "perimeter")]


def box_corners(p):
    c, s = math.cos(p["yaw"]), math.sin(p["yaw"])
    hx, hy = 0.5 * p["sx"], 0.5 * p["sy"]
    return [(p["x"] + c * u - s * v, p["y"] + s * u + c * v) for u, v in ((hx, hy), (-hx, hy), (-hx, -hy), (hx, -hy))]


# ------------------------------------------------------------------------------------------------ grids
def grid_axes(half_x, half_y, res=DEFAULT_RES_M):
    """Cell centres covering [-half_x, half_x] x [-half_y, half_y] (cell size = 2*half/n, n = round(2*half/res))."""
    nx = max(2, int(round(2.0 * half_x / res)))
    ny = max(2, int(round(2.0 * half_y / res)))
    xs = (np.arange(nx) + 0.5) * (2.0 * half_x / nx) - half_x
    ys = (np.arange(ny) + 0.5) * (2.0 * half_y / ny) - half_y
    return xs, ys


def cell_of(x, y, xs, ys):
    ix = int(np.clip(np.rint((x - xs[0]) / (xs[1] - xs[0])), 0, len(xs) - 1))
    iy = int(np.clip(np.rint((y - ys[0]) / (ys[1] - ys[0])), 0, len(ys) - 1))
    return ix, iy


def _window(xs, ys, x0, x1, y0, y1):
    i0, i1 = np.searchsorted(xs, x0, "left"), np.searchsorted(xs, x1, "right")
    j0, j1 = np.searchsorted(ys, y0, "left"), np.searchsorted(ys, y1, "right")
    return slice(i0, i1), slice(j0, j1)


def rasterize(prims, xs, ys, occ=None, grow=0.0):
    """Mark every cell the primitives overlap (cell half-size added, so 8 cm fences still block a 10 cm cell)."""
    if occ is None:
        occ = np.zeros((len(xs), len(ys)), dtype=bool)
    half_cell = 0.5 * max(xs[1] - xs[0], ys[1] - ys[0]) - 1e-6
    for p in prims:
        if p["type"] == "box":
            ext = 0.5 * math.hypot(p["sx"], p["sy"]) + half_cell + grow
        else:
            ext = p["r"] + half_cell + grow
        si, sj = _window(xs, ys, p["x"] - ext, p["x"] + ext, p["y"] - ext, p["y"] + ext)
        X, Y = np.meshgrid(xs[si], ys[sj], indexing="ij")
        if X.size == 0:
            continue
        dx, dy = X - p["x"], Y - p["y"]
        if p["type"] == "box":
            c, s = math.cos(p["yaw"]), math.sin(p["yaw"])
            u, v = c * dx + s * dy, -s * dx + c * dy
            hit = (np.abs(u) <= 0.5 * p["sx"] + half_cell + grow) & (np.abs(v) <= 0.5 * p["sy"] + half_cell + grow)
        else:
            hit = np.hypot(dx, dy) <= p["r"] + half_cell + grow
        occ[si, sj] |= hit
    return occ


def fill_polygon(occ, xs, ys, poly):
    """Solid polygon (cell centre inside) plus its outline, so thin slivers are not lost."""
    from matplotlib.path import Path
    poly = np.asarray(poly, dtype=float)
    si, sj = _window(xs, ys, poly[:, 0].min(), poly[:, 0].max(), poly[:, 1].min(), poly[:, 1].max())
    X, Y = np.meshgrid(xs[si], ys[sj], indexing="ij")
    if X.size:
        inside = Path(poly).contains_points(np.column_stack([X.ravel(), Y.ravel()])).reshape(X.shape)
        occ[si, sj] |= inside
    ring = list(map(tuple, poly)) + [tuple(poly[0])]
    rasterize([segment_box(ring[k], ring[k + 1], 0.02, 1.0, "wall") for k in range(len(ring) - 1)
               if ring[k] != ring[k + 1]], xs, ys, occ)
    return occ


def merge_boxes(occ, xs, ys, h=WALL_HEIGHT_M, kind="maze"):
    """Greedy merge of solid cells into axis-aligned boxes: grow a run along y, then widen it along x while the
    whole run stays solid. Few boxes for maze-like and floor-plan grids."""
    todo = occ.copy()
    nx, ny = todo.shape
    dx, dy = float(xs[1] - xs[0]), float(ys[1] - ys[0])
    out = []
    for ix in range(nx):
        iy = 0
        while iy < ny:
            if not todo[ix, iy]:
                iy += 1
                continue
            iy1 = iy
            while iy1 + 1 < ny and todo[ix, iy1 + 1]:
                iy1 += 1
            ix1 = ix
            while ix1 + 1 < nx and todo[ix1 + 1, iy:iy1 + 1].all():
                ix1 += 1
            todo[ix:ix1 + 1, iy:iy1 + 1] = False
            out.append(box(0.5 * (xs[ix] + xs[ix1]), 0.5 * (ys[iy] + ys[iy1]),
                           (ix1 - ix + 1) * dx, (iy1 - iy + 1) * dy, 0.0, h, kind))
            iy = iy1 + 1
    return out


def pack_grid(occ):
    return {"shape": [int(occ.shape[0]), int(occ.shape[1])],
            "bits": base64.b64encode(np.packbits(occ.astype(np.uint8), axis=None).tobytes()).decode("ascii")}


def unpack_grid(d):
    nx, ny = d["shape"]
    bits = np.unpackbits(np.frombuffer(base64.b64decode(d["bits"]), dtype=np.uint8))[:nx * ny]
    return bits.reshape(nx, ny).astype(bool)


# ------------------------------------------------------------------------------------------------ free space
def eroded_free(occ, res, radius=ROBOT_RADIUS_M):
    """Cells where the robot's centre fits: at least `radius` from any solid cell (grid border counts as solid)."""
    from scipy.ndimage import distance_transform_edt
    padded = np.pad(occ, 1, constant_values=True)
    d = distance_transform_edt(~padded)[1:-1, 1:-1] * res      # centre-to-centre distance to the nearest solid cell
    return (d - 0.5 * res) >= radius


def components(mask):
    from scipy.ndimage import label
    lab, n = label(mask, structure=np.ones((3, 3), dtype=int))
    return lab, n


def largest_component(mask):
    lab, n = components(mask)
    if n == 0:
        return np.zeros_like(mask)
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    return lab == int(np.argmax(sizes))


def segment_free(mask, xs, ys, p0, p1):
    n = max(2, int(math.hypot(p1[0] - p0[0], p1[1] - p0[1]) / (0.5 * (xs[1] - xs[0]))) + 1)
    for t in np.linspace(0.0, 1.0, n):
        if not mask[cell_of(p0[0] + t * (p1[0] - p0[0]), p0[1] + t * (p1[1] - p0[1]), xs, ys)]:
            return False
    return True


def roadmap(mask, xs, ys, spacing=1.5, node_mask=None):
    """Lattice roadmap of free space (for real maps, which have no maze graph): nodes every `spacing` metres,
    snapped to the nearest cell of `node_mask` (default: `mask`; pass a stricter clearance so that a robot placed
    at a node touches no wall), linked to their 8 lattice neighbours when the straight segment stays in `mask`."""
    if node_mask is None:
        node_mask = mask
    nodes, where = [], {}
    gx = np.arange(xs[0] + 0.5 * spacing, xs[-1], spacing)
    gy = np.arange(ys[0] + 0.5 * spacing, ys[-1], spacing)
    free_ij = np.argwhere(node_mask)
    if len(free_ij) == 0:
        return [], []
    free_xy = np.column_stack([xs[free_ij[:, 0]], ys[free_ij[:, 1]]])
    for a, x in enumerate(gx):
        for b, y in enumerate(gy):
            if node_mask[cell_of(x, y, xs, ys)]:
                px, py = float(x), float(y)
            else:
                d = np.hypot(free_xy[:, 0] - x, free_xy[:, 1] - y)
                k = int(np.argmin(d))
                if d[k] > 0.35 * spacing:
                    continue
                px, py = float(free_xy[k, 0]), float(free_xy[k, 1])
            where[(a, b)] = len(nodes)
            nodes.append((round(px, 3), round(py, 3)))
    adj = [[] for _ in nodes]
    for (a, b), i in where.items():
        for da, db in ((1, 0), (0, 1), (1, 1), (1, -1)):
            j = where.get((a + da, b + db))
            if j is not None and segment_free(mask, xs, ys, nodes[i], nodes[j]):
                adj[i].append(j)
                adj[j].append(i)
    return nodes, [sorted(a) for a in adj]


# ------------------------------------------------------------------------------------------------ geodesic grid
def geodesic_grid(open_mask, xs, ys, goal_xy):
    """Shortest-path distance (m) to the goal over 8-connected cells:
      pass 1: Dijkstra through `open_mask` (robot-width free space), so the reward never shortcuts through walls;
      pass 2: unreached cells (walls, pockets) get the nearest reached value plus the straight-line distance to it,
              so the lookup is finite everywhere and grows deeper into walls (like perlin.py's pass 2)."""
    from scipy.ndimage import distance_transform_edt
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    nx, ny = open_mask.shape
    dx, dy = float(xs[1] - xs[0]), float(ys[1] - ys[0])
    gi, gj = cell_of(goal_xy[0], goal_xy[1], xs, ys)
    open_ = open_mask.copy()
    open_[gi, gj] = True
    idx = np.full((nx, ny), -1, dtype=np.int64)
    cells = np.flatnonzero(open_)
    idx.flat[cells] = np.arange(cells.size)
    rows, cols, wts = [], [], []
    for di, dj, w in ((1, 0, dx), (0, 1, dy), (1, 1, math.hypot(dx, dy)), (1, -1, math.hypot(dx, dy))):
        i0, i1 = max(0, -di), nx - max(0, di)
        j0, j1 = max(0, -dj), ny - max(0, dj)
        a = idx[i0:i1, j0:j1]
        b = idx[i0 + di:i1 + di, j0 + dj:j1 + dj]
        ok = (a >= 0) & (b >= 0)
        rows.append(a[ok])
        cols.append(b[ok])
        wts.append(np.full(int(ok.sum()), w))
    graph = coo_matrix((np.concatenate(wts), (np.concatenate(rows), np.concatenate(cols))),
                       shape=(cells.size, cells.size)).tocsr()
    d_nodes = dijkstra(graph, directed=False, indices=int(idx[gi, gj]))
    dist = np.full((nx, ny), np.inf)
    dist.flat[cells] = d_nodes
    reached = np.isfinite(dist)
    if reached.any() and not reached.all():
        extra, (ii, jj) = distance_transform_edt(~reached, sampling=(dx, dy), return_indices=True)
        dist = np.where(reached, dist, dist[ii, jj] + extra)
    elif not reached.any():
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        dist = np.hypot(X - goal_xy[0], Y - goal_xy[1])
    return dist.astype(np.float32)


def descend(dist, xs, ys, start_xy, max_steps=20000):
    """Steepest-descent path on the geodesic grid from the start to the goal (for previews and meta path_xy)."""
    i, j = cell_of(start_xy[0], start_xy[1], xs, ys)
    nx, ny = dist.shape
    path = [(float(xs[i]), float(ys[j]))]
    for _ in range(max_steps):
        best = (dist[i, j], i, j)
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                a, b = i + di, j + dj
                if (di or dj) and 0 <= a < nx and 0 <= b < ny and dist[a, b] < best[0]:
                    best = (dist[a, b], a, b)
        if best[1] == i and best[2] == j:
            break
        i, j = best[1], best[2]
        path.append((float(xs[i]), float(ys[j])))
    return path


def path_length(path):
    return float(sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(path, path[1:])))


# ------------------------------------------------------------------------------------------------ SDF + preview
WALL_MU = 0.35                 # wall surface friction (DART uses the smaller of the two): rubber wheels (mu 1.4)
#                                pressed into a mu 1.0 wall climb it and flip the robot in head-on crashes


def course_sdf(prims, model_name="course_obstacles", comment=""):
    """One static model, one link, one <collision> + <visual> per primitive (boxes and cylinders only)."""
    surface = (f"<surface><friction><ode><mu>{WALL_MU}</mu><mu2>{WALL_MU}</mu2></ode></friction></surface>")
    parts = []
    for k, p in enumerate(prims):
        if p["type"] == "box":
            geom = f"<box><size>{p['sx']:.4f} {p['sy']:.4f} {p['h']:.3f}</size></box>"
            yaw = p["yaw"]
        else:
            geom = f"<cylinder><radius>{p['r']:.4f}</radius><length>{p['h']:.3f}</length></cylinder>"
            yaw = 0.0
        pose = f"<pose>{p['x']:.4f} {p['y']:.4f} {0.5 * p['h']:.4f} 0 0 {yaw:.5f}</pose>"
        amb, dif = MATERIALS.get(p.get("kind", "maze"), MATERIALS["maze"])
        parts.append(
            f'      <collision name="c{k}">{pose}<geometry>{geom}</geometry>{surface}</collision>\n'
            f'      <visual name="v{k}">{pose}<geometry>{geom}</geometry>'
            f"<material><ambient>{amb}</ambient><diffuse>{dif}</diffuse></material></visual>"
        )
    note = f"<!-- {comment} -->\n" if comment else ""
    return (f'<?xml version="1.0" ?>\n{note}<sdf version="1.9">\n  <model name="{model_name}">\n'
            f"    <static>true</static>\n    <link name=\"native_map\">\n" + "\n".join(parts) +
            "\n    </link>\n  </model>\n</sdf>\n")


def save_preview(path, occ, xs, ys, prims=(), eroded=None, start=None, goal=None, route=None, nodes=None,
                 adj=None, title="", note=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Polygon

    dx, dy = float(xs[1] - xs[0]), float(ys[1] - ys[0])
    extent = [xs[0] - 0.5 * dx, xs[-1] + 0.5 * dx, ys[0] - 0.5 * dy, ys[-1] + 0.5 * dy]
    img = np.ones(occ.shape + (3,))
    if eroded is not None:
        img[(~occ) & (~eroded)] = (0.88, 0.88, 0.88)        # free, but the robot's centre cannot go there
    img[occ] = (0.35, 0.35, 0.35)
    w = 7.0
    fig, ax = plt.subplots(figsize=(w, w * (extent[3] - extent[2]) / (extent[1] - extent[0]) + 0.8), dpi=110)
    ax.imshow(np.transpose(img, (1, 0, 2)), origin="lower", extent=extent, interpolation="nearest")
    for p in prims:
        col = PREVIEW_COLORS.get(p.get("kind", "maze"), "#888888")
        if p["type"] == "box":
            ax.add_patch(Polygon(box_corners(p), closed=True, fill=True, facecolor=col, edgecolor="k", lw=0.3,
                                 alpha=0.85))
        else:
            ax.add_patch(Circle((p["x"], p["y"]), p["r"], facecolor=col, edgecolor="k", lw=0.3, alpha=0.9))
    if nodes is not None and adj is not None:
        for i, nb in enumerate(adj):
            for j in nb:
                if j > i:
                    ax.plot([nodes[i][0], nodes[j][0]], [nodes[i][1], nodes[j][1]], color="#9ecae1", lw=0.5)
    if route:
        r = np.asarray(route)
        ax.plot(r[:, 0], r[:, 1], color="#1f77b4", lw=1.6, label=f"geodesic path {path_length(route):.1f} m")
    if start is not None:
        ax.plot(start[0], start[1], "o", color="#2ca02c", ms=9, label="start")
        if len(start) > 2:
            ax.arrow(start[0], start[1], 0.8 * math.cos(start[2]), 0.8 * math.sin(start[2]), color="#2ca02c",
                     width=0.06, length_includes_head=True)
    if goal is not None:
        ax.plot(goal[0], goal[1], "*", color="#d62728", ms=14, label="goal")
    ax.set_xlim(extent[0] - 0.3, extent[1] + 0.3)
    ax.set_ylim(extent[2] - 0.3, extent[3] + 0.3)
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title(title, fontsize=10)
    if start is not None or route:
        ax.legend(loc="upper right", fontsize=7, framealpha=0.85)
    if note:
        fig.text(0.01, 0.005, note, fontsize=7, ha="left", va="bottom")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
