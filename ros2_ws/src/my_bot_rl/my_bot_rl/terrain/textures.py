"""
Textured visuals for the v3 stereo cameras.

Grayscale stereo matching needs texture: a uniformly shaded wall gives a flat intensity profile and the correlation
volume has no peak. When textures_enabled() (on by default when MY_BOT_RL_V3=1, else set MY_BOT_RL_TEXTURE=1),
terrain/perlin.py draws each course with textured visuals:

  * the marching-cubes mesh is split into a floor visual (faces whose normal points up, n_z >= FLOOR_NZ) and a wall
    visual. Texture coordinates come from a planar projection per face onto the axis plane closest to the face normal,
    in world metres divided by the tile size, so the texture keeps its scale everywhere instead of being stretched;
  * the perimeter walls become one mesh with the same kind of coordinates (a box visual would stretch one tile over a
    14 m face);
  * the collisions stay the untextured mesh and the boxes.

Textures are tileable multi-scale noise (white noise shaped by a 1/f^beta spectrum in the Fourier domain, which is
periodic by construction) plus, for most of them, cellular cracks. Two sources:

  * a fixed pool (POOL_WALL wall and POOL_FLOOR floor textures) for RL episodes;
  * a new texture per course seed when MY_BOT_RL_TEXTURE_UNIQUE=1 (Stage-0 data collection), so the courses held out
    for validation and test also have textures the stereo network never saw.
"""

import math
import os
import random

import numpy as np

TEXTURE_ENV = "MY_BOT_RL_TEXTURE"
UNIQUE_ENV = "MY_BOT_RL_TEXTURE_UNIQUE"
TEXTURE_DIR = os.environ.get("MY_BOT_RL_TEXTURE_DIR", "/tmp/my_bot_rl_textures")
N_WALL_TEX = 8                 # the first textures of each pool (tools/stereo_check/synth_stereo.py uses these)
N_FLOOR_TEX = 4
POOL_WALL = 16
POOL_FLOOR = 8
TEX_PX = 512
WALL_TILE_M = 1.0              # 512 px per metre -> ~2 mm texels; at 1 m a camera pixel covers ~9 mm
FLOOR_TILE_M = 1.5
FLOOR_NZ = 0.75                # faces steeper than ~41 degrees are walls
CYL_SIDES = 16
FLOOR_Z = 0.002                # 2 mm above the ground plane (no z-fighting with its grey visual)


def textures_enabled() -> bool:
    default = "1" if os.environ.get("MY_BOT_RL_V3", "0") == "1" else "0"
    return os.environ.get(TEXTURE_ENV, default) != "0"


def _noise(rng: np.random.Generator, n: int, beta: float) -> np.ndarray:
    f = np.fft.fftfreq(n)
    fx, fy = np.meshgrid(f, f, indexing="ij")
    k = np.sqrt(fx * fx + fy * fy)
    k[0, 0] = 1.0
    spec = np.fft.fft2(rng.standard_normal((n, n))) / np.power(k, beta / 2.0)
    spec[0, 0] = 0.0
    img = np.real(np.fft.ifft2(spec))
    return (img - img.mean()) / (img.std() + 1e-9)


def _cells(rng: np.random.Generator, n: int, n_pts: int) -> np.ndarray:
    """Tileable cellular (Worley F2-F1) pattern: cracks / stone edges."""
    pts = rng.uniform(0, n, size=(n_pts, 2))
    pts = np.concatenate([pts + [dx * n, dy * n] for dx in (-1, 0, 1) for dy in (-1, 0, 1)])
    yy, xx = np.mgrid[0:n:4, 0:n:4]
    grid = np.stack([yy.ravel(), xx.ravel()], 1).astype(np.float32)
    d = np.sqrt(((grid[:, None, :] - pts[None, :, :]) ** 2).sum(-1))
    d.sort(axis=1)
    small = (d[:, 1] - d[:, 0]).reshape(n // 4, n // 4)
    big = np.kron(small, np.ones((4, 4)))
    return (big - big.mean()) / (big.std() + 1e-9)


def make_texture(seed: int, kind: str = "wall") -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = TEX_PX
    beta = rng.uniform(1.2, 2.2) if kind == "wall" else rng.uniform(1.4, 2.4)
    img = _noise(rng, n, beta) + 0.6 * _noise(rng, n, 0.6)          # broad blotches + fine grain
    if rng.random() < 0.6:
        img += rng.uniform(0.4, 1.0) * _cells(rng, n, int(rng.integers(20, 90)))
    contrast = rng.uniform(0.16, 0.30)
    mean = rng.uniform(0.45, 0.70)
    out = np.clip(mean + contrast * img / 2.5, 0.03, 0.97)
    return (out * 255.0).astype(np.uint8)


def texture_png(kind: str, seed: int) -> str:
    """Path of the PNG for (kind, seed); written once (deterministic), atomically, so parallel workers can share it."""
    from PIL import Image
    os.makedirs(TEXTURE_DIR, exist_ok=True)
    path = os.path.join(TEXTURE_DIR, f"{kind}_s{seed}.png")
    if not os.path.exists(path):
        tmp = f"{path}.{os.getpid()}.tmp.png"
        Image.fromarray(make_texture(seed, kind)).save(tmp)
        os.replace(tmp, path)
    return path


def ensure_textures() -> dict:
    """The first N_WALL_TEX / N_FLOOR_TEX pool textures: {'wall': [...], 'floor': [...]}."""
    return {"wall": [texture_png("wall", 1000 + i) for i in range(N_WALL_TEX)],
            "floor": [texture_png("floor", 2000 + i) for i in range(N_FLOOR_TEX)]}


def pick_course_textures(seed: int) -> dict:
    """Wall and floor textures plus tints for one course. Same seed -> same choice."""
    rng = random.Random(int(seed) * 7919 + 17)
    if os.environ.get(UNIQUE_ENV, "0") == "1":
        wall_seed, floor_seed = 10_000_000 + int(seed), 20_000_000 + int(seed)
    else:
        wall_seed, floor_seed = 1000 + rng.randrange(POOL_WALL), 2000 + rng.randrange(POOL_FLOOR)

    def tint(base, lo, hi):
        k = rng.uniform(lo, hi)
        return " ".join(f"{min(1.0, c * k):.3f}" for c in base) + " 1"

    return {"wall_png": texture_png("wall", wall_seed), "floor_png": texture_png("floor", floor_seed),
            "wall_tint": tint((0.86, 0.74, 0.62), 0.75, 1.15), "floor_tint": tint((0.80, 0.72, 0.64), 0.70, 1.10),
            "perim_tint": tint((0.82, 0.84, 0.88), 0.75, 1.10), "wall_seed": wall_seed, "floor_seed": floor_seed}


# ------------------------------------------------------------------------------------------------ OBJ writer
class _Obj:
    def __init__(self):
        self.v, self.vt, self.f = [], [], []

    def quad(self, pts, uvs):
        """pts: 4 xyz corners counter-clockwise seen from outside; uvs: 4 (u, v)."""
        i0 = len(self.v) + 1
        t0 = len(self.vt) + 1
        self.v += [tuple(p) for p in pts]
        self.vt += [tuple(t) for t in uvs]
        self.f.append((i0, i0 + 1, i0 + 2, t0, t0 + 1, t0 + 2))
        self.f.append((i0, i0 + 2, i0 + 3, t0, t0 + 2, t0 + 3))

    def write(self, path):
        lines = [f"v {x:.4f} {y:.4f} {z:.4f}" for x, y, z in self.v]
        lines += [f"vt {u:.4f} {w:.4f}" for u, w in self.vt]
        lines += [f"f {a}/{ta} {b}/{tb} {c}/{tc}" for a, b, c, ta, tb, tc in self.f]
        _write_atomic(path, "\n".join(lines) + "\n")


def _write_atomic(path: str, text: str):
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
    os.replace(tmp, path)


def _wall_faces(obj: _Obj, corners, h, u_off):
    """Vertical faces of a closed footprint polygon (counter-clockwise), UV = (arc length, z) / tile."""
    s = u_off
    n = len(corners)
    for i in range(n):
        (x0, y0), (x1, y1) = corners[i], corners[(i + 1) % n]
        seg = math.hypot(x1 - x0, y1 - y0)
        u0, u1 = s / WALL_TILE_M, (s + seg) / WALL_TILE_M
        obj.quad([(x0, y0, 0.0), (x1, y1, 0.0), (x1, y1, h), (x0, y0, h)],
                 [(u0, 0.0), (u1, 0.0), (u1, h / WALL_TILE_M), (u0, h / WALL_TILE_M)])
        s += seg
    # top cap (fan of quads is enough for convex footprints)
    for i in range(1, n - 1, 2):
        idx = [0, i, i + 1, min(i + 2, n - 1)]
        pts = [corners[j] for j in idx]
        obj.quad([(x, y, h) for x, y in pts], [(x / WALL_TILE_M, y / WALL_TILE_M) for x, y in pts])


def _box_corners(p):
    c, s = math.cos(p["yaw"]), math.sin(p["yaw"])
    hx, hy = 0.5 * p["sx"], 0.5 * p["sy"]
    return [(p["x"] + c * dx - s * dy, p["y"] + s * dx + c * dy)
            for dx, dy in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy))]


def _cyl_corners(p):
    r = p["r"] / math.cos(math.pi / CYL_SIDES)          # circumscribed: the visual never hides inside the collision
    return [(p["x"] + r * math.cos(2 * math.pi * k / CYL_SIDES), p["y"] + r * math.sin(2 * math.pi * k / CYL_SIDES))
            for k in range(CYL_SIDES)]


def write_course_meshes(prims, out_prefix: str, floor_half=None) -> dict:
    """
    Box/cylinder primitives -> one OBJ per map kind present (so each kind keeps its tint) + an optional floor OBJ.
    Returns {kind: obj_path, "__floor__": floor_path}. out_prefix must be unique per distinct geometry (gz caches
    meshes by file name).
    """
    by_kind = {}
    rng = random.Random(hash(out_prefix) & 0xFFFF)
    for p in prims:
        obj = by_kind.setdefault(p.get("kind", "maze"), _Obj())
        corners = _box_corners(p) if p["type"] == "box" else _cyl_corners(p)
        _wall_faces(obj, corners, p["h"], u_off=rng.uniform(0.0, 7.0))
    paths = {}
    for kind, obj in by_kind.items():
        path = f"{out_prefix}_{kind}.obj"
        obj.write(path)
        paths[kind] = path
    if floor_half is not None:
        hx, hy = floor_half
        fl = _Obj()
        pts = [(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)]
        fl.quad([(x, y, FLOOR_Z) for x, y in pts], [(x / FLOOR_TILE_M, y / FLOOR_TILE_M) for x, y in pts])
        path = f"{out_prefix}_floor.obj"
        fl.write(path)
        paths["__floor__"] = path
    return paths


def perimeter_prims(half_x: float, half_y: float, thick: float = 0.2, h: float = 0.9) -> list:
    """The four perimeter walls of perlin.py's course SDF as box primitives (same placement as the collisions)."""
    wx, wy = half_x + 0.5 * thick, half_y + 0.5 * thick
    ly, lx = 2.0 * half_y + 2.0 * thick, 2.0 * half_x + 2.0 * thick
    return [{"type": "box", "x": -wx, "y": 0.0, "yaw": 0.0, "sx": thick, "sy": ly, "h": h, "kind": "perimeter"},
            {"type": "box", "x": wx, "y": 0.0, "yaw": 0.0, "sx": thick, "sy": ly, "h": h, "kind": "perimeter"},
            {"type": "box", "x": 0.0, "y": -wy, "yaw": 0.0, "sx": lx, "sy": thick, "h": h, "kind": "perimeter"},
            {"type": "box", "x": 0.0, "y": wy, "yaw": 0.0, "sx": lx, "sy": thick, "h": h, "kind": "perimeter"}]


def _fmt_rows(fmt: str, arr: np.ndarray) -> str:
    return "\n".join(fmt % tuple(r) for r in arr)


def write_textured_cave_meshes(verts: np.ndarray, faces: np.ndarray, vnormals: np.ndarray, out_prefix: str) -> dict:
    """
    Marching-cubes mesh -> {"wall": obj, "floor": obj} with texture coordinates (groups without faces are left out).
    vnormals must point into the air (the same normals the collision OBJ is written with).
    """
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    vn = np.asarray(vnormals, dtype=np.float64)
    nf = vn[f].mean(axis=1)
    nf /= np.linalg.norm(nf, axis=1, keepdims=True) + 1e-12
    axis = np.argmax(np.abs(nf), axis=1)                                     # 0: x, 1: y, 2: z
    is_floor = nf[:, 2] >= FLOOR_NZ
    out = {}
    for name, sel, tile in (("wall", ~is_floor, WALL_TILE_M), ("floor", is_floor, FLOOR_TILE_M)):
        if not np.any(sel):
            continue
        fv, ax = f[sel], axis[sel]
        # one texture coordinate per (vertex, projection axis) used in this group
        uniq, inv = np.unique((fv * 3 + ax[:, None]).ravel(), return_inverse=True)
        uv_v, uv_ax = uniq // 3, uniq % 3
        p = v[uv_v]
        uv = np.stack([np.where(uv_ax == 0, p[:, 1], p[:, 0]), np.where(uv_ax == 2, p[:, 1], p[:, 2])], 1) / tile
        ft_new = inv.ravel().reshape(-1, 3) + 1
        v_ids, fv_new = np.unique(fv.ravel(), return_inverse=True)
        fv_new = fv_new.ravel().reshape(-1, 3) + 1
        tri = np.stack([fv_new[:, 0], ft_new[:, 0], fv_new[:, 0], fv_new[:, 1], ft_new[:, 1], fv_new[:, 1],
                        fv_new[:, 2], ft_new[:, 2], fv_new[:, 2]], 1)
        text = "\n".join([
            "# textured marching-cubes mesh (" + name + ")",
            _fmt_rows("v %.4f %.4f %.4f", v[v_ids]),
            _fmt_rows("vn %.4f %.4f %.4f", vn[v_ids]),
            _fmt_rows("vt %.4f %.4f", uv),
            _fmt_rows("f %d/%d/%d %d/%d/%d %d/%d/%d", tri),
        ]) + "\n"
        path = f"{out_prefix}_{name}.obj"
        _write_atomic(path, text)
        out[name] = path
    return out


def pbr_material(albedo_path: str, tint: str) -> str:
    return (f"<material><ambient>{tint}</ambient><diffuse>{tint}</diffuse><specular>0.04 0.04 0.04 1</specular>"
            f"<pbr><metal><albedo_map>{albedo_path}</albedo_map><roughness>0.9</roughness>"
            f"<metalness>0.0</metalness></metal></pbr></material>")


def mesh_visual(name: str, obj_path: str, albedo_path: str, tint: str) -> str:
    return (f'<visual name="{name}"><geometry><mesh><uri>file://{obj_path}</uri></mesh></geometry>'
            f"{pbr_material(albedo_path, tint)}</visual>")
