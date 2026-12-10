"""
Textured visuals for the box-primitive maps (v3 stereo cameras).

Grayscale stereo matching needs texture: a uniformly shaded wall gives a flat intensity profile and the correlation
volume has no peak. So, when MY_BOT_RL_TEXTURE is on (default), course_sdf() draws the walls and the floor as OBJ
meshes whose UVs are world coordinates divided by the tile size (the texture repeats every TILE_M metres instead of
being stretched over each box face), with a PBR albedo map. The collisions stay the exact <box>/<cylinder> primitives.

Textures are tileable multi-scale noise (white noise shaped by a 1/f^beta spectrum in the Fourier domain, which is
periodic by construction) plus a little cellular grain, generated once per process into TEXTURE_DIR. Each episode picks
one wall texture and one floor texture, and a tint per map kind, so the stereo network sees varied albedo.
"""

import math
import os
import random

import numpy as np

TEXTURE_ENV = "MY_BOT_RL_TEXTURE"
TEXTURE_DIR = os.environ.get("MY_BOT_RL_TEXTURE_DIR", "/tmp/my_bot_rl_textures")
N_WALL_TEX = 8
N_FLOOR_TEX = 4
TEX_PX = 512
WALL_TILE_M = 1.0              # 512 px per metre -> ~2 mm texels; at 1 m a camera pixel covers ~9 mm
FLOOR_TILE_M = 1.5
CYL_SIDES = 16
FLOOR_Z = 0.002                # 2 mm above the ground plane (no z-fighting with its grey visual)


def textures_enabled() -> bool:
    return os.environ.get(TEXTURE_ENV, "1") != "0"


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


def ensure_textures() -> dict:
    """Writes the PNGs once (cheap to regenerate, deterministic) and returns {'wall': [...], 'floor': [...]}."""
    from PIL import Image
    os.makedirs(TEXTURE_DIR, exist_ok=True)
    out = {"wall": [], "floor": []}
    for kind, n_tex, base in (("wall", N_WALL_TEX, 1000), ("floor", N_FLOOR_TEX, 2000)):
        for i in range(n_tex):
            path = os.path.join(TEXTURE_DIR, f"{kind}_{i}.png")
            if not os.path.exists(path):
                tmp = f"{path}.{os.getpid()}.tmp.png"
                Image.fromarray(make_texture(base + i, kind)).save(tmp)
                os.replace(tmp, path)
            out[kind].append(path)
    return out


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
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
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
    One OBJ per map kind present (so each kind keeps its tint) + one floor OBJ.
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


def pbr_material(albedo_path: str, tint: str) -> str:
    return (f"<material><ambient>{tint}</ambient><diffuse>{tint}</diffuse><specular>0.04 0.04 0.04 1</specular>"
            f"<pbr><metal><albedo_map>{albedo_path}</albedo_map><roughness>0.9</roughness>"
            f"<metalness>0.0</metalness></metal></pbr></material>")
