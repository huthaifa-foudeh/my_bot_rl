"""
Synthetic rectified stereo pairs with exact ground truth, to check Stage 0 of the stereo / polar / MLP spec
(docs/specification/) without Gazebo.

Scenes look like the box-world maps: a textured floor plus 1 m tall textured vertical walls (corridors with side
branches, rooms with pillars, close-wall approaches at 0.25-0.60 m, random clutter), one directional light plus
ambient, camera height 0.13-0.20 m and the spec's pitch/roll jitter (35% of samples uniform in +/-28 deg).
Cameras: 128x128, hfov 1.05 rad (f = 110.49 px), baseline 0.14 m, exactly as in the spec.

Rendering is an exact ray caster (2x2 supersampling, mip-mapped trilinear texture lookups, Lambert shading), so the
left/right images are geometrically consistent and Z_gt is the true z-depth of the left camera (pixel centres, like a
Gazebo depth camera). Ground truth is pooled to 32x32 with the spec's 25th percentile per 4x4 block.

    python3 tools/stereo_check/synth_stereo.py --out /tmp/stereo_synth --train 20000 --val 2000 --test 2000
    python3 tools/stereo_check/synth_stereo.py --selftest
"""

import argparse
import importlib.util
import math
import os
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
_spec = importlib.util.spec_from_file_location(
    "textures", os.path.join(REPO, "ros2_ws/src/my_bot_rl/my_bot_rl/terrain/textures.py"))
textures = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(textures)

W = H = 128
FOV = 1.05
FOCAL = (W / 2.0) / math.tan(FOV / 2.0)          # 110.49 px
CX = CY = (W - 1) / 2.0
BASE = 0.14
FB = FOCAL * BASE                                 # 15.469 m*px
WALL_H = 1.0
WALL_TILE, FLOOR_TILE = textures.WALL_TILE_M, textures.FLOOR_TILE_M


def _mips(tex_u8):
    m = [tex_u8.astype(np.float64) / 255.0]
    while m[-1].shape[0] > 8:
        t = m[-1]
        m.append(0.25 * (t[0::2, 0::2] + t[1::2, 0::2] + t[0::2, 1::2] + t[1::2, 1::2]))
    return m


WALL_MIPS = [_mips(textures.make_texture(1000 + i, "wall")) for i in range(textures.N_WALL_TEX)]
FLOOR_MIPS = [_mips(textures.make_texture(2000 + i, "floor")) for i in range(textures.N_FLOOR_TEX)]


def _bilinear(img, u, v):
    n = img.shape[0]
    u = u - 0.5
    v = v - 0.5
    u0 = np.floor(u)
    v0 = np.floor(v)
    fu, fv = u - u0, v - v0
    i0 = u0.astype(np.int64) % n
    j0 = v0.astype(np.int64) % n
    i1, j1 = (i0 + 1) % n, (j0 + 1) % n
    return ((1 - fu) * (1 - fv) * img[j0, i0] + fu * (1 - fv) * img[j0, i1]
            + (1 - fu) * fv * img[j1, i0] + fu * fv * img[j1, i1])


def _sample(mips, s, t, footprint_texels):
    """s, t in tile units; trilinear mip lookup with an isotropic footprint (texels per sample)."""
    lod = np.clip(np.log2(np.maximum(footprint_texels, 1e-9)), 0.0, len(mips) - 1.001)
    l0 = np.floor(lod).astype(np.int64)
    fl = lod - l0
    out = np.empty_like(s)
    for lv in np.unique(l0):
        sel = l0 == lv
        a = _bilinear(mips[lv], s[sel] * mips[lv].shape[0], t[sel] * mips[lv].shape[0])
        b = _bilinear(mips[lv + 1], s[sel] * mips[lv + 1].shape[0], t[sel] * mips[lv + 1].shape[0])
        out[sel] = (1.0 - fl[sel]) * a + fl[sel] * b
    return out


# ------------------------------------------------------------------------------------------------ scenes
def _rot(p, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return (c * p[0] + s * p[1], -s * p[0] + c * p[1])


def _box(cx, cz, sx, sz):
    a, b, c, d = (cx - sx / 2, cz - sz / 2), (cx + sx / 2, cz - sz / 2), (cx + sx / 2, cz + sz / 2), (cx - sx / 2, cz + sz / 2)
    return [(a, b), (b, c), (c, d), (d, a)]


def random_scene(rng):
    """Walls as segments ((x0, z0), (x1, z1)) in the camera-centred ground frame (x right, z forward, y down)."""
    kind = rng.choice(["corridor", "room", "close_wall", "clutter"], p=[0.35, 0.2, 0.25, 0.2])
    segs = []
    if kind in ("corridor", "close_wall"):
        hw = rng.uniform(0.45, 1.3)
        ox = rng.uniform(-hw + 0.25, hw - 0.25)
        length = rng.uniform(1.5, 10.0)
        left, right = [(-hw, -2.0)], [(hw, -2.0)]
        branch = []
        if rng.random() < 0.5 and length > 3.0:
            a = rng.uniform(1.0, length - 1.8)
            gw = rng.uniform(0.8, 1.6)
            side = -1 if rng.random() < 0.5 else 1
            depth = rng.uniform(1.5, 4.0)
            x0, x1 = side * hw, side * (hw + depth)
            branch = [((x0, a), (x1, a)), ((x0, a + gw), (x1, a + gw)), ((x1, a), (x1, a + gw))]
            (left if side < 0 else right).extend([(side * hw, a), None, (side * hw, a + gw)])
        left.append((-hw, length))
        right.append((hw, length))
        for pts in (left, right):
            chain = [p for p in pts]
            cur = None
            for p in chain:
                if p is None:
                    cur = None
                    continue
                if cur is not None:
                    segs.append((cur, p))
                cur = p
        if rng.random() < 0.7:
            segs.append(((-hw, length), (hw, length)))
        else:
            segs.append(((-hw - 3.0, length + 4.0), (hw + 3.0, length + 4.0)))
        segs += branch
        segs = [((p[0] - ox, p[1]), (q[0] - ox, q[1])) for p, q in segs]
        yaw = rng.normal(0.0, 0.35)
        if kind == "close_wall":
            dz = rng.uniform(0.25, 0.60)
            ang = rng.uniform(-0.8, 0.8)
            half = rng.uniform(0.8, 2.0)
            c, s = math.cos(ang), math.sin(ang)
            cx = rng.uniform(-0.15, 0.15)
            segs.append(((cx - half * c, dz + half * s), (cx + half * c, dz - half * s)))
            yaw = 0.0
    elif kind == "room":
        sx, sz = rng.uniform(2.0, 8.0), rng.uniform(2.0, 8.0)
        cam = (rng.uniform(-sx / 2 + 0.3, sx / 2 - 0.3), rng.uniform(-sz / 2 + 0.3, sz / 2 - 0.3))
        segs = _box(0.0, 0.0, sx, sz)
        for _ in range(int(rng.integers(0, 4))):
            bx, bz = rng.uniform(0.2, 1.0), rng.uniform(0.2, 1.0)
            px, pz = rng.uniform(-sx / 2 + 0.5, sx / 2 - 0.5), rng.uniform(-sz / 2 + 0.5, sz / 2 - 0.5)
            if abs(px - cam[0]) < bx / 2 + 0.3 and abs(pz - cam[1]) < bz / 2 + 0.3:
                continue
            segs += _box(px, pz, bx, bz)
        segs = [((p[0] - cam[0], p[1] - cam[1]), (q[0] - cam[0], q[1] - cam[1])) for p, q in segs]
        yaw = rng.uniform(-math.pi, math.pi)
    else:
        gyaw = rng.uniform(0, math.pi / 2)
        for _ in range(int(rng.integers(3, 11))):
            length = rng.uniform(0.5, 4.0)
            ang = gyaw + (math.pi / 2 if rng.random() < 0.5 else 0.0) + rng.normal(0, 0.05)
            px, pz = rng.uniform(-5, 5), rng.uniform(0.5, 9.0)
            dx, dz = 0.5 * length * math.cos(ang), 0.5 * length * math.sin(ang)
            if abs(px) < 0.3 and abs(pz) < 0.3:
                continue
            segs.append(((px - dx, pz - dz), (px + dx, pz + dz)))
        segs += [((-9, 10), (9, 10)), ((-9, -1), (-9, 10)), ((9, -1), (9, 10))]
        yaw = 0.0
    segs = [(_rot(p, yaw), _rot(q, yaw)) for p, q in segs]

    walls = []
    for p, q in segs:
        if math.hypot(q[0] - p[0], q[1] - p[1]) < 1e-3:
            continue
        walls.append(dict(p=p, q=q, tex=int(rng.integers(0, len(WALL_MIPS))), tint=rng.uniform(0.55, 1.0),
                          uoff=rng.uniform(0, 7.0)))
    big_tilt = rng.random() < 0.35
    pitch = math.radians(rng.uniform(-28, 28) if big_tilt else rng.normal(0, 2.0))
    roll = math.radians(rng.uniform(-28, 28) if big_tilt else rng.normal(0, 2.0))
    az, el = rng.uniform(0, 2 * math.pi), math.radians(rng.uniform(20, 80))
    return dict(kind=kind, walls=walls, hc=rng.uniform(0.13, 0.20), pitch=pitch, roll=roll,
                floor_tex=int(rng.integers(0, len(FLOOR_MIPS))), floor_tint=rng.uniform(0.5, 1.0),
                light=np.array([math.cos(el) * math.sin(az), -math.sin(el), math.cos(el) * math.cos(az)]),
                diffuse=rng.uniform(0.45, 0.95), ambient=rng.uniform(0.2, 0.5), sky=rng.uniform(0.6, 0.95))


def _rotation(pitch, roll):
    cp, sp, cr, sr = math.cos(pitch), math.sin(pitch), math.cos(roll), math.sin(roll)
    rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    return rz @ rx


def _trace(scene, o, d):
    n = d.shape[0]
    tbest = np.full(n, np.inf)
    hit = np.full(n, -1, dtype=np.int64)
    hc = scene["hc"]
    with np.errstate(divide="ignore", invalid="ignore"):
        tg = np.where(d[:, 1] > 1e-9, (hc - o[1]) / d[:, 1], np.inf)
        ok = np.isfinite(tg) & (tg > 1e-6)
        tbest[ok] = tg[ok]
        hit[ok] = 0
        for k, wl in enumerate(scene["walls"]):
            (ax, az), (bx, bz) = wl["p"], wl["q"]
            length = math.hypot(bx - ax, bz - az)
            sx, sz = (bx - ax) / length, (bz - az) / length
            nx, nz = -sz, sx
            den = d[:, 0] * nx + d[:, 2] * nz
            tw = ((ax - o[0]) * nx + (az - o[2]) * nz) / den
            px, py, pz = o[0] + tw * d[:, 0], o[1] + tw * d[:, 1], o[2] + tw * d[:, 2]
            s = (px - ax) * sx + (pz - az) * sz
            ok = ((np.abs(den) > 1e-12) & (tw > 1e-6) & (tw < tbest) & (s >= 0) & (s <= length)
                  & (py <= hc) & (py >= hc - WALL_H))
            tbest[ok] = tw[ok]
            hit[ok] = k + 1
    return tbest, hit


def _shade(scene, o, d, t, hit):
    out = np.full(d.shape[0], scene["sky"])
    dn = np.linalg.norm(d, axis=1)
    lit = scene["light"]
    sel = hit == 0
    if sel.any():
        p = o + t[sel, None] * d[sel]
        cosi = np.abs(d[sel, 1]) / dn[sel]
        fp = (t[sel] * dn[sel] / FOCAL / 2.0) / np.maximum(cosi, 0.15) * (512.0 / FLOOR_TILE)
        alb = _sample(FLOOR_MIPS[scene["floor_tex"]], p[:, 0] / FLOOR_TILE, p[:, 2] / FLOOR_TILE, fp)
        lam = max(0.0, float(np.dot(np.array([0.0, -1.0, 0.0]), lit)))
        out[sel] = alb * scene["floor_tint"] * (scene["ambient"] + scene["diffuse"] * lam)
    for k, wl in enumerate(scene["walls"]):
        sel = hit == k + 1
        if not sel.any():
            continue
        (ax, az), (bx, bz) = wl["p"], wl["q"]
        length = math.hypot(bx - ax, bz - az)
        sx, sz = (bx - ax) / length, (bz - az) / length
        nrm = np.array([-sz, 0.0, sx])
        p = o + t[sel, None] * d[sel]
        s = (p[:, 0] - ax) * sx + (p[:, 2] - az) * sz
        hgt = scene["hc"] - p[:, 1]
        dd = d[sel] @ nrm
        cosi = np.abs(dd) / dn[sel]
        fp = (t[sel] * dn[sel] / FOCAL / 2.0) / np.maximum(cosi, 0.15) * (512.0 / WALL_TILE)
        alb = _sample(WALL_MIPS[wl["tex"]], (s + wl["uoff"]) / WALL_TILE, hgt / WALL_TILE, fp)
        facing = np.where(dd[:, None] > 0, -nrm[None, :], nrm[None, :])
        lam = np.maximum(0.0, facing @ lit)
        out[sel] = alb * wl["tint"] * (scene["ambient"] + scene["diffuse"] * lam)
    return out


def render_pair(scene):
    """Returns I_L, I_R (uint8, 128x128) and the left camera's z-depth at pixel centres (float32, inf = no hit)."""
    rot = _rotation(scene["pitch"], scene["roll"])
    vv, uu = np.mgrid[0:H, 0:W].astype(np.float64)
    imgs = []
    for o in (np.zeros(3), rot @ np.array([BASE, 0.0, 0.0])):
        acc = np.zeros(H * W)
        for du, dv in ((-0.25, -0.25), (0.25, -0.25), (-0.25, 0.25), (0.25, 0.25)):
            dc = np.stack([(uu + du - CX) / FOCAL, (vv + dv - CY) / FOCAL, np.ones_like(uu)], -1).reshape(-1, 3)
            dw = dc @ rot.T
            t, hit = _trace(scene, o, dw)
            acc += _shade(scene, o, dw, t, hit)
        imgs.append(np.clip(np.round(255.0 * acc / 4.0), 0, 255).astype(np.uint8).reshape(H, W))
    dc = np.stack([(uu - CX) / FOCAL, (vv - CY) / FOCAL, np.ones_like(uu)], -1).reshape(-1, 3)
    t, _ = _trace(scene, np.zeros(3), dc @ rot.T)
    return imgs[0], imgs[1], t.reshape(H, W).astype(np.float32)


def pool25(z):
    """Spec: 32x32 ground truth = 25th percentile of each 4x4 block (non-finite -> 1e4 first, so no NaN)."""
    z = np.where(np.isfinite(z), z, 1e4).astype(np.float64)
    blocks = z.reshape(32, 4, 32, 4).transpose(0, 2, 1, 3).reshape(32, 32, 16)
    return np.percentile(blocks, 25, axis=-1).astype(np.float32)


def _make(args):
    seed0, n = args
    il = np.empty((n, H, W), np.uint8)
    ir = np.empty((n, H, W), np.uint8)
    z32 = np.empty((n, 32, 32), np.float32)
    kinds = []
    for i in range(n):
        rng = np.random.default_rng(seed0 + i)
        sc = random_scene(rng)
        il[i], ir[i], zf = render_pair(sc)
        z32[i] = pool25(zf)
        kinds.append(sc["kind"])
    return il, ir, z32, kinds


def build(path, seed0, n, procs):
    chunk = 50
    jobs = [(seed0 + k, min(chunk, n - k)) for k in range(0, n, chunk)]
    t0 = time.time()
    with Pool(procs) as pool:
        parts = pool.map(_make, jobs)
    il = np.concatenate([p[0] for p in parts])
    ir = np.concatenate([p[1] for p in parts])
    z32 = np.concatenate([p[2] for p in parts])
    kinds = sum([p[3] for p in parts], [])
    np.savez(path, il=il, ir=ir, z32=z32, kinds=np.array(kinds))
    valid = (z32 >= 0.24) & (z32 <= 10.0)
    print(f"{path}: {n} pairs in {time.time() - t0:.0f}s, valid px {valid.mean():.2%}, "
          f"fg(<=2m) px {((z32 <= 2.0) & valid).mean():.2%}", flush=True)


def selftest():
    """Fronto-parallel wall at Z: the right image must equal the left one shifted by f*B/Z px."""
    for zw in (0.5, 1.0, 2.0):
        sc = dict(kind="test", walls=[dict(p=(-5.0, zw), q=(5.0, zw), tex=0, tint=1.0, uoff=0.0)], hc=0.6,
                  pitch=0.0, roll=0.0, floor_tex=0, floor_tint=1.0, light=np.array([0.0, -0.7, -0.7]),
                  diffuse=0.5, ambient=0.5, sky=0.8)
        il, ir, z = render_pair(sc)
        rows = slice(50, 70)
        a = il[rows].astype(np.float64)
        b = ir[rows].astype(np.float64)
        errs = []
        for s in range(0, 60):
            errs.append(np.mean((a[:, 64:110] - b[:, 64 - s:110 - s]) ** 2))
        s_best = int(np.argmin(errs))
        print(f"wall Z={zw}: z-depth centre {z[50, 64]:.4f}, expected shift {FB / zw:.2f} px, best integer shift "
              f"{s_best} px (mse {errs[s_best]:.1f} vs {np.median(errs):.1f} median)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/stereo_synth")
    ap.add_argument("--train", type=int, default=20000)
    ap.add_argument("--val", type=int, default=2000)
    ap.add_argument("--test", type=int, default=2000)
    ap.add_argument("--procs", type=int, default=10)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
    else:
        os.makedirs(a.out, exist_ok=True)
        build(os.path.join(a.out, "test.npz"), 2_000_000, a.test, a.procs)
        build(os.path.join(a.out, "val.npz"), 1_000_000, a.val, a.procs)
        build(os.path.join(a.out, "train.npz"), 0, a.train, a.procs)
