#!/usr/bin/env python3
"""
OpenStreetMap -> Gazebo-native map (boxes + cylinders + occupancy grid + roadmap), for small outdoor places.

    source environment/activate_rl.sh
    python3 tools/native_maps/convert_osm.py --preset hampton_court_maze      # one of PRESETS below
    python3 tools/native_maps/convert_osm.py --name my_place --title "..." --lat 21.4840 --lon 39.1870 --size 20
    python3 tools/native_maps/convert_osm.py --preset al_balad_alleys --stats   # tag counts only, no map

Raw OSM data comes from the Overpass API and is cached in ~/.cache/my_bot_rl/osm/<name>.json (re-runs and
--offline use the cache). Output: ros2_ws/src/my_bot_rl/maps/real/<name>.json + <name>.png.

Conversion (crop = a size x size metre square around lat/lon, optionally rotated):
  building=*                         -> solid; a rectangle becomes one oriented box, any other outline a ring of
                                        0.3 m thick wall boxes (the inside is unreachable anyway), 3.0 m high
  barrier=wall/city_wall/retaining_wall -> thin oriented boxes along each segment (0.3-1.0 m thick)
  barrier=fence/guard_rail/handrail  -> 0.08 m boxes; barrier=hedge (line) -> 0.8 m boxes, 2.0 m high;
  barrier=hedge (closed area) / natural=scrub area -> solid
  natural=tree                       -> cylinder (trunk radius from circumference, default 0.20 m), 3.0 m high
  natural=tree_row                   -> a tree every 4 m along the line
  natural=water, amenity=fountain, leisure=swimming_pool (areas)  -> solid, 0.4 m high
  barrier=bollard/block/planter (nodes)                           -> small cylinders / boxes
Everything else (paths, grass, squares) is free floor.

OpenStreetMap data (c) OpenStreetMap contributors, ODbL 1.0 (https://www.openstreetmap.org/copyright).
The converted maps are derived databases: keep the attribution and share them under ODbL.
"""

import argparse
import json
import math
import os
import sys
import time
import urllib.parse
import urllib.request

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO, "ros2_ws", "src", "my_bot_rl"))

from my_bot_rl.terrain import boxworld as bw                                  # noqa: E402
from my_bot_rl.terrain.real_places import build_map_record, write_map        # noqa: E402

OUT_DIR = os.path.join(REPO, "ros2_ws", "src", "my_bot_rl", "maps", "real")
CACHE_DIR = os.path.expanduser("~/.cache/my_bot_rl/osm")
ENDPOINTS = ["https://overpass-api.de/api/interpreter", "https://overpass.kumi.systems/api/interpreter",
             "https://overpass.private.coffee/api/interpreter",
             "https://maps.mail.ru/osm/tools/overpass/api/interpreter"]
LICENSE = "ODbL 1.0"
ATTRIBUTION = "Map data (c) OpenStreetMap contributors"

PRESETS = {
    "hampton_court_maze": dict(
        title="Hampton Court Palace hedge maze (London, UK), outdoor",
        lat=51.40620, lon=-0.33764, size=25.0, rotate=-16.0),        # hedges roughly along x
    "al_balad_alleys": dict(                                        # the densest mapped 25 m window (scan: ~41 %
        title="Al-Balad historic district alleys (Jeddah, Saudi Arabia), outdoor",   # buildings, 84 % of the floor
        lat=21.48682, lon=39.18639, size=25.0, rotate=0.0),          # within 2.5 m of a wall); most of Al-Balad
                                                                     # is still sparsely mapped in OSM
    "muharraq_alleys": dict(                                        # scan: ~40 % buildings, 93 % of the floor
        title="Muharraq old town alleys (Bahrain), outdoor",        # within 2.5 m of a wall
        lat=26.25652, lon=50.61238, size=25.0, rotate=0.0),
    "college_courtyard": dict(                                      # scan: buildings on the sides, trees, walls
        title="College courts and gardens (Cambridge, UK), outdoor",
        lat=52.20682, lon=0.11587, size=25.0, rotate=0.0),
    "campus_courtyard": dict(                                       # KAUST is sparsely mapped: one building
        title="KAUST academic core between the lab buildings (Thuwal, Saudi Arabia), outdoor",   # edge + a tree row
        lat=22.30955, lon=39.10554, size=25.0, rotate=0.0),
}

THICK = {"wall": 0.30, "city_wall": 1.00, "retaining_wall": 0.40, "fence": 0.08, "guard_rail": 0.08,
         "handrail": 0.06, "hedge": 0.70, "hedge_bank": 1.00, "railing": 0.06}
HEIGHT = {"wall": 1.5, "city_wall": 3.0, "retaining_wall": 1.0, "fence": 1.2, "guard_rail": 0.8, "handrail": 1.0,
          "hedge": 2.0, "hedge_bank": 2.0, "railing": 1.0}
KIND = {"wall": "wall", "city_wall": "wall", "retaining_wall": "wall", "fence": "fence", "guard_rail": "fence",
        "handrail": "fence", "railing": "fence", "hedge": "hedge", "hedge_bank": "hedge"}
BUILDING_H = 3.0
TREE_H = 3.0


# ------------------------------------------------------------------------------------------------ data
def overpass(query):
    last = None
    for attempt in range(3):
        for ep in ENDPOINTS:
            try:
                data = urllib.parse.urlencode({"data": query}).encode()
                req = urllib.request.Request(ep, data=data, headers={"User-Agent": "native-maps-converter/1.0"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    return json.load(r), ep
            except Exception as e:                            # noqa: BLE001 - try the next mirror
                last = f"{ep}: {e}"
                print("  overpass retry:", last)
        time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"Overpass failed: {last}")


def fetch(name, lat, lon, radius_m, offline=False):
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.join(CACHE_DIR, f"{name}.json")
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            cached = json.load(f)
        if cached.get("_request") == [lat, lon, radius_m]:
            return cached
    if offline:
        raise FileNotFoundError(f"{path} not cached and --offline given")
    dlat = radius_m / 110540.0
    dlon = radius_m / (111320.0 * math.cos(math.radians(lat)))
    bbox = f"{lat - dlat:.7f},{lon - dlon:.7f},{lat + dlat:.7f},{lon + dlon:.7f}"
    q = (f"[out:json][timeout:90];(way({bbox});node({bbox})[natural];node({bbox})[barrier];"
         f"relation({bbox})[building];);out body;>;out skel qt;")
    res, ep = overpass(q)
    res["_request"] = [lat, lon, radius_m]
    res["_endpoint"] = ep
    res["_fetched"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(res, f)
    return res


# ------------------------------------------------------------------------------------------------ geometry
def clip_polygon(poly, h):
    """Sutherland-Hodgman clip of a polygon to the square [-h, h]^2."""
    def clip(pts, inside, inter):
        out = []
        for i, cur in enumerate(pts):
            prev = pts[i - 1]
            if inside(cur):
                if not inside(prev):
                    out.append(inter(prev, cur))
                out.append(cur)
            elif inside(prev):
                out.append(inter(prev, cur))
        return out

    def ix(a, b, x):
        t = (x - a[0]) / (b[0] - a[0])
        return (x, a[1] + t * (b[1] - a[1]))

    def iy(a, b, y):
        t = (y - a[1]) / (b[1] - a[1])
        return (a[0] + t * (b[0] - a[0]), y)

    pts = list(poly)
    for inside, inter in ((lambda p: p[0] >= -h, lambda a, b: ix(a, b, -h)), (lambda p: p[0] <= h, lambda a, b: ix(a, b, h)),
                          (lambda p: p[1] >= -h, lambda a, b: iy(a, b, -h)), (lambda p: p[1] <= h, lambda a, b: iy(a, b, h))):
        if not pts:
            break
        pts = clip(pts, inside, inter)
    return pts


def clip_segment(a, b, h):
    """Liang-Barsky clip of segment a-b to [-h, h]^2; None if outside."""
    t0, t1 = 0.0, 1.0
    dx, dy = b[0] - a[0], b[1] - a[1]
    for p, q in ((-dx, a[0] + h), (dx, h - a[0]), (-dy, a[1] + h), (dy, h - a[1])):
        if abs(p) < 1e-12:
            if q < 0:
                return None
        else:
            t = q / p
            if p < 0:
                t0 = max(t0, t)
            else:
                t1 = min(t1, t)
    if t0 > t1:
        return None
    return (a[0] + t0 * dx, a[1] + t0 * dy), (a[0] + t1 * dx, a[1] + t1 * dy)


def rect_fit(poly):
    """If a closed outline is (nearly) a rectangle, return (cx, cy, sx, sy, yaw), else None."""
    pts = np.asarray(poly[:-1] if poly[0] == poly[-1] else poly, dtype=float)
    if len(pts) != 4:
        return None
    e = [pts[(i + 1) % 4] - pts[i] for i in range(4)]
    for i in range(4):
        a, b = e[i], e[(i + 1) % 4]
        if abs(np.dot(a, b)) > 0.12 * np.linalg.norm(a) * np.linalg.norm(b):
            return None
    c = pts.mean(axis=0)
    return float(c[0]), float(c[1]), float(np.linalg.norm(e[0])), float(np.linalg.norm(e[1])), \
        float(math.atan2(e[0][1], e[0][0]))


def polygon_area(poly):
    p = np.asarray(poly)
    return 0.5 * abs(np.dot(p[:, 0], np.roll(p[:, 1], 1)) - np.dot(p[:, 1], np.roll(p[:, 0], 1)))


# ------------------------------------------------------------------------------------------------ convert
def convert(name, title, lat, lon, size, rotate_deg, res, offline=False, stats_only=False):
    h = 0.5 * size
    raw = fetch(name, lat, lon, radius_m=h * 1.6 + 15.0, offline=offline)
    els = raw.get("elements", [])
    nodes = {e["id"]: (e["lat"], e["lon"]) for e in els if e["type"] == "node" and "lat" in e}
    ways = {e["id"]: e for e in els if e["type"] == "way"}
    kx = 111320.0 * math.cos(math.radians(lat))
    ky = 110540.0
    cr, sr = math.cos(math.radians(-rotate_deg)), math.sin(math.radians(-rotate_deg))

    def xy(nid):
        la, lo = nodes[nid]
        x, y = (lo - lon) * kx, (la - lat) * ky
        return (cr * x - sr * y, sr * x + cr * y)

    tag_counts = {}
    for e in els:
        for k in ("building", "barrier", "natural", "leisure", "amenity", "highway", "landuse", "man_made"):
            v = e.get("tags", {}).get(k)
            if v:
                tag_counts[f"{k}={v}"] = tag_counts.get(f"{k}={v}", 0) + 1
    print(f"  {len(els)} OSM elements ({raw.get('_endpoint', 'cache')}, {raw.get('_fetched', '')})")
    print("  tags:", ", ".join(f"{k}:{v}" for k, v in sorted(tag_counts.items(), key=lambda kv: -kv[1])[:30]))
    if stats_only:
        return None

    xs, ys = bw.grid_axes(h, h, res)
    occ = np.zeros((len(xs), len(ys)), dtype=bool)
    prims = []
    used = {"buildings": 0, "barriers": 0, "trees": 0, "water": 0, "other": 0}

    def way_pts(w):
        return [xy(n) for n in w.get("nodes", []) if n in nodes]

    def add_solid_polygon(poly, kind, height, as_ring=True):
        cp = clip_polygon(poly[:-1] if poly[0] == poly[-1] else poly, h)
        if len(cp) < 3 or polygon_area(cp) < 0.05:
            return False
        bw.fill_polygon(occ, xs, ys, cp)
        fit = rect_fit(cp + [cp[0]]) if len(cp) == 4 else None
        if fit is not None:
            cx, cy, sx, sy, yaw = fit
            new = [bw.box(cx, cy, sx, sy, yaw, height, kind)]
        else:
            ring = cp + [cp[0]]
            new = [bw.segment_box(a, b, 0.30 if as_ring else 0.2, height, kind)
                   for a, b in zip(ring, ring[1:]) if math.hypot(b[0] - a[0], b[1] - a[1]) > 0.05]
        # the outline boxes are centred on the outline, so they stick out of the polygon by half their thickness:
        # the occupancy grid (starts, goals, roadmap, geodesic reward) must hold them too, not only the inside
        bw.rasterize(new, xs, ys, occ)
        prims.extend(new)
        return True

    def add_line(pts, thick, height, kind):
        added = False
        for a, b in zip(pts, pts[1:]):
            seg = clip_segment(a, b, h)
            if seg is None or math.hypot(seg[1][0] - seg[0][0], seg[1][1] - seg[0][1]) < 0.05:
                continue
            p = bw.segment_box(seg[0], seg[1], thick, height, kind)
            prims.append(p)
            bw.rasterize([p], xs, ys, occ)
            added = True
        return added

    for w in ways.values():
        t = w.get("tags", {})
        pts = way_pts(w)
        if len(pts) < 2:
            continue
        closed = len(pts) >= 4 and w["nodes"][0] == w["nodes"][-1]
        if t.get("building") and closed:
            used["buildings"] += add_solid_polygon(pts, "building", BUILDING_H)
        elif t.get("barrier") in THICK:
            b = t["barrier"]
            if closed and t.get("area") == "yes":           # e.g. a hedge mapped as an area
                used["barriers"] += add_solid_polygon(pts, KIND[b], HEIGHT[b])
            else:
                used["barriers"] += add_line(pts, THICK[b], HEIGHT[b], KIND[b])
        elif closed and (t.get("natural") in ("water", "scrub") or t.get("amenity") == "fountain"
                         or t.get("leisure") == "swimming_pool" or t.get("water")):
            kind = "hedge" if t.get("natural") == "scrub" else "water"
            used["water"] += add_solid_polygon(pts, kind, 0.4 if kind == "water" else 1.5)
        elif t.get("natural") == "tree_row":
            total = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:]))
            for k in range(int(total // 4.0) + 1):
                d, acc = 4.0 * k, 0.0
                for a, b in zip(pts, pts[1:]):
                    L = math.hypot(b[0] - a[0], b[1] - a[1])
                    if acc + L >= d and L > 0:
                        f = (d - acc) / L
                        x, y = a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1])
                        if abs(x) <= h - 0.2 and abs(y) <= h - 0.2:
                            prims.append(bw.cyl(x, y, 0.20, TREE_H, "tree"))
                            bw.rasterize([prims[-1]], xs, ys, occ)
                            used["trees"] += 1
                        break
                    acc += L
    for e in els:
        if e["type"] != "node" or "tags" not in e:
            continue
        t = e["tags"]
        x, y = xy(e["id"]) if e["id"] in nodes else (1e9, 1e9)
        if abs(x) > h - 0.1 or abs(y) > h - 0.1:
            continue
        if t.get("natural") == "tree":
            r = 0.20
            try:
                if "circumference" in t:
                    r = float(t["circumference"].split()[0]) / (2.0 * math.pi)
            except ValueError:
                pass
            prims.append(bw.cyl(x, y, min(0.6, max(0.10, r)), TREE_H, "tree"))
            used["trees"] += 1
        elif t.get("barrier") == "bollard":
            prims.append(bw.cyl(x, y, 0.10, 1.0, "block"))
            used["other"] += 1
        elif t.get("barrier") in ("block", "planter", "jersey_barrier"):
            prims.append(bw.box(x, y, 0.6, 0.6, 0.0, 0.8, "block"))
            used["other"] += 1
        else:
            continue
        bw.rasterize([prims[-1]], xs, ys, occ)
    print("  used:", used, f"-> {len(prims)} primitives")
    named = sorted({w["tags"]["name"] for w in ways.values() if w.get("tags", {}).get("name")
                    and any(abs(x) <= h and abs(y) <= h for x, y in way_pts(w))})
    if named:
        print("  named features in the crop:", "; ".join(named[:12]))
    source = (f"OpenStreetMap via Overpass API, centre {lat:.6f},{lon:.6f}, {size:.0f} m square"
              + (f", rotated {rotate_deg:+.0f} deg" if rotate_deg else "") + f", fetched {raw.get('_fetched', '?')}")
    rec, eroded, main, route = build_map_record(
        name, title, "outdoor", prims, occ, xs, ys, source, LICENSE, ATTRIBUTION,
        notes="Crop edges are closed by artificial perimeter walls in Gazebo.",
        extra={"center_latlon": [lat, lon], "size_m": size, "rotate_deg": rotate_deg, "osm_used": used})
    path = write_map(rec, OUT_DIR, occ, xs, ys, eroded=main, route=route)
    chk = rec["check"]
    print(f"  wrote {path}: free {rec['free_fraction']:.0%}, robot-free {rec['robot_free_fraction']:.0%}, "
          f"{len(rec['nodes_xy'])} roadmap nodes, check {chk}")
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", choices=sorted(PRESETS))
    ap.add_argument("--name")
    ap.add_argument("--title", default="")
    ap.add_argument("--lat", type=float)
    ap.add_argument("--lon", type=float)
    ap.add_argument("--size", type=float, help="crop side in metres (15-25)")
    ap.add_argument("--rotate", type=float, help="rotate the crop (deg, counter-clockwise)")
    ap.add_argument("--res", type=float, default=bw.DEFAULT_RES_M)
    ap.add_argument("--offline", action="store_true", help="use the cached OSM data only")
    ap.add_argument("--stats", action="store_true", help="print OSM tag counts only")
    a = ap.parse_args()
    p = dict(PRESETS.get(a.preset, {}))
    name = a.name or a.preset
    for k in ("title", "lat", "lon", "size", "rotate"):
        v = getattr(a, k)
        if v not in (None, ""):
            p[k] = v
    if not name or p.get("lat") in (None, 0.0):
        ap.error("give --preset or --name/--lat/--lon")
    if not 15.0 <= p.get("size", 20.0) <= 25.0:
        print("  note: the plan asks for 15-25 m crops")
    print(f"== {name}: {p.get('title', '')}")
    convert(name, p.get("title") or name, p["lat"], p["lon"], p.get("size", 20.0), p.get("rotate", 0.0), a.res,
            offline=a.offline, stats_only=a.stats)


if __name__ == "__main__":
    main()
