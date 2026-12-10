"""
v3 lighting (stereo cameras see shading, the old depth camera did not).

The spec randomises light azimuth, elevation and ambient per episode. The scene ambient of a running Gazebo world cannot
be changed, so make_v3_world() adds a fixed ambient and a second, shadowless directional "fill" light to the world;
every episode then draws a new sun (azimuth, elevation, intensity) and a new fill intensity, applied to both lights
with the world's light_config service. The fill light carries the ambient part. The levels keep the shadowed cave
floor bright enough for 8-bit grayscale texture (the simulated camera has no auto-exposure).
"""

import math
import os
import random

WORLD_NAME = "obstacle_course"
SERVICE = f"/world/{WORLD_NAME}/light_config"

V3_WORLD_EXTRA = """
    <!-- v3 (terrain/lighting.py): fixed ambient + a shadowless fill light; both lights are redrawn per episode -->
    <scene>
      <ambient>0.40 0.40 0.40 1</ambient>
      <background>0.62 0.68 0.75 1</background>
      <shadows>true</shadows>
    </scene>
    <light type="directional" name="fill">
      <cast_shadows>false</cast_shadows>
      <pose>0 0 10 0 0 0</pose>
      <diffuse>0.15 0.15 0.15 1</diffuse>
      <specular>0 0 0 1</specular>
      <direction>0.1 -0.1 -1.0</direction>
    </light>
"""


def make_v3_world(src_path: str, dst_path: str) -> str:
    """terrain_fast.sdf + V3_WORLD_EXTRA, written atomically to dst_path."""
    with open(src_path, "r", encoding="utf-8") as fh:
        text = fh.read()
    if 'name="fill"' not in text:
        text = text.replace("  </world>", V3_WORLD_EXTRA + "  </world>", 1)
    os.makedirs(os.path.dirname(os.path.abspath(dst_path)), exist_ok=True)
    tmp = f"{dst_path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
    os.replace(tmp, dst_path)
    return dst_path


def random_lights(rng: random.Random) -> dict:
    az = rng.uniform(-math.pi, math.pi)
    el = math.radians(rng.uniform(25.0, 80.0))
    f_tilt, f_az = rng.uniform(0.0, 0.35), rng.uniform(-math.pi, math.pi)
    return {
        "sun_dir": (-math.cos(el) * math.cos(az), -math.cos(el) * math.sin(az), -math.sin(el)),
        "sun": rng.uniform(0.55, 1.05),
        "fill_dir": (f_tilt * math.cos(f_az), f_tilt * math.sin(f_az), -1.0),
        "fill": rng.uniform(0.10, 0.45),
        "sun_az_deg": math.degrees(az), "sun_el_deg": math.degrees(el),
    }


def _lights(p: dict):
    return (("sun", p["sun_dir"], p["sun"], 0.2, True), ("fill", p["fill_dir"], p["fill"], 0.0, False))


def cli_requests(p: dict) -> list:
    """[(service, reqtype, reptype, request text)] for `gz service` (the env calls gz through the CLI)."""
    out = []
    for name, d, i, s, shadows in _lights(p):
        req = (f'name: "{name}", type: DIRECTIONAL, cast_shadows: {str(shadows).lower()}, '
               f"pose: {{position: {{z: 10}}, orientation: {{w: 1}}}}, "
               f"diffuse: {{r: {i:.3f}, g: {i:.3f}, b: {i:.3f}, a: 1}}, "
               f"specular: {{r: {s:.3f}, g: {s:.3f}, b: {s:.3f}, a: 1}}, "
               f"attenuation_constant: 0.9, attenuation_linear: 0.01, attenuation_quadratic: 0.001, range: 1000, "
               f"direction: {{x: {d[0]:.4f}, y: {d[1]:.4f}, z: {d[2]:.4f}}}, intensity: 1")
        out.append((SERVICE, "gz.msgs.Light", "gz.msgs.Boolean", req))
    return out


def light_msgs(p: dict) -> list:
    """The same requests as gz.msgs10 Light messages (gz.transport13 Python bindings)."""
    from gz.msgs10.light_pb2 import Light
    msgs = []
    for name, d, i, s, shadows in _lights(p):
        m = Light()
        m.name = name
        m.type = Light.DIRECTIONAL
        m.cast_shadows = shadows
        m.pose.position.z = 10.0
        m.pose.orientation.w = 1.0
        m.diffuse.r = m.diffuse.g = m.diffuse.b = i
        m.diffuse.a = 1.0
        m.specular.r = m.specular.g = m.specular.b = s
        m.specular.a = 1.0
        m.attenuation_constant, m.attenuation_linear, m.attenuation_quadratic, m.range = 0.9, 0.01, 0.001, 1000.0
        m.direction.x, m.direction.y, m.direction.z = d
        m.intensity = 1.0
        msgs.append(m)
    return msgs
