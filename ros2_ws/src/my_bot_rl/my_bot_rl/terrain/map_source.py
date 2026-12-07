"""
Which training map generator nav_env uses, chosen by an environment variable (default: the Perlin maps, unchanged):

    MY_BOT_RL_MAP_SOURCE=perlin    # perlin.py marching-cubes meshes (default, same as before)
    MY_BOT_RL_MAP_SOURCE=boxmaze   # box_maze.py: same maze graph/phases/meta, walls are <box> primitives
    MY_BOT_RL_MAP_SOURCE=real      # real_places.py: crops of real places (maps/real/*.json)
    MY_BOT_RL_MAP_SOURCE=mix       # random per episode, weights from MY_BOT_RL_MAP_MIX
    MY_BOT_RL_MAP_MIX="boxmaze:0.5,real:0.5"     # default weights for mix (perlin can be added too)
    MY_BOT_RL_REAL_MAPS=hampton_court_maze,...    # optional: only these real maps

Every generator has the signature of perlin.generate_perlin_terrain_episode and returns the same meta keys,
plus "map_source" and "map_kind".
"""

import os
import random

from .perlin import DEFAULT_OUT_DIR as PERLIN_OUT_DIR
from .perlin import generate_perlin_terrain_episode

MAP_SOURCE_ENV = "MY_BOT_RL_MAP_SOURCE"
MAP_MIX_ENV = "MY_BOT_RL_MAP_MIX"
SOURCES = ("perlin", "boxmaze", "real", "mix")
DEFAULT_MIX = "boxmaze:0.5,real:0.5"


def current_map_source() -> str:
    src = os.environ.get(MAP_SOURCE_ENV, "perlin").strip().lower() or "perlin"
    if src not in SOURCES:
        raise ValueError(f"{MAP_SOURCE_ENV}={src!r}: use one of {', '.join(SOURCES)}")
    return src


def parse_mix(text: str = None) -> dict:
    weights = {}
    for item in (text or os.environ.get(MAP_MIX_ENV, DEFAULT_MIX)).split(","):
        if ":" in item:
            k, v = item.split(":", 1)
            k = k.strip().lower()
            if k not in ("perlin", "boxmaze", "real"):
                raise ValueError(f"{MAP_MIX_ENV}: unknown source {k!r}")
            weights[k] = max(0.0, float(v))
    if not any(weights.values()):
        raise ValueError(f"{MAP_MIX_ENV}: all weights are zero")
    return weights


def generate_terrain_episode(
    episode_id: int,
    out_dir: str = None,
    max_height: float = 0.16,
    seed: int = None,
    worker_id: int = None,
    start_idx: int = None,
    pool_size: int = 0,
    phase: int = 1,
    source: str = None,
) -> dict:
    src = (source or current_map_source()).lower()
    if src == "mix":
        weights = parse_mix()
        rng = random.Random(None if seed is None else seed + 101)
        keys = sorted(weights)
        src = rng.choices(keys, weights=[weights[k] for k in keys])[0]
    kwargs = dict(episode_id=episode_id, max_height=max_height, seed=seed, worker_id=worker_id,
                  start_idx=start_idx, pool_size=pool_size, phase=phase)
    if src == "perlin":
        meta = generate_perlin_terrain_episode(out_dir=out_dir or PERLIN_OUT_DIR, **kwargs)
        meta.setdefault("map_source", "perlin")
        meta.setdefault("map_kind", "v1 Perlin Arch" if int(meta.get("phase", phase)) <= 2 else "v2 Organic Maze")
        return meta
    if src == "boxmaze":
        from .box_maze import DEFAULT_OUT_DIR, generate_box_maze_episode
        return generate_box_maze_episode(out_dir=out_dir or DEFAULT_OUT_DIR, **kwargs)
    if src == "real":
        from .real_places import DEFAULT_OUT_DIR, generate_real_place_episode
        return generate_real_place_episode(out_dir=out_dir or DEFAULT_OUT_DIR, **kwargs)
    raise ValueError(f"unknown map source {src!r}")
