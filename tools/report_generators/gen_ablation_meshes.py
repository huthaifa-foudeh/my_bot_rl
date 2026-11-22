#!/usr/bin/env python3
"""Generate 25 unseen high-res 20m x 12m Perlin terrain meshes for paired ablation testing."""

import json
import os
import time
from my_bot_rl.terrain.perlin import generate_perlin_terrain_episode

OUT_DIR = "/tmp/ablation_meshes"
os.makedirs(OUT_DIR, exist_ok=True)

manifest = []
t0 = time.time()
for i in range(25):
    seed = 900_001 + i * 137  # Guaranteed brand-new unseen seeds
    start_idx = i % 4         # Balanced across all 4 quadrant starts (7, 6, 6, 6)
    meta = generate_perlin_terrain_episode(
        episode_id=i + 1,
        out_dir=OUT_DIR,
        max_height=0.14,
        seed=seed,
        worker_id=99,
        start_idx=start_idx,
        pool_size=0,
    )
    # Rename to stable per-test filenames so auto-cleanup doesn't remove earlier episodes
    stable_obj = os.path.join(OUT_DIR, f"test_ep{i+1:02d}.obj")
    stable_sdf = os.path.join(OUT_DIR, f"test_ep{i+1:02d}.sdf")
    os.replace(meta["obj_path"], stable_obj)
    with open(meta["sdf_path"], "r", encoding="utf-8") as sf:
        sdf_txt = sf.read().replace(meta["obj_path"], stable_obj)
    with open(stable_sdf, "w", encoding="utf-8") as sf:
        sf.write(sdf_txt)
    if os.path.exists(meta["sdf_path"]):
        os.remove(meta["sdf_path"])

    manifest.append({
        "ep": i + 1,
        "seed": seed,
        "start_idx": meta["start_idx"],
        "start_x": meta["start_x"],
        "start_y": meta["start_y"],
        "start_yaw": meta["start_yaw"],
        "obj_path": stable_obj,
        "sdf_path": stable_sdf,
        "num_triangles": meta["num_triangles"],
        "dead_end_ratio": meta["dead_end_ratio"],
    })
    print(f"  Generated test #{i+1:02d}/25 (seed={seed}, start=#{start_idx}, tris={meta['num_triangles']}, de={meta['dead_end_ratio']:.4f})", flush=True)

with open(os.path.join(OUT_DIR, "manifest.json"), "w", encoding="utf-8") as mf:
    json.dump(manifest, mf, indent=2)
print(f"Done generating 25 unseen test terrains in {time.time() - t0:.1f}s.", flush=True)
