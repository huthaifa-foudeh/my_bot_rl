"""
Run on the laptop (needs the RL env with PyTorch):
    python export_numpy_weights.py <checkpoint.pt> [actor_weights.npz]

Writes the actor weights as a NumPy .npz (training-only mem_aux_head dropped), then checks that
actor_numpy.NumpyActor gives the same actions and memory as the PyTorch actor over a 30-step
rollout with random sensor inputs, and times one NumPy step.
"""

import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_PKG = os.path.join(os.environ.get("MY_BOT_RL_ROOT", os.path.expanduser("~/my_bot_rl")),
                        "ros2_ws", "src", "my_bot_rl")
sys.path.insert(0, REPO_PKG)
sys.path.insert(0, HERE)

from my_bot_rl.model.actor import ActorNetwork                      # noqa: E402
from my_bot_rl.model.transformer import load_compatible_state_dict  # noqa: E402
from actor_numpy import NumpyActor                                  # noqa: E402


def main():
    ckpt = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "actor_weights.npz")

    torch.set_num_threads(1)
    actor = ActorNetwork(mlp_width=256).eval()
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    state = state["actor"] if "actor" in state else state
    info = load_compatible_state_dict(actor, state)
    assert not info["skipped"] and not info["partial"], info

    weights = {k: v.detach().float().numpy() for k, v in actor.state_dict().items()
               if "mem_aux_head" not in k}
    np.savez(out, **weights)
    print(f"wrote {out}: {len(weights)} tensors, {os.path.getsize(out) / 1e6:.1f} MB")

    np_actor = NumpyActor(out)
    rng = np.random.default_rng(0)
    mem_t = actor.init_memory(1)
    mem_n = np_actor.init_memory()
    worst_a = worst_m = 0.0
    ref = {k: [] for k in ("depth", "lidar", "goal", "tilt", "prop", "a_exec")}
    with torch.no_grad():
        for _ in range(30):
            depth = rng.integers(0, 256, (128, 128), dtype=np.uint8)
            lidar = rng.uniform(0.1, 12.0, 256).astype(np.float32)
            goal = rng.uniform(-8, 8, 2).astype(np.float32)
            tilt = rng.uniform(-0.3, 0.3, 2).astype(np.float32)
            prop = rng.uniform(-1, 1, 16).astype(np.float32)
            _, a_t, _, mem_t = actor(torch.from_numpy(depth)[None], torch.from_numpy(lidar)[None],
                                     torch.from_numpy(goal)[None], tilt_input=torch.from_numpy(tilt)[None],
                                     proprio_input=torch.from_numpy(prop)[None], mem_in=mem_t)
            a_n, mem_n = np_actor.step(depth, lidar, goal, tilt, prop, mem_n)
            worst_a = max(worst_a, float(np.abs(a_t[0].numpy() - a_n).max()))
            worst_m = max(worst_m, float(np.abs(mem_t[0].numpy() - mem_n).max()))
            for k, v in zip(ref, (depth, lidar, goal, tilt, prop, a_t[0].numpy())):
                ref[k].append(v)
    print(f"30-step rollout vs PyTorch: max |action diff| = {worst_a:.2e}, max |memory diff| = {worst_m:.2e}")
    assert worst_a < 1e-3 and worst_m < 1e-3, "NumPy port does not match PyTorch"
    ref_path = os.path.join(os.path.dirname(out), "reference_io.npz")
    np.savez_compressed(ref_path, **{k: np.stack(v) for k, v in ref.items()})
    print(f"wrote {ref_path} (PyTorch actions for bench_phone.py to check against)")

    args = (depth, lidar, goal, tilt, prop, mem_n)
    for _ in range(5):
        np_actor.step(*args)
    n = 50
    t0 = time.perf_counter()
    for _ in range(n):
        np_actor.step(*args)
    print(f"NumPy step on this machine: {(time.perf_counter() - t0) / n * 1000:.1f} ms "
          f"(OPENBLAS_NUM_THREADS={os.environ.get('OPENBLAS_NUM_THREADS', 'default')})")


if __name__ == "__main__":
    main()
