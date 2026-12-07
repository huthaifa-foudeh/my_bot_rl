"""
Run this ON THE PHONE (Termux) to see whether it is fast enough to be the robot's brain.

    pkg install python python-numpy
    python bench_phone.py

Needs actor_numpy.py, actor_weights.npz and reference_io.npz in the same folder.
1. Checks the phone computes the same actions as PyTorch on the laptop (reference_io.npz).
2. Times one network step. The robot asks the network every 0.3 s (3 sub-steps of 0.1 s),
   so anything under ~100 ms per step leaves plenty of room for the rest of the code.
"""

import os
import platform
import time

import numpy as np

from actor_numpy import NumpyActor

HERE = os.path.dirname(os.path.abspath(__file__))

actor = NumpyActor(os.path.join(HERE, "actor_weights.npz"))
ref = np.load(os.path.join(HERE, "reference_io.npz"))

mem = actor.init_memory()
worst = 0.0
for i in range(len(ref["a_exec"])):
    a, mem = actor.step(ref["depth"][i], ref["lidar"][i], ref["goal"][i], ref["tilt"][i], ref["prop"][i], mem)
    worst = max(worst, float(np.abs(a - ref["a_exec"][i]).max()))
print(f"[1] match vs PyTorch over {len(ref['a_exec'])} steps: max diff {worst:.1e} -> "
      f"{'OK' if worst < 1e-3 else 'MISMATCH'}")

args = (ref["depth"][0], ref["lidar"][0], ref["goal"][0], ref["tilt"][0], ref["prop"][0], mem)
for _ in range(5):
    actor.step(*args)
times = []
for _ in range(50):
    t0 = time.perf_counter()
    actor.step(*args)
    times.append((time.perf_counter() - t0) * 1000.0)
times.sort()
print(f"[2] {platform.machine()} numpy {np.__version__}: median {times[25]:.1f} ms, "
      f"worst {times[-1]:.1f} ms per step (budget: 300 ms)")
