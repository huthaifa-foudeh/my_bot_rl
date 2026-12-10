#!/usr/bin/env python3
"""
Stage 0 of v3: train the stereo network on pairs collected in Gazebo (scripts/collect_stereo_v3.py) and check the gate.

    python3 scripts/train_stereo_v3.py --data ~/my_bot_rl/stereo_data/gazebo \
        --out ros2_ws/src/my_bot_rl/checkpoints/stereo_v3.pt \
        --init docs/specification/review_results/model_fixed.pt     # optional: start from the synthetic run

Writes the weights to --out and a JSON report (history, test metrics, gate) next to them.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from my_bot_rl.model_v3.stereo_train import train  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--init", default=None)
    ap.add_argument("--variant", default="fixed", choices=["fixed", "spec"])
    ap.add_argument("--clip-norm", type=float, default=100.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rep = train(os.path.expanduser(a.data), os.path.expanduser(a.out), a.epochs, a.bs, a.init, a.variant,
                a.clip_norm, a.seed, log=lambda s: print(s, flush=True))
    sys.exit(0 if rep["passed"] else 2)


if __name__ == "__main__":
    main()
