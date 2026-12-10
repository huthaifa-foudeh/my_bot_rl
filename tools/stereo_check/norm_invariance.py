"""
Shows what the per-sample normalisations of the spec do to quantities that matter for control, on the v3 encoders
as specified (model_v3/encoders.py), averaged over random initialisations:

  1. critic action encoder Linear(6->64) + LayerNorm: how much does the embedding change when the 6-D action is
     scaled (same direction, different speed/steer amplitude) vs. when its direction changes?
  2. visual encoder (stride-2 convs + GroupNorm): a wall filling the view at 0.3 m vs. 3 m.
  3. polar encoder (circular convs + GroupNorm): the same corridor scan at two widths (all ranges x1 vs x3).

Each line prints 1 - cosine similarity of the two embeddings (0 = indistinguishable), for the spec's module and for
the same module with the normalisation removed from its first layer.

    python3 tools/stereo_check/norm_invariance.py
"""

import importlib.util
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "ros2_ws/src/my_bot_rl"))
_spec = importlib.util.spec_from_file_location(
    "enc", os.path.join(REPO, "ros2_ws/src/my_bot_rl/my_bot_rl/model_v3/encoders.py"))
enc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(enc)


def dist(a, b):
    return float(1.0 - F.cosine_similarity(a, b, dim=-1).mean())


def strip_first_norm(module):
    """Replace the first LayerNorm / GroupNorm found in the module by Identity."""
    for name, child in module.named_modules():
        if isinstance(child, (nn.LayerNorm, nn.GroupNorm)):
            parent = module
            parts = name.split(".")
            for p in parts[:-1]:
                parent = getattr(parent, p)
            setattr(parent, parts[-1], nn.Identity())
            return module
    return module


def main(n_init=20):
    rows = {k: [0.0, 0.0] for k in ("act_scale_0.3x", "act_scale_2x", "act_direction", "vis_wall_0.3m_vs_3m",
                                     "vis_wall_0.3m_vs_1m", "polar_corridor_x1_vs_x3")}
    for seed in range(n_init):
        for j, strip in enumerate((False, True)):
            torch.manual_seed(seed)
            ae = enc.ActionEncoder()
            ve = enc.VisualEncoder()
            pe = enc.PolarEncoder()
            pin = enc.PolarInput()
            if strip:
                strip_first_norm(ae)
                strip_first_norm(ve)
                strip_first_norm(pe)
            with torch.no_grad():
                a = torch.empty(256, 6).uniform_(-1, 1) * torch.tensor([1.0, 0.62] * 3)
                b = torch.empty(256, 6).uniform_(-1, 1) * torch.tensor([1.0, 0.62] * 3)
                rows["act_scale_0.3x"][j] += dist(ae(a), ae(0.3 * a)) / n_init
                rows["act_scale_2x"][j] += dist(ae(a), ae(torch.clamp(2.0 * a, -1, 1))) / n_init
                rows["act_direction"][j] += dist(ae(a), ae(b)) / n_init
                wall = lambda z: torch.full((1, 32, 32), int(round(255 * torch.exp(torch.tensor(-0.5 * z)).item())),
                                            dtype=torch.uint8)
                rows["vis_wall_0.3m_vs_3m"][j] += dist(ve(wall(0.3)), ve(wall(3.0))) / n_init
                rows["vis_wall_0.3m_vs_1m"][j] += dist(ve(wall(0.3)), ve(wall(1.0))) / n_init
                ang = torch.linspace(-torch.pi, torch.pi, 257)[:-1]
                half_w = 0.5
                r = torch.clamp(half_w / torch.abs(torch.sin(ang)).clamp(min=1e-3), max=12.0).unsqueeze(0)
                goal = torch.tensor([[4.0, 0.0]])
                tilt = torch.zeros(1, 2)
                rows["polar_corridor_x1_vs_x3"][j] += dist(pe(pin(r, goal, tilt)),
                                                          pe(pin(torch.clamp(3 * r, max=12.0), goal, tilt))) / n_init
    print(f"{'(1 - cosine) of the two embeddings':40s} {'spec':>8s} {'no 1st norm':>12s}")
    for k, (s, n) in rows.items():
        print(f"{k:40s} {s:8.4f} {n:12.4f}")


if __name__ == "__main__":
    main()
