"""
Splits the Stage-0 test error of each trained variant (model_<variant>.pt from stage0_check.py) by where it comes from:

  matchable    pixels whose match lies inside the right image (x >= d_gt)
  left strip   pixels whose match lies left of the right image's border (x < d_gt): no correct match exists, so the
               network can only guess from context there

and by depth band, in disparity pixels (1/4 resolution) and in metres.

    python3 tools/stereo_check/eval_breakdown.py --data /tmp/stereo_synth
"""

import argparse
import importlib.util
import os

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("stage0_check", os.path.join(HERE, "stage0_check.py"))
s0 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s0)

BANDS = [(0.24, 0.6), (0.6, 1.2), (1.2, 2.0), (2.0, 10.0)]


@torch.no_grad()
def breakdown(model, il, ir, z32, bs=250):
    model.eval()
    keys = ["all", "matchable", "left_strip"] + [f"Z[{lo},{hi})" for lo, hi in BANDS]
    acc = {k: [0.0, 0.0, 0.0] for k in keys}      # sum |d err| px, sum |Z err| m, count
    for i in range(0, il.shape[0], bs):
        L = il[i:i + bs].unsqueeze(1).float() / 255.0
        R = ir[i:i + bs].unsqueeze(1).float() / 255.0
        z_gt = z32[i:i + bs]
        d_gt, m = s0.targets(z_gt)
        out = model(L, R)
        ed = (out["d_tilde"] - d_gt).abs()
        ez = (out["z"] - z_gt).abs()
        xcol = torch.arange(d_gt.shape[-1], device=d_gt.device, dtype=d_gt.dtype).view(1, 1, 1, -1)
        sel = {"all": m, "matchable": m & (xcol >= d_gt), "left_strip": m & (xcol < d_gt)}
        for lo, hi in BANDS:
            sel[f"Z[{lo},{hi})"] = m & (xcol >= d_gt) & (z_gt >= lo) & (z_gt < hi)
        for k, s in sel.items():
            acc[k][0] += float(ed[s].sum())
            acc[k][1] += float(ez[s].sum())
            acc[k][2] += float(s.sum())
    n_all = acc["all"][2]
    return {k: (a[0] / max(a[2], 1), a[1] / max(a[2], 1), a[2] / n_all) for k, a in acc.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/tmp/stereo_synth")
    a = ap.parse_args()
    te = s0.load(os.path.join(a.data, "test.npz"))
    res = {}
    for v in ("spec", "linear", "fixed"):
        p = os.path.join(a.data, f"model_{v}.pt")
        if os.path.exists(p):
            model = s0.Variant(v).to(s0.dev)
            model.load_state_dict(torch.load(p, map_location=s0.dev))
            res[v] = breakdown(model, *te)
    vs = list(res)
    print("| test pixels (share of valid) | " + " | ".join(f"`{v}` EPE px / depth MAE" for v in vs) + " |")
    print("|---|" + "---|" * len(vs))
    for k in res[vs[0]]:
        share = res[vs[0]][k][2]
        label = k if not k.startswith("Z[") else f"matchable, {k}"
        print(f"| {label} ({100 * share:.0f} %) | "
              + " | ".join(f"{res[v][k][0]:.3f} / {100 * res[v][k][1]:.1f} cm" for v in vs) + " |")


if __name__ == "__main__":
    main()
