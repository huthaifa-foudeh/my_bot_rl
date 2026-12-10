"""
Stage-0 check of the spec's stereo network (docs/specification/) on the synthetic pairs of synth_stereo.py.

Trains one variant with exactly the spec's loss, schedule and augmentations, logs divergence signals (non-finite
loss, gradient norm, dead feature vectors) and evaluates the spec's graduation gate on the held-out test split.

Variants (everything else identical):
  spec    the spec as written (= model_v3/stereo.py, weights-equivalence checked at start): ReLU on the last feature
          layer, pixel-wise 1x1 refinement MLP regressing the absolute disparity through a Softplus.
  linear  spec, but no ReLU on the last feature layer (features use the whole sphere, cosine in [-1, 1]).
  fixed   linear features + a small spatial residual refinement (3x3 convs, dilation 1/2/4, left-feature context):
          D_tilde = D_hat + delta.

    python3 tools/stereo_check/stage0_check.py --data /tmp/stereo_synth --variant spec
"""

import argparse
import importlib.util
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
_spec = importlib.util.spec_from_file_location(
    "stereo", os.path.join(REPO, "ros2_ws/src/my_bot_rl/my_bot_rl/model_v3/stereo.py"))
stereo = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(stereo)
FB, N_DISP, D_MAX = stereo.FB, stereo.N_DISP, stereo.D_MAX
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def fast_correlation(f_l, f_r, n_disp=N_DISP):
    """Same output as stereo.correlation_volume (checked at start), but one batched matmul per image row plus a
    gather instead of 17 shifted full-size products: ~3x faster training on the 1660 Ti, identical math."""
    b, c, h, w = f_l.shape
    full = torch.bmm(f_l.permute(0, 2, 3, 1).reshape(b * h, w, c),
                     f_r.permute(0, 2, 1, 3).reshape(b * h, c, w))          # [bh, x, x'] = <f_l(x), f_r(x')>
    idx = torch.arange(w, device=f_l.device).view(w, 1) - torch.arange(n_disp, device=f_l.device).view(1, n_disp)
    valid = idx >= 0                                                         # (W, D): x - d >= 0
    g = full.gather(2, idx.clamp(min=0).unsqueeze(0).expand(b * h, w, n_disp)) * valid.unsqueeze(0)
    return (g.view(b, h, w, n_disp).permute(0, 3, 1, 2).contiguous(),
            valid.t().reshape(1, n_disp, 1, w))


class Variant(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        if kind in ("spec", "linear"):
            self.refine = nn.Sequential(nn.Conv2d(N_DISP + 1, 64, 1), nn.GELU(), nn.Conv2d(64, 32, 1), nn.GELU(),
                                        nn.Conv2d(32, 1, 1), nn.Softplus())
        else:
            self.ctx = nn.Conv2d(128, 16, 1)
            self.refine = nn.Sequential(
                nn.Conv2d(N_DISP + 1 + 16, 32, 3, padding=1), nn.GELU(),
                nn.Conv2d(32, 32, 3, padding=2, dilation=2), nn.GELU(),
                nn.Conv2d(32, 32, 3, padding=4, dilation=4), nn.GELU(),
                nn.Conv2d(32, 1, 3, padding=1))
            nn.init.zeros_(self.refine[-1].weight)
            nn.init.zeros_(self.refine[-1].bias)
        self.register_buffer("tau", torch.tensor(8.0))
        self.register_buffer("dv", torch.arange(N_DISP, dtype=torch.float32).view(1, N_DISP, 1, 1))

    def forward(self, il, ir):
        b = il.shape[0]
        x = torch.cat([il, ir], 0)
        x = F.avg_pool2d(F.relu(self.conv1(x)), 2)
        x = F.avg_pool2d(F.relu(self.conv2(x)), 2)
        f = self.conv3(x)
        if self.kind == "spec":
            f = F.relu(f)
        fn = F.normalize(f, dim=1, eps=1e-8)
        cost, valid = fast_correlation(fn[:b], fn[b:])
        prob = torch.softmax((self.tau * cost).masked_fill(~valid, float("-inf")), 1)
        d_hat = (prob * self.dv).sum(1, keepdim=True)
        if self.kind in ("spec", "linear"):
            d_tilde = self.refine(torch.cat([cost, d_hat], 1))
        else:
            d_tilde = d_hat + self.refine(torch.cat([cost, d_hat / D_MAX, self.ctx(f[:b])], 1))
        z = stereo.disparity_to_depth(d_tilde.clamp(min=0.0))
        return {"d_hat": d_hat, "d_tilde": d_tilde, "z": z, "fnorm": f.norm(dim=1)}


def check_spec_equivalence():
    fl = F.normalize(torch.randn(3, 128, 32, 32, device=dev), dim=1)
    fr = F.normalize(torch.randn(3, 128, 32, 32, device=dev), dim=1)
    c_ref, v_ref = stereo.correlation_volume(fl, fr)
    c_new, v_new = fast_correlation(fl, fr)
    assert torch.equal(v_ref, v_new) and float((c_ref - c_new).abs().max()) < 1e-5
    ref = stereo.StereoDepthEstimator().to(dev).eval()
    v = Variant("spec").to(dev).eval()
    sd = {k.replace("features.", ""): t for k, t in ref.state_dict().items()}
    missing = v.load_state_dict(sd, strict=False)
    il, ir = torch.rand(2, 1, 128, 128, device=dev), torch.rand(2, 1, 128, 128, device=dev)
    with torch.no_grad():
        a, b = ref(il, ir), v(il, ir)
    diff = float((a["d_tilde"] - b["d_tilde"]).abs().max())
    n_ref = sum(p.numel() for p in ref.parameters())
    n_v = sum(p.numel() for p in v.parameters())
    print(f"spec variant == model_v3.StereoDepthEstimator: max |dD| {diff:.2e}, params {n_v} vs {n_ref}, "
          f"unmatched keys {missing.unexpected_keys}", flush=True)
    assert diff < 1e-4 and n_v == n_ref == 96001


def load(path):
    d = np.load(path)
    return (torch.from_numpy(d["il"]).to(dev), torch.from_numpy(d["ir"]).to(dev),
            torch.from_numpy(d["z32"]).to(dev).unsqueeze(1))


def targets(z_gt):
    m = (z_gt >= 0.24) & (z_gt <= 10.0)
    d_gt = (FB / (4.0 * z_gt.clamp(min=1e-3))).clamp(0.0, float(D_MAX))
    return d_gt, m


def stereo_loss(out, d_gt, z_gt, m):
    """L_stereo of the spec, masks applied by indexing (never NaN * 0)."""
    dt, dh, z = out["d_tilde"], out["d_hat"], out["z"]
    l_main = F.smooth_l1_loss(dt[m], d_gt[m], beta=0.5)
    xcol = torch.arange(dt.shape[-1], device=dt.device, dtype=dt.dtype).view(1, 1, 1, -1)
    m2 = m & (xcol >= d_gt)
    l_hat = F.smooth_l1_loss(dh[m2], d_gt[m2], beta=0.5)
    l_exp = F.l1_loss(torch.exp(-0.5 * z[m]), torch.exp(-0.5 * z_gt[m]))
    mx = m[..., :, 1:] & m[..., :, :-1]
    my = m[..., 1:, :] & m[..., :-1, :]
    l_grad = (F.l1_loss((dt[..., :, 1:] - dt[..., :, :-1])[mx], (d_gt[..., :, 1:] - d_gt[..., :, :-1])[mx])
              + F.l1_loss((dt[..., 1:, :] - dt[..., :-1, :])[my], (d_gt[..., 1:, :] - d_gt[..., :-1, :])[my]))
    total = l_main + 0.40 * l_hat + 0.25 * l_exp + 0.10 * l_grad
    return total, {"main": float(l_main), "hat": float(l_hat), "exp": float(l_exp), "grad": float(l_grad)}


def augment(L, R):
    """Spec 3.1: independent L/R brightness+contrast +/-15 %, asymmetric gamma, noise sigma in [0.005, 0.03],
    vertical epipolar jitter +/-0.5 px and random rectangular occlusions on I_R."""
    b = L.shape[0]

    def photo(x):
        c = torch.empty(b, 1, 1, 1, device=dev).uniform_(0.85, 1.15)
        g = torch.empty(b, 1, 1, 1, device=dev).uniform_(0.85, 1.15)
        gam = torch.empty(b, 1, 1, 1, device=dev).uniform_(0.8, 1.25)
        mu = x.mean((2, 3), keepdim=True)
        return (((x - mu) * c + mu) * g).clamp(1e-4, 1.0) ** gam

    L, R = photo(L), photo(R)
    theta = torch.zeros(b, 2, 3, device=dev)
    theta[:, 0, 0] = 1.0
    theta[:, 1, 1] = 1.0
    theta[:, 1, 2] = torch.empty(b, device=dev).uniform_(-0.5, 0.5) * 2.0 / R.shape[-2]
    R = F.grid_sample(R, F.affine_grid(theta, list(R.shape), align_corners=False), mode="bilinear",
                      padding_mode="border", align_corners=False)
    for i in torch.nonzero(torch.rand(b) < 0.5).flatten().tolist():
        for _ in range(random.randint(1, 2)):
            h, w = random.randint(6, 40), random.randint(6, 40)
            y0, x0 = random.randint(0, 128 - h), random.randint(0, 128 - w)
            R[i, :, y0:y0 + h, x0:x0 + w] = random.random()
    L = L + torch.randn_like(L) * torch.empty(b, 1, 1, 1, device=dev).uniform_(0.005, 0.03)
    R = R + torch.randn_like(R) * torch.empty(b, 1, 1, 1, device=dev).uniform_(0.005, 0.03)
    return L.clamp(0, 1), R.clamp(0, 1)


@torch.no_grad()
def evaluate(model, il, ir, z32, bs=250):
    model.eval()
    acc = {k: 0.0 for k in ("n", "epe", "epe_hat", "o3", "o075", "expz", "n_fg", "mae_fg", "dead")}
    bands = [(0.24, 0.6), (0.6, 1.2), (1.2, 2.0), (2.0, 10.0)]
    bsum = [[0.0, 0] for _ in bands]
    rel = []
    for i in range(0, il.shape[0], bs):
        L = il[i:i + bs].unsqueeze(1).float() / 255.0
        R = ir[i:i + bs].unsqueeze(1).float() / 255.0
        z_gt = z32[i:i + bs]
        d_gt, m = targets(z_gt)
        out = model(L, R)
        e = (out["d_tilde"] - d_gt).abs()[m]
        acc["n"] += e.numel()
        acc["epe"] += float(e.sum())
        acc["epe_hat"] += float((out["d_hat"] - d_gt).abs()[m].sum())
        acc["o3"] += float((e > 3.0).sum())
        acc["o075"] += float((e > 0.75).sum())
        acc["expz"] += float((torch.exp(-0.5 * out["z"]) - torch.exp(-0.5 * z_gt)).abs()[m].sum())
        fg = m & (z_gt <= 2.0)
        acc["n_fg"] += float(fg.sum())
        acc["mae_fg"] += float((out["z"] - z_gt).abs()[fg].sum())
        acc["dead"] += float((out["fnorm"] < 1e-3).float().mean()) * L.shape[0]
        for k, (lo, hi) in enumerate(bands):
            sel = m & (z_gt >= lo) & (z_gt < hi)
            bsum[k][0] += float((out["z"] - z_gt).abs()[sel].sum())
            bsum[k][1] += int(sel.sum())
        rel.append(((out["z"] - z_gt).abs() / z_gt)[m].cpu())
    n = acc["n"]
    res = {"EPE_px": acc["epe"] / n, "EPE_dhat_px": acc["epe_hat"] / n, "outlier_gt3px": acc["o3"] / n,
           "outlier_gt0.75px(=3px full-res)": acc["o075"] / n, "expZ_MAE": acc["expz"] / n,
           "fgMAE_m(Z<=2)": acc["mae_fg"] / max(acc["n_fg"], 1), "dead_feature_frac": acc["dead"] / il.shape[0],
           "median_rel_err": float(torch.cat(rel).median())}
    for (lo, hi), (s, c) in zip(bands, bsum):
        res[f"MAE_m[{lo},{hi})"] = s / max(c, 1)
    model.train()
    return res


@torch.no_grad()
def latency_ms(model, n=300):
    model.eval()
    il = torch.rand(1, 1, 128, 128, device=dev)
    ir = torch.rand(1, 1, 128, 128, device=dev)
    for _ in range(30):
        model(il, ir)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        model(il, ir)
    torch.cuda.synchronize()
    model.train()
    return 1000.0 * (time.perf_counter() - t0) / n


def gate(res, lat):
    return {"a_fgMAE<=0.045m": res["fgMAE_m(Z<=2)"] <= 0.045, "b_EPE<=0.35px": res["EPE_px"] <= 0.35,
            "b_outlier3px<=4%": res["outlier_gt3px"] <= 0.04, "c_expZ_MAE<=0.025": res["expZ_MAE"] <= 0.025,
            "d_latency<=2.5ms(fp32,1660Ti)": lat <= 2.5}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/tmp/stereo_synth")
    ap.add_argument("--variant", default="spec", choices=["spec", "linear", "fixed"])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.backends.cudnn.benchmark = True
    check_spec_equivalence()

    tr = load(os.path.join(a.data, "train.npz"))
    va = load(os.path.join(a.data, "val.npz"))
    te = load(os.path.join(a.data, "test.npz"))
    model = Variant(a.variant).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    n = tr[0].shape[0]
    spe = n // a.bs
    total = a.epochs * spe
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total, eta_min=1e-5)
    print(f"variant {a.variant}: {n_params} params, {n} train pairs, {spe} steps/epoch, {a.epochs} epochs", flush=True)

    hist, step, nonfinite, t0 = [], 0, 0, time.time()
    for ep in range(a.epochs):
        perm = torch.randperm(n, device=dev)
        losses, gnorms = [], []
        for i in range(spe):
            idx = perm[i * a.bs:(i + 1) * a.bs]
            L, R = augment(tr[0][idx].unsqueeze(1).float() / 255.0, tr[1][idx].unsqueeze(1).float() / 255.0)
            z_gt = tr[2][idx]
            d_gt, m = targets(z_gt)
            model.tau.fill_(1.0 + 7.0 * min(1.0, step / (5.0 * spe)))      # spec: tau 1 -> 8 over 5 epochs
            out = model(L, R)
            loss, parts = stereo_loss(out, d_gt, z_gt, m)
            opt.zero_grad(set_to_none=True)
            if not torch.isfinite(loss):
                nonfinite += 1
                sched.step()
                step += 1
                continue
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf")))
            opt.step()
            sched.step()
            step += 1
            losses.append(float(loss))
            gnorms.append(gn)
        params_ok = all(torch.isfinite(p).all() for p in model.parameters())
        v = evaluate(model, *va)
        rec = {"epoch": ep + 1, "loss": float(np.mean(losses)) if losses else float("nan"),
               "grad_norm_median": float(np.median(gnorms)) if gnorms else float("nan"),
               "grad_norm_max": float(np.max(gnorms)) if gnorms else float("nan"),
               "nonfinite_steps": nonfinite, "params_finite": params_ok, "tau": float(model.tau),
               "lr": opt.param_groups[0]["lr"], "val": v, "min": (time.time() - t0) / 60.0}
        hist.append(rec)
        print(f"ep {ep + 1:2d} loss {rec['loss']:.4f} |g| med {rec['grad_norm_median']:.3f} max "
              f"{rec['grad_norm_max']:.1f} nonfinite {nonfinite} tau {rec['tau']:.2f} | val EPE {v['EPE_px']:.3f} "
              f"(D_hat {v['EPE_dhat_px']:.3f}) fgMAE {100 * v['fgMAE_m(Z<=2)']:.1f} cm expZ {v['expZ_MAE']:.4f} "
              f"dead {v['dead_feature_frac']:.3f} | {rec['min']:.1f} min", flush=True)
        if not params_ok:
            print("DIVERGED: non-finite parameters", flush=True)
            break

    res = evaluate(model, *te)
    lat = latency_ms(model)
    g = gate(res, lat)
    out = {"variant": a.variant, "params": n_params, "test": res, "latency_ms_fp32_bs1": lat, "gate": g,
           "history": hist}
    path = os.path.join(a.data, f"result_{a.variant}.json")
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1)
    torch.save(model.state_dict(), os.path.join(a.data, f"model_{a.variant}.pt"))
    print("TEST", json.dumps(res, indent=1))
    print(f"latency {lat:.2f} ms  GATE {json.dumps(g)}", flush=True)


if __name__ == "__main__":
    main()
