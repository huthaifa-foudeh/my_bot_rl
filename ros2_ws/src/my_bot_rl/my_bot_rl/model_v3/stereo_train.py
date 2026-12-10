"""
Stage 0 of the v3 spec: standalone training of the stereo network, with the corrections of
docs/specification/REVIEW.md (section 6, items 4-7):

  * ground truth is sanitised before pooling (non-finite depth -> 10 m / 0.1 m) and every mask is applied by indexing;
  * the "fixed" StereoDepthEstimator variant (linear features, spatial residual refinement) is the default;
  * gradients are clipped at a norm of 100 (above every normal batch in the review's runs, below the ReLU spike);
  * the gate is the review's: the spec's (b), (c), (d) and the per-band depth MAE that replaces gate (a); the spec's
    (a) is still reported, under "spec_gate_a", for comparison.

Loss, augmentations and schedule are the spec's (section 3.2): Huber on D_tilde, 0.4 * Huber on D_hat where x >= d,
0.25 * L1 on exp(-0.5 Z), 0.1 * L1 on the disparity gradients; AdamW 1e-3 -> 1e-5 cosine, weight decay 1e-4, batch 64,
tau 1 -> 8 over the first 5 epochs.

Dataset: shards written by scripts/collect_stereo_v3.py, each an .npz with il, ir (N, 128, 128) uint8, z32 (N, 32, 32)
float16 metric depth pooled with the 25th percentile, seed (N,) terrain seed. The split is by terrain seed.
"""

import glob
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from .stereo import D_MAX, FB, StereoDepthEstimator

Z_VALID = (0.24, 10.0)
BANDS = [(0.24, 0.6), (0.6, 1.2), (1.2, 2.0), (2.0, 10.0)]
BAND_GATE_M = {(0.24, 0.6): 0.02, (0.6, 1.2): 0.06, (1.2, 2.0): 0.20}


def pool_depth_25(depth_m: np.ndarray) -> np.ndarray:
    """(N, 128, 128) metric depth from Gazebo (+inf: no hit, -inf: closer than the near clip) -> (N, 32, 32) float32,
    25th percentile of each 4x4 block after replacing non-finite values (the spec's pooling would give NaN)."""
    d = np.nan_to_num(np.asarray(depth_m, dtype=np.float32), nan=10.0, posinf=10.0, neginf=0.10)
    d = np.clip(d, 0.10, 10.0)
    n = d.shape[0]
    blocks = d.reshape(n, 32, 4, 32, 4).transpose(0, 1, 3, 2, 4).reshape(n, 32, 32, 16)
    return np.percentile(blocks, 25, axis=-1).astype(np.float32)


def targets(z_gt: torch.Tensor):
    m = (z_gt >= Z_VALID[0]) & (z_gt <= Z_VALID[1])
    d_gt = (FB / (4.0 * z_gt.clamp(min=1e-3))).clamp(0.0, float(D_MAX))
    return d_gt, m


def stereo_loss(out: dict, d_gt: torch.Tensor, z_gt: torch.Tensor, m: torch.Tensor):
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
    return l_main + 0.40 * l_hat + 0.25 * l_exp + 0.10 * l_grad


def augment(L: torch.Tensor, R: torch.Tensor):
    """Independent L/R brightness and contrast +-15 %, gamma 0.8-1.25, vertical epipolar jitter +-0.5 px on I_R,
    random rectangular occlusions on I_R, Gaussian noise sigma in [0.005, 0.03]."""
    b, dev = L.shape[0], L.device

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
def evaluate(model: StereoDepthEstimator, il, ir, z32, bs: int = 250) -> dict:
    was_training = model.training
    model.eval()
    s = {k: 0.0 for k in ("n", "epe", "epe_hat", "o3", "expz", "n_fg", "mae_fg", "n_strip", "epe_strip")}
    band = {b: [0.0, 0] for b in BANDS}
    for i in range(0, il.shape[0], bs):
        L = il[i:i + bs].unsqueeze(1).float() / 255.0
        R = ir[i:i + bs].unsqueeze(1).float() / 255.0
        z_gt = z32[i:i + bs].unsqueeze(1).float()
        d_gt, m = targets(z_gt)
        out = model(L, R)
        e = (out["d_tilde"] - d_gt).abs()
        s["n"] += float(m.sum())
        s["epe"] += float(e[m].sum())
        s["epe_hat"] += float((out["d_hat"] - d_gt).abs()[m].sum())
        s["o3"] += float((e[m] > 3.0).sum())
        s["expz"] += float((torch.exp(-0.5 * out["z"]) - torch.exp(-0.5 * z_gt)).abs()[m].sum())
        fg = m & (z_gt <= 2.0)
        s["n_fg"] += float(fg.sum())
        s["mae_fg"] += float((out["z"] - z_gt).abs()[fg].sum())
        xcol = torch.arange(32, device=L.device, dtype=d_gt.dtype).view(1, 1, 1, -1)
        strip = m & (xcol < d_gt)
        s["n_strip"] += float(strip.sum())
        s["epe_strip"] += float(e[strip].sum())
        for lo, hi in BANDS:
            sel = m & (z_gt >= lo) & (z_gt < hi)
            band[(lo, hi)][0] += float((out["z"] - z_gt).abs()[sel].sum())
            band[(lo, hi)][1] += int(sel.sum())
    n = max(s["n"], 1.0)
    res = {"EPE_px": s["epe"] / n, "EPE_dhat_px": s["epe_hat"] / n, "outlier_gt3px": s["o3"] / n,
           "expZ_MAE": s["expz"] / n, "fgMAE_m": s["mae_fg"] / max(s["n_fg"], 1.0),
           "left_strip_share": s["n_strip"] / n, "EPE_left_strip_px": s["epe_strip"] / max(s["n_strip"], 1.0)}
    for (lo, hi), (tot, cnt) in band.items():
        res[f"MAE_m[{lo},{hi})"] = tot / max(cnt, 1)
    if was_training:
        model.train()
    return res


def gate(res: dict, latency_ms: float) -> dict:
    """The review's gate (REVIEW.md 3.2 and fix 7): the spec's (b), (c) and (d), with the per-band depth MAE in place
    of the spec's (a). Gate (a), fgMAE <= 4.5 cm over all of 0-2 m, contradicts (b) at the far end (depth error grows
    with Z^2), so it is reported by spec_gate_a() for comparison but does not decide the pass."""
    g = {"b_EPE<=0.35px": res["EPE_px"] <= 0.35, "b_outliers3px<=4%": res["outlier_gt3px"] <= 0.04,
         "c_expZ_MAE<=0.025": res["expZ_MAE"] <= 0.025, "d_latency<=2.5ms": latency_ms <= 2.5}
    for (lo, hi), lim in BAND_GATE_M.items():
        g[f"band_MAE[{lo},{hi})<={100 * lim:.0f}cm"] = res[f"MAE_m[{lo},{hi})"] <= lim
    return g


def spec_gate_a(res: dict) -> dict:
    """The specification's original gate (a), for information."""
    return {"a_fgMAE<=4.5cm": bool(res["fgMAE_m"] <= 0.045), "fgMAE_m": float(res["fgMAE_m"])}


@torch.no_grad()
def latency_ms(model: StereoDepthEstimator, device, n: int = 300) -> float:
    model.eval()
    il = torch.rand(1, 1, 128, 128, device=device)
    ir = torch.rand(1, 1, 128, 128, device=device)
    for _ in range(30):
        model(il, ir)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        model(il, ir)
    if device.type == "cuda":
        torch.cuda.synchronize()
    model.train()
    return 1000.0 * (time.perf_counter() - t0) / n


def load_split(data_dir: str, split: str, device):
    files = sorted(glob.glob(os.path.join(data_dir, f"{split}_*.npz")))
    if not files:
        raise FileNotFoundError(f"no {split}_*.npz shards in {data_dir}")
    il, ir, z = [], [], []
    for f in files:
        d = np.load(f)
        il.append(d["il"])
        ir.append(d["ir"])
        z.append(d["z32"].astype(np.float32))
    return (torch.from_numpy(np.concatenate(il)).to(device), torch.from_numpy(np.concatenate(ir)).to(device),
            torch.from_numpy(np.concatenate(z)).to(device))


def train(data_dir: str, out_path: str, epochs: int = 40, bs: int = 64, init: str = None, variant: str = "fixed",
          clip_norm: float = 100.0, seed: int = 0, log=print) -> dict:
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    tr, va, te = (load_split(data_dir, s, device) for s in ("train", "val", "test"))
    model = StereoDepthEstimator(variant=variant).to(device)
    if init:
        sd = torch.load(init, map_location=device)
        if any(k.startswith("features.") for k in sd):
            model.load_state_dict(sd)
        else:
            model.load_stage0_state_dict(sd)
        log(f"initialised from {init}")
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    n = tr[0].shape[0]
    spe = n // bs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * spe, eta_min=1e-5)
    log(f"stereo Stage 0: variant {variant}, {sum(p.numel() for p in model.parameters())} params, train {n} / val "
        f"{va[0].shape[0]} / test {te[0].shape[0]} pairs, {spe} steps/epoch, {epochs} epochs")
    hist, step, t0, best = [], 0, time.time(), (float("inf"), None)
    for ep in range(epochs):
        perm = torch.randperm(n, device=device)
        losses, gnorms, skipped = [], [], 0
        for i in range(spe):
            idx = perm[i * bs:(i + 1) * bs]
            L, R = augment(tr[0][idx].unsqueeze(1).float() / 255.0, tr[1][idx].unsqueeze(1).float() / 255.0)
            z_gt = tr[2][idx].unsqueeze(1)
            d_gt, m = targets(z_gt)
            model.set_tau(1.0 + 7.0 * min(1.0, step / (5.0 * spe)) if not init else 8.0)
            loss = stereo_loss(model(L, R), d_gt, z_gt, m)
            opt.zero_grad(set_to_none=True)
            if torch.isfinite(loss):
                loss.backward()
                gnorms.append(float(torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)))
                opt.step()
                losses.append(float(loss))
            else:
                skipped += 1
            sched.step()
            step += 1
        v = evaluate(model, *va)
        rec = {"epoch": ep + 1, "loss": float(np.mean(losses)) if losses else float("nan"),
               "grad_norm_max": float(np.max(gnorms)) if gnorms else float("nan"), "nonfinite": skipped,
               "val": v, "min": (time.time() - t0) / 60.0}
        hist.append(rec)
        log(f"ep {ep + 1:2d} loss {rec['loss']:.4f} |g|max {rec['grad_norm_max']:.1f} nonfinite {skipped} | val EPE "
            f"{v['EPE_px']:.3f} strip {v['EPE_left_strip_px']:.3f} fgMAE {100 * v['fgMAE_m']:.1f} cm expZ "
            f"{v['expZ_MAE']:.4f} | {rec['min']:.1f} min")
        if v["EPE_px"] < best[0]:
            best = (v["EPE_px"], {k: t.detach().clone() for k, t in model.state_dict().items()})
    model.load_state_dict(best[1])
    res = evaluate(model, *te)
    lat = latency_ms(model, device)
    g = gate(res, lat)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    torch.save(model.state_dict(), out_path)
    report = {"variant": variant, "data": data_dir, "init": init, "test": res, "latency_ms": lat, "gate": g,
              "passed": all(g.values()), "spec_gate_a": spec_gate_a(res), "history": hist}
    with open(os.path.splitext(out_path)[0] + "_report.json", "w") as fh:
        json.dump(report, fh, indent=1)
    log(f"TEST {json.dumps(res)}")
    log(f"latency {lat:.2f} ms  GATE {json.dumps(g)}  -> {'PASSED' if report['passed'] else 'NOT PASSED'}")
    return report
