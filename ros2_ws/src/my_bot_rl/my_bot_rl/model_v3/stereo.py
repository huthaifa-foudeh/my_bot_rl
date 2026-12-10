"""
Subsystem A: differentiable Siamese stereo depth estimator.

Two rectified 128x128 grayscale cameras, baseline B = 0.14 m, horizontal FOV 1.05 rad (same as the old depth
camera), so f = 64 / tan(0.525) = 110.49 px and f*B = 15.469 m*px. Pipeline:

  1. Weight-shared feature extractor F (92,672 params):
     Conv(1->32, 3x3) ReLU, AvgPool 2, Conv(32->64, 3x3) ReLU, AvgPool 2, Conv(64->128, 3x3) -> (128, 32, 32).
  2. Channel-wise L2 normalisation, then a 1-D correlation volume over D = 17 disparities (d = 0..16 at 1/4 res):
     C(y, x, d) = <f_L(y, x), f_R(y, x - d)>, 0 where x - d < 0 (masked to -inf before the softmax).
  3. Soft-argmax with inverse temperature tau: P = softmax_d(tau * C), D_hat = sum_d d * P.
  4. Refinement to D_tilde, metric depth Z = clip(f*B / (4 * D_tilde + 1e-4), 0.10, 10.0), RL input exp(-0.5 Z).

Two variants (docs/specification/REVIEW.md, sections 3.3 and 3.4):

  "fixed" (default, 123,345 params): no ReLU after conv3, and a spatial residual refinement
      D_tilde = D_hat + R([C, D_hat / 16, ctx(F_L)]), R = four 3x3 convs (dilation 1, 2, 4, 1; 17x17 receptive
      field), ctx = 1x1 conv 128 -> 16 on the left features, last conv zero-initialised (D_tilde = D_hat at start).
      It can extend a surface into the left strip whose match lies outside the right image; on the synthetic Stage-0
      test it reached EPE 0.21 px and a foreground MAE of 2.5 cm.
  "spec" (96,001 params): exactly the specification: ReLU after conv3 and a pixel-wise 1x1 MLP 18->64->32->1 with a
      Softplus output (EPE 0.93 px on the same test).

The weights of tools/stereo_check/stage0_check.py's Variant(kind) load into StereoDepthEstimator(kind) with
load_stage0_state_dict(). tau is a buffer: Stage 0 training anneals it 1 -> 8 over the first epochs (set_tau).
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

IMG_SIZE = 128
FEAT_SIZE = 32
FOV_H_RAD = 1.05
BASELINE_M = 0.14
FOCAL_PX = (IMG_SIZE / 2.0) / math.tan(FOV_H_RAD / 2.0)       # 110.49 px
FB = FOCAL_PX * BASELINE_M                                      # 15.469 m*px
D_MAX = 16                                                      # at 1/4 resolution (64 px full-res)
N_DISP = D_MAX + 1
Z_MIN, Z_MAX = 0.10, 10.0
CTX_CH = 16
VARIANTS = ("fixed", "spec")


def depth_to_disparity(z: torch.Tensor) -> torch.Tensor:
    """Metric depth (m) -> disparity in feature-map pixels (1/4 res), clipped to [0, D_MAX]."""
    return torch.clamp(FB / (4.0 * torch.clamp(z, min=1e-3)), 0.0, float(D_MAX))


def disparity_to_depth(d: torch.Tensor) -> torch.Tensor:
    return torch.clamp(FB / (4.0 * d + 1e-4), Z_MIN, Z_MAX)


class StereoFeatureExtractor(nn.Module):
    def __init__(self, relu_out: bool = False):
        super().__init__()
        self.relu_out = relu_out
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        x = F.avg_pool2d(F.relu(self.conv1(img)), 2)
        x = F.avg_pool2d(F.relu(self.conv2(x)), 2)
        x = self.conv3(x)                                       # (B, 128, 32, 32)
        return F.relu(x) if self.relu_out else x


def correlation_volume_reference(f_l: torch.Tensor, f_r: torch.Tensor, n_disp: int = N_DISP):
    """One shifted product per disparity: the definition, kept to test correlation_volume against."""
    b, _, h, w = f_l.shape
    vols = []
    for d in range(n_disp):
        if d == 0:
            vols.append((f_l * f_r).sum(1))
        else:
            c = (f_l[:, :, :, d:] * f_r[:, :, :, :-d]).sum(1)
            vols.append(F.pad(c, (d, 0)))
    xs = torch.arange(w, device=f_l.device)
    valid = (xs.view(1, 1, 1, w) >= torch.arange(n_disp, device=f_l.device).view(1, n_disp, 1, 1))
    return torch.stack(vols, 1), valid


def correlation_volume(f_l: torch.Tensor, f_r: torch.Tensor, n_disp: int = N_DISP):
    """
    Returns (C, valid): C (B, D, H, W) cosine similarities (0 where invalid), valid (1, D, 1, W) bool.
    One batched matmul per image row plus a gather: same values as correlation_volume_reference, about 3x faster to
    train on a GTX 1660 Ti.
    """
    b, c, h, w = f_l.shape
    full = torch.bmm(f_l.permute(0, 2, 3, 1).reshape(b * h, w, c),
                     f_r.permute(0, 2, 1, 3).reshape(b * h, c, w))          # [bh, x, x'] = <f_l(x), f_r(x')>
    idx = torch.arange(w, device=f_l.device).view(w, 1) - torch.arange(n_disp, device=f_l.device).view(1, n_disp)
    valid = idx >= 0                                                         # (W, D): x - d >= 0
    g = full.gather(2, idx.clamp(min=0).unsqueeze(0).expand(b * h, w, n_disp)) * valid.unsqueeze(0)
    return (g.view(b, h, w, n_disp).permute(0, 3, 1, 2).contiguous(),
            valid.t().reshape(1, n_disp, 1, w))


class StereoDepthEstimator(nn.Module):
    def __init__(self, variant: str = "fixed", tau: float = 8.0):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        self.variant = variant
        self.features = StereoFeatureExtractor(relu_out=(variant == "spec"))
        if variant == "spec":
            self.refine = nn.Sequential(
                nn.Conv2d(N_DISP + 1, 64, 1), nn.GELU(),
                nn.Conv2d(64, 32, 1), nn.GELU(),
                nn.Conv2d(32, 1, 1), nn.Softplus(),
            )
        else:
            self.ctx = nn.Conv2d(128, CTX_CH, 1)
            self.refine = nn.Sequential(
                nn.Conv2d(N_DISP + 1 + CTX_CH, 32, 3, padding=1), nn.GELU(),
                nn.Conv2d(32, 32, 3, padding=2, dilation=2), nn.GELU(),
                nn.Conv2d(32, 32, 3, padding=4, dilation=4), nn.GELU(),
                nn.Conv2d(32, 1, 3, padding=1),
            )
            nn.init.zeros_(self.refine[-1].weight)
            nn.init.zeros_(self.refine[-1].bias)
        self.register_buffer("tau", torch.tensor(float(tau)))
        self.register_buffer("disp_values", torch.arange(N_DISP, dtype=torch.float32).view(1, N_DISP, 1, 1),
                             persistent=False)

    def set_tau(self, tau: float):
        self.tau.fill_(float(tau))

    @staticmethod
    def _prep(img: torch.Tensor) -> torch.Tensor:
        if img.dim() == 3:
            img = img.unsqueeze(1)
        if img.dtype == torch.uint8:
            img = img.float() * (1.0 / 255.0)
        return img

    def forward(self, img_l: torch.Tensor, img_r: torch.Tensor) -> dict:
        """img_l, img_r: (B, 1, 128, 128) or (B, 128, 128), float in [0, 1] or uint8."""
        b = img_l.shape[0]
        f = self.features(torch.cat([self._prep(img_l), self._prep(img_r)], 0))
        fn = F.normalize(f.float(), dim=1, eps=1e-8)
        cost, valid = correlation_volume(fn[:b], fn[b:])
        logits = (self.tau * cost).masked_fill(~valid, float("-inf"))
        prob = torch.softmax(logits, dim=1)
        d_hat = (prob * self.disp_values).sum(1, keepdim=True)          # (B, 1, 32, 32)
        if self.variant == "spec":
            d_tilde = self.refine(torch.cat([cost, d_hat], 1))
        else:
            d_tilde = d_hat + self.refine(torch.cat([cost, d_hat / D_MAX, self.ctx(f[:b].float())], 1))
        z = disparity_to_depth(d_tilde.clamp(min=0.0))
        return {"cost": cost, "prob": prob, "d_hat": d_hat, "d_tilde": d_tilde, "z": z,
                "z_tilde": torch.exp(-0.5 * z), "fnorm": f.norm(dim=1)}

    @torch.no_grad()
    def z_tilde_u8(self, img_l: torch.Tensor, img_r: torch.Tensor) -> torch.Tensor:
        """What rollouts store in replay: round(255 * exp(-0.5 Z)) as (B, 32, 32) uint8 (1 KiB per step)."""
        zt = self.forward(img_l, img_r)["z_tilde"][:, 0]
        return torch.round(255.0 * zt).clamp(0, 255).to(torch.uint8)

    def load_stage0_state_dict(self, sd: dict):
        """Weights saved by tools/stereo_check/stage0_check.py (conv1..3 at top level) -> this module."""
        out = {}
        for k, v in sd.items():
            out[f"features.{k}" if k.split(".")[0] in ("conv1", "conv2", "conv3") else k] = v
        out.pop("dv", None)
        return self.load_state_dict(out, strict=True)
