"""
Subsystem A: differentiable Siamese stereo depth estimator (96,001 parameters).

Two rectified 128x128 grayscale cameras, baseline B = 0.14 m, horizontal FOV 1.05 rad (same as the old depth
camera), so f = 64 / tan(0.525) = 110.49 px and f*B = 15.469 m*px. Pipeline:

  1. Weight-shared feature extractor F (92,672 params):
     Conv(1->32, 3x3) ReLU, AvgPool 2, Conv(32->64, 3x3) ReLU, AvgPool 2, Conv(64->128, 3x3) ReLU -> (128, 32, 32).
  2. Channel-wise L2 normalisation, then a 1-D correlation volume over D = 17 disparities (d = 0..16 at 1/4 res):
     C(y, x, d) = <f_L(y, x), f_R(y, x - d)>, 0 where x - d < 0 (masked to -inf before the softmax).
  3. Soft-argmax with inverse temperature tau: P = softmax_d(tau * C), D_hat = sum_d d * P.
  4. Refinement MLP over V = [C, D_hat] (18 channels, 1x1 convs 18->64->32->1, GELU, Softplus; 3,329 params),
     metric depth Z = clip(f*B / (4 * D_tilde + 1e-4), 0.10, 10.0) and the RL input Z_tilde = exp(-0.5 Z).

tau is a buffer, not a parameter: Stage 0 training anneals it 1 -> 8 over the first epochs (set_tau).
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


def depth_to_disparity(z: torch.Tensor) -> torch.Tensor:
    """Metric depth (m) -> disparity in feature-map pixels (1/4 res), clipped to [0, D_MAX]."""
    return torch.clamp(FB / (4.0 * torch.clamp(z, min=1e-3)), 0.0, float(D_MAX))


def disparity_to_depth(d: torch.Tensor) -> torch.Tensor:
    return torch.clamp(FB / (4.0 * d + 1e-4), Z_MIN, Z_MAX)


class StereoFeatureExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        x = F.avg_pool2d(F.relu(self.conv1(img)), 2)
        x = F.avg_pool2d(F.relu(self.conv2(x)), 2)
        return F.relu(self.conv3(x))                           # (B, 128, 32, 32)


def correlation_volume(f_l: torch.Tensor, f_r: torch.Tensor, n_disp: int = N_DISP):
    """Returns (C, valid): C (B, D, H, W) cosine similarities (0 where invalid), valid (1, D, 1, W) bool."""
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


class StereoDepthEstimator(nn.Module):
    def __init__(self, tau: float = 8.0):
        super().__init__()
        self.features = StereoFeatureExtractor()
        self.refine = nn.Sequential(
            nn.Conv2d(N_DISP + 1, 64, 1), nn.GELU(),
            nn.Conv2d(64, 32, 1), nn.GELU(),
            nn.Conv2d(32, 1, 1), nn.Softplus(),
        )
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
        f = F.normalize(f.float(), dim=1, eps=1e-8)
        f_l, f_r = f[:b], f[b:]
        cost, valid = correlation_volume(f_l, f_r)
        logits = (self.tau * cost).masked_fill(~valid, float("-inf"))
        prob = torch.softmax(logits, dim=1)
        d_hat = (prob * self.disp_values).sum(1, keepdim=True)          # (B, 1, 32, 32)
        d_tilde = self.refine(torch.cat([cost, d_hat], 1))              # (B, 1, 32, 32)
        z = disparity_to_depth(d_tilde)
        return {"cost": cost, "prob": prob, "d_hat": d_hat, "d_tilde": d_tilde, "z": z,
                "z_tilde": torch.exp(-0.5 * z)}

    @torch.no_grad()
    def z_tilde_u8(self, img_l: torch.Tensor, img_r: torch.Tensor) -> torch.Tensor:
        """What rollouts store in replay: round(255 * exp(-0.5 Z)) as (B, 32, 32) uint8 (1 KiB per step)."""
        zt = self.forward(img_l, img_r)["z_tilde"][:, 0]
        return torch.round(255.0 * zt).clamp(0, 255).to(torch.uint8)
