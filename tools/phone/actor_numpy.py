"""
NumPy-only copy of the v2 96-token memory actor (ActorNetwork in my_bot_rl/model/actor.py).

Runs anywhere NumPy runs, including Android/Termux (`pkg install python-numpy`), so the phone
does not need PyTorch. Weights come from export_numpy_weights.py (actor_weights.npz, ~11 MB).

    actor = NumpyActor("actor_weights.npz")
    mem = actor.init_memory()
    a_exec, mem = actor.step(depth_u8, lidar_256, goal_xy_body, tilt_xy, proprio_16, mem)

Inputs are the same as policy_node.py builds them:
    depth_u8      (128, 128) uint8   exp(-decay * (d - near)) * 255
    lidar_256     (256,) float32     ranges in metres
    goal_xy_body  (2,) float32       goal in robot frame (metres)
    tilt_xy       (2,) float32       [-sin(pitch), sin(roll) * cos(pitch)]
    proprio_16    (16,) float32      see policy_node._build_proprio
Output a_exec (6,) = 3 sub-steps of (motor, steer), plus the next memory (4, 256).
"""

import math

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

F32 = np.float32
_SQRT1_2 = F32(1.0 / math.sqrt(2.0))


def _erf(x):
    # Abramowitz & Stegun 7.1.26, |error| < 1.5e-7 (NumPy has no vectorised erf).
    s = np.sign(x)
    a = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * a)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
               + 0.254829592) * t * np.exp(-a * a)
    return (s * y).astype(F32)


def gelu(x):
    # Exact (erf) GELU, same as torch.nn.functional.gelu default.
    return (0.5 * x * (1.0 + _erf(x * _SQRT1_2))).astype(F32)


def sigmoid(x):
    return (1.0 / (1.0 + np.exp(-x))).astype(F32)


def softmax(x):
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


class NumpyActor:
    MAX_MOTOR = 1.0
    MAX_STEER = 0.62

    def __init__(self, npz_path, alpha_lidar=0.50, c_goal=4.0):
        raw = np.load(npz_path)
        self.p = {k: np.ascontiguousarray(raw[k], dtype=F32) for k in raw.files}
        # Pre-transpose every Linear weight once so each layer is a single x @ W.
        self.wt = {k[:-len(".weight")]: np.ascontiguousarray(v.T)
                   for k, v in self.p.items() if k.endswith(".weight") and v.ndim == 2}
        self.alpha = F32(alpha_lidar)
        self.c_goal = F32(c_goal)
        b = "backbone.depth_encoder."
        self.conv1_w = self.p[b + "conv1.weight"].reshape(16, 9).T.copy()      # (9, 16)
        self.conv1_b = self.p[b + "conv1.bias"]
        self.conv2_w = self.p[b + "conv2.weight"].reshape(256, 144).T.copy()   # (144, 256)
        self.conv2_b = self.p[b + "conv2.bias"]
        angles = np.linspace(-math.pi, math.pi * (255.0 / 256.0), 256, dtype=np.float64)
        self.u_dirs = np.stack([np.cos(angles), np.sin(angles)], axis=-1).astype(F32)  # (256, 2)
        self.k_idx = np.arange(256, dtype=F32)
        self.action_scale = np.array([self.MAX_MOTOR, self.MAX_STEER] * 10, dtype=F32)

    # ---------- building blocks ----------
    def lin(self, x, name, bias=True):
        y = x @ self.wt[name]
        if bias:
            y = y + self.p[name + ".bias"]
        return y.astype(F32)

    def ln(self, x, name, eps=1e-5):
        mu = x.mean(axis=-1, keepdims=True)
        var = ((x - mu) ** 2).mean(axis=-1, keepdims=True)
        return ((x - mu) / np.sqrt(var + eps) * self.p[name + ".weight"] + self.p[name + ".bias"]).astype(F32)

    def ffn(self, x, name):
        h = gelu(self.lin(x, name + ".fc1"))
        h = gelu(self.lin(h, name + ".fc2"))
        return self.lin(h, name + ".fc3")

    def mha(self, xq, xkv, name, heads=6, d_head=128):
        nq, nk = xq.shape[0], xkv.shape[0]
        # Contiguous per-head copies so the batched matmuls below go through BLAS.
        q = np.ascontiguousarray(self.lin(xq, name + ".w_q", bias=False).reshape(nq, heads, d_head).transpose(1, 0, 2))
        k = np.ascontiguousarray(self.lin(xkv, name + ".w_k", bias=False).reshape(nk, heads, d_head).transpose(1, 2, 0))
        v = np.ascontiguousarray(self.lin(xkv, name + ".w_v", bias=False).reshape(nk, heads, d_head).transpose(1, 0, 2))
        attn = softmax((q @ k) * F32(1.0 / math.sqrt(d_head)))
        ctx = (attn @ v).transpose(1, 0, 2).reshape(nq, heads * d_head)
        return self.lin(ctx, name + ".w_o", bias=False)

    # ---------- encoders ----------
    def depth_tokens(self, depth_u8):
        x = depth_u8.astype(F32) * F32(1.0 / 255.0)                            # (128, 128)
        cols = sliding_window_view(np.pad(x, 1), (3, 3)).reshape(128 * 128, 9)
        z1 = gelu(cols @ self.conv1_w + self.conv1_b).reshape(128, 128, 16)
        p1 = z1.reshape(32, 4, 32, 4, 16).mean(axis=(1, 3))                     # (32, 32, 16)
        win = sliding_window_view(np.pad(p1, ((1, 1), (1, 1), (0, 0))), (3, 3), axis=(0, 1))
        cols2 = win.reshape(32 * 32, 16 * 9)                                    # (c, kh, kw) order
        z2 = gelu(cols2 @ self.conv2_w + self.conv2_b).reshape(32, 32, 256)
        return z2.reshape(8, 4, 8, 4, 256).mean(axis=(1, 3)).reshape(64, 256).astype(F32)

    def _circular_gaussian(self, xy, sigma):
        k_star = F32(np.argmax(self.u_dirs @ xy))
        diff = np.abs(self.k_idx - k_star)
        d = np.minimum(diff, 256.0 - diff)
        return np.exp(-(d * d) / (2.0 * sigma * sigma)).astype(F32)

    def goal_tokens(self, goal_xy):
        sigma = np.clip(self.c_goal * np.linalg.norm(goal_xy), 2.0, 64.0)
        return self.lin(self._circular_gaussian(goal_xy, sigma).reshape(8, 32), "backbone.goal_encoder.proj")

    def tilt_tokens(self, tilt_xy):
        k_tilt, s_min, s_max = 10.0, 2.0, 350.0
        theta = math.asin(float(np.clip(np.linalg.norm(tilt_xy), 0.0, 1.0)))
        sigma = np.clip(k_tilt / (theta + k_tilt / s_max), s_min, s_max)
        return self.lin(self._circular_gaussian(tilt_xy, sigma).reshape(8, 32), "backbone.tilt_encoder.proj")

    def lidar_tokens(self, lidar_256):
        r = np.exp(-self.alpha * np.maximum(lidar_256.astype(F32), 0.0)).astype(F32)
        return self.lin(r.reshape(8, 32), "backbone.lidar_encoder.proj")

    def proprio_tokens(self, proprio_16):
        h = gelu(self.lin(proprio_16.astype(F32), "backbone.act_encoder.fc1"))
        return self.lin(h, "backbone.act_encoder.fc2").reshape(4, 256)

    # ---------- full step ----------
    def init_memory(self):
        return self.p["backbone.mem_init"][0].copy()                             # (4, 256)

    def step(self, depth_u8, lidar_256, goal_xy, tilt_xy, proprio_16, mem):
        goal_xy = np.asarray(goal_xy, dtype=F32)
        tilt_xy = np.asarray(tilt_xy, dtype=F32)
        tokens = np.concatenate([
            self.depth_tokens(depth_u8), self.lidar_tokens(lidar_256), self.goal_tokens(goal_xy),
            self.tilt_tokens(tilt_xy), self.proprio_tokens(proprio_16), mem.astype(F32),
        ], axis=0)                                                              # (96, 256)
        x0 = self.ln(tokens, "backbone.ln_in") + self.p["backbone.pos_embed"][0]
        u1 = self.ln(x0 + self.mha(x0, x0, "backbone.mha1"), "backbone.ln1_attn")
        x1 = self.ln(u1 + self.ffn(u1, "backbone.ffn1"), "backbone.ln1_ffn")
        keep = np.concatenate([x1[:64], x1[92:96]], axis=0)                      # (68, 256)
        u2 = self.ln(keep + self.mha(keep, x1, "backbone.mha2"), "backbone.ln2_attn")
        s_t = self.ffn(u2[:64], "backbone.ffn2")[:, 0]                           # (64,)
        u2_mem = u2[64:68]
        z = sigmoid(self.lin(np.concatenate([u2_mem, mem], axis=-1), "backbone.mem_gate"))
        cand = self.ln(self.ffn(u2_mem, "backbone.mem_mlp"), "backbone.ln2_mem")
        mem_out = ((1.0 - z) * mem + z * cand).astype(F32)
        h = gelu(self.lin(s_t, "head.fc1"))
        h = gelu(self.lin(h, "head.hidden.0"))
        h = gelu(self.lin(h, "head.hidden.1"))
        y = np.tanh(self.lin(h, "head.fc_out")) * self.action_scale             # (20,)
        return y[:6].astype(F32), mem_out
