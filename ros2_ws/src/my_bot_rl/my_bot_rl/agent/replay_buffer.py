"""
Memory-Efficient Ring Replay Buffer (v2 — 96-Token Recurrent Memory + 16-D Proprioception + 4-Step TBPTT).

Stores:
  - depth       : (cap, 128, 128) uint8
  - lidar       : (cap, 256)      float16
  - goal        : (cap, 2)        float32
  - tilt        : (cap, 2)        float32
  - proprio     : (cap, 16)       float32  (actuators + 4 wheel omegas + 2 front steer angles)
  - mem         : (cap, 4, 256)   float16  (Actor recurrent memory input entering step t)
  - action      : (cap, 6)        float32
  - full_teacher_u: (cap, 20)     float32
  - reward      : (cap, 48)       float32
  - done        : (cap,)          float32
  - next_idx    : (cap,)          int32
  - valid       : (cap,)          bool

Supports both:
  1. sample(batch_size)      -> 1-step transitions for Twin Critic Bellman updates
  2. sample_seq4(batch_size) -> contiguous 4-step trajectories (t0 -> t1 -> t2 -> t3) so the gradient
     from 3 steps forward flows backward through M_2 -> M_1 -> M_0 into step 0's memory output!
"""

import json
import os
import numpy as np
import torch

from ..env.nav_env import PROPRIO_DIM
from ..env.reward import REWARD_VEC_DIM
from ..model.transformer import NUM_MEM_TOKENS


class RingReplayBuffer:
    def __init__(self, capacity: int = 60_000, device: str = "cuda"):
        self.capacity = int(capacity)
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        self.depth = np.zeros((self.capacity, 128, 128), dtype=np.uint8)
        self.lidar = np.zeros((self.capacity, 256), dtype=np.float16)
        self.goal = np.zeros((self.capacity, 2), dtype=np.float32)
        self.tilt = np.zeros((self.capacity, 2), dtype=np.float32)
        self.proprio = np.zeros((self.capacity, PROPRIO_DIM), dtype=np.float32)
        self.mem = np.zeros((self.capacity, NUM_MEM_TOKENS, 256), dtype=np.float16)

        self.action = np.zeros((self.capacity, 6), dtype=np.float32)
        self.full_teacher_u = np.zeros((self.capacity, 20), dtype=np.float32)
        self.reward = np.zeros((self.capacity, REWARD_VEC_DIM), dtype=np.float32)
        self.done = np.zeros((self.capacity,), dtype=np.float32)
        self.next_idx = np.zeros((self.capacity,), dtype=np.int32)
        self.valid = np.zeros((self.capacity,), dtype=bool)
        self.ep_success = np.zeros((self.capacity,), dtype=bool)
        self._ep_slots = []

        self.ptr = 0
        self.size = 0

    def _alloc_slot(self) -> int:
        idx = self.ptr
        self.valid[idx] = False
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.capacity, self.size + 1)
        return idx

    def add(
        self,
        depth_u8: np.ndarray,
        lidar_f: np.ndarray,
        goal_xy: np.ndarray,
        tilt_xy: np.ndarray,
        proprio_vec: np.ndarray,
        mem_in: np.ndarray,
        a_exec: np.ndarray,
        reward_vec: np.ndarray,
        next_depth_u8: np.ndarray,
        next_lidar_f: np.ndarray,
        next_goal_xy: np.ndarray,
        next_tilt_xy: np.ndarray,
        next_proprio_vec: np.ndarray,
        next_mem_in: np.ndarray,
        done: bool,
        teacher_u20: np.ndarray = None,
    ):
        idx = self._alloc_slot()
        self.depth[idx] = depth_u8
        self.lidar[idx] = lidar_f.astype(np.float16)
        self.goal[idx] = goal_xy
        self.tilt[idx] = tilt_xy
        self.proprio[idx] = proprio_vec
        self.mem[idx] = np.asarray(mem_in, dtype=np.float16)
        self.action[idx] = a_exec
        if teacher_u20 is not None:
            self.full_teacher_u[idx] = teacher_u20
        else:
            self.full_teacher_u[idx].fill(0.0)
        self.reward[idx] = np.asarray(reward_vec, dtype=np.float32)
        self.done[idx] = 1.0 if done else 0.0

        n_idx = self.ptr
        self.depth[n_idx] = next_depth_u8
        self.lidar[n_idx] = next_lidar_f.astype(np.float16)
        self.goal[n_idx] = next_goal_xy
        self.tilt[n_idx] = next_tilt_xy
        self.proprio[n_idx] = next_proprio_vec
        self.mem[n_idx] = np.asarray(next_mem_in, dtype=np.float16)
        self.valid[n_idx] = False  # Moving ring-head firewall: prevents wrap-around from stitching old/new episodes!
        self.next_idx[idx] = n_idx
        self.valid[idx] = True
        self.ep_success[idx] = False
        self._ep_slots.append(idx)
        if len(self._ep_slots) > 700:
            self._ep_slots = self._ep_slots[-700:]

        if done:
            # Tag all transitions of a goal-reached episode (+12.0 bonus on r_goal[:16]) for 50/50 balanced sampling
            if float(np.mean(self.reward[idx, :16])) > 5.0:
                self.ep_success[self._ep_slots] = True
            self._ep_slots.clear()
            self._alloc_slot()

    def count_valid(self) -> int:
        return int(np.count_nonzero(self.valid))

    def sample(self, batch_size: int) -> dict:
        valid_indices = np.flatnonzero(self.valid)
        chosen = np.random.choice(valid_indices, size=batch_size, replace=(len(valid_indices) < batch_size))
        n_chosen = self.next_idx[chosen]

        return {
            "depth": torch.from_numpy(self.depth[chosen]).to(self.device, non_blocking=True),
            "lidar": torch.from_numpy(self.lidar[chosen].astype(np.float32)).to(self.device, non_blocking=True),
            "goal": torch.from_numpy(self.goal[chosen]).to(self.device, non_blocking=True),
            "tilt": torch.from_numpy(self.tilt[chosen]).to(self.device, non_blocking=True),
            "proprio": torch.from_numpy(self.proprio[chosen]).to(self.device, non_blocking=True),
            "mem": torch.from_numpy(self.mem[chosen].astype(np.float32)).to(self.device, non_blocking=True),
            "action": torch.from_numpy(self.action[chosen]).to(self.device, non_blocking=True),
            "teacher_u": torch.from_numpy(self.full_teacher_u[chosen]).to(self.device, non_blocking=True),
            "reward": torch.from_numpy(self.reward[chosen]).to(self.device, non_blocking=True),
            "done": torch.from_numpy(self.done[chosen]).to(self.device, non_blocking=True),
            "next_depth": torch.from_numpy(self.depth[n_chosen]).to(self.device, non_blocking=True),
            "next_lidar": torch.from_numpy(self.lidar[n_chosen].astype(np.float32)).to(self.device, non_blocking=True),
            "next_goal": torch.from_numpy(self.goal[n_chosen]).to(self.device, non_blocking=True),
            "next_tilt": torch.from_numpy(self.tilt[n_chosen]).to(self.device, non_blocking=True),
            "next_proprio": torch.from_numpy(self.proprio[n_chosen]).to(self.device, non_blocking=True),
            "next_mem": torch.from_numpy(self.mem[n_chosen].astype(np.float32)).to(self.device, non_blocking=True),
        }

    def sample_seq_burnin(self, batch_size: int, burn_in: int = 4, train_steps: int = 2) -> dict:
        """
        Sample a contiguous same-episode window of length L = burn_in + train_steps:
          - Steps 0 .. burn_in-1: R2D2 burn-in prefix (recomputes fresh on-policy M_{t-1} under no_grad)
          - Steps burn_in .. L-1: 1-step-ahead Truncated BPTT pair (t, t+1)
        """
        total_len = int(burn_in) + int(train_steps)
        v = np.flatnonzero(self.valid)
        chains = [v]
        cur = v
        for _ in range(total_len - 1):
            nxt = self.next_idx[cur]
            ok = (self.done[cur] < 0.5) & self.valid[nxt]
            chains = [c[ok] for c in chains]
            cur = nxt[ok]
            chains.append(cur)

        if len(chains[0]) > 0:
            # Strictly UNBIASED uniform sampling so Critic Bellman targets have zero survivorship bias!
            # (Winning-episode self-imitation anchoring is applied strictly on the Actor via ep_success mask.)
            pick = np.random.choice(len(chains[0]), size=batch_size, replace=(len(chains[0]) < batch_size))
            idx_seq = np.stack([c[pick] for c in chains], axis=0)  # (L, B)
        else:
            all_v = np.flatnonzero(self.valid)
            c0 = np.random.choice(all_v, size=batch_size, replace=(len(all_v) < batch_size))
            idx_seq = np.stack([c0 for _ in range(total_len)], axis=0)

        n_idx_seq = self.next_idx[idx_seq]  # (L, B)

        return {
            "burn_in": int(burn_in),
            "train_steps": int(train_steps),
            "mem_in_0": torch.from_numpy(self.mem[idx_seq[0]].astype(np.float32)).to(self.device, non_blocking=True),
            "depth": torch.from_numpy(self.depth[idx_seq]).to(self.device, non_blocking=True),
            "lidar": torch.from_numpy(self.lidar[idx_seq].astype(np.float32)).to(self.device, non_blocking=True),
            "goal": torch.from_numpy(self.goal[idx_seq]).to(self.device, non_blocking=True),
            "tilt": torch.from_numpy(self.tilt[idx_seq]).to(self.device, non_blocking=True),
            "proprio": torch.from_numpy(self.proprio[idx_seq]).to(self.device, non_blocking=True),
            "action": torch.from_numpy(self.action[idx_seq]).to(self.device, non_blocking=True),
            "reward": torch.from_numpy(self.reward[idx_seq]).to(self.device, non_blocking=True),
            "teacher_u": torch.from_numpy(self.full_teacher_u[idx_seq]).to(self.device, non_blocking=True),
            "done": torch.from_numpy(self.done[idx_seq]).to(self.device, non_blocking=True),
            "ep_success": torch.from_numpy(self.ep_success[idx_seq].astype(np.float32)).to(self.device, non_blocking=True),
            "next_depth": torch.from_numpy(self.depth[n_idx_seq]).to(self.device, non_blocking=True),
            "next_lidar": torch.from_numpy(self.lidar[n_idx_seq].astype(np.float32)).to(self.device, non_blocking=True),
            "next_goal": torch.from_numpy(self.goal[n_idx_seq]).to(self.device, non_blocking=True),
            "next_tilt": torch.from_numpy(self.tilt[n_idx_seq]).to(self.device, non_blocking=True),
            "next_proprio": torch.from_numpy(self.proprio[n_idx_seq]).to(self.device, non_blocking=True),
            "next_mem": torch.from_numpy(self.mem[n_idx_seq].astype(np.float32)).to(self.device, non_blocking=True),
        }

    def sample_seq4(self, batch_size: int) -> dict:
        """Drop-in alias returning the R2D2 zero-state burn-in (3) + 4-step BPTT (1.2s) sequence window."""
        return self.sample_seq_burnin(batch_size, burn_in=3, train_steps=4)

    def save(self, dir_path: str) -> int:
        os.makedirs(dir_path, exist_ok=True)
        n = int(self.size)
        if n == 0:
            return 0
        arrays = {
            "depth": self.depth[:n],
            "lidar": self.lidar[:n],
            "goal": self.goal[:n],
            "tilt": self.tilt[:n],
            "proprio": self.proprio[:n],
            "mem": self.mem[:n],
            "action": self.action[:n],
            "full_teacher_u": self.full_teacher_u[:n],
            "reward": self.reward[:n],
            "done": self.done[:n],
            "next_idx": self.next_idx[:n],
            "valid": self.valid[:n],
            "ep_success": self.ep_success[:n],
        }
        for name, arr in arrays.items():
            tmp_p = os.path.join(dir_path, f".{name}.tmp.npy")
            dst_p = os.path.join(dir_path, f"{name}.npy")
            np.save(tmp_p, arr)
            os.replace(tmp_p, dst_p)
        meta_tmp = os.path.join(dir_path, ".meta.tmp.json")
        meta_dst = os.path.join(dir_path, "meta.json")
        with open(meta_tmp, "w", encoding="utf-8") as mf:
            json.dump({"capacity": self.capacity, "size": self.size, "ptr": self.ptr}, mf)
        os.replace(meta_tmp, meta_dst)
        return self.count_valid()

    def load(self, dir_path: str) -> int:
        meta_path = os.path.join(dir_path, "meta.json")
        if not os.path.exists(meta_path):
            return 0
        with open(meta_path, "r", encoding="utf-8") as mf:
            meta = json.load(mf)
        n = min(self.capacity, int(meta.get("size", 0)))
        if n <= 0:
            return 0
        fields = [
            "depth", "lidar", "goal", "tilt", "proprio", "mem",
            "action", "full_teacher_u", "reward", "done", "next_idx", "valid", "ep_success",
        ]
        for name in fields:
            fp = os.path.join(dir_path, f"{name}.npy")
            if os.path.exists(fp):
                arr = np.load(fp)
                m = min(n, len(arr))
                getattr(self, name)[:m] = arr[:m]
        self.size = n
        self.ptr = int(meta.get("ptr", n)) % self.capacity
        self.valid[:n] &= (self.next_idx[:n] >= 0) & (self.next_idx[:n] < self.size)
        return self.count_valid()
