"""
Memory-efficient uint8 Ring Replay Buffer for 48-D Decomposed Vector Rewards + Teacher BC Anchor.
Stores 100k transitions in ~1.73 GB RAM.
"""

import json
import os
import numpy as np
import torch

from ..env.reward import REWARD_VEC_DIM


class RingReplayBuffer:
    def __init__(self, capacity: int = 100_000, device: str = "cuda"):
        self.capacity = int(capacity)
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        # Observation storage slots
        self.depth = np.zeros((self.capacity, 128, 128), dtype=np.uint8)
        self.lidar = np.zeros((self.capacity, 256), dtype=np.float16)
        self.goal = np.zeros((self.capacity, 2), dtype=np.float32)
        self.tilt = np.zeros((self.capacity, 2), dtype=np.float32)

        # Transition metadata (48-D decomposed reward vector + 20-D teacher trajectory)
        self.action = np.zeros((self.capacity, 6), dtype=np.float32)
        self.full_teacher_u = np.zeros((self.capacity, 20), dtype=np.float32)
        self.reward = np.zeros((self.capacity, REWARD_VEC_DIM), dtype=np.float32)
        self.done = np.zeros((self.capacity,), dtype=np.float32)
        self.next_idx = np.zeros((self.capacity,), dtype=np.int32)
        self.valid = np.zeros((self.capacity,), dtype=bool)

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
        a_exec: np.ndarray,
        reward_vec: np.ndarray,
        next_depth_u8: np.ndarray,
        next_lidar_f: np.ndarray,
        next_goal_xy: np.ndarray,
        next_tilt_xy: np.ndarray,
        done: bool,
        teacher_u20: np.ndarray = None,
    ):
        idx = self._alloc_slot()
        self.depth[idx] = depth_u8
        self.lidar[idx] = lidar_f.astype(np.float16)
        self.goal[idx] = goal_xy
        self.tilt[idx] = tilt_xy
        self.action[idx] = a_exec
        if teacher_u20 is not None:
            self.full_teacher_u[idx] = teacher_u20
        self.reward[idx] = np.asarray(reward_vec, dtype=np.float32)
        self.done[idx] = 1.0 if done else 0.0

        n_idx = self.ptr
        self.depth[n_idx] = next_depth_u8
        self.lidar[n_idx] = next_lidar_f.astype(np.float16)
        self.goal[n_idx] = next_goal_xy
        self.tilt[n_idx] = next_tilt_xy
        self.next_idx[idx] = n_idx
        self.valid[idx] = True

        if done:
            self._alloc_slot()

    def count_valid(self) -> int:
        return int(np.count_nonzero(self.valid))

    def sample(self, batch_size: int):
        valid_indices = np.flatnonzero(self.valid)
        chosen = np.random.choice(valid_indices, size=batch_size, replace=(len(valid_indices) < batch_size))
        n_chosen = self.next_idx[chosen]

        batch = {
            "depth": torch.from_numpy(self.depth[chosen]).to(self.device, non_blocking=True),
            "lidar": torch.from_numpy(self.lidar[chosen].astype(np.float32)).to(self.device, non_blocking=True),
            "goal": torch.from_numpy(self.goal[chosen]).to(self.device, non_blocking=True),
            "tilt": torch.from_numpy(self.tilt[chosen]).to(self.device, non_blocking=True),
            "action": torch.from_numpy(self.action[chosen]).to(self.device, non_blocking=True),
            "teacher_u": torch.from_numpy(self.full_teacher_u[chosen]).to(self.device, non_blocking=True),
            "reward": torch.from_numpy(self.reward[chosen]).to(self.device, non_blocking=True),
            "done": torch.from_numpy(self.done[chosen]).to(self.device, non_blocking=True),
            "next_depth": torch.from_numpy(self.depth[n_chosen]).to(self.device, non_blocking=True),
            "next_lidar": torch.from_numpy(self.lidar[n_chosen].astype(np.float32)).to(self.device, non_blocking=True),
            "next_goal": torch.from_numpy(self.goal[n_chosen]).to(self.device, non_blocking=True),
            "next_tilt": torch.from_numpy(self.tilt[n_chosen]).to(self.device, non_blocking=True),
        }
        return batch

    def save(self, dir_path: str) -> int:
        """Fast uncompressed .npy snapshot (~1.0 GB for 60k transitions, ~1s on NVMe) for zero-warmup resume."""
        os.makedirs(dir_path, exist_ok=True)
        n = int(self.size)
        if n == 0:
            return 0
        arrays = {
            "depth": self.depth[:n],
            "lidar": self.lidar[:n],
            "goal": self.goal[:n],
            "tilt": self.tilt[:n],
            "action": self.action[:n],
            "full_teacher_u": self.full_teacher_u[:n],
            "reward": self.reward[:n],
            "done": self.done[:n],
            "next_idx": self.next_idx[:n],
            "valid": self.valid[:n],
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
        """Restore persisted replay buffer from disk so paused runs resume immediately with zero warmup."""
        meta_path = os.path.join(dir_path, "meta.json")
        if not os.path.exists(meta_path):
            return 0
        with open(meta_path, "r", encoding="utf-8") as mf:
            meta = json.load(mf)
        n = min(self.capacity, int(meta.get("size", 0)))
        if n <= 0:
            return 0
        for name in ["depth", "lidar", "goal", "tilt", "action", "full_teacher_u", "reward", "done", "next_idx", "valid"]:
            arr = np.load(os.path.join(dir_path, f"{name}.npy"))
            m = min(n, len(arr))
            getattr(self, name)[:m] = arr[:m]
        self.size = n
        self.ptr = int(meta.get("ptr", n)) % self.capacity
        # Guard next_idx in case capacity changed
        self.valid[:n] &= (self.next_idx[:n] >= 0) & (self.next_idx[:n] < self.size)
        return self.count_valid()
