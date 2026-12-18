"""
Episode replay for the v3 agent (32x32 stereo depth, 128-D GRU memory).

Layout. An episode of T transitions takes T + 1 consecutive slots (modulo the capacity): slot s + t holds o_t, the
memory h_t that entered step t (stored at collection time), a_t, r_t and the flags, and slot s + T holds only the last
observation o_T. The next observation of slot i is therefore always slot i + 1. Episodes are added whole
(add_episode), so episodes from several workers can arrive in any order without breaking a chain; v2 added w0's steps
one by one while worker chunks were ingested in between.

Flags per transition:
  done        the episode ended at this step, whatever the reason.
  terminal    goal or rollover: the TD target does not bootstrap. Time-outs and stuck cut-offs are truncations (done
              but not terminal), and the target bootstraps through them (review 2.4, Pardo et al. 2018).
  is_teacher  whole-episode flag (spec invariant 1): teacher rows are kept out of the TD loss and supervise the actor
              through proportional BC only.
  assist      per transition: the A* teacher drove this step of a student episode (v3_common.run_episode's assist).
              Still a student row (TD loss, RL term); the actor also imitates teacher_u there (lambda_bc_assist).

Windows (review fix A). sample_windows(B, burn_in, train_steps, rows) draws B anchor transitions uniformly from the
chosen rows and returns, for each, the positions [anchor - burn_in, anchor + train_steps - 1] clamped to the anchor's
episode:
  * burn-in positions before the episode start are inactive and repeat the next index, so position 0 is always the
    first active slot and mem_start = mem[idx[0]] is the stored memory to start from (the reset state when the window
    reaches step 0 of the episode);
  * train positions after the episode's last transition are masked (train_mask = 0) and repeat the previous index.
The critic uses train_steps=1 (uniform 1-step anchors, so terminal transitions are not under-sampled) and the actor
train_steps=4 (stored-state burn-in(3) + 4-step BPTT).
"""

import json
import os

import numpy as np
import torch

from ..model_v3.encoders import VISIT_DIM

PROPRIO_DIM = 16
MEM_DIM = 128
REWARD_DIM = 48
DEPTH_HW = 32

_OBS_FIELDS = ("depth", "lidar", "goal", "tilt", "proprio", "mem", "geo_dir", "visit")
_TR_FIELDS = ("action", "teacher_u", "reward", "done", "terminal")


class EpisodeReplayV3:
    def __init__(self, capacity: int = 66_000, device: str = "cuda"):
        self.capacity = int(capacity)
        self.device = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
        cap = self.capacity
        self.depth = np.zeros((cap, DEPTH_HW, DEPTH_HW), dtype=np.uint8)
        self.lidar = np.zeros((cap, 256), dtype=np.float16)
        self.goal = np.zeros((cap, 2), dtype=np.float32)
        self.tilt = np.zeros((cap, 2), dtype=np.float32)
        self.proprio = np.zeros((cap, PROPRIO_DIM), dtype=np.float32)
        self.mem = np.zeros((cap, MEM_DIM), dtype=np.float16)
        self.geo_dir = np.zeros((cap, 2), dtype=np.float32)       # training-only target of L_mem,geo
        self.visit = np.zeros((cap, VISIT_DIM), dtype=np.float32)  # network input only with visit_features on
        self.action = np.zeros((cap, 6), dtype=np.float32)
        self.teacher_u = np.zeros((cap, 20), dtype=np.float32)
        self.reward = np.zeros((cap, REWARD_DIM), dtype=np.float32)
        self.done = np.zeros((cap,), dtype=np.float32)
        self.terminal = np.zeros((cap,), dtype=np.float32)
        self.is_teacher = np.zeros((cap,), dtype=np.float32)
        self.assist = np.zeros((cap,), dtype=np.float32)
        self.phase = np.zeros((cap,), dtype=np.int8)
        self.step = np.full((cap,), -1, dtype=np.int32)
        self.ep_id = np.full((cap,), -1, dtype=np.int64)
        self.valid = np.zeros((cap,), dtype=bool)
        self.ptr = 0
        self.size = 0
        self.next_ep_id = 0

    # ------------------------------------------------------------------ writing
    def add_episode(self, ep: dict) -> int:
        """
        ep: observation arrays with T + 1 rows (depth, lidar, goal, tilt, proprio, mem, optional geo_dir and visit),
        transition arrays with T rows (action, reward, terminal, optional teacher_u and assist), and scalars
        is_teacher, phase.
        A missing visit (a chunk from a worker older than the visit features) is stored as zeros, which real rows never
        are (the current cell has been visited at least once). Returns T.
        """
        n_tr = int(len(ep["action"]))
        n = n_tr + 1
        if n_tr <= 0:
            return 0
        if n > self.capacity:
            raise ValueError(f"episode of {n_tr} steps does not fit a replay of {self.capacity} slots")
        if len(ep["depth"]) != n:
            raise ValueError(f"expected {n} observations for {n_tr} transitions, got {len(ep['depth'])}")
        slots = (self.ptr + np.arange(n)) % self.capacity
        tr = slots[:n_tr]
        self.valid[slots] = False
        self.depth[slots] = np.asarray(ep["depth"], dtype=np.uint8)
        self.lidar[slots] = np.asarray(ep["lidar"], dtype=np.float32).astype(np.float16)
        self.goal[slots] = np.asarray(ep["goal"], dtype=np.float32)
        self.tilt[slots] = np.asarray(ep["tilt"], dtype=np.float32)
        self.proprio[slots] = np.asarray(ep["proprio"], dtype=np.float32)
        self.mem[slots] = np.asarray(ep["mem"], dtype=np.float32).astype(np.float16)
        self.geo_dir[slots] = (np.asarray(ep["geo_dir"], dtype=np.float32) if "geo_dir" in ep
                               else np.zeros((n, 2), dtype=np.float32))
        self.visit[slots] = (np.asarray(ep["visit"], dtype=np.float32) if "visit" in ep
                             else np.zeros((n, VISIT_DIM), dtype=np.float32))
        self.action[tr] = np.asarray(ep["action"], dtype=np.float32)
        self.teacher_u[tr] = (np.asarray(ep["teacher_u"], dtype=np.float32) if "teacher_u" in ep
                              else np.zeros((n_tr, 20), dtype=np.float32))
        self.reward[tr] = np.asarray(ep["reward"], dtype=np.float32)
        done = np.zeros(n_tr, dtype=np.float32)
        done[-1] = 1.0                                   # an added episode is over (it may still be a truncation)
        self.done[tr] = done
        self.terminal[tr] = np.asarray(ep["terminal"], dtype=np.float32).reshape(n_tr)
        self.done[slots[-1]] = 1.0
        self.terminal[slots[-1]] = 0.0
        self.is_teacher[slots] = 1.0 if bool(ep.get("is_teacher", False)) else 0.0
        self.assist[slots] = 0.0
        if "assist" in ep:
            self.assist[tr] = np.asarray(ep["assist"], dtype=np.float32).reshape(n_tr)
        self.phase[slots] = int(ep.get("phase", 0))
        self.step[slots] = np.arange(n, dtype=np.int32)
        self.ep_id[slots] = self.next_ep_id
        self.valid[tr] = True
        self.next_ep_id += 1
        self.ptr = int((self.ptr + n) % self.capacity)
        self.size = int(min(self.capacity, self.size + n))
        return n_tr

    # ------------------------------------------------------------------ counts
    def count_valid(self) -> int:
        return int(np.count_nonzero(self.valid))

    def count_student(self) -> int:
        return int(np.count_nonzero(self.valid & (self.is_teacher < 0.5)))

    def count_teacher(self) -> int:
        return int(np.count_nonzero(self.valid & (self.is_teacher >= 0.5)))

    # ------------------------------------------------------------------ sampling
    def _row_mask(self, rows: str) -> np.ndarray:
        if rows == "student":
            return self.valid & (self.is_teacher < 0.5)
        if rows == "teacher":
            return self.valid & (self.is_teacher >= 0.5)
        return self.valid

    def window_indices(self, anchors: np.ndarray, burn_in: int, train_steps: int):
        """(idx (L, B), bi_active (burn_in, B), train_mask (train_steps, B)) for the given anchor slots."""
        cap = self.capacity
        anchors = np.asarray(anchors, dtype=np.int64)
        b = len(anchors)
        idx = np.empty((burn_in + train_steps, b), dtype=np.int64)
        bi_active = np.zeros((burn_in, b), dtype=bool)
        train_mask = np.zeros((train_steps, b), dtype=bool)
        eid = self.ep_id[anchors]
        idx[burn_in] = anchors
        train_mask[0] = True
        chain = np.ones(b, dtype=bool)
        for k in range(burn_in - 1, -1, -1):
            nxt = idx[k + 1]
            prev = (nxt - 1) % cap
            chain = chain & (self.step[nxt] > 0) & (self.ep_id[prev] == eid)
            idx[k] = np.where(chain, prev, nxt)
            bi_active[k] = chain
        for k in range(1, train_steps):
            cur = idx[burn_in + k - 1]
            nxt = (cur + 1) % cap
            ok = train_mask[k - 1] & self.valid[nxt] & (self.ep_id[nxt] == eid)
            idx[burn_in + k] = np.where(ok, nxt, cur)
            train_mask[k] = ok
        return idx, bi_active, train_mask

    def sample_windows(self, batch_size: int, burn_in: int = 3, train_steps: int = 4, rows: str = "all"):
        cand = np.flatnonzero(self._row_mask(rows))
        if len(cand) == 0:
            return None
        anchors = np.random.choice(cand, size=int(batch_size), replace=len(cand) < batch_size)
        return self.gather(anchors, burn_in, train_steps)

    def gather(self, anchors: np.ndarray, burn_in: int, train_steps: int) -> dict:
        idx, bi_active, train_mask = self.window_indices(anchors, burn_in, train_steps)
        nidx = (idx + 1) % self.capacity
        dev = self.device

        def t(a, dtype=None):
            a = np.ascontiguousarray(a if dtype is None else a.astype(dtype))
            return torch.from_numpy(a).to(dev, non_blocking=True)

        return {
            "burn_in": int(burn_in),
            "train_steps": int(train_steps),
            "mem_start": t(self.mem[idx[0]], np.float32),
            "bi_active": t(bi_active, np.float32),
            "train_mask": t(train_mask, np.float32),
            "depth": t(self.depth[idx]),
            "lidar": t(self.lidar[idx], np.float32),
            "goal": t(self.goal[idx]),
            "tilt": t(self.tilt[idx]),
            "proprio": t(self.proprio[idx]),
            "visit": t(self.visit[idx]),
            "geo_dir": t(self.geo_dir[idx]),
            "action": t(self.action[idx]),
            "teacher_u": t(self.teacher_u[idx]),
            "reward": t(self.reward[idx]),
            "done": t(self.done[idx]),
            "terminal": t(self.terminal[idx]),
            "is_teacher": t(self.is_teacher[idx]),
            "assist": t(self.assist[idx]),
            "next_depth": t(self.depth[nidx]),
            "next_lidar": t(self.lidar[nidx], np.float32),
            "next_goal": t(self.goal[nidx]),
            "next_tilt": t(self.tilt[nidx]),
            "next_proprio": t(self.proprio[nidx]),
            "next_visit": t(self.visit[nidx]),
            "next_geo_dir": t(self.geo_dir[nidx]),
        }

    # ------------------------------------------------------------------ persistence
    _ALL = ("depth", "lidar", "goal", "tilt", "proprio", "mem", "geo_dir", "action", "teacher_u", "reward", "done",
            "terminal", "is_teacher", "phase", "step", "ep_id", "valid")
    _OPTIONAL = ("visit", "assist")                      # newer than the first saved replays: zeros when missing

    def save(self, dir_path: str) -> int:
        os.makedirs(dir_path, exist_ok=True)
        if self.size == 0:
            return 0
        for name in self._ALL + self._OPTIONAL:
            tmp_p = os.path.join(dir_path, f".{name}.tmp.npy")
            np.save(tmp_p, getattr(self, name))
            os.replace(tmp_p, os.path.join(dir_path, f"{name}.npy"))
        meta = {"capacity": self.capacity, "size": self.size, "ptr": self.ptr, "next_ep_id": self.next_ep_id,
                "format": "replay_v3", "fields": list(self._ALL + self._OPTIONAL)}
        tmp_m = os.path.join(dir_path, ".meta.tmp.json")
        with open(tmp_m, "w", encoding="utf-8") as mf:
            json.dump(meta, mf)
        os.replace(tmp_m, os.path.join(dir_path, "meta.json"))
        return self.count_valid()

    def load(self, dir_path: str) -> int:
        """Load a saved replay. A replay saved with a smaller capacity is grown into this one: its slots are laid out
        oldest first from slot 0 (each episode stays contiguous, so slot i + 1 is still the next observation of slot
        i), and new episodes then go after them. A larger or foreign layout starts empty rather than mixing."""
        meta_path = os.path.join(dir_path, "meta.json")
        if not os.path.exists(meta_path):
            return 0
        with open(meta_path, "r", encoding="utf-8") as mf:
            meta = json.load(mf)
        old_cap = int(meta.get("capacity", -1))
        if meta.get("format") != "replay_v3" or old_cap <= 0 or old_cap > self.capacity:
            return 0
        for name in self._ALL:
            fp = os.path.join(dir_path, f"{name}.npy")
            if not os.path.exists(fp):
                return 0
        size, ptr = int(meta["size"]), int(meta["ptr"]) % old_cap
        if old_cap == self.capacity:
            order = slice(None)
        elif size >= old_cap:                            # a full ring: its oldest slot is at ptr
            order = (ptr + np.arange(old_cap)) % old_cap
        else:                                            # never wrapped: slots 0 .. size-1 in order
            order = np.arange(size)
        n = old_cap if isinstance(order, slice) else len(order)
        saved = set(meta.get("fields", ()))
        for name in self._ALL + self._OPTIONAL:
            # an optional field only if this save wrote it: code without it may have saved over the directory since
            fp = os.path.join(dir_path, f"{name}.npy")
            if name in self._ALL or (name in saved and os.path.exists(fp)):
                getattr(self, name)[:n] = np.load(fp)[order]
            else:
                getattr(self, name)[:n] = 0
        if old_cap == self.capacity:
            self.size, self.ptr = size, ptr
        else:
            self.size = n
            self.ptr = n % self.capacity
        self.next_ep_id = int(meta.get("next_ep_id", int(self.ep_id.max()) + 1))
        return self.count_valid()
