"""A replay saved with a smaller capacity loads into a larger one, oldest first, with every episode intact."""

import numpy as np

from my_bot_rl.agent.replay_v3 import EpisodeReplayV3


def _episode(t_len, rng, tag):
    n = t_len + 1
    return {
        "depth": np.full((n, 32, 32), tag, np.uint8),
        "lidar": rng.uniform(0.2, 8.0, size=(n, 256)).astype(np.float32),
        "goal": np.stack([np.full(n, float(tag)), np.arange(n, dtype=np.float32)], 1).astype(np.float32),
        "tilt": np.zeros((n, 2), np.float32),
        "proprio": np.zeros((n, 16), np.float32),
        "mem": np.zeros((n, 128), np.float32),
        "geo_dir": np.tile(np.array([[1.0, 0.0]], np.float32), (n, 1)),
        "action": rng.uniform(-0.5, 0.5, size=(t_len, 6)).astype(np.float32),
        "teacher_u": np.zeros((t_len, 20), np.float32),
        "reward": np.zeros((t_len, 48), np.float32),
        "terminal": np.zeros(t_len, np.float32),
        "assist": np.full(t_len, 0.5, np.float32),
        "is_teacher": False,
        "phase": 6,
    }


def _chains_ok(rb):
    """Every valid transition's next slot is the same episode, one step later."""
    v = np.flatnonzero(rb.valid)
    nxt = (v + 1) % rb.capacity
    return bool(np.all(rb.ep_id[nxt] == rb.ep_id[v]) and np.all(rb.step[nxt] == rb.step[v] + 1))


def test_grow_a_wrapped_replay(tmp_path):
    rng = np.random.default_rng(3)
    small = EpisodeReplayV3(capacity=20, device="cpu")
    for tag, t in enumerate((5, 6, 4, 7, 5, 3), start=1):    # 36 slots through a 20-slot ring: it wraps
        small.add_episode(_episode(t, rng, tag))
    assert small.size == 20 and _chains_ok(small)
    d = str(tmp_path / "rb")
    small.save(d)
    big = EpisodeReplayV3(capacity=64, device="cpu")
    n = big.load(d)
    assert n == small.count_valid() and big.size == 20 and big.ptr == 20 and _chains_ok(big)
    assert big.next_ep_id == small.next_ep_id
    # oldest first: episode ids never decrease along slots 0..19, the newest episode ends the block
    ids = big.ep_id[:20]
    assert np.all(np.diff(ids) >= 0) and ids[-1] == small.next_ep_id - 1
    # the contents moved with their slots
    v = np.flatnonzero(big.valid)
    assert np.all(big.depth[v, 0, 0] == big.goal[v, 0].astype(np.uint8)) and np.allclose(big.assist[v], 0.5)
    # sampling and adding go on as usual
    w = big.gather(v[:4], 3, 4)
    assert w["depth"].shape == (7, 4, 32, 32)
    big.add_episode(_episode(5, rng, 9))
    assert big.ptr == 26 and _chains_ok(big) and big.count_valid() == n + 5


def test_grow_an_unwrapped_replay_and_refuse_shrinking(tmp_path):
    rng = np.random.default_rng(4)
    small = EpisodeReplayV3(capacity=30, device="cpu")
    small.add_episode(_episode(5, rng, 1))
    small.add_episode(_episode(4, rng, 2))
    d = str(tmp_path / "rb")
    small.save(d)
    big = EpisodeReplayV3(capacity=50, device="cpu")
    assert big.load(d) == 9 and big.size == 11 and big.ptr == 11 and _chains_ok(big)
    tiny = EpisodeReplayV3(capacity=10, device="cpu")
    assert tiny.load(d) == 0 and tiny.size == 0
