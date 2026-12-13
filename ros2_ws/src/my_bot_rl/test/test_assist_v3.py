"""v3 assist: the A* teacher takes over a stuck student episode (v3_common.run_episode), the replay keeps those rows as
student rows with an assist flag, and the actor imitates the teacher there (lambda_bc_assist)."""

import os

import numpy as np
import pytest
import torch

from my_bot_rl.agent import v3_common as v3
from my_bot_rl.agent.replay_v3 import EpisodeReplayV3
from my_bot_rl.agent.td3_v3 import TD3AgentV3
from my_bot_rl.env.heuristic_teacher import PheromoneTeacher
from my_bot_rl.model_v3.encoders import VISIT_DIM


class _Novelty:
    since = 0


class _StuckEnv:
    """Never novel: the novelty counter grows by one every step, and the episode runs to active_max_steps."""

    current_lights = None

    def __init__(self, max_steps):
        self.active_max_steps = max_steps
        self.current_geo_dir = np.array([1.0, 0.0], np.float32)
        self.current_visit_feat = np.full(VISIT_DIM, 0.2, np.float32)
        self.robot_x = self.robot_y = self.robot_yaw = 0.0
        self._novelty = _Novelty()
        self.t = 0

    def _obs(self):
        return (np.zeros((32, 32), np.uint8), np.ones(256, np.float32), np.array([3.0, 0.5], np.float32),
                np.zeros(2, np.float32), np.zeros(16, np.float32))

    def reset(self, max_terrain_height=0.14, phase=1):
        self.t, self._novelty.since = 0, 0
        return self._obs()

    def step(self, a):
        self.t += 1
        self._novelty.since += 1
        done = self.t >= self.active_max_steps
        info = {"reason": "timeout" if done else "running", "terminal": False, "goal_dist": 1.0,
                "scalar_reward": 0.0, "geo_dir": self.current_geo_dir, "visit_feat": self.current_visit_feat}
        return self._obs(), np.zeros(48, np.float32), done, info

    def _publish_cmd_vel(self, v, w):
        pass


class _Teacher:
    def __init__(self):
        self.observed = self.planned = self.resets = 0

    def reset(self):
        pass

    def reset_controller(self):
        self.resets += 1

    def observe(self, lidar, robot_x, robot_y, robot_yaw):
        self.observed += 1

    def compute_trajectory_20d(self, lidar, goal, robot_x=None, robot_y=None, robot_yaw=0.0):
        self.planned += 1
        return np.full(20, 0.5, np.float32)


class _ZeroPolicy:
    def reset(self):
        return np.zeros(128, np.float32)

    def act(self, obs, visit=None):
        z = np.zeros(128, np.float32)
        return np.zeros(6, np.float32), np.zeros(20, np.float32), z, z


@pytest.mark.parametrize("dagger_w", [0.0, 0.25])
def test_assist_takes_over_when_stuck_and_hands_back(monkeypatch, dagger_w):
    monkeypatch.setattr(v3, "DAGGER_W", dagger_w)
    np.random.seed(0)
    n, teach = 200, _Teacher()
    ep, summ = v3.run_episode(_StuckEnv(n), _ZeroPolicy(), phase=5, mode="student", astar_teacher=teach, assist=True)
    starts = [v3.ASSIST_AFTER]                     # row t is step t + 1, taken after t steps without novelty
    while len(starts) < v3.ASSIST_MAX:
        starts.append(starts[-1] + v3.ASSIST_STEPS + v3.ASSIST_GAP)
    expect = np.concatenate([np.arange(s, min(s + v3.ASSIST_STEPS, n)) for s in starts])
    rows = np.flatnonzero(ep["assist"] > 0.5)
    assert ep["assist"].shape == (n,) and np.array_equal(rows, expect)
    assert summ["assists"] == v3.ASSIST_MAX and summ["assist_steps"] == len(expect)
    assert teach.resets == v3.ASSIST_MAX
    student = ep["assist"] < 0.5
    np.testing.assert_allclose(ep["action"][rows], 0.5, atol=0.15)        # the teacher drove these rows
    assert np.allclose(ep["teacher_u"][rows], 0.5)
    assert not ep["action"][student].any()                                 # the noise-free student drove the rest
    if dagger_w > 0:   # DAgger: the teacher labels the student's own rows too, at a lower weight
        assert teach.planned == n and teach.observed == 0
        assert np.allclose(ep["assist"][student], dagger_w) and np.allclose(ep["teacher_u"][student], 0.5)
    else:
        assert teach.planned == len(expect) and teach.observed == n - len(expect)
        assert not ep["assist"][student].any() and not ep["teacher_u"][student].any()
    assert ep["is_teacher"] is False


def test_no_assist_without_the_flag_or_outside_student_episodes():
    for kw in (dict(mode="student", assist=False), dict(mode="teacher_astar", assist=True)):
        teach = _Teacher()
        ep, summ = v3.run_episode(_StuckEnv(80), _ZeroPolicy(), phase=5, astar_teacher=teach, **kw)
        assert not ep["assist"].any() and summ["assists"] == 0 and summ["assist_steps"] == 0
        assert teach.resets == 0 and teach.observed == 0


def test_teacher_observe_builds_the_map_and_reset_controller_keeps_it():
    t = PheromoneTeacher()
    t.reset()
    t.observe(np.full(256, 1.0, np.float32), 0.0, 0.0, 0.0)          # a ring of wall 1 m away
    occ = t.occ.copy()
    assert (occ > 0).any() and (occ < 0).any()
    t.reverse_steps_left, t.forward_commit_steps, t.step_count, t.cached_path = 3, 2, 7, [(0, 0)]
    t.reset_controller()
    assert np.array_equal(t.occ, occ)
    assert (t.reverse_steps_left, t.forward_commit_steps, t.step_count, t.cached_path) == (0, 0, 0, None)
    t.reset()
    assert not t.occ.any()


def _episode(t_len, rng, assist=None):
    n = t_len + 1
    ep = {
        "depth": rng.integers(0, 256, size=(n, 32, 32), dtype=np.uint8),
        "lidar": rng.uniform(0.2, 8.0, size=(n, 256)).astype(np.float32),
        "goal": rng.normal(size=(n, 2)).astype(np.float32) * 3.0,
        "tilt": rng.normal(size=(n, 2)).astype(np.float32) * 0.05,
        "proprio": rng.normal(size=(n, 16)).astype(np.float32),
        "mem": np.zeros((n, 128), np.float32),
        "geo_dir": np.tile(np.array([[1.0, 0.0]], dtype=np.float32), (n, 1)),
        "action": rng.uniform(-0.5, 0.5, size=(t_len, 6)).astype(np.float32),
        "teacher_u": rng.uniform(-0.5, 0.5, size=(t_len, 20)).astype(np.float32),
        "reward": rng.normal(size=(t_len, 48)).astype(np.float32) * 0.1,
        "terminal": np.zeros(t_len, np.float32),
        "is_teacher": False,
        "phase": 5,
    }
    if assist is not None:
        ep["assist"] = np.asarray(assist, np.float32)
    return ep


def test_replay_assist_rows_stay_student_rows(tmp_path):
    rng = np.random.default_rng(0)
    rb = EpisodeReplayV3(capacity=12, device="cpu")
    rb.add_episode(_episode(3, rng))                                   # slots 0..3, from a worker without assist
    rb.add_episode(_episode(6, rng, assist=[0, 0, 1, 1, 0, 0]))       # slots 4..10
    assert rb.assist[:11].tolist() == [0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0]   # the last observation slot has none
    assert not rb.is_teacher.any() and rb._row_mask("student")[[6, 7]].all()
    w = rb.gather(np.array([7]), 3, 1)                                  # burn-in 4..6, anchor 7
    assert w["assist"][:, 0].tolist() == [0.0, 0.0, 1.0, 1.0]
    d = str(tmp_path / "rb")
    rb.save(d)
    rb2 = EpisodeReplayV3(capacity=12, device="cpu")
    assert rb2.load(d) == rb.count_valid() and np.array_equal(rb2.assist, rb.assist)
    os.remove(os.path.join(d, "assist.npy"))                            # a replay saved before the field
    rb3 = EpisodeReplayV3(capacity=12, device="cpu")
    rb3.assist[:] = 1.0
    assert rb3.load(d) == rb.count_valid() and not rb3.assist.any()
    rb.add_episode(_episode(4, rng))                                    # wraps over slots 11, 0..3 ...
    rb.add_episode(_episode(4, rng))                                    # ... and 4..8: the old flags go
    assert not rb.assist.any()


def test_actor_imitates_the_teacher_on_assist_rows():
    rng = np.random.default_rng(11)
    rb = EpisodeReplayV3(capacity=60, device="cpu")
    rb.add_episode(_episode(12, rng, assist=[0, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0]))
    w = rb.gather(np.arange(12), 3, 4)
    last = {}
    for lam in (0.0, 2.0):
        torch.manual_seed(0)
        agent = TD3AgentV3(device="cpu", use_amp=False, lr_actor=1e-3, rl_scale=0.0, lambda_bc_assist=lam)
        first = None
        for _ in range(40):
            agent.total_it = 1                                          # every update is an actor update
            m = agent.update(None, w)
            first = m["bc_loss"] if first is None else first
        last[lam] = m["bc_loss"]
        assert first > 0.0                                              # measured although no row is a teacher row
    assert last[2.0] < 0.6 * first and last[2.0] < 0.6 * last[0.0]
