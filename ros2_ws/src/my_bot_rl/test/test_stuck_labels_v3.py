"""Stuck labels: on a worker's own student steps, nose to a wall without novelty, the A* teacher's plan is the label
(v3_common.run_episode, STUCK_W); normal driving keeps none."""

import numpy as np
import pytest

from my_bot_rl.agent import v3_common as v3
from my_bot_rl.model_v3.encoders import VISIT_DIM


class _Novelty:
    since = 0


class _NoseToWallEnv:
    """Never novel, with a wall `front` m ahead (+-30 deg) and open space elsewhere."""

    current_lights = None

    def __init__(self, max_steps, front=0.4):
        self.active_max_steps = max_steps
        self.current_geo_dir = np.array([1.0, 0.0], np.float32)
        self.current_visit_feat = np.full(VISIT_DIM, 0.2, np.float32)
        self.robot_x = self.robot_y = self.robot_yaw = 0.0
        self._novelty = _Novelty()
        self.lidar = np.full(256, 3.0, np.float32)
        self.lidar[np.abs(np.linspace(-np.pi, np.pi * 255 / 256, 256)) <= 0.52] = front
        self.t = 0

    def _obs(self):
        return (np.zeros((32, 32), np.uint8), self.lidar.copy(), np.array([3.0, 0.5], np.float32),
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


def test_is_stuck_row():
    lid = np.full(256, 3.0, np.float32)
    assert not v3.is_stuck_row(v3.STUCK_FROM, lid)
    lid[128] = v3.STUCK_FRONT_M - 0.01                      # dead ahead
    assert v3.is_stuck_row(v3.STUCK_FROM, lid) and not v3.is_stuck_row(v3.STUCK_FROM - 1, lid)
    side = np.full(256, 3.0, np.float32)
    side[192] = 0.2                                         # +90 deg: a wall beside the robot is not "nose to a wall"
    assert not v3.is_stuck_row(50, side)
    assert v3.front_min(np.full(256, np.inf, np.float32)) == 12.0


def test_stuck_rows_get_the_teacher_label(monkeypatch):
    monkeypatch.setattr(v3, "DAGGER_W", 0.0)
    monkeypatch.setattr(v3, "STUCK_W", 1.0)
    np.random.seed(0)
    n, teach = 200, _Teacher()
    ep, summ = v3.run_episode(_NoseToWallEnv(n), _ZeroPolicy(), phase=6, mode="student", astar_teacher=teach,
                              assist=True)
    starts = [v3.ASSIST_AFTER]
    while len(starts) < v3.ASSIST_MAX:
        starts.append(starts[-1] + v3.ASSIST_STEPS + v3.ASSIST_GAP)
    drove = np.zeros(n, bool)
    for s in starts:
        drove[s:min(s + v3.ASSIST_STEPS, n)] = True
    stuck = ~drove & (np.arange(n) >= v3.STUCK_FROM)          # row t comes after t steps without novelty
    assert summ["assist_steps"] == drove.sum() and summ["stuck_labels"] == stuck.sum()
    assert np.allclose(ep["assist"][stuck], 1.0) and np.allclose(ep["teacher_u"][stuck], 0.5)
    early = np.arange(n) < v3.STUCK_FROM
    assert not ep["assist"][early].any() and not ep["teacher_u"][early].any()
    assert not ep["action"][~drove].any()                     # the student still drives its own rows
    # fresh controller: at the first stuck row, at each takeover, and at each stuck stretch after a hand-back
    after = sum(1 for s in starts if s + v3.ASSIST_STEPS < n)
    assert teach.resets == 1 + len(starts) + after
    assert teach.planned == drove.sum() + stuck.sum() and teach.observed == early.sum()


@pytest.mark.parametrize("front,w", [(1.0, 1.0), (0.4, 0.0)])
def test_no_stuck_labels_with_open_front_or_switched_off(monkeypatch, front, w):
    monkeypatch.setattr(v3, "DAGGER_W", 0.0)
    monkeypatch.setattr(v3, "STUCK_W", w)
    ep, summ = v3.run_episode(_NoseToWallEnv(80, front=front), _ZeroPolicy(), phase=6, mode="student",
                              astar_teacher=_Teacher(), assist=True)
    student = np.ones(80, bool)
    student[v3.ASSIST_AFTER:v3.ASSIST_AFTER + v3.ASSIST_STEPS] = False
    assert summ["stuck_labels"] == 0 and not ep["assist"][student].any() and not ep["teacher_u"][student].any()


def test_w0_episodes_get_no_labels():
    teach = _Teacher()
    ep, summ = v3.run_episode(_NoseToWallEnv(80), _ZeroPolicy(), phase=6, mode="student", astar_teacher=teach,
                              assist=False)
    assert summ["stuck_labels"] == 0 and not ep["assist"].any() and teach.planned == 0 and teach.observed == 0
