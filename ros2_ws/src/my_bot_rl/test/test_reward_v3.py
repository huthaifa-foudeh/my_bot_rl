"""v3 reward options and the novelty cut (defaults must leave the v2 reward unchanged)."""

import inspect
import math

import numpy as np

from my_bot_rl.env import nav_env_v3
from my_bot_rl.env.nav_env_v3 import NoveltyCut
from my_bot_rl.env.reward import GOAL_TOLERANCE, REAR_SECTORS, compute_step_reward, lidar_sector_proximity_16


def _lidar(r=0.30):
    return np.full(256, r, dtype=np.float32)


def test_rear_emphasis_scales_only_rear_sectors():
    base = lidar_sector_proximity_16(_lidar())
    rear = lidar_sector_proximity_16(_lidar(), rear_emphasis=True)
    side = [s for s in range(16) if s not in REAR_SECTORS]
    np.testing.assert_allclose(rear[side], base[side])
    np.testing.assert_allclose(rear[list(REAR_SECTORS)], 2.5 * base[list(REAR_SECTORS)], rtol=1e-6)
    np.testing.assert_allclose(rear[6:10], rear[list(REAR_SECTORS)], rtol=1e-6)   # front and rear now equally harsh


def _step(**kw):
    args = dict(prev_goal_dist=5.0, curr_goal_dist=4.9, prev_cos_tilt=1.0, curr_cos_tilt=1.0,
                curr_lidar_256=_lidar(2.0), roll=0.0, pitch=0.0, step_idx=10, max_steps=140)
    args.update(kw)
    return compute_step_reward(**args)


def test_goal_shaping_adds_to_every_goal_entry_only():
    r0, _, _ = _step()
    r1, _, _ = _step(goal_shaping=0.1)
    np.testing.assert_allclose(r1[:16] - r0[:16], 0.1, atol=1e-6)
    np.testing.assert_allclose(r1[16:], r0[16:])


def test_terminal_flag_only_for_goal_and_rollover():
    _, done, info = _step(curr_goal_dist=GOAL_TOLERANCE * 0.5)
    assert done and info["reason"] == "goal_reached" and info["terminal"]
    _, done, info = _step(roll=math.radians(60.0))
    assert done and info["reason"] == "rollover" and info["terminal"]
    _, done, info = _step(step_idx=140)
    assert done and info["reason"] == "timeout" and not info["terminal"]
    _, done, info = _step(stuck_timeout=True)
    assert done and info["reason"] == "timeout" and not info["terminal"]
    _, done, info = _step()
    assert not done and not info["terminal"]


def test_truncation_penalty_v2_default_and_none_in_v3():
    r_run, _, _ = _step()
    for cut in (dict(stuck_timeout=True), dict(step_idx=140)):
        r_v2, _, _ = _step(**cut)
        np.testing.assert_allclose(r_v2[:16] - r_run[:16], -3.0, atol=1e-6)   # v2 default unchanged
        np.testing.assert_allclose(r_v2[16:], r_run[16:])
        r_v3, done, info = _step(timeout_penalty=0.0, **cut)
        np.testing.assert_allclose(r_v3, r_run, atol=1e-6)                     # no reward of its own
        assert done and info["reason"] == "timeout" and not info["terminal"]
    assert nav_env_v3.CUT_PENALTY == 0.0
    assert "timeout_penalty=CUT_PENALTY" in inspect.getsource(nav_env_v3.GazeboStereoNavEnvV3)


def test_novelty_cut_fires_when_circling_in_place():
    nc = NoveltyCut()
    nc.reset(0.5, 0.5, 10.0)
    fired = [nc.update(0.5 + 0.01 * (i % 3), 0.5, 10.0) for i in range(200)]
    assert fired.index(True) == 89            # 90 steps without a new cell or geodesic gain


def test_novelty_cut_never_fires_while_exploring():
    nc = NoveltyCut()
    nc.reset(0.5, 0.5, 30.0)
    assert not any(nc.update(0.5 + i, 0.5, 30.0) for i in range(1, 300))   # a new 1 m cell every step


def test_geodesic_progress_resets_the_counter():
    nc = NoveltyCut()
    nc.reset(0.5, 0.5, 10.0)
    for _ in range(80):
        assert not nc.update(0.5, 0.5, 10.0)
    assert not nc.update(0.5, 0.5, 9.4)        # 0.6 m of geodesic gain counts as progress
    fired = [nc.update(0.5, 0.5, 9.4) for _ in range(100)]
    assert fired.index(True) == 89


def test_novelty_cut_needs_a_revisited_cell():
    nc = NoveltyCut(patience=3, min_visits=3)
    nc.reset(0.5, 0.5, 10.0)
    assert not nc.update(1.5, 0.5, 10.0)       # new cell
    assert not nc.update(0.5, 0.5, 10.0)       # since=1, visits=2
    assert not nc.update(1.5, 0.5, 10.0)       # since=2, visits=2
    assert nc.update(0.5, 0.5, 10.0)           # since=3 and this cell has 3 visits
