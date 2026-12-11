"""v3 visit features (explicit memory of visited 1 m cells): the env-side features, the replay field, the wider
dynamics input, and the zero-column migration of checkpoints and actor files saved without them."""

import json
import math
import os

import numpy as np
import pytest
import torch

from my_bot_rl.agent import v3_common as v3
from my_bot_rl.agent.replay_v3 import EpisodeReplayV3
from my_bot_rl.agent.td3_v3 import RolloutPolicyV3, TD3AgentV3
from my_bot_rl.env import nav_env_v3
from my_bot_rl.env.nav_env_v3 import VISIT_COUNT_CAP, VISIT_LOG_CAP, NoveltyCut, visit_features
from my_bot_rl.model_v3 import ActorV3, TwinCriticV3
from my_bot_rl.model_v3.encoders import PROPRIO_DIM, VISIT_DIM
from my_bot_rl.model_v3.networks import add_visit_columns, load_state_migrating

TOL = dict(atol=1e-6, rtol=1e-5)
VISIT_COLS = slice(PROPRIO_DIM, PROPRIO_DIM + VISIT_DIM)   # [proprio 16 | visit 6 | log-distance 1]


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def _visit_cols(net) -> torch.Tensor:
    return net.perception.dyn.net[0].weight[:, VISIT_COLS].detach().clone()


# ------------------------------------------------------------------ the features
def _counter(**cells):
    """NoveltyCut with the robot's start cell (0, 0) counted once, plus the given cells' visit counts."""
    nc = NoveltyCut()
    nc.reset(0.5, 0.5, 10.0)
    for k, n in cells.items():
        nc.visits[{"E": (1, 0), "N": (0, 1), "S": (0, -1), "W": (-1, 0), "NE": (1, 1)}[k]] = n
    return nc


def test_visit_features_probe_ahead_left_right_behind():
    nc = _counter(E=2, N=4, S=7, W=12)

    def lg(n):
        return np.log1p(n) / VISIT_LOG_CAP
    f = visit_features(nc, 0.5, 0.5, 0.0)                   # facing +x: ahead E, left N, right S, behind W
    assert f.dtype == np.float32 and f.shape == (VISIT_DIM,)
    np.testing.assert_allclose(f, [lg(1), lg(2), lg(4), lg(7), lg(12), 0.0], rtol=1e-6)
    f = visit_features(nc, 0.5, 0.5, 0.5 * math.pi)         # facing +y: ahead N, left W, right E, behind S
    np.testing.assert_allclose(f[1:5], [lg(4), lg(12), lg(2), lg(7)], rtol=1e-6)
    f = visit_features(nc, 0.5, 0.5, math.pi)               # facing -x
    np.testing.assert_allclose(f[1:5], [lg(12), lg(7), lg(4), lg(2)], rtol=1e-6)
    f = visit_features(nc, 0.9, 0.1, -0.5 * math.pi)        # off-centre, facing -y: the probes are 1 m from the robot
    np.testing.assert_allclose(f[1:5], [lg(7), lg(2), lg(12), lg(4)], rtol=1e-6)
    nc = _counter(NE=3)
    f = visit_features(nc, 0.5, 0.5, 0.25 * math.pi)        # diagonal: (1.21, 1.21) is in cell (1, 1)
    np.testing.assert_allclose(f[:2], [lg(1), lg(3)], rtol=1e-6)
    assert f[2] == f[3] == f[4] == 0.0                      # never visited


def test_visit_features_clip_and_patience_and_purity():
    nc = _counter(E=VISIT_COUNT_CAP - 1)
    nc.visits[(0, 0)] = 500
    f = visit_features(nc, 0.5, 0.5, 0.0)
    assert f[0] == pytest.approx(1.0)                                       # clipped at the cap
    assert f[1] == pytest.approx(math.log1p(VISIT_COUNT_CAP - 1) / VISIT_LOG_CAP) and f[1] < 1.0   # under it: not
    assert f.min() >= 0.0 and f.max() <= 1.0
    nc.visits[(1, 0)] = VISIT_COUNT_CAP + 1
    assert visit_features(nc, 0.5, 0.5, 0.0)[1] == pytest.approx(1.0)
    one_pass, three_passes = _counter(E=10), _counter(E=30)                 # ~10 steps per pass: still told apart
    assert visit_features(three_passes, 0.5, 0.5, 0.0)[1] > visit_features(one_pass, 0.5, 0.5, 0.0)[1] + 0.15
    keys = dict(nc.visits)
    visit_features(nc, 7.5, -3.5, 1.0)                      # lookups of unvisited cells add no keys
    assert dict(nc.visits) == keys
    nc = NoveltyCut()
    nc.reset(0.5, 0.5, 10.0)
    for i in range(1, 201):                                 # circling in place
        nc.update(0.5, 0.5, 10.0)
        f = visit_features(nc, 0.5, 0.5, 0.0)
        assert f[5] == 0.0                                  # the novelty timer is not given to the networks
        assert f[0] == pytest.approx(min(math.log1p(i + 1) / VISIT_LOG_CAP, 1.0))


def test_visit_timer_only_when_enabled(monkeypatch):
    assert nav_env_v3.VISIT_TIMER is False
    monkeypatch.setattr(nav_env_v3, "VISIT_TIMER", True)
    nc = NoveltyCut()
    nc.reset(0.5, 0.5, 10.0)
    assert visit_features(nc, 0.5, 0.5, 0.0)[5] == 0.0
    for i in range(1, 201):                                 # circling in place: since grows by one per step
        nc.update(0.5, 0.5, 10.0)
        assert visit_features(nc, 0.5, 0.5, 0.0)[5] == pytest.approx(min(i / 90.0, 1.0))
    nc.update(1.5, 0.5, 10.0)                               # a new cell resets it
    assert visit_features(nc, 1.5, 0.5, 0.0)[5] == 0.0


# ------------------------------------------------------------------ episodes and the replay
def _episode(t_len, rng, teacher=False, terminal=False, visit=True):
    n = t_len + 1
    mem = rng.normal(size=(n, 128)).astype(np.float32)
    mem[0] = 0.0
    term = np.zeros(t_len, dtype=np.float32)
    term[-1] = 1.0 if terminal else 0.0
    ep = {
        "depth": rng.integers(0, 256, size=(n, 32, 32), dtype=np.uint8),
        "lidar": rng.uniform(0.2, 8.0, size=(n, 256)).astype(np.float32),
        "goal": (rng.normal(size=(n, 2)) * 3.0).astype(np.float32),
        "tilt": (rng.normal(size=(n, 2)) * 0.05).astype(np.float32),
        "proprio": rng.normal(size=(n, 16)).astype(np.float32),
        "mem": mem,
        "geo_dir": np.tile(np.array([[1.0, 0.0]], dtype=np.float32), (n, 1)),
        "visit": rng.uniform(0.15, 1.0, size=(n, VISIT_DIM)).astype(np.float32),  # never zero, as real rows
        "action": rng.uniform(-0.5, 0.5, size=(t_len, 6)).astype(np.float32),
        "teacher_u": (rng.uniform(-0.5, 0.5, size=(t_len, 20)).astype(np.float32) if teacher
                      else np.zeros((t_len, 20), dtype=np.float32)),
        "reward": (rng.normal(size=(t_len, 48)) * 0.1).astype(np.float32),
        "terminal": term,
        "is_teacher": teacher,
        "phase": 4,
    }
    if not visit:
        del ep["visit"]                                     # a chunk from a worker older than the visit features
    return ep


def _filled(rng, n_eps=12, device="cpu"):
    rb = EpisodeReplayV3(capacity=400, device=device)
    for e in range(n_eps):
        rb.add_episode(_episode(int(rng.integers(3, 12)), rng, teacher=(e % 3 == 0), terminal=(e % 2 == 0)))
    return rb


def test_replay_visit_field_add_gather_save_load(tmp_path):
    rng = np.random.default_rng(0)
    rb = EpisodeReplayV3(capacity=60, device="cpu")
    ep_new, ep_old = _episode(6, rng), _episode(5, rng, visit=False)
    rb.add_episode(ep_new)                                  # slots 0..6
    rb.add_episode(ep_old)                                  # slots 7..12
    assert np.array_equal(rb.visit[:7], ep_new["visit"]) and not rb.visit[7:13].any()
    anchors = np.array([2, 9])                              # step 2 of each episode
    w = rb.gather(anchors, 3, 4)
    idx, _, _ = rb.window_indices(anchors, 3, 4)
    assert w["visit"].shape == (7, 2, VISIT_DIM) and w["next_visit"].shape == (7, 2, VISIT_DIM)
    assert torch.equal(w["visit"], torch.from_numpy(rb.visit[idx]))
    assert torch.equal(w["next_visit"], torch.from_numpy(rb.visit[(idx + 1) % rb.capacity]))
    assert torch.equal(w["visit"][3, 0], torch.from_numpy(ep_new["visit"][2]))         # the anchor's observation
    assert torch.equal(w["next_visit"][3, 0], torch.from_numpy(ep_new["visit"][3]))    # and the next one
    assert not w["visit"][:, 1].any() and not w["next_visit"][:, 1].any()              # the old chunk: zeros
    sw = rb.sample_windows(16, 3, 1, rows="student")
    assert sw["visit"].shape == (4, 16, VISIT_DIM) and sw["next_visit"].shape == (4, 16, VISIT_DIM)

    d = str(tmp_path / "replay")
    rb.save(d)
    rb2 = EpisodeReplayV3(capacity=60, device="cpu")
    assert rb2.load(d) == rb.count_valid() and np.array_equal(rb2.visit, rb.visit)

    # code without the field saved over the directory: its meta.json has no field list, visit.npy is stale
    meta_path = os.path.join(d, "meta.json")
    with open(meta_path, "r", encoding="utf-8") as fh:
        meta = json.load(fh)
    del meta["fields"]
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(meta, fh)
    rb3 = EpisodeReplayV3(capacity=60, device="cpu")
    rb3.visit[:] = 1.0
    assert rb3.load(d) == rb.count_valid() and not rb3.visit.any()
    # a replay saved before the field existed: no visit.npy at all
    os.remove(os.path.join(d, "visit.npy"))
    rb4 = EpisodeReplayV3(capacity=60, device="cpu")
    rb4.visit[:] = 1.0
    assert rb4.load(d) == rb.count_valid() and not rb4.visit.any()
    assert np.array_equal(rb4.depth, rb.depth) and np.array_equal(rb4.proprio, rb.proprio)


class _FakeEnv:
    """Just what run_episode touches; observation t has depth value t and visit features 0.1 * (t + 1)."""

    active_max_steps = 10
    current_lights = None

    def __init__(self, n_steps=4):
        self.n_steps, self.t = n_steps, 0
        self.current_geo_dir = np.array([1.0, 0.0], dtype=np.float32)
        self.current_visit_feat = None

    def _obs(self):
        return (np.full((32, 32), self.t, np.uint8), np.ones(256, np.float32), np.array([3.0, 0.5], np.float32),
                np.zeros(2, np.float32), np.zeros(16, np.float32))

    def _visit(self):
        return np.full(VISIT_DIM, 0.1 * (self.t + 1), np.float32)

    def reset(self, max_terrain_height=0.14, phase=1):
        self.t = 0
        self.current_visit_feat = self._visit()
        return self._obs()

    def step(self, a):
        self.t += 1
        self.current_visit_feat = self._visit()
        done = self.t >= self.n_steps
        info = {"reason": "timeout" if done else "running", "terminal": False, "goal_dist": 1.0,
                "scalar_reward": 0.0, "geo_dir": self.current_geo_dir, "visit_feat": self.current_visit_feat}
        return self._obs(), np.zeros(48, np.float32), done, info

    def _publish_cmd_vel(self, v, w):
        pass


class _RecordingPolicy:
    def __init__(self):
        self.seen = []

    def reset(self):
        return np.zeros(128, np.float32)

    def act(self, obs, visit=None):
        self.seen.append((int(obs[0][0, 0]), np.array(visit, dtype=np.float32)))
        z = np.zeros(128, np.float32)
        return np.zeros(6, np.float32), np.zeros(20, np.float32), z, z


def test_run_episode_stores_and_feeds_visit_features():
    pol = _RecordingPolicy()
    ep, summ = v3.run_episode(_FakeEnv(4), pol, phase=4, mode="student")
    assert summ["steps"] == 4 and ep["visit"].shape == (5, VISIT_DIM) and ep["visit"].dtype == np.float32
    for t in range(5):                                      # aligned with the other per-observation arrays
        assert int(ep["depth"][t, 0, 0]) == t
        np.testing.assert_allclose(ep["visit"][t], 0.1 * (t + 1), rtol=1e-6)
    assert [s[0] for s in pol.seen] == [0, 1, 2, 3]         # the policy got each observation's own vector
    for t, (_, v) in enumerate(pol.seen):
        np.testing.assert_allclose(v, 0.1 * (t + 1), rtol=1e-6)
    rb = EpisodeReplayV3(capacity=20, device="cpu")
    assert rb.add_episode(ep) == 4 and np.array_equal(rb.visit[:5], ep["visit"])
    torch.manual_seed(0)                                    # and the real rollout policy takes it as well
    ep2, _ = v3.run_episode(_FakeEnv(3), RolloutPolicyV3(visit_features=True), phase=4, mode="student", noise=0.1)
    assert ep2["visit"].shape == (4, VISIT_DIM) and ep2["mem"].shape == (4, 128) and ep2["action"].shape == (3, 6)


# ------------------------------------------------------------------ the networks
def _inputs(b=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    return dict(
        d=torch.randint(0, 256, (b, 32, 32), dtype=torch.uint8, generator=g),
        l=torch.rand(b, 256, generator=g) * 8.0,
        g=torch.randn(b, 2, generator=g) * 4.0,
        t=torch.randn(b, 2, generator=g) * 0.1,
        p=torch.randn(b, PROPRIO_DIM, generator=g),
        v=torch.rand(b, VISIT_DIM, generator=g) * 0.85 + 0.15,
        m=torch.randn(b, 128, generator=g),
        a=torch.rand(b, 6, generator=g) - 0.5,
    )


def test_model_sizes_with_visit_features():
    for gdf in (False, True):
        actor = ActorV3(goal_dist_feature=gdf, visit_features=True)
        critic = TwinCriticV3(goal_dist_feature=gdf, visit_features=True)
        in_dim = PROPRIO_DIM + VISIT_DIM + (1 if gdf else 0)
        assert actor.perception.dyn.net[0].in_features == in_dim == critic.perception.dyn.net[0].in_features
        assert n_params(actor) - n_params(ActorV3(goal_dist_feature=gdf)) == 64 * VISIT_DIM
        assert n_params(critic) - n_params(TwinCriticV3(goal_dist_feature=gdf)) == 64 * VISIT_DIM
    assert n_params(ActorV3(visit_features=False)) == n_params(ActorV3()) == 2_129_588     # the spec's network
    assert n_params(TwinCriticV3(visit_features=False)) == 2_528_064
    x = _inputs(2)
    actor = ActorV3(goal_dist_feature=True, visit_features=True).eval()
    with torch.no_grad():
        y1, _, _, h1 = actor(x["d"], x["l"], x["g"], x["t"], torch.cat([x["p"], x["v"]], -1), x["m"])
        y2, _, _, _ = actor(x["d"], x["l"], x["g"], x["t"], torch.cat([x["p"], x["v"] + 1.0], -1), x["m"])
        y0, _, _, _ = actor(x["d"], x["l"], x["g"], x["t"], None, x["m"])                # proprio=None: zeros(22)
    assert y1.shape == (2, 20) and h1.shape == (2, 128) and y0.shape == (2, 20)
    assert not torch.allclose(y1, y2)                                                 # the visit inputs are read


@pytest.mark.parametrize("gdf", [False, True])
def test_migrated_networks_give_the_old_outputs(gdf):
    torch.manual_seed(1)
    old_a, old_c = ActorV3(goal_dist_feature=gdf).eval(), TwinCriticV3(goal_dist_feature=gdf).eval()
    new_a = ActorV3(goal_dist_feature=gdf, visit_features=True).eval()
    new_c = TwinCriticV3(goal_dist_feature=gdf, visit_features=True).eval()
    assert load_state_migrating(new_a, old_a.state_dict()) and load_state_migrating(new_c, old_c.state_dict())
    w = new_a.perception.dyn.net[0].weight
    assert not w[:, VISIT_COLS].any() and not _visit_cols(new_c).any()
    assert torch.equal(w[:, PROPRIO_DIM + VISIT_DIM:], old_a.perception.dyn.net[0].weight[:, PROPRIO_DIM:])
    x = _inputs()
    pv = torch.cat([x["p"], x["v"]], -1)
    with torch.no_grad():
        for a, b in zip(old_a(x["d"], x["l"], x["g"], x["t"], x["p"], x["m"]),
                        new_a(x["d"], x["l"], x["g"], x["t"], pv, x["m"])):
            assert torch.allclose(a, b, **TOL)
        for a, b in zip(old_c(x["d"], x["l"], x["g"], x["a"], x["t"], x["p"], x["m"]),
                        new_c(x["d"], x["l"], x["g"], x["a"], x["t"], pv, x["m"])):
            assert torch.allclose(a, b, **TOL)
        assert torch.allclose(old_c.q1_only(x["d"], x["l"], x["g"], x["a"], x["t"], x["p"], x["m"]),
                              new_c.q1_only(x["d"], x["l"], x["g"], x["a"], x["t"], pv, x["m"]), **TOL)
    # a state that already fits loads as is; the reverse direction (dropping visit inputs) is refused
    state, migrated = add_visit_columns(new_a.state_dict(), new_a)
    assert not migrated and state is not None
    with pytest.raises(ValueError):
        load_state_migrating(ActorV3(goal_dist_feature=gdf), new_a.state_dict())
    with pytest.raises(ValueError):                         # nor across a goal-distance mismatch
        load_state_migrating(ActorV3(goal_dist_feature=not gdf, visit_features=True), old_a.state_dict())


# ------------------------------------------------------------------ the agent
def _agent(**kw):
    torch.manual_seed(0)
    return TD3AgentV3(device="cpu", use_amp=False, **kw)


def test_cpu_updates_with_visit_features(tmp_path):
    rng = np.random.default_rng(6)
    rb = _filled(rng)
    agent = _agent(visit_features=True)
    w = rb.sample_windows(8, 3, 4)
    assert agent._obs(w, 0)[4].shape == (8, PROPRIO_DIM + VISIT_DIM) and w["proprio"].shape[-1] == PROPRIO_DIM
    assert _agent()._obs(w, 0)[4].shape == (8, PROPRIO_DIM)                  # flag off: visit is not read
    a_cols, c_cols = _visit_cols(agent.actor), _visit_cols(agent.critic)
    for _ in range(3):
        m = agent.update(rb.sample_windows(16, 3, 1, rows="student"), rb.sample_windows(8, 3, 4), critic_only=True)
    assert np.isfinite(m["critic_loss"]) and not torch.equal(c_cols, _visit_cols(agent.critic))
    assert torch.equal(a_cols, _visit_cols(agent.actor))                      # critic-only: the actor is untouched
    for _ in range(4):
        m2 = agent.update(rb.sample_windows(16, 3, 1, rows="student"), rb.sample_windows(8, 3, 4))
        m = m2 if "actor_loss" in m2 else m
    assert np.isfinite(m["actor_loss"]) and not torch.equal(a_cols, _visit_cols(agent.actor))
    assert np.isfinite(agent.pretrain_bc_step(rb.sample_windows(8, 3, 4, rows="teacher")))

    path = str(tmp_path / "v.pt")
    agent.save(path)
    assert torch.load(path, map_location="cpu", weights_only=False)["visit_features"] is True
    pol = RolloutPolicyV3(visit_features=True)
    assert pol.load_checkpoint(path) and not pol.migrated
    pol.reset()
    obs = (np.zeros((32, 32), np.uint8), np.ones(256, np.float32), np.array([3.0, 1.0], np.float32),
           np.zeros(2, np.float32), np.zeros(16, np.float32))
    v = np.array([0.7, 0.9, 0.0, 0.7, 1.0, 0.3], np.float32)
    a, _, _, _ = pol.act(obs, visit=v)
    agent.reset_episode_memory()
    a_ref, _, _, _, _ = agent.select_action(*obs, visit_vec=v)
    assert np.allclose(a, a_ref, atol=1e-5)
    agent.reset_episode_memory()
    a_other, _, _, _, _ = agent.select_action(*obs, visit_vec=v + 1.0)
    assert not np.allclose(a_other, a_ref)


def _assert_same_nets(old, new, w):
    """Every network of the two agents gives the same outputs on window w (new reads its visit features)."""
    m = w["mem_start"]
    with torch.no_grad():
        for k in range(w["proprio"].shape[0]):
            o_old, o_new = old._obs(w, k), new._obs(w, k)
            assert o_new[4].shape[-1] == o_old[4].shape[-1] + VISIT_DIM
            for name in ("actor", "actor_target"):
                for a, b in zip(getattr(old, name)(*o_old, mem_in=m), getattr(new, name)(*o_new, mem_in=m)):
                    assert torch.allclose(a, b, **TOL), name
            for name in ("critic", "critic_target"):
                qo = getattr(old, name)(o_old[0], o_old[1], o_old[2], w["action"][k], o_old[3], o_old[4], mem_in=m)
                qn = getattr(new, name)(o_new[0], o_new[1], o_new[2], w["action"][k], o_new[3], o_new[4], mem_in=m)
                for a, b in zip(qo, qn):
                    assert torch.allclose(a, b, **TOL), name
    y_old, h_old = old.td_target(w, smooth=False)
    y_new, h_new = new.td_target(w, smooth=False)
    assert torch.allclose(y_old, y_new, **TOL) and torch.allclose(h_old, h_new, **TOL)


def test_agent_checkpoint_migration(tmp_path):
    rng = np.random.default_rng(11)
    rb = _filled(rng)
    old = _agent()
    for _ in range(4):                                      # moved weights, Adam state and a polyak'd target
        old.update(rb.sample_windows(16, 3, 1, rows="student"), rb.sample_windows(8, 3, 4))
    path = str(tmp_path / "old.pt")
    old.save(path)
    ck = torch.load(path, map_location="cpu", weights_only=False)
    del ck["visit_features"]                                # as written before this change
    torch.save(ck, path)

    new = _agent(visit_features=True)
    for _ in range(2):                                      # an agent with optimiser state of its own
        new.update(rb.sample_windows(16, 3, 1, rows="student"), rb.sample_windows(8, 3, 4))
    info = new.load(path, ramp_updates=5)
    assert info["migrated"] and not info["opts_loaded"] and info["total_it"] == old.total_it
    assert len(new.actor_opt.state) == 0 and len(new.critic_opt.state) == 0       # fresh optimisers
    assert new.actor_updates == old.actor_updates and new.actor_ramp == (old.actor_updates, 5)
    assert float(rb.visit[rb.valid].min()) > 0.0                                   # the visit inputs are non-zero
    _assert_same_nets(old, new, rb.gather(np.flatnonzero(rb.valid)[:24], 3, 1))

    m = {}
    while "actor_loss" not in m:                            # training goes on with the wider layers
        m = new.update(rb.sample_windows(16, 3, 1, rows="student"), rb.sample_windows(8, 3, 4))
    assert np.isfinite(m["critic_loss"]) and np.isfinite(m["actor_loss"])
    assert float(new.actor_opt.param_groups[0]["lr"]) == pytest.approx(new.lr_actor / 5)
    path2 = str(tmp_path / "new.pt")
    new.save(path2)
    info2 = _agent(visit_features=True).load(path2)
    assert not info2["migrated"] and info2["opts_loaded"]
    with pytest.raises(ValueError):                         # a visit checkpoint does not load with the flag off
        _agent().load(path2)


def test_rollout_policy_migrates_an_old_actor_file(tmp_path):
    old = _agent()
    path = str(tmp_path / "actor_v3.pt")
    torch.save({"format": "td3_v3", "actor": old.actor_state_cpu(), "total_it": 0, "phase": 4}, path)  # pre-change
    pol_old, pol_new = RolloutPolicyV3(), RolloutPolicyV3(visit_features=True)
    assert pol_old.load_checkpoint(path) and not pol_old.migrated
    assert pol_new.load_checkpoint(path) and pol_new.migrated
    rng = np.random.default_rng(3)
    pol_old.reset()
    pol_new.reset()
    for _ in range(3):                                      # same actions and memory along an episode
        obs = (rng.integers(0, 256, (32, 32), dtype=np.uint8), rng.uniform(0.2, 8.0, 256).astype(np.float32),
               rng.normal(size=2).astype(np.float32), np.zeros(2, np.float32), rng.normal(size=16).astype(np.float32))
        out_old = pol_old.act(obs)
        out_new = pol_new.act(obs, visit=rng.uniform(0.15, 1.0, VISIT_DIM).astype(np.float32))
        for a, b in zip(out_old, out_new):
            assert np.allclose(a, b, atol=1e-6, rtol=1e-5)
    full = str(tmp_path / "latest.pt")                      # a whole learner checkpoint migrates the same way
    old.save(full)
    pol2 = RolloutPolicyV3(visit_features=True)
    assert pol2.load_checkpoint(full) and pol2.migrated
    new_file = str(tmp_path / "actor_visit.pt")
    torch.save({"format": "td3_v3", "actor": pol_new.actor.state_dict(), "visit_features": True}, new_file)
    with pytest.raises(ValueError):                         # a worker with the flag off refuses a visit actor
        RolloutPolicyV3().load_checkpoint(new_file)


# ------------------------------------------------------------------ CUDA graphs
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs need a GPU")
def test_cuda_graph_steps_match_eager_with_visit_features():
    rng = np.random.default_rng(8)
    rb = _filled(rng, n_eps=16, device="cuda")
    torch.manual_seed(0)
    kw = dict(device="cuda", use_amp=False, smooth_sigma=0.0, visit_features=True)
    eager = TD3AgentV3(use_cuda_graphs=False, **kw)
    graph = TD3AgentV3(use_cuda_graphs=True, **kw)
    nets = ("actor", "actor_target", "critic", "critic_target", "aux_head", "geo_head")
    for name in nets:
        getattr(graph, name).load_state_dict(getattr(eager, name).state_dict())
    wins = [(rb.sample_windows(32, 3, 1, rows="student"), rb.sample_windows(8, 3, 4)) for _ in range(6)]
    for i, (cw, aw) in enumerate(wins):
        me, mg = eager.update(cw, aw), graph.update(cw, aw)
        assert me.keys() == mg.keys()
        for k in me:
            assert abs(me[k] - mg[k]) <= 1e-4 * max(1.0, abs(me[k])), (i, k, me[k], mg[k])
    assert set(graph._graphs) == {"critic", "actor"}
    for name in nets:
        for a, b in zip(getattr(eager, name).parameters(), getattr(graph, name).parameters()):
            assert torch.allclose(a, b, atol=1e-5, rtol=1e-4), name


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs need a GPU")
def test_cuda_graph_after_migration_matches_eager(tmp_path):
    rng = np.random.default_rng(12)
    rb = _filled(rng, n_eps=16, device="cuda")
    torch.manual_seed(0)
    path = str(tmp_path / "old.pt")
    TD3AgentV3(device="cuda", use_amp=False, use_cuda_graphs=False).save(path)      # no visit inputs
    kw = dict(device="cuda", use_amp=False, smooth_sigma=0.0, visit_features=True)
    eager = TD3AgentV3(use_cuda_graphs=False, **kw)
    graph = TD3AgentV3(use_cuda_graphs=True, **kw)
    assert eager.load(path, ramp_updates=3)["migrated"] and graph.load(path, ramp_updates=3)["migrated"]
    for i in range(6):                                      # 3 actor updates: the whole LR ramp on fresh moments
        cw, aw = rb.sample_windows(32, 3, 1, rows="student"), rb.sample_windows(8, 3, 4)
        me, mg = eager.update(cw, aw), graph.update(cw, aw)
        for k in me:
            assert abs(me[k] - mg[k]) <= 1e-4 * max(1.0, abs(me[k])), (i, k, me[k], mg[k])
    assert eager.actor_ramp is None and graph.actor_ramp is None
    for name in ("actor", "critic"):
        for a, b in zip(getattr(eager, name).parameters(), getattr(graph, name).parameters()):
            assert torch.allclose(a, b, atol=1e-5, rtol=1e-4), name
        assert _visit_cols(getattr(graph, name)).any()      # the zero columns have started to learn
