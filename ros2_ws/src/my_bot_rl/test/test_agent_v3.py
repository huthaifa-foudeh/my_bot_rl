"""v3 replay (whole episodes, clamped burn-in windows, terminal vs truncation) and the v3 TD3 agent (CPU)."""

import numpy as np
import pytest
import torch

from my_bot_rl.agent.replay_v3 import EpisodeReplayV3
from my_bot_rl.agent.td3_v3 import RolloutPolicyV3, TD3AgentV3
from my_bot_rl.model_v3 import ActorV3, TwinCriticV3


def _episode(t_len, rng, teacher=False, terminal=False, mem_scale=1.0, tag=0.0):
    n = t_len + 1
    mem = rng.normal(size=(n, 128)).astype(np.float32) * mem_scale
    mem[0] = 0.0                                          # reset state at step 0
    term = np.zeros(t_len, dtype=np.float32)
    term[-1] = 1.0 if terminal else 0.0
    goal = rng.normal(size=(n, 2)).astype(np.float32) * 3.0
    goal[:, 0] = tag                                      # lets a test recognise the episode
    return {
        "depth": rng.integers(0, 256, size=(n, 32, 32), dtype=np.uint8),
        "lidar": rng.uniform(0.2, 8.0, size=(n, 256)).astype(np.float32),
        "goal": goal,
        "tilt": rng.normal(size=(n, 2)).astype(np.float32) * 0.05,
        "proprio": rng.normal(size=(n, 16)).astype(np.float32),
        "mem": mem,
        "geo_dir": np.tile(np.array([[1.0, 0.0]], dtype=np.float32), (n, 1)),
        "action": rng.uniform(-0.5, 0.5, size=(t_len, 6)).astype(np.float32),
        "teacher_u": (rng.uniform(-0.5, 0.5, size=(t_len, 20)).astype(np.float32) if teacher
                      else np.zeros((t_len, 20), dtype=np.float32)),
        "reward": rng.normal(size=(t_len, 48)).astype(np.float32) * 0.1,
        "terminal": term,
        "is_teacher": teacher,
        "phase": 1,
    }


def test_windows_clamp_to_episode():
    rng = np.random.default_rng(0)
    rb = EpisodeReplayV3(capacity=64, device="cpu")
    rb.add_episode(_episode(5, rng))          # slots 0..5 (5 = last obs)
    rb.add_episode(_episode(2, rng))          # slots 6..8
    rb.add_episode(_episode(7, rng))          # slots 9..16
    assert rb.count_valid() == 14
    assert not rb.valid[5] and not rb.valid[8] and not rb.valid[16]
    # anchor at step 0 of episode 2: no burn-in, stored state = reset state
    idx, bi, tm = rb.window_indices(np.array([9]), 3, 4)
    assert idx[:, 0].tolist() == [9, 9, 9, 9, 10, 11, 12] and not bi.any() and tm[:, 0].all()
    # anchor at step 4 (last transition) of episode 0: full burn-in, only the anchor trains
    idx, bi, tm = rb.window_indices(np.array([4]), 3, 4)
    assert idx[:, 0].tolist() == [1, 2, 3, 4, 4, 4, 4] and bi.all() and tm[:, 0].tolist() == [True, False, False, False]
    # anchor at step 1 of episode 1: one burn-in step, from that episode's step 0
    idx, bi, tm = rb.window_indices(np.array([7]), 3, 4)
    assert idx[:, 0].tolist() == [6, 6, 6, 7, 7, 7, 7] and bi[:, 0].tolist() == [False, False, True]
    w = rb.gather(np.array([7]), 3, 4)
    assert torch.allclose(w["mem_start"], torch.zeros(1, 128))
    assert float(w["done"][3, 0]) == 1.0      # last transition of its episode


def test_wraparound_never_mixes_episodes():
    rng = np.random.default_rng(1)
    rb = EpisodeReplayV3(capacity=97, device="cpu")
    for e in range(60):
        rb.add_episode(_episode(int(rng.integers(1, 15)), rng, teacher=(e % 4 == 0), tag=float(e)))
    for _ in range(20):
        anchors = rng.choice(np.flatnonzero(rb.valid), size=32)
        idx, bi, tm = rb.window_indices(anchors, 3, 4)
        eid = rb.ep_id[anchors]
        for j in range(32):
            act = [k for k in range(3) if bi[k, j]] + [3 + k for k in range(4) if tm[k, j]]
            assert all(rb.ep_id[idx[k, j]] == eid[j] for k in act)
            steps = [rb.step[idx[k, j]] for k in act]
            assert steps == list(range(steps[0], steps[0] + len(steps)))
            assert all(rb.valid[idx[3 + k, j]] for k in range(4) if tm[k, j])
            # the next observation of every training position belongs to the same episode
            assert all(rb.ep_id[(idx[3 + k, j] + 1) % rb.capacity] == eid[j] for k in range(4) if tm[k, j])


def test_student_rows_only_for_the_critic():
    rng = np.random.default_rng(2)
    rb = EpisodeReplayV3(capacity=200, device="cpu")
    for e in range(10):
        rb.add_episode(_episode(8, rng, teacher=(e % 2 == 0)))
    w = rb.sample_windows(256, 3, 1, rows="student")
    assert float(w["is_teacher"].max()) == 0.0
    w = rb.sample_windows(256, 3, 1, rows="teacher")
    assert float(w["is_teacher"].min()) == 1.0
    assert rb.count_student() == 40 and rb.count_teacher() == 40


def test_save_load_roundtrip(tmp_path):
    rng = np.random.default_rng(3)
    rb = EpisodeReplayV3(capacity=50, device="cpu")
    for _ in range(9):
        rb.add_episode(_episode(int(rng.integers(2, 9)), rng))
    rb.save(str(tmp_path))
    rb2 = EpisodeReplayV3(capacity=50, device="cpu")
    assert rb2.load(str(tmp_path)) == rb.count_valid()
    assert rb2.ptr == rb.ptr and rb2.next_ep_id == rb.next_ep_id
    assert np.array_equal(rb2.ep_id, rb.ep_id) and np.array_equal(rb2.depth, rb.depth)


def _agent():
    torch.manual_seed(0)
    return TD3AgentV3(device="cpu", use_amp=False)


def _filled(rng, n_eps=12, device="cpu"):
    rb = EpisodeReplayV3(capacity=400, device=device)
    for e in range(n_eps):
        rb.add_episode(_episode(int(rng.integers(3, 12)), rng, teacher=(e % 3 == 0), terminal=(e % 2 == 0)))
    return rb


def test_td_target_bootstraps_only_through_truncations():
    rng = np.random.default_rng(4)
    rb = EpisodeReplayV3(capacity=100, device="cpu")
    rb.add_episode(_episode(4, rng, terminal=True))      # goal or rollover at the last step
    rb.add_episode(_episode(4, rng, terminal=False))     # time-out at the last step
    agent = _agent()
    last_term, last_trunc = 3, 8
    w = rb.gather(np.array([last_term, last_trunc]), 3, 1)
    y, h_on = agent.td_target(w, smooth=False)
    r = w["reward"][3]
    assert torch.allclose(y[0], r[0])                     # terminal: y = r exactly
    assert not torch.allclose(y[1], r[1])                 # truncation: y = r + gamma * Q'(s_T)
    assert h_on.shape == (2, 128)


def test_td_target_takes_the_whole_twin_with_the_lower_scalar_q():
    rng = np.random.default_rng(6)
    rb = EpisodeReplayV3(capacity=100, device="cpu")
    rb.add_episode(_episode(4, rng, terminal=False))
    agent = _agent()
    w = rb.gather(np.array([3]), 3, 1)
    lo, hi = torch.zeros(1, 48), torch.zeros(1, 48)
    lo[:, :16] = -1.0                      # lower on goal (and so on scalar_q) ...
    lo[:, 32:] = 0.2                       # ... but higher on proximity: a per-channel minimum would match neither twin
    for t1, t2 in ((lo, hi), (hi, lo)):
        agent.critic_target = lambda *args, t1=t1, t2=t2, **kw: (t1, t2)
        y, _ = agent.td_target(w, smooth=False)
        assert torch.allclose(y, w["reward"][3].float() + agent.gamma * lo)


def test_burn_in_starts_from_stored_state():
    rng = np.random.default_rng(5)
    rb = EpisodeReplayV3(capacity=100, device="cpu")
    ep = _episode(10, rng, mem_scale=3.0)
    rb.add_episode(ep)
    agent = _agent()
    w = rb.gather(np.array([6]), 3, 1)                  # burn-in over steps 3, 4, 5 from the stored h_3
    assert torch.allclose(w["mem_start"][0], torch.from_numpy(ep["mem"][3]).half().float())
    h = w["mem_start"]
    with torch.no_grad():
        for k in range(3):
            _, _, _, h = agent.actor(w["depth"][k], w["lidar"][k], w["goal"][k], w["tilt"][k], w["proprio"][k],
                                     mem_in=h)
        assert torch.allclose(agent._burn_in(agent.actor, w), h, atol=1e-6)


def test_updates_run_and_respect_modes():
    rng = np.random.default_rng(6)
    rb = _filled(rng)
    agent = _agent()
    actor_before = [p.detach().clone() for p in agent.actor.parameters()]
    for _ in range(4):
        m = agent.update(rb.sample_windows(16, 3, 1, rows="student"), rb.sample_windows(8, 3, 4), critic_only=True)
    assert np.isfinite(m["critic_loss"]) and "actor_loss" not in m
    assert all(torch.equal(a, b) for a, b in zip(actor_before, agent.actor.parameters()))
    for _ in range(4):
        m2 = agent.update(rb.sample_windows(16, 3, 1, rows="student"), rb.sample_windows(8, 3, 4))
        if "actor_loss" in m2:
            m = m2
    assert np.isfinite(m["actor_loss"]) and 0.0 <= m["student_frac"] <= 1.0
    assert any(not torch.equal(a, b) for a, b in zip(actor_before, agent.actor.parameters()))
    bc = agent.pretrain_bc_step(rb.sample_windows(8, 3, 4, rows="teacher"))
    assert np.isfinite(bc)


def test_actor_loss_does_not_move_the_critic():
    rng = np.random.default_rng(7)
    rb = _filled(rng)
    agent = _agent()
    agent.total_it = 1                                   # next update is an actor update
    critic_before = [p.detach().clone() for p in agent.critic.parameters()]
    agent.update(None, rb.sample_windows(8, 3, 4))
    assert all(torch.equal(a, b) for a, b in zip(critic_before, agent.critic.parameters()))
    assert all(p.requires_grad for p in agent.critic.parameters())


def test_actor_phase_resets_adam_and_ramps_lr(tmp_path):
    rng = np.random.default_rng(9)
    rb = _filled(rng)
    agent = _agent()
    for _ in range(3):
        agent.pretrain_bc_step(rb.sample_windows(8, 3, 4, rows="teacher"))
    assert len(agent.actor_opt.state) > 0                       # BC leaves Adam moments behind
    agent.start_actor_phase(ramp_updates=4)
    assert len(agent.actor_opt.state) == 0 and agent.actor_ramp == (agent.actor_updates, 4)
    base, seen = agent.lr_actor, []
    while agent.actor_ramp is not None:
        n0 = agent.actor_updates
        agent.update(rb.sample_windows(16, 3, 1, rows="student"), rb.sample_windows(8, 3, 4))
        if agent.actor_updates > n0:
            seen.append(float(agent.actor_opt.param_groups[0]["lr"]))
            if len(seen) == 2:                                  # a resume in the middle continues the ramp
                path = str(tmp_path / "ramp.pt")
                agent.save(path)
                agent2 = _agent()
                agent2.load(path)
                assert agent2.actor_ramp == agent.actor_ramp
    assert seen == pytest.approx([base * k / 4 for k in (1, 2, 3, 4)])


def test_checkpoint_and_rollout_policy(tmp_path):
    agent = _agent()
    path = str(tmp_path / "a.pt")
    agent.total_it = 17
    agent.save(path)
    agent2 = _agent()
    info = agent2.load(path)
    assert info["total_it"] == 17 and info["opts_loaded"]
    pol = RolloutPolicyV3()
    assert pol.load_checkpoint(path)
    h0 = pol.reset()
    obs = (np.zeros((32, 32), np.uint8), np.ones(256, np.float32), np.array([3.0, 1.0], np.float32),
           np.zeros(2, np.float32), np.zeros(16, np.float32))
    a, y, h_in, h_out = pol.act(obs)
    assert a.shape == (6,) and y.shape == (20,) and np.allclose(h_in, h0) and not np.allclose(h_out, 0.0)
    a_ref, _, _, h_ref, _ = agent.select_action(*obs)
    assert np.allclose(a, a_ref, atol=1e-5)


def test_goal_distance_feature_sizes():
    n = lambda m: sum(p.numel() for p in m.parameters())
    assert n(ActorV3(goal_dist_feature=True)) - n(ActorV3()) == 64
    assert n(TwinCriticV3(goal_dist_feature=True)) - n(TwinCriticV3()) == 64
    actor = ActorV3(goal_dist_feature=True).eval()
    b = 2
    x = (torch.zeros(b, 32, 32, dtype=torch.uint8), torch.ones(b, 256), torch.tensor([[0.3, 0.0], [12.0, 0.0]]),
         torch.zeros(b, 2), torch.zeros(b, 16))
    e = actor.perception(*x)
    assert not torch.allclose(e[0], e[1])                # same scan, different goal distance


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs need a GPU")
def test_cuda_graph_steps_match_eager():
    rng = np.random.default_rng(8)
    rb = _filled(rng, n_eps=16, device="cuda")
    torch.manual_seed(0)
    kw = dict(device="cuda", use_amp=False, smooth_sigma=0.0)          # no target noise: both paths deterministic
    eager = TD3AgentV3(use_cuda_graphs=False, **kw)
    graph = TD3AgentV3(use_cuda_graphs=True, **kw)
    nets = ("actor", "actor_target", "critic", "critic_target", "aux_head", "geo_head")
    for name in nets:
        getattr(graph, name).load_state_dict(getattr(eager, name).state_dict())
    wins = [(rb.sample_windows(32, 3, 1, rows="student"), rb.sample_windows(8, 3, 4)) for _ in range(8)]
    for i, (cw, aw) in enumerate(wins):
        if i == 5:
            eager.w_prox = graph.w_prox = 0.4                           # a loss hyper-parameter change recaptures
        me, mg = eager.update(cw, aw), graph.update(cw, aw)
        assert me.keys() == mg.keys()
        for k in me:
            assert abs(me[k] - mg[k]) <= 1e-4 * max(1.0, abs(me[k])), (i, k, me[k], mg[k])
    assert set(graph._graphs) == {"critic", "actor"}
    for name in nets:
        for a, b in zip(getattr(eager, name).parameters(), getattr(graph, name).parameters()):
            assert torch.allclose(a, b, atol=1e-5, rtol=1e-4), name
    g_before = graph._graphs["actor"]["graph"]
    graph.set_lrs(lr_actor=3e-6)                                        # applied in place: no recapture
    graph.update(*wins[1])
    assert graph._graphs["actor"]["graph"] is g_before
    assert float(graph.actor_opt.param_groups[0]["lr"]) == pytest.approx(3e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs need a GPU")
def test_cuda_graph_actor_phase_matches_eager():
    rng = np.random.default_rng(10)
    rb = _filled(rng, n_eps=16, device="cuda")
    torch.manual_seed(0)
    kw = dict(device="cuda", use_amp=False, smooth_sigma=0.0)
    eager = TD3AgentV3(use_cuda_graphs=False, **kw)
    graph = TD3AgentV3(use_cuda_graphs=True, **kw)
    nets = ("actor", "actor_target", "critic", "critic_target", "aux_head", "geo_head")
    for name in nets:
        getattr(graph, name).load_state_dict(getattr(eager, name).state_dict())
    wins = [(rb.sample_windows(32, 3, 1, rows="student"), rb.sample_windows(8, 3, 4)) for _ in range(10)]
    for cw, aw in wins[:4]:
        eager.update(cw, aw)
        graph.update(cw, aw)
    g_before = graph._graphs["actor"]["graph"]
    eager.start_actor_phase(ramp_updates=3)
    graph.start_actor_phase(ramp_updates=3)
    for i, (cw, aw) in enumerate(wins[4:]):                             # 3 actor updates: the whole ramp
        me, mg = eager.update(cw, aw), graph.update(cw, aw)
        for k in me:
            assert abs(me[k] - mg[k]) <= 1e-4 * max(1.0, abs(me[k])), (i, k, me[k], mg[k])
    assert graph._graphs["actor"]["graph"] is not g_before              # recaptured on the fresh optimiser state
    assert eager.actor_ramp is None and graph.actor_ramp is None
    assert float(graph.actor_opt.param_groups[0]["lr"]) == pytest.approx(graph.lr_actor)
    # Fresh Adam moments make each step ~lr * g / (|g| + eps) per element, so an element whose gradient is ~0 can step
    # either way after a rounding difference between the captured and the eager kernels (seen: one element in each of
    # two tensors, 1.5-1.9e-5 apart, in about half the runs). Allow a few such elements, each within the 4 * lr that the
    # three ramp steps can add up to; a real graph bug (a stale optimiser state, say) moves many elements.
    for name in nets:
        for a, b in zip(getattr(eager, name).parameters(), getattr(graph, name).parameters()):
            off = (a - b).abs()[~torch.isclose(a, b, atol=1e-5, rtol=1e-4)]
            assert off.numel() <= 4 and (off.numel() == 0 or float(off.max()) <= 4 * eager.lr_actor), \
                (name, off.numel(), off.max().item() if off.numel() else 0.0)
