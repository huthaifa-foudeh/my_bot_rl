"""
Offline test of the BC -> RL switch of the v3 learner (docs/EXPERIMENTS_V3.md, section 5.2, hypothesis 1).

Question: does the actor's Adam state from the BC phase inflate the first RL steps? From a copy of a saved agent and
replay (latest.pt and replay_v3/ from checkpoints/v3), re-converge BC on the teacher rows as the run does, snapshot,
then run the same RL updates (same samples) three ways:
  a) Adam state kept from BC (what the learner did before the fix),
  b) Adam reset,
  c) Adam reset + linear LR ramp over 500 actor updates (the same ramp as TD3AgentV3.start_actor_phase(500)).
Every 50 actor updates it reports: BC MSE on fixed teacher windows, mean |action change| on fixed student windows
against the BC actor, distance of the actor weights from BC, the step size in units of one plain lr-sized step
(1.0 = every weight moved by lr), and the actor's gradient norm.

Usage (copy the files first: the learner rewrites them at the end of every cycle):
    python3 tools/v3_checks/bc_to_rl_switch.py /tmp/adam_exp      # dir with latest.pt and replay_v3/
Runs on the GPU in about 6 minutes next to a running training; writes results.json into that directory.
"""
import functools
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "ros2_ws", "src", "my_bot_rl"))
from my_bot_rl.agent import v3_common as v3  # noqa: E402
from my_bot_rl.agent.replay_v3 import EpisodeReplayV3  # noqa: E402
from my_bot_rl.agent.td3_v3 import TD3AgentV3, _wmean  # noqa: E402

print = functools.partial(print, flush=True)  # noqa: A001
torch.set_num_threads(2)
SRC = sys.argv[1] if len(sys.argv) > 1 else "/tmp/adam_exp"
LR = 1e-4
N_IT = 1200                      # update() calls per variant (policy_delay 2 -> 600 actor updates)
EVERY = 100


def new_agent(path):
    ag = TD3AgentV3(lr_actor=LR, lr_critic=3e-4, device="cuda")
    ag.load(path)
    ag.lidar_dropout_prob = v3.lidar_dropout(1)
    ag.w_prox = v3.w_prox(1)
    return ag


def flat(ag):
    return torch.cat([p.detach().reshape(-1).float() for p in ag.actor.parameters()])


@torch.no_grad()
def unroll(ag, E):
    ag.actor.eval()
    h0 = ag._burn_in(ag.actor, E)
    u = ag._unroll(E, h0, None)
    ag.actor.train()
    return u


@torch.no_grad()
def bc_mse(ag, E):
    u = unroll(ag, E)
    bi = int(E["burn_in"])
    tot = 0.0
    for k in range(int(E["train_steps"])):
        m = E["train_mask"][k] * E["is_teacher"][bi + k]
        tot += float(_wmean(((u["y"][k] - E["teacher_u"][bi + k]) ** 2).mean(-1), m)) / int(E["train_steps"])
    return tot


@torch.no_grad()
def act_change(ag, E, ref):
    u = unroll(ag, E)
    d, n = 0.0, 0.0
    for k in range(int(E["train_steps"])):
        m = E["train_mask"][k]
        d += float((((u["y"][k][:, :6] - ref[k]).abs().mean(-1)) * m).sum())
        n += float(m.sum())
    return d / max(n, 1.0)


def adam_sqrt_v(ag):
    vals = [st["exp_avg_sq"].sqrt().mean().item() for st in ag.actor_opt.state.values() if "exp_avg_sq" in st]
    return float(np.mean(vals)) if vals else float("nan")


def main():
    t0 = time.time()
    base = new_agent(f"{SRC}/latest.pt")
    replay = EpisodeReplayV3(capacity=66_000, device="cuda")
    n = replay.load(f"{SRC}/replay_v3")
    print(f"replay {n:,} (teacher {replay.count_teacher():,}, student {replay.count_student():,}), it={base.total_it}")
    np.random.seed(0)
    torch.manual_seed(0)
    e_t = replay.sample_windows(256, 3, 4, rows="teacher")
    e_s = replay.sample_windows(256, 3, 4, rows="student")

    # 1. BC re-convergence: the state the learner is in at the switch
    print(f"before BC: BC MSE {bc_mse(base, e_t):.4f}")
    gn_bc = []
    for i in range(1500):
        base.pretrain_bc_step(replay.sample_windows(32, 3, 4, rows="teacher"))
        if i >= 1400:
            gn_bc.append(float(torch.norm(torch.stack([p.grad.norm() for p in base._actor_params()
                                                        if p.grad is not None]))))
    print(f"after BC: BC MSE {bc_mse(base, e_t):.4f} | BC grad norm (last 100 steps, after clip) {np.mean(gn_bc):.4f}"
          f" | Adam mean sqrt(v) {adam_sqrt_v(base):.2e} | {time.time() - t0:.0f}s")
    snap = f"{SRC}/bc_snapshot.pt"
    base.save(snap)
    theta_bc = flat(base)
    ref = [y[:, :6].clone() for y in unroll(base, e_s)["y"]]
    n_par = theta_bc.numel()
    del base
    torch.cuda.empty_cache()

    # 2. the same RL updates three ways
    results = {}
    for variant in ("a_kept", "b_reset", "c_reset_ramp"):
        ag = new_agent(snap)
        if variant != "a_kept":
            ag.reset_actor_optimizer()
        np.random.seed(1)
        torch.manual_seed(1)
        rows, prev, gns, steps = [], flat(ag), [], []
        a0 = ag.actor_updates
        for it in range(1, N_IT + 1):
            if variant == "c_reset_ramp":
                ag.set_lrs(lr_actor=LR * min(1.0, (ag.actor_updates - a0 + 1) / 500.0))
            cw = replay.sample_windows(128, 3, 1, rows="student")
            aw = replay.sample_windows(32, 3, 4) if (ag.total_it + 1) % ag.policy_delay == 0 else None
            m = ag.update(cw, aw)
            if "actor_grad_norm" in m and aw is not None:
                cur = flat(ag)
                steps.append(float((cur - prev).norm()) / (LR * n_par ** 0.5))
                gns.append(m["actor_grad_norm"])
                prev = cur
            if it % EVERY == 0:
                rows.append({"actor_updates": ag.actor_updates - a0, "bc_mse": round(bc_mse(ag, e_t), 4),
                             "act_change": round(act_change(ag, e_s, ref), 4),
                             "dist_from_bc": round(float((flat(ag) - theta_bc).norm()), 4),
                             "step_ratio_mean": round(float(np.mean(steps[-50:])), 2),
                             "grad_norm_mean": round(float(np.mean(gns[-50:])), 3)})
        results[variant] = rows
        print(f"--- {variant} ({time.time() - t0:.0f}s)")
        for r in rows:
            print("   ", r)
        del ag
        torch.cuda.empty_cache()

    with open(f"{SRC}/results.json", "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=1)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
