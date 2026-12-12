"""
TD3 for the v3 stack (frozen stereo -> 32x32 Z_tilde, circular polar CNN, residual MLP actor with a 128-D GRU memory,
3-head 48-D twin critic), with the fixes of docs/specification/REVIEW.md:

  * Fix A (2.1): the critic is trained on the memory the actor will query it with. Its anchors are sampled uniformly
    from student transitions (so terminal transitions are not under-sampled), and the memory entering each anchor is
    rebuilt by a stored-state burn-in of up to 3 steps with the current actor (and, in parallel, the target actor for
    the TD target). The actor's windows use the same burn-in, so both see the same kind of h.
  * 2.2: h is detached where the critic reads it inside the actor loss, so no gradient of Q reaches the GRU.
  * 2.3: critic-only warm-up is a mode of update() (critic_only=True); the training script runs it before the first
    actor update.
  * 2.4: the TD target uses the separate `terminal` flag, so time-outs and stuck cut-offs bootstrap.
  * 4: the last Linear of each Q and the TD target run in FP32 (TwinCriticV3 does it).
  * 5: log(1 + ||g||) is appended to the dynamics vector (goal_dist_feature=True).

Visit features (visit_features=True, MY_BOT_RL_V3_VISIT_FEATURES=1; off by default): the 6 visit features of each
observation (env/nav_env_v3.py, replay field "visit") follow the proprio vector wherever it enters the actor or the
critic, so the dynamics vector is [proprio 16 | visit 6 | log-distance 1]. A checkpoint or actor file saved without
them loads with zero input columns for them (networks.add_visit_columns), so it gives the same outputs as before;
TD3AgentV3.load then starts fresh optimisers, with the actor LR ramp of start_actor_phase.

Spec invariant 1: teacher episodes (whole-episode is_teacher flag) never enter the TD loss; in the actor loss the
critic term is evaluated on student rows only, and teacher rows add a proportional BC term
lambda_bc * mean_over_batch(is_teacher * MSE(y, teacher_u)) plus the recurrent observer losses. Rows the A* teacher
drove inside a student episode (replay "assist") are student rows, in the TD loss and the critic term, and add
lambda_bc_assist * mean_over_batch(assist * MSE(y, teacher_u)).

Observer losses (training-only heads, not part of the deployed actor):
  L_mem,aux (19-D): next goal / 8, mean |wheel omega|, exp(-0.5 * min range) of 16 LiDAR sectors (as v2).
  L_mem,geo (2-D): unit vector of the geodesic descent direction at the next state, in the robot frame. The spec names
  this head without defining it; this definition is ours (the env computes it from the A* distance field).

Speed: one update is thousands of small kernels (burn-in, BPTT, twin critic), so on the GPU the critic step and the
actor step are each captured once as a CUDA graph (forward, backward, clipping and the AdamW step) and replayed with
the new windows copied into static buffers. The first call of each step runs eagerly and is a real update; a change of
window shapes or of a loss hyper-parameter (w_prox, LiDAR dropout, ...) recaptures. Learning rates are device tensors,
so set_lrs() changes them without a recapture.
"""

import copy
import os
import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..model_v3.encoders import VISIT_DIM
from ..model_v3.networks import MEM_DIM, ActorV3, TwinCriticV3, load_state_migrating

torch.set_float32_matmul_precision("high")

Q_W_TILT = 0.35
CRITIC_KEYS = ("critic_loss", "critic_grad_norm", "q_goal_mean", "q_tilt_mean", "q_prox_mean", "q1_mean",
               "td_target_mean", "terminal_frac")
ACTOR_KEYS = ("actor_loss", "actor_grad_norm", "rl_loss", "bc_loss", "l_pred", "l_smooth", "l_sat", "mem_aux_loss",
              "mem_geo_loss", "student_frac")


def mem_aux_target(next_goal: torch.Tensor, next_lidar: torch.Tensor, next_proprio: torch.Tensor) -> torch.Tensor:
    g = torch.clamp(next_goal.float() / 8.0, -2.0, 2.0)
    w = next_proprio[:, 10:14].float().abs().mean(dim=-1, keepdim=True)
    lid16 = torch.clamp(next_lidar.float(), 0.05, 12.0).view(-1, 16, 16).min(dim=-1).values
    return torch.cat([g, w, torch.exp(-0.5 * lid16)], dim=-1)


def scalar_q(q48: torch.Tensor, w_prox: float) -> torch.Tensor:
    """[Q_goal 16 | Q_tilt 16 | Q_prox 16] -> scalar per row, as in v2 (w_prox is the spec's wP)."""
    q = q48.float()
    qp = 0.5 * q[:, 32:48].mean(dim=-1) + 0.5 * q[:, 32:48].min(dim=-1).values
    return q[:, :16].mean(dim=-1) + Q_W_TILT * q[:, 16:32].mean(dim=-1) + float(w_prox) * qp


def _jitter_rows(y20: torch.Tensor) -> torch.Tensor:
    u = y20.float().view(-1, 10, 2)
    d = u[:, 1:] - u[:, :-1]
    return (d * d).mean(dim=(1, 2))


def _wmean(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return (x * w).sum() / w.sum().clamp(min=1.0)


class TD3AgentV3:
    def __init__(
        self,
        lr_actor: float = 1e-4,
        lr_critic: float = 3e-4,
        gamma: float = 0.98,
        polyak_rho: float = 0.005,
        policy_delay: int = 2,
        lambda_pred: float = 0.02,
        lambda_smooth: float = 0.04,
        lambda_sat: float = 0.08,
        lambda_mem_aux: float = 0.25,
        lambda_mem_geo: float = 0.10,
        lambda_bc: float = 0.25,
        lambda_bc_assist: float = 2.0,
        w_prox: float = 0.50,
        sat_thresh: float = 1.8,
        lidar_dropout_prob: float = 0.0,
        smooth_sigma: float = 0.10,
        smooth_clip: float = 0.25,
        rl_scale: float = 0.35,
        max_motor: float = 1.0,
        max_steer: float = 0.62,
        grad_clip: float = 2.0,
        goal_dist_feature: bool = True,
        visit_features: bool = False,
        device: str = "cuda",
        use_amp: bool = True,
        use_cuda_graphs: bool = True,
    ):
        self.device = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
        self.use_amp = bool(use_amp and self.device.type == "cuda"
                            and torch.cuda.is_bf16_supported(including_emulation=False))
        self.use_graphs = bool(use_cuda_graphs and self.device.type == "cuda")
        self.lr_actor, self.lr_critic = float(lr_actor), float(lr_critic)
        self.gamma, self.polyak_rho, self.policy_delay = float(gamma), float(polyak_rho), int(policy_delay)
        self.lambda_pred, self.lambda_smooth, self.lambda_sat = float(lambda_pred), float(lambda_smooth), float(lambda_sat)
        self.lambda_mem_aux, self.lambda_mem_geo = float(lambda_mem_aux), float(lambda_mem_geo)
        self.lambda_bc, self.w_prox, self.sat_thresh = float(lambda_bc), float(w_prox), float(sat_thresh)
        # BC on assist rows (replay_v3 "assist"). The RL term is -rl_scale * Q / |Q| and BC is a mean over the 20-D
        # plan, so lambda_bc = 0.25 pulls an action with about a tenth of RL's force; 2.0 makes them about equal.
        self.lambda_bc_assist = float(lambda_bc_assist)
        self.lidar_dropout_prob = float(lidar_dropout_prob)
        self.smooth_sigma, self.smooth_clip, self.rl_scale = float(smooth_sigma), float(smooth_clip), float(rl_scale)
        self.grad_clip = float(grad_clip)
        self.goal_dist_feature = bool(goal_dist_feature)
        self.visit_features = bool(visit_features)

        self.actor = ActorV3(goal_dist_feature=goal_dist_feature, visit_features=visit_features).to(self.device)
        self.actor_target = copy.deepcopy(self.actor).eval()
        self.critic = TwinCriticV3(goal_dist_feature=goal_dist_feature, visit_features=visit_features).to(self.device)
        self.critic_target = copy.deepcopy(self.critic).eval()
        for p in list(self.actor_target.parameters()) + list(self.critic_target.parameters()):
            p.requires_grad_(False)
        # training-only observer heads
        self.aux_head = nn.Sequential(nn.Linear(MEM_DIM, 128), nn.GELU(), nn.Linear(128, 19)).to(self.device)
        self.geo_head = nn.Sequential(nn.Linear(MEM_DIM, 64), nn.GELU(), nn.Linear(64, 2)).to(self.device)

        self.actor_opt = torch.optim.AdamW(self._actor_params(), lr=self._lr_value(self.lr_actor), weight_decay=1e-5,
                                           capturable=self.use_graphs)
        self.critic_opt = torch.optim.AdamW(self.critic.parameters(), lr=self._lr_value(self.lr_critic),
                                            weight_decay=1e-5, capturable=self.use_graphs)

        a_max = torch.tensor([max_motor, max_steer] * 3, dtype=torch.float32, device=self.device)
        self.a_max, self.a_min = a_max, -a_max
        self.total_it = 0
        self.critic_updates = 0
        self.actor_updates = 0
        self.rollout_mem = None
        self._graphs = {}                                   # "critic" / "actor" -> captured step
        self._bc_w = torch.zeros((), device=self.device)    # lambda_bc as a device scalar (read inside the actor graph)
        self._lr_dirty = False
        self._pairs = {}
        self.actor_ramp = None                              # (first actor update, length) of the LR ramp, or None

    # ------------------------------------------------------------------ helpers
    def _ac(self):
        return torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.use_amp)

    def _obs(self, w: dict, pos: int, prefix: str = ""):
        """Network inputs at window position pos; the proprio input carries the visit features when they are on."""
        p = w[prefix + "proprio"][pos]
        if self.visit_features:
            p = torch.cat([p, w[prefix + "visit"][pos]], -1)
        return (w[prefix + "depth"][pos], w[prefix + "lidar"][pos], w[prefix + "goal"][pos],
                w[prefix + "tilt"][pos], p)

    def _burn_in(self, net: ActorV3, w: dict) -> torch.Tensor:
        """Stored-state burn-in: start from the stored memory at the window's first active slot."""
        h = w["mem_start"].float()
        for k in range(int(w["burn_in"])):
            d, l, g, t, p = self._obs(w, k)
            _, _, _, h_new = net(d, l, g, t, p, mem_in=h)
            act = w["bi_active"][k].unsqueeze(-1)
            h = act * h_new.float() + (1.0 - act) * h
        return h

    def _actor_params(self) -> list:
        return list(self.actor.parameters()) + list(self.aux_head.parameters()) + list(self.geo_head.parameters())

    def _lr_value(self, lr: float):
        """A device tensor when steps are graph-captured (a float would be baked into the graph), else a float."""
        return torch.tensor(float(lr), device=self.device) if self.use_graphs else float(lr)

    def set_lrs(self, lr_actor: float = None, lr_critic: float = None):
        """Record new learning rates; they are applied by the thread that runs the updates (update / BC step)."""
        if lr_actor is not None:
            self.lr_actor = float(lr_actor)
        if lr_critic is not None:
            self.lr_critic = float(lr_critic)
        self._lr_dirty = True

    def _apply_lrs(self):
        if not self._lr_dirty:
            return
        self._lr_dirty = False
        for opt, lr in ((self.actor_opt, self.lr_actor), (self.critic_opt, self.lr_critic)):
            for pg in opt.param_groups:
                if self.use_graphs and torch.is_tensor(pg["lr"]):
                    pg["lr"].fill_(lr)                      # in place: captured graphs read this tensor
                else:
                    pg["lr"] = self._lr_value(lr)
                    self._graphs.clear()

    def reset_actor_optimizer(self):
        """Fresh AdamW moments for the actor (and its observer heads); the old step graph used the old state."""
        self.actor_opt = torch.optim.AdamW(self._actor_params(), lr=self._lr_value(self.lr_actor), weight_decay=1e-5,
                                           capturable=self.use_graphs)
        self._graphs.pop("actor", None)

    def start_actor_phase(self, ramp_updates: int = 1000):
        """The BC -> RL switch. BC leaves Adam's second moments sized for its small gradients, so with the larger RL
        gradients the first steps would be many times lr until the moments catch up (~1/(1 - beta2) = 1000 steps).
        So: fresh moments, and the actor LR ramps linearly from lr/ramp_updates to lr over ramp_updates updates."""
        self.reset_actor_optimizer()
        self.actor_ramp = (int(self.actor_updates), int(ramp_updates)) if ramp_updates > 0 else None

    def _set_actor_lr(self, lr: float):
        for pg in self.actor_opt.param_groups:
            if torch.is_tensor(pg["lr"]):
                pg["lr"].fill_(lr)                          # in place: the captured actor step reads this tensor
            else:
                pg["lr"] = float(lr)

    def _normalise_optimizers(self):
        """After loading optimiser state: capturable groups with tensor rates and step counters on the device when
        graphs are used (plain floats and CPU counters otherwise)."""
        for opt, lr in ((self.actor_opt, self.lr_actor), (self.critic_opt, self.lr_critic)):
            for pg in opt.param_groups:
                pg["capturable"] = self.use_graphs
                pg["lr"] = self._lr_value(lr)
            for st in opt.state.values():
                if torch.is_tensor(st.get("step")):
                    st["step"] = st["step"].to(dtype=torch.float32,
                                               device=self.device if self.use_graphs else torch.device("cpu"))
        self._lr_dirty = False
        self._graphs.clear()

    def _hyper(self) -> tuple:
        """Every Python float the captured steps read: a change recaptures."""
        return (self.w_prox, self.lidar_dropout_prob, self.rl_scale, self.lambda_pred, self.lambda_smooth,
                self.lambda_sat, self.lambda_mem_aux, self.lambda_mem_geo, self.sat_thresh, self.grad_clip,
                self.gamma, self.smooth_sigma, self.smooth_clip, self.lambda_bc_assist)

    def _run(self, name: str, fn, w: dict) -> list:
        """Run one critic or actor step on window w and return its metrics as floats (one device sync).
        On CUDA the step is a CUDA graph: captured after an eager first run, then replayed on static copies of w."""
        if not self.use_graphs:
            return fn(w).tolist()
        key = (self._hyper(), tuple((k, tuple(v.shape), v.dtype) if torch.is_tensor(v) else (k, v)
                                    for k, v in sorted(w.items())))
        g = self._graphs.get(name)
        if g is not None and g["key"] == key:
            for k, v in g["static"].items():
                v.copy_(w[k], non_blocking=True)
            g["graph"].replay()
            return g["out"].tolist()
        self._graphs.pop(name, None)
        static = {k: v.detach().clone() for k, v in w.items() if torch.is_tensor(v)}
        sw = {**{k: v for k, v in w.items() if not torch.is_tensor(v)}, **static}
        cur = torch.cuda.current_stream(self.device)
        side = torch.cuda.Stream(device=self.device)
        side.wait_stream(cur)
        with torch.cuda.stream(side), warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*capturable=True.*")
            out = fn(sw)                    # this call's real update; also creates optimiser state and other lazies
        cur.wait_stream(side)
        vals = out.tolist()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, capture_error_mode="thread_local"):
            static_out = fn(sw)             # recorded only, not executed
        self._graphs[name] = {"key": key, "graph": graph, "static": static, "out": static_out}
        return vals

    # ------------------------------------------------------------------ acting (GPU copy; workers use RolloutPolicyV3)
    @torch.no_grad()
    def reset_episode_memory(self) -> np.ndarray:
        self.rollout_mem = self.actor.init_memory(1, self.device)
        return self.rollout_mem.squeeze(0).cpu().numpy()

    @torch.no_grad()
    def select_action(self, depth_u8, lidar_f, goal_xy, tilt_xy=None, proprio_vec=None, expl_noise: float = 0.0,
                      visit_vec=None):
        self.actor.eval()
        if self.rollout_mem is None:
            self.reset_episode_memory()
        mem_in = self.rollout_mem
        dev = self.device
        d = torch.from_numpy(np.asarray(depth_u8, dtype=np.uint8)).unsqueeze(0).to(dev)
        l = torch.from_numpy(np.asarray(lidar_f, dtype=np.float32)).unsqueeze(0).to(dev)
        g = torch.from_numpy(np.asarray(goal_xy, dtype=np.float32)).unsqueeze(0).to(dev)
        t = (torch.zeros(1, 2, device=dev) if tilt_xy is None
             else torch.from_numpy(np.asarray(tilt_xy, dtype=np.float32)).unsqueeze(0).to(dev))
        p = (torch.zeros(1, 16, device=dev) if proprio_vec is None
             else torch.from_numpy(np.asarray(proprio_vec, dtype=np.float32)).unsqueeze(0).to(dev))
        if self.visit_features:
            v = (torch.zeros(1, VISIT_DIM, device=dev) if visit_vec is None
                 else torch.from_numpy(np.asarray(visit_vec, dtype=np.float32)).unsqueeze(0).to(dev))
            p = torch.cat([p, v], -1)
        with self._ac():
            y, a_exec, a_pred, h = self.actor(d, l, g, t, p, mem_in=mem_in)
        a_exec = a_exec.float()
        if expl_noise > 0.0:
            a_exec = torch.max(torch.min(a_exec + torch.randn_like(a_exec) * expl_noise * self.a_max, self.a_max),
                               self.a_min)
        self.rollout_mem = h.float()
        return (a_exec.squeeze(0).cpu().numpy(), a_pred.float().squeeze(0).cpu().numpy(),
                y.float().squeeze(0).cpu().numpy(), mem_in.squeeze(0).cpu().numpy(),
                self.rollout_mem.squeeze(0).cpu().numpy())

    # ------------------------------------------------------------------ learning
    def update(self, critic_win: dict = None, actor_win: dict = None, critic_only: bool = False,
               bc_weight: float = None) -> dict:
        """
        critic_win: 1-step student anchors with burn-in (replay.sample_windows(B, 3, 1, rows="student")), or None.
        actor_win: burn-in(3) + 4-step windows over all rows (replay.sample_windows(B, 3, 4)), used every
        policy_delay updates unless critic_only.
        """
        self._apply_lrs()
        self.total_it += 1
        metrics = {}
        if critic_win is not None:
            metrics.update(zip(CRITIC_KEYS, self._run("critic", self._critic_core, critic_win)))
            self.critic_updates += 1
        do_actor = (not critic_only) and actor_win is not None and (self.total_it % self.policy_delay == 0)
        if do_actor:
            if self.actor_ramp is not None:
                start, n = self.actor_ramp
                frac = min(1.0, (self.actor_updates - start + 1) / float(n))
                self._set_actor_lr(self.lr_actor * frac)
                if frac >= 1.0:
                    self.actor_ramp = None
            self._bc_w.fill_(self.lambda_bc if bc_weight is None else float(bc_weight))
            metrics.update(zip(ACTOR_KEYS, self._run("actor", self._actor_core, actor_win)))
            self.actor_updates += 1
            self._polyak(self.actor, self.actor_target)
            self._polyak(self.critic, self.critic_target)
        elif critic_win is not None and (self.total_it % self.policy_delay == 0):
            self._polyak(self.critic, self.critic_target)
        return metrics

    @torch.no_grad()
    def td_target(self, cw: dict, smooth: bool = True):
        """(y (B, 48), h_on (B, 128)): clipped double-Q target in FP32 and the online memory entering the anchor.

        Clipped double-Q takes, per sample, the whole 48-D vector of the twin whose scalar_q (the value the actor
        maximises) is lower. Until 2026-12-12 it took the minimum channel by channel, which stacks the twins'
        disagreement over the 48 channels: the critic came to expect many times the tilt and proximity costs the robot
        actually collected, and Q fell for hours in phase 5 (docs/EXPERIMENTS_V3.md, section 5.2)."""
        a = int(cw["burn_in"])
        o = self._obs(cw, a)
        no = self._obs(cw, a, "next_")
        with self._ac():
            h_on = self._burn_in(self.actor, cw)
            h_tg = self._burn_in(self.actor_target, cw)
            _, _, _, h_tg_next = self.actor_target(*o, mem_in=h_tg)
            _, na, _, _ = self.actor_target(*no, mem_in=h_tg_next.float())
            na = na.float()
            if smooth:
                noise = (torch.randn_like(na) * self.smooth_sigma).clamp(-self.smooth_clip, self.smooth_clip)
                na = torch.max(torch.min(na + noise * self.a_max, self.a_max), self.a_min)
            tq1, tq2 = self.critic_target(no[0], no[1], no[2], na, no[3], no[4], mem_in=h_tg_next.float())
        not_term = (1.0 - cw["terminal"][a]).unsqueeze(-1)
        tq1, tq2 = tq1.float(), tq2.float()
        lower = (scalar_q(tq1, self.w_prox) <= scalar_q(tq2, self.w_prox)).unsqueeze(-1)
        y = cw["reward"][a].float() + self.gamma * not_term * torch.where(lower, tq1, tq2)
        return y, h_on.float()

    def _critic_core(self, cw: dict) -> torch.Tensor:
        """One critic update; returns the CRITIC_KEYS metrics as a device tensor (no host sync, graph-capturable)."""
        self.critic.train()
        a = int(cw["burn_in"])
        o = self._obs(cw, a)
        y, h_on = self.td_target(cw)
        with self._ac():
            q1, q2 = self.critic(o[0], o[1], o[2], cw["action"][a], o[3], o[4], mem_in=h_on.detach())
        q1, q2 = q1.float(), q2.float()
        loss = F.mse_loss(q1, y) + F.mse_loss(q2, y)
        self.critic_opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=self.grad_clip)
        self.critic_opt.step()
        with torch.no_grad():
            return torch.stack([
                loss.detach(), gn.float(), q1[:, :16].mean(), q1[:, 16:32].mean(),
                (0.5 * q1[:, 32:48].mean(-1) + 0.5 * q1[:, 32:48].min(-1).values).mean(),
                scalar_q(q1, self.w_prox).mean(), scalar_q(y, self.w_prox).mean(), cw["terminal"][a].float().mean(),
            ])

    def _unroll(self, w: dict, h0: torch.Tensor, drop):
        bi, ts = int(w["burn_in"]), int(w["train_steps"])
        out = {"y": [], "a": [], "ap": [], "pre": [], "h_in": [], "h_out": []}
        h = h0
        for k in range(ts):
            d, l, g, t, p = self._obs(w, bi + k)
            out["h_in"].append(h)
            y, a_exec, a_pred, h_next = self.actor(d, l, g, t, p, mem_in=h, lidar_drop=drop)
            out["pre"].append(self.actor.head.last_pre_tanh.float())
            out["y"].append(y.float())
            out["a"].append(a_exec)
            out["ap"].append(a_pred.float())
            out["h_out"].append(h_next)
            h = h_next
        return out

    def _observer_losses(self, w: dict, pos: int, h_out: torch.Tensor, alive: torch.Tensor):
        tgt = mem_aux_target(w["next_goal"][pos], w["next_lidar"][pos], w["next_proprio"][pos])
        aux = _wmean(((self.aux_head(h_out.float()) - tgt) ** 2).mean(-1), alive)
        geo = _wmean(((self.geo_head(h_out.float()) - w["next_geo_dir"][pos]) ** 2).mean(-1), alive)
        return aux, geo

    def _actor_core(self, aw: dict) -> torch.Tensor:
        """One actor update (lambda_bc from self._bc_w); returns the ACTOR_KEYS metrics as a device tensor."""
        bc_weight = self._bc_w
        self.actor.train()
        bi, ts = int(aw["burn_in"]), int(aw["train_steps"])
        b = aw["mem_start"].shape[0]
        with torch.no_grad(), self._ac():
            h0 = self._burn_in(self.actor, aw).detach()
        drop = None
        if self.lidar_dropout_prob > 0.0:
            drop = torch.rand(b, device=self.device) < self.lidar_dropout_prob
        for p in self.critic.parameters():
            p.requires_grad_(False)
        try:
            with self._ac():
                u = self._unroll(aw, h0, drop)
            with torch.no_grad(), self._ac():
                y_next_last, _, _, _ = self.actor(*self._obs(aw, bi + ts - 1, "next_"),
                                                  mem_in=u["h_out"][-1].detach().float(), lidar_drop=drop)
            y_next_last = y_next_last.float()
            tot = torch.zeros((), device=self.device)
            parts = {k: torch.zeros((), device=self.device)
                     for k in ("rl", "bc", "pred", "smooth", "sat", "aux", "geo")}
            n_stud = torch.zeros((), device=self.device)
            n_rows = torch.zeros((), device=self.device)
            for k in range(ts):
                pos = bi + k
                m = aw["train_mask"][k]
                teach = aw["is_teacher"][pos]
                stud = m * (1.0 - teach)
                alive = m * (1.0 - aw["done"][pos])
                n_stud = n_stud + stud.sum()
                n_rows = n_rows + m.sum()
                d, l, g, t, p = self._obs(aw, pos)
                with self._ac():
                    q = self.critic.q1_only(d, l, g, u["a"][k], t, p, mem_in=u["h_in"][k].detach().float())
                qc = scalar_q(q, self.w_prox)
                qn = _wmean(qc.abs(), stud).detach().clamp(2.0, 5.0)
                rl = -self.rl_scale * _wmean(qc, stud) / qn
                err = ((u["y"][k] - aw["teacher_u"][pos]) ** 2).mean(-1)
                den = m.sum().clamp(min=1.0)
                bc = ((m * teach) * err).sum() / den
                bca = ((m * aw["assist"][pos]) * err).sum() / den if "assist" in aw else torch.zeros_like(bc)
                if k < ts - 1:
                    tgt, mp = u["y"][k + 1][:, :14].detach(), aw["train_mask"][k + 1]
                else:
                    tgt, mp = y_next_last[:, :14], alive
                pred = _wmean(((u["ap"][k] - tgt) ** 2).sum(-1), mp)
                smooth = _wmean(_jitter_rows(u["y"][k]), m)
                sat = _wmean((F.relu(u["pre"][k].abs() - self.sat_thresh) ** 2).mean(-1), m)
                aux, geo = self._observer_losses(aw, pos, u["h_out"][k], alive)
                step = (rl + self.lambda_pred * pred + self.lambda_smooth * smooth + self.lambda_sat * sat
                        + self.lambda_mem_aux * aux + self.lambda_mem_geo * geo + bc_weight * bc
                        + self.lambda_bc_assist * bca)
                tot = tot + step / ts
                for key, val in (("rl", rl), ("bc", bc + bca), ("pred", pred), ("smooth", smooth), ("sat", sat),
                                 ("aux", aux), ("geo", geo)):
                    parts[key] = parts[key] + val.detach() / ts
            self.actor_opt.zero_grad(set_to_none=True)
            tot.backward()
        finally:
            for p in self.critic.parameters():
                p.requires_grad_(True)
        gn = torch.nn.utils.clip_grad_norm_(self._actor_params(), max_norm=self.grad_clip)
        self.actor_opt.step()
        with torch.no_grad():
            return torch.stack([
                tot.detach(), gn.float(), parts["rl"], parts["bc"], parts["pred"], parts["smooth"], parts["sat"],
                parts["aux"], parts["geo"], n_stud / n_rows.clamp(min=1.0),
            ])

    def pretrain_bc_step(self, aw: dict) -> float:
        """Stage-1 BC warm start on teacher windows: BC + L_pred + L_smooth + observer losses (no critic). Eager."""
        self._apply_lrs()
        self._graphs.pop("actor", None)          # eager steps below re-own the actor grads; recapture afterwards
        self.actor.train()
        bi, ts = int(aw["burn_in"]), int(aw["train_steps"])
        with torch.no_grad(), self._ac():
            h0 = self._burn_in(self.actor, aw).detach()
        with self._ac():
            u = self._unroll(aw, h0, None)
        with torch.no_grad(), self._ac():
            y_next_last, _, _, _ = self.actor(*self._obs(aw, bi + ts - 1, "next_"),
                                              mem_in=u["h_out"][-1].detach().float())
        tot = torch.zeros((), device=self.device)
        bc_sum = torch.zeros((), device=self.device)
        for k in range(ts):
            pos = bi + k
            m = aw["train_mask"][k] * aw["is_teacher"][pos]
            alive = m * (1.0 - aw["done"][pos])
            bc = _wmean(((u["y"][k] - aw["teacher_u"][pos]) ** 2).mean(-1), m)
            if k < ts - 1:
                tgt, mp = u["y"][k + 1][:, :14].detach(), aw["train_mask"][k + 1] * aw["is_teacher"][pos + 1]
            else:
                tgt, mp = y_next_last.float()[:, :14], alive
            pred = _wmean(((u["ap"][k] - tgt) ** 2).sum(-1), mp)
            smooth = _wmean(_jitter_rows(u["y"][k]), m)
            aux, geo = self._observer_losses(aw, pos, u["h_out"][k], alive)
            tot = tot + (bc + self.lambda_pred * pred + self.lambda_smooth * smooth + self.lambda_mem_aux * aux
                         + self.lambda_mem_geo * geo) / ts
            bc_sum = bc_sum + bc.detach() / ts
        self.actor_opt.zero_grad(set_to_none=True)
        tot.backward()
        torch.nn.utils.clip_grad_norm_(self._actor_params(), max_norm=self.grad_clip)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*capturable=True.*")
            self.actor_opt.step()
        self._polyak(self.actor, self.actor_target, rho=0.05)
        return float(bc_sum.item())

    def _polyak(self, net, target, rho: float = None):
        """target <- (1 - rho) target + rho net, as a few multi-tensor kernels."""
        r = self.polyak_rho if rho is None else float(rho)
        key = id(net)
        if key not in self._pairs:
            self._pairs[key] = (list(target.parameters()), list(net.parameters()))
        tp, sp = self._pairs[key]
        with torch.no_grad():
            torch._foreach_lerp_(tp, sp, r)

    # ------------------------------------------------------------------ persistence
    def actor_state_cpu(self) -> dict:
        return {k: v.detach().cpu().clone() for k, v in self.actor.state_dict().items()}

    def save(self, path: str, extra: dict = None):
        payload = {
            "format": "td3_v3",
            "goal_dist_feature": self.goal_dist_feature,
            "visit_features": self.visit_features,
            "actor": self.actor.state_dict(),
            "actor_target": self.actor_target.state_dict(),
            "critic": self.critic.state_dict(),
            "critic_target": self.critic_target.state_dict(),
            "aux_head": self.aux_head.state_dict(),
            "geo_head": self.geo_head.state_dict(),
            "actor_opt": self.actor_opt.state_dict(),
            "critic_opt": self.critic_opt.state_dict(),
            "total_it": self.total_it,
            "critic_updates": self.critic_updates,
            "actor_updates": self.actor_updates,
            "actor_ramp": self.actor_ramp,
        }
        if extra:
            payload.update(extra)
        tmp = path + ".tmp"
        torch.save(payload, tmp)
        os.replace(tmp, path)

    def load(self, path: str, load_optimizers: bool = True, ramp_updates: int = 1000) -> dict:
        """Restore a td3_v3 checkpoint. One saved without the visit inputs loads into a visit-enabled agent with zero
        input columns for them (same outputs); its optimiser moments do not fit the wider layers, so both optimisers
        start fresh and the actor gets start_actor_phase(ramp_updates). The result's "migrated" says whether it did."""
        ck = torch.load(path, map_location=self.device, weights_only=False)
        if ck.get("format") != "td3_v3":
            raise ValueError(f"{path} is not a v3 checkpoint")
        migrated = False
        for name, fallback in (("actor", "actor"), ("actor_target", "actor"), ("critic", "critic"),
                               ("critic_target", "critic")):
            migrated = load_state_migrating(getattr(self, name), ck.get(name, ck[fallback])) or migrated
        if "aux_head" in ck:
            self.aux_head.load_state_dict(ck["aux_head"])
        if "geo_head" in ck:
            self.geo_head.load_state_dict(ck["geo_head"])
        opts = False
        if load_optimizers and not migrated and "actor_opt" in ck and "critic_opt" in ck:
            try:
                self.actor_opt.load_state_dict(ck["actor_opt"])
                self.critic_opt.load_state_dict(ck["critic_opt"])
                opts = True
            except (ValueError, KeyError):
                opts = False
        if migrated:                             # the actor's fresh optimiser comes with start_actor_phase below
            self.critic_opt = torch.optim.AdamW(self.critic.parameters(), lr=self._lr_value(self.lr_critic),
                                                weight_decay=1e-5, capturable=self.use_graphs)
        self._normalise_optimizers()             # also drops captured graphs (new optimiser state tensors)
        self.total_it = int(ck.get("total_it", 0))
        self.critic_updates = int(ck.get("critic_updates", 0))
        self.actor_updates = int(ck.get("actor_updates", 0))
        ramp = ck.get("actor_ramp")
        self.actor_ramp = (int(ramp[0]), int(ramp[1])) if ramp else None
        if migrated:
            self.start_actor_phase(ramp_updates)  # after the counters: the ramp starts at the loaded actor_updates
        return {"total_it": self.total_it, "opts_loaded": opts, "migrated": migrated}


class RolloutPolicyV3:
    """CPU copy of the actor for rollouts (w0's mirror and the workers), with its own episode memory."""

    def __init__(self, goal_dist_feature: bool = True, visit_features: bool = False):
        self.visit_features = bool(visit_features)
        self.actor = ActorV3(goal_dist_feature=goal_dist_feature, visit_features=visit_features).eval()
        self.h = self.actor.init_memory(1)
        self.migrated = False                           # the last load_checkpoint added zero visit columns

    def load_state(self, state: dict):
        self.actor.load_state_dict(state)

    def load_checkpoint(self, path: str) -> bool:
        """Actor of a td3_v3 checkpoint or actor file. A file saved without the visit inputs (the learner's actor file
        from before the switch, which workers may still read for a few minutes) gets zero columns for them: it acts
        exactly as before."""
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if ck.get("format") != "td3_v3":
            return False
        self.migrated = load_state_migrating(self.actor, ck["actor"])
        return True

    @torch.no_grad()
    def reset(self) -> np.ndarray:
        self.h = self.actor.init_memory(1)
        return self.h.squeeze(0).numpy().copy()

    @torch.no_grad()
    def act(self, obs, visit=None) -> tuple:
        """obs = (z_tilde_u8 (32, 32), lidar 256, goal 2, tilt 2, proprio 16), visit = the env's 6 visit features (read
        only when visit_features is on; None = zeros) -> (a_exec 6, y 20, h_in 128, h_out 128)."""
        d = torch.from_numpy(np.asarray(obs[0], dtype=np.uint8)).unsqueeze(0)
        l = torch.from_numpy(np.asarray(obs[1], dtype=np.float32)).unsqueeze(0)
        g = torch.from_numpy(np.asarray(obs[2], dtype=np.float32)).unsqueeze(0)
        t = torch.from_numpy(np.asarray(obs[3], dtype=np.float32)).unsqueeze(0)
        p = torch.from_numpy(np.asarray(obs[4], dtype=np.float32)).unsqueeze(0)
        if self.visit_features:
            v = np.zeros(VISIT_DIM, np.float32) if visit is None else np.asarray(visit, dtype=np.float32)
            p = torch.cat([p, torch.from_numpy(v).reshape(1, VISIT_DIM)], -1)
        h_in = self.h
        y, a_exec, _, h = self.actor(d, l, g, t, p, mem_in=h_in)
        self.h = h.float()
        return (a_exec.squeeze(0).numpy().astype(np.float32), y.squeeze(0).numpy().astype(np.float32),
                h_in.squeeze(0).numpy().copy(), self.h.squeeze(0).numpy().copy())
