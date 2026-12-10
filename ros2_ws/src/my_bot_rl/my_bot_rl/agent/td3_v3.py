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

Spec invariant 1: teacher episodes (whole-episode is_teacher flag) never enter the TD loss; in the actor loss the
critic term is evaluated on student rows only, and teacher rows add a proportional BC term
lambda_bc * mean_over_batch(is_teacher * MSE(y, teacher_u)) plus the recurrent observer losses.

Observer losses (training-only heads, not part of the deployed actor):
  L_mem,aux (19-D): next goal / 8, mean |wheel omega|, exp(-0.5 * min range) of 16 LiDAR sectors (as v2).
  L_mem,geo (2-D): unit vector of the geodesic descent direction at the next state, in the robot frame. The spec names
  this head without defining it; this definition is ours (the env computes it from the A* distance field).
"""

import copy
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..model_v3.networks import MEM_DIM, ActorV3, TwinCriticV3

torch.set_float32_matmul_precision("high")

Q_W_TILT = 0.35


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
        device: str = "cuda",
        use_amp: bool = True,
    ):
        self.device = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
        self.use_amp = bool(use_amp and self.device.type == "cuda"
                            and torch.cuda.is_bf16_supported(including_emulation=False))
        self.lr_actor, self.lr_critic = float(lr_actor), float(lr_critic)
        self.gamma, self.polyak_rho, self.policy_delay = float(gamma), float(polyak_rho), int(policy_delay)
        self.lambda_pred, self.lambda_smooth, self.lambda_sat = float(lambda_pred), float(lambda_smooth), float(lambda_sat)
        self.lambda_mem_aux, self.lambda_mem_geo = float(lambda_mem_aux), float(lambda_mem_geo)
        self.lambda_bc, self.w_prox, self.sat_thresh = float(lambda_bc), float(w_prox), float(sat_thresh)
        self.lidar_dropout_prob = float(lidar_dropout_prob)
        self.smooth_sigma, self.smooth_clip, self.rl_scale = float(smooth_sigma), float(smooth_clip), float(rl_scale)
        self.grad_clip = float(grad_clip)
        self.goal_dist_feature = bool(goal_dist_feature)

        self.actor = ActorV3(goal_dist_feature=goal_dist_feature).to(self.device)
        self.actor_target = copy.deepcopy(self.actor).eval()
        self.critic = TwinCriticV3(goal_dist_feature=goal_dist_feature).to(self.device)
        self.critic_target = copy.deepcopy(self.critic).eval()
        for p in list(self.actor_target.parameters()) + list(self.critic_target.parameters()):
            p.requires_grad_(False)
        # training-only observer heads
        self.aux_head = nn.Sequential(nn.Linear(MEM_DIM, 128), nn.GELU(), nn.Linear(128, 19)).to(self.device)
        self.geo_head = nn.Sequential(nn.Linear(MEM_DIM, 64), nn.GELU(), nn.Linear(64, 2)).to(self.device)

        self.actor_opt = torch.optim.AdamW(
            list(self.actor.parameters()) + list(self.aux_head.parameters()) + list(self.geo_head.parameters()),
            lr=self.lr_actor, weight_decay=1e-5)
        self.critic_opt = torch.optim.AdamW(self.critic.parameters(), lr=self.lr_critic, weight_decay=1e-5)

        a_max = torch.tensor([max_motor, max_steer] * 3, dtype=torch.float32, device=self.device)
        self.a_max, self.a_min = a_max, -a_max
        self.total_it = 0
        self.critic_updates = 0
        self.actor_updates = 0
        self.rollout_mem = None

    # ------------------------------------------------------------------ helpers
    def _ac(self):
        return torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.use_amp)

    @staticmethod
    def _obs(w: dict, pos: int, prefix: str = ""):
        return (w[prefix + "depth"][pos], w[prefix + "lidar"][pos], w[prefix + "goal"][pos],
                w[prefix + "tilt"][pos], w[prefix + "proprio"][pos])

    def _burn_in(self, net: ActorV3, w: dict) -> torch.Tensor:
        """Stored-state burn-in: start from the stored memory at the window's first active slot."""
        h = w["mem_start"].float()
        for k in range(int(w["burn_in"])):
            d, l, g, t, p = self._obs(w, k)
            _, _, _, h_new = net(d, l, g, t, p, mem_in=h)
            act = w["bi_active"][k].unsqueeze(-1)
            h = act * h_new.float() + (1.0 - act) * h
        return h

    def set_lrs(self, lr_actor: float = None, lr_critic: float = None):
        if lr_actor is not None:
            self.lr_actor = float(lr_actor)
            for pg in self.actor_opt.param_groups:
                pg["lr"] = self.lr_actor
        if lr_critic is not None:
            self.lr_critic = float(lr_critic)
            for pg in self.critic_opt.param_groups:
                pg["lr"] = self.lr_critic

    # ------------------------------------------------------------------ acting (GPU copy; workers use RolloutPolicyV3)
    @torch.no_grad()
    def reset_episode_memory(self) -> np.ndarray:
        self.rollout_mem = self.actor.init_memory(1, self.device)
        return self.rollout_mem.squeeze(0).cpu().numpy()

    @torch.no_grad()
    def select_action(self, depth_u8, lidar_f, goal_xy, tilt_xy=None, proprio_vec=None, expl_noise: float = 0.0):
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
        self.total_it += 1
        metrics = {}
        if critic_win is not None:
            metrics.update(self._critic_step(critic_win))
        do_actor = (not critic_only) and actor_win is not None and (self.total_it % self.policy_delay == 0)
        if do_actor:
            metrics.update(self._actor_step(actor_win, self.lambda_bc if bc_weight is None else float(bc_weight)))
            self._polyak(self.actor, self.actor_target)
            self._polyak(self.critic, self.critic_target)
        elif critic_win is not None and (self.total_it % self.policy_delay == 0):
            self._polyak(self.critic, self.critic_target)
        return metrics

    @torch.no_grad()
    def td_target(self, cw: dict, smooth: bool = True):
        """(y (B, 48), h_on (B, 128)): clipped double-Q target in FP32 and the online memory entering the anchor."""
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
        y = cw["reward"][a].float() + self.gamma * not_term * torch.minimum(tq1.float(), tq2.float())
        return y, h_on.float()

    def _critic_step(self, cw: dict) -> dict:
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
        self.critic_updates += 1
        with torch.no_grad():
            qs = scalar_q(q1, self.w_prox)
            return {
                "critic_loss": float(loss.item()),
                "critic_grad_norm": float(gn.item()),
                "q_goal_mean": float(q1[:, :16].mean().item()),
                "q_tilt_mean": float(q1[:, 16:32].mean().item()),
                "q_prox_mean": float((0.5 * q1[:, 32:48].mean(-1) + 0.5 * q1[:, 32:48].min(-1).values).mean().item()),
                "q1_mean": float(qs.mean().item()),
                "td_target_mean": float(scalar_q(y, self.w_prox).mean().item()),
                "terminal_frac": float(cw["terminal"][a].mean().item()),
            }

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

    def _actor_step(self, aw: dict, bc_weight: float) -> dict:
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
                bc = ((m * teach) * ((u["y"][k] - aw["teacher_u"][pos]) ** 2).mean(-1)).sum() / m.sum().clamp(min=1.0)
                if k < ts - 1:
                    tgt, mp = u["y"][k + 1][:, :14].detach(), aw["train_mask"][k + 1]
                else:
                    tgt, mp = y_next_last[:, :14], alive
                pred = _wmean(((u["ap"][k] - tgt) ** 2).sum(-1), mp)
                smooth = _wmean(_jitter_rows(u["y"][k]), m)
                sat = _wmean((F.relu(u["pre"][k].abs() - self.sat_thresh) ** 2).mean(-1), m)
                aux, geo = self._observer_losses(aw, pos, u["h_out"][k], alive)
                step = (rl + self.lambda_pred * pred + self.lambda_smooth * smooth + self.lambda_sat * sat
                        + self.lambda_mem_aux * aux + self.lambda_mem_geo * geo + bc_weight * bc)
                tot = tot + step / ts
                for key, val in (("rl", rl), ("bc", bc), ("pred", pred), ("smooth", smooth), ("sat", sat),
                                 ("aux", aux), ("geo", geo)):
                    parts[key] = parts[key] + val.detach() / ts
            self.actor_opt.zero_grad(set_to_none=True)
            tot.backward()
        finally:
            for p in self.critic.parameters():
                p.requires_grad_(True)
        gn = torch.nn.utils.clip_grad_norm_(
            list(self.actor.parameters()) + list(self.aux_head.parameters()) + list(self.geo_head.parameters()),
            max_norm=self.grad_clip)
        self.actor_opt.step()
        self.actor_updates += 1
        return {
            "actor_loss": float(tot.item()),
            "actor_grad_norm": float(gn.item()),
            "rl_loss": float(parts["rl"].item()),
            "bc_loss": float(parts["bc"].item()),
            "l_pred": float(parts["pred"].item()),
            "l_smooth": float(parts["smooth"].item()),
            "l_sat": float(parts["sat"].item()),
            "mem_aux_loss": float(parts["aux"].item()),
            "mem_geo_loss": float(parts["geo"].item()),
            "student_frac": float((n_stud / n_rows.clamp(min=1.0)).item()),
        }

    def pretrain_bc_step(self, aw: dict) -> float:
        """Stage-1 BC warm start on teacher windows: BC + L_pred + L_smooth + observer losses (no critic)."""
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
        torch.nn.utils.clip_grad_norm_(
            list(self.actor.parameters()) + list(self.aux_head.parameters()) + list(self.geo_head.parameters()),
            max_norm=self.grad_clip)
        self.actor_opt.step()
        self._polyak(self.actor, self.actor_target, rho=0.05)
        return float(bc_sum.item())

    def _polyak(self, net, target, rho: float = None):
        r = self.polyak_rho if rho is None else float(rho)
        with torch.no_grad():
            for p, pt in zip(net.parameters(), target.parameters()):
                pt.mul_(1.0 - r).add_(p, alpha=r)

    # ------------------------------------------------------------------ persistence
    def actor_state_cpu(self) -> dict:
        return {k: v.detach().cpu().clone() for k, v in self.actor.state_dict().items()}

    def save(self, path: str, extra: dict = None):
        payload = {
            "format": "td3_v3",
            "goal_dist_feature": self.goal_dist_feature,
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
        }
        if extra:
            payload.update(extra)
        tmp = path + ".tmp"
        torch.save(payload, tmp)
        os.replace(tmp, path)

    def load(self, path: str, load_optimizers: bool = True) -> dict:
        ck = torch.load(path, map_location=self.device, weights_only=False)
        if ck.get("format") != "td3_v3":
            raise ValueError(f"{path} is not a v3 checkpoint")
        self.actor.load_state_dict(ck["actor"])
        self.actor_target.load_state_dict(ck.get("actor_target", ck["actor"]))
        self.critic.load_state_dict(ck["critic"])
        self.critic_target.load_state_dict(ck.get("critic_target", ck["critic"]))
        if "aux_head" in ck:
            self.aux_head.load_state_dict(ck["aux_head"])
        if "geo_head" in ck:
            self.geo_head.load_state_dict(ck["geo_head"])
        opts = False
        if load_optimizers and "actor_opt" in ck and "critic_opt" in ck:
            try:
                self.actor_opt.load_state_dict(ck["actor_opt"])
                self.critic_opt.load_state_dict(ck["critic_opt"])
                self.set_lrs(self.lr_actor, self.lr_critic)
                opts = True
            except (ValueError, KeyError):
                opts = False
        self.total_it = int(ck.get("total_it", 0))
        self.critic_updates = int(ck.get("critic_updates", 0))
        self.actor_updates = int(ck.get("actor_updates", 0))
        return {"total_it": self.total_it, "opts_loaded": opts}


class RolloutPolicyV3:
    """CPU copy of the actor for rollouts (w0's mirror and the workers), with its own episode memory."""

    def __init__(self, goal_dist_feature: bool = True):
        self.actor = ActorV3(goal_dist_feature=goal_dist_feature).eval()
        self.h = self.actor.init_memory(1)

    def load_state(self, state: dict):
        self.actor.load_state_dict(state)

    def load_checkpoint(self, path: str) -> bool:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if ck.get("format") != "td3_v3":
            return False
        self.actor.load_state_dict(ck["actor"])
        return True

    @torch.no_grad()
    def reset(self) -> np.ndarray:
        self.h = self.actor.init_memory(1)
        return self.h.squeeze(0).numpy().copy()

    @torch.no_grad()
    def act(self, obs) -> tuple:
        """obs = (z_tilde_u8 (32, 32), lidar 256, goal 2, tilt 2, proprio 16) -> (a_exec 6, y 20, h_in 128, h_out 128)."""
        d = torch.from_numpy(np.asarray(obs[0], dtype=np.uint8)).unsqueeze(0)
        l = torch.from_numpy(np.asarray(obs[1], dtype=np.float32)).unsqueeze(0)
        g = torch.from_numpy(np.asarray(obs[2], dtype=np.float32)).unsqueeze(0)
        t = torch.from_numpy(np.asarray(obs[3], dtype=np.float32)).unsqueeze(0)
        p = torch.from_numpy(np.asarray(obs[4], dtype=np.float32)).unsqueeze(0)
        h_in = self.h
        y, a_exec, _, h = self.actor(d, l, g, t, p, mem_in=h_in)
        self.h = h.float()
        return (a_exec.squeeze(0).numpy().astype(np.float32), y.squeeze(0).numpy().astype(np.float32),
                h_in.squeeze(0).numpy().copy(), self.h.squeeze(0).numpy().copy())
