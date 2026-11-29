"""
96-Token Pre-LN Recurrent-Memory 3-Vector Decomposed TD3 Agent (v2.5):
  - 96-token Actor: 64 Visual + 8 LADAR + 8 Goal + 8 Tilt + 4 Actuator/Proprio (discarded at Layer 2)
    + 4 GRU-Gated Recurrent Memory tokens (92..95, bias=-0.85 -> z_0 ~ 0.30).
  - R2D2 Zero-State Burn-In (3 steps, no_grad) + Full 4-Step Truncated BPTT (1.2s live gradient flow:
    t_3 -> M_2 -> t_2 -> M_1 -> t_1 -> M_0 -> t_0!).
  - Training-only self-supervised Memory Auxiliary Head (L_mem_aux: predicts next-step goal_xy,
    wheel speed, and 16-sector LADAR proximity from M_t) + 3x LR group for memory parameters.
  - 3-Head 48-D Twin Critics: trained on all K*B = 4*32 = 128 transitions/step (100% terminal inclusion).
"""

import copy
import os
import numpy as np
import torch
import torch.nn.functional as F

from ..env.nav_env import PROPRIO_DIM
from ..model.actor import ActorNetwork
from ..model.critic import TwinCriticNetwork
from ..model.transformer import load_compatible_state_dict

torch.set_float32_matmul_precision("high")


class TD3Agent:
    def __init__(
        self,
        mlp_width: int = 256,
        critic_width: int = 256,
        shared_critic_backbone: bool = True,
        lr_actor: float = 1.0e-4,
        lr_critic: float = 3e-4,
        mem_lr_mult: float = 3.0,
        gamma: float = 0.98,
        polyak_rho: float = 0.005,
        policy_delay: int = 2,
        lambda_pred: float = 0.02,
        lambda_smooth: float = 0.04,
        lambda_sat: float = 0.08,
        lambda_mem_aux: float = 0.25,
        lambda_win_bc: float = 0.25,
        freeze_critic: bool = False,
        freeze_actor: bool = False,
        sat_thresh: float = 1.8,
        lidar_dropout_prob: float = 0.0,
        smooth_sigma: float = 0.10,
        smooth_clip: float = 0.25,
        max_motor: float = 1.0,
        max_steer: float = 0.62,
        device: str = "cuda",
        use_amp: bool = True,
    ):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        # BF16 autocast only where the GPU supports it natively (Ampere+). On older cards
        # (e.g. Pascal Quadro P620 / GTX 10xx) BF16 is emulated and slower than FP32.
        self.use_amp = bool(
            use_amp
            and self.device.type == "cuda"
            and torch.cuda.is_bf16_supported(including_emulation=False)
        )
        self.lr_actor = float(lr_actor)
        self.lr_critic = float(lr_critic)
        self.mem_lr_mult = float(mem_lr_mult)
        self.gamma = float(gamma)
        self.polyak_rho = float(polyak_rho)
        self.policy_delay = int(policy_delay)
        self.lambda_pred = float(lambda_pred)
        self.lambda_smooth = float(lambda_smooth)
        self.lambda_sat = float(lambda_sat)
        self.lambda_mem_aux = float(lambda_mem_aux)
        self.lambda_win_bc = float(lambda_win_bc)
        self.freeze_critic = bool(freeze_critic)
        self.freeze_actor = bool(freeze_actor)
        self.sat_thresh = float(sat_thresh)
        self.lidar_dropout_prob = float(lidar_dropout_prob)
        self.smooth_sigma = float(smooth_sigma)
        self.smooth_clip = float(smooth_clip)

        self.actor = ActorNetwork(
            mlp_width=mlp_width, max_motor=max_motor, max_steer=max_steer
        ).to(self.device)
        self.actor_target = copy.deepcopy(self.actor).to(self.device)
        self.actor_target.eval()

        self.critic = TwinCriticNetwork(
            mlp_width=critic_width, shared_backbone=shared_critic_backbone, vec_dim=16
        ).to(self.device)
        self.critic_target = copy.deepcopy(self.critic).to(self.device)
        self.critic_target.eval()

        # Dedicated 3x LR parameter group for recurrent memory modules so mem_gate & mem_mlp wake up cleanly
        mem_keys = ("mem_mlp", "mem_gate", "ln2_mem", "mem_init", "mem_aux_head")
        base_params, mem_params = [], []
        for name, p in self.actor.named_parameters():
            if any(k in name for k in mem_keys):
                mem_params.append(p)
            else:
                base_params.append(p)

        self.actor_opt = torch.optim.AdamW(
            [
                {"params": base_params, "lr": self.lr_actor, "weight_decay": 1e-5},
                {"params": mem_params, "lr": self.lr_actor * self.mem_lr_mult, "weight_decay": 1e-5},
            ]
        )
        self.critic_opt = torch.optim.AdamW(self.critic.parameters(), lr=lr_critic, weight_decay=1e-5)

        a_max = torch.tensor([max_motor, max_steer] * 3, dtype=torch.float32, device=self.device)
        self.a_min = -a_max
        self.a_max = a_max
        self.total_it = 0
        self.rollout_mem = None  # (1, 4, 256) float32 tensor on self.device

    @torch.no_grad()
    def reset_episode_memory(self) -> np.ndarray:
        """Reset Actor's 4 recurrent memory tokens at the start of an episode."""
        self.rollout_mem = self.actor.init_memory(batch_size=1, device=self.device).float()
        return self.rollout_mem.squeeze(0).cpu().numpy()

    @torch.no_grad()
    def select_action(
        self,
        depth_u8: np.ndarray,
        lidar_f: np.ndarray,
        goal_xy: np.ndarray,
        tilt_xy: np.ndarray = None,
        proprio_vec: np.ndarray = None,
        expl_noise: float = 0.0,
    ):
        self.actor.eval()
        if self.rollout_mem is None:
            self.reset_episode_memory()
        mem_in_t = self.rollout_mem
        mem_in_np = mem_in_t.squeeze(0).cpu().numpy()

        d_t = torch.from_numpy(depth_u8).unsqueeze(0).to(self.device)
        l_t = torch.from_numpy(lidar_f.astype(np.float32)).unsqueeze(0).to(self.device)
        g_t = torch.from_numpy(goal_xy.astype(np.float32)).unsqueeze(0).to(self.device)
        t_t = (
            torch.zeros((1, 2), dtype=torch.float32, device=self.device)
            if tilt_xy is None
            else torch.from_numpy(tilt_xy.astype(np.float32)).unsqueeze(0).to(self.device)
        )
        p_t = (
            torch.zeros((1, PROPRIO_DIM), dtype=torch.float32, device=self.device)
            if proprio_vec is None
            else torch.from_numpy(proprio_vec.astype(np.float32)).unsqueeze(0).to(self.device)
        )

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_amp, cache_enabled=False):
            y_t, a_exec, a_pred, mem_out = self.actor(
                d_t, l_t, g_t, tilt_input=t_t, proprio_input=p_t, mem_in=mem_in_t, goal_smoothing=0.0
            )
        y_t = y_t.float()
        a_exec = a_exec.float()
        a_pred = a_pred.float()
        self.rollout_mem = mem_out.float().detach()
        mem_out_np = self.rollout_mem.squeeze(0).cpu().numpy()

        if expl_noise > 0.0:
            eps = torch.randn_like(a_exec) * expl_noise * self.a_max
            a_exec = torch.clamp(a_exec + eps, self.a_min, self.a_max)

        return (
            a_exec.squeeze(0).cpu().numpy(),
            a_pred.squeeze(0).cpu().numpy(),
            y_t.squeeze(0).cpu().numpy(),
            mem_in_np,
            mem_out_np,
        )

    @staticmethod
    def _jitter_loss(y_20: torch.Tensor) -> torch.Tensor:
        u_seq = y_20.float().view(-1, 10, 2)
        diffs = u_seq[:, 1:, :] - u_seq[:, :-1, :]
        return torch.mean(diffs * diffs)

    @staticmethod
    def _masked_bc_mse(y_pred: torch.Tensor, tu: torch.Tensor) -> torch.Tensor:
        """Compute BC MSE strictly on rows carrying a valid non-zero Teacher trajectory (sync-free)."""
        valid = (tu.abs().sum(dim=-1) > 1e-4).float()
        per_row = torch.mean((y_pred.float() - tu) ** 2, dim=-1)
        return (per_row * valid).sum() / valid.sum().clamp(min=1.0)

    @staticmethod
    def _mem_aux_target(
        next_goal: torch.Tensor, next_lidar: torch.Tensor, next_proprio: torch.Tensor
    ) -> torch.Tensor:
        """
        Build 19-D self-supervised next-step spatial/kinematic target for Actor memory M_t:
          - [0..1] : next_goal_xy / 8.0 (clipped to [-2, 2])
          - [2]    : mean(|next_wheel_omega|) / 10.0 (directly encodes free-rolling vs snagged wheels!)
          - [3..18]: exp(-0.5 * min_range_16_sectors(next_lidar)) in (0, 1] (360-deg obstacle memory!)
        """
        g_norm = torch.clamp(next_goal.float() / 8.0, -2.0, 2.0)
        w_spd = next_proprio[:, 10:14].float().abs().mean(dim=-1, keepdim=True)
        lid_16 = torch.clamp(next_lidar.float(), 0.05, 12.0).view(-1, 16, 16).min(dim=-1).values
        lid_prox = torch.exp(-0.50 * lid_16)
        return torch.cat([g_norm, w_spd, lid_prox], dim=-1)

    def _compute_mem_aux_loss(
        self,
        mem_out: torch.Tensor,
        next_goal: torch.Tensor,
        next_lidar: torch.Tensor,
        next_proprio: torch.Tensor,
        done: torch.Tensor,
    ) -> torch.Tensor:
        pred = self.actor.backbone.predict_mem_aux(mem_out)
        with torch.no_grad():
            target = self._mem_aux_target(next_goal, next_lidar, next_proprio)
        per_row = torch.mean((pred - target) ** 2, dim=-1)
        alive = 1.0 - done.float()
        return (per_row * alive).sum() / alive.sum().clamp(min=1.0)

    def update(self, batch: dict = None, seq4: dict = None, dagger_weight: float = 0.5, critic_only: bool = False) -> dict:
        """
        1. Zero-State R2D2 Burn-In (no_grad, separate autocast) over burn_in prefix -> fresh M_{t-1}.
        2. Twin Critic Bellman update over ALL train_steps (K*B = 4*32 = 128 transitions, 100% terminal inclusion).
        3. Delayed Actor update with full K-Step BPTT (t_0 -> t_1 -> t_2 -> t_3 = 1.2s) + L_mem_aux!
        """
        self.total_it += 1
        if self.freeze_actor or critic_only:
            self.actor.eval()
        else:
            self.actor.train()
        if self.freeze_critic:
            self.critic.eval()
        else:
            self.critic.train()

        burn_in = int(seq4.get("burn_in", 0)) if seq4 is not None else 0
        train_steps = int(seq4.get("train_steps", 2)) if seq4 is not None else 2
        m_online_t = None

        if seq4 is not None and "reward" in seq4:
            bs_seq = seq4["depth"].shape[1]
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_amp, cache_enabled=False):
                m_on = self._burn_in_memory(self.actor, seq4, burn_in)
                m_online_t = m_on
                m_tg = self._burn_in_memory(self.actor_target, seq4, burn_in)
                mem_init_on = self.actor.init_memory(batch_size=bs_seq, device=self.device)
                mem_init_tgt = self.actor_target.init_memory(batch_size=bs_seq, device=self.device)

                m_on_list = []
                m_tg_next_list = []
                for k in range(train_steps):
                    idx = burn_in + k
                    m_on_list.append(m_on)
                    alive_k = (1.0 - seq4["done"][idx]).view(bs_seq, 1, 1)
                    if k < train_steps - 1:
                        _, _, _, m_on_raw = self.actor(
                            seq4["depth"][idx], seq4["lidar"][idx], seq4["goal"][idx],
                            tilt_input=seq4["tilt"][idx], proprio_input=seq4["proprio"][idx],
                            mem_in=m_on, save_attn=False,
                        )
                        m_on = alive_k * m_on_raw + (1.0 - alive_k) * mem_init_on

                    _, _, _, m_tg_raw = self.actor_target(
                        seq4["depth"][idx], seq4["lidar"][idx], seq4["goal"][idx],
                        tilt_input=seq4["tilt"][idx], proprio_input=seq4["proprio"][idx],
                        mem_in=m_tg, save_attn=False,
                    )
                    m_tg = alive_k * m_tg_raw + (1.0 - alive_k) * mem_init_tgt
                    m_tg_next_list.append(m_tg)

            idxs = [burn_in + k for k in range(train_steps)]
            depth = torch.cat([seq4["depth"][i] for i in idxs], dim=0)
            lidar = torch.cat([seq4["lidar"][i] for i in idxs], dim=0)
            goal = torch.cat([seq4["goal"][i] for i in idxs], dim=0)
            tilt = torch.cat([seq4["tilt"][i] for i in idxs], dim=0)
            proprio = torch.cat([seq4["proprio"][i] for i in idxs], dim=0)
            mem = torch.cat([m.detach() for m in m_on_list], dim=0)
            action = torch.cat([seq4["action"][i] for i in idxs], dim=0)
            reward = torch.cat([seq4["reward"][i] for i in idxs], dim=0)
            done = torch.cat([seq4["done"][i] for i in idxs], dim=0)
            next_depth = torch.cat([seq4["next_depth"][i] for i in idxs], dim=0)
            next_lidar = torch.cat([seq4["next_lidar"][i] for i in idxs], dim=0)
            next_goal = torch.cat([seq4["next_goal"][i] for i in idxs], dim=0)
            next_tilt = torch.cat([seq4["next_tilt"][i] for i in idxs], dim=0)
            next_proprio = torch.cat([seq4["next_proprio"][i] for i in idxs], dim=0)
            next_mem = torch.cat([m.detach() for m in m_tg_next_list], dim=0)
        else:
            depth = batch["depth"]
            lidar = batch["lidar"]
            goal = batch["goal"]
            tilt = batch["tilt"]
            proprio = batch["proprio"]
            mem = batch["mem"]
            action = batch["action"]
            reward = batch["reward"]
            done = batch["done"]
            next_depth = batch["next_depth"]
            next_lidar = batch["next_lidar"]
            next_goal = batch["next_goal"]
            next_tilt = batch["next_tilt"]
            next_proprio = batch["next_proprio"]
            next_mem = batch["next_mem"]

        # Step 1: Clipped Double-Q Targets in R^48
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_amp, cache_enabled=False):
            _, next_a_exec, _, _ = self.actor_target(
                next_depth, next_lidar, next_goal,
                tilt_input=next_tilt, proprio_input=next_proprio, mem_in=next_mem,
            )
            next_a_exec = next_a_exec.float()
            noise = torch.clamp(
                torch.randn_like(next_a_exec) * self.smooth_sigma,
                -self.smooth_clip,
                self.smooth_clip,
            ) * self.a_max
            smoothed_next_a = torch.clamp(next_a_exec + noise, self.a_min, self.a_max)

            target_q1, target_q2 = self.critic_target(
                next_depth, next_lidar, next_goal, smoothed_next_a,
                tilt_input=next_tilt, proprio_input=next_proprio, mem_in=next_mem,
            )
            target_q = torch.minimum(target_q1.float(), target_q2.float())
            y_td = reward + self.gamma * (1.0 - done).unsqueeze(-1) * target_q

        # Step 2: Update Both 3-Head 48-D Twin Critics (skipped when freeze_critic=True)
        if self.freeze_critic:
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_amp, cache_enabled=False):
                curr_q1, curr_q2 = self.critic(
                    depth, lidar, goal, action,
                    tilt_input=tilt, proprio_input=proprio, mem_in=mem,
                )
                q1_f = curr_q1.float()
                q2_f = curr_q2.float()
                critic_loss = F.mse_loss(q1_f, y_td) + F.mse_loss(q2_f, y_td)
        else:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_amp, cache_enabled=False):
                curr_q1, curr_q2 = self.critic(
                    depth, lidar, goal, action,
                    tilt_input=tilt, proprio_input=proprio, mem_in=mem,
                )
                q1_f = curr_q1.float()
                q2_f = curr_q2.float()
                critic_loss = F.mse_loss(q1_f, y_td) + F.mse_loss(q2_f, y_td)

            self.critic_opt.zero_grad(set_to_none=True)
            critic_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=2.0)
            self.critic_opt.step()

        q_prox_agg_m = float(
            (0.5 * q1_f[:, 32:48].mean(dim=-1) + 0.5 * q1_f[:, 32:48].min(dim=-1).values).mean().item()
        )
        metrics = {
            "critic_loss": float(critic_loss.item()),
            "q_goal_mean": float(q1_f[:, :16].mean().item()),
            "q_tilt_mean": float(q1_f[:, 16:32].mean().item()),
            "q_prox_mean": q_prox_agg_m,
        }
        metrics["q1_mean"] = (
            1.0 * metrics["q_goal_mean"]
            + 0.35 * metrics["q_tilt_mean"]
            + 0.50 * metrics["q_prox_mean"]
        )

        if critic_only or self.freeze_actor:
            if (not self.freeze_critic) and (self.total_it % self.policy_delay == 0):
                self._polyak_update(self.critic, self.critic_target)
            return metrics

        # Step 3: Delayed Actor + Full K-Step Truncated BPTT (4 steps = 1.2s) + L_mem_aux
        if self.total_it % self.policy_delay == 0:
            if seq4 is None:
                seq4 = {
                    "burn_in": 0,
                    "train_steps": 2,
                    "mem_in_0": mem,
                    "depth": depth.unsqueeze(0).expand(2, -1, -1, -1),
                    "lidar": lidar.unsqueeze(0).expand(2, -1, -1),
                    "goal": goal.unsqueeze(0).expand(2, -1, -1),
                    "tilt": tilt.unsqueeze(0).expand(2, -1, -1),
                    "proprio": proprio.unsqueeze(0).expand(2, -1, -1),
                    "teacher_u": batch["teacher_u"].unsqueeze(0).expand(2, -1, -1),
                    "done": done.unsqueeze(0).expand(2, -1),
                    "next_depth": next_depth.unsqueeze(0).expand(2, -1, -1, -1),
                    "next_lidar": next_lidar.unsqueeze(0).expand(2, -1, -1),
                    "next_goal": next_goal.unsqueeze(0).expand(2, -1, -1),
                    "next_tilt": next_tilt.unsqueeze(0).expand(2, -1, -1),
                    "next_proprio": next_proprio.unsqueeze(0).expand(2, -1, -1),
                }
                burn_in = 0
                train_steps = 2

            bs_seq = seq4["depth"].shape[1]
            if m_online_t is None:
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_amp, cache_enabled=False):
                    m_online_t = self._burn_in_memory(self.actor, seq4, burn_in)
            m_in_0 = m_online_t.detach()

            for p in self.critic.parameters():
                p.requires_grad_(False)
            try:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_amp, cache_enabled=False):
                    mem_init_exp = self.actor.init_memory(batch_size=bs_seq, device=self.device)
                    y_list, a_exec_list, a_pred_list, pre_z_list = [], [], [], []
                    m_in_list, m_out_list = [], []
                    m_curr = m_in_0
                    # Modality dropout on LADAR (exact v1: 100.0 -> exp(-0.5*100)=0.0) for Actor only; Critic sees full sensors
                    if self.lidar_dropout_prob > 0.0:
                        drop_mask = torch.rand((bs_seq, 1), device=self.device) < self.lidar_dropout_prob
                    else:
                        drop_mask = None

                    for k in range(train_steps):
                        idx = burn_in + k
                        m_in_list.append(m_curr)
                        lid_actor_k = (
                            torch.where(drop_mask, torch.full_like(seq4["lidar"][idx], 100.0), seq4["lidar"][idx])
                            if drop_mask is not None
                            else seq4["lidar"][idx]
                        )
                        yk, ak, apk, m_out_k = self.actor(
                            seq4["depth"][idx], lid_actor_k, seq4["goal"][idx],
                            tilt_input=seq4["tilt"][idx], proprio_input=seq4["proprio"][idx],
                            mem_in=m_curr, save_attn=(k == train_steps - 1),
                        )
                        y_list.append(yk)
                        a_exec_list.append(ak)
                        a_pred_list.append(apk)
                        pre_z_list.append(self.actor.head.last_pre_tanh.float())
                        m_out_list.append(m_out_k)
                        alive_k = (1.0 - seq4["done"][idx]).view(bs_seq, 1, 1)
                        m_curr = alive_k * m_out_k + (1.0 - alive_k) * mem_init_exp

                # Compute lookahead target for final step outside grad-enabled autocast (zero cache interaction!)
                idx_last = burn_in + train_steps - 1
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_amp, cache_enabled=False):
                    y_next_last, _, _, _ = self.actor(
                        seq4["next_depth"][idx_last], seq4["next_lidar"][idx_last], seq4["next_goal"][idx_last],
                        tilt_input=seq4["next_tilt"][idx_last], proprio_input=seq4["next_proprio"][idx_last],
                        mem_in=m_out_list[-1].detach(),
                    )
                    target_u_last = y_next_last[:, :14].detach().float()

                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_amp, cache_enabled=False):
                    def _q_rl_loss(dk, lk, gk, tk, pk, ak, mk_in):
                        q1v = self.critic.q1_only(dk, lk, gk, ak, tilt_input=tk, proprio_input=pk, mem_in=mk_in).float()
                        qp = 0.5 * q1v[:, 32:48].mean(dim=-1) + 0.5 * q1v[:, 32:48].min(dim=-1).values
                        qc = 1.0 * q1v[:, :16].mean(dim=-1) + 0.35 * q1v[:, 16:32].mean(dim=-1) + 0.50 * qp
                        qn = qc.abs().mean().detach().clamp(min=2.0, max=5.0)
                        return -0.35 * (qc.mean() / qn)

                    total_actor_loss = torch.tensor(0.0, device=self.device)
                    sum_l_pred = torch.tensor(0.0, device=self.device)
                    sum_l_smooth = torch.tensor(0.0, device=self.device)
                    sum_l_sat = torch.tensor(0.0, device=self.device)
                    sum_bc_loss = torch.tensor(0.0, device=self.device)
                    sum_mem_aux = torch.tensor(0.0, device=self.device)
                    inv_k = 1.0 / float(train_steps)

                    for k in range(train_steps):
                        idx = burn_in + k
                        dk, lk, gk, tk, pk = (
                            seq4["depth"][idx], seq4["lidar"][idx], seq4["goal"][idx],
                            seq4["tilt"][idx], seq4["proprio"][idx],
                        )
                        done_k = seq4["done"][idx]
                        tu_k = seq4["teacher_u"][idx]
                        target_u_k = y_list[k + 1][:, :14].detach().float() if k < train_steps - 1 else target_u_last

                        l_pred_k = torch.mean((1.0 - done_k) * torch.sum((a_pred_list[k].float() - target_u_k) ** 2, dim=-1))
                        l_smooth_k = self._jitter_loss(y_list[k])
                        l_sat_k = torch.mean(F.relu(torch.abs(pre_z_list[k]) - self.sat_thresh) ** 2)
                        rl_loss_k = _q_rl_loss(dk, lk, gk, tk, pk, a_exec_list[k], m_in_list[k].detach())
                        bc_loss_k = self._masked_bc_mse(y_list[k], tu_k) if dagger_weight > 0.0 else torch.tensor(0.0, device=self.device)
                        win_mask_k = seq4["ep_success"][idx] if "ep_success" in seq4 else None
                        if self.lambda_win_bc > 0.0 and win_mask_k is not None:
                            w_sum = win_mask_k.sum()
                            if float(w_sum.item()) > 0.5:
                                a_buf_k = seq4["action"][idx].float()
                                per_mse = torch.mean((a_exec_list[k].float() - a_buf_k) ** 2, dim=-1)
                                win_bc_k = torch.sum(win_mask_k * per_mse) / torch.clamp(w_sum, min=1.0)
                            else:
                                win_bc_k = torch.tensor(0.0, device=self.device)
                        else:
                            win_bc_k = torch.tensor(0.0, device=self.device)
                        mem_aux_k = self._compute_mem_aux_loss(
                            m_out_list[k], seq4["next_goal"][idx], seq4["next_lidar"][idx], seq4["next_proprio"][idx], done_k
                        )

                        step_loss_k = (
                            rl_loss_k
                            + self.lambda_pred * l_pred_k
                            + self.lambda_smooth * l_smooth_k
                            + self.lambda_sat * l_sat_k
                            + self.lambda_mem_aux * mem_aux_k
                            + self.lambda_win_bc * win_bc_k
                            + dagger_weight * bc_loss_k
                        )
                        total_actor_loss = total_actor_loss + inv_k * step_loss_k
                        sum_l_pred = sum_l_pred + inv_k * l_pred_k
                        sum_l_smooth = sum_l_smooth + inv_k * l_smooth_k
                        sum_l_sat = sum_l_sat + inv_k * l_sat_k
                        sum_bc_loss = sum_bc_loss + inv_k * bc_loss_k
                        sum_mem_aux = sum_mem_aux + inv_k * mem_aux_k

                self.actor_opt.zero_grad(set_to_none=True)
                total_actor_loss.backward()
            finally:
                for p in self.critic.parameters():
                    p.requires_grad_(True)

            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=2.0)
            self.actor_opt.step()

            self._polyak_update(self.actor, self.actor_target)
            if not self.freeze_critic:
                self._polyak_update(self.critic, self.critic_target)

            metrics["actor_loss"] = float(total_actor_loss.item())
            metrics["l_pred"] = float(sum_l_pred.item())
            metrics["l_smooth"] = float(sum_l_smooth.item())
            metrics["l_sat"] = float(sum_l_sat.item())
            metrics["bc_loss"] = float(sum_bc_loss.item())
            metrics["mem_aux_loss"] = float(sum_mem_aux.item())

        return metrics

    def _burn_in_memory(self, actor_net, seq: dict, burn_in: int) -> torch.Tensor:
        """
        Zero-State R2D2 Burn-In: starts strictly from actor_net.init_memory()
        and unrolls actor_net under no_grad over burn_in prefix steps to produce fresh on-policy M_{t-1}.
        """
        bs = seq["depth"].shape[1]
        mem_init = actor_net.init_memory(batch_size=bs, device=self.device)
        if burn_in <= 0:
            return seq["mem_in_0"].detach() if "mem_in_0" in seq else mem_init
        m = mem_init
        for k in range(burn_in):
            if k > 0:
                alive = (1.0 - seq["done"][k - 1]).view(bs, 1, 1)
                m = alive * m + (1.0 - alive) * mem_init
            _, _, _, m = actor_net(
                seq["depth"][k], seq["lidar"][k], seq["goal"][k],
                tilt_input=seq["tilt"][k], proprio_input=seq["proprio"][k],
                mem_in=m, save_attn=False,
            )
        alive_last = (1.0 - seq["done"][burn_in - 1]).view(bs, 1, 1)
        return alive_last * m + (1.0 - alive_last) * mem_init

    def pretrain_bc_step(self, seq4: dict) -> float:
        """
        Stage 1 Teacher Behavior Cloning + Lookahead + Jitter + L_mem_aux with Burn-In + K-Step BPTT.
        """
        self.actor.train()
        burn_in = int(seq4.get("burn_in", 0))
        train_steps = int(seq4.get("train_steps", 2))
        bs_seq = seq4["depth"].shape[1]

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_amp, cache_enabled=False):
            m_in_0 = self._burn_in_memory(self.actor, seq4, burn_in).detach()

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_amp, cache_enabled=False):
            mem_init_exp = self.actor.init_memory(batch_size=bs_seq, device=self.device)
            y_list, a_pred_list, m_out_list = [], [], []
            m_curr = m_in_0
            for k in range(train_steps):
                idx = burn_in + k
                yk, _, apk, m_out_k = self.actor(
                    seq4["depth"][idx], seq4["lidar"][idx], seq4["goal"][idx],
                    tilt_input=seq4["tilt"][idx], proprio_input=seq4["proprio"][idx], mem_in=m_curr,
                )
                y_list.append(yk)
                a_pred_list.append(apk)
                m_out_list.append(m_out_k)
                alive_k = (1.0 - seq4["done"][idx]).view(bs_seq, 1, 1)
                m_curr = alive_k * m_out_k + (1.0 - alive_k) * mem_init_exp

        idx_last = burn_in + train_steps - 1
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_amp, cache_enabled=False):
            y_next_last, _, _, _ = self.actor(
                seq4["next_depth"][idx_last], seq4["next_lidar"][idx_last], seq4["next_goal"][idx_last],
                tilt_input=seq4["next_tilt"][idx_last], proprio_input=seq4["next_proprio"][idx_last],
                mem_in=m_out_list[-1].detach(),
            )
            target_u_last = y_next_last[:, :14].detach().float()

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_amp, cache_enabled=False):
            total_loss = torch.tensor(0.0, device=self.device)
            bc_sum = 0.0
            inv_k = 1.0 / float(train_steps)
            for k in range(train_steps):
                idx = burn_in + k
                done_k = seq4["done"][idx]
                target_u_k = y_list[k + 1][:, :14].detach().float() if k < train_steps - 1 else target_u_last
                bck = self._masked_bc_mse(y_list[k], seq4["teacher_u"][idx])
                lpk = torch.mean((1.0 - done_k) * torch.sum((a_pred_list[k].float() - target_u_k) ** 2, dim=-1))
                lsk = self._jitter_loss(y_list[k])
                m_aux_k = self._compute_mem_aux_loss(
                    m_out_list[k], seq4["next_goal"][idx], seq4["next_lidar"][idx], seq4["next_proprio"][idx], done_k
                )
                total_loss = total_loss + inv_k * (
                    bck + self.lambda_pred * lpk + self.lambda_smooth * lsk + self.lambda_mem_aux * m_aux_k
                )
                bc_sum += inv_k * float(bck.item())

        self.actor_opt.zero_grad(set_to_none=True)
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=2.0)
        self.actor_opt.step()
        self._polyak_update(self.actor, self.actor_target, rho=0.05)
        return bc_sum

    def _polyak_update(self, online_net, target_net, rho: float = None):
        r = self.polyak_rho if rho is None else rho
        with torch.no_grad():
            for p, p_targ in zip(online_net.parameters(), target_net.parameters()):
                p_targ.data.mul_(1.0 - r).add_(p.data, alpha=r)

    def save(self, path: str, extra: dict = None):
        payload = {
            "actor": self.actor.state_dict(),
            "actor_target": self.actor_target.state_dict(),
            "critic": self.critic.state_dict(),
            "critic_target": self.critic_target.state_dict(),
            "actor_opt": self.actor_opt.state_dict(),
            "critic_opt": self.critic_opt.state_dict(),
            "total_it": self.total_it,
        }
        if extra:
            payload.update(extra)
        tmp_path = path + ".tmp"
        torch.save(payload, tmp_path)
        os.replace(tmp_path, path)

    def load(self, path: str, load_optimizers: bool = True) -> dict:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        actor_state = ckpt["actor"] if "actor" in ckpt else ckpt
        info_a = load_compatible_state_dict(self.actor, actor_state)
        if "actor_target" in ckpt:
            load_compatible_state_dict(self.actor_target, ckpt["actor_target"])
        else:
            self.actor_target.load_state_dict(self.actor.state_dict())
        info_c = None
        if "critic" in ckpt:
            info_c = load_compatible_state_dict(self.critic, ckpt["critic"])
            if "critic_target" in ckpt:
                load_compatible_state_dict(self.critic_target, ckpt["critic_target"])
            else:
                self.critic_target.load_state_dict(self.critic.state_dict())
        opts_loaded = False
        if load_optimizers and "actor_opt" in ckpt and "critic_opt" in ckpt:
            try:
                self.actor_opt.load_state_dict(ckpt["actor_opt"])
                self.critic_opt.load_state_dict(ckpt["critic_opt"])
                for idx, pg in enumerate(self.actor_opt.param_groups):
                    pg["lr"] = self.lr_actor * (self.mem_lr_mult if idx == 1 else 1.0)
                for pg in self.critic_opt.param_groups:
                    pg["lr"] = self.lr_critic
                opts_loaded = True
            except Exception:
                opts_loaded = False
        self.total_it = ckpt.get("total_it", 0)
        return {"actor": info_a, "critic": info_c, "total_it": self.total_it, "opts_loaded": opts_loaded}
