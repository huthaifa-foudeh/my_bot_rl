"""
3-Vector Decomposed TD3 Agent with:
- Unchanged 88-token Actor (64 visual + 8 LADAR + 8 Goal + 8 cos^8-Tilt, Layer-2 token 65..88 discard)
- 3-Head 48-D Twin Critics (Transformer Layer-2 FFN outputs 3x64 -> three 5-layer MLPs -> 16+16+16)
- Element-wise Clipped Double-Q Bellman targets across all 48 reward channels
- Analytical 10-step Jitter Minimization Loss (L_smooth) directly on Actor outputs
- 7-step Overlapping Lookahead Loss (L_pred, lambda=0.05 to prevent constant collapse)
- Teacher BC / annealed DAgger anchor + RTX 3070 BF16 Tensor-Core acceleration
"""

import copy
import os
import numpy as np
import torch
import torch.nn.functional as F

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
        gamma: float = 0.98,
        polyak_rho: float = 0.005,
        policy_delay: int = 2,
        lambda_pred: float = 0.02,
        lambda_smooth: float = 0.04,
        lambda_sat: float = 0.02,
        sat_thresh: float = 2.0,
        lidar_dropout_prob: float = 0.20,
        smooth_sigma: float = 0.10,
        smooth_clip: float = 0.25,
        max_motor: float = 1.0,
        max_steer: float = 0.62,
        device: str = "cuda",
        use_amp: bool = True,
    ):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.use_amp = bool(use_amp and self.device.type == "cuda")
        self.lr_actor = float(lr_actor)
        self.lr_critic = float(lr_critic)
        self.gamma = float(gamma)
        self.polyak_rho = float(polyak_rho)
        self.policy_delay = int(policy_delay)
        self.lambda_pred = float(lambda_pred)
        self.lambda_smooth = float(lambda_smooth)
        self.lambda_sat = float(lambda_sat)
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

        self.actor_opt = torch.optim.AdamW(self.actor.parameters(), lr=lr_actor, weight_decay=1e-5)
        self.critic_opt = torch.optim.AdamW(self.critic.parameters(), lr=lr_critic, weight_decay=1e-5)

        a_max = torch.tensor([max_motor, max_steer] * 3, dtype=torch.float32, device=self.device)
        self.a_min = -a_max
        self.a_max = a_max
        self.total_it = 0

    @torch.no_grad()
    def select_action(
        self,
        depth_u8: np.ndarray,
        lidar_f: np.ndarray,
        goal_xy: np.ndarray,
        tilt_xy: np.ndarray = None,
        expl_noise: float = 0.0,
    ):
        self.actor.eval()
        d_t = torch.from_numpy(depth_u8).unsqueeze(0).to(self.device)
        l_t = torch.from_numpy(lidar_f.astype(np.float32)).unsqueeze(0).to(self.device)
        g_t = torch.from_numpy(goal_xy.astype(np.float32)).unsqueeze(0).to(self.device)
        if tilt_xy is None:
            t_t = torch.zeros((1, 2), dtype=torch.float32, device=self.device)
        else:
            t_t = torch.from_numpy(tilt_xy.astype(np.float32)).unsqueeze(0).to(self.device)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_amp):
            y_t, a_exec, a_pred = self.actor(d_t, l_t, g_t, tilt_input=t_t, goal_smoothing=0.0)
        y_t = y_t.float()
        a_exec = a_exec.float()
        a_pred = a_pred.float()

        if expl_noise > 0.0:
            eps = torch.randn_like(a_exec) * expl_noise * self.a_max
            a_exec = torch.clamp(a_exec + eps, self.a_min, self.a_max)

        return (
            a_exec.squeeze(0).cpu().numpy(),
            a_pred.squeeze(0).cpu().numpy(),
            y_t.squeeze(0).cpu().numpy(),
        )

    @staticmethod
    def _jitter_loss(y_20: torch.Tensor) -> torch.Tensor:
        """Analytical temporal jitter minimization loss over the 10-step (1.0s) trajectory."""
        u_seq = y_20.float().view(-1, 10, 2)
        diffs = u_seq[:, 1:, :] - u_seq[:, :-1, :]
        return torch.mean(diffs * diffs)

    def update(self, batch: dict, dagger_weight: float = 0.5, critic_only: bool = False) -> dict:
        """
        One 3-Vector Decomposed TD3 optimization step over a mini-batch B.
        """
        self.total_it += 1
        self.actor.train()
        self.critic.train()

        depth = batch["depth"]
        lidar = batch["lidar"]
        goal = batch["goal"]
        tilt = batch["tilt"]
        action = batch["action"]
        reward = batch["reward"]        # (B, 48)
        done = batch["done"]            # (B,)
        next_depth = batch["next_depth"]
        next_lidar = batch["next_lidar"]
        next_goal = batch["next_goal"]
        next_tilt = batch["next_tilt"]
        teacher_u = batch["teacher_u"]

        # 1. Step 1 (Eqs. 34-35): Element-wise Smoothed Clipped Double-Q Targets in R^48
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_amp):
            _, next_a_exec, _ = self.actor_target(next_depth, next_lidar, next_goal, tilt_input=next_tilt)
            next_a_exec = next_a_exec.float()
            noise = torch.clamp(
                torch.randn_like(next_a_exec) * self.smooth_sigma,
                -self.smooth_clip,
                self.smooth_clip,
            ) * self.a_max
            smoothed_next_a = torch.clamp(next_a_exec + noise, self.a_min, self.a_max)

            target_q1, target_q2 = self.critic_target(
                next_depth, next_lidar, next_goal, smoothed_next_a, tilt_input=next_tilt
            )
            target_q = torch.minimum(target_q1.float(), target_q2.float())  # (B, 48)
            y_td = reward + self.gamma * (1.0 - done).unsqueeze(-1) * target_q

        # 2. Step 2 (Eq. 36): Update Both 3-Head Twin Critics
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_amp):
            curr_q1, curr_q2 = self.critic(depth, lidar, goal, action, tilt_input=tilt)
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

        if critic_only:
            if self.total_it % self.policy_delay == 0:
                self._polyak_update(self.critic, self.critic_target)
            return metrics

        # 3. Step 3 (Eqs. 37-40): Delayed Actor + Analytical Jitter + LADAR Modality Dropout + Teacher BC Update
        if self.total_it % self.policy_delay == 0:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_amp):
                # Modality dropout on LADAR (exp(-0.5 * 100) = 0.0) for Actor only, while Critic & target use full sensors
                if self.lidar_dropout_prob > 0.0:
                    drop_mask = torch.rand((depth.shape[0], 1), device=self.device) < self.lidar_dropout_prob
                    lidar_actor = torch.where(drop_mask, torch.full_like(lidar, 100.0), lidar)
                else:
                    lidar_actor = lidar
                y_curr, a_exec_curr, a_pred_curr = self.actor(
                    depth, lidar_actor, goal, tilt_input=tilt, save_attn=True
                )
                with torch.no_grad():
                    y_next, _, _ = self.actor(next_depth, next_lidar, next_goal, tilt_input=next_tilt)
                    target_u_overlap = y_next[:, :14].detach().float()

                # 7-step overlapping temporal consistency loss L_pred
                residual_sq = torch.sum((a_pred_curr.float() - target_u_overlap) ** 2, dim=-1)
                l_pred = torch.mean((1.0 - done) * residual_sq)

                # Analytical jitter minimization + pre-tanh saturation guard (prevents tanh'==0 death spiral)
                l_smooth = self._jitter_loss(y_curr)
                pre_z = self.actor.head.last_pre_tanh.float()
                l_sat = torch.mean(F.relu(torch.abs(pre_z) - self.sat_thresh) ** 2)

                # Scalarized 3-Vector Q maximization (worst-sector emphasis on Proximity so head-on hits aren't diluted)
                q1_vec = self.critic.q1_only(depth, lidar, goal, a_exec_curr, tilt_input=tilt).float()
                q_prox_agg = 0.5 * q1_vec[:, 32:48].mean(dim=-1) + 0.5 * q1_vec[:, 32:48].min(dim=-1).values
                q_comb = (
                    1.0 * q1_vec[:, :16].mean(dim=-1)
                    + 0.35 * q1_vec[:, 16:32].mean(dim=-1)
                    + 0.50 * q_prox_agg
                )
                q_norm = q_comb.abs().mean().detach().clamp(min=2.0, max=5.0)
                rl_loss = -0.35 * (q_comb.mean() / q_norm)

                # Annealed Teacher BC/DAgger anchor
                bc_loss = (
                    F.mse_loss(y_curr.float(), teacher_u)
                    if dagger_weight > 0.0
                    else torch.tensor(0.0, device=self.device)
                )
                actor_loss = (
                    rl_loss
                    + self.lambda_pred * l_pred
                    + self.lambda_smooth * l_smooth
                    + self.lambda_sat * l_sat
                    + dagger_weight * bc_loss
                )

            self.actor_opt.zero_grad(set_to_none=True)
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=2.0)
            self.actor_opt.step()

            self._polyak_update(self.actor, self.actor_target)
            self._polyak_update(self.critic, self.critic_target)

            metrics["actor_loss"] = float(actor_loss.item())
            metrics["l_pred"] = float(l_pred.item())
            metrics["l_smooth"] = float(l_smooth.item())
            metrics["l_sat"] = float(l_sat.item())
            metrics["bc_loss"] = float(bc_loss.item())

        return metrics

    def pretrain_bc_step(self, batch: dict) -> float:
        """Stage 1 Teacher Behavior Cloning + Lookahead + Analytical Jitter warm-start update."""
        self.actor.train()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_amp):
            y_curr, _, a_pred_curr = self.actor(
                batch["depth"], batch["lidar"], batch["goal"], tilt_input=batch["tilt"]
            )
            with torch.no_grad():
                y_next, _, _ = self.actor(
                    batch["next_depth"], batch["next_lidar"], batch["next_goal"], tilt_input=batch["next_tilt"]
                )
                target_u_overlap = y_next[:, :14].detach().float()

            bc_loss = F.mse_loss(y_curr.float(), batch["teacher_u"])
            l_pred = torch.mean(
                (1.0 - batch["done"]) * torch.sum((a_pred_curr.float() - target_u_overlap) ** 2, dim=-1)
            )
            l_smooth = self._jitter_loss(y_curr)
            loss = bc_loss + self.lambda_pred * l_pred + self.lambda_smooth * l_smooth

        self.actor_opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=2.0)
        self.actor_opt.step()
        self._polyak_update(self.actor, self.actor_target, rho=0.05)
        return float(bc_loss.item())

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
                for pg in self.actor_opt.param_groups:
                    pg["lr"] = self.lr_actor
                for pg in self.critic_opt.param_groups:
                    pg["lr"] = self.lr_critic
                opts_loaded = True
            except Exception:
                opts_loaded = False
        self.total_it = ckpt.get("total_it", 0)
        return {"actor": info_a, "critic": info_c, "total_it": self.total_it, "opts_loaded": opts_loaded}
