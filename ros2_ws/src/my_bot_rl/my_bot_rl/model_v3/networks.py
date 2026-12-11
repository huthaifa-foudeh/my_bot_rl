"""
v3 actor and twin critic: residual Pre-LN MLPs over [visual 256 | polar 192 | dynamics 64 | memory 128] = 640.

Actor (2,129,588 params, plus 96,001 for the frozen stereo net = 2,225,589 deployed):
    z = [e_vis, e_polar, e_dyn, h_prev]                       (640)
    b = Linear(640->512)+LN+GELU -> 2 x ResPreLN(512) -> LN + Linear(512->256)+LN+GELU      (256)
    y = tanh(Linear(256->20)) * [1.0, 0.62] x 10              (20: a_exec 6 = first 0.3 s, a_pred 14)
    h = GRUCell(b, h_prev)                                    (128, the POMDP memory, replaces 4 memory tokens)

Twin critic (2,528,064 params): shared visual/polar/dynamics/action encoders (704 = 640 incl. the actor's h_prev, plus
64 for a_exec), and per Q: Linear(704->512)+LN+GELU -> ResPreLN(512) -> LN + Linear(512->256)+GELU -> Linear(256->48),
outputs [Q_goal 16 | Q_tilt 16 | Q_prox 16] like v2.

The call signatures match the v2 ActorNetwork / TwinCriticNetwork (depth, lidar, goal, tilt_input, proprio_input,
mem_in), with `depth` now the 32x32 Z_tilde from the stereo net and memory a (B, 128) vector. With visit_features=True
proprio_input is (B, 22): the 16-D proprio vector followed by the 6 visit features.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoders import PROPRIO_DIM, VISIT_DIM, ActionEncoder, DynamicsEncoder, PolarEncoder, PolarInput, VisualEncoder

MEM_DIM = 128
DYN_FIRST_WEIGHT = "perception.dyn.net.0.weight"        # the only tensor the visit inputs change (actor and critic)


class ResPreLNBlock(nn.Module):
    def __init__(self, dim: int = 512):
        super().__init__()
        self.ln = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)

    def forward(self, x):
        return x + self.fc2(F.gelu(self.fc1(self.ln(x))))


class FusionMLP(nn.Module):
    def __init__(self, in_dim: int = 640, width: int = 512, out_dim: int = 256, n_blocks: int = 2,
                 out_ln: bool = True):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(in_dim, width), nn.LayerNorm(width), nn.GELU())
        self.blocks = nn.Sequential(*[ResPreLNBlock(width) for _ in range(n_blocks)])
        self.out_ln = nn.LayerNorm(width)
        self.out = nn.Linear(width, out_dim)
        self.out_ln2 = nn.LayerNorm(out_dim) if out_ln else nn.Identity()

    def forward(self, x):
        h = self.blocks(self.inp(x))
        return F.gelu(self.out_ln2(self.out(self.out_ln(h))))


class Perception(nn.Module):
    """
    Visual + polar + dynamics encoders -> (B, 512) (memory is appended by the caller).

    The dynamics vector is [proprio 16 | visit 6 | log-distance 1]; the last two parts are optional:
      * visit_features=True: the caller passes the 6 visit features (env/nav_env_v3.py) after the proprio vector, an
        explicit memory of where the robot has been (the GRU's 4-step BPTT is far too short to learn one). 384 params.
      * goal_dist_feature=True: log(1 + ||g||) is appended here (review, section 5): the goal Gaussian's width
        saturates below 0.5 m and above 16 m, so this is the only exact distance signal. 64 params.
    The defaults (both False) are the spec's network.
    """

    def __init__(self, alpha_lidar: float = 0.5, c_goal: float = 4.0, goal_dist_feature: bool = False,
                 visit_features: bool = False):
        super().__init__()
        self.goal_dist_feature = bool(goal_dist_feature)
        self.visit_features = bool(visit_features)
        self.proprio_dim = PROPRIO_DIM + (VISIT_DIM if self.visit_features else 0)     # width the caller passes
        self.polar_in = PolarInput(alpha_lidar=alpha_lidar, c_goal=c_goal)
        self.visual = VisualEncoder()
        self.polar = PolarEncoder()
        self.dyn = DynamicsEncoder(in_dim=self.proprio_dim + (1 if self.goal_dist_feature else 0))

    def forward(self, z_tilde, lidar, goal, tilt=None, proprio=None, lidar_drop: torch.Tensor = None):
        s = self.polar_in(lidar, goal, tilt)
        if lidar_drop is not None:                       # (B,) bool: zero only the LiDAR channel (structured dropout)
            s = torch.cat([s[:, :1] * (~lidar_drop).float().view(-1, 1, 1), s[:, 1:]], 1)
        if proprio is None:
            proprio = torch.zeros(lidar.shape[0], self.proprio_dim, device=lidar.device)
        proprio = proprio.float()
        if self.goal_dist_feature:
            proprio = torch.cat([proprio, torch.log1p(torch.linalg.norm(goal.float(), dim=-1, keepdim=True))], -1)
        return torch.cat([self.visual(z_tilde), self.polar(s), self.dyn(proprio)], -1)


class ActorHead(nn.Module):
    def __init__(self, max_motor: float = 1.0, max_steer: float = 0.62):
        super().__init__()
        self.fc_out = nn.Linear(256, 20)
        self.register_buffer("action_scale", torch.tensor([max_motor, max_steer] * 10), persistent=False)
        self.last_pre_tanh = None

    def forward(self, b):
        logits = self.fc_out(b)
        self.last_pre_tanh = logits
        y = torch.tanh(logits) * self.action_scale
        return y, y[:, :6], y[:, 6:]


class ActorV3(nn.Module):
    def __init__(self, alpha_lidar: float = 0.5, c_goal: float = 4.0, goal_dist_feature: bool = False,
                 visit_features: bool = False):
        super().__init__()
        self.perception = Perception(alpha_lidar, c_goal, goal_dist_feature, visit_features)
        self.fusion = FusionMLP(640, 512, 256, n_blocks=2, out_ln=True)
        self.head = ActorHead()
        self.observer = nn.GRUCell(256, MEM_DIM)

    def init_memory(self, batch_size: int = 1, device: torch.device = None) -> torch.Tensor:
        return torch.zeros(batch_size, MEM_DIM, device=device)

    def forward(self, depth, lidar_ranges, goal_input, tilt_input=None, proprio_input=None, mem_in=None,
                save_attn: bool = False, goal_smoothing: float = 0.0, lidar_drop=None):
        del save_attn, goal_smoothing                    # v2 arguments, kept so callers need no change
        b_sz = lidar_ranges.shape[0]
        h_prev = self.init_memory(b_sz, lidar_ranges.device) if mem_in is None else mem_in.float()
        e = self.perception(depth, lidar_ranges, goal_input, tilt_input, proprio_input, lidar_drop)
        b = self.fusion(torch.cat([e, h_prev], -1))
        y, a_exec, a_pred = self.head(b)
        h = self.observer(b, h_prev)
        return y, a_exec, a_pred, h


class TwinCriticV3(nn.Module):
    """
    The last Linear of each Q runs in FP32 even under autocast (review, section 4): a BF16 Q resolves only ~0.4% of
    its value, and the TD error is a small difference of such values.
    """

    def __init__(self, alpha_lidar: float = 0.5, c_goal: float = 4.0, goal_dist_feature: bool = False,
                 visit_features: bool = False):
        super().__init__()
        self.perception = Perception(alpha_lidar, c_goal, goal_dist_feature, visit_features)
        self.act = ActionEncoder()
        self.q1 = nn.Sequential(FusionMLP(704, 512, 256, n_blocks=1, out_ln=False), nn.Linear(256, 48))
        self.q2 = nn.Sequential(FusionMLP(704, 512, 256, n_blocks=1, out_ln=False), nn.Linear(256, 48))

    def _z(self, depth, lidar, goal, a_exec, tilt, proprio, mem_in):
        if mem_in is None:
            mem_in = torch.zeros(lidar.shape[0], MEM_DIM, device=lidar.device)
        e = self.perception(depth, lidar, goal, tilt, proprio)
        return torch.cat([e, mem_in.float(), self.act(a_exec)], -1)

    @staticmethod
    def _head_fp32(q: nn.Sequential, z: torch.Tensor) -> torch.Tensor:
        h = q[0](z)
        with torch.autocast(device_type=z.device.type, enabled=False):
            return q[1](h.float())

    def forward(self, depth, lidar_ranges, goal_input, a_exec, tilt_input=None, proprio_input=None, mem_in=None):
        z = self._z(depth, lidar_ranges, goal_input, a_exec, tilt_input, proprio_input, mem_in)
        return self._head_fp32(self.q1, z), self._head_fp32(self.q2, z)

    def q1_only(self, depth, lidar_ranges, goal_input, a_exec, tilt_input=None, proprio_input=None, mem_in=None):
        return self._head_fp32(self.q1, self._z(depth, lidar_ranges, goal_input, a_exec, tilt_input, proprio_input,
                                                mem_in))


def add_visit_columns(state: dict, net: nn.Module) -> tuple:
    """
    Fit an ActorV3 / TwinCriticV3 state dict saved without visit inputs to `net` built with visit_features=True:
    zero input columns for the 6 visit features go after the 16 proprio columns of the dynamics encoder's first Linear
    (order [proprio | visit | log-distance]), so the migrated net gives the old outputs whatever the visit values, and
    training then grows the new columns from zero. Returns (state, migrated); a state that already fits is unchanged.
    """
    w = state.get(DYN_FIRST_WEIGHT)
    want = tuple(net.perception.dyn.net[0].weight.shape)
    if w is None or tuple(w.shape) == want:
        return state, False
    if not (net.perception.visit_features and w.shape[0] == want[0] and w.shape[1] + VISIT_DIM == want[1]):
        raise ValueError(f"saved dynamics input {tuple(w.shape)} does not fit this net's {want} (visit_features="
                         f"{net.perception.visit_features}): only a net saved without the visit inputs migrates, to "
                         f"one with them")
    state = dict(state)
    zeros = w.new_zeros(w.shape[0], VISIT_DIM)
    state[DYN_FIRST_WEIGHT] = torch.cat([w[:, :PROPRIO_DIM], zeros, w[:, PROPRIO_DIM:]], 1)
    return state, True


def load_state_migrating(net: nn.Module, state: dict) -> bool:
    """net.load_state_dict(state) (strict), with add_visit_columns first; True if the state was migrated."""
    state, migrated = add_visit_columns(state, net)
    net.load_state_dict(state)
    return migrated
