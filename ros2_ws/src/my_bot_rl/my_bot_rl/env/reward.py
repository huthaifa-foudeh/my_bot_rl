"""
Ackermann Action Mapping and 3-Vector (16+16+16 = 48-D) Environmental Reward Logic.

Three compact 16-D sensor-native reward vectors predicted by the 3-head Twin Critic:
1. r_goal (16-D): Change toward desired sharp constant-center Goal Gaussian (+ terminal goal/timeout)
2. r_tilt (16-D): Change toward desired flat constant-center cos^8(theta) Tilt Gaussian (+ rollover)
3. r_prox (16-D): Smooth exponential LADAR proximity penalty across 16 angular sectors (no hard cliff)

Action smoothness (jitter minimization) is handled analytically directly on the Actor output.
"""

import math
import numpy as np


WHEEL_BASE = 0.28
MAX_VELOCITY = 0.48
MAX_STEER_RAD = 0.62
MAX_MOTOR_SLEW = 0.35
MAX_STEER_SLEW = 0.25
GOAL_X, GOAL_Y = 0.0, 0.0
GOAL_TOLERANCE = 0.62
REWARD_VEC_DIM = 48  # 16 Goal + 16 Tilt + 16 Proximity

# 16 radial angular-bin offsets from constant center k_0 (spanning 4..128 bins across the 256-ray ring)
_RADIAL_D = np.linspace(4.0, 128.0, 16, dtype=np.float32)
_RADIAL_D2 = _RADIAL_D * _RADIAL_D


def motor_steer_to_cmd_vel(motor: float, steer_delta: float) -> tuple[float, float]:
    m = max(-1.0, min(1.0, float(motor)))
    delta = max(-MAX_STEER_RAD, min(MAX_STEER_RAD, float(steer_delta)))
    v = m * MAX_VELOCITY
    w = (v * math.tan(delta)) / WHEEL_BASE
    return v, w


def apply_deliberate_control(
    motor: float,
    steer_delta: float,
    prev_motor: float,
    prev_steer: float,
    cos_tilt: float,
) -> tuple[float, float, float, float]:
    """Smooth slew-rate limiter + tilt-coupled speed governor for deliberate, low-rollover driving."""
    m = max(-1.0, min(1.0, float(motor)))
    d = max(-MAX_STEER_RAD, min(MAX_STEER_RAD, float(steer_delta)))
    m_lim = max(prev_motor - MAX_MOTOR_SLEW, min(prev_motor + MAX_MOTOR_SLEW, m))
    d_lim = max(prev_steer - MAX_STEER_SLEW, min(prev_steer + MAX_STEER_SLEW, d))
    theta = math.acos(max(0.0, min(1.0, float(cos_tilt))))
    tilt_scale = max(0.50, min(1.0, 1.0 - 1.0 * theta))
    v, w = motor_steer_to_cmd_vel(m_lim * tilt_scale, d_lim)
    return v, w, m_lim, d_lim


def quat_to_rpy(qx: float, qy: float, qz: float, qw: float) -> tuple[float, float, float]:
    sinr_cosp = 2.0 * (qw * qx + qy * qz)
    cosr_cosp = 1.0 - 2.0 * (qx * qx + qy * qy)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (qw * qy - qz * qx)
    pitch = math.copysign(math.pi / 2.0, sinp) if abs(sinp) >= 1.0 else math.asin(sinp)

    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


def goal_centered_gaussian_16(goal_dist: float) -> np.ndarray:
    """Constant-center 16-D Goal Gaussian profile (sigma_min=2 as dist->0; sigma_max=120 spans 30m geodesic detours)."""
    sigma = float(np.clip(4.0 * goal_dist, 2.0, 120.0))
    return np.exp(-_RADIAL_D2 / (2.0 * sigma * sigma)).astype(np.float32)


def tilt_centered_gaussian_16(cos_tilt: float) -> np.ndarray:
    """Constant-center 16-D Tilt Gaussian profile with sigma inversely proportional to tilt angle."""
    c = float(np.clip(cos_tilt, 0.0, 1.0))
    theta = math.acos(c)
    k_tilt = 10.0
    sigma_max = 350.0
    eps = k_tilt / sigma_max
    sigma = float(np.clip(k_tilt / (theta + eps), 2.0, sigma_max))
    return np.exp(-_RADIAL_D2 / (2.0 * sigma * sigma)).astype(np.float32)


REAR_SECTORS = (0, 1, 14, 15)   # rays 0..31 and 224..255: [-180, -135) and [135, 180) deg, behind the robot


def lidar_sector_proximity_16(
    lidar_256: np.ndarray,
    body_radius: float = 0.18,
    alpha_rew: float = 14.0,
    rear_emphasis: bool = False,
) -> np.ndarray:
    """
    16-sector bumper-referenced LADAR clearance with uniform 2.5x front-90-deg emphasis.
    - Rays span [-180 deg, +180 deg) -> 16 sectors of 22.5 deg each:
      * Sectors 6, 7, 8, 9 (rays 96..159) = exact 90-deg cone [-45 deg, +45 deg] centered on Front (0 deg).
    - All 16 sectors share the same sharp decay (body_radius=0.18m, alpha_rew=14.0) and contact ramp (<0.23m),
      then sectors 6..9 are multiplied by 2.5x so the front 90-deg cone is strictly 2.5x harsher at EVERY distance:
      * 0.80m: -0.0002 front vs -0.0001 side/rear
      * 0.46m: -0.0248 front vs -0.0099 side/rear (never blocks normal tight-tunnel entry)
      * 0.35m: -0.1157 front vs -0.0463 side/rear
      * 0.24m: -0.5396 front vs -0.2159 side/rear
      * 0.20m: -3.1947 front vs -1.2779 side/rear
      * <=0.18m (wall hit): -5.0000 front vs -2.0000 side/rear
    """
    clean = np.clip(np.asarray(lidar_256, dtype=np.float32), 0.05, 12.0)
    sectors = clean.reshape(16, 16)
    min_ranges = np.min(sectors, axis=1)

    d_clear = np.maximum(0.0, min_ranges - float(body_radius))
    prox = -0.5 * np.exp(-float(alpha_rew) * d_clear)
    contact = -1.5 * np.clip((0.23 - min_ranges) / 0.05, 0.0, 1.0)
    out = prox + contact

    # Strictly 2.5x harsher collision/proximity penalty in the 90-deg front cone (sectors 6..9, [-45 deg, +45 deg])
    out[6:10] *= 2.5
    # v3 (spec invariant 3): the same 2.5x behind the robot, so reversing into a wall costs as much as driving into one
    if rear_emphasis:
        out[list(REAR_SECTORS)] *= 2.5

    return out.astype(np.float32)


def compute_step_reward(
    prev_goal_dist: float,
    curr_goal_dist: float,
    prev_cos_tilt: float,
    curr_cos_tilt: float,
    curr_lidar_256: np.ndarray,
    roll: float,
    pitch: float,
    step_idx: int,
    max_steps: int = 140,
    prev_geo_dist: float = None,
    curr_geo_dist: float = None,
    is_stalled: bool = False,
    stuck_timeout: bool = False,
    rear_emphasis: bool = False,
    goal_shaping: float = 0.0,
    timeout_penalty: float = 3.0,
) -> tuple[np.ndarray, bool, dict]:
    """
    Compute the 48-D decomposed reward vector R_t = [r_goal(16), r_tilt(16), r_prox(16)].
    Uses geodesic shortest-path distance (when provided) for r_goal progress so backing out of
    wall dents / dead ends gives immediate positive reward while policy observations stay 100% mapless!

    v3 options (defaults keep v2 unchanged): rear_emphasis applies the 2.5x proximity weight behind the robot too;
    goal_shaping is added to every r_goal entry (the v3 env passes 0.35 * delta cos(theta_geo)); timeout_penalty is
    subtracted from every r_goal entry at a time-out or stuck cut-off (v2: 3; the v3 env passes its CUT_PENALTY).
    info["terminal"] is True only for goal and rollover; a time-out or stuck cut-off ends the episode without being
    terminal, so a learner can bootstrap through it.
    """
    d_prev = float(prev_goal_dist if prev_geo_dist is None else prev_geo_dist)
    d_curr = float(curr_goal_dist if curr_geo_dist is None else curr_geo_dist)

    # 1. Geodesic goal progress toward sharp peak + time step cost + anti-stall penalty
    p_goal_prev = goal_centered_gaussian_16(d_prev)
    p_goal_curr = goal_centered_gaussian_16(d_curr)
    r_goal = 25.0 * (p_goal_prev - p_goal_curr) - 0.03 + float(goal_shaping)
    if is_stalled:
        r_goal = r_goal - 0.04

    # 2. Tilt change toward desired flat ground (sigma -> 350, p -> 1): mild on hills, sharp on rollover
    p_tilt_prev = tilt_centered_gaussian_16(prev_cos_tilt)
    p_tilt_curr = tilt_centered_gaussian_16(curr_cos_tilt)
    r_tilt = 2.0 * (p_tilt_curr - p_tilt_prev)

    # 3. Bumper-referenced 16-sector LADAR clearance + 2.5x front-90-deg emphasis
    r_prox = lidar_sector_proximity_16(curr_lidar_256, rear_emphasis=rear_emphasis)

    done = False
    reason = "running"

    if curr_goal_dist <= GOAL_TOLERANCE:
        r_goal = r_goal + 12.0
        done = True
        reason = "goal_reached"
    elif abs(roll) > math.radians(46.0) or abs(pitch) > math.radians(46.0):
        r_tilt = r_tilt - 12.0
        done = True
        reason = "rollover"
    elif step_idx >= max_steps or stuck_timeout:
        r_goal = r_goal - float(timeout_penalty)
        done = True
        reason = "timeout"

    reward_vec = np.concatenate([r_goal, r_tilt, r_prox], axis=0).astype(np.float32)
    r_prox_agg = float(0.5 * r_prox.mean() + 0.5 * r_prox.min())
    scalar_summary = float(1.0 * r_goal.mean() + 0.35 * r_tilt.mean() + 0.50 * r_prox_agg)

    info = {
        "reason": reason,
        "terminal": reason in ("goal_reached", "rollover"),
        "goal_dist": float(curr_goal_dist),
        "geo_dist": float(d_curr),
        "delta_progress": float(d_prev - d_curr),
        "is_stalled": bool(is_stalled),
        "scalar_reward": scalar_summary,
        "r_goal_mean": float(r_goal.mean()),
        "r_tilt_mean": float(r_tilt.mean()),
        "r_prox_mean": float(r_prox.mean()),
    }
    return reward_vec, done, info
