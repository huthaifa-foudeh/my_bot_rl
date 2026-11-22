"""
Phase 6: Heuristic Ackermann Teacher Policy for Replay Buffer Warm-Start & Behavior Cloning.
Maps (lidar_256, goal_xy) to a smooth 20-D receding-horizon trajectory u_t in R^20
(10 pairs of (motor, steer_delta) spaced by 0.1s).
"""

import math
import numpy as np

from .reward import MAX_STEER_RAD


def compute_teacher_trajectory_20d(lidar_256: np.ndarray, goal_xy: np.ndarray) -> np.ndarray:
    """
    Given 256 LiDAR ranges over [-pi, pi) and relative goal displacement g_t = (gx, gy)
    in the robot's body frame, compute a 10-step (1.0s) Ackermann (motor, steer) trajectory.
    """
    n = len(lidar_256)
    angles = np.linspace(-math.pi, math.pi * (255.0 / 256.0), n)
    clean_r = np.where(np.isfinite(lidar_256) & (lidar_256 >= 0.05), lidar_256, 12.0)

    dist_goal = float(math.hypot(goal_xy[0], goal_xy[1]))
    goal_ang = float(math.atan2(goal_xy[1], goal_xy[0]))

    # C-space polar inflation (radius 0.40m)
    safe = np.clip(clean_r, 0.12, 8.0).copy()
    angle_inc = 2.0 * math.pi / n
    for idx in np.where(clean_r < 2.8)[0]:
        r = float(clean_r[idx])
        half_ang = math.asin(min(1.0, 0.40 / max(r, 0.05)))
        k = max(1, int(math.ceil(half_ang / angle_inc)))
        eff = max(0.0, r - 0.05)
        for off in range(-k, k + 1):
            j = (idx + off) % n
            if eff < safe[j]:
                safe[j] = eff

    front_mask = np.abs(angles) < 0.78
    rear_mask = np.abs(angles) > 2.35
    left_mask = (angles > 0.35) & (angles < 1.90)
    right_mask = (angles < -0.35) & (angles > -1.90)

    min_front = float(np.min(clean_r[front_mask]))
    min_rear = float(np.min(clean_r[rear_mask]))
    mean_left = float(np.mean(clean_r[left_mask]))
    mean_right = float(np.mean(clean_r[right_mask]))

    # 3-point reverse turn if obstacle is too close ahead
    if min_front < 0.42 and min_rear > 0.36:
        m0 = -0.55
        d0 = MAX_STEER_RAD if mean_left >= mean_right else -MAX_STEER_RAD
        pairs = []
        for step in range(10):
            decay = max(0.4, 1.0 - 0.05 * step)
            pairs.extend([m0 * decay, d0 * decay])
        return np.asarray(pairs, dtype=np.float32)

    lookahead = min(1.65, max(0.55, dist_goal - 0.10))
    cand_idx = np.where(np.abs(angles) <= 1.90)[0]
    cand_a = angles[cand_idx]
    cand_s = safe[cand_idx]

    clear = np.where(cand_s >= lookahead)[0]
    if len(clear) > 0:
        a_sub = cand_a[clear]
        s_sub = cand_s[clear]
        err = np.abs((a_sub - goal_ang + math.pi) % (2.0 * math.pi) - math.pi)
        costs = err - 0.12 * np.minimum(s_sub, 3.0)
        steer_target = float(a_sub[int(np.argmin(costs))])
    else:
        scores = cand_s - 0.55 * np.abs((cand_a - goal_ang + math.pi) % (2.0 * math.pi) - math.pi)
        steer_target = float(cand_a[int(np.argmax(scores))])

    delta0 = max(-MAX_STEER_RAD, min(MAX_STEER_RAD, 0.85 * steer_target))
    clearance_scale = max(0.45, min(1.0, (min_front - 0.40) / 0.85))
    turn_scale = max(0.50, math.cos(min(abs(steer_target), 1.05)))
    m0 = max(0.45, 0.95 * turn_scale * clearance_scale)
    if dist_goal < 0.80:
        m0 = min(m0, max(0.35, 0.85 * dist_goal))

    # Build smooth 10-step receding-horizon rollout over 1.0s
    pairs = []
    for step in range(10):
        # Gradually decay steering angle as the car aligns with the target heading along the arc
        blend = math.exp(-0.14 * step)
        d_step = max(-MAX_STEER_RAD, min(MAX_STEER_RAD, delta0 * blend))
        m_step = min(0.98, m0 * (1.0 + 0.03 * step))
        pairs.extend([m_step, d_step])

    return np.asarray(pairs, dtype=np.float32)
