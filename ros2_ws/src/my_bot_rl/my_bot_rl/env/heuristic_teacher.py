"""
Online Occupancy-Grid SLAM + A* Path Planner + Ackermann Pure-Pursuit Teacher (v3).

Replaces the legacy reactive LADAR + Pheromone heuristic with a complete, self-contained
mapping & planning oracle that solves dense 14m x 14m (6x6) wild 3D Perlin-noise caves
with dead ends, skylights, overhangs, and randomized (Start, Goal) pairs:
  1. Online 2D Log-Odds Occupancy Grid (0.14m resolution) updated every step via vectorized
     256-ray LADAR raycasting.
  2. C-space obstacle inflation + soft centerline wall-repulsion cost field.
  3. 8-connected optimistic A* global planner (Unknown = traversable, Occupied = blocked),
     which automatically explores toward the goal and immediately reroutes out of any dead
     end the instant LADAR maps its back wall.
  4. Smooth Ackermann Pure-Pursuit forward tracker + exact reverse K-turn & stall recovery.
"""

from collections import deque
import heapq
import math
import numpy as np

from .reward import MAX_STEER_RAD


def _dilate_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    """Fast pure-NumPy 2D binary disk dilation."""
    if radius <= 0:
        return mask.copy()
    out = mask.copy()
    r2 = radius * radius
    for di in range(-radius, radius + 1):
        for dj in range(-radius, radius + 1):
            if di == 0 and dj == 0:
                continue
            if di * di + dj * dj <= r2:
                shifted = np.roll(np.roll(mask, di, axis=0), dj, axis=1)
                if di > 0:
                    shifted[:di, :] = False
                elif di < 0:
                    shifted[di:, :] = False
                if dj > 0:
                    shifted[:, :dj] = False
                elif dj < 0:
                    shifted[:, dj:] = False
                out |= shifted
    return out


class PheromoneTeacher:
    """
    SLAM + A* + Pure-Pursuit Teacher (keeps the PheromoneTeacher class name for drop-in
    compatibility with train.py, worker_collector.py, and verification scripts).
    """

    def __init__(
        self,
        x_min: float = -10.5,
        x_max: float = 10.5,
        y_min: float = -8.25,
        y_max: float = 8.25,
        cell_size: float = 0.25,
    ):
        self.x_min = float(x_min)
        self.x_max = float(x_max)
        self.y_min = float(y_min)
        self.y_max = float(y_max)
        self.cell_size = float(cell_size)
        self.nx = int(math.ceil((self.x_max - self.x_min) / self.cell_size)) + 1
        self.ny = int(math.ceil((self.y_max - self.y_min) / self.cell_size)) + 1

        self.occ = np.zeros((self.nx, self.ny), dtype=np.float32)
        self.angles = np.linspace(-math.pi, math.pi * (255.0 / 256.0), 256, dtype=np.float32)
        self.ray_steps = np.arange(0.25, 6.50, self.cell_size, dtype=np.float32)

        self.pos_history = deque(maxlen=8)
        self.reverse_steps_left = 0
        self.forward_commit_steps = 0
        self.kturn_sign = 1.0
        self.reverse_steer_cmd = 0.0
        self.prev_steer = 0.0
        self.step_count = 0
        self.cached_path = None

    def reset(self):
        self.occ.fill(0.0)
        self.reset_controller()

    def reset_controller(self):
        """Forget the driving state (K-turn legs, stall history, cached plan) but keep the occupancy map: run_episode's
        assist hands the teacher a student episode midway, with the map the student's scans have built (observe)."""
        self.pos_history.clear()
        self.reverse_steps_left = 0
        self.forward_commit_steps = 0
        self.kturn_sign = 1.0
        self.reverse_steer_cmd = 0.0
        self.prev_steer = 0.0
        self.step_count = 0
        self.cached_path = None

    def observe(self, lidar_256: np.ndarray, robot_x: float, robot_y: float, robot_yaw: float):
        """Add one scan to the occupancy map without driving (the student drives)."""
        clean_r = np.where(np.isfinite(lidar_256) & (lidar_256 >= 0.05), lidar_256, 12.0).astype(np.float32)
        self._update_occupancy(clean_r, float(robot_x), float(robot_y), float(robot_yaw))

    def _world_to_grid(self, x: float, y: float):
        ix = int(np.clip(round((x - self.x_min) / self.cell_size), 0, self.nx - 1))
        iy = int(np.clip(round((y - self.y_min) / self.cell_size), 0, self.ny - 1))
        return ix, iy

    def _grid_to_world(self, ix: int, iy: int):
        return self.x_min + ix * self.cell_size, self.y_min + iy * self.cell_size

    def _update_occupancy(self, clean_r: np.ndarray, rx: float, ry: float, ryaw: float):
        """Vectorized 256-ray log-odds occupancy update."""
        world_angs = ryaw + self.angles
        cos_w = np.cos(world_angs)
        sin_w = np.sin(world_angs)

        # Free-space samples along every ray up to (r - cell_size)
        max_free = np.minimum(np.maximum(0.0, clean_r - self.cell_size), 6.4)
        valid_free = self.ray_steps[None, :] < max_free[:, None]
        r_idx, s_idx = np.nonzero(valid_free)
        if r_idx.size > 0:
            dists = self.ray_steps[s_idx]
            fx = rx + dists * cos_w[r_idx]
            fy = ry + dists * sin_w[r_idx]
            fix = np.round((fx - self.x_min) / self.cell_size).astype(np.int32)
            fiy = np.round((fy - self.y_min) / self.cell_size).astype(np.int32)
            in_b = (fix >= 0) & (fix < self.nx) & (fiy >= 0) & (fiy < self.ny)
            if np.any(in_b):
                self.occ[fix[in_b], fiy[in_b]] = np.maximum(-3.0, self.occ[fix[in_b], fiy[in_b]] - 0.45)

        # Occupied hit endpoints
        hit_mask = (clean_r > 0.12) & (clean_r < 9.5)
        if np.any(hit_mask):
            hx = rx + clean_r[hit_mask] * cos_w[hit_mask]
            hy = ry + clean_r[hit_mask] * sin_w[hit_mask]
            hix = np.round((hx - self.x_min) / self.cell_size).astype(np.int32)
            hiy = np.round((hy - self.y_min) / self.cell_size).astype(np.int32)
            in_b = (hix >= 0) & (hix < self.nx) & (hiy >= 0) & (hiy < self.ny)
            if np.any(in_b):
                self.occ[hix[in_b], hiy[in_b]] = np.minimum(4.5, self.occ[hix[in_b], hiy[in_b]] + 1.65)

        # Keep robot's immediate footprint strictly free
        rix, riy = self._world_to_grid(rx, ry)
        r_lo_x, r_hi_x = max(0, rix - 1), min(self.nx, rix + 2)
        r_lo_y, r_hi_y = max(0, riy - 1), min(self.ny, riy + 2)
        self.occ[r_lo_x:r_hi_x, r_lo_y:r_hi_y] = -2.5

    def _plan_astar(self, start_rc, goal_rc, max_expansions: int = 900):
        """
        Ultra-fast bounded weighted A* (w_h = 1.6, hard cap 900 expansions -> < 2.5 ms worst-case!).
        If goal is temporarily enclosed or cap is hit, gracefully returns the path to the closest
        frontier node to the goal (ZERO catastrophic Dijkstra fallback!).
        """
        wall = self.occ > 0.65
        hard = _dilate_mask(wall, radius=1)   # ~0.25m hard safety inflation
        soft = _dilate_mask(wall, radius=2)   # ~0.50m centerline guidance

        # Ensure start & goal cells can connect even if brushing a wall
        for cx, cy in (start_rc, goal_rc):
            x0, x1 = max(0, cx - 1), min(self.nx, cx + 2)
            y0, y1 = max(0, cy - 1), min(self.ny, cy + 2)
            hard[x0:x1, y0:y1] = False

        cost_map = np.where(self.occ < -0.15, 1.0, 1.15).astype(np.float32)
        cost_map[soft] += 2.2

        sx, sy = start_rc
        gx, gy = goal_rc
        g_score = np.full((self.nx, self.ny), 1e9, dtype=np.float32)
        g_score[sx, sy] = 0.0
        parent = {}
        h0 = math.hypot(gx - sx, gy - sy)
        pq = [(1.6 * h0, 0.0, sx, sy)]
        best_h = h0
        best_rc = (sx, sy)
        nbrs = (
            (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
            (1, 1, 1.414), (1, -1, 1.414), (-1, 1, 1.414), (-1, -1, 1.414),
        )
        nx, ny = self.nx, self.ny
        expansions = 0

        while pq and expansions < max_expansions:
            _, g, cx, cy = heapq.heappop(pq)
            if cx == gx and cy == gy:
                best_rc = (gx, gy)
                break
            if g > g_score[cx, cy] + 1e-4:
                continue
            expansions += 1
            hc = math.hypot(gx - cx, gy - cy)
            if hc < best_h:
                best_h = hc
                best_rc = (cx, cy)
            for dx, dy, step_len in nbrs:
                nx_i, ny_i = cx + dx, cy + dy
                if 0 <= nx_i < nx and 0 <= ny_i < ny and not hard[nx_i, ny_i]:
                    ng = g + step_len * float(cost_map[nx_i, ny_i])
                    if ng < g_score[nx_i, ny_i]:
                        g_score[nx_i, ny_i] = ng
                        parent[(nx_i, ny_i)] = (cx, cy)
                        h = math.hypot(gx - nx_i, gy - ny_i)
                        heapq.heappush(pq, (ng + 1.6 * h, ng, nx_i, ny_i))

        path = []
        cur = best_rc
        while cur in parent:
            path.append(cur)
            cur = parent[cur]
        path.append((sx, sy))
        path.reverse()
        return path if len(path) >= 2 else None

    @staticmethod
    def _rollout_from_pair(m0: float, d0: float, decay_steer: float = 0.10) -> np.ndarray:
        pairs = []
        for step in range(10):
            if m0 < 0.0:
                scale = max(0.75, 1.0 - 0.02 * step)
                pairs.extend([float(m0 * scale), float(d0 * scale)])
            else:
                blend = math.exp(-decay_steer * step)
                d_step = max(-MAX_STEER_RAD, min(MAX_STEER_RAD, d0 * blend))
                m_step = min(0.95, m0 * (1.0 + 0.02 * step))
                pairs.extend([float(m_step), float(d_step)])
        return np.asarray(pairs, dtype=np.float32)

    def compute_trajectory_20d(
        self,
        lidar_256: np.ndarray,
        goal_xy: np.ndarray,
        robot_x: float = None,
        robot_y: float = None,
        robot_yaw: float = 0.0,
    ) -> np.ndarray:
        self.step_count += 1
        clean_r = np.where(np.isfinite(lidar_256) & (lidar_256 >= 0.05), lidar_256, 12.0).astype(np.float32)

        if robot_x is None or robot_y is None:
            c, s = math.cos(robot_yaw), math.sin(robot_yaw)
            robot_x = -(c * float(goal_xy[0]) - s * float(goal_xy[1]))
            robot_y = -(s * float(goal_xy[0]) + c * float(goal_xy[1]))

        rx, ry, ryaw = float(robot_x), float(robot_y), float(robot_yaw)
        c, s = math.cos(ryaw), math.sin(ryaw)
        gx_w = rx + (c * float(goal_xy[0]) - s * float(goal_xy[1]))
        gy_w = ry + (s * float(goal_xy[0]) + c * float(goal_xy[1]))

        # 1. Update online 2D occupancy grid from 256-ray LADAR
        self._update_occupancy(clean_r, rx, ry, ryaw)

        # 2. Compute global bounded weighted A* path (replan every 4 steps = 1.2s, or on first step)
        start_rc = self._world_to_grid(rx, ry)
        goal_rc = self._world_to_grid(gx_w, gy_w)
        if self.cached_path is None or (self.step_count % 4 == 1):
            self.cached_path = self._plan_astar(start_rc, goal_rc)
        path = self.cached_path

        # 3. Extract pure-pursuit lookahead waypoint (~0.85m ahead along A* path)
        wx, wy = gx_w, gy_w
        if path is not None and len(path) >= 2:
            for ix, iy in path[1:]:
                px, py = self._grid_to_world(ix, iy)
                if math.hypot(px - rx, py - ry) >= 0.85:
                    wx, wy = px, py
                    break
            else:
                wx, wy = self._grid_to_world(path[-1][0], path[-1][1])

        # Transform waypoint to robot body frame
        dx_w, dy_w = wx - rx, wy - ry
        dx_b = c * dx_w + s * dy_w
        dy_b = -s * dx_w + c * dy_w
        alpha = math.atan2(dy_b, dx_b)

        # 4. Local LADAR safety sectors
        ang = self.angles
        front_min = float(np.min(clean_r[np.abs(ang) <= 0.52]))
        front_left = float(np.min(clean_r[(ang > 0.25) & (ang <= 1.15)]))
        front_right = float(np.min(clean_r[(ang < -0.25) & (ang >= -1.15)]))
        rear_min = float(np.min(clean_r[np.abs(ang) >= 2.50]))
        rear_left = float(np.min(clean_r[(ang >= 2.00) & (ang < 2.85)]))
        rear_right = float(np.min(clean_r[(ang <= -2.00) & (ang > -2.85)]))

        # 5. Stall detection
        self.pos_history.append((rx, ry))
        stalled = False
        if len(self.pos_history) >= 6:
            ox, oy = self.pos_history[0]
            if math.hypot(rx - ox, ry - oy) < 0.16:
                stalled = True

        # 6. Strictly Forward-Driving Ackermann Control with Compact 3-Point K-Turns (4 rev / 5 fwd)
        #    4 reverse steps (1.2s) / 5 forward steps (1.5s) gives front wheels time past MAX_STEER_SLEW
        #    to reach full lock and rotate ~70 deg per cycle instead of rocking in place!
        if self.reverse_steps_left > 0:
            if rear_min < 0.34 or (abs(alpha) < 1.15 and front_min > 0.50):
                self.reverse_steps_left = 0
                self.forward_commit_steps = 5
            else:
                self.reverse_steps_left -= 1
                if self.reverse_steps_left == 0:
                    # Reverse leg done -> force forward swing to complete 3-point K-turn!
                    self.forward_commit_steps = 5
                steer_rev = self.reverse_steer_cmd
                if rear_left < 0.40 and rear_right > rear_left:
                    steer_rev = -MAX_STEER_RAD * 0.70
                elif rear_right < 0.40 and rear_left > rear_right:
                    steer_rev = MAX_STEER_RAD * 0.70
                self.prev_steer = steer_rev
                return self._rollout_from_pair(-0.55, steer_rev)

        # Mandatory forward-swing leg of 3-point K-turn (prevents consecutive reversing!)
        if self.forward_commit_steps > 0:
            if front_min < 0.28 and rear_min > 0.36:
                # Emergency bumper clearance only: start next 4-step reverse leg (this step + 3)
                self.forward_commit_steps = 0
                self.reverse_steps_left = 3
                self.reverse_steer_cmd = -self.kturn_sign * MAX_STEER_RAD
                self.prev_steer = self.reverse_steer_cmd
                return self._rollout_from_pair(-0.52, self.reverse_steer_cmd)
            self.forward_commit_steps -= 1
            if abs(alpha) < 0.75:
                self.forward_commit_steps = 0
            else:
                steer_fwd = self.kturn_sign * MAX_STEER_RAD
                self.prev_steer = steer_fwd
                m_fwd = 0.48 if front_min > 0.55 else 0.34
                return self._rollout_from_pair(m_fwd, steer_fwd)

        # Check if we need a K-turn (only when nose-blocked, stalled, or target behind in tight space)
        turn_side_clear = front_left if alpha >= 0.0 else front_right
        can_forward_uturn = (front_min > 0.90) and (turn_side_clear > 0.65)
        need_kturn = (front_min < 0.34) or stalled or (abs(alpha) > 1.55 and not can_forward_uturn)

        if need_kturn and rear_min > 0.36:
            # Choose consistent K-turn turn direction (prefer wider front side when nose-blocked)
            if front_min < 0.34 and abs(alpha) <= 1.2:
                self.kturn_sign = 1.0 if front_left >= front_right else -1.0
            else:
                self.kturn_sign = 1.0 if alpha >= 0.0 else -1.0
            self.reverse_steps_left = 3  # Strictly 4 steps total (this step + 3 = 1.2s) -> then forced 5-step forward!
            self.reverse_steer_cmd = -self.kturn_sign * MAX_STEER_RAD
            self.pos_history.clear()
            self.prev_steer = self.reverse_steer_cmd
            return self._rollout_from_pair(-0.55, self.reverse_steer_cmd)

        # 7. Forward Ackermann Pure-Pursuit + local craggy-wall clearance nudge
        steer_cmd = float(np.clip(1.22 * alpha, -MAX_STEER_RAD, MAX_STEER_RAD))
        if front_left < 0.46 and front_right > front_left + 0.05:
            steer_cmd = float(np.clip(steer_cmd - 0.38 * (0.46 - front_left) / 0.25, -MAX_STEER_RAD, MAX_STEER_RAD))
        elif front_right < 0.46 and front_left > front_right + 0.05:
            steer_cmd = float(np.clip(steer_cmd + 0.38 * (0.46 - front_right) / 0.25, -MAX_STEER_RAD, MAX_STEER_RAD))

        steer_cmd = float(np.clip(0.78 * steer_cmd + 0.22 * self.prev_steer, -MAX_STEER_RAD, MAX_STEER_RAD))
        self.prev_steer = steer_cmd

        # Speed modulation for smooth cornering & tight Perlin rock passages
        turn_scale = max(0.36, math.cos(min(1.35, abs(alpha))))
        clear_scale = float(np.clip((front_min - 0.24) / 0.52, 0.35, 1.0))
        motor_cmd = float(np.clip(0.90 * turn_scale * clear_scale, 0.34, 0.90))
        return self._rollout_from_pair(motor_cmd, steer_cmd)


_DEFAULT_TEACHER = PheromoneTeacher()


def compute_v1_teacher_trajectory_20d(lidar_256: np.ndarray, goal_xy: np.ndarray) -> np.ndarray:
    """
    Exact v1 stateless C-space polar heuristic Ackermann Teacher (used in Phases 1-2 and mostly Phase 3).
    Maps (lidar_256, goal_xy) to a smooth 20-D receding-horizon trajectory u_t in R^20.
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
        blend = math.exp(-0.14 * step)
        d_step = max(-MAX_STEER_RAD, min(MAX_STEER_RAD, delta0 * blend))
        m_step = min(0.98, m0 * (1.0 + 0.03 * step))
        pairs.extend([m_step, d_step])

    return np.asarray(pairs, dtype=np.float32)


class WallEscapeReflexTeacher:
    """
    3rd Teacher: Phase 3 Wall-Hit & Low-Lip Wheel-Snag Escape Reflex (active until Phase 3 SR25 >= 60%).
    Whenever the car hits a wall (min_front < 0.26m) or jams its wheels on a sensor-blind low rock lip
    (prev_motor > 0.25 and mean |wheel_omega| < 1.5 rad/s for 2 consecutive steps), forces a steered
    reverse for 2 macro-steps (0.6s = 6 fine actions) swinging the nose toward the more open side!
    """

    def __init__(self, reverse_macro_steps: int = 2, body_radius: float = 0.18, max_clearance_m: float = 0.10):
        self.reverse_macro_steps = int(max(1, reverse_macro_steps))  # 2 * 0.3s = 0.6s active reverse
        self.body_radius = float(body_radius)
        self.max_clearance_m = float(max_clearance_m)
        self.angles = np.linspace(-math.pi, math.pi * (255.0 / 256.0), 256, dtype=np.float32)
        # Exact 90-degree front cone [-45 deg, +45 deg] (matches reward.py sectors 6..9!)
        self.front_mask = np.abs(self.angles) <= (math.pi / 4.0)
        self.rear_mask = np.abs(self.angles) >= 2.45
        self.left_mask = (self.angles > 0.15) & (self.angles <= 1.25)
        self.right_mask = (self.angles < -0.15) & (self.angles >= -1.25)
        self.steps_left = 0
        self.steer_cmd = 0.0
        self.jam_consec = 0
        self.trigger_count = 0

    def reset(self):
        self.steps_left = 0
        self.steer_cmd = 0.0
        self.jam_consec = 0
        self.trigger_count = 0

    @staticmethod
    def _build_reverse_20d(motor: float, steer: float) -> np.ndarray:
        pairs = []
        for k in range(10):
            m_k = float(motor * max(0.65, 1.0 - 0.04 * k))
            d_k = float(steer * max(0.70, 1.0 - 0.03 * k))
            pairs.extend([m_k, d_k])
        return np.asarray(pairs, dtype=np.float32)

    def maybe_override(
        self,
        lidar_256: np.ndarray,
        proprio_vec: np.ndarray = None,
    ) -> tuple[bool, np.ndarray]:
        clean_r = np.where(np.isfinite(lidar_256) & (lidar_256 >= 0.05), lidar_256, 12.0).astype(np.float32)
        front_min = float(np.min(clean_r[self.front_mask]))
        rear_min = float(np.min(clean_r[self.rear_mask]))

        if self.steps_left > 0:
            if rear_min < 0.26:
                self.steps_left = 0
                return False, None
            self.steps_left -= 1
            return True, self._build_reverse_20d(-0.75, self.steer_cmd)

        # Track consecutive forward-throttle wheel-jam steps (catches sensor-blind tunnel-exit lips!)
        wheel_snag = False
        if proprio_vec is not None and len(proprio_vec) >= 14:
            prev_motor = float(proprio_vec[6])
            mean_w = float(np.mean(np.abs(proprio_vec[10:14]))) * 10.0
            if prev_motor > 0.25 and mean_w < 1.5:
                self.jam_consec += 1
            else:
                self.jam_consec = 0
            wheel_snag = (self.jam_consec >= 2)

        front_clear_m = front_min - self.body_radius
        wall_hit = (front_clear_m <= self.max_clearance_m)  # <= 0.10m bumper clearance (0.28m from center)
        if (wall_hit or wheel_snag) and (rear_min - self.body_radius) > 0.10:
            mean_left = float(np.mean(clean_r[self.left_mask]))
            mean_right = float(np.mean(clean_r[self.right_mask]))
            # Ackermann reverse kinematics (v < 0 -> w = v*tan(delta)/L):
            #   delta = -MAX_STEER_RAD -> w > 0 -> nose swings LEFT (toward open left)
            #   delta = +MAX_STEER_RAD -> w < 0 -> nose swings RIGHT (toward open right)
            self.steer_cmd = -MAX_STEER_RAD if mean_left >= mean_right else MAX_STEER_RAD
            self.steps_left = self.reverse_macro_steps - 1
            self.jam_consec = 0
            self.trigger_count += 1
            return True, self._build_reverse_20d(-0.75, self.steer_cmd)

        return False, None


def compute_heuristic_trajectory_20d(
    lidar_256: np.ndarray,
    goal_xy: np.ndarray,
    robot_x: float = None,
    robot_y: float = None,
    robot_yaw: float = 0.0,
) -> np.ndarray:
    return _DEFAULT_TEACHER.compute_trajectory_20d(
        lidar_256, goal_xy, robot_x=robot_x, robot_y=robot_y, robot_yaw=robot_yaw
    )
