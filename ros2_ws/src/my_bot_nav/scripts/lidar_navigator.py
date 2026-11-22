#!/usr/bin/env python3
"""
Hard-Coded LiDAR-Only Maze Navigator for 4-Wheel Ackermann Car.

STRICT SENSOR CONSTRAINT:
- Subscribes ONLY to /scan (sensor_msgs/msg/LaserScan) as its sensory input.
- Does NOT subscribe to /depth_camera, /odom, /imu, /tf, or any ground-truth pose topic.
- Only listens to /course/episode_id (Int32) for episode start/reset notifications.

Algorithm (100% hard-coded, LiDAR-only):
1. Pure LiDAR Localization: 2D Trimmed Scan-to-Scan ICP + Outer-Wall Gauss-Newton alignment.
2. Online LiDAR Occupancy Grid (100x60 @ 0.10m): maps maze walls exclusively from /scan
   within r <= 1.35m (mathematically immune to floor hits on <= 10 deg slopes/bumps).
3. Optimistic A* Replanner: plans centered corridor paths from current LiDAR pose to Point B;
   automatically replans out of dead-ends as soon as LiDAR discovers blocking walls.
4. Ackermann Car Controller: Pure-Pursuit path tracking with front-wheel steering limits
   and automatic 3-point reverse turns when reversing out of dead-ends or tight corners.
"""

import heapq
import math
import time

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from geometry_msgs.msg import Twist
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Int32


START_X, START_Y, START_THETA = -4.0, 0.0, 0.0
GOAL_X, GOAL_Y = 4.0, 0.0

WALL_X_MIN, WALL_X_MAX = -5.0, 5.0
WALL_Y_MIN, WALL_Y_MAX = -3.0, 3.0

# Occupancy grid parameters (10m x 6m @ 0.10m -> 100 x 60 cells)
GRID_RES = 0.10
GRID_W = int(round((WALL_X_MAX - WALL_X_MIN) / GRID_RES))  # 100
GRID_H = int(round((WALL_Y_MAX - WALL_Y_MIN) / GRID_RES))  # 60

# Ackermann car parameters
WHEEL_BASE = 0.28
MAX_STEER_ANGLE = 0.62
MAX_LINEAR_SPEED = 0.56
MIN_TURN_SPEED = 0.28
REVERSE_SPEED = -0.34
REVERSE_TRIGGER_DIST = 0.42
REVERSE_CLEAR_DIST = 0.70

# Max range for wall mapping (at <= 8.5 deg slope and 0.215m lidar height,
# r <= 1.35m guarantees rays never hit the floor on down-slopes)
MAP_MAX_RANGE = 1.35


def normalize_angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def world_to_grid(x: float, y: float):
    gx = int(math.floor((x - WALL_X_MIN) / GRID_RES))
    gy = int(math.floor((y - WALL_Y_MIN) / GRID_RES))
    return max(0, min(GRID_W - 1, gx)), max(0, min(GRID_H - 1, gy))


def grid_to_world(gx: int, gy: int):
    x = WALL_X_MIN + (gx + 0.5) * GRID_RES
    y = WALL_Y_MIN + (gy + 0.5) * GRID_RES
    return x, y


def icp_2d(curr_pts: np.ndarray, prev_pts: np.ndarray, max_iter: int = 6, max_corr: float = 0.28):
    if len(curr_pts) < 25 or len(prev_pts) < 25:
        return 0.0, 0.0, 0.0

    src = curr_pts[::2] if len(curr_pts) > 180 else curr_pts
    dst = prev_pts[::2] if len(prev_pts) > 180 else prev_pts

    tx, ty, th = 0.0, 0.0, 0.0
    max_corr_sq = max_corr * max_corr

    for _ in range(max_iter):
        c, s = math.cos(th), math.sin(th)
        rot = np.array([[c, -s], [s, c]])
        transformed = src @ rot.T + np.array([tx, ty])

        diff = transformed[:, None, :] - dst[None, :, :]
        dist_sq = np.einsum("ijk,ijk->ij", diff, diff)
        nn_idx = np.argmin(dist_sq, axis=1)
        min_d_sq = dist_sq[np.arange(len(src)), nn_idx]

        mask = min_d_sq < max_corr_sq
        if np.count_nonzero(mask) < 20:
            break

        p = transformed[mask]
        q = dst[nn_idx[mask]]

        p_mean = p.mean(axis=0)
        q_mean = q.mean(axis=0)
        p_c = p - p_mean
        q_c = q - q_mean

        h00 = np.dot(p_c[:, 0], q_c[:, 0]) + np.dot(p_c[:, 1], q_c[:, 1])
        h01 = np.dot(p_c[:, 0], q_c[:, 1]) - np.dot(p_c[:, 1], q_c[:, 0])
        dth = math.atan2(h01, h00)

        cd, sd = math.cos(dth), math.sin(dth)
        r_inc = np.array([[cd, -sd], [sd, cd]])
        t_inc = q_mean - (r_inc @ p_mean)

        tx_new = cd * tx - sd * ty + t_inc[0]
        ty_new = sd * tx + cd * ty + t_inc[1]
        tx, ty = float(tx_new), float(ty_new)
        th = normalize_angle(th + dth)

        if abs(t_inc[0]) < 1e-4 and abs(t_inc[1]) < 1e-4 and abs(dth) < 1e-4:
            break

    tx = max(-0.12, min(0.12, tx))
    ty = max(-0.12, min(0.12, ty))
    th = max(-0.22, min(0.22, th))
    return tx, ty, th


def wall_align_pose(pts_local: np.ndarray, x: float, y: float, theta: float):
    if len(pts_local) < 20:
        return x, y, theta

    band = 0.24
    corner_band = 0.35

    for _ in range(3):
        c, s = math.cos(theta), math.sin(theta)
        wx = x + c * pts_local[:, 0] - s * pts_local[:, 1]
        wy = y + s * pts_local[:, 0] + c * pts_local[:, 1]

        d_west = np.abs(wx - WALL_X_MIN)
        d_east = np.abs(wx - WALL_X_MAX)
        d_south = np.abs(wy - WALL_Y_MIN)
        d_north = np.abs(wy - WALL_Y_MAX)

        near_x = np.minimum(d_west, d_east) < corner_band
        near_y = np.minimum(d_south, d_north) < corner_band

        m_west = (d_west < band) & (~near_y)
        m_east = (d_east < band) & (~near_y)
        m_south = (d_south < band) & (~near_x)
        m_north = (d_north < band) & (~near_x)

        rows_j = []
        rows_e = []

        for mask, wall_val, is_x in [
            (m_west, WALL_X_MIN, True),
            (m_east, WALL_X_MAX, True),
            (m_south, WALL_Y_MIN, False),
            (m_north, WALL_Y_MAX, False),
        ]:
            cnt = int(np.count_nonzero(mask))
            if cnt == 0:
                continue
            j_block = np.zeros((cnt, 3), dtype=np.float64)
            if is_x:
                j_block[:, 0] = 1.0
                j_block[:, 2] = -(wy[mask] - y)
                e_block = wx[mask] - wall_val
            else:
                j_block[:, 1] = 1.0
                j_block[:, 2] = +(wx[mask] - x)
                e_block = wy[mask] - wall_val
            rows_j.append(j_block)
            rows_e.append(e_block)

        if not rows_j:
            break

        J = np.vstack(rows_j)
        e = np.concatenate(rows_e)
        if len(e) < 15:
            break

        H = J.T @ J + np.diag([0.12, 0.12, 0.12])
        g = J.T @ e
        try:
            delta = -np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break

        dx = float(max(-0.06, min(0.06, delta[0])))
        dy = float(max(-0.06, min(0.06, delta[1])))
        dth = float(max(-0.06, min(0.06, delta[2])))

        x += dx
        y += dy
        theta = normalize_angle(theta + dth)

        if abs(dx) < 1e-4 and abs(dy) < 1e-4 and abs(dth) < 1e-4:
            break

    x = max(WALL_X_MIN + 0.15, min(WALL_X_MAX - 0.15, x))
    y = max(WALL_Y_MIN + 0.15, min(WALL_Y_MAX - 0.15, y))
    return x, y, theta


def dilate_grid(occ: np.ndarray, radius: int) -> np.ndarray:
    """Fast pure-NumPy 2D binary dilation with circular radius (in grid cells)."""
    h, w = occ.shape
    out = np.zeros_like(occ, dtype=bool)
    r2 = radius * radius
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dx * dx + dy * dy > r2:
                continue
            y0_dst = max(0, dy)
            y1_dst = min(h, h + dy)
            x0_dst = max(0, dx)
            x1_dst = min(w, w + dx)
            out[y0_dst:y1_dst, x0_dst:x1_dst] |= occ[y0_dst - dy:y1_dst - dy, x0_dst - dx:x1_dst - dx]
    return out


def astar_plan(blocked: np.ndarray, soft_cost: np.ndarray, start_rc, goal_rc):
    """Fast 8-connected A* on 100x60 grid with soft wall-clearance cost to stay centered in corridors."""
    sx, sy = start_rc
    gx, gy = goal_rc
    w, h = blocked.shape

    # Ensure start & goal cells themselves are traversable
    local_blocked = blocked.copy()
    for dx in range(-2, 3):
        for dy in range(-2, 3):
            nx, ny = sx + dx, sy + dy
            if 0 <= nx < w and 0 <= ny < h and dx * dx + dy * dy <= 4:
                local_blocked[nx, ny] = False
    local_blocked[gx, gy] = False

    pq = [(math.hypot(gx - sx, gy - sy), 0.0, sx, sy)]
    g_score = {(sx, sy): 0.0}
    came_from = {}
    neighbors = [
        (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
        (-1, -1, 1.414), (-1, 1, 1.414), (1, -1, 1.414), (1, 1, 1.414),
    ]

    while pq:
        _, g, cx, cy = heapq.heappop(pq)
        if g > g_score.get((cx, cy), 1e9) + 1e-6:
            continue
        if abs(cx - gx) <= 1 and abs(cy - gy) <= 1:
            path = [(cx, cy)]
            cur = (cx, cy)
            while cur in came_from:
                cur = came_from[cur]
                path.append(cur)
            path.reverse()
            return path

        for dx, dy, step_cost in neighbors:
            nx, ny = cx + dx, cy + dy
            if 0 <= nx < w and 0 <= ny < h and not local_blocked[nx, ny]:
                ng = g + step_cost + float(soft_cost[nx, ny])
                if ng < g_score.get((nx, ny), 1e9):
                    g_score[(nx, ny)] = ng
                    came_from[(nx, ny)] = (cx, cy)
                    f = ng + math.hypot(gx - nx, gy - ny)
                    heapq.heappush(pq, (f, ng, nx, ny))
    return []


class LidarNavigator(Node):
    def __init__(self):
        super().__init__("lidar_navigator")

        # ONLY sensor subscription: /scan
        self.scan_sub = self.create_subscription(LaserScan, "/scan", self.scan_callback, 10)
        self.ep_sub = self.create_subscription(Int32, "/course/episode_id", self.episode_callback, 10)
        self.cmd_pub = self.create_publisher(Twist, "/cmd_vel", 10)

        self.current_episode = 0
        self.active = False
        self.logged_first_scan = False

        self.x = START_X
        self.y = START_Y
        self.theta = START_THETA
        self.prev_pts = None

        self.occ_counts = np.zeros((GRID_W, GRID_H), dtype=np.int16)
        self.path_world = []
        self.last_plan_time = 0.0
        self.reverse_until = 0.0
        self.reverse_yaw_dir = 1.0
        self.last_move_x = START_X
        self.last_move_y = START_Y
        self.last_move_time = time.time()
        self.last_log_time = 0.0
        self.reset_map()

        self.get_logger().info("Ackermann LiDAR-Only Maze Navigator ready (subscribing ONLY to /scan).")

    def reset_map(self):
        self.occ_counts.fill(0)
        # Mark outer arena walls (2 cells thick around boundary)
        self.occ_counts[0:2, :] = 10
        self.occ_counts[GRID_W - 2:GRID_W, :] = 10
        self.occ_counts[:, 0:2] = 10
        self.occ_counts[:, GRID_H - 2:GRID_H] = 10

    def episode_callback(self, msg: Int32):
        ep = msg.data
        if ep == 0:
            if self.active:
                self.active = False
                self.publish_cmd(0.0, 0.0)
            return

        if ep != self.current_episode:
            self.current_episode = ep
            self.reset_state()
            self.active = True
            self.get_logger().info(f"Navigator activated for Maze Episode #{ep} from Point A ({START_X}, {START_Y})")

    def reset_state(self):
        self.x = START_X
        self.y = START_Y
        self.theta = START_THETA
        self.prev_pts = None
        self.path_world = []
        self.last_plan_time = 0.0
        self.reverse_until = 0.0
        self.last_move_x = START_X
        self.last_move_y = START_Y
        self.last_move_time = time.time()
        self.logged_first_scan = False
        self.reset_map()

    def publish_cmd(self, linear: float, angular: float):
        if not rclpy.ok():
            return
        cmd = Twist()
        cmd.linear.x = float(linear)
        cmd.angular.z = float(angular)
        self.cmd_pub.publish(cmd)

    def ackermann_yaw_rate(self, v: float, desired_heading_err: float) -> float:
        w_max = abs(v) * math.tan(MAX_STEER_ANGLE) / WHEEL_BASE
        w_des = 2.4 * desired_heading_err
        return max(-w_max, min(w_max, w_des))

    def update_occupancy_map(self, ranges: np.ndarray, angles: np.ndarray):
        """Update online 2D occupancy grid EXCLUSIVELY from /scan with both hit-marking
        and free-space ray-clearing so transient slope/bump pitches never leave phantom walls."""
        world_angles = angles + self.theta
        cos_a = np.cos(world_angles)
        sin_a = np.sin(world_angles)

        # 1. Carve free space along every ray (every 0.12m from 0.20m up to min(r - 0.18, 1.80))
        clear_max = np.minimum(ranges - 0.18, 1.80)
        for step_r in (0.25, 0.40, 0.55, 0.70, 0.85, 1.00, 1.15, 1.30, 1.45, 1.60, 1.75):
            cmask = clear_max >= step_r
            if not np.any(cmask):
                continue
            cx = np.floor((self.x + step_r * cos_a[cmask] - WALL_X_MIN) / GRID_RES).astype(np.int32)
            cy = np.floor((self.y + step_r * sin_a[cmask] - WALL_Y_MIN) / GRID_RES).astype(np.int32)
            ib = (cx >= 2) & (cx < GRID_W - 2) & (cy >= 2) & (cy < GRID_H - 2)
            self.occ_counts[cx[ib], cy[ib]] = np.maximum(0, self.occ_counts[cx[ib], cy[ib]] - 1)

        # 2. Mark occupied cells for hits within MAP_MAX_RANGE
        mask = (ranges > 0.18) & (ranges <= MAP_MAX_RANGE)
        if not np.any(mask):
            return
        r = ranges[mask]
        wx = self.x + r * cos_a[mask]
        wy = self.y + r * sin_a[mask]

        gx = np.floor((wx - WALL_X_MIN) / GRID_RES).astype(np.int32)
        gy = np.floor((wy - WALL_Y_MIN) / GRID_RES).astype(np.int32)
        in_bounds = (gx >= 2) & (gx < GRID_W - 2) & (gy >= 2) & (gy < GRID_H - 2)
        gx = gx[in_bounds]
        gy = gy[in_bounds]

        np.add.at(self.occ_counts, (gx, gy), 2)
        np.clip(self.occ_counts, 0, 12, out=self.occ_counts)

    def replan(self):
        occ = self.occ_counts >= 3
        hard_blocked = dilate_grid(occ, radius=3)  # 0.30m hard safety inflation
        near_wall = dilate_grid(occ, radius=6)     # 0.60m soft corridor-centering halo
        soft_cost = np.where(near_wall & (~hard_blocked), 1.8, 0.0)

        start_rc = world_to_grid(self.x, self.y)
        goal_rc = world_to_grid(GOAL_X, GOAL_Y)
        path_cells = astar_plan(hard_blocked, soft_cost, start_rc, goal_rc)
        if path_cells:
            self.path_world = [grid_to_world(cx, cy) for cx, cy in path_cells]
        else:
            # If map got overly tight, try with slightly smaller inflation (0.20m)
            soft_blocked = dilate_grid(occ, radius=2)
            path_cells = astar_plan(soft_blocked, soft_cost, start_rc, goal_rc)
            if path_cells:
                self.path_world = [grid_to_world(cx, cy) for cx, cy in path_cells]

    def get_lookahead_point(self, lookahead_dist: float = 0.85):
        if not self.path_world:
            return GOAL_X, GOAL_Y
        for px, py in self.path_world:
            if math.hypot(px - self.x, py - self.y) >= lookahead_dist:
                return px, py
        return self.path_world[-1]

    def scan_callback(self, msg: LaserScan):
        if not self.active:
            return

        raw = np.asarray(msg.ranges, dtype=np.float64)
        n = len(raw)
        if n == 0:
            return

        angles = msg.angle_min + np.arange(n, dtype=np.float64) * msg.angle_increment
        angles = (angles + math.pi) % (2.0 * math.pi) - math.pi

        finite_mask = np.isfinite(raw) & (raw >= msg.range_min) & (raw <= msg.range_max)
        clean_ranges = np.where(finite_mask, raw, msg.range_max)

        hit_mask = finite_mask & (raw > 0.16) & (raw < msg.range_max - 0.5)
        if not self.logged_first_scan:
            self.logged_first_scan = True
            hit_cnt = int(np.count_nonzero(hit_mask))
            self.get_logger().info(
                f"Maze Ep #{self.current_episode} initial /scan verified: {hit_cnt}/{n} valid rays, "
                f"range min={float(np.min(clean_ranges)):.2f}m median={float(np.median(clean_ranges)):.2f}m"
            )

        pts_local = np.column_stack([
            raw[hit_mask] * np.cos(angles[hit_mask]),
            raw[hit_mask] * np.sin(angles[hit_mask]),
        ])

        # 1. Pure LiDAR pose estimation (ICP + outer-wall alignment)
        if self.prev_pts is not None:
            tx, ty, dth = icp_2d(pts_local, self.prev_pts)
            c, s = math.cos(self.theta), math.sin(self.theta)
            self.x += c * tx - s * ty
            self.y += s * tx + c * ty
            self.theta = normalize_angle(self.theta + dth)

        self.x, self.y, self.theta = wall_align_pose(pts_local, self.x, self.y, self.theta)
        self.prev_pts = pts_local

        # 2. Update LiDAR-only occupancy grid & replan A* path
        self.update_occupancy_map(clean_ranges, angles)
        now = time.time()
        if now - self.last_plan_time >= 0.25 or not self.path_world:
            self.last_plan_time = now
            self.replan()

        dist_to_goal = math.hypot(GOAL_X - self.x, GOAL_Y - self.y)
        if dist_to_goal < 0.24:
            self.publish_cmd(0.0, 0.0)
            return

        # 3. Compute steering target from A* lookahead waypoint
        tx_w, ty_w = self.get_lookahead_point(lookahead_dist=0.88)
        target_angle = normalize_angle(math.atan2(ty_w - self.y, tx_w - self.x) - self.theta)

        front_mask = np.abs(angles) < 0.72  # +/- 41 deg
        rear_mask = np.abs(angles) > 2.35
        left_mask = (angles > 0.35) & (angles < 1.85)
        right_mask = (angles < -0.35) & (angles > -1.85)

        min_front = float(np.min(clean_ranges[front_mask])) if np.any(front_mask) else 10.0
        min_rear = float(np.min(clean_ranges[rear_mask])) if np.any(rear_mask) else 10.0
        min_left = float(np.min(clean_ranges[left_mask])) if np.any(left_mask) else 10.0
        min_right = float(np.min(clean_ranges[right_mask])) if np.any(right_mask) else 10.0

        # 4. Car-like 3-point reverse maneuver (for tight walls or dead-end U-turns)
        if now < self.reverse_until and min_rear > 0.34:
            if min_front > REVERSE_CLEAR_DIST and abs(target_angle) < 1.05:
                self.reverse_until = 0.0
            else:
                v = REVERSE_SPEED
                w_max = abs(v) * math.tan(MAX_STEER_ANGLE) / WHEEL_BASE
                self.publish_cmd(v, self.reverse_yaw_dir * w_max)
                return

        if (min_front < REVERSE_TRIGGER_DIST or (abs(target_angle) > 1.85 and min_front < 0.78)) and min_rear > 0.36:
            # Swing nose toward the desired path direction (or more open side)
            if abs(target_angle) > 0.45:
                self.reverse_yaw_dir = 1.0 if target_angle > 0.0 else -1.0
            else:
                self.reverse_yaw_dir = 1.0 if min_left >= min_right else -1.0
            self.reverse_until = now + 1.35
            v = REVERSE_SPEED
            w_max = abs(v) * math.tan(MAX_STEER_ANGLE) / WHEEL_BASE
            self.publish_cmd(v, self.reverse_yaw_dir * w_max)
            return

        # Stuck-recovery: if car hasn't moved 0.15m in 3.5s, reverse & swing nose
        if math.hypot(self.x - self.last_move_x, self.y - self.last_move_y) > 0.15:
            self.last_move_x, self.last_move_y = self.x, self.y
            self.last_move_time = now
        elif now - self.last_move_time > 3.5 and min_rear > 0.30:
            self.last_move_time = now
            self.reverse_yaw_dir = 1.0 if min_left >= min_right else -1.0
            self.reverse_until = now + 1.25
            v = REVERSE_SPEED
            w_max = abs(v) * math.tan(MAX_STEER_ANGLE) / WHEEL_BASE
            self.publish_cmd(v, self.reverse_yaw_dir * w_max)
            return

        # 5. Local wall-repulsion nudge so car stays safely centered around corners/pillars
        steer = target_angle
        if min_left < 0.44:
            steer -= 0.75 * (0.44 - min_left) / 0.44
        if min_right < 0.44:
            steer += 0.75 * (0.44 - min_right) / 0.44
        steer = normalize_angle(steer)

        # 6. Ackermann forward velocity & yaw rate
        clearance_scale = max(0.50, min(1.0, (min_front - REVERSE_TRIGGER_DIST) / 0.80))
        turn_scale = max(0.50, math.cos(min(abs(steer), 1.1)))
        v = max(MIN_TURN_SPEED, MAX_LINEAR_SPEED * turn_scale * clearance_scale)
        if dist_to_goal < 0.75:
            v = min(v, max(0.24, 0.55 * dist_to_goal))

        w = self.ackermann_yaw_rate(v, steer)
        self.publish_cmd(v, w)

        if now - self.last_log_time >= 2.0:
            self.last_log_time = now
            self.get_logger().info(
                f"[Maze Ep {self.current_episode}] LiDAR pose=({self.x:+.2f}, {self.y:+.2f}, {math.degrees(self.theta):+.0f}deg) "
                f"wp=({tx_w:+.1f},{ty_w:+.1f}) goal_dist={dist_to_goal:.2f}m min_front={min_front:.2f}m cmd=(v={v:.2f}, w={w:+.2f})"
            )


def main(args=None):
    rclpy.init(args=args)
    node = LidarNavigator()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.publish_cmd(0.0, 0.0)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
