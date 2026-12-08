#!/usr/bin/env python3
"""
Record episodes of a trained policy as MP4 videos (no display needed: Gazebo renders the cameras headless).

Two cameras are added to the simulation: an overview of the whole map (fixed, high, looking down at an angle) and
a chase camera that follows the robot. Each video frame shows both side by side, with the map, the step, the
distance to the goal and, at the end, the result. Use tools/native_maps/record_videos.sh: it starts an isolated
Gazebo (its own ROS_DOMAIN_ID and GZ_PARTITION, so it never touches a training run) and the camera bridge, then
runs this script:

    tools/native_maps/record_videos.sh --source boxmaze --phase 5 --episodes 2 --ckpt ~/rl_ckpt_native/best_actor.pt
    tools/native_maps/record_videos.sh --source real --map willow_garage_b --phase 5

Output: <out-dir>/<map>_p<phase>_<n>.mp4 (H.264 with ffmpeg, else MPEG-4) and <out-dir>/episodes.json.
"""

import argparse
import json
import math
import os
import shutil
import subprocess
import tempfile
import threading
import time

OVERVIEW_TOPIC = "/rec/overview"
CHASE_TOPIC = "/rec/chase"
W, H = 640, 480
CAM_HZ = 10


def camera_sdf(name, topic, hfov):
    return f"""<?xml version="1.0"?>
<sdf version="1.9">
  <model name="{name}">
    <static>true</static>
    <link name="link">
      <sensor name="cam" type="camera">
        <topic>{topic}</topic>
        <update_rate>{CAM_HZ}</update_rate>
        <always_on>true</always_on>
        <camera>
          <horizontal_fov>{hfov}</horizontal_fov>
          <image><width>{W}</width><height>{H}</height><format>R8G8B8</format></image>
          <clip><near>0.05</near><far>200</far></clip>
        </camera>
      </sensor>
    </link>
  </model>
</sdf>"""


def quat_from_rpy(roll, pitch, yaw):
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return (sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy,
            cr * cp * cy + sr * sp * sy)


def pose_req(name, x, y, z, roll, pitch, yaw):
    qx, qy, qz, qw = quat_from_rpy(roll, pitch, yaw)
    return (f'name: "{name}" position {{ x: {x:.3f} y: {y:.3f} z: {z:.3f} }} '
            f'orientation {{ x: {qx:.6f} y: {qy:.6f} z: {qz:.6f} w: {qw:.6f} }}')


class Recorder:
    """Stores every camera image (JPEG in memory, with its sim time stamp) while `active`."""

    def __init__(self):
        import rclpy
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.node import Node
        from sensor_msgs.msg import Image

        self.node = Node("episode_recorder")
        self.lock = threading.Lock()
        self.active = False
        self.frames = {OVERVIEW_TOPIC: [], CHASE_TOPIC: []}
        self.seen = {OVERVIEW_TOPIC: 0, CHASE_TOPIC: 0}
        for t in self.frames:
            self.node.create_subscription(Image, t, lambda m, t=t: self._cb(t, m), 20)
        self.ex = SingleThreadedExecutor()
        self.ex.add_node(self.node)
        self._run = True
        self._rclpy = rclpy
        self.th = threading.Thread(target=self._spin, daemon=True)
        self.th.start()

    def _spin(self):
        while self._run and self._rclpy.ok():
            self.ex.spin_once(timeout_sec=0.05)

    def _cb(self, topic, msg):
        import cv2
        import numpy as np
        self.seen[topic] += 1
        if not self.active:
            return
        img = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, -1)[:, :, :3][:, :, ::-1]
        ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        with self.lock:
            self.frames[topic].append((t, jpg.tobytes()))

    def take(self):
        with self.lock:
            out = {k: list(v) for k, v in self.frames.items()}
            for v in self.frames.values():
                v.clear()
        return out

    def stop(self):
        self._run = False
        self.th.join(timeout=2)
        self.node.destroy_node()


def nearest(seq, t):
    """Item of a time-sorted list [(t, x), ...] closest to t (None if empty)."""
    import bisect
    if not seq:
        return None
    i = bisect.bisect_left([s[0] for s in seq], t)
    cands = [seq[j] for j in (i - 1, i) if 0 <= j < len(seq)]
    return min(cands, key=lambda s: abs(s[0] - t))[1]


def compose(ov_jpg, ch_jpg, lines, banner=None):
    import cv2
    import numpy as np

    def dec(b):
        return np.zeros((H, W, 3), np.uint8) if b is None else cv2.imdecode(np.frombuffer(b, np.uint8), 1)
    frame = np.concatenate([dec(ov_jpg), dec(ch_jpg)], axis=1)
    bar = np.full((70, 2 * W, 3), 30, np.uint8)
    for i, t in enumerate(lines):
        cv2.putText(bar, t, (12, 26 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (235, 235, 235), 1, cv2.LINE_AA)
    frame = np.concatenate([frame, bar], axis=0)
    for x, label in ((10, "overview"), (W + 10, "chase camera")):
        cv2.putText(frame, label, (x, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(frame, label, (x, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    if banner:
        text, color = banner
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.3, 3)
        x0, y0 = (2 * W - tw) // 2, H // 2
        cv2.rectangle(frame, (x0 - 20, y0 - th - 20), (x0 + tw + 20, y0 + 20), (20, 20, 20), -1)
        cv2.putText(frame, text, (x0, y0), cv2.FONT_HERSHEY_SIMPLEX, 1.3, color, 3, cv2.LINE_AA)
    return frame


def write_video(frames, out_path, fps):
    """frames: an iterable of BGR images (streamed to disk, never all in memory). Returns (path, frame count)."""
    import cv2
    tmp = tempfile.mkdtemp(prefix="rec_frames_")
    try:
        n = 0
        for fr in frames:
            cv2.imwrite(os.path.join(tmp, f"{n:05d}.jpg"), fr, [cv2.IMWRITE_JPEG_QUALITY, 92])
            n += 1
        if n == 0:
            return None, 0
        if shutil.which("ffmpeg"):
            cmd = ["ffmpeg", "-y", "-loglevel", "error", "-framerate", f"{fps:g}", "-i", os.path.join(tmp, "%05d.jpg"),
                   "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", "-movflags", "+faststart", out_path]
            if subprocess.run(cmd).returncode == 0:
                return out_path, n
        first = cv2.imread(os.path.join(tmp, "00000.jpg"))
        vw = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (first.shape[1], first.shape[0]))
        for i in range(n):
            vw.write(cv2.imread(os.path.join(tmp, f"{i:05d}.jpg")))
        vw.release()
        return out_path, n
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="boxmaze", choices=["perlin", "boxmaze", "real", "mix"])
    ap.add_argument("--map", default="", help="real map name(s), comma separated (MY_BOT_RL_REAL_MAPS)")
    ap.add_argument("--phase", type=int, default=5)
    ap.add_argument("--steps", type=int, default=0, help="max macro steps (0 = the env's limit for the phase/path)")
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--ckpt", default="", help="actor checkpoint (default: CKPT_DIR/phase7_passed_50pct.pt)")
    ap.add_argument("--out-dir", default=os.path.expanduser("~/episode_videos"))
    ap.add_argument("--speed", type=float, default=2.0, help="playback speed vs sim time (2 = twice as fast)")
    a = ap.parse_args()

    os.environ["MY_BOT_RL_MAP_SOURCE"] = a.source
    if a.map:
        os.environ["MY_BOT_RL_REAL_MAPS"] = a.map
    os.environ.setdefault("GZ_WORKER_ID", "9")          # worker 0 writes the live-monitor files: not us

    import rclpy
    import torch
    import my_bot_rl.env.nav_env as nav_env
    from my_bot_rl.model.actor import ActorNetwork
    from my_bot_rl.model.transformer import load_compatible_state_dict
    from my_bot_rl.paths import CKPT_DIR

    last_meta = {}
    _gen = nav_env.generate_terrain_episode

    def gen_spy(*args, **kw):                            # keep the map name of the episode being reset
        m = _gen(*args, **kw)
        last_meta.clear()
        last_meta.update({k: m.get(k) for k in ("map_name", "map_kind", "map_source", "arena_dims")})
        return m
    nav_env.generate_terrain_episode = gen_spy

    ckpt_path = os.path.expanduser(a.ckpt) if a.ckpt else os.path.join(CKPT_DIR, "phase7_passed_50pct.pt")
    tmp_ckpt = tempfile.NamedTemporaryFile(suffix=".pt", delete=False).name
    shutil.copy(ckpt_path, tmp_ckpt)                    # a training run may rewrite it while we load
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    actor = ActorNetwork(mlp_width=256).to(device).eval()
    ckpt = torch.load(tmp_ckpt, map_location=device, weights_only=False)
    os.unlink(tmp_ckpt)
    state = ckpt["actor"] if isinstance(ckpt, dict) and "actor" in ckpt else ckpt
    load_compatible_state_dict(actor, state)
    ck_label = os.path.basename(ckpt_path)
    print(f"actor {ck_label} on {device}", flush=True)

    rclpy.init()
    env = nav_env.GazeboPerlinNavEnv(max_steps_per_ep=a.steps or 600, pool_size=0)
    rec = Recorder()
    os.makedirs(a.out_dir, exist_ok=True)
    svc = f"/world/{nav_env.WORLD_NAME}/"
    for name, topic, fov in (("rec_overview", OVERVIEW_TOPIC, 1.05), ("rec_chase", CHASE_TOPIC, 1.4)):
        ok = nav_env.run_gz_service(svc + "create", "gz.msgs.EntityFactory", "gz.msgs.Boolean",
                                    f'sdf: {json.dumps(camera_sdf(name, topic, fov))} name: "{name}" '
                                    f'pose {{ position {{ x: 0 y: 0 z: 30 }} }}')
        print(f"camera {name}: {'ok' if ok else 'FAILED'}", flush=True)
    results, pending = [], []
    try:
        env.wait_until_ready()
        for ep in range(a.episodes):
            obs = env.reset(phase=a.phase, seed=(a.seed + ep) if a.seed is not None else None)
            if a.steps:
                env.active_max_steps = a.steps
            xs, ys = env._geo_xs, env._geo_ys
            if xs is not None:
                half = 0.5 * max(float(xs[-1] - xs[0]), float(ys[-1] - ys[0]))
                cx, cy = 0.5 * float(xs[0] + xs[-1]), 0.5 * float(ys[0] + ys[-1])
            else:
                half, cx, cy = 12.0, 0.0, 0.0
            pitch, dist = 1.25, half * 2.55                      # ~72 deg down, seen from the south
            nav_env.run_gz_service(svc + "set_pose", "gz.msgs.Pose", "gz.msgs.Boolean",
                                   pose_req("rec_overview", cx, cy - dist * math.cos(pitch), dist * math.sin(pitch),
                                            0.0, pitch, math.pi / 2))
            map_name = last_meta.get("map_name") or ("box maze" if "maze" in str(last_meta.get("map_kind", "")).lower()
                                                     else str(last_meta.get("map_kind") or a.source))
            chase_yaw = float(env.robot_yaw)

            def place_chase(blocking=False):
                nonlocal chase_yaw
                d = math.atan2(math.sin(env.robot_yaw - chase_yaw), math.cos(env.robot_yaw - chase_yaw))
                chase_yaw += 0.6 * d
                req = pose_req("rec_chase", env.robot_x - 2.3 * math.cos(chase_yaw),
                               env.robot_y - 2.3 * math.sin(chase_yaw), 1.6, 0.0, 0.5, chase_yaw)
                cmd = ["gz", "service", "-s", svc + "set_pose", "--reqtype", "gz.msgs.Pose", "--reptype",
                       "gz.msgs.Boolean", "--timeout", "1000", "--req", req]
                if blocking:
                    subprocess.run(cmd, capture_output=True, timeout=5)
                else:                                            # fire and forget, the sim keeps running
                    pending.append(subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))

            place_chase(blocking=True)
            env._spin_for_sim_dt(0.3, max_wall_sec=2.0)          # cameras catch up with the new poses
            rec.take()
            rec.active = True
            with torch.no_grad():
                mem = actor.init_memory(batch_size=1, device=device).float()
            d0 = float(env.prev_goal_dist)
            info = {"reason": "running", "goal_dist": d0}
            t0_sim, t0_wall = float(env.sim_time), time.time()
            hud = [(t0_sim, 0, d0)]                              # (sim time, step, goal distance)
            steps = 0
            for step in range(1, env.active_max_steps + 1):
                steps = step
                place_chase()
                pending[:] = [p for p in pending if p.poll() is None]
                depth_u8, lidar_256, goal_xy, tilt_xy, proprio_vec = obs
                with torch.no_grad():
                    args = [torch.from_numpy(x).unsqueeze(0).to(device)
                            for x in (depth_u8, lidar_256, goal_xy, tilt_xy, proprio_vec)]
                    _, a_exec_t, _, mem_out = actor(args[0], args[1], args[2], tilt_input=args[3],
                                                    proprio_input=args[4], mem_in=mem)
                    mem = mem_out.float().detach()
                    a_exec = a_exec_t.float().squeeze(0).cpu().numpy()
                obs, _, done, info = env.step(a_exec)
                hud.append((float(env.sim_time), step, float(info["goal_dist"])))
                if done:
                    break
            env._publish_cmd_vel(0.0, 0.0)
            env._spin_for_sim_dt(0.2, max_wall_sec=2.0)
            rec.active = False
            cams = rec.take()
            t_end = float(env.sim_time)
            reason = str(info.get("reason"))
            ok = reason == "goal_reached"

            ov, ch = cams[OVERVIEW_TOPIC], cams[CHASE_TOPIC]
            path_m = float(env.current_graph_path_m)
            max_steps = int(env.active_max_steps)
            banner = ("GOAL REACHED" if ok else reason.upper().replace("_", " "),
                      (90, 220, 90) if ok else (80, 80, 235))

            def video_frames():
                t, k, lines = t0_sim, 0, []
                while t <= t_end:
                    while k + 1 < len(hud) and hud[k + 1][0] <= t:
                        k += 1
                    _, st, gd = hud[k]
                    lines = [f"map: {map_name} | curriculum phase {a.phase} | policy {ck_label} | video x{a.speed:g}",
                             f"step {st}/{max_steps}   sim time {t - t0_sim:5.1f} s   distance to goal {gd:5.2f} m"
                             f"   (start {d0:.1f} m straight, {path_m:.1f} m by path)"]
                    yield compose(nearest(ov, t), nearest(ch, t), lines)
                    t += 1.0 / CAM_HZ
                last = compose(nearest(ov, t_end), nearest(ch, t_end), lines, banner)
                for _ in range(int(2.5 * CAM_HZ * a.speed)):          # 2.5 s end card
                    yield last
            fps = CAM_HZ * a.speed
            base = f"{str(map_name).replace(' ', '_').replace(',', '+')}_p{a.phase}_{time.strftime('%H%M%S')}"
            out, n_frames = write_video(video_frames(), os.path.join(a.out_dir, base + ".mp4"), fps)
            r = {"video": out, "map": map_name, "phase": a.phase, "steps": steps, "reason": reason, "success": ok,
                 "start_goal_dist_m": round(d0, 2), "path_m": round(float(env.current_graph_path_m), 2),
                 "final_dist_m": round(float(info.get("goal_dist", -1)), 2),
                 "sim_s": round(t_end - t0_sim, 1), "wall_s": round(time.time() - t0_wall, 1),
                 "camera_frames": [len(ov), len(ch)], "video_s": round(n_frames / fps, 1),
                 "checkpoint": ck_label}
            results.append(r)
            print("  result:", json.dumps(r), flush=True)
    finally:
        env._publish_cmd_vel(0.0, 0.0)
        for p in pending:
            try:
                p.wait(timeout=3)
            except Exception:
                p.kill()
        rec.stop()
        env.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    jp = os.path.join(a.out_dir, "episodes.json")
    old = json.load(open(jp)) if os.path.exists(jp) else []
    with open(jp, "w", encoding="utf-8") as f:
        json.dump(old + results, f, indent=1)


if __name__ == "__main__":
    main()
