#!/usr/bin/env python3
"""
Standalone Exponential-Contrast Grayscale Depth Camera Viewer (separate from Gazebo).

Subscribes to /depth_camera (sensor_msgs/msg/Image, 128x128 32FC1), passes the depth
values through an exponential decay curve:
    I(d) = 255 * exp(-k * (d - d_near))
to maximize foreground-vs-background contrast, and displays the grayscale image in
its own window. Completely decoupled (vestigial) from the LiDAR-only navigator.
"""

import tkinter as tk
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import Image


NEAR_M = 0.1
FAR_M = 10.0
EXP_DECAY = 0.80   # Higher k = stronger foreground/background exponential contrast
DISPLAY_SCALE = 4  # 128x128 -> 512x512 crisp nearest-neighbor view


class DepthViewerNode(Node):
    def __init__(self):
        super().__init__("depth_viewer")
        self.sub = self.create_subscription(Image, "/depth_camera", self.image_cb, 5)
        self.latest_gray = None
        self.latest_stats = "Waiting for /depth_camera (128x128)..."
        self.frame_count = 0
        self.get_logger().info(
            f"Exponential Grayscale Depth Viewer ready (128x128, exp(-{EXP_DECAY}*(d-{NEAR_M})))."
        )

    def image_cb(self, msg: Image):
        h, w = msg.height, msg.width
        if h == 0 or w == 0:
            return

        if msg.encoding in ("32FC1", ""):
            depth = np.frombuffer(msg.data, dtype=np.float32).reshape((h, w))
            valid = np.isfinite(depth) & (depth >= NEAR_M) & (depth <= FAR_M)

            # Exponential contrast curve: foreground pops bright white, background drops rapidly to dark
            exp_img = np.zeros((h, w), dtype=np.float32)
            exp_img[valid] = np.exp(-EXP_DECAY * (depth[valid] - NEAR_M))
            gray = np.clip(exp_img * 255.0, 0.0, 255.0).astype(np.uint8)

            if np.any(valid):
                d_min = float(np.min(depth[valid]))
                d_max = float(np.max(depth[valid]))
                center_val = depth[h // 2, w // 2]
                c_str = f"{center_val:.2f}m" if np.isfinite(center_val) else "inf"
                self.latest_stats = (
                    f"{w}x{h} exp(-{EXP_DECAY}d) | Frame #{self.frame_count + 1} | "
                    f"Min: {d_min:.2f}m  Center: {c_str}  Max: {d_max:.2f}m"
                )
            else:
                self.latest_stats = f"{w}x{h} | Frame #{self.frame_count + 1} | No valid returns"
        elif msg.encoding == "16UC1":
            depth = np.frombuffer(msg.data, dtype=np.uint16).reshape((h, w)).astype(np.float32) * 0.001
            valid = (depth >= NEAR_M) & (depth <= FAR_M)
            exp_img = np.zeros((h, w), dtype=np.float32)
            exp_img[valid] = np.exp(-EXP_DECAY * (depth[valid] - NEAR_M))
            gray = np.clip(exp_img * 255.0, 0.0, 255.0).astype(np.uint8)
            self.latest_stats = f"{w}x{h} (16UC1) | Frame #{self.frame_count + 1}"
        else:
            gray = np.frombuffer(msg.data, dtype=np.uint8)[: h * w].reshape((h, w))
            self.latest_stats = f"{w}x{h} ({msg.encoding}) | Frame #{self.frame_count + 1}"

        self.latest_gray = (w, h, gray)
        self.frame_count += 1


def main(args=None):
    rclpy.init(args=args)
    node = DepthViewerNode()

    root = tk.Tk()
    root.title("Vestigial Depth Camera (128x128 Exponential Grayscale)")
    root.configure(bg="#181a1f")
    root.resizable(False, False)

    canvas_w = 128 * DISPLAY_SCALE
    canvas_h = 128 * DISPLAY_SCALE

    img_label = tk.Label(root, bg="#000000", width=canvas_w, height=canvas_h)
    img_label.pack(padx=8, pady=(8, 4))

    status_var = tk.StringVar(value="Waiting for /depth_camera (128x128)...")
    status_label = tk.Label(
        root,
        textvariable=status_var,
        bg="#181a1f",
        fg="#d0d4dc",
        font=("Monospace", 10),
    )
    status_label.pack(padx=8, pady=(0, 8))

    photo_ref = [None]
    running = [True]

    def on_close():
        running[0] = False
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_close)

    def update():
        if not running[0] or not rclpy.ok():
            try:
                root.destroy()
            except Exception:
                pass
            return

        try:
            for _ in range(4):
                rclpy.spin_once(node, timeout_sec=0.0)
        except (KeyboardInterrupt, ExternalShutdownException):
            on_close()
            return

        if node.latest_gray is not None:
            w, h, gray = node.latest_gray
            header = f"P5\n{w} {h}\n255\n".encode("ascii")
            photo = tk.PhotoImage(data=header + gray.tobytes())
            if DISPLAY_SCALE > 1:
                photo = photo.zoom(DISPLAY_SCALE, DISPLAY_SCALE)
            photo_ref[0] = photo
            img_label.configure(image=photo)
            status_var.set(node.latest_stats)

        root.after(40, update)

    root.after(40, update)
    try:
        root.mainloop()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
