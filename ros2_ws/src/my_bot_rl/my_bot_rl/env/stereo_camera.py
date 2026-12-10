"""
Camera response of the v3 stereo pair.

Gazebo renders linear intensities. Stored as 8 bits directly (format L8), the shadowed cave floor, which is most of what
the robot looks at, lands on a few dozen dark gray levels and its texture is hard to see. So the cameras render
16-bit linear grayscale (L16) and this module does what a real camera does before the 8-bit image the spec's network
takes:

  1. gamma encoding (sRGB-like, 1/2.2);
  2. auto-exposure with one gain for both images (a synchronised stereo pair): the left image's median is brought to
     TARGET, the gain limited to [GAIN_MIN, GAIN_MAX];
  3. rounding to uint8.

The Stage-0 data collection (scripts/collect_stereo_v3.py) and the RL environment both call to_u8(), so the stereo
network sees the same images in training and on the robot.
"""

import numpy as np

GAMMA = 2.2
TARGET = 0.45
GAIN_MIN, GAIN_MAX = 0.6, 3.0


def to_u8(left16: np.ndarray, right16: np.ndarray):
    """(H, W) uint16 linear images -> (H, W) uint8 left, right, and the gain used."""
    yl = np.power(np.asarray(left16, np.float32) * (1.0 / 65535.0), 1.0 / GAMMA)
    yr = np.power(np.asarray(right16, np.float32) * (1.0 / 65535.0), 1.0 / GAMMA)
    gain = float(np.clip(TARGET / max(float(np.median(yl)), 1e-4), GAIN_MIN, GAIN_MAX))
    out_l = np.clip(np.rint(255.0 * gain * yl), 0, 255).astype(np.uint8)
    out_r = np.clip(np.rint(255.0 * gain * yr), 0, 255).astype(np.uint8)
    return out_l, out_r, gain


def from_bytes_l16(data: bytes, h: int = 128, w: int = 128) -> np.ndarray:
    return np.frombuffer(data, dtype="<u2").reshape(h, w)
