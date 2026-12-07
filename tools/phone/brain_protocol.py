"""
Framed binary protocol between the phone ("brain", runs the policy) and the ESP32 ("body",
drives the motors and reads the sensors). The same bytes go over USB serial (CP2102, 921600 8N1)
and over Wi-Fi UDP (one frame per datagram). Pure Python (struct), no NumPy needed except for
unpack_scan().

STATUS: round-trip and CRC tested on a PC (test_protocol.py, also against the C++ header
esp32_bridge/brain_protocol.h). NOT tested on the real phone or on a real ESP32.

Frame (all integers little-endian):
    off   size  field
    0     1     0xAA          sync 1
    1     1     0x55          sync 2
    2     1     type          message type (MSG_*)
    3     1     seq           sender's counter, 0..255, wraps
    4     2     len           payload length N (0..MAX_PAYLOAD)
    6     N     payload
    6+N   2     crc           CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF, no reflection, no xorout)
                              over bytes 2 .. 5+N (type, seq, len, payload)

Messages:
    0x01 CMD    phone -> ESP32, 10 Hz (one per 0.1 s control sub-step), payload 6 bytes "<hhBB":
                int16  v_mm_s       forward speed command, mm/s (|v| <= 480 = 0.48 m/s)
                int16  steer_mrad   front steering angle command, mrad, positive = left (|steer| <= 620)
                uint8  flags        bit0 ARM (motors allowed), bit1 ESTOP (stop now and latch)
                uint8  reserved     0
    0x10 STATE  ESP32 -> phone, 50 Hz, payload 22 bytes "<I4h2hhHBB":
                uint32 t_ms             ESP32 millis()
                int16  wheel_crad_s[4]  wheel speeds FL, FR, RL, RR in 0.01 rad/s, positive = forward
                int16  steer_mrad[2]    measured (or estimated) front-left / front-right steer angle, mrad
                int16  v_mm_s           measured forward speed, mm/s
                uint16 battery_mv       battery voltage, mV
                uint8  status           bit0 ARMED, bit1 WATCHDOG_TRIPPED, bit2 ESTOP, bit3 LIDAR_OK
                uint8  last_cmd_seq     seq of the last CMD the ESP32 accepted
    0x11 SCAN   ESP32 -> phone, one per LiDAR revolution (5-10 Hz), payload 518 bytes "<IH256H":
                uint32 t_ms
                uint16 n_rays           always 256
                uint16 range_mm[256]    ray k points at angle -pi + k*2*pi/256 rad, counter-clockwise,
                                        0 rad = straight ahead (k = 128); 0 = no return
    0x20 TEXT   either direction, rare: UTF-8 debug text
"""

import struct

SYNC = b"\xAA\x55"
HEADER_LEN = 6
CRC_LEN = 2
MAX_PAYLOAD = 1024

MSG_CMD = 0x01
MSG_STATE = 0x10
MSG_SCAN = 0x11
MSG_TEXT = 0x20

CMD_ARM = 0x01
CMD_ESTOP = 0x02

ST_ARMED = 0x01
ST_WATCHDOG = 0x02
ST_ESTOP = 0x04
ST_LIDAR_OK = 0x08

N_RAYS = 256
_CMD = struct.Struct("<hhBB")
_STATE = struct.Struct("<I4h2hhHBB")
_SCAN_HDR = struct.Struct("<IH")

# Rates the rest of the code (and the ESP32 firmware) assume.
CMD_HZ = 10.0
STATE_HZ = 50.0
WATCHDOG_S = 0.5


def crc16_ccitt(data: bytes, crc: int = 0xFFFF) -> int:
    """CRC-16/CCITT-FALSE. crc16_ccitt(b"123456789") == 0x29B1."""
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    return crc


def encode_frame(msg_type: int, seq: int, payload: bytes = b"") -> bytes:
    if len(payload) > MAX_PAYLOAD:
        raise ValueError(f"payload too long: {len(payload)} > {MAX_PAYLOAD}")
    body = struct.pack("<BBH", msg_type & 0xFF, seq & 0xFF, len(payload)) + bytes(payload)
    return SYNC + body + struct.pack("<H", crc16_ccitt(body))


class FrameParser:
    """Byte-stream parser: feed() any chunk, get back complete frames. Resyncs after garbage or a bad CRC."""

    def __init__(self):
        self.buf = bytearray()
        self.crc_errors = 0
        self.dropped_bytes = 0

    def feed(self, data: bytes):
        """Returns a list of (msg_type, seq, payload_bytes)."""
        self.buf += data
        out = []
        while True:
            i = self.buf.find(SYNC)
            if i < 0:
                keep = 1 if self.buf[-1:] == SYNC[:1] else 0      # a lone 0xAA may start the next frame
                self.dropped_bytes += len(self.buf) - keep
                del self.buf[:len(self.buf) - keep]
                return out
            if i > 0:
                self.dropped_bytes += i
                del self.buf[:i]
            if len(self.buf) < HEADER_LEN:
                return out
            msg_type, seq, n = struct.unpack_from("<BBH", self.buf, 2)
            if n > MAX_PAYLOAD:                                     # impossible length: not a real header
                self.dropped_bytes += 1
                del self.buf[:1]
                continue
            total = HEADER_LEN + n + CRC_LEN
            if len(self.buf) < total:
                return out
            body = bytes(self.buf[2:HEADER_LEN + n])
            (crc_rx,) = struct.unpack_from("<H", self.buf, HEADER_LEN + n)
            if crc_rx != crc16_ccitt(body):
                self.crc_errors += 1
                self.dropped_bytes += 1
                del self.buf[:1]                                    # skip this sync, search the next one
                continue
            out.append((msg_type, seq, body[4:]))
            del self.buf[:total]


def _clamp_i16(x: float) -> int:
    return int(max(-32768, min(32767, round(x))))


def pack_cmd(v_mps: float, steer_rad: float, arm: bool = True, estop: bool = False) -> bytes:
    flags = (CMD_ARM if arm else 0) | (CMD_ESTOP if estop else 0)
    v = max(-480, min(480, _clamp_i16(v_mps * 1000.0)))
    d = max(-620, min(620, _clamp_i16(steer_rad * 1000.0)))
    return _CMD.pack(v, d, flags, 0)


def unpack_cmd(payload: bytes) -> dict:
    v, d, flags, _ = _CMD.unpack(payload)
    return {"v_mps": v / 1000.0, "steer_rad": d / 1000.0,
            "arm": bool(flags & CMD_ARM), "estop": bool(flags & CMD_ESTOP)}


def pack_state(t_ms, wheel_rad_s, steer_rad, v_mps, battery_v, status, last_cmd_seq) -> bytes:
    w = [_clamp_i16(x * 100.0) for x in wheel_rad_s]
    s = [_clamp_i16(x * 1000.0) for x in steer_rad]
    return _STATE.pack(int(t_ms) & 0xFFFFFFFF, *w, *s, _clamp_i16(v_mps * 1000.0),
                       int(max(0, min(65535, round(battery_v * 1000.0)))), status & 0xFF, last_cmd_seq & 0xFF)


def unpack_state(payload: bytes) -> dict:
    t, w0, w1, w2, w3, s0, s1, v, bat, status, last_seq = _STATE.unpack(payload)
    return {
        "t_ms": t,
        "wheel_rad_s": [w0 / 100.0, w1 / 100.0, w2 / 100.0, w3 / 100.0],
        "steer_rad": [s0 / 1000.0, s1 / 1000.0],
        "v_mps": v / 1000.0,
        "battery_v": bat / 1000.0,
        "status": status,
        "last_cmd_seq": last_seq,
    }


def pack_scan(t_ms: int, ranges_m) -> bytes:
    if len(ranges_m) != N_RAYS:
        raise ValueError("need 256 ranges")
    mm = [0 if (r is None or not (r > 0.0) or r == float("inf")) else int(min(65535, round(r * 1000.0)))
          for r in ranges_m]
    return _SCAN_HDR.pack(int(t_ms) & 0xFFFFFFFF, N_RAYS) + struct.pack(f"<{N_RAYS}H", *mm)


def unpack_scan(payload: bytes, range_min: float = 0.15, range_max: float = 12.0):
    """Returns (t_ms, ranges float32[256] in metres) in the convention the policy was trained with:
    no return (0) -> range_max, closer than range_min -> range_min (same as nav_env._scan_cb)."""
    import numpy as np

    t_ms, n = _SCAN_HDR.unpack_from(payload, 0)
    if n != N_RAYS or len(payload) != _SCAN_HDR.size + 2 * N_RAYS:
        raise ValueError(f"bad SCAN payload (n={n}, len={len(payload)})")
    mm = np.frombuffer(payload, dtype="<u2", count=N_RAYS, offset=_SCAN_HDR.size).astype(np.float32)
    r = mm / 1000.0
    r = np.where(mm == 0, range_max, np.clip(r, range_min, range_max)).astype(np.float32)
    return t_ms, r


def ray_angle(k: int) -> float:
    """Angle (rad, CCW, 0 = forward) of LiDAR ray k, same as the simulated 256-ray gpu_lidar."""
    import math
    return -math.pi + k * (2.0 * math.pi / N_RAYS)
