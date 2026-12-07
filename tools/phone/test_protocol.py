"""
PC-side checks of the phone <-> ESP32 protocol (no hardware needed):
    python3 tools/phone/test_protocol.py
1. CRC check value, encode/decode round trip for every message type.
2. Stream parser: garbage, a corrupted frame and 1-byte chunks.
3. If g++ is installed: builds esp32_bridge/host_test.cpp and checks that the C++ header writes the exact
   same bytes as brain_protocol.py and parses a stream written by Python.
"""

import os
import random
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import brain_protocol as bp  # noqa: E402


def _cmd_frame(seq=7):
    return bp.encode_frame(bp.MSG_CMD, seq, bp.pack_cmd(-0.300, 0.415, arm=True))


def _state_frame():
    return bp.encode_frame(bp.MSG_STATE, 200, bp.pack_state(
        123456789, [8.70, 8.65, -0.12, 0.0], [0.301, -0.250], 0.455, 7.4, bp.ST_ARMED | bp.ST_LIDAR_OK, 7))


def _scan_frame():
    ranges = [((k * 37) % 12000) / 1000.0 for k in range(bp.N_RAYS)]
    return bp.encode_frame(bp.MSG_SCAN, 255, bp.pack_scan(4000000000, ranges))


def _test_stream():
    rng = random.Random(1)
    garbage = bytes(rng.choice([b for b in range(256) if b != 0xAA]) for _ in range(23))
    bad = bytearray(bp.encode_frame(bp.MSG_CMD, 9, bp.pack_cmd(0.1, 0.0)))
    bad[8] ^= 0x40                                              # corrupt one payload byte
    return (garbage + _cmd_frame(1) + bytes(bad) + b"\xAA" + _state_frame()
            + garbage[:5] + bp.encode_frame(bp.MSG_CMD, 2, bp.pack_cmd(0.48, -0.62, arm=False, estop=True)))


def test_crc_and_roundtrip():
    assert bp.crc16_ccitt(b"123456789") == 0x29B1
    p = bp.FrameParser()
    frames = p.feed(_cmd_frame() + _state_frame() + _scan_frame())
    assert [f[0] for f in frames] == [bp.MSG_CMD, bp.MSG_STATE, bp.MSG_SCAN]
    cmd = bp.unpack_cmd(frames[0][2])
    assert cmd == {"v_mps": -0.3, "steer_rad": 0.415, "arm": True, "estop": False}, cmd
    st = bp.unpack_state(frames[1][2])
    assert st["wheel_rad_s"] == [8.7, 8.65, -0.12, 0.0] and st["steer_rad"] == [0.301, -0.25]
    assert st["t_ms"] == 123456789 and abs(st["battery_v"] - 7.4) < 1e-9 and st["last_cmd_seq"] == 7
    t_ms, r = bp.unpack_scan(frames[2][2])
    assert t_ms == 4000000000 and r.shape == (256,)
    assert r[0] == 12.0                     # 0 mm = no return -> range_max (as nav_env does)
    assert abs(r[1] - 0.15) < 1e-6          # 37 mm < range_min -> range_min
    assert abs(r[100] - 3.7) < 1e-6
    assert bp.pack_cmd(9.9, -9.9) == bp.pack_cmd(0.48, -0.62)   # commands are clamped to the trained limits
    assert abs(bp.ray_angle(128)) < 1e-12
    print("[ok] CRC, round trip, scan conventions, clamping")


def test_parser_resync():
    stream = _test_stream()
    p = bp.FrameParser()
    frames = p.feed(stream)
    assert [(f[0], f[1]) for f in frames] == [(bp.MSG_CMD, 1), (bp.MSG_STATE, 200), (bp.MSG_CMD, 2)], frames
    assert p.crc_errors == 1
    p2 = bp.FrameParser()
    frames2 = []
    for i in range(len(stream)):                                # worst case: 1 byte at a time
        frames2 += p2.feed(stream[i:i + 1])
    assert frames2 == frames
    print(f"[ok] parser resync: {len(frames)} frames, {p.crc_errors} CRC error, {p.dropped_bytes} bytes dropped")


def test_cpp_header_matches():
    gxx = shutil.which("g++")
    if gxx is None:
        print("[skip] g++ not found, C++ header not checked")
        return
    with tempfile.TemporaryDirectory() as tmp:
        exe = os.path.join(tmp, "host_test")
        subprocess.run([gxx, "-std=c++11", "-Wall", "-Wextra", "-Werror", "-O1", "-o", exe,
                        os.path.join(HERE, "esp32_bridge", "host_test.cpp")], check=True)
        out = subprocess.run([exe], input=_test_stream().hex(), capture_output=True, text=True, check=True).stdout
    lines = dict(line.split(" ", 1) for line in out.splitlines() if not line.startswith("GOT"))
    assert lines["CRC"] == "29b1", lines["CRC"]
    assert lines["CMD"] == _cmd_frame().hex(), "CMD frame differs between C++ and Python"
    assert lines["STATE"] == _state_frame().hex(), "STATE frame differs between C++ and Python"
    assert lines["SCAN"] == _scan_frame().hex(), "SCAN frame differs between C++ and Python"
    assert lines["PARSED"] == "3 CRC_ERRORS 1", lines["PARSED"]
    got = [line for line in out.splitlines() if line.startswith("GOT")]
    assert got[0] == "GOT CMD seq=1 v=-300 steer=415 flags=1" and got[2] == "GOT CMD seq=2 v=480 steer=-620 flags=2", got
    print("[ok] C++ header (g++) writes identical frames and parses the Python stream")


if __name__ == "__main__":
    test_crc_and_roundtrip()
    test_parser_resync()
    test_cpp_header_matches()
    print("ALL PROTOCOL TESTS PASSED")
