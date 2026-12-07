// brain_protocol.h - C++ side (ESP32 / Arduino, also builds on a desktop) of tools/phone/brain_protocol.py.
// The frame layout and the message payloads are documented there and in tools/phone/README.md.
//
// STATUS: host-tested only. test_protocol.py compiles host_test.cpp with g++ and checks that this header and
// brain_protocol.py produce byte-identical frames and parse each other's output.
// NOT compiled for or run on a real ESP32 yet.
#pragma once
#include <stddef.h>
#include <stdint.h>
#include <string.h>

namespace brain {

static const uint8_t SYNC1 = 0xAA;
static const uint8_t SYNC2 = 0x55;
static const size_t HEADER_LEN = 6;
static const size_t CRC_LEN = 2;
static const size_t MAX_PAYLOAD = 1024;
static const int N_RAYS = 256;

enum : uint8_t { MSG_CMD = 0x01, MSG_STATE = 0x10, MSG_SCAN = 0x11, MSG_TEXT = 0x20 };
enum : uint8_t { CMD_ARM = 0x01, CMD_ESTOP = 0x02 };
enum : uint8_t { ST_ARMED = 0x01, ST_WATCHDOG = 0x02, ST_ESTOP = 0x04, ST_LIDAR_OK = 0x08 };

// CRC-16/CCITT-FALSE: poly 0x1021, init 0xFFFF. crc16_ccitt("123456789", 9) == 0x29B1.
inline uint16_t crc16_ccitt(const uint8_t* d, size_t n, uint16_t crc = 0xFFFF) {
  for (size_t i = 0; i < n; ++i) {
    crc ^= (uint16_t)((uint16_t)d[i] << 8);
    for (int b = 0; b < 8; ++b) crc = (crc & 0x8000) ? (uint16_t)((crc << 1) ^ 0x1021) : (uint16_t)(crc << 1);
  }
  return crc;
}

inline void put_u16(uint8_t* p, uint16_t v) { p[0] = (uint8_t)(v & 0xFF); p[1] = (uint8_t)(v >> 8); }
inline void put_i16(uint8_t* p, int16_t v) { put_u16(p, (uint16_t)v); }
inline void put_u32(uint8_t* p, uint32_t v) { for (int i = 0; i < 4; ++i) p[i] = (uint8_t)((v >> (8 * i)) & 0xFF); }
inline uint16_t get_u16(const uint8_t* p) { return (uint16_t)(p[0] | ((uint16_t)p[1] << 8)); }
inline int16_t get_i16(const uint8_t* p) { return (int16_t)get_u16(p); }
inline uint32_t get_u32(const uint8_t* p) {
  return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

// Writes one complete frame into out. Returns its length, or 0 if it does not fit / payload too long.
inline size_t encode_frame(uint8_t type, uint8_t seq, const uint8_t* payload, size_t n, uint8_t* out, size_t cap) {
  if (n > MAX_PAYLOAD || cap < HEADER_LEN + n + CRC_LEN) return 0;
  out[0] = SYNC1;
  out[1] = SYNC2;
  out[2] = type;
  out[3] = seq;
  put_u16(out + 4, (uint16_t)n);
  if (n) memcpy(out + HEADER_LEN, payload, n);
  put_u16(out + HEADER_LEN + n, crc16_ccitt(out + 2, 4 + n));
  return HEADER_LEN + n + CRC_LEN;
}

// ---- CMD (phone -> ESP32), 6 bytes ----
struct Cmd {
  int16_t v_mm_s;      // forward speed, mm/s, |v| <= 480
  int16_t steer_mrad;  // front steering angle, mrad, + = left, |steer| <= 620
  uint8_t flags;       // CMD_ARM | CMD_ESTOP
};
inline size_t pack_cmd(const Cmd& c, uint8_t* p) {
  put_i16(p, c.v_mm_s);
  put_i16(p + 2, c.steer_mrad);
  p[4] = c.flags;
  p[5] = 0;
  return 6;
}
inline bool decode_cmd(const uint8_t* p, size_t n, Cmd& c) {
  if (n != 6) return false;
  c.v_mm_s = get_i16(p);
  c.steer_mrad = get_i16(p + 2);
  c.flags = p[4];
  return true;
}

// ---- STATE (ESP32 -> phone), 22 bytes, 50 Hz ----
struct State {
  uint32_t t_ms;
  int16_t wheel_crad_s[4];  // FL, FR, RL, RR, 0.01 rad/s, + = forward
  int16_t steer_mrad[2];    // front-left, front-right
  int16_t v_mm_s;
  uint16_t battery_mv;
  uint8_t status;           // ST_* bits
  uint8_t last_cmd_seq;
};
inline size_t pack_state(const State& s, uint8_t* p) {
  put_u32(p, s.t_ms);
  for (int i = 0; i < 4; ++i) put_i16(p + 4 + 2 * i, s.wheel_crad_s[i]);
  put_i16(p + 12, s.steer_mrad[0]);
  put_i16(p + 14, s.steer_mrad[1]);
  put_i16(p + 16, s.v_mm_s);
  put_u16(p + 18, s.battery_mv);
  p[20] = s.status;
  p[21] = s.last_cmd_seq;
  return 22;
}

// ---- SCAN (ESP32 -> phone), 518 bytes, one per LiDAR revolution ----
// range_mm[k] is the ray at angle -pi + k*2*pi/256 (CCW, 0 = straight ahead = k 128); 0 = no return.
inline size_t pack_scan(uint32_t t_ms, const uint16_t* range_mm, uint8_t* p) {
  put_u32(p, t_ms);
  put_u16(p + 4, (uint16_t)N_RAYS);
  for (int k = 0; k < N_RAYS; ++k) put_u16(p + 6 + 2 * k, range_mm[k]);
  return 6 + 2 * N_RAYS;
}

// Byte-at-a-time parser (no heap). push() returns true when a complete frame with a valid CRC is in
// type / seq / len / payload. A bad CRC is counted and the parser waits for the next sync.
class Parser {
 public:
  uint8_t type = 0;
  uint8_t seq = 0;
  uint16_t len = 0;
  uint8_t payload[MAX_PAYLOAD];
  uint32_t crc_errors = 0;

  bool push(uint8_t b) {
    switch (st_) {
      case 0: st_ = (b == SYNC1) ? 1 : 0; return false;
      case 1: st_ = (b == SYNC2) ? 2 : (b == SYNC1 ? 1 : 0); return false;
      case 2: hdr_[0] = type = b; st_ = 3; return false;
      case 3: hdr_[1] = seq = b; st_ = 4; return false;
      case 4: hdr_[2] = b; st_ = 5; return false;
      case 5:
        hdr_[3] = b;
        len = get_u16(hdr_ + 2);
        pos_ = 0;
        if (len > MAX_PAYLOAD) { st_ = 0; return false; }
        st_ = len ? 6 : 7;
        return false;
      case 6: payload[pos_++] = b; if (pos_ == len) st_ = 7; return false;
      case 7: crc_lo_ = b; st_ = 8; return false;
      case 8: {
        st_ = 0;
        uint16_t crc = crc16_ccitt(hdr_, 4);
        crc = crc16_ccitt(payload, len, crc);
        if (crc == (uint16_t)(crc_lo_ | ((uint16_t)b << 8))) return true;
        ++crc_errors;
        return false;
      }
    }
    st_ = 0;
    return false;
  }

 private:
  int st_ = 0;
  uint8_t hdr_[4] = {0, 0, 0, 0};
  uint16_t pos_ = 0;
  uint8_t crc_lo_ = 0;
};

}  // namespace brain
