// Desktop check of brain_protocol.h, driven by ../test_protocol.py (g++ -std=c++11 host_test.cpp).
// Prints frames for fixed inputs as hex so Python can compare them byte for byte, then parses a stream
// that Python generated (read from stdin as hex) and prints what it decoded.
#include <stdio.h>
#include <string.h>

#include "brain_protocol.h"

using namespace brain;

static void print_hex(const char* tag, const uint8_t* d, size_t n) {
  printf("%s ", tag);
  for (size_t i = 0; i < n; ++i) printf("%02x", d[i]);
  printf("\n");
}

int main() {
  static uint8_t pl[MAX_PAYLOAD], fr[MAX_PAYLOAD + 16];
  const uint8_t check[] = {'1', '2', '3', '4', '5', '6', '7', '8', '9'};
  printf("CRC %04x\n", crc16_ccitt(check, sizeof check));

  Cmd c = {-300, 415, CMD_ARM};
  size_t n = pack_cmd(c, pl);
  print_hex("CMD", fr, encode_frame(MSG_CMD, 7, pl, n, fr, sizeof fr));

  State s;
  s.t_ms = 123456789u;
  const int16_t w[4] = {870, 865, -12, 0};
  memcpy(s.wheel_crad_s, w, sizeof w);
  s.steer_mrad[0] = 301;
  s.steer_mrad[1] = -250;
  s.v_mm_s = 455;
  s.battery_mv = 7400;
  s.status = ST_ARMED | ST_LIDAR_OK;
  s.last_cmd_seq = 7;
  n = pack_state(s, pl);
  print_hex("STATE", fr, encode_frame(MSG_STATE, 200, pl, n, fr, sizeof fr));

  uint16_t r[N_RAYS];
  for (int k = 0; k < N_RAYS; ++k) r[k] = (uint16_t)((k * 37) % 12000);
  n = pack_scan(4000000000u, r, pl);
  print_hex("SCAN", fr, encode_frame(MSG_SCAN, 255, pl, n, fr, sizeof fr));

  // Parse a hex stream from stdin (frames + garbage written by Python).
  Parser p;
  int frames = 0, hi = -1, ch;
  while ((ch = getchar()) != EOF) {
    int v;
    if (ch >= '0' && ch <= '9') v = ch - '0';
    else if (ch >= 'a' && ch <= 'f') v = ch - 'a' + 10;
    else continue;
    if (hi < 0) { hi = v; continue; }
    uint8_t b = (uint8_t)(hi * 16 + v);
    hi = -1;
    if (p.push(b)) {
      ++frames;
      if (p.type == MSG_CMD) {
        Cmd d;
        decode_cmd(p.payload, p.len, d);
        printf("GOT CMD seq=%u v=%d steer=%d flags=%u\n", p.seq, d.v_mm_s, d.steer_mrad, d.flags);
      } else {
        printf("GOT type=0x%02x seq=%u len=%u\n", p.type, p.seq, p.len);
      }
    }
  }
  printf("PARSED %d CRC_ERRORS %u\n", frames, (unsigned)p.crc_errors);
  return 0;
}
