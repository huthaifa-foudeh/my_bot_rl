// esp32_bridge.ino - ESP32 "body" firmware for the phone brain (see tools/phone/README.md).
//
// STATUS: OUTLINE ONLY. Never compiled, never flashed, never run on hardware. Pins, the motor output, the
// encoder and the LiDAR parser are placeholders to adapt to the real robot. Only brain_protocol.h (the frame
// format) is tested, on a PC (tools/phone/test_protocol.py).
//
// Board: ESP32 DevKit (ESP32-WROOM-32 + CP2102 USB chip), Arduino-ESP32 core 2.x or 3.x.
//   Serial  (USB / CP2102, 921600 8N1) <-> phone over USB-OTG          (main link)
//   Serial2 (GPIO16 = RX2, GPIO17 = TX2)  <- LiDAR UART
//   Wi-Fi UDP (optional fallback): commands in on port 9750, replies to the phone's IP on port 9751
//
// Safety rules implemented here:
//   * motors are neutral at boot and whenever not ARMED;
//   * watchdog: no valid CMD for 500 ms -> motors stop, steering centred, ST_WATCHDOG set;
//     after that the ESP32 re-arms only on a CMD with v = 0 (no sudden jump when the phone comes back);
//   * ESTOP flag latches until reset. A physical switch that cuts motor power is still required.

#include <Arduino.h>
#include <WiFi.h>
#include <WiFiUdp.h>

#include "brain_protocol.h"

using namespace brain;

// ------------------------------------------------------------------ configuration (adapt to the robot)
#define USE_WIFI 0                          // 1 = also accept commands over Wi-Fi UDP
#define LIDAR_CLOCKWISE 1                   // 1 if the LiDAR's angles grow clockwise seen from above (LD06/LD19)
const float LIDAR_ZERO_OFFSET_DEG = 0.0f;   // LiDAR angle that points to the robot's front
const char* WIFI_SSID = "robot-hotspot";    // e.g. the phone's own hotspot
const char* WIFI_PASS = "change-me";
const uint16_t UDP_PORT_IN = 9750, UDP_PORT_OUT = 9751;
const uint32_t USB_BAUD = 921600;
const uint32_t LIDAR_BAUD = 230400;         // LD06 / LD19: 230400, RPLIDAR C1: 460800
const int PIN_LIDAR_RX = 16, PIN_LIDAR_TX = 17;
const int PIN_STEER_SERVO = 13;             // steering servo signal (50 Hz pulses)
const int PIN_DRIVE = 25;                   // ESC signal (50 Hz pulses) for an RC-style drive motor
const int PIN_ENC_A = 34, PIN_ENC_B = 35;   // quadrature encoder on a rear wheel (input-only pins: external pull-ups)
const int PIN_BATT_ADC = 36;                // battery voltage through a divider
const float BATT_DIVIDER = (100.0f + 22.0f) / 22.0f;   // 100k / 22k divider, calibrate with a multimeter
const float ENC_TICKS_PER_WHEEL_REV = 360.0f;
const float WHEEL_RADIUS = 0.055f, WHEEL_BASE = 0.28f, KINGPIN = 0.30f;   // same as the simulated car
const float TOP_SPEED = 0.60f;              // m/s at full throttle (measure!), used as feed-forward
const int SERVO_CENTER_US = 1500, SERVO_US_PER_RAD = 800;   // calibrate so +0.62 rad = full left
const int ESC_NEUTRAL_US = 1500, ESC_RANGE_US = 400;
const uint32_t WATCHDOG_MS = 500;
const uint32_t STATE_PERIOD_MS = 20;        // 50 Hz
const uint32_t CONTROL_PERIOD_MS = 10;      // 100 Hz speed loop

// ------------------------------------------------------------------ state
Parser usbParser;
#if USE_WIFI
Parser udpParser;
WiFiUDP udp;
IPAddress phoneIp;
bool havePhoneIp = false;
#endif
bool replyOverUdp = false;
uint8_t txSeq = 0, lastCmdSeq = 0;
volatile int32_t encTicks = 0;
int16_t cmdV = 0, cmdSteer = 0;             // mm/s, mrad
bool armed = false, estop = false, watchdogTripped = false;
uint32_t lastCmdMs = 0, lastStateMs = 0, lastCtrlMs = 0;
float vMeas = 0.0f;                         // m/s
uint16_t scanMm[N_RAYS];
uint16_t binMm[N_RAYS];
bool lidarOk = false;

void IRAM_ATTR encIsr() { encTicks += digitalRead(PIN_ENC_B) ? -1 : 1; }

// 50 Hz servo-style pulse on a pin (core 3.x API; for core 2.x use ledcSetup/ledcAttachPin with channels)
void pulseInit(int pin) { ledcAttach(pin, 50, 16); }
void pulseWriteUs(int pin, int us) { ledcWrite(pin, (uint32_t)((uint64_t)us * 65535 / 20000)); }

void setSteerMrad(int16_t mrad) { pulseWriteUs(PIN_STEER_SERVO, SERVO_CENTER_US + (int)(mrad / 1000.0f * SERVO_US_PER_RAD)); }
void setDrive(float u) { pulseWriteUs(PIN_DRIVE, ESC_NEUTRAL_US + (int)(constrain(u, -1.0f, 1.0f) * ESC_RANGE_US)); }
void stopMotors() { setDrive(0.0f); setSteerMrad(0); }

void sendFrame(uint8_t type, const uint8_t* p, size_t n) {
  static uint8_t buf[HEADER_LEN + MAX_PAYLOAD + CRC_LEN];
  size_t len = encode_frame(type, txSeq++, p, n, buf, sizeof buf);
  if (!len) return;
#if USE_WIFI
  if (replyOverUdp && havePhoneIp) {
    udp.beginPacket(phoneIp, UDP_PORT_OUT);
    udp.write(buf, len);
    udp.endPacket();
    return;
  }
#endif
  Serial.write(buf, len);
}

void handleCmd(uint8_t seq, const uint8_t* p, size_t n) {
  Cmd c;
  if (!decode_cmd(p, n, c)) return;
  lastCmdMs = millis();
  lastCmdSeq = seq;
  if (c.flags & CMD_ESTOP) { estop = true; armed = false; stopMotors(); return; }
  if (!(c.flags & CMD_ARM)) { armed = false; cmdV = 0; cmdSteer = 0; return; }
  if (estop) return;                                   // latched until reset
  if (watchdogTripped && c.v_mm_s != 0) return;        // re-arm only from v = 0
  watchdogTripped = false;
  armed = true;
  cmdV = constrain(c.v_mm_s, -480, 480);
  cmdSteer = constrain(c.steer_mrad, -620, 620);
}

void pollUsb() {
  while (Serial.available()) {
    if (usbParser.push((uint8_t)Serial.read()) && usbParser.type == MSG_CMD) {
      replyOverUdp = false;
      handleCmd(usbParser.seq, usbParser.payload, usbParser.len);
    }
  }
}

#if USE_WIFI
void pollUdp() {
  static uint8_t pkt[HEADER_LEN + MAX_PAYLOAD + CRC_LEN];
  if (udp.parsePacket() <= 0) return;
  int len = udp.read(pkt, sizeof pkt);
  for (int i = 0; i < len; ++i) {
    if (udpParser.push(pkt[i]) && udpParser.type == MSG_CMD) {
      phoneIp = udp.remoteIP();                        // answer whoever commands us (keep the hotspot private)
      havePhoneIp = true;
      replyOverUdp = true;
      handleCmd(udpParser.seq, udpParser.payload, udpParser.len);
    }
  }
}
#endif

void controlStep() {                                   // 100 Hz: speed from the encoder, PI + feed-forward
  static int32_t lastTicks = 0;
  static float integ = 0.0f;
  noInterrupts();
  int32_t t = encTicks;
  interrupts();
  vMeas = (t - lastTicks) / ENC_TICKS_PER_WHEEL_REV * 2.0f * PI * WHEEL_RADIUS / (CONTROL_PERIOD_MS / 1000.0f);
  lastTicks = t;
  if (!armed) { integ = 0.0f; stopMotors(); return; }
  float vRef = cmdV / 1000.0f;
  float err = vRef - vMeas;
  integ = constrain(integ + err * (CONTROL_PERIOD_MS / 1000.0f), -0.3f, 0.3f);
  setDrive(vRef / TOP_SPEED + 1.5f * err + 3.0f * integ);   // gains are placeholders: tune on the real car
  setSteerMrad(cmdSteer);
}

void sendState() {
  State s;
  s.t_ms = millis();
  float d = cmdSteer / 1000.0f;                        // no steering sensor: report the commanded angle
  float dl = 0.0f, dr = 0.0f, fl = 1.0f, fr = 1.0f, rl = 1.0f, rr = 1.0f;
  if (fabsf(d) > 1e-4f) {                              // Ackermann geometry, like the simulated joints
    float R = WHEEL_BASE / tanf(d);
    dl = atanf(WHEEL_BASE / (R - KINGPIN / 2));
    dr = atanf(WHEEL_BASE / (R + KINGPIN / 2));
    rl = (R - KINGPIN / 2) / R;
    rr = (R + KINGPIN / 2) / R;
    fl = rl / cosf(dl);
    fr = rr / cosf(dr);
  }
  float w = vMeas / WHEEL_RADIUS;                      // one encoder: the 4 wheel speeds are estimated
  const float k[4] = {fl, fr, rl, rr};
  for (int i = 0; i < 4; ++i) s.wheel_crad_s[i] = (int16_t)constrain(w * k[i] * 100.0f, -32000.0f, 32000.0f);
  s.steer_mrad[0] = (int16_t)(dl * 1000.0f);
  s.steer_mrad[1] = (int16_t)(dr * 1000.0f);
  s.v_mm_s = (int16_t)(vMeas * 1000.0f);
  s.battery_mv = (uint16_t)(analogReadMilliVolts(PIN_BATT_ADC) * BATT_DIVIDER);
  s.status = (armed ? ST_ARMED : 0) | (watchdogTripped ? ST_WATCHDOG : 0) | (estop ? ST_ESTOP : 0) |
             (lidarOk ? ST_LIDAR_OK : 0);
  s.last_cmd_seq = lastCmdSeq;
  uint8_t p[22];
  sendFrame(MSG_STATE, p, pack_state(s, p));
}

// Put one LiDAR return into the 256 bins the policy expects: ray k at -pi + k*2*pi/256, CCW, 0 = front.
void addLidarPoint(float angleDeg, uint16_t mm) {
  if (mm == 0) return;                                 // invalid return
  float a = (LIDAR_CLOCKWISE ? -angleDeg : angleDeg) - LIDAR_ZERO_OFFSET_DEG;
  a = fmodf(a + 180.0f, 360.0f);
  if (a < 0) a += 360.0f;                              // now 0..360 = -180..180 deg
  int k = (int)(a / 360.0f * N_RAYS + 0.5f) % N_RAYS;
  if (binMm[k] == 0 || mm < binMm[k]) binMm[k] = mm;   // keep the nearest return in each bin
}

void finishRevolution() {                              // fill gaps from neighbours, then send one SCAN
  for (int k = 0; k < N_RAYS; ++k) {
    uint16_t v = binMm[k];
    if (v == 0) {
      uint16_t a = binMm[(k + N_RAYS - 1) % N_RAYS], b = binMm[(k + 1) % N_RAYS];
      v = (a && b) ? min(a, b) : (a ? a : b);          // sparse bin, not "no return"
    }
    scanMm[k] = v;
  }
  memset(binMm, 0, sizeof binMm);
  static uint8_t p[6 + 2 * N_RAYS];
  sendFrame(MSG_SCAN, p, pack_scan(millis(), scanMm, p));
  lidarOk = true;
}

void readLidar() {
  // TODO: parse the chosen LiDAR's packets from Serial2 and call addLidarPoint(angle_deg, distance_mm) for every
  // point, then finishRevolution() when the angle wraps past 360 deg. LD06/LD19 send 47-byte packets
  // (0x54 0x2C, speed, start angle, 12 x (distance mm, intensity), end angle, timestamp, CRC8); RPLIDAR C1
  // needs the SCAN command first. Check the packet CRC as the datasheet describes.
  while (Serial2.available()) Serial2.read();
}

void setup() {
  pulseInit(PIN_DRIVE);
  pulseInit(PIN_STEER_SERVO);
  stopMotors();                                        // neutral before anything else
  Serial.setRxBufferSize(2048);
  Serial.begin(USB_BAUD);
  Serial2.begin(LIDAR_BAUD, SERIAL_8N1, PIN_LIDAR_RX, PIN_LIDAR_TX);
  pinMode(PIN_ENC_A, INPUT);
  pinMode(PIN_ENC_B, INPUT);
  attachInterrupt(digitalPinToInterrupt(PIN_ENC_A), encIsr, RISING);
  memset(binMm, 0, sizeof binMm);
#if USE_WIFI
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  udp.begin(UDP_PORT_IN);
#endif
}

void loop() {
  pollUsb();
#if USE_WIFI
  pollUdp();
#endif
  readLidar();
  uint32_t now = millis();
  if (armed && now - lastCmdMs > WATCHDOG_MS) {        // watchdog: phone silent for 0.5 s
    armed = false;
    watchdogTripped = true;
    stopMotors();
  }
  if (now - lastCtrlMs >= CONTROL_PERIOD_MS) { lastCtrlMs = now; controlStep(); }
  if (now - lastStateMs >= STATE_PERIOD_MS) { lastStateMs = now; sendState(); }
}
