# عقل الروبوت على موبايل أندرويد بدل Raspberry Pi

دليل خطوة بخطوة. الشرح بالعربي والأوامر بالإنجليزي كما تُكتب.

> **الحالة (2026-12-07): لا شيء هنا جُرِّب على موبايل حقيقي، ولا على ESP32، ولا على الروبوت.**
> كل خطوة مكتوب عليها **untested** لم تُجرَّب بعد. الذي جُرِّب فعلاً، على الكمبيوتر فقط:
> - نسخة NumPy من الشبكة (`actor_numpy.py`) تعطي نفس أفعال PyTorch: أكبر فرق 1.9e-06 في 30 خطوة مع الذاكرة (على جهاز Saad).
> - البروتوكول بين الموبايل والـ ESP32: `test_protocol.py` نجح، ونسخة C++ (`esp32_bridge/brain_protocol.h`) تكتب نفس البايتات بالضبط.
> - حلقة التحكم كاملة (`phone_brain.py --link sim`) مع ESP32 وهمي داخل البرنامج نفسه.

## المحتويات

1. [لماذا موبايل بدل Pi، وماذا نشتري](#1-لماذا-موبايل-بدل-pi-وماذا-نشتري)
2. [التوصيل](#2-التوصيل)
3. [تجهيز Termux على الموبايل](#3-تجهيز-termux-على-الموبايل)
4. [نقل الملفات وتشغيل bench_phone.py](#4-نقل-الملفات-وتشغيل-bench_phonepy)
5. [حلقة التحكم على الموبايل](#5-حلقة-التحكم-على-الموبايل-phone_brainpy)
6. [البروتوكول بالبايت](#6-البروتوكول-بالبايت)
7. [مدخلات الشبكة: كيف تُبنى](#7-مدخلات-الشبكة-كيف-تبنى)
8. [برنامج الـ ESP32 (مخطط)](#8-برنامج-الـ-esp32-مخطط)
9. [البديل: Wi-Fi UDP](#9-البديل-wi-fi-udp)
10. [الأمان: الـ watchdog وترتيب أول تشغيل](#10-الأمان-الـ-watchdog-وترتيب-أول-تشغيل)
11. [حل المشاكل](#11-حل-المشاكل)
12. [ما زال ناقصاً](#12-ما-زال-ناقصاً)

### الملفات في هذا المجلد

| الملف | ماذا يفعل | الحالة |
|---|---|---|
| `actor_numpy.py` | شبكة الـ actor (v2) بـ NumPy فقط، بدون PyTorch | يطابق PyTorch على الكمبيوتر |
| `export_numpy_weights.py` | يحوّل checkpoint إلى `actor_weights.npz` و`reference_io.npz` ويتأكد من التطابق (يعمل على الكمبيوتر) | جُرِّب على Saad |
| `bench_phone.py` | على الموبايل: يتأكد أن الحساب مطابق ويقيس زمن الخطوة | جُرِّب على الكمبيوتر فقط، **untested** على الموبايل |
| `brain_protocol.py` | البروتوكول بـ Python | مُختبر بـ `test_protocol.py` |
| `test_protocol.py` | اختبارات البروتوكول، ومقارنة مع نسخة C++ (يحتاج `g++`) | نجح |
| `phone_brain.py` | حلقة التحكم: حساسات من الـ ESP32، أوامر للمواتير، والشبكة في المنتصف | `--link sim` فقط؛ `usb` و`udp` و`serial` **untested** |
| `run_usb.sh` | يشغّل `phone_brain.py` عن طريق `termux-usb` | **untested** |
| `esp32_bridge/brain_protocol.h` | نفس البروتوكول بـ C++ للـ ESP32 (بدون heap) | مُختبر على الكمبيوتر بـ g++ |
| `esp32_bridge/host_test.cpp` | برنامج صغير يختبر الـ header على الكمبيوتر | نجح |
| `esp32_bridge/esp32_bridge.ino` | مخطط برنامج الـ ESP32 | **لم يُترجم (compile) أبداً**، untested |
| `actor_weights.npz`, `reference_io.npz` | الأوزان (11.2 MB) والمرجع؛ خارج git | تُولَّد بـ `export_numpy_weights.py` |

---

## 1. لماذا موبايل بدل Pi، وماذا نشتري

**الفكرة:** الموبايل هو "العقل" (يشغّل الشبكة كل 0.3 ثانية)، والـ ESP32 هو "الجسم" (يحرك المواتير ويقرأ الـ LiDAR والـ encoder). يتكلمان عبر كابل USB-OTG، والبديل Wi-Fi UDP.

**لماذا الموبايل:**
- الـ Pi غالٍ على الفريق، وعمر عنده Samsung Galaxy M62 أصلاً (Exynos 9825 بثمانية أنوية، 8 GB RAM، بطارية 7000 mAh). يعني العقل تكلفته تقريباً صفر.
- الشبكة تحتاج NumPy فقط (62 مصفوفة، 11.2 MB). لا PyTorch ولا GPU.
- في الموبايل حساس جاذبية (gravity sensor) يعطينا مدخل الميل (tilt) مباشرة، فلا نحتاج IMU منفصل.
- فيه Wi-Fi hotspot للبديل، وشاشة لرؤية الـ log، وبطارية خاصة به: لو بطارية الروبوت انطفأت يبقى العقل شغّالاً.

**ما لا يستطيعه الموبايل:** ليس فيه أطراف GPIO ولا PWM ولا UART. لذلك الـ ESP32 يتولى كل ما يحتاج توقيتاً دقيقاً: نبضات المواتير والسيرفو، عدّ الـ encoder، قراءة الـ LiDAR، والـ watchdog. وأندرويد قد يوقف التطبيقات في الخلفية، والحل في القسم 3.

**هل الموبايل سريع بما يكفي؟** الشبكة تُسأل كل 0.3 ثانية، فالميزانية حوالي 300 ms للخطوة:

| الجهاز | NumPy / BLAS | زمن الخطوة (median) |
|---|---|---|
| لابتوب الفريق i7-10850H | OpenBLAS، thread واحد | 31 ms |
| Saad: Ryzen 5 5600 داخل WSL2 | `libblas3` البطيئة (ليست OpenBLAS) | 86.6 ms (أسوأ 89.9) |
| Galaxy M62 (Exynos 9825) | OpenBLAS من Termux | **untested**: لم يُقس بعد. تخميننا 60–150 ms |

`bench_phone.py` (القسم 4) يجيب على هذا السؤال في دقيقة. لو جاء الزمن تحت 150 ms فالموبايل مناسب.

### ماذا نشتري

| القطعة | المواصفات | ملاحظة |
|---|---|---|
| ESP32 DevKit V1 | ESP32-WROOM-32، وشريحة USB نوعها **CP2102** (مكتوب عليها CP2102 بجانب منفذ USB) | كود الموبايل يكلّم شريحة CP210x فقط. لوحات CH340 أو CH9102 تحتاج كوداً آخر (أو استخدم Wi-Fi) |
| محوّل USB-OTG | USB-C ذكر → USB-A أنثى | الـ M62 يدعم OTG |
| كابل USB **بيانات** قصير | USB-A → micro-USB (أو USB-C، حسب منفذ اللوحة)، 30 سم أو أقل | كابلات الشحن فقط لن تعمل |
| LiDAR ثنائي الأبعاد بمنفذ UART | LDROBOT LD06 أو LD19 (230400 baud)، أو SLAMTEC RPLIDAR C1 (460800) | راجع "LiDAR" في القسم 12 قبل الشراء |
| محول buck من بطارية الروبوت إلى 5V، 2A أو أكثر | للـ LiDAR والسيرفو | |
| مقاومتان 100k و22k | مقسم جهد لقراءة جهد البطارية | |
| مفتاح فصل (kill switch) | يقطع كهرباء المواتير يدوياً | **إجباري** |
| encoder على عجلة خلفية | quadrature، قناتان A و B | لو الروبوت ليس فيه واحد |
| حامل موبايل ثابت | | اتجاه الموبايل يحدد `--mount` (القسم 7) |

برنامج الـ ESP32 المرفق يفترض قيادة على طريقة سيارات الـ RC: ESC للموتور الخلفي وسيرفو للتوجيه (نبضات 50 Hz). لو الروبوت يستعمل H-bridge (مثل BTS7960)، غيّر دالة الموتور في الـ `.ino`.

---

## 2. التوصيل

```text
 [Galaxy M62] --USB-C--[OTG adapter]--USB-A--[USB data cable]--micro-USB--[ESP32 DevKit (CP2102)]
                         (5 V and data come from the phone)                     |
                                                                                |  GPIO16 (RX2) <---- LiDAR TX
 [Robot battery] --+--> [kill switch] --> [ESC] --> drive motor                 |  GPIO17 (TX2) ----> LiDAR RX (not needed for LD06/LD19)
                   |                        \_____ signal <-------------------- |  GPIO25
                   +--> [buck 5 V] --> steering servo (+5 V)                    |
                   |                        \_____ signal <-------------------- |  GPIO13
                   |                   +--> LiDAR (+5 V)                        |
                   |                                    encoder A, B ---------> |  GPIO34, GPIO35 (10k pull-up to 3.3 V)
                   +--> [100k]--+--[22k]--> GND                                 |
                                +-------------------------------------------->  |  GPIO36 (battery voltage)
 GND of battery, ESC, servo, buck, LiDAR, encoder ===================== common ground ===== ESP32 GND
```

| طرف الـ ESP32 | يوصل إلى | ملاحظة |
|---|---|---|
| منفذ USB | الموبايل عبر OTG | كهرباء 5V + بيانات 921600 baud |
| GPIO16 (RX2) | TX الخاص بالـ LiDAR | جهد 3.3V |
| GPIO17 (TX2) | RX الخاص بالـ LiDAR | LD06/LD19 لا تحتاجه |
| GPIO13 | إشارة سيرفو التوجيه | |
| GPIO25 | إشارة الـ ESC | |
| GPIO34, GPIO35 | encoder A و B | أطراف إدخال فقط: ضع مقاومة pull-up 10k إلى 3.3V |
| GPIO36 (VP) | منتصف مقسم الجهد 100k/22k | |
| GND | أرضي البطارية والـ ESC والسيرفو والـ LiDAR | **أرضي مشترك** |

**قواعد الكهرباء:**
1. **الـ ESP32 يأخذ كهرباءه من الموبايل** عبر كابل OTG. يسحب حوالي 100–250 mA (أكثر قليلاً مع Wi-Fi)، والموبايل يتحمل ذلك.
2. **المواتير والسيرفو والـ LiDAR من بطارية الروبوت** (عبر الـ ESC والـ buck)، وليس من طرف 5V في الـ ESP32. لو سحبت منه تياراً كبيراً قد يقطع الموبايل منفذ الـ OTG.
3. **أرضي مشترك:** GND الخاص بالـ ESP32 يُوصل بأرضي البطارية. بدونه الإشارات بلا مرجع: السيرفو يرتعش وبيانات الـ LiDAR تفسد.
4. **لا توصل 5V الخاص بالـ buck أو الـ BEC إلى طرف 5V/VIN في الـ ESP32** ما دام كابل الموبايل موصولاً، وإلا دخل التيار عكسياً إلى الموبايل. وصّل الأرضي والإشارة فقط.
5. مقسم الجهد 100k (أعلى) و22k (أسفل): جهد الطرف = جهد البطارية × 22/122. بطارية 2S (8.4V كحد أقصى) تعطي 1.51V، و3S (12.6V) تعطي 2.27V، وكلاهما أقل من 3.3V. لبطارية 4S أو أكبر غيّر المقاومات. قراءة الـ ADC في الـ ESP32 غير خطية: اضبطها (calibrate) بفولتميتر.
6. **مفتاح الفصل** على كهرباء المواتير قبل أي تجربة.

### USB بدون root: كيف يصل Termux إلى الـ ESP32 (untested)

- أندرويد لا يعطي التطبيقات وصولاً مباشراً لـ `/dev/ttyUSB0`. الأمر `termux-usb` (من Termux:API) يطلب الإذن من أندرويد (نافذة "Allow")، ثم يشغّل برنامجنا ويعطيه **file descriptor** مفتوحاً للجهاز.
- مكتبة libusb تستطيع العمل على هذا الـ fd مباشرة (`libusb_wrap_sys_device`) بدون root.
- المطلوب في المهمة كان pyusb، لكن pyusb ليس فيها دالة تأخذ fd جاهزاً؛ هي تبحث عن الأجهزة بنفسها، وأندرويد يمنع ذلك. لذلك `phone_brain.py` يستدعي libusb-1.0 مباشرة عبر `ctypes`، وهي نفس المكتبة التي تستعملها pyusb من الداخل، ولا يحتاج `pip install`. بديل لم نجربه: حزمة `libusb1` في Python (`usb1.USBContext().wrapSysDevice(fd)`).
- شريحة CP2102 تحتاج بضعة أوامر تحكم (vendor requests) لضبط السرعة، والكود يرسلها: `IFC_ENABLE`، و`SET_BAUDRATE` على 921600، و`SET_LINE_CTL` على 8N1، و`SET_MHS` بحيث يكون DTR وRTS غير نشطين فلا يعمل الـ ESP32 reset، ثم `PURGE`.

---

## 3. تجهيز Termux على الموبايل

(كل هذا القسم **untested** على الـ M62.)

1. ثبّت **Termux** و **Termux:API** من نفس المصدر، والأفضل F-Droid (<https://f-droid.org/packages/com.termux/> و <https://f-droid.org/packages/com.termux.api/>). لو خلطت مصدرين (مثلاً Termux من Google Play و Termux:API من F-Droid) فلن تعمل أوامر `termux-*`، لأن التوقيع مختلف.
2. داخل Termux:

```bash
pkg update && pkg upgrade
pkg install python python-numpy libusb termux-api
termux-setup-storage
```

`termux-setup-storage` يطلب إذن الملفات وينشئ `~/storage/downloads`.

3. إعدادات Samsung حتى لا يقتل أندرويد البرنامج: **Settings → Apps → Termux → Battery → Unrestricted**، ونفس الشيء لـ Termux:API.
4. قبل كل تشغيل للروبوت:

```bash
termux-wake-lock
```

هذا يُبقي المعالج يعمل والشاشة مطفأة. بعد الانتهاء: `termux-wake-unlock`.

5. فحوص سريعة:

```bash
python -c "import numpy; print(numpy.__version__); numpy.show_config()"   # look for openblas
termux-sensor -l                     # the list should contain a gravity sensor
termux-sensor -s gravity -n 3        # 3 readings; phone flat on a table: z close to 9.8
termux-usb -l                        # with the ESP32 plugged in: ["/dev/bus/usb/001/002"] or similar
```

---

## 4. نقل الملفات وتشغيل bench_phone.py

### على الكمبيوتر (مرة واحدة)

ملفات `.npz` ليست في git. لو غير موجودة، ولِّدها من الـ checkpoint:

```bash
cd ~/my_bot_rl && source environment/activate_rl.sh
python tools/phone/export_numpy_weights.py ros2_ws/src/my_bot_rl/checkpoints/best_actor.pt
```

هذا يكتب `tools/phone/actor_weights.npz` و`tools/phone/reference_io.npz` ويطبع `30-step rollout vs PyTorch: max |action diff| = ...`.
الموجودة حالياً على Saad مولّدة من `best_actor.pt`، وتأكدنا بإعادة التوليد أنها مطابقة بالبايت. لتجربة `phase7_passed_50pct.pt` بدلاً منه، ولِّد الملفين منه. انقل الملفين دائماً معاً: `reference_io.npz` مرتبط بالأوزان التي وُلِّد معها.

### النقل إلى الموبايل

الملفات المطلوبة على الموبايل: `actor_numpy.py`، `actor_weights.npz`، `reference_io.npz`، `bench_phone.py`، `brain_protocol.py`، `phone_brain.py`، `run_usb.sh`.

طريقة (أ): بكابل و adb (من الكمبيوتر):

```bash
cd ~/my_bot_rl/tools/phone
adb push actor_numpy.py actor_weights.npz reference_io.npz bench_phone.py brain_protocol.py phone_brain.py run_usb.sh /sdcard/Download/robot/
```

طريقة (ب): عبر Wi-Fi (الكمبيوتر والموبايل على نفس الشبكة):

```bash
cd ~/my_bot_rl/tools/phone && python3 -m http.server 8000      # on the PC
```

```bash
mkdir -p ~/storage/downloads/robot && cd ~/storage/downloads/robot          # in Termux
for f in actor_numpy.py actor_weights.npz reference_io.npz bench_phone.py brain_protocol.py phone_brain.py run_usb.sh; do curl -O http://PC_IP:8000/$f; done
```

(استبدل `PC_IP` بعنوان الكمبيوتر. أوقف `http.server` بعدها بـ Ctrl+C.)

ثم في Termux انسخها إلى مجلد Termux الخاص، لأن مجلد التنزيلات لا يسمح بتشغيل السكربتات:

```bash
mkdir -p ~/robot && cp ~/storage/downloads/robot/* ~/robot/ && chmod +x ~/robot/run_usb.sh
cd ~/robot
```

### التشغيل

```bash
python bench_phone.py
OPENBLAS_NUM_THREADS=1 python bench_phone.py
OPENBLAS_NUM_THREADS=2 python bench_phone.py
```

مثال النتيجة على Saad (كمبيوتر، ليس موبايل):

```text
[1] match vs PyTorch over 30 steps: max diff 1.9e-06 -> OK
[2] x86_64 numpy 1.26.4: median 86.6 ms, worst 89.9 ms per step (budget: 300 ms)
```

على الموبايل السطر الثاني سيبدأ بـ `aarch64`.

| السطر | نجاح | فشل | المعنى |
|---|---|---|---|
| `[1] ... -> OK` | `OK`، والفرق عادة حوالي 2e-06 | `MISMATCH` | حساب الموبايل لا يطابق PyTorch: الملفان من عمليتي توليد مختلفتين، أو NumPy مكسورة. أعد توليد الملفين معاً |
| `[2] median X ms` | أقل من 150 ms جيد، وأقل من 100 ms ممتاز | أكثر من 250 ms | بطيء: باقي الحلقة (صورة العمق من الـ LiDAR وغيرها) يحتاج وقتاً أيضاً. جرّب `OPENBLAS_NUM_THREADS=1` أو `2`، وأغلق التطبيقات الأخرى، واشحن الموبايل (يبطئ المعالج عند الحرارة) |

اكتب نتيجة الـ M62 في جدول القسم 1.

---

## 5. حلقة التحكم على الموبايل (phone_brain.py)

```bash
python phone_brain.py --link sim --goal 5.5 0.5 --seconds 45                 # no hardware (tested on a PC)
GOAL_X=3 GOAL_Y=0 termux-usb -r -e ./run_usb.sh /dev/bus/usb/001/002          # USB-OTG (untested)
python phone_brain.py --link udp --esp32-ip 192.168.43.50 --goal 3 0          # Wi-Fi (untested)
python phone_brain.py --link serial --port /dev/ttyUSB0 --goal 1 0 --speed-scale 0.5   # ESP32 on a laptop (untested)
```

| الخيار | المعنى |
|---|---|
| `--link usb/udp/serial/sim` | طريقة الاتصال بالـ ESP32. `sim` = ESP32 وهمي داخل البرنامج: سيارة في غرفة 8×6 m فيها صندوقان |
| `--goal X Y` | الهدف بالمتر **بالنسبة لمكان الروبوت عند بدء البرنامج**: X للأمام، Y لليسار |
| `--depth lidar/none` | مصدر صورة العمق: `lidar` يرسمها من الـ LiDAR (تجريبي، القسم 7)، و`none` صورة أصفار |
| `--mount flat/upright` | اتجاه تركيب الموبايل (القسم 7) |
| `--no-tilt` | اعتبر الأرض مستوية ولا تقرأ الحساس |
| `--speed-scale 0.5` | اضرب كل أمر سرعة في 0.5 (لأول التجارب على الأرض) |
| `--seconds 120` | أقصى مدة |
| `--log brain_log.csv` | ملف السجل |
| `--weights` | ملف الأوزان (الافتراضي `actor_weights.npz` بجانب السكربت) |
| `--esp32-ip`, `--port`, `--baud` | عنوان الـ ESP32 في Wi-Fi، أو منفذ الـ serial، والسرعة (921600) |

### التوقيت (نفس التدريب بالضبط)

- **كل 0.1 ثانية (sub-step):** يأخذ زوجاً (motor, steer) ويمرّره على حدود التغيير (slew) وعلى منظّم الميل، ثم يرسل أمر `CMD` للـ ESP32. هذا 10 أوامر في الثانية.
- **كل 3 sub-steps (0.3 ثانية):** خطوة واحدة للشبكة: المدخلات الخمسة + الذاكرة ← 6 أرقام = 3 أزواج (motor, steer) للـ 0.3 ثانية القادمة.
- حدود التغيير كما في المحاكاة: الموتور يتغير 0.35 على الأكثر كل 0.1 ثانية، والتوجيه 0.25 rad. السرعة = motor × tilt_scale × 0.48 m/s، والتوجيه محصور في ±0.62 rad.

```text
 ESP32 --STATE 50 Hz--> parser --> odometry (x, y, yaw) --> goal in robot frame
 ESP32 --SCAN  10 Hz--> parser --> latest 256 ranges     --> depth image from LiDAR
 phone gravity sensor -----------> tilt
 every 0.3 s: [depth, lidar, goal, tilt, proprio] + memory --> actor.step --> 3 x (motor, steer)
 every 0.1 s: next pair --> slew limits + tilt governor --> CMD (v, steer, ARM) --> ESP32
```

**يتوقف البرنامج عندما:** يصل للهدف (أقل من 0.62 m حسب الـ odometry)، أو تنتهي `--seconds`، أو Ctrl+C. عند الخروج يرسل 3 أوامر إيقاف (`v = 0`, `ARM = 0`).

**السجل `brain_log.csv`:** الأعمدة `t, x, y, yaw, goal_bx, goal_by, v_cmd, steer_cmd, policy_ms, scan_age, state_age`، سطر كل 0.1 ثانية. افتحه بعد كل تجربة: `policy_ms` يبيّن سرعة الموبايل الحقيقية، و`scan_age` و`state_age` يبيّنان تأخر الحساسات.

---

## 6. البروتوكول بالبايت

نفس البايتات تمر على USB (CP2102، 921600 8N1) وعلى Wi-Fi UDP (كل frame في datagram واحد). كل الأرقام little-endian. التعريف الكامل في `brain_protocol.py`، ونسخة C++ في `esp32_bridge/brain_protocol.h`.

### شكل الـ frame

| offset | الحجم | الحقل |
|---|---|---|
| 0 | 1 | `0xAA` (sync 1) |
| 1 | 1 | `0x55` (sync 2) |
| 2 | 1 | `type`: نوع الرسالة |
| 3 | 1 | `seq`: عدّاد المرسل 0..255 ثم يلف |
| 4 | 2 | `len`: طول الـ payload N (حتى 1024) |
| 6 | N | `payload` |
| 6+N | 2 | `crc`: CRC-16/CCITT-FALSE (poly 0x1021، init 0xFFFF، بدون reflection وبدون xorout) على البايتات من 2 إلى 5+N |

قيمة الفحص: CRC للنص `"123456789"` = `0x29B1`. حجم الـ frame = payload + 8. المستقبل يتجاهل البايتات حتى يجد `AA 55`، ويرمي أي frame خطأ في الـ CRC ويكمل.

### الرسائل

| type | الاسم | الاتجاه | المعدل | payload |
|---|---|---|---|---|
| `0x01` | CMD | موبايل → ESP32 | 10 Hz | 6 بايت `<hhBB` |
| `0x10` | STATE | ESP32 → موبايل | 50 Hz | 22 بايت `<I4h2hhHBB` |
| `0x11` | SCAN | ESP32 → موبايل | دورة LiDAR واحدة (5–10 Hz) | 518 بايت `<IH256H` |
| `0x20` | TEXT | الاتجاهين، نادراً | — | نص UTF-8 للتشخيص |

**CMD** (6 بايت):

| الحقل | النوع | المعنى |
|---|---|---|
| `v_mm_s` | int16 | السرعة للأمام mm/s، محصورة في ±480 (= 0.48 m/s) |
| `steer_mrad` | int16 | زاوية التوجيه mrad، موجب = يسار، محصورة في ±620 |
| `flags` | uint8 | bit0 `ARM` (المواتير مسموحة)، bit1 `ESTOP` (قف الآن وثبّت التوقف) |
| `reserved` | uint8 | 0 |

**STATE** (22 بايت):

| الحقل | النوع | المعنى |
|---|---|---|
| `t_ms` | uint32 | `millis()` في الـ ESP32 |
| `wheel_crad_s[4]` | int16 ×4 | سرعة العجلات FL, FR, RL, RR بوحدة 0.01 rad/s، موجب = للأمام |
| `steer_mrad[2]` | int16 ×2 | زاوية العجلة الأمامية اليسرى واليمنى (مقاسة أو محسوبة) mrad |
| `v_mm_s` | int16 | السرعة المقاسة mm/s |
| `battery_mv` | uint16 | جهد البطارية mV |
| `status` | uint8 | bit0 `ARMED`، bit1 `WATCHDOG` (توقف بسبب الـ watchdog)، bit2 `ESTOP`، bit3 `LIDAR_OK` |
| `last_cmd_seq` | uint8 | `seq` آخر CMD قبله الـ ESP32 |

**SCAN** (518 بايت):

| الحقل | النوع | المعنى |
|---|---|---|
| `t_ms` | uint32 | وقت نهاية الدورة |
| `n_rays` | uint16 | دائماً 256 |
| `range_mm[256]` | uint16 ×256 | الشعاع k في الزاوية `-pi + k*2*pi/256` عكس عقارب الساعة، والزاوية 0 = الأمام (k = 128). القيمة 0 = لا انعكاس |

**عرض النطاق:** STATE حوالي 1.5 kB/s، وSCAN حوالي 5.3 kB/s، وCMD حوالي 0.14 kB/s. الكابل على 921600 baud يحمل حوالي 92 kB/s، فنستعمل أقل من 8% منه.

---

## 7. مدخلات الشبكة: كيف تُبنى

نفس ما يفعله `env/nav_env.py` و`scripts/policy_node.py` في المحاكاة. أي اختلاف هنا يعني أن الشبكة ترى عالماً لم تتدرب عليه.

| المدخل | الشكل | على الموبايل | في المحاكاة |
|---|---|---|---|
| depth | 128×128 uint8 | `depth_from_lidar()` (تجريبي) أو أصفار | كاميرا عمق في Gazebo: hfov 1.05 rad، ارتفاع 0.13 m، 0.175 m أمام الـ LiDAR |
| lidar | 256 رقماً بالمتر | من رسالة SCAN | `gpu_lidar` بـ 256 شعاعاً |
| goal | 2 | الهدف ناقص الموقع من الـ odometry، مُدار إلى إطار الروبوت | من موقع Gazebo |
| tilt | 2 | حساس الجاذبية في الموبايل | من وضع الروبوت |
| proprio | 16 | الأفعال السابقة + رسالة STATE | من الـ joints |
| memory | 4×256 | تنتقل من خطوة لخطوة، وتبدأ أصفاراً عند تشغيل البرنامج | نفس الشيء |

**depth:** الترميز `255 * exp(-0.8 * (d - 0.1))` للمسافات من 0.1 إلى 10 m. الأقرب من 0.1 m يصبح 255، والأبعد من 10 m أو غير الصالح يصبح 0. الموبايل ليس فيه كاميرا عمق، لذلك `--depth lidar` يرسم الصورة التي كانت ستراها الكاميرا لو كان كل انعكاس LiDAR جداراً رأسياً ارتفاعه 1 m على أرض مستوية. هذا صحيح تقريباً في متاهات الصناديق (فرع `native-maps`) وغير صحيح في الأماكن المزدحمة. **untested على بيانات حقيقية.**

**lidar:** الشعاع k في الزاوية `-pi + k*2*pi/256` (عكس عقارب الساعة، k = 128 للأمام). المسافة تُحصر بين 0.15 و12 m: لا انعكاس (0) يصبح 12، والأقرب من 0.15 يصبح 0.15.

**goal:** `--goal X Y` بالنسبة لمكان البداية. كل رسالة STATE تحدّث الموقع بالـ odometry (نموذج الدراجة: السرعة المقاسة وزاوية التوجيه المتوسطة)، ثم يُدار الفرق إلى إطار الروبوت (x للأمام، y لليسار). الـ odometry تنجرف مع الوقت (القسم 12).

**tilt:** متجه "الأعلى" الذي يقرؤه حساس الجاذبية في أندرويد، بعد تحويله لمحاور الروبوت (x أمام، y يسار، z أعلى) ثم قسمته على طوله:
`tilt = [g_x, g_y] = [-sin(pitch), sin(roll)*cos(pitch)]` و`cos_tilt = g_z`. الـ `cos_tilt` يبطئ الروبوت على المنحدرات: `tilt_scale = clip(1 - theta, 0.5, 1)`.
- `--mount flat`: الموبايل نائم والشاشة للأعلى، والحافة العلوية للشاشة تجاه مقدمة الروبوت.
- `--mount upright`: الموبايل واقف والشاشة للخلف (الكاميرا الخلفية تنظر للأمام).
لأي تركيب آخر أضف سطراً في `TiltSensor.MOUNTS`. تأكد بوضع الروبوت على أرض مستوية: يجب أن يكون الـ tilt قريباً من (0, 0).

**proprio (16 رقماً، كلها محصورة في ±3):**

| index | القيمة |
|---|---|
| 0–5 | الأزواج الثلاثة السابقة من الشبكة: `m1, d1/0.62, m2, d2/0.62, m3, d3/0.62` |
| 6 | آخر motor نُفّذ (بعد حد التغيير) |
| 7 | آخر steer نُفّذ / 0.62 |
| 8 | آخر سرعة مأمورة / 0.48 |
| 9 | آخر سرعة دوران `w = v*tan(steer)/0.28` / 1.5 |
| 10–13 | سرعات العجلات FL, FR, RL, RR (rad/s) / 10، من STATE |
| 14–15 | زاوية العجلة الأمامية اليسرى واليمنى (rad) / 0.65، من STATE |

**memory:** مصفوفة 4×256 تخرج من كل خطوة وتدخل في التالية. لا تُصفَّر أثناء المحاولة، بل عند بدء البرنامج فقط.

**ثوابت الروبوت المنسوخة من المحاكاة** (أعلى `phone_brain.py`): قاعدة العجلات 0.28 m، والمسافة بين محوري التوجيه 0.30 m، ونصف قطر العجلة 0.055 m، وأقصى سرعة 0.48 m/s، وأقصى توجيه 0.62 rad، والوصول للهدف عند 0.62 m. لو الروبوت الحقيقي مختلف كثيراً فالشبكة تحتاج تدريباً على أبعاده.

---

## 8. برنامج الـ ESP32 (مخطط)

`esp32_bridge/esp32_bridge.ino` **مخطط فقط: لم يُترجم ولم يُرفع على لوحة.** توقّع أخطاء compile بسيطة. الجزء المُختبر منه هو `brain_protocol.h` فقط.

**البناء:** Arduino IDE 2، ثم Boards Manager ← "esp32 by Espressif Systems" إصدار 3.x، ثم اللوحة "ESP32 Dev Module". افتح `esp32_bridge.ino` (الملف `brain_protocol.h` بجانبه في نفس المجلد) واضغط Upload. الكود يستعمل `ledcAttach` من الإصدار 3.x؛ في الإصدار 2.x استعمل `ledcSetup` و`ledcAttachPin`.

**الهيكل:**
- `setup()`: يفتح `Serial` على 921600 (USB للموبايل) و`Serial2` للـ LiDAR، ويضع المواتير في الوضع المحايد، ويركّب interrupt للـ encoder، ويشغّل Wi-Fi لو `USE_WIFI 1`.
- `loop()`:
  - يقرأ بايتات USB ثم `Parser` ثم `handleCmd()`، ومثلها من UDP لو مفعّل.
  - `readLidar()`: يقرأ نقاط الـ LiDAR ويجمعها في 256 خانة. **هذه الدالة فارغة (TODO): لازم تكتب قارئ الحزم حسب الـ LiDAR الذي ستشتريه.**
  - كل 10 ms: حلقة سرعة PI + feed-forward من الـ encoder إلى الـ ESC.
  - كل 20 ms: `sendState()` (50 Hz).
  - الـ watchdog: 500 ms بدون CMD صالح ← توقف.
- `handleCmd()`: إن كان `ESTOP` يثبّت التوقف حتى reset. بدون `ARM` يضع المواتير في المحايد. بعد توقف الـ watchdog لا يعود للحركة إلا بأمر سرعته 0.
- `sendState()`: سرعة العجلات الأربع وزاويتا التوجيه اليسرى واليمنى تُحسب بهندسة Ackermann من الـ encoder الخلفي وأمر السيرفو، لأن الروبوت ليس فيه حساس لكل عجلة.
- `addLidarPoint(angle_deg, distance_mm)` و`finishRevolution()`: تحويل الزاوية إلى عكس عقارب الساعة (`LIDAR_CLOCKWISE`)، وإضافة `LIDAR_ZERO_OFFSET_DEG`، والاحتفاظ بأقرب نقطة في كل خانة، وملء الخانات الفارغة المنفردة من جيرانها، ثم إرسال SCAN.

**يجب ضبطه على الروبوت الحقيقي:**

| الثابت | الافتراضي | كيف تضبطه |
|---|---|---|
| `SERVO_CENTER_US`, `SERVO_US_PER_RAD` | 1500, 800 | العجلات مستقيمة عند المركز، و+0.62 rad = أقصى يسار |
| `ESC_NEUTRAL_US`, `ESC_RANGE_US` | 1500, 400 | حسب الـ ESC (بعضها يحتاج معايرة عند التشغيل) |
| `ENC_TICKS_PER_WHEEL_REV` | 360 | لف العجلة لفة واحدة باليد وعدّ النبضات |
| `WHEEL_RADIUS`, `WHEEL_BASE`, `KINGPIN` | 0.055, 0.28, 0.30 | قِسها على الروبوت (نفس قيم المحاكاة حالياً) |
| `LIDAR_BAUD` | 230400 | LD06/LD19: 230400، RPLIDAR C1: 460800 |
| `LIDAR_CLOCKWISE`, `LIDAR_ZERO_OFFSET_DEG` | 1, 0 | ضع صندوقاً أمام الروبوت: يجب أن يظهر عند k = 128 |
| `WIFI_SSID`, `WIFI_PASS` | `robot-hotspot`, `change-me` | لو استعملت Wi-Fi فقط |

لـ LD06/LD19: الحزمة 47 بايت تبدأ بـ `0x54 0x2C`، وفيها 12 نقطة (مسافة mm + شدة)، وزاوية بداية ونهاية بوحدة 0.01 درجة، وCRC8. الـ RPLIDAR C1 له بروتوكول SLAMTEC المختلف. **راجع الـ datasheet قبل كتابة القارئ.**

---

## 9. البديل: Wi-Fi UDP

(untested)

1. في الـ `.ino`: `#define USE_WIFI 1`، و`WIFI_SSID` و`WIFI_PASS` = بيانات hotspot الموبايل. ارفع البرنامج.
2. شغّل الـ hotspot في الموبايل. الـ ESP32 يتصل به.
3. اعرف عنوان الـ ESP32 من **Settings → Connections → Mobile Hotspot → Connected devices**، أو من الـ Serial Monitor.
4. على الموبايل:

```bash
python phone_brain.py --link udp --esp32-ip 192.168.43.50 --goal 3 0
```

(استبدل العنوان بعنوان الـ ESP32 الحقيقي.)

- الـ ESP32 يستقبل على المنفذ 9750، ويرد على عنوان المرسل على المنفذ 9751. كل frame في datagram واحد، ونفس الـ frames بالضبط.
- في هذا الوضع الـ ESP32 يحتاج كهرباء من buck 5V على بطارية الروبوت (لا يوجد كابل من الموبايل)، والأرضي يصبح مشتركاً تلقائياً.
- Wi-Fi فيه تأخير متقطع (أحياناً 50–200 ms) أكثر من الكابل. الـ watchdog يغطي الانقطاع، لكن USB هو الاختيار الأول.

---

## 10. الأمان: الـ watchdog وترتيب أول تشغيل

**في الـ ESP32:**
- لا CMD صالح لمدة **500 ms** ← المواتير محايد، والتوجيه في المنتصف، والبت `WATCHDOG` في STATE يصبح 1.
- بعدها لا يتحرك إلا بعد أمر **بسرعة 0** (حتى لا يقفز الروبوت فجأة عندما يعود الموبايل).
- `ESTOP` يثبّت التوقف حتى reset.

**في الموبايل:**
- لو آخر SCAN أقدم من 0.5 s أو آخر STATE أقدم من 0.3 s ← يرسل إيقافاً بـ `ARM = 0` وينتظر. لا يقود وهو أعمى.
- لو رأى `WATCHDOG` في STATE ← يرسل `v = 0` مع `ARM` ليعيد التسليح بهدوء.
- لو مات البرنامج أو قتله أندرويد ← تتوقف الأوامر ← يتوقف الـ ESP32 بعد 0.5 s.

**مفتاح الفصل اليدوي ضروري رغم كل ذلك.**

**ترتيب أول تشغيل (العجلات مرفوعة عن الأرض):**
1. الـ ESP32 وحده موصول بلابتوب: ارفع البرنامج، وتأكد من الـ Serial Monitor أنه لا يعيد التشغيل.
2. لابتوب + ESP32 + LiDAR + مواتير، والعجلات في الهواء: `python phone_brain.py --link serial --port /dev/ttyUSB0 --goal 1 0 --depth none --no-tilt --seconds 20` (يحتاج `pip install pyserial`؛ على ويندوز `--port COM5`). تأكد من اتجاه العجلات ومن ظهور الصندوق الأمامي عند k = 128.
3. اسحب كابل USB أثناء الدوران: يجب أن تتوقف العجلات خلال نصف ثانية (اختبار الـ watchdog).
4. نفس الشيء بالموبايل عبر OTG (`run_usb.sh`).
5. على الأرض في مكان مفتوح بـ `--speed-scale 0.5`، وشخص ممسك بمفتاح الفصل.

---

## 11. حل المشاكل

| العَرَض | السبب المحتمل | الحل |
|---|---|---|
| `termux-usb -l` يطبع `[]` | الكابل للشحن فقط، أو OTG لا يعمل، أو الـ ESP32 بدون كهرباء | كابل بيانات آخر؛ جرّب فلاشة USB على نفس الـ OTG؛ تأكد أن ضوء الـ ESP32 يعمل |
| `libusb-1.0 not found` | libusb غير مثبتة | `pkg install libusb` |
| `libusb_wrap_sys_device failed` أو `no USB file descriptor` | البرنامج لم يبدأ عبر `termux-usb -e`، أو الإذن مرفوض | استعمل `termux-usb -r -e ./run_usb.sh ...` واضغط Allow |
| `CP210x request 0x.. failed` | اللوحة شريحتها CH340/CH9102 وليست CP2102 | لوحة CP2102، أو Wi-Fi UDP |
| الـ ESP32 يعيد التشغيل كل ما فتحنا الاتصال | خطوط DTR/RTS، أو هبوط الجهد من الـ OTG | الكود يجعلها غير نشطة؛ جرّب كابلاً أقصر أو USB hub بكهرباء خارجية |
| `[brain] waiting for sensors` | لا SCAN أو لا STATE: سرعة LiDAR خطأ، قارئ الـ LiDAR لم يُكتب، الـ ESP32 لا يرسل | راقب رسائل TEXT؛ جرّب `--link serial` من لابتوب |
| `parser CRC errors` يزيد باستمرار | سرعة baud مختلفة، كابل رديء، تشويش المواتير | نفس الـ baud على الجانبين؛ كابل أقصر؛ أبعد أسلاك المواتير؛ أرضي مشترك |
| الروبوت يلف عكس المطلوب | إشارة التوجيه مقلوبة، أو `LIDAR_CLOCKWISE` / `LIDAR_ZERO_OFFSET_DEG` خطأ، أو `--mount` خطأ | موجب = يسار في التوجيه وفي الـ LiDAR؛ صندوق أمام الروبوت يجب أن يظهر عند k = 128 |
| Termux يتوقف والشاشة مطفأة | توفير البطارية في أندرويد | `termux-wake-lock` + Battery: Unrestricted (القسم 3) |
| `termux-sensor` لا يطبع شيئاً | Termux:API غير مثبت أو من مصدر آخر، أو اسم الحساس مختلف | `termux-sensor -l` لرؤية الأسماء؛ أو `--no-tilt` |
| `bench_phone.py` يقول `MISMATCH` | ملفا `.npz` من عمليتي توليد مختلفتين | أعد التوليد وانقل الملفين معاً |
| الروبوت يصل "للهدف" وهو بعيد عنه | انجراف الـ odometry (انزلاق العجلات، معايرة الـ encoder) | اضبط نبضات اللفة ونصف قطر العجلة؛ مسافات أقصر؛ القسم 12 |

---

## 12. ما زال ناقصاً

1. **مصدر صورة العمق.** الشبكة تدربت بكاميرا عمق 128×128، والموبايل ليس فيه واحدة (كاميرا "depth" في الـ M62 خاصة بتأثير البوكيه وTermux لا يصل إليها). الخيارات:
   - (أ) `--depth lidar`: صورة مرسومة من الـ LiDAR (موجودة، تجريبية). تشبه الحقيقة في الجدران الرأسية فقط، ولا ترى عائقاً أقصر أو أعلى من مستوى الـ LiDAR.
   - (ب) نموذج عمق من صورة واحدة (monocular depth) على الموبايل: يحتاج تطبيق أندرويد (TFLite أو NNAPI)، وثقيل، والمقياس غير مضبوط.
   - (ج) كاميرا عمق صغيرة بـ USB أو ToF: تكلفة وتعريفات.
   - (د) إعادة تدريب الشبكة مع إخفاء الـ depth، أو بصورة مرسومة من الـ LiDAR كما في (أ)، فيتطابق التدريب مع الواقع.
   - أرخص طريق في رأينا: (أ) الآن، ثم (د) بالتدريب على خرائط الصناديق مع نفس الصورة المرسومة.
2. **تحديد الموقع (localization) لمتجه الهدف.** الآن odometry فقط، وتنجرف. الخيارات: scan matching بالـ LiDAR على الموبايل (ICP خفيف)، أو علامة (AprilTag) عند الهدف تراها كاميرا الموبايل، أو ARCore (يحتاج تطبيق أندرويد وليس Termux). الـ GPS خارج المباني دقته 3–5 m، وهذا لا يكفي لهدف نصف قطره 0.62 m.
3. **اختيار الـ LiDAR.** الشبكة تتوقع 256 شعاعاً حتى 12 m، ودورة كل 0.1 s تقريباً. المرشحون (راجع الـ datasheet قبل الشراء):
   - LD06 وLD19: UART بسرعة 230400، مداهما حوالي 12 m، 10 Hz تقريباً، بروتوكول بسيط (القسم 8). الـ LD19 أنسب للخارج حسب الشركة.
   - RPLIDAR C1: UART بسرعة 460800، مداه حوالي 12 m، بروتوكول SLAMTEC.
   - كلها تحتاج 5V من الـ buck، وإشارتها 3.3V.
4. **برنامج الـ ESP32** لم يُترجم، وقارئ الـ LiDAR فارغ، ومعايرة السيرفو والـ ESC والـ encoder ناقصة.
5. **الفرق بين المحاكاة والواقع.** احتكاك وانزلاق وتأخير الأوامر وضوضاء الحساسات تختلف عن Gazebo. أول تجارب ستكشف كم تحتاج الشبكة من fine-tuning (مثلاً بإضافة تأخير وضوضاء في المحاكاة).
6. **سرعة الموبايل** لم تُقس (القسم 4)، ولا استهلاك البطارية مع تشغيل مستمر.
