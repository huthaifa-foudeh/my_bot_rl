<div dir="rtl">

# my_bot_rl: خريطة المشروع بالعربي

مشروع تخرج. روبوت بأربع عجلات وتوجيه Ackermann (مثل السيارة) يشتغل في **ROS 2 Jazzy + Gazebo Harmonic**،
ويتعلم بالتعلم المعزز (Reinforcement Learning) كيف يوصل لهدف داخل كهوف ومتاهات ثلاثية الأبعاد تتولد عشوائياً
(Perlin noise). يعتمد على كاميرا العمق والليدار (256 شعاع) واتجاه الهدف وميلان الروبوت (IMU) وحالة العجلات.

## الفكرة باختصار
1. **العالم** (`terrain/perlin.py`): كل حلقة تدريب تتولد متاهة جديدة، وصعوبتها تزيد على 8 مراحل (curriculum).
2. **الحساسات ← توكنز** (`model/encoders.py`): كل حساس يتحول لمجموعة "توكنز": 64 للكاميرا، و8 لليدار، و8 للهدف، و8 للميلان، و4 لحالة العجلات، و4 ذاكرة.
3. **الدماغ** (`model/transformer.py`): Transformer يدمج كل الحساسات مع بعض، وفيه ذاكرة تتذكر الخطوات السابقة.
4. **الممثل (Actor)** (`model/actor.py`): يقرر السرعة وزاوية التوجيه.
5. **الناقد (Critic)** (`model/critic.py`): يقيّم القرار بثلاث قيم منفصلة: الاقتراب من الهدف، والثبات بدون انقلاب، والبعد عن الجدران.
6. **التعلم** (`agent/td3.py`): خوارزمية TD3. في البداية يتعلم من "معلّم" (`env/heuristic_teacher.py`) وبعدين يكمل لحاله.

## نسختين من المشروع
| | v1 (الوسم `v1.0`) | v2 (الفرع `main`، الحالية) |
|---|---|---|
| البيئة | أقواس وتضاريس، 5 مراحل | متاهات فيها طرق مسدودة، 8 مراحل |
| الشبكة | 88 توكن | 96 توكن + ذاكرة |
| أحسن نتيجة | **نموذج Ep 860: نجح في 22 من 25 (88%) على متاهات جديدة، وبدون أي انقلاب** | وصل **المرحلة 8 من 8**، ونسبة النجاح فيها حوالي 30–41% |

المقارنة بين النسختين: `git diff v1.0 v2.0`

## وين كل شي؟
| المجلد | شو فيه |
|---|---|
| `ros2_ws/src/my_bot` | الروبوت الأساسي: الشكل (URDF) والعوالم |
| `ros2_ws/src/my_bot_nav` | ملاحة تقليدية بالليدار بدون ذكاء اصطناعي (للمقارنة) |
| `ros2_ws/src/my_bot_rl` | ★ مشروع التعلم المعزز كامل |
| `…/my_bot_rl/scripts` | ملفات التشغيل: التدريب `train.py`، والعمّال `worker_collector.py`، والتقييم `eval_flagship_phases.py`، ولوحة المراقبة `live_monitor.py` |
| `…/my_bot_rl/launch` | ملفات launch للتدريب والتقييم |
| `…/my_bot_rl/checkpoints` | مكان أوزان النماذج (مش موجودة على git لأنها كبيرة كثير) |
| `environment/` | تجهيز البيئة: conda وpip ومواصفات الجهاز |
| `tools/` | سكربتات التدريب المتوازي والمراقبة وأدوات v1 القديمة |
| `docs/specification` | المواصفة الرياضية (v1 وv2 وv3) |
| `docs/reports` | تقارير التدريب (PDF/HTML) مع الرسومات |
| `docs/results` | سجلات التدريب الخام (JSON) و hashes الأوزان |

## ملفات لازم تقرأها
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): كيف النظام شغّال من جوا
- [docs/TRAINING_HISTORY.md](docs/TRAINING_HISTORY.md): قصة التدريب، شو زبط وشو ما زبط
- [docs/CHECKPOINTS.md](docs/CHECKPOINTS.md): كل نموذج محفوظ وشو هو
- [docs/PUBLISHING.md](docs/PUBLISHING.md): خطوات النشر على GitHub (لوسام)

## التشغيل
التفاصيل في [README.md](README.md). باختصار:
```bash
source environment/activate_rl.sh
cd ros2_ws && colcon build && cd .. && source environment/activate_rl.sh
ros2 launch my_bot_rl eval.launch.py
```

</div>
