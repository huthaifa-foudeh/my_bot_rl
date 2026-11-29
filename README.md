# my_bot_rl: Multimodal Transformer TD3 Navigation for an Ackermann Robot

Graduation project. A 4-wheel Ackermann robot in **ROS 2 Jazzy + Gazebo Harmonic** learns to reach a goal through
procedurally generated 3D Perlin-noise caves and mazes. It does this end-to-end from **depth camera + 256-ray LiDAR +
goal + IMU tilt + wheel/steering proprioception**, using a **multimodal transformer actor** and a
**3-head decomposed TD3 critic** (goal / tilt / proximity) trained with a curriculum.

> 🇸🇦 Arabic overview: [README_AR.md](README_AR.md)

| | v1 (`git checkout v1.0`) | v2 (current `main`) |
|---|---|---|
| Terrain | 20 × 12 m Perlin arches, 5 phases | 14 × 14 m Perlin **mazes with dead ends**, 8 phases |
| Policy | 88-token transformer | 96-token transformer + 4 **recurrent memory** tokens (4-step TBPTT) |
| Teacher | heuristic C-space teacher + DAgger | v1 teacher → **SLAM + A\*** teacher → 0 % (pure RL from phase 6) |
| Best result | **Flagship Ep 860: 22/25 (88 %)** real-time unseen eval, 0 rollovers | Reached **phase 8/8** (global Ep 3905). Last 100 phase-8 eps: 30 % SR |

---

## Project map

```text
my_bot_rl/
├── README.md / README_AR.md         ← you are here
├── LICENSE                          Apache-2.0
├── environment/                     how to recreate the software stack
│   ├── activate.sh                  source → ROS 2 Jazzy + Gazebo (conda) + exports MY_BOT_RL_ROOT
│   ├── activate_rl.sh               source → activate.sh + PyTorch RL env
│   ├── env.example.sh               copy to env.local.sh and set your conda paths
│   ├── conda_env_ros2_jazzy_packages.txt   exact RoboStack/conda package list
│   ├── requirements_rl.txt          pip packages (PyTorch 2.6 CUDA 12.4, NumPy, SciPy, …)
│   ├── pip_freeze_full_reference.txt  full pip freeze of the reference machine
│   └── system_hardware_info.txt     reference machine (i5-10400F, RTX 3070 8 GB, 14 GB RAM)
│
├── ros2_ws/src/                     the ROS 2 workspace (colcon)
│   ├── my_bot/                      base robot template: URDF/xacro, worlds, sim launch
│   ├── my_bot_nav/                  classic baseline: procedural obstacle course + LiDAR navigator
│   └── my_bot_rl/                   ★ the RL project
│       ├── my_bot_rl/               Python library
│       │   ├── model/               encoders.py → transformer.py → actor.py / critic.py
│       │   ├── agent/               td3.py (learner), replay_buffer.py (ring buffer, 4-step sequences)
│       │   ├── env/                 nav_env.py (Gazebo gym env), reward.py (48-D reward), heuristic_teacher.py
│       │   ├── terrain/perlin.py    8-phase procedural 3D Perlin maze/cave generator
│       │   └── paths.py             checkpoint location (env-var based)
│       ├── scripts/                 ROS executables: train.py, worker_collector.py, policy_node.py,
│       │                            eval_flagship_phases.py, perlin_course_manager.py, live_monitor.py, …
│       ├── launch/                  train / worker / eval / rsp launch files
│       ├── description/             robot xacro (chassis, LiDAR, depth camera, Ackermann control)
│       ├── worlds/                  terrain_base.sdf (real-time GUI), terrain_fast.sdf (fast training)
│       ├── test/                    test_spec_and_td3.py (shape / spec / TD3 unit tests)
│       └── checkpoints/             model weights go here (NOT in git, see docs/CHECKPOINTS.md)
│
├── tools/
│   ├── training/run_parallel_training_v2.sh   1 GPU learner + 3 headless collectors, auto-recycling
│   ├── monitoring/                  live_monitor.sh, visualize_sensors.py/.sh (Tkinter sensor monitor)
│   ├── legacy_v1/                   v1-only helpers: eval_benchmark, resume_training, report generators
│   └── repo/set_git_author.sh       set your name/email on all commits before publishing
│
└── docs/
    ├── ARCHITECTURE.md              how the system works (data flow, network, reward, curriculum)
    ├── TRAINING_HISTORY.md          v1 → v2 timeline, phase promotions, results, lessons
    ├── CHECKPOINTS.md               every saved model, what it is, SHA-256
    ├── PUBLISHING.md                checklist for publishing the repo
    ├── specification/               Mathematical Specification v1 (pdf), v2 & v3 (pdf + LaTeX)
    ├── reports/                     v1 training reports (PDF / HTML / MD + figures)
    └── results/                     raw training_report.json logs (v1, v2) + checkpoint hashes
```

**Where to start reading the code:** `terrain/perlin.py` (what the world looks like) → `env/nav_env.py`
(what the robot senses) → `model/encoders.py` + `model/transformer.py` (how it's tokenised) → `model/actor.py` /
`model/critic.py` → `agent/td3.py` (how it learns) → `scripts/train.py` (curriculum loop).
See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full picture.

---

## Quick start

### 1. Environment

**Option A — Ubuntu 24.04 with ROS 2 Jazzy from apt (simplest):**
```bash
sudo apt install ros-jazzy-desktop ros-jazzy-ros-gz ros-jazzy-xacro python3-colcon-common-extensions \
                 python3-scipy python3-skimage python3-matplotlib python3-tk
python3 -m venv --system-site-packages env_rl          # keeps rclpy / numpy from apt visible
env_rl/bin/pip install --index-url https://download.pytorch.org/whl/cu124 torch==2.6.0
```
`environment/activate.sh` detects `/opt/ros/jazzy` automatically.

**Option B — RoboStack conda (any Linux):**
```bash
mamba create -p ./env -c robostack-jazzy -c conda-forge ros-jazzy-desktop ros-jazzy-ros-gz colcon-common-extensions python=3.11
python3.11 -m venv env_rl && env_rl/bin/pip install -r environment/requirements_rl.txt
cp environment/env.example.sh environment/env.local.sh   # only if your paths differ
```

GPU note: BF16 mixed precision is used only on GPUs with native BF16 (RTX 30xx+). Older cards
(e.g. GTX 10xx / Quadro P-series) run in FP32 automatically. Training needs about 2 GB of VRAM.

### 2. Build
```bash
source environment/activate_rl.sh
cd ros2_ws && colcon build --packages-select my_bot my_bot_nav my_bot_rl && cd ..
source environment/activate_rl.sh      # re-source so the install/ overlay is picked up
```

### 3. Get the checkpoints
Weights are not in git. Download them (see [docs/CHECKPOINTS.md](docs/CHECKPOINTS.md)) into
`ros2_ws/src/my_bot_rl/checkpoints/`, or set `MY_BOT_RL_CKPT_DIR=/path/to/checkpoints`.

### 4. Run
```bash
./start_simulation.sh                       # watch the trained robot in Gazebo + live monitor (best_actor.pt)
./start_simulation.sh phase7_passed_50pct   # any checkpoint by name
./start_training.sh                         # continue training: Gazebo GUI for the learner + 2 headless workers
GUI=false NUM_WORKERS=3 ./start_training.sh # faster, no GUI
```
Stop either one with **Ctrl+C**: training saves `best_actor.pt`, `replay_buffer/` and `training_report.json`
first (up to about 30 s), then closes every Gazebo instance. Logs: `/tmp/v24_train_w0.log` (learner), `/tmp/v24_train_w1.log`…

Lower-level commands:
```bash
ros2 launch my_bot_rl eval.launch.py ckpt_path:=$MY_BOT_RL_CKPT_DIR/phase7_passed_50pct.pt
ros2 run my_bot_rl eval_flagship_phases.py --ckpt <path.pt> --trials-per-phase 5   # benchmark
bash tools/training/run_parallel_training_v2.sh                                   # GUI / NUM_WORKERS env vars
bash tools/monitoring/live_monitor.sh                                             # attach the dashboard
python3 ros2_ws/src/my_bot_rl/test/test_spec_and_td3.py                           # self-tests (no Gazebo)
```

### Environment variables
| Variable | Meaning | Default |
|---|---|---|
| `MY_BOT_RL_ROOT` | repository root | exported by `environment/activate.sh` |
| `MY_BOT_RL_CKPT_DIR` | checkpoints + replay buffer + `training_report.json` | `$MY_BOT_RL_ROOT/ros2_ws/src/my_bot_rl/checkpoints` |
| `CONDA_BASE` / `ROS_ENV_PREFIX` / `RL_ENV_PREFIX` | conda install, ROS env, RL env | `~/miniconda3`, `./env`, `./env_rl` |

Runtime scratch files (generated terrain meshes, worker chunks, status JSON) are written under `/tmp`
(`/tmp/perlin_terrain_v2`, `/tmp/rl_v2_shared_chunks`, `/tmp/training_status_v2.json`).

---

## Versions & history
- `v1.0` tag: flat-terrain 5-phase version (Ep 0–893, flagship Ep 860).
- `v2.0` tag / `main`: Perlin-maze 8-phase version.

`git diff v1.0 v2.0 -- ros2_ws/src/my_bot_rl` shows exactly what changed between them.

## Credits
`ros2_ws/src/my_bot` started from the Articulated Robotics *Robot Package Template* (Apache-2.0).
`my_bot_nav` and `my_bot_rl` build on top of it.
