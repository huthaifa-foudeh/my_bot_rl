# Saad setup log (2026-12-07)

What was installed on **Saad** (the team's Windows PC) to run this project, and the result of every check.
Everything ran inside WSL2. Full command output is kept outside the repo in `~/saad_setup_logs/` (WSL user `saadctl`):
`01_ros_install.log`, `02_venv_pip.log`, `03_build_checks.log`, `04_render_check.log`.

## Machine

| | |
|---|---|
| Host | Windows 11 Pro (build 26300), WSL2 kernel `6.18.58.1-microsoft-standard-WSL2` |
| Distro | `Ubuntu-24.04` (Ubuntu 24.04.5 LTS), Linux user `saadctl` |
| CPU / RAM | AMD Ryzen 5 5600, 12 threads / 19 GiB visible to WSL |
| GPU | NVIDIA GeForce GTX 1660 Ti, 6 GB, Windows driver 610.88 (seen in WSL through `/usr/lib/wsl/lib`) |
| Disk | WSL virtual disk 1007 GB, 934 GB free after the install |
| Repo | `/home/saadctl/my_bot_rl` (`\\wsl$\Ubuntu-24.04\home\saadctl\my_bot_rl`), branch `main` at `9f7bc17` (was `b466a1c` before the 2026-12-10 author rewrite) |

## 1. ROS 2 Jazzy + Gazebo Harmonic (apt)

Followed the official guide <https://docs.ros.org/en/jazzy/Installation/Ubuntu-Install-Debs.html> step by step
(as root, non-interactive):

1. locale `en_US.UTF-8`; `software-properties-common` + `add-apt-repository universe`;
2. `ros2-apt-source` package **1.3.0~noble** from the `ros-infrastructure/ros-apt-source` GitHub release (the guide's
   current method, replaces the old key + `ros2.list`); Ubuntu suites include `noble-updates`, as the guide asks;
3. `ros-dev-tools`, then `apt upgrade` of the whole distro (as the guide recommends);
4. the packages from the handoff plus two the README's Quick start needs (`ros-jazzy-xacro` for the robot description,
   `python3-tk` for the live monitor):

```bash
sudo apt install ros-jazzy-desktop ros-jazzy-ros-gz python3-colcon-common-extensions python3-venv build-essential \
                 ros-jazzy-xacro python3-tk
```

| Package | Version |
|---|---|
| `ros-jazzy-desktop` / `ros-jazzy-ros-base` | 0.11.0-1noble.20261105 |
| `ros-jazzy-ros-gz` | 1.0.25-1noble.20261105 |
| `ros-jazzy-gz-sim-vendor` (Gazebo Sim) | 0.0.13 → **gz sim 8.15.0 (Harmonic)** |
| `ros-jazzy-gz-physics-vendor` / `-rendering-` / `-sensors-` | 0.0.10 / 0.0.8 / 0.0.7 |
| `ros-jazzy-xacro` | 2.1.1 |
| `ros-dev-tools` | 1.0.3 |
| `python3-colcon-common-extensions` | 0.3.0-100 |
| `python3-venv` | 3.12.3-0ubuntu2.1 |
| `build-essential` | 12.10ubuntu1 |

326 `ros-jazzy-*` packages in total. Gazebo check:

```bash
source /opt/ros/jazzy/setup.bash && gz sim --versions     # -> 8.15.0
```

## 2. Python RL environment (`env_rl`)

```bash
cd ~/my_bot_rl
python3 -m venv --system-site-packages env_rl
env_rl/bin/pip install -r environment/requirements_rl.txt
```

| Package | Version | From |
|---|---|---|
| Python | 3.12.3 | Ubuntu (requirements file says 3.11; 3.12 works, all wheels exist) |
| torch | **2.6.0+cu124** (CUDA 12.4, cuDNN 9.1.0) | download.pytorch.org / pypi.nvidia.com |
| scipy / scikit-image / matplotlib | 1.17.1 / 0.26.0 / 3.10.9 | PyPI |
| numpy | 1.26.4 | Ubuntu `python3-numpy` (already satisfies `numpy==1.26.4`, visible through `--system-site-packages`) |
| pillow / pyyaml | 10.2.0 / 6.0.1 | Ubuntu packages, same reason |

`pip check` reports one unrelated line from Ubuntu's own packages (`pynacl 1.5.0 requires cffi`); nothing in the
project uses it.

GPU check (`env_rl/bin/python`):

```text
torch 2.6.0+cu124 cuda build 12.4 cudnn 90100
cuda available: True
device 0: NVIDIA GeForce GTX 1660 Ti cc 7.5 6.00 GiB
bf16 native: False          -> the code runs in FP32 on this card (see README "GPU note")
20x matmul 2048^2 fp32: 0.103 s
```

## 3. Build

```bash
source environment/activate_rl.sh
cd ros2_ws && colcon build --packages-select my_bot my_bot_nav my_bot_rl
```

`Summary: 3 packages finished [3.06s]`, no warnings. `ros2 pkg executables my_bot_rl` lists all 8 scripts.

## 4. Checks

| Check | Command | Result |
|---|---|---|
| Unit tests | `python3 ros2_ws/src/my_bot_rl/test/test_spec_and_td3.py` | **PASS** (6/6 blocks, 14 s) |
| Weights | `cd ros2_ws/src/my_bot_rl/checkpoints && sha256sum -c ../../../../docs/results/v2/CHECKPOINTS_SHA256.txt --ignore-missing` | **OK** `best_actor.pt`, **OK** `phase7_passed_50pct.pt` (the only two copied) |
| Headless physics | `gz sim -s -r --iterations 2000 ros2_ws/src/my_bot_rl/worlds/terrain_fast.sdf` | **OK**, exit 0, 2000 steps × 4 ms = 8 s of sim time in 2.7 s wall (~3× real time, empty world) |
| Headless sensors (extra) | robot + a box 1.35 m ahead in `terrain_fast.sdf`, read `/scan` and `/depth_camera` with `gz topic` | **OK** after warm-up: front LiDAR ray 1.350 m, 51 of 256 rays on the 2 m wide box; depth image 128×128 `R_FLOAT32`, centre 1.175 m (= 1.35 − 0.175 camera offset) |

Unit test output on this machine:

```text
[PASS 1] Pre-LN 96-Token Actor & 64+6=70 Critic verified (z0=0.299, RMS ≈ 1.0 for every modality)
[PASS 2] Attention-Only & 1-Step BPTT & Masked BC MSE verified
[PASS 3] Ring Buffer Burn-In(3)+4-Step BPTT Wrap-Around Safe & Terminal Included (done_frac=0.121)
[PASS 4] Burn-In(3)+4-Step BPTT Batch-32 (128 Critic trans): 372.02 ms/upd, peak VRAM=1449 MiB, BC 0.2073->0.0885
[PASS 5] Exact v1 Rewards & Triple Teachers verified
[PASS 6] 8-Phase Map Generator: P1 tris=218,842, P3 verified=36/36, P4 away=11/25, P8 tris=138,444
```

(PASS 4 still says "RTX 3070" in its label; the numbers above are the 1660 Ti's. 372 ms per update with
1.4 GB of VRAM leaves room on the 6 GB card.)

## Notes for whoever uses Saad next

- **Rendering in WSL2 works headless** (ogre2 falls back to EGL: `Unable to open display :0. Trying to run in headless
  mode.`), but it is slow to start: in one run the render thread needed more than 40 s, and the first LiDAR messages
  after start can be all `inf` before the scene is ready. `nav_env.wait_until_ready()` only waits for the first message,
  so give a fresh Gazebo a few seconds before trusting the first scans.
- `source /opt/ros/jazzy/setup.bash` fails under `set -u` (unbound `AMENT_TRACE_SETUP_FILES`); don't use `set -u` in
  scripts that source ROS.
- From Windows PowerShell, pass complex commands to WSL as a script file (`wsl.exe -d Ubuntu-24.04 -e bash script.sh`):
  PowerShell 5.1 mangles double quotes inside `bash -c "..."`.
- Nothing was changed on the Windows side.

## Re-doing it from scratch

```bash
# as root in WSL: the official guide (section 1), then
sudo apt install ros-jazzy-desktop ros-jazzy-ros-gz python3-colcon-common-extensions python3-venv build-essential \
                 ros-jazzy-xacro python3-tk
# as saadctl
cd ~/my_bot_rl
python3 -m venv --system-site-packages env_rl && env_rl/bin/pip install -r environment/requirements_rl.txt
source environment/activate_rl.sh
(cd ros2_ws && colcon build --packages-select my_bot my_bot_nav my_bot_rl)
source environment/activate_rl.sh
python3 ros2_ws/src/my_bot_rl/test/test_spec_and_td3.py
```
