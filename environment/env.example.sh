# Copy to environment/env.local.sh (git-ignored) and adjust for your machine.
# Sourced automatically by environment/activate.sh.

# --- Option 1: system ROS 2 Jazzy from apt (Ubuntu 24.04) — auto-detected, usually nothing to set
# export ROS_SETUP="/opt/ros/jazzy/setup.bash"

# --- Option 2: RoboStack conda env (see conda_env_ros2_jazzy_packages.txt)
# export CONDA_BASE="$HOME/miniconda3"
# export ROS_ENV_PREFIX="$MY_BOT_RL_ROOT/env"

# Python env/venv with PyTorch CUDA (see requirements_rl.txt). Default: $MY_BOT_RL_ROOT/env_rl
# export RL_ENV_PREFIX="$MY_BOT_RL_ROOT/env_rl"

# Optional: keep the (large) checkpoints somewhere else, e.g. an external drive.
# export MY_BOT_RL_CKPT_DIR="/mnt/data/my_bot_rl_checkpoints"
