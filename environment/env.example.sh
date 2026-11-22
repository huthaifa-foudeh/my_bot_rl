# Copy to environment/env.local.sh (git-ignored) and adjust for your machine.
# Sourced automatically by environment/activate.sh.

# Base miniconda / mambaforge install that provides the `conda` command.
export CONDA_BASE="$HOME/miniconda3"

# RoboStack conda env with ROS 2 Jazzy + Gazebo Harmonic (see conda_env_ros2_jazzy_packages.txt).
# Either a path prefix or an env name works.
export ROS_ENV_PREFIX="$MY_BOT_RL_ROOT/env"

# Python 3.11 env/venv with PyTorch CUDA etc. (see pip_requirements_rl.txt).
export RL_ENV_PREFIX="$MY_BOT_RL_ROOT/env_rl"

# Optional: keep the (large) checkpoints somewhere else, e.g. an external drive.
# export MY_BOT_RL_CKPT_DIR="/mnt/data/my_bot_rl_checkpoints"
