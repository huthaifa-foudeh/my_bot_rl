#!/usr/bin/env bash
# Activate ROS 2 Jazzy + Gazebo Harmonic for this project.
# Usage:  source environment/activate.sh
_MBR_ENV_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export MY_BOT_RL_ROOT="$(dirname "$_MBR_ENV_DIR")"

if [ -f "$_MBR_ENV_DIR/env.local.sh" ]; then
    source "$_MBR_ENV_DIR/env.local.sh"
fi
: "${CONDA_BASE:=$HOME/miniconda3}"
: "${ROS_ENV_PREFIX:=$MY_BOT_RL_ROOT/env}"
export CONDA_BASE ROS_ENV_PREFIX

unset COLCON_PREFIX_PATH AMENT_PREFIX_PATH
eval "$("$CONDA_BASE/bin/conda" shell.bash hook)"
conda activate "$ROS_ENV_PREFIX"

# Gazebo rendering needs the conda env's EGL vendor files in addition to the system ones.
_MBR_CONDA_PREFIX="${CONDA_PREFIX:-$ROS_ENV_PREFIX}"
export __EGL_VENDOR_LIBRARY_DIRS="/usr/share/glvnd/egl_vendor.d:$_MBR_CONDA_PREFIX/share/glvnd/egl_vendor.d"

if [ -f "$MY_BOT_RL_ROOT/ros2_ws/install/setup.bash" ]; then
    source "$MY_BOT_RL_ROOT/ros2_ws/install/setup.bash"
fi
unset _MBR_ENV_DIR _MBR_CONDA_PREFIX
