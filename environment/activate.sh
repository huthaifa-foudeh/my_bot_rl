#!/usr/bin/env bash
# Activate ROS 2 Jazzy + Gazebo Harmonic for this project.
# Usage:  source environment/activate.sh
#
# Two supported setups (auto-detected, override in environment/env.local.sh):
#   1. System ROS (apt, Ubuntu 24.04):  /opt/ros/jazzy/setup.bash          [ROS_SETUP]
#   2. RoboStack conda env:             $ROS_ENV_PREFIX (default ./env)    [ROS_ENV_PREFIX]
_MBR_ENV_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export MY_BOT_RL_ROOT="$(dirname "$_MBR_ENV_DIR")"

if [ -f "$_MBR_ENV_DIR/env.local.sh" ]; then
    source "$_MBR_ENV_DIR/env.local.sh"
fi
: "${ROS_SETUP:=/opt/ros/jazzy/setup.bash}"

unset COLCON_PREFIX_PATH AMENT_PREFIX_PATH
if [ -z "${ROS_ENV_PREFIX:-}" ] && [ ! -d "$MY_BOT_RL_ROOT/env" ] && [ -f "$ROS_SETUP" ]; then
    # --- system ROS ---
    source "$ROS_SETUP"
    export __EGL_VENDOR_LIBRARY_DIRS="${__EGL_VENDOR_LIBRARY_DIRS:-/usr/share/glvnd/egl_vendor.d}"
else
    # --- conda / RoboStack ---
    : "${CONDA_BASE:=$HOME/miniconda3}"
    : "${ROS_ENV_PREFIX:=$MY_BOT_RL_ROOT/env}"
    export CONDA_BASE ROS_ENV_PREFIX
    eval "$("$CONDA_BASE/bin/conda" shell.bash hook)"
    conda activate "$ROS_ENV_PREFIX"
    _MBR_CONDA_PREFIX="${CONDA_PREFIX:-$ROS_ENV_PREFIX}"
    export __EGL_VENDOR_LIBRARY_DIRS="/usr/share/glvnd/egl_vendor.d:$_MBR_CONDA_PREFIX/share/glvnd/egl_vendor.d"
fi

if [ -f "$MY_BOT_RL_ROOT/ros2_ws/install/setup.bash" ]; then
    source "$MY_BOT_RL_ROOT/ros2_ws/install/setup.bash"
fi
unset _MBR_ENV_DIR _MBR_CONDA_PREFIX
