#!/usr/bin/env bash
# Activate ROS 2 + the PyTorch RL Python environment on top of it.
# Usage:  source environment/activate_rl.sh
#
# The RL env can be a conda env or a venv. With system ROS, create it as
#   python3 -m venv --system-site-packages env_rl
# so rclpy / numpy from /opt/ros and apt stay visible.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/activate.sh"
: "${RL_ENV_PREFIX:=$MY_BOT_RL_ROOT/env_rl}"
export RL_ENV_PREFIX
if [ -x "$RL_ENV_PREFIX/bin/python" ]; then
    export PATH="$RL_ENV_PREFIX/bin:$PATH"
    _MBR_PYVER="$("$RL_ENV_PREFIX/bin/python" -c 'import sys; print(f"python{sys.version_info[0]}.{sys.version_info[1]}")')"
    export PYTHONPATH="$RL_ENV_PREFIX/lib/$_MBR_PYVER/site-packages:${PYTHONPATH:-}"
    unset _MBR_PYVER
else
    echo "[activate_rl] WARNING: no RL env at $RL_ENV_PREFIX (see README: Environment)" >&2
fi
