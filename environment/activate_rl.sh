#!/usr/bin/env bash
# Activate ROS 2 + the PyTorch RL Python environment on top of it.
# Usage:  source environment/activate_rl.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/activate.sh"
: "${RL_ENV_PREFIX:=$MY_BOT_RL_ROOT/env_rl}"
export RL_ENV_PREFIX
export PATH="$RL_ENV_PREFIX/bin:$PATH"
export PYTHONPATH="$RL_ENV_PREFIX/lib/python3.11/site-packages:${PYTHONPATH:-}"
