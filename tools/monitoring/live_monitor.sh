#!/usr/bin/env bash
# Standalone launcher for the v2 Unified Live Monitor (auto-connects to Master w0 on ROS_DOMAIN_ID=70)
if [ -z "${MY_BOT_RL_ROOT:-}" ]; then
    MY_BOT_RL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
fi
source "$MY_BOT_RL_ROOT/environment/activate_rl.sh"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-70}"
export GZ_PARTITION="${GZ_PARTITION:-rl_v2_w0}"
exec ros2 run my_bot_rl live_monitor.py "$@"
