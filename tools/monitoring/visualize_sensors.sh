#!/usr/bin/env bash
# Launch live 256-ray LADAR / Goal Gaussian / Tilt Gaussian input visualizer.
# Usage:
#   ./visualize_sensors.sh        # Auto-selects ROS_DOMAIN_ID=50 if training is running, else 0 (eval)
#   ./visualize_sensors.sh 50     # Force live training master w0 (ROS_DOMAIN_ID=50)
#   ./visualize_sensors.sh 0      # Force evaluation launch (ROS_DOMAIN_ID=0)
set -e

if [ -z "${MY_BOT_RL_ROOT:-}" ]; then
    MY_BOT_RL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
fi
source "$MY_BOT_RL_ROOT/environment/activate_rl.sh" >/dev/null 2>&1

if [ -n "$1" ]; then
    DOM="$1"
elif pgrep -f "my_bot_rl/train.py" >/dev/null 2>&1; then
    DOM=50
else
    DOM=0
fi

echo "Launching Sensor Input Visualizer on ROS_DOMAIN_ID=$DOM..."
ROS_DOMAIN_ID="$DOM" python3 $MY_BOT_RL_ROOT/tools/monitoring/visualize_sensors.py
