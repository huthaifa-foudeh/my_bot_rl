#!/usr/bin/env bash
# Watch the trained robot drive in Gazebo (GUI) with the live monitor dashboard.
#   ./start_simulation.sh                       # uses checkpoints/best_actor.pt
#   ./start_simulation.sh phase7_passed_50pct   # any checkpoint name (without .pt) or full path
# Stop with Ctrl+C.
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
source environment/activate_rl.sh
CKPT="${1:-best_actor}"
[ -f "$CKPT" ] || CKPT="$MY_BOT_RL_ROOT/ros2_ws/src/my_bot_rl/checkpoints/${CKPT%.pt}.pt"
[ -f "$CKPT" ] || { echo "Checkpoint not found: $CKPT"; exit 1; }
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"
export GZ_PARTITION="${GZ_PARTITION:-rl_eval}"

# ros2 launch can leave the Gazebo server/GUI running after Ctrl+C; sweep them on exit.
cleanup() {
    for p in /proc/[0-9]*; do
        if grep -qa "GZ_PARTITION=${GZ_PARTITION}" "$p/environ" 2>/dev/null && grep -qaE "gz sim|ruby" "$p/cmdline" 2>/dev/null; then
            kill -KILL "${p#/proc/}" 2>/dev/null || true
        fi
    done
}
trap cleanup EXIT

echo "=== Simulation with $(basename "$CKPT") — press Ctrl+C to stop ==="
ros2 launch my_bot_rl eval.launch.py ckpt_path:="$CKPT" || true
