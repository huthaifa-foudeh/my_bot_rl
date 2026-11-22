#!/usr/bin/env bash
# Resume my_bot_rl TD3 training from checkpoints/best_actor.pt (actor + twin critic).
# Usage:  ./resume_training.sh [HOURS=8] [NUM_WORKERS=2]
# Pause:  press Ctrl+C once -> train.py saves weights + replay buffer, then everything shuts down.
# Live:   watch -n 30 cat /tmp/training_status_8h.json     (log: /tmp/resume_training.log)
set -e
HOURS="${1:-8}"
NUM_WORKERS="${2:-2}"
GUI="${3:-false}"
SECS=$(python3 -c "print(int(float('$HOURS')*3600))")

if [ -z "${MY_BOT_RL_ROOT:-}" ]; then
    MY_BOT_RL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
fi
source "$MY_BOT_RL_ROOT/environment/activate_rl.sh"
CKPT=${MY_BOT_RL_CKPT_DIR:-$MY_BOT_RL_ROOT/ros2_ws/src/my_bot_rl/checkpoints}
[ -f "$CKPT/best_actor.pt" ] || { echo "No $CKPT/best_actor.pt found"; exit 1; }
mkdir -p "$CKPT/backups"
cp -f "$CKPT/best_actor.pt" "$CKPT/backups/best_actor_$(date +%Y%m%d_%H%M%S).pt"

rm -rf /tmp/rl_shared_chunks && mkdir -p /tmp/rl_shared_chunks
WORKER_PIDS=()
cleanup() {
    echo "Stopping workers..."
    for pid in "${WORKER_PIDS[@]}"; do kill -INT "$pid" 2>/dev/null || true; done
    sleep 3
    for pid in "${WORKER_PIDS[@]}"; do kill -9 "$pid" 2>/dev/null || true; done
    pkill -9 -f "worker_collector.py" 2>/dev/null || true
    pkill -9 -f "terrain_fast.sdf" 2>/dev/null || true
    pkill -9 -f "my_bot_rl/train.py" 2>/dev/null || true
    echo "Done. Weights: $CKPT/best_actor.pt"
}
trap cleanup EXIT INT TERM HUP

for wid in $(seq 1 "$NUM_WORKERS"); do
    ROS_DOMAIN_ID=$((50 + wid)) GZ_PARTITION="rl_w${wid}" GZ_WORKER_ID=$wid \
        ros2 launch my_bot_rl worker.launch.py worker_id:=$wid > "/tmp/rl_worker_${wid}.log" 2>&1 &
    WORKER_PIDS+=("$!")
    echo "Worker w${wid} started (PID ${WORKER_PIDS[-1]})"
    sleep 2
done

echo "Master learner w0 resuming for ${HOURS} h (gui=${GUI}, loads best_actor.pt)"
ROS_DOMAIN_ID=50 GZ_PARTITION=rl_w0 GZ_WORKER_ID=0 \
    timeout -k 15 -s INT "$SECS" ros2 launch my_bot_rl train.launch.py \
    warmup_episodes:=0 bc_updates:=0 td3_episodes:=100000 gui:="$GUI" 2>&1 | tee /tmp/resume_training.log
