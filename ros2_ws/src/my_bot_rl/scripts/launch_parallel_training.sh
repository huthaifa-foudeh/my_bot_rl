#!/usr/bin/env bash
# Memory-Safe, Leak-Free Parallel Training Launcher for ros2_gazebo_v2 (96-Token Memory TD3, 30m x 18m)
# - Strictly isolated on ROS_DOMAIN_ID=70..72 and GZ_PARTITION=rl_v2_w0..w2 (never touches frozen v1).
# - Master w0 opens Gazebo GUI + Unified Live Monitor (live_monitor.py) and uses a 5-mesh/phase pool.
# - Headless workers w1..wN run inside `setsid` process groups and kill `-$wpgid` on every 6-episode recycle
#   so zero orphaned `gz sim -r -s` processes can ever leak RAM!
#
# Usage: ./launch_parallel_training.sh [WARMUP_EPS=10] [BC_UPDATES=600] [TD3_EPS=5000] [MAX_HOURS=12.0] [NUM_WORKERS=2] [GUI=true]
set -eo pipefail

if [ -z "${MY_BOT_RL_ROOT:-}" ]; then
    MY_BOT_RL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
fi
source "$MY_BOT_RL_ROOT/environment/activate_rl.sh"

WARMUP_EPS="${1:-10}"
BC_UPDATES="${2:-600}"
TD3_EPS="${3:-5000}"
MAX_HOURS="${4:-12.0}"
NUM_WORKERS="${5:-2}"
GUI="${6:-true}"

MAX_WALL_SEC=$(python3 -c "print(max(60, int(float('$MAX_HOURS')*3600) - 150))")
HARD_TIMEOUT=$(python3 -c "print(max(120, int(float('$MAX_HOURS')*3600) - 30))")

rm -rf /tmp/rl_v2_shared_chunks /tmp/perlin_terrain_v2/perlin_*_ep*.obj /tmp/perlin_terrain_v2/perlin_*_ep*.sdf
mkdir -p /tmp/rl_v2_shared_chunks /tmp/perlin_terrain_v2

LOOP_PIDS=()
WORKER_PGIDS_FILE="/tmp/rl_v2_shared_chunks/worker_pgids.txt"
: > "$WORKER_PGIDS_FILE"
STOP_FLAG="/tmp/rl_v2_shared_chunks/.stop_workers"

cleanup() {
    echo "Cleaning up ros2_gazebo_v2 parallel training processes..."
    touch "$STOP_FLAG" 2>/dev/null || true
    if [ -n "${MASTER_PGID:-}" ]; then
        kill -INT -"$MASTER_PGID" 2>/dev/null || true
    fi
    if [ -f "$WORKER_PGIDS_FILE" ]; then
        while read -r wpg; do
            [ -n "$wpg" ] && kill -TERM -"$wpg" 2>/dev/null || true
        done < "$WORKER_PGIDS_FILE"
    fi
    for pid in "${LOOP_PIDS[@]}"; do
        kill -TERM "$pid" 2>/dev/null || true
    done
    sleep 3
    if [ -n "${MASTER_PGID:-}" ]; then
        kill -KILL -"$MASTER_PGID" 2>/dev/null || true
    fi
    if [ -f "$WORKER_PGIDS_FILE" ]; then
        while read -r wpg; do
            [ -n "$wpg" ] && kill -KILL -"$wpg" 2>/dev/null || true
        done < "$WORKER_PGIDS_FILE"
    fi
    for pid in "${LOOP_PIDS[@]}"; do
        kill -9 "$pid" 2>/dev/null || true
    done
}
trap cleanup EXIT INT TERM HUP

echo "=== Starting Master RTX 3070 96-Token Learner & Worker w0 (gui=$GUI, max=${MAX_HOURS}h) ==="
setsid env ROS_DOMAIN_ID=70 GZ_PARTITION=rl_v2_w0 GZ_WORKER_ID=0 \
    timeout -k 15 -s INT "$HARD_TIMEOUT" ros2 launch my_bot_rl train.launch.py \
    warmup_episodes:="$WARMUP_EPS" \
    bc_updates:="$BC_UPDATES" \
    td3_episodes:="$TD3_EPS" \
    max_wall_sec:="$MAX_WALL_SEC" \
    gui:="$GUI" &
MASTER_PGID=$!

sleep 9

echo "=== Starting $NUM_WORKERS Leak-Free Auto-Recycling Headless Gazebo Workers (recycle every 6 eps) ==="
for wid in $(seq 1 "$NUM_WORKERS"); do
    DOM=$((70 + wid))
    PART="rl_v2_w${wid}"
    (
        cycle=0
        while [ ! -f "$STOP_FLAG" ]; do
            cycle=$((cycle + 1))
            echo "=== [Worker w${wid}] Starting clean setsid Gazebo stack cycle #${cycle} ===" >> "/tmp/rl_v2_worker_${wid}.log"
            rm -f /tmp/perlin_terrain_v2/perlin_mesh_w${wid}_ep*.obj /tmp/perlin_terrain_v2/perlin_course_w${wid}_ep*.sdf
            setsid env ROS_DOMAIN_ID=$DOM GZ_PARTITION=$PART GZ_WORKER_ID=$wid \
                ros2 launch my_bot_rl worker.launch.py worker_id:=$wid >> "/tmp/rl_v2_worker_${wid}.log" 2>&1 &
            WPGID=$!
            echo "$WPGID" >> "$WORKER_PGIDS_FILE"

            # Wait up to 480s for the 6-episode cycle to complete cleanly
            waited=0
            while kill -0 "$WPGID" 2>/dev/null && [ ! -f "$STOP_FLAG" ] && [ "$waited" -lt 480 ]; do
                sleep 2
                waited=$((waited + 2))
            done

            # Leak-free process-group teardown: kills ros2 launch + gz sim -r -s + bridge + rsp together!
            kill -TERM -"$WPGID" 2>/dev/null || true
            sleep 2
            kill -KILL -"$WPGID" 2>/dev/null || true
            wait "$WPGID" 2>/dev/null || true

            [ -f "$STOP_FLAG" ] && break
            sleep 1
        done
    ) &
    LPID=$!
    LOOP_PIDS+=("$LPID")
    echo "  -> Worker w${wid} setsid watchdog started (PID=$LPID, ROS_DOMAIN_ID=$DOM, GZ_PARTITION=$PART)"
    sleep 3
done

wait "$MASTER_PGID" || true
