#!/usr/bin/env bash
# Memory-Safe Parallel Training Launcher for 3-Vector Decomposed TD3 (4x Arena)
# - Background workers w1..wN generate 100% fresh terrains and automatically recycle their
#   Gazebo stack every 15 episodes (reclaiming 100% of Gazebo MeshManager RAM!).
# - Master worker w0 uses a rotating 12-mesh pool x 4 random starts (= 48 routes) so w0's
#   Gazebo GUI window stays open continuously with flat RAM forever.
#
# Usage: ./launch_parallel_training.sh [WARMUP_EPS=0] [BC_UPDATES=0] [TD3_EPS=5000] [MAX_HOURS=2.5] [NUM_WORKERS=2] [GUI=true]
set -e

if [ -z "${MY_BOT_RL_ROOT:-}" ]; then
    MY_BOT_RL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
fi
source "$MY_BOT_RL_ROOT/environment/activate_rl.sh"

WARMUP_EPS="${1:-0}"
BC_UPDATES="${2:-0}"
TD3_EPS="${3:-5000}"
MAX_HOURS="${4:-2.5}"
NUM_WORKERS="${5:-2}"
GUI="${6:-true}"

MAX_WALL_SEC=$(python3 -c "print(max(60, int(float('$MAX_HOURS')*3600) - 150))")
HARD_TIMEOUT=$(python3 -c "print(max(120, int(float('$MAX_HOURS')*3600) - 30))")

rm -rf /tmp/rl_shared_chunks /tmp/perlin_mesh_*.obj /tmp/perlin_course_*.sdf
mkdir -p /tmp/rl_shared_chunks

LOOP_PIDS=()
STOP_FLAG="/tmp/rl_shared_chunks/.stop_workers"

cleanup() {
    echo "Cleaning up parallel Gazebo worker loops..."
    touch "$STOP_FLAG" 2>/dev/null || true
    for pid in "${LOOP_PIDS[@]}"; do
        kill -INT "$pid" 2>/dev/null || true
    done
    sleep 3
    for pid in "${LOOP_PIDS[@]}"; do
        kill -9 "$pid" 2>/dev/null || true
    done
    pkill -9 -f "worker_collector.py" 2>/dev/null || true
    pkill -9 -f "depth_viewer.py" 2>/dev/null || true
    pkill -9 -f "terrain_fast.sdf" 2>/dev/null || true
    pkill -9 -f "my_bot_rl/train.py" 2>/dev/null || true
}
trap cleanup EXIT INT TERM HUP

echo "=== Starting Master RTX 3070 GPU Learner & Worker w0 FIRST (gui=$GUI, max=${MAX_HOURS}h) ==="
ROS_DOMAIN_ID=50 GZ_PARTITION=rl_w0 GZ_WORKER_ID=0 \
    timeout -k 15 -s INT "$HARD_TIMEOUT" ros2 launch my_bot_rl train.launch.py \
    warmup_episodes:="$WARMUP_EPS" \
    bc_updates:="$BC_UPDATES" \
    td3_episodes:="$TD3_EPS" \
    max_wall_sec:="$MAX_WALL_SEC" \
    gui:="$GUI" &
MASTER_PID=$!

# Let w0's Gazebo GUI + server initialize cleanly before spawning headless workers
sleep 8

echo "=== Starting $NUM_WORKERS Auto-Recycling Parallel Headless Gazebo Workers (recycle every 15 eps) ==="
for wid in $(seq 1 "$NUM_WORKERS"); do
    DOM=$((50 + wid))
    PART="rl_w${wid}"
    (
        cycle=0
        while [ ! -f "$STOP_FLAG" ]; do
            cycle=$((cycle + 1))
            echo "=== [Worker w${wid}] Starting clean Gazebo stack cycle #${cycle} ===" >> "/tmp/rl_worker_${wid}.log"
            rm -f /tmp/perlin_mesh_w${wid}_ep*.obj /tmp/perlin_course_w${wid}_ep*.sdf
            ROS_DOMAIN_ID=$DOM GZ_PARTITION=$PART GZ_WORKER_ID=$wid \
                timeout -k 10 -s INT 480 ros2 launch my_bot_rl worker.launch.py worker_id:=$wid >> "/tmp/rl_worker_${wid}.log" 2>&1 || true
            # Reap any orphaned gz sim -r -s whose launch parent already exited (reparented to init/systemd)
            ps -eo pid,ppid,args | awk '($2==1 || $2==2176) && /gz sim -r -s/ && !/awk/ {print $1}' | xargs -r kill -9 2>/dev/null || true
            [ -f "$STOP_FLAG" ] && break
            sleep 1
        done
    ) &
    LPID=$!
    LOOP_PIDS+=("$LPID")
    echo "  -> Worker w${wid} watchdog started (PID=$LPID, ROS_DOMAIN_ID=$DOM, GZ_PARTITION=$PART)"
    sleep 3
done

wait "$MASTER_PID" || true
