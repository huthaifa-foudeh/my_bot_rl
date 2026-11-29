#!/usr/bin/env bash
# Env options: GUI=true (show Gazebo for the learner w0), NUM_WORKERS=N (default 3)
set -eo pipefail
if [ -z "${MY_BOT_RL_ROOT:-}" ]; then
    MY_BOT_RL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
fi
source "$MY_BOT_RL_ROOT/environment/activate_rl.sh"

export DISPLAY="${DISPLAY:-:0}"
AUTO_XAUTH=$(ls -t /run/user/$(id -u)/.mutter-Xwaylandauth.* 2>/dev/null | head -n 1 || true)
if [ -n "$AUTO_XAUTH" ]; then
    export XAUTHORITY="$AUTO_XAUTH"
fi

echo "=== Starting ros2_gazebo_v2.7 Option B High-Speed Headless 4-Agent Async Training ==="
echo "DISPLAY=$DISPLAY XAUTHORITY=$XAUTHORITY"

STOP_FLAG="/tmp/rl_v2_stop_flag.$$"
TARGET_FLAG="/tmp/rl_v2_target_reached"
rm -f "$STOP_FLAG" "$TARGET_FLAG"
PIDS=()

sweep_partition_gz() {
    local PART="$1"
    for p in /proc/[0-9]*; do
        pid="${p#/proc/}"
        if grep -qa "GZ_PARTITION=${PART}" "$p/environ" 2>/dev/null && grep -qaE "gz sim|ruby" "$p/cmdline" 2>/dev/null; then
            kill -KILL "$pid" 2>/dev/null || true
        fi
    done
}

# Signal every process that belongs to a training partition (rl_v2_w0..w9).
# The learner/workers run under `setsid`, so they are NOT in the terminal's process group.
signal_partitions() {
    local SIG="$1" MATCH="${2:-}"
    for p in /proc/[0-9]*; do
        local pid="${p#/proc/}"
        [ "$pid" = "$$" ] && continue
        grep -qaE "GZ_PARTITION=rl_v2_w[0-9]" "$p/environ" 2>/dev/null || continue
        if [ -n "$MATCH" ] && ! grep -qa "$MATCH" "$p/cmdline" 2>/dev/null; then continue; fi
        kill -"$SIG" "$pid" 2>/dev/null || true
    done
}
partition_alive() {
    local MATCH="${1:-}"
    for p in /proc/[0-9]*; do
        [ "${p#/proc/}" = "$$" ] && continue
        grep -qaE "GZ_PARTITION=rl_v2_w[0-9]" "$p/environ" 2>/dev/null || continue
        if [ -z "$MATCH" ] || grep -qa "$MATCH" "$p/cmdline" 2>/dev/null; then return 0; fi
    done
    return 1
}

cleanup() {
    trap - EXIT INT TERM
    touch "$STOP_FLAG"
    echo "Shutting down parallel training (saving weights + replay buffer, up to ~90 s)..."
    # 1. stop the auto-recycling loops so nothing respawns
    for p in "${PIDS[@]}"; do
        kill -KILL "$p" 2>/dev/null || true
    done
    # 2. Ctrl+C the learner directly -> train.py saves best_actor.pt + replay_buffer/ + training_report.json
    signal_partitions INT "train.py"
    for _ in $(seq 1 90); do partition_alive "train.py" || break; sleep 1; done
    # 3. stop workers / Gazebo / bridges, then force-kill anything left
    signal_partitions INT
    for _ in $(seq 1 10); do partition_alive || break; sleep 1; done
    signal_partitions KILL
    rm -f "$STOP_FLAG"
    echo "Training stopped."
}
trap cleanup EXIT INT TERM

# 1. Persistent Live Unified Monitor (Depth, 3 Polar Rings, 256-ray Strip, 6-D Sliders, SR100 HUD!)
(
    export ROS_DOMAIN_ID=70
    exec python3 $MY_BOT_RL_ROOT/ros2_ws/install/my_bot_rl/lib/my_bot_rl/live_monitor.py
) >/tmp/v24_live_monitor.log 2>&1 &
MON_PID=$!
PIDS+=("$MON_PID")

# 2. Master w0 headless auto-recycling loop (25 episodes/cycle, gui:=false, Async RTX 3070 Learner!)
run_master_loop() {
    local CYCLE=0
    while [ ! -f "$STOP_FLAG" ] && [ ! -f "$TARGET_FLAG" ]; do
        CYCLE=$((CYCLE + 1))
        echo "=== [w0 Master Cycle #${CYCLE}] Starting 25-episode Headless Gazebo + Async RTX 3070 Learner ===" >>/tmp/v24_train_w0.log
        (
            echo 500 > /proc/self/oom_score_adj 2>/dev/null || true
            export ROS_DOMAIN_ID=70
            export GZ_PARTITION=rl_v2_w0
            export GZ_WORKER_ID=0
            export RL_STOP_AT_TD3_EP="${RL_STOP_AT_TD3_EP:-0}"
            exec setsid nice -n 5 ros2 launch my_bot_rl train.launch.py \
                gui:="${GUI:-false}" \
                launch_monitor:=false \
                warmup_episodes:=10 \
                bc_updates:=600 \
                td3_episodes:=25 \
                max_wall_sec:=36000
        ) >>/tmp/v24_train_w0.log 2>&1 &
        local MPID=$!
        wait "$MPID" || true
        kill -TERM -"$MPID" 2>/dev/null || true
        sleep 2
        kill -KILL -"$MPID" 2>/dev/null || true
        sweep_partition_gz "rl_v2_w0"
        rm -f /tmp/perlin_terrain_v2/perlin_*_w0_ep* 2>/dev/null || true
        if [ -f "$TARGET_FLAG" ]; then
            echo "=== [w0 Master] Target episode reached ($(tr '\n' ' ' < "$TARGET_FLAG")) — stopping cleanly! ===" >>/tmp/v24_train_w0.log
            break
        fi
        sleep 1
    done
}

run_master_loop &
W0_LOOP_PID=$!
PIDS+=("$W0_LOOP_PID")

sleep 6

# 3. Three parallel auto-recycling CPU headless worker loops (w1, w2, w3 -> 4 total parallel agents!)
run_worker_loop() {
    local WID="$1"
    local DOM=$((70 + WID))
    local PART="rl_v2_w${WID}"
    while [ ! -f "$STOP_FLAG" ] && kill -0 "$W0_LOOP_PID" 2>/dev/null; do
        (
            echo 600 > /proc/self/oom_score_adj 2>/dev/null || true
            export ROS_DOMAIN_ID="$DOM"
            export GZ_PARTITION="$PART"
            export GZ_WORKER_ID="$WID"
            exec setsid nice -n 12 ros2 launch my_bot_rl worker.launch.py worker_id:="$WID"
        ) >>"/tmp/v24_train_w${WID}.log" 2>&1 &
        local WPID=$!
        wait "$WPID" || true
        kill -TERM -"$WPID" 2>/dev/null || true
        sleep 1
        kill -KILL -"$WPID" 2>/dev/null || true
        sweep_partition_gz "$PART"
        rm -f "/tmp/perlin_terrain_v2/perlin_*_w${WID}_ep"* 2>/dev/null || true
        sleep 1
    done
}

# NUM_WORKERS (default 3): extra headless CPU collectors. Use fewer on a laptop.
for WID in $(seq 1 "${NUM_WORKERS:-3}"); do
    run_worker_loop "$WID" &
    PIDS+=("$!")
    sleep 3
done

wait "$W0_LOOP_PID"
