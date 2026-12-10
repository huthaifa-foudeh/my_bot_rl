#!/usr/bin/env bash
# v3 (stereo) parallel training: learner w0 + NUM_WORKERS rollout workers, each with its own headless Gazebo.
# Stop with Ctrl+C in a terminal, or `kill -TERM <pid of this script>` when it was started detached (a detached
# script ignores SIGINT); either way the learner saves the agent and the replay buffer first.
# (GZ_PARTITION rl_v3_wN, ROS_DOMAIN_ID 80+N). Every process runs a few episodes and exits; the loops below recycle
# Gazebo and restart it, and the learner resumes from $MY_BOT_RL_CKPT_DIR_V3 (default: checkpoints/v3).
# Env options: NUM_WORKERS (default 3), W0_EPISODES (25 per cycle), WORKER_EPISODES (5 per cycle),
# MONITOR=0 (no live monitor window), GUI=true (Gazebo window for w0), CHASE_CAM=false (no chase camera on w0),
# W0_CYCLE_TIMEOUT / WORKER_CYCLE_TIMEOUT (seconds per cycle before it is restarted, default 10800 / 2400),
# MONITOR_DISPLAY (X display of the monitor window, default $DISPLAY; e.g. :99 for an Xvfb screen viewed through
# noVNC when WSLg cannot open windows).
# Needs the trained stereo network at checkpoints/v3/stereo_v3.pt (or MY_BOT_RL_STEREO_CKPT).
set -eo pipefail
if [ -z "${MY_BOT_RL_ROOT:-}" ]; then
    MY_BOT_RL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
fi
source "$MY_BOT_RL_ROOT/environment/activate_rl.sh"
export MY_BOT_RL_V3=1
LOG_DIR="${V3_LOG_DIR:-/tmp/rl_v3_logs}"
mkdir -p "$LOG_DIR"
export DISPLAY="${DISPLAY:-:0}"
AUTO_XAUTH=$(ls -t /run/user/$(id -u)/.mutter-Xwaylandauth.* 2>/dev/null | head -n 1 || true)
if [ -n "$AUTO_XAUTH" ]; then
    export XAUTHORITY="$AUTO_XAUTH"
fi

STOP_FLAG="/tmp/rl_v3_stop_flag"
rm -f "$STOP_FLAG"
PIDS=()

signal_partitions() {
    local SIG="$1" MATCH="${2:-}"
    for p in /proc/[0-9]*; do
        local pid="${p#/proc/}"
        [ "$pid" = "$$" ] && continue
        grep -qaE "GZ_PARTITION=rl_v3_w[0-9]" "$p/environ" 2>/dev/null || continue
        if [ -n "$MATCH" ] && ! grep -qa "$MATCH" "$p/cmdline" 2>/dev/null; then continue; fi
        kill -"$SIG" "$pid" 2>/dev/null || true
    done
}
partition_alive() {
    local MATCH="${1:-}"
    for p in /proc/[0-9]*; do
        [ "${p#/proc/}" = "$$" ] && continue
        grep -qaE "GZ_PARTITION=rl_v3_w[0-9]" "$p/environ" 2>/dev/null || continue
        if [ -z "$MATCH" ] || grep -qa "$MATCH" "$p/cmdline" 2>/dev/null; then return 0; fi
    done
    return 1
}
sweep_partition_gz() {
    local PART="$1"
    for p in /proc/[0-9]*; do
        grep -qa "GZ_PARTITION=${PART}" "$p/environ" 2>/dev/null || continue
        grep -qaE "gz sim|ruby|parameter_bridge|robot_state_publisher" "$p/cmdline" 2>/dev/null || continue
        kill -KILL "${p#/proc/}" 2>/dev/null || true
    done
}

cleanup() {
    trap - EXIT INT TERM
    touch "$STOP_FLAG"
    echo "Stopping v3 training (the learner saves the agent + replay, up to ~90 s)..."
    for p in "${PIDS[@]}"; do kill -KILL "$p" 2>/dev/null || true; done
    # SIGTERM, not SIGINT: processes started from a detached shell inherit SIGINT as ignored.
    # train_v3.py turns SIGTERM into its normal end (save agent + replay).
    signal_partitions TERM "train_v3.py"
    for _ in $(seq 1 90); do partition_alive "train_v3.py" || break; sleep 1; done
    signal_partitions TERM
    for _ in $(seq 1 10); do partition_alive || break; sleep 1; done
    signal_partitions KILL
    echo "v3 training stopped."
}
trap cleanup EXIT INT TERM

run_loop() {
    local WID="$1" ROLE="$2" EPS="$3"
    local PART="rl_v3_w${WID}" CYCLE=0 EXTRA="" TMO="${WORKER_CYCLE_TIMEOUT:-2400}"
    if [ "$ROLE" = learner ]; then
        EXTRA="chase_cam:=${CHASE_CAM:-true} gui:=${GUI:-false}"
        TMO="${W0_CYCLE_TIMEOUT:-10800}"
    fi
    while [ ! -f "$STOP_FLAG" ]; do
        CYCLE=$((CYCLE + 1))
        echo "=== [v3 w${WID} ${ROLE}] cycle ${CYCLE} $(date +%T) ===" >>"$LOG_DIR/w${WID}.log"
        (
            if [ "$ROLE" = learner ]; then OOM=500; else OOM=600; fi
            echo "$OOM" > /proc/self/oom_score_adj 2>/dev/null || true
            export ROS_DOMAIN_ID=$((80 + WID))
            export GZ_PARTITION="$PART"
            export GZ_WORKER_ID="$WID"
            # a hung cycle (e.g. a Gazebo service that never answers) gets SIGTERM after TMO s: the learner saves
            exec setsid nice -n $([ "$ROLE" = learner ] && echo 5 || echo 12) timeout --kill-after=120 "$TMO" \
                ros2 launch my_bot_rl v3.launch.py role:="$ROLE" worker_id:="$WID" episodes:="$EPS" $EXTRA
        ) >>"$LOG_DIR/w${WID}.log" 2>&1 &
        local LPID=$! RC=0
        wait "$LPID" || RC=$?
        if [ "$RC" = 124 ] || [ "$RC" = 137 ]; then
            echo "=== [v3 w${WID}] cycle ${CYCLE} hit its ${TMO} s limit (exit ${RC}) $(date +%T) ===" >>"$LOG_DIR/w${WID}.log"
        fi
        kill -TERM -"$LPID" 2>/dev/null || true
        sleep 2
        kill -KILL -"$LPID" 2>/dev/null || true
        sweep_partition_gz "$PART"
        sleep 1
    done
}

if [ "${MONITOR:-1}" != "0" ]; then
    # live monitor window (WSLg) on the learner's domain: Z_tilde, chase camera, LiDAR rings, actions, SR25
    (
        export ROS_DOMAIN_ID=80 MY_BOT_RL_STATUS_PATH=/tmp/training_status_v3.json
        export MY_BOT_RL_MONITOR_DEPTH_TOPIC=/rl/z_tilde
        if [ -n "${MONITOR_DISPLAY:-}" ]; then export DISPLAY="$MONITOR_DISPLAY"; unset XAUTHORITY; fi
        exec python3 "$MY_BOT_RL_ROOT/ros2_ws/install/my_bot_rl/lib/my_bot_rl/live_monitor.py"
    ) >>"$LOG_DIR/live_monitor.log" 2>&1 &
    PIDS+=("$!")
fi

run_loop 0 learner "${W0_EPISODES:-25}" &
W0_PID=$!
PIDS+=("$W0_PID")
sleep 8
for WID in $(seq 1 "${NUM_WORKERS:-3}"); do
    run_loop "$WID" worker "${WORKER_EPISODES:-5}" &
    PIDS+=("$!")
    sleep 4
done
wait "$W0_PID"
