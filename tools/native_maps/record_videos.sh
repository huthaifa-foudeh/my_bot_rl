#!/usr/bin/env bash
# Record policy episodes as MP4 (see record_episode.py). Starts its own headless Gazebo + bridges on
# ROS_DOMAIN_ID=80 / GZ_PARTITION=rl_rec, so it can run next to a training run, and stops them at the end.
#   tools/native_maps/record_videos.sh --source boxmaze --phase 5 --episodes 2 --ckpt ~/rl_ckpt_native/best_actor.pt
set -eo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$ROOT/environment/activate_rl.sh" >/dev/null 2>&1
export ROS_DOMAIN_ID=80 GZ_PARTITION=rl_rec GZ_WORKER_ID=9
LOG_DIR="${REC_LOG_DIR:-$HOME/episode_videos}"
mkdir -p "$LOG_DIR"

setsid ros2 launch "$ROOT/tools/native_maps/sim_only.launch.py" > "$LOG_DIR/rec_sim.log" 2>&1 &
SIM_PGID=$!
setsid ros2 run ros_gz_bridge parameter_bridge \
    /rec/overview@sensor_msgs/msg/Image[gz.msgs.Image /rec/chase@sensor_msgs/msg/Image[gz.msgs.Image \
    > "$LOG_DIR/rec_bridge.log" 2>&1 &
BR_PGID=$!
cleanup() {
    kill -INT -"$SIM_PGID" -"$BR_PGID" 2>/dev/null || true
    sleep 4
    kill -KILL -"$SIM_PGID" -"$BR_PGID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM
sleep 15
python3 "$ROOT/tools/native_maps/record_episode.py" "$@"
