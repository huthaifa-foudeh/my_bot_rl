#!/usr/bin/env bash
# Runs all 5 paired 25-seed ablation evaluations cleanly in 2 low-RAM parallel batches (3 + 2).
set -e

if [ -z "${MY_BOT_RL_ROOT:-}" ]; then
    MY_BOT_RL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
fi
source "$MY_BOT_RL_ROOT/environment/activate_rl.sh" >/dev/null 2>&1
SCRATCH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORLD="$MY_BOT_RL_ROOT/ros2_ws/install/my_bot_rl/share/my_bot_rl/worlds/terrain_fast.sdf"
PKG_SHARE="$MY_BOT_RL_ROOT/ros2_ws/install/my_bot_rl/share/my_bot_rl"


rm -rf /tmp/ablation_meshes /tmp/ablation_results
mkdir -p /tmp/ablation_meshes /tmp/ablation_results

cleanup_stacks() {
    ps -eo pid,args | awk '/gz sim|parameter_bridge|robot_state_publisher|run_ablation_worker|ros_gz_sim/ && !/awk/ {print $1}' | xargs -r kill -9 2>/dev/null || true
    sleep 1
}
trap cleanup_stacks EXIT INT TERM

echo "=== STEP 1: Pre-generating 25 brand-new unseen 20m x 12m test terrains ==="
python3 "$SCRATCH/gen_ablation_meshes.py"

run_batch() {
    local conds=("$@")
    local idx=0
    local worker_pids=()

    for cond in "${conds[@]}"; do
        idx=$((idx + 1))
        local dom=$((60 + idx))
        local part="ab_${cond}"
        echo "  -> Launching headless Gazebo stack for [$cond] (ROS_DOMAIN_ID=$dom, GZ_PARTITION=$part)"
        ROS_DOMAIN_ID=$dom GZ_PARTITION=$part ros2 launch my_bot_rl rsp.launch.py use_sim_time:=true > "/tmp/ablation_results/${cond}_rsp.log" 2>&1 &
        ROS_DOMAIN_ID=$dom GZ_PARTITION=$part ros2 launch ros_gz_sim gz_sim.launch.py gz_args:="-r -s $WORLD" > "/tmp/ablation_results/${cond}_gz.log" 2>&1 &
        sleep 2
        ROS_DOMAIN_ID=$dom GZ_PARTITION=$part ros2 run ros_gz_sim create -topic robot_description -name my_bot -x -7.5 -y -3.8 -z 0.15 > "/tmp/ablation_results/${cond}_spawn.log" 2>&1 &
        ROS_DOMAIN_ID=$dom GZ_PARTITION=$part ros2 run ros_gz_bridge parameter_bridge \
            /cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist \
            /scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan \
            /depth_camera@sensor_msgs/msg/Image[gz.msgs.Image \
            /imu@sensor_msgs/msg/Imu[gz.msgs.IMU \
            /clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock \
            /model/my_bot/pose@geometry_msgs/msg/Pose[gz.msgs.Pose \
            /world/obstacle_course/dynamic_pose/info@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V \
            --ros-args -r /model/my_bot/pose:=/sim/robot_pose -r /world/obstacle_course/dynamic_pose/info:=/sim/ground_truth_poses \
            > "/tmp/ablation_results/${cond}_bridge.log" 2>&1 &
        sleep 2
        ROS_DOMAIN_ID=$dom GZ_PARTITION=$part python3 "$SCRATCH/run_ablation_worker.py" --condition "$cond" > "/tmp/ablation_results/${cond}.log" 2>&1 &
        worker_pids+=("$!")
    done

    for pid in "${worker_pids[@]}"; do
        wait "$pid" || true
    done
    cleanup_stacks
}

echo "=== STEP 2: Batch 1 (baseline, teacher, zero_camera) — 25 seeds each ==="
run_batch baseline teacher zero_camera

echo "=== STEP 3: Batch 2 (zero_lidar, zero_tilt) — 25 seeds each ==="
run_batch zero_lidar zero_tilt

echo "=== ALL 5 ABLATION CONDITIONS COMPLETE ==="
python3 - <<'E'
import json
order = ["baseline", "teacher", "zero_camera", "zero_lidar", "zero_tilt"]
base_sr = None
print(f"{'Condition':14s} | {'SR%':>6s} | {'Wins':>5s} | {'Roll':>4s} | {'TimeOut':>7s} | {'AvgDone(s)':>10s} | {'AvgAll(s)':>9s} | {'AvgDist(m)':>10s} | {'vs Base':>8s}")
print("-" * 98)
for c in order:
    d = json.load(open(f"/tmp/ablation_results/{c}.json"))
    if c == "baseline":
        base_sr = d["success_rate_pct"]
    delta = f"{d['success_rate_pct'] - base_sr:+.1f}%" if base_sr is not None else "--"
    ad = f"{d['avg_sim_time_completed_s']:.2f}" if d['avg_sim_time_completed_s'] is not None else "N/A"
    print(f"{c:14s} | {d['success_rate_pct']:5.1f}% | {d['wins']:2d}/25 | {d['rollovers']:4d} | {d['timeouts']:7d} | {ad:>10s} | {d['avg_sim_time_all_s']:9.2f} | {d['avg_final_dist_m']:10.2f} | {delta:>8s}")
E
