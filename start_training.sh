#!/usr/bin/env bash
# Continue training (v2 curriculum) from checkpoints/best_actor.pt + replay buffer,
# with Gazebo visible for the learner (w0) and the live monitor dashboard.
#   ./start_training.sh                # GUI on, 2 extra headless workers
#   GUI=false NUM_WORKERS=3 ./start_training.sh
# Stop with Ctrl+C (weights are saved to ros2_ws/src/my_bot_rl/checkpoints/).
# Logs: /tmp/v24_train_w0.log (learner), /tmp/v24_train_w1.log ... (workers)
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export GUI="${GUI:-true}"
export NUM_WORKERS="${NUM_WORKERS:-2}"
echo "=== Training: GUI=$GUI, workers=$NUM_WORKERS (log: tail -f /tmp/v24_train_w0.log) ==="
exec bash tools/training/run_parallel_training_v2.sh
