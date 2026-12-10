# v3: two cameras instead of a depth camera (branch `stereo-mlp`)

This is the second experiment log of the project, in the same format as `EXPERIMENTS.md`: what we saw, what we
changed, and why. It covers the move from a simulated depth camera to a stereo pair, which the real robot can carry.

## 1. Why v3

v2 navigates with a depth camera that exists only in simulation. The real robot has two ordinary cameras, so a v2
policy cannot be deployed as it is. The v3 design (the specification in `docs/specification/`) replaces the depth
camera with a stereo pair and the transformer with smaller networks:

- a **stereo network**, trained first and then frozen, that turns the two 128x128 images into a 32x32 depth map
  `Z~ = round(255 * exp(-0.5 Z))`;
- a **circular 1-D polar CNN** for the 256 LiDAR rays;
- a **residual MLP actor** with a 128-D GRU memory (the partially observed maze needs memory);
- a **twin critic** with three 16-D heads (goal, tilt, proximity), as in v2.

Before building it we reviewed the specification (`docs/specification/REVIEW.md`). The verdict was "it can work, but
not as written": the stereo network diverged as specified, and the recurrent training had several gaps. Section 3
lists what we changed.

## 2. The stereo pair in simulation

| Item | Value |
|---|---|
| Cameras | two 128x128 cameras, horizontal FOV 1.05 rad (focal length 110.49 px), baseline 0.14 m |
| Position | (0.175, +-0.070, 0.075) m on the chassis, where the old depth camera was |
| Image format | 16-bit linear gray (L16), then a camera response: gamma 2.2, one auto-exposure gain for both images (mean toward 0.45, gain clipped to [0.6, 3]) |
| Geometry check | a point at depth Z appears d = 110.49 * 0.14 / Z pixels further left in the right image |

Two things were added so the stereo network cannot rely on simulation shortcuts:

- **Textures.** Plain one-colour walls carry no texture to match between the two images. Every course now gets its own
  textures (`terrain/textures.py`), and no two courses share them.
- **Random lighting.** Every episode gets a random sun direction, colour and strength plus a fill light
  (`terrain/lighting.py`). Without this, the network would learn one fixed lighting.

### 2.1 Stage 0 data: stereo pairs with true depth

`scripts/collect_stereo_v3.py` renders pairs on the training courses (phases 1–8) with the true depth from a depth
camera at the left camera. Instead of driving a teacher, a camera rig is teleported to sampled poses on the course's
path or in its free space, at the robot's camera height:

- 35 % of the views get a random pitch/roll of up to +-28 deg (the robot tilts on rough ground);
- 40 % of the views are followed by a close view, 0.25–0.60 m from the wall ahead (the hardest case for stereo);
- the courses are split 80/10/10 into train/validation/test by course seed, so test courses are never seen in training.

Three Gazebo servers in parallel collected **50,045 pairs from 294 courses in 86 minutes** (about 195 pairs per
minute per server), with no rejected views and no time-outs. Each server is restarted every 8 courses because
Gazebo's memory grows with every new mesh. The split by course gave 38,473 training, 6,806 validation and 4,766 test
pairs.

Result of Stage 0: *pending (section 5).*

## 3. Changes to the specification, and why

### 3.1 Fixes from the review

| Problem in the specification | Change | Why |
|---|---|---|
| The critic is trained on memory states the actor never produces | The critic's memory is rebuilt the same way as the actor's: start from the stored memory and replay up to 3 steps ("stored-state burn-in"); the target actor does the same | Otherwise the critic judges situations that never happen |
| The gradient of Q flows into the GRU memory | The memory is detached where the critic reads it in the actor loss | The memory should learn to remember, not to please the critic |
| The actor starts learning from an untrained critic | Critic-only warm-up: at least 3,000 student transitions and 3,000 critic updates after the BC warm start | An untrained critic gives random gradients that erase what BC taught |
| A time-out is treated as a terminal state | A separate `terminal` flag (goal or rollover only); time-outs and the novelty cut bootstrap | A time-out does not mean the next state is worthless |
| The Q heads train in low precision | Last layer of each Q head and the TD target in FP32 | Small differences between Q values matter |
| The robot does not know how far the goal is when it is far away | log(1 + distance to goal) added to the dynamics input | The goal encoding saturates with distance |
| Teacher episodes enter the TD loss | Teacher episodes are marked as a whole; TD learns from student rows only, and teacher rows add a BC term in proportion to their share of the batch | Teacher actions come from a different policy |

### 3.2 Gaps we had to fill

The specification names some parts without defining them. Our definitions:

- **Geodesic memory head (L_mem,geo).** From the memory, predict the direction of the shortest path to the goal at the
  next step (a 2-D unit vector in the robot frame). The direction comes from the course's distance field, computed
  numerically. It is used only in training, as a hint of what is worth remembering.
- **Auxiliary memory head (L_mem,aux).** 19 outputs, as in v2: the next goal position, the mean wheel speed and the
  closeness of the 16 LiDAR sectors.
- **Stage mapping.** The specification's curriculum has a stage (S-curves) that our courses do not have. Our phases
  1–2 (caves) are its stage 1, phases 3–7 its stage 3, and stage 4 trains on phases 5–8 in balance with an A* teacher
  in 20 % of the episodes, decreasing as success rises.

### 3.3 Reward and episode end

- The 2.5x proximity penalty now also applies **behind** the robot, so reversing into a wall costs as much as driving
  into one.
- In mazes (phase 3 and up), turning toward the shortest path is rewarded: +0.35 * change of cos(angle between the
  heading and the path direction).
- v2 ended an episode after 80 steps without movement. v3 uses **spatial novelty** instead: the episode is cut after 90
  steps without entering a new 1 m cell or getting 0.5 m closer along the path, and only if the current cell has
  been visited at least 3 times. A robot that keeps exploring is not cut; a robot circling in place is.

## 4. Engineering observations

### 4.1 The learner was limited by kernel launches, not by the GPU

**Observation.** One update (critic, and the actor every second update) took 89 ms for the critic alone and 178 ms on
average with the actor, while Gazebo was running. The networks are small, so this was suspicious. The PyTorch
profiler showed about 5,900 small GPU kernel launches per update; the time went into launching them, not into
computing.

**Change.** Every step shape is fixed (batch size, burn-in, unroll length), so each step (forward, backward, gradient
clipping and the AdamW update) is recorded once as a **CUDA graph** and then replayed as one launch. The new samples
are copied into fixed buffers before each replay.

**Result.** 23 ms for a critic update and 34 ms on average with the actor, under the same load: about 5x faster, for
204 MiB of GPU memory. A test checks that the graph and the normal path give the same weights after the same updates.
Because the learner is now cheap, we raised the update-to-data ratio from 0.5 to 1 gradient update per collected
step, the usual value for TD3 (v2 ran about 0.3, limited by its slower learner).

### 4.2 Stopping and recycling cleanly

- **Observation.** Training runs detached from any terminal. A script started this way inherits SIGINT (Ctrl+C) as
  ignored, and Python keeps it ignored, so the v2 way of stopping (SIGINT to the learner) would have killed the
  learner without saving. **Change:** the learner handles SIGINT and SIGTERM itself and saves the agent and the replay
  buffer before it exits; the launcher stops it with SIGTERM. Tested on the same detached process chain.
- **Observation.** When `ros2 launch` ends, it stops Gazebo's `ruby` wrapper, but the Gazebo server under it can
  survive. After the smoke test, three such servers were still running an hour later and slowed the machine.
  **Change:** none needed for training. The launcher already removes every process of a worker's Gazebo partition
  after each cycle. A test that calls `ros2 launch` directly has to do the same afterwards.

### 4.3 Smoke test (one learner, one worker, shortened warm-up)

- BC warm start: BC loss 0.274 -> 0.025 (gate: below 0.07);
- the critic-only warm-up ran, then actor updates started with finite losses (critic 0.10, actor 0.22);
- the learner saved the agent and the replay buffer, and a second run resumed from them.

An episode took 70–95 s of wall time in this test, because the data collection ran at the same time. The stereo
network takes 11–45 ms per frame on one CPU thread.

## 5. Results

*Pending: the Stage-0 gate of the stereo network on the Gazebo test courses, and the v3 reinforcement-learning run.*

## 6. Reproducing

```bash
cd ~/my_bot_rl && source environment/activate_rl.sh
(cd ros2_ws && colcon build --packages-select my_bot_rl) && source ros2_ws/install/setup.bash
cd ros2_ws/src/my_bot_rl
# Stage 0: collect the pairs, then train and gate the stereo network
python3 scripts/collect_stereo_v3.py --out ~/my_bot_rl_data/stereo_v3/gazebo --pairs 50000 --servers 3
python3 scripts/train_stereo_v3.py --data ~/my_bot_rl_data/stereo_v3/gazebo \
    --out checkpoints/v3/stereo_v3.pt --init ../../../docs/specification/review_results/model_fixed.pt
# v3 training: learner + 3 workers, each with its own Gazebo, plus the live monitor
~/my_bot_rl/tools/training/run_parallel_training_v3.sh
```

Every episode is recorded in `checkpoints/v3/training_report_v3.json`; the live state is in
`/tmp/training_status_v3.json` and the logs in `/tmp/rl_v3_logs/`.
