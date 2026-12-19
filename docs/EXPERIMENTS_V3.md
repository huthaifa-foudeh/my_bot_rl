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

Result of Stage 0: section 5.1.

## 3. Changes to the specification, and why

### 3.1 Fixes from the review

| Problem in the specification | Change | Why |
|---|---|---|
| The critic is trained on memory states the actor never produces | The critic's memory is rebuilt the same way as the actor's: start from the stored memory and replay up to 3 steps ("stored-state burn-in"); the target actor does the same | Otherwise the critic judges situations that never happen |
| The gradient of Q flows into the GRU memory | The memory is detached where the critic reads it in the actor loss | The memory should learn to remember, not to please the critic |
| The actor starts learning from an untrained critic | Critic-only warm-up: at least 3,000 student transitions and 3,000 critic updates after the BC warm start | An untrained critic gives random gradients that erase what BC taught |
| A time-out is treated as a terminal state | A separate `terminal` flag (goal or rollover only); time-outs and the novelty cut bootstrap. Since 2026-12-11 they also carry no penalty (section 5.2) | A time-out does not mean the next state is worthless |
| The Q heads train in low precision | Last layer of each Q head and the TD target in FP32 | Small differences between Q values matter |
| The robot does not know how far the goal is when it is far away | log(1 + distance to goal) added to the dynamics input | The goal encoding saturates with distance |
| Teacher episodes enter the TD loss | Teacher episodes are marked as a whole; TD learns from student rows only, and teacher rows add a BC term in proportion to their share of the batch | Teacher actions come from a different policy |
| The clipped double-Q minimum is taken element-wise over the 48 channels | Since 2026-12-12 the TD target takes, per sample, the whole 48-D vector of the twin whose `scalar_q` is lower (section 5.2) | Taking the minimum channel by channel piles up the twins' disagreement across the channels. The critic then expected many times the tilt and proximity cost the robot met, and the robot grew too cautious |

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
- **A teacher in stage 3 (tried during the run, then turned off).** The specification has no teacher in stage 3.
  After phase 4 stayed at 40 % for 3.5 hours (section 5.2), we let the stage-4 teacher run in stage 3 too, with the
  same formula on the current phase's SR100 (`--stage3-teacher 1`). After 3 hours it showed no gain and we turned it
  off; phase 4 passed half an hour later, so its effect is unclear (section 5.2). The default is `0`, the
  specification; the option stays.
- **Visit features (from phase 5 on, `MY_BOT_RL_V3_VISIT_FEATURES=1`).** The specification has no explicit memory.
  The review suggested one in case the GRU's short training sequences limit the robot (`REVIEW.md`, section 5), and
  phases 4–5 showed that they do (section 5.2).
  - Six inputs join the dynamics vector, which becomes [proprio 16 | visit 6 | log-distance 1]:
    - how long the robot has spent in its current 1 m cell;
    - the same for the cells 1 m ahead, left, right and behind;
    - how close the novelty cut is. Since 18:17 on 2026-12-11 this input is always 0, because it made the critic
      drift (section 5.2). The slot stays, so the network shapes did not change.
  - They come from the cell counts of the novelty rule (section 3.3). These count steps, not entries, and one pass
    through a cell takes about 10 steps. So each cell reads log(1 + steps) / log(101): 0 if the robot never entered
    it, about 0.5 after one pass, and 1 after about 8 passes.
  - With these inputs the robot can prefer the way it has used least, as in Trémaux's rule for mazes.
  - They need the robot's position, which the goal input already needs.
  - The default is `0`, the specification's network.

### 3.3 Reward and episode end

- The 2.5x proximity penalty now also applies **behind** the robot, so reversing into a wall costs as much as driving
  into one.
- In mazes (phase 3 and up), turning toward the shortest path is rewarded: +0.35 * change of cos(angle between the
  heading and the path direction).
- v2 ended an episode after 80 steps without movement. v3 uses **spatial novelty** instead: the episode is cut after 90
  steps without entering a new 1 m cell or getting 0.5 m closer along the path, and only if the current cell has
  been visited at least 3 times. A robot that keeps exploring is not cut; a robot circling in place is.
- Since 21:36 on 2026-12-11, a time-out or a novelty cut carries **no reward of its own** (`CUT_PENALTY = 0` in
  `env/nav_env_v3.py`). Before, v3 kept v2's −3 on r_goal. With the visit features, the critic could tell when that
  −3 would come and counted it again at every bootstrap (section 5.2).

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

### 4.4 A restart by Windows Update

At 05:30 on the second night (2026-12-11), Windows Update restarted the computer by itself. It restarted it again at
05:33 and 08:00. Windows' System log shows that `MoUsoCoreWorker.exe` started the restart on behalf of SYSTEM. The run
stopped in phase 5, but nothing was lost apart from the episodes in progress: the learner had saved the agent and the
replay at 05:28–05:30. The run resumed from that save at 15:00.

The logs and the shared chunk directory were in `/tmp`, which is empty again after WSL restarts, so the night's
logs were lost. `training_report_v3.json` keeps the last 400 episodes (learner and workers), so the end of the night
survived there; the phase-5 numbers in section 5.2 come from it. Since then the logs go to `~/train_logs/rl_v3_logs` (`V3_LOG_DIR`). Before a long run, pause Windows
updates.

## 5. Results

### 5.1 Stage 0: the stereo network on the Gazebo test courses

The "fixed" stereo network (123,345 parameters) started from the weights of the review's run on synthetic
ray-traced pairs (`docs/specification/review_results/model_fixed.pt`). It was trained for 40 epochs on the Gazebo
pairs, which took 34 minutes on the GTX 1660 Ti. The checkpoint with the best validation EPE (epoch 39) was then tested
on the 4,766 pairs of the test courses, which it never saw.

| Metric on the test courses | Result | Gate | Passed |
|---|---|---|---|
| EPE of D~ (1/4-resolution px) | 0.325 | ≤ 0.35 | yes |
| outliers > 3 px | 1.1 % | ≤ 4 % | yes |
| exp(-0.5 Z) MAE | 0.0221 | ≤ 0.025 | yes |
| latency, batch 1, FP32, GTX 1660 Ti | 1.2 ms | ≤ 2.5 ms | yes |
| depth MAE, 0.24–0.6 m | 1.97 cm | ≤ 2 cm | yes, just |
| depth MAE, 0.6–1.2 m | 5.5 cm | ≤ 6 cm | yes |
| depth MAE, 1.2–2.0 m | 13.4 cm | ≤ 20 cm | yes |
| depth MAE, 2–10 m | 53.5 cm | none | |
| specification's gate (a): depth MAE over 0–2 m | 5.4 cm | ≤ 4.5 cm | no (replaced, see below) |

| Epoch | 1 | 5 | 10 | 20 | 30 | 40 |
|---|---|---|---|---|---|---|
| validation EPE (px) | 0.484 | 0.428 | 0.403 | 0.364 | 0.342 | 0.333 |
| validation depth MAE, 0–2 m (cm) | 8.1 | 7.4 | 6.9 | 5.7 | 5.6 | 5.3 |

No step produced a non-finite loss, and the gradient-norm clip at 100 was reached only in the first epoch.

- **Observation.** Every criterion passes except the specification's gate (a). The review predicted this
  (`REVIEW.md`, 3.2). A disparity error turns into a depth error that grows with the square of the depth. At the EPE
  gate of 0.35 px this is about 2 cm at 0.5 m but about 36 cm at 2 m. So a single MAE over 0–2 m mostly measures the
  far pixels, and it cannot be met together with gate (b).
  **Change.** The review had already replaced gate (a) with the per-band gate (fix 7). The training script still
  counted (a) in its pass decision, so the run printed "NOT PASSED". We took (a) out of the decision (it is still
  reported, as `spec_gate_a`) and recomputed the gate from the same test metrics, without retraining. The report file
  (`checkpoints/v3/stereo_v3_report.json`) keeps a note of the original result.
- **Observation.** The close band (0.24–0.6 m) matters most for not hitting walls, and it passes with almost no
  margin: 1.97 cm against 2 cm. The pixels whose match lies left of the right image are 20 % of the image, and their
  error is about twice the average (0.63 px against 0.33 px).
- **Observation.** The validation error was still falling slowly at epoch 40. More data, or more epochs at a low
  learning rate, should improve the network further. We kept this network so that the reinforcement learning could
  start; it can be swapped later, because the stereo network is frozen and the policy only sees its output.
- In the workers, the stereo network runs on one CPU thread in about 18–20 ms per frame, small next to the 0.3 s
  control step.

### 5.2 v3 reinforcement learning

Started on 2026-12-10 at 16:23 with the learner and three workers, each with its own Gazebo.

**Warm start (stage 1, phase 1).**
- 12 teacher episodes with the v1 cave teacher, then 2,000 BC steps on 1,647 teacher transitions (4 minutes). The BC
  loss fell from 0.307 to 0.0047, far below the gate of 0.07. While BC ran, the workers drove 12 more teacher
  episodes.
- Critic-only warm-up: 4,045 critic updates on 3,401 student transitions. The actor started learning at 16:44,
  21 minutes after the start.

**Observation: the teacher is weak in phase 1.** The v1 teacher reached the goal in only 10 of its 24 episodes
(42 %). In 9 it stopped making progress and the novelty rule ended the episode, and in 5 it ran out of steps. The
student copied it. Before the actor started learning, it reached the goal in 5 of 9 episodes on w0 (56 %), and in 7 of
21 noisy worker episodes (33 %, with 2 rollovers). To pass stage 1 (80 % over 25 episodes), the student has to beat
its teacher clearly, and that is the job of the reinforcement learning. The robot itself is the same as in v2: the
new camera links have no collision shape and weigh 10 g each.

**Observation: a dip when the actor starts learning, then a fast rise.** All student episodes in phase 1 (w0 without
noise, the workers with exploration noise), in 10-minute bins after the actor was switched on:

| Minutes after the switch | Reached the goal | Rollovers |
|---|---|---|
| before | 11 / 29 (38 %) | 2 |
| 0–10 | 4 / 28 (14 %) | 7 |
| 10–20 | 7 / 33 (21 %) | 4 |
| 20–30 | 8 / 25 (32 %) | 3 |
| 30–40 | 23 / 32 (72 %) | 0 |
| 40–50 | 34 / 37 (92 %) | 0 |
| 50–60 | 28 / 36 (78 %) | 0 |
| 60–66 | 21 / 24 (88 %) | 0 |

On the teacher rows, the BC error jumped from 0.0047 to 0.029 in the first learner episode, then fell back to
0.005–0.008. The review predicted such a dip (`REVIEW.md`, 2.3). We looked for its cause while it was happening:

- **Hypothesis 1: Adam's memory of the BC phase.** The actor's optimizer keeps running averages of the squared
  gradients from BC, where the gradients are small. When the larger RL gradients arrive, the first steps would be
  much larger than the learning rate until those averages catch up. **Test:** offline, on a copy of the saved agent
  and replay, we re-converged BC and then ran the same 600 actor updates three ways: optimizer state kept, optimizer
  reset, and reset plus a learning-rate ramp (`tools/v3_checks/bc_to_rl_switch.py`; the full numbers are in
  `bc_to_rl_switch_results.json` next to it).

  | After 50 actor updates | state kept | reset | reset + ramp |
  |---|---|---|---|
  | step size, in units of one plain learning-rate step | 0.48 | 0.31 | 0.02 |
  | distance of the actor weights from BC | 1.70 | 1.13 | 0.14 |
  | mean change of the actions on student states | 0.22 | 0.20 | 0.09 |
  | BC error on teacher states | 0.028 | 0.025 | 0.010 |

  The kept state makes the first steps only about 1.5 times larger: the RL gradients were 2–4 times the BC gradients,
  not 20 times. And all three variants end up in the same place: a mean action change of about 0.25 and a BC error
  about five times its BC value. With the kept or reset optimizer this took 150–200 actor updates, and with the ramp
  about 400. **Result:** the hypothesis is rejected as the main cause.
  **Change kept anyway:** when the actor starts learning, it now gets a fresh optimizer, and its learning rate ramps up
  over 1,000 actor updates. This does not change where the policy goes. It makes the first changes about ten times
  smaller, so the critic sees the new behaviour while it appears gradually, instead of after a jump.
- **Hypothesis 2: on its own states, the student is held near the teacher only indirectly.** In all three variants,
  the policy settled at the same distance from BC, so the RL term has its own optimum. The BC term only acts on the
  teacher's states, and it fades as student data dilutes the 24 teacher episodes. v2 did not run its first phases
  like this (`scripts/train.py`, `compute_phase_schedules`). In phase 1 it used DAgger: the v1 teacher, which needs
  only the LiDAR and the goal, labelled the student's own states, with a weight going from 0.60 to 0.20. On top of
  that, a third of the worker episodes were driven by the teacher. Phase 2 used the same with less weight, and phases
  3–5 used A* teacher episodes. The v3 specification keeps only the 12-episode warm-up and the A* teacher of stage 4.
  **Decision:** we kept the specification as it is, because the success rate was recovering in the third bin, and
  set a limit: if stage 1 was still at the teacher's level after about two hours of reinforcement learning, we would
  add v2's DAgger for phases 1–2. **Result:** it was not needed (next paragraph).

**Result: phase 1 passed, and the student beat its teacher.** From 30 minutes after the switch, the success rate
stayed between 72 % and 92 %, with no rollover. Phase 1 passed the stage-1 gate (SR25 ≥ 80 % and at most 2 % rollovers
over the last 50 episodes) at 17:50, at w0 episode 73 with SR25 = 88 %. That was 66 minutes after the actor started
learning and 87 minutes after the start of the run. The student now reaches the goal in about 66 steps, where the
teacher needed about 100, and the teacher reached it in only 42 % of its episodes. So the dip after the switch was
temporary, and the reinforcement learning did what the specification expects of it. In the same time, the critic's Q
values rose from about 0.3 to about 4: it learned what reaching the goal is worth.

**Phase 2 (caves, still stage 1).** Passed at 18:34, 44 minutes after phase 1, at w0 episode 123. Over the phase,
w0 reached the goal in 43 of 50 episodes (86 %) and the noisy workers in 100 of 119 (84 %), with one rollover in
total, in about 72–76 steps per success. The skills of phase 1 carried over almost at once.

| Phase | Passed at | Time in phase | w0 episodes (success) | Worker episodes (success) | Rollovers |
|---|---|---|---|---|---|
| 1 | 17:50 | 66 min of actor updates (87 min of run) | 69 (57 %) | 177 (56 %) | 16 |
| 2 | 18:34 | 44 min | 50 (86 %) | 119 (84 %) | 1 |
| 3 | 19:54 | 80 min | 100 (53 %) | 218 (52 %) | 6 |
| 4 | 03:02 | 7 h 07 min | 474 (39 %) | 1,103 (42 %) | 41 |

Phase 1 counts every student episode, including the dip after the switch. From phase 3 on (stage 3: mazes, P3–P7),
a phase passes at SR100 ≥ 50 %, so it needs at least 100 w0 episodes, and the LiDAR is dropped from 20 % of the
training rows so that the actor also learns to rely on the stereo depth.

**Phase 3 (the first maze, stage 3).** Passed at 19:54, after the minimum of 100 w0 episodes, with SR100 = 53 %.
v2 used A* teacher episodes in phases 3–5 (20–30 % of the workers' episodes); v3 passed phase 3 without any teacher.
Most failures were novelty cuts (stuck or circling in the maze), not rollovers. By then the replay buffer had filled
up (66,000 transitions), so the 24 teacher episodes had been overwritten and the BC term was zero: from here on the
actor learns from reinforcement learning only, as the specification intends for stage 3.

The actor of every passed phase is kept in git (`checkpoints/v3/actor_phaseN_passed.pt`, 8.5 MB each).

**Phase 4: a plateau at 40 %.** After its first 20 episodes, the student reached about 40 % in phase 4 and stayed
there. Over 244 w0 episodes (3.5 hours, 19:55–23:31), every block of 20 episodes reached the goal 7 to 9 times, the
noisy workers reached it in 46 % of 598 episodes, and SR100 ended at 38 %, below the gate of 50 %. Most failures were
novelty cuts again (137 of the 150 failures on w0: stuck or circling), and 13 were rollovers. The critic followed the
lower returns: its mean Q fell from about +3 at the start of the phase to about 0 and stayed there, while its loss
stayed between 0.12 and 0.32, so it did not diverge.

**Change: the A* teacher in stage 3.** We had set the rule in advance: if SR100 was still below 45 % at 23:30 with
no rise, we would add a teacher. At 23:32 we turned on the A* teacher in stage 3. This is a deviation from the
specification, but it only uses the specification's own stage-4 mechanism:

- The workers let the A* teacher drive 20 % × clip(1 − SR100 / 0.70, 0, 1) of their episodes, with the SR100 of the
  current phase: about 9 % at 38 %, and none from 70 % on.
- Teacher episodes never enter the TD loss. The actor imitates them through the BC term on teacher rows (λbc = 0.25).
- w0 stays a pure student, so the promotion gate still measures the student alone.

v2 did the same in its maze phases 3–5, with 20–30 % teacher episodes. The code changes are in
`agent/v3_common.py` (`teacher_freq`, `worker_mode`), `scripts/train_v3.py` and `scripts/worker_v3.py`.

**Interim result at 02:28: no gain.** The teacher ran from 23:47. It reached the goal in 30 of its 45
episodes (67 %), much more often than the student. But w0 reached the goal in 39 % of its episodes after the teacher
came on and in 38 % before. The noisy workers fell from 45 % to 37 %, with the same mix of routes (mean path 10.8 m
before, 11.0 m after); the drop was on the long routes (10–12 m: 42 % → 30 %). At this share, teacher rows were
about 10 % of the replay, and the actor sees them only through the BC term. At 02:35 we turned the teacher off again
(the default of `--stage3-teacher` is back to 0, the specification).

**Where the student fails.** Each episode logs its course before it starts, so we paired 1,512 phase-4 episodes with
their courses:

| Path length to the goal | < 8 m | 8–10 m | 10–12 m | 12–14 m | ≥ 14 m |
|---|---|---|---|---|---|
| w0 | 84 % (25) | 51 % (154) | 34 % (155) | 16 % (58) | 12 % (48) |
| workers | 88 % (50) | 59 % (354) | 38 % (343) | 22 % (153) | 14 % (127) |
| A* teacher | 3 / 3 | 61 % (18) | 81 % (16) | 1 / 3 | 2 / 5 |

The number of dead ends matters much less (w0: 39–42 % with 0–2 dead-end nodes, 28–32 % with 3 or more). 824 of the
864 student failures were novelty cuts. These fire only after 90 steps without a new cell or progress along the path,
in a cell visited at least 3 times, so the robot was circling in places it had already been. 95 % of the failures
ended more than 2 m from the goal: on average the robot got from 7.8 m to 5.8 m and then circled. So the student
handles short routes and fails on routes that need a long detour.

The review predicted this limit (`REVIEW.md`, section 5): four steps of truncated BPTT (1.2 s) cannot teach a memory
that lasts several seconds. It suggested longer training sequences or explicit memory features (visit counts) if this
mattered, and in phase 4 it does.

**Phase 4 passed at 03:02, at the gate itself (SR100 = 50 %).** w0's success in blocks of the phase:

| w0 episodes in phase 4 | Time | Teacher | Reached the goal |
|---|---|---|---|
| 1–260 | 19:55–23:46 | off | 98 / 260 (38 %) |
| 261–380 | 23:46–01:40 | on | 39 / 120 (33 %) |
| 381–474 | 01:42–03:02 | on until 02:35 (last teacher episode 02:43) | 47 / 94 (50 %) |

So the conclusion of 02:28 came too early, but we cannot say that the teacher made the difference either. The rise
came about two hours after the teacher came on, when its episodes had built up in the replay, and the replay still
held them when the phase passed (they are overwritten over about three hours). It can also be partly chance: even if
the true rate had only risen to about 45 %, a 100-episode window would touch 50 % from time to time, and the phase
passes on the first window that does. Phase 4 took 7 hours, 474 w0 episodes and 1,103 worker episodes, more than phases 1–3 together.

We keep the teacher off (the specification) and watch phase 5. If phase 5 stalls in the same way, the next step is the
review's memory features (visit counts), not the teacher.

**Phase 5: longer routes, and success fell to 14 %.** Phase 5's courses are longer than phase 4's. Across the 179
phase-5 courses in the logs, the mean path is 13.4 m (phase 4: about 11 m), and 40 % of the routes are 14 m or longer
(phase 4: 12 %). In phase 4 the student reached the goal on only 12 % of those long routes.

- **03:02–05:30.** w0 drove about 150 phase-5 episodes before the restart. The report kept the last 400 episodes
  (section 4.4): the last 117 of w0's and 283 of the workers'. In those, w0 reached the goal 16 times (14 %) and the
  noisy workers 66 times (23 %). There was no rise: in blocks of 20 w0 episodes, the goal was reached 4, 3, 4, 0, 4
  and 1 time (the last block had 17 episodes).
- **How the episodes ended.** Of the 117 w0 episodes, 97 ended in a novelty cut and 4 in a rollover. Of the 318
  failed student episodes, only 6 ended within 2 m of the goal; on average they ended 6.4 m away.
- **After the restart (section 4.4), 15:02–15:43.** Nothing changed: w0 reached the goal in 8 of 47 episodes (17 %)
  and the workers in 19 of 129 (15 %).

**Change at 15:45: visit features.** This was the stall we had planned for after phase 4, so we took the planned
step: the review's explicit memory (section 3.2), not the teacher.

- **The switch.** The learner stopped and saved. On loading, the checkpoint was migrated: the new inputs got weights
  of zero, so the policy and the critic gave exactly the same outputs as before. The optimizers restarted, and the
  actor's learning rate ramps up over 1,000 updates, as at the BC → RL switch.
- **The older data.** The 65,000 transitions already in the replay have zeros for the new inputs. A zero input gives
  its weights no gradient, so these rows neither train nor bias the new weights. Real rows are never all zero,
  because the current cell reads at least 0.15.
- **Tests.** Unit tests cover the features, the replay field, the migration (same outputs) and the CUDA-graph path
  (`test/test_visit_features_v3.py`).
- **First check.** Two minutes after the switch, the new weights had grown from 0 to about 3·10⁻⁴ (the proprio
  weights average 0.13), and the losses stayed where they had been.
- **Backup.** The state from before the switch is backed up outside the repository, in
  `~/my_bot_rl_backups/v3_before_visit_2026-12-11/`.

**Observation: the critic drifted while the returns stayed flat.** In the 2.5 hours after the switch, the critic's
mean Q fell from about −6.5 to −16 (−17.8 at 18:07), and the fall sped up after 17:30. L_Q rose from
about 0.2 to 0.7, and L_A from 0.45 to 1.0. The robot's episodes did not get worse in the same way: w0's median
return stayed near −9 in every block of 20 episodes, and the return per step stayed between −0.04 and −0.15. The
logged return and Q use the same weights for the three heads, and with γ = 0.98 a constant −0.1 per step is worth
−5. So a Q of −16 means the critic expected about three times the penalty the robot actually received.

| w0 episodes (20 each) | Goals | Median return | Return per step | Mean Q | L_Q | L_A |
|---|---|---|---|---|---|---|
| 15:02–15:19 | 1 | −9.4 | −0.12 | −6.6 | 0.22 | 0.46 |
| 15:20–15:35 | 5 | −8.8 | −0.04 | −6.5 | 0.21 | 0.42 |
| 15:36–15:53 (switch at 15:45) | 5 | −9.2 | −0.11 | −6.5 | 0.28 | 0.47 |
| 15:54–16:11 | 2 | −9.6 | −0.08 | −7.1 | 0.27 | 0.50 |
| 16:12–16:28 | 3 | −9.2 | −0.14 | −7.9 | 0.25 | 0.54 |
| 16:29–16:49 | 0 | −11.1 | −0.10 | −8.5 | 0.23 | 0.58 |
| 16:50–17:07 | 0 | −9.1 | −0.11 | −8.4 | 0.24 | 0.58 |
| 17:08–17:25 | 2 | −10.1 | −0.08 | −9.3 | 0.24 | 0.62 |
| 17:26–17:39 | 4 | −8.7 | −0.05 | −10.1 | 0.35 | 0.71 |
| 17:40–17:58 | 0 | −9.1 | −0.09 | −13.0 | 0.44 | 0.88 |
| 17:59–18:10 (12 episodes) | 1 | −9.8 | −0.15 | −16.2 | 0.69 | 1.07 |

Success did not rise either. From 15:45 to 18:16, w0 reached the goal in 15 of 168 episodes (9 %; in the 43 minutes
before: 8 of 49, 16 %), and the noisy workers in 56 of 461 (12 %; before: 20 of 133, 15 %).

**Diagnosis: the novelty timer.**
- **The critic leaned on it most.** In the critic's dynamics encoder, the timer's input column had the largest weights
  of all 23 inputs: norm 2.2, against 0.8–1.1 for the other visit features and 1.4 on average for the proprio inputs.
  In the actor it was 0.4.
- **It reaches 1 in only one kind of state:** the one in which a novelty cut ends the episode. The cut is a truncation,
  so the learner bootstraps from that state. But no transition ever starts there, so the critic is never trained on
  it and can only extrapolate.
- **Why that drags Q down.** The minimum of the twin critics keeps the more pessimistic of two extrapolations, and
  bootstrapping carries it back along the episode.
- **The known rule for time limits** (Pardo et al. 2018, "Time Limits in Reinforcement Learning"): either the agent
  does not observe how close the limit is and the learner bootstraps through it, or it observes it and the limit is
  terminal. Here a terminal cut would make cutting attractive: the rewards are negative, so ending early would pay.
  So the timer has to go.
- (The second attempt, below, shows that the timer was only the sharpest way to predict the real problem: the −3
  penalty at the cut.)

**Change at 18:17: visit features without the timer.**
- **The timer input is now always 0** (`VISIT_TIMER = False` in `env/nav_env_v3.py`). The slot stays, so the network
  shapes do not change, and a zero input leaves its weights at zero.
- **Same start as the first attempt.** We went back to the state saved at 15:44, before the first switch, and
  switched again. So the timer is the only difference between the two attempts.
- **The first attempt is kept** in `~/my_bot_rl_backups/v3_visit6_timer_2026-12-11/`: agent, replay, report and logs.
- **Tests.** All 46 unit tests pass, including a new one for the timer switch.
- **First check.** After the restart, Q started at −6.8 to −7.2, as at the first switch.

**Result at 21:36: Q still fell, more slowly, and success stayed at 13–14 %.**
- **Success.** From 18:17 to 21:36, w0 reached the goal in 29 of 225 episodes (13 %) and the noisy workers in 94 of
  650 (14 %). That is no better than before the visit features (15:02–15:43: 17 % and 15 %) or with the timer (9 % and
  12 %).
- **The critic.** w0's mean Q fell from −6.4 to −10.8, about 1.3 per hour, without the first attempt's speed-up.
  L_Q stayed between 0.2 and 0.3, while L_A rose from 0.4 to 0.7.
- **The returns did not fall.** w0's median return stayed mostly between −8 and −11 in blocks of 10 episodes, as in
  the first attempt.

So the timer was not the whole cause.

**Diagnosis: the −3 cut penalty, which the visit features make predictable.** We ran the critic of each saved state
on one fixed sample from the replay as it stood at 21:15 (all rows recorded without the timer):
- 4,096 random rows;
- 2,048 rows from the 109 episodes that ended at the goal or in a rollover. For these the discounted return-to-go G
  is exact: there is nothing to bootstrap;
- the last transition of each of the 441 episodes that ended in a cut.

| Critic saved at | Mean Q | Goal head | Tilt head | Proximity head | Gap between the twin critics (goal head) | Rows of goal or rollover episodes: Q (G = +5.2) | Last transition before a cut: Q |
|---|---|---|---|---|---|---|---|
| 15:44 (start of both attempts) | −6.7 | −2.4 | −2.8 | −5.3 | 1.14 | +1.0 | −7.7 |
| 19:42 | −8.3 | −3.3 | −3.3 | −6.0 | 0.92 | +1.2 | −10.3 |
| 20:25 | −9.1 | −3.6 | −3.6 | −6.2 | 0.63 | +1.6 | −12.3 |
| 21:05 | −10.0 | −4.2 | −3.5 | −6.5 | 0.38 | +1.7 | −14.5 |
| 21:25 | −10.7 | −4.6 | −3.5 | −6.8 | 0.31 | +1.5 | −16.2 |

How to read the table:
- **Mean Q** uses the logged formula: goal + 0.35 × tilt + 0.5 × proximity, where the proximity term is
  0.5 × mean + 0.5 × minimum over the 16 sectors.
- **The head columns** are means over each head's 16 outputs.
- **The last two columns** leave out the minimum over the sectors, so that Q and G are comparable.

What it shows:
- **The goal head carries most of the fall.** Of the fall of 4.0 in mean Q, the goal head accounts for 2.3. That is
  the head the −3 lands on.
- **The other heads fell less.** The proximity head accounts for 1.5 (mostly through its minimum over the sectors)
  and the tilt head for 0.2.
- **Only in episodes that end in a cut.** On rows from episodes that ended at the goal or in a rollover, Q stayed
  between +1.0 and +1.7 the whole time. On the last transition before a cut, it fell by 8.6.
- **More where the robot has spent longer.** Split by the visit feature of the current cell, Q fell by 2.4 where it is
  below 0.5 and by 3.9 where it is above 0.85.
- **Not the twin critics drifting apart.** Their gap shrank from 1.14 to 0.31 while Q fell, so it is not the minimum of
  the two that grew.
- **The critic leaned more on the visit inputs as Q fell.** The norms of their input columns grew from 0.5–0.8 at 19:42
  to 0.8–1.1 at 21:25 (proprio inputs: 1.6 on average).

The mechanism:
- **v2's −3.** v2 subtracts 3 from r_goal at a time-out or a stuck cut. That fits v2, where a time-out is terminal.
- **The review kept it.** Since the review, the learner bootstraps through the cut (section 3.1). The review kept the
  −3 because nothing in the observation said when the cut comes (`REVIEW.md`, section 2.4).
- **The visit features say it.** A high count in the current cell means the cut is near. The critic learns to expect
  the −3 from such states. The cut state looks the same, so the bootstrap from it expects the −3 once more, and so on:
  the penalty is counted again and again instead of once.
- **The first attempt in this light.** The timer said exactly when the cut comes, so the first attempt fell fastest.
  The cell counts say it only roughly, so the second attempt fell more slowly.
- **The fix.** A truncation that the learner bootstraps through should carry no reward of its own. Without one, the
  cut changes no target, and the step before it is learned like any other step.

The −3 does not touch the proximity head, so its smaller fall has another cause. Part of it is expected: the critic can
now tell the states in which the robot circles near walls, and the bootstrap values them as if it went on circling.
If this part keeps growing after the change, the penalty was not the only cause.

**Change at 21:36: no reward for a time-out or a cut, from the same start.**
- **`CUT_PENALTY = 0`** in `env/nav_env_v3.py`, passed to `compute_step_reward(..., timeout_penalty=...)` (v2's default
  of 3 is unchanged). The cut still ends the episode, and the learner still bootstraps through it.
- **The replay.** The replay restored from 15:44 held the −3 in the last transition of its 383 cut episodes. We added
  the 3 back to their goal channels: in v3 every truncated episode ended in a time-out or a cut, and both subtracted
  it. The value alone could not have singled these rows out, because ordinary steps reach −8.5 in the goal head when
  the path distance jumps. Afterwards those transitions read −0.07 in the goal head (median), like the other steps
  (−0.06).
- **Same start as both attempts.** We went back to the state saved at 15:44 again, with the timer still at 0, so the
  penalty is the only difference from the second attempt.
- **The second attempt is kept** in `~/my_bot_rl_backups/v3_visit_notimer_2026-12-11/`: agent, replay, report and logs.
- **Tests.** All 47 unit tests pass, including a new one for the penalty.
- **Returns.** A cut episode's logged return is now 3 higher for the same driving, so compare success, not returns,
  across this change.
- **First check.** After the restart, Q started at −6.7, as in the second attempt.

**Result of the third attempt (21:36 to 09:10 the next morning): Q fell again, and success collapsed.**
- **Q at episode starts.** It went from −6.4 to about −7.3 in the first hour and stayed there until about 23:15. Then
  it fell to about −10.5 by 03:00–04:00 and partly recovered, to between −7.6 and −8.8 from 06:00 on.
- **Success.** w0 reached the goal in 41 of 796 episodes (5.2 %), the workers in 102 of 2,251 (4.5 %). SR100 was
  14–18 % in the first hour, then fell to 2–9 % and stayed there.
- **Driving.** In the newest replay (saved at 08:45), 93–99 % of the episodes ended truncated. Over those three hours
  the proximity cost per step fell four- to five-fold (from −0.012 to −0.003), while the goal reward per step got worse
  (from −0.052 to −0.059). The robot kept away from walls and made less progress toward the goal.
- **The data were right.** The cut transitions read −0.07 in the goal head (median), not −3.

**Diagnosis: the critic is pessimistic, and the per-channel twin minimum makes it so.** We compared each saved critic
with the discounted return the robot actually collected, on one fixed sample of the 08:45 replay. At episode starts the
bootstrap at the end of the episode weighs only about 0.98^T ≈ 0.05, so there the comparison barely depends on the
critic. lin = mean(goal) + 0.35 mean(tilt) + 0.5 mean(prox); "twin gap" is the mean |Q1 − Q2| per channel.

| Critic saved at | Q (lin) at episode starts | Return collected (lin) | Q − return: goal / tilt / prox | Twin gap: goal / tilt / prox |
|---|---|---|---|---|
| 15:44 (start) | −4.70 | −2.96 | +1.01 / −2.40 / −3.82 | 1.48 / 0.40 / 0.87 |
| 21:55 | −5.14 | −2.85 | +0.60 / −2.56 / −3.97 | 1.09 / 0.44 / 0.82 |
| 00:55 | −7.70 | −3.03 | −1.33 / −2.90 / −4.64 | 0.77 / 0.46 / 0.86 |
| 03:55 | −8.47 | −3.04 | −2.14 / −2.80 / −4.62 | 0.76 / 0.46 / 0.86 |
| 07:05 | −7.73 | −2.90 | −1.67 / −2.71 / −4.42 | 0.62 / 0.42 / 0.64 |
| 09:00 (near the end) | −7.35 | −2.83 | −1.78 / −2.55 / −3.69 | 0.15 / 0.09 / 0.16 |

- **Mostly bias, not a worse return.** The return collected stayed between −2.8 and −3.0, while Q fell from −4.7 to
  −8.5 and came back to −7.4.
- **Tilt and proximity.** These heads sat 2.3–2.9 and 3.7–4.6 below the return at every saved critic, 15:44
  included. The tilt and proximity rewards per step average only −0.002 to −0.003 and −0.002 to −0.015, so those
  returns are a few tenths at most. The critic expected many times the cost the robot met.

To find the source, we split the TD target at the next state into its parts. The numbers below are per-step
differences, on 4,096 replay rows, multiplied by γ/(1 − γ) ≈ 49, a rough measure of how far each part can build up
over the horizon (goal / tilt / prox):

| Critic | Target smoothing noise | Minimum channel by channel | One twin, the one with the lower `scalar_q` |
|---|---|---|---|
| 15:44 | −0.16 / −0.02 / −0.10 | −34.1 / −9.7 / −19.8 | −30.3 / −4.7 / −10.6 |
| 09:00 | −0.06 / −0.00 / −0.03 | −4.7 / −3.0 / −4.9 | −2.7 / −1.3 / −2.4 |

- **Target smoothing adds almost nothing.**
- **The per-channel minimum dominates.** Each of the 48 channels takes the lower twin on its own, so the twins'
  disagreement piles up across the channels and then over about 49 steps of horizon.
- **The ×49 figures overstate the 15:44 case.** There the twins differed by a steady offset (1.48 on the goal head),
  and training closes an offset rather than compounding it. The direction matches the run, though: Q fell while the
  twins disagreed and began to recover as the gap closed (0.77 at 03:55, 0.15 at 09:00).
- **One whole twin per sample** is TD3's own rule, applied to the value the actor maximises. It halves the build-up in
  the tilt and proximity heads (−8.2 → −4.3 in lin for the 09:00 critic).
- **Why the robot got worse.** An actor that maximises a critic which overstates the cost of walls and tilt learns to
  keep away from walls and to drive timidly. The replay shows exactly that. In the long, narrow mazes of phase 5 this
  means circling until the novelty cut.
- **The first two attempts in this light.** All three attempts started from the same 15:44 critic, whose twins
  disagreed most. The −3 cut penalty and the timer added to the fall, but were not its main cause.

**Change at 09:10 on 2026-12-12: one whole twin in the TD target, from the same start.**
- **`TD3AgentV3.td_target`** now takes, per sample, the whole 48-D vector of the twin whose `scalar_q` is lower. Before,
  it took the minimum channel by channel, as the specification prescribes (section 3.1).
- **Same start as the third attempt.** We went back to the state saved at 15:44 and its replay without the cut
  penalty, again with 383 transitions patched. The timer stays at 0 and `CUT_PENALTY` at 0, so the target rule is the
  only difference from the third attempt.
- **The third attempt is kept** in `~/my_bot_rl_backups/v3_visit_nocutpen_2026-12-12/`: agent, replay, report and logs.
- **Tests.** All 48 unit tests pass, including a new one for the target rule.

**Result of the fourth attempt (09:10 to 12:30): the critic now matches the returns, but success still fell.**
- **Critic.** At 12:10 (it 442,410), at the episode starts of the newest replay, the critic expected −1.39 and the
  robot collected −1.39. Per head, Q − G was +0.54 (goal), −0.45 (tilt) and −0.77 (proximity); in the third attempt
  tilt and proximity had been 2.3–2.9 and 3.7–4.6 below the returns. The twins differed by only 0.21 / 0.08 / 0.21.
  The logged Q rose from −6.0 after the restart to between −2.9 and −3.5 and stayed there.
- **Success.** By 12:10, w0 reached the goal in 24 of 186 episodes (12.9 %) and the workers in 77 of 577 (13.3 %).
  In 40-minute blocks it fell slowly: 16.7, 13.8, 12.1, 11.9 and 10.8 % of all student episodes, and 34, 27, 23,
  25 and 21 % on paths under 11 m. So a sound critic was not enough.

**Where the student fails in phase 5.** Student success by path length to the goal, from the course logged before
each episode:

| Path length | < 8 m | 8–11 m | 11–14 m | 14–18 m | ≥ 18 m |
|---|---|---|---|---|---|
| First 35 min of phase 5, 2026-12-11 (179 episodes) | 63 % (30) | 12 % (43) | 6 % (36) | 7 % (28) | 0 % (42) |
| Fourth attempt (794 episodes) | 54 % (114) | 13 % (228) | 7 % (160) | 2 % (144) | 1 % (148) |

- **Phase 5 was too hard from its first episodes.** In phase 4 the same student reached 51 % on 8–10 m paths (table
  above); in phase 5 it reached 12 % on 8–11 m paths. Phase 5 has fewer openings in the maze walls (`p_punch` 0.46 →
  0.35), no cap on the detour (2.2 × the straight distance → none), half of the starts at a random distance, and half
  of them facing away from the goal (phase 4: 35 %).
- **Success falls with the detour.** Fourth attempt, by path length over straight distance: < 1.3: 28 % (282);
  1.3–1.8: 9 % (254); 1.8–2.5: 2 % (147); ≥ 2.5: 3 % (111).
- **Every failure was a novelty cut.** 85 % of the episodes ended by the novelty cut and none by the step limit. The
  cuts came after a median of 118 steps (10th percentile 90, 90th 191): the robot found nothing new after about
  30 steps.

**The robot does not circle: it is stuck in one cell, trying to turn round.** From the replay saved at 12:05 (529
student episodes), with the start heading measured against the geodesic descent direction:

| Start | Episodes | Goal | Never faced the path | Reversing steps | Steps in the last cell |
|---|---|---|---|---|---|
| Facing away (cos < −0.3) | 203 | 3.4 % | 82 % | 41 % | 91 |
| Facing the path (cos > 0.5) | 239 | 21.3 % | 0 % | 28 % | 91 |
| Sideways | 87 | 2.3 % | 41 % | 34 % | 91 |

- **One cell to the end.** In a cut episode the robot spent its last ~91 steps in one 1 m cell. It reversed in 36 %
  of its steps; in successful episodes it reversed in 15 %.
- **The robot is car-like.** It steers its front wheels up to 0.62 rad and cannot turn on the spot. Turning round in
  a 1 m corridor, at the start or in a dead end, takes a K-turn: reverse with the wheels turned one way, drive forward
  with them turned the other way, and repeat. The student rocks back and forth without turning. Gaussian action
  noise does not find that coordinated sequence, and the critic, which has never seen one, cannot value it.
- **The A* teacher can do it** (`env/heuristic_teacher.py`: K-turns of 4 reverse and 5 forward steps). In phase 4 it
  drove whole episodes, about 10 % of the replay, and the actor saw them only through BC at λ 0.25, with no gain. Two
  reasons:
  - Most teacher rows showed easy corridor driving, not the turn the student lacks.
  - The RL term is −0.35·Q/|Q|, and BC is a mean over the 20-D plan, so λ 0.25 pulls an action with about a tenth of
    RL's force.

**Change at 12:31 on 2026-12-12: the teacher takes over when a worker's student is stuck.**
- **When the teacher drives.** In the workers' student episodes, the A* teacher builds its map from every scan. After
  30 steps without spatial novelty it drives for 30 steps (about three K-turn cycles and the way on), then hands
  back. It takes over at most 4 times per episode, with at least 20 student steps in between. w0 stays a pure
  student, so the promotion gate is unchanged.
- **The teacher's rows stay student rows.** They enter the TD loss and the RL term, so the critic learns what a
  K-turn is worth.
- **BC on the teacher's rows.** A new per-row replay flag, `assist`, adds BC towards the teacher's plan at λ = 2.0
  (`lambda_bc_assist`), so on those rows imitation pulls about as hard as RL.
- **Same state, no rollback.** The run continues from the fourth attempt's last save (it 453,439; 65,471 replay
  transitions), because its critic matches the returns. A copy is in
  `~/my_bot_rl_backups/v3_run4_before_assist_2026-12-12/`.
- **Code.**
  - `agent/v3_common.py`: `run_episode` and the `ASSIST_*` constants.
  - `agent/replay_v3.py`: the `assist` flag.
  - `agent/td3_v3.py`: `lambda_bc_assist`.
  - `env/heuristic_teacher.py`: `observe` and `reset_controller`.
  - `scripts/worker_v3.py`.
- **Tests.** All 53 tests pass, 5 of them new in `test/test_assist_v3.py`.
- **Reading the numbers from now on.** The workers' success now includes assisted episodes, so w0's success is the
  measure of the student.

**Result after three hours (12:31 to 15:40): w0's phase-5 success doubled, and the student now turns round on its
own.**

- **w0, the pure student.**
  - It won 25.0 % of 192 episodes, against 12.1 % of 207 in the whole fourth attempt.
  - Its SR100 rose from 9 % at the restart to 30 % at 15:40.
  - By 40-minute block: 17.4 % (46 episodes), 21.4 % (42), 24.3 % (37), 40.0 % (40), 24.0 % (25).
- **Workers.**
  - They won 51.2 % of 404 episodes; 327 of those episodes were assisted.
  - The share of assisted episodes fell from 90 % in the first block to 77 % in the last, and their success rose
    from 41 % to 53 %.
  - Takeovers drove 29 % of the workers' steps, 2.6 per assisted episode.

w0's success by path length:

| w0, phase 5 | < 8 m | 8–11 m | 11–14 m | 14–18 m | ≥ 18 m | All |
|---|---|---|---|---|---|---|
| Fourth attempt (207 episodes) | 39 % (28) | 17 % (58) | 7 % (45) | 3 % (33) | 0 % (43) | 12.1 % |
| With assist (192 episodes) | 62 % (32) | 35 % (55) | 10 % (30) | 8 % (39) | 8 % (36) | 25.0 % |

Episodes that start facing away from the path, in two replays: the fourth attempt's last one (12:30) and the newest
384 episodes of the assisted run (backup of 15:25):

| Start facing away | Episodes | Goal | Faced the path by step 30 | Turned before any help | Reversing share of own steps |
|---|---|---|---|---|---|
| Fourth attempt | 200 | 2.5 % | 9.5 % | 16.5 % | 0.43 |
| With assist | 137 | 39.4 % | 30.7 % | 40.9 % | 0.25 |

- **"By step 30" is the clean measure.** No takeover can start before step 30, so every episode is pure student up
  to there. The share that turned round in that window tripled.
- **Without help.** 63 % of the facing-away episodes were helped. The unhelped ones (w0, and workers that never
  stalled for 30 steps) reached the goal 31.4 % of the time, against 2.5 % before.
- **Less shuffling.** Over all episodes, the share of the student's own steps spent reversing fell from 0.34 to 0.21.
- **The critic.**
  - At 15:40 it fits its one-step targets (Q − y is +0.06), but sits 1.49 below the logged returns: −1.26 on the
    goal channel, −0.16 on tilt, −0.35 on proximity.
  - This gap is expected while the teacher still drives 29 % of the workers' steps. The logged returns include its
    takeovers, while the critic's targets follow the student's own actions.
  - The last w0 line shows Q −2.71, against −2.9 to −3.5 in the fourth attempt.
- **Next.** Training continues unchanged. The gate to phase 6 needs w0's SR100 at 50 %.

**Overnight (to 09:50 on 2026-12-13): w0 levelled off at about 35 %.**

| w0, phase 5 | < 8 m | 8–11 m | 11–14 m | 14–18 m | ≥ 18 m | All |
|---|---|---|---|---|---|---|
| 15:40 to 24:00 (475 episodes) | 78 % | 42 % | 24 % | 17 % | 14 % | 34.7 % |
| 00:00 to 09:50 (546 episodes) | 67 % | 49 % | 29 % | 20 % | 10 % | 35.2 % |

- **Workers.** With takeovers they reached 56 %, so the gap between helped and unhelped episodes stayed about
  20 points.
- **Turning round.** Episodes that start facing away faced the path by step 30 in 25 % of cases, no better than the
  31 % of the evening: the gain from the takeovers had stopped.
- **How w0 fails.** In w0's last 300 episodes, 65 % ended in novelty cuts (median 138 steps) and 2 % in rollovers.

**Change at 09:54 on 2026-12-13: DAgger labels on the student's own steps.**

- **What changes.** The takeovers teach only the stuck states. Now, in assisted worker episodes, the A* teacher also
  computes its plan on every step the student drives, and that plan is stored as the label.
  - Takeover rows keep weight 1 in the BC term, and the student's own rows get `DAGGER_W` = 0.25.
  - With `lambda_bc_assist` 2.0, the student's own rows are therefore pulled at an effective weight of 0.5.
  - This is DAgger: the student learns what the teacher would do in the states the student itself reaches.
- **What stays the same.** The rows stay student rows for the critic, and w0 is still a pure student.
- **Code.** `agent/v3_common.py` (`DAGGER_W`, 0 turns it off). The assist test now runs with and without DAgger; all
  54 tests pass.
- **State.** Same state, no rollback (it 1,112,822); a copy is in
  `~/my_bot_rl_backups/v3_run5_before_dagger_2026-12-13/`. The run is set to stop by itself after 6 hours (15:55).

**Result of the six DAgger hours (09:55 to 16:01): no gain.**

| Phase 5 | w0 | Workers |
|---|---|---|
| 00:00 to 09:54, without DAgger | 35.2 % (546 episodes) | 56.0 % (1,299 episodes) |
| 09:55 to 16:01, with DAgger | 32.6 % (319 episodes) | 50.4 % (746 episodes) |

- **w0 by path length.** Its success in each band was unchanged: 66 %, 49 %, 30 %, 21 % and 10 % from the shortest
  paths to the longest.
- **Workers.** Their success fell by 6 points.
- **End of the run.** At 16:01 w0's SR25 was 20 % and its SR100 31 %. The logged Q fell from −0.7 to −3.7.
- **Conclusion.** Pulling the actor towards the teacher on every step did not help. The run stopped by itself at
  16:01, as planned.

**Change at 17:08 on 2026-12-13: phase 5 in two parts, and the DAgger run rolled back.**

- **Why.** w0 wins two thirds of paths under 8 m, but only 10–20 % of those over 14 m. Phase 5 mixes paths from 2 to
  20 m at once.
- **Part 1, "P5a".** Start-goal graph paths of at most 12 m (`perlin.MAX_PATH_M`). Every other setting of phase 5
  stays: narrower corridors, more dead ends, and half of the starts facing away.
- **Part 2, "P5b".** Once w0's SR100 reaches 50 % on part 1, phase 5 continues with all lengths. The usual 50 % gate
  then leads to phase 6.
- **Plumbing.**
  - The learner publishes the cap as `p5_max_path` in the shared state.
  - Each worker sets it in its own process, and w0 sets it in the learner's process.
  - If a maze has no pair within the cap, the cap gives way last.
- **Rollback.** Training restarted from the 09:54 state, the last one before DAgger. `DAGGER_W` now defaults to 0.
  - The DAgger run's final state is kept in `~/my_bot_rl_backups/v3_dagger_end_2026-12-13/`.
  - Phase 5's SR100 window restarted empty for part 1.
- **Tests.** The new `test/test_path_cap_v3.py` checks the cap on a line graph, and all 55 tests pass.
- **First episodes.** The 15 first episodes after the restart had paths from 2.2 to 11.7 m.
- **Schedule.** The run stops by itself after 6 hours (23:08).

### Result of the split (17:09–23:18, 2026-12-13)

- **P5a passed fast:** about 63 % on its first 100 w0 episodes; promoted at 18:37 (`phase5a_passed.pt`).
- **P5b (all lengths, 18:38–23:08) stalled again:** final SR100 34 %.

| P5b vs before (09:54) | w0 | 0–8 m | 8–11 m | 11–14 m | 14–18 m | 18+ m | workers |
|---|---|---|---|---|---|---|---|
| before | 35.2 % (546) | 67 % | 49 % | 29 % | 20 % | 10 % | 56.0 % |
| P5b | 30.6 % (258) | 72 % | 36 % | 26 % | 8 % | 13 % | 55.8 % |

Short paths are solid; the wall is paths over ~11 m (w0 8–26 %). Training on short paths first did not carry over to long ones. 0 tracebacks; stopped by the 6 h timer.

### Novelty patience scaled with path length (2026-12-14)

In P5b, 177 of 258 w0 episodes (69 %) ended in a novelty cut (median at step 144, p90 at 262) and none reached `max_steps` (360–600). So the time limit was never what stopped them; the novelty cut was. A long maze needs longer backtracking runs through cells already visited.

- `nav_env_v3.novelty_patience(path_m)`: 90 up to 11 m, then +6 per metre, capped at 150 (14 m → 108, 18 m → 132, 20 m+ → 150). Set on every reset.
- `max_steps` unchanged.
- Test `test_novelty_patience_v3.py`; 57 tests pass.
- Resumed from the end of P5b (w0_eps 2669) at 08:49, with a 6 h stop.

**Result (08:50–15:05):** it helped. Final w0 SR100 46 % (gate 50 %), Q −1.77, 0 tracebacks.

| P5b | w0 | 0–8 m | 8–11 m | 11–14 m | 14–18 m | 18+ m | workers |
|---|---|---|---|---|---|---|---|
| patience 90 (12-13) | 30.6 % (258) | 72 % | 36 % | 26 % | 8 % | 13 % | 55.8 % |
| scaled patience | 39.6 % (308) | 70 % | 49 % | 35 % | 22 % | 15 % | 58.6 % |

Novelty cuts fell from 69 % to 57 % of w0 episodes; 2 episodes reached `max_steps`.

**Phase 5 passed (2026-12-14 15:44)**, 12 minutes into the next 6 h run with no code change (`phase5_passed.pt`). Phase 6 then ran to 21:51: about 265 w0 episodes, final SR100 29 %, SR25 24 %, Q −3.06, 0 tracebacks.

**Phase 6 overnight (22:46 → 11:28, 2026-12-15): plateau, slightly worse.**

| P6 | w0 | 0–8 m | 8–11 m | 11–14 m | 14–18 m | 18+ m | workers |
|---|---|---|---|---|---|---|---|
| 12-14 15:45–22:00 | 28.1 % (263) | 60 % | 40 % | 21 % | 20 % | 12 % | 48.0 % |
| overnight | 23.4 % (581) | 59 % | 27 % | 12 % | 14 % | 7 % | 47.0 % |

- w0 SR100 every 100 episodes: 26, 35, 18, 26, 25, 26, 20, 29 %; final 26 %, Q −4.79 (from −3.06).
- w0 end reasons: novelty cut 419 (72 %), goal 136, rollover 17, `max_steps` 9.
- Paths of 18 m and more are 32 % of P6 episodes, and they already run at the 150-step patience cap.

### Patience cap raised to 240 (2026-12-15)

`NOVELTY_PATIENCE_MAX` 150 → 240, same slope (+6 per metre past 11 m): 20 m → 144, 26 m → 180, 36 m and more → 240. 57 tests pass. Resumed phase 6 from w0_eps 3834 at 17:19 with a 12 h stop.

**Result: no gain; stopped at 22:35 (w0_eps ~4064).** w0 20.9 % (230) vs 23.4 % with cap 150; SR100 19 %; Q −5.77 and still falling. Novelty cuts stayed at 74 %: more patience only meant longer circling.

### Phase 5 vs phase 6 diagnosis (2026-12-15)

P6 changes four things at once: `p_punch` 0.35 → 0.24, `half_w` 0.50 → 0.48, `random_dist_prob` 0.5 → 1.0, `face_away_prob` 0.5 → 1.0.

| w0 student | P5 (12-14 08:50–15:44) | P6 (12-14 15:45 → 12-15 22:40) |
|---|---|---|
| success | 40 % (319) | 24 % (1,075) |
| mean path / straight line | 12.8 / 7.4 m (1.76) | 15.3 / 7.5 m (2.17) |
| path/d < 1.3 | 59 % | 47 % |
| path/d 1.3–2 | 34 % | 20 % |
| path/d 2–3 | 19 % | 10 % |
| path/d ≥ 3 | 21 % | 16 % |
| dead ends 0–2 / 3–4 / 5–6 | 38 / 44 / 25 % | 25 / 24 / 22 % |

- The number of dead ends does not explain it. The detour ratio does: P6 has more paths that lead away from the goal, and w0 is worse at every ratio.
- Replay (turnaround): starts facing away succeed 30 % in P6 vs 42 % in P5; the student faces the path by step 30 in only 28 % of them (P5 37 %). Reverse share rose 0.23 → 0.28.
- Q fell from −1.77 (end of P5) to −5.77 while w0 went 28 → 23 → 21 %: P6 training is eroding the P5 policy.

### Rollback to `phase5_passed.pt` and the phase-6 split (2026-12-16)

- Agent rolled back to `phase5_passed.pt` (it 1,498,966). The P6 end state is kept in `~/my_bot_rl_backups/v3_p6_end_2026-12-15/`. The replay is kept: its P6 episodes are off-policy data.
- **P6a**: the phase-6 maze with phase-5 start rules (half fixed 7–8.8 m, half random distance; half facing away), via `perlin.START_RULES_FROM = {6: 5}` and `p6_start_rules` in the published state. **P6b**: phase-6 starts, after its own 50 % gate (`phase6a_passed.pt`, promotion `"6a"`, `p6_part` in H).
- Novelty patience stays at the 240 cap. Test `test_phase6a_uses_phase5_start_rules`; 58 tests pass.
- Resumed at 13:34 with a 12 h stop.

**P6a result (2 × 12 h, 12-16 13:34 → 12-17 21:09): plateau near 30 %.** w0 30.8 % (549) in the first run and 28.2 % (507) in the second; SR100 between 25 and 36 %; Q stable near −3.1 to −4.1 (no erosion, but no progress).

### Project review: the robot gets stuck at corners, it does not get lost (2026-12-17)

A fresh look at all the v3 data (replay of the P6a run, 273 P6 student episodes; worker logs since 12-16 13:34, 2,496 episodes).

**1. The failures are stuck in place, not lost in the maze.** In the last 90 steps of the cut episodes, the straight-line distance to the goal moved by:

| Range of the goal distance, last 90 steps | Cut episodes |
|---|---|
| < 0.7 m (stuck in one place) | 94.2 % |
| 0.7–2 m (small loop) | 5.8 % |
| ≥ 2 m (wandering) | 0.0 % |

**2. The place is not a trap.** Median free width at the stuck spot 2.12 m (normal driving 2.17 m); width < 1 m in 2.9 %; front and rear both < 0.35 m in 0.1 %; tilt > 15° in 7.4 % (driving 3.1 %). The way out and the straight-line goal agree (cos > 0.5) in 68 % of the stuck steps; only 16 % of the stuck episodes are "goal behind a wall" traps.

**3. It is nose to a wall at a corner and does not do a K-turn.** In stuck steps with the way out within 45° ahead, the beam ahead is < 0.5 m in 59 % (normal driving: 7 %), the ±22° cone at 0.33 m. The robot then rocks: 57 % forward, 33 % reverse, about 20 changes of direction in 90 steps, with half the steering lock (|steer| ≈ 0.30 rad of 0.62). A car-like robot needs a K-turn there (reverse with full lock one way, forward with full lock the other).

**4. The navigation itself is good; each stuck event is what costs.** Worker episodes by number of A* takeovers:

| Takeovers in the episode | 0 | 1 | 2 | 3 | 4+ |
|---|---|---|---|---|---|
| Episodes | 494 | 428 | 427 | 334 | 813 |
| Goal | 91.7 % | 92.5 % | 49.6 % | 33.5 % | 12.2 % |

Episodes the student drives without getting stuck succeed 92 %, and one rescue by the teacher keeps them at 92 %. w0 has no rescue, so for w0 one stuck event is usually the end.

**5. The actor copies the teacher's K-turn, but never starts one.** BC loss on the assist rows is 0.0005: on the teacher's own states the actor matches it. But each takeover gives one row that says "start the K-turn here" and 29 rows that say "go on with it". The DAgger try (12-13) labelled every student row of the worker episodes at a quarter weight, mostly normal driving where the student was already fine, and gave no gain.

**6. The reward makes the corner a resting point.** Progress along the geodesic pulls forward, the front proximity penalty (×2.5) pushes back: rocking is a local optimum. A K-turn first costs progress and pays later. 1-step TD at γ 0.98, with a replay that holds only 2.0 h of data (66,000 transitions at 32,500 steps per hour), rarely learns that.

**7. Resources.** CPU is full (load 18.7 on 12 cores: four Gazebo at ~150 % each), so more workers would not help. RAM has 12 GB free: the replay (~2.2 KB per transition) can grow six-fold. Disk has 917 GB free.

**Plan, by expected effect:**
1. **Teach the start of the K-turn.** Label only the student's stuck rows (a few steps without novelty with the nose near a wall) with the A* teacher's action, at full assist weight. Unlike the DAgger try, normal driving keeps no label.
2. **Replay 66,000 → 400,000 transitions** (~0.9 GB RAM): keeps the rescues and older courses (less forgetting, steadier Q).
3. **n-step returns (n ≈ 5) in the critic**, so the value of a finished K-turn reaches the stuck state sooner.
4. **If 1–3 do not lower w0's stuck events:** make the A* rescue part of the robot (a recovery behaviour, like the recovery behaviours of ROS 2 Nav2) for w0 and for deployment. The gate would then measure robot plus rescue, not the network alone.

**P6a run 2 ended at 21:50 (12-17):** w0 28.4 % (545), final SR100 28 %, Q −3.73.

### Steps 1 and 2 applied: stuck labels and a 400k replay (2026-12-18)

- **Stuck labels** (`v3_common.is_stuck_row`, `STUCK_W` 1.0, `MY_BOT_RL_V3_STUCK_W`): in the workers' own student steps, once the robot has gone 10 steps without novelty with a wall within 0.6 m in the ±30° front cone, the A* teacher's plan becomes the row's label at full assist weight (BC λ 2.0). The teacher's controller starts fresh at each stuck stretch, so its first label there is the start of a K-turn, and its legs (4 reverse, 5 forward) then run on. The rows the teacher drives are unchanged, and normal driving keeps no label. w0 stays a pure student. The worker log shows `stuck_labels=N`; the first episodes had 17–21.
- **Replay 66,000 → 400,000 transitions** (`--replay-capacity`, `MY_BOT_RL_V3_REPLAY`). `replay_v3.load` now grows a smaller saved replay into a larger one, oldest first, with every episode intact. The 65,726 saved transitions were kept. Learner RSS 1.8 GB.
- Tests: `test_stuck_labels_v3.py` (4) and `test_replay_grow_v3.py` (2); 65 tests pass.
- The P6a end state is kept in `~/my_bot_rl_backups/v3_p6a_end_2026-12-17/`. Resumed at 20:28 with a 12 h stop; the automatic report (08:36) compares the worker takeover counts before and after.

**Result (12-18 20:28 → 12-19 08:36): no gain.**
- w0 29.4 % (540) vs 29.6 % (1,094) in the two P6a runs before. SR100 by 100 episodes: 20, 27, 31, 32, 36 %; final 35 %.
- Workers: episodes with 4+ takeovers stayed at the same share (35 % vs 33 %), and goal by takeover count did not change (0: 97 %, 1: 94 %, 2: 48 %, 3: 30 %, 4+: 14 %). 38.8 stuck labels per worker episode.
- Q fell from −4.0 to −8.0 in the first ~250 w0 episodes, then stayed between −8.1 and −8.6; L_A rose from +0.35 to +0.64. 0 tracebacks.

**Why the labels did not take** (replay: 47,101 stuck-label rows of this run, in 4,436 stretches of 10.6 rows on average):

| Wall ahead (±30°) | Rows | Teacher label "reverse" | Label motor, mean ± sd |
|---|---|---|---|
| < 0.28 m | 3,180 | 93–98 % | −0.47 to −0.52 |
| 0.28–0.34 m | 3,606 | 71–74 % | −0.30 ± 0.40 |
| 0.34–0.60 m | 36,111 (84 %) | 40–42 % | 0.00 ± 0.46 |

- In 84 % of the stuck rows the teacher says reverse or forward about equally often, in states that look alike to the robot (same wall distance, same last motor). The teacher decides from its own map, its A* path and its K-turn leg, none of which the actor sees. MSE imitation of such labels learns their mean, a motor near zero: the rocking the labels were meant to remove.
- The student's own action on stuck rows did not move: its motor sign agrees with the label in 50 % of the rows in the first half of the run and 52 % in the second; |action − label| 0.54 → 0.53; |steer| 0.28 → 0.30.
- This is the third imitation route to the K-turn without a gain (assist BC 12-12, DAgger 12-13, stuck labels).

**Next:** stuck labels the robot can predict from what it sees (a closed-loop K-turn rule on the LiDAR and its last motor), or plan step 4 (the rescue as part of the robot).

### A K-turn rule for the stuck labels (2026-12-19)

- `v3_common.kturn_label_20d(lidar, prev_motor)` replaces the A* teacher's label on stuck rows (same stuck test, same weight 1.0). It reads only what the actor sees: the LiDAR ring and its own last motor (proprio[0]).
  - Nose to the wall (< 0.40 m in ±30°), or already reversing and still < 0.55 m: reverse (−0.55) at full lock.
  - Otherwise, or with < 0.34 m behind: forward (0.40) at full lock the other way.
  - Both legs swing the nose towards the more open side (mean range over 11–115° on each side).
- One state always gets one label, so MSE imitation has a single target. The A* teacher still drives the takeovers and keeps building its map on every other row. `MY_BOT_RL_V3_STUCK_RULE=astar` goes back to its labels.
- Tests: `test_kturn_rule_is_a_function_of_what_the_robot_sees`, `test_stuck_rows_get_the_kturn_rule_and_the_map_still_grows`; 67 tests pass.
- Resumed from the end of the A*-label run (w0 ep 5699) at 09:56 with a 12 h stop; the automatic report (22:04) compares the two label kinds.

*In progress: does the student's action on stuck rows move towards the labels, and do the stuck events fall?*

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
# (from phase 5 on the run uses the visit features: MY_BOT_RL_V3_VISIT_FEATURES=1, section 3.2)
~/my_bot_rl/tools/training/run_parallel_training_v3.sh
```

Every episode is recorded in `checkpoints/v3/training_report_v3.json`; the live state is in
`/tmp/training_status_v3.json` and the logs in `/tmp/rl_v3_logs/`.
