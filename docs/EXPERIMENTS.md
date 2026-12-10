# Experiment log: from observation to change

This chapter documents how the robot's training on the new maps (box-wall mazes and maps of real places) was
improved. Every code change follows an observation, and every observation is backed by a number, a video or a line
of code. All numbers come from training logs on the Saad machine (GTX 1660 Ti, 12 cores, WSL2); section 7 explains
how to recompute them.

## 1. Method

We work in a five-step cycle and repeat it until performance improves or we understand why it does not:

1. **Run and measure.** Train with fixed settings and log every episode: the map, the outcome, the number of steps
   and the reason the episode ended.
2. **Observe.** Break the numbers down by map and by failure reason, and watch videos of successful and failed
   episodes.
3. **Form a hypothesis.** Link the observation to a specific part of the system: the reward, the networks, the maps
   or the way data is collected.
4. **Make one change per cause.** Each change has an environment variable that restores the old behaviour, so the
   effect of each change can be measured on its own.
5. **Verify.** Compare with the previous run at **the same number of episodes** in the same phase, not only by the
   final number.

The main metric is **SR100**: the share of the last 100 episodes in which the robot reached the goal. It counts only
the policy's own episodes (worker w0: no teacher, no exploration noise). Moving to the next phase of the curriculum
requires SR100 ≥ 50%.

## 2. Run A: training on the new maps with the original settings

**Setup.**
- Starting point: the checkpoint `phase7_passed_50pct.pt`, trained on Perlin terrain.
- Map mix: 70% box mazes and 30% real places (Hampton Court maze, Muharraq alleys, Willow Garage A).
- `willow_garage_b` and `college_courtyard` were held out for evaluation.
- The critic was frozen, as in the original code.
- Duration: 6 hours, on 2026-12-08 from 10:57 to 16:55.

**Results.**

| Phase | Promoted at episode | SR100 at promotion | Time in phase |
|---|---|---|---|
| 1 → 2 | 100 | 95% | 12 min |
| 2 → 3 | 200 | 97% | 6 min |
| 3 → 4 | 300 | 78% | 19 min |
| 4 → 5 | 400 | 66% | 39 min |
| 5 | not promoted | 36% at the end | 944 episodes (about 4.5 h) |

### 2.1 Observations

- **Learning stalled in phase 5.** SR100 stayed between 33% and 40% for 944 episodes, with no upward trend.
- **There were no collisions and no rollovers.** All 589 failures ended as `timeout`.
- **The failures happened early.** 515 of the 589 failures ended before the step limit of 360–600 steps; the median
  failure ended at step 166. These episodes were stopped by the stuck cutoff, which ends an episode when the robot
  moves less than 0.25 m in 80 steps (24 s).
- **Success varied widely between maps:**

  | Map | Phase 5 success |
  |---|---|
  | Muharraq alleys | 69 / 90 (77%) |
  | Hampton Court maze | 57 / 91 (63%) |
  | Box maze | 201 / 661 (30%) |
  | Willow Garage A (indoor) | 28 / 102 (27%) |

- **Videos.** Six episodes were recorded with an overhead camera and a chase camera (`docs/videos/`).
  - In the two successful episodes (Muharraq and Hampton), the robot drives smoothly.
  - In the four failed episodes, the robot does not get lost. It **drives up to a wall and freezes**, twitching its
    wheels in place until the cutoff ends the episode.
  - On the held-out College map it barely moved.

### 2.2 Analysis: why does it freeze?

We searched the code for causes that explain "approaches a wall, then freezes" and found four.

**1. The critic was frozen** (`freeze_critic=True` in `train.py`).
- The critic estimates the value of each action. It had been trained only on Perlin terrain: smooth tunnels with no
  sharp walls.
- The actor learns by improving the critic's estimate. If that estimate is wrong around the new walls, the actor
  cannot learn to get away from them.
- *Evidence:* once the critic was allowed to train (run B), its error on data from the new maps fell from 0.25 to 0.16
  in the first 1000 updates. Its estimates had not matched these maps.

**2. Almost no exploration.**
- Episodes on w0 have no noise at all, because they are used for measurement.
- The only other worker (w1) used a noise level of just 0.06.
- So the robot repeated the same action in front of the same wall, and the replay buffer received no examples of
  actions that get it out.

**3. No examples of escaping.**
- In phase 5 the teacher (SLAM + A\*) drives 30% of the worker's episodes, but from the start of the episode.
- It never gets stuck, so its episodes never contain the "stuck, then escaped" situation.

**4. Impossible starts on the real maps.**
- In phase 5, half of the episodes start with the robot facing away from the goal.
- In the mazes, the start chamber is 1.7 m wide, which leaves room for a three-point turn.
- Start points on the real maps only guarantee 0.32 m to the nearest wall, while the robot (an Ackermann car) has a
  turning radius of about 0.39 m.
- *Measurement:* in 200 random phase-5 starts per map, the robot faced a wall with no room to turn in:

  | Map | Starts with no room to turn |
  |---|---|
  | Willow A | 32% |
  | Hampton | 30% |
  | Willow B | 25% |
  | Muharraq | 20% |

- These episodes fail from the first step, however well the policy is trained.

## 3. Changes

| # | Observation | Hypothesis | Change | File | Revert with |
|---|---|---|---|---|---|
| 1 | The critic does not know the new maps | The actor learns from wrong value estimates | The critic trains again. After a resume, it is first calibrated alone for 2000 updates on the replay buffer, then the actor follows it | `scripts/train.py` | `MY_BOT_RL_TRAIN_CRITIC=0` |
| 2 | Very slow improvement | An actor learning rate of 2e-5 is too small once the critic trains | Actor learning rate 2e-5 → 4e-5 | `scripts/train.py` | `MY_BOT_RL_LR_ACTOR=2e-5` |
| 3 | The same action repeats in front of a wall | No exploration | Noise on worker w1: 0.06 → 0.14 | `scripts/worker_collector.py` | `MY_BOT_RL_WORKER_NOISE=0.06` |
| 4 | No examples of escaping | The policy never sees how a dead end is resolved | **Stuck rescue:** after 6 stalled steps in a row in a worker episode, the teacher drives for 12 steps (3.6 s), then hands control back to the policy | `scripts/worker_collector.py` | `MY_BOT_RL_RESCUE=0` |
| 5 | Starts facing a wall with no room to turn | 20–32% of real-map episodes are impossible | If the start is less than 0.6 m from a wall, the robot starts facing along the route (± 20°) instead of away from it | `my_bot_rl/terrain/real_places.py` | — |
| 6 | Real places are the hardest maps and the closest to reality | 30% is too small a share | Map mix 60% boxes / 40% real places | launch command | `MY_BOT_RL_MAP_MIX` |

Episodes on w0 are still run without noise, teacher or rescue, and SR100 and phase promotion are computed from them
only. Results therefore stay comparable with run A: the rescue changes the data the robot learns from, not the way it
is measured.

Two earlier map changes came out of the same cycle:

- **The Willow maps were slow.** They had 858 boxes, so the simulation ran only 2.6× faster than real time, against
  about 6× on the other new maps.
  - We snapped the walls to a 0.2 m grid by majority vote.
  - A check falls back to the fine walls wherever the coarse version would close a corridor.
  - Willow A now has 402 boxes and Willow B 496 (`convert_occupancy.py --wall-cell`).
- **Episode recorder** (`tools/native_maps/record_episode.py`). Gazebo's GUI does not work on this machine (WSLg is
  broken), so we wrote a tool that places two cameras in the simulation and writes an MP4 video. These videos showed
  that the robot freezes rather than gets lost.

## 4. Run B: after the changes

**Setup.**
- Same hardware and maps as run A.
- Starting point: `phase4_passed_50pct.pt` (the end of phase 4 in run A) with its replay buffer, the same point where
  learning stalled.
- Duration: 8 hours, from 2026-12-09 at 10:44. Checkpoints are written to `~/rl_ckpt_v2`.

**Preliminary results.** These cover the first 135 phase-5 episodes (about 35 minutes after calibration), compared
with the first 135 phase-5 episodes of run A:

| | Run A | Run B |
|---|---|---|
| Overall success | 59 / 135 (44%) | 58 / 135 (43%) |
| Real places combined | 21 / 39 (54%) | 34 / 57 (60%) |
| Willow Garage A | 5 / 14 (36%) | 10 / 20 (50%) |
| Hampton Court maze | 5 / 12 (42%) | 11 / 19 (58%) |
| Muharraq alleys | 11 / 13 (85%) | 13 / 18 (72%) |
| Box maze | 38 / 96 (40%) | 24 / 78 (31%) |

**Reading these numbers (with caution):**

- **The sample is small.** With 20 episodes on one map, the 95% confidence interval is about ±22 percentage points,
  so no firm conclusion is possible before several hundred episodes.
- **The real maps improved.** Change 5 (turnable starts) is the most likely main cause. To confirm it, run a short
  experiment with the other changes reverted.
- **The box maze dropped at first.** One explanation: the actor now follows a critic that is still learning, which
  can cause a period of instability before improvement. Following the curve over the next hours will test this.
- **The rescue is being used.** So far, 36 of worker w1's episodes needed at least one rescue. These examples are what
  should teach the critic that escaping a dead end is possible.

### 4.1 Final results of run B

Run B ended on its 8-hour limit on 2026-12-09 at 18:42, after 1,417 episodes.

| Phase | Episodes | Success | Outcome |
|---|---|---|---|
| 5 | 519 | 225 (43%) | **promoted** at episode 1863 (SR100 = 50%) |
| 6 | 192 | 85 (44%) | **promoted** at episode 2055 (SR100 = 50%) |
| 7 | 706 | 231 (33%) | not promoted; SR100 = 43% over the last 100 episodes, rising |

Run A spent 944 episodes in phase 5 without reaching 50%. Run B passed phase 5 in 519 episodes and phase 6 in 192.
It had no collisions and no rollovers: every failure was a `timeout`.

Success per map:

| Map | Phase 5: run A | Phase 5: run B | Phase 6: run B | Phase 7: run B |
|---|---|---|---|---|
| Muharraq alleys | 69 / 90 (77%) | 49 / 73 (67%) | 26 / 30 (87%) | 62 / 88 (70%) |
| Hampton Court maze | 57 / 91 (63%) | 46 / 73 (63%) | 12 / 20 (60%) | 50 / 103 (49%) |
| Willow Garage A | 28 / 102 (27%) | 27 / 63 (43%) | 8 / 25 (32%) | 27 / 88 (31%) |
| Box maze | 201 / 661 (30%) | 103 / 310 (33%) | 39 / 117 (33%) | 92 / 427 (22%) |

What these results show:

- **The indoor map improved the most.** Willow A rose from 27% to 43% in phase 5. Willow A is the map with the most
  re-aimed starts (32%), which supports change 5.
- **The box maze is still the bottleneck.** It held at about 33% in phases 5–6 and fell to 22% in phase 7, where
  corridors are narrower and starts are random. Box mazes are 60% of the episodes, so they set the overall rate.
- **Failures are still early stuck cutoffs.** In phase 7, 410 of 475 failures ended before the step limit (median
  step 156). The changes reduced how often the robot gets pinned, but did not remove it.

Checkpoints: `native_v2_phase5_passed_50pct.pt`, `native_v2_phase6_passed_50pct.pt` and `native_v2_phase7_final.pt`
in `ros2_ws/src/my_bot_rl/checkpoints/`. `docs/videos/training_dashboard_1209_1323.mp4` is a 3-minute screen
recording of the live training dashboard during phase 6.

Not done yet: evaluation on the held-out maps (`willow_garage_b`, `college_courtyard`) and a before/after video
from the same start.

## 5. Limitations

- **One run per configuration.** Reinforcement learning is sensitive to the random seed, and a sound comparison needs
  at least 3 runs per setting. Time did not allow this: each run takes 6–8 hours on a single machine.
- **Several changes at once in run B.** The effect of each change on its own is therefore unknown. Each change can be
  reverted with an environment variable, so an ablation study is possible later.
- **The map mix changed** from 30% to 40% real places, which by itself shifts the overall success rate. Results are
  therefore compared per map.
- **Not yet tested on the real robot.** All numbers come from simulation.

## 6. Next steps

1. Replace the simulated depth camera, which the real robot does not have, with stereo cameras. This work started on
   the `stereo-mlp` branch: stereo depth network, circular 1D polar CNN and residual MLP in place of the transformer.
   Its log is `EXPERIMENTS_V3.md`.
2. Evaluate the best checkpoint on the two held-out maps, which the robot never trained on, and record videos.
3. If the box maze stays near 30%, record videos of failed box-maze episodes specifically. Video is what revealed the
   problem last time.
4. Run a short ablation for each change (1–2 hours each).

## 7. Reproducing the runs

```bash
cd ~/my_bot_rl && source environment/activate_rl.sh
(cd ros2_ws && colcon build --packages-select my_bot_rl) && source ros2_ws/install/setup.bash
export MY_BOT_RL_CKPT_DIR=~/rl_ckpt_v2 MY_BOT_RL_MAP_SOURCE=mix MY_BOT_RL_MAP_MIX="boxmaze:0.6,real:0.4"
export MY_BOT_RL_REAL_MAPS=hampton_court_maze,muharraq_alleys,willow_garage_a
# Run A settings: MY_BOT_RL_MAP_MIX="boxmaze:0.7,real:0.3" MY_BOT_RL_TRAIN_CRITIC=0 MY_BOT_RL_LR_ACTOR=2e-5
#                 MY_BOT_RL_WORKER_NOISE=0.06 MY_BOT_RL_RESCUE=0 (change 5 in real_places.py has no switch)
ros2_ws/src/my_bot_rl/scripts/launch_parallel_training.sh 0 0 5000 8.0 2 false
```

Every episode is recorded in `training_report.json` in the checkpoint directory and in the run log. In the log, each
episode has a `TD3 Ep` line, and the `Spawned` line before it names the map. All tables above were computed from
these logs.
