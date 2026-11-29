# Architecture (v2)

This document maps the moving parts of `my_bot_rl` and how data flows between them.
The formal definition of every layer and loss is in [`specification/`](specification/)
(Mathematical Specification v3 is the latest; v1 is the original proposal).

## 1. System overview

```mermaid
flowchart LR
    subgraph Gazebo["Gazebo Harmonic (one per worker, isolated by GZ_PARTITION / ROS_DOMAIN_ID)"]
        T[perlin.py<br/>procedural maze mesh + SDF] --> W[(world)]
        R[robot xacro<br/>Ackermann 4-wheel<br/>LiDAR 256 rays<br/>depth cam 128×128<br/>IMU]
    end
    W & R -- ros_gz_bridge --> ENV[nav_env.py<br/>GazeboPerlinNavEnv]
    ENV -- observation --> ACT[ActorNetwork<br/>96-token transformer]
    ACT -- a_exec 6-D --> CTRL[reward.py<br/>apply_deliberate_control<br/>slew + tilt governor]
    CTRL -- cmd_vel --> W
    TEACH[heuristic_teacher.py<br/>v1 polar teacher / SLAM+A* / wall reflex] -. demos, DAgger .-> ACT
    ENV -- 48-D reward --> RB[(RingReplayBuffer)]
    ACT -- transitions --> RB
    RB -- 1-step + 4-step sequences --> TD3[td3.py<br/>TD3Agent on GPU]
    TD3 -- weights best_actor.pt --> ACT
```

**Processes during training** (`tools/training/run_parallel_training_v2.sh`):

| Process | Script | Role |
|---|---|---|
| w0 master | `launch/train.launch.py` → `scripts/train.py` | Headless Gazebo + **GPU learner**, curriculum controller, checkpointing. Recycled every 25 episodes. |
| w1..w3 | `launch/worker.launch.py` → `scripts/worker_collector.py` | Headless Gazebo + CPU actor. Reload `best_actor.pt` when it changes, push experience chunks to `/tmp/rl_v2_shared_chunks`. |
| monitor | `scripts/live_monitor.py` | Tkinter dashboard: depth image, polar rings, LiDAR strip, action sliders, SR100 HUD. |
| course (eval) | `scripts/perlin_course_manager.py` | Live GUI evaluation: spawns a fresh Perlin terrain on start and whenever the goal is reached. During training the env itself regenerates terrain via `terrain/perlin.py`. |

The master writes the current curriculum phase / teacher frequency into `/tmp/rl_v2_shared_chunks/*.txt`
so all workers stay on the same phase.

## 2. Observation → tokens (`model/encoders.py`, `model/transformer.py`)

| Tokens | Count | Source | Encoder |
|---|---:|---|---|
| 0–63 | 64 | depth image 128×128 | `DepthEncoder` CNN → 8×8 grid, row-major, d=256 |
| 64–71 | 8 | 256-ray LiDAR | `LidarOctantEmbedding` (exponential range, 8 octants) |
| 72–79 | 8 | goal (dx, dy) | `GoalOctantEmbedding` (circular Gaussian, σ grows with distance) |
| 80–87 | 8 | IMU roll/pitch | `TiltOctantEmbedding` (circular Gaussian) |
| 88–91 | 4 | 16-D proprioception | `ActuatorProprioceptionEmbedding` (last commands, 4 wheel ω, 2 steer angles) |
| 92–95 | 4 | recurrent memory M_{t-1} | GRU-gated memory tokens (v2) |

`MultimodalPerceptionBackbone`: 2 pre-LN multi-head-attention layers. After layer 2 the non-visual
tokens are dropped; the 64 visual tokens (now carrying fused information) go through FFN2.

## 3. Actor (`model/actor.py`)
- Backbone → state vector `s_t ∈ R^64` and next memory `M_t ∈ R^{4×256}`.
- 5-hidden-layer MLP head → `y_t ∈ R^20` = `a_exec ∈ R^6` (motor/steer for 3 macro sub-steps) + `a_pred ∈ R^14`
  (predicted future trajectory, used for an auxiliary loss and the teacher BC targets).

## 4. Critic (`model/critic.py`) — 3-vector decomposed twin critic
- Same backbone; receives the actor's memory tokens. FFN2 outputs 3 × 68-D vectors: `s_goal, s_tilt, s_prox`.
- Each is concatenated with `a_exec` and fed to its own MLP → `Q_goal, Q_tilt, Q_prox ∈ R^16` → `Q ∈ R^48`.
- Twin critics (Q1, Q2) + target networks, as in TD3.

## 5. Reward (`env/reward.py`) — 48-D vector
| Part | Dim | Meaning |
|---|---:|---|
| `r_goal` | 16 | progress of a goal-centred Gaussian profile, using **geodesic** (Dijkstra) distance so backing out of dead ends is not punished; step cost −0.03, anti-stall −0.04, terminal goal / timeout |
| `r_tilt` | 16 | change toward a flat-ground tilt Gaussian; strong penalty on rollover |
| `r_prox` | 16 | smooth exponential LiDAR proximity penalty over 16 sectors (front 90° weighted 2.5×) |

Action smoothness is handled analytically on the actor output; `apply_deliberate_control` adds slew-rate
limits and a tilt-coupled speed governor to cut rollovers.

## 6. Learning (`agent/td3.py`, `agent/replay_buffer.py`)
- TD3 with twin decomposed critics, target policy smoothing, delayed actor updates.
- Recurrent memory trained with **R2D2-style zero-state burn-in (3 steps)** + **4-step truncated BPTT**
  using `sample_seq4` contiguous sequences from the ring buffer.
- Self-supervised memory auxiliary head (predicts next goal xy, wheel speed, 16-sector proximity).
- Warm start: teacher demonstrations + behaviour cloning (`bc_updates`), then DAgger with a decaying weight.
- Phase-8 stabilisers (see TRAINING_HISTORY): outcome-balanced replay, TD3+BC "win-action" anchor, optional frozen critic.

Replay buffer stores depth as uint8, LiDAR/memory as float16 to fit the transitions in RAM (capacity 45 000 in v2, 60 000 in v1).

## 7. Curriculum (`terrain/perlin.py`, `scripts/train.py`)

| Phase | Arena | Terrain | Start | Teacher |
|---|---|---|---|---|
| 1 | 20 × 12 m | 2 wide smooth arches | 4 fixed quadrants, facing goal | v1 teacher + BC/DAgger |
| 2 | 20 × 12 m | 2 gentle wavy arches | same | v1 teacher |
| 3 | 14 × 14 m | 6×6 Perlin maze, many shortcuts | ~8 m, facing goal | mostly v1 + some SLAM+A* demos, wall-escape reflex |
| 4 | 14 × 14 m | fewer shortcuts | 35 % facing away | SLAM+A* demos only |
| 5 | 14 × 14 m | fewer shortcuts | random distance, 50 % facing away | SLAM+A* tapering to 0 % |
| 6–8 | 14 × 14 m | tightest mazes, most dead ends | random pose & yaw | **none — pure RL** |

Promotion: in the final v2 runs, success rate over the last 100 episodes ≥ 50 % (`PHASE_PROMOTE_WINDOW`/`PHASE_PROMOTE_SR` in `train.py`); earlier v2 runs and v1 used SR25 ≥ 80 %. A checkpoint
`phaseN_passed_XXpct.pt` is saved at each promotion.

## 8. Other packages
- **`my_bot`** — base robot template: URDF/xacro, Gazebo worlds, `launch_sim.launch.py`, SLAM/twist_mux configs.
- **`my_bot_nav`** — classical baseline: `course_manager.py` generates obstacle courses, `lidar_navigator.py`
  drives with a reactive LiDAR controller. Useful for comparison with the learned policy.
