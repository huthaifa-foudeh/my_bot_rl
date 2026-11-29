# Training history

All numbers below come from the logs in [`results/`](results/) (`training_report.json`) and the v1 reports
in [`reports/`](reports/). SR = success rate (goal reached), SR25 / SR100 = over the last 25 / 100 episodes.

## Timeline

```text
2026-11-19  Mathematical Specification v1 (original proposal) → v2
2026-11-20  Pre-3-vector era: 80/88-token scalar-critic TD3. Best scalar model Ep 188 (72.2 % Ep 1–180),
            then collapse → motivates the 3-head 48-D decomposed critic. Spec v3.
            (report: reports/v1_pre_gaussian/)
2026-11-21  v1 fresh restart from Ep 0 with 5-phase curriculum → Ep 893           (git tag v1.0)
2026-11-22  v1 Flagship Ep 860 benchmark: 22/25 = 88 % real-time unseen, 0 rollovers
            (report: reports/v1_ep0_to_ep893/)
2026-11-23  v2: 96-token memory transformer, Perlin mazes with dead ends, 8 phases
2026-11-28  v2 reaches phase 8 (global Ep 3905, 130 902 gradient updates)        (git tag v2.0)
```

## v1 — flat-terrain 5-phase curriculum (`git checkout v1.0`)

| Milestone | Episode | Gradient updates | Metric | Checkpoint |
|---|---:|---:|---|---|
| Fresh start | 0 | 0 | 12 warm-up eps, BC loss 0.213 → 0.067 | — |
| Phase 1 → 2 | 348 | 53 948 | SR25 = 80 % | `phase1_passed_80pct.pt` |
| Phase 2 → 3 | 503 | 68 448 | SR25 = 80 %, 0/30 rollovers after governor | `phase2_passed_80pct.pt` |
| Phase 3 → 4 | 630 | 80 440 | SR25 = 80 %, pure RL | `phase3_passed_80pct.pt` |
| Phase 4 → 5 | 798 | 96 498 | SR25 = 80 %, pure RL | `phase4_passed_80pct.pt` |
| **Flagship** | **860** | **102 444** | **22/25 (88 %) real-time unseen, 0 rollovers** | `flagship_actor.pt` |
| Paused | 893 | 105 596 | 52.6 % overall in phase 5 | `best_actor.pt` |

### What worked (kept)
- **D1** 5-phase automatic curriculum + high-resolution meshes + front-90° proximity emphasis.
- **D2** zero-swap worker architecture (BF16 AMP, `OMP_NUM_THREADS=1`) + full pause/resume (replay buffer, optimisers).
- **D3** control-layer "deliberate driving" governor (max speed 0.48 m/s, slew limits, tilt speed scaling) — fixed rollovers without touching the critic.
- **D4** pre-`tanh` saturation guard on the actor head — fixed constant-action collapse in pure RL.
- **D5** 20 % LiDAR modality dropout in actor updates — 75 % → 95 % in an A/B test, more reliance on depth.

### What failed (reverted)
- **F1** moving 3 workers to CUDA → RAM overflow into swap, SR 36.8 %.
- **F2** stacking smoothness/look-ahead regularisers → policy collapse in 4 episodes.
- **F3/F4** weakening or sparsifying the goal reward → critic balance broke, collapse / 53 % rollovers.
- **F5** unguarded pure RL in phase 3 → pre-`tanh` drift, actor locked at full lock.

> Lesson: in a decomposed TD3, don't change the reward balance to change driving style; put kinematics in the
> control layer and gradient health on the pre-`tanh` logits.

## v2 — Perlin-maze 8-phase curriculum (`main`)

Phase promotions recorded in `results/v2/training_report.json` (several restarts → some phases appear more than once):

| From → to | Episode (global) | SR at promotion | Checkpoint |
|---|---:|---:|---|
| 1 → 2 | 189 | 80 % | `phase1_passed_80pct.pt` |
| 2 → 3 | 249 | 80 % | `phase2_passed_80pct.pt` |
| 3 → 4 | 621 / 1055 / 1493 | 72 % / 80 % / 69 % | `phase3_passed_ep610.pt`, `phase3_passed_80pct.pt`, `phase3_passed_50pct.pt` |
| 4 → 5 | 770 / 1169 / 1700 | 50 % / 80 % / 50 % | `phase4_passed_50pct.pt`, `phase4_passed_80pct.pt` |
| 5 → 6 | 1984 | 50 % | `phase5_passed_50pct.pt` |
| 6 → 7 | 3377 | 50 % | `phase6_passed_50pct.pt` |
| 7 → 8 | 3627 | 50 % | `phase7_passed_50pct.pt` |

Success rate per phase over all v2 TD3 episodes:

| Phase | Episodes | SR |
|---:|---:|---:|
| 1 | 179 | 26.8 % |
| 2 | 60 | 75.0 % |
| 3 | 514 | 45.1 % |
| 4 | 469 | 51.4 % |
| 5 | 699 | 47.9 % |
| 6 | 1393 | 33.5 % |
| 7 | 250 | 40.4 % |
| 8 | 276 | 32.6 % (best 100-ep window 41 %, last 100: 30 % — 67 timeouts, 3 rollovers) |

### Major v2 restarts / changes (recorded in `training_report.json`)
| Key | Started from | Change |
|---|---|---|
| `v1_regimen_start` | v2 Ep 1005 | return to v1 teacher regimen from phase 3 |
| `smooth_v2_p3_start` | `v1_p5_trained_it71016.pt` | smoothed maze corners (Bézier sweeps, junction fillets, dead-end bulbs) |
| `geodesic_reward_start` | `recent_ring/ep_1810.pt` | Dijkstra geodesic `r_goal`, anti-stall penalty, timeout −5, critic recalibration |
| `phase7_skid_restart` | `phase6_passed_50pct.pt` | lower rounded-capsule chassis (8.5 cm clearance), chassis μ = 0.15, wheels μ = 1.4 |
| `phase8_clean_restart` | `phase7_passed_50pct.pt` | pure RL, path-adaptive episode length, critic-only warm-up |
| `phase8_balanced_restart` | `phase7_passed_50pct.pt` | 50/50 outcome-balanced replay, stuck cut-off, lower actor LR |
| `phase8_td3bc_restart` | `phase7_passed_50pct.pt` | uniform critic sampling + TD3+BC win-action anchor |
| `phase8_frozen_critic_restart` | `phase7_passed_50pct.pt` | critic frozen from P7 graduation, actor-only fine-tuning |

### Current status / open work
- Phase 8 (tightest mazes, random pose) is the frontier: ~30–41 % SR, mostly **timeouts** (not crashes),
  i.e. exploration / dead-end escape is the bottleneck.
- `phase7_passed_50pct.pt` is the most stable "graduated" checkpoint for demos; `best_actor.pt` is the latest.
- A formal real-time benchmark of the v2 policy (like the v1 flagship eval) is not in the logs yet;
  run `eval_flagship_phases.py` to produce one.
