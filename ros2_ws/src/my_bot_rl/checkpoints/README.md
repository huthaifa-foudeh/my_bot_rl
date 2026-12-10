# checkpoints/

Six checkpoints are stored in git (~96 MB each):

| file | what |
|---|---|
| `best_actor.pt` | the v2 policy trained on Perlin maps |
| `phase7_passed_50pct.pt` | v2 at phase 7 graduation (full TD3 state), the start of the native-maps fine-tuning |
| `native_phase4_passed_50pct.pt` | native-maps run A (box mazes + real places), passed phase 4 (66 %) on 2026-12-08 |
| `native_v2_phase5_passed_50pct.pt` | native-maps run B (trainable critic, rescue, turnable starts), passed phase 5 at ep 1863 |
| `native_v2_phase6_passed_50pct.pt` | run B, passed phase 6 at ep 2055 |
| `native_v2_phase7_final.pt` | run B at its end (phase 7, ep 2761, SR100 43 %), 2026-12-09 18:42 |

See [`docs/EXPERIMENTS.md`](../../../../docs/EXPERIMENTS.md) for runs A and B.

v3 (branch `stereo-mlp`, two cameras) keeps its files in `v3/`; these are in git:

| file | what |
|---|---|
| `v3/stereo_v3.pt` (+ `stereo_v3_report.json`) | the frozen stereo network (Stage 0) and its test report |
| `v3/actor_phaseN_passed.pt` | the v3 actor when phase N passed (actor only, 8.5 MB; loads with `RolloutPolicyV3.load_checkpoint`) |

See [`docs/EXPERIMENTS_V3.md`](../../../../docs/EXPERIMENTS_V3.md). The full v3 snapshots (`v3/phaseN_passed.pt`,
`v3/latest.pt`, 75 MB with critic and optimisers) and `v3/replay_v3/` stay out of git.

Everything else training writes (other checkpoints, `recent_ring/`, the replay buffer `replay_buffer/*.npy`,
~1 GB) stays out of git (see `.gitignore`).

Put the checkpoints here (or point `MY_BOT_RL_CKPT_DIR` somewhere else) — see
[`docs/CHECKPOINTS.md`](../../../../docs/CHECKPOINTS.md) for the full index, what each file is,
and SHA-256 checksums to verify downloads.

Training writes `best_actor.pt`, `best_verified_actor.pt`, `phaseN_passed_*.pt`,
`recent_ring/ep_XXXX.pt`, `replay_buffer/` and `training_report.json` into this folder.
