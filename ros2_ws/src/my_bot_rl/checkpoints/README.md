# checkpoints/

Three checkpoints are stored in git (~96 MB each):

| file | what |
|---|---|
| `best_actor.pt` | the v2 policy trained on Perlin maps |
| `phase7_passed_50pct.pt` | v2 at phase 7 graduation (full TD3 state), the start of the native-maps fine-tuning |
| `native_phase4_passed_50pct.pt` | native-maps fine-tuning (box mazes + real places), passed phase 4 (66 %) on 2026-12-08 |

Everything else training writes (other checkpoints, `recent_ring/`, the replay buffer `replay_buffer/*.npy`,
~1 GB) stays out of git (see `.gitignore`).

Put the checkpoints here (or point `MY_BOT_RL_CKPT_DIR` somewhere else) — see
[`docs/CHECKPOINTS.md`](../../../../docs/CHECKPOINTS.md) for the full index, what each file is,
and SHA-256 checksums to verify downloads.

Training writes `best_actor.pt`, `best_verified_actor.pt`, `phaseN_passed_*.pt`,
`recent_ring/ep_XXXX.pt`, `replay_buffer/` and `training_report.json` into this folder.
