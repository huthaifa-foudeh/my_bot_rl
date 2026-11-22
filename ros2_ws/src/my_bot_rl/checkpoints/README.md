# checkpoints/

Model weights (`*.pt`) and the replay buffer (`replay_buffer/*.npy`) are **not stored in git**
(each actor checkpoint is ~95–100 MB, the replay buffer is ~1 GB).

Put the checkpoints here (or point `MY_BOT_RL_CKPT_DIR` somewhere else) — see
[`docs/CHECKPOINTS.md`](../../../../docs/CHECKPOINTS.md) for the full index, what each file is,
and SHA-256 checksums to verify downloads.

Training writes `best_actor.pt`, `best_verified_actor.pt`, `phaseN_passed_*.pt`,
`recent_ring/ep_XXXX.pt`, `replay_buffer/` and `training_report.json` into this folder.
