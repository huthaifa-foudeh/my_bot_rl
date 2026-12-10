# Checkpoints

Only chosen weights are committed (listed in `ros2_ws/src/my_bot_rl/checkpoints/README.md` and `.gitignore`): every
v1/v2 actor/critic checkpoint is 95–100 MB (GitHub refuses files over 100 MB), and the replay buffers are 0.7–1 GB. Total size: about 2.9 GB for v1 and 3.4 GB compressed for v2.

**Recommended distribution:** attach the key files to a **GitHub Release** (2 GB per file limit), or use
Google Drive / Hugging Face Hub. Only a few files are needed to run the project (★). Put them in
`ros2_ws/src/my_bot_rl/checkpoints/` or set `MY_BOT_RL_CKPT_DIR`.

**Download (GitHub Releases):**
- v2: [`best_actor.pt`, `phase7_passed_50pct.pt`](../../../releases/tag/v2.0)
- v1: [`flagship_actor.pt`](../../../releases/tag/v1.0)

```bash
gh release download v2.0 -D ros2_ws/src/my_bot_rl/checkpoints
```

Verify after download:
```bash
cd ros2_ws/src/my_bot_rl/checkpoints
sha256sum -c ../../../../docs/results/v2/CHECKPOINTS_SHA256.txt --ignore-missing
```

Each `.pt` holds the actor (and usually critic + targets + optimisers). They load with
`my_bot_rl.model.transformer.load_compatible_state_dict`. **v1 and v2 checkpoints are not interchangeable**
(88 vs 96 tokens). Check out `v1.0` to use v1 weights.

## v3 (`stereo-mlp`) — two cameras, in git under `checkpoints/v3/`

| File | What it is |
|---|---|
| ★ `v3/stereo_v3.pt` | the frozen stereo network (Stage 0); `stereo_v3_report.json` has its test metrics |
| `v3/actor_phaseN_passed.pt` | the actor when phase N passed (actor only, 8.5 MB), loads with `RolloutPolicyV3.load_checkpoint` |

The v3 learner also writes `v3/latest.pt` and `v3/phaseN_passed.pt` (75 MB, with critic and optimisers, to resume
training) and `v3/replay_v3/`; these stay out of git. See [`EXPERIMENTS_V3.md`](EXPERIMENTS_V3.md).

SHA-256: [`results/v3/CHECKPOINTS_SHA256.txt`](results/v3/CHECKPOINTS_SHA256.txt) (run `sha256sum -c` from
`ros2_ws/src/my_bot_rl/checkpoints`).

## v2 (`main`) — from `ros2_gazebo_v2_backup_2026-11-28.tar.gz`

| File | What it is |
|---|---|
| ★ `best_actor.pt` | latest training state, phase 8 (default for `eval.launch.py`) |
| ★ `phase7_passed_50pct.pt` | graduated phase 7 → 8 (Ep 3564, it 124 434); source of all phase-8 restarts |
| `best_verified_actor.pt` | best rolling verified snapshot |
| `phase8_actor_critic_saved_ep3775.pt` (+ `_report.json`) | phase-8 actor + critic saved at Ep 3775 |
| `phase1_passed_80pct.pt`, `phase2_passed_80pct.pt` | promotions from the v1-style arches |
| `phase3_passed_ep610.pt`, `phase3_passed_80pct.pt`, `phase3_passed_50pct.pt` | phase 3 → 4 promotions (three runs) |
| `phase4_passed_80pct.pt`, `phase4_passed_50pct.pt` | phase 4 → 5 promotions |
| `phase5_passed_50pct.pt`, `phase6_passed_50pct.pt` | phase 5 → 6, 6 → 7 promotions |
| `v1_p5_trained_it71016.pt` | v1-regimen phase-5 model used to start the smoothed-maze run |
| `recent_ring/ep_3780 … ep_3870.pt` | rolling 10-episode snapshots |
| `archive_ep558_flat_p3/` | archived earlier run (flat phase 3, Ep 558) + its replay buffer |
| `replay_buffer/` | 45 000-transition buffer (`*.npy`, ~1 GB) — only needed to resume training |

SHA-256: [`results/v2/CHECKPOINTS_SHA256.txt`](results/v2/CHECKPOINTS_SHA256.txt)

## v1 (`v1.0` tag) — from `my_bot_rl_complete_archive.zip`

| File | Era / phase | Episode | Notes |
|---|---|---:|---|
| ★ `flagship_actor.pt` | phase 5 | 860 | **88 % (22/25) real-time unseen eval, 0 rollovers** (= `recent_ring/ep_0860.pt`) |
| `best_actor.pt` | phase 5 | 893 | latest paused state + 60k replay buffer |
| `best_verified_actor.pt` | phase 5 | 800+ | best rolling verified snapshot |
| `phase1..4_passed_80pct.pt` | promotions | 348 / 503 / 630 / 798 | |
| `recent_ring/ep_0840..0890.pt` | phase 5 | 840–890 | `ep_0870` = 64 % phase-5 peak |
| `backup_pre_pause/` | scalar critic | 188 | best pre-3-vector model |
| `archive_pre_3vec/` | scalar critic | 13 | collapsed branch that motivated the 3-vector critic |
| `backup_ep46`, `backup_ep372_92pct`, `backup_ep516_highres`, `backup_ep649` | early 3-vector | — | runs before the curriculum reset |
| `backup_ep437_degraded` | phase 2 | 437 | degraded swap branch (A/B reference) |
| `backup_ep455_pre_deliberate` | phase 2 | 455 | right before the control-layer governor |
| `backup_ep630_pre_lidardrop` | phase 3 | 630 | before LiDAR dropout (A/B reference) |

SHA-256: [`results/v1/CHECKPOINTS_SHA256.txt`](results/v1/CHECKPOINTS_SHA256.txt) ·
metadata: [`results/v1/flagship_metadata.json`](results/v1/flagship_metadata.json)
