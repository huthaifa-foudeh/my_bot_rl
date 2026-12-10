# v3: stereo depth + circular polar CNN + residual MLP

Branch `stereo-mlp`. This branch implements the replacement architecture in
[`specification/Stereo_1DPolar_MLP_Architecture_and_Training_Specification.pdf`](specification/Stereo_1DPolar_MLP_Architecture_and_Training_Specification.pdf),
which replaces the 96-token transformer.

**Why:** the real robot has no depth camera, and the v2 policy relies most on the simulated one (44–67% of its
attention goes to visual tokens). Two plain grayscale cameras and a small stereo network can give the same input on
the real robot.

**Read [`specification/REVIEW.md`](specification/REVIEW.md) before steps 3–5.** The architecture is consistent, but:
- the RL protocol as written trains the critic on stored memory and queries it on recomputed memory, the likely cause
  of divergence;
- the stereo network as written does not reach its Stage-0 gate, and two small changes make it pass;
- the ground-truth pooling can produce NaN.

The review has the fixes and the Stage-0 measurements.

## Status

| Step | What | State |
|---|---|---|
| 1 | Networks: stereo estimator, visual / polar / dynamics encoders, actor with GRU memory, twin critic (`my_bot_rl/model_v3/`) | done, 8 tests pass |
| 2 | Stereo camera pair in the robot URDF, and textured walls (stereo cannot match on flat grey walls) | to do |
| 3 | Stage 0: collect 50k stereo pairs with ground-truth depth, train the stereo network, pass the gate | to do |
| 4 | Training loop for v3: 1-D replay of 32×32 uint8 depth, critic masked on teacher rows, symmetric rear proximity | to do |
| 5 | Stages 1–4: RL training on the curriculum | to do |

## What is verified (step 1)

`test/test_model_v3.py`:

- **Parameter counts match the spec exactly.**
  - Stereo network: 96,001 (feature extractor 92,672, refinement 3,329).
  - Encoders: visual 318,976, polar 136,992, dynamics 5,504.
  - Fusion MLP and action head: 1,519,892. GRU observer: 148,224.
  - Deployed total: **2,225,589**. Twin critic: **2,528,064**.
  - The spec does not give every layer, so some details were inferred from these totals:
    - GroupNorm with 8 groups.
    - Residual block: `x + W2·GELU(W1·LN(x))`.
    - Critic: one residual block per Q, no LayerNorm after its 256-D layer, and an action encoder of 6 → 64 with
      LayerNorm.
- **The polar CNN has no seam.** Rotating the 256-bin ring by 16 bins (the total stride) rotates the conv features by
  exactly one step. In v2, dead ahead falls between octants 3 and 4 (`reshape(8, 32)`).
- **The stereo correlation volume finds the shift.** For a textured image pair shifted by 4·d px, the correlation peak
  is at disparity d for more than 90% of interior pixels. This holds for untrained weights and d = 2, 5, 9.
- **Shapes and bounds.** Actor and critic shapes match v2 (`a_exec` 6, `a_pred` 14, Q 48), and memory is a 128-D
  vector instead of 4 tokens. Depth stays within [0.10, 10] m, gradients reach the stereo features, and the LiDAR-only
  dropout zeros only the LiDAR channel.

## Latency on Saad (GTX 1660 Ti, FP32, batch 1)

| | GPU | CPU, 1 thread |
|---|---|---|
| stereo network | 2.17 ms | 9.41 ms |
| v3 actor | 2.74 ms | **1.28 ms** |
| total v3 | 4.91 ms | 10.69 ms |
| v2 transformer actor (for comparison) | 2.71 ms | 5.99 ms |

The spec gives 4.73 ms on an RTX 3070 in BF16; this card has no BF16. On one CPU thread, the closest setup here to the
phone, the v3 actor is 4.7× faster than the transformer, and the full pipeline including stereo fits easily in the
300 ms control step.

## Differences from the spec (decided here)

- The spec was written for Perlin caves and V1 maps. Here the curriculum stays on the box mazes and real places used
  in runs A and B (`docs/EXPERIMENTS.md`).
- Hardware: 6 GB VRAM and no BF16, so training runs in FP32/FP16 and uses 2 workers, not 4.
