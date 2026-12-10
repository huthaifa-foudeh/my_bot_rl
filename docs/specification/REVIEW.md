# Review of the "Stereo + 1D Polar CNN + Residual MLP" specification

Reviewed on 2026-12-10 against `Stereo_1DPolar_MLP_Architecture_and_Training_Specification.pdf` (this folder, 6 pages)
and the v2 code it replaces. Experiments are in `tools/stereo_check/` and can be re-run (section 7).

## Verdict

**It can work, but not as written.** The policy networks are sound. The RL training protocol has a flaw that is the
most likely cause of the divergence, and the stereo network needs two small changes to reach its own gate.

The architecture is internally consistent. Every module, tensor shape and parameter count in the spec reproduces
exactly: 96,001 / 318,976 / 136,992 / 5,504 / 1,519,892 / 148,224, actor + stereo 2,225,589, critic 2,528,064. An
implementation that matches all of them, with tests, is in `ros2_ws/src/my_bot_rl/my_bot_rl/model_v3/`. The plan is
also the right one: train the stereo network alone, freeze it, then train the policy on its 32×32 output.

Three things stop it from working as written:

1. **RL, and the most likely reason it diverged.** The critic is trained on transitions that carry the GRU memory
   *stored in replay*. The actor then asks it about memory *recomputed by burn-in*. So the critic is never fitted on
   the inputs it is queried on, and the actor learns to exploit exactly those blind spots. v2 did not have this
   mismatch (section 2.1).
2. **The stereo network does not reach its own gate.** On our synthetic test set it trains without NaN but stalls at
   EPE 0.93 px against a gate of 0.35. 59% of that error comes from the left strip of the image, which has no match
   in the right camera at close range and which the pixel-wise refinement cannot fill. Two small changes pass every
   gate: no ReLU on the last feature layer, and a 3×3 residual refinement (+27k parameters). EPE is then 0.21 px,
   foreground MAE 2.5 cm and latency 2.25 ms (section 3).
3. **A NaN trap in the ground truth.** The prescribed 25th-percentile pooling returns NaN for any 4×4 block with 12 or
   more "no hit" pixels (sky). `clip` does not remove NaN. A loss masked by multiplication then becomes NaN on every
   batch (section 3.5).

Each problem has a small fix that keeps the framework. Section 6 lists them in order.

## 1. What is right (keep it)

- **Standalone stereo training, then a frozen network for RL, storing only `round(255·exp(−0.5 Z))`.** This is correct
  and cheap: 1 KiB per step instead of 16 KiB.
- **Circular 1-D convolution over a co-registered 3×256 polar tensor.** This removes a real defect: the v2
  `LidarOctantEmbedding` reshapes the scan `(8, 32)`, which splits dead-ahead between octants 3 and 4.
- **Co-located ground truth, foreground-biased 25th-percentile pooling, and the loss in disparity space.** All good
  choices (but see 3.5 for non-finite depth).
- **The terminal under-sampling diagnosis is correct.** In v2, `sample_seq_burnin` (`agent/replay_buffer.py`) only
  accepts 7-step windows inside one episode:
  - a terminal transition can only be the last step of a window, so it is a train step in one window;
  - a mid-episode transition is a train step in four windows;
  - the first three steps of every episode are never train steps at all.

  So the +12 goal bonus reaches the critic about 4× less often than it should. The spec's 3.4× / 71% figures are
  consistent with that.
- **Stored-state burn-in for the actor.** This is an improvement over v2's zero-state burn-in, which rebuilds the
  memory from only 3 steps of history.

## 2. RL: why it diverges

### 2.1 The critic is trained on stale memory and queried on fresh memory (critical)

The critic's 704-D input contains `h` (128-D), the actor's GRU state. With "uniform 1-step transitions (B = 128)"
(Invariant 2), the only `h` available for a sampled transition is the one written to replay at collection time. That
state was produced by an older actor. Since then the GRU, the fusion MLP that feeds it, and the encoders have all
changed, and a 66k buffer spans hours of collection.

The actor update recomputes `h` with the *current* actor (stored-state burn-in) and maximises
`Q(o, h_fresh, π(o, h_fresh))`. The deterministic policy gradient follows `∂Q/∂a` at exactly those points, where `Q`
has never been fitted. The TD target is also built from stored memory, so nothing ever corrects `Q` in the region the
actor moved into. That is the standard overestimation loop, and it is what R2D2's burn-in exists to prevent.

| | the critic is trained with | the actor queries the critic with | consistent |
|---|---|---|---|
| v2 (`agent/td3.py:237-283`) | `h` recomputed by burn-in with the current actor | the same recomputed `h` | yes |
| spec | `h` stored at collection time (old actor) | `h` recomputed by stored-state burn-in | **no** |
| fix A | `h` recomputed by stored-state burn-in, anchor transition sampled uniformly | the same | yes |
| fix B | no `h`: privileged simulator state | no `h` | yes |

Our v2 runs trained the critic for 8 hours (1,417 episodes, run B in `docs/EXPERIMENTS.md`) without a Q blow-up, with
the same environment, reward and TD3 code. The memory handling is the main structural thing the spec changes there.

**Fix A (minimal).** Keep uniform sampling of *which* transitions the critic learns from, but build their `h` the way
the actor does:

1. Sample the anchor transition `t` uniformly.
2. Start from the stored state 3 steps earlier, or from the reset state if the episode starts later than that.
3. Burn in to `t` with the current actor under `no_grad`, and in parallel with the target actor to get `h'`.
4. Train the critic on the anchor step only.

Terminal transitions are then sampled exactly uniformly, and the compute is the same as v2's.

**Fix B (recommended).** The critic is training-only ("Discarded" in the spec's table), so give it privileged state
instead of `h`:
- geodesic distance to the goal and the direction of descent;
- the goal vector and the true velocity;
- optionally a robot-centred crop of the occupancy grid.

The environment already computes all of these for the reward. The critic's input becomes Markov, `Q` no longer
depends on the actor's memory, and the actor stays mapless (asymmetric actor-critic, Pinto et al. 2017).

### 2.2 The gradient from Q into the memory must be cut (critical if implemented naively)

The spec does not say that the `h` given to the critic inside the actor loss is detached. If it is not, the GRU and
the fusion layers receive `∂Q/∂h` and learn to move `h` to wherever the critic is most optimistic. That is a second,
direct path to divergence. v2 detaches it (`agent/td3.py:470`, `m_in_list[k].detach()`). The spec should say so.

### 2.3 Stage 1 needs a critic warm-up before the actor follows it

After the BC warm-start (12 teacher episodes, 2,000 steps) the critic has seen no data, because teacher rows are
masked out of its TD loss (Invariant 1). It starts learning when the first student episodes arrive. That is also the
moment the actor starts following its gradient, since the RL term is evaluated on student rows. So for the first few
thousand updates the actor is optimised against a critic that is close to random. The proportional BC term shrinks as
student rows dilute the 12 teacher episodes, so little holds the actor at the BC solution. In the logs this would show
as the BC loss climbing back up and the success rate falling soon after Stage 1 starts.

v2 avoids this: `scripts/train.py:523-559` runs 300 critic-only updates before the first actor update of a new run,
and 2,000 after a resume. The fix for the spec:
1. Collect a few student episodes with the BC actor, without actor updates.
2. Run a few thousand critic-only updates on them.
3. Then enable actor updates.

### 2.4 Time-outs are treated as terminal (inherited from v2)

`env/reward.py:169-172` sets `done = True` with −3 at the step limit and at the stuck cutoff. The spec adds a third
cutoff, the novelty death-loop (90 steps without a new cell). None of their triggers is in the observation: not the
step count, and not the position history behind the two other cutoffs. So the critic sees identical states sometimes
continue and sometimes stop with −3. That is extra noise and pessimism in `Q`.

Store a separate `terminal` flag. Bootstrap through time-limit and stuck truncations (the −3 can stay as a reward),
and keep goal and rollover terminal (Pardo et al. 2018, "Time Limits in Reinforcement Learning").

## 3. Stage 0: measured

Setup:
- **Data.** Synthetic rectified pairs from an exact ray caster (`tools/stereo_check/synth_stereo.py`):
  - the spec's cameras: 128×128, hfov 1.05 rad, f = 110.49 px, B = 0.14 m;
  - box-world-like scenes with procedurally textured walls and floor, random light and ambient;
  - camera height 0.13–0.20 m, ±28° pitch/roll on 35% of samples, close-wall approaches at 0.25–0.60 m;
  - ground truth pooled with the spec's 25th percentile;
  - 20,000 train / 2,000 val / 2,000 held-out test pairs, different seeds.

  ![synthetic samples](review_results/synthetic_samples.png)

  *Rows: I_L, I_R, exp(−0.5 Z) at 128², the 32² pooled target.*
- **Training:** the spec's. L_stereo with its four terms and weights, all its augmentations, AdamW
  1e-3 → 1e-5 cosine, weight decay 1e-4, batch 64, 40 epochs, τ annealed 1 → 8 over 5 epochs. Two differences:
  - FP32, because the GTX 1660 Ti has no BF16;
  - 20k training pairs instead of the spec's 40k (80% of 50k), so 12,480 updates instead of about 25,000.
- **Variants** (everything else identical):
  - `spec`: the spec as written; checked weight-for-weight against `model_v3/stereo.py`;
  - `linear`: no ReLU on the last feature layer;
  - `fixed`: linear features plus a small spatial residual refinement, `D̃ = D̂ + Δ`, where Δ comes from four 3×3
    convs (dilations 1/2/4) over [C, D̂, 16-channel left-feature context]; +27k parameters.

Our pairs are synthetic, not Gazebo renders, so absolute numbers will differ on the spec's Gazebo data. The three
variants saw the same data, seed and schedule, so the comparison between them holds.

| held-out test set (2,000 pairs) | `spec` | `linear` | `fixed` | gate |
|---|---|---|---|---|
| parameters | 96,001 | 96,001 | 123,345 | |
| EPE of D̃ (1/4-res px) | 0.935 | 0.690 | **0.209** | ≤ 0.35 |
| outliers > 3 px (1/4 res) | 7.95% | 5.82% | **0.28%** | ≤ 4% |
| foreground depth MAE (Z ≤ 2 m) | 10.8 cm | 8.0 cm | **2.5 cm** | ≤ 4.5 cm |
| exp(−0.5 Z) MAE | 0.0395 | 0.0280 | **0.0104** | ≤ 0.025 |
| latency, batch 1, FP32 on a GTX 1660 Ti | 1.05 ms | 1.09 ms | **2.25 ms** | ≤ 2.5 ms (RTX 3070, BF16) |
| gates passed | latency only | latency only | **all** | |
| EPE of the soft-argmax D̂ | 2.22 | 1.86 | 1.83 | |
| outliers > 0.75 px (= 3 px full res) | 31.2% | 20.7% | 4.8% | |
| depth MAE at 0.24–0.6 / 0.6–1.2 / 1.2–2 m | 6.1 / 12.6 / 28.0 cm | 4.7 / 9.5 / 19.8 cm | 1.0 / 2.9 / 8.6 cm | |
| median relative depth error | 8.0% | 4.8% | 1.9% | |
| val EPE at epochs 5 / 10 / 20 / 40 | 1.52 / 1.21 / 1.00 / 0.93 | 1.03 / 0.84 / 0.74 / 0.69 | 0.49 / 0.34 / 0.27 / 0.22 | |
| largest gradient norm in any batch | 8,573 | 48 | 57 | |
| non-finite losses | 0 | 0 | 0 | |

### 3.1 It converges, but the spec's version stalls far from the gate

With the ground truth sanitised (3.5), no loss was ever NaN and the parameters stayed finite. The spec's version
learned steadily, with val EPE 2.96, 1.21 and 0.93 px at epochs 1, 10 and 40. It gained only 0.07 px in the second
half of training.

One event looked like divergence. In epoch 4, while τ was still ramping up, one batch had a gradient norm of 8,573,
about 770× the epoch's median. Training loss rose from 2.42 to 2.71 and val EPE from 1.48 to 1.77 px, and it took two
epochs to get back. The likely cause is in 3.4: a ReLU'd feature vector close to zero gets its gradient multiplied by
1/‖f‖ in the L2 normalisation. The spec does not clip gradients in Stage 0.

Without the ReLU (`linear`, `fixed`) the largest gradient norm in 40 epochs was 48 and 57, and val EPE never rose by
more than 0.035 px from one epoch to the next. Clipping the gradient norm at about 100, above every normal batch in
these runs, costs nothing and guards against such spikes.

### 3.2 Gate (a) and gate (b) measure different things

A disparity error `Δd` (1/4-res px) becomes a depth error `ΔZ = 4·Δd·Z²/(f·B)`. So the two gates trade off like this:

| depth Z | ΔZ at the EPE gate (0.35 px) | Δd needed for ΔZ ≤ 4.5 cm |
|---|---|---|
| 0.5 m | 2.3 cm | 0.70 px |
| 1.0 m | 9.1 cm | 0.17 px |
| 1.5 m | 20.4 cm | 0.08 px |
| 2.0 m | 36.2 cm | 0.04 px |

The two gates agree only at Z ≈ 0.7 m. Closer than that, (b) is the stricter one. Farther away, (a) is stricter: 2× at
1 m, 4.5× at 1.5 m, 8× at 2 m. So which gate binds depends on the scene mix, not on the network. In our test set 69%
of the foreground is closer than 0.7 m, and `fixed` passed (a) with 2.5 cm. On data with more foreground at 1–2 m, a
network that just meets (b) would fail (a).

The spec's resolution figures ("sub-cm at 0.24–0.40 m, 1–9 cm/px at 0.4–1.2 m") are per *full-resolution* pixel.
Matching happens at 1/4 resolution, where one disparity step is 4× coarser, so they have to come from sub-pixel
interpolation.

Proposed gate: keep EPE ≤ 0.35 px and replace (a) with a per-band MAE that is consistent with it and with what the
controller needs (the robot moves ≤ 0.15 m per step):
- ≤ 2 cm for 0.24–0.6 m;
- ≤ 6 cm for 0.6–1.2 m;
- ≤ 20 cm for 1.2–2 m.

`fixed` meets it with 1.0, 2.9 and 8.6 cm.

### 3.3 Up to half of a close-range image has no match, and a 1×1 refinement cannot fill it

The left camera sees `f·B/Z` full-resolution columns at its left edge that the right camera does not:
- 64 px, half the image, at Z_min = 0.24 m;
- 31 px, a quarter, at 0.5 m;
- 15 px at 1 m.

For those pixels the correlation volume holds no correct match. In our test set they are 24% of all valid pixels,
because close walls are common, and they carry most of the error:

| test pixels (share of valid pixels) | `spec` | `linear` | `fixed` |
|---|---|---|---|
| all (100%) | 0.94 px / 24.7 cm | 0.69 px / 17.9 cm | 0.21 px / 9.0 cm |
| matchable (76%) | 0.51 px / 25.9 cm | 0.30 px / 17.8 cm | 0.13 px / 10.4 cm |
| left strip, no match (24%) | **2.30 px** / 20.8 cm | **1.97 px** / 18.3 cm | 0.46 px / 4.4 cm |
| matchable, 0.24–0.6 m (36%) | 0.62 px / 3.0 cm | 0.35 px / 1.6 cm | 0.14 px / 0.6 cm |
| matchable, 0.6–1.2 m (17%) | 0.49 px / 9.8 cm | 0.28 px / 6.0 cm | 0.12 px / 2.4 cm |
| matchable, 1.2–2 m (11%) | 0.38 px / 24.6 cm | 0.23 px / 16.1 cm | 0.13 px / 8.0 cm |
| matchable, 2–10 m (12%) | 0.36 px / 118 cm | 0.22 px / 84 cm | 0.13 px / 53 cm |

*EPE in 1/4-resolution px / depth MAE. "Left strip": the pixel's match lies left of the right image (x < d). The
depth bands count matchable pixels only.*

The spec knows about these pixels: its main loss trains the refinement on visible and "left-occluded" pixels alike.
But the refinement sees one pixel's 18 numbers (17 correlation bins and D̂) and nothing of its neighbours, so on these
pixels it can only output a prior. It cannot extend a wall from the matched part of the image, as the spec expects it
to ("interpolate cleanly across occlusions").

The `fixed` refinement is four 3×3 convolutions that together see a 17×17 neighbourhood, about half the image width,
plus 16 channels of left-image features. It cuts the left-strip error from 1.97 to 0.46 px (`linear` → `fixed`), and
the matchable error from 0.30 to 0.13 px. It costs 27k parameters and 1.2 ms in FP32 on the GTX 1660 Ti, which stays
inside the 2.5 ms budget.

### 3.4 ReLU on the last feature layer, before L2 normalisation

After a ReLU every feature component is ≥ 0, so every cosine similarity lies in [0, 1] instead of [−1, 1]. A wrong
disparity can no longer score far below the right one, which flattens the softmax over disparities. The soft-argmax D̂,
which the 0.4 anchor term trains, ends at 2.22 px EPE in the `spec` run against 1.86 px in `linear`. A vector whose
components are all near zero also gets its gradient multiplied by 1/‖f‖ in the normalisation (3.1). Fully zeroed
vectors (‖f‖ < 10⁻³) peaked at 1.3% of pixels in epoch 2 and stayed at 0.02% or less from epoch 6 on, so the ReLU costs
accuracy rather than killing features.

Removing the ReLU (`spec` → `linear`) cut the EPE from 0.94 to 0.69 px. Most of the gain is on matchable pixels
(0.51 → 0.30 px), and the gradient spike is gone. On its own it does not reach the gate, because the left strip stays
at 2.0 px.

### 3.5 The NaN trap

Gazebo depth cameras return `+inf` where nothing is hit, which is the sky above 1 m walls. With linear interpolation
the 25th percentile of 16 values mixes the 4th and 5th smallest, so any block with at least 12 `inf` pixels gives NaN.
`clip` passes NaN through:

```
np.percentile / torch.quantile (q = 0.25):
  [inf] * 16                   -> nan
  [0.5, 0.6, 0.7] + [inf] * 13 -> nan
  [0.5 .. 0.8] + [inf] * 12    -> nan
  loss masked by multiplication: nan      loss masked by indexing: finite
```

Replace non-finite depth before pooling (`+inf` → 10 m, `−inf` → 0.1 m), compute `M_v` from the pooled values, and
apply every mask by indexing. Our synthetic data uses exactly this. If the stereo training ever printed `nan`, this is
the first thing to check.

## 4. Checked, and not a problem

- **LayerNorm directly after the 6→64 action projection, and GroupNorm in the first conv of the visual and polar
  encoders.** I suspected both of hiding magnitudes the controller needs: speed, and absolute distance to a wall.
  Measured over 20 random initialisations (`tools/stereo_check/norm_invariance.py`), they do not. The biases carry the
  magnitude, and removing the norms changes nothing:

  | 1 − cosine between the two embeddings | spec | first norm removed |
  |---|---|---|
  | action scaled 0.3× (same direction) | 0.132 | 0.141 |
  | action of a different direction | 0.524 | 0.566 |
  | uniform wall at 0.3 m vs 3 m (visual) | 0.249 | 0.221 |
  | corridor scan, width ×1 vs ×3 (polar) | 0.064 | 0.054 |

- **BF16 autocast.** Autocast keeps softmax, the norms, softplus and the losses in FP32, so it is not a likely
  divergence source. One precaution: the critic's last Linear still returns `Q` in BF16, which resolves only about
  0.4% of the value, and the TD error is a small difference of such values. Run the Q heads and the TD target in FP32.
- **Parameter counts, shapes, focal length, `f·B`, `Z_min`.** All correct.

## 5. Smaller points

- The goal's distance reaches the network only as the width of the goal Gaussian, σ_g = clip(4‖g‖, 2, 64) bins, which
  saturates below 0.5 m and above 16 m. Adding `log(1 + ‖g‖)` to the dynamics vector costs nothing and helps the
  critic predict when the +12 arrives.
- Four steps of truncated BPTT (1.2 s) cannot teach "multi-second dead-end memory"; only the auxiliary heads reach
  further. If dead-end memory matters, use longer training sequences or explicit memory features (visit counts).
- Masking teacher rows out of the critic throws away valid off-policy data. It is a trade-off, not a bug, but it makes
  the warm-up of 2.3 necessary.
- The Stage 2 gate "ΔA(no depth) > 3× ΔA(no LiDAR)" forces reliance on the weaker sensor (60° FOV against 360°).
  Treat it as a diagnostic, not a gate.

## 6. Changes, in order

Before any RL run:
1. Make the critic's memory consistent: fix A or fix B (2.1).
2. Detach `h` at the critic input in the actor loss (2.2).
3. Add a critic-only warm-up before the first actor update of Stage 1 (2.3).

For Stage 0:
4. Sanitise the stereo ground truth and mask by indexing (3.5).
5. Remove the ReLU on the last feature layer and use the 3×3 residual refinement (3.3, 3.4). It is
   `Variant("fixed")` in `tools/stereo_check/stage0_check.py`.
6. Clip the gradient norm (3.1).
7. Use the per-band gate of 3.2 instead of gate (a).

Cheap improvements:
8. Add a separate `terminal` flag and bootstrap through time-outs (2.4).
9. Add the goal distance to the dynamics vector (5).
10. Run the Q heads and the TD target in FP32 (4).

## 7. Reproduce

```bash
source environment/activate_rl.sh
python3 tools/stereo_check/synth_stereo.py --selftest                  # right image = left shifted by f*B/Z
python3 tools/stereo_check/synth_stereo.py --out /tmp/stereo_synth     # 24k pairs, ~2.5 min on 10 cores
python3 tools/stereo_check/stage0_check.py --variant spec              # 16-21 min each on a GTX 1660 Ti
python3 tools/stereo_check/stage0_check.py --variant linear
python3 tools/stereo_check/stage0_check.py --variant fixed
python3 tools/stereo_check/results_table.py /tmp/stereo_synth          # the table in section 3
python3 tools/stereo_check/eval_breakdown.py --data /tmp/stereo_synth  # the table in section 3.3
python3 tools/stereo_check/norm_invariance.py                          # section 4
```

The runs behind this review are in `review_results/`:
- `result_<variant>.json`: per-epoch history and test metrics;
- `train_<variant>.txt`: training log;
- `model_<variant>.pt`: trained weights of `Variant("<variant>")` in `stage0_check.py`.
