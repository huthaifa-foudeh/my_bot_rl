# 5-Phase Curriculum Training Report: Episode 0 → Episode 893 & Flagship (Ep 860) Validation

**Architecture:** 88-Token Multimodal Transformer (`64` Exponential Depth + `8` LADAR + `8` Goal Gaussian + `8` Tilt IMU) + 3-Head 48-D Decomposed Twin Critic TD3 (`my_bot_rl`)  
**Scope:** Full training lineage from the fresh Episode 0 random-weight initialization (`2026-11-21 08:25 +03`) through Episode 893 (`105,596` gradient updates), including all preserved reverted branches and the 25-run real-time **Flagship (Episode 860)** validation benchmark (`2026-11-22`).

---

## 1. Executive Summary

Starting from freshly randomized weights at **Episode 0**, the policy progressed through **all five automatic terrain curriculum phases**—from gentle `0.62 m`-half-width simple arches (Phase 1) to tight `0.46 m`-half-width (`0.92 m` total) braided $2\pi/3\pi$ S-curves with cross-links, a mid-arena ring, and `0.42 m` bumps (Phase 5)—with **Teacher supervision permanently disabled after Phase 2** (`dagger_weight = 0.0` throughout Phases 3–5).

| Milestone | Episode | Gradient Updates | Promotion / Eval Metric | Saved Checkpoint |
|---|---:|---:|---|---|
| **Scratch Reset (Episode 0)** | `0` | `0` | `12` warmup eps, BC loss `0.213 → 0.067` | — |
| **Phase 1 → Phase 2** | `348` | `53,948` | **`SR25 = 80.0%`** (`20/25`, `4.9%` rollovers) | [phase1_passed_80pct.pt](file://checkpoints/phase1_passed_80pct.pt) |
| **Phase 2 → Phase 3** | `503` *(490*)* | `68,448` | **`SR25 = 80.0%`** (`0/30` rollovers post-governor) | [phase2_passed_80pct.pt](file://checkpoints/phase2_passed_80pct.pt) |
| **Phase 3 → Phase 4** | `630` | `80,440` | **`SR25 = 80.0%`** (`19/20` streak, `0` rollovers, Pure RL) | [phase3_passed_80pct.pt](file://checkpoints/phase3_passed_80pct.pt) |
| **Phase 4 → Phase 5** | `798` | `96,498` | **`SR25 = 80.0%`** (`12/13` finish, `0` rollovers, Pure RL) | [phase4_passed_80pct.pt](file://checkpoints/phase4_passed_80pct.pt) |
| **Flagship Model Selected** | **`860`** | **`102,444`** | **`88.0%` (`22/25`) real-time unseen eval, `0/25` rollovers** | [flagship_actor.pt](file://checkpoints/flagship_actor.pt) |
| **Training Paused** | `893` | `105,596` | `52.6%` overall Phase 5 (`64%` peak SR25 at Ep 873) | [best_actor.pt](file://checkpoints/best_actor.pt) |

> [!NOTE]
> *Phase 2 → 3 numbering note:* After deploying the Control-Layer Governor at Ep 455, Phase 2 reached `SR25 = 80.0%` (`0/30` rollovers) at Ep 503 and saved `phase2_passed_80pct.pt`. Following a manual check of Ep 490 in Phase 3, `training_report.json` recorded Phase 3 from Ep 491 onward (`Ep 491–630`, `140` eps) while keeping the official Phase 2 promotion milestone at Ep 503.

---

## 2. Full Curriculum Trajectory & Phase Transitions (Episode 1 → 893)

![Full Curriculum Training Trajectory Since Episode 0 Reset](figures/fig1_curriculum_learning_curve.png)

### Phase-by-Phase Training Metrics (`training_report.json`)

| Phase | Terrain Geometry (`half_w × half_h`, `floor_max`) | Episodes | Total Eps | Wins (%) | Rollovers (%) | Timeouts (%) | Avg Win Time | Avg Return | Peak `SR25` | Peak `SR10` | Teacher |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Phase 1** | `0.62 × 0.36 m`, 2 simple arches, `0.16 m` | `1–348` | `348` | `103` (`29.6%`) | `17` (`4.9%`) | `228` (`65.5%`) | `24.9s` | `+2.76` | **`80.0%`** | `90.0%` | Annealed ON |
| **Phase 2** | `0.57 × 0.35 m`, wavy arches, `0.22 m` | `349–490`* | `142` | `76` (`53.5%`) | `11` (`7.7%`) | `55` (`38.7%`) | `23.3s` | `+5.22` | `68.0%` (`80.0%` at 503) | `100.0%` | Floor `0.02` |
| **Phase 3** | `0.53 × 0.34 m`, S-curve + arch + link, `0.28 m` | `491–630` | `140` | `83` (`59.3%`) | `13` (`9.3%`) | `44` (`31.4%`) | `24.0s` | `+7.26` | **`80.0%`** | `100.0%` | **OFF (`0.0`)** |
| **Phase 4** | `0.49 × 0.33 m`, 2 braided S-curves + links, `0.35 m` | `631–798` | `168` | `97` (`57.7%`) | `12` (`7.1%`) | `59` (`35.1%`) | `27.9s` | `+6.56` | **`80.0%`** | `100.0%` | **OFF (`0.0`)** |
| **Phase 5** | `0.46 × 0.32 m`, $2\pi/3\pi$ braided + ring, `0.42 m` | `799–893` | `95` | `50` (`52.6%`) | **`2` (`2.1%`)** | `43` (`45.3%`) | `28.5s` | `+5.80` | `64.0%` | `100.0%` | **OFF (`0.0`)** |
| **Total** | High-res `211 × 127 × 33` (~`225k` tris) | **`1–893`** | **`893`** | **`409` (`45.8%`)** | **`55` (`6.2%`)** | **`429` (`48.0%`)** | **`25.7s`** | **`+5.05`** | — | — | — |

### Behavioral Shift Across Phase Transitions
1. **Phase 1 (`Ep 1–348`):** Slow initial ramp (`0%` until Ep 55, climbing steadily `20% → 45% → 80%`) as the 88-token Transformer learned basic depth/LADAR obstacle avoidance from scratch on gentle `0.62 m` arches.
2. **Phase 1 → 2 (`Ep 348`):** Immediate difficulty shock (`SR25` dipped from `80% → 40%`), compounded by CPU/swap thrashing before being stabilized by 2-GPU-worker architecture (`Ep 350`) and the Control-Layer Governor (`Ep 455`).
3. **Phase 2 → 3 (`Ep 490/503`):** First **100% Pure RL** phase (Teacher permanently OFF). S-curves and cross-links initially held `SR25` around `45–64%` until the **Pre-`tanh` Saturation Guard (`Ep 564`)** eliminated pure-RL collapse and **20% LADAR Dropout (`Ep 610`)** triggered an immediate `19/20` (`95%`) sprint through Phase 3 in 7.5 minutes.
4. **Phase 3 → 4 (`Ep 630`):** Opened at `30.0%` (`Ep 631–660`), climbed monotonically (`56.7% → 53.3% → 66.7% → 66.7%`), and closed on a `12/13` (`92.3%`, `0` rollovers) streak to pass Phase 4 at Ep 798 (`AvgDone = 25.0s`).
5. **Phase 4 → 5 (`Ep 798`):** Strongest opening of any hard phase—`60.0%` (`Ep 799–823`), `56.0%` (`Ep 824–848`), peaking at **`64.0%` (`Ep 849–873`)** with only **`2/95` (`2.1%`) rollovers**. After Ep 873, over-cautious forward/reverse hesitation at tight `0.46 m` tunnel mouths (`dist = 6.21–6.55 m`) caused a timeout dip (`25.0%` in `Ep 874–893`, still `0%` rollovers), motivating designation of **Episode 860** as the flagship checkpoint.

---

## 3. Engineering Decisions: What Worked vs. What Failed

![Controlled Decision Analysis: Worked vs Failed](figures/fig2_decisions_ab_comparison.png)

### Decisions That WORKED (Kept in Final System)

| ID | Episode | Decision / Change | Measured Behavioral & Metric Impact |
|---|---|---|---|
| **D1** | `Ep 1` | **5-Phase Automatic Curriculum + High-Res `211×127×33` Meshes + Uniform Front-90° `2.5×` Proximity (`α=14.0`) + Teacher Contact Fix (`r >= 0.05`) + `rl_loss` Normalization (`-0.35 * Q / clamp(\|Q\|, 2, 5)`)** | Replaced an unlearnable Phase-5-from-scratch setup and broken `α=8.0` wall bleed (`Q_prox = -7.56`, `0%` SR). Enabled smooth progression from `0% → 80%` on Phase 1 (`Ep 348`). |
| **D2** | `Ep 350` | **Zero-Swap 2-GPU-Worker Architecture (`cuda` BF16 AMP, `OMP_NUM_THREADS=1`, `pool_size=4`, `burst_steps<=96`) + Full Persistent Pause/Resume (`replay_buffer/` `.npy`, optimizers, 10-ep `recent_ring/`)** | Eliminated `495%` CPU saturation and `1.9 GiB` NVMe swap thrashing. Lifted simulation speed to `5–6×` real time, eliminated pause/resume warmups, and recovered Phase 2 from **`36.8%` (`13` rollovers)** in `backup_ep437_degraded` to **`50.6%` (`7` rollovers)** over the exact same `Ep 351–437` window. |
| **D3** | `Ep 455` | **Control-Layer Deliberate-Driving Governor (`MAX_VELOCITY: 0.62 → 0.48 m/s`, slew cap `\|\Delta m\| \le 0.35`, `\|\Delta \delta\| \le 0.25`, tilt speed scaling `clip(1-\theta, 0.50, 1.0)`, `max_steps = 140 / 42.0s`)** | Solved rollover instability *without disturbing the TD3 Critic*. Immediately opened `3/3` wins (`100%`), drove rollovers down to **`0/30` (`0%`)** through Phase 2 graduation (`Ep 503`, 18 min), and kept Phase 5 rollovers at **`2.1%`** (`0/25` in real-time eval). |
| **D4** | `Ep 564` | **Pre-`tanh` Saturation Guard (`0.02 * mean(ReLU(\|z\| - 2.0)^2)` on `ActorMLPHead.last_pre_tanh`)** | Directly fixed the true root cause of Pure-RL constant-action collapse (`\|z\|` drifting to `47.9` where `tanh'(z) = 0`). Verified across **329+ consecutive Pure-RL episodes (`Ep 564–893`, `>30,000` gradient updates)** with **zero collapses** and bounded saturation (`46–52%`). |
| **D5** | `Ep 610` | **Option 3: 20% LADAR Modality Dropout during Step-3 Actor Updates (`lidar_dropout_prob = 0.20`, full sensors retained for Critic & targets)** | **Exact A/B win (`Ep 611–630`):** jumped from **`15/20` (`75%`, `2` rollovers, `SR25=64%`)** without dropout to **`19/20` (`95%`, `0` rollovers, 18-win streak, `SR25=80%` → Phase 4 promotion in 7.5 min)**. Raised Layer-2 Visual attention from **`23.2% → 31.6%`**, doubled Tilt attention (`3.0% → 7.6%`), and lifted causal depth reliance `ΔA(no Depth)` to **`0.462`** at Flagship Ep 860. |

---

### Decisions That FAILED & Were Reverted (Lessons Learned)

| ID | Episode | Attempted Change | Observed Failure Mode | Root Cause & Action Taken |
|---|---|---|---|---|
| **F1** | `Ep 351–437` | **3 CPU Workers (`495%` CPU) → Naive Move of 3 Workers to CUDA (`+2.15 GiB` host RAM) + `w0` Holding 12 Meshes** | `SR` degraded to **`36.8%`** (`32/87`) with `13` rollovers (`14.9%`) and severe simulation stutter. | Overflowed `14 GiB` RAM into **`1.9 GiB` NVMe swap**, causing physics/control frame jitter. **Fixed via D2** (2 GPU workers, `pool_size=4`, rolled back to Ep 350). |
| **F2** | `Ep 430→434` | **Stacked RL Deliberate-Driving Tweaks (`γ=0.992`, `w_tilt=0.65`, `λ_pred=0.09`, `λ_smooth=0.08`, `λ_lat=0.25`)** | **Total policy collapse in 4 episodes** (`0%` SR, `L_pred → 0.012`, constant saturated action). | Over-weighting smoothness/lookahead regularizers relative to `Q_comb` made constant-action output a trivial local minimum (`L_smooth = L_pred = 0`). **Reverted to Ep 430.** |
| **F3** | `Ep 455→459` | **60% Cut to Dense Goal Gaussian Shaping (`25.0 → 10.0`)** | **Constant-action collapse at Ep 459** (`L_pred = 0.0000`, `L_sm = 0.0000`, `L_BC = 1.47`, rolling over in `8–10` steps). | Dropping `Q_goal` from `+2.67 → +1.0` pushed scalarized `Q_comb → 0`, removing RL gradient signal against regularizers. **Reverted to Ep 455.** |
| **F4** | `Ep 455→470` | **Pure Sparse `+12.0` Goal-Only Reward on Pre-Trained Shaped Critic** | **`8/15` (`53.3%`) rollovers** (`26.7%` SR). | `Q_goal` collapsed `+3.07 → +0.81` under sparse credit assignment while stale Critic heads held `Q_tilt = -2.9` / `Q_prox = -1.7`, yielding `Q_comb < 0`. **Reverted to Ep 455 → solved cleanly via Control-Layer Governor (D3).** |
| **F5** | `Ep 565→574` | **Unguarded Pure RL in Phase 3 (`dagger_weight = 0.0`, no pre-`tanh` regularization)** | Sudden collapse around Ep 568–574 (`10%` SR, `L_pred = 0.0000`, Actor permanently locked at `(-1.000, +0.620)`). | Unnormalized Transformer state `s_t` drifted (`absmax = 72.8`, `+14.9` DC shift), driving pre-`tanh` logits from `\|z\| = 13.4 → 47.9` where `tanh'(z) = 0` killed all RL gradients. **Rolled back to Ep 564 → solved permanently via D4.** |

> [!IMPORTANT]
> **Key Architectural Principle Discovered:** In 3-Head Decomposed TD3, **never destabilize a calibrated Critic's reward balance (`Q_comb > 0`) to alter driving style**. Kinematic smoothness and rollover prevention belong in the **control layer** (D3), gradient health belongs on **pre-`tanh` logits** (D4), and modality balance belongs in **structured input dropout** (D5).

---

## 4. Multimodal Attention Evolution, Causal Reliance & Saturation Health

To avoid apples-to-oranges comparisons across changing terrains, all **10 key checkpoints** spanning `Ep 348 → Ep 893` were probed on the **exact same 256-sample `uint8` replay batch** (measuring Layer-2 `mha2` attention share, true causal ablation sensitivity `ΔA = mean|a_full - a_ablated|`, pre-`tanh` saturation `|z| > 2`, and reverse-motor rate):

![Multimodal Attention Evolution, Causal Reliance & Saturation Health](figures/fig3_attention_and_modality_reliance.png)

| Checkpoint | Updates | Visual % | LADAR % | Goal % | Tilt % | `ΔA(no Depth)` | `ΔA(no LADAR)` | `\|z\| > 2` | `\|z\|max` | Reverse % | `Steer σ` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `P1 Pass (Ep 348)` | `53,948` | `33.1%` | `36.0%` | `26.7%` | `4.2%` | `0.526` | `0.216` | `7.6%` | `9.45` | `6.6%` | `0.430` |
| `Degraded P2 (Ep 437*)` | `67,614` | `31.0%` | `37.7%` | `26.9%` | `4.4%` | `0.518` | `0.248` | `12.7%` | `13.27` | `11.7%` | `0.463` |
| `Pre-Delib P2 (Ep 455)` | `64,128` | `25.2%` | `40.4%` | `31.1%` | `3.3%` | `0.263` | `0.129` | `44.1%` | `15.23` | `3.9%` | `0.505` |
| `P2 Pass (Ep 503)` | `68,448` | `28.9%` | `34.6%` | `32.4%` | `4.1%` | `0.238` | `0.118` | `55.4%` | `15.88` | `3.1%` | `0.553` |
| `Pre-LDrop P3 (Ep 630*)` | `80,494` | `23.2%` | `42.1%` | `31.7%` | `3.0%` | `0.356` | `0.236` | `53.3%` | `18.58` | `3.9%` | `0.553` |
| `P3 Pass + LDrop (Ep 630)` | `80,440` | `23.0%` | `43.4%` | `29.3%` | `4.4%` | `0.284` | `0.084` | `48.6%` | `15.94` | `5.9%` | `0.536` |
| `P4 Pass (Ep 798)` | `96,498` | `29.9%` | `33.0%` | `30.8%` | `6.3%` | `0.359` | `0.063` | `51.3%` | `17.85` | `7.4%` | `0.554` |
| **`Flagship (Ep 860)`** | **`102,444`** | **`29.5%`** | **`34.3%`** | **`29.4%`** | **`6.9%`** | **`0.462`** | **`0.079`** | **`46.3%`** | **`20.38`** | **`14.8%`** | **`0.546`** |
| `P5 Peak (Ep 870)` | `103,388` | `28.9%` | `33.1%` | `31.0%` | `7.0%` | `0.400` | `0.075` | `50.9%` | `18.71` | `16.4%` | `0.561` |
| `Latest P5 (Ep 893)` | `105,596` | **`31.6%`** | **`29.4%`** | `31.4%` | **`7.6%`** | `0.389` | `0.059` | `52.1%` | `19.96` | `16.0%` | `0.552` |

### Key Mechanistic Insights
- **Genuine Causal Vision Shift:** Without LADAR dropout, Phase 3 relied heavily on LADAR (`L = 42.1%`, `ΔA(no LADAR) = 0.236`). After activating 20% LADAR dropout at Ep 610, **Visual attention climbed from `23.2% → 31.6%` (surpassing LADAR's `29.4%`)**, **Tilt attention more than doubled (`3.0% → 7.6%`)**, and **Flagship Ep 860** achieved the highest pure-RL depth-camera causal reliance (**`ΔA(no Depth) = 0.462`** vs `ΔA(no LADAR) = 0.079`—a `5.8:1` depth-to-LADAR sensitivity ratio!).
- **Why Ep 860 Outperforms Ep 893:** Ep 860 combines the **lowest pre-`tanh` saturation (`46.3%`)** and **highest causal depth reliance (`0.462`)** of any Phase 3–5 checkpoint, right before Phase 5's `0.46 m` tunnel-mouth penalties pushed reverse-motor frequency up to `16.0–16.4%` (`Ep 874–893`).

---

## 5. Flagship (Episode 860) Real-Time Validation Across All 5 Phases

On `2026-11-22`, [flagship_actor.pt](file://checkpoints/flagship_actor.pt) was evaluated deterministically (`eval()`, zero exploration noise) on **25 brand-new unseen high-res Perlin terrains** (`5` per phase) at **`0.99×` true real time** (`terrain_base.sdf`, `13.4 min` total, watched live on Gazebo 3D, Depth Camera Viewer, and Sensor Monitor Tool).

![Flagship Ep 860 Real-Time 5-Phase Validation](figures/fig4_flagship_realtime_benchmark.png)

| Phase | Real-Time Eval SR | Training Phase Avg SR | Rollovers | Timeouts | Avg Win Time | Avg Max Tilt | Avg Reverse % | Mean Attn (`V / L / G / T`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Phase 1/5** | **`100%` (`5/5`)** | `29.6%` | `0` | `0` | `21.2s` | `9.9°` | `0.8%` | `29.7 / 33.5 / 31.9 / 4.9%` |
| **Phase 2/5** | **`100%` (`5/5`)** | `53.5%` | `0` | `0` | `25.5s` | `21.4°` | `5.5%` | `29.4 / 33.1 / 31.4 / 6.2%` |
| **Phase 3/5** | **`80%` (`4/5`)** | `59.3%` | `0` | `1` | `27.4s` | `15.9°` | `9.0%` | `28.0 / 36.0 / 29.4 / 6.6%` |
| **Phase 4/5** | **`80%` (`4/5`)** | `57.7%` | `0` | `1` | `24.9s` | `16.8°` | `8.7%` | `29.2 / 33.7 / 31.4 / 5.8%` |
| **Phase 5/5** | **`80%` (`4/5`)** | `52.6%` | `0` | `1` | **`23.2s`** | `19.6°` | `4.0%` | `27.2 / 34.1 / 31.2 / 7.5%` |
| **Overall** | **`88.0%` (`22/25`)** | `45.8%` | **`0` (`0.0%`)** | `3` (`12.0%`) | **`24.3s`** | `16.7°` | `5.6%` | **`28.7 / 34.1 / 31.0 / 6.2%`** |

### Validation Highlights
- **Every Phase Cleared `≥ 80%` With Zero Rollovers (`0/25`):** Even on slopes up to `28.1°` (Run `#09`), the Control-Layer Governor + Tilt IMU tokens (which scaled organically from `4.9%` in Phase 1 → `7.5%` in Phase 5) prevented every rollover.
- **Clean, Confident Phase 5 Execution:** All 4 Phase 5 wins (`#22–#25`) finished in **`21.6–25.2s`** with **`0.0%` reversing**—proving the policy cleanly threads `0.46 m` braided S-curves in a single deliberate pass when exploration noise is removed.
- **Only Remaining Failure Mode:** All 3 timeouts (`#12` P3 `d=5.37m`, `#20` P4 `d=4.58m`, `#21` P5 `d=2.76m`) were non-catastrophic forward/reverse hesitation loops (`20–34%` reverse rate) at tight rock pinches.

---

## 6. Preserved Artifacts & Source Data
- **Flagship Model (Default for all future evals):** [flagship_actor.pt](file://checkpoints/flagship_actor.pt) & [flagship_metadata.json](file://checkpoints/flagship_metadata.json)
- **Full Training Data:** [training_report.json](file://checkpoints/training_report.json) (`Ep 1–893`), [backup_ep437_degraded](file://checkpoints/backup_ep437_degraded/training_report.json), [backup_ep630_pre_lidardrop](file://checkpoints/backup_ep630_pre_lidardrop/training_report.json)
- **Real-Time Benchmark Data:** [flagship_eval_5phases_report.json](file:///tmp/flagship_eval_5phases_report.json) & [flagship_eval_5phases.log](file:///tmp/flagship_eval_5phases.log)
- **Portable Workspace Copy:** [training_report_ep0_to_ep893.md](file://docs/reports/training_report_ep0_to_ep893/training_report_ep0_to_ep893.md)
