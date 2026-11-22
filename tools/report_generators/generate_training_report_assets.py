#!/usr/bin/env python3
"""
Generate publication-quality figures and exact statistics for the Episode 0 -> 893
5-Phase Curriculum Training Report + Flagship Episode 860 Real-Time Benchmark.
"""

import json
import os
import shutil
import statistics as st
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from my_bot_rl.paths import CKPT_DIR

ART_DIR = os.environ.get("REPORT_EXTRA_FIG_DIR", "/tmp/my_bot_rl_report_figures")
WS_DIR = os.path.join(os.environ.get("MY_BOT_RL_ROOT", "."), "docs", "reports", "v1_ep0_to_ep893", "figures")
os.makedirs(ART_DIR, exist_ok=True)
os.makedirs(WS_DIR, exist_ok=True)

CKPT_BASE = CKPT_DIR

with open(f"{CKPT_BASE}/training_report.json") as f:
    main_rep = json.load(f)
with open(f"{CKPT_BASE}/backup_ep437_degraded/training_report.json") as f:
    deg_rep = json.load(f)
with open(f"{CKPT_BASE}/backup_ep630_pre_lidardrop/training_report.json") as f:
    preld_rep = json.load(f)
with open("/tmp/ckpt_probe_summary.json") as f:
    probe_data = json.load(f)
with open("/tmp/flagship_eval_5phases_report.json") as f:
    eval_rep = json.load(f)

eps = main_rep["td3_episodes"]
deg_eps = deg_rep["td3_episodes"]
preld_eps = preld_rep["td3_episodes"]

plt.rcParams.update({
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#fafbfc",
    "axes.edgecolor": "#cbd5e1",
    "axes.grid": True,
    "grid.color": "#e2e8f0",
    "grid.linewidth": 0.7,
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "legend.framealpha": 0.94,
    "legend.edgecolor": "#cbd5e1",
})


def rolling_rates(ep_list, window=25):
    xs, win_r, roll_r, to_r, ret_r, wint_r = [], [], [], [], [], []
    for i in range(len(ep_list)):
        lo = max(0, i - window + 1)
        sub = ep_list[lo : i + 1]
        n = len(sub)
        xs.append(ep_list[i]["ep"])
        win_r.append(100.0 * sum(1 for e in sub if e["reason"] == "goal_reached") / n)
        roll_r.append(100.0 * sum(1 for e in sub if e["reason"] == "rollover") / n)
        to_r.append(100.0 * sum(1 for e in sub if e["reason"] == "timeout") / n)
        ret_r.append(st.mean(e["return"] for e in sub))
        wins = [e["sim_time_s"] for e in sub if e["reason"] == "goal_reached"]
        wint_r.append(st.mean(wins) if wins else np.nan)
    return (
        np.array(xs),
        np.array(win_r),
        np.array(roll_r),
        np.array(to_r),
        np.array(ret_r),
        np.array(wint_r),
    )


def save_both(fig, fname):
    p1 = os.path.join(ART_DIR, fname)
    p2 = os.path.join(WS_DIR, fname)
    fig.savefig(p1, dpi=200, bbox_inches="tight")
    shutil.copy2(p1, p2)
    plt.close(fig)
    print(f"Saved {fname}")


# Print exact summary stats for report tables
print("=== EXACT PHASE METRICS (MAIN LINEAGE Ep 1..893) ===")
# Note: Official phase_transitions are P1->2 at 348, P2->3 at 503 (ep 491-503 were early P3 after 490 load), P3->4 at 630, P4->5 at 798
for p in range(1, 6):
    sub = [e for e in eps if e["phase"] == p]
    n = len(sub)
    w = [e for e in sub if e["reason"] == "goal_reached"]
    r = [e for e in sub if e["reason"] == "rollover"]
    t = [e for e in sub if e["reason"] == "timeout"]
    wint = st.mean(e["sim_time_s"] for e in w) if w else 0
    avg_ret = st.mean(e["return"] for e in sub)
    pk25 = max((e["sr25_pct"] for e in sub if e["ep"] >= sub[0]["ep"] + 24), default=0.0)
    pk10 = max(e["sr10_pct"] for e in sub)
    print(
        f"Phase {p}: Ep {sub[0]['ep']}..{sub[-1]['ep']} (n={n}) | "
        f"Win={len(w)} ({len(w)/n*100:.1f}%) | Roll={len(r)} ({len(r)/n*100:.1f}%) | "
        f"TO={len(t)} ({len(t)/n*100:.1f}%) | WinT={wint:.1f}s | Ret={avg_ret:+.2f} | "
        f"PeakSR25={pk25:.1f}% | PeakSR10={pk10:.1f}%"
    )

# Pre/post Ep 455 governor stats in Phase 2
p2_pre = [e for e in eps if 349 <= e["ep"] <= 455]
p2_post = [e for e in eps if 456 <= e["ep"] <= 490]
print(
    f"P2 Pre-Governor (349-455, n={len(p2_pre)}): Win={sum(e['reason']=='goal_reached' for e in p2_pre)} "
    f"({100*sum(e['reason']=='goal_reached' for e in p2_pre)/len(p2_pre):.1f}%) "
    f"Roll={sum(e['reason']=='rollover' for e in p2_pre)} ({100*sum(e['reason']=='rollover' for e in p2_pre)/len(p2_pre):.1f}%)"
)
print(
    f"P2 Post-Governor (456-490, n={len(p2_post)}): Win={sum(e['reason']=='goal_reached' for e in p2_post)} "
    f"({100*sum(e['reason']=='goal_reached' for e in p2_post)/len(p2_post):.1f}%) "
    f"Roll={sum(e['reason']=='rollover' for e in p2_post)} ({100*sum(e['reason']=='rollover' for e in p2_post)/len(p2_post):.1f}%)"
)

# ==============================================================================
# FIGURE 1: Complete Ep 0 -> 893 Learning Curve, Phase Transitions & Decisions
# ==============================================================================
xs, win_r, roll_r, to_r, ret_r, wint_r = rolling_rates(eps, window=25)
d_xs, d_win, d_roll, d_to, _, _ = rolling_rates(deg_eps, window=25)
p_xs, p_win, p_roll, p_to, _, _ = rolling_rates(preld_eps, window=25)

phase_spans = [
    (1, 348, "Phase 1\n(0.62m arches)", "#dbeafe"),
    (348, 490, "Phase 2\n(0.57m wavy)", "#dcfce7"),
    (490, 630, "Phase 3\n(0.53m S+link)", "#fef3c7"),
    (630, 798, "Phase 4\n(0.49m braided)", "#ffedd5"),
    (798, 893, "Phase 5\n(0.46m + ring)", "#fce7f3"),
]

fig, (ax1, ax2) = plt.subplots(
    2, 1, figsize=(15.5, 9.2), sharex=True, gridspec_kw={"height_ratios": [1.55, 1.0], "hspace": 0.12}
)

for ax in (ax1, ax2):
    for x0, x1, lbl, col in phase_spans:
        ax.axvspan(x0, x1, color=col, alpha=0.42, zorder=0)
    for tx, tlbl in [(348, "P1→P2\nEp 348"), (490, "P2→P3*\nEp 490/503"), (630, "P3→P4\nEp 630"), (798, "P4→P5\nEp 798")]:
        ax.axvline(tx, color="#334155", linestyle="--", linewidth=1.35, alpha=0.85, zorder=2)

# Top panel: Rolling SR25 + Alternative/Failed Branches
ax1.axhline(80.0, color="#059669", linestyle=":", linewidth=1.3, alpha=0.85, label="Promotion Threshold (80% SR25)")
ax1.plot(xs, win_r, color="#1d4ed8", linewidth=2.3, label="Main Lineage Rolling 25-Ep Win Rate (%)", zorder=4)

# Overlay preserved reverted branches
mask_d = d_xs >= 350
ax1.plot(d_xs[mask_d], d_win[mask_d], color="#dc2626", linestyle="--", linewidth=1.8, alpha=0.9,
         label="Reverted Branch: Ep 351–437 Degraded (CPU/Swap + α=8 bleed)", zorder=3)
mask_p = p_xs >= 610
ax1.plot(p_xs[mask_p], p_win[mask_p], color="#9333ea", linestyle="--", linewidth=2.0, alpha=0.9,
         label="Reverted Branch: Ep 611–630 Pre-LADAR-Dropout (stayed in P3)", zorder=3)

# Flagship star
ep860_idx = int(np.where(xs == 860)[0][0])
ax1.scatter([860], [win_r[ep860_idx]], marker="*", s=260, color="#f59e0b", edgecolor="#78350f", linewidth=1.2, zorder=6,
            label="Flagship Checkpoint (Ep 860 — 88% Real-Time Benchmark)")

# Phase labels along top
for x0, x1, lbl, _ in phase_spans:
    ax1.text((x0 + x1) / 2, 102.5, lbl, ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#1e293b")

# Decision callouts (Green = Worked, Red = Failed & Reverted)
worked_calls = [
    (1, 20, "D1: Ep 1\n5-Phase Reset\n+High-Res Mesh", (22, 62)),
    (350, 72, "D2: Ep 350\n2 GPU Workers\nZero-Swap & Persist", (265, 86)),
    (455, 56, "D3: Ep 455\nControl Governor\n(0.48m/s + Slew)", (405, 89)),
    (564, 56, "D4: Ep 564\nPre-tanh Guard\n(ReLU(|z|-2)²)", (528, 86)),
    (610, 40, "D5: Ep 610\n20% LADAR\nDropout", (642, 22)),
    (860, win_r[ep860_idx], "Flagship\nEp 860", (838, 88)),
]
for ex, ey, txt, (tx, ty) in worked_calls:
    ax1.annotate(
        txt, xy=(ex, ey), xytext=(tx, ty),
        fontsize=7.8, fontweight="bold", color="#065f46",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#ecfdf5", edgecolor="#10b981", lw=1.0),
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.1, connectionstyle="arc3,rad=0.08"),
        zorder=7,
    )

failed_calls = [
    (430, 32, "F1–F3: Ep 430–455\nStacked RL / -60% Goal\n/ Sparse Only (Reverted)", (355, 7)),
    (570, 44, "F4: Ep 565–574\nPre-tanh Collapse\n|z|→47.9 (Reverted)", (512, 7)),
    (885, 36, "Late P5 Dip:\nMouth Hesitation\n(0% Rollovers)", (795, 9)),
]
for ex, ey, txt, (tx, ty) in failed_calls:
    ax1.annotate(
        txt, xy=(ex, ey), xytext=(tx, ty),
        fontsize=7.6, fontweight="bold", color="#991b1b",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#fef2f2", edgecolor="#ef4444", lw=1.0),
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.1, connectionstyle="arc3,rad=-0.08"),
        zorder=7,
    )

ax1.set_ylabel("Rolling 25-Ep Success Rate (%)")
ax1.set_ylim(-2, 114)
ax1.set_xlim(1, 898)
ax1.legend(loc="lower center", fontsize=8.4, ncol=3, bbox_to_anchor=(0.5, 1.02))
ax1.set_title("Full Curriculum Training Trajectory Since Episode 0 Reset (Ep 1–893): Phase Transitions, Working Fixes & Reverted Branches", pad=46)

# Bottom panel: Stacked Outcome Composition (Goal / Timeout / Rollover)
ax2.fill_between(xs, 0, win_r, color="#10b981", alpha=0.55, label="Goal Reached (%)")
ax2.fill_between(xs, win_r, win_r + to_r, color="#f59e0b", alpha=0.55, label="Timeout (%)")
ax2.fill_between(xs, win_r + to_r, 100.0, color="#ef4444", alpha=0.68, label="Rollover (%)")
ax2.plot(xs, roll_r, color="#991b1b", linewidth=1.6, linestyle="-", label="Rollover Rate Line (%)")

# Transition markers on bottom axis
for tx, tlbl in [(348, "P1→P2\n(Ep 348)"), (490, "P2→P3\n(Ep 490/503)"), (630, "P3→P4\n(Ep 630)"), (798, "P4→P5\n(Ep 798)")]:
    ax2.text(tx + 3, 86, tlbl, fontsize=7.8, fontweight="bold", color="#1e293b",
             bbox=dict(boxstyle="round,pad=0.18", facecolor="#ffffff", edgecolor="#94a3b8", alpha=0.88))

ax2.set_ylabel("Rolling 25-Ep Outcome Mix (%)")
ax2.set_xlabel("Training Episode (since Episode 0 fresh random initialization)")
ax2.set_ylim(0, 100)
ax2.legend(loc="lower left", fontsize=8.5, ncol=4)

save_both(fig, "fig1_curriculum_learning_curve.png")

# ==============================================================================
# FIGURE 2: Decisions A/B Comparisons (Worked vs Failed)
# ==============================================================================
fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.6))
plt.subplots_adjust(hspace=0.34, wspace=0.24)

# Panel A: Failed / Reverted Experiments Quantified
ax = axes[0, 0]
fail_labels = [
    "F1: P2 Degraded\n(CPU/Swap + α=8\nEp 351–437)",
    "F2: Stacked RL\nDeliberate Tweaks\n(Ep 430→434)",
    "F3: -60% Goal\nReward Cut\n(Ep 455→459)",
    "F4: Pure Sparse\n+12 Only on Old Q\n(Ep 455→470)",
    "F5: Unguarded\nPure RL Pre-tanh\n(Ep 565→574)",
]
fail_sr = [36.8, 0.0, 0.0, 26.7, 10.0]
fail_roll = [14.9, 75.0, 90.0, 53.3, 20.0]
y = np.arange(len(fail_labels))
h = 0.36
ax.barh(y - h / 2, fail_sr, height=h, color="#64748b", label="Win Rate (%)")
ax.barh(y + h / 2, fail_roll, height=h, color="#ef4444", alpha=0.85, label="Rollover / Crash Rate (%)")
notes = [
    "36.8% SR · 1.9GiB swap",
    "Collapsed in 4 eps (L_pred→0.01)",
    "Collapsed Ep 459 (L_pred=0.000)",
    "8/15 rollovers (Q_goal→+0.81)",
    "|z|→47.9, tanh'=0, frozen action",
]
for i, note in enumerate(notes):
    mx = max(fail_sr[i], fail_roll[i])
    ax.text(mx + 2, i, note, va="center", fontsize=8.0, color="#7f1d1d", fontweight="bold")
ax.set_yticks(y)
ax.set_yticklabels(fail_labels, fontsize=8.5)
ax.invert_yaxis()
ax.set_xlim(0, 155)
ax.set_xlabel("Rate (%)")
ax.set_title("A. Decisions That Failed & Were Reverted (Root Causes)")
ax.legend(loc="lower right", fontsize=8.2)

# Panel B: Phase 2 A/B — Degraded Branch vs Fixed + Control Governor
ax = axes[0, 1]
m_d = (d_xs >= 350) & (d_xs <= 437)
m_m = (xs >= 350) & (xs <= 490)
ax.plot(d_xs[m_d], d_win[m_d], color="#dc2626", linestyle="--", linewidth=2.0, label="Degraded P2 (36.8% SR, 13 rollovers)")
ax.plot(xs[m_m], win_r[m_m], color="#2563eb", linewidth=2.3, label="Fixed P2 (2 GPU workers + Ep 455 Governor)")
ax.plot(xs[m_m], roll_r[m_m], color="#f97316", linewidth=1.8, linestyle=":", label="Fixed P2 Rollover Rate (%)")
ax.axvline(455, color="#059669", linestyle="-.", linewidth=1.6)
ax.text(457, 74, "Ep 455: Control\nGovernor (0.48 m/s\n+ Slew + Tilt)\n→ 0% Rollovers!", fontsize=8.0, fontweight="bold",
        color="#065f46", bbox=dict(boxstyle="round,pad=0.25", facecolor="#ecfdf5", edgecolor="#10b981"))
ax.set_xlim(350, 492)
ax.set_ylim(-2, 92)
ax.set_xlabel("Episode")
ax.set_ylabel("Rolling 25-Ep Rate (%)")
ax.set_title("B. Phase 2 Recovery: Zero-Swap + Control-Layer Governor")
ax.legend(loc="upper left", fontsize=8.0)

# Panel C: Option 3 (20% LADAR Dropout) Exact Head-to-Head A/B (Ep 611–630)
ax = axes[1, 0]
sub_pre = [e for e in preld_eps if 611 <= e["ep"] <= 630]
sub_post = [e for e in eps if 611 <= e["ep"] <= 630]
ep_ab = [e["ep"] for e in sub_post]
cum_pre = [100.0 * sum(1 for x in sub_pre[: i + 1] if x["reason"] == "goal_reached") / (i + 1) for i in range(len(sub_pre))]
cum_post = [100.0 * sum(1 for x in sub_post[: i + 1] if x["reason"] == "goal_reached") / (i + 1) for i in range(len(sub_post))]
sr25_pre = [e["sr25_pct"] for e in sub_pre]
sr25_post = [e["sr25_pct"] for e in sub_post]
ax.plot(ep_ab, sr25_pre, color="#9333ea", linestyle="--", marker="o", markersize=4.5, linewidth=2.0,
        label="Without LADAR Dropout: 15/20 (75%), 2 Roll, SR25=64%")
ax.plot(ep_ab, sr25_post, color="#059669", marker="s", markersize=5.0, linewidth=2.4,
        label="With 20% LADAR Dropout: 19/20 (95%), 0 Roll, SR25=80% (PROMOTED!)")
ax.axhline(80.0, color="#059669", linestyle=":", linewidth=1.3)
ax.annotate("18-win streak!\nPromoted P3→P4\nat Ep 630 (7.5 min)", xy=(630, 80.0), xytext=(618, 86),
            fontsize=8.2, fontweight="bold", color="#065f46",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#ecfdf5", edgecolor="#10b981"),
            arrowprops=dict(arrowstyle="->", color="#059669", lw=1.2))
ax.set_xlim(610.5, 630.8)
ax.set_ylim(30, 98)
ax.set_xlabel("Episode (Identical Starting Checkpoint: Ep 610)")
ax.set_ylabel("Official Rolling SR25 (%)")
ax.set_title("C. Exact A/B Test: 20% LADAR Modality Dropout (Ep 611–630)")
ax.legend(loc="lower right", fontsize=8.0)

# Panel D: Rolling Winning Completion Time & Rollover Rate Across Phases
ax = axes[1, 1]
ax.plot(xs, wint_r, color="#0284c7", linewidth=2.0, label="Rolling 25-Ep Avg Win Sim Time (s)")
ax.set_ylabel("Avg Win Sim Time (s)", color="#0284c7")
ax.tick_params(axis="y", labelcolor="#0284c7")
ax.set_ylim(16, 36)
ax.set_xlim(1, 893)
ax_r = ax.twinx()
ax_r.plot(xs, roll_r, color="#dc2626", linewidth=1.6, alpha=0.8, linestyle="--", label="Rolling 25-Ep Rollover Rate (%)")
ax_r.set_ylabel("Rollover Rate (%)", color="#dc2626")
ax_r.tick_params(axis="y", labelcolor="#dc2626")
ax_r.set_ylim(0, 32)
ax_r.grid(False)
for tx in (348, 490, 630, 798):
    ax.axvline(tx, color="#64748b", linestyle="--", linewidth=1.0, alpha=0.7)
ax.axvline(455, color="#059669", linestyle="-.", linewidth=1.4)
ax.text(459, 33.8, "Ep 455 Governor:\nSpeed 0.62→0.48 m/s", fontsize=7.8, fontweight="bold", color="#065f46",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="#ecfdf5", edgecolor="#10b981"))
ax.set_xlabel("Episode")
ax.set_title("D. Deliberate Control Tradeoff: Win Time vs. Rollover Rate")
lines1, labels1 = ax.get_legend_handles_labels()
lines2, labels2 = ax_r.get_legend_handles_labels()
ax.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8.0)

fig.suptitle("Controlled Decision Analysis: Why Failed Tweaks Broke vs. How Winning Fixes Worked", fontsize=13.5, fontweight="bold", y=0.99)
save_both(fig, "fig2_decisions_ab_comparison.png")

# ==============================================================================
# FIGURE 3: Unified Checkpoint Probe — Attention, Causal Reliance & Saturation
# ==============================================================================
# Keep main progression + key comparison checkpoints in clean order
labels = [r["label"].replace(" (", "\n(") for r in probe_data]
x_idx = np.arange(len(probe_data))
v_arr = np.array([r["v"] for r in probe_data])
l_arr = np.array([r["l"] for r in probe_data])
g_arr = np.array([r["g"] for r in probe_data])
t_arr = np.array([r["t"] for r in probe_data])
dad_arr = np.array([r["dad"] for r in probe_data])
dal_arr = np.array([r["dal"] for r in probe_data])
sat_arr = np.array([r["sat"] for r in probe_data])
rev_arr = np.array([r["rev"] for r in probe_data])

fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(14.5, 12.0), sharex=True, gridspec_kw={"hspace": 0.30})

# Panel A: Stacked Attention Shares
w = 0.62
ax1.bar(x_idx, v_arr, width=w, color="#2563eb", label="Visual / Depth Camera (64 tokens)")
ax1.bar(x_idx, l_arr, width=w, bottom=v_arr, color="#f97316", label="LADAR (8 tokens)")
ax1.bar(x_idx, g_arr, width=w, bottom=v_arr + l_arr, color="#10b981", label="Goal Gaussian (8 tokens)")
ax1.bar(x_idx, t_arr, width=w, bottom=v_arr + l_arr + g_arr, color="#8b5cf6", label="Tilt IMU (8 tokens)")
for i in range(len(x_idx)):
    ax1.text(i, v_arr[i] / 2, f"{v_arr[i]:.0f}%", ha="center", va="center", color="white", fontsize=8.3, fontweight="bold")
    ax1.text(i, v_arr[i] + l_arr[i] / 2, f"{l_arr[i]:.0f}%", ha="center", va="center", color="white", fontsize=8.3, fontweight="bold")
    ax1.text(i, v_arr[i] + l_arr[i] + g_arr[i] / 2, f"{g_arr[i]:.0f}%", ha="center", va="center", color="white", fontsize=8.0, fontweight="bold")
    ax1.text(i, 101.5, f"T:{t_arr[i]:.1f}%", ha="center", va="bottom", color="#5b21b6", fontsize=7.6, fontweight="bold")
ax1.axvline(4.5, color="#dc2626", linestyle="--", linewidth=1.6)
ax1.text(4.65, 89, "← Option 3 (20% LADAR Dropout) Activated at Ep 610", fontsize=8.5, fontweight="bold",
         color="#991b1b", bbox=dict(boxstyle="round,pad=0.22", facecolor="#fef2f2", edgecolor="#ef4444"))
ax1.set_ylim(0, 113)
ax1.set_ylabel("Layer-2 Attention Share (%)")
ax1.set_title("A. Transformer Layer-2 Multimodal Attention Share Across Saved Checkpoints (Unified 256-State Probe)", pad=28)
ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=4, fontsize=8.5)

# Panel B: Causal Sensor Ablation Sensitivity (Delta-Action)
bw = 0.35
ax2.bar(x_idx - bw / 2, dad_arr, width=bw, color="#1d4ed8", label="Causal Depth Reliance: ΔA(Zero Depth Camera)")
ax2.bar(x_idx + bw / 2, dal_arr, width=bw, color="#ea580c", label="Causal LADAR Reliance: ΔA(Mask LADAR)")
for i in range(len(x_idx)):
    ax2.text(i - bw / 2, dad_arr[i] + 0.014, f"{dad_arr[i]:.2f}", ha="center", va="bottom", fontsize=7.8, color="#1e3a8a", fontweight="bold")
    ax2.text(i + bw / 2, dal_arr[i] + 0.014, f"{dal_arr[i]:.2f}", ha="center", va="bottom", fontsize=7.8, color="#9a3412", fontweight="bold")
ax2.axvline(4.5, color="#dc2626", linestyle="--", linewidth=1.6)
# Highlight Flagship Ep 860
ax2.annotate("Flagship Ep 860:\nPeak Pure-RL Depth\nReliance (0.462)!", xy=(7 - bw / 2, dad_arr[7] + 0.01), xytext=(5.0, 0.49),
             fontsize=8.3, fontweight="bold", color="#78350f",
             bbox=dict(boxstyle="round,pad=0.25", facecolor="#fef3c7", edgecolor="#f59e0b"),
             arrowprops=dict(arrowstyle="->", color="#d97706", lw=1.3))
ax2.set_ylim(0, 0.64)
ax2.set_ylabel("Mean |ΔAction| on Ablation")
ax2.set_title("B. True Causal Modality Reliance (Action Sensitivity When Zeroing Depth vs. Masking LADAR)")
ax2.legend(loc="upper center", bbox_to_anchor=(0.35, 0.99), fontsize=8.4)

# Panel C: Pre-tanh Saturation & Reverse Action Rate
ax3.plot(x_idx, sat_arr, marker="o", linewidth=2.2, color="#7c3aed", label="Pre-tanh Logits |z| > 2.0 (%) — Guarded ~46–55% (Collapsed Ep 570 was 100%, |z|=47.9)")
ax3.plot(x_idx, rev_arr, marker="s", linewidth=2.2, color="#dc2626", label="Reverse Motor Commands (%) — Spiked in Phase 5 Tight Mouths (Ep 870–893)")
ax3.axhline(100.0, color="#991b1b", linestyle=":", linewidth=1.2, alpha=0.8)
ax3.text(0.05, 92.5, "Unguarded Collapse Threshold (Ep 570 hit 100% sat, |z|=47.9)", fontsize=8.0, color="#991b1b", fontweight="bold")
for i in range(len(x_idx)):
    y_sat_off = 4.0 if i <= 1 else 3.2
    y_rev_off = -5.2 if i <= 1 else 2.8
    ax3.text(i, sat_arr[i] + y_sat_off, f"{sat_arr[i]:.0f}%", ha="center", fontsize=7.8, color="#5b21b6", fontweight="bold")
    ax3.text(i, max(1.0, rev_arr[i] + y_rev_off), f"{rev_arr[i]:.1f}%", ha="center", fontsize=7.8, color="#991b1b")
ax3.axvline(4.5, color="#dc2626", linestyle="--", linewidth=1.6)
ax3.set_ylim(0, 108)
ax3.set_ylabel("Percentage (%)")
ax3.set_xticks(x_idx)
ax3.set_xticklabels(labels, fontsize=8.2, rotation=15, ha="right")
ax3.set_title("C. Pre-tanh Saturation Health & Reverse-Action Drift Across Curriculum Milestones")
ax3.legend(loc="upper right", bbox_to_anchor=(0.995, 0.89), fontsize=8.2)

save_both(fig, "fig3_attention_and_modality_reliance.png")

# ==============================================================================
# FIGURE 4: Flagship Ep 860 Real-Time 5-Phase Benchmark (25 Unseen Terrains)
# ==============================================================================
ev_eps = eval_rep["episodes"]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.8), gridspec_kw={"width_ratios": [1.05, 1.25], "wspace": 0.24})

phases = [1, 2, 3, 4, 5]
train_sr = [
    100.0 * sum(1 for e in eps if e["phase"] == p and e["reason"] == "goal_reached") / sum(1 for e in eps if e["phase"] == p)
    for p in phases
]
eval_sr = [
    100.0 * sum(1 for e in ev_eps if e["phase"] == p and e["reason"] == "goal_reached") / sum(1 for e in ev_eps if e["phase"] == p)
    for p in phases
]
eval_roll = [
    100.0 * sum(1 for e in ev_eps if e["phase"] == p and e["reason"] == "rollover") / sum(1 for e in ev_eps if e["phase"] == p)
    for p in phases
]

px = np.arange(len(phases))
bw = 0.36
b1 = ax1.bar(px - bw / 2, train_sr, width=bw, color="#94a3b8", label="Noisy Training Phase Avg SR (%)")
b2 = ax1.bar(px + bw / 2, eval_sr, width=bw, color="#059669", label="Flagship Ep 860 Real-Time Eval (5/phase, 0% Rollovers)")
for i in range(len(phases)):
    ax1.text(i - bw / 2, train_sr[i] + 1.8, f"{train_sr[i]:.1f}%", ha="center", fontsize=8.5, color="#475569", fontweight="bold")
    ax1.text(i + bw / 2, eval_sr[i] + 1.8, f"{eval_sr[i]:.0f}%", ha="center", fontsize=9.2, color="#065f46", fontweight="bold")
ax1.axhline(88.0, color="#047857", linestyle="--", linewidth=1.3, label="Overall Real-Time Benchmark: 22/25 (88.0%)")
ax1.set_xticks(px)
ax1.set_xticklabels([f"Phase {p}/5" for p in phases], fontsize=9.5, fontweight="bold")
ax1.set_ylim(0, 115)
ax1.set_ylabel("Success Rate (%)")
ax1.set_title("A. Flagship Ep 860 Real-Time Generalization vs. Training Avg")
ax1.legend(loc="lower left", fontsize=8.3)

# Panel B: All 25 Individual Real-Time Runs (Completion Time & Tilt)
win_runs = [e for e in ev_eps if e["reason"] == "goal_reached"]
to_runs = [e for e in ev_eps if e["reason"] == "timeout"]
ax2.scatter([e["global_ep"] for e in win_runs], [e["sim_time_s"] for e in win_runs],
            s=85, color="#10b981", edgecolor="#065f46", linewidth=1.1, zorder=4, label="Goal Reached (22/25 · Avg 24.3s)")
ax2.scatter([e["global_ep"] for e in to_runs], [e["sim_time_s"] for e in to_runs],
            marker="^", s=110, color="#f59e0b", edgecolor="#92400e", linewidth=1.1, zorder=5, label="Timeout (3/25 · 0 Rollovers!)")
to_offsets = {12: (12.8, 36.2), 20: (16.3, 35.8), 21: (21.6, 35.8)}
for e in to_runs:
    tx, ty = to_offsets.get(e["global_ep"], (e["global_ep"] - 1.0, e["sim_time_s"] - 6.0))
    ax2.annotate(f"#{e['global_ep']} P{e['phase']}\nd={e['final_dist_m']}m",
                 xy=(e["global_ep"], e["sim_time_s"]), xytext=(tx, ty),
                 fontsize=7.7, fontweight="bold", color="#92400e",
                 bbox=dict(boxstyle="round,pad=0.18", facecolor="#fffbeb", edgecolor="#f59e0b", alpha=0.9),
                 arrowprops=dict(arrowstyle="->", color="#d97706", lw=1.0))

p_cols = ["#dbeafe", "#dcfce7", "#fef3c7", "#ffedd5", "#fce7f3"]
for p in range(1, 6):
    x0 = (p - 1) * 5 + 0.5
    x1 = p * 5 + 0.5
    ax2.axvspan(x0, x1, color=p_cols[p - 1], alpha=0.42, zorder=0)
    ax2.text((x0 + x1) / 2, 16.3, f"P{p}\n({int(eval_sr[p-1])}%)", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1e293b")
ax2.axhline(42.0, color="#dc2626", linestyle=":", linewidth=1.2, label="Episode Time Limit (42.0s)")
ax2.set_xlim(0.3, 25.7)
ax2.set_ylim(15.5, 45.8)
ax2.set_xlabel("Real-Time Evaluation Run # (1.0× Real Time, Fresh Unseen Perlin Caves)")
ax2.set_ylabel("Episode Duration (sim seconds)")
ax2.set_title("B. Per-Run Duration Across All 25 Unseen Real-Time Terrains")
ax2.legend(loc="upper left", fontsize=8.2)

fig.suptitle("Flagship Model (Episode 860) Real-Time Validation — 22/25 Wins (88.0%), 0/25 Rollovers, 0.99× Real Time",
             fontsize=13.0, fontweight="bold", y=1.02)
save_both(fig, "fig4_flagship_realtime_benchmark.png")
print("ALL 4 FIGURES GENERATED SUCCESSFULLY")
