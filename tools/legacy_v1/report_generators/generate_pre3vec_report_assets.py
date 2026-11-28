#!/usr/bin/env python3
"""
Generate publication-quality figures for the Pre-Gaussian-Decomposed (Scalar TD3,
80->88 Token) Training Results Report (Nov 19-20, 2026).
"""

import json
import os
import statistics as st
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = os.path.join(os.environ.get("MY_BOT_RL_ROOT", "."), "docs", "reports", "v1_pre_gaussian", "figures")
os.makedirs(OUT_DIR, exist_ok=True)

CKPT_BASE = CKPT_DIR
with open(f"{CKPT_BASE}/backup_pre_pause/training_report.json") as f:
    r180 = json.load(f)
with open(f"{CKPT_BASE}/archive_pre_3vec/training_report.json") as f:
    r13 = json.load(f)

eps180 = r180["td3_episodes"]
eps13 = r13["td3_episodes"]

plt.rcParams.update({
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#fafbfc",
    "axes.edgecolor": "#cbd5e1",
    "axes.grid": True,
    "grid.color": "#e2e8f0",
    "grid.linewidth": 0.7,
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.8,
    "legend.framealpha": 0.94,
    "legend.edgecolor": "#cbd5e1",
})

# ==============================================================================
# FIGURE 1: Flagship Pre-Decomposed Run (backup_pre_pause, Ep 1-180)
# ==============================================================================
xs = np.array([e["ep"] for e in eps180])
sr10 = np.array([e["sr10_pct"] for e in eps180])
sr25 = np.array([
    100.0 * sum(1 for x in eps180[max(0, i - 24) : i + 1] if x["reason"] == "goal_reached") / (i - max(0, i - 24) + 1)
    for i in range(len(eps180))
])
ret25 = np.array([
    st.mean(x["return"] for x in eps180[max(0, i - 24) : i + 1])
    for i in range(len(eps180))
])

fig, (ax1, ax2) = plt.subplots(
    2, 1, figsize=(14.2, 8.2), sharex=True, gridspec_kw={"height_ratios": [1.35, 1.0], "hspace": 0.14}
)

ax1.plot(xs, sr10, color="#93c5fd", linewidth=1.4, alpha=0.85, label="Rolling 10-Ep Success Rate (SR10 %)")
ax1.plot(xs, sr25, color="#1d4ed8", linewidth=2.5, label="Rolling 25-Ep Success Rate (SR25 %)")
ax1.axhline(72.2, color="#059669", linestyle=":", linewidth=1.3, label="Overall Ep 1–180 Avg: 72.2% (130/180, 0 Rollovers)")
ax1.axhline(83.3, color="#047857", linestyle="--", linewidth=1.2, alpha=0.75, label="Ep 91–150 Plateau: 83.3% (50/60)")

ax1_r = ax1.twinx()
ax1_r.plot(xs, ret25, color="#f97316", linewidth=1.9, linestyle="-.", alpha=0.9, label="Rolling 25-Ep Return (Scalar)")
ax1_r.set_ylabel("Rolling 25-Ep Scalar Return", color="#ea580c")
ax1_r.tick_params(axis="y", labelcolor="#ea580c")
ax1_r.set_ylim(0, 26)
ax1_r.grid(False)

ax1.annotate("Stage 1 BC Warmup\n8 eps (5/8 wins)\nMSE 0.221 → 0.060", xy=(1, sr25[0]), xytext=(26, 6),
             fontsize=8.0, fontweight="bold", color="#1e3a8a",
             bbox=dict(boxstyle="round,pad=0.25", facecolor="#eff6ff", edgecolor="#3b82f6"),
             arrowprops=dict(arrowstyle="->", color="#2563eb", lw=1.1))
ax1.annotate("1-Hr Mark (Ep 95)\nSR10 = 80% · 0 Rollovers\n30,400 grad updates", xy=(95, sr25[94]), xytext=(72, 36),
             fontsize=8.0, fontweight="bold", color="#065f46",
             bbox=dict(boxstyle="round,pad=0.25", facecolor="#ecfdf5", edgecolor="#10b981"),
             arrowprops=dict(arrowstyle="->", color="#059669", lw=1.1))
ax1.annotate("Paused at Ep 188\nSR10 = 100% (19.6s avg)\n60,152 updates", xy=(180, sr25[-1]), xytext=(136, 30),
             fontsize=8.0, fontweight="bold", color="#92400e",
             bbox=dict(boxstyle="round,pad=0.25", facecolor="#fffbeb", edgecolor="#f59e0b"),
             arrowprops=dict(arrowstyle="->", color="#d97706", lw=1.1))

ax1.set_ylabel("Success Rate (%)")
ax1.set_ylim(-2, 108)
ax1.set_xlim(1, 182)
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax1_r.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, fontsize=8.3)
ax1.set_title("Run 3: Stall-Free 80-Token Scalar TD3 on 3D Perlin Caves (Ep 1–180, backup_pre_pause)", pad=42)

# Bottom panel: Per-episode Final Goal Distance (Wins vs Timeouts)
wins = [e for e in eps180 if e["reason"] == "goal_reached"]
tos = [e for e in eps180 if e["reason"] == "timeout"]
ax2.scatter([e["ep"] for e in wins], [e["dist"] for e in wins], s=32, color="#10b981", alpha=0.85, edgecolor="#065f46", linewidth=0.5,
            label=f"Goal Reached ({len(wins)}/180 = 72.2% · Avg 20.3s, dist ≈ 0.54m)")
ax2.scatter([e["ep"] for e in tos], [e["dist"] for e in tos], s=44, marker="^", color="#f59e0b", alpha=0.9, edgecolor="#92400e", linewidth=0.6,
            label=f"Timeout ({len(tos)}/180 = 27.8% · Median dist = {st.median(e['dist'] for e in tos):.2f}m, 0 Rollovers)")
ax2.axhline(0.65, color="#059669", linestyle=":", linewidth=1.1, alpha=0.7)
ax2.axhspan(4.5, 8.2, color="#fef3c7", alpha=0.35, zorder=0)
ax2.text(90, 7.55, "Bimodal Failure Band: Timeouts stalled early at 4.5–7.8 m from Goal (start = 8.0 m) on low-poly 61×37×19 walls",
         ha="center", fontsize=8.2, fontweight="bold", color="#92400e")
ax2.set_ylabel("Final Distance to Goal (m)")
ax2.set_xlabel("TD3 Training Episode (Scalar Critic Q ∈ R¹, 80-Token Architecture, 10×6m Arena)")
ax2.set_ylim(-0.2, 8.6)
ax2.legend(loc="center left", bbox_to_anchor=(0.01, 0.36), fontsize=8.4)

fig.savefig(f"{OUT_DIR}/fig1_pre3vec_ep1_180_curve.png", dpi=200, bbox_inches="tight")
plt.close(fig)
print("Saved fig1_pre3vec_ep1_180_curve.png")

# ==============================================================================
# FIGURE 2: All Pre-Decomposed Milestones & 30-Ep Block Breakdown
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.4), gridspec_kw={"width_ratios": [1.15, 1.0], "wspace": 0.24})

# Panel A: Across all Pre-Gaussian-Decomposed Runs & Evaluations
run_labels = [
    "Run 2 (w0)\nMid-Ep GPU Stall\n(Ep 1–26)",
    "Run 2 (w1–w3)\nUnstalled Workers\n(9 chunks)",
    "Run 3 Train\nOverall Ep 1–180\n(Scalar TD3)",
    "Run 3 Train\nLast-100 / Ep 188\n(Plateau)",
    "Post-Pause Eval\nUser Gazebo GUI\n(Shield+Step Gap)",
    "Post-Pause Eval\nPure-NN Headless\n(3/7, Post-Resume)",
    "Run 4 (archive)\nHigh-Res+Pure RL\n+Smooth (Ep 1–13)",
]
run_sr = [0.0, 66.7, 72.2, 83.5, 55.0, 42.9, 0.0]
run_cols = ["#dc2626", "#60a5fa", "#2563eb", "#059669", "#f59e0b", "#ea580c", "#991b1b"]
y = np.arange(len(run_labels))
bars = ax1.barh(y, run_sr, height=0.58, color=run_cols, alpha=0.88, edgecolor="#1e293b", linewidth=0.7)
annots = [
    "0.0% (0/26) — blind 10–15s stalls",
    "66.7% (6/9) — proved net worked",
    "72.2% (130/180, 0 rollovers)",
    "83–84% last-100 (100% SR10 @188)",
    "~50–60% (75% teacher shield mismatch)",
    "42.9% (3/7) — empty-buffer resume hit",
    "0.0% (0/13, 23% roll, L_pred=0)",
]
for i, txt in enumerate(annots):
    ax1.text(run_sr[i] + 1.8, i, txt, va="center", fontsize=8.0, fontweight="bold", color="#1e293b")
ax1.set_yticks(y)
ax1.set_yticklabels(run_labels, fontsize=8.2)
ax1.invert_yaxis()
ax1.set_xlim(0, 148)
ax1.set_xlabel("Success Rate (%)")
ax1.set_title("A. All Pre-Decomposed Runs & The Train-vs-Eval Gap")

# Panel B: 30-Episode Block Progression of Run 3 (Ep 1..180)
blk_labels, blk_sr, blk_wint, blk_ret = [], [], [], []
for i in range(0, 180, 30):
    sub = eps180[i : i + 30]
    w = [e for e in sub if e["reason"] == "goal_reached"]
    blk_labels.append(f"Ep {i+1}–{i+30}")
    blk_sr.append(100.0 * len(w) / len(sub))
    blk_wint.append(st.mean(e["sim_time_s"] for e in w))
    blk_ret.append(st.mean(e["return"] for e in sub))

bx = np.arange(len(blk_labels))
ax2.bar(bx, blk_sr, width=0.58, color="#2563eb", alpha=0.82, label="Block Win Rate (%) — 0 Rollovers in All Blocks")
for i, v in enumerate(blk_sr):
    ax2.text(i, v + 2.0, f"{v:.1f}%", ha="center", fontsize=8.5, fontweight="bold", color="#1e3a8a")
ax2_r = ax2.twinx()
ax2_r.plot(bx, blk_wint, color="#059669", marker="o", linewidth=2.2, label="Avg Win Sim Time (s)")
ax2_r.set_ylabel("Avg Win Time (s)", color="#047857")
ax2_r.tick_params(axis="y", labelcolor="#047857")
ax2_r.set_ylim(16, 25)
ax2_r.grid(False)
ax2.set_xticks(bx)
ax2.set_xticklabels(blk_labels, fontsize=8.5, rotation=12)
ax2.set_ylim(0, 105)
ax2.set_ylabel("Win Rate (%)")
ax2.set_title("B. Run 3 Progression by 30-Ep Block (Ep 1–180)")
l1, lb1 = ax2.get_legend_handles_labels()
l2, lb2 = ax2_r.get_legend_handles_labels()
ax2.legend(l1 + l2, lb1 + lb2, loc="lower right", fontsize=8.0)

fig.savefig(f"{OUT_DIR}/fig2_pre3vec_runs_and_gap.png", dpi=200, bbox_inches="tight")
plt.close(fig)
print("Saved fig2_pre3vec_runs_and_gap.png")

# ==============================================================================
# FIGURE 3: Anatomy of the Post-Ep 188 Collapse (archive_pre_3vec, Ep 1-13)
# ==============================================================================
ep_c = np.array([e["ep"] for e in eps13])
ret_c = np.array([e["return"] for e in eps13])
dist_c = np.array([e["dist"] for e in eps13])
gs_c = np.array([e["goal_smoothing"] for e in eps13])
is_roll = [e["reason"] == "rollover" for e in eps13]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 4.9), gridspec_kw={"wspace": 0.26})

# Panel A: Scalar Return & Rollover Collapse
bar_cols = ["#dc2626" if r else "#f59e0b" for r in is_roll]
ax1.bar(ep_c, ret_c, width=0.62, color=bar_cols, alpha=0.85, edgecolor="#1e293b", linewidth=0.6)
ax1.axhline(0.0, color="#334155", linewidth=1.0)
for i, r in enumerate(is_roll):
    if r:
        ax1.text(ep_c[i], ret_c[i] - 1.4, "ROLL", ha="center", va="top", fontsize=7.5, fontweight="bold", color="#991b1b")
ax1.set_xticks(ep_c)
ax1.set_ylim(-23, 5.5)
ax1.set_xlabel("Episode (Resumed from Ep 188 Weights, Pure RL + High-Res + Tilt)")
ax1.set_ylabel("Episode Scalar Return")
ax1.set_title("A. archive_pre_3vec Collapse: Return Plunged +1.6 → −19.3 (0/13 Wins)")
# Legend patches
import matplotlib.patches as mpatches
from my_bot_rl.paths import CKPT_DIR
ax1.legend(handles=[
    mpatches.Patch(color="#f59e0b", label="Timeout (10/13 = 76.9%)"),
    mpatches.Patch(color="#dc2626", label="Early Rollover (3/13 = 23.1% · Ep 3, 5, 11)"),
], loc="lower left", fontsize=8.3)

# Panel B: Final Goal Distance Drift & Goal-Gaussian Smoothing
ax2.plot(ep_c, dist_c, marker="o", linewidth=2.3, color="#dc2626", label="Final Distance to Goal (m) — Drifted Away!")
ax2.axhline(8.0, color="#64748b", linestyle=":", linewidth=1.2, label="Start Distance (~8.0 m from Goal)")
ax2.axhline(0.65, color="#059669", linestyle="--", linewidth=1.2, label="Goal Success Radius (0.65 m)")
ax2_r = ax2.twinx()
ax2_r.plot(ep_c, gs_c, marker="s", markersize=4.5, linewidth=1.8, linestyle="--", color="#7c3aed", label="Goal Smoothing s (0.100 → 0.064)")
ax2_r.set_ylabel("Goal-Gaussian Smoothing (s)", color="#6d28d9")
ax2_r.tick_params(axis="y", labelcolor="#6d28d9")
ax2_r.set_ylim(0.04, 0.12)
ax2_r.grid(False)
ax2.annotate("Actor frozen (L_pred=0)\n0% SR, 8.83m final dist\n→ 3-Vector 48-D TD3!",
             xy=(13, dist_c[-1]), xytext=(8.5, 1.35),
             fontsize=7.7, fontweight="bold", color="#991b1b",
             bbox=dict(boxstyle="round,pad=0.24", facecolor="#fef2f2", edgecolor="#ef4444"),
             arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.2))
ax2.set_xticks(ep_c)
ax2.set_ylim(0, 10.0)
ax2.set_xlabel("Episode (60,152 → 63,904 Gradient Updates)")
ax2.set_ylabel("Final Distance to Goal (m)")
ax2.set_title("B. Goal Distance Drift vs. Observation-Smoothing Schedule")
l1, lb1 = ax2.get_legend_handles_labels()
l2, lb2 = ax2_r.get_legend_handles_labels()
ax2.legend(l1 + l2, lb1 + lb2, loc="lower left", bbox_to_anchor=(0.01, 0.11), fontsize=7.2)

fig.savefig(f"{OUT_DIR}/fig3_pre3vec_collapse_anatomy.png", dpi=200, bbox_inches="tight")
plt.close(fig)
print("Saved fig3_pre3vec_collapse_anatomy.png")
print("ALL 3 PRE-DECOMPOSED FIGURES GENERATED")
