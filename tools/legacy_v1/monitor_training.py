#!/usr/bin/env python3
"""
Lightweight Live Terminal Monitor for my_bot_rl 88-Token TD3 Training.

Usage:
  ./monitor_training.py          # Live auto-refreshing view (every 2s, Ctrl+C to quit)
  ./monitor_training.py --once   # Print current snapshot once and exit
"""

import argparse
import json
import os
import subprocess
import sys
import time
from my_bot_rl.paths import CKPT_DIR


STATUS_PATH = "/tmp/training_status_8h.json"
REPORT_PATH = os.path.join(CKPT_DIR, "training_report.json")


def count_procs(pattern: str) -> int:
    try:
        out = subprocess.check_output(["pgrep", "-f", pattern], text=True)
        return len([line for line in out.strip().splitlines() if line.strip()])
    except subprocess.CalledProcessError:
        return 0
    except Exception:
        return 0


def ascii_bar(frac: float, width: int = 24) -> str:
    frac = max(0.0, min(1.0, float(frac)))
    filled = int(round(frac * width))
    return "[" + ("#" * filled) + ("-" * (width - filled)) + "]"


def fmt_duration(sec: float) -> str:
    sec = max(0, int(sec))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}h {m:02d}m {s:02d}s"


def render_snapshot() -> str:
    lines = []
    n_train = count_procs("my_bot_rl/train.py")
    n_workers = count_procs("worker_collector.py")
    n_gz = count_procs("gz sim")

    state_str = "RUNNING" if n_train > 0 else "STOPPED / IDLE"
    lines.append("=" * 78)
    lines.append(
        f" my_bot_rl Live Training Monitor | Status: {state_str} "
        f"(train={n_train}, workers={n_workers}, gz_sim={n_gz})"
    )
    lines.append("=" * 78)

    if not os.path.exists(STATUS_PATH):
        lines.append(f" Waiting for {STATUS_PATH} (no episode completed yet)...")
        lines.append("=" * 78)
        return "\n".join(lines)

    try:
        with open(STATUS_PATH, "r", encoding="utf-8") as f:
            st = json.load(f)
    except Exception as exc:
        lines.append(f" Reading {STATUS_PATH}: {exc}")
        return "\n".join(lines)

    mtime_age = max(0.0, time.time() - os.path.getmtime(STATUS_PATH))
    ep = st.get("td3_episode", 0)
    elapsed = st.get("elapsed_wall_sec", 0.0)
    buf = st.get("buffer_transitions", 0)
    it = st.get("grad_updates", 0)
    gs = st.get("goal_smoothing", None)

    lines.append(
        f" Episode: {ep:<6} | Elapsed: {fmt_duration(elapsed)} | "
        f"Last update: {st.get('timestamp', '?')} ({mtime_age:.0f}s ago)"
    )
    lines.append(
        f" Replay Buffer: {buf:,} / 60,000 transitions | Gradient Updates: {it:,}"
    )

    c_phase = st.get("curriculum_phase", None)
    if c_phase is not None:
        max_ph = st.get("max_curriculum_phase", 5)
        sr25 = st.get("phase_sr25_pct", 0.0)
        n25 = st.get("phase_sr25_count", 0)
        t_on = "ON" if st.get("teacher_enabled", int(c_phase) <= 2) else "OFF (Pure RL)"
        dw = st.get("dagger_weight", 0.0)
        lines.append(
            f" Curriculum: Phase {c_phase}/{max_ph} | Phase SR25: {sr25:5.1f}% ({n25}/25 -> 80%) | "
            f"Teacher: {t_on} (dw={dw:.2f})"
        )

    if gs is not None:
        sharpness = max(0.0, min(1.0, 1.0 - (float(gs) / 0.10)))
        done_tag = " [BASELINE REACHED - EXPLORATION DONE]" if float(gs) <= 1e-4 else ""
        lines.append(
            f" Goal Smoothing: s={float(gs):.3f} (0.100->0.000, -0.003/ep) | Sharpening: {ascii_bar(sharpness, 16)} "
            f"{sharpness*100:5.1f}%{done_tag}"
        )

    lines.append("-" * 78)

    sr10 = st.get("last_10_success_rate_pct", 0.0)
    t_comp = st.get("last_10_avg_sim_time_completed_s", None)
    t_all = st.get("last_10_avg_sim_time_all_s", 0.0)
    t_comp_str = f"{t_comp:.2f}s" if t_comp is not None else "N/A"

    # Also check longer-window trend from training_report.json if available
    sr50_str = ""
    if os.path.exists(REPORT_PATH):
        try:
            with open(REPORT_PATH, "r", encoding="utf-8") as rf:
                rep = json.load(rf).get("td3_episodes", [])
            if len(rep) >= 20:
                first_w = rep[:20]
                last_w = rep[-min(50, len(rep)):]
                sr_first = 100.0 * sum(1 for e in first_w if e.get("reason") == "goal_reached") / len(first_w)
                sr_last = 100.0 * sum(1 for e in last_w if e.get("reason") == "goal_reached") / len(last_w)
                sr50_str = f" | First 20: {sr_first:.0f}% -> Last {len(last_w)}: {sr_last:.1f}%"
        except Exception:
            pass

    lines.append(
        f" Success Rate (Last 10): {sr10:5.1f}% {ascii_bar(sr10/100.0, 15)}{sr50_str}"
    )
    lines.append(
        f" Avg Maze Time (Last 10): {t_comp_str} (completed) / {t_all:.2f}s (all 10)"
    )

    m = st.get("last_metrics", {})
    attn = st.get("attention", {})
    tlt_pct = attn.get("tilt_pct", 0.0)
    lines.append(
        f" 3-Vec Critic Q : Goal={m.get('q_goal_mean', 0.0):+.3f}  "
        f"Tilt={m.get('q_tilt_mean', 0.0):+.3f}  "
        f"Prox={m.get('q_prox_mean', 0.0):+.3f}  (Comb={m.get('q1_mean', 0.0):+.3f})"
    )
    lines.append(
        f" Losses         : L_Q={m.get('critic_loss', 0.0):.4f}  "
        f"L_pred={m.get('l_pred', 0.0):.4f}  "
        f"L_smooth={m.get('l_smooth', 0.0):.4f}  "
        f"L_BC={m.get('bc_loss', 0.0):.4f}"
    )
    lines.append(
        f" Layer-2 Attn   : Visual={attn.get('visual_pct', 0.0):.1f}%  "
        f"LADAR={attn.get('lidar_pct', 0.0):.1f}%  "
        f"Goal={attn.get('goal_pct', 0.0):.1f}%  "
        f"Tilt={tlt_pct:.1f}%"
    )
    lines.append("-" * 78)
    lines.append(" Recent 10 Episodes (w0):")
    lines.append("   Ep    Start  Outcome        SimTime   WallTime   GoalDist")

    for e in st.get("last_10_episodes", []):
        mark = "WIN " if e.get("success") == 1 else "FAIL"
        reason = e.get("reason", "?")
        s_idx = e.get("start_idx", "-")
        lines.append(
            f"   #{e.get('ep', 0):<4} S#{s_idx:<3} {mark} ({reason:<12}) "
            f"{e.get('sim_time_s', 0.0):>5.1f}s    "
            f"{e.get('rollout_wall_s', 0.0):>5.2f}s     "
            f"{e.get('dist', 0.0):>5.2f}m"
        )
    lines.append("=" * 78)
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Live monitor for my_bot_rl training")
    parser.add_argument("--once", action="store_true", help="Print status once and exit")
    parser.add_argument("--interval", type=float, default=2.0, help="Refresh interval in seconds")
    args = parser.parse_args()

    if args.once:
        print(render_snapshot())
        return

    try:
        while True:
            snap = render_snapshot()
            sys.stdout.write("\033[2J\033[H" + snap + "\n (Press Ctrl+C to exit monitor; training continues in background)\n")
            sys.stdout.flush()
            time.sleep(max(0.5, args.interval))
    except KeyboardInterrupt:
        print("\nExited monitor.")


if __name__ == "__main__":
    main()
