"""Markdown table of the Stage-0 check results (result_<variant>.json from stage0_check.py)."""

import json
import os
import sys

d = sys.argv[1] if len(sys.argv) > 1 else "/tmp/stereo_synth"
variants = [v for v in ("spec", "linear", "fixed") if os.path.exists(os.path.join(d, f"result_{v}.json"))]
res = {v: json.load(open(os.path.join(d, f"result_{v}.json"))) for v in variants}

rows = [
    ("parameters", lambda r: f"{r['params']:,}"),
    ("EPE, D̃ (1/4-res px) — gate ≤ 0.35", lambda r: f"{r['test']['EPE_px']:.3f}"),
    ("EPE, soft-argmax D̂ (px)", lambda r: f"{r['test']['EPE_dhat_px']:.3f}"),
    ("outliers > 3 px (1/4 res) — gate ≤ 4 %", lambda r: f"{100 * r['test']['outlier_gt3px']:.2f} %"),
    ("outliers > 0.75 px (= 3 px full res)", lambda r: f"{100 * r['test']['outlier_gt0.75px(=3px full-res)']:.1f} %"),
    ("foreground MAE, Z ≤ 2 m — gate ≤ 4.5 cm", lambda r: f"{100 * r['test']['fgMAE_m(Z<=2)']:.1f} cm"),
    ("MAE 0.24–0.6 m", lambda r: f"{100 * r['test']['MAE_m[0.24,0.6)']:.1f} cm"),
    ("MAE 0.6–1.2 m", lambda r: f"{100 * r['test']['MAE_m[0.6,1.2)']:.1f} cm"),
    ("MAE 1.2–2.0 m", lambda r: f"{100 * r['test']['MAE_m[1.2,2.0)']:.1f} cm"),
    ("median relative depth error", lambda r: f"{100 * r['test']['median_rel_err']:.1f} %"),
    ("exp(−0.5 Z) MAE — gate ≤ 0.025", lambda r: f"{r['test']['expZ_MAE']:.4f}"),
    ("latency, batch 1, FP32 1660 Ti — gate ≤ 2.5 ms", lambda r: f"{r['latency_ms_fp32_bs1']:.2f} ms"),
    ("non-finite loss steps", lambda r: f"{r['history'][-1]['nonfinite_steps']}"),
    ("max gradient norm (any epoch)", lambda r: f"{max(h['grad_norm_max'] for h in r['history']):.1f}"),
    ("gate passed", lambda r: ", ".join(k.split('_')[0] for k, ok in r["gate"].items() if ok) or "none"),
]
print("| held-out test (2,000 pairs) | " + " | ".join(f"`{v}`" for v in variants) + " |")
print("|---|" + "---|" * len(variants))
for name, fn in rows:
    print(f"| {name} | " + " | ".join(fn(res[v]) for v in variants) + " |")
print()
for v in variants:
    h = res[v]["history"]
    print(v, "val EPE by epoch 5/10/20/30/40:",
          [round(h[i - 1]["val"]["EPE_px"], 3) for i in (5, 10, 20, 30, 40) if i <= len(h)],
          "| dead features max:", round(max(x["val"]["dead_feature_frac"] for x in h), 4),
          "| loss first/last:", round(h[0]["loss"], 3), round(h[-1]["loss"], 3))
