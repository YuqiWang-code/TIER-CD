#!/usr/bin/env python3
"""汇总 v1_tier 各臂的验证集结果（只读 train_log.csv 与 config.json）。

输出每个 run 的 best val F1 / 对应 IoU / best epoch、tail-20 平均 F1、
tail-20 相对 best 的跌幅（pp）；同数据集同种子的 B 臂存在时再给出 delta（pp）。
只读验证集日志，不读取 test_metrics.json。

用法：
  python tools/summarize_v1_val.py --outputs-root /home/yqwang/outputs/TIER-CD/v1_tier
  python tools/summarize_v1_val.py --outputs-root ... --json out.json
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys

ARMS = ["B", "I", "E", "IE", "I_NOPRED", "I_NOINTERV", "E_WEIGHT", "E_NOCF"]


def load_run(run_dir: str):
    logs = glob.glob(os.path.join(run_dir, "*", "train_log.csv"))
    if not logs:
        return None
    log = logs[0]
    run_dir_canon = os.path.dirname(log)
    canon = os.path.basename(run_dir_canon)
    with open(log, encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        return None
    pts = [(int(float(r["epoch"])), float(r["f1"]), float(r["iou"])) for r in rows]
    best = max(pts, key=lambda x: x[1])
    tail = pts[-20:]
    tail_mean = sum(x[1] for x in tail) / len(tail)
    cfg = {}
    cfg_path = os.path.join(run_dir_canon, "config.json")
    if os.path.exists(cfg_path):
        try:
            cfg = json.load(open(cfg_path, encoding="utf-8"))
        except Exception:
            pass
    summ = {}
    sp = os.path.join(run_dir_canon, "summary.json")
    if os.path.exists(sp):
        try:
            summ = json.load(open(sp, encoding="utf-8"))
        except Exception:
            pass
    return {
        "run": os.path.basename(run_dir),
        "canonical": canon,
        "epochs": len(pts),
        "best_epoch": best[0],
        "best_f1": best[1],
        "best_iou": best[2],
        "tail20_f1": tail_mean,
        "tail20_drop_pp": (best[1] - tail_mean) * 100.0,
        "summary": summ,
        "config": cfg,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs-root", default="/home/yqwang/outputs/TIER-CD/v1_tier")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    root = args.outputs_root
    results = []
    for name in sorted(os.listdir(root)):
        d = os.path.join(root, name)
        if not os.path.isdir(d) or not name.startswith("Run1_"):
            continue
        r = load_run(d)
        if r:
            parts = name.split("_")
            r["arm"] = parts[1]
            r["dataset"] = parts[2]
            r["seed"] = parts[3].replace("seed", "")
            results.append(r)
    if not results:
        print("no runs found under", root)
        return 1
    ref = {(r["dataset"], r["seed"]): r for r in results if r["arm"] == "B"}
    hdr = f"{'run':38s} {'ep':>4s} {'best_ep':>7s} {'bestF1':>7s} {'IoU':>6s} {'tail20':>7s} {'drop':>6s} {'dF1':>6s} {'dIoU':>6s}  modes"
    print(hdr)
    print("-" * len(hdr))
    order = {a: i for i, a in enumerate(ARMS)}
    for r in sorted(results, key=lambda x: (x["dataset"], int(x["seed"]), order.get(x["arm"], 99))):
        b = ref.get((r["dataset"], r["seed"]))
        df1 = (r["best_f1"] - b["best_f1"]) * 100 if b and b is not r else None
        diou = (r["best_iou"] - b["best_iou"]) * 100 if b and b is not r else None
        f = lambda v: f"{v:+6.2f}" if v is not None else "      "
        cfg = r["config"]
        mode = f"ictpd={cfg.get('ictpd_mode', '?')} ecsr={cfg.get('ecsr_mode', '?')} proto={cfg.get('protocol', '?')} tfm={cfg.get('tfm_mode', '?')}"
        print(
            f"{r['run']:38s} {r['epochs']:4d} {r['best_epoch']:7d} {r['best_f1']*100:7.2f} {r['best_iou']*100:6.2f} "
            f"{r['tail20_f1']*100:7.2f} {r['tail20_drop_pp']:6.2f} {f(df1)} {f(diou)}  {mode}"
        )
    if args.json:
        json.dump(results, open(args.json, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
        print("wrote", args.json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
