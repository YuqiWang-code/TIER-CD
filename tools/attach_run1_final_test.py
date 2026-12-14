#!/usr/bin/env python
"""Attach the completed final-test results to an already frozen manifest.

Task-book rule: the freeze manifest is written *before* any strict test, and may
afterwards only be updated with an independent final-test status — never by
rewriting the frozen checkpoints, hashes or selection numbers.

For every ``checkpoints[]`` entry this records whether a matching
``test_metrics.json`` exists (same checkpoint path, protocol=strict,
split=test), its F1, and flips ``test_pending`` accordingly. Refuses to touch a
checkpoint whose test JSON points at a different checkpoint.

Usage: python tools/attach_run1_final_test.py [--apply]
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

FREEZE = Path("/home/yqwang/projects/TIER-CD/docs/已归档的想法和快照/v0_baseline/Run1_C1_freeze.json")
OUT_ROOT = Path("/home/yqwang/outputs/TIER-CD/v0_baseline")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()

    manifest = json.loads(FREEZE.read_text(encoding="utf-8"))
    missing = []
    summary = []
    for entry in manifest["checkpoints"]:
        test_json = OUT_ROOT / entry["run"] / entry["dataset"] / "test_metrics.json"
        if not test_json.is_file():
            missing.append(entry["run"])
            entry["test_pending"] = True
            continue
        d = json.loads(test_json.read_text(encoding="utf-8"))
        if Path(d["checkpoint"]) != Path(entry["checkpoint"]):
            raise SystemExit(f"{entry['run']} 的 test JSON checkpoint 与冻结清单不一致")
        if d.get("protocol") != "strict" or d.get("split") != "test":
            raise SystemExit(f"{entry['run']} 的 test JSON 不是 strict/test：{d.get('protocol')}/{d.get('split')}")
        if d["epoch"] != entry["best_epoch"]:
            raise SystemExit(f"{entry['run']} 的 test epoch 与冻结 best_epoch 不一致")
        entry["test_pending"] = False
        entry["final_test"] = {
            "path": str(test_json),
            "f1": round(d["metrics"]["f1"], 6),
            "iou": round(d["metrics"]["iou"], 6),
            "kappa": round(d["metrics"]["kappa"], 6),
            "epoch": d["epoch"],
            "num_images": d["num_images"],
        }
        summary.append((entry["role"], entry["run"], entry["dataset"], entry["final_test"]["f1"]))

    manifest["final_test_attached_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    manifest["final_test_note"] = (
        "冻结后按 test_final_all.sh 每 checkpoint 只测一次；已存在且同协议/同 checkpoint 的 test JSON 复用"
    )
    if missing:
        print("尚未测试：", ", ".join(missing))
    for role, run, ds, f1 in summary:
        print(f"{role:3s} {run:32s} {ds:13s} F1={f1*100:.2f}")
    if not args.apply:
        print("[dry-run] 加 --apply 写回 manifest")
        return 0
    FREEZE.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print("写回", FREEZE)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
