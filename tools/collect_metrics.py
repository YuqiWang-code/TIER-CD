#!/usr/bin/env python3
"""从 outputs/ 的 train_log.csv 汇总最佳指标，写入 docs/experiment_metrics.xlsx。

用法：
    python tools/collect_metrics.py                 # 扫描 outputs/ 下全部版本
    python tools/collect_metrics.py --version v0_baseline --dry-run
    python tools/collect_metrics.py --xlsx docs/experiment_metrics.xlsx

说明：
- 每行取 test-as-val 中 F1 最高的 epoch（与训练代码保存 best 的规则一致）；
- 同一 (Version, Run, Dataset) 重复执行会更新原行，不会重复追加；
- 默认只读本地 outputs/，先执行
  `python tools/server_sync.py download outputs --source-abs //home/yqwang/outputs/TIER-CD`
  同步日志；
- 复杂度取同目录 complexity.json；部署/训练参数量当前相同（无训练期辅助模块）。
"""
from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import openpyxl

ROOT = Path(__file__).resolve().parents[1]
HEADERS = [
    "Version", "Run", "Dataset", "Protocol", "Seed", "Best Epoch",
    "Recall", "Precision", "OA", "F1", "IoU", "Kappa",
    "Params 部署(M)", "Params 训练(M)", "FLOPs(G)", "输入尺寸",
    "Checkpoint 路径", "日志路径", "日期", "备注",
]
F1_COL = 9  # train_log.csv 的 f1 列（0-based）


def parse_log(csv_path: Path) -> dict | None:
    with csv_path.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        return None
    best = max(rows, key=lambda r: float(r.get("f1") or 0))
    return {
        "best_epoch": int(best["epoch"]),
        "recall": float(best["recall"]),
        "precision": float(best["precision"]),
        "oa": float(best["oa"]),
        "f1": float(best["f1"]),
        "iou": float(best["iou"]),
        "kappa": float(best["kappa"]),
        "lr_backbone": best.get("lr_backbone"),
        "lr_head": best.get("lr_head"),
        "last_epoch": int(rows[-1]["epoch"]),
    }


def collect(output_root: Path, version: str | None) -> list[dict]:
    records: list[dict] = []
    for log in sorted(output_root.glob("*/*/*/train_log.csv")):
        ds_dir = log.parent
        run_dir = ds_dir.parent
        ver_dir = run_dir.parent
        if version and ver_dir.name != version:
            continue
        cfg_path = ds_dir / "config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
        comp_path = ds_dir / "complexity.json"
        comp = json.loads(comp_path.read_text(encoding="utf-8")) if comp_path.exists() else {}
        parsed = parse_log(log)
        if not parsed:
            continue
        dataset = ds_dir.name
        ckpt_root = cfg.get("ckpt_root", "/share_datasets/yqwang/checkpoints/TIER-CD").rstrip("/")
        best_name = f"{dataset}_best_F1={parsed['f1']:.4f}.pth"
        records.append({
            "Version": ver_dir.name,
            "Run": run_dir.name,
            "Dataset": dataset,
            "Protocol": "test-as-val",
            "Seed": cfg.get("seed", ""),
            "Best Epoch": parsed["best_epoch"],
            "Recall": round(parsed["recall"], 4),
            "Precision": round(parsed["precision"], 4),
            "OA": round(parsed["oa"], 4),
            "F1": round(parsed["f1"], 4),
            "IoU": round(parsed["iou"], 4),
            "Kappa": round(parsed["kappa"], 4),
            "Params 部署(M)": comp.get("params_m", ""),
            "Params 训练(M)": comp.get("params_m", ""),
            "FLOPs(G)": round(comp["flops_g"], 3) if comp.get("flops_g") else "",
            "输入尺寸": comp.get("input_size", 256),
            "Checkpoint 路径": f"{ckpt_root}/{ver_dir.name}/{run_dir.name}/{dataset}/{best_name}",
            "日志路径": str(log.relative_to(ROOT)).replace("\\", "/") if log.is_relative_to(ROOT) else str(log),
            "日期": datetime.fromtimestamp(log.stat().st_mtime).strftime("%Y-%m-%d"),
            "备注": f"last_epoch={parsed['last_epoch']}/200",
        })
    return records


def write_xlsx(xlsx: Path, records: list[dict]) -> None:
    wb = openpyxl.load_workbook(xlsx)
    ws = wb["实验指标"]
    existing: dict[tuple, int] = {}
    for r in range(2, ws.max_row + 1):
        key = (ws.cell(r, 1).value, ws.cell(r, 2).value, ws.cell(r, 3).value)
        if key[0]:
            existing[key] = r
    changed = 0
    for rec in records:
        key = (rec["Version"], rec["Run"], rec["Dataset"])
        row = existing.get(key)
        if row is None:
            row = ws.max_row + 1 if ws.cell(ws.max_row, 1).value else 2
            # 找到第一行空行
            for r in range(2, ws.max_row + 1):
                if not ws.cell(r, 1).value:
                    row = r
                    break
            existing[key] = row
        for c, header in enumerate(HEADERS, start=1):
            ws.cell(row, c, rec.get(header, ""))
        changed += 1
    wb.save(xlsx)
    print(f"写入 {xlsx}：{changed} 行（共 {len(records)} 条记录）")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-root", default=str(ROOT / "outputs"))
    parser.add_argument("--xlsx", default=str(ROOT / "docs/experiment_metrics.xlsx"))
    parser.add_argument("--version", default=None)
    parser.add_argument("--dry-run", action="store_true", help="只打印，不写 xlsx")
    args = parser.parse_args()

    records = collect(Path(args.output_root), args.version)
    if not records:
        raise SystemExit("没有找到 train_log.csv，请先同步 outputs/")
    cols = ["Version", "Run", "Dataset", "F1", "IoU", "Kappa", "OA", "Best Epoch"]
    widths = {c: max(len(c), *(len(str(r[c])) for r in records)) for c in cols}
    print("| " + " | ".join(c.ljust(widths[c]) for c in cols) + " |")
    print("|" + "|".join("-" * (widths[c] + 2) for c in cols) + "|")
    for r in records:
        print("| " + " | ".join(str(r[c]).ljust(widths[c]) for c in cols) + " |")
    if not args.dry_run:
        write_xlsx(Path(args.xlsx), records)


if __name__ == "__main__":
    main()
