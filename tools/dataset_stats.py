#!/usr/bin/env python3
"""统计变化检测数据集划分、文件完整性与变化像素比例（服务器上运行）。

依赖：Pillow、numpy。用法：
    python tools/dataset_stats.py --root /share_datasets/CD
    python tools/dataset_stats.py --root /share_datasets/CD --json /tmp/stats.json
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

DATASETS = ["CDD-CD-256", "LEVIR-CD-256", "SYSU-CD-256", "WHU-CD-256"]
SPLITS = ["train", "val", "test"]


def read_list(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8") as fh:
        return [ln.strip() for ln in fh if ln.strip()]


def one_label(args: tuple[str, int]) -> tuple[int, int, int, int]:
    """返回 (有效像素数, 变化像素数, label 唯一值个数, 错误码)。"""
    path, threshold = args
    try:
        arr = np.asarray(Image.open(path).convert("L"))
    except Exception:
        return 0, 0, 0, 1
    changed = int((arr >= threshold).sum())
    return int(arr.size), changed, int(np.unique(arr).size), 0


def scan_split(ds_dir: Path, split: str, threshold: int, workers: int) -> dict:
    list_path = ds_dir / "list" / f"{split}.txt"
    if not list_path.is_file():
        return {"split": split, "error": f"missing list {list_path}"}
    names = read_list(list_path)
    out = {
        "split": split,
        "count": len(names),
        "missing": 0,
        "read_errors": 0,
        "pixels": 0,
        "changed": 0,
        "label_levels_hist": {},
    }
    jobs = []
    for name in names:
        paths = {k: ds_dir / k / name for k in ("A", "B", "label")}
        missing = [k for k, p in paths.items() if not p.is_file()]
        if missing:
            out["missing"] += 1
            continue
        jobs.append((str(paths["label"]), threshold))
    # 额外统计目录实际文件数，确认 list 覆盖完整
    out["dir_counts"] = {k: sum(1 for _ in (ds_dir / k).iterdir()) for k in ("A", "B", "label") if (ds_dir / k).is_dir()}

    if jobs:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for size, changed, levels, err in pool.map(one_label, jobs, chunksize=64):
                out["read_errors"] += err
                out["pixels"] += size
                out["changed"] += changed
                if levels:
                    out["label_levels_hist"][str(levels)] = out["label_levels_hist"].get(str(levels), 0) + 1
    total = out["pixels"]
    out["change_ratio_pct"] = round(100.0 * out["changed"] / total, 4) if total else None
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="/share_datasets/CD")
    parser.add_argument("--datasets", nargs="*", default=DATASETS)
    parser.add_argument("--splits", nargs="*", default=SPLITS)
    parser.add_argument("--threshold", type=int, default=128, help="label 灰度 >= 该值记为变化（CDD 的 JPEG label 必须用 128）")
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--json", default=None)
    args = parser.parse_args()

    root = Path(args.root)
    report: dict = {"root": str(root), "threshold": args.threshold, "datasets": {}}
    for ds in args.datasets:
        ds_dir = root / ds
        if not ds_dir.is_dir():
            print(f"跳过：{ds_dir} 不存在", file=sys.stderr)
            continue
        report["datasets"][ds] = {}
        for split in args.splits:
            res = scan_split(ds_dir, split, args.threshold, args.workers)
            report["datasets"][ds][split] = res
            ratio = res.get("change_ratio_pct")
            print(
                f"{ds:14s} {split:5s} files={res.get('count', 0):6d} missing={res.get('missing', 0):3d} "
                f"err={res.get('read_errors', 0):3d} change={ratio if ratio is not None else 'n/a'}%"
            )

    print("\n| 数据集 | 总数 | train/val/test | 缺失 | 读取错误 | train | val | test |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for ds, splits in report["datasets"].items():
        counts = "/".join(str(splits.get(s, {}).get("count", 0)) for s in ("train", "val", "test"))
        total = sum(splits.get(s, {}).get("count", 0) for s in ("train", "val", "test"))
        missing = sum(splits.get(s, {}).get("missing", 0) for s in ("train", "val", "test"))
        errs = sum(splits.get(s, {}).get("read_errors", 0) for s in ("train", "val", "test"))
        ratios = []
        for s in ("train", "val", "test"):
            r = splits.get(s, {}).get("change_ratio_pct")
            ratios.append(f"{r:.3f}%" if r is not None else "-")
        print(f"| {ds} | {total} | {counts} | {missing} | {errs} | " + " | ".join(ratios) + " |")

    if args.json:
        Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nJSON 已写入 {args.json}")


if __name__ == "__main__":
    main()
