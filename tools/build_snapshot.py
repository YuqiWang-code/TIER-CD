#!/usr/bin/env python
"""Generate an archive snapshot: one txt = metrics table + ``models/`` sources.

Follows ``docs/已归档的想法和快照/README.md``:

1. 版本号、日期、Git commit、一句话变更说明；
2. ``docs/experiment_metrics.xlsx`` 中该版本的全部结果（文本表格）；
3. ``models/`` 下所有源码（按路径排序，``===== 文件路径 =====`` 分隔）；
4. 关键配置与训练脚本要点（冻结清单里的真实 flag/复杂度 + 训练入口命令）。

Usage:
    python tools/build_snapshot.py --version v0.1 --metrics-version v0_baseline
"""
from __future__ import annotations

import argparse
import subprocess
import unicodedata
from datetime import datetime
from pathlib import Path

import openpyxl

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "docs" / "已归档的想法和快照"
MODELS = ROOT / "models"
FREEZE = ARCHIVE / "v0_baseline" / "Run1_C1_freeze.json"
TRAIN_ENTRY = ROOT / "train_scripts" / "v0_baseline" / "Run1" / "train_one.sh"

METRIC_COLS = ["Run", "Dataset", "Protocol", "Seed", "Best Epoch",
               "Recall", "Precision", "OA", "F1", "IoU", "Kappa"]
EXTRA_COLS = ["Params 部署(M)", "Params 训练(M)", "FLOPs(G)", "输入尺寸", "Checkpoint 路径", "备注"]
PCT = {"Recall", "Precision", "OA", "F1", "IoU", "Kappa"}


def width(text: str) -> int:
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)


def pad(text: str, w: int, align: str = "left") -> str:
    gap = w - width(text)
    return (" " * gap + text) if align == "right" else (text + " " * gap)


def render_table(headers: list[str], rows: list[list[str]], aligns: list[str]) -> str:
    widths = [max(width(h), *(width(r[i]) for r in rows)) if rows else width(h)
              for i, h in enumerate(headers)]
    sep = "-+-".join("-" * w for w in widths)
    out = [" | ".join(pad(h, widths[i], "left") for i, h in enumerate(headers)), sep]
    for r in rows:
        out.append(" | ".join(pad(r[i], widths[i], aligns[i]) for i in range(len(headers))))
    return "\n".join(out)


def read_metrics(version: str) -> list[dict]:
    wb = openpyxl.load_workbook(ROOT / "docs" / "experiment_metrics.xlsx", data_only=True)
    ws = wb["实验指标"]
    headers = [c.value for c in next(ws.iter_rows(min_row=1, max_row=1))]
    records = []
    for row in ws.iter_rows(min_row=2, values_only=True):
        rec = dict(zip(headers, row))
        if rec.get("Version") == version and rec.get("Run"):
            records.append(rec)
    if not records:
        raise SystemExit(f"xlsx 中没有 Version={version} 的记录")
    return records


def fmt(rec: dict) -> dict:
    out = {}
    for key in METRIC_COLS:
        val = rec.get(key)
        if key in PCT and isinstance(val, (int, float)):
            out[key] = f"{val * 100:.2f}"
        else:
            out[key] = "" if val is None else str(val)
    for key in EXTRA_COLS:
        val = rec.get(key)
        if key == "Checkpoint 路径" and val:
            val = Path(str(val)).name
        out[key] = "" if val is None else str(val)
    return out


def git_commit() -> tuple[str, str]:
    try:
        short = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                               capture_output=True, text=True, check=True).stdout.strip()
        full = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                              capture_output=True, text=True, check=True).stdout.strip()
        return short, full
    except Exception:  # noqa: BLE001 - snapshot must not fail on a missing git
        return "unknown", "unknown"


def model_sources() -> list[Path]:
    files = [p for p in MODELS.rglob("*")
             if p.is_file() and p.suffix in {".py", ".md"} and "__pycache__" not in p.parts]
    return sorted(files, key=lambda p: p.relative_to(ROOT).as_posix())


def build(version: str, metrics_version: str, summary: str, day: str,
          section_file: Path | None = None) -> str:
    commit, commit_full = git_commit()
    records = read_metrics(metrics_version)
    rows = [fmt(r) for r in records]

    head = [
        f"TIER-CD {version} 代码 + 指标快照",
        "=" * 60,
        "",
        f"版本号      : {version}",
        f"指标版本    : {metrics_version}",
        f"生成日期    : {day}",
        f"Git commit  : {commit} ({commit_full})",
        f"变更说明    : {summary}",
        f"生成命令    : python tools/build_snapshot.py --version {version} --metrics-version {metrics_version}",
        "",
        "说明：本文件由 tools/build_snapshot.py 从 docs/experiment_metrics.xlsx 与 models/ 直接生成，",
        "      生成后不再修改；新迭代另起新快照。权重、日志、事件文件不在此快照内。",
        "",
    ]

    # 2. 指标
    metrics_lines = ["", "=" * 60, f"第 2 部分  指标（{metrics_version}，共 {len(rows)} 行）", "=" * 60, ""]
    metrics_lines.append("口径说明：test-as-val = 在 test 上选 best（Run0 历史口径，不参与均值）；"
                         "strict-val = 只用 val 选模、尚无正式 test；strict-test = 冻结后在 test 上测一次。")
    metrics_lines.append("")
    main_headers = METRIC_COLS
    aligns = ["left", "left", "left", "right", "right"] + ["right"] * 6
    main_rows = [[r[h] for h in main_headers] for r in rows]
    metrics_lines.append("【主表：六项指标】")
    metrics_lines.append(render_table(main_headers, main_rows, aligns))
    metrics_lines.append("")
    extra_headers = EXTRA_COLS
    extra_aligns = ["right", "right", "right", "right", "left", "left"]
    extra_rows = [[r[h] for h in extra_headers] for r in rows]
    metrics_lines.append("【附表：复杂度与出处】")
    metrics_lines.append(render_table(extra_headers, extra_rows, extra_aligns))
    metrics_lines.append("")

    # 3. models 源码
    src_lines = ["", "=" * 60, "第 3 部分  models/ 源码", "=" * 60, ""]
    for path in model_sources():
        rel = path.relative_to(ROOT).as_posix()
        src_lines.append("=" * 70)
        src_lines.append(f"===== {rel} =====")
        src_lines.append("=" * 70)
        src_lines.append(path.read_text(encoding="utf-8", errors="replace").rstrip("\n"))
        src_lines.append("")

    # 4. 配置与训练脚本要点
    cfg_lines = ["", "=" * 60, "第 4 部分  关键配置与训练脚本要点", "=" * 60, ""]
    if section_file is not None:
        cfg_lines.append(section_file.read_text(encoding="utf-8").rstrip("\n"))
        cfg_lines.append("")
        return "\n".join(head + metrics_lines + src_lines + cfg_lines) + "\n"
    if FREEZE.is_file():
        import json
        d = json.loads(FREEZE.read_text(encoding="utf-8"))
        cfg_lines.append(f"C1 冻结清单：{FREEZE.relative_to(ROOT).as_posix()}")
        cfg_lines.append(f"训练 commit：{d.get('training_commit')}")
        cfg_lines.append(f"输入尺寸    ：{d.get('input_size')}  protocol={d.get('protocol')}  world_size={d.get('world_size')}")
        cfg_lines.append(f"配方 flag   ：{' '.join(d.get('flags_argv', []))}")
        cpx = d.get("complexity", {})
        cfg_lines.append(f"复杂度      ：params {cpx.get('params_m')} M，training params {cpx.get('train_params_m')} M，{cpx.get('flops_g')} GFLOPs")
        enc = d.get("encoder_weights", {})
        cfg_lines.append(f"预训练权重  ：{enc.get('path')}")
        cfg_lines.append(f"              sha256={enc.get('sha256')}")
        cfg_lines.append("")
        cfg_lines.append("阶段判定：")
        p2 = d.get("phase2_sysu_seed_confirmation", {})
        cfg_lines.append(f"  SYSU 三种子 Val 配对 mean Δ={p2.get('mean_delta_best')} (±{p2.get('std_delta_best')})，"
                         f"tail20 Δ={p2.get('mean_delta_tail20')}，passed={p2.get('passed')}")
        p3 = d.get("phase3_four_dataset", {})
        cfg_lines.append(f"  四数据集 Val macro Δ={p3.get('macro_delta')}（C1 {p3.get('macro_c1')} vs R0 {p3.get('macro_r0')}），"
                         f"passed={p3.get('passed')}")
        cfg_lines.append("")
        cfg_lines.append("各 run 的 config/log 出处：")
        for e in d.get("checkpoints", []):
            cfg_lines.append(f"  {e['run']:32s} {e['dataset']:13s} best_ep={e['best_epoch']:3d} "
                             f"valF1={e['best_val_f1']:.4f} {e.get('config')}")
        cfg_lines.append("")
    if TRAIN_ENTRY.is_file():
        cfg_lines.append(f"训练入口：{TRAIN_ENTRY.relative_to(ROOT).as_posix()}（全文）")
        cfg_lines.append("-" * 70)
        cfg_lines.append(TRAIN_ENTRY.read_text(encoding="utf-8").rstrip("\n"))
        cfg_lines.append("-" * 70)
        cfg_lines.append("")
    cfg_lines.append("复现要点：")
    cfg_lines.append("  1) conda activate tiercd；GPUS=0 NPROC=1 走单卡 batch16，GPUS 不设走双卡 2×8；")
    cfg_lines.append("  2) 正式 test 读冻结清单，每 checkpoint 只测一次：bash train_scripts/v0_baseline/Run1/test_final_all.sh（C1）/ ROLE=R0 同脚本；")
    cfg_lines.append("  3) 指标入表：python tools/collect_metrics.py --version v0_baseline；")
    cfg_lines.append("  4) 评估协议：val 选模，冻结后 test 一次，Val 与 test 口径不混算。")
    cfg_lines.append("")

    return "\n".join(head + metrics_lines + src_lines + cfg_lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="v0.1")
    ap.add_argument("--metrics-version", default="v0_baseline")
    ap.add_argument("--summary", default="Run1 定稿：C1（diff_mean + basic + hinge）冻结，四数据集 strict-test 完成")
    ap.add_argument("--date", default=datetime.now().strftime("%Y%m%d"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--section-file", default=None, help="替换第 4 部分的手写文本文件（UTF-8）")
    args = ap.parse_args()

    out = Path(args.out) if args.out else ARCHIVE / f"{args.version}_models_metrics_snapshot_{args.date}.txt"
    section_file = Path(args.section_file) if args.section_file else None
    text = build(args.version, args.metrics_version, args.summary, args.date, section_file)
    out.write_text(text, encoding="utf-8", newline="\n")
    print(f"写入 {out}（{len(text.encode('utf-8')) / 1024:.1f} KiB，{text.count(chr(10))} 行）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
