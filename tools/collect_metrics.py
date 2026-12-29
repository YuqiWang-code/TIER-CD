#!/usr/bin/env python3
"""从 outputs/ 的 train_log.csv 汇总指标，写入 docs/experiment_metrics.xlsx。

用法：
    python tools/collect_metrics.py                 # 扫描 outputs/ 下全部版本
    python tools/collect_metrics.py --version v0_baseline --dry-run
    python tools/collect_metrics.py --xlsx docs/experiment_metrics.xlsx

协议：
- test-as-val（Run0）：取日志中 F1 最高的 epoch，与该 run 保存 best 的规则一致；
- strict：日志只用于 val 选模记录；正式 test 指标必须来自同目录 test_metrics.json
  （由 models/test.py 在冻结 checkpoint 上生成）。没有 final test 时写 strict-val 行，
  备注 "final test pending"，不与正式 test 表混淆；
- v1_tier Run3–Run10 的行额外校验运行名、impl_version、协议、种子与模式组合，
  防止把别的 Run 或错误 impl 的输出混进指标表；
- Run7–Run10 只收录有完整 200 轮 strict-val 记录且配对通过的正式分支；
- 同一 (Version, Run, Dataset) 重复执行会更新原行；
- 默认只读本地 outputs/，先执行
  `python tools/server_sync.py download outputs --source-abs //home/yqwang/outputs/TIER-CD`。
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import openpyxl

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from models.metrics import metrics_from_counts  # noqa: E402

RUN3_RE = re.compile(
    r"^Run3_(?P<arm>[A-Z0-9_]+)_(?P<ds>levir|whu|sysu|cdd)_seed(?P<seed>[0-9]+)_strict$"
)
EXPECTED_RUN3_IMPL = "run3-router-1"
RUN4_RE = re.compile(
    r"^Run4_(?P<arm>[A-Z0-9_]+)_(?P<ds>levir|whu|sysu|cdd)_seed(?P<seed>[0-9]+)_strict$"
)
EXPECTED_RUN4_IMPL = "run4-router-1"
RUN4_ARM_MODES = {
    "B": ("off", "off", "off"),
    "A": ("v3", "off", "off"),
    "I4": ("v3", "v4_full", "off"),
    "E4_POINT": ("off", "off", "v4_point"),
    "E4": ("off", "off", "v4_full"),
}
RUN5_RE = re.compile(
    r"^Run5_(?P<arm>[A-Z0-9_]+)_(?P<ds>levir|whu|sysu|cdd)_seed(?P<seed>[0-9]+)_strict$"
)
EXPECTED_RUN5_IMPL = "run5-evidence-1"
RUN5_ARM_MODES = {
    "B": ("off", "off", "off"),
    "P": ("off", "off", "v4_point"),
    "R": ("off", "off", "v5_region"),
    "E5": ("off", "off", "v5_full"),
    "I5": ("off", "v5_full", "v5_evidence"),
    "R_NOPROTECT": ("off", "off", "v5_noprotect"),
    "E5_RANDOM": ("off", "off", "v5_random"),
    "I5_SHUFFLE": ("off", "v5_shuffle", "v5_evidence"),
    "I5_NOINTERV": ("off", "v5_no_interv", "v5_evidence"),
    "I5_E5": ("off", "v5_full", "v5_joint"),
}
RUN6_RE = re.compile(
    r"^Run6_(?P<arm>ALL|E|I|B)_(?P<label>LEVIR|SYSU)_seed(?P<seed>[0-9]+)_strict$"
)
PAIRED_RE = re.compile(
    r"^Run(?P<generation>[789]|10)_(?P<arm>ALL|E|I|B)_(?P<label>LEVIR|SYSU|WHU|CDD)_seed(?P<seed>42)_strict$"
)
EXPECTED_RUN6_IMPL = "run6-evidence-1"
RUN6_LABEL_DATASET = {
    "LEVIR": "LEVIR-CD-256",
    "SYSU": "SYSU-CD-256",
}
RUN6_ARM_MODES = {
    "ALL": ("off", "v6_full", "v6_full"),
    "E": ("off", "off", "v6_full"),
    "I": ("off", "v6_full", "off"),
    "B": ("off", "off", "off"),
}
RUN6_ARM_WEIGHTS = {
    "ALL": (0.025, 0.025),
    "E": (0.0, 0.025),
    "I": (0.025, 0.0),
    "B": (0.0, 0.0),
}
HEADERS = [
    "Version", "Run", "Dataset", "Protocol", "Seed", "Best Epoch",
    "Recall", "Precision", "OA", "F1", "IoU", "Kappa",
    "Params 部署(M)", "Params 训练(M)", "FLOPs(G)", "输入尺寸",
    "Checkpoint 路径", "日志路径", "日期", "备注",
]


def _run3_meta(version: str, run: str) -> dict | None:
    """Return parsed Run3 run-name parts for strict v1_tier Run3 rows, else None."""
    if version != "v1_tier":
        return None
    m = RUN3_RE.match(run or "")
    return m.groupdict() if m else None


def _run4_meta(version: str, run: str) -> dict | None:
    """Return parsed Run4 run-name parts for strict v1_tier Run4 rows, else None."""
    if version != "v1_tier":
        return None
    m = RUN4_RE.match(run or "")
    return m.groupdict() if m else None


def _run5_meta(version: str, run: str) -> dict | None:
    """Return parsed Run5 run-name parts for strict v1_tier Run5 rows, else None."""
    if version != "v1_tier":
        return None
    m = RUN5_RE.match(run or "")
    return m.groupdict() if m else None


def _run6_meta(version: str, run: str) -> dict | None:
    """Return parsed Run6 run-name parts for strict v1_tier Run6 rows, else None."""
    if version != "v1_tier":
        return None
    m = RUN6_RE.match(run or "")
    return m.groupdict() if m else None


def _check_run3_identity(version: str, run: str, dataset: str, parsed: dict, cfg: dict, summary: dict) -> None:
    """Validate Run3 strict-val rows before they reach the xlsx table."""
    meta = _run3_meta(version, run)
    if not meta:
        return
    if cfg.get("version") != "v1_tier":
        raise RuntimeError(f"{run}: config.version={cfg.get('version')!r}, need 'v1_tier'")
    if cfg.get("run") != run:
        raise RuntimeError(f"{run}: config.run={cfg.get('run')!r} != run dir {run!r}")
    if cfg.get("protocol") != "strict":
        raise RuntimeError(f"{run}: config.protocol={cfg.get('protocol')!r}, need 'strict'")
    if str(cfg.get("seed", "")) != meta["seed"]:
        raise RuntimeError(f"{run}: config.seed={cfg.get('seed')!r} != run seed {meta['seed']}")
    if cfg.get("dataset") != dataset:
        raise RuntimeError(f"{run}: config.dataset={cfg.get('dataset')!r} != {dataset!r}")
    if cfg.get("impl_version") != EXPECTED_RUN3_IMPL:
        raise RuntimeError(
            f"{run}: config.impl_version={cfg.get('impl_version')!r}, need {EXPECTED_RUN3_IMPL!r}"
        )
    if summary:
        if summary.get("run") != run:
            raise RuntimeError(f"{run}: summary.run={summary.get('run')!r} != run dir {run!r}")
        if summary.get("protocol") != "strict":
            raise RuntimeError(f"{run}: summary.protocol={summary.get('protocol')!r}, need 'strict'")
        sb = summary.get("best_f1")
        if sb is not None and abs(float(sb) - float(parsed["f1"])) > 1e-4:
            raise RuntimeError(
                f"{run}: summary.best_f1={sb!r} != train_log max f1={parsed['f1']!r}"
            )


def _check_run4_identity(version: str, run: str, dataset: str, parsed: dict, cfg: dict, summary: dict) -> None:
    """Validate Run4 strict-val rows before they reach the xlsx table."""
    meta = _run4_meta(version, run)
    if not meta:
        return
    if cfg.get("version") != "v1_tier":
        raise RuntimeError(f"{run}: config.version={cfg.get('version')!r}, need 'v1_tier'")
    if cfg.get("run") != run:
        raise RuntimeError(f"{run}: config.run={cfg.get('run')!r} != run dir {run!r}")
    if cfg.get("protocol") != "strict":
        raise RuntimeError(f"{run}: config.protocol={cfg.get('protocol')!r}, need 'strict'")
    if str(cfg.get("seed", "")) != meta["seed"]:
        raise RuntimeError(f"{run}: config.seed={cfg.get('seed')!r} != run seed {meta['seed']}")
    if cfg.get("dataset") != dataset:
        raise RuntimeError(f"{run}: config.dataset={cfg.get('dataset')!r} != {dataset!r}")
    if cfg.get("impl_version") != EXPECTED_RUN4_IMPL:
        raise RuntimeError(
            f"{run}: config.impl_version={cfg.get('impl_version')!r}, need {EXPECTED_RUN4_IMPL!r}"
        )
    expected_modes = RUN4_ARM_MODES.get(meta["arm"])
    if expected_modes is not None:
        actual = (
            cfg.get("router_mode"),
            cfg.get("ictpd_mode"),
            cfg.get("ecsr_mode"),
        )
        if actual != expected_modes:
            raise RuntimeError(
                f"{run}: modes (router, ictpd, ecsr)={actual}, need {expected_modes} for arm {meta['arm']}"
            )
    if summary:
        if summary.get("run") != run:
            raise RuntimeError(f"{run}: summary.run={summary.get('run')!r} != run dir {run!r}")
        if summary.get("protocol") != "strict":
            raise RuntimeError(f"{run}: summary.protocol={summary.get('protocol')!r}, need 'strict'")
        sb = summary.get("best_f1")
        if sb is not None and abs(float(sb) - float(parsed["f1"])) > 1e-4:
            raise RuntimeError(
                f"{run}: summary.best_f1={sb!r} != train_log max f1={parsed['f1']!r}"
            )


def _check_run5_identity(version: str, run: str, dataset: str, parsed: dict, cfg: dict, summary: dict) -> None:
    """Validate Run5 strict-val rows before they reach the xlsx table."""
    meta = _run5_meta(version, run)
    if not meta:
        return
    if cfg.get("version") != "v1_tier":
        raise RuntimeError(f"{run}: config.version={cfg.get('version')!r}, need 'v1_tier'")
    if cfg.get("run") != run:
        raise RuntimeError(f"{run}: config.run={cfg.get('run')!r} != run dir {run!r}")
    if cfg.get("protocol") != "strict":
        raise RuntimeError(f"{run}: config.protocol={cfg.get('protocol')!r}, need 'strict'")
    if str(cfg.get("seed", "")) != meta["seed"]:
        raise RuntimeError(f"{run}: config.seed={cfg.get('seed')!r} != run seed {meta['seed']}")
    if cfg.get("dataset") != dataset:
        raise RuntimeError(f"{run}: config.dataset={cfg.get('dataset')!r} != {dataset!r}")
    if cfg.get("impl_version") != EXPECTED_RUN5_IMPL:
        raise RuntimeError(
            f"{run}: config.impl_version={cfg.get('impl_version')!r}, need {EXPECTED_RUN5_IMPL!r}"
        )
    expected_modes = RUN5_ARM_MODES.get(meta["arm"])
    if expected_modes is not None:
        actual = (
            cfg.get("router_mode"),
            cfg.get("ictpd_mode"),
            cfg.get("ecsr_mode"),
        )
        if actual != expected_modes:
            raise RuntimeError(
                f"{run}: modes (router, ictpd, ecsr)={actual}, need {expected_modes} for arm {meta['arm']}"
            )
    if summary:
        if summary.get("run") != run:
            raise RuntimeError(f"{run}: summary.run={summary.get('run')!r} != run dir {run!r}")
        if summary.get("protocol") != "strict":
            raise RuntimeError(f"{run}: summary.protocol={summary.get('protocol')!r}, need 'strict'")
        sb = summary.get("best_f1")
        if sb is not None and abs(float(sb) - float(parsed["f1"])) > 1e-4:
            raise RuntimeError(
                f"{run}: summary.best_f1={sb!r} != train_log max f1={parsed['f1']!r}"
            )


def _check_run6_identity(version: str, run: str, dataset: str, parsed: dict, cfg: dict, summary: dict) -> None:
    """Runs 6–10 use strict validation with dataset-specific control branches."""
    meta = _run6_meta(version, run)
    phase = run.split("_", 1)[0]
    paired = version == "v1_tier" and phase in ("Run7", "Run8", "Run9", "Run10")
    c10 = phase == "Run10"
    if paired:
        match = PAIRED_RE.fullmatch(run)
        if not match or cfg.get(f"{phase.lower()}_prefix") or parsed.get("eval_split") != "val":
            raise RuntimeError(f"{run}: expected a {phase} strict-val branch")
        if c10 and (cfg.get("architecture") != "C10" or cfg.get("run10_raw")):
            raise RuntimeError(f"{run}: expected a C10 main branch")
        meta = match.groupdict()
        if c10:
            ema = dict(start=5, update_every=10, decay=0.99, validation="ema") if meta["label"] == "SYSU" else None
            if cfg.get("sysu_ema") != ema:
                raise RuntimeError(f"{run}: unexpected SYSU EMA settings")
        if not summary.get("finished") or summary.get("epochs") != 200 or parsed.get("strict_val_epochs") != 200:
            raise RuntimeError(f"{run}: incomplete {phase} strict-val history")
        prefix = f"{phase}_PREFIX_{meta['label']}_seed42_strict"
        if (summary.get("prefix_run") != prefix or not summary.get("pairing_ok")
                or summary.get("best_epoch") != parsed["best_epoch"] or summary.get("best_f1") != parsed["f1"]):
            raise RuntimeError(f"{run}: inconsistent {phase} pairing or best result")
    if not meta:
        return
    expected_dataset = f"{meta['label']}-CD-256" if c10 else RUN6_LABEL_DATASET.get(meta["label"])
    if expected_dataset is None or dataset != expected_dataset:
        raise RuntimeError(
            f"{run}: run label {meta['label']} expects dataset {expected_dataset!r}, got {dataset!r}"
        )
    if cfg.get("version") != "v1_tier":
        raise RuntimeError(f"{run}: config.version={cfg.get('version')!r}, need 'v1_tier'")
    if cfg.get("run") != run:
        raise RuntimeError(f"{run}: config.run={cfg.get('run')!r} != run dir {run!r}")
    if cfg.get("protocol") != "strict":
        raise RuntimeError(f"{run}: config.protocol={cfg.get('protocol')!r}, need 'strict'")
    if str(cfg.get("seed", "")) != meta["seed"]:
        raise RuntimeError(f"{run}: config.seed={cfg.get('seed')!r} != run seed {meta['seed']}")
    if cfg.get("dataset") != dataset:
        raise RuntimeError(f"{run}: config.dataset={cfg.get('dataset')!r} != {dataset!r}")
    expected_impl = {"Run7": "run7-evidence-1", "Run8": "run8-evidence-2",
                     "Run9": "run9-evidence-1", "Run10": "run10-evidence-2"}.get(phase, EXPECTED_RUN6_IMPL)
    if phase in ("Run8", "Run9", "Run10") and summary.get("impl_version") != expected_impl:
        raise RuntimeError(f"{run}: summary.impl_version must be {expected_impl}")
    if cfg.get("impl_version") != expected_impl:
        raise RuntimeError(
            f"{run}: config.impl_version={cfg.get('impl_version')!r}, need {expected_impl!r}"
        )
    arm = meta["arm"]
    expected_modes = RUN6_ARM_MODES[arm]
    if paired:
        expected_modes = tuple(f"v{meta['generation']}_full" if m == "v6_full" else m for m in expected_modes)
    actual = (cfg.get("router_mode"), cfg.get("ictpd_mode"), cfg.get("ecsr_mode"))
    if actual != expected_modes:
        raise RuntimeError(
            f"{run}: modes (router, ictpd, ecsr)={actual}, need {expected_modes} for arm {arm}"
        )
    want_i, want_e = RUN6_ARM_WEIGHTS[arm]
    if c10:
        want_i = 0.02 if want_i else 0.0
        want_e = 0.02 if want_e else 0.0
    elif paired and want_i:
        want_i = 0.008
    if abs(float(cfg.get("ictpd_weight", 0.0)) - want_i) > 1e-12:
        raise RuntimeError(f"{run}: config.ictpd_weight={cfg.get('ictpd_weight')!r}, need {want_i} for arm {arm}")
    if abs(float(cfg.get("ecsr_weight", 0.0)) - want_e) > 1e-12:
        raise RuntimeError(f"{run}: config.ecsr_weight={cfg.get('ecsr_weight')!r}, need {want_e} for arm {arm}")
    if cfg.get("innovation_policy") != "pulse":
        raise RuntimeError(f"{run}: config.innovation_policy={cfg.get('innovation_policy')!r}, need 'pulse'")
    for key, want in (
        ("innovation_start", 5),
        ("innovation_ramp", 5),
        ("innovation_decay_start", 60 if c10 else 30),
        ("innovation_end", 120 if c10 else 60),
        ("ecsr_student_start", 5),
        ("ictpd_student_start", 5 if c10 else 10),
        ("evidence_start", 5 if c10 else 10),
    ):
        if cfg.get(key) != want:
            raise RuntimeError(f"{run}: config.{key}={cfg.get(key)!r}, need {want} for {expected_impl}")
    if summary:
        if summary.get("run") != run:
            raise RuntimeError(f"{run}: summary.run={summary.get('run')!r} != run dir {run!r}")
        if summary.get("protocol") != "strict":
            raise RuntimeError(f"{run}: summary.protocol={summary.get('protocol')!r}, need 'strict'")
        sb = summary.get("best_f1")
        if sb is not None and abs(float(sb) - float(parsed["f1"])) > 1e-4:
            raise RuntimeError(
                f"{run}: summary.best_f1={sb!r} != train_log max f1={parsed['f1']!r}"
            )


def parse_log(csv_path: Path) -> dict | None:
    with csv_path.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        return None
    def _counts(row: dict) -> tuple[int, int, int, int] | None:
        keys = ("tp", "fp", "fn", "tn")
        if any(row.get(k) in (None, "") for k in keys):
            return None
        vals = []
        for k in keys:
            try:
                v = int(row[k])
            except (TypeError, ValueError) as exc:
                raise RuntimeError(f"{csv_path}: row epoch={row.get('epoch')} has non-integer {k}={row.get(k)!r}") from exc
            if v < 0:
                raise RuntimeError(f"{csv_path}: row epoch={row.get('epoch')} has negative {k}={v}")
            vals.append(v)
        return tuple(vals)  # type: ignore[return-value]

    def _row_score(row: dict) -> float:
        counts = _counts(row)
        if counts is not None:
            return float(metrics_from_counts(*counts)["f1"])
        return float(row.get("f1") or 0)

    best = max(rows, key=_row_score)
    counts = _counts(best)
    if counts is not None:
        metrics = metrics_from_counts(*counts)
    else:
        metrics = {
            k: float(best[k])
            for k in ("recall", "precision", "oa", "f1", "iou", "kappa")
        }
    return {
        "best_epoch": int(best["epoch"]),
        "strict_val_epochs": len(rows) if all(
            row.get("epoch") == str(i) and row.get("protocol") == "strict" and row.get("eval_split") == "val"
            and all(row.get(k) for k in ("tp", "fp", "fn", "tn")) for i, row in enumerate(rows)
        ) else None,
        "recall": metrics["recall"],
        "precision": metrics["precision"],
        "oa": metrics["oa"],
        "f1": metrics["f1"],
        "iou": metrics["iou"],
        "kappa": metrics["kappa"],
        "last_epoch": int(rows[-1]["epoch"]),
        "protocol": best.get("protocol") or "",
        "eval_split": best.get("eval_split") or "",
    }


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _check_strict_test(ds_dir: Path, test_json: dict, summary: dict, cfg: dict) -> None:
    """Reject stale/mismatched final-test JSON before it reaches the metrics table."""
    if test_json.get("protocol") != "strict":
        raise RuntimeError(f"{ds_dir}: test_metrics protocol={test_json.get('protocol')}, need strict")
    ckpt = str(test_json.get("checkpoint", ""))
    best = str(summary.get("best_checkpoint", ""))
    if best and os.path.abspath(ckpt) != os.path.abspath(best):
        raise RuntimeError(f"{ds_dir}: test checkpoint {ckpt} != summary best {best}")
    if test_json.get("epoch") != summary.get("best_epoch"):
        raise RuntimeError(
            f"{ds_dir}: test epoch {test_json.get('epoch')} != summary best_epoch {summary.get('best_epoch')}"
        )
    data_root = Path(cfg.get("data_root", "/share_datasets/CD"))
    list_path = data_root / ds_dir.name / "list" / "test.txt"
    if list_path.is_file():
        n_lines = sum(1 for line in list_path.open(encoding="utf-8") if line.strip())
        if int(test_json.get("num_images", -1)) != n_lines:
            raise RuntimeError(f"{ds_dir}: test num_images={test_json.get('num_images')} != list {n_lines}")
        crop = int(cfg.get("crop_size", 256))
        total = int(test_json.get("total_pixels", 0))
        if total != n_lines * crop ** 2:
            raise RuntimeError(f"{ds_dir}: total_pixels={total} inconsistent with {n_lines} images @ {crop}")
    verify = test_json.get("deploy_verify") or {}
    if verify and verify.get("passed") is False:
        raise RuntimeError(f"{ds_dir}: deploy verification failed: {verify}")


def _training_date(log: Path) -> str:
    """Use the paired training task's Beijing date, independent of the download time."""
    run = log.parent.parent.name
    if meta := PAIRED_RE.fullmatch(run):
        phase = run.split("_", 1)[0]
        if phase == "Run10" and meta["label"] in ("WHU", "CDD"):
            phase += "_extension"
        queue = _json(log.parents[2] / f"{phase}_queue_state.json")
        for task in queue.get("tasks", []):
            if task["kind"] == "train" and task["run"] == run and task["status"] == "completed":
                end = datetime.fromisoformat(task["finished_utc"].replace("Z", "+00:00"))
                return end.astimezone(timezone(timedelta(hours=8))).date().isoformat()
    return datetime.fromtimestamp(log.stat().st_mtime).date().isoformat()


def build_record(ds_dir: Path, log: Path, parsed: dict, cfg: dict, comp: dict) -> dict:
    version, run = ds_dir.parent.parent.name, ds_dir.parent.name
    dataset = ds_dir.name
    ckpt_root = cfg.get("ckpt_root", "/share_datasets/yqwang/checkpoints/TIER-CD").rstrip("/")
    planned = int(cfg.get("epochs", parsed["last_epoch"] + 1) or parsed["last_epoch"] + 1)
    seed = cfg.get("seed", "")
    protocol = cfg.get("protocol", "test-as-val")
    test_json = _json(ds_dir / "test_metrics.json")
    summary = _json(ds_dir / "summary.json")
    _check_run3_identity(version, run, dataset, parsed, cfg, summary)
    _check_run4_identity(version, run, dataset, parsed, cfg, summary)
    _check_run5_identity(version, run, dataset, parsed, cfg, summary)
    _check_run6_identity(version, run, dataset, parsed, cfg, summary)

    if protocol == "strict" and test_json.get("split") == "test":
        _check_strict_test(ds_dir, test_json, summary, cfg)
        metrics = test_json["metrics"]
        ckpt_path = test_json.get("checkpoint") or summary.get("best_checkpoint", "")
        record_protocol = "strict-test"
        best_epoch = test_json.get("epoch", parsed["best_epoch"])
        note = f"epochs={parsed['last_epoch'] + 1}/{planned}; final test on val-selected best"
        if parsed["eval_split"]:
            note += f"; val select split={parsed['eval_split']}"
    elif protocol == "strict":
        metrics = {k: parsed[k] for k in ("recall", "precision", "oa", "f1", "iou", "kappa")}
        best_name = f"{dataset}_best_F1={parsed['f1']:.4f}.pth"
        ckpt_path = summary.get("best_checkpoint") or f"{ckpt_root}/{version}/{run}/{dataset}/{best_name}"
        record_protocol = "strict-val"
        best_epoch = parsed["best_epoch"]
        note = f"epochs={parsed['last_epoch'] + 1}/{planned}; final test pending"
    else:
        metrics = {k: parsed[k] for k in ("recall", "precision", "oa", "f1", "iou", "kappa")}
        best_name = f"{dataset}_best_F1={parsed['f1']:.4f}.pth"
        ckpt_path = f"{ckpt_root}/{version}/{run}/{dataset}/{best_name}"
        record_protocol = "test-as-val"
        best_epoch = parsed["best_epoch"]
        note = f"epochs={parsed['last_epoch'] + 1}/{planned}; test-as-val (optimistic)"

    if _run3_meta(version, run) is not None:
        arm = _run3_meta(version, run)["arm"]
        note += (
            f"; Run3 arm={arm} impl={cfg.get('impl_version', '')}"
            f" router={cfg.get('router_mode', '')}"
            f" ictpd={cfg.get('ictpd_mode', '')} ecsr={cfg.get('ecsr_mode', '')}"
        )
    if _run4_meta(version, run) is not None:
        arm = _run4_meta(version, run)["arm"]
        note += (
            f"; Run4 arm={arm} impl={cfg.get('impl_version', '')}"
            f" router={cfg.get('router_mode', '')}"
            f" ictpd={cfg.get('ictpd_mode', '')} ecsr={cfg.get('ecsr_mode', '')}"
        )
    if _run5_meta(version, run) is not None:
        arm = _run5_meta(version, run)["arm"]
        note += (
            f"; Run5 arm={arm} impl={cfg.get('impl_version', '')}"
            f" router={cfg.get('router_mode', '')}"
            f" ictpd={cfg.get('ictpd_mode', '')} ecsr={cfg.get('ecsr_mode', '')}"
        )
    if version == "v1_tier" and (meta := PAIRED_RE.match(run) or RUN6_RE.match(run)):
        arm = meta["arm"]
        note += (
            f"; {run.split('_')[0]} arm={arm} impl={cfg.get('impl_version', '')}"
            f" router={cfg.get('router_mode', '')}"
            f" ictpd={cfg.get('ictpd_mode', '')} ecsr={cfg.get('ecsr_mode', '')}"
        )
        if run.startswith("Run10_"):
            note += " architecture=C10"

    deploy_m = comp.get("deploy_params_m", comp.get("params_m", ""))
    train_m = comp.get("train_params_m", comp.get("params_m", ""))
    return {
        "Version": version,
        "Run": run,
        "Dataset": dataset,
        "Protocol": record_protocol,
        "Seed": seed,
        "Best Epoch": best_epoch,
        "Recall": round(metrics["recall"], 4),
        "Precision": round(metrics["precision"], 4),
        "OA": round(metrics["oa"], 4),
        "F1": round(metrics["f1"], 4),
        "IoU": round(metrics["iou"], 4),
        "Kappa": round(metrics["kappa"], 4),
        "Params 部署(M)": round(deploy_m, 4) if deploy_m != "" else "",
        "Params 训练(M)": round(train_m, 4) if train_m != "" else "",
        "FLOPs(G)": round(comp["flops_g"], 3) if comp.get("flops_g") else "",
        "输入尺寸": comp.get("input_size", 256),
        "Checkpoint 路径": ckpt_path,
        "日志路径": str(log.relative_to(ROOT)).replace("\\", "/") if log.is_relative_to(ROOT) else str(log),
        "日期": _training_date(log),
        "备注": note,
    }


def collect(output_root: Path, version: str | None) -> list[dict]:
    records: list[dict] = []
    for log in sorted(output_root.glob("*/*/*/train_log.csv")):
        ds_dir = log.parent
        ver_dir = ds_dir.parent.parent
        if version and ver_dir.name != version:
            continue
        if ver_dir.name == "v1_tier" and ds_dir.parent.name.startswith(
                ("Run7_PREFIX_", "Run8_PREFIX_", "Run9_PREFIX_", "Run10_PREFIX_", "Run10_RAW_")):
            continue
        parsed = parse_log(log)
        if not parsed:
            continue
        cfg = _json(ds_dir / "config.json")
        comp = _json(ds_dir / "complexity.json")
        try:
            records.append(build_record(ds_dir, log, parsed, cfg, comp))
        except RuntimeError as exc:
            print(f"跳过不一致记录 {log}: {exc}", file=sys.stderr)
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
            for r in range(2, ws.max_row + 1):
                if not ws.cell(r, 1).value:
                    row = r
                    break
            if row is None:
                row = ws.max_row + 1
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
    cols = ["Version", "Run", "Dataset", "Protocol", "F1", "IoU", "Kappa", "OA", "Best Epoch"]
    widths = {c: max(len(c), *(len(str(r[c])) for r in records)) for c in cols}
    print("| " + " | ".join(c.ljust(widths[c]) for c in cols) + " |")
    print("|" + "|".join("-" * (widths[c] + 2) for c in cols) + "|")
    for r in records:
        print("| " + " | ".join(str(r[c]).ljust(widths[c]) for c in cols) + " |")
    if not args.dry_run:
        write_xlsx(Path(args.xlsx), records)


if __name__ == "__main__":
    main()
