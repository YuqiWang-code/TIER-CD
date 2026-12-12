#!/usr/bin/env python3
"""服务器环境与数据 smoke check（在 tiercd 环境中运行）。

检查项：
  1. Python / Torch / CUDA / GPU / BF16；
  2. 四个数据集的 list 与 A/B/label 目录一致性；
  3. MobileNetV2 预训练权重加载；
  4. 骨干 Params / FLOPs（fvcore 可用时）与 256x256 前向；
  5. 输出/权重目录可写。

用法：python tools/smoke_check.py --root /share_datasets/CD
退出码：0 全部通过；1 存在 FAIL。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

RESULTS: list[tuple[str, str, str]] = []  # (level, name, detail)


def record(level: str, name: str, detail: str = "") -> None:
    RESULTS.append((level, name, detail))
    mark = {"PASS": "✓", "WARN": "!", "FAIL": "✗"}.get(level, "-")
    print(f"[{mark}] {level:4s} {name}" + (f" — {detail}" if detail else ""))


def check_torch() -> bool:
    ok = True
    bf16 = False
    try:
        import torch

        record("PASS", "torch", torch.__version__)
        record("PASS", "cuda available", str(torch.cuda.is_available()))
        if not torch.cuda.is_available():
            record("FAIL", "cuda", "unavailable")
            return False
        count = torch.cuda.device_count()
        record("PASS", "gpu count", str(count))
        for i in range(count):
            props = torch.cuda.get_device_properties(i)
            record("PASS", f"gpu{i}", f"{props.name} {props.total_memory / 2**30:.0f}GiB sm_{props.major}{props.minor}")
        bf16 = bool(torch.cuda.is_bf16_supported())
        record("PASS" if bf16 else "WARN", "bf16", str(bf16))
    except Exception as exc:  # noqa: BLE001
        record("FAIL", "torch import", repr(exc))
        ok = False
    if not bf16:
        ok = False
    return ok


def check_datasets(root: Path) -> bool:
    datasets = ["CDD-CD-256", "LEVIR-CD-256", "SYSU-CD-256", "WHU-CD-256"]
    ok = True
    for ds in datasets:
        ds_dir = root / ds
        if not ds_dir.is_dir():
            record("FAIL", f"dataset {ds}", f"不存在：{ds_dir}")
            ok = False
            continue
        counts = {k: sum(1 for _ in (ds_dir / k).iterdir()) for k in ("A", "B", "label") if (ds_dir / k).is_dir()}
        split_sizes: dict[str, int] = {}
        missing_total = 0
        for split in ("train", "val", "test"):
            list_path = ds_dir / "list" / f"{split}.txt"
            if not list_path.is_file():
                record("FAIL", f"{ds}/{split}", "缺少 list")
                ok = False
                continue
            names = [ln.strip() for ln in list_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            missing = sum(1 for n in names if not all((ds_dir / k / n).is_file() for k in ("A", "B", "label")))
            split_sizes[split] = len(names)
            missing_total += missing
            if missing:
                ok = False
                record("FAIL", f"{ds}/{split}", f"list={len(names)} missing={missing}")
            else:
                record("PASS", f"{ds}/{split}", f"list={len(names)}")
        total = sum(split_sizes.values())
        if total != counts.get("label", -1):
            ok = False
            record("FAIL", f"{ds} 划分总数", f"sum(splits)={total} dirs={counts}")
        elif missing_total:
            ok = False
        else:
            record("PASS", f"{ds} 划分总数", f"{total} = train+val+test")
    return ok


def load_checkpoint(path: Path) -> dict:
    """兼容裸 state_dict 与 torchvision 新版 {'state_dict','source'} 包装。"""
    import torch

    state = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "state_dict" in state and isinstance(state["state_dict"], dict):
        state = state["state_dict"]
    return {k.removeprefix("module."): v for k, v in state.items()}


def check_weights(path: Path) -> bool:
    if not path.is_file():
        record("FAIL", "mobilenet_v2 weights", f"不存在：{path}")
        return False
    try:
        state = load_checkpoint(path)
        record("PASS", "mobilenet_v2 weights", f"{path.name} {path.stat().st_size / 1e6:.2f}MB keys={len(state)}")
        return True
    except Exception as exc:  # noqa: BLE001
        record("FAIL", "mobilenet_v2 weights", repr(exc))
        return False


def check_backbone(weight_path: Path) -> bool:
    try:
        import torch
        from torchvision.models import mobilenet_v2

        model = mobilenet_v2(weights=None)
        state = load_checkpoint(weight_path)
        if any(k.startswith("features.") for k in state):
            model.load_state_dict(state)
            loaded = "full"
        else:
            model.features.load_state_dict(state)
            loaded = "features-only"
        record("PASS", "state_dict 加载", loaded)
        model.eval()
        total = sum(p.numel() for p in model.parameters())
        feat = sum(p.numel() for p in model.features.parameters())
        record("PASS", "mobilenet_v2 params", f"all={total/1e6:.4f}M features={feat/1e6:.4f}M")
        x = torch.randn(2, 3, 256, 256)
        with torch.no_grad():
            feats = [[]]

            def hook(_m, _i, out):
                feats[0].append(tuple(out.shape))

            model.features.register_forward_hook(hook)
            model.features(x)
            record("PASS", "forward 2x3x256", str(feats[0]))
        try:
            from fvcore.nn import FlopCountAnalysis

            class Branch(torch.nn.Module):
                def __init__(self, f):
                    super().__init__()
                    self.f = f

                def forward(self, a, b):
                    return self.f(a), self.f(b)

            flops = FlopCountAnalysis(Branch(model.features), (x, x)).total() / 1e9
            record("PASS", "flops 2x256", f"{flops:.3f}G (fvcore, 双分支 encoder 合计)")
        except Exception as exc:  # noqa: BLE001
            record("WARN", "flops", f"fvcore 不可用或统计失败：{exc!r}")
        return True
    except Exception as exc:  # noqa: BLE001
        record("FAIL", "backbone", repr(exc))
        return False


def check_dirs(paths: list[Path]) -> bool:
    ok = True
    for p in paths:
        try:
            p.mkdir(parents=True, exist_ok=True)
            probe = p / ".smoke_check"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink()
            record("PASS", "writable", str(p))
        except Exception as exc:  # noqa: BLE001
            record("FAIL", "writable", f"{p}: {exc!r}")
            ok = False
    return ok


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="/share_datasets/CD")
    parser.add_argument("--weights", default="/share_datasets/yqwang/pretrained_weight/torchvision/mobilenet_v2-b0353104.pth")
    parser.add_argument("--json", default=None)
    args = parser.parse_args()

    t0 = time.time()
    ok = check_torch()
    ok &= check_datasets(Path(args.root))
    ok &= check_weights(Path(args.weights))
    ok &= check_backbone(Path(args.weights))
    ok &= check_dirs([
        Path("/home/yqwang/outputs/TIER-CD"),
        Path("/share_datasets/yqwang/checkpoints/TIER-CD"),
        Path("/share_datasets/yqwang/pretrained_weight"),
    ])

    fails = sum(1 for lv, _, _ in RESULTS if lv == "FAIL")
    warns = sum(1 for lv, _, _ in RESULTS if lv == "WARN")
    print(f"\n{len(RESULTS)} 项检查：PASS={len(RESULTS)-fails-warns} WARN={warns} FAIL={fails}，耗时 {time.time()-t0:.1f}s")
    if args.json:
        Path(args.json).write_text(
            json.dumps([{"level": lv, "name": n, "detail": d} for lv, n, d in RESULTS], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    sys.exit(0 if ok and fails == 0 else 1)


if __name__ == "__main__":
    main()
