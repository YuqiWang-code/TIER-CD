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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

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
        x = torch.randn(1, 3, 256, 256)
        with torch.no_grad():
            feats = [[]]

            def hook(_m, _i, out):
                feats[0].append(tuple(out.shape))

            model.features.register_forward_hook(hook)
            model.features(x)
            record("PASS", "forward 1x3x256", str(feats[0]))
        try:
            from fvcore.nn import FlopCountAnalysis

            class Branch(torch.nn.Module):
                def __init__(self, f):
                    super().__init__()
                    self.f = f

                def forward(self, a, b):
                    return self.f(a), self.f(b)

            flops = FlopCountAnalysis(Branch(model.features), (x, x)).total() / 1e9
            record("PASS", "flops 双分支 encoder", f"{flops:.3f}G (fvcore, batch=1, 与全模型 1.062G 口径一致)")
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


def check_run1_units(root: Path, weights: Path) -> bool:
    """Run1 代码级自检：模型变体 / 损失 / 增强 / 精确评估 / checkpoint 重建。"""
    ok = True
    try:
        import torch

        from models.build import build_deploy_model, load_deploy_model, load_model
        from models.data import ChangeDetectionDataset
        from models.data.dataset import _strong_augment
        from models.engine import evaluate
        from models.losses import binary_lovasz_loss, binary_lovasz_softmax_loss
        from models.model import TIERBaseline, deploy_state_dict

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        def expect(name, cond, detail=""):
            nonlocal ok
            record("PASS" if cond else "FAIL", name, detail)
            ok &= bool(cond)

        # 1) 四种模型变体前向/反向
        for kwargs in (
            {},
            {"tfm_mode": "diff_mean"},
            {"deep_supervision": True},
            {"joint_encode": True},
            {"tfm_mode": "diff_mean", "deep_supervision": True, "joint_encode": True},
        ):
            torch.manual_seed(0)
            model = TIERBaseline(pretrained=False, **kwargs).to(device).train()
            x1 = torch.randn(2, 3, 256, 256, device=device)
            x2 = torch.randn(2, 3, 256, 256, device=device)
            out = model(x1, x2)
            main = out[0] if isinstance(out, tuple) else out
            loss = main.float().mean()
            if isinstance(out, tuple):
                loss = loss + out[1][0].mean() + out[1][1].mean()
            loss.backward()
            expect(f"model {kwargs or 'run0'}", tuple(main.shape) == (2, 2, 256, 256), str(tuple(main.shape)))

        # 2) diff_mean 时相交换一致性、joint_encode 与两次编码数值一致
        model = TIERBaseline(pretrained=False, tfm_mode="diff_mean").to(device).eval()
        with torch.no_grad():
            a = model(x1, x2)
            b = model(x2, x1)
        expect("diff_mean swap", torch.allclose(a.float(), b.float(), atol=1e-5), f"max={float((a - b).abs().max()):.2e}")
        model = TIERBaseline(pretrained=False, joint_encode=True).to(device).eval()
        plain = TIERBaseline(pretrained=False).to(device).eval()
        plain.load_state_dict(model.state_dict())
        with torch.no_grad():
            j = model(x1, x2)
            p = plain(x1, x2)
        expect("joint_encode eval", torch.allclose(j.float(), p.float(), atol=1e-5), f"max={float((j - p).abs().max()):.2e}")

        # 3) 深监督部署权重过滤与 strict 加载
        ds_model = TIERBaseline(pretrained=False, deep_supervision=True).to(device)
        state = deploy_state_dict(ds_model.state_dict())
        deploy = build_deploy_model({"deep_supervision": True}).to(device)
        deploy.load_state_dict(state, strict=True)
        expect(
            "deploy removes aux",
            not any(k.startswith(("aux2.", "aux3.")) for k in state) and sum(p.numel() for p in deploy.parameters()) < sum(p.numel() for p in ds_model.parameters()),
        )
        ds_model.eval()
        deploy.eval()
        with torch.no_grad():
            expect("deploy logits equal", torch.allclose(ds_model(x1, x2).float(), deploy(x1, x2).float(), atol=1e-5))

        # 4) 损失函数：有限、方向正确、HAM-CD 参考实现数值对齐
        torch.manual_seed(1)
        logits = torch.randn(2, 2, 32, 32, device=device, requires_grad=True)
        labels = torch.randint(0, 2, (2, 32, 32), device=device)
        labels[:, :4, :4] = 255
        for name, fn in (("hinge", binary_lovasz_loss), ("softmax", binary_lovasz_softmax_loss)):
            loss = fn(logits, labels)
            loss.backward()
            expect(f"loss {name}", torch.isfinite(loss).item() and torch.isfinite(logits.grad).all().item(), f"{float(loss):.4f}")
            logits.grad = None
        full_bg = torch.zeros(1, 2, 8, 8, device=device)
        full_fg = torch.zeros(1, 2, 8, 8, device=device)
        full_fg[:, 1] = 10.0
        bg_mask = torch.zeros(1, 8, 8, dtype=torch.long, device=device)
        fg_mask = torch.ones(1, 8, 8, dtype=torch.long, device=device)
        expect("loss all-background finite", torch.isfinite(binary_lovasz_softmax_loss(full_bg, bg_mask)).item())
        expect("loss all-foreground finite", torch.isfinite(binary_lovasz_softmax_loss(full_fg, fg_mask)).item())
        expect(
            "loss correct < wrong",
            float(binary_lovasz_softmax_loss(full_fg, fg_mask)) < float(binary_lovasz_softmax_loss(full_bg, fg_mask)),
        )
        # 独立参考实现（HAM-CD 公式，逐步展开）
        prob = logits.detach().float().softmax(1).permute(0, 2, 3, 1).reshape(-1, 2)
        y = labels.reshape(-1)
        valid = y != 255
        prob, y = prob[valid], y[valid]
        losses = []
        for c in range(2):
            fg = (y == c).float()
            if not fg.any():
                continue
            err = (fg - prob[:, c]).abs()
            err_s, perm = torch.sort(err, descending=True)
            p = fg[perm]
            gts = p.sum()
            inter = gts - p.float().cumsum(0)
            union = gts + (1 - p).float().cumsum(0)
            jac = 1.0 - inter / union
            if len(jac) > 1:
                jac[1:] = jac[1:] - jac[:-1]
            losses.append(torch.dot(err_s, jac))
        ref = torch.stack(losses).mean()
        got = binary_lovasz_softmax_loss(logits.detach(), labels)
        expect("lovasz softmax vs HAM-CD ref", abs(float(got) - float(ref)) <= 1e-6, f"{float(got):.8f} vs {float(ref):.8f}")

        # 5) strong 增强输出形状/取值范围
        import numpy as np

        rng = np.random.default_rng(0)
        t1 = (rng.random((256, 256, 3)) * 255).astype(np.uint8)
        t2 = (rng.random((256, 256, 3)) * 255).astype(np.uint8)
        mask = (rng.random((256, 256)) > 0.8).astype(np.uint8)
        a1, a2, am = _strong_augment(t1, t2, mask, 256)
        expect(
            "strong aug",
            a1.shape == (256, 256, 3) and a2.shape == (256, 256, 3) and am.shape == (256, 256) and set(np.unique(am)).issubset({0, 1, 255}),
            f"mask values={sorted(np.unique(am).tolist())}",
        )

        # 6) 精确评估：奇数样本不重复、不丢样本
        ds = ChangeDetectionDataset(root, "CDD", "val", train=False, limit=33)
        m = evaluate(TIERBaseline(pretrained=False).to(device), ds, device, batch_size=8, num_workers=0, amp=False)
        expect("evaluate exact 33", m["num_images"] == 33 and m["total_pixels"] == 33 * 256 * 256, f"images={m['num_images']}")

        # 7) checkpoint 重建 + 部署加载（临时文件）
        tmp = Path("/tmp/tiercd_smoke_ckpt.pth") if sys.platform != "win32" else Path("C:/Windows/Temp/tiercd_smoke_ckpt.pth")
        torch.save({"model": ds_model.state_dict(), "args": {"deep_supervision": True}, "epoch": 0}, tmp)
        rebuilt, ck = load_model(tmp, device=device)
        d2, _ = load_deploy_model(tmp, device=device)
        rebuilt.eval()
        d2.eval()
        with torch.no_grad():
            expect("checkpoint rebuild", torch.allclose(rebuilt(x1, x2).float(), ds_model(x1, x2).float(), atol=1e-5))
            expect("deploy checkpoint load", torch.allclose(d2(x1, x2).float(), deploy(x1, x2).float(), atol=1e-5))
        tmp.unlink(missing_ok=True)
    except Exception as exc:  # noqa: BLE001
        record("FAIL", "run1 units", repr(exc))
        ok = False
    return ok


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="/share_datasets/CD")
    parser.add_argument("--weights", default="/share_datasets/yqwang/pretrained_weight/torchvision/mobilenet_v2-b0353104.pth")
    parser.add_argument("--json", default=None)
    parser.add_argument("--skip-units", action="store_true", help="跳过 Run1 代码级单测（仅做环境/数据检查）")
    args = parser.parse_args()

    t0 = time.time()
    ok = check_torch()
    ok &= check_datasets(Path(args.root))
    ok &= check_weights(Path(args.weights))
    ok &= check_backbone(Path(args.weights))
    if not args.skip_units:
        ok &= check_run1_units(Path(args.root), Path(args.weights))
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
