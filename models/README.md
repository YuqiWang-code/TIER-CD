# models/ —— TIER-CD 代码

所有模型、数据、训练、测试代码都放在本目录，每次迭代直接在这里修改（历史版本通过 `docs/已归档的想法和快照/` 的代码快照与 Git 提交回溯）。

## 当前结构（v1_tier, 2026-12-14）

```text
models/
├─ __init__.py
├─ model.py                  # TIERBaseline + TFM(Concat+1×1) + FusionBlock + TwoInputWrapper
├─ backbones/
│  ├─ __init__.py
│  └─ mobilenetv2.py         # torchvision MobileNetV2 features，4 尺度，共享权重
├─ losses/
│  ├─ __init__.py
│  └─ lovasz.py              # binary Lovász hinge（logit margin）
├─ innovations/              # v1_tier：训练期辅助模块，部署时完全剥离
│  ├─ common.py              # 子图计时器、逐臂 RNG、InnovationStats
│  ├─ ictpd.py               # 原型语义目标 + 成像干预稳定性 + 三元证据
│  └─ ecsr.py                # 结构选择性反事实修复（教师 5,787 参数）
├─ data/
│  ├─ __init__.py
│  └─ dataset.py             # A/B/label + list 与 T1/T2/GT 两种布局
├─ metrics.py                # 全局混淆矩阵 → Recall/Precision/OA/F1/IoU/Kappa
├─ complexity.py             # fvcore Params / FLOPs
├─ engine.py                 # DDP、BF16、warmup+cosine、train/eval、checkpoint
├─ train.py                  # torchrun 训练入口，每 epoch test 评估 + 写 CSV
└─ test.py                   # 加载 best/last，输出 test_metrics.json
```

## 入口命令

```bash
# 训练（2 卡；注意 -- 用于分隔 torchrun 与脚本参数）
torchrun --nproc_per_node=2 --master_port=29521 -- models/train.py \
  --dataset LEVIR --version v0_baseline --run Run0_levir_seed42 --seed 42 \
  --epochs 200 --batch-size 16 --workers 8 --eval-workers 4 --eval-batch-size 8 \
  --output-root /home/yqwang/outputs/TIER-CD \
  --ckpt-root /share_datasets/yqwang/checkpoints/TIER-CD --resume auto

# 测试
torchrun --nproc_per_node=2 --master_port=29531 -- models/test.py \
  --dataset LEVIR --version v0_baseline --run Run0_levir_seed42

# v1_tier：四臂与两个消融臂（脚本已固化 C1 配方、strict 协议、单卡全局 batch 16）
bash train_scripts/v1_tier/Run1/prepare_bank.sh SYSU          # K=16 bank（仅 train 划分）
GPUS=0 PORT=29641 bash train_scripts/v1_tier/Run1/train_one.sh I SYSU 42
bash train_scripts/v1_tier/Run1/test_one.sh <RUN> SYSU <best.pth> <sha256>
```

命令行数据集别名：`LEVIR | WHU | SYSU | CDD`，自动映射到 `/share_datasets/CD/*-256` 目录；`canonical_dataset()` 统一写日志/权重路径。

## 约定

- 骨干必须输出 4 个尺度（stride 4/8/16/32），并显式记录预训练权重路径与缺失键；当前 MobileNetV2 加载 312/312、missing=0。
- 部署路径只包含最终推理必需的模块；训练期辅助模块（ICTPD/ECSR）不得进入部署模型的 state_dict 统计。v1_tier 的部署图固定为 2.894018M / 1.062109184G FLOPs，`train.py` 每次启动都复测，漂移即拒绝训练；`test.py --verify-deploy` 再比对部署图与完整模型的 logits（max|diff|≤1e-6）。
- v1_tier 的 `--ictpd-mode/--ecsr-mode` 只允许 `V1_C1` 之外的开关，不改变 C1 配方；`ramp` 在前 5 个 epoch 为 0（只记账不反传）。`train_log.csv` 追加 ictpd/ecsr 分项，另有 `innovation_stats.jsonl` 记录每 epoch 全量统计。
- 任何复杂度数字由 `model_complexity()` 实测生成，写进 `docs/experiment_metrics.xlsx` 与实验记录；fvcore 口径为 1 MAC = 2 FLOPs，输入 256。
- 数据增强只作用于 train；test-as-val 与 strict 协议共用同一套定量指标；label 二值化：LEVIR/WHU/SYSU `>0`、CDD `>=128`。
- checkpoint：best 文件名带 `F1=xxxx`，`last.pth` 保存 optimizer/epoch/best_f1 用于续训；旧 best 自动删除。
- 不在 `models/` 放数据、日志、权重；这些走 `/share_datasets/`、`/home/yqwang/outputs/TIER-CD/`、`/share_datasets/yqwang/checkpoints/TIER-CD/`。
- 当前已知偏差：Lovász 为 logit 版，HAM-CD 为 softmax 概率版，见 `docs/已归档的想法和快照/v0_baseline/HAM-CD_源码核验.md` §2.1；做损失消融时单列。
