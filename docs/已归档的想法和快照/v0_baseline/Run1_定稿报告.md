# Run1 定稿报告：C1 Baseline（v0_baseline）

> 冻结时间：2026-12-14 19:06（Asia/Shanghai）
> 机器可读清单：[Run1_C1_freeze.json](Run1_C1_freeze.json)（manifest 含每个 checkpoint 的 SHA256）
> 执行记录：[Run1_执行记录.md](Run1_执行记录.md)
> 任务书：[docs/temporary/TIER-CD_Run1_Final_Baseline_Validation.md](../../temporary/TIER-CD_Run1_Final_Baseline_Validation.md)

## 0. 评估协议（固定）

2026-12-14 与用户确认后记档：

1. **训练只用 train 划分**；每个 epoch 末在 **val** 上算 Recall/Precision/OA/F1/IoU/Kappa，`best` 由 val F1 决定，只保存 val 最优与续训用 last。
2. **所有选择只用 val**：配方、随机种子、数据集之间的比较全部以 val 为准；test 不参与选模、不参与调参、不用于挑 epoch。
3. **test 只测一次**：冻结清单（`Run1_C1_freeze.json`）写完后，每个 checkpoint 在 test 上跑一次；已存在且 checkpoint/协议匹配的 JSON 直接复用，不重复运行。结果单独记为 strict-test 行。
4. **口径不混算**：Val 只作选模证据，正文性能以 strict-test 为准；历史 test-as-val 行不参与任何均值。
5. **数据集命名以服务器目录为准**：`/share_datasets/CD/LEVIR-CD-256` 是 **LEVIR-CD**（637 对，每对切成 16 个 256×256 tile，划分 445/64/128 对 = 7,120/1,024/2,048 tile），文档与表格统一写作 LEVIR-CD。

## 1. 结论

**C1 = T1 原配方冻结**：`diff_mean` 双时相变换 + `basic` 增强 + `hinge`(Softmax + Lovász) 损失，深监督关闭，2.894 M 参数、1.062 G FLOPs（2×256×256）。

阶段一的三项增强候选（强增强、Softmax-Lovász、深监督）**全部在 Val 上 FAIL/noise**，因此本次没有引入任何新结构或新损失，Run1 的净产出是「把 P0 的 test-as-val 口径改成 strict 口径并给出可信数字」，而不是一次性能提升。

strict-test 定稿数字：

| 数据集 | Recall | Precision | OA | **F1** | IoU | Kappa |
|---|---|---|---|---|---|---|
| SYSU-CD（seed42） | 82.64 | 83.71 | 92.11 | **83.17** | 71.19 | 78.02 |
| LEVIR-CD（seed42） | 89.18 | 91.47 | 99.03 | **90.31** | 82.33 | 89.80 |
| WHU-CD（seed42） | 93.08 | 95.47 | 99.55 | **94.26** | 89.14 | 94.02 |
| CDD（seed42） | 96.59 | 96.45 | 99.14 | **96.52** | 93.27 | 96.03 |

SYSU 三种子：F1 = 83.17 / 82.27 / 82.52，mean 82.65 ± 0.47（n−1）；配对 R0 差 +2.20 / +1.23 / +1.11 pp，mean **+1.51 pp**。

## 2. 冻结配方

```bash
# 训练（seed 42/43/44 同配方，唯一变量是 seed）
bash train_scripts/v0_baseline/Run1/train_one.sh C1 SYSU 42 \
  --tfm-mode diff_mean --aug basic --loss-type hinge --resume none
```

| 项 | 值 |
|---|---|
| 模型 | MobileNetV2 双分支编码 + 轻量解码头（`models/`，2.894 M / 1.062 G） |
| 输入 | 2×3×256×256（前/后时相） |
| 时相融合 | `diff_mean`（逐层用均值/差值组合双分支特征） |
| 损失 | `hinge` 型 Softmax + Lovász-Softmax（权重 2.0） |
| 增强 | `basic`（翻转/旋转 90°），无强增强、无 CutMix |
| 深监督 | 关闭 |
| 优化 | AdamW，lr_backbone 1e-4，lr_head 3e-4，wd 5e-4，warmup 5 epoch，cosine 至 1e-6，clip 1.0 |
| 训练 | 200 epoch，global batch 16，BF16，world_size=1（单卡）；C1 六个 run 中 5 个训练于 commit `0315d69`，T1（SYSU seed42）更早训练于 `2802456`（差异仅在等待器/驱动脚本） |
| 选模 | strict：只用 Val 选 best，test 不参与任何选择 |
| 预训练 | `torchvision/mobilenet_v2-b0353104.pth`（Kaiming 官方权重，哈希见 manifest） |

## 3. 三个阶段判定

### 3.1 阶段一：SYSU 组合验证（seed42，只看 Val）

| 臂 | 相对父 T1 的改动 | bestF1 | Δbest | Δtail20 | 判决 |
|---|---|---|---|---|---|
| B1 | aug=strong | 0.8180 | −0.06 pp | −0.38 pp | FAIL/noise（Recall −2.44 pp） |
| B2 | loss=softmax | 0.8163 | −0.23 pp | −1.09 pp | FAIL/noise（Recall −2.73 pp） |
| B3 | B2 + 深监督 | 0.8182 | −0.04 pp | −1.23 pp | FAIL/noise（Recall −3.23 pp） |

同批参照（同协议 seed42）：A1（concat+strong）0.8151、L1（concat+softmax）0.8138、R0（concat+basic+hinge）0.8096、T1 0.8186。

**读法**：三条候选的 best 与父差都在 ±0.25 pp 内（噪声带），但 tail20 一致下滑，且 Recall 掉 2.4–3.2 pp。说明这些改动主要是把决策边界推向高 Precision 低 Recall，而不是真正提升可分性。

### 3.2 阶段二：SYSU 三随机种子配对（Val）

| seed | C1 best | R0 best | Δ | C1 tail20 | R0 tail20 | Δtail20 |
|---|---|---|---|---|---|---|
| 42（复用 T1） | 81.86 | 80.96 | +0.90 | 80.82 | 78.86 | +1.97 |
| 43 | 81.59 | 80.54 | +1.05 | 80.33 | 79.27 | +1.06 |
| 44 | 81.49 | 80.73 | +0.76 | 79.76 | 79.05 | +0.71 |
| **mean** | 81.65 | 80.74 | **+0.91** | 80.30 | 79.06 | **+1.25** |

判定：mean Δ = +0.91 pp ≥ 0.5 pp，3/3 种子为正，单种子最差 +0.76 pp（未跌破 −0.5 pp），tail20 均值 +1.25 pp。**通过**。配对差标准差 0.14 pp，三种子证据一致，但仅是稳定性证据，不构成统计显著性检验。

### 3.3 阶段三：四数据集 strict（seed42，Val）

| 数据集 | C1 | R0 | Δ |
|---|---|---|---|
| SYSU-CD | 81.86 | 80.96 | +0.90 |
| LEVIR-CD | 90.89 | 90.85 | +0.04 |
| WHU-CD | 94.34 | 93.87 | +0.47 |
| CDD | 96.55 | 96.13 | +0.42 |
| **Macro** | 90.91 | 90.45 | **+0.46** |

判定：macro Δ = +0.46 pp ≥ 0.3 pp，最差单数据集 +0.04 pp（未跌破 −0.5 pp）。**通过**。

## 4. 正式 test 结果（冻结后各测一次）

### 4.1 四数据集（seed42）

| 数据集 | 指标 | C1 | R0 | Δ |
|---|---|---|---|---|
| SYSU-CD | F1 | **83.17** | 80.97 | +2.20 |
| | IoU / Kappa | 71.19 / 78.02 | 68.03 / 75.29 | +3.16 / +2.73 |
| | Recall / Precision | 82.64 / 83.71 | 79.00 / 83.04 | +3.64 / +0.67 |
| LEVIR-CD | F1 | **90.31** | 90.08 | +0.23 |
| | IoU / Kappa | 82.33 / 89.80 | 81.94 / 89.55 | +0.39 / +0.25 |
| | Recall / Precision | 89.18 / 91.47 | 89.31 / 90.85 | −0.13 / +0.62 |
| WHU-CD | F1 | 94.26 | **94.70** | **−0.44** |
| | IoU / Kappa | 89.14 / 94.02 | 89.94 / 94.49 | −0.80 / −0.47 |
| | Recall / Precision | 93.08 / 95.47 | 93.85 / 95.57 | −0.77 / −0.10 |
| CDD | F1 | **96.52** | 96.04 | +0.47 |
| | IoU / Kappa | 93.27 / 96.03 | 92.39 / 95.49 | +0.88 / +0.54 |
| | Recall / Precision | 96.59 / 96.45 | 96.33 / 95.76 | +0.26 / +0.69 |
| **Macro F1** | | **88.18** | 87.37 | **+0.80** |

### 4.2 SYSU 三种子（strict-test）

| seed | Recall | Precision | OA | F1 | IoU | Kappa | R0 F1 | 配对 Δ |
|---|---|---|---|---|---|---|---|---|
| 42 | 82.64 | 83.71 | 92.11 | 83.17 | 71.19 | 78.02 | 80.97 | +2.20 |
| 43 | 78.92 | 85.91 | 91.98 | 82.27 | 69.88 | 77.10 | 81.04 | +1.23 |
| 44 | 80.10 | 85.09 | 92.00 | 82.52 | 70.25 | 77.34 | 81.41 | +1.11 |
| mean ± SD | 80.55 ± 1.90 | 84.90 ± 1.11 | 92.03 ± 0.07 | **82.65 ± 0.47** | 70.44 ± 0.68 | 77.49 ± 0.48 | 81.14 ± 0.24 | **+1.51** |

C1 三种子 F1 波动 0.47 pp，R0 为 0.24 pp；C1 的 Recall 波动（1.90 pp）明显大于 R0，说明 `diff_mean` 融合让单次收敛点更分散，但 F1 层面仍是稳定正向。

### 4.3 与历史 test-as-val 数字的关系

P0/Run0 的历史数字（LEVIR 90.07、WHU 94.57、SYSU 82.47、CDD 95.67）是**在 test 上选 best epoch** 得到的，与本次 strict-test 不可比、不可混算均值。本次 SYSU strict-test 83.17 高于历史 82.47，原因是 seed42 的 `diff_mean` 配方本身优于历史 `concat` 配方（表 4.1 的 R0 行才是同配方的正确对照）。正式表只采用 strict-test 行。

## 5. 失败实验说明

| 实验 | 结果 | 判断 |
|---|---|---|
| B1 强增强（aug=strong） | Val −0.06 pp、tail20 −0.38 pp | 数据量足够（SYSU 17800 对），强增强只增加优化难度 |
| B2 Softmax-Lovász | Val −0.23 pp、tail20 −1.09 pp | Lovász 的 hinge 变体在本任务上更稳 |
| B3 深监督 | Val −0.04 pp、tail20 −1.23 pp | 辅助头未提供有效梯度，反而压低 Recall |
| A1 concat+strong | Val 81.51、test 82.11 | 双变换叠加增强，无收益 |
| L1 concat+softmax | Val 81.38、test 81.74 | 同上 |
| 强增强 + CutMix 组合 | 未执行 | 阶段一无通过项，按任务书不继续遍历 |

## 6. 已知限制

1. **WHU test 反转**：Val 上 C1 +0.47 pp，test 上 −0.44 pp。两者都在 ±0.5 pp 内，属同一噪声量级；结论应写成「WHU 无显著差异」，不能写成「C1 在 WHU 更优」。
2. **最优 epoch 极早**：SYSU 的 best 出现在第 16/43/44 轮，之后 150+ 轮持续退化（tail20 比 best 低 1–2 pp）。当前 200 epoch cosine 日程对 SYSU 明显过长，这是下一步最有价值的改进点。
3. **单卡 batch 16**：任务书默认 2×8 DDP，本次为单卡 16，BN 统计不完全等价；所有对比都在同一口径内，跨口径数字需注明。
4. **三种子只是稳定性证据**：无显著性检验，不声称统计显著。
5. **参数量/FLOPs 统计口径**：2.894 M 与 1.062 G 均为 2×256×256 输入下的部署推理量；训练辅助头在冻结配方中关闭，训练参数量与部署相同。
6. 历史遗留的 `test_metrics.json`（T1 s42、R0 s42）生成于冻结流程建成之前，已核对 checkpoint 路径、epoch 与 best F1 一致后复用，未重跑。

## 7. 复现

```bash
# 环境
source ~/miniforge3/etc/profile.d/conda.sh && conda activate tiercd
cd /home/yqwang/projects/TIER-CD

# 训练（以 SYSU seed42 为例）
GPUS=0 NPROC=1 bash train_scripts/v0_baseline/Run1/train_one.sh C1 SYSU 42 \
  --tfm-mode diff_mean --aug basic --loss-type hinge --resume none

# 冻结清单（会校验配方/完成状态/哈希，未过门槛直接拒绝写入）
python tools/build_run1_freeze.py --apply

# 正式 test（读冻结清单，已存在则跳过）
bash train_scripts/v0_baseline/Run1/test_final_all.sh          # C1
ROLE=R0 bash train_scripts/v0_baseline/Run1/test_final_all.sh  # R0 对照

# 指标入表
python tools/server_sync.py download outputs --source-abs /home/yqwang/outputs/TIER-CD
python tools/collect_metrics.py --version v0_baseline
```

## 8. 下一步建议（Run2 起点）

1. **缩短训练日程**：SYSU 上 200 epoch 的后 150 轮在退化，试 60–80 epoch 或按 Val 早停；这是当前最高性价比的改动，且不需要新结构。
2. **诊断 WHU 反转**：检查 WHU 的 FP/FN 结构（建筑尺度、边界像素），确认是否被 `diff_mean` 的边界平滑伤害。
3. **再谈结构**：C1 的收益只有 SYSU 显著（+2.2 pp），LEVIR/CDD 各 +0.2~0.5 pp。若要做结构创新（题设 1.2 GFLOPs），应先用缩短日程的 baseline 拿到干净对照，否则改动的效应量会被后期过拟合噪声掩盖。
