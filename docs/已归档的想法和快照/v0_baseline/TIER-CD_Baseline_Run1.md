# TIER-CD Baseline Run1：强基线构建与训练配方优化

> 已归档 · 2026-12-16　实验结果见[Run1 执行记录](Run1_执行记录.md)。

- 日期：2026-12-12
- 仓库：https://github.com/YuqiWang-code/TIER-CD
- 执行对象：本地 DSH / 代码代理
- 状态：设计与实施规范，尚未修改仓库或运行 Run1
- 基线阶段：`v0_baseline`；本次实验族统一命名为 `Run1`，不覆盖 `Run0`。

## 0. 给执行代理的任务

先完整阅读当前仓库 `README.md`、`docs/experiments/Run0_baseline.md`、`docs/已归档的想法和快照/v0_baseline/HAM-CD_源码核验.md`、`models/`、`train_scripts/`、`tools/` 和四个 Run0 日志及配置。以实际仓库和服务器环境为准，核对下文涉及的接口和数据集路径。

本次目标不是设计新的论文创新模块，而是建立一个可信、足够强、轻量且稳定的 baseline。重点排查损失函数、双时相数据增强、分类偏置、骨干微调策略、时相融合和深监督；每次只改变一个主要因素。先完成代码、测试和小规模 smoke test，再按实验优先级训练。不要在没有对照的情况下直接把所有改动叠加。

禁止覆盖 Run0 的代码语义、日志、配置、权重和指标记录；不要私自重划数据集、换骨干、引入 ICTPD/ECSR、频域模块、额外注意力模块或外部教师。所有新配置明确记录；失败实验同样保留结果。本文涉及的新参数是候选初值，不是经过验证的最优超参数。

## 1. Run0 事实与 Run1 的目标

### 1.1 已完成结果

输入为双时相 256×256 RGB patch，MobileNetV2 ImageNet 预训练共享编码器，seed=42，200 epochs，双卡 DDP，global batch=16，test-as-val；参数量 2.894M，FLOPs 1.062G（fvcore，双输入）。

| 数据集 | Recall (%) | Precision (%) | OA (%) | F1 (%) | IoU (%) | Kappa (%) | Best epoch（从0计） | Last F1 (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LEVIR-CD-256 | 89.35 | 90.79 | 99.00 | 90.07 | 81.93 | 89.54 | 124 | 90.03 |
| WHU-CD-256 | 93.25 | 95.94 | 99.58 | 94.57 | 89.70 | 94.35 | 165 | 94.44 |
| SYSU-CD-256 | 83.33 | 81.63 | 91.65 | 82.47 | 70.18 | 76.99 | 6 | 80.35 |
| CDD-CD-256 | 95.92 | 95.43 | 98.93 | 95.67 | 91.70 | 95.06 | 183 | 95.62 |

Macro F1 = 90.70%（四数据集等权）。SYSU 在 epoch 6→199，训练 loss 从 1.768453 降至 0.337980，Recall 从 83.33% 降至 73.67%，Precision 从 81.63% 升至 88.36%。这是明确的训练后期测试性能退化与预测趋保守的现象；不能仅凭这些曲线断言其根因是过拟合、损失函数或小目标漏检。LEVIR 后期接近平台；CDD 后期仍有小幅收益；WHU 正常收敛。不能统一缩短四个数据集的训练周期。

### 1.2 阶段目标与硬约束

| 项目 | 目标 |
|---|---|
| LEVIR F1 | 尝试达到 91.5% |
| WHU F1 | 保持稳定，尝试达到 95.0% |
| SYSU F1 | 优先达到 84.0%，并改善后期 Recall 退化 |
| CDD F1 | 尝试达到 97.0% |
| 部署复杂度 | Run1 优先 ≤3.5M、≤2.0G（fvcore），项目硬目标 ≤5M、约3G |
| 推理接口 | `model(t1, t2) -> logits[B,2,256,256]`，不依赖训练辅助头 |

以上 F1 目标是参照原 test-as-val 结果设置的努力方向，不是验收必达值，也不能直接要求 strict 协议达到相同数字。最终以同协议、同划分、同统计口径的实验提升为准。WHU 不因其他数据集涨点而被牺牲；不为追逐 F1 任意调测试阈值。

## 2. 实验协议与执行顺序

### 2.1 先修复实验基础设施，不改变模型能力

Run0 原协议为每 epoch 在 test 上评估并按 test F1 选 best（test-as-val）。Run1 保留此模式以复现历史指标，同时增加严格验证模式 `strict`：训练用 train，逐 epoch 评估 val，按 val F1 保存 best；候选配置冻结后，才运行一次最终 test。不要在 strict 模式下每轮窥视 test。实验表注明协议。

新消融的主要选择依据为 strict 模式，先在 SYSU 运行一个与 Run0 配方完全相同的 `Run1_R0`（strict 对照），再做单变量实验；必要时在 LEVIR/CDD 建立同样对照。最终选定的 Run1 配方如需延续项目历史 test-as-val 报表，再另开 `_tav` 运行，与 Run0 的 test-as-val 数字比较；不使用这些数字作严格泛化结论。不得将 strict 的 test 数字与 Run0 的 test-best 数字当成公平消融。

若用户明确要求所有 Run1 子实验都延续 test-as-val，另开同协议运行并注明；不要删除 strict 接口或将两个协议混入同一个实验目录。

### 2.2 实验矩阵

所有实验默认从同一预训练 MobileNetV2 权重重新开始，使用不同 run 名与 `--resume none` 首次运行。除表中变量，其余均等于 `Run1_R0`，包括 batch、随机种子、训练预算和评估模式。

| Run1 子实验 | 唯一主要变量 | 首轮数据集 | 优先级 |
|---|---|---|---|
| R0 | Run0 原配方，strict 对照 | SYSU | 必做 |
| L1 | CE + 2×Lovász-Softmax | SYSU | P0 |
| A1 | 同步尺度 + 同步/弱独立光度增强（作为一套增强配方） | SYSU | P0 |
| T1 | TFM 改为 abs-diff + mean | SYSU、必要时 LEVIR | P0 |
| D1 | 多尺度训练期辅助监督 | LEVIR 或 SYSU，与该数据集 R0 比 | P1 |
| O1 | backbone LR 1e-4 → 3e-5 | SYSU | P1 |
| O2 | 200→100 epochs（cosine 预算同步缩短） | SYSU | P1 |
| A2 | Paired CutMix p=0.3，其他增强保持 Run0 | SYSU | P1 |
| N1 | SyncBatchNorm | SYSU | P2 |
| N2 | T1/T2 拼 batch 单次经过共享 encoder/proj | SYSU | P2 |
| F1 | 可选 stride-2 浅层恢复（仅在细节诊断支持时） | LEVIR | P2 |
| C1 | 组合已确认有效的改动 | 四数据集 | 必做（组合定稿） |

L1 如果改善不明显，再试 CE+1×Lovász-Softmax 或 CE+Dice，不直接堆多个损失。A1 属于增强包对照，若有效且需要拆解原因，再分别验证同步尺度、同步光度、弱独立光度，避免把整个增强包的收益归给其中一个操作。N1/N2 不同时加入。O2 改变了训练步数及 cosine 衰减速度，所以不能称为单纯 early stopping；也记录 R0 在 100 epoch 附近的验证性能作为参考。

先 R0、L1、A1、T1，再根据日志决定 P1/P2 是否有必要，不要求所有候选无条件训练。选定组件后用 C1 组合验证；组合不涨点时逐项移除定位相互作用。对关键候选及最终配置使用 seed=42、43、44 报告均值±标准差（同种子配对）；其他 seed 不必先跑全矩阵。

## 3. 预诊断（训练前完成）

### 3.1 数据与评估检查

- 四个数据目录沿用 `/share_datasets/CD/{LEVIR,WHU,SYSU,CDD}-CD-256`，实际 CDD 为 `CDD-CD-256`；不得改变 list 文件。检查 train/val/test 名单重复、文件存在、A/B/label 尺寸一致且为 256×256，统计各 split 样本数和变化像素比例、全背景 patch 比例、前景比例分位数。训练权重和采样只用 train 统计。
- 当前 `tools/dataset_stats.py` 固定 `arr>=128`，与 `models/data/dataset.py::_read_mask` 的 0/1 mask 兼容规则不一致。统计工具须复用同一二值化逻辑：max≤1 则 `>0`，否则 `>=128`。CDD JPEG 仍按该逻辑处理；核查实际文件，不凭假设修改标签。
- `models/engine.py::evaluate` 目前使用默认 `DistributedSampler(drop_last=False)`，奇数样本数时会补齐重复样本；`num_images` 也只统计本 rank。修复见第 8 节，单卡与双卡混淆矩阵应一致。Run0 历史结果不覆盖。

### 3.2 SYSU 阈值诊断（不需要重训）

使用 Run0 SYSU 的 best (`F1=0.8247`) 与 last checkpoint，在 val 上各扫描阈值 0.20～0.80，步长 0.05（同时保留 0.50）。使用 `softmax(logits.float(), dim=1)[:,1]` 或 `sigmoid(logit_fg-logit_bg)`；预测采用 `p_fg > threshold`，在 0.50 时与二类 argmax 的平局处理一致。一次推理累积多个全局混淆矩阵，不重复跑模型 13 次，不缓存全部全分辨率概率图。

输出每阈值六指标、TP/FP/TN/FN、预测变化比例、真实变化比例，以及 0.50 与 val 最优阈值的差异。分别查看 best/last 的 P-R 权衡；如果 last 降低阈值后 F1 明显恢复，说明决策偏置值得优先处理；若最优阈值下也明显落后，则进一步检查特征泛化。阈值只能用于 val 诊断；Run0 权重已由 test 选出，因此即便在 val 上分析也不能把该权重追溯宣称为 strict 模型。Run1 主指标仍使用 0.50 / argmax，不把阈值调优混入主消融。

命令接口建议：

```bash
python models/test.py --dataset SYSU --checkpoint /实际路径/best.pth \
  --split val --threshold-sweep --output /实际输出目录/best_val_thresholds.json
python models/test.py --dataset SYSU --checkpoint /实际路径/last.pth \
  --split val --threshold-sweep --output /实际输出目录/last_val_thresholds.json
```

可增加固定 val 失败样本可视化（T1/T2/GT/Pred/FP/FN），按小变化、边界、内部漏检、背景误检分类。面积阈值和边界宽度预先记录，不能依据 test 调整。若想区分过拟合和分布偏移，额外在固定 train 子集（无随机增强、eval 模式）评估 best/last，与 val 指标对应。不要凭曲线直接断言漏检是边界或小目标造成的。

## 4. `models/losses/`：对齐 HAM-CD 损失（L1）

现有 `binary_lovasz_loss` 是二值 logit margin 的 per-image Lovász-Hinge，而 HAM-CD 官方代码使用 `CE + 2 * lovasz_softmax(softmax(logits), labels, ignore=255)`，默认 `classes='present', per_image=False`。两者不完全等价。保留现有函数与默认行为，不直接替换 Run0。

在 `models/losses/lovasz.py` 新增概率版；复用已有 `lovasz_grad`。下面是适用于二分类、按当前 rank 的 mini-batch 聚合的实现片段：

```python
# models/losses/lovasz.py（已有 torch、F、lovasz_grad）
def lovasz_softmax_loss(logits, labels, ignore=255):
    prob = logits.float().softmax(dim=1).permute(0, 2, 3, 1).reshape(-1, 2)
    y = labels.reshape(-1)
    valid = y != ignore
    prob, y = prob[valid], y[valid]
    if y.numel() == 0:
        return logits.sum() * 0.0
    losses = []
    for c in range(2):
        fg = (y == c).float()
        if not fg.any():
            continue
        errors = (fg - prob[:, c]).abs()
        errors, order = errors.sort(descending=True)
        losses.append(torch.dot(errors, lovasz_grad(fg[order])))
    return torch.stack(losses).mean()
```

- 在 `models/losses/__init__.py` 导出新函数。
- 在 `models/engine.py::train_one_epoch` 通过 `args.loss_type` 选择 `hinge` 或 `softmax`，用 `args.lovasz_weight`（默认 2.0）控制权重。
- CE 保持 `ignore_index=255`，logits 统一转 FP32 后计算两项损失；不改优化器与模型。
- DDP 下 per-batch Lovász 以每 rank 的 local batch 为单位，不声称等价于对整个 global batch 拼接排序。保留 global batch 与 world size，便于对照。
- 单测：全背景、全前景、混合、含 ignore 的 mask；loss 有限、梯度有限、正确预测 loss 低于错误预测；与 HAM-CD 源码在同一 logits/label 上数值对齐（误差 ≤1e-6）。训练时有效像素必须存在；不得把全 ignore batch 的 NaN 静默吞掉。

## 5. `models/data/dataset.py`：双时相增强（A1）

Run0 的 `_augment` 保持原样，并作为默认 `aug=basic`。新增 `aug=strong`，先执行现有几何增强，再执行可控的尺度和光度扰动；在 `_normalize` 前进行。所有空间操作对 T1/T2/GT 使用同一参数，光度操作仅修改 RGB。不要增加第三方增强依赖，使用现有 Pillow、NumPy 即可。

### 5.1 推荐增强参数

| 操作 | 概率 | 参数 | 双时相约束 |
|---|---:|---|---|
| 原翻转、90°倍数旋转、交换 | 原配置 | 不变 | 保持一致 |
| Random Scale | 0.5 | s∈[0.75,1.25] | 同步变换 |
| 同步 ColorJitter | 0.5 | brightness/contrast ±15%，saturation ±10% | 两帧使用同一组因子及顺序 |
| 独立弱光度扰动 | 0.3 | brightness/contrast ±5%～10% | 每帧独立采样因子 |
| Gaussian Blur | 默认关闭（可选0.1） | radius∈[0.3,0.8] | 单帧或双帧轻度扰动，单列实验 |

不引入强遮挡、独立几何、任意形变、普通 MixUp 或额外随机擦除。不要改变二值变化的定义。

### 5.2 尺度实现要求

- 对预裁剪 256×256 patch，现有随机 crop 256 是恒等空间操作（除随机数消耗外）。新尺度变换先将三者 resize 至 `round(256*s)`；RGB 使用 bilinear，GT 使用 nearest。
- s>1：同步随机裁剪回 256；s<1：同步随机位置 pad 回 256，RGB 使用 reflect，GT 填 255（ignore，不生成假背景标签）。mask 已经在 `_read_mask` 二值化，增强后不得再做二值化把 ignore 改回前景。
- 原始 RGB/GT 尺寸先校验；输出 RGB 为 256×256×3 uint8，GT 为 256×256 uint8，合法值 `{0,1,255}`。`__getitem__` 返回 mask int64，训练 CE/Lovász 均忽略 255；val/test 不增强也不引入 ignore。
- 因为 padding 区域没有监督，统计训练真实有效像素数量；如后续发现大量忽略像素或前景被裁掉，可缩小尺度范围作为独立实验。

### 5.3 光度实现要求

使用 Pillow `ImageEnhance.Brightness/Contrast/Color`，因子围绕 1.0 均匀采样，顺序固定。同步扰动使用同一因子和操作顺序（各帧自身均值不同不代表几何错位）；独立扰动在同步扰动之后执行，幅度弱。可用如下接口，不改变现有数据返回格式：

```python
# ChangeDetectionDataset.__init__ 追加 aug='basic'
# self.aug = aug
# __getitem__ 中原训练增强调用：
if self.train:
    t1, t2, mask = _augment(t1, t2, mask, self.crop_size)
    if self.aug == 'strong':
        t1, t2, mask = _strong_augment(t1, t2, mask, self.crop_size)
```

`models/engine.py::build_loaders` 仅给 train_set 传 `args.aug`。eval 数据不传 strong。验证同步几何：构造带定位标记的同图双时相及对应 mask，变换后两帧位置一致；光度操作不得修改 mask；确认负 stride 的 NumPy 数据在传给 torch 前满足可用布局（必要时 `np.ascontiguousarray`）。

### 5.4 Paired CutMix（A2，独立候选）

在 `models/engine.py::train_one_epoch` 搬到 GPU 后、forward 前实施。每 rank 内独立采样一次 batch permutation 和矩形；T1、T2、GT 三者从同一 donor、同一位置复制。按 p=0.3 执行，lambda~Beta(1,1)，矩形面积按 `1-lambda` 采样，边界裁剪。使用未修改的输入副本作为 donor，避免原地覆盖污染。标签直接粘贴对应 mask，不做软标签 MixUp，不需要额外加权 CE；ignore 随 mask 一起复制。

```python
# 示意核心；bbox 与 perm 由执行代码一次生成
src1, src2, srcm = t1[perm], t2[perm], mask[perm]
t1[:, :, y0:y1, x0:x1] = src1[:, :, y0:y1, x0:x1]
t2[:, :, y0:y1, x0:x1] = src2[:, :, y0:y1, x0:x1]
mask[:, y0:y1, x0:x1] = srcm[:, y0:y1, x0:x1]
```

默认 p=0.0 保证 Run0 行为。A2 先独立于 strong 增强验证，避免直接加上整套增强后无法归因。注意人工拼接边界可能引入不真实结构，需要通过错误画像验证，不作为论文创新点。

## 6. `models/model.py`：强 baseline 的结构候选

### 6.1 T1：显式差异 + 共同特征 TFM（优先结构对照）

原始 TFM 为 `Conv1×1(2C→C) + BN + ReLU` 处理 `[F1,F2]`。保留全部参数名及形状，新增 `tfm_mode='concat'|'diff_mean'`，默认 concat。只替换卷积输入：

```python
# TFM.__init__(self, channels, mode='concat') 中增加 self.mode = mode
# 其余 conv/bn/act 保持原样

def forward(self, f1, f2):
    if self.mode == 'diff_mean':
        x = torch.cat([(f1 - f2).abs(), (f1 + f2) * 0.5], dim=1)
    else:
        x = torch.cat([f1, f2], dim=1)
    return self.act(self.bn(self.conv(x)))
```

`TIERBaseline` 构造函数追加 `tfm_mode='concat'`，四个尺度都使用该 mode。其含义是变化幅度与共同信息的普通显式表达，不是 ICTPD 的可预测性解耦。二者相同卷积参数量，只有少量元素级运算增量；以实际复杂度报告为准。fvcore 可能不计 abs/add/sub/mul，必须记录未支持算子，不能宣称真实 FLOPs 完全相等。

测试：eval 模式对 `model(T1,T2)` 与 `model(T2,T1)` 做数值一致性检查（diff_mean，FP32，合理浮点容差），验证所有尺度形状不变、输出 2×256×256。默认 concat 对旧 checkpoint 加载保持 strict 兼容。切记：两个模式权重形状相同，单靠 `state_dict` 无法发现用错 mode，必须从 checkpoint args 重建模型语义。

### 6.2 D1：原生尺度深监督（仅训练）

保持原有四级特征融合。当前解码：d4 8×8、d3 16×16、d2 32×32、d1 64×64，主 logits 由 d1 上采样至 256×256。新增 `deep_supervision=False`，开启时仅训练期增加 d2/d3 两个 1×1 辅助头；输入通道分别为 `channels[1]=96`、`channels[2]=160`。辅助头参数量预计 `(96*2+2)+(160*2+2)=516`，部署完全删除。

```python
# __init__ 中（只在开启时创建）
if self.deep_supervision:
    self.aux2 = nn.Conv2d(channels[1], num_classes, 1)
    self.aux3 = nn.Conv2d(channels[2], num_classes, 1)
# forward 原最后 return 替换为：
main = F.interpolate(logits, size=t1.shape[-2:], mode='bilinear', align_corners=False)
if self.training and self.deep_supervision:
    return main, (self.aux2(d2), self.aux3(d3))
return main
```

监督在原生尺度进行，避免 nearest 下采样硬标签直接抹去小目标：将 GT 前景和有效区域分别做 `adaptive_avg_pool2d`，得到每个低分辨率像素的前景比例及有效像素比例，用有效区域归一化的 soft CE。

```python
# 在 engine.py 或 models/losses/ 中实现

def native_aux_ce(logits, mask):
    size = logits.shape[-2:]
    valid = (mask != 255).float().unsqueeze(1)
    fg = (mask == 1).float().unsqueeze(1)
    w = F.adaptive_avg_pool2d(valid, size)
    q = F.adaptive_avg_pool2d(fg, size) / w.clamp_min(1e-6)
    logp = F.log_softmax(logits.float(), dim=1)
    ce = -(q[:, 0] * logp[:, 1] + (1 - q[:, 0]) * logp[:, 0])
    return (ce * w[:, 0]).sum() / w.sum().clamp_min(1e-6)
```

总 loss：`L_main + 0.4*L_aux2 + 0.2*L_aux3`。初始权重固定，不额外在辅助头上叠 Lovász。日志记录 main/aux2/aux3；D1 与原模型只差深监督。训练时 `find_unused_parameters=False` 仍可使用，因为两个辅助头都参与 loss；eval 只返回主 logits。测试梯度、全背景、含 ignore 情形，确认开启/关闭辅助头不改变同一主干权重的 eval 输出。

部署：实现 `build_deploy_model` 或清晰的等价函数，使用相同 `tfm_mode` 等推理配置构建 `deep_supervision=False` 模型，显式过滤 `aux2.*`/`aux3.*`，对剩余 `state_dict` strict load。报告实际训练参数量与实际部署参数量；FLOPs 只统计部署模型。保留完整训练 checkpoint 用于续训，单独导出部署权重，并验证部署前后 logits 一致。不要仅仅通过 `model.eval()` 就宣称辅助参数已删除。

### 6.3 F1（可选）：stride-2 空间恢复

Run0 最浅特征为 stride=4，最终从 64×64 logits 直接上采样四倍。若 LEVIR 失败样本支持小目标/边界丢失且 T1/D1 改进不足，再进行此结构候选，不纳入首轮必做。

在 `models/backbones/mobilenetv2.py` 中额外保存 `features[:2]` 输出（128×128、16通道；先实测验证），剩余 stage 沿原切点继续执行，不重复计算 encoder。T1/T2 的浅层特征共享 1×1 投影 16→16 或32，再使用当前选定 TFM；用轻量 DW3×3+PW1×1 将上采样 d1 与浅层融合，在 128×128 生成主 logits。最后双线性恢复原尺寸。新增显式 `shallow_refine` flag，默认关闭；保持旧四级特征接口或明确新增可选返回值。独立报告复杂度与精度，超过预算不采用，不自动堆叠。

## 7. `models/train.py` / `models/engine.py`：优化器、BN 与训练入口

保持 Run0 默认配方：AdamW、backbone LR 1e-4、head LR 3e-4、weight decay 5e-4、warmup 5 epochs、cosine、min LR 1e-6、200 epochs、global batch 16、BF16、clip grad 1.0。新增 CLI 尽量少，不引入配置框架。

| CLI | 默认 | Run1 候选 |
|---|---|---|
| `--protocol` | `test-as-val` | `strict` |
| `--loss-type` | `hinge` | `softmax`（或后续显式新增 dice） |
| `--lovasz-weight` | 2.0 | 1.0（可选） |
| `--aug` | `basic` | `strong` |
| `--cutmix-prob` | 0.0 | 0.3 |
| `--tfm-mode` | `concat` | `diff_mean` |
| `--deep-supervision` | false | true（store_true） |
| `--sync-bn` | false | true（store_true） |
| `--joint-encode` | false | true（store_true） |
| `--shallow-refine` | false | true（仅按条件实现） |

已有 `--lr-backbone`、`--epochs` 等参数直接复用，不新造同义开关。辅助权重先固定并记录，若确需可调再增加参数。`args.version` 仍为 `v0_baseline`，具体子实验由 `args.run` 区分；Run0 默认参数和已有脚本不能因 Run1 修改而失效。

N1：在 model 构建后、DDP 包装前执行 `nn.SyncBatchNorm.convert_sync_batchnorm(model)`；单进程不要开启 SyncBN，保持单 GPU/进程的 DDP。注意不要在仅 rank0 进行需要跨 rank 同步的训练模式 forward；复杂度必须 eval 模式。optimizer 仍在模型转换之后构建。

N2：将 T1/T2 沿 batch 维拼接为 `[2B,3,H,W]`，一次经过共享 encoder 和各尺度共享 proj，再按原 B 切分得到 p1/p2，进入相同 TFM/Decoder。与 Run0 分两次调用相比，它改变训练 BN 统计，eval 理论上应一致；不改变模型参数量及理论主要卷积 FLOPs，但实测显存和吞吐。与 SyncBN 分开验证，不以速度或涨点作未经实测的承诺。

O1：仅降低 backbone LR 至 3e-5；head LR 保持 3e-4。O2：仅改 epochs 至100，warmup 5不变。其他训练细节保持一致。日志附实际每 epoch 学习率与训练步数，不用统一 epoch 数暗示四个数据集更新步数相同。

## 8. 评估、复杂度和复现修复

### 8.1 `models/engine.py::build_loaders` 与 `evaluate`

`build_loaders` 根据 protocol 选择 eval split（strict→val，否则→test），返回 eval_set；把 `train.py` 相关变量改为 `eval_set`，日志注明 `eval_split`。所有六指标仍基于整套数据集全局混淆矩阵。

DDP 精确评估：避免 sampler 补齐重复样本，也避免各 rank batch 数不同时 DDP forward 的 buffer broadcast 集合通信卡死。推荐：

1. `raw = unwrap(model)`，记住原训练状态，进入 eval；如 DDP，显式把模型 buffers（尤其 BN running mean/var）从 rank0 广播给所有 rank，保证使用同一套推理统计。所有 rank 按相同 buffer 顺序广播。
2. 使用 `range(rank, len(dataset), world_size)` 的无重复分片（例如 `Subset(dataset, indices)` + 普通 DataLoader），直接调用 `raw(t1,t2)`，不经 DDP wrapper。模型处于 eval，SyncBN 不进行训练统计同步。
3. 汇总各 rank 混淆矩阵及样本数；断言全局 `num_images == len(dataset)`，全局像素数符合有效像素统计。无 ignore 的固定 patch 应等于 `len(dataset)*256*256`。
4. 恢复原 model.training 状态；不要无条件 `model.train()`。阈值扫描同样复用该流程，多个矩阵一起 all_reduce。

新增 TP/FP/TN/FN、预测前景占比与 GT 前景占比记录；现有六指标公式不改。Run0 的旧日志不重新计算覆盖。单/双卡 FP32 的预测与混淆矩阵对比，必要时记录数值平局差异；使用奇数测试样本专门验证无重复、无卡死。

### 8.2 `models/test.py`：按 checkpoint 重建模型

当前 `test.py` 固定 `TIERBaseline(pretrained=False)`，Run1 必须先读取 checkpoint `args`，然后构造匹配的 `tfm_mode`、`deep_supervision`、`joint_encode`、`shallow_refine`（若实现）；旧 Run0 没有这些字段时使用旧默认值。建议 train/test 共用一个简单的 `build_model`，避免重复模型配置解释；普通 BN 与 SyncBN 的 checkpoint 状态形状一致，eval 可用普通 BN。

严格 load state_dict；禁止 `strict=False` 静默忽略结构不匹配。部署权重的元数据记录 `deep_supervision=False` 与原推理配置，训练权重保留辅助头。测试输出 JSON 记录 checkpoint、seed、epoch、protocol、split、threshold、全部六指标、复杂度、num_images、total_pixels。`--threshold-sweep` 只允许 `--split val`，主结果固定 argmax。val/test/阈值文件各自命名，不覆盖。测试代码只读权重，不在测试时依赖外部 ImageNet 权重文件。

### 8.3 `models/complexity.py` 与日志

双输入 batch=1、256×256、eval 模式、fvcore 计量口径统一；同时记录未支持算子（如 diff_mean 的逐元素运算）和说明，避免以 MAC/FLOP 不同口径直接对比 THOP 数据。深监督开启时分别计数完整训练模型参数量与去辅助头后的部署模型参数量；复杂度输出兼容旧字段 `params_m`（定义为部署），新增 `train_params_m`、`deploy_params_m`。记录 FLOPs 测量失败原因，不把 None 当成0。

`train_log.csv` 保留原列名，在末尾追加 `eval_split`、`protocol`、`tp/fp/tn/fn`、`pred_fg_ratio`、`gt_fg_ratio`、`main_loss`、`aux2_loss`、`aux3_loss`（未启用时留空）、`train_params_m`；记录训练 loss 最好按 rank 汇总，明确为全局各 batch 平均值。旧 Run0 日志不能追加新格式；仅新的 Run1 目录使用新 schema。`config.json` 保存完整 args、实际 world size、steps_per_epoch、增强概率/权重、预训练权重路径、git commit、协议与 split 文件指纹；`summary.json` 保存 best epoch、选模 split 和 best checkpoint 路径。所有随机种子记录，首次 Run1 禁止自动继承 Run0 checkpoint。

续训使用原 run 的 `last.pth`，校验关键配置及日志最后 epoch 与 checkpoint 一致；发生不一致时明确报错。保留原有 best/last 机制；若要严格逐步可复现的断点续训，另外保存并恢复每 rank RNG（包含 worker 随机状态的处理策略），否则明确标注为训练续跑而非 bitwise 复现。固定种子并不意味着所有 CUDA/DDP 算子逐位确定。

### 8.4 `tools/collect_metrics.py` 必须随之适配

虽然主要改造在 `models/`，该工具目前硬编码 `Protocol='test-as-val'`，并从每轮日志取最大 F1。当 strict 模式上线后，如果不改它，会把 val 指标错误写成 test 指标。

- 读取 config protocol，旧 Run0 缺省为 test-as-val。旧结果保持原规则。
- strict 的日志最大 F1 用于 val 选模记录；正式 test 六指标必须从锁定 checkpoint 的 `test_metrics.json` 读取，并核验 checkpoint/epoch/split/seed 一致。没有 final test 时，标记 pending 或仅在独立 val 记录区汇总，不混进正式 test 表。
- 汇总使用真实训练/部署参数量、实际 epoch 数与实际 checkpoint 文件名，不再固定 `/200` 或通过四舍五入猜测权重路径。保持已有工作簿列与 Run0 记录兼容，避免同 run 的 val/test 覆盖。
- 更新 `tools/smoke_check.py`（若适用）、`models/README.md`、`docs/experiments/Run1_baseline.md`、实验脚本说明。最终 `--dry-run` 人工核对再写表。

## 9. 训练脚本与命名

建议在原目录体系内新增：

```text
train_scripts/v0_baseline/Run1/
├── train_one.sh        # 参数：dataset、实验代号、seed、protocol
├── train_p0_sysu.sh    # R0、L1、A1、T1 依次执行
├── train_final_all.sh  # 经审核冻结 C1 后，四数据集训练
└── test_final_all.sh   # strict 最终 test（只针对冻结配置）
docs/experiments/Run1_baseline.md
outputs/v0_baseline/Run1_<实验>_<数据集>_seed<seed>_<协议>/<dataset>/
```

服务器路径、conda 环境与 GPU 以现有 Run0 脚本为准，不迁移目录。保持 `--workers 8 --eval-workers 4 --eval-batch-size 8` 等原设置。下面是首轮命令示例（需要先实现新 CLI）：

```bash
export CUDA_VISIBLE_DEVICES=0,1
source ~/miniforge3/etc/profile.d/conda.sh
conda activate tiercd
cd ~/projects/TIER-CD

# 公共参数：与 Run0 一致，仅 protocol 变更以建立 strict 对照
common=(--dataset SYSU --version v0_baseline --protocol strict --seed 42
        --epochs 200 --batch-size 16 --workers 8 --eval-workers 4
        --eval-batch-size 8 --crop-size 256 --resume none
        --output-root /home/yqwang/outputs/TIER-CD
        --ckpt-root /share_datasets/yqwang/checkpoints/TIER-CD)

torchrun --nproc_per_node=2 --master_port=29541 -- models/train.py \
  "${common[@]}" --run Run1_R0_sysu_seed42_strict

torchrun --nproc_per_node=2 --master_port=29541 -- models/train.py \
  "${common[@]}" --run Run1_L1_sysu_seed42_strict --loss-type softmax

torchrun --nproc_per_node=2 --master_port=29541 -- models/train.py \
  "${common[@]}" --run Run1_A1_sysu_seed42_strict --aug strong

torchrun --nproc_per_node=2 --master_port=29541 -- models/train.py \
  "${common[@]}" --run Run1_T1_sysu_seed42_strict --tfm-mode diff_mean
```

P1/P2 直接在 common 基础上增加对应 flag，并改 run 名（O2 用独立的 `--epochs 100` 配置，不重复传不同值）。C1 的实际 flag 由消融结果决定，不在本文提前指定最终组合。运行脚本应 `set -euo pipefail`；顺序执行可复用端口，不在同一 GPU 上并发多个双卡训练。

## 10. 验收与停止条件

### 10.1 开发验收（重训前）

- [ ] 原 Run0 checkpoint 通过新 test 入口严格加载，固定输入 FP32 eval 输出与原实现一致；默认模型复杂度约 2.894M/1.062G（同环境同口径）。
- [ ] 原增强行为不变，strong/CutMix 只在 train 开启；mask、图像形状与配准正确，ignore 处理一致。
- [ ] Lovász-Softmax 数值与 HAM-CD 参考实现一致，所有训练 loss/梯度有限。
- [ ] diff_mean 时相交换一致性、深监督梯度与部署移除、joint-encode 形状正确。
- [ ] 每个启用的模式单卡前后向通过；双卡 DDP 至少完成一小轮 train+val，评估不重复样本；新 checkpoint 保存、重建、续训通过。
- [ ] strict 不读取 test 用于训练或选模，旧 test-as-val 接口正常；指标汇总不混淆 val/test。
- [ ] smoke 日志和正式实验分目录，smoke 结果不进入正式指标表。

### 10.2 科研验收

候选筛选基于同协议、同 seed 的 val F1/IoU，同时观察 Recall、Precision、训练曲线。SYSU 重点比较 epoch 0–19、20–39、80–99、180–199 的平均 F1/Recall（100 epoch 实验仅比较可覆盖窗口），避免只看一轮尖峰。可把 val F1 +0.3 个百分点且 IoU 同向提升作为首轮继续验证的经验门槛，而非显著性证明；小于门槛但稳定改善特定错误、或计算成本明显更低的候选仍可保留理由。关键候选必须多种子复验；报告失败项，不从 test 选最好的组合。

最终 C1 必须在部署约束内、四数据集均给出六指标及复杂度；若某数据集退化，检查是否确有配方差异需求，单独记录并锁定数据集专用配置（不能按 test 调参）。Run1 不需要强行达到预设 F1；没有可靠提升时保留 Run0 或已验证单项，并写清原因。后续 ICTPD/ECSR 的共同对照必须固定到最终选定的 Run1 配方，不能一边加创新一边改变训练配方。

## 11. 核验来源

本方案依据 2026-12-12 查询的 TIER-CD GitHub `main` 中实际文件与日志，不以项目描述替代代码。

- [Run0 实验报告](https://github.com/YuqiWang-code/TIER-CD/blob/main/docs/experiments/Run0_baseline.md)
- [四数据集训练日志与配置](https://github.com/YuqiWang-code/TIER-CD/tree/main/outputs/v0_baseline)
- [models/model.py](https://github.com/YuqiWang-code/TIER-CD/blob/main/models/model.py)；[MobileNetV2](https://github.com/YuqiWang-code/TIER-CD/blob/main/models/backbones/mobilenetv2.py)
- [dataset.py](https://github.com/YuqiWang-code/TIER-CD/blob/main/models/data/dataset.py)；[engine.py](https://github.com/YuqiWang-code/TIER-CD/blob/main/models/engine.py)
- [train.py](https://github.com/YuqiWang-code/TIER-CD/blob/main/models/train.py)；[test.py](https://github.com/YuqiWang-code/TIER-CD/blob/main/models/test.py)；[lovasz.py](https://github.com/YuqiWang-code/TIER-CD/blob/main/models/losses/lovasz.py)
- [HAM-CD 官方仓库](https://github.com/guanguanboy/ham-cd)：已核验 `changedetection/script/train_HAM-CD.py` 与 `changedetection/utils_func/lovasz_loss.py`，确认 CE+2×Lovász-Softmax、`classes='present'` 与 `per_image=False`。此处仅借鉴损失，不宣称复现 HAM-CD 网络或论文指标。
- [Lovász-Softmax 原作者代码（MIT）](https://github.com/bermanmaxim/LovaszSoftmax)（实现时核对许可证、保留应有署名）。

当前未访问服务器实际权重、预测掩码或原始影像，本文所列原因是根据日志与代码提出的可检验假设。提供的代码是明确修改位置的实现片段，尚未在 TIER-CD 环境实跑；执行代理必须补齐接口、运行验收项并记录实际结果，不得将本文写成已经完成的实验报告。
