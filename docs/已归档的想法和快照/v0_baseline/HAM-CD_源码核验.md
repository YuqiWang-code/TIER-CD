# HAM-CD 源码核验与配方对照

> 已归档 · 2026-12-16　项目采用的基线配方见[Run1 定稿报告](Run1_定稿报告.md)。

- 日期：2026-12-12
- 对象：HAM-CD 官方仓库 `https://github.com/guanguanboy/ham-cd`
- 本地浅克隆：`.tmp/ham-cd`（已 gitignore），HEAD `99ec0b2`（2026-01-19，update readme）
- 目的：在写 Run 1（baseline）之前，确认哪些训练配方可以复用、哪些实现与现实不符，避免"照着 README 跑一遍就当作复现"。

> 结论先行：HAM-CD 的**数据增强、损失形式、优化器和 test-as-val 评价方式可以复用**；但仓库当前 `train_HAM-CD.py` 在常见数据量下**只训练一个 epoch，且评估/保存分支永远不触发**，其 `--max_iters` 实际不参与训练循环。Run 1 必须用我们自己的 epoch 循环与调度，不能声称"直接复现官方脚本"。

---

## 1. 仓库结构与运行方式

| 项 | 内容 |
|---|---|
| 框架 | 基于 ChangeMamba/MambaCD 的检测框架，`changedetection/script/train_HAM-CD.py` 为入口 |
| 骨干 | VMamba（`configs/vssm1/vssm_small_224.yaml`），需要编译 `kernels/selective_scan` CUDA 扩展 |
| 依赖 | 见 `requirements.txt`：timm 0.4.12、einops、mamba_ssm、selective_scan 等 |
| README 命令 | `--batch_size 8 --crop_size 256 --max_iters 320000 --model_type MambaBCD_Small`，路径全部写死为 `/data/lgl/...` |
| 卡号 | `train_HAM-CD.py` 内 `CUDA_VISIBLE_DEVICES='3'` 硬编码（约第 152 行），单卡 |
| 数据路径 | `--train_dataset_path <split>/train` + `--train_data_list_path <split>/train_list.txt`，目录为 `T1/T2/GT` |

**我们的环境不满足直接运行**：`tiercd` 未安装 `mamba_ssm` / `selective_scan`，且 RTX 5090 为 `sm_120`，仓库的 CUDA 扩展未针对该架构验证。因此 Run 0/Run 1 只复现配方，不加载 VMamba。

---

## 2. 训练配方核验

### 2.1 损失

`changedetection/script/train_HAM-CD.py:93-103`：

```python
ce_loss_1 = F.cross_entropy(output_1, labels, ignore_index=255)
lovasz_loss = L.lovasz_softmax(F.softmax(output_1, dim=1), labels, ignore=255)
...
#main_loss = ce_loss_1 + 0.75 * lovasz_loss + 0.25 * edge_loss
main_loss = ce_loss_1 + 2 * lovasz_loss
final_loss = main_loss
```

- 实际使用 **CE + 2 × Lovász-softmax**；`EdgeLoss` 被实例化（第 73 行）但在注释掉的公式里，未参与反传。
- `lovasz_softmax` 的输入是 **softmax 概率**，不是 logits；这在数值上等价于在概率空间做 Lovász 扩展，与常见的 `lovasz_hinge(logits)` 不完全相同。本项目当前 `binary_lovasz_loss` 用 logit margin（等价二类 Lovász hinge），属于**有意偏差**，需在消融中记录；若后续发现训练不稳定，可切换为概率版对齐。
- 论文若声称使用了 edge loss，与当前代码不一致；以代码为准。

### 2.2 优化器与调度

`train_HAM-CD.py:70-72`、`176-185`：

- `AdamW(lr=1e-4, weight_decay=5e-4)`，`--momentum 0.9` 未被使用。
- **没有 scheduler、没有 warmup、没有梯度裁剪、没有 AMP**。
- `--start_iter`（第 176 行）定义了但从未使用；resume 只恢复模型权重，不恢复 optimizer/epoch。

### 2.3 迭代与评估（关键缺陷）

`train_HAM-CD.py:75-120`：

```python
elem_num = len(self.train_data_loader)
train_enumerator = enumerate(self.train_data_loader)
for _ in tqdm(range(elem_num)):
    ...
    if (itera + 1) % 10 == 0:
        print(...)
        if (itera + 1) % 2000 == 0:
            self.deep_model.eval()
            rec, pre, oa, f1_score, iou, kc = self.validation()
            if f1_score > best_f1:
                torch.save(... f'{itera + 1}_model.pth')
```

- 训练循环固定为 **`len(train_loader)` 次迭代 = 一个 epoch**。`--max_iters` 只用于 `self.epoch = max_iters // batch_size`（第 53 行），而 `self.epoch` 从未使用；`max_iters` 也没有传给 DataLoader 的采样器（`make_data_loader.py:211` 虽然传了 `args.max_iters`，但 Dataset 只在 `max_iters is not None` 时重复列表，训练循环仍只取 `len(loader)` 次）。
- 评估条件是 `itera % 2000 == 0`，而 LEVIR 636 张 / batch 16 ≈ 40 iter，SYSU 12000 / 16 = 750 iter；**都到不了 2000**，所以按当前代码：不评估、不保存 best，训练结束即退出。
- 结论：README 的 `max_iters 320000` 是"口号"，不是实际循环预算；仓库代码无法直接产生论文中的长训练结果。复现其数字必须自行重写循环或在 DataLoader 层重复采样到 2000+ iter，并说明改动。

### 2.4 数据与增强

`changedetection/datasets/make_data_loader.py`：

- 读取：`imageio.imread` → `np.float32`；`label = label / 255`，训练/测试均如此；`ignore_index=255` 在 CE 中，但 label 已被除以 255，实际不会被当作 ignore（除非原始 mask 有 255 前景，除以 255 后变成 1）。
- 增强（`__transforms`，第 42-47 行）：随机裁剪 `random_crop_new`（无 padding，要求原图 ≥ crop）、水平翻转、垂直翻转、`random_rot`（`k = random.randrange(3)+1`，即 90°/180°/270°，**不是任意角**）、**没有时相交换**、没有光度增强。
- 归一化（`imutils.normalize_img`，第 11-19 行）：直接对 0–255 像素减 `mean=[123.675,116.28,103.53]`、除 `std=[58.395,57.12,57.375]`，等价于 `/255` 后减 `[0.485,0.456,0.406]` 除 `[0.229,0.224,0.225]`，即标准 ImageNet 归一化。
- 测试：`ChangeDetectionDatset(..., 256, None, 'test')`，不裁剪不缩放，保持原图分辨率；batch_size=1，num_workers=4。

### 2.5 评价

`changedetection/utils_func/metrics.py`：

- 全局混淆矩阵累计后计算：`F1 = 2PR/(P+R)`、`IoU = TP/(FP+FN+TP)`、`OA = (TP+TN)/N`、`Recall = TP/(TP+FN)`、`Precision = TP/(TP+FP)`；Kappa 按 `(po-pe)/(1-pe)`。
- `IoU` 只取变化类（第 58 行），不是 mIoU。
- 验证集就是测试集（`self.args.test_dataset_path`），即 **test-as-val**，存在模型选择偏差；本项目按用户要求保留该协议，但结果需标注"test-as-val"。

### 2.6 Checkpoint

- 只保存 `state_dict()`，文件名 `{iter}_model.pth`；不保存 optimizer、epoch、best_f1、args。
- 没有 `last.pth`，中断后无法严格续训；`--resume` 只做键匹配加载。
- 无 F1 入文件名，不满足本项目"best 文件名带 F1"的要求。

---

## 3. 数据划分核验

`changedetection/datasets/data_name_list/` 下的列表（行数即样本数）：

| 数据集 | HAM-CD train | HAM-CD val | HAM-CD test | 说明 |
|---|---:|---:|---:|---|
| LEVIR | 636 | — | 347 | 与服务器 `/share_datasets/CD/LEVIR-CD-256`（7,120/1,024/2,048 tile，即官方 LEVIR-CD 637 对的 445/64/128 划分 ×16 tile）**不一致**；HAM-CD 用的是自定义 256 patch 子集 |
| SYSU | 12000 | 4000 | 4000 | 与服务器 `SYSU-CD-256` 完全一致 |
| SECOND | 2968 | — | 1694 | 本项目不使用 |

**含义**：
1. 不能把 HAM-CD 在 LEVIR 上的 F1 直接与本地 LEVIR-CD-256 结果比较，除非确认划分一致；
2. 本项目的 LEVIR 结果应按"服务器 `list/` 划分"报告，并注明与 HAM-CD 的 list 不同；
3. 后续论文对比表需要给每个方法标注所用划分来源。

---

## 4. 预训练权重

- README 使用 `vssm_small_0229_ckpt_epoch_222.pth`（VMamba Small，ImageNet 预训练），未提供校验值；需从官方链接另行下载到 `/share_datasets/yqwang/pretrained_weight/`，本项目尚未下载（Run 0/1 不用 Mamba 骨干）。
- 若后续要做 Mamba 对照，需要先解决 `selective_scan` 在 sm_120 上的编译与显存问题，时间成本较高，建议放到骨干对比之后。

---

## 5. 与本项目 Run 0/Run 1 的差异表

| 项 | HAM-CD（代码实际） | 本项目（Run 0/v0） | 处理 |
|---|---|---|---|
| 骨干 | VMamba-Small，ImageNet 预训练 | MobileNetV2，torchvision 预训练，T1/T2 共享 | 轻量化目标决定，不可比参数量 |
| 损失 | CE + 2×Lovász-softmax（概率） | CE + 2×binary Lovász（logit） | 记录偏差；消融可对齐 |
| 优化器 | AdamW 1e-4 / 5e-4 | AdamW backbone 1e-4、head 3e-4 / 5e-4 | 分层学习率是刻意改动 |
| 调度 | 无 | warmup 5 epoch + cosine + min 1e-6 | 长训练需要 |
| 循环 | 1 epoch，`max_iters` 无效 | 200 epoch（本项目协议） | 必须自建 |
| 评估 | 每 2000 iter，实际不触发 | 每 epoch 在 test 上评估 | 满足用户"每 epoch 六指标" |
| 测试分辨率 | 原图（其 patch 为 256） | 256 patch | 数据形态一致 |
| Checkpoint | `{iter}_model.pth`，仅权重 | best 含 F1、last 含 optimizer/epoch | 满足用户要求 |
| 精度 | FP32 | BF16 autocast | 5090 上提速，需记录 |
| 卡数 | 单卡 | 2×5090 DDP | — |

---

## 6. Run 0 的决策

1. **采用**：CE + 2×binary Lovász、AdamW wd 5e-4、batch 16、crop 256、test-as-val、按 F1 保存 best、ImageNet 归一化、翻转/90° 旋转/随机裁剪。
2. **不采用**：VMamba 骨干与 CUDA 扩展、`max_iters` 语义、单 epoch 循环、无调度、仅 state_dict 的 checkpoint。
3. **待核**：HAM-CD 论文表格对应的实际训练 epoch 数（README 无法证明）；LEVIR 划分差异对 F1 的影响；概率版 Lovász 与 logit 版 Lovász 的差异（留作消融）。
4. **记录**：本文档作为"配置来源表"的基线部分；Run 1 完成后补充与论文数字的对照。

---

## 7. 复现所需命令（仅存档，当前环境不执行）

```bash
# 官方环境（需 CUDA 扩展编译，未在本项目验证）
cd .tmp/ham-cd
pip install -r requirements.txt
cd kernels/selective_scan && pip install .
cd ../.. && CUDA_VISIBLE_DEVICES=0 python changedetection/script/train_HAM-CD.py \
  --dataset SYSU --batch_size 16 --crop_size 256 --max_iters 240000 \
  --model_type MambaBCD_Small --cfg .../vssm_small_224.yaml ...
```

> 注意：按第 2.3 节，上述命令在当前代码下只会跑一个 epoch 且不保存 best；如要复现论文需先修循环与评估条件。
