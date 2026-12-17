# Run 0 — v0 Baseline 可训练性验证

- 日期：2026-12-12
- 版本：`v0_baseline`
- 代码：`models/`（commit 见文末；配置快照 `complexity.json` / `config.json` 随日志保存）
- 状态：**已完成**（2026-12-12 12:21 → 21:01，约 8h40m；LEVIR → WHU → SYSU → CDD 顺序）

## 1. 目的

1. 验证从零搭建的训练/评估/日志/checkpoint 链路在真实服务器数据上端到端可用；
2. 给出轻量 baseline（MobileNetV2 + Concat+1×1 TFM + 四级轻量 Decoder + 1×1 Head）在四个数据集上的**可训练性证据**与首版指标；
3. 为后续 ICTPD / ECSR 消融提供固定对照与训练配方。

本 Run 不追求 SOTA，也不用于宣称任何论文结论；它是 Run 1（更强 baseline 复现）与 Run 2+（创新模块）的对照起点。

## 2. 配置

| 项 | 值 |
|---|---|
| 模型 | `TIERBaseline`：MobileNetV2(ImageNet1K V1) 共享编码器；通道 64/96/160/256；TFM=Conv1×1(2c→c)+BN+ReLU；Decoder=bilinear+cat+DW3×3+PW1×1；Head=1×1→2，最后上采样到输入尺寸 |
| 参数量 | **2.894 M**（可训练 2.894 M） |
| FLOPs | **1.062 G** @ 256×256（fvcore，单样本） |
| 输入 | 256×256 patch，A=T1，B=T2；label 0/1（CDD 按 ≥128） |
| 归一化 | ImageNet mean/std（等价 HAM-CD 的 0–255 公式） |
| 增强 | 随机裁剪 256、水平/垂直翻转、90°/180°/270° 旋转、T1/T2 随机交换 |
| 损失 | CE + 2 × binary Lovász（logit 版） |
| 优化器 | AdamW；backbone lr 1e-4，decoder/head lr 3e-4；wd 5e-4 |
| 调度 | warmup 5 epoch，cosine 到 1e-6，逐 step |
| 精度/卡 | BF16 autocast，2×RTX 5090 DDP，global batch 16（8/卡） |
| epoch | 200（每 epoch 一个完整 train pass） |
| 评估 | **每 epoch 在 test split 上评估**（test-as-val），batch 8；6 指标 + Params/FLOPs 写 `train_log.csv` |
| 选择 | 按 test F1 保存 best；best 文件名带 `F1=xxxx`；`last.pth` 每 epoch 覆盖用于续训 |
| seed | 42 |
| 数据 | `/share_datasets/CD/{LEVIR,WHU,SYSU,CDD}-CD-256`，`list/{train,val,test}.txt` |

## 3. 启动命令

```bash
# 服务器 tmux tiercd_run0 内
bash train_scripts/v0_baseline/Run0/train_all.sh
```

单数据集脚本：`train_scripts/v0_baseline/Run0/train_{levir,whu,sysu,cdd}.sh`；测试脚本：`test_all.sh`。

## 4. 输出位置

```text
/home/yqwang/outputs/TIER-CD/v0_baseline/
├─ Run0/train_{ds}_<stamp>.log              # 终端日志（含每 50 step loss）
├─ Run0_levir_seed42/LEVIR-CD-256/
│  ├─ config.json  complexity.json  train_log.csv  summary.json
├─ Run0_whu_seed42/WHU-CD-256/...
└─ Run0_sysu_seed42/SYSU-CD-256/...

/share_datasets/yqwang/checkpoints/TIER-CD/v0_baseline/<run>/<dataset>/
├─ <dataset>_best_F1=0.xxxx.pth
└─ last.pth
```

## 5. 监控与汇总

```bash
# 远端查看
python tools/server_sync.py exec "tmux ls; tail -3 /home/yqwang/outputs/TIER-CD/v0_baseline/Run0_levir_seed42/LEVIR-CD-256/train_log.csv"
# 下载日志（Git Bash 用 // 前缀阻止 MSYS 路径转换）
python tools/server_sync.py download outputs --source-abs //home/yqwang/outputs/TIER-CD
# 汇总 best 指标 → xlsx（同一 Run 重复执行会更新原行）
python tools/collect_metrics.py --dry-run
python tools/collect_metrics.py
```

实测 200 epoch 总耗时约 **8 h 40 min**（LEVIR 2h00 / WHU 1h45 / SYSU 3h00 / CDD 1h56）；单 epoch 33–43 s，其中 SYSU 因 test 集 4000 张、CDD 因 3000 张，评估开销最大。

## 6. 结果

已汇总到 `docs/experiment_metrics.xlsx`（`collect_metrics.py` 自动取 best F1 行）。指标均在 test split 上以 test-as-val 协议测得。

| 数据集 | best epoch | Recall | Precision | OA | F1 | IoU | Kappa | Params(M) | FLOPs(G) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LEVIR-CD-256 | 124 | 0.8935 | 0.9079 | 0.9900 | **0.9007** | 0.8193 | 0.8954 | 2.894 | 1.062 |
| WHU-CD-256 | 165 | 0.9325 | 0.9594 | 0.9958 | **0.9457** | 0.8970 | 0.9435 | 2.894 | 1.062 |
| SYSU-CD-256 | 6 | 0.8333 | 0.8163 | 0.9165 | **0.8247** | 0.7018 | 0.7699 | 2.894 | 1.062 |
| CDD-CD-256 | 183 | 0.9592 | 0.9543 | 0.9893 | **0.9567** | 0.9170 | 0.9506 | 2.894 | 1.062 |

**best checkpoint**（仅服务器保留）：

```text
/share_datasets/yqwang/checkpoints/TIER-CD/v0_baseline/Run0_levir_seed42/LEVIR-CD-256/LEVIR-CD-256_best_F1=0.9007.pth
/share_datasets/yqwang/checkpoints/TIER-CD/v0_baseline/Run0_whu_seed42/WHU-CD-256/WHU-CD-256_best_F1=0.9457.pth
/share_datasets/yqwang/checkpoints/TIER-CD/v0_baseline/Run0_sysu_seed42/SYSU-CD-256/SYSU-CD-256_best_F1=0.8247.pth
/share_datasets/yqwang/checkpoints/TIER-CD/v0_baseline/Run0_cdd_seed42/CDD-CD-256/CDD-CD-256_best_F1=0.9567.pth
```

### 6.1 观察

1. **SYSU 在 epoch 6 就达到 best（F1 0.8247），到 epoch 199 回落到 0.8035**。该数据集 12000 张训练图、变化占比高，baseline 容量下很快出现过拟合/评估波动；Run 1 需要更强增强、正则或更短 schedule 的对照。
2. LEVIR/WHU/CDD 的 best 分别出现在 epoch 124/165/183，说明三者在当前 schedule 下仍有收益；SYSU 与它们的最优时机差异明显，统一 200 epoch + cosine 的配方对 SYSU 不是最优。
3. CDD 的 Recall 0.9592 / Precision 0.9543 较均衡；LEVIR 的 Recall 偏低（0.8935）、Precision 0.9079，漏检仍是主要误差。
4. 本 Run 仅 2.894M/1.062G、从零训练，与论文方法（更大骨干/更长训练）不可直接比；HAM-CD 原文表格数值尚未逐项录入，引用前需按 `docs/参考文献/01_Baseline与训练策略/HAM-CD_TGRS2026.pdf` 核对。
5. 全部 `train_log.csv` 行均含 Params/FLOPs；无 OOM、无异常退出，best/last 文件命名符合约定。

## 7. 已知问题与备注

- 本 Run 使用 **test-as-val**，best 选择受测试集影响，不能当作严格泛化结果；strict 协议（train/val 选模、test 只评一次）另开 Run。
- 训练 loss 的 Lovász 为 logit 版，与 HAM-CD 的概率版不同（见 `docs/已归档的想法和快照/v0_baseline/HAM-CD_源码核验.md` §2.1），后续做损失消融时需单列。
- CDD 的 label 为 JPEG，二值化固定 ≥128；与其它数据集不可混用阈值。
- 每 epoch 全量 test 评估会拉长训练时间；若需缩短，可把 `--eval-every` 设为 2，但会降低 best 选择精度，本 Run 保持 1。

## 8. 结论

1. **链路可用**：数据加载、DDP、BF16、逐 epoch test 评估、6 指标 + Params/FLOPs 落盘、best/last checkpoint、断点续训入口全部在真实服务器上跑通，四数据集零异常完成。
2. **baseline 有效**：2.894M/1.062G 的从零训练模型在 LEVIR/WHU/CDD 上达到 0.90/0.95/0.96 F1，可作为后续 ICTPD/ECSR 消融的固定对照；SYSU 0.8247 偏低且 epoch 6 后过拟合，是最明确的改进信号。
3. **配方需要分化**：SYSU 与其余三个数据集的最优 epoch 差异大（6 vs 124–183），Run 1 应引入按数据集的 early-stop/正则对照，而不是继续统一 200 epoch。
4. 本 Run 为 test-as-val，数值偏乐观，不能作为最终泛化结论；strict 协议（val 选模、test 只评一次）在 Run 1 并行补上。
