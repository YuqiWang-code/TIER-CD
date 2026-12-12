# Run 0 — v0 Baseline 可训练性验证

- 日期：2026-12-12
- 版本：`v0_baseline`
- 代码：`models/`（commit 见文末；配置快照 `complexity.json` / `config.json` 随日志保存）
- 状态：**训练中**（LEVIR → WHU → SYSU → CDD 顺序，tmux `tiercd_run0`）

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

实测单 epoch：LEVIR 约 39–43 s（445 step + 2048 张 test 评估），200 epoch 约 2.2–2.4 h；四数据集预计 12–13 h。

## 6. 结果

待训练完成后填写（填写后同步到 `docs/experiment_metrics.xlsx`）。

| 数据集 | best epoch | Recall | Precision | OA | F1 | IoU | Kappa | Params(M) | FLOPs(G) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LEVIR-CD-256 | | | | | | | | 2.894 | 1.062 |
| WHU-CD-256 | | | | | | | | 2.894 | 1.062 |
| SYSU-CD-256 | | | | | | | | 2.894 | 1.062 |
| CDD-CD-256 | | | | | | | | 2.894 | 1.062 |

## 7. 已知问题与备注

- 本 Run 使用 **test-as-val**，best 选择受测试集影响，不能当作严格泛化结果；strict 协议（train/val 选模、test 只评一次）另开 Run。
- 训练 loss 的 Lovász 为 logit 版，与 HAM-CD 的概率版不同（见 `docs/temporary/HAM-CD_源码核验.md` §2.1），后续做损失消融时需单列。
- CDD 的 label 为 JPEG，二值化固定 ≥128；与其它数据集不可混用阈值。
- 每 epoch 全量 test 评估会拉长训练时间；若需缩短，可把 `--eval-every` 设为 2，但会降低 best 选择精度，本 Run 保持 1。

## 8. 结论

待填。
