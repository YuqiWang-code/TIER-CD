# TIER-CD Run7 · 共用前五轮的双模块消融

[研究方案](../../../docs/temporary/TIER-CD_Run7_基线稳定性与双模块改进方案.md) · [预注册计划](../../../docs/experiments/v1_tier/Run7_plan.json) · [服务器与数据](../../../docs/TIER-CD_服务器环境与数据说明.md)

**主阶段已完成（2026-12-27）**　物理 GPU1 串行完成 51/51 个任务。空闲显存门槛从默认 20,000 MiB 调至 8,000 MiB，沿用原队列状态继续执行。见[执行记录](../../../docs/experiments/v1_tier/Run7_设计与执行记录.md)和[最终报告](../../../docs/experiments/v1_tier/Run7_main_report.json)。

下列命令从项目根目录执行，服务器环境为 `tiercd`。训练入口读取计划中的物理 GPU，仅运行已批准阶段。

## 运行前

```bash
source ~/miniforge3/etc/profile.d/conda.sh
conda activate tiercd
cd /home/yqwang/projects/TIER-CD
nvidia-smi
bash train_scripts/v1_tier/Run7/prepare_assets.sh
CUDA_VISIBLE_DEVICES=1 python tools/smoke_run7.py --device cuda --strict-assets
bash train_scripts/v1_tier/Run7/queue_gpu1.sh --dry-run
```

`prepare_assets.sh` 检查两个训练集原型库路径，严格 smoke 检查库与计划的一致性、各训练模式和部署路径。B、E 和 PREFIX 均不加载原型库。预演只打印命令与依赖关系，尚未产生的 best 路径以 `*_best_F1=*.pth` 表示，执行时读对应 `summary.json` 中的实际文件名。

本地可直接用 `python tools/queue_run7.py --dry-run`、`python tools/summarize_v7_val.py --dry-run` 和 `python tools/smoke_run7.py --device cpu`。两种 dry-run 都不写状态或报告。

## 主阶段

确认卡空闲、服务器代码版本与计划一致，并在批准后设置 `Run7_plan.json` 中的 `stages.main.approved=true`。全程固定 `GPU` 和 `CUDA_VISIBLE_DEVICES` 与 plan 一致，保留相同的代码、数据划分、预训练权重和 worker 配置。

```bash
GPU=1 APPROVED=1 STAGE=main BACKGROUND=1 bash train_scripts/v1_tier/Run7/queue_gpu1.sh
bash train_scripts/v1_tier/Run7/queue_gpu1.sh --status
```

不设 `BACKGROUND=1` 时在前台运行，`train_screen.sh` 同样在前台串行执行。每次占用 GPU 前等待显存空闲达到 `MIN_FREE_MIB`（默认 20000），`POLL_SECONDS` 默认 60，`MAX_WAIT_SECONDS` 默认 0 表示持续等待。队列与单任务入口共用物理卡锁。后台日志默认写入 `/tmp/v1_run7_main_queue_gpu1.log`，可用 `LOG` 覆盖。

| 顺序 | 任务 | 产物 |
|---|---|---|
| 1 | PREFIX_LEVIR、PREFIX_SYSU | C1 按完整 200 轮学习率训练 epoch 0–4，各保存一次主模型状态、优化器与前五行日志 |
| 2 | LEVIR 和 SYSU 各按 B → I → E → ALL 执行 | 各自继承同库 PREFIX，运行 epoch 5–199，各自保留完整 200 轮记录与 best |
| 3 | 每组训练后依次诊断 best、last、epoch_010、epoch_030、epoch_059 | 只读 val，五类权重分别匹配 B 的同类权重 |
| 4 | 汇总 | 2 个前缀、8 组训练、40 份诊断及 1 次汇总，共 51 个任务 |

B 在首次更新前保存配对批次，I 对照 B、ALL 对照 E 的 epoch 5–9。I 与 ALL 使用训练集 K=16 库，I 峰值为 0.008，E 峰值为 0.025，关闭项为 0。两库固定 seed 42。前缀单独计时，不作为消融组写入指标表。

## 恢复与单项诊断

```bash
GPU=1 APPROVED=1 RESUME=auto BACKGROUND=1 bash train_scripts/v1_tier/Run7/queue_gpu1.sh --reset-failed
```

队列保留已完成项，重试失败项及其受阻依赖。已有 `config.json`、`train_log.csv` 和 `last.pth` 的任务从同臂断点继续，未开始的分支从公共前缀启动。如果 PREFIX 在首轮中断，原配置一致、CSV 仅有表头、没有任何权重或已产生成绩时，`RESUME=auto` 从 epoch 0 重新开始。已有成绩但缺少匹配断点时停止，保留原文件。

若需只重置失败状态，使用 `APPROVED=1 bash train_scripts/v1_tier/Run7/queue_gpu1.sh --reset-failed-only`。如前缀或配对检查失败，先核对输入、代码版本和训练设置，再续训。

单项入口只用于手动运行已批准的任务，不更新整队状态。训练前应已有该任务所需的前序权重。下列为单项命令示例。

```bash
APPROVED=1 bash train_scripts/v1_tier/Run7/train_one.sh PREFIX_LEVIR 42
APPROVED=1 bash train_scripts/v1_tier/Run7/train_one.sh B_LEVIR 42
APPROVED=1 bash train_scripts/v1_tier/Run7/diagnose_one.sh B_LEVIR all 42
bash train_scripts/v1_tier/Run7/summarize.sh main
```

## 输出与过门

默认输出位于 `/home/yqwang/outputs/TIER-CD/v1_tier/`，包含 `Run7_queue_state.json`、`Run7_logs/`、`Run7_<ARM>_<LABEL>_seed42_strict/<DATASET>/` 和 `Run7_main_report.json`。权重位于 `/share_datasets/yqwang/checkpoints/TIER-CD/v1_tier/`。

汇总按每轮全量混淆矩阵重算未舍入 F1，同分取早。报告分别给出两库各组的六项指标、分段同轮差、最佳连续五轮、Tail20、实际额外耗时和吞吐。每库要求相对 B 的 F1 提升至少 0.50 pp、IoU 严格提高、Tail20 降幅不超过 0.30 pp。交付同时要求六项均严格提高。I 与 E 贡献各自都要求单项增益与叠加增益为正。

队列成功表示产物完整，性能结论以报告为准。每个启用模块的分支应有 9 条梯度记录。汇总在缺记录、配对不符或诊断不完整时返回非零，dry-run 允许尚未产生结果。指标表只收录配对通过、已完成 200 轮连续 strict-val 的分支。阶段只访问验证集，候选冻结后再按协议独立评估 test。
