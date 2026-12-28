# Run8 · 双时相证据与结构修复分工

[改进方案](../../../docs/temporary/TIER-CD_Run8_双时相证据与结构修复分工及基线稳定化方案.md) · [预注册计划](../../../docs/experiments/v1_tier/Run8_plan.json) · [设计与执行记录](../../../docs/experiments/v1_tier/Run8_设计与执行记录.md) · [服务器与数据](../../../docs/TIER-CD_服务器环境与数据说明.md)

**主阶段已完成。** 2026-12-28 北京时间 02:58:11 至 14:33:35，物理 GPU1 并行完成[全部 51 项任务](../../../outputs/v1_tier/Run8_queue_state.json)，耗时 11 小时 35 分 24 秒。八组均完成 200 轮 strict-val，40 份诊断齐全。ALL 相对同库 B 的 F1 在 LEVIR 提升 0.1619 pp，在 SYSU 提升 0.1432 pp，双数据集总门未通过。未进入多种子确认，未冻结候选，未访问 test。见[执行结果](../../../docs/experiments/v1_tier/Run8_设计与执行记录.md#8-执行结果)与[正式报告](../../../docs/experiments/v1_tier/Run8_main_report.json)。

## 本地预演

从项目根目录运行。`--dry-run` 只读，队列末行显示实现版本和审批状态。使用已归档的 Run8 全部产物复核时，汇总应为 `complete=true`、`all_pass_both_datasets=false`、`recommend_seed_confirmation=false`。

```bash
python tools/queue_run8.py --dry-run
python tools/summarize_v8_val.py --dry-run
python tools/smoke_run8.py --device cpu
python tools/collect_metrics.py --version v1_tier --dry-run
```

## 服务器准备

```bash
source ~/miniforge3/etc/profile.d/conda.sh
conda activate tiercd
cd /home/yqwang/projects/TIER-CD
nvidia-smi
bash train_scripts/v1_tier/Run8/prepare_assets.sh
CUDA_VISIBLE_DEVICES=1 python tools/smoke_run8.py --device cuda --strict-assets
bash train_scripts/v1_tier/Run8/queue_gpu1.sh --dry-run
```

`prepare_assets.sh` 检查两库训练集原型路径。严格 smoke 检查预训练参数、原型、八臂训练与部署路径，并用 8 个 worker 核对 SYSU 四组在 epoch 60 的样本、图像和 GT。只在 I 和 ALL 中装入同库 K=16 原型。预演中的 `*_best_F1=*.pth` 在任务运行时由相应分支的 `summary.json` 解析。

## 主阶段

`run8-evidence-2` 使用 `--impl-version 8`，计划中的 `stages.main.approved=true` 对应已完成的主阶段。查看进度用 `bash train_scripts/v1_tier/Run8/queue_gpu1.sh --status`，无需重启队列。原启动命令要求物理卡、`GPU`、`CUDA_VISIBLE_DEVICES` 与计划一致，训练和诊断需设置 `APPROVED=1`。

```bash
GPU=1 APPROVED=1 STAGE=main BACKGROUND=1 bash train_scripts/v1_tier/Run8/queue_gpu1.sh
bash train_scripts/v1_tier/Run8/queue_gpu1.sh --status
```

前台启动可省略 `BACKGROUND=1`。后台日志默认 `/tmp/v1_run8_main_queue_gpu1.log`，可用 `LOG` 覆盖。队列和单项入口使用同一物理卡锁，各训练任务使用独立的 `MASTER_PORT`。

默认 `MAX_PARALLEL=8`、`MIN_FREE_MIB=4608`、`POLL_SECONDS=15`。调度器按任务依赖与 GPU1 实时空闲显存补位，优先启动训练。4,608 MiB 是启动新任务的空闲门槛，并发数随可用显存和已就绪任务数变化。`MAX_WAIT_SECONDS=0` 表示持续等待。

| 任务 | 数量 | 顺序和依赖 |
|---|---:|---|
| PREFIX | 2 | LEVIR、SYSU 可并行。各训练 epoch 0–4，按完整 200 轮调度，保留优化器、随机状态、日志与 best |
| 正式训练 | 8 | 每库继承本库前缀，训练 epoch 5–199。前缀完成后可启 B。B 完成 epoch 5 且首批参考就绪后可启 E。B 完成 epoch 9 后可启 I，E 完成 epoch 9 后可启 ALL |
| 验证诊断 | 40 | 本臂和同库 B 完成训练后可诊断，ALL 另等同库 E。每臂检查 best、last、epoch_010、epoch_030、epoch_059 |
| 主阶段汇总 | 1 | 其余 50 项完成后执行，检查配对与诊断，分别判定主门和模块贡献 |

每库实际训练 785 轮。seed 42，batch 16，BF16，训练和验证 worker 为 8/4。I、E 学生在 epoch 10、5 开启，峰值为 0.008、0.025。核对 epoch 5–9 的 B/I 与 E/ALL 配对。epoch 60 起两模块停止，SYSU 四臂共享弱光度增强，LEVIR 保持 basic。

E8 对 1 px 邻域及 2–4 px 外层配对。每个边界错误最多增加一个外层参考。内部漏检沿真值前景八连通路径取 4 步内参考，无可用参考才扩至 8 步并将补缺强度减半。保护半径仍为 4 px。I8 将扣重前、后证据质量的均值与剩余候选像素数的四分之一和 1 取最大值作为分母尺度。无剩余正支持时该方向梯度为零。

每库固定 256 对 val 图像。所有诊断匹配同库同类型 B，ALL 另匹配同类型 E。best 各自取全量 val 最佳轮。跨轮只比较 10→30、30→59、59→199，分别在终点诊断时读取同臂上一固定点。梯度探针按 epoch 10、20、30、59 的首、中、末批采集，六个辅助臂各 12 条，共 72 条。

## 恢复与单项运行

```bash
GPU=1 APPROVED=1 RESUME=auto BACKGROUND=1 bash train_scripts/v1_tier/Run8/queue_gpu1.sh --reset-failed
```

原队列保留已完成项，重新调度失败及受阻项。已有配置、日志和 `last.pth` 的分支从同臂断点继续。尚未启动的分支继承公共前缀。只需重置失败状态时使用 `APPROVED=1 bash train_scripts/v1_tier/Run8/queue_gpu1.sh --reset-failed-only`。单项入口依赖现有前序权重，独立执行且不改队列状态。

```bash
APPROVED=1 bash train_scripts/v1_tier/Run8/train_one.sh PREFIX_LEVIR 42
APPROVED=1 bash train_scripts/v1_tier/Run8/train_one.sh B_LEVIR 42
APPROVED=1 bash train_scripts/v1_tier/Run8/diagnose_one.sh ALL_SYSU all 42
bash train_scripts/v1_tier/Run8/summarize.sh main
```

## 输出与门控

默认输出根目录为 `/home/yqwang/outputs/TIER-CD/v1_tier/`，权重根目录为 `/share_datasets/yqwang/checkpoints/TIER-CD/v1_tier/`。队列状态、日志、分支输出和汇总分别存于 `Run8_queue_state.json`、`Run8_logs/`、`Run8_<ARM>_<LABEL>_seed42_strict/<DATASET>/` 和 `Run8_main_report.json`。

- `complete` 表示产物齐全且通过配对和诊断核查。正式汇总缺项时返回非零。指标表只收录配对通过且完整记录 200 轮 strict-val 的正式分支。
- `all_pass_both_datasets` 要求每库 ALL 对同库 B 的最佳 F1 提升至少 0.50 pp、IoU 提高、Tail20 降幅不超过 0.30 pp、最佳轮六项均严格提高。按全量混淆矩阵重算未舍入 F1，同分取早。
- `recommend_seed_confirmation` 还要求两库 I−B、ALL−E、E−B、ALL−I 的 F1 均为正。后续种子、归因对照和冻结测试另行立项。
- 分段统计同时报告验证误差、胜场、前后段峰值、训练吞吐与峰值分配显存。诊断耗时单列。若输出根目录含 Run7 历史日志，`run7_reference` 同时列出 B8 对 B7 和 ALL8 对 Run7-B、E、ALL 的变化，供复核基线漂移。
- `training_intervals` 分段汇总训练日志。I 统计 10–29、30–59 的候选数、扣重前后质量、补偿前后分母和裕量梯度、η 及最终加权梯度。E 另含 5–9，记录四类选窗覆盖、各视图和方向的修复、损伤、否决与奖励、两层边界配对和内部支持、修复和保护梯度占比。`e8_fp_2_4px_paired_fraction` 的分母为距 GT 2–4 像素的已选 FP，分子为其中获得配对的 FP，不计其他锚点的长距离配对。计数与质量按段求和后再算占比，分母为零记 null。Z、η、损失与按批次定义的权重份额按段取均值。
- `gradient_medians_by_epoch` 分轮列出共享参数梯度范数比和有效余弦的中位数，可单独查看 epoch 59 脉冲衰减末段。`support_bins` 与 `previous_support_bins` 按方向、绝对裕量分层，对照支持、相反、零支持三类及 I7 信号。跨轮统计使用起点分组。
- 汇总将每份诊断中的 B、E、上一固定点起始计数与对应独立诊断的混淆矩阵及四类错误数逐项核对。全量 val 决定性能门，256 对子集用于解释机制。
