# Run8 · 双时相证据与结构修复分工

[改进方案](../../../docs/temporary/TIER-CD_Run8_双时相证据与结构修复分工及基线稳定化方案.md) · [预注册计划](../../../docs/experiments/v1_tier/Run8_plan.json) · [设计与执行记录](../../../docs/experiments/v1_tier/Run8_设计与执行记录.md) · [服务器与数据](../../../docs/TIER-CD_服务器环境与数据说明.md)

主阶段已批准，`stages.main.approved=true`。物理 GPU1 串行运行，启动每个训练或诊断任务前至少需要 8,000 MiB 空闲显存。只有主阶段获批且设置 `APPROVED=1` 才能执行。

## 本地预演

从项目根目录运行。两个 `--dry-run` 均只读，尚无训练产物时汇总会显示 `complete=false`。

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

`prepare_assets.sh` 检查两库训练集原型路径。严格 smoke 检查预训练参数、原型、八臂训练与部署路径。只在 I 和 ALL 中装入同库 K=16 原型。预演中的 `*_best_F1=*.pth` 在任务运行时由相应分支的 `summary.json` 解析。

## 主阶段

本轮在服务器后台等待 QuadTally-CD Run2-A 和 CASA-CD Run9 全部退出。每 60 秒检查一次调度进程和 GPU1 上的训练进程。查看 `tail -n 20 /tmp/v1_run8_main_queue_gpu1.log` 可区分等待和正式执行。等待期间尚未创建 `Run8_queue_state.json`，勿另行启动。

下方为直接启动命令，仅在前序项目均已结束且没有等待进程或在跑的 Run8 队列时使用。保持物理卡、`GPU`、`CUDA_VISIBLE_DEVICES` 和计划一致。

```bash
GPU=1 APPROVED=1 STAGE=main BACKGROUND=1 bash train_scripts/v1_tier/Run8/queue_gpu1.sh
bash train_scripts/v1_tier/Run8/queue_gpu1.sh --status
```

前台启动可省略 `BACKGROUND=1`。后台日志默认 `/tmp/v1_run8_main_queue_gpu1.log`，可用 `LOG` 覆盖。显存门槛 `MIN_FREE_MIB` 默认 8000，轮询间隔 `POLL_SECONDS` 默认 60 秒，等待上限 `MAX_WAIT_SECONDS` 默认 0 表示持续等待。队列和单项入口使用同一物理卡锁。

| 任务 | 数量 | 顺序和依赖 |
|---|---:|---|
| PREFIX | 2 | LEVIR、SYSU 各训练 epoch 0–4，按完整 200 轮调度，保留优化器、随机状态、日志与 best |
| 正式训练 | 8 | 每库依次 B → I → E → ALL，继承同库前缀，完成 epoch 5–199 |
| 验证诊断 | 40 | 各臂训练结束后分别诊断 best、last、epoch_010、epoch_030、epoch_059 |
| 主阶段汇总 | 1 | 其余 50 项完成后执行，检查配对与诊断，分别判定主门和模块贡献 |

每库实际训练 785 轮。seed 42，batch 16，BF16，训练和验证 worker 为 8/4。I、E 学生在 epoch 10、5 开启，峰值为 0.008、0.025。核对 epoch 5–9 的 B/I 与 E/ALL 配对。epoch 60 起两模块停止，SYSU 四臂共享弱光度增强，LEVIR 保持 basic。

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
- `training_intervals` 读取 `innovation_stats.jsonl` 和 `grad_diag.jsonl`。I 统计 10–29、30–59 的两方向正权覆盖、扣重前后质量、Z、η 和加权前后的裕量梯度。E 另含 5–9，记录四类选窗覆盖、奖励份额、边界配对、内部支持与修复和保护的梯度占比。计数和质量按段求和后再算占比，分母为零记 null。Z、η、损失与按批次定义的权重份额按段取均值。共享参数梯度范数比及有效余弦按探针取中位数。
