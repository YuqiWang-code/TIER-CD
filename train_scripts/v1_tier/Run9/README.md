# Run9 · 双时相证据分配与局部结构修复

[改进方案](../../../docs/temporary/TIER-CD_Run9_双时相证据分配与局部结构修复及基线稳定化方案.md) · [预注册计划](../../../docs/experiments/v1_tier/Run9_plan.json) · [设计与执行记录](../../../docs/experiments/v1_tier/Run9_设计与执行记录.md) · [服务器与数据](../../../docs/TIER-CD_服务器环境与数据说明.md)

**主阶段已完成。** 2026-12-29 14:22:43（北京时间），`run9-evidence-1` 在 GPU0 完成两个公共前缀、八组训练、40 份验证诊断和一次汇总，失败 0 项。[队列记录](../../../outputs/v1_tier/Run9_queue_state.json) · [正式报告](../../../docs/experiments/v1_tier/Run9_main_report.json) · [执行结果](../../../docs/experiments/v1_tier/Run9_设计与执行记录.md#6-执行结果)

本轮仅使用 LEVIR-CD-256 与 SYSU-CD-256 的 train / val，双数据集总门未通过。已有结果用状态查询和本地汇总复核，勿重复启动已完成的队列。

## 本地预演

从项目根目录运行。队列预演显示 `51 tasks`。完整同步后，汇总预演应返回 `complete=true`、`all_pass_both_datasets=false`、`recommend_seed_confirmation=false`。

```bash
python tools/queue_run9.py --dry-run
python tools/summarize_v9_val.py --dry-run
python tools/smoke_run9.py --device cpu
python tools/collect_metrics.py --version v1_tier --dry-run
```

## 服务器准备

```bash
source ~/miniforge3/etc/profile.d/conda.sh
conda activate tiercd
cd /home/yqwang/projects/TIER-CD
nvidia-smi
bash train_scripts/v1_tier/Run9/prepare_assets.sh
bash train_scripts/v1_tier/Run9/queue_gpu0.sh --dry-run
```

`prepare_assets.sh` 检查两库训练集原型路径。严格 smoke 检查预训练参数、原型、八臂训练与部署路径，并用 8 个 worker 核对 SYSU 四组在 epoch 60 的样本、图像和 GT。只在 I 和 ALL 中装入同库 K=16 原型。预演中的 `*_best_F1=*.pth` 在任务运行时由相应分支的 `summary.json` 解析。

## 主阶段启动参数（执行存档）

Run9 使用 `--impl-version 9`，前缀另加 `--run9-prefix`。正式执行须在主阶段获批、`stages.main.approved=true` 且 `APPROVED=1` 时进行。计划、物理卡、`GPU` 和 `CUDA_VISIBLE_DEVICES` 均为 0。

```bash
GPU=0 APPROVED=1 STAGE=main BACKGROUND=1 bash train_scripts/v1_tier/Run9/queue_gpu0.sh --auto-start
bash train_scripts/v1_tier/Run9/queue_gpu0.sh --status
```

前台启动可省略 `BACKGROUND=1`。后台日志默认 `/tmp/v1_run9_main_queue_gpu0.log`，可用 `LOG` 覆盖。队列和单项入口使用同一物理卡锁，各训练任务使用独立的 `MASTER_PORT`。默认从 29918 到 29927。

`--auto-start` 在物理卡锁内每 15 秒检查 GPU0，空闲达到 4,608 MiB 后运行严格 BF16 冒烟。结果写入 `$OUTPUT_ROOT/v1_tier/Run9_gpu_smoke.json`。若冒烟失败，队列退出，不启动训练。等待和冒烟期间查看后台日志，开始训练后使用 `--status`。

GPU0 严格冒烟使用 batch 16、256×256、BF16。每组各测 epoch 5、10、30、59、60 的合成训练步，ALL 另测从 59 恢复的 60。每步独立记录耗时、PyTorch 峰值分配和峰值保留显存，以及同步后由 nvidia-smi 读取的本进程显存。分组及全局分别取各列最大值，单位 MiB。进程读数是步末采样，可能遗漏瞬时峰值。

按 `training_memory` 中峰值保留与最大进程采样的较大值加 512 MiB，向上取整到 128 MiB 的倍数作为启动门槛。并发上限取整卡容量除以门槛向下取整，最多 8 项。调度器每 15 秒按实际空闲显存补位，优先启动已满足依赖的训练。恢复时沿用同一入口，已完成的任务跳过。

| 任务 | 数量 | 顺序和依赖 |
|---|---:|---|
| PREFIX | 2 | LEVIR、SYSU 可并行。各训练 epoch 0–4，按完整 200 轮调度，保留优化器、随机状态、日志与 best |
| 正式训练 | 8 | 每库继承本库前缀，训练 epoch 5–199。前缀完成后可启 B。B 完成 epoch 5 且首批参考就绪后可启 E。B 完成 epoch 9 后可启 I，E 完成 epoch 9 后可启 ALL |
| 验证诊断 | 40 | 本臂和同库 B 完成训练后可诊断，ALL 另等同库 E。每臂检查 best、last、epoch_010、epoch_030、epoch_059 |
| 主阶段汇总 | 1 | 其余 50 项完成后执行，检查配对与诊断，分别判定主门和模块贡献 |

每库实际训练 785 轮。seed 42，batch 16，BF16，训练和验证 worker 为 8/4。I、E 学生在 epoch 10、5 开启，峰值为 0.008、0.025。epoch 5 分叉后的首批，I、E、ALL 各自与同库 B 核对样本顺序、双时相输入、标签和更新前 logits。epoch 5–9 逐轮对比 B/I、E/ALL 的主损失（日志保留六位小数）和全量验证 TP、FP、FN、TN。epoch 60 起两模块停止，SYSU 四组保留弱光度增强，仅将骨干学习率高于 1e−6 的部分减半。骨干 BN 的可训练 γ、β 随 encoder 参数组一起降速，BN 继续更新运行统计，更新规则不变。LEVIR 保持 basic 与原始学习率。

I9 将部分正支持错误的裕量梯度移向同图同方向的临界错误。E9 从原窗向有结构参考的内部漏检和近误检分配部分逐点监督，保护相邻弱 TP 和原窗临界 FP。I 学生生效前 E 与 ALL 同步。生效后 E 新增位置让出 I 的正支持，沿用原始选窗和归一化。

每库固定 256 对 val 图像。所有诊断匹配同库同类型 B，ALL 另匹配同类型 E。best 各自取全量 val 最佳轮。跨轮只比较 10→30、30→59、59→199，在终点分别读取本臂和对照臂的上一固定点。I、E 对照 B，ALL 对照 E。梯度探针按 epoch 10、20、30、59 的首、中、末批采集，六个辅助臂各 12 条，共 72 条。

## 恢复与单项运行

```bash
GPU=0 APPROVED=1 RESUME=auto BACKGROUND=1 bash train_scripts/v1_tier/Run9/queue_gpu0.sh --auto-start --reset-failed
```

原队列保留已完成项，重新调度失败及受阻项。已有配置、日志和 `last.pth` 的分支从同臂断点继续。尚未启动的分支继承公共前缀。只需重置失败状态时使用 `APPROVED=1 bash train_scripts/v1_tier/Run9/queue_gpu0.sh --reset-failed-only`。单项入口依赖现有前序权重，独立执行且不改队列状态。

```bash
APPROVED=1 bash train_scripts/v1_tier/Run9/train_one.sh PREFIX_LEVIR 42
APPROVED=1 bash train_scripts/v1_tier/Run9/train_one.sh B_LEVIR 42
APPROVED=1 bash train_scripts/v1_tier/Run9/diagnose_one.sh ALL_SYSU all 42
bash train_scripts/v1_tier/Run9/summarize.sh main
```

## 输出与门控

默认输出根目录为 `/home/yqwang/outputs/TIER-CD/v1_tier/`，权重根目录为 `/share_datasets/yqwang/checkpoints/TIER-CD/v1_tier/`。队列状态、日志、分支输出和汇总分别存于 `Run9_queue_state.json`、`Run9_logs/`、`Run9_<ARM>_<LABEL>_seed42_strict/<DATASET>/` 和 `Run9_main_report.json`。

- `complete` 表示产物齐全且通过配对和诊断核查。正式汇总缺项时返回非零。指标表只收录配对通过且完整记录 200 轮 strict-val 的正式分支。
- `all_pass_both_datasets` 要求每库 ALL 对同库 B 的最佳 F1 提升至少 0.50 pp、IoU 提高、Tail20 降幅不超过 0.30 pp、最佳轮六项均严格提高。按全量混淆矩阵重算未舍入 F1，同分取早。
- `recommend_seed_confirmation` 还要求两库 I−B、ALL−E、E−B、ALL−I 的 F1 均为正。后续种子、归因对照和冻结测试另行立项。
- `trajectory_vs_B` 与 `trajectory_vs_E` 报告各段同轮差的均值、中位数及胜场。`run8_reference` 比较 B9、ALL9 与 Run8 同组，`run7_best_single` 对照 Run7 的较优单模块。在输出根目录保留两轮历史日志。SYSU-B 的 `tail_recall_recovered` 表示 Tail20 召回提高且内部漏检减少。`supports_stabilization` 还要求早期与采样匹配、最佳 F1 不降、Tail20 F1 提高、Precision/OA/IoU/Kappa 不降且 FP 不增加。`control_anchor` 优先指向前段不可比时的 B8-59，前段匹配而召回未恢复时指向 B9-59。对照另行登记，不加入本次队列。
- `training_intervals` 分段汇总 I 的各裕量档质量和梯度、E 的原窗和新增位置、排除 I 正支持前后的内部转移量。`gradient_medians_by_epoch` 分轮统计共享参数梯度与分类头权重增量。未触发批次贡献零范数，余弦留空。
- `diagnostics` 的跨轮 `paired` 以实验组起点固定像素，分开统计两臂共同错误、共同正确和有分歧的区域。`target_margin_delta` 按本库全量 B 的 F1 加 0.005 得到目标 f，按 (2−f)×净找回 FN + f×净消除 FP 衡量各区对终点差异的贡献。
- 汇总将每份诊断中的 B、E、上一固定点起始计数与对应独立诊断的混淆矩阵及四类错误数逐项核对。全量 val 决定性能门，256 对子集用于解释机制。
