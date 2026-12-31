# Run10 · C10 四库配对训练与 SYSU 置信约束对照

[研究方案](../../../docs/temporary/TIER-CD_Run10_双时相反事实证据与零均值结构修复及基线稳定化方案.md) · [预注册计划](../../../docs/experiments/v1_tier/Run10_plan.json) · [设计与执行记录](../../../docs/experiments/v1_tier/Run10_设计与执行记录.md) · [服务器与数据](../../../docs/TIER-CD_服务器环境与数据说明.md)

**2026-12-30 已批准 `main` 和 `extension`，`raw` 未批准。** 版本 `run10-evidence-2` 使用同一 C10 配方。每库一个前缀、B/I/E/ALL 四个正式分支，训练只使用 train 与 val。主阶段和扩展阶段可独立执行，SYSU B10-raw 从主阶段的 SYSU-B 分叉，另计 180 轮。

| 阶段 | 数据集 | 任务数 | 状态与报告 |
|---|---|---:|---|
| `main` | LEVIR、SYSU | 51 | `Run10_queue_state.json`、`Run10_main_report.json` |
| `extension` | WHU、CDD | 51 | `Run10_extension_queue_state.json`、`Run10_extension_report.json` |
| `raw` | SYSU B10-raw | 2 | `Run10_raw_queue_state.json`、`Run10_raw_report.json` |

四库 F1 目标分别为 LEVIR >92%、SYSU >84%、WHU >95%、CDD >98%。只有冻结后的一次 strict-test 可确认达标。strict-val 的数值对照和同库模块贡献门分别报告。

## 本地预演

在项目根目录运行。队列预演只打印命令和依赖。

```bash
python tools/queue_run10.py --dry-run
python tools/queue_run10.py --stage extension --dry-run
python tools/queue_run10.py --stage raw --dry-run
python tools/smoke_run10.py --device cpu
python tools/summarize_v10_val.py --dry-run
python tools/summarize_v10_val.py --stage extension --dry-run
python tools/collect_metrics.py --version v1_tier --dry-run
```

## 服务器准备与预检

默认物理 GPU0。换卡前同步修改计划的 `gpu`、环境变量 `GPU` 和 `CUDA_VISIBLE_DEVICES`。脚本把所选物理卡映射到进程内的 `cuda:0`。先核对共享显存和数据目录。

```bash
source ~/miniforge3/etc/profile.d/conda.sh
conda activate tiercd
cd /home/yqwang/projects/TIER-CD
nvidia-smi
bash train_scripts/v1_tier/Run10/prepare_assets.sh
bash train_scripts/v1_tier/Run10/queue_gpu0.sh --dry-run
```

`prepare_assets.sh` 检查四个数据集的 `list/train.txt` 与 `list/val.txt`。CDD 的 JPEG 灰度标签以 ≥128 判前景。I10 使用本批次图像构造同源对照。正式预检还需要服务器上的 MobileNetV2 预训练权重。

单独获准预检时可在所选卡空闲后运行下列命令。严格模式在四库 16 组测量 BF16 训练显存，并在每库固定 32 个训练批次上试算。试算权重只用于预检。CPU 合成冒烟用于本地检查。启动任一阶段时，队列读取同一物理卡的 `run10-smoke-2` 报告，核对实现版本、16 组部署参数量、SYSU EMA、四库批次与计算预算。

```bash
export GPU=0 CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUBLAS_WORKSPACE_CONFIG=:4096:8
mkdir -p /home/yqwang/outputs/TIER-CD/v1_tier
python tools/smoke_run10.py --device cuda --strict-assets --preflight-batches 32 \
  > /home/yqwang/outputs/TIER-CD/v1_tier/Run10_gpu_smoke.json
```

## 主阶段与扩展阶段

本轮由 GPU0 上的后台父进程顺序执行两个前台队列。主阶段完成全部 51 项并写入完整汇总后，扩展阶段自动复用同卡 BF16 预检结果。性能门结论不影响阶段衔接。总日志为 `/tmp/v1_run10_main_extension_gpu0.log`。等待预检时查看 `/tmp/v1_run10_main_queue_gpu0.log`，预检通过后才生成主阶段状态文件。下方为单阶段启动与查询命令，已有后台队列时只查询状态。

只启动已获批的阶段。计划中对应的 `stages.main.approved` 或 `stages.extension.approved` 需为 true，并设置 `APPROVED=1`。已有完整预检可省略 `--auto-start`。保留该参数时，队列持有物理卡锁，在空闲显存达到计划的 4,608 MiB 后重新执行严格冒烟和四库试算，写入 `$OUTPUT_ROOT/v1_tier/Run10_gpu_smoke.json`。严格冒烟期间若 CUDA 显存不足，子进程退出释放显存，队列保留卡锁，等待一个轮询周期后要求至少 8,192 MiB 空闲，再用新进程重新执行完整预检。重试门槛仅用于预检，训练仍按成功报告实测调度。其他错误直接停止。仅在通过验证后才发布正式报告。

```bash
GPU=0 APPROVED=1 BACKGROUND=1 bash train_scripts/v1_tier/Run10/queue_gpu0.sh --auto-start
bash train_scripts/v1_tier/Run10/queue_gpu0.sh --status
```

扩展阶段独立启动。两阶段共用物理卡锁，一次运行一个队列。

```bash
GPU=0 STAGE=extension APPROVED=1 BACKGROUND=1 bash train_scripts/v1_tier/Run10/queue_gpu0.sh
STAGE=extension bash train_scripts/v1_tier/Run10/queue_gpu0.sh --status
```

默认后台日志为 `/tmp/v1_run10_<stage>_queue_gpu0.log`，状态与报告位于 `$OUTPUT_ROOT/v1_tier/`。省略 `BACKGROUND=1` 即前台运行。队列对每项启动前的实际空闲显存重新采样，默认每 15 秒补一项，优先训练。主阶段默认训练端口为 29928–29937，扩展阶段为 29938–29947。

[预检测量](../../../docs/experiments/v1_tier/Run10_设计与执行记录.md#5-训练前验证)的最高进程采样为 3,740 MiB，预算 4,352 MiB/任务，整卡空闲时最多 7 项。正式调度根据启动时的报告确定。每进程预算取本轮峰值保留显存和进程显存最大采样值的较大者，加 512 MiB 后向上取整到 128 MiB 的倍数。设置 `MIN_FREE_MIB` 可提高预检与训练的空闲门槛。并发上限取整卡容量除以训练门槛的整数部分，最多 8 项，可用 `MAX_PARALLEL` 下调。

| 任务 | 数量 | 依赖 |
|---|---:|---|
| PREFIX | 2 | 同库共享 epoch 0–4，按 200 轮曲线训练，保留历史最佳和完整续训状态 |
| B、I、E、ALL | 8 | B 从本库前缀分叉。B 完成 epoch 5 并写入 `first_batch.pth` 后可并行启动 I、E、ALL |
| 验证诊断 | 40 | 每组完成训练后取 best、last、epoch_010、epoch_030、epoch_059。全部等本库 B 完成，ALL 还要等 I 和 E |
| 汇总 | 1 | 前 50 项完成后写对应阶段报告 |

每库实际训练 785 轮，seed 42，batch 16，验证 batch 8，训练与验证 worker 数为 8 和 4。使用 `--architecture C10 --impl-version 10`，前缀加 `--run10-prefix`。B 只用主图及同库基线配方。I、E、ALL 对应启用 ICTPD-v10、ECSR-v10 或两者，每项峰值权重 0.02。两路均从 epoch 5 起生效，5–9 轮线性升高，60–119 轮衰减，120 轮起关闭。分叉首批比较更新前的正常输入、标签、输出和主损失。

SYSU 四组自 epoch 5 分叉起每 10 步更新一次 EMA，衰减系数 0.99，使用 EMA 权重验证。20–29 轮将置信约束权重增至 0.01，之后保持，60 轮起加入独立弱光度，全部参数沿用原余弦曲线。LEVIR、WHU、CDD 保持 basic，使用当前权重验证。梯度探针位于 10、30、59、100 轮首、中、末批，每阶段六个辅助组共 72 条。

每库固定 256 对 val 样本用于机制诊断。各参考组均匹配相同检查点类型，best 的实际文件名从各自 `summary.json` 解析。10→30、30→59、59→199 另读本组和对照组在起点的权重，ALL 分别对 B、I、E 配对。选模和性能门使用全量 strict-val 的未舍入 F1，同分取早。种子 43、44、独立预训练、SYSU 关闭 EMA 及短日程对照须另行审批。

## 恢复与单项执行

```bash
APPROVED=1 RESUME=auto BACKGROUND=1 bash train_scripts/v1_tier/Run10/queue_gpu0.sh --reset-failed
APPROVED=1 bash train_scripts/v1_tier/Run10/queue_gpu0.sh --reset-failed-only
```

两条命令分别用于恢复队列和只重置失败状态，扩展阶段加 `STAGE=extension`。恢复时保留完成项，已有配置、日志和本组 `last.pth` 的分支续训，其余新分支继承本库前缀。单项入口沿用审批和预检结果，依赖既有前序产物，独立于队列状态。

```bash
APPROVED=1 bash train_scripts/v1_tier/Run10/train_one.sh PREFIX_LEVIR 42
APPROVED=1 bash train_scripts/v1_tier/Run10/train_one.sh B_LEVIR 42
APPROVED=1 bash train_scripts/v1_tier/Run10/diagnose_one.sh ALL_SYSU all 42
STAGE=extension APPROVED=1 bash train_scripts/v1_tier/Run10/train_one.sh B_WHU 42
bash train_scripts/v1_tier/Run10/summarize.sh main --dry-run
bash train_scripts/v1_tier/Run10/summarize.sh extension --dry-run
```

## SYSU B10-raw

SYSU-B 在 epoch 19 末保留 `diagnostic_epoch_019.pth`、`best_through_019.pth`、`summary_through_019.json`、`train_log_through_019.csv` 和 `innovation_stats_through_019.jsonl`。当 main 与 raw 都已批准且分叉资产就绪后，使用 `train_raw.sh` 执行独立训练和汇总。

```bash
bash train_scripts/v1_tier/Run10/train_raw.sh --dry-run
APPROVED=1 BACKGROUND=1 bash train_scripts/v1_tier/Run10/train_raw.sh
bash train_scripts/v1_tier/Run10/train_raw.sh --status
```

`Run10_RAW_SYSU_seed42_strict` 使用 `--run10-raw` 和端口 29948。它继承 B 的历史最佳、日志、模型、EMA、BN、优化器、步数与随机状态，从 epoch 20 训练至 199，只关闭置信约束。后续中断使用同一入口加 `RESUME=auto` 和 `--reset-failed`。指标表只收录 main、extension 中完成 200 轮并且配对通过的正式分支。
