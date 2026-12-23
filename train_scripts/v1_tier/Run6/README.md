# Run6 启动脚本（v1_tier）

Run6 预注册 8 组训练：`LEVIR-CD-256` 与 `SYSU-CD-256` 各 `ALL / E / I / B` 四臂
（见 `docs/experiments/v1_tier/Run6_plan.json`）。固定协议：impl-version 6
（`run6-evidence-1`）、strict、seed 42、batch 16、输入 256×256、diff_mean、basic、
hinge + 2.0 Lovasz、AdamW、200 轮、pulse 0.05（start 5 / ramp 5 / decay 30 / end 60）、
`--evidence-start 10`、`ictpd-student-start 10`、`ecsr-student-start 5`。
物理 GPU 由 `Run6_plan.json` 的 `gpu` 字段决定（2026-12-23 14:37 CST 起为 **GPU 1**：
剩余队列改到 GPU1 串行单列运行；GPU0 上正在跑的 `B_SYSU` 跑完即停用 GPU0。`GPU` 与
`CUDA_VISIBLE_DEVICES` 必须与 plan 一致，`common.sh` 会在未设置时强制为
`CUDA_VISIBLE_DEVICES=$GPU`，不一致则 exit 2）。锁按 GPU 隔离：
`/tmp/tiercd_v1_gpu${GPU}.lock`。
部署仍为 C1（2,894,018 参数）。

## 阶段与审批

`Run6_plan.json` 的 `stages.main.approved` 当前为 **`true`**（2026-12-23 用户先指示在 GPU0 排队并行；
14:37 CST 改为：GPU0 上正在跑的 `B_SYSU` 跑完即停用 GPU0，剩余队列在 GPU1 串行单列运行，
`MAX_PARALLEL=1`、`MIN_FREE_MIB=3000`、`PER_TASK_MIB=3000`）。
`train_one.sh` / `train_screen.sh` / `queue_gpu1.sh` 仍通过 `APPROVED=1` + plan
`approved=true` 双重校验。

## 准备原型库（数据集各自训练划分，k=16）

SYSU：复用 Run4 冻结库（sha256 `fbe9987c...`），位于
`$CKPT_ROOT/v1_tier/assets/SYSU-CD-256/ictpd_bank_k16.pth`。
LEVIR：已于 2026-12-23 在服务器 CPU 建库并回填 plan（sha256
`528fb720446bb9228643f681f8643535803c4a97a899820191081656408858ed`，位于
`$CKPT_ROOT/v1_tier/assets/LEVIR-CD-256/ictpd_bank_k16.pth`）。手动重建方式：
`python tools/build_ictpd_bank.py --dataset LEVIR-CD-256 --data-root /share_datasets/CD \
  --output $CKPT_ROOT/v1_tier/assets/LEVIR-CD-256/ictpd_bank_k16.pth --device cpu`，
再把 sha256 回填 plan 并上传。
只有 I / ALL 臂读取库；B / E 不需要。

检查：`bash train_scripts/v1_tier/Run6/prepare_assets.sh [--check-only] [--arm ARM_ID]`

## 单臂与阶段

```bash
# 单臂（ARM_ID = ALL_LEVIR E_LEVIR I_LEVIR B_LEVIR ALL_SYSU E_SYSU I_SYSU B_SYSU）
bash train_scripts/v1_tier/Run6/train_one.sh ALL_SYSU 42
bash train_scripts/v1_tier/Run6/diagnose_one.sh ALL_SYSU all 42
bash train_scripts/v1_tier/Run6/diagnose_one.sh ALL_SYSU best 42

# 全套 8 臂（每个数据集内按 B -> I -> E -> ALL 顺序；需 APPROVED=1 且 plan stage approved=true，保证 B best 作为诊断参考先完成）
APPROVED=1 bash train_scripts/v1_tier/Run6/train_screen.sh
# 或后台队列（每臂 train -> diagnose best/last/epoch_010/030/059，末尾 summarize）
# 当前 GPU1 串行单列队列（2026-12-23 14:37 CST 启动，日志 /tmp/v1_run6_main_queue_gpu1.log）：
GPU=1 APPROVED=1 STAGE=main MIN_FREE_MIB=3000 PER_TASK_MIB=3000 MAX_PARALLEL=1 \
  BACKGROUND=1 LOG=/tmp/v1_run6_main_queue_gpu1.log bash train_scripts/v1_tier/Run6/queue_gpu1.sh --reset-failed
# 通用并行队列（显存充足时）：MIN_FREE_MIB=20000 PER_TASK_MIB=10000 MAX_PARALLEL=3
# 预演（不要求 approved，不写 state）
STAGE=main bash train_scripts/v1_tier/Run6/queue_gpu1.sh --dry-run
# 状态 / 重置失败任务 / 忽略旧 state 重跑
python tools/queue_run6.py --status --state "$OUTPUT_ROOT/v1_tier/Run6_queue_state.json"
python tools/queue_run6.py --reset-failed-only --state "$OUTPUT_ROOT/v1_tier/Run6_queue_state.json"
APPROVED=1 bash train_scripts/v1_tier/Run6/queue_gpu1.sh --reset-failed --retry-failed

# 汇总（CPU，不接触 test）
bash train_scripts/v1_tier/Run6/summarize.sh
# 或指定阶段/报告路径
STAGE=main REPORT=/tmp/report.json bash train_scripts/v1_tier/Run6/summarize.sh
```

## 产物路径

- 输出：`$OUTPUT_ROOT/v1_tier/Run6_<ARM>_<LEVIR|SYSU>_seed42_strict/<DATASET>-256/`
  （`config.json`、`summary.json`、`train_log.csv`、`innovation_stats.jsonl`、
  `grad_diag.jsonl`、`diagnostics_val_{best,last,epoch_010,epoch_030,epoch_059}.json`）
- 权重：`$CKPT_ROOT/v1_tier/Run6_<ARM>_<LEVIR|SYSU>_seed42_strict/<DATASET>-256/`
  （`best_F1=*.pth`、`last.pth`、`diagnostic_epoch_{010,030,059}.pth`；不随仓库同步）
- 日志：`$OUTPUT_ROOT/v1_tier/Run6_logs/`
- 队列状态：`$OUTPUT_ROOT/v1_tier/Run6_queue_state.json`
- 阶段报告：`$OUTPUT_ROOT/v1_tier/Run6_<STAGE>_report.json`（默认 `Run6_main_report.json`）
- 预检：`python tools/smoke_run6.py --device cpu`（本地 CPU；缺失 prototype bank 仅警告）；
  GPU smoke 用 `CUDA_VISIBLE_DEVICES=0 GPU=0 python tools/smoke_run6.py --device cuda --gpu 0`

## 诊断与汇总口径

- `tools/diagnose_v6.py`：schema `run6-diagnostics-1`；只允许 `--split val`（固定 256 对
  val 子集）；输出四组错误（结构 FN / 其余 FN / 近边界 FP / 远背景 FP）、阈値扫描、
  E6 双向干预局部转移、I6 证据直方图与光度扰动转移。`--reference-checkpoint` 必填
  （同数据集 B 模型 best；`diagnose_one.sh` 自动解析并同时传 `--reference-config`），
  四组错误、局部重放与光度对照窗口统一由 B 的同一正常预测生成以保证 8 臂公平比较。
- `tools/summarize_v6_val.py`：schema `run6-report-1`；按数据集分别计算
  performance（F1 ≥ B+0.50pp、IoU>0、Tail20 ≥ B−0.30pp）、六项齐升、
  module_contribution（I−B、E−B、ALL−E、ALL−I、交互量）与双数据集达标条件；
  读取 `summary.json` 与 `train_log.csv`，校验每个 run 的固定协议与 200 轮完整性。
