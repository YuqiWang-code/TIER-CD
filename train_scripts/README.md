# train_scripts/ —— 训练与测试启动脚本

每个版本、每个 Run 的入口脚本按目录分层存放，不把所有实验塞进一个脚本。

## Run10 反事实证据与零均值结构修复

[运行与恢复](v1_tier/Run10/README.md) · [计划](../docs/experiments/v1_tier/Run10_plan.json) · [执行记录](../docs/experiments/v1_tier/Run10_设计与执行记录.md)

`queue_gpu0.sh` 管理 C10 的四库 16 组。主阶段 LEVIR/SYSU 和扩展阶段 WHU/CDD 分别审批、预演各 51 项，批准后用 `--auto-start` 在目标物理卡执行 BF16 预检并确定并发。SYSU 同起点对照另用 `train_raw.sh`，独立批准和汇总。

## Run9 同向证据分配与局部结构修复

[运行与恢复](v1_tier/Run9/README.md) · [预注册计划](../docs/experiments/v1_tier/Run9_plan.json) · [执行记录](../docs/experiments/v1_tier/Run9_设计与执行记录.md)

`run9-evidence-1` 主阶段于 2026-12-29 在物理 GPU0 完成 51/51 项。严格 BF16 冒烟后，单任务显存门槛为 3,584 MiB，最多 8 项并发。查看队列用 `bash train_scripts/v1_tier/Run9/queue_gpu0.sh --status`，本地复核用 `python tools/summarize_v9_val.py --dry-run`。见[正式结果](../docs/experiments/v1_tier/Run9_设计与执行记录.md#6-执行结果)和[汇总报告](../docs/experiments/v1_tier/Run9_main_report.json)。

## Run8 双时相证据与结构修复分工

[启动说明](v1_tier/Run8/README.md) · [预注册计划](../docs/experiments/v1_tier/Run8_plan.json) · [执行结果](../docs/experiments/v1_tier/Run8_设计与执行记录.md#8-执行结果) · [汇总报告](../docs/experiments/v1_tier/Run8_main_report.json)

`run8-evidence-2` 主阶段于 2026-12-28 在物理 GPU1 并行完成 51/51 项任务，双数据集总门未通过。查看队列用 `bash train_scripts/v1_tier/Run8/queue_gpu1.sh --status`，预演用 `python tools/queue_run8.py --dry-run`。

GPU1 按空闲显存并行调度，默认 `MAX_PARALLEL=8`、`MIN_FREE_MIB=4608`、`POLL_SECONDS=15`。两库可同时训练 PREFIX，分支继承同库前缀，配对参考就绪后优先补入训练。诊断等待本臂和同库 B 完成训练，ALL 另等 E。

## Run7 配对消融

[Run7 启动说明](v1_tier/Run7/README.md) 对应 [Run7 预注册计划](../docs/experiments/v1_tier/Run7_plan.json)。主阶段已于 2026-12-27 在物理 GPU1 串行完成，见[汇总报告](../docs/experiments/v1_tier/Run7_main_report.json)。每库先做一次公共前缀，再做 B、I、E、ALL。诊断按相同检查点类型取 B 参考。查看进度用 `GPU=1 bash train_scripts/v1_tier/Run7/queue_gpu1.sh --status`。

## 目录

```text
train_scripts/
├─ v0_baseline/
│  ├─ Run0/                     # 2026-12-12 首次基线（四数据集，test-as-val）
│  └─ Run1/                     # 基线诊断与配方候选（strict 主协议；C1 四数据集定稿）
└─ v1_tier/
   ├─ Run1/                     # ICTPD/ECSR 原版三臂 + 冻结 test（训练脚本已记录）
   ├─ Run2/                     # ICTPD v2/ECSR v2 + pulse（screen B/I2/E2）
   ├─ Run3/                     # 路由 + v3 蒸馏（queue_gpu1.sh、freeze 等）
   ├─ Run4/                     # v4 有向路由/配对（5 臂 + diagnose/summarize/queue/smoke）
   ├─ Run5/                     # E5_REGION/E5/I5 + P/B 对照；GPU1-only
   │  ├─ common.sh              # 路径、GPU1 强制、arm 模式表、plan 审批校验、锁
   │  ├─ prepare_assets.sh      # 只校验冻结训练集原型库 sha
   │  ├─ train_one.sh           # IMPL=5，单臂训练（RESUME=auto 续训）
   │  ├─ train_screen.sh        # 按 plan 串行训练+诊断+汇总（APPROVED=1 强制）
   │  ├─ diagnose_one.sh        # best/last/epoch10,30,59 的 val 诊断
   │  ├─ summarize.sh           # 生成 Run5_<stage>_report.json（调用 summarize_v5_val.py）
   │  ├─ queue_gpu1.sh          # 调用 tools/queue_run5.py（GPU1 队列）
   │  ├─ wait_then_queue_gpu1.sh# 等待 GPU1 另一端 pipeline 结束后自动启动 screen 队列
   │  └─ README.md              # Run5 运行说明
   ├─ Run6/                     # LEVIR/SYSU 八组消融已完成
   ├─ Run7/                     # 共同前缀、配对分叉、同类检查点诊断与汇总
   ├─ Run8/                     # 分工消融、双参考及跨轮诊断、汇总与并行队列
   └─ Run9/                     # 证据分配、固定起点诊断与并行队列
```

## 通用约定

- 服务器项目目录 `/home/yqwang/projects/TIER-CD`，conda 环境 `tiercd`；
- **所有 v1_tier Run3+ 训练/诊断只用服务器物理 GPU1**（`CUDA_VISIBLE_DEVICES=1`，`common.sh` 强校验；GPU0 不触碰）；
- 输出：`/home/yqwang/outputs/TIER-CD/<Version>/<Run>/<Dataset>/`；权重：`/share_datasets/yqwang/checkpoints/TIER-CD/<Version>/<Run>/<Dataset>/`；
  best 文件 `<Dataset>_best_F1=0.xxxx.pth`、`last.pth`，Run5–Run9 另存 `diagnostic_epoch_{010,030,059}.pth`；
- `protocol=strict` 时训练只评 val，test 只在候选冻结后由 `models/test.py --split test` 运行一次；`test-as-val` 仅用于 Run0 复现；
- 每个 Run 的运行前检查 plan 的 `stage.approved`（Run5：`require_arm_stage_approved` 与队列 `requires` 前序审批校验；Run6：`require_stage_approved` 校验 `main.approved=true`）；未批准不得绕过；
- 训练日志写 `$OUTPUT_ROOT/v1_tier/RunN_logs/<run>_train.log`；队列日志 `.../<stage>_queue.log`；长期进程用 `setsid nohup ... &`；
- 脚本本身提交 Git；不得出现密码或本地路径；启动前 `python tools/server_sync.py upload` 并确认远端 `.commit`。

## 常用命令

```bash
# 历史基线（strict C1）
bash train_scripts/v0_baseline/Run1/train_final_all.sh C1 42
# Run6 资产检查
bash train_scripts/v1_tier/Run6/prepare_assets.sh
# Run6 单臂训练（需 plan main.approved=true；GPU1-only）
bash train_scripts/v1_tier/Run6/train_one.sh ALL_SYSU 42
# Run6 队列（先批准 plan main；预演加 --dry-run）
APPROVED=1 bash train_scripts/v1_tier/Run6/queue_gpu1.sh run main
# Run6 汇总
bash train_scripts/v1_tier/Run6/summarize.sh main
```
