# train_scripts/ —— 训练与测试启动脚本

每个版本、每个 Run 的入口脚本按目录分层存放，不把所有实验塞进一个脚本。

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
   └─ Run5/                     # 当前：E5_REGION/E5/I5 + P/B 对照；GPU1-only
      ├─ common.sh              # 路径、GPU1 强制、arm 模式表、plan 审批校验、锁
      ├─ prepare_assets.sh      # 只校验冻结训练集原型库 sha
      ├─ train_one.sh           # IMPL=5，单臂训练（RESUME=auto 续训）
      ├─ train_screen.sh        # 按 plan 串行训练+诊断+汇总（APPROVED=1 强制）
      ├─ diagnose_one.sh        # best/last/epoch10,30,59 的 val 诊断
      ├─ summarize.sh           # 生成 Run5_<stage>_report.json（调用 summarize_v5_val.py）
      ├─ queue_gpu1.sh          # 调用 tools/queue_run5.py（GPU1 队列）
      ├─ wait_then_queue_gpu1.sh# 等待 GPU1 另一端 pipeline 结束后自动启动 screen 队列
      └─ README.md              # Run5 运行说明（先读）
```

## 通用约定

- 服务器项目目录 `/home/yqwang/projects/TIER-CD`，conda 环境 `tiercd`；
- **所有 v1_tier Run3+ 训练/诊断只用服务器物理 GPU1**（`CUDA_VISIBLE_DEVICES=1`，`common.sh` 强校验；GPU0 不触碰）；
- 输出：`/home/yqwang/outputs/TIER-CD/<Version>/<Run>/<Dataset>/`；权重：`/share_datasets/yqwang/checkpoints/TIER-CD/<Version>/<Run>/<Dataset>/`；
  best 文件 `<Dataset>_best_F1=0.xxxx.pth`、`last.pth`，Run5 另存 `diagnostic_epoch_{010,030,059}.pth`；
- `protocol=strict` 时训练只评 val，test 只在候选冻结后由 `models/test.py --split test` 运行一次；`test-as-val` 仅用于 Run0 复现；
- 每个 Run 的运行前检查 plan 的 `stage.approved`（Run5：`require_arm_stage_approved` 与队列 `requires` 前序审批校验）；未批准不得绕过；
- 训练日志写 `$OUTPUT_ROOT/v1_tier/RunN_logs/<run>_train.log`；队列日志 `.../<stage>_queue.log`；长期进程用 `setsid nohup ... &`；
- 脚本本身提交 Git；不得出现密码或本地路径；启动前 `python tools/server_sync.py upload` 并确认远端 `.commit`。

## 常用命令

```bash
# 历史基线（strict C1）
bash train_scripts/v0_baseline/Run1/train_final_all.sh C1 42
# Run5 准备检查（只校验资产）
bash train_scripts/v1_tier/Run5/prepare_assets.sh
# Run5 单臂训练（需该 arm 所在 stage 在 plan 中 approved；GPU1-only）
bash train_scripts/v1_tier/Run5/train_one.sh R SYSU 42
# Run5 队列（先批准 plan 中对应 stage；预演加 --dry-run）
APPROVED=1 bash train_scripts/v1_tier/Run5/queue_gpu1.sh run screen
# Run5 汇总
bash train_scripts/v1_tier/Run5/summarize.sh screen
```
