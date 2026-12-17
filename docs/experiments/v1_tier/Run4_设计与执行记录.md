# TIER-CD v1_tier Run4 设计与执行记录

- 状态：**screen 完成（2026-12-17 11:07 正式报告）；候选门全部 fail，未进入下一阶段、未冻结、未访问 test**
- 开始日期：2026-12-16
- 设计来源：`docs/temporary/TIER-CD_Run3_训练复盘与轻量化六指标改进方案.md`
  （sha256 `e5b3bf8e02bfe22530841b08e25d164c7daf8ef1a8867b524df85f62e57f5ec1`）
- 预注册计划：`docs/experiments/v1_tier/Run4_plan.json`（schema `run4-plan-1`）
- 实现版本：`impl_version = "run4-router-1"`（`--impl-version 4`）
- 数据集 / 种子：SYSU-CD-256 / seed 42；protocol=strict，每轮在 val 选最佳 checkpoint
- GPU 约束：**只用 GPU 1**（`CUDA_VISIBLE_DEVICES=1`，脚本拒绝其他 GPU，卡 1 忙则等待，绝不使用 GPU 0）
- test 边界：预注册门与冻结验证通过之前不访问 test

## 1. 一句话

Run4 针对 Run3 复盘的两个机制缺口：I3 路由只被掩码/任务辅助监督、没有逐格变化证据方向监督（I3 路由在稳定格与变化格都趋近 +0.4，AUROC≈0.52）；E3 的无教师改写候选在 99% 情况下被选中且净收益为负（净损伤 −425,229 px）。方案：I4 用固定 val 中心统计把逐格证据转成有向软目标（中心对照只做有价值的格，方向 + 可靠性加权），E4 去掉独立教师改写，直接对结构错误像素做半径 4 的相邻配对排序监督（Add 配最难 TN，Remove 配最难 TP）。

## 2. Run3 复盘（证据）

| 项目 | 结果 |
|---|---|
| Run3 screen（5 臂 SYSU seed42，GPU1） | 全部 200 epoch 完成 |
| B strict-test | Best F1 0.8188 / IoU 0.6929 |
| I3 | Best F1 0.8187（Δ−0.006pp）/ IoU Δ−0.0228pp → 性能未过（需 ≥+0.50pp） |
| E3_WEIGHT | Best F1 0.8137 / IoU 0.6879（Recall +0.76pp、Precision −0.80pp、F1 −0.51pp） |
| 机制门 | I3：g_gap +0.0027 过；raw AUROC 0.5199 < 0.60；g_positive_fraction 0.996 > 0.90 → fail；E3：raw precision 0.0315 < 0.90、net_gain −0.000547 < 0 → fail |

详细 Run3 定稿与审计见 `docs/experiments/v1_tier/Run3_设计与执行记录.md`、`docs/experiments/v1_tier/Run3_审计报告.md`。

## 3. Run4 预注册臂（screen）

| 臂 | run 名 | router | ictpd | ecsr | 门 |
|---|---|---|---|---|---|
| B | `Run4_B_sysu_seed42_strict` | off | off | off | 无（基线） |
| A | `Run4_A_sysu_seed42_strict` | v3 | off | off | 无（router 对照） |
| I4 | `Run4_I4_sysu_seed42_strict` | v3 | v4_full | off | ictpd |
| E4_POINT | `Run4_E4_POINT_sysu_seed42_strict` | off | off | v4_point | ecsr_point（无门） |
| E4 | `Run4_E4_sysu_seed42_strict` | off | off | v4_full | ecsr |

只运行 screen（plan 中 `stages.screen.approved=true`）；controls（I4_SIGN/I4_NOINTERV/E4_PAIR）、joint、seeds、cross、freeze 均未批准。

## 4. 轻量预算（相对 B）

- router v3（A）：部署参数 2,902,276（+8,258），FLOPs 1.066586 G（+0.004477 G，+0.42%）
- I4（ictpd v4）：训练辅助项，部署图同 A，无部署参数增加
- E4 / E4_POINT（ecsr v4）：无训练参数（纯损失），部署图同 B（2,894,018 / 1.062109 G）

## 5. 调度（预注册）

- 主损失：C1 配方（hinge + lovasz 2.0，basic 增强，batch 16 单卡，200 epoch，warmup 5）
- pulse：ICTPD teacher 教师 epoch 5 开始、学生 epoch 6 开始，经 5 轮升至 0.10；ECSR 学生 epoch 5 开始、5 轮升至 0.05；两者 epoch 30 衰减、epoch 60 结束
- 教师损失在 [5, 60) 内不乘学生权重（仅 I4 有 teacher）
- 梯度：主图与辅助参数分别 clip 1.0；grad diag 记录 epoch 5/6/10/30/59/60

## 6. 资产（只读冻结）

- 原型 bank：`/share_datasets/yqwang/checkpoints/TIER-CD/v1_tier/assets/SYSU-CD-256/ictpd_bank_k16.pth`
  sha256 `fbe9987cea3f0b8090d93ac1535f98e68e64e19afc9d7dcb6a425ba94b8ec44c`
- ICTPD v4 中心统计：`/share_datasets/yqwang/checkpoints/TIER-CD/v1_tier/assets/SYSU-CD-256/ictpd_v4_center_stats.json`
  sha256 `e30ba7af3857251f9a51f640e592bc2d7ebac723991a9e1ef887952290f5534a`
  本地副本 `docs/experiments/v1_tier/Run4_ictpd_v4_center_stats.json`
  （来源：Run3_I3 固定 val 256 对诊断，stage2 μ0=0.5176/μ1=1.2152 → b=0.8664 τ=0.3488；stage3 μ0=0.2974/μ1=0.8991 → b=0.5982 τ=0.3009）

## 7. 预注册门（取自 Run4_plan.json gate_spec）

- 性能线（相对 B）：Best Val F1 Δ ≥ +0.50pp；IoU 同向；Tail20 F1 ≥ B − 0.30pp
- 完整模块相对简单对照（相对 A / E4_POINT）：F1 Δ ≥ +0.20pp
- I4 机制门（固定 val 诊断）：counterfactual delta_fp<0 且 delta_fn<0；coverage_pos ≥ 0.30；coverage_neg ≥ 0.30；g_positive_fraction ≤ 0.90；g_gap ≥ 0.0
- E4 机制门（固定 val 诊断）：pair_auroc ≥ 0.60；pair_selected_frac ∈ [0.05, 0.90]；pair_add_n ≥ 50 且 pair_remove_n ≥ 50；pair_sep_mean_u_le0 ≥ 0.0
- 交付目标（非门）：相对 B 六项指标（Recall/Precision/OA/F1/IoU/Kappa）未舍入差全部 > 0
- 判定工具：`tools/summarize_v4_val.py` → `outputs/v1_tier/Run4_screen_report.json`
- 停止规则：只按预注册 screen 门；未冻结验证通过候选前不访问 test

## 8. 实现（本地）

- `models/innovations/ictpd_v4.py`：ICTPDV4（v4_full / v4_no_interv / v4_sign）
  - v4_full/v4_no_interv 复用父类 v3 原型预测与 v3 教师证据（`pair_errors`），
    逐格对照报告中心统计 `μ0/μ1/b/τ` 生成有向软目标 `tanh((excess_clean-b)/τ)`，
    方向权重 `a = w·|n-f|·1[(n-f)·t>0]`；分组（pos/neg）归一化分母
    `max(Σa, 0.10·Σ|n-f|)`；`i4_*` 统计 15 项（route/pos_loss/neg_loss/pos_weight/
    neg_weight/pos_mass/neg_mass/pos_cells_n/neg_cells_n/g_pos_mean/g_neg_mean/g_mean/
    g_abs_mean/g_positive_fraction/i4_teacher）
  - v4_sign 只保留 router 门控参数，无 reference/bank/predictor/center stats
  - `diagnose_batch` 输出 `stage2/stage3` 标量 21 项与序列 12 项
- `models/innovations/ecsr_v4.py`：ECSRV4（v4_full / v4_point / v4_pair）
  - 无独立教师；结构错误像素（真实错误 + accepted 动作：`q≥0.5 且 margin≥0.30 且
    add>remove`）做半径 4 邻域配对：Add 配最难 TN（`u_le0` 排序）；序列化与统计
    `e4_student/e4_teacher/e4_l_add/e4_l_remove/e4_*_n`（含 pair_* 与 raw_* 指标）
  - v4_point 仅 pointwise；v4_pair 仅配对（对照）；
    `diagnose_batch` 输出配对数、AUROC、selected_frac、sep 均值等
- `models/model.py`：v4 模式集成（v4 ictpd 复用 v3 教师证据视图，ecsr v4 走 v3/v4 同分支）
- `models/engine.py`：v4 ictpd 教师窗口、`ictpd_student_start`、grad diag epoch 6
- `models/train.py`：`--impl-version 4`、`--ictpd-v4-stats`、`--ictpd-v4-stats-sha`、
  `--ictpd-student-start`、v4 字段写入 CSV/JSONL/config/summary；
  v4 模式强制 `--router-mode v3`（除 ictpd v4_sign 外需 router v3），
  预注册调度校验（start=5 ramp=5 decay_start=30 end=60 ictpd_weight=0.10
  ecsr_weight=0.05 ecsr_student_start=5 ictpd_student_start=6）
- `models/innovations/__init__.py`：导出 ECSRV4 / ICTPDV4 及模式
- `tools/build_ictpd_v4_stats.py`：从 Run3_I3 固定 val 诊断生成中心统计
- `tools/diagnose_v4.py`：固定 val 子集（默认 256 / seed 42）诊断，输出
  `run4-diagnostics-1`（backbone、counterfactual delta_fp/delta_fn、
  ICTPD v4 标量+序列、ECSR v4 标量+序列），仅 val，拒绝 test
- `tools/summarize_v4_val.py`：`--check-run` 校验 + `run4-screen-report-1`
  预注册门判定（performance / vs_control / delivery / ictpd / ecsr /
  ecsr_point 参考），`--dry-run` 与 `--emit-stage`
- `tools/smoke_run4.py`：GPU1-only 预检（脚本字节、计划门、10 臂 CLI、模型图、
  4 臂短训练 smoke）
- `tools/queue_run4.py` + `train_scripts/v1_tier/Run4/`：GPU1-only 队列
  （train+diagnose best/last × 5 臂 + summarize，16 任务；GPU1 空闲内存
  ≥12000 MiB 才启动，卡 1 忙则等待，绝不切卡 0；失败重试最多 2 次，
  train 重试 `RESUME=auto`）
- 本地测试：全量 `python -m pytest tests -q` → **368 passed**（其中
  test_innovations_v4.py 67、test_innovations_v4_ecsr.py 43、
  test_tools_diagnose_v4.py 14、test_tools_summarize_v4.py 56、
  test_tools_smoke_run4.py 17）
- `smoke_run4.py --device cpu --skip-train` 本地通过（scripts / plan_gate /
  train_cli / model_complexity；GPU1 与真实训练检查留服务器）
- 资产冻结记录：`docs/experiments/v1_tier/Run4_asset_freeze.json`
- 快照：Run4 变化纳入后续 v1.2 模型快照

## 9. 执行记录（按时间）

- 2026-12-16 16:27 本地并行启动 5 个子任务（ICTPD v4 / ECSR v4 / diagnose_v4 / summarize_v4_val / 脚本与队列）；GPU1-only 队列待本地测试通过、上传服务器后启动。
- 2026-12-16 16:33–16:49 `ecsr_v4.py`、`ictpd_v4.py`、`build_ictpd_v4_stats.py`、
  `Run4_plan.json`、`Run4_ictpd_v4_center_stats.json`、`Run4_asset_freeze.json` 完成；
  `model.py` / `innovations/__init__.py` / `engine.py` / `train.py` 接入；
  `tests/test_innovations_v4.py` 67 passed、`tests/test_innovations_v4_ecsr.py` 43 passed
- 2026-12-16 16:57 Run4 脚本与 `tools/queue_run4.py` 交付（字节检查、bash -n、
  单元/集成测试通过）
- 2026-12-16 17:02–17:37 `tools/summarize_v4_val.py`（56 tests）、
  `tools/smoke_run4.py`（17 tests）、`tools/diagnose_v4.py`（14 tests）完成
- 2026-12-16 17:39 全量本地测试 368 passed；本地 CPU smoke（`--skip-train`）通过
- 2026-12-16 17:40 提交 `91fc4af`；`tools/server_sync.py upload models tools tests train_scripts docs`
  上传 181/181 文件，远端 `.commit=91fc4af781ef`；`prepare_assets.sh` 安装
  `ictpd_v4_center_stats.json`（sha256 `e30ba7af3857251f9a51f640e592bc2d7ebac723991a9e1ef887952290f5534a`）
- 2026-12-16 17:42 服务器 GPU1 smoke（`smoke_run4.py --device cuda --gpu 1`，tiercd python）：
  **6 passed / 0 failed / 0 skipped**，报告
  `/home/yqwang/outputs/TIER-CD/_smoke/v1_tier/Run4_20261216_174155/smoke_report.json`；
  训练 smoke 4 臂（B/A/E4_POINT/E4，limit-train=3、limit-test=1）全部 rc=0，
  复杂度 B/E4 2.894018M/1.062109G、A/I4 2.902276M/1.066586G
- 2026-12-16 17:42 `APPROVED=1 bash train_scripts/v1_tier/Run4/queue_gpu1.sh` 启动：
  controller pid 2972603（队列状态
  `/home/yqwang/outputs/TIER-CD/v1_tier/Run4_queue_state.json`，日志
  `/tmp/v1_run4_screen_queue.log`，任务日志
  `/home/yqwang/outputs/TIER-CD/v1_tier/Run4_queue_logs/`）；
  GPU1 空闲 14242/32607 MiB（≥12000 MiB），已启动 `train:B`（pid 2972606）；
  16 个任务按 B → A → I4 → E4_POINT → E4 顺序串行（每臂 train + diagnose best/last），
  最后 summarize 生成 `Run4_screen_report.json`；GPU0 未使用
- 2026-12-16 18:11 用户要求「GPU 卡1 还能并行跑几个，都并行跑上去」：
  - 实测 GPU1 上每臂训练约 2.7 GiB（B 运行中 2736 MiB；lsrep 两进程各约 9.3 GiB），
    空余 10.6 GiB；终止串行队列 controller（仅 `kill -9 2972603`，保留 B 训练进程树
    2972606→2972621 继续运行，flock 锁释放），改由 GPU1 并行编排脚本
    `/tmp/run4_parallel_orchestrator.py`（日志
    `$OUTPUT_ROOT/v1_tier/Run4_queue_logs/parallel_orchestrator.log`）接管：
    在 GPU1 空闲 ≥3000 MiB 时启动下一待跑臂，结束后自动依次跑
    `diagnose_one.sh`（B/A/I4/E4_POINT/E4 的 best+last）与 `summarize.sh`。
  - 18:16–18:17 已并行启动 `A`（master_port 29702）、`I4`（29703）、`E4_POINT`（29704），
    与 `B`（29701）共 4 臂同时训练；GPU1 used 29760/32607 MiB（free 2352 MiB）。
  - `E4`（29705）暂挂起，待任一臂结束/空闲 ≥3000 MiB 时由编排脚本自动启动。
- 2026-12-16 18:37 编排脚本在 GPU1 空闲 3038 MiB 时启动 `E4`（port 29705），
  训练启动 10 s 后因 **CUDA OOM** 失败（当时 5 臂 + 其他进程同卡，尝试分配 18 MiB
  时 GPU free 7.8 MiB；`Run4_logs/Run4_E4_sysu_seed42_strict_train.log` exit=1）。
  `B`/`A`/`I4`/`E4_POINT` 继续训练并在 12-17 00:19–00:47 全部完成；
  E4 训练未完成导致编排脚本一直停在 `active_arms=['E4']` 循环等待（未进入诊断）。
- 2026-12-17 09:03–09:05 探查服务器：GPU1 空闲 32,096 MiB、无 Run4 进程；
  编排脚本（pid 3324085）仍卡在等待 E4；GPU0 由 bqwang 任务占用
  （31,456 MiB / 93%，未触碰）。终止卡死的编排脚本；将失败的 E4 输出与 ckpt 目录
  改名 `*.failed_oom_20261216` 备查；09:05 在 GPU1（仅）重启 E4 训练
  （单臂 `train_one.sh E4 42`，port 29705，日志 `Run4_queue_logs/train_E4_retry.log`，
  ~39 s/epoch，预计约 2 h10 m 完成）。
- 2026-12-17 09:07–09:10 对已完成的 4 臂补齐 best/last 诊断：`diagnose_one.sh`
  `B`/`A`/`I4` 通过并写出 `diagnostics_val_best.json` / `diagnostics_val_last.json`；
  `E4_POINT` 首次因 `models/innovations/ecsr_v4.py` diagnose 中 GPU 上 valid mask
  索引 CPU 张量报 `RuntimeError: indices should be either on cpu or on the same device`
  失败，修复为 `valid_cpu = valid.detach().cpu()` 后重跑通过（best/last 约 780 KB，
  `ecsr=True`）。修复提交 `6713d9a`，推送并 `upload models`（26/26，
  远端 `.commit=6713d9a22b16`）。
- 2026-12-17 09:10 部署服务器端 E4 收尾 watcher（`/tmp/run4_e4_finalize.sh`，
  日志 `Run4_queue_logs/e4_finalize.log`）：等待 `summary.json` 出现后自动执行
  `diagnose_one.sh E4 42` 与 `summarize.sh`。随后发现 `summary.json` 在每个
  best epoch 都会被重写（`finished` 字段仅在训练结束时才写入），watcher 在 E4 仅
  跑到约 epoch 9–10 时提前误判完成，生成了中间诊断与中间
  `Run4_screen_report.json`；该中间报告已改名为
  `Run4_screen_report.premature_20261217_0910.json` 隔离，E4 训练继续运行。
- 2026-12-17 09:13 部署修正版 watcher `/tmp/run4_e4_finalize2.sh`：以 `summary.json`
  含 `"finished"` 为完成条件，E4 真正结束后自动重跑 `diagnose_one.sh E4 42`
  （覆盖中间诊断）与 `summarize.sh` 生成正式 `Run4_screen_report.json`。
  E4 单臂在 GPU1 约 39–41 s/epoch（GPU1 当前仅此任务，~2.9 GB 显存），
  预计 2026-12-17 11:15 前后完成。
- 2026-12-17 11:07 `E4` 在 GPU1 完成全部 200 epochs（`elapsed=7297s`，
  `[done] best_f1=0.8128`，`summary.json finished="2026-12-17 11:07:16"`）。
  修正版 watcher 在 11:07:38 检测到 `finished` 后自动执行 `diagnose_one.sh E4 42`
  （best/last 诊断 `ictpd_available=false`、`ecsr_available=true`）与 `summarize.sh`，
  写出正式 `Run4_screen_report.json`（31,863 B，schema `run4-screen-report-1`，
  `created_utc=2026-12-17T03:07:48Z`，`complete=true`）；中间报告
  `Run4_screen_report.premature_20261217_0910.json` 保留隔离。
- 2026-12-17 11:22–11:27 探查服务器（GPU1 free 32,096 MiB、GPU0 仍由 bqwang 占用未触碰；
  无 Run4/orchestrator/watcher 进程）；`python tools/server_sync.py download
  --source-abs /home/yqwang/outputs/TIER-CD/v1_tier outputs/v1_tier` 下载 149/149 文件；
  正式报告副本复制到 `docs/experiments/v1_tier/Run4_screen_report.json`。
  扩展 `tools/collect_metrics.py`（`RUN4_RE`、`EXPECTED_RUN4_IMPL="run4-router-1"`、
  臂模式表校验、Run4 备注），`--version v1_tier --dry-run` 16 行校验通过后写入
  `docs/experiment_metrics.xlsx`（新增 Run4 五臂 strict-val 行，表内共 37 条有效记录）。
  同时提交 docs 归档整理（旧 `docs/temporary/` 任务书移入
  `docs/已归档的想法和快照/`、相关链接更新）。

## 10. 待办

- [x] 本地实现集成与全量测试（368 passed）
- [x] 服务器上传（低占用时刻）并核对 .commit
- [x] 服务器 GPU1 smoke（最低 12,000 MiB 空闲才启动）
- [x] 5 臂 screen 并行训练（B/A/I4/E4_POINT 已完成并补齐诊断；E4 重训后 11:07 完成，watcher 自动 diagnose+summarize）
- [x] 下载 doc/xlsx 产物（dry-run 先审后写），回填本记录
- [x] 判定门与候选下一步（候选门全部 fail，停止，不进入 controls/joint/seeds/cross/freeze）

## 11. Screen 结果（2026-12-17 11:07 正式报告）

报告：`outputs/v1_tier/Run4_screen_report.json`（本地副本
`docs/experiments/v1_tier/Run4_screen_report.json`，31,863 B，
schema `run4-screen-report-1`，`created_utc=2026-12-17T03:07:48Z`，`complete=true`，
`stage_approved=true`，plan sha256 `eadd39e133c1ee98cefa59fa7ccdb09e3a75a9c5fc2b19bd3e7bf15f9405a81c`）。
5 臂均为 SYSU-CD-256 / seed 42 / strict-val（200/200 epoch，val 选 best；**未访问 test**）。

| 臂 | Best epoch | Best Val F1 | IoU | Recall | Precision | OA | Kappa | Tail20 F1 | Drop |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B | 12 | 0.814004 | 0.686346 | 0.808586 | 0.819495 | 0.920446 | 0.763409 | 0.798003 | 0.017445 |
| A | 31 | 0.813179 | 0.685173 | 0.792628 | 0.834824 | 0.921590 | 0.763604 | 0.790012 | 0.023214 |
| I4 | 31 | 0.812304 | 0.683933 | 0.793432 | 0.832096 | 0.921058 | 0.762359 | 0.794638 | 0.016933 |
| E4_POINT | 16 | 0.816017 | 0.689214 | 0.813671 | 0.818377 | 0.921007 | 0.765725 | 0.796629 | 0.019296 |
| E4 | 48 | 0.812847 | 0.684702 | 0.795853 | 0.830582 | 0.921099 | 0.762888 | 0.803782 | 0.009240 |

预注册门判定（baseline = B；A / E4_POINT 为对照臂，不判门）：

| 门 | I4 | E4 |
|---|---|---|
| performance（vs B） | **fail**：ΔF1 −0.170pp（需 ≥+0.50pp）、ΔIoU −0.2413pp（需 >0）、Δtail20 −0.3366pp（需 ≥−0.30pp） | **fail**：ΔF1 −0.1157pp、ΔIoU −0.1644pp；Δtail20 +0.5779pp 通过 |
| vs_control | **fail**：vs A ΔF1 −0.0875pp（需 ≥+0.20pp） | **fail**：vs E4_POINT ΔF1 −0.3170pp（需 ≥+0.20pp） |
| delivery（vs B 六项未舍入差全 > 0） | **fail**：recall −0.015154、f1 −0.001700、iou −0.002413、kappa −0.001050（precision +0.012601、oa +0.000612 为正） | **fail**：recall −0.012733、f1 −0.001157、iou −0.001644、kappa −0.000521（precision +0.011087、oa +0.000653 为正） |
| ictpd 机制门（best / last） | **fail**：counterfactual best Δfp −67,476 但 Δfn +9,106（需两者均 <0）；last Δfp −45,502、Δfn +21,496；其余 coverage_pos 0.8517/0.7083、coverage_neg 0.8460/0.8282、g_positive_fraction 0.3226/0.2479、g_gap +0.5973/+0.6261 均过 | 不适用 |
| ecsr 机制门（best / last） | 不适用 | **fail**：pair_auroc 0.3454/0.3048（需 ≥0.60）、pair_selected_frac 0.04897/0.03245（需 ∈[0.05,0.90]）、pair_sep_mean_u_le0 −0.02453/−0.04270（需 ≥0.0）；pair_add_n 4347/2521、pair_remove_n 4261/2532 均 ≥50 过 |

`screen_summary`：`baseline=B, baseline_complete=true, passing_arms=[]`；
`verdicts`：B=baseline、A/E4_POINT=control、I4=fail、E4=fail（`candidate_next_stage=false`）。
**结论**：本轮两个机制假设（I4 有向中心对照路由、E4 相邻配对排序）在预注册 screen 门均未通过，
按停止规则停止本轮：不开启 controls（I4_SIGN/I4_NOINTERV/E4_PAIR）、joint、seeds、cross、freeze，
不访问 test，不写 test 行；Run4 五臂仅以 strict-val 记录入 `docs/experiment_metrics.xlsx`
（表内 v1_tier 共 16 行：Run1 3 + Run2 3 + Run3 5 + Run4 5）。观察（不作结论）：
E4 的 Tail20 F1 高于 B +0.579pp、Drop 0.924pp 为五臂最小；E4_POINT Best Val F1 0.816017
为五臂最高（对照臂，不参与候选判定）；ICTPD v4 的 counterfactual 只降低 FP 而 FN 增加，
ECSR v4 的配对分数排序方向与假设相反（AUROC < 0.5），留待后续复盘。
