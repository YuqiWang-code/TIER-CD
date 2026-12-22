# TIER-CD Run5 设计与执行记录

状态：**`screen` 阶段（B/P/R）已于 2026-12-22 在 GPU1 完成 200 轮训练、best/last/epoch 10/30/59 诊断与汇总（`Run5_screen_report.json`，complete=true）。P、R 均未通过预注册的 `performance` 门槛，R 的 `delivery_six_metrics_all_positive` 也未通过；按停止规则 `action=continue`，`candidate_next_stage_allowed=false`，`module`（E5/I5）尚未批准、尚未训练；test 未访问、未冻结。**  
日期：2026-12-21 · 结果更新：2026-12-22 · 版本：`v1_tier`  
方案来源：[Run5 改进方案](../../temporary/TIER-CD_Run5_轻量化变化检测改进方案.md)  
机器可读注册：[Run5_plan.json](Run5_plan.json)（schema `run5-plan-1`；`screen.approved=true`，其余 stage `approved=false`）

## 1. 本轮目标

沿用 C1 部署图（共享 MobileNetV2、四尺度差异与均值融合、轻量解码器、二分类头；2,894,018 参数 / 1.062109184 GFLOPs，**无路由**），把“在哪些位置训练”和“如何干预特征”拆开验证：

| 批次 | 组别 | 训练内容 | 对照与判定 |
|---|---|---|---|
| screen | B | C1 全关（基线） | 同版本、同种子基准 |
| screen | P | 复用 E4_POINT 单点监督（`v4_point`） | 与 B 比较 |
| screen | R | E5_REGION：四组区域监督 + 邻域保护（`v5_region`） | performance / vs P / 六项齐升 |
| module | E5 | R + 双向局部差异特征干预（`v5_full`） | vs P、R |
| module | I5 | R + 跨时相证据权重（`ictpd=v5_full`, `ecsr=v5_evidence`） | vs P、R |
| controls | R_NOPROTECT / E5_RANDOM / I5_SHUFFLE / I5_NOINTERV | 机制消融对照 | 记录，不作候选 |
| joint | I5_E5 | E5 双向重放 + I5 证据权重（`ictpd=v5_full`, `ecsr=v5_joint`） | 至少追平较强单项（允许 −0.10 pp） |

前置门槛与主结果定义见方案 §5 与 `Run5_plan.json` 的 `gate_spec`：

- performance：相对同轮 B 最佳 val F1 ≥ +0.50 pp、IoU 同向、Tail20 F1 ≥ B − 0.30 pp；
- vs_control：相对指定/最强对照最佳 val F1 ≥ +0.20 pp（联合组为 −0.10 pp）；
- delivery_six_metrics_all_positive：同一最佳权重相对 B 的 Precision/Recall/F1/IoU/OA/Kappa 六项未舍入差值均 > 0；
- mechanism_requirements：E5（及联合组）须优于随机干预对照 `E5_RANDOM`，且相对 R 同时降低 FP 与 FN；
  I5 须优于权重打乱 `I5_SHUFFLE` 和去干预 `I5_NOINTERV`，且光度扰动两个方向都不恶化；R 须优于
  `R_NOPROTECT`（`controls` 阶段只要求补齐已通过 `module` 阶段的分支所对应的对照）；
- stop_rule：若 R 相对 P 的最佳 F1 低至少 0.30 pp 且 FP、FN 同时增加，`summarize_v5_val.py`
  会在报告中暂停 E5、I5 的候选推进并标记 `action: pause`（是否继续由用户按方案 §4.1 人工决定）；
- confirmation（seeds 阶段）：候选与 B 在 seed 42/43/44 上配对比较，3 种子平均 ΔF1 ≥ +0.50 pp
  且至少两个种子为正；`seeds` 条目为 `{arm, seed, run(optional)}`，模式从 base arm 继承；
- 六项指标统一从全量 TP/FP/FN/TN 重算，验证集用于选模，test 仅冻结后访问。

## 2. 模型与训练改动

- **新增 `models/innovations/ecsr_v5.py`**：无新增部署参数，模式
  `v5_region` / `v5_noprotect` / `v5_evidence` / `v5_full` / `v5_random` / `v5_joint`。
  实现方案 §2.2 的四组错误划分（结构 FN、结构 FP、其余 FN、其余 FP）、16×16 窗口按错误数
  降序取最多 4 个非空窗、半径 4 邻域保护（仅当前正确且 |m|<1 的像素）、
  L区 = L错误 + 0.25×L保护（先窗、再图、再非空组归一；FN/FP 方向等权，方向内结构与其余等权；
  空项返回与计算图相连的零）。`v5_random` 为等面积随机窗口对照，`v5_noprotect` 去掉保护项。
  双向特征干预按 Stage 2/3 的 `D = |p1−p2|` 做 `D± = D×(1±0.20M)` 重放，固定同一选窗/掩码，
  辅助重放不改 BN running stats，`L_E5 = 0.5×L区(m)+0.25×L区(m+)+0.25×L区(m−)`。
- **新增 `models/innovations/ictpd_v5.py`**：复用两尺度双向原型预测、参考编码器与
  `photometric` 视图；教师证据按方案 §3.2 计算
  `e = cross − self`、`h = 1−exp(−|e1−e0|/0.5)`、`c = exp(−0.5(self0+self1))`、
  `q_FN = c·r·(1−h)`、`q_FP = c·(1−r·(1−h))`，`w = 0.5 + q`（范围 [0.5, 1.5]）。
  模式 `v5_full` / `v5_no_interv` / `v5_shuffle`；教师分数与选样全程 detach。
  不再依赖 Run4 验证中心统计或路由。
- **`models/model.py`**：`TIERBaseline` 接入 v5 模块与 `evidence_active` 开关；
  正常视图/干预视图共用同一解码器与主头，干预只重跑受影响 TFM/decoder/head，不重跑 encoder；
  `deploy_state_dict` 继续剥离 `aux2/aux3/ictpd/ecsr` 前缀；非法模式组合在构造时拒绝。
- **`models/engine.py`**：学生/教师脉冲、证据权重生效时点、梯度诊断与统计字段兼容 v5；
  训练轮次从 0 计数；`--evidence-start 10` 表示 epoch 0–9 使用等权区域监督（I5 与 R 的候选
  及区域损失一致），epoch 10 起切换为证据权重。学生辅助脉冲从 epoch 5 开始（0.2 线性升至
  epoch 9 的 1.0，即权重 0.05 全额），epoch 30 后线性衰减、epoch 60 归零；B 全程为 0。
  四组区域损失在实现上采用固定等权槽位（FN/FP 方向各 1/2；方向内结构与其余错误各 1/2），
  空组/空方向/空保护项计 0 并保留计算图连接，避免错误覆盖变化时单组系数被放大。
- **`models/train.py`**：`--impl-version 5`（`run5-evidence-1`）校验固定协议
  （router=off、pulse、start=5/ramp=5/decay=30/end=60、ictpd_weight=0、ecsr_weight=0.05、
  ecsr/ictpd_student_start=5、evidence_start=10，v5 ictpd 与 `v5_evidence`/`v5_joint` 配对），
  记录 v5 CSV/JSONL 字段与诊断检查点（`--save-diagnostic-epochs 10,30,59`）。

## 3. 工具

| 工具 | 说明 |
|---|---|
| `tools/diagnose_v5.py` | 固定 256 对 val 子集（seed 42）诊断：全量六项、阈值扫描、错误分组、同图像素转移（FN→TP、TP→FN、FP→TN、TN→FP）、±20% 局部/光度扰动、ICTPD 证据与参考模型对比；另含 `error_subtypes` 四类错误子统计（整块漏检、内部漏检、边界外溢、远背景误检，及各分数比例、定义和总错误核对）；schema `run5-diagnostics-1`；只读 val，不访问 test。 |
| `tools/summarize_v5_val.py` | 读取 plan + 各 run 的 `summary.json`/`train_log.csv`，按未舍入 F1 重选最佳轮（同分取更早），校验方案行数（200）、protocol/eval_split、summary 身份与最佳轮一致；计算 Tail20、成本、诊断摘要、相对基线六项差值，评估 performance/vs_control/六项齐升/机制对照/停止规则/多种子确认（confirmation）并输出 `run5-screen-report-1`；支持 `--check-run`、`--emit-stage`、`--dry-run`；module/controls/seeds 阶段自动引用前序 B/P/R 与对照。 |
| `tools/queue_run5.py` | GPU1-only 串行队列（schema `run5-queue-1`）：等待 GPU1 空闲内存、按 arm 执行 train→diagnose→最后 summarize；校验 stage `approved` 以及该 stage 的 `requires` 前序阶段均已批准；单臂失败继续其余 arm 并保留失败状态；支持 run/status/reset-failed 与 `--dry-run`（预演不写 state）。 |
| `tools/smoke_run5.py` | 本地 CPU/GPU1 预检：plan/schema/schedule、脚本与工具存在性、train CLI `--evidence-start`、资产 sha（`--skip-train` 可缺 bank）、全部 10 个已注册 arm 的部署参数（2,894,018）、eval 与 train+backward 合成前向。schema `run5-smoke-1`。 |

## 4. 训练脚本（`train_scripts/v1_tier/Run5/`）

`common.sh`、`prepare_assets.sh`、`train_one.sh`、`train_screen.sh`、`diagnose_one.sh`、
`summarize.sh`、`queue_gpu1.sh`、`wait_then_queue_gpu1.sh`、`README.md` 全部就位；沿用 Run4 strict/GPU1-only 约定，
包括：

- 物理 GPU1 强制（`GPU!=1` 或冲突的 `CUDA_VISIBLE_DEVICES` 直接拒绝）；
- `prepare_assets.sh` 只校验 Run4 冻结训练集原型库 sha（不读取/不重建，不传 center stats）；
- `train_one.sh` 按 `impl-version 5` + v5 模式组装命令，日志写 `$OUTPUT_ROOT/v1_tier/Run5_logs/`，
  `RESUME=none` 默认拒绝已存在 run 目录，`RESUME=auto` 续训；`train_one.sh` 与
  `diagnose_one.sh` 均通过 `require_arm_stage_approved` 校验该 arm+seed 存在于 plan 已批准
  stage 且模式字段与注册一致，否则拒绝执行；
- `train_screen.sh`/`queue_gpu1.sh` 要求 `APPROVED=1` 且 plan 对应 stage `approved=true`；
- `diagnose_one.sh` 覆盖 best/last 与 `diagnostic_epoch_010/030/059.pth`；
- `summarize.sh` 输出 `$OUTPUT_ROOT/v1_tier/Run5_<STAGE>_report.json`。
- `wait_then_queue_gpu1.sh` 等待 CASA Run5 pipeline（`pipeline.pid`/`pipeline_status.json`）
  退出、确认 GPU1 无进程且空闲内存达到阈值后，自动以 `APPROVED=1 STAGE=screen` 调用
  `queue_gpu1.sh`（等待日志 `$OUTPUT_ROOT/v1_tier/Run5_logs/wait_then_queue.log`）。

## 5. 本地验证

2026-12-21 本地（Windows，CPU）执行：

- `python -m pytest tests -q` → **403 passed**，其中
  `tests/test_innovations_v5.py` 22 passed、`tests/test_tools_v5.py` 13 passed
  （含 `tools/smoke_run5.py --device cpu --skip-train` 端到端 10 个 arm configs PASSED）；
- 新增测试覆盖：四组划分/窗口选择/邻域保护、区域损失手算值、归一化与证据权重、
  选窗随机流与随机对照、模型 11 个 v5 臂配置（含 joint）前向/反向后向梯度有限、
  部署参数 2,894,018 与部署键剥离、强度 0 重放与正常输出一致且不改 BN running stats、
  T1/T2 对称、非法组合报错、pulse 日程、summarize 选模/gates/report/身份与完整性校验、
  机制对照（随机干预/权重打乱/去干预/无保护）、停止规则、controls 必需/可选对照与阻塞原因、
  seeds 多种子确认与 seed 42 拒绝、queue 任务顺序与 dry-run、smoke 模式校验与 CLI 全量 arm 合成烟测。
- `tests/test_tools_v5.py::test_diagnose_error_subtypes` 覆盖 `error_subtypes` 四类子统计与总错误核对。
- Run5 bash 脚本（含 `wait_then_queue_gpu1.sh`）已通过 Git Bash `bash -n` 语法检查（无 BOM/CRLF）。
- 服务器端（2026-12-21 22:03 UTC+8，tiercd 环境）：`smoke_run5.py --skip-train --device cpu`
  PASSED（10 arm configs，deploy_params 2,894,018，bank sha 校验通过）；`queue_run5.py
  run --stage screen --dry-run` 输出 7 个任务（train/diagnose B、P、R + summarize），未写 state。

## 6. 尚未执行 / 下一步

1. 上传并 smoke：**已完成**（commit `202fbad`；服务器 `.commit=202fbaddc847`；`smoke_run5.py --skip-train --device cpu` PASSED）。
2. 排队启动与训练：**已完成**。等待器（PID `2741887`）在 CASA Run5 的 8 组实验结束（GPU1 空闲）后启动 `screen` 队列；2026-12-22 08:30 UTC+8 B 开始训练，随后 P、R 在 GPU1 并行（`table[:2]`），队列日志 `.../Run5_logs/screen_queue.log`、切换日志 `screen_transition.log`，状态文件 `$OUTPUT_ROOT/v1_tier/Run5_queue_state.json`。
3. `screen` 结果与停止规则：**已完成**（见 §7）。`module` 需在 `screen` 结果审阅后再批准；`seeds`、`cross`、`freeze` 阶段目前为占位（`arms: []`, `pending: true`）；`seeds` 需在
   screen/module 判定后按候选填写 `{arm, seed, run?}` 条目（seed 43/44，禁止 seed 42）；
   `cross` 扩展 LEVIR/WHU/CDD 与 `freeze` 在候选复验成立后定义。
4. 指标表与快照：**已完成**（2026-12-22）。`docs/experiment_metrics.xlsx` 新增 Run5 B/P/R strict-val 三行（共 40 条记录）；`docs/已归档的想法和快照/v1.2_models_metrics_snapshot_20261222.txt` 收录 Run5 全部指标与当前 models 源码；README、AGENTS 与归档索引同步更新。

## 7. Screen 结果（2026-12-22，SYSU-CD-256 strict-val，seed 42，200 轮，GPU1）

机器可读报告：[Run5_screen_report.json](Run5_screen_report.json)（schema `run5-screen-report-1`，`complete=true`，未访问 test）。各行取本组未舍入最佳 F1 轮；P、R 为 arm 名（P=`v4_point` 单点监督，R=`v5_region` 四组区域监督+邻域保护）。

| 臂 | 最佳轮 | Precision | Recall | F1 | IoU | OA | Kappa | Tail20 F1 | 训练耗时 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B | 17 | 83.9531 | 79.3596 | 81.5917 | 68.9071 | 92.2905 | 76.7209 | 79.7305 | 7,421 s |
| P | 14 | 84.8687 | 78.0093 | 81.2946 | 68.4843 | 92.2712 | 76.4348 | 79.5887 | 18,652 s |
| R | 17 | 82.2308 | 81.1093 | 81.6662 | 68.9947 | 92.1595 | 76.6800 | 79.6501 | 19,329 s |

相对同轮 B（百分点；未舍入值计算；报告字段 `diffs_vs_baseline`）：

- P：Precision +0.9156、Recall −1.3503、F1 −0.2971、IoU −0.4229、OA −0.0193、Kappa −0.2861、Tail20 −0.1418；
- R：Precision −1.7222、Recall +1.7497、F1 +0.0745、IoU +0.1063、OA −0.1310、Kappa −0.0408、Tail20 −0.0804；
- R 相对 P：F1 +0.3716、IoU +0.5101、Precision −2.6378、Recall +3.1000（`vs_control_pp`）。

预注册判定（`gates` / `verdicts`）：

- B：基线臂，不参与 gates；`performance` 通过（`F1` 81.592 等）。
- P：`performance` 失败（F1 相对 B −0.2971 pp < +0.50 pp，IoU 为负）；其余 gate 不通过/未触发。`failed_gates=["performance"]`。
- R：`performance` 失败（F1 +0.0745 pp < +0.50 pp；IoU>0、Tail20 通过），`vs_control` 通过（相对 P +0.3716 pp ≥ +0.20 pp），`delivery_six_metrics_all_positive` 失败（Precision/OA/Kappa 为负）；`failed_gates=["performance","delivery_six_metrics_all_positive"]`。
- `screen_summary`：`passed_arms=[]`、`passed_branches=[]`、`candidate_next_stage_allowed=false`、`blocked_reasons=["screen: R did not pass all pre-registered gates"]`。
- 停止规则（`stop_rule`）：`action="continue"`、`pause_module=false`；R 相对 P 的 F1 +0.3716 pp 不满足“R 低至少 0.30 pp 且 FP、FN 都增加”（FP +2,042,222 增而 FN −1,749,562 减）。`module` 阶段尚未批准、未运行。

已保留产物：每个臂的 `checkpoints`（best/last、`diagnostic_epoch_010/030/059.pth`；B 另有 `checkpoint_epoch_019.pth`）、`diagnostics_val_{best,last}.json` 及 `diagnostics_val_epoch_{010,030,059}.json`、`config.json`、`summary.json`、`train_log.csv`、`innovation_stats.jsonl`、`grad_diag.jsonl`（P/R）、训练日志与队列日志。主机 `ckpt_root/v1_tier/Run5_*_sysu_seed42_strict/SYSU-CD-256/` 保留原权重；本地 `outputs/v1_tier/Run5_*` 已同步。

下一步：本轮 `screen` 未产生通过全部门槛的候选；按方案不自动进入 E5/I5，需由用户审阅决定是否拆分/调整或补做控制组后再批准 `module` 阶段。测试集仍处于冻结状态，未计算最终 test 指标。
