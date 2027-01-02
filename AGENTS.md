# AGENTS.md — TIER-CD 新对话交接文档

> 适用于任何接手本仓库的 AI 代理或新对话。**先读本文件 → [README.md](README.md) → [服务器环境与数据说明](docs/TIER-CD_服务器环境与数据说明.md) → 最新 Run 记录/plan/report**，再开始改动。
> 最后更新于 2027-01-02。Run10 四库 main/extension 两阶段在 GPU0 全部完成（各 51/51 项，16 组训练、80 份诊断、2 份报告）。LEVIR、SYSU、WHU、CDD 的最高 strict-val F1 均为 E 组（91.0162 / 82.7596 / 94.9433 / 96.9124），增量 +0.0048 至 +0.2486 pp 均未达 +0.50 pp 性能门；I 与 ALL 四库均低于 B。仅 LEVIR/SYSU 的 E 六项齐升，模块贡献仅 SYSU ECSR 通过。四库总门未通过，未冻结候选，test 未访问。
>
> Run10 已完成。[设计与执行记录](docs/experiments/v1_tier/Run10_设计与执行记录.md) · [预注册计划](docs/experiments/v1_tier/Run10_plan.json) · [main 报告](docs/experiments/v1_tier/Run10_main_report.json) · [extension 报告](docs/experiments/v1_tier/Run10_extension_report.json) · [启动与恢复](train_scripts/v1_tier/Run10/README.md) · [研究方案](docs/temporary/TIER-CD_Run10_双时相反事实证据与零均值结构修复及基线稳定化方案.md)。版本 `run10-evidence-2`，主图 C10；两阶段各 51/51 项完成（2027-01-02 19:49 CST，无失败、无 OOM）。SYSU 独立对照、raw、controls、seeds 与 test 均未批准/未执行。
>
> Run9 入口为[设计与执行记录](docs/experiments/v1_tier/Run9_设计与执行记录.md)、[预注册计划](docs/experiments/v1_tier/Run9_plan.json)、[启动与恢复](train_scripts/v1_tier/Run9/README.md)和[研究方案](docs/temporary/TIER-CD_Run9_双时相证据分配与局部结构修复及基线稳定化方案.md)。版本 `run9-evidence-1`，训练提交 `61c33aa`。见[正式报告](docs/experiments/v1_tier/Run9_main_report.json)与[执行结果](docs/experiments/v1_tier/Run9_设计与执行记录.md#6-执行结果)。
>
> Run8 入口为[设计与执行记录](docs/experiments/v1_tier/Run8_设计与执行记录.md)、[最终汇总](docs/experiments/v1_tier/Run8_main_report.json)、[计划](docs/experiments/v1_tier/Run8_plan.json)、[启动与恢复](train_scripts/v1_tier/Run8/README.md)和[研究方案](docs/temporary/TIER-CD_Run8_双时相证据与结构修复分工及基线稳定化方案.md)。配对共用 `models/run7.py`，Run8 的错误分区、探针轮次和 SYSU 对照起点在 `models/run8.py`。
>
> Run7 入口为 [正式记录](docs/experiments/v1_tier/Run7_设计与执行记录.md)、[最终汇总](docs/experiments/v1_tier/Run7_main_report.json)、[计划](docs/experiments/v1_tier/Run7_plan.json)、[启动说明](train_scripts/v1_tier/Run7/README.md) 和 [研究方案](docs/temporary/TIER-CD_Run7_基线稳定性与双模块改进方案.md)。`models/run7.py` 负责公共前缀、配对和分项梯度。`models/innovations/ictpd_v7.py` 实现双视图证据冲突加权，`ecsr_v7.py` 实现自适应选窗与正常输出修复。主图和历史 v6 保留。

## 1. 项目在做什么

- 项目：**TIER-CD** — 面向轻量化遥感变化检测的三元干预式证据解耦与结构修复网络（全监督二值变化检测，双时相 RGB 256×256）。
- 硬约束：部署模型参数 **< 5M**；Run10 的 C10 为 **2,925,610 参数 / 1,120,770,048 fvcore FLOPs（@256）**。历史部署配方 C1（共享预训练 MobileNetV2 + 均值差融合 diff_mean + 轻量 FusionBlock 解码器 + 1×1 头）为 **2,894,018 参数 / 1,062,109,184 fvcore FLOPs（@256）**。训练期辅助模块（ICTPD / ECSR 系列）必须能通过 `deploy_state_dict` 完全剥离，部署图与完整模型 logits 一致性 ≤1e-6。
- 数据集：SYSU-CD、LEVIR-CD、WHU-CD、CDD-CD 的 256×256 版本（目录 `/share_datasets/CD/*-256`；标签 0/255，CDD 灰度 `>=128`）。
- 协议：**strict**（每 epoch 只在 val 上评 6 项指标并按未舍入 F1 选 best，test 仅在冻结后跑一次）。Run0 的 test-as-val 仅作历史对照。6 项指标 = Recall/Precision/OA/F1/IoU/Kappa，均由全量 TP/FP/FN/TN 计算。最终目标（研究目标，非结果）：LEVIR、SYSU、WHU、CDD 严格测试 F1 分别 >92%、>84%、>95%、>98%，见 README §1.1。
- 研究路线与结果（都保留负结果）：
  - **Run0**（v0_baseline，test-as-val）：四数据集基线完成。
  - **Run1**（v1_tier，ICTPD/ECSR 原版）：strict val B/I/E 未过门；C1 严格 test 定稿 SYSU 83.17、LEVIR 90.31、WHU 94.26、CDD 96.52（F1）。
  - **Run2**（ICTPD v2/ECSR v2 + pulse）：screen B 81.44 / I2 81.29 / E2 81.29（strict-val），未过 +0.5pp 性能门，停用。
  - **Run3**（路由器 v3 + ICTPD/ECSR v3）：screen 完成，门 fail；纯路由不稳健。
  - **Run4**（ICTPD v4 有向路由 / ECSR v4 配对；5 臂 B/A/I4/E4_POINT/E4）：E4_POINT 最佳 F1 81.60（单点监督提高 recall，但 precision 略降；Tail20 后期 E4 最好）；候选门全 fail，未进下一阶段。
  - **Run5**（方案 `docs/temporary/TIER-CD_Run5_轻量化变化检测改进方案.md`）：核心是把“训练位置”和“特征干预”拆开——**E5_REGION/R**（四类真实错误 16×16 选窗 + 半径 4 邻域保护 + L区=L错误+0.25×L保护）、**E5**（±20% 局部差分特征双向重放，BN 不重复更新）、**I5**（跨时相原型证据权重，教师 stop-grad；无 router/无验证中心统计）。固定协议：200 轮、seed42、batch16、GPU1、pulse 0.05（start5/ramp5/decay30/end60）、evidence_start10、单点监督对照 P=E4_POINT。
  - **Run5 当前结果（2026-12-22，screen B/P/R，strict-val，seed42，200 轮）**：B F1 81.5917、P 81.2946、R 81.6662；相对 B：P −0.2971pp（performance fail）、R +0.0744pp（performance fail；IoU+0.1063pp、Tail20 通过；六项齐升失败：precision −1.7223/OA −0.1310/Kappa −0.0408）；R 相对 P +0.3716pp（vs_control 通过）。`candidate_next_stage_allowed=false`；停止规则 `action=continue`,`pause_module=false`。**module（E5/I5）未批准、未训练；test 未访问、未冻结。** 完整表见 `docs/experiments/v1_tier/Run5_设计与执行记录.md` §7 与 `outputs/v1_tier/Run5_screen_report.json`。
  - **Run6（2026-12-22 已准备；12-23 审核修复并在 GPU0→GPU1 运行；2026-12-24 08:52 CST 确认全部完成；方案 `docs/temporary/TIER-CD_Run6_双时相证据解耦与结构修复改进方案.md`）**：LEVIR-CD-256 / SYSU-CD-256 × `ALL/E/I/B` 2×2 消融共 8 臂；`ICTPD-v6`（`v6_full`：批次背景 Q50/Q90 证据 + I6 学生最差视图损失；无路由器/无验证中心统计）与 `ECSR-v6`（`v6_full`：四组错误 16×16 选窗，FN 配额 4+4、FP 配额 8 按远背景占比分配 2–6，像素级 normal/±20% worst-view 重放 + 半径 4 保护项；`--ecsr-student-start 5`）。固定协议：impl-version 6（`run6-evidence-1`）、strict、seed 42、batch 16、200 轮、pulse 0.05（start5/ramp5/decay30/end60）、`ictpd_weight`/`ecsr_weight` 有效值均 0.025、router off、部署 C1 2,894,018 参数；`Run6_plan.json` 最终 `gpu=1`、`stages.main.approved=true`。执行：8 臂全部 200/200 轮，队列 completed 49/49（failed 0），40 份诊断齐全；LEVIR K=16 原型库 sha256 `528fb720446bb9228643f681f8643535803c4a97a899820191081656408858ed`。**最终 strict-val 最佳 F1（×100）**：LEVIR B 90.9615@131 / I 90.8904@162 / E 90.8810@127 / ALL 90.8952@143；SYSU B 80.9946@8 / I 81.0945@24 / E 81.1828@23 / ALL 81.3536@27。**预注册门控**：所有非 B 臂 `performance` fail（LEVIR F1 Δ −0.0711/−0.0805/−0.0663pp 且 IoU 下降；SYSU I Δ +0.0998pp、Tail20 −0.4471pp，E Δ +0.1881pp，ALL Δ +0.3589pp）；`six_metrics_all_positive` 全部 false（SYSU I/E/ALL 仅 Recall 为负）；`module_contribution` 按 combined increment 规则两数据集均 pass，但 LEVIR `single_positive=false`、SYSU true（不能单独作为继续依据）；report 无 stop_rule，**无候选冻结、test 未访问**。产物已同步（138/138）；`docs/experiments/v1_tier/Run6_main_report.json` 已归档；记录见 `docs/experiments/v1_tier/Run6_设计与执行记录.md` §5.4。审核修复、427 passed、smoke_run6 8 臂 CPU 通过、queue/summarize/collect_metrics dry-run 均已在 12-23 完成。
  - **Run7（2026-12-27 完成）**　LEVIR-CD-256 和 SYSU-CD-256 各四组，strict-val、seed 42、batch 16、200 轮，B/I/E/ALL 各自最佳 F1（×100）依次为 LEVIR 90.8925 / 90.8528 / 90.9740 / 90.9441，SYSU 81.1652 / 81.4568 / 81.5413 / 81.4431。只有 SYSU-ALL 六项齐升。六个非基线组均未达到 +0.50 pp 的性能门槛。模块独立及叠加贡献均为正的只有 LEVIR 的 ECSR。完整结果见 [Run7 记录 §7](docs/experiments/v1_tier/Run7_设计与执行记录.md#7-执行结果)。
  - **Run8（`run8-evidence-2`，GPU1 并行）**　同库 PREFIX 后按 B/I/E/ALL 分叉。I8 对剩余内部 FN、远 FP 做证据质量补偿。E8 保留 1 像素配对，增加 2–4 像素外层参考，沿 GT 前景分 1–4、5–8 步补缺，远层权重减半。epoch 60 起 SYSU 四组共用独立弱光度，LEVIR 全程 basic。B/I/E/ALL 的 strict-val 最佳 F1（×100）依次为 LEVIR 90.8925 / 90.9688 / 90.8885 / 91.0544，SYSU 81.1652 / 81.2759 / 81.3364 / 81.3084。详见 [Run8 记录 §8](docs/experiments/v1_tier/Run8_设计与执行记录.md#8-执行结果)。
  - **Run9（`run9-evidence-1`）**　保持 C1、同库 PREFIX 与两库八组。I9 同图同方向按裕量分配，E9 使用原窗外结构参考、保护临界近 FP 和相邻弱 TP。SYSU 四组保留第 60 轮后的独立弱光度，仅将骨干组高于学习率下限的部分减半。`models/run9.py` 测量 I9、E9 相对原式的分类头梯度差额。B/I/E/ALL 最佳验证 F1（×100）依次为 LEVIR 90.8925 / 90.8557 / 90.9313 / 90.8723，SYSU 81.1652 / 81.5649 / 81.1926 / 81.4473。
  - **Run10（四库 main+extension 完成，2027-01-02）**　[计划](docs/experiments/v1_tier/Run10_plan.json) 采用预训练 C10，双向局部匹配与五路上下文共同支撑区域预测。ICTPD-v10 加入稀疏前景，ECSR-v10 保护正确内部像素。主阶段 LEVIR/SYSU、扩展阶段 WHU/CDD 各八组（B/I/E/ALL，0–4 轮公共前缀），共 16 组、80 份诊断、2 份完整报告。**四库 strict-val 最佳 F1（×100）**：LEVIR B 90.7677 / I 90.5968 / E **91.0162** / ALL 90.5855；SYSU B 82.6384 / I 82.0598 / E **82.7596** / ALL 82.3395；WHU B 94.8468 / I 94.1366 / E **94.9433** / ALL 93.8070；CDD B 96.9076 / I 96.6189 / E **96.9124** / ALL 96.5938。最高均为 E（ECSR-v10），ΔF1 分别 +0.2486 / +0.1212 / +0.0965 / +0.0048 pp，均低于 +0.50 pp 性能门；I、ALL 均低于 B。仅 LEVIR/SYSU 的 E 六项齐升；模块贡献仅 SYSU ECSR 通过（LEVIR ECSR 未过 module_contribution）。四库总门未通过，未冻结候选，未访问 test。见 [Run10 记录 §7](docs/experiments/v1_tier/Run10_设计与执行记录.md#7-gpu0-执行记录)。
  - [指标总表](docs/experiment_metrics.xlsx)（2027-01-02）共 88 条，v0_baseline 21 条、v1_tier 67 条。Run10 新增 16 条 strict-val，四库 PREFIX 不单独入表。由 `python tools/collect_metrics.py --version v1_tier` 写入，先用 `--dry-run` 预览。
  - 最新[代码与指标快照](docs/已归档的想法和快照/v1.7_models_metrics_snapshot_20270102.txt)为 v1.7，来源提交 `795928f`，收录 43 份 `models/` 源码及说明、67 条 v1_tier 指标与 Run10 四库 16 组结果、80 份诊断汇总与门控。生成器为 `tools/build_snapshot.py`。

## 2. 目录与文件用途

### 顶层

| 路径 | 用途 |
|---|---|
| `models/` | 全部模型/数据/损失/训练/测试代码；每次迭代直接修改（历史靠 git + 快照）。结构与约定见 `models/README.md`。 |
| `models/innovations/` | 训练期辅助模块：`common.py`（wmean/cell_targets/freeze_bn_stats/RNG/InnovationStats）、`ictpd.py`/`ecsr.py`（Run1 基类与 `real_structure`/`pair_errors` 等共用函数）、`*_v2.py`（Run2）、`*_v3.py`（Run3，含 `EvidenceRouter` 依赖的 PredictScaleV3/原型证据）、`*_v4.py`（Run4，中心统计/配对）、`*_v5.py`（Run5：`ecsr_v5.py` 六模式 v5_region/v5_noprotect/v5_evidence/v5_full/v5_random/v5_joint；`ictpd_v5.py` 三模式 v5_full/v5_no_interv/v5_shuffle）、`*_v6.py`（Run6：`ecsr_v6.py` v6_full worst-view 区域重放；`ictpd_v6.py` v6_full 背景分位数证据/I6 学生损失）、`*_v7.py`（冲突加权与选窗修复）、`*_v8.py`（证据扣重与结构修复）、`*_v9.py`（同向梯度分配和弱 TP 保护）、`*_v10.py`（三图证据与稀疏前景、边界与内部保护）。 |
| `models/run10.py`、`models/run10_objects.py` | EMA、置信约束、梯度探针、双出口验证、对象和空图翻转统计。 |
| `models/backbones/`、`models/losses/`、`models/data/` | MobileNetV2 骨干；CE/Lovasz hinge；数据集与增强（basic/strong，T1/T2/GT 布局）。 |
| `models/model.py` | `TIERBaseline`、`TFM`（concat/diff_mean/diff_mean+v3 路由）、`EvidenceRouter`、`FusionBlock`、`TwoInputWrapper`，C10 使用 `LocalCorrespondence`、`ResidualContext` 和 `DetailDecoder`。部署剥离 `AUX_PREFIXES=("aux2.","aux3.","ictpd.","ecsr.")`；v5 E5 双向重放与 I5 教师分支；v6 `_ecsr_v6_e6`（三视图最差重放+保护）与 ICTPD v6 证据分支。 |
| `models/engine.py` | 训练循环：pulse_schedule、teacher/student 激活、RNG 流（ictpd_view/ictpd_gate/ecsr_cf/ecsr_gate/ecsr_sel/ecsr_rand/ecsr_shuffle）、辅助统计、主/辅梯度裁剪、非有限检查、checkpoint 保存（含 RNG state；Run5 诊断轮）。 |
| `models/train.py` | torchrun/单进程训练入口；`--impl-version 2–10`（5=`run5-evidence-1`，6=`run6-evidence-1`，7=`run7-evidence-1`，8=`run8-evidence-2`，9=`run9-evidence-1`，10=`run10-evidence-2`）校验固定协议；`--protocol strict/test-as-val`；写 config/complexity/summary/train_log.csv/innovation_stats.jsonl/grad_diag.jsonl；Run5–Run10 诊断检查点 `--save-diagnostic-epochs 10,30,59`（循环 epoch 为 0-based，文件名 `diagnostic_epoch_010.pth` 等）。 |
| `models/test.py` | 加载冻结 best/last 权重，`--split val|test`，写 `test_metrics.json`/val 指标；`--verify-deploy` 比对部署图与完整模型 logits。 |
| `models/build.py`、`complexity.py`、`metrics.py` | 由 ckpt 重建/加载部署模型；fvcore Params/FLOPs；全局混淆矩阵→6 指标。 |
| `train_scripts/` | 每个 Version/Run 的启动脚本（见 `train_scripts/README.md`）。`v0_baseline/Run0|Run1` 历史；`v1_tier/Run1…Run10` 各轮。Run10 见[配对、预检与恢复](train_scripts/v1_tier/Run10/README.md)。Run9 见[配对与恢复](train_scripts/v1_tier/Run9/README.md)。Run8 见[并行队列说明](train_scripts/v1_tier/Run8/README.md)。Run7 见[配对分叉与诊断](train_scripts/v1_tier/Run7/README.md)。**Run5/**：`common.sh`（GPU1-only、路径、arm 模式与计划审批校验、whole-run 锁）、`prepare_assets.sh`（只校验 bank sha）、`train_one.sh`（`IMPL=5`，组装命令；`RESUME=auto` 续训）、`train_screen.sh`、`diagnose_one.sh`、`summarize.sh`、`queue_gpu1.sh`、`wait_then_queue_gpu1.sh`、`README.md`。**Run6/**：`common.sh`（物理 GPU 可配置且默认 GPU0、8 臂配置、plan 审批校验、按卡锁 `/tmp/tiercd_v1_gpu${GPU}.lock`）、`prepare_assets.sh`、`train_one.sh`（`IMPL=6`；每 arm 固定不同 `MASTER_PORT`，支持并行）、`diagnose_one.sh`（best/last/epoch 10/30/59，自动解析 B 参考）、`summarize.sh`、`train_screen.sh`、`queue_gpu1.sh`（`APPROVED=1`；默认 `MIN_FREE_MIB=20000 PER_TASK_MIB=10000 MAX_PARALLEL=3`）、`README.md`。 |
| `tools/` | 长期工具：`server_sync.py`（upload/download/exec；upload 默认上传 models tools train_scripts docs tests README.md AGENTS.md 等并写远端 `.commit`）、`remote_run.py`、`collect_metrics.py`、`build_snapshot.py`、`build_ictpd_bank.py`/`build_ictpd_v4_stats.py`、`build_v{1,2,3}_freeze.py`/`build_run1_freeze.py`、`diagnose_v1..v10.py`、`summarize_v{1..10}_val.py`、`smoke_run2..10.py`、`queue_run4/5/6/7/8/9/10.py`、`queue_gpu1.py`、`dataset_stats.py`、`smoke_check.py` 等。用途见 `tools/README.md`。 |
| `tests/` | 本地 CPU pytest 覆盖历代模块、训练和工具。Run9 覆盖模块、分叉、骨干降速、联合梯度、跨轮诊断、队列、汇总及指标收集。Run10 增加双出口、梯度分工、恢复、训练统计与跨轮诊断。2026-12-29 全量 **690 passed**。改 `models/`、`tools/`、`train_scripts/` 后必须复跑 `python -m pytest tests -q`。 |
| `outputs/` | 与服务器 `/home/yqwang/outputs/TIER-CD` 同步的运行结果。Run9 的 153 个文件位于 `v1_tier/Run9_*`，含 2 个前缀、8 个正式分支、40 份诊断、51 份任务日志、GPU 冒烟、队列状态和正式报告。SYSU-B 另存截至 epoch 59 的三份记录，已计入总数。权重仅保留在服务器。 |
| `docs/` | 长期文档区，见下。 |
| `.tmp/` | 本地一次性脚本/临时文件（不入库、不同步）。 |
| `.vscode/sftp.json` | 本机服务器凭据（密码），已在 `.gitignore`，**绝不提交**；模板 `sftp.example.json`。 |
| `README.md` / `AGENTS.md` | 仓库总览与科研约定 / 本交接文档（目录与入口速查）。 |
| `.pytest_cache/`、`__pycache__/` | 本地生成缓存（gitignore）。 |

### docs/ 子目录

| 路径 | 用途 |
|---|---|
| `docs/TIER-CD_服务器环境与数据说明.md` | **服务器信息的权威入口**：SSH/主机、GPUs、conda 环境、项目/输出/权重/数据/预训练路径、数据划分与像素统计、`server_sync.py` 用法、注意事项。每次要通过服务器操作先读它。 |
| `docs/experiment_metrics.xlsx` | **长期维护的指标汇总表**（三 sheet：说明 / 实验指标 / 目标与参考）。写入用 `python tools/collect_metrics.py --version <v>`；不要手工删改行（“说明”页“更新”行可手改日期说明）。 |
| `docs/experiments/README.md` | 正式实验记录规范与模板（实验记录命名 `RunN_*.md`）。 |
| `docs/experiments/Run0_baseline.md` | Run0 基线记录。 |
| `docs/experiments/v1_tier/` | Run1–Run10 正式记录、预注册计划、阶段报告和历史冻结资产。最近一次完成的门控依据为 Run10 的 [main](docs/experiments/v1_tier/Run10_main_report.json) 与 [extension](docs/experiments/v1_tier/Run10_extension_report.json) 报告，均与服务器原件一致。 |
| `docs/temporary/` | [Run10 方案](docs/temporary/TIER-CD_Run10_双时相反事实证据与零均值结构修复及基线稳定化方案.md)、[Run9 方案](docs/temporary/TIER-CD_Run9_双时相证据分配与局部结构修复及基线稳定化方案.md)、[Run8 方案](docs/temporary/TIER-CD_Run8_双时相证据与结构修复分工及基线稳定化方案.md)、[Run7 基线稳定性与双模块改进方案](docs/temporary/TIER-CD_Run7_基线稳定性与双模块改进方案.md) 及 Run5、Run6 原方案。索引见 [README](docs/temporary/README.md)。 |
| `docs/已归档的想法和快照/` | 归档区：`README.md`（索引与规则）、`v0_baseline/`、`v1_tier/`（Run1–Run3 历史任务书）、`项目初始化记录.md`、`TIER-CD_Project_Instructions.md`（研究约束原件，已由临时区移入）、`TIER-CD_Run3_训练复盘与轻量化六指标改进方案.md`、以及 `v0.1/v1.0–v1.7_models_metrics_snapshot_*.txt`。旧任务书不可随意删除/回滚。 |
| `docs/参考文献/` | 分类 PDF + `文献索引.md`（所有引用统一登记；未核验条目标待核验）。 |
| `docs/网页版需求/` | 网页版 ChatGPT 项目设置文本。 |

## 3. GitHub 与提交约定

- 仓库：<https://github.com/YuqiWang-code/TIER-CD>（branch `main`）；本地工作目录 `F:\Code_Repositories_2\CursorCode\TIER-CD`。
- 入库：`models/`、`train_scripts/`、`tools/`、`tests/`、`docs/`、`outputs/` 文本产物、`README.md`、`AGENTS.md`、`.gitignore`、`.gitattributes`。不入库：`.vscode/sftp.json`、`.tmp/`、权重/数据集/大日志（`.gitignore` 已处理）。
- 流程（每轮完成实验/改动后）：同步并回填 outputs → `collect_metrics.py` 写表 → 更新 Run 记录/README/快照/归档索引 → `python -m pytest tests -q` 与必要 smoke → `git add`/`git commit`/`git push origin main` → `python tools/server_sync.py upload` 并确认远端 `.commit`。
- 提交信息使用简短英文动词开头（如 `Run5: ...`、`Fix ...`）；保留负结果，不伪造/不筛除失败 seed。
- 服务器同步工具默认上传的顶层项：`models tools train_scripts docs tests README.md AGENTS.md .gitignore .gitattributes`（如文件不存在会跳过）；上传后写远端 `.commit`（短 commit hash）用于核对。
- 常用分支/当前检查：`git status` 可能显示用户未提交的 docs 重排（旧任务书移入归档区为 untracked）；**不要回滚/删除用户的文档整理**，只 add 自己确认的改动。

## 4. 服务器信息与操作入口

权威文档：[docs/TIER-CD_服务器环境与数据说明.md](docs/TIER-CD_服务器环境与数据说明.md)。速查：

- 主机：`RSML-3`，SSH `yqwang@172.18.232.202:22`；密钥已配置，密码在本地 `.vscode/sftp.json`。
- GPU 为 2×RTX 5090 32GB（共享）。Run7、Run8 使用物理 GPU1，Run9 使用物理 GPU0，计划的 `gpu`、`GPU` 与 `CUDA_VISIBLE_DEVICES` 必须一致。新实验启动前重新查看资源。
- 环境：`/home/yqwang/miniforge3/envs/tiercd/bin/python`（conda env `tiercd`，Python 3.10.21、torch 2.14.0+cu132、torchvision 0.29、timm 1.0.29、fvcore、pytest 等；`source ~/miniforge3/etc/profile.d/conda.sh && conda activate tiercd`）。
- 路径：项目 `/home/yqwang/projects/TIER-CD`；输出 `/home/yqwang/outputs/TIER-CD`（项目下 `outputs` 软链指向）；权重 `/share_datasets/yqwang/checkpoints/TIER-CD`；数据 `/share_datasets/CD`；预训练 `/share_datasets/yqwang/pretrained_weight/torchvision/mobilenet_v2-b0353104.pth`。
- 常用命令（本地）：
  - 上传：`python tools/server_sync.py upload [paths...]`（默认见 §3）
  - 下载输出：`python tools/server_sync.py download outputs --source-abs //home/yqwang/outputs/TIER-CD`
  - 远端执行：`python tools/server_sync.py exec "source ~/miniforge3/etc/profile.d/conda.sh && conda activate tiercd && cd /home/yqwang/projects/TIER-CD && <cmd>"`
  - 远端查询进程/GPU：`nvidia-smi`、`ps -ef | grep ...`；`server_sync.py exec` 走 paramiko 非交互 shell，长任务需用 `nohup`/`setsid` + 日志文件。
- 服务器上查看某轮运行信息：`outputs/v1_tier/RunN_<ARM>_sysu_seed42_strict/SYSU-CD-256/{config.json,summary.json,train_log.csv,innovation_stats.jsonl,grad_diag.jsonl,diagnostics_val_*.json}`；日志 `outputs/v1_tier/RunN_logs/<run>_train.log`、`<stage>_queue.log`；队列状态 `outputs/v1_tier/RunN_queue_state.json`。
- Run5 资产（只校验不改动）：训练集原型库 `/home/yqwang/projects/TIER-CD/docs/experiments/v1_tier/Run4_k16_sysu_seed42_syn_train.tar.gz`（sha256 `fbe9987cea3f0b8090d93ac1535f98e68e64e19afc9d7dcb6a425ba94b8ec44c`）；Run5 不读取 Run4 中心统计（`Run4_ictpd_v4_center_stats.json`）。
- Run5 运行入口（参考 `train_scripts/v1_tier/Run5/README.md`）：`train_one.sh <ARM> SYSU <SEED>`、`train_screen.sh`、`queue_gpu1.sh`（`APPROVED=1 STAGE=screen` 强制；需 plan 中该 stage `approved=true` 且其 `requires` 前序阶段已批准）、`summarize.sh <stage>`、`wait_then_queue_gpu1.sh`（等待 CASA pipeline 结束）；队列通过 `nohup`/后台作业启动，日志落 `$OUTPUT_ROOT/v1_tier/Run5_logs/`。
- Run6 运行入口（参考 `train_scripts/v1_tier/Run6/README.md`）：当时使用的 GPU1 串行队列命令 `GPU=1 APPROVED=1 STAGE=main MIN_FREE_MIB=3000 PER_TASK_MIB=3000 MAX_PARALLEL=1 BACKGROUND=1 LOG=/tmp/v1_run6_main_queue_gpu1.log bash train_scripts/v1_tier/Run6/queue_gpu1.sh --reset-failed`；`queue_run6.py` 按 plan 顺序串行执行 train→diagnose best/last/epoch_010/030/059→summarize；`queue_gpu1.sh --status`、`--reset-failed`、`--reset-failed-only`、`--dry-run` 可用。当前 `main.approved=true`、`gpu=1`、LEVIR 库已建（sha `528fb720...`）；执行与恢复见 `Run6_设计与执行记录.md` §5.3。
- Run7 已于 2026-12-27 20:06:07（北京时间）结束。GPU1 的空闲门槛从默认 20,000 MiB 调为 8,000 MiB，原队列接续完成。状态查询用 `GPU=1 bash train_scripts/v1_tier/Run7/queue_gpu1.sh --status`。
- Run8 于 2026-12-28 14:33:35（北京时间）结束。GPU1 空闲显存门槛 4,608 MiB，最多并发 8 项，轮询间隔 15 秒，训练优先。查询命令为 `bash train_scripts/v1_tier/Run8/queue_gpu1.sh --status`。
- Run9 于 2026-12-29 14:22:43（北京时间）在 GPU0 完成。队列日志位于 `/tmp/v1_run9_main_queue_gpu0.log`，运行参数及恢复入口见 [Run9 说明](train_scripts/v1_tier/Run9/README.md)。
- **Run10 已全部完成（2027-01-02 19:49 CST）**：`outputs/v1_tier/Run10_queue_state.json` 与 `Run10_extension_queue_state.json` 均 `completed`（主/扩展各 51/51，failed 0）；日志 `/tmp/v1_run10_main_extension_gpu0.log`、`/tmp/v1_run10_main_queue_gpu0.log`；不要再重启 Run10 队列。查看结果直接读 [Run10 记录 §7](docs/experiments/v1_tier/Run10_设计与执行记录.md#7-gpu0-执行记录) 与两份报告。后续 seeds/controls/raw/test 均未批准。
- 同步注意：`server_sync.py` 的 upload 遇到文件被占用/远端写入冲突会报错重试；远端 `.ssh` 长命令请避免超过服务端超时，可用 `setsid nohup ... &` 包裹；Git Bash 下路径用 `//home/...` 防止 MSYS 路径转换。

## 5. 长期维护文档（改什么时同步改哪里）

| 文档 | 何时必须更新 |
|---|---|
| `README.md` | 新一轮实验完成、代码结构/状态变化、目录或入口变更时（状态段、当前结果表、链接）。 |
| `AGENTS.md`（本文件） | 目录职责/长期文档/服务器入口/当前进度或“下一步”变化时。 |
| `docs/experiment_metrics.xlsx` | 每次产出完整 run 后通过 `tools/collect_metrics.py --version v1_tier` 写入；新版本用新 `--version`。 |
| `docs/experiments/v1_tier/RunN_设计与执行记录.md` | 每轮设计、实现、预注册门、执行中状态、结果/判定/下一步。 |
| `docs/experiments/v1_tier/RunN_plan.json` | 新轮次预注册（schema、arms/seed/gates/stop_rule/stages approved）；修改 stage/arm 需与脚本/队列/汇总工具一致。 |
| `docs/experiments/v1_tier/RunN_<stage>_report.json` | 从 `outputs/v1_tier/` 原样归档对应轮次汇总工具的报告。Run9 使用 `tools/summarize_v9_val.py`，本地验证用 `--dry-run`。 |
| `docs/已归档的想法和快照/README.md` | 新增归档文档或快照时；快照 txt 不改旧文件，新迭代生成新版本。 |
| `docs/temporary/README.md` | 临时文档增删/归档时。 |
| `models/README.md`、`tools/README.md`、`train_scripts/README.md` | 对应目录的结构/约定/工具/脚本入口变化时。 |
| `docs/TIER-CD_服务器环境与数据说明.md` | 服务器/环境/数据路径或用法变化时（长期权威）。 |

## 6. 当前状态与下一步（2027-01-02）

**Run10 四库 main + extension 已完成（2027-01-02 19:49 CST，GPU0）。** 训练提交 `aa13ef9`（BF16 严格冒烟 OOM 自动重试提交 `fd20eef`）；两阶段队列各 51/51 项完成（failed 0，无 OOM 重试触发），16 组训练均 200/200 轮，80 份诊断与 2 份报告齐全；`outputs/v1_tier/Run10_queue_state.json`、`Run10_extension_queue_state.json` 均 `completed`，本地 outputs 已同步 1278 个文件。主阶段 LEVIR/SYSU 与扩展阶段 WHU/CDD 的 strict-val 最佳 F1（×100）：LEVIR B 90.7677 / I 90.5968 / E 91.0162 / ALL 90.5855；SYSU B 82.6384 / I 82.0598 / E 82.7596 / ALL 82.3395；WHU B 94.8468 / I 94.1366 / E 94.9433 / ALL 93.8070；CDD B 96.9076 / I 96.6189 / E 96.9124 / ALL 96.5938。四库最高均为 E，ΔF1 +0.2486 / +0.1212 / +0.0965 / +0.0048 pp，均未达 +0.50 pp 性能门；I 与 ALL 四库均低于 B。仅 LEVIR/SYSU 的 E 六项齐升，模块贡献仅 SYSU ECSR 通过。四库总门未通过，未冻结候选，test 未访问。`docs/experiment_metrics.xlsx` 已写入 16 行 Run10 strict-val（v1_tier 67 条，总表 88 条）；两份报告已归档到 `docs/experiments/v1_tier/`；`Run10_设计与执行记录.md` §7.5/§7.6 已记录扩展阶段与四库总判定。不要重启已完成的 Run10 队列；raw、controls、seeds 与 test 均未获批/未执行，等待用户审阅。

- Run9、Run8、Run7 主阶段均已完成并记录（见各自记录与报告）；不再重启已完成队列。
- 若用户批准新实验或后续阶段：先更新对应 plan/记录/scripts/tests 并本地验证（必要时 `python -m pytest tests -q`），提交推送并 `server_sync.py upload`，确认远端 `.commit` 后再启动。

## 7. 易踩坑与约定

- **不要把 test 用作选模或反复评估**；strict 下只允许冻结后 `models/test.py --split test` 一次。测试集指标未产生时在表中写 `strict-val` / `final test pending`。
- 运行脚本/队列前检查 plan 的 stage `approved`（`common.sh` 的 `require_arm_stage_approved` / `require_arm_approved`、`queue_run5.py`/`queue_run6.py` 的 `--dry-run` 可预演）；`IMPL=5`/`IMPL=6` 固定协议由 `train.py` 强制校验，不要绕过（改模式需同步更新 `train.py`/`test`/`collect_metrics`/`smoke/plan` 与测试）。Run6 的 `GPU` 默认 0，`CUDA_VISIBLE_DEVICES` 必须等于 `GPU`；Run5 仍默认 GPU1。
- `models/train.py` 的“epoch”在训练循环/checkpoint 文件名是 **0-based**（range(0, epochs)）；诊断检查点 `--save-diagnostic-epochs 10,30,59` 即 epoch 10/30/59 的 0-based 位置，文件名 `diagnostic_epoch_010.pth` 等。`train_log.csv` 的 `epoch` 列也是 0-based。
- Run5 `region_loss` 方向为空的归一化：空方向计 0，且每组/方向都有固定份额（空组不放大其他组）；保护项/组权重见 `ecsr_v5.py` 与测试 `tests/test_innovations_v5.py`。改公式后必须更新手算测试。
- `v5_joint`（I5_E5）要求 ECSR v5_joint 与 ICTPD v5_* 配对；`v5_evidence`/`v5_joint` 必须提供教师 evidence；`smoke_run5.py` 覆盖 10 个 arm 配置（含 joint）。
- Run10 使用 `--architecture C10 --impl-version 10`，同库 `--run10-prefix` 训练 0–4 轮。5 轮首批对齐后两项损失同时启用，120 轮关闭。梯度探针位于 10、30、59、100 轮。ALL 诊断必须同时读同库同类型 B、I、E。SYSU 分叉后用 EMA 验证与部署，`online_model` 与优化器一起恢复，`model` 保留验证权重。SYSU-B 在第 19 轮另存独立的 `--run10-raw` 起点。主实验只读 train 和 val。
- Run9 使用 `--impl-version 9` 和 `--run9-prefix`。E 原选窗只生成一次。5–9 轮 I 仅训练教师，E 与 ALL 对齐。10–59 轮 E 新增内部 FN 避开 I 扣重后正支持，禁止回写原选窗。分类头联合差额先加权求和再反传。I/B、E/B、ALL/E 的跨轮诊断还要读取同库对照组在起点的检查点。
- Run8 使用 `--impl-version 8` 和 `--run8-prefix`。每库各有独立的 PREFIX、B、I、E、ALL。固定 epoch 10、20、30、59 首中末三批各测一次梯度，每个辅助分支 12 条。诊断按相同检查点类型匹配 B，ALL 另读同类型 E，跨轮只比较 10→30、30→59、59→199。SYSU-B 保留 epoch 59 的续训权重及截至该轮的 best 与日志。对照实验单独注册。
- Run7 使用 `--impl-version 7`。同库 B/I/E/ALL 共享 epoch 0–4 的前缀及历史 best，从 epoch 5 分叉。I7/E7 峰值为 0.008/0.025。诊断按同库同检查点类型匹配 B。模块贡献同时要求独立和叠加 F1 增量为正，与双数据集总门分别判定。
- Run6 协议：`--impl-version 6` 固定 2×2 消融（`ALL/E/I/B`）与 `v6_full`；`ictpd_weight`/`ecsr_weight` 有效值为 0.025（off 时 0）；`--evidence-start 10`、`--ictpd-student-start 10`、`--ecsr-student-start 5`；8 臂只能用 `Run6_<ARM>_<LEVIR|SYSU>_seed42_strict` 命名；`diagnose_v6.py` 只允许 `--split val`，且 `--reference-checkpoint` 必填（同数据集 B 模型；diagnose_one.sh 自动解析），`diagnose_one.sh` 同时传 `--reference-config`；四组错误、局部重放与光度对照窗口统一由 B 的同一正常预测生成；`summarize_v6_val.py` 完整性缺失时非零退出（`--dry-run` 除外）。v6 分位数：`commit_epoch` 保留原始 `q50/q90`（诊断用），有效下界 `q50_eff=max(0,q50)` 用于 `active=(q90-q50_eff)>gap` 与证据 a/b（Q90 不截断）；`begin_epoch` 把已提交 raw 快照到 `used_*`，教师/学生只读 used（checkpoint 同时保存 raw 与 used）。重放与正常前向同 autocast 精度（BF16 相同 dtype），CPU BF16 零强度重放与正常输出 max diff ≤1e-3。改 v6 公式（配额/最差视图/分位数/保护项）须同步更新 `tests/test_innovations_v6.py` 与记录。队列（`queue_run6.py`）每个 train/diagnose 任务启动前检查目标 GPU 空闲显存（`--min-free-mib` 默认 20000；每任务额外空余 `--per-task-mib` 默认 10000；`--max-parallel` 默认 3），LEVIR 库缺失时自动先跑 `prepare:bank:LEVIR-CD-256`（`build_ictpd_bank.py`，完成回填 plan sha256）；各 arm 有独立 `MASTER_PORT`。
- PowerShell/Windows：`Set-Content -Encoding utf8` 会写 BOM，bash 脚本用 `[IO.File]::WriteAllText(..., New-Object Text.UTF8Encoding($false))` 或 Python 写；避免 CRLF；PowerShell 传复杂 JSON/多行命令给原生程序易丢引号，用临时文件/base64 或 `server_sync.py exec` 的短命令；`curl` 是 `Invoke-WebRequest` 别名，需用 `curl.exe`/`Invoke-RestMethod`。
- 本地是 CPU-only（Windows，pytest 可跑），需要 GPU 的验证按当轮计划选物理卡；本地 `torch.cuda.is_available()` 为 False，smoke 用 `--device cpu`。
- `outputs/` 中 `RunN_logs/`/`queue_logs/` 等为文本日志，允许入库；大文件 `*.pth` 不入库。`docs/experiment_metrics.xlsx` 有 60 个预留空行，`collect_metrics.py` 会复用空行；不要用 NaN/空版本行干扰。
- `build_snapshot.py` 会读取 `docs/experiment_metrics.xlsx` 该 metrics-version 的全部行并拼 `models/` 全部 `.py/.md`；`--section-file` 自定义第 4 部分（关键配置/脚本要点）。生成快照前确保代码/指标已提交，快照头部记录当前 HEAD。
- 若发现 `.vscode/sftp.json` 或密钥进入 `git status`，必须从暂存中剔除并检查 `.gitignore`；不要 force-push 改写历史。
