# TIER-CD Run6 设计与执行记录

状态：**实现、工具、训练脚本、预注册 plan、8 臂完整训练、40 份诊断与汇总全部完成（2026-12-24 08:52 CST 探查确认）；`main.approved=true`、`gpu=1`；LEVIR-CD-256 K=16 训练集原型库已构建（sha256 `528fb720446bb9228643f681f8643535803c4a97a899820191081656408858ed`）；8 臂 strict-val 已回填指标表与 README；无任何候选通过预注册 performance 门，test 未访问。**  
日期：2026-12-22 · 版本：`v1_tier`  
方案来源：[Run6 改进方案](../../temporary/TIER-CD_Run6_双时相证据解耦与结构修复改进方案.md)（sha256 `c061f98a8415e89379bfcb7ea3003dda6e8b1a1b143534ded727ef76aaadca20`）  
机器可读注册：[Run6_plan.json](Run6_plan.json)（schema `run6-plan-1`；唯一 stage `main`，8 个 arm，`approved=true`，`gpu=1`）

## 1. 本轮目标与 8 组实验

沿用固定部署图 C1（共享预训练 MobileNetV2 + 均值差融合 diff_mean + FusionDecoder + 1×1 头；2,894,018 参数 / 1.062,109,184 fvcore FLOPs，**无 router**），在 `LEVIR-CD-256` 与 `SYSU-CD-256` 上各做 2×2 消融，共 8 臂：

| 数据集 | Arm | ICTPD 模式 | ECSR 模式 | 学生辅助权重（ictpd / ecsr） | 训练起点（ictpd / ecsr / 证据） |
|---|---|---|---|---|---|
| LEVIR-CD-256 / SYSU-CD-256 | `ALL` | `v6_full` | `v6_full` | 0.025 / 0.025 | epoch 10 / epoch 5 / epoch 10 |
| 同上 | `E` | `off` | `v6_full` | 0.0 / 0.025 | — / epoch 5 / epoch 10 |
| 同上 | `I` | `v6_full` | `off` | 0.025 / 0.0 | epoch 10 / — / epoch 10 |
| 同上 | `B` | `off` | `off` | 0.0 / 0.0 | 基线，全部辅助关闭 |

固定协议（`impl-version 6`，`run6-evidence-1`）：strict，seed 42，单卡 batch 16，256×256，basic 增强，hinge + 2.0×Lovasz-Hinge，AdamW（骨干 1e-4 / 其余 3e-4，wd 5e-4，warmup 5，cosine 至 1e-6），梯度裁剪 1.0，BF16，200 轮；辅助权重 pulse：start=5、ramp=5、decay_start=30、end=60（`0.025` 为最大值而非上限缩放）；`--evidence-start 10`；每轮只在全量 val 按未舍入 F1 选 best；诊断检查点 epoch 10/30/59（0-based）；test 仅在候选冻结后访问一次。Run 名 `Run6_<ARM>_<LEVIR|SYSU>_seed42_strict`；I/ALL 臂读取对应数据集训练集 K=16 原型库，B/E 不读库。

预注册门槛（`Run6_plan.json` 的 `gates`，按数据集分别判定）：

- **performance**：相对同数据集同轮 B，最佳 val F1 ≥ +0.50 pp、IoU 差 > 0、Tail20 F1 ≥ B − 0.30 pp；
- **six_metrics_all_positive**：同一最佳权重相对 B 的 Precision / Recall / F1 / IoU / OA / Kappa 六项未舍入差值均 > 0；
- **module_contribution**（ICTPS 与 ECSR 各自）：单模块相对 B 的 F1 差（I−B / E−B）为正，且与另一模块叠加后相对单独另一模块的 F1 差为正（ALL−E / ALL−I）；并输出交互量 `F1(ALL) − F1(I) − F1(E) + F1(B)`；
- 汇总报告按数据集输出每臂六项、FP/FN 绝对数、Tail20、最佳轮、部署参数与训练成本；`complete=true` 需 8 臂 train_log/summary 校验通过。

## 2. 模型与训练改动

### 2.1 新增 `models/innovations/ictpd_v6.py`

- 仅模式 `v6_full`；沿用两尺度（stride 8/16，channels 96/160）双向原型预测器（`PredictScaleV3`）、共享 MobileNetV2 参考预测器、训练集 K=16 原型库与 `photometric` 光度视图（亮度/对比度/通道增益）；仅需训练集 bank，不依赖验证集中心统计。
- 教师证据：干净视图与同位置光度视图分别得到两尺度预测；`self` 为各时相预测对自身原型目标的 mean KL，`cross` 为交换目标后的 mean KL，`e = cross − self`。
- 背景参考改为**批次背景分位数**：在远离 GT 前景 > 4 px 且完全有效的背景格上收集干净视图 `e0`；epoch 5–9 只训练教师并累计；epoch 10 起每轮使用上一个完整训练 epoch 的 Q50/Q90（存于 checkpoint buffer，轮内固定）。若某尺度无有效背景或 `Q90-Q50 <= 1e-6`，该尺度不活跃：
  - `a = clip((e0 − l)/(u − l), 0, 1)`，`b = clip((e1 − l)/(u − l), 0, 1)`，`l = max(0, Q50)`，`u = Q90`；
  - `c = exp(−(self0+self1)/2)`；
  - `C = c·(1−a)·(1−b)`（稳定可预测），`V = c·a·b`（持续困难），`N = c·|a−b|`（光度敏感）；
  - 两尺度双线性上采样到原图取有效均值（无效位置置 0）。
- **I6 学生损失**作用在正常主输出 `m = logit1 − logit0` 上（`C/V/N` 全部 detach，`m` 保留梯度）：`H0` 为距 GT 前景 >4 px 且 `m > −1` 的有效背景，`H1` 为 `m < 1` 的有效 GT 前景；
  `L_I = 0.5·A(H0, C·sp(m) + N·sp(m+1)) + 0.5·A(H1, V·sp(−m))`，`A(H,f)=Σ(H·f)/max(1,ΣH)`（批次累计）。教师损失与 v3/v4/v5 相同形式（干净视图 self + cross，以及光度视图 self + cross，平均），教师输入 detach、单独裁剪梯度。
- 在 `model.py` 中 v6 仅允许与 ECSR `off`/`v6_full` 组合，且要求 `router_mode=off`；`engine.py` 的 `ictpd_teacher_modes` 加入 `v6_full`，`evidence_start` 控制教师证据进入学生损失。

### 2.2 新增 `models/innovations/ecsr_v6.py`

- 仅模式 `v6_full`；无 trainable 参数（部署剥离 `ecsr.`）。
- 四组互斥错误：结构 FN（`ecsr.real_structure` 的 `add`）、其余 FN、近边界 FP（距 GT 前景 ≤ 4 px 的 FP）、远背景 FP（> 4 px 的 FP）；覆盖全部有效错误，单独统计各组像素占比。
- 16×16 窗口配额（每图）：FN 共 8（`fn_struct` 4 + `fn_rest` 4）；FP 共 8，其中近边界 `8−k`、远背景 `k`，`k = clip(round(8·FP_far / max(1, FP_far+FP_near)), 2, 6)`；窗口按组内错误数降序取前 8，并列用固定随机流；四个配额同时作为损失组权重（`quota/16`），避免大区域主导。
- 错误损失按像素级 worst-view 形式：对正常、+20%、−20% 三个视图（`z = (2y−1)m`），逐像素取最差视图（平局优先正常），`l_fix = 0.5·sp(−z_normal) + 0.5·sp(−z_worst)`；窗口内错误像素先按窗、再按图、再按非空组求均值，空项接计算图零。
- 保护项：选中干预区域 W 膨胀 4 后的邻域内，独立计算正确背景与正确前景的 `0.5·sp(−z_worst)` 并等权；`L_E = L错 + 0.25·L保`。
- E5 式双向局部差分特征干预保留：Stage2/3 的 `D = |p1−p2|` 分别乘 `(1 ± 0.20·M)`（M 为合并后的选窗掩码，16×16→32×32/16×16），不重跑 encoder；正常/正/负视图复用同一选窗、错误/保护区与 `no_bn_update_stats` 冻结的 BN 统计（不重复更新运行统计）。推理只执行正常前向。

### 2.3 修改 `models/model.py`、`engine.py`、`train.py`

- `model.py`：`ICTPD_MODES`/`ECSR_MODES` 增 `v6_full`；`TIERBaseline` 初始化校验 v6 组合与 router=off；构造 `ICTPDV6(scales=(channels[1], channels[2]), k=16)` 与 `ECSRV6`；新增 `_ecsr_v6_e6`（normal/±干预重放、固定选窗、`L错+0.25·L保`）；正常前向处理 v6 ICTPD 教师证据与 ECSR v6 学生损失/统计；`deploy_state_dict` 不变（C1）。
- `engine.py`：`ictpd_teacher_modes` 含 `v6_full`；保留已有 pulse/`evidence_start`、RNG 流、统计与主/辅梯度裁剪机制。
- `train.py`：`--impl-version 6`（`run6-evidence-1`）；`--ictpd-mode`/`--ecsr-mode` choices 增 `v6_full`；`--impl-version` choices 为 2–6；新增 `V6_ICTPD_MODES`/`V6_ECSR_MODES`/`V6_INNOV_FIELDS`/`--evidence-start`；`validate_v1` 校验 Run6 固定协议（仅允许 off/v6_full、router=off、pulse、start=5/ramp=5/decay_start=30/end=60、ictpd_weight 0.025 iff v6_on、ecsr_weight 0.025 iff v6_on、ictpd_student_start=10、ecsr_student_start=5、evidence_start=10、strict、seed42、batch16、200 轮等）；CSV/summary/innovation_stats 字段含 v6 诊断列。

## 3. 工具

| 工具 | 作用 |
|---|---|
| `tools/diagnose_v6.py` | 固定 256 对 val 子集（seed 42）诊断，schema `run6-diagnostics-1`：全量六项、阈值扫描 0.05–0.95、错误四组（结构 FN / 其余 FN / 近边界 FP / 远背景 FP）与分组统计、E6 双向干预逐像素转移、I6 证据/光度扰动与分离度、与 B 参考模型的同图对比；**只允许 `--split val`** |
| `tools/summarize_v6_val.py` | 汇总 schema `run6-report-1`：按数据集校验 8 臂 run/summary/train_log（200 轮、strict、val、固定协议），按未舍入 F1 选最佳轮，输出 Tail20、六项、FP/FN、gates（performance / six_metrics_all_positive / module_contribution含交互量）、verdicts 与 completion；支持 `--dry-run`、`--emit-stage` |
| `tools/queue_run6.py` | 按 plan `gpu` 选择物理卡（GPU0/GPU1 通用），schema `run6-queue-1`：plan 校验、stage 审批、自动构建缺失的训练集原型库并回填 sha、等目标 GPU `memory.free ≥ MIN_FREE_MIB`（默认 20000）、可并行（`MAX_PARALLEL=3`、每任务至少 `PER_TASK_MIB=10000` 空余显存）、`train→diagnose best/last/epoch_010/030/059→summarize`、断点恢复/状态/重置失败、`--dry-run` |
| `tools/smoke_run6.py` | 本地/服务器 CPU 烟测，schema `run6-smoke-1`：plan 与 8 臂模式校验、资产 sha 检查（缺失只 warn）、8 臂 CPU 前向/反向、部署参数 2,894,018 校验、loss/teacher 键检查 |
| `tools/collect_metrics.py` | 新增 Run6 识别（`RUN6_RE`）、`_check_run6_identity`（run 名/impl/modes/权重/调度/summary 一致性）与 Run6 备注（`Run6 arm=...`） |

## 4. 训练脚本（`train_scripts/v1_tier/Run6/`）

- `common.sh`：路径、物理 GPU 可配置（`GPU="${GPU:-0}"`；`CUDA_VISIBLE_DEVICES` 必须等于 `GPU`，否则 exit 2；默认物理 GPU0）、按卡隔离的锁 `/tmp/tiercd_v1_gpu${GPU}.lock`（GPU0 与 Run5 GPU1 互不阻塞）、`arm_config`（从 plan 读 mode/权重/student 起点/bank 路径与 sha/seed）、`require_arm_approved`、`require_stage_approved`、plan schema 校验（8 臂、label↔dataset、gpu 与 env 一致等）。
- `prepare_assets.sh`：只校验训练集原型库（SYSU 复用冻结库 sha `fbe9987cea3f0b8090d93ac1535f98e68e64e19afc9d7dcb6a425ba94b8ec44c`；LEVIR 未建库时明确报错并给出 `build_ictpd_bank.py` 命令）。
- `train_one.sh <ARM_ID> [SEED]`：组装 `torchrun` 单卡训练命令（`--impl-version 6 --protocol strict --epochs 200 --batch-size 16 --save-diagnostic-epochs 10,30,59`、固定优化器超参、相关 arm 的 `--ictpd-bank`/sha 与 v6 模式/权重/学生起点/evidence_start；支持 `RESUME=auto`）。
- `diagnose_one.sh <ARM_ID> <KIND> [SEED]`：调用 `diagnose_v6.py`，仅 val，写 `diagnostics_val_<kind>.json`。
- `summarize.sh [STAGE]`：调用 `summarize_v6_val.py --emit-stage`，写 `$OUTPUT_ROOT/v1_tier/Run6_<stage>_report.json`。
- `train_screen.sh`：按 plan 串行执行 8 臂 train→diagnose→summarize（必须 `APPROVED=1`；失败 fast-fail 记录到 `Run6_main_failures.log`）。
- `queue_gpu1.sh`：后台 `setsid nohup` 调 `queue_run6.py`（`APPROVED=1` 必须；默认 `MIN_FREE_MIB=20000 PER_TASK_MIB=10000 MAX_PARALLEL=3 LAUNCH_GRACE_SECONDS=15`）；支持 `--dry-run/--status/--reset-failed/--reset-failed-only`。
- `README.md`：本轮运行、审批、资产与产物说明。

## 5. 本地与服务器验证（2026-12-22，未上服务器训练）

| 检查 | 结果 |
|---|---|
| `python -m pytest tests -q` | **425 passed**（约 96 s，CPU，含 `tests/test_innovations_v6.py` 10 项、`tests/test_tools_v6.py` 11 项；审核修复后复跑） |
| `python tools/smoke_run6.py --device cpu` | **PASSED**（8 arm configs；deploy_params=2,894,018；train_params ALL/I=5,124,386，E/B=2,894,018；loss/teacher keys 符合模式；exit 0） |
| `python tools/queue_run6.py --dry-run` | exit 0；生成 **50** 个任务（自动建库 `prepare:bank:LEVIR-CD-256` + 8 臂 × (train+5 diagnose) + summarize），未要求 approval、未写 state |
| `python tools/summarize_v6_val.py --dry-run` | exit 0；schema `run6-report-1`，8 臂 missing/complete=false（当前无训练产物） |
| `python tools/collect_metrics.py --version v1_tier --dry-run` | exit 0；现有 v1_tier 19 行可正常汇总，Run6 尚无运行产物不写入 |
| `bash -n train_scripts/v1_tier/Run6/*.sh` | 全部通过 |
| 服务器 CPU（tiercd 环境）`python tools/smoke_run6.py --device cpu` | **PASSED**（8 arm configs；远端 `.commit=905a93f`；未启动任何训练） |

新增测试覆盖：四组错误互斥与远背景配额、空错误零损失、正常/±20% worst-view 平局与保护项、ICTPDV6 证据形状与背景分位数（Q50 下限、commit/used 快照）、ECSRV6+ICTPDV6 模型整合（含三视图反向）、零强度重放与正常前向一致（含 BF16 精度）、T1/T2 对称、I6 学生项对共享层产生非零梯度；`diagnose_v6` 分组、诊断完整性/参考预测窗口、`summarize_v6` 门控/交互量/身份校验/未完成非零退出、`queue_run6` 审批与 50 任务构建/并行依赖/自动建库/GPU 策略、`collect_metrics` 按未舍入 counts 选 best 与身份校验、`smoke_run6` 8 臂模式校验。

### 5.1 代码审核修复（2026-12-23，未上服务器）

- **分位数证据**：`ictpd_v6.py` 的 `commit_epoch` 在 `q50/q90` 保留原始经验分位数（供诊断），有效下界 `q50_eff=max(0,q50)` 用于 `ref_valid=(q90-q50_eff)>gap` 与证据 a/b（Q90 保留原值不截断）；`raw Q50/Q90` 与 `used_q50/used_q90/used_ref_valid/used_ref_epoch` buffer 分离；`begin_epoch` 在 epoch 开始时把上一轮已提交 raw 条目快照到 used；教师证据和学生损失只读 used_*（epoch 10 起用 epoch 9 提交的统计），checkpoint 同时保存 raw 与 used。
- **重放精度**：`model.py` 的 `_v6_replay_logits` 不再强制切出 autocast/降 FP32，与正常前向使用同一 autocast 策略（BF16 训练时同 dtype），仅在前三层重放期间使用 `no_bn_update_stats`；CPU BF16 零强度重放与正常输出 max diff ≤1e-3、BN running stats 不更新，区域损失在 FP32 计算。
- **诊断公平性**：`diagnose_v6.py` 必须 `--reference-checkpoint`（同数据集 B best，`diagnose_one.sh` 自动解析并传 `--reference-config`）；所有 arm（B/I/E/ALL）的四组错误、局部 ±20% 重放窗口与光度对照统一由 B 的同一正常预测生成；`train_screen.sh` 与 `queue_run6.py` 按每个数据集 B→I→E→ALL 排序，确保 B best 先就绪；`diagnose_v6.py` 与 `diagnose_one.sh` 逐一核对 best/last/epoch 10/30/59。
- **诊断完整性与实现细节**：E6 先选窗/保护掩码再重放 3 个视图；`mask`/`state` 传给 `ECSRV6.region_loss`；补充证据分层（真实变化、远背景、H0/H1、四组错误）、FN/FP 扰动方向统计、空图误报、小目标组件面积分位与整块漏检统计；移除 `student_loss` 外层 `try/except pass` 并改为显式错误；`diagnose_v6.py` 不再用裸 `except pass`。
- **汇总与指标**：`collect_metrics.py` 用 `models.metrics.metrics_from_counts` 从 TP/FP/FN/TN 重算未舍入六项与最佳轮，仅缺 counts 时回退 CSV F1；`summarize_v6_val.py` 对缺失/损坏诊断记入 errors，`main` 未完成/有 errors 时非零退出（`--dry-run` 返回 0）；`smoke_run6.py` 用真实非零 `ictpd` 学生权重反传验证共享层梯度，不再使用 `0.0 * ictpd`；`queue_run6.py` README 示例参数可用。
- **README/文档**：Run6 README 注明 B→I→E→ALL 顺序与 `--reference-checkpoint` 必填；README/AGENTS/models README/tools README 与测试计数同步更新。
- **复测结果（2026-12-23）**：`python -m pytest tests -q` = **425 passed in 91.99s**；`python -m pytest tests/test_innovations_v6.py tests/test_tools_v6.py -q` = **21 passed**；`python tools/smoke_run6.py --device cpu` = **PASSED**（8 arms；ALL/I train_params=5,124,386，B/E=2,894,018，ictpd_student_shared_grad≈1.98e-06）；`queue_run6.py --dry-run` 49 任务（首任务 train:B_LEVIR）；`summarize_v6_val.py --dry-run --report ...` exit 0；`bash -n train_screen.sh` 通过。以上均为本地 CPU，未上传服务器、未启动训练、未访问 test。
- **二次独立复核补丁（2026-12-23，`run6-reviewer`）**：① `diagnose_v6.py::_accumulate_nflip` 先把 `valid/gt` 显式搬到 CPU，再与 CPU 的 `n_map/pred/ph_pred` 做布尔/背景运算，修复 GPU 诊断时物理 GPU1 上 `far_bg` 与 CPU 掩码混算的设备错误；② `smoke_run6.py` 改为仅校验 `stages.main.approved` 为布尔值（批准前 false/批准后 true 都可复核，训练队列仍由 `APPROVED=1` + plan 审批门保护）；③ `diagnose_v6.py` 缓存读取异常收窄为 `(OSError, ValueError, TypeError)` 并回退重算；④ `diagnose_one.sh all` 对 epoch_010/030/059 缺失记录错误并最终 exit 4（仍先完成 best/last 诊断，避免”看起来成功“）。新增两个 CPU 回归测试（`test_diagnose_nflip_masks_stay_on_cpu`、`test_smoke_plan_approved_accepts_bool`），`tests/test_tools_v6.py` 11 项、`tests/test_innovations_v6.py` 10 项。

### 5.2 GPU0 排队、自动建库与并行（2026-12-23 01:15 起）

- 用户指示：在服务器 **GPU0** 排队，等 bqwang 的实验结束或出现较大显存空位后，自动跑 LEVIR 建库与 Run6 训练，**能并行就跑**。
- 改动：`Run6_plan.json` 改为 `gpu=0`、`stages.main.approved=true`；`common.sh` 通用化物理 GPU 选择与按卡锁文件（`/tmp/tiercd_v1_gpu${GPU}.lock`）；`train_screen.sh`/`queue_gpu1.sh` 透传 `$GPU`；`queue_run6.py` 支持 `--gpu`、可配置显存阈值、可并行（默认最多 3 路）、自动执行 `prepare:bank:LEVIR-CD-256`（GPU0 上调用 `tools/build_ictpd_bank.py`，完成后原子回填服务器 plan 的 sha256，再放行依赖它的 LEVIR I/ALL 臂）；`train_one.sh` 各 arm 分配固定不同 `MASTER_PORT`（29801–29814），支持并行 torchrun；`smoke_run6.py`/`summarize_v6_val.py` 改为读取 plan `gpu` 并在需要时校验 env/device 一致。
- 新增测试：`test_queue_bank_task_and_parallel_dependencies`（建库任务首项、LEVIR I/ALL 依赖建库、E/B 不依赖、I/E/ALL 诊断依赖各数据集 B 训练、summarize 依赖全部 50 任务、`update_plan_bank_sha` 原子回填保留 SYSU sha）与 `test_queue_gpu_policy_accepts_plan_gpu`（gpu=0 合法、env/plan 不一致报错、`gpu_free_mib` 调用 `nvidia-smi -i 0`）。
- 2026-12-23 本地复测：`pytest tests/test_tools_v6.py -q`（改写队列后基线 11 passed）；`queue_run6.py --gpu 0 --dry-run` 输出 50 任务 exit 0；`smoke_run6.py --device cpu` PASSED；`summarize_v6_val.py --dry-run --report ...` exit 0；全量 425 项待本次改动后复跑。未上传/未启动训练。

### 5.3 首次执行与故障恢复（2026-12-23）

- **01:24 UTC** GPU0 队列启动（`queue_run6.py --gpu 0 --min-free-mib 20000 --per-task-mib 10000 --max-parallel 3`），等待显存空位后于 **00:27 UTC** 自动启动 LEVIR 建库、`B_LEVIR`、`E_LEVIR` 与 `B_SYSU` 训练（3 路并行）。
- **LEVIR 建库失败**：`tools/build_ictpd_bank.py` 的 `_initial_centers` 在 CUDA tokens 上用 CPU generator 调 `torch.multinomial`，报 `Expected a 'cuda' device type for generator but found 'cpu'`。已修复（distance 先 detach 到 CPU、chosen 索引回 tokens 设备，commit `01ea243`）并在服务器 CPU 上重建 LEVIR K=16 库，sha256 `528fb720446bb9228643f681f8643535803c4a97a899820191081656408858ed`，plan 回填（commit `7f19b68`）。`I_LEVIR`/`ALL_LEVIR` 因此前依赖失败未跑。
- **已完成**：`B_LEVIR`（200/200，best val F1 0.909615@131，13:20 CST）与 `E_LEVIR`（200/200，best val F1 0.908810@127，13:28 CST）训练完成，诊断待显存空位。
- **`B_SYSU` 仍在运行**：00:28 UTC 起，至 14:11 CST 约 epoch 139/200，近期 ~112 s/epoch，预计 16:05 CST 前后结束；训练日志 `Run6_logs/Run6_B_SYSU_seed42_strict_train.log`。
- **`I_SYSU` OOM 失败**：bqwang 的新进程（GPU0 约 28 GiB）在 13:30 CST 启动，与 `B_SYSU` 共享后显存耗尽（`train.py` 1090 行/`engine.py` 362/`model.py` 379），`I_SYSU` 退出 1；旧控制器不自动重试失败任务且 `summarize:main` 已被依赖传播标记失败，队列停在 `waiting for GPU0: free=1220 MiB < 10000`。
- **恢复措施（14:37 CST 更新）**：用户指示 GPU0 上正在跑的 `B_SYSU` 跑完即停用 GPU0，剩余队列改到 GPU1 串行单列运行。已停止 GPU0 恢复脚本；`Run6_plan.json` 改为 `gpu=1`（commit `698cecb`）；状态文件中将 `train:B_SYSU` 标记为 completed（避免 GPU1 队列重复启动，实际仍由 GPU0 孤儿进程训练，完训后需核验 summary）、重置所有 failed 任务；以 `GPU=1 APPROVED=1 STAGE=main MIN_FREE_MIB=3000 PER_TASK_MIB=3000 MAX_PARALLEL=1 BACKGROUND=1 LOG=/tmp/v1_run6_main_queue_gpu1.log bash train_scripts/v1_tier/Run6/queue_gpu1.sh --reset-failed` 启动 GPU1 串行队列（pid 3668377）。**14:37 CST 已启动 `I_LEVIR`**（GPU1 空闲 3554 MiB，占用约 2.7 GiB），之后按队列顺序依次 `ALL_LEVIR`、`I_SYSU`、`E_SYSU`、`ALL_SYSU`，最后全部诊断与 summarize。GPU0 仅保留 `B_SYSU` 至其完训（预计 16:05 CST），之后不再使用。

### 5.4 最终执行与结果（2026-12-24 08:52 CST 探查）

- **队列与产出**：`Run6_queue_state.json` 为 `completed`（2026-12-23T18:11:06Z；completed 49 / failed 0 / pending 0 / running 0）；`Run6_main_report.json`（90,106 B，complete=true）含 8 臂全部 `complete`、40 份 `diagnostics_val_{best,last,epoch_010,epoch_030,epoch_059}.json` 齐全。`I_SYSU` 在清理 OOM 遗留输出目录后由监督脚本（supervisor）以 `--reset-failed` 重启队列补跑成功（8584 s），`summarize:main` exit 0。所有 8 臂训练均完成 200/200 轮（日志 `DONE`，exit 0）。
- **最佳 strict-val 指标（SYSU-CD-256 / LEVIR-CD-256，seed 42，200 轮；数值×100）**：

| 数据集 | 臂 | 最佳轮 | Precision | Recall | F1 | IoU | OA | Kappa | Tail20 F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LEVIR-CD-256 | B | 131 | 91.1189 | 90.8046 | 90.9615 | 83.4214 | 99.2427 | 90.5663 | 90.7821 |
| LEVIR-CD-256 | I（ICTPD-v6） | 162 | 91.2506 | 90.5329 | 90.8904 | 83.3019 | 99.2384 | 90.4930 | 90.7036 |
| LEVIR-CD-256 | E（ECSR-v6） | 127 | 91.0993 | 90.6637 | 90.8810 | 83.2861 | 99.2365 | 90.4825 | 90.6321 |
| LEVIR-CD-256 | ALL | 143 | 91.0875 | 90.7036 | 90.8952 | 83.3099 | 99.2374 | 90.4972 | 90.7100 |
| SYSU-CD-256 | B | 8 | 83.1277 | 78.9683 | 80.9946 | 68.0597 | 92.0213 | 75.9496 | 79.5567 |
| SYSU-CD-256 | I（ICTPD-v6） | 24 | 83.9192 | 78.4537 | 81.0945 | 68.2007 | 92.1246 | 76.1280 | 79.1096 |
| SYSU-CD-256 | E（ECSR-v6） | 23 | 84.1871 | 78.3855 | 81.1828 | 68.3258 | 92.1768 | 76.2526 | 79.4415 |
| SYSU-CD-256 | ALL | 27 | 85.0472 | 77.9674 | 81.3536 | 68.5680 | 92.3053 | 76.5175 | 79.4587 |

- **预注册门控（`Run6_main_report.json`）**：
  * `performance`（F1 ≥ B+0.50pp、IoU>0 同向、Tail20 ≥ B−0.30pp）：LEVIR 的 I/E/ALL 全部 fail（F1 Δ −0.0711 / −0.0805 / −0.0663 pp，IoU Δ −0.1196 / −0.1353 / −0.1115 pp）；SYSU 的 I fail（F1 +0.0998 pp、Tail20 −0.4471 pp < −0.30pp）、E fail（F1 +0.1881 pp）、ALL fail（F1 +0.3589 pp）。B 自身作为参考通过。
  * `six_metrics_all_positive`：8 臂中全部非 B 臂均为 false。LEVIR 的 I 仅 Precision +0.1318 pp 为正（其余五项为负），E / ALL 六项均为负；SYSU 的 I/E/ALL 仅 Recall 为负其余五项为正（I：P +0.7915 / R −0.5146 / F1 +0.0998 / IoU +0.1411 / OA +0.1033 / Kappa +0.1783 pp；E：P +1.0594 / R −0.5828 / F1 +0.1881 / IoU +0.2661 / OA +0.1555 / Kappa +0.3030 pp；ALL：P +1.9194 / R −1.0009 / F1 +0.3589 / IoU +0.5084 / OA +0.2840 / Kappa +0.5679 pp）。
  * `module_contribution`：两数据集 `ictpd_pass=true`、`ecsr_pass=true`（报告规则仅要求 combined increment >0：LEVIR ALL−E +0.0142 pp、ALL−I +0.0048 pp；SYSU ALL−E +0.1708 pp、ALL−I +0.2591 pp；LEVIR `single_positive=false`，SYSU true）。
  * report 无 `stop_rule` 字段；所有候选门槛均未通过，**test 未访问**。
- **训练成本（summary 秒总和）**：LEVIR B 17,519 s / I 8,301 s / E 17,991 s / ALL 6,219 s；SYSU B 26,314 s / I 8,557 s / E 8,927 s / ALL 8,815 s；峰值显存 B 1,967 MB / I 2,210 MB / E 2,414 MB / ALL 2,539 MB。
- **回填**：产物已同步本地（138/138 文件）；`docs/experiment_metrics.xlsx` 的 `v1_tier` 由 19 行增至 27 行（新增 8 条 Run6 strict-val 记录，`final test pending`）；`docs/experiments/v1_tier/Run6_main_report.json` 已归档（与 `outputs/v1_tier/Run6_main_report.json` 同一文件）；README/AGENTS 已更新。

## 6. 尚未执行 / 下一步

1. **Run6 结果审阅**：8 臂均未通过预注册 `performance` 门（SYSU 单点为 E +0.1881pp、ALL +0.3589pp，但 I/E/ALL 均 Recall 下降且 LEVIR 全面下降）；`module_contribution` 规则按报告为 pass 但 `single_positive` 在 LEVIR 为 false，不能作为继续依据。是否访问测试、进入新一轮或停止由用户决定；**不要自动访问 test 或启动新训练**。
2. **Run5 module/controls/seeds** 仍待用户审阅批准（Run5 B/P/R 已记录，P/R 未过全部门槛）；Run6 运行已结束，GPU0/GPU1 无本仓库进程。
3. 每次改 `models/`、`tools/`、`train_scripts/` 后复跑本地 `python -m pytest tests -q`（当前 425/427 passed 记录见 §5）与 `tools/smoke_run6.py --device cpu`。

## 7. 证据边界

Run6 八臂训练、40 份诊断与 `Run6_main_report.json` 已完成（2026-12-24 08:52 CST 探查）；所有判定均来自严格验证集（每 epoch 全量 val，按未舍入 F1 选 best，统一 argmax 六项共用同一权重），未访问 test。实现遵循 `docs/temporary/TIER-CD_Run6_双时相证据解耦与结构修复改进方案.md`（sha256 见文首）。Run5 的 B/P/R 结果与现在的 Run6 结果均为单种子 strict-val；最终泛化需冻结后独立测试与跨数据集实验确认。
