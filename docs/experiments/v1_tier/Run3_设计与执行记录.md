# TIER-CD Run3 设计与执行记录（v3：路由专家 + 教师蒸馏）

- 轮次：Run3（`impl_version=3` / `innovation-policy pulse` / `protocol strict` / `tfm_mode=diff_mean`）
- 规格：`docs/temporary/TIER-CD_Run3_DSH.txt`（用户 2026-12-16 指令）
- 计划：`docs/experiments/v1_tier/Run3_plan.json`（仅 `screen` 已批准，controls/seeds/joint/cross/freeze 未批准）
- 审计输入：`docs/experiments/v1_tier/Run2_审计报告.md`（audit2，2026-12-16）
- 硬件约束：**只用物理 GPU1**（`CUDA_VISIBLE_DEVICES=1`，进程内 cuda:0）；GPU0 始终不占用；脚本拒绝 `GPUS != 1`。
- 状态（2026-12-16 02:00）：本地实现与 CPU 测试完成；服务器同步/GPU1 队列等待中（GPU1 被同组 lsrep 进程占用约 27 GB）。本文件随执行进展更新。

## 1. 问题与假设

Run2（ICTPD v2 原型预测 + ECSR v2 证据监督）在 SYSU seed42 上未过性能门，且诊断显示机制证据流存在泄漏/冗余路径。Run3 重构两条辅助通路为“教师只做监督信号、不进入主线梯度”的结构：

| 臂 | router | ICTPD | ECSR | 目的 |
|---|---|---|---|---|
| B | off | off | off | 本轮代码基线（单独重训以隔离训练代码变化） |
| I3_ARCH | v3 | off | off | 路由专家架构增量（零初始化、无辅助 loss） |
| E3_WEIGHT | v3 | off | v3_weight | 纯 ECSR 加权结构基线（无教师） |
| I3 | v3 | v3_full | off | ICTPD v3：GT 校验原型教师 + 特征路由 |
| E3 | v3 | off | v3_full | ECSR v3：教师 CF 选择 + 学生加权 |
| （后续）I3_NOPRED / I3_NOINTERV / I3_MATCH / E3_NOCF / E3_MATCH / IE3 | v3 | 见脚本 | 见脚本 | 通过门后经 plan 另行批准 |

## 2. 事前门槛（预注册，不允许事后修改）

- **性能门**（对相应对照）：Best Val F1 Δ ≥ +0.50 pp 且 Tail20 不下降 > 0.50 pp 才允许扩展后续阶段；Best Val F1 Δ ≥ +1.00 pp 且 Tail20 不下降 > 1.00 pp 才允许跨数据集扩展。
- **机制门**（诊断必须显示机制生效）：I3 需展示路由证据饱和度上升/教师误差下降且预测器梯度落在预期通路；E3 需展示学生选择覆盖率、raw gate 精度与 coherent CF 编辑正确率非退化；所有臂需 Tail20 无显著退化。
- **严格协议**：best checkpoint 只按 val 选择；test 仅在 Plan 批准、manifest 冻结后跑一次；任何诊断只用 val；所有比较同 seed、同划分、同 schedule、同 commit。
- **pulse 调度**（train.py `--innovation-policy pulse`）：epoch 0–4 无创新；5–9 权重爬升 0.2→1.0（有 0.05 下限）；ECSR 学生从 epoch 10 起；30 起线性衰减；60 起创新权重为 0（之后不再激活，指标标注教师已退出）。
- **教师隔离**：教师分支的输入/目标 detach；模型主梯度不得流经教师参数；ICTPD v3 的 aug 视图无梯度。
- **部署**：router v3 保留在部署图（参数 +8,258，理论 MACs +4,476,928）；ICTPD/ECSR 全部为训练辅助，部署参数 2,894,018（off/权重基线）或 2,902,276（router 开）；FLOPs 在 [1.002, 1.010]×1.062109184 G 区间校验。

## 3. 实现摘要

- 模型：`models/model.py` 新增 `router_mode='off'|'v3'`、`ROUTER_STAGES=(1,2)`、`EvidenceRouter`（FC1 96→64→48→1、FC2 160→64→48→1，零初始化，残差注入 TFM diff 通道）；ICTPD v3 / ECSR v3 辅助模块为 `AUX_PREFIXES` 训练期模块，部署时剥离。
- 创新模块：
  - `models/innovations/ictpd_v3.py`（ICTPD v3 全重写版，含 `SCALAR_KEYS/STAT_NAMES/GATE_*`、`forward`、`diagnose_batch`、`_diagnose_scale`、slash/underscore 别名归一化；`i3_*` 统计口径：route/partition/teacher/self_kl/cross_kl/w_mean/eff_w_stable/eff_w_changed/g_mean/g_abs_mean/route_sat、stable_n/changed_n/valid_n，及 per-stage `i3_{stage}_*`）。
  - `models/innovations/ecsr_v3.py`（`ECSRV3(ECSR)`；模式 `v3_full/v3_weight/v3_match/v3_nocf`；raw gate 只看预测与特征不看 GT；GT 核验后选择；coherent CF；`v3_weight` 不建教师参数；`e3_*` 统计与 `diagnose_batch`）。
  - `models/innovations/__init__.py` 导出两个 v3 模块。
- 工程改动：`models/build.py`（`router_mode` 进入 config / deploy）、`models/engine.py`（v3 教师 loss 走 `teacher_losses`、梯度诊断、pulse 调度、save/load RNG、诊断 epoch 保存）、`models/train.py`（`--impl-version 3 --router-mode off|v3 --ictpd-mode v3_* --ecsr-mode v3_*`、`--save-diagnostic-epochs 10,30,59`、strict resume 校验 `impl_version/router_mode/git_commit`、router 参数的复杂度校验、CSV 新增 v3 字段）、`models/test.py`（v3 校验/部署一致性）、`models/complexity.py`（v3 分支）。
- 工具：`tools/summarize_v3_val.py`（stage 汇总/`--check-run`/`--emit-stage`，只读 val 决策）、`tools/build_v3_freeze.py`（`--check-entry/--check-test`，冻结 manifest 校验部署参数/FLOPs/bank 复用/gates）、`tools/diagnose_v3.py`（val-only，`--split` 仅 val；固定子集 hash 选择 256 对；epoch 10/30/59 周期诊断与 epoch59 全量诊断；输出 series/scalars；绝不写回训练流）、`tools/collect_metrics.py`（Run3 round/protocol 识别，先 dry-run）、`tools/diagnose_v2.py`（补齐校验，不回写 v2 旧诊断数据）。
- 脚本：`train_scripts/v1_tier/Run3/`（`common.sh` arm 映射/物理 GPU1 校验/锁与 plan 门；`prepare_bank.sh` 复用 Run2 SYSU bank 并严格校验 sha `fbe9987c…`；`smoke.sh`；`train_one.sh`；`diagnose_one.sh`；`train_screen.sh` 顺序 B→I3_ARCH→E3_WEIGHT→I3→E3；`queue_gpu1.sh`/`tools/queue_gpu1.py` GPU1 单卡显存与队列控制器；`train_confirm.sh`/`train_all.sh` 条件门；`freeze.sh`；`test_one.sh`/`test_all.sh` 只测 Run3 冻结清单；`README.md`）。
- 记录/计划：`docs/experiments/v1_tier/Run3_plan.json`、本文件。

## 4. 本地验证证据（2026-12-16 01:54，CPU-only）

- `python tools/smoke_run3.py --local`：17 passed / 1 failed / 1 skipped（剩余失败仅为缺少 `tools/queue_gpu1.py`，由 scripts3 交付后复跑）；测试项：`pytest_v3` 62 passed（tests/test_innovations_v3.py + tests/test_innovations_v3_ecsr.py）、cli_run3_args（11 arms 正例 + 8 负例 + 禁用 flag 拒绝）、plan_gate、router 零初始化/键、swap 不变性（B/I3_ARCH diff=0）、空 mask 有限梯度、soft coverage 混合格（I3/E3 统计）、ECSR 结构统计、教师梯度隔离、raw gate 不看 GT、GT 核验 + coherent CF、weight 基线与 matched 模式不变量、pulse 退出调度（0–64 全窗口）、RNG 随机流确定性、strict load/resume（模型/优化器/epoch/best_f1/RNG 精确）、部署一致性（B/E3_WEIGHT 2,894,018；I3_ARCH/I3 2,902,276；logits 差 0；router 8,258 参数 + 4,476,928 MACs）、部署复杂度（参数通过；本地无 fvcore 故 FLOPs skipped）。
- `bf16_small_batch` 需 CUDA：本地 skipped，服务器 GPU1 冒烟时执行。
- 独立检查：`.tmp/check_v3.py` / `.tmp/check_v3b.py`（零初始化 parity、swap 不变性、教师参数梯度 0、ECSR 教师隔离 enc/proj/ecsr=0/0/283.49、deploy 键与参数 2,902,276）。

## 5. 服务器同步、GPU1 队列与训练状态

- 服务器：`ROOT=/home/yqwang/projects/TIER-CD`，`OUTROOT=/home/yqwang/outputs/TIER-CD`，`CKROOT=/share_datasets/yqwang/checkpoints/TIER-CD`，`DATAROOT=/share_datasets/CD`，conda env `tiercd`。
- 写本文件时 GPU 快照（01:44）：GPU0 30,894/1,210 MiB（禁用）；GPU1 27,032/5,080 MiB（lsrep 三进程约 8.8–9.1 GB 占用）→ 队列控制器等待 GPU1 空闲后执行 smoke 峰值与 screen。
- Run3 训练/诊断/冻结/测试结果（待填）：见 `Run3_screen_report.json`、`Run3_freeze.json` 与各 run 的 `summary.json`/`diagnostics_val_*.json`。

## 6. 运行索引（待填）

| 臂 | run name | 状态 | Best Val F1 | Best Epoch | Tail20 | Drop | 判读 |
|---|---|---|---|---|---|---|---|
| B | Run3_B_sysu_seed42_strict | 待启动 | | | | | |
| I3_ARCH | Run3_I3_ARCH_sysu_seed42_strict | 待启动 | | | | | |
| E3_WEIGHT | Run3_E3_WEIGHT_sysu_seed42_strict | 待启动 | | | | | |
| I3 | Run3_I3_sysu_seed42_strict | 待启动 | | | | | |
| E3 | Run3_E3_sysu_seed42_strict | 待启动 | | | | | |

## 7. 决策日志

1. 路由专家为架构增量（零初始化残差，epoch 0 等价基线；共享键逐元素相等、swap 不变性 diff=0）→ 只做架构对照 I3_ARCH。
2. 教师输出不进主线梯度：ICTPD v3 aug 视图 `no_grad` 且教师误差 detach；ECSR v3 教师仅作 CF 选择，`v3_weight` 不建教师参数；`check_v3b` 验证 teacher_params_grad=0、ecsr teacher isolation enc/proj/ecsr=0/0/283.49。
3. v3 模式与 legacy/v2 通过 `--innovation-policy`/`--impl-version`/`--router-mode` 显式隔离；strict resume 追加 `impl_version/router_mode/git_commit` 不兼容即拒绝。
4. `diagnose_v3.py` 只允许 `--split val`（教师只在 val 子集上出诊断；spec 明确禁止 train/test 诊断），旧 `--split train` 不收。
5. smoke 发现的 ictpd_v3 诊断 series 别名缺口（`y_soft`）已在 `_DIAG_UNDERSCORE_ALIASES` 补上，diagnose_v3 侧同时保留 slash→underscore 归一化以兼容。
6. 首轮 screen 仅 5 臂 SYSU seed42（B/I3_ARCH/E3_WEIGHT/I3/E3），不自动扩展 controls/seeds/joint/cross/freeze；GPU0 禁止使用。

## 8. 风险与注意

- **GPU1 共享**：lsrep 进程动态占用显存，队列控制器按显存阈值/锁串行或按可用量并发，绝不落到 GPU0；`CUDA_VISIBLE_DEVICES=1` 由脚本强制。
- **诊断 epoch 保存**：train.py 需在 10/30/59 保存 `diagnostic_epoch_{epoch:03d}.pth` 并计入 manifest 校验；best/last 之外不落全量 checkpoint。
- **v1_tier freeze 复用**：`build_v3_freeze.py` 的部署参数/FLOPs/bank/gates 校验依赖 v1 冻结脚本接口，导入 `summarize_v3_val as sv`。
- **服务器无 .git**：只通过 `tools/server_sync.py` 同步并写 `.commit` 文件。
- **旧数据隔离**：Run3 指标不混入历史 test-as-val；collect_metrics 只先 dry-run。

## 9. 复现命令（本地 / 服务器）

```bash
# 本地 CPU 全量测试
python -m pytest tests -q
python tools/smoke_run3.py --local

# 服务器（GPU1，经 queue）
bash train_scripts/v1_tier/Run3/prepare_bank.sh SYSU
APPROVED=1 bash train_scripts/v1_tier/Run3/train_screen.sh
# 诊断
bash train_scripts/v1_tier/Run3/diagnose_one.sh SYSU 42 I3 best SYSU-CD-256
# 冻结/测试（需后续明确批准）
bash train_scripts/v1_tier/Run3/freeze.sh screen
bash train_scripts/v1_tier/Run3/test_all.sh
```
