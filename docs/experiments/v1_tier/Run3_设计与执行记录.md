# TIER-CD Run3 设计与执行记录（v3：路由专家 + 教师蒸馏）

- 轮次：Run3（`impl_version=3` / `innovation-policy pulse` / `protocol strict` / `tfm_mode=diff_mean`）
- 规格：`docs/已归档的想法和快照/v1_tier/TIER-CD_Run3_DSH.txt`（用户 2026-12-16 指令）
- 计划：`docs/experiments/v1_tier/Run3_plan.json`（仅 `screen` 已批准，controls/seeds/joint/cross/freeze 未批准）
- 审计输入：`docs/experiments/v1_tier/Run2_审计报告.md`（audit2，2026-12-16）
- 硬件约束：**只用物理 GPU1**（`CUDA_VISIBLE_DEVICES=1`，进程内 cuda:0）；GPU0 始终不占用；脚本拒绝 `GPUS != 1`。
- 状态（2026-12-16 15:41）：5 个 screen 臂（B / I3_ARCH / E3_WEIGHT / I3 / E3，SYSU seed42，GPU1）均已完成 200 epoch 训练、best/last 诊断与 screen 报告；**overall_verdict = fail**（ICTPD 与 ECSR 机制门均 fail，性能门也未达 +0.5 pp）。按预注册停止规则，不自动扩展 controls / seeds / joint / cross / freeze（未批准、未执行），未跑 test。本文件随执行进展更新。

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

- **全量 pytest**：`python -m pytest tests -q` → **177 passed**（02:06，50.8s；含 tests/test_innovations_v3.py 32、tests/test_innovations_v3_ecsr.py、tests/test_tools_v3.py 14、既有 v2/v1 测试）。
- `python tools/smoke_run3.py --local`（最终 02:13）→ **18 passed / 0 failed / 1 skipped（bf16 仅 CUDA）/ 19 项**（36.1s）：scripts_bash_n_lf_bom_pycompile（bash -n 12 脚本、LF/no BOM、py_compile smoke_run3.py/queue_gpu1.py 均 OK）、pytest_v3（3 文件 89 passed）、cli_run3_args（11 arms 正例 + 8 负例 + 禁用 flag 拒绝）、plan_gate（screen 5 臂已批；其它 stage 未批）、model_router_zero_init_and_keys（8 extra router keys、fc2 zero、router params=8258、g==0）、main_swap_invariance（B/I3_ARCH diff=0）、empty_mask_finite_backward、soft_coverage_mixed_grid（size8: mixed=20 stable=24 changed=68；size4: mixed=8 stable=8 changed=16；I3/E3 统计有限）、ecsr_structural_stats、teacher_gradient_isolation（I3 teacher→predictor 12 grads / main nonzero 0；E3 teacher→repair 12 / main 0）、raw_gate_ignores_gt、gt_verification_and_coherent_cf、weight_baseline_and_matched_modes、pulse_exit_schedule（0..64 全窗口；ECSR student 10..59）、rng_stream_determinism、strict_load_resume、deploy_consistency（B/E3_WEIGHT 2,894,018；I3_ARCH/I3 2,902,276；logits_diff 0）、deploy_complexity（参数 OK；本地无 fvcore→FLOPs missing 不失败，服务器 GPU1 冒烟补 FLOPs）。
- `bf16_small_batch` 需 CUDA：本地 skipped，服务器 GPU1 冒烟时执行。
- 独立检查：`.tmp/check_v3.py` / `.tmp/check_v3b.py`（零初始化 parity、swap 不变性、教师参数梯度 0、ECSR 教师隔离 enc/proj/ecsr=0/0/283.49、deploy 键与参数 2,902,276）。

## 5. 服务器同步、GPU1 队列与训练状态

- 服务器：`ROOT=/home/yqwang/projects/TIER-CD`，`OUTROOT=/home/yqwang/outputs/TIER-CD`，`CKROOT=/share_datasets/yqwang/checkpoints/TIER-CD`，`DATAROOT=/share_datasets/CD`，conda env `tiercd`。
- 提交与同步：`c6717c4` 已推 GitHub `origin/main`；`python tools/server_sync.py upload models tools tests train_scripts docs README.md` 上传 155/155 文件，远端 `.commit = c6717c44b5b0`；服务器 `chmod +x train_scripts/v1_tier/Run3/*.sh`（13 个条目）。
- **GPU1 队列已启动（2026-12-16 02:14，server PID 1679535）**：`APPROVED=1 GPUS=1 setsid nohup bash train_scripts/v1_tier/Run3/queue_gpu1.sh`，队列目录 `/home/yqwang/outputs/TIER-CD/_queue/Run3/`（`state.json`/`jobs.tsv`/`controller.log`/`controller_stdout.log`/`logs/`），控制器持有共享 GPU1 锁 `~/.cache/tiercd-locks/gpu1.lock`。调度顺序：`run2_diag`(p10，补齐 Run2 screen 诊断并出 `Run2_screen_report.json`) → `run3_smoke`(p20) → `run3_peak`(p30，峰值显存试测) → arms `B,I3_ARCH,E3_WEIGHT,I3,E3` SYSU seed42(p40–p44) → `run3_screen_report`(p100)。当前全部 `pending`。
- 写本文件时 GPU 快照（02:14）：GPU0 30,894/32,607 MiB（bqwang 任务，**未触碰**）；GPU1 27,032/32,607 MiB（lsrep 三进程：PID 441280=8,828 MiB、573726=9,058 MiB、787442=9,112 MiB，利用率 86–100%），GPU1 剩余 5,575 MiB。队列显存门当前要求：reserve=max(4096, 10%×32,607)=4,096 MiB + 新任务需求 ceil(1.25×4,096)=5,120 MiB = **9,216 MiB 空闲**；因此控制器按设计等待 GPU1 释放显存后自动依次启动 smoke/peak/screen，不抢占其他任务、不 OOM、**不落到 GPU0**。峰值试测完成后 `peak_estimates.json` 会按实测 `peak_reserved_mb` 自动更新各臂预计，后续调度据此安排并发（`MAX_JOBS=2`，实际由显存决定）。
- **首轮队列（attempt1，2026-12-16 05:34–05:39）失败记录**：`run2_diag` 因 `diagnose_v2.py:959 torch.load` 在 PyTorch 2.14 默认 `weights_only=True` 无法加载含 numpy 状态的 checkpoint（`UnpackingError: numpy._core.multiarray._reconstruct`），失败产物已隔离至各 run 的 `Run2_artifacts/quarantine/`；`run3_smoke` 因 `models/engine.py:485` 在测试传入 CPU device 时仍调用 `torch.cuda.max_memory_allocated(device)` 报 `ValueError: Expected a cuda device`（GPU pytest 3 失败/86 通过），且 `tools/smoke_run3.py` 的 `check_rng_streams` 在 `device="cuda"` 时 `torch.rand(...)` 未传 `device` 报错（18 通过/1 失败）；随后 `run3_peak` 与 5 个臂被跳过，`run3_screen_report` 输出 incomplete。旧队列目录归档为 `_queue/Run3_attempt1_20261216_0534`。
- **修复（提交 `86beebc`，已推送并上传）**：`models/engine.py` 峰值显存读取增加 `torch.device(device).type == "cuda"` 守卫；`tools/diagnose_v2.py` 改用 `weights_only=False`；`tools/smoke_run3.py` 的 RNG 检查显式传 `device=device`。修复后本地 `tests/test_innovations_v3.py + tests/test_tools_v3.py` 46 passed。
- **服务器手动 GPU1 冒烟（07:03，`GPUS=1 bash train_scripts/v1_tier/Run3/smoke.sh`）**：GPU pytest `tests/test_innovations_v3_ecsr.py tests/test_innovations_v3.py tests/test_tools_v3.py` **89 passed in 12.21s**；`smoke_run3` **19/19 PASSED，0 failed，0 skipped**（含 `bf16_small_batch` 1.3s、`deploy_complexity` B/E3_WEIGHT flops=1.062109184G、I3_ARCH flops=1.066586112G delta=4,476,928、`rng_stream_determinism` 覆盖 cpu+cuda、`deploy_consistency` logits_diff=0）；报告 `/home/yqwang/outputs/TIER-CD/_smoke/v1_tier/Run3_20261215T230323Z/smoke_report.json`。
- **第二轮队列（attempt2，2026-12-16 07:04:11 启动，server PID 699227）**：`APPROVED=1 GPUS=1 setsid nohup bash train_scripts/v1_tier/Run3/queue_gpu1.sh`，持有共享 GPU1 锁。07:04:56 同时启动 `run2_diag`(pid 706628) 与 `run3_smoke`(pid 706629)；07:05:56 `run3_smoke` done（19/19）；07:06:41 `run3_peak`(pid 760008) 启动（此时 GPU1 1,122/32,607 MiB used）。`run2_diag` 日志显示 `Run2_I2_sysu_seed42_strict` 的 `diagnostics_val_last`（epoch199，images=4000，errors=0）valid。后续按计划由控制器自动执行 5 个臂与 screen report。
- **并发端口冲突（07:08–07:10）**：`run2_diag` done（`Run2_screen_report.json` emitted，verdict=fail）与 `run3_peak` done（实测 peak_reserved_mb：B 2082 / I3_ARCH 2128 / E3_WEIGHT 2118 / I3 2392 / E3 2412）。07:08:26 控制器同时启动 B 与 I3_ARCH，但 `Run3/train_one.sh` 的 `PORT` 默认 29731，两个 torchrun 并发绑定同一端口：B `DistNetworkError: EADDRINUSE port 29731`（attempt1 failed），随后 E3_WEIGHT 也因同因失败；I3_ARCH 正常训练。**修复（提交 `a5098f5`，已推并上传）**：`tools/queue_gpu1.py` 为每次启动的 queued worker 绑定一个 `free_local_port()`（`127.0.0.1:0` 临时探测）并写入 `env["PORT"]`；`train_one.sh` 已读取 `PORT` 变量，无需改动。旧控制器（pid 699227）在 SIGTERM 后等待运行中任务未退出，`kill -9` 后于 07:11:13 用新代码重启（server PID 806375），reattach 正在训练的 I3_ARCH（pid 777713）；07:11:58 B 以 attempt 2 启动（pid 814144）；E3_WEIGHT 待并发槽位释放后自动启动。GPU1 07:12:37 快照：5,715/32,607 MiB used，26,397 free，99% util。
- 服务器 GPU1 冒烟/峰值/screen 实跑结果：`outputs/_smoke/v1_tier/Run3_*/smoke_report.json`、`peak_probe.json`、`docs/experiments/v1_tier/Run3_screen_report.json`。
- **validate_run NameError 修复（15:24–15:25，提交 `d603bb6`，已推并上传 `.commit d603bb634073`）**：5 臂训练完成后 `queue_gpu1.py` 的 `worker_arm` 在 `summarize_v3_val.validate_run` 抛 `NameError: name 'modes' is not defined`（`tools/summarize_v3_val.py:951 cfg.get("router_mode", modes.get("router", "off"))`，该函数内无 `modes`）。改为 `cfg.get("router_mode", (ARM_MODES.get(arm) or {}).get("router", "off"))`；本地 `pytest tests/test_tools_v3.py -q` 14 passed、`py_compile` OK。已上传修复版工具。
- **队列恢复（15:34–15:41）**：将 `state.json` 中 5 个 arm 与 `run3_screen_report` 的 failed 状态重置为 pending（attempts 0，备份 `state.json.bak_20261216_1533*`）后以 `APPROVED=1 GPUS=1 setsid nohup bash train_scripts/v1_tier/Run3/queue_gpu1.sh` 重启控制器（`controller2.log`）。各 arm 因 200 epoch 已训完（`validate_run status=complete`、best/last ckpt 存在）自动跳过训练，仅补跑 best/last 诊断与校验：B 15:35:53 done、I3_ARCH 15:35:53 done、E3_WEIGHT 15:37:38 done、I3 15:37:38 done、E3 15:39:24 done；`run3_screen_report` 15:41:09 done，控制器 `all tasks done`。结果：`docs/experiments/v1_tier/Run3_screen_report.json`（54,607 bytes，15:40:09），各 run 目录 `diagnostics_val_best.json`/`diagnostics_val_last.json` valid。GPU1 全程未触碰 GPU0。
- Run3 训练/诊断/冻结/测试结果：见 `Run3_screen_report.json` 与各 run 的 `summary.json`/`diagnostics_val_*.json`/`config.json`/`complexity.json`/`innovation_stats.jsonl`（E3_WEIGHT/I3/E3 另有 `grad_diag.jsonl`）。**未生成 Run3_freeze.json，未跑 test**（freeze 阶段未批准）。各 run warnings 仅有 `summary.encoder_weights_sha256 missing`（信息性）。

## 6. 运行索引（待填）

| 臂 | run name | 状态 | Best Val F1 (epoch) | IoU | Tail20 | Drop | ΔF1 vs B (pp) | 参数/FLOPs | 判读 |
|---|---|---|---|---|---|---|---|---|---|
| B | Run3_B_sysu_seed42_strict | complete | 0.8127 (12) | 0.6845 | 0.7957 | 0.0170 | 0 | 2.8940M / 1.0621G | 本轮代码基线；无 Δ |
| I3_ARCH | Run3_I3_ARCH_sysu_seed42_strict | complete | 0.8170 (16) | 0.6907 | 0.7967 | 0.0203 | +0.436 | 2.9023M / 1.0666G | 路由专家架构对照；性能门 fail（+0.436 < +0.5 pp） |
| E3_WEIGHT | Run3_E3_WEIGHT_sysu_seed42_strict | complete | 0.8131 (17) | 0.6850 | 0.7928 | 0.0203 | +0.037 | 2.8940M / 1.0621G | 纯加权基线（无教师参数）；性能门 fail（+0.037 < +0.5 pp） |
| I3 | Run3_I3_sysu_seed42_strict | complete | 0.8148 (12) | 0.6875 | 0.7945 | 0.0203 | +0.211 | 2.9023M / 1.0666G | 性能门 fail（+0.211 < +0.5）；相对 I3_ARCH −0.225 pp < +0.2；ICTPD 机制门 **pass**（best raw_excess_auroc 0.7549、coverage 0.6877、change_weight_fraction 0.6525；last 0.7663/0.6697/0.6382） |
| E3 | Run3_E3_sysu_seed42_strict | complete | 0.8140 (7) | 0.6864 | 0.8007 | 0.0133 | +0.136 | 2.8940M / 1.0621G | 性能门 fail（+0.136 < +0.5）；相对 E3_WEIGHT +0.099 pp < +0.2；ECSR 机制门 **fail**（best raw_precision 0.3477<0.90、net_gain −133,766≤0、fg_damage 0.01277>0.005、bg_damage 0.01977>0.005、coverage 0.4571；last precision 0.4109、net_gain −79,930、fg 0.03126、bg 0.01390、coverage 0.5197） |

**Screen 判定（15:40，`Run3_screen_report.json`）**：`overall_verdict=fail`，`verdict_reasons=["both screen mechanism gates failed"]`；`stage_gates={"ictpd": false, "ecsr": false}`；prerequisites passed（valid）；`candidate_next_stage={"controls": {"approved": false, "runs": [], "evidence": []}}`。E3_WEIGHT 的 ECSR 机制门记录为 fail（全 0：v3_weight 不产生编辑，属工具口径上的"适用但零覆盖"，非算法异常）。所有臂 Tail20 相对 B 波动 ≤ +0.50 pp、drop 均未超阈值（`unstable_drop=false`）。测试集未被任何 Run3 进程读取。

## 7. 决策日志

1. 路由专家为架构增量（零初始化残差，epoch 0 等价基线；共享键逐元素相等、swap 不变性 diff=0）→ 只做架构对照 I3_ARCH。
2. 教师输出不进主线梯度：ICTPD v3 aug 视图 `no_grad` 且教师误差 detach；ECSR v3 教师仅作 CF 选择，`v3_weight` 不建教师参数；`check_v3b` 验证 teacher_params_grad=0、ecsr teacher isolation enc/proj/ecsr=0/0/283.49。
3. v3 模式与 legacy/v2 通过 `--innovation-policy`/`--impl-version`/`--router-mode` 显式隔离；strict resume 追加 `impl_version/router_mode/git_commit` 不兼容即拒绝。
4. `diagnose_v3.py` 只允许 `--split val`（教师只在 val 子集上出诊断；spec 明确禁止 train/test 诊断），旧 `--split train` 不收。
5. smoke 发现的 ictpd_v3 诊断 series 别名缺口（`y_soft`）已在 `_DIAG_UNDERSCORE_ALIASES` 补上，diagnose_v3 侧同时保留 slash→underscore 归一化以兼容。
6. 首轮 screen 仅 5 臂 SYSU seed42（B/I3_ARCH/E3_WEIGHT/I3/E3），不自动扩展 controls/seeds/joint/cross/freeze；GPU0 禁止使用。
7. 服务器首轮队列失败均为环境相关 bug（CPU 设备上调用 CUDA 显存 API、torch 2.14 `torch.load` `weights_only` 默认值、CUDA generator 未传 device），与算法无关；修复以独立提交 `86beebc` 记录，已上传 `.commit 86beebc90e7f`，在 GPU1 重新冒烟 19/19 通过后用全新 queue 目录重启，避免旧 `failed/skipped` 状态阻止重试。
8. `run3_smoke` 的 `pytest_v3` 自身在 CPU-only 子进程运行（`smoke_run3.py` 内 89 passed），而 `smoke.sh` 先跑 GPU-visible pytest；本次修复后两者均为 89 passed。
9. 并发臂共用一个默认 torchrun master port 是队列级缺陷（单卡跑多臂时必然偶发 EADDRINUSE），在 queue 控制器逐 worker 分配空闲端口修复（`a5098f5`）；旧控制器对 SIGTERM 的 drain 行为不适用于此场景，采用 `kill -9` 后 reattach 运行中 worker、failed 臂按 retry 策略重新启动，未丢失 I3_ARCH 进度。
10. 第二轮队列在 15:19–15:20 结束后暴露 `summarize_v3_val.py:951` 的 `modes` 未定义 NameError（训练结束后校验阶段才触发，首轮无输出目录时 validate 提前返回未暴露）；修复 `d603bb6` 后通过重置 failed 任务状态恢复队列。5 臂训练日志/checkpoint 完整（B 07:14–10:01、I3_ARCH 至 10:02、E3_WEIGHT 至 12:47、I3 至 13:22、E3 至 15:13；均为 200 epoch），补跑 diagnostics 与 report 后全部 done。
11. **预注册门判定（15:40）**：性能门全部未过（I3 +0.211 pp、E3 +0.136 pp，阈值 +0.50 pp；I3 vs I3_ARCH −0.225 pp、E3 vs E3_WEIGHT +0.099 pp，阈值 +0.20 pp）；机制门 I3 **pass**（GT 校验原型教师路由证据有效）、E3 **fail**（raw gate 接受精度 0.35–0.41，远低于 0.90，且编辑净收益为负、fg/bg 均有损伤）；总体 verdict=fail。按预注册**停止**：不批准/不执行 controls、seeds、joint、cross、freeze、test；不启用 GPU0。
12. 队列 peak 实测（`peak_probe.json`）：B 2082 / I3_ARCH 2128 / E3_WEIGHT 2118 / I3 2392 / E3 2412 MiB（reserved）；训练完成 summary 的 `peak_reserved_mb` 为 2136/2158/2256/2464/2536 MiB，与峰值探针同量级，GPU1 并发安全。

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
