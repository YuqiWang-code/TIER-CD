# TIER-CD v1_tier Run2 设计与执行记录

- 依据：`docs/temporary/TIER-CD_v1_tier_Run2_Audit_and_Iteration.md`（审计快照 `12e6824f2c44af09ad940c52139c8daeaec06857`，main）
- Run1 审计/诊断基线：`docs/experiments/v1_tier/Run1_设计与执行记录.md`、`outputs/v1_tier/Run1_{B,I,E}_sysu_seed42_strict/`
- 运行环境：服务器 `/home/yqwang/projects/TIER-CD`，conda env `tiercd`（Python 3.10.21 / torch 2.14.0+cu132），数据集 `/share_datasets/CD`，输出 `/home/yqwang/outputs/TIER-CD`，权重 `/share_datasets/yqwang/checkpoints/TIER-CD`。
- 本轮约束：**所有人/机制训练只使用 GPU 卡 0**（GPU1 被 CASA-CD 占用）；不访问 test 直到 freeze 批准；不覆盖 Run1/baseline 结果。

## 1. 事前假设与预注册门（来自审计规范，未按结果调整）

### 1.1 机制改造摘要

| 机制 | Run1 证据 | Run2 假设/改造 |
|---|---|---|
| ICTPD | 预测器误差平台、可靠性≈0.95~0.96、固定权重建模后创新项占 main 约 24%；缺 raw AUROC/干预证据 | v2：同帧语义预测 + 相对条件惊异度 `excess = cross_err - self_err`（clean/aug 同 eval BN 校准），GT+可靠 gate 后约束主路径 c/z 差异与 main logit margin，增加 no_pred/no_interv/match 消融；`--ictpd-mode v2_*` |
| ECSR | 教师修复 96.8% 候选但损害 6.5× 修复，净约 -5702 万像素；取舍无选择性 | v2：梯度分离的 teacher（只看 detach 特征，warmup 后学生才开始），代价敏感 keep（含 hard keep）、coherent 反事实、不看 GT 的接受 gate（q_add/q_keep 阈值）与学生稀疏 BCE；`--ecsr-mode v2_*` |
| 通用 | ramp=0 仍跑辅助 forward/grad、统一 clip 混入辅助梯度、固定权重后期相对偏大 | `--innovation-policy pulse`：I 5→9 ramp、30→60 衰减归零，E 学生 10→14 ramp、30→60 衰减；辅助优化器组与独立梯度裁剪；不做辅助 forward 当 `innovation_active=False`；显式 hash 随机流；bank/provenance 严格校验 |

### 1.2 通过线（阶段 A，SYSU seed42，strict val）

- 性能：`Best Val F1 Δ ≥ +0.5 pp`，`IoU` 同向提升，`ΔTail20 ≥ -0.3 pp`；另记录 `drop = Best − Tail20`，与 B 的 drop 差 >0.5 pp 标为不稳定并检查曲线。
- 机制门（ICTPD）：全量 val 上 changed raw excess AUROC ≥ .60、changed gate coverage ≥ 1%（每尺度累计；连续 5 轮低于 1% 预警并停止扩展）；full 需优于 matched 与 no_interv。
- 机制门（ECSR）：固定 val best/last 离线 teacher（不参与部署指标），`accepted_precision ≥ .90`、`net_gain > 0`、正确 FG/BG damage 均 ≤0.5%、结构覆盖 ≥5%；gate 全拒绝不算成功。
- 只有性能+机制均通过才批准阶段 B（对照/消融：I1P、I2_MATCH、I2_NOINTERV、E1P、E2_MATCH、E2_NOCF）；单机制通过只推进该机制；均失败则停止 IE2 与跨数据集，不新增模块。
- 阶段 C（多种子 43/44、joint、跨数据集）仅在相应门通过后，由人工审核 val 报告并填 plan 后执行。

### 1.3 预注册运行矩阵

| 阶段 | 运行 | 用途 |
|---|---|---|
| Screen（已预注册） | `Run2_B_sysu_seed42_strict`、`Run2_I2_sysu_seed42_strict`、`Run2_E2_sysu_seed42_strict` | Run2 同版本 C1 对照、ICTPD v2、ECSR v2 |
| Controls | I1P/E1P（旧 full 同 pulse 日程）、I2_MATCH、I2_NOINTERV、E2_MATCH、E2_NOCF；可选 I2_NOPRED、E2_WEIGHT | 仅在对应机制通过 A 后 |
| Seeds/Joint | 通过机制 seed 43/44；两机制都通过才 joint IE2 | 人工批准 plan 后 |
| Cross | LEVIR/WHU/CDD 相应臂 | 仅在 SYSU+种子门后 |
| Freeze/Test | 通过门且计划批准后 `freeze.sh` → `test_all.sh`；test 每个冻结 checkpoint 仅跑一次 | 不用于选模 |

## 2. 实现变更（相对审计快照 12e6824）

### 2.1 新增/修改代码

- 新增 `models/innovations/ictpd_v2.py`（`PredictScaleV2`、`ICTPDV2`、`pair_errors`、`covered_mean`、`evidence_gates`、`needs_bank`；v2_full/no_pred/no_interv/match；每尺度与平均 stats 键 `i2_*`）。
- 新增 `models/innovations/ecsr_v2.py`（`ECSRV2`、梯度分离 teacher、代价敏感 keep/hard keep、coherent CF、接受 gate、稀疏学生监督；v2_full/no_cf/weight/match；stats 含 gate 接受/修复/损害计数与率）。
- `models/innovations/common.py`：新增 `pulse_schedule`、显式 hash 随机流（`STREAM_NAMES`：`train/main`、`train/ictpd_view`、`train/ictpd_gate`、`train/ecsr_cf`、`train/ecsr_gate`、`train/cutmix`；`stream_generator`）、`InnovationStats`（浮点均值+计数求和，zero-denominator 保留 0 但 CSV 显示空）；保留旧接口。
- `models/backbones/mobilenetv2.py`：新增 `forward_until(x, stage=3)`/`forward_stem_to_stage` 只跑 `TAPS[:stage]`（不改变原 `forward`）。
- `models/model.py`：扩展 v2 mode 枚举；`forward(t1,t2,mask=None,innovation_active=True,student_active=True,aux_generator=None)`；inactive 时完全跳过创新 forward；v2 干预分支用 `freeze_bn_stats(encoder,proj)` 保证 clean/aug 同 eval BN；返回 `{"innovation_losses":…, "innovation_stats":…, "teacher_loss":…}`；`deploy_state_dict` 剥离前缀含 aux2/aux3/ictpd./ecsr.；新增 `match_generator(model, sample)` 保证三臂数据顺序一致。
- `models/engine.py`：pulse 日程生效权重、辅助 optimizer group（main/aux 独立 lr 与 clip，记录 main/aux grad norm）、`innovation_active`/`student_active` 标志、每 50 步日志、显存峰值/耗时统计；checkpoint 保存/恢复 RNG 状态（含 DataLoader generator）并改为 `weights_only=False` 读取；`restore_rng` 对 CUDA 设备加载的字节张量做 CPU 转换。
- `models/train.py`：新 CLI/校验（`validate_v1` 强制 strict、diff_mean、batch16、epoch200、world1、policy pulse 兼容；`--innovation-policy`、`--innovation-decay-start`、`--innovation-end`、`--ecsr-student-start`）；`core_config` 扩展不可变键（含 impl_version、bank sha、schedule、weights、split fingerprints、git commit 等）；`resolve_resume` 先检查再建目录、auto 校验 last+config+csv、none 拒绝已有输出；`load_ictpd_bank` 严格校验 meta（dataset/split/k/temperature/algorithm_version/seed/train_list_sha256/encoder_weights_sha256/tensor shape/finite）+ bank sha；`summary.json` 增 `seed`、`best_checkpoint_sha256`、`epochs_planned`；完整参数/FLOPs/统计输出。
- `models/build.py`、`models/test.py`：v2 mode 解析；`load_model/load_deploy_model` strict；`test.py` 验证 dataset canonical/version/run/mode、strict 只用 best、`--verify-deploy` 用真实 val 样本比较完整与部署模型输出；结果 JSON 带 checkpoint sha256、version、run、protocol 等字段。
- `tools/build_ictpd_bank.py`：bank 元数据 provenance（`ictpd-bank-v1`、seed 2026、temperature 0.1、train_list_sha256 等）；已有资产不一致拒绝覆盖（需 --force）。
- 新增工具：`tools/diagnose_v2.py`（val-only 全量 ICTPD/ECSR 机制诊断，输出 JSON+PNG；含 raw AUROC、coverage、prototype usage/entropy、光度强度 0/.5/1、feature ablation、zero z/c 干预、accepted precision/net gain/damage、CF 一致性）、`tools/summarize_v2_val.py`（按 plan 汇总/校验 stage 报告、emit-stage TSV）、`tools/build_v2_freeze.py`（冻结 manifest/entry/test 校验）、`tools/smoke_run2.py`（8 项启动前检查）。
- 新增 `train_scripts/v1_tier/Run2/` 十二个脚本：`common.sh`（单 GPU 锁定、arm_modes、canonical_ds、bank_path、run_name）、`prepare_bank.sh`（复用并校验 bank，不 --force 覆盖）、`train_one.sh`（严格参数、RESUME none/auto、bank sha 传入、预注册 screen 检查）、`smoke.sh`、`train_screen.sh`、`train_confirm.sh`、`train_all.sh`、`diagnose_one.sh`、`freeze.sh`、`test_one.sh`、`test_all.sh`、`README.md`。
- `docs/experiments/v1_tier/Run2_plan.json`：预注册阶段、arms、datasets、seeds、gates；screen 已按规范设为 `approved: true`（预注册，非自行追加）。

### 2.2 验证与已修问题

- 本地：`python -m pytest tests -q` → 87 passed（`tests/test_innovations_v2.py` 32、engine smoke 5、integration 8、旧 ictpd 17、ecsr 25）；`python tools/smoke_run2.py --device cpu` 本地项目（real_data/scripts 按环境跳过）。
- 服务器：首次 smoke（13:55）4/8 失败并逐项修复：
  1. tiercd 环境缺 `pytest` → 服务器安装 pytest（不进入仓库）；
  2. `pulse_schedule_and_gating` 中合成输入在 CPU 而模型在 CUDA → 输入 `.to(dev)`；
  3. `resume_and_checkpoint` 中 `torch.load(map_location=cuda)` 把 RNG ByteTensor 移到 CUDA，导致 `RNG state must be a torch.ByteTensor` → `restore_rng` 统一 `.cpu()` 转换；
  4. 同检查中 128×128 输入同样需 `.to(dev)`。
- 最终服务器 smoke（2026-12-15 13:58:50，GPU0）：**8/8 passed**（syntax_modes_cli、old_weights、ecsr_synthetic、ictpd_synthetic、pulse_schedule_and_gating、real_data_bf16、resume_and_checkpoint、scripts）。报告：`outputs/_smoke/v1_tier/Run2_20261215_135850/smoke_report.json`（服务器 `_smoke/v1_tier/Run2_20261215_135850/`）。
- 其它修复/记录：`torch.load(weights_only=False)` 适配（`models/build.py`、`models/engine.py`、`models/train.py`、`tools/smoke_run2.py`）；`summary.json` 字段补齐；`smoke_run2` 的 resume 校验同时比较 torch RNG 状态；所有脚本在服务器 `bash -n` 通过。
- 提交：`99c38e4`（Run1 v1.0 快照 + Run2 实现与工具脚本）、`5616bf1`、`42274d`、`d27bdc4`（smoke 修复，最终 main HEAD 见仓库）；均已 push 并同步服务器。

## 3. 阶段 0：Run1 val 诊断（不重训）

使用 `tools/diagnose_v1.py` 对 Run1 三臂（原始 commit 权重，只读 val，不访问 test）生成 `diagnostics_val_{best,last}.json`，保存至 `outputs/v1_tier/Run1_{B,I,E}_sysu_seed42_strict/`。

| Run | best ep / Val F1 | last ep / Val F1 | 关键诊断摘录 |
|---|---|---|---|
| Run1_B_sysu_seed42_strict | 6 / 0.8141 | 199 / 0.7955 | — |
| Run1_I_sysu_seed42_strict | 12 / 0.8175 | 199 / 0.7772 | stage0 raw stable e=0.8109 / changed=1.3464；stage1 0.5642 / 1.0991（诊断 JSON 为准） |
| Run1_E_sysu_seed42_strict | 24 / 0.8148 | 199 / 0.7940 | repair_rate≈0.956 / damage_rate≈0.110 |

（详细数值与 AUROC/coverage 见各 Run 目录下 diagnostics JSON 与 `tools/diagnose_v1.py` 输出。）

## 4. 阶段 A：Screen 训练执行记录（SYSU seed42，GPU0）

- 启动时间：2026-12-15 13:59:37（服务器）；PID 1859846；日志 `/tmp/v1_run2_screen.log`；GPU0 空闲（166 MiB）后启动，GPU1 由 CASA 占用未触碰。
- 命令：`APPROVED=1 GPUS=0 bash train_scripts/v1_tier/Run2/train_screen.sh`（setsid nohup）。
- 流程：prepare_bank.sh 校验并复用 bank（sha256 `fbe9987cea3f0b8090d93ac1535f98e68e64e19afc9d7dcb6a425ba94b8ec44c`，SYSU-CD-256，k=16，bank2/bank3 各 16×32 / 16×96，train_list_sha256 `3fd039fa…`）→ `B → I2 → E2`（每条 200 epoch，单卡 batch16，pulse policy，随即有 `diagnose_one.sh` best/last）→ `summarize_v2_val.py --stage screen` 输出 `Run2_screen_report.json`。
- 2026-12-15 14:45 用户指示：“gpu卡0还有很多显存，I2 和 E2能并行跑上去。” 因此 screen 由串行改为 **GPU0 三进程并行**：B 保持 13:59 启动（PID 1859846，`train_screen.sh` 驱动，端口 29681）；I2/E2 于 14:51 分别以 `ALLOW_CONCURRENT=1 GPUS=0 PORT=29682/29683 train_one.sh I2/E2 SYSU 42` 启动（PID 2429451 / 2429452，日志 `/tmp/v1_run2_I2.log`、`/tmp/v1_run2_E2.log`）。`common.sh` 增加 `ALLOW_CONCURRENT=1` 时跳过 GPU flock（提交 `f8c2525`），其余目录/参数校验不变；该开关仅用于用户确认共享 GPU 的并发场景。首次并行启动失败于 `common.sh` 被 Windows 写入 UTF-8 BOM（提交 `0413561` 修复）；随后 I2/E2 在 epoch0 因 `models/engine.py` pulse ramp=0 分支调用 `model(t1,t2)` 缺少 `innovation_active=False` 触发 `ValueError: innovation modes require mask= and aux_generator=`，修复为纯主路径并补回归测试（提交 `434d50f`，本地 46 passed），清理 I2/E2 失败残留目录后 14:51 重新并行启动成功（B epoch≈78 时，GPU0 全部 3 进程 seq 共 8.6 GiB / 32.6 GiB，98% 利用率）。
- 注意：`train_screen.sh` 驱动本应在 B 完成后跑 B 的 diagnose 再串行尝试 I2（因目录已存在 exit 3）；实际 B 的 best 诊断因 `diagnose_v2.py` 的 config.json 路径缺陷失败并使驱动提前退出（见 §4.2），未影响已并行运行的 I2/E2；B last、I2/E2 的诊断与最终 `summarize_v2_val.py --stage screen` 需在 GPU 空闲后手动补跑（命令见 §6）。

### 4.1 运行索引（2026-12-16 00:07 回填；三臂均完成 200 epoch）

| Run | seed | arm | status | best epoch/F1 | tail20 F1 | best ckpt sha256 | config/summary |
|---|---|---|---|---|---|---|---|
| Run2_B_sysu_seed42_strict | 42 | B（off/off） | 完成 200 epoch | 12 / 0.814390（Rec 0.808330、Pre 0.820543、OA 0.920674、IoU 0.686896、Kappa 0.763952） | 0.793903（drop 2.05 pp；last 0.792194） | `4870bb161d57c004380243b9556496e8e104235bbc1a0d2135a0701855f07231` | outputs/v1_tier/Run2_B_sysu_seed42_strict/SYSU-CD-256/ |
| Run2_I2_sysu_seed42_strict | 42 | I2（v2_full/off） | 完成 200 epoch | 124 / 0.812865（Rec 0.781987、Pre 0.846282、OA 0.922483、IoU 0.684729、Kappa 0.764078） | 0.800932（drop 1.19 pp；last 0.801666） | `d062e94feab7fffd3a8f94248c59377c71768c30c0b6c8e01d54f38d85477082` | outputs/v1_tier/Run2_I2_sysu_seed42_strict/SYSU-CD-256/ |
| Run2_E2_sysu_seed42_strict | 42 | E2（off/v2_full） | 完成 200 epoch | 16 / 0.812855（Rec 0.817423、Pre 0.808339、OA 0.918965、IoU 0.684715、Kappa 0.761144） | 0.799414（drop 1.34 pp；last 0.799195） | `476a4ca66057470149f21084d2b63d4aeac63572a9655fac7749f34af2019a79` | outputs/v1_tier/Run2_E2_sysu_seed42_strict/SYSU-CD-256/ |

### 4.2 阶段 A 结果与预注册门初判（机制诊断待补）

- 相对 B 的差值：I2 best ΔF1 = **−0.1525 pp**、ΔIoU = −0.2167 pp、ΔTail20 = +0.7029 pp；E2 best ΔF1 = **−0.1535 pp**、ΔIoU = −0.2181 pp、ΔTail20 = +0.5511 pp（精确值见上表；epoch59/60 附近 B 0.7985/0.7980、I2 0.7881/0.7988、E2 0.8001/0.8045，未见脉冲关闭处异常）。
- 预注册性能门（§1.2：Best Val F1 Δ≥+0.5 pp 且 IoU 同向且 ΔTail20≥−0.3 pp）：**I2、E2 均未通过**（best F1 与 IoU 均低于 B，仅 Tail20 判据本身满足）。阶段 B（I1P/E1P 等控制）按规范在性能门未通过时不自动推进。
- 机制门（ICTPD changed raw excess AUROC≥0.60、coverage≥1%；ECSR accepted precision≥0.90、net_gain>0、FG/BG damage≤0.5%、结构覆盖≥5%）**尚待 `diagnose_v2.py` 输出**：2026-12-15 13:59 的 `train_screen.sh` 驱动在 B 完成后调用 `diagnose_one.sh B SYSU 42 best` 时，`tools/diagnose_v2.py:712` 抛 `FileNotFoundError: config.json not found next to checkpoint: /share_datasets/yqwang/checkpoints/TIER-CD/v1_tier/Run2_B_sysu_seed42_strict/SYSU-CD-256/config.json`（训练把 config.json 写在输出目录，非 checkpoint 目录），`set -e` 使驱动退出，因此 B last / I2 / E2 的 diagnose 与 `Run2_screen_report.json` 均未生成；B 输出目录里 `diagnostics_val_best.json` 是失败时的 692 字节 error stub，勿用作证据。
- 修复：`tools/diagnose_v2.py` 的 `run_diagnostics` 在 ckpt 旁无 config.json 时回退到 `Path(args.output).resolve().parent / "config.json"`，找不到才报错（含两个路径）；提交 `fb8bc6f`，已 push 并 upload tools 到服务器。
- 待办（GPU0 当前被 bqwang `3dinvnet` 占 30.7 GiB、GPU1 被 CASA/lsrep 占 27.4 GiB，仅余 1.2/4.7 GiB；00:07 探查时无 TIER-CD 进程）：在 GPU0 空闲后执行 §6 的 `diagnose_one.sh {B,I2,E2} SYSU 42 {best,last}`（`ALLOW_CONCURRENT=1` 视共享情况）与 `summarize_v2_val.py --stage screen`，把 screen 报告与机制门结论回填本文档、更新 `docs/experiment_metrics.xlsx`，再按 §7 停止规则决定是否终止两机制的论文创新叠加。
- 初始终端记录：B arm 单进程约 40s/epoch；14:51 B epoch78 时 GPU0 三进程合计 8.6 GiB，全部稳定运行；I2/E2 ramp=0.00 epoch0 正常输出主损失。

## 5. 决策与变更记录

1. 2026-12-15：审计规范 Run2 plan 中 screen 预注册项原为 `approved: false`，与规范 §7.2/§6.1 “screen 为预注册、train_one.sh 直接放行 SYSU:42:B/I2/E2” 及用户指示“Run2 按此文档做，开始”冲突。按预注册记录语义将 screen 设 `approved: true` 并记录 `approved_note`；不改变运行矩阵/门线，不自批后续阶段。
2. 2026-12-15：服务器 tiercd 环境安装 `pytest` 仅用于运行仓库测试；不影响训练环境依赖。
3. 2026-12-15：修复 `smoke_run2` 在 CUDA 下的输入设备与 RNG 状态恢复问题（见 §2.2），不改变模型/训练语义。
4. 未发生：未访问 test、未改 C1 配方、未追加 Run2 计划外实验臂、未用 val 结果选择性重跑。
5. 2026-12-15 14:45 起：依用户指示将 screen 的 I2/E2 与已运行的 B 并行放在同一 GPU0 上；pool smoke/测试已覆盖的新增修复（BOM 去掉、pulse epoch0 分支）均先本地测试再上传，不改变训练配方。`train_screen.sh` 驱动与手动并行进程并存时可能因已存在 run 目录提前结束，后续诊断与汇总需手动补跑（不影响训练结果与门线）。
6. 2026-12-16 00:07：三臂训练结束探查时发现 `diagnose_one.sh` 的 best 诊断因 config.json 路径假设失败（train 写在输出目录而 diagnose 只查 ckpt 目录），修复 `tools/diagnose_v2.py`（提交 `fb8bc6f`，回退到 `--output` 父目录找 config.json）；未改变任何训练/评测语义。B 输出目录中 692 字节的 `diagnostics_val_best.json` 为失败 stub，后续补跑诊断时覆盖。

## 6. 可复现命令（服务器）

```bash
cd /home/yqwang/projects/TIER-CD
D=train_scripts/v1_tier/Run2
for f in "$D"/*.sh; do bash -n "$f" || exit; done
GPUS=0 bash "$D/smoke.sh"
APPROVED=1 GPUS=0 bash "$D/train_screen.sh"
# 仅在人工审核 val 报告并填 plan 后
APPROVED=1 GPUS=0 bash "$D/train_confirm.sh" controls
APPROVED=1 GPUS=0 bash "$D/train_confirm.sh" seeds
APPROVED=1 GPUS=0 bash "$D/train_confirm.sh" joint
APPROVED=1 bash "$D/freeze.sh"
APPROVED=1 GPUS=0 bash "$D/test_all.sh"
python tools/server_sync.py download outputs --source-abs /home/yqwang/outputs/TIER-CD
python tools/collect_metrics.py --version v1_tier --dry-run
python tools/collect_metrics.py --version v1_tier
```

## 7. 停止规则提醒

若修复预测证据与误伤后仍无 ≥0.5 pp 同协议 Val 增益，或机制消融无法证明独立贡献，则不继续把该机制作为论文创新叠加；下一次迭代基于机制诊断重新提假设，不扩大搜索。两个机制分别决定是否保留。
