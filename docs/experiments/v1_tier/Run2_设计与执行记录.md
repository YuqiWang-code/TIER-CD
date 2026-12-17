# TIER-CD v1_tier Run2 设计与执行记录

- 依据：`docs/已归档的想法和快照/v1_tier/TIER-CD_v1_tier_Run2_Audit_and_Iteration.md`（审计快照 `12e6824f2c44af09ad940c52139c8daeaec06857`，main）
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

- 新增 `models/innovations/ictpd_v2.py`（`PredictScaleV2`、`ICTPDV2`、`pair_errors`、`covered_mean`、`evidence_gates`、`needs_bank`；v2_full/no_pred/no_interv/match；模块内返回每尺度与平均 stats 键 `i2_*`；审计更正：Run2 训练日志只落盘聚合键，每尺度键未落盘）。
- 新增 `models/innovations/ecsr_v2.py`（`ECSRV2`、梯度分离 teacher、代价敏感 keep/hard keep、coherent CF、接受 gate、稀疏学生监督；v2_full/no_cf/weight/match；stats 含 gate 接受/修复/损害计数，训练日志键为 `e2_*`；比率由诊断/汇总计算；审计更正）。
- `models/innovations/common.py`：新增 `pulse_schedule`、显式 hash 随机流（`STREAM_NAMES`：`train/main`、`train/ictpd_view`、`train/ictpd_gate`、`train/ecsr_cf`、`train/ecsr_gate`、`train/cutmix`；`stream_generator`）、`InnovationStats`（浮点均值+计数求和；缺失/None 时 CSV 留空，已记录的 0 值按 0 输出；审计更正）；保留旧接口。
- `models/backbones/mobilenetv2.py`：新增 `forward_until(x, stage=3)`/`forward_stem_to_stage` 只跑 `TAPS[:stage]`（不改变原 `forward`）。
- `models/model.py`：扩展 v2 mode 枚举；`forward(t1,t2,mask=None,innovation_active=True,student_active=True,aux_generator=None)`；inactive 时完全跳过创新 forward；v2 干预分支用 `freeze_bn_stats(encoder,proj)` 保证 clean/aug 同 eval BN；返回 `{"innovation_losses":…, "innovation_stats":…, "teacher_losses":…}`（审计更正键名）；`deploy_state_dict` 剥离前缀含 aux2/aux3/ictpd./ecsr.；新增 `match_generator(model, sample)` 保证三臂数据顺序一致。
- `models/engine.py`：pulse 日程生效权重、辅助 optimizer group（main/aux 独立 lr 与 clip，记录 main/aux grad norm）、`innovation_active`/`student_active` 标志、每 50 步日志、显存峰值/耗时统计；checkpoint 保存/恢复 RNG 状态（含 DataLoader generator）并改为 `weights_only=False` 读取；`restore_rng` 对 CUDA 设备加载的字节张量做 CPU 转换。
- `models/train.py`：新 CLI/校验（`validate_v1` 强制 strict、diff_mean、batch16、epoch200、world1、policy pulse 兼容；`--innovation-policy`、`--innovation-decay-start`、`--innovation-end`、`--ecsr-student-start`）；`core_config` 扩展不可变键（含 impl_version、bank sha、schedule、weights、split fingerprints、git commit 等）；`resolve_resume` 先检查再建目录、auto 校验 last+config+csv、none 拒绝已有输出；`load_ictpd_bank` 严格校验 meta（dataset/split/k/temperature/algorithm_version/seed/train_list_sha256/encoder_weights_sha256/tensor shape/finite）+ bank sha；`summary.json` 增 `seed`、`best_checkpoint_sha256`、`epochs_planned`；完整参数/FLOPs/统计输出。
- `models/build.py`、`models/test.py`：v2 mode 解析；`load_model/load_deploy_model` strict；`test.py` 验证 dataset canonical/version/run/mode、strict 只用 best、`--verify-deploy` 用真实 val 样本比较完整与部署模型输出；结果 JSON 带 checkpoint sha256、version、run、protocol 等字段。
- `tools/build_ictpd_bank.py`：bank 元数据 provenance（`ictpd-bank-v1`、seed 2026、temperature 0.1、train_list_sha256 等）；已有资产不一致拒绝覆盖（需 --force）。
- 新增工具：`tools/diagnose_v2.py`（val-only 全量 ICTPD/ECSR 机制诊断，输出 JSON+PNG；含 raw AUROC、gate coverage/精度、prototype usage/entropy、excess/self/common 分布、zero z/c 干预、accepted precision/net gain/damage；审计更正：CF 一致性字段在 v2_full/v2_match 硬编码 True、尚无实测；未实现原文所称的“光度强度 0/.5/1、feature ablation”）、`tools/summarize_v2_val.py`（按 plan 汇总/校验 stage 报告、emit-stage TSV）、`tools/build_v2_freeze.py`（冻结 manifest/entry/test 校验）、`tools/smoke_run2.py`（8 项启动前检查）。
- 新增 `train_scripts/v1_tier/Run2/` 11 个 shell 脚本及 `README.md`（共 12 个文件；审计更正）：`common.sh`（单 GPU 锁定、arm_modes、canonical_ds、bank_path、run_name）、`prepare_bank.sh`（复用并校验 bank，不 --force 覆盖）、`train_one.sh`（严格参数、RESUME none/auto、bank sha 传入、预注册 screen 检查）、`smoke.sh`、`train_screen.sh`、`train_confirm.sh`、`train_all.sh`、`diagnose_one.sh`、`freeze.sh`、`test_one.sh`、`test_all.sh`、`README.md`。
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
- 后续（2026-12-16 已闭环）：`diagnose_one.sh {B,I2,E2} SYSU 42 {best,last}` 与 `summarize_v2_val.py --stage screen` 已由 Run3 GPU1 队列的 `run2_diag` 任务完成，`Run2_screen_report.json` 已生成（verdict=fail，I2/E2 性能门未过）；机制门结论见 `Run2_审计报告.md` 与 screen 报告。`docs/experiment_metrics.xlsx` 已由 `collect_metrics.py --version v1_tier` 写入 Run2（及 Run3）strict-val 行（final test pending，未跑 test）。预注册停止规则生效：不扩展控制/跨集/冻结/测试。
- 初始终端记录：B arm 单进程约 40s/epoch；14:51 B epoch78 时 GPU0 三进程合计 8.6 GiB，全部稳定运行；I2/E2 ramp=0.00 epoch0 正常输出主损失。

### 4.3 审计补注（2026-12-16，依据本地 outputs 与 HEAD 代码）

- **证据状态**：B 的 `diagnostics_val_best.json`（692 B，SHA256 `24b2528f3a1dec9d810ba5cdf1d90218b7674e0cc78e633ad595b397c118a1d1`）是 `diagnose_v2.py` 因 config 路径错误写出的 error stub（`seed=null`、`epoch=null`、`checkpoint_sha256=null`、`num_images=0`、`errors` 非空），**不是机制证据**；I2/E2 的 best/last 诊断 JSON 与 `Run2_screen_report.json` 本地均不存在，三臂均无 `diagnostics_val_last.json`。正式机制门尚未完成，不能写“机制通过/机制有效”，也不能据此声称阈值过严或 teacher 失败已被证明。
- **性能门复核**：I2/E2 的 Best Val F1 与 IoU 均低于 B（ΔF1 −0.1525pp/−0.1535pp，ΔIoU −0.2167pp/−0.2181pp），性能门 FAIL；只有 ΔTail20 为正（+0.7029pp/+0.5511pp），且仅 seed42/单数据集、无 controls，属探索性观察，不能声称稳定收益或“提升”；screen 结论不得外推到其他数据集/种子/joint。
- **训练日志初步机制信号（仅训练窗口，非冻结 val 正式门）**：E2 的 `e2_*` 统计（5–59 记录，student 10–59 激活）给出 accepted precision≈28.2%（稳态 10–29 约 30.2%）、net_gain 约 −2.23M 像素/epoch（稳态约 −1.95M）、bg damage rate≈0.585%（稳态 0.559%，超过 0.5% 门）、fg damage rate≈0.073%、结构覆盖≈14.2%；若按此参考，ECSR 门有三项不通过。I2 无 raw excess AUROC 与每尺度日志（`i2_stage2_*`/`i2_stage3_*` 在模块内计算但未落盘），只有聚合 loss/门内计数（gs/stable≈21%、gc/changed≈85–86% 仅为计数比，不是 AUROC）。上述均为训练日志证据，不替代冻结 val，但明确反对任何乐观“机制通过”表述。
- **协议/配对风险**：B 与 I2/E2 的 `git_commit` 不同（d27bdc4 vs 434d50f；唯一训练路径差异为 `engine.py` epoch0 pulse 分支 4 行）；三臂在 epoch0–4（机制未激活）val 指标已不同（如 epoch0 F1 0.713502/0.712366/0.712240），且三进程同卡并行、无 `cudnn.deterministic`，因此不是位级配对，不能把 ~0.15pp 差异全部归因于机制或当作零噪声。仅 seed42、仅 SYSU-CD-256；controls（I2_MATCH/I2_NOINTERV/I2_NOPRED/E2_WEIGHT/E2_MATCH/E2_NOCF）、seeds43/44、joint、cross、freeze/test 均未运行。
- **stub 隔离（待服务器执行；本审计未移动服务器或本地文件）**：建议在服务器执行 `cd /home/yqwang/outputs/TIER-CD/v1_tier/Run2_B_sysu_seed42_strict && mkdir -p Run2_artifacts/quarantine && sha256sum SYSU-CD-256/diagnostics_val_best.json | tee Run2_artifacts/quarantine/diagnostics_val_best_692B_stub.sha256 && mv SYSU-CD-256/diagnostics_val_best.json Run2_artifacts/quarantine/diagnostics_val_best_692B_stub.json`；随后确认服务器已同步 `fb8bc6f`，按 §6 的 `diagnose_one.sh` 重跑 B/I2/E2 的 best/last（优先 GPU1；GPU1 被占则等待，不挤占 GPU0），校验 `errors=[]`、`seed=42`、`checkpoint_sha256` 与 summary 一致、`num_images=4000`，再运行 `summarize_v2_val.py --stage screen`。本地副本仅作证据保留、未移动；若日后移动必须在 `outputs/v1_tier` 内并更新本索引。注意 best/last 诊断（I2 best ep124/last ep199、E2 last ep199）均在 teacher/aux 活跃窗口（5–59）之外，只能说明冻结后期状态，不能替代 Run3 要求的 epoch10/30/59 在线诊断。
- 完整审计证据、严重度与逐项修复见 `docs/experiments/v1_tier/Run2_审计报告.md`。

## 5. 决策与变更记录

1. 2026-12-15：审计规范 Run2 plan 中 screen 预注册项原为 `approved: false`，与规范 §7.2/§6.1 “screen 为预注册、train_one.sh 直接放行 SYSU:42:B/I2/E2” 及用户指示“Run2 按此文档做，开始”冲突。按预注册记录语义将 screen 设 `approved: true` 并记录 `approved_note`；不改变运行矩阵/门线，不自批后续阶段。
2. 2026-12-15：服务器 tiercd 环境安装 `pytest` 仅用于运行仓库测试；不影响训练环境依赖。
3. 2026-12-15：修复 `smoke_run2` 在 CUDA 下的输入设备与 RNG 状态恢复问题（见 §2.2），不改变模型/训练语义。
4. 未发生：未访问 test、未改 C1 配方、未追加 Run2 计划外实验臂、未用 val 结果选择性重跑。
5. 2026-12-15 14:45 起：依用户指示将 screen 的 I2/E2 与已运行的 B 并行放在同一 GPU0 上；pool smoke/测试已覆盖的新增修复（BOM 去掉、pulse epoch0 分支）均先本地测试再上传，不改变训练配方。`train_screen.sh` 驱动与手动并行进程并存时可能因已存在 run 目录提前结束，后续诊断与汇总需手动补跑（不影响训练结果与门线）。
6. 2026-12-16 00:07：三臂训练结束探查时发现 `diagnose_one.sh` 的 best 诊断因 config.json 路径假设失败（train 写在输出目录而 diagnose 只查 ckpt 目录），修复 `tools/diagnose_v2.py`（提交 `fb8bc6f`，回退到 `--output` 父目录找 config.json）；未改变任何训练/评测语义。B 输出目录中 692 字节的 `diagnostics_val_best.json` 为失败 stub，后续补跑诊断时覆盖。
7. 2026-12-16 审计复核：本地仓库确认 `fb8bc6f` 的 config 回退修复存在于 `tools/diagnose_v2.py::run_diagnostics`（HEAD 704–752 行）；本审计无服务器访问，未验证服务器是否已同步该 commit 或补跑成功。完整审计另见 `docs/experiments/v1_tier/Run2_审计报告.md`（含配置/选择/机制证据与 §5 问题清单）；本文档 §8/§9 为对应摘要与证据索引。
8. 2026-12-16 审计勘误（不改动 §4.1/§4.2 数值；原数值与本地 CSV/JSON 核对一致）：§2.1 的 `diagnose_v2.py` 能力列表已更正（移除未实现的“光度强度 0/.5/1、feature ablation”，明确 CF 一致性硬编码）；模型返回键改为 `teacher_losses`；ECSR v2 stats 仅为计数（率由诊断/汇总计算）；`InnovationStats` 仅缺失/None 时 CSV 留空、0 值按 0 输出；Run2 脚本实为 11 个 `.sh` + README（共 12 个文件）；每尺度 `i2_*` 键在模块内计算但未落训练日志。新增 §4.3 审计补注。保留原 §6 可复现命令与 §7 停止规则编号，新审计节顺延为 §8/§9。
9. 2026-12-16 审计边界：Run2 screen 性能门 I2/E2 FAIL；正式机制门无有效证据（B 为 error stub、I2/E2 诊断缺失），且 E2 训练日志已示警（accepted precision≈28%、net gain 为负、bg damage≈0.585%）；不批准 controls/seeds/joint/cross，不声称成功，不将 screen 结论外推。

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

## 8. Run3 启动前审计结论与修复项

（原 §6 可复现命令、§7 停止规则保留编号不变；本节与 §9 为 2026-12-16 审计新增。详版见 `docs/experiments/v1_tier/Run2_审计报告.md` §5–§6。）

| 优先级 | 审计发现/风险 | 必须的修复/行动 | 建议 owner | 状态 |
|---|---|---|---|---|
| P0 | 正式机制证据无效/缺失：B 仅 692 B error stub；I2/E2 无诊断 JSON；无 screen 报告；正式机制门未完成。 | 隔离 stub（保存 sha256，见 §4.3 服务器命令）；确认 `fb8bc6f` 已部署；GPU1 空闲后补跑 B/I2/E2 的 best/last 与 `summarize_v2_val.py --stage screen`；校验 seed/sha/num_images/errors；记录补跑日志与文件哈希。 | lead + server runner | 待服务器执行 |
| P0 | Run2 性能门已 FAIL（I2/E2 Best F1/IoU 均低于 B）；仅 seed42、SYSU；controls/seeds/joint/cross 未运行。 | 冻结当前结论：不推进 controls/seeds/joint/cross；任何记录/汇报不得声称 ≥+0.5pp 提升、机制通过或外推 screen；tail20 仅作探索性观察。 | lead | 记录已确认，待对外表述校准 |
| P0 | 事后 best/last 离线诊断在 teacher/aux 活跃窗口外（I2 124/199、E2 199），无法验证 active-window 机制；Run2 无 epoch10/30/59 诊断/checkpoint。 | Run3 实现在线诊断：epoch10/30/59（及 ramp/稳态/衰减点）固定 hash val 子集，保存诊断 JSON/PNG；不保存全量中间 ckpt 或采用等价轻量快照；恢复 RNG 不扰动训练；报告区分 active-window train 统计与冻结 aux best/last val。 | Run3 实现者 | 待 Run3 实现 |
| P0 | ECSR 统计口径混乱：accepted 动作未要求结构候选，但 add/rem 用结构候选；`e2_acc_add_n>e2_add_n` 在 36/50 个 student-active epoch 出现；accepted precision/damage 与 structural coverage 分母不一致。 | 统一 accepted 动作像素域（结构候选或全部有效像素二选一并写清）；若选结构域，将 `accepted_actions` 限制在 `add/rem`（及 safe）；加单元测试断言 `acc_add<=add` 等包含关系与日志字段；区分 per-action Add/Remove 统计。 | Run3 实现者 | 待修 |
| P0 | 绑定/冻结校验不足：`validate_config` 不检 LR/wd/min_lr/warmup/clip/eval_every/no_amp/optimizer/commit/impl/encoder 文件 hash；无 config SHA；summary 缺 commit/impl；resume 排除 commit/impl（`train.py:507,512-515`）；`inspect_checkpoint` 同样漏检。 | config 计算 canonical SHA 并写入 summary/ckpt；`validate_config`/`validate_summary`/`inspect_checkpoint`/`test` 校验完整 C1 超参、优化器、commit/impl_version、encoder/bank SHA；resume 对 commit/impl 不一致拒绝或显式 override 并留痕；冻结 manifest 记录 config_sha 并交叉校验。 | Run3 实现者 + lead | 待修 |
| P0 | 三臂非同源复核/非位级配对：B commit d27bdc4 vs I2/E2 434d50f；epoch0–4 已存在差异；并行同卡、无确定性设置；不能干净归因 0.15pp。 | Run3 同 commit 重训全部 screen 臂；固定单进程独占 GPU 或声明并记录并发；评估启用 `torch.use_deterministic_algorithms`/cudnn.deterministic 的可行性；把非确定性纳入对照设计；不要用 Run2 的 0.15pp 做机制因果结论。 | Run3 实现者 + lead | 待办 |
| P0 | 审批语义不一致：README 说 screen 初始 `approved=false`，实际 plan 为 true；工具存在 screen fallback；直接调用 `models/train.py` 可绕过 plan 与 `APPROVED`；`test.py --split test` 可绕过 manifest 直接出 test 指标（仅脚本层 gating）。 | 统一 plan/README/工具语义；移除未批准 fallback 或在报告中显式标记；在 Python 入口或强制包装层校验计划与冻结 manifest；`test.py` 内拒绝未冻结/非 manifest 的 test 运行；保留人工审批记录。 | lead + Run3 实现者 | 待修 |
| P1 | 诊断工具能力/失败处理：失败 JSON 直接写正式诊断文件名（error stub）；DIST_CAP=50000 未披露采样率影响；CF 一致性硬编码 True；无单条件 gate 拒绝分解、阈值曲线、per-action precision/coverage；`photometric_response` 仅 excess_aug−eval。 | 失败写 `.error.json` 或显式 `status:error`；输出采样率/精度限制；CF 一致性改实测；补 per-action、阈值曲线（诊断不调参）、强度/干预矩阵、单条件拒绝分解；报告禁止引用 stub。 | Run3 实现者 | 待修 |
| P1 | 指标/日志缺项：I2 每尺度日志未落盘；仅聚合 main/aux 梯度且只在 5/10/30/59 单步采样；teacher loss 不计入 grad_diag；无 peak reserved；E2 epoch5–9 学生未激活仍记录 e2_*；E2 total loss 含未乘 pulse 的 teacher loss，跨臂 loss 不可直接比较；无 selector 曲线/校准。 | 每尺度 ICTPD 统计落盘；每个记录 epoch 采 main/predictor/teacher/selector 分项梯度范数与 cos（含 teacher loss）；补 `peak_reserved_mb`；日志显式 `teacher_active/e2_student_active`；拆 `main_loss/teacher_loss/weighted_aux_loss/total_loss`；补 selector 曲线与 per-action 指标。 | Run3 实现者 | 待修 |
| P1 | 测试/冒烟证据陈旧：记录称 87 passed、smoke 8/8，但当前工作树含未提交 Run3 改动、smoke_report 被修改，未独立复跑。 | 在 Run3 目标 commit 上重跑完整 pytest + GPU smoke（含新统计口径/审批/诊断 schema 回归测试），保留输出 JSON/commit/sha。 | Run3 实现者 | 待办 |
| P1 | bank 溯源与产物同步：bank `created_utc` 早于 Run2 启动且本地无资产无法校验 SHA；`fresh_fit` 语义易误读；本地 outputs 未跟踪、Run2 raw logs/诊断未按规范同步 GitHub；工作树脏。 | 服务器复核 bank SHA/train_list_sha 并记录；文档写清 `fresh_fit` = fresh 运行用初始化 student 初始化 reference；提交/同步 Run2 产物与诊断（stub 隔离副本保留）；清理工作树、固定 Run3 commit。 | lead + server runner | 待办 |
| P2 | 记录/文档卫生：本次已更正 §2.1 的若干与实现不符表述并追加 §4.3/§5/§8/§9。 | Run3 文档只写已验证实现/字段，不写未实现能力；保留 Run2 历史数值与更正说明；继续维护失败/被拒产物索引。 | lead + audit | 本次已补录 |

## 9. 审计证据索引

- **读取的文档/记录**：`docs/已归档的想法和快照/v1_tier/TIER-CD_Run3_DSH.txt`（§1/§3/§7 等）；`docs/experiments/v1_tier/Run2_设计与执行记录.md`（审计前 SHA256 `1ba95cb3...`）；`Run2_plan.json`；`Run1_设计与执行记录.md` 与 Run1 诊断 JSON 的 scale 结构（核对 §3 的 stage0/stage1 命名）。
- **读取的代码（HEAD 4971dee / 434d50f 快照 `.tmp/run2_head`）**：`models/innovations/ictpd_v2.py`（82–114、250–321、327–462）、`ecsr_v2.py`（50–133、145–206）、`ecsr.py::real_structure`、`common.py::InnovationStats`、`engine.py`（21–25、227–267、340–471、475–534）、`model.py`（130–138、154–233）、`train.py`（48、199–273、322–395、396–537、660–782、802–844）、`test.py`（43–52、81–115、136–182、202–205）、`tools/diagnose_v2.py`（58、74–80、345、357–580、704–752、820–885、1025–1054）、`tools/summarize_v2_val.py`（65–78、296–453、456–535、570–755、1086–1180、1312–1477、1527–1765、2069–2098、2292–2325、2889–2917）、`tools/build_v2_freeze.py`（57、147、211、347–410、456、603、806）、`train_scripts/v1_tier/Run2/` 全部 `.sh` 与 README。
- **读取的输出（本地 `outputs/v1_tier/Run2_*_sysu_seed42_strict/SYSU-CD-256/`）**：三臂 `config.json`、`summary.json`、`complexity.json`、`train_log.csv`（200 行）、`innovation_stats.jsonl`（200 行）、I2/E2 `grad_diag.jsonl`（4/3 行）、B `diagnostics_val_best.json`（692 B stub），以及 PowerShell 目录清单。缺失：三臂 `diagnostics_val_last.json`、I2/E2 `diagnostics_val_best.json`、`Run2_screen_report.json`、B `grad_diag.jsonl`、test 产物、本地权重与 bank 文件。
- **使用命令**：`Get-ChildItem`/`Select-String`/`Get-FileHash`；Python 临时脚本（`.tmp/audit_*.py`）解析 JSON/CSV/JSONL 并调用 HEAD `summarize_v2_val.py::validate_config`；`git log`/`git status`/`git diff --stat d27bdc4..434d50f`/`git diff d27bdc4..HEAD -- models tools train_scripts tests`/`git show`。临时 `.tmp/run2_head`、`.tmp/audit_*` 不属交付物，收尾时清理，不触碰 `outputs/v1_tier`。
- **关键校验/数值**：B stub 692 B SHA256 `24b2528f3a1dec9d810ba5cdf1d90218b7674e0cc78e633ad595b397c118a1d1`；三臂 config 本地 SHA256 `73c82c3e…`/`14f098c3…`/`e494dce7…`；best ckpt SHA（summary 记录）`4870bb16…`/`d062e94f…`/`476a4ca6…`；I2 bank SHA `fbe9987…`；I2/E2 best F1 −0.1525pp/−0.1535pp vs B；E2 训练日志 accepted precision≈28.2%、net_gain≈−2.23M、bg damage≈0.585%；I2 gs/stable≈21.29%、gc/changed≈85.18%（仅日志计数，非 AUROC）。
- **待服务器补证**：`fb8bc6f` 部署确认；stub 隔离与重跑；`Run2_screen_report.json` 生成；bank SHA 复核；Run2 产物/诊断同步 GitHub；服务器级 test 访问审计（本地无 test 产物，不能替代服务器审计）。
