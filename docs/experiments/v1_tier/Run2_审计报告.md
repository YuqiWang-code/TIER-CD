# TIER-CD v1_tier Run2 审计报告

- 审计日期：2026-12-16（本地 Windows 审计；未访问服务器、未运行测试、未修改 Run2 运行输出）
- 审计对象：Run2 screen 三臂 `Run2_B/I2/E2_sysu_seed42_strict`（SYSU-CD-256，seed42，strict val，200 epoch）
- 审计依据：`docs/已归档的想法和快照/v1_tier/TIER-CD_Run3_DSH.txt` §1（尤其 a) Run2 收尾要求、b) Run2 全量审计）、§3、§7；`docs/experiments/v1_tier/Run2_设计与执行记录.md`；`docs/experiments/v1_tier/Run2_plan.json`；`models/`、`tools/`、`train_scripts/v1_tier/Run2/` 的 Run2 版本；`outputs/v1_tier/Run2_*/SYSU-CD-256/` 本地下载产物。
- 代码快照：Run2 训练对应提交为 B 臂 `d27bdc4e5fc1b830af1038d2bc70e3c387bc9fff`、I2/E2 臂 `434d50fec5ba3a5705726b03bfb7d79307f3298f`；诊断修复提交 `fb8bc6f`；审计读取的 HEAD 为 `4971dee`（Run2 收尾提交）。本报告行号以该快照/HEAD 的 `.tmp/run2_head` 提取版为准。**注意**：审计时本地工作树存在未提交的 Run3 改动（`models/build.py`、`models/engine.py`、`models/model.py`、`models/train.py`、`models/test.py`、`models/innovations/__init__.py` 修改及 `ictpd_v3.py`/`ecsr_v3.py` 等新增），未用于 Run2 审计；`outputs/_smoke/v1_tier/Run2_20261215_135850/smoke_report.json` 在工作树中被修改，亦不作为 Run2 审计证据。

## 0. 审计结论摘要

| 审计维度 | 结论 | 级别 |
|---|---|---|
| 配置/绑定一致性 | 三臂 config 与 frozen C1 配方在 config 字段层面一致；`validate_config` 本地 0 errors（I2 仅 bank 文件本地不可读 warning）。但工具不校验 LR/optimizer/commit/impl 等关键绑定，且 B 与 I2/E2 的 `git_commit` 不同。 | 中 |
| 训练/配对可复现性 | 三臂并非位级配对：epoch0–4（机制尚未激活）三臂 val 指标与 loss 已不同；seed 只有 42；并行执行、无 `cudnn.deterministic`。不能把 ~0.15pp 差异当作无噪声的精确对照。 | 中—高 |
| 性能门 | **I2、E2 均未通过预注册性能门**：Best Val F1 Δ 分别 **−0.1525pp / −0.1535pp**（要求 ≥+0.5pp），IoU Δ 分别 **−0.2167pp / −0.2181pp**（要求同向），仅 ΔTail20 为正（+0.7029pp/+0.5511pp，但单 seed、属探索性指标，不能改称“提升”）。 | 高（结论确定） |
| 机制门 | **正式机制门全部未完成/无有效证据**：B 仅有 692B error stub；I2/E2 诊断 JSON 缺失。I2 无法从训练日志计算 raw excess AUROC；E2 训练日志统计已显示 accepted precision≈28.2%、net_gain 为负、bg damage rate≈0.585%（超 0.5%）——即使不是冻结 val 门，也与“机制通过”相矛盾。 | 高（对任何“机制通过”声明为阻断） |
| 结论边界 | 已确定证伪：ICTPD v2/ECSR v2 在 Run2 screen 上带来 ≥+0.5pp Best Val F1/IoU 提升的声明；“机制有效/机制通过”声明。未证明：机制完全无效或阈值过严；tail20 晚期稳定收益；其他数据集/种子表现。controls/seeds/joint/cross 均未运行。 | 高 |
| 代码/工程 | 发现统计口径、日志缺项、checkpoint 留存、resume commit 解耦、freeze/approval 仅流程约束、诊断/报告能力不足等问题；详见 §5。 | 多项中—高 |

**总建议**：Run2 只能作为“性能门失败的 screen 结果 + 机制证据待补/ECSR 训练日志已示警”的诚实记录，不得推进 controls/seeds/joint/cross，不得把 tail20 或任何单 seed 差值写成机制收益。Run3 启动前必须完成 §6 P0 项（冻结证据补跑/隔离 stub、在线诊断、统计与日志口径修复、绑定与可复现性加固）。

---

## 1. 证据基础、文件清单与限制

### 1.1 本地输出文件清单（`outputs/v1_tier/Run2_<arm>_sysu_seed42_strict/SYSU-CD-256/`）

| Run | 实际存在 | 缺失/异常 |
|---|---|---|
| B | `complexity.json`、`config.json`、`diagnostics_val_best.json`（692 B）、`innovation_stats.jsonl`、`summary.json`、`train_log.csv` | **无** `grad_diag.jsonl`、`diagnostics_val_last.json`；`diagnostics_val_best.json` 为 error stub |
| I2 | `complexity.json`、`config.json`、`grad_diag.jsonl`、`innovation_stats.jsonl`、`summary.json`、`train_log.csv` | **无任何 diagnostics JSON**（best/last 均无）；无 train 输出 checkpoint 文件（本地仅日志/元数据） |
| E2 | `complexity.json`、`config.json`、`grad_diag.jsonl`、`innovation_stats.jsonl`、`summary.json`、`train_log.csv` | **无任何 diagnostics JSON**（best/last 均无） |

- 三臂均无 `Run2_screen_report.json`；本地亦无 `test_metrics*.json`。
- 本地 `outputs/v1_tier/Run2_*` 均为未跟踪文件（git status 显示 `outputs/v1_tier/Run2_B/I2/E2_*` untracked）；审计不能证明服务器与 GitHub 的同步状态。
- 本地无 checkpoint 权重文件与 bank 资产文件，不能独立复核 `best_checkpoint_sha256` 对应的权重内容或 bank SHA；只能核对 config/summary 中记录值和本地文件存在性。
- 本地 stub 文件的 SHA256：`24b2528f3a1dec9d810ba5cdf1d90218b7674e0cc78e633ad595b397c118a1d1`（692 B）；config 本地 SHA256：B `73c82c3e...`、I2 `14f098c3...`、E2 `e494dce7...`。

### 1.2 审计方法

- 使用 PowerShell 列出 `outputs/v1_tier` 目录、读取 JSON/CSV/JSONL；使用 Python 脚本（临时置于 `.tmp/`，不写入仓库受控文件）逐行解析 `train_log.csv`、`innovation_stats.jsonl`、`grad_diag.jsonl`，并用 HEAD 快照中的 `tools/summarize_v2_val.py::validate_config` 对三臂 config 做自动校验。
- 使用 `git show`/`git diff` 核对 Run2 提交、`d27bdc4..434d50f` 与 `d27bdc4..HEAD` 的实际代码差异；使用 `grep`/`Select-String` 获取代码行号。
- 读取代码：`models/innovations/ictpd_v2.py`、`models/innovations/ecsr_v2.py`、`models/innovations/ecsr.py`（`real_structure`）、`models/innovations/common.py`（`InnovationStats`）、`models/engine.py`、`models/model.py`、`models/train.py`、`models/test.py`、`tools/diagnose_v2.py`、`tools/summarize_v2_val.py`、`tools/build_v2_freeze.py`、`train_scripts/v1_tier/Run2/*.sh/README.md`、`docs/experiments/v1_tier/Run2_plan.json`。
- 未读取/未重跑：完整 pytest 套件、`tools/smoke_run2.py`、服务器端文件与进程、test split 数据。记录中“87 passed / smoke 8/8”等属于历史声明，本审计未独立复现。

### 1.3 记录/产物陈旧与冲突提示

- `Run2_设计与执行记录.md` 原始 SHA256（审计前）：`1ba95cb3a1b314669a1d4fd142df0730bada8b452885336e4158474a81ca5646`；本次审计对记录做追加/更正（见 §5）。
- 记录 §2.1 对 `diagnose_v2.py` 的描述包含实际未实现的“光度强度 0/.5/1、feature ablation、CF 一致性实测”等表述；本报告指出并修正（见 §5、记录 §5 审计条）。
- `Run2_plan.json` 的 screen `approved: true` 与 README 第 111–113 行“模板中 screen 初始 `approved=false`、仅供参照”的说明不一致；记录 §5 第 1 条已解释原因，但工具层对 screen 实际无审批强制（见 §5 E7）。

---

## 2. 绑定/配置一致性审计

### 2.1 三臂 config 差异与 frozen C1 配方

三臂 config 均位于 `outputs/v1_tier/Run2_<arm>_sysu_seed42_strict/SYSU-CD-256/config.json`。逐字段 diff 结果（其余 59 个字段完全相同）：

| 键 | B | I2 | E2 | 位置 |
|---|---|---|---|---|
| `run` | `Run2_B_sysu_seed42_strict` | `Run2_I2_sysu_seed42_strict` | `Run2_E2_sysu_seed42_strict` | 各 config 第 3 行附近 |
| `ictpd_mode` | `off` | `v2_full` | `off` | config 第 47 行 / 嵌套 innovation 内 |
| `ecsr_mode` | `off` | `off` | `v2_full` | config 第 48 行 / 嵌套 innovation 内 |
| `ictpd_bank_sha` | `""` | `fbe9987cea3f0b8090d93ac1535f98e68e64e19afc9d7dcb6a425ba94b8ec44c` | `""` | config 第 57 行 |
| `ictpd_bank` | `null` | 完整对象（path/sha256/fresh_fit/meta） | `null` | config 内 |
| `git_commit` | `d27bdc4e5fc1b830af1038d2bc70e3c387bc9fff` | `434d50fec5ba3a5705726b03bfb7d79307f3298f` | `434d50fec5ba3a5705726b03bfb7d79307f3298f` | config 第 58 行 |

共同字段（均一致）：
- `protocol: "strict"`、`seed: 42`、`epochs: 200`、`batch_size: 16`（各 config 第 5、6、8、9 行）；`eval_split: "val"`（B 第 72 行、I2 第 176 行、E2 第 72 行）。
- C1 训练配方：`lr_backbone=1e-4`、`lr_head=3e-4`、`weight_decay=5e-4`、`min_lr=1e-6`、`warmup_epochs=5`、`clip_grad=1.0`、`eval_every=1`、`no_amp=false`、`aug=basic`、`loss_type=hinge`、`lovasz_weight=2.0`、`tfm=diff_mean`、`sync_bn=false`、`joint_encode=false`、`deep_supervision=false`、`cutmix=0`；与 frozen C1 配方一致。
- `impl_version = "run2-pulse-1"`（三臂 config 第 59 行一致）。
- split fingerprints 一致：train `3fd039fa…`（12000 行）、val `7c7bea6a…`（4000 行）、test `b24e5b07…`（4000 行）；encoder weights SHA256 `7f839c11…`；data_root `/share_datasets/CD`。这与 I2 bank meta 中 `train_list_sha256=3fd039fa…`、`encoder_weights_sha256=7f839c11…` 对齐。
- 创新日程/权重：`innovation_policy=pulse`、`start=5`、`ramp=5`、`decay_start=30`、`end=60`、`ecsr_student_start=10`、`ictpd_weight=0.05`、`ecsr_weight=0.05`（config 第 51、55、56 行等）。

**自动校验**（HEAD `tools/summarize_v2_val.py::validate_config`，行 296–453）：B errors 0/warnings 0；I2 errors 0/warnings 1（`ICTPD bank file not accessible for hash check`，因本地无 `ictpd_bank_k16.pth`）；E2 errors 0/warnings 0。三臂均 59 个 config keys。

### 2.2 工具未校验的绑定项（审计发现，不是 Run2 实际不一致）

`validate_config` 实际**没有**校验以下 C1 关键字段（L296–453 未出现）：`lr_backbone`/`lr_head`/`weight_decay`/`min_lr`/`warmup_epochs`/`clip_grad`/`eval_every`/`no_amp`/`workers`/`eval_batch_size`/optimizer 名称/`git_commit`/`impl_version`/实际 encoder 文件哈希/`--output` 配置哈希（config/summary 中也没有 config SHA 字段）。虽然本次人工 diff 证明 Run2 三臂这些字段一致，但现有“绑定校验”工具不能防 LRs 或 commit 错误。`validate_summary`（L570–755）只校验 schema、best 与 CSV 一致、params/flops、split/encoder 指纹等，不校验 summary 与 config 的 optimizer/LR/commit/impl，也没有 config 哈希。`build_v2_freeze.py::inspect_checkpoint`（L147）检查 checkpoint args 的子集（含 version/run/dataset/seed/protocol/epochs/batch/modes/部分 suite 字段/encoder/bank sha），同样不含 LR/wd/warmup/min_lr/clip/eval_every/no_amp/commit/impl。

### 2.3 提交差异与“三臂同源”声明

- `git diff d27bdc4..434d50f` 涉及 6 个文件：`models/engine.py`（4 行）、`tests/test_train_engine_smoke.py`（19 行）、`tools/diagnose_v2.py`（此区间无，后续 `fb8bc6f`）、`train_scripts/v1_tier/Run2/common.sh`（6 行）、`README.md`、`Run2_设计与执行记录.md`、smoke report。唯一的训练路径差异是 `models/engine.py` 在 pulse ramp=0 时将 `model(t1, t2)` 改为 `model(t1, t2, innovation_active=False)`（避免 B/I2/E2 在 epoch0 误入 innovation 分支报错）。`d27bdc4..HEAD` 的训练相关差异还包括 `tools/diagnose_v2.py` 11 行（配置回退）与 `engine.py` 4 行，不含模型/优化器/loss 改动。
- **但 B（d27bdc4）与 I2/E2（434d50f）在不同 commit 上运行**，且 B 的 I2/E2 修复前/后行为不同（B 不经过该 epoch0 分支）。更关键的是：三臂在 epoch0–4（pulse 尚未激活、机制尚不参与）的 val 指标已不同（见下表），说明主路径本身也不是位级一致的：
  - B epoch0 F1 0.713502 / IoU 0.554608 / loss 2.929062（B `train_log.csv:2`）；epoch4 loss 1.703785。
  - I2 epoch0 F1 0.712366 / IoU 0.553236 / loss 2.928211；epoch4 loss 1.700976（I2 `train_log.csv:2` 及 epoch4 行）。
  - E2 epoch0 F1 0.712240 / IoU 0.553085 / loss 2.928159；epoch4 loss 1.700503（E2 `train_log.csv:2` 及 epoch4 行）。
- 原因不是 `engine.py` 4 行差异（该差异只在 pulse + innovations_on + ramp=0 时生效，B 不触发）；代码层面 `seed_everything` 只设 random/numpy/torch/cuda 种子，**没有设置 `torch.backends.cudnn.deterministic`**（`models/engine.py:21-25`；config environment 中 `cudnn_deterministic: false`），`model.py:130` 用 `fork_rng(devices=[])` 保护 CPU RNG 创建 aux 模块。三臂实际在用户确认下同卡三进程并行（记录 §4），单步非确定性、内存/算子调度差异足以造成 0.1pp 级初始偏差。综合判断：**Run2 三臂不是严格配对复现；不能把 0.15pp 差的绝对值全部归因于机制，也不能把差值视为零噪声**。Run3 若需对照归因，必须固定同一 commit 并处理/声明并发非确定性（见 §6）。

### 2.4 有效权重/日程与 bank

- `innovation_stats.jsonl` 显示有效权重与日程符合 pulse 设计：
  - I2：`i_weight_eff` 非零 55 个 epoch（5–59），epoch5=0.01、epoch9=0.05，epoch10–29 稳态 **0.05**，epoch54=0.01、epoch55=0.00833、epoch58=0.00333、epoch59=0.001667，epoch60 起为 0；`innovation_stats.jsonl` I2 第 6 行（epoch5）与第 11 行（epoch10）。
  - E2：`e_weight_eff` 非零 50 个 epoch（10–59），epoch10=0.01、epoch14=0.05，epoch10–29 稳态 **0.05**，epoch59=0.001667；teacher 损失（`e_teacher_loss`/`e2_teacher`）在 epoch5–59 均非零且**未乘 pulse 权重**（`models/engine.py:367-370`），epoch5–9 仅 teacher 项、学生权重为 0。E2 `innovation_stats.jsonl` 第 6 行（epoch5）有 `e2_teacher=2.3939`、`e2_student≈9.62e-6`（学生未激活，但 stats 已计算）。
  - B：所有创新权重为 0，所有 i2/e2 统计为空/0。
- I2 bank：`ictpd_bank_sha=fbe9987…` 与 meta 内 `train_list_sha256`/`encoder_weights_sha256` 对齐 split/encoder；但本地无 bank 文件，无法独立校验文件内容 SHA；`created_utc=2026-12-14T12:20:58Z` 早于 Run2 训练启动（2026-12-15 13:59），说明资产是预先构建并在 `prepare_bank.sh` 中复用/校验，`fresh_fit: true` 在代码中表示“fresh 运行用当前初始化 student 初始化 reference encoder”（`models/train.py:269-273, 535-537`），不是“本轮新建 bank”。这属于命名易误读而非配置矛盾，但记录应明确 bank 是复用资产。
- 部署复杂度：三臂 `deploy_params=2,894,018`、`flops=1,062,109,184` 相同；I2 `train_params=5,124,386`（含 2,223,872 冻结 reference/bank 参数，trainable 2,900,514）；E2 `train_params=2,899,805`（teacher 5,787 参数）。部署侧不增加参数/FLOPs，但训练侧参数量不同，配对训练 RNG/内存行为并不能等同。

---

## 3. 选择与验证审计

### 3.1 模型选择/验证协议

- 三臂 config/summary/train_log 均显示 `protocol=strict`、`eval_split=val`，每 epoch 做 val（`eval_every=1`），200 个 epoch 连续，summary 均 `test_pending: true`（B `summary.json:30-31`；I2 `summary.json:134-135`；E2 `summary.json:30-31`），本地无 test metrics/test 报告。**本地证据支持“选择仅使用 val，未产出 test 结果”**。
- 每臂 best checkpoint 由 val F1 最大者保存（`models/train.py:678-686`；best F1 与 CSV 的 argmax 一致，best_epoch 分别 12/124/16）；best checkpoint 路径与 SHA256 记录在 summary 中（B `summary.json:8-9`、I2 `summary.json:8-9`、E2 `summary.json:8-9`），三臂 SHA 分别 `4870bb16…`、`d062e94f…`、`476a4ca6…`。但本地无权重文件，SHA 仅能与 summary/config 文本互证，不能独立重算。
- 记录声称“未访问 test”，本地无 test 产物与之相符；但无 server 访问，不能排除未落盘的 test 读取行为。评分工具 `models/test.py` 在 strict 下拒绝 last 仅用 best（`models/test.py:136-138`），threshold sweep 仅允许 val（L114–115），`test_one.sh`/`test_all.sh` 绑定 manifest 与 sha；这降低误用风险，但直接调用 `models/test.py --split test` 仍可能绕过 manifest（见 §5 E5）。

### 3.2 性能结果与预注册门

| 指标 | B | I2 | E2 | I2−B | E2−B |
|---|---:|---:|---:|---:|---:|
| best epoch | 12 | 124 | 16 | — | — |
| Best Val F1 | 0.8143904932 | 0.8128651398 | 0.8128553766 | **−0.00152535（−0.1525pp）** | **−0.00153512（−0.1535pp）** |
| Best Val IoU | 0.686896 | 0.684729 | 0.684715 | **−0.2167pp** | **−0.2181pp** |
| tail20 F1（epoch180–199 均值） | 0.7939031 | 0.80093175 | 0.7994141 | +0.7029pp | +0.5511pp |
| last F1（epoch199） | 0.792194 | 0.801666 | 0.799195 | +0.9472pp | +0.7001pp |
| drop（best−tail20） | 2.05pp | 1.19pp | 1.34pp | — | — |

- 数据来源：B `train_log.csv:14`（epoch12）、`:201`（epoch199）；I2 `train_log.csv:126`（epoch124）、`:201`；E2 `train_log.csv:18`（epoch16）、`:201`；summary 与 CSV 在 6 位小数范围内一致（工具容差 1e-6）。tail20 为本审计按 epochs 180–199 重算；与记录 §4.1 的 0.793903/0.800932/0.799414 一致。
- 预注册性能门（记录 §1.2）：Best Val F1 Δ≥+0.5pp、IoU 同向、ΔTail20≥−0.3pp。**I2/E2 均在 Best F1 与 IoU 两项失败**（IoU 明显下降），只有 ΔTail20 为正；因此性能门 **FAIL**。单 seed 下 +0.55~+0.70pp tail20 不足以称为统计稳定收益，且其与 drop 缩小同时出现，可能反映后期曲线/训练末段行为，不能替代 Best F1 门。
- 记录 §4.2 的 “−0.1525pp/−0.1535pp、−0.2167pp/−0.2181pp、+0.7029pp/+0.5511pp” 与本地数据一致；“epoch59/60 未见异常”与 CSV（B 0.798486/0.798010；I2 0.788073/0.798759；E2 0.800052/0.804507）一致，但仅说明该两 epoch 无跳变，不能支撑机制有效的结论。

### 3.3 实验设计缺口与可/不可声称的结论

未运行项：controls（I1P、E1P、I2_MATCH、I2_NOINTERV、I2_NOPRED、E2_MATCH、E2_NOCF、E2_WEIGHT）、seeds 43/44、joint IE2、cross 数据集、freeze、test，全部未运行；Run2 只有 SYSU seed42 单 seed、单数据集。`Run2_plan.json` 中 controls/seeds/joint/cross/freeze 均 `approved=false` 且 runs 为空（screen 只有 B/I2/E2 三条预注册）。

**已确定证伪/不可声称（definitely falsified / cannot claim）**：
1. “ICTPD v2 或 ECSR v2 在 Run2 screen 上得到 ≥+0.5pp Best Val F1 提升（或 IoU 同向提升）”——三臂实测为负，门失败。
2. “机制通过/机制有效/教师修复或选择器已证明有效/ECSR accepted precision >90%”——无有效冻结诊断；且 E2 训练日志统计的 accepted precision≈28.2%，直接与 >90% 声明矛盾（见 §4.3）。
3. “Run2 结论可推广到 LEVIR/WHU/CDD、其他种子、joint 或‘稳定提升’”——单 seed/单数据集/无对照，不可外推。
4. 任何基于 tail20 的“晚期稳定性提升”若被表述为机制收益或性能通过，同样不成立（虽 ΔTail20 为正，但非预注册主门、单 seed、且与 Best F1 下降并存）。

**尚未证明（unproven）**：
1. 机制“完全无效”——正式机制诊断缺失、无对照臂，且 I2/E2 实现与日程仍有缺陷；只能说不支持任何正面声明。
2. 预注册阈值过严或 teacher 失败已被证明——诊断缺失时因果归因不成立；E2 训练日志虽示警，但那是训练集窗口统计，不是冻结 val 门，仍需正式诊断。
3. 机制是否对 tail20/收敛稳定性有真实、可复现的贡献——单 seed 且无 controls，不能判断。
4. “全部机制门失败”的最终定论——正式证据不完整；目前能说“正式门未通过（缺证据/无效文件），且已有反向训练日志信号”。

**记录中的措辞**：记录 §4.2 已正确写明性能门失败、机制门待补，没有发现“机制已通过”的直接表述；但 §4.1 表格只列训练完成/数值，没有明确的门控状态与“stub 非证据”标记，也没有初期/后期训练日志的 ECSR 反向统计。本次已在记录 §4.2 追加审计补注（不改写原历史），并修正 §2.1 的技术描述偏差（§5）。

---

## 4. 机制证据审计

### 4.1 诊断产物现状（正式机制证据缺失/无效）

- B：`outputs/v1_tier/Run2_B_sysu_seed42_strict/SYSU-CD-256/diagnostics_val_best.json` 692 B，是 `tools/diagnose_v2.py` 失败处理写出的 error stub（`tools/diagnose_v2.py:1025-1054`），关键字段：`seed: null`、`epoch: null`、`checkpoint_sha256: null`、`num_images: 0`、`total_pixels: 0`、`mode: {}`、`errors: ["config.json not found next to checkpoint: /share_datasets/.../Run2_B_sysu_seed42_strict/SYSU-CD-256/config.json"]`、`main/ictpd/ecsr: null`（stub 第 6–21 行）。**不是机制证据**。
- I2/E2：本地没有 `diagnostics_val_best.json` 或 `diagnostics_val_last.json`；三臂都没有 `Run2_screen_report.json`。因此 `summarize_v2_val.py::validate_diagnostics_file`（L1527–1702）对 B 会因 `errors` 非空及 null 字段判定 invalid，对 I2/E2 判定 missing；`evaluate_mechanisms_for_run`（L1705–1765）只能得到 mechanism gate fail/missing。任何“机制通过”声明都无冻结证据支持。
- 修复：`fb8bc6f` 在 `run_diagnostics`（`tools/diagnose_v2.py:704-752`）加入 config 路径回退（checkpoint 旁找不到时找 `Path(args.output).resolve().parent / "config.json"`）；本地代码已有该修复（行号以 HEAD 为准），但**审计无法验证服务器是否已部署该 commit、补跑是否成功**；记录 §4.2 的待办仍应执行。
- 诊断工具本身的能力缺口（影响后续门控解释）：`cf_edit_consistency` 对 v2_full/v2_match 直接写 `True`（`tools/diagnose_v2.py:573`），不是实测；`DIST_CAP=50000`（L58）对每类分布做上限子采样，cap 需在报告中披露（影响 AUROC/分位数精度）；没有按单个 gate 条件的拒绝率分解、没有阈值扫描曲线（仅 spec 要求诊断）、没有按 Add/Remove 分开的 precision/coverage；`_ScaleAccumulator` L488–490 的 `photometric_response` 仅记录 `excess_aug_minus_eval` 分布，不包含记录 §2.1 所称的“光度强度 0/.5/1 响应”。这些是工具/文档缺口，与“诊断未运行”问题分开。

### 4.2 I2（ICTPD v2）训练日志统计

来源：`outputs/v1_tier/Run2_I2_sysu_seed42_strict/SYSU-CD-256/innovation_stats.jsonl`，有效窗口 epochs 5–59（55 行，`i2_active=true`）；稳态窗口 epochs 10–29（20 行）。下为每 epoch 的汇总均值（I2 innovation_stats 第 6 行 epoch5、第 11 行 epoch10；CSV 对应 `i2_*` 列有 55 行非空，本审计抽查 `i2_pred`/`i2_common`/`ictpd_loss`；B 相关列全空）：

| 统计键 | 有效窗口均值 | min | max | epoch59 | 稳态 10–29 均值 |
|---|---:|---:|---:|---:|---:|
| `i2_pred` | 0.5352008751 | 0.5199677547 | 0.8454074756 | 0.520754751 | 0.5321424175 |
| `i2_common` | 0.0722306273 | 0.0654887629 | 0.1553899525 | 0.0668984684 | 0.0723512554 |
| `i2_rank` | 0.1125568730 | 0.0853932228 | 0.1509217466 | 0.0932278319 | 0.1289390215 |
| `i2_inv` | 0.0041367380 | 0.0038329909 | 0.0061525252 | 0.0041178588 | 0.0040915985 |
| `i2_evidence` | 0.0643721671 | 0.0366859752 | 0.1223158719 | 0.0366859752 | 0.0792330941 |
| `ictpd_loss` | 0.2588938737 | 0.2342347126 | 0.3828628537 | 0.2343606621 | 0.2693629945 |
| `i2_stable_n` | 11,758,451（恒定） | 11,758,451 | 11,758,451 | 11,758,451 | 11,758,451 |
| `i2_changed_n` | 3,281,234（恒定） | 3,281,234 | 3,281,234 | 3,281,234 | 3,281,234 |
| `i2_gs_n` | 2,502,972.964 | 2,397,975 | 4,101,073 | 2,526,251 | 2,417,050（约） |
| `i2_gc_n` | 2,795,029.091 | 1,355,440 | 2,848,449 | 2,833,245 | 2,828,380（约） |
| `i2_excess_stable_sum` | 6,197,255.391 | 2,103,030.75 | 6,422,703.056 | 6,245,567.927 | 6,347,560（约） |
| `i2_excess_changed_sum` | 4,039,216.016 | 1,700,577.553 | 4,144,613.145 | 4,091,615.298 | 4,103,100（约） |

- 由计数可推：有效窗口 gated stable 占 stable = 21.29%（稳态 20.56%）；gated changed 占 changed = 85.18%（稳态 86.20%）——这只是**训练日志中的 GT 门内计数**，不是冻结 val 诊断，也不是 raw AUROC。`i2_excess_stable_sum/stable_n` 均值约 0.5270，`i2_excess_changed_sum/changed_n` 约 1.2310；未记录分位数/原始分布，不能从这些聚合值得到 raw AUROC 或验证门控判别性。
- **无法验证项目**：raw excess AUROC（spec 门要求 changed raw excess AUROC ≥0.60）、per-scale（stage2/stage3）覆盖/精度、门控拒绝原因分解、原型使用/熵、光度响应、feature ablation、干预效应。`ICTPDV2.forward` 确实计算并返回每尺度键 `i2_{stage}_{name}`（`models/innovations/ictpd_v2.py:443-454`），但 `train.py` 只记录 `INNOV_CSV_FIELDS` 中的聚合键（`models/train.py:747-778`），所以训练日志/CSV 没有 per-scale 值（本审计统计也确认 `innovation_stats.jsonl` 无 `i2_stage2_*`/`i2_stage3_*`）。I2 中旧的 `ictpd_*` 统计键全为 0/空（只有 `ictpd_loss` 有值），与 Run1 统计不兼容；`ecsr_*`/`e2_*` 均为 0/空。
- I2 的 grads（`grad_diag.jsonl`，仅 4 个采样点：epoch 5/10/30/59 的第 0 步；见 `models/engine.py:390`）：(main_grad_norm, innovation_grad_norm, cos) 分别为 (7.8512, 0.000603, −0.05996)、(5.9415, 0.023541, 0.46670)、(5.0297, 0.021829, 0.36294)、(3.7170, 0.0004394, 0.32330)。`innovation_grad_norm` 为所有 ictpd 参数梯度的集合范数、且不含 teacher loss；没有 predictor/common/rank 分项，也没有按尺度的梯度，采样仅有单步。**不足以证明机制产生有效学习信号，也不能用于“机制通过”论证。**
- **结论**：I2 无冻结机制证据；训练日志只能说明 aux loss 数值量级低（i2_inv≈0.004、i2_evidence≈0.064 等）、门内计数存在，但无法计算 AUROC/覆盖门/精度；“机制通过”为无证据声明。仅凭 I2 best epoch 124、last epoch 199（均 > teacher 停止的 epoch60）可知：best/last 的离线诊断也只能反映冻结 aux 在 student 漂移后期的状态，不能作为 active-window 证据（Run3 规范要求的在线 epoch10/30/59 诊断在 Run2 完全缺失）。

### 4.3 E2（ECSR v2）训练日志统计

来源：`outputs/v1_tier/Run2_E2_sysu_seed42_strict/SYSU-CD-256/innovation_stats.jsonl`。注意：`e2_*` 统计在 epochs 5–59 均被计算/记录（55 行），但 `e2_student_active` 仅 epochs 10–59（50 行，`e_weight_eff>0`）；epochs 5–9 学生损失不计入总 loss，仅 teacher 权重参与（`models/engine.py:367-370`、`models/model.py:215-217`）。下表“有效窗口”按 `e2_student_active` 的 50 个 epoch（10–59）统计（student 激活窗口），便于与门比较；其中 `e2_teacher` 均值 1.2107 也只覆盖 10–59，若含 5–9 则更高（5–9 的 e_teacher_loss 从 2.3939 降到 1.4680）。

| 统计键 | 有效（student on）均值 | min | max | epoch59 | 稳态 10–29 均值 |
|---|---:|---:|---:|---:|---:|
| `e2_teacher` | 1.210695752 | 1.107948963 | 1.435659513 | 1.107948963 | 1.297237976 |
| `e2_cf` | 1.082016806 | 0.9731732155 | 1.323270222 | 0.9731732155 | 1.174813145 |
| `e2_student` | 0.1666220323 | 0.1067888841 | 0.1985521247 | 0.1985521247 | 0.1429635897 |
| `e2_fixed_n` | 1,446,856.16 | 1,345,750 | 1,525,478 | 1,378,131 | 1,483,422.45 |
| `e2_damage_n` | 3,680,991.04 | 2,977,678 | 4,014,169 | 4,014,169 | 3,433,446.45 |
| `e2_correct_n` | 769,013,804.3 | 753,938,827 | 775,666,107 | 775,666,107 | 763,114,053.6 |
| `e2_correct_fg_n` | 159,764,668.2 | 152,942,047 | 162,660,287 | 162,660,287 | 157,125,969.2 |
| `e2_correct_bg_n` | 609,249,136.1 | 600,996,780 | 613,005,820 | 613,005,820 | 605,988,084.4 |
| `e2_damage_fg_n` | 116,290.48 | 407 | 248,393 | 248,393 | 43,076.45 |
| `e2_damage_bg_n` | 3,564,700.56 | 2,976,371 | 3,765,776 | 3,765,776 | 3,390,370 |
| `e2_acc_add_n` | 4,937,190.28 | 4,321,591 | 5,036,091 | 5,002,073 | 4,841,995.25 |
| `e2_acc_remove_n` | 190,656.92 | 937 | 390,227 | 390,227 | 74,873.65 |
| `e2_add_n` | 4,654,509.52 | 3,890,632 | 6,018,302 | 3,890,632 | 5,264,340.7 |
| `e2_remove_n` | 5,365,081.14 | 4,359,243 | 6,484,009 | 4,359,243 | 6,021,003.3 |
| `e2_struct_fixed_n` | 1,420,257.64 | 1,339,619 | 1,505,154 | 1,339,619 | （稳态结构覆盖 13.00%） |

由上述训练日志聚合可得（**仅训练日志窗口，不是冻结 val 机制门**）：
- accepted precision = fixed/(fixed+damage) ≈ **28.22%**（1,446,856/5,127,847；稳态 10–29 约 **30.17%**），远低于 90%；
- net_gain = fixed − damage ≈ **−2,234,135 像素/epoch**（稳态约 −1,950,024），为负；
- damage_fg_rate = 116,290/159,764,668 ≈ **0.0728%**（稳态 0.0274%）≤0.5%（通过）；
- damage_bg_rate = 3,564,701/609,249,136 ≈ **0.5851%**（稳态 0.5595%）**>0.5%（不通过）**；
- structural_coverage = struct_fixed/(add+remove) ≈ **14.17%**（稳态 13.00%）≥5%（通过，但注意 coverage 定义见下）；
- epoch5（学生未激活，仅 teacher）：fixed 215 / damage 786 → accepted precision 21.48%；epoch59：damage_bg_rate 0.6143%。
- **即使把这些训练日志近似当作机制门参考，ECSR 也有三项不通过（accepted precision、net_gain、bg damage rate）；“accepted precision≥0.90 / 净收益为正”的声明被现有日志直接反驳。** 正式冻结 val 诊断仍缺失，故报告只能作为“已示警/不支持机制通过”的证据，而不是替代正式门。
- 额外发现：`e2_acc_add_n` 均值（4.937M）大于 `e2_add_n` 均值（4.655M），50 个 student-active epoch 中有 **36 个**出现 `acc_add_n > add_n`（例如 epoch24：add 4,959,697 / acc_add 4,991,355）。原因是 `accepted_actions`（`models/innovations/ecsr_v2.py:75-80`）只按 `~P`/`P` 与 q 阈值定义接受，不要求像素属于 `real_structure` 的结构候选（结构候选为 `add`/`rem`，含 safe/边界条件）；而 stats 的 `e2_acc_add_n=(ga & V).sum()`（L195）、`e2_acc_remove_n=(gr & V).sum()` 统计全部有效像素上的接受，student loss 则仅对 `pa=ga & add`/`pr=gr & rem` 监督（L85–88）。这导致“accepted 统计/精度/损害”和“结构覆盖”的分母/分子口径不一致，`fixed/damage` 包含非结构像素上的动作；Run3 必须先明确并统一 accepted 动作的像素域（结构候选 vs 全部有效像素），并在日志/诊断中使用同一口径。当前 `e2_acc_add_n>e2_add_n` 作为口径不一致的直接证据，不足以单独判定算法失败，但必须修复。
- 缺失的 ECSR 证据：冻结 val 的 accepted_precision/net_gain/FG-BG damage/结构覆盖（当前全缺）；按 Add/Remove 分开的 precision/coverage（日志只有混合 fixed/damage，没有 per-action fixed/damage）；阈值 q∈{0.5,…,0.9} 的 precision–coverage 曲线（spec 要求诊断，现有 diagnose 无此曲线）；selector 训练曲线/校准统计；teacher 参数或梯度健康度；早期 epoch5–9 学生未激活时的统计若用于 active-window 统计需显式过滤。`ecsr_v2.py` 中 q 接受阈值 0.90 与 margin 0.30 是硬编码（L78–79），与 spec 的门控诊断一致但阈值本身不能在 val 上调（记录已注意），其是否过严只能由 Run3 诊断/控制实验回答。

### 4.4 机制证据的正确表述

1. Run2 的 ICTPD/ECSR 机制门**没有有效完成**（B stub + 缺 I2/E2），不能写“机制通过”“机制有效”“教师修复率高（>90%）”或“选择器精度 >90%”。
2. 训练日志的 E2 数字（accepted precision≈28%、net_gain 负、bg damage≈0.56–0.59%）是对机制有效性的**反向训练窗口证据**；它们不是冻结 val 的预注册门，但足以要求停止任何乐观解读。
3. I2 训练日志只有聚合 loss/计数，无 AUROC/分位/每尺度；`i2_gs_n/i2_stable_n≈21%`、`i2_gc_n/i2_changed_n≈85–86%` 仅是门内单元比例，不能当作 raw AUROC 或门通过。
4. 由于三臂在 epoch0–4 已存在差异、只有 seed42、无 controls，即便后续任何机制数字转正，也不能把约 0.15pp 的性能差归因于 v2 机制；需要在 Run3 用 arms 设计、同 commit 和 controls 重新验证。
5. I2 最佳 epoch124/last199 与 E2 last199 均在 teacher 停止（60）之后；补跑 best/last 诊断只能说明“冻结 aux 在 student 后期状态”，不能证明 active-window 机制有效。Run3 必须实现在线 epoch10/30/59（及 active 窗口）诊断。

---

## 5. 代码/工程问题清单（按影响排序）

| ID | 级别 | 位置/证据 | 问题与影响 | 要求修复/建议 |
|---|---|---|---|---|
| E1 | 高（机制证据有效性问题） | Run2 输出：B `diagnostics_val_best.json:6-21`；I2/E2 无诊断 JSON；`tools/summarize_v2_val.py:1527-1765` | 正式机制证据缺失/无效，机制门无法判定；B 的 692B stub 为失败 JSON，却被写入正式诊断文件名，易误引用；本地/服务器仍保留该文件。 | 立即隔离 stub（服务器命令见记录 §4.2/§6；不要删除证据链），重跑前记录 sha256；补跑前确认 `fb8bc6f` 已上传服务器；补跑后校验 `num_images=4000`、`errors=[]`、seed/epoch/ckpt sha 与实际一致。 |
| E2 | 高 | `tools/diagnose_v2.py:1025-1054`；输出 stub 字段 | 失败路径把错误 JSON 写到目标文件而不加 `.error` 后缀，后续运行可能覆盖/续用；`summarize_v2_val.py` 能拒收 error stub（好），但人工易误读；stub 没有时间/命令字段。 | 失败时写入 `*.error.json`（或保留 stub 但要求先隔离/带 `status:"error"` 标记）；报告生成器显示“diagnostics pending/failed”；在引用路径中禁止 stub。 |
| E3 | 高 | `tools/diagnose_v2.py:58, 357-505, 508-580, 573` | 诊断能力/口径不足：DIST_CAP=50000 子采样未在输出标注精度（影响 AUROC/quantile）；`cf_edit_consistency` 硬编码 True；无单条件 gate 拒绝分解、无阈值曲线、无 per-action Add/Remove precision/coverage；`photometric_response` 仅有 excess_aug−eval 分布，没有 0/.5/1 强度或 feature ablation。 | Run3 诊断工具如实输出采样率/置信区间；把 CF 一致性改为实测；补 per-action、门控拒绝原因、阈值曲线（仅诊断不调参）、强度/干预矩阵；不要声称不存在的指标。 |
| E4 | 高 | `models/innovations/ecsr_v2.py:75-90, 195-196`；`models/innovations/ecsr.py::real_structure`；E2 `innovation_stats.jsonl`（36/50 epoch `acc_add_n>add_n`） | accepted 动作统计范围（全部有效像素）与结构候选定义不一致：`ga/gr` 不要求 `add/rem` 结构候选，stats 用 `ga&V`/`gr&V`，student loss 用 `ga&add`/`gr&rem`；导致 accepted precision/damage 与 structural coverage 口径混杂，且接受动作可能落在非结构/近 ignore 区域。 | 统一 accepted 动作的像素域：若门面向所有有效像素，则 structural coverage 与 accepted precision 分开报告并明确分母；若面向结构候选，则 `accepted_actions` 应限制在 `add/rem`（及 safe）域。加单元测试断言子集关系（如按选定口径 `acc_add<=add`）与日志字段一致。 |
| E5 | 高 | `models/engine.py:227-267, 390-393`；`models/train.py:667, 779-782`；B 无 `grad_diag`，I2 仅 4 条，E2 仅 3 条 | 机制梯度诊断极稀疏且不完整：只在 step0 且 epoch∈{5,10,30,59,60} 采样（epoch60 因 innovation_active=false 实际无条目）；只统计 main vs 全部 ictpd/ecsr 参数集合范数，不计 teacher loss，无 predictor/teacher/selector 分项；B 完全无。 | Run3 每个记录 epoch 至少 step0 记录 main/aux/各模块（ictpd predictor/reference、ecsr teacher/selector）梯度范数与 cos；覆盖 ramp、稳态、衰减；engine 记录 teacher loss 与 student loss 的梯度；active-window 在线判据。 |
| E6 | 高 | `models/innovations/ictpd_v2.py:443-454`；`models/train.py:747-778`；I2 `innovation_stats.jsonl` 无 `i2_stage2_*`/`i2_stage3_*` | 每尺度 ICTPD 统计已计算但未落日志（CSV/JSONL 只记聚合），无法验证 spec 的 per-scale changed coverage≥1% 与尺度特异失败；旧 `ictpd_*` 键在 I2 中全为 0，易造成“机制统计缺失”误读。 | 将每尺度键（`i2_stage2_*`, `i2_stage3_*`）纳入正式日志/报告；保留旧键时明确弃用并在文档注明；Run3 summarize 强制要求 per-scale 证据。 |
| E7 | 中—高 | `models/train.py:678-686, 779-782`；三臂无 epoch10/30/59 checkpoint；`models/train.py:802-837` | 仅保存 last.pth 与 best；无确定性 epoch 快照/诊断；I2 best124/last199、E2 last199 都在 teacher 停止后，事后离线诊断不能验证 active-window 机制；summary 缺 `git_commit`/`impl_version`/config SHA，best SHA 仅在日志完成后重算。 | Run3 实现 epoch10/30/59（及 ramp/稳态/衰减点）固定 val 子集在线诊断并保存（不保存全量中间 ckpt，或仅保存诊断状态）；summary/config 增 config_sha/commit/impl_version/环境；保证 checkpoint args 与 config 同源哈希。 |
| E8 | 中—高 | `tools/summarize_v2_val.py:296-453, 570-755`；`tools/build_v2_freeze.py:147` | 绑定校验不完整：不校验 LR/wd/min_lr/warmup/clip/eval_every/no_amp/optimizer/commit/impl_version/实际 encoder 文件 hash；summary 与 config 没有共同 config hash；`validate_config` 仅凭 config 中部分字段和 summary 自报数值；错误 LR 或 commit 的 Run2 仍可能通过自动校验。 | 给 config 计算 canonical SHA256（排除 output/run 等路径/时间字段），写入 summary 与 checkpoint args；`validate_config/validate_summary/inspect_checkpoint` 校验完整 C1 超参、优化器类型/参数组、commit/impl_version（至少警告/严格模式拒绝不一致）；冻结时记录 config_sha 并交叉校验。 |
| E9 | 中—高 | `models/train.py:504-521`（L507 非 strict 排除 commit/impl；L512-515 ckpt keys 始终排除 commit/impl/encoder hash/split） | resume 时 config 与 ckpt 的 commit/impl 解耦：strict resume 比较 config 时包含 commit/impl（L508），但 checkpoint args 对比刻意排除 `git_commit`/`impl_version`（L515）；非 strict 连 config 比较都排除。可在不同代码 commit 间恢复训练而不报错，损害可复现性。 | Run3 resume 强制要求 commit/impl_version/encoder/bank/schedule 全等，除非显式 `--allow-code-change` 并记录；resume 失败应拒绝而不只是 warning；写入审计日志。 |
| E10 | 中—高 | `models/engine.py:21-25`；Run2 三臂 epoch0–4 指标差异；三进程并行 | 无确定性控制（未设 cudnn.deterministic/benchmark、未固定并行调度），同 seed 三臂在 epoch0 已不同；虽未改 C1 recipe，但机制臂与 B 的微小差异无法干净归因；不能称“严格配对”。 | Run3：同 commit 重训 B 与各臂；如串行/并发不可避免，需记录每臂 GPU 共享情况、使用 `torch.use_deterministic_algorithms`（若算子在 CUDA 上可用）或至少固定单进程独占 GPU；声明真零假设非配对误差；controls 设计需考虑非确定性。 |
| E11 | 中 | `models/train.py:737-778`；`models/engine.py:427-439`；E2 epoch5–9 | 计数/统计输出语义不完全自洽：B 的 i2/e2 列为空（无 stats），I2 的 i2_* CSV 有 55 行但旧 ictpd_* 为空/0，E2 的 e2_* 在 student 未激活 epoch5–9 已记录；E2 `loss` 包含未乘 pulse 的 teacher loss，而 B/I2 不含，跨臂 loss 列不可直接比较；`e2_acc_add_n` 与 `e2_add_n` 口径不一致（见 E4）；无 `peak_reserved_mb`。 | 用明确列区分 `e2_student_active`/`teacher_active`、`main_loss`/`teacher_loss`/`weighted_aux_loss`/`total_loss`；不活跃窗口字段留空或标 null 而不是 0；文档给出 loss 定义；加入 `peak_reserved_mb`。 |
| E12 | 中 | `tools/summarize_v2_val.py:65-78, 2069-2098` | 门语义细节：`IOU_DELTA_MIN=0.0` 接受 IoU 差为 0（“同向提升”若要求严格 >0 则有缝隙；Run2 不受影响因均为负）；tail20 仅阈值 −0.3pp，且只计算 best−tail20 drop 作为警告，不控制多臂/多重比较；seed overfit 检查只在 seeds 阶段，不覆盖单 seed screen 的结果外推。 | 明确预注册：IoU 是否严格要求 >0；对 screen 报告同时给出 drop、last、tail20 与置信度/无种子重复的限制；避免把 warning 当作通过线。 |
| E13 | 中 | `train_scripts/v1_tier/Run2/README.md:111-113` vs `docs/experiments/v1_tier/Run2_plan.json`（screen approved=true） | 批准语义文档不一致：README 说模板 screen 初始 approved=false 仅参照，实际 plan screen 已 true；工具对 screen 存在 fallback（预注册 screen 即使 plan 未批准也放行），且 `train_one.sh:18-19` 仅对非 SYSU:42:B/I2/E2 调 `--check-run`；直接调用 `models/train.py` 可绕过所有 plan/审批检查。审批属于流程性而非技术强制。 | Run3 统一 plan 模板/README/工具行为：screen 预注册是否需批准写入唯一来源；删除未批准 fallback 或在报告中显式标记；在 Python 入口也校验 plan（或强制仅允许脚本入口）；保留人工审批记录与时间戳。 |
| E14 | 中 | `models/test.py:43-50, 114-138`；`test_one.sh`/`test_all.sh`；`build_v2_freeze.py:57, 347, 456, 603` | test gating 主要在脚本/manifest 层；直接运行 `models/test.py --split test` 对任意 best checkpoint 仍可能出 test 指标（只限制 strict 下不能用 last、threshold sweep 仅 val）；freeze 检查较完整（plan/evidence/stage reports/diagnostics/best-last/entry/checkpoint args/文件 sha/test JSON），但 `inspect_checkpoint` 同样漏检 LR/optimizer 等，且 `test_all` 依赖脚本 APPROVED 而非 test.py 内部校验；无服务器 test 访问证明。 | Run3 在 `models/test.py` 内强制检查 freeze manifest/hash（或把 test 指标生成为仅 manifest 允许的唯一通道）；测试 `--split test` 被拒绝除非 manifest；freeze 增加 config_sha、完整 C1 超参、诊断 schema/active-window 验证。 |
| E15 | 中 | Run2 记录 §2.1 行 49（诊断能力）、行 42（CSV 空值）、行 44（teacher_loss 键名）、行 41（ECSR stats“率”）、行 50（“十二个脚本”）；行 40（per-scale stats） | 记录存在与代码/产物不一致的描述（详见 §6 与记录 §5 审计条修正）：`diagnose_v2.py` 未实现“光度强度 0/.5/1、feature ablation”，CF 一致性为硬编码；`InnovationStats` 为无键时 CSV 留空，0 值并非一律留空；模型返回键是 `teacher_losses` 不是 `teacher_loss`；ECSR v2 stats 只给计数，率由诊断/汇总计算；`train_scripts/v1_tier/Run2/` 实为 11 个 `.sh` + README（共 12 文件）而非“十二个脚本”；per-scale `i2_*` 键只在模块中返回，未落日志。 | 已在 `Run2_设计与执行记录.md` §2.1/§4.2 做勘误并在 §5 记录；Run3 文档只写已验证实现/日志字段，不写未实现能力。 |
| E16 | 低—中 | 本地 `outputs/v1_tier/Run2_*` 未跟踪；`outputs/_smoke/.../smoke_report.json` 工作树被改；工作树含 Run3 未提交改动；记录 §2.2 历史测试数字 | 审计可复现性依赖工作树状态：`git status` 脏，smoke report 本地被改，无法从当前树重放 Run2 的 87 passed 声明；Run2 raw logs/诊断尚未按规范同步 GitHub（本地出现但未跟踪）；记录 §2.2 的测试结果未被本审计独立复跑。 | Run3 开始前同步/提交 Run2 产物（config/summary/complexity/train_log/innovation_stats/grad_diag/实际 best-last 权重或哈希），分开 clean commit；记录测试命令与 commit/sha；不要依赖历史未复现数字。 |
| E17 | 低 | `models/innovations/ictpd_v2.py:94-114, 258-267, 300-306`；`models/innovations/ecsr_v2.py:50-62, 78-79` | 机制设计本身的既知风险（spec §1 已列）：ICTPD 的 GT stable/changed 硬阈值（y≤0.05/y≥0.5）排除 mixed/small/boundary，多个 hard gate（r≥0.7、se≤1、excess 阈值）可能压低覆盖与梯度，`covered_mean` 分母为全部 base 候选导致梯度被覆盖稀疏性缩放，predictor 与 student 共享梯度、clean/aug BN 差异；ECSR q≥0.90 + margin≥0.30 可能过拒、teacher 与 student 分布差、`sparse_student_loss` 分母为全部结构候选（非接受子集）使有效监督被稀释。这些不是 Run2 实现错误，而是 Run3 v3 设计必须针对的根因；Run2 日志的 E2 接受精度低、I2 门内占比等与这些风险方向一致，但因无诊断不能断言因果。 | Run3 按 spec 的 v3 设计修复（小 EvidenceRouter、连续 reliability、统一/正确分母、teacher 独立/不反传、students 只在接受子集加权、在线诊断与对照）；不要用 Run2 结果反推阈值。 |

补充：`models/test.py` 的 `--verify-deploy` 在 formal run 中比较部署模型与完整模型输出（`models/test.py:152,182`），但记录提到“使用真实 val 样本”（不是 test）——本地工具确实以 val 样本做部署一致性验证，设计合理；`build_v2_freeze.py` 的 `world_size` 检查为 `req_eq("world_size", 1)`（L806），与本轮单 GPU 约束一致。

---

## 6. 风险与 Run3 启动前修复建议（按优先级）

### P0（不完成不得把 Run3 证据当作“机制验证”）

1. **正式机制证据补跑与隔离（负责人：lead + server runner）**：
   - 隔离 `Run2_B.../SYSU-CD-256/diagnostics_val_best.json`（692B stub，SHA256 `24b2528f...`），不要直接删除。服务器建议命令（相对输出根 `/home/yqwang/outputs/TIER-CD/v1_tier/Run2_B_sysu_seed42_strict`；若实际同步根不同，按记录 §6 的 `--source-abs` 调整，不声称已执行）：
     ```bash
     cd /home/yqwang/outputs/TIER-CD/v1_tier/Run2_B_sysu_seed42_strict
     mkdir -p Run2_artifacts/quarantine
     sha256sum SYSU-CD-256/diagnostics_val_best.json \
       | tee Run2_artifacts/quarantine/diagnostics_val_best_692B_stub.sha256
     mv SYSU-CD-256/diagnostics_val_best.json \
        Run2_artifacts/quarantine/diagnostics_val_best_692B_stub.json
     ```
     （本地审计未移动任何 outputs 文件；本地副本保留原路径以维持证据索引。）
   - 确认服务器已同步 `fb8bc6f`；按记录 §4.2/§6 对 B/I2/E2 各补跑 `best` 与 `last` 诊断（优先 GPU1；若 GPU1 仍被 CASA 占用且规范禁止 GPU0，应等待而不是挤占），要求 JSON `errors=[]`、`seed=42`、`checkpoint_sha256` 匹配 summary、`num_images=4000`；然后运行 `summarize_v2_val.py --stage screen --output-root ... --plan ...` 生成 `Run2_screen_report.json`。
   - 明确备注：即使补跑成功，I2 best(124)/last(199)、E2 last(199) 都在 teacher/aux 活跃窗口外；这些只是“冻结后期状态”证据，不是 active-window 机制证据。不要把补跑结果表述为证明 active-window teacher/selector 有效。
2. **停止基于 Run2 的正面结论**：在 Run2 记录/报告/汇报中删除或明确降级任何“机制通过”“机制证据显示…”“accepted precision >90%”“tail20 提升所以更好”等表述；性能门 FAIL、单 seed、无 controls 的边界必须保留。
3. **Run3 在线/确定性诊断落地**：实现 epoch 10/30/59（及 ramp/稳态/衰减点）固定 val 子集在线诊断，保存完整 JSON/PNG+哈希，不依赖事后 best/last；恢复 RNG 状态不扰动训练；记录 teacher/predictor/selector 独立梯度范数与 cos、每尺度 ICTPD 统计、ECSR per-action/阈值诊断、CF 一致性实测、peak allocated/reserved。
4. **统计/口径修复**：统一 ECSR accepted 动作域（结构候选 vs 全部有效像素）；修正 `acc_add_n` 与 `add_n` 的包含关系/断言；明确 `e2_fixed/damage` 是否包含非结构像素；补齐 I2 per-scale 日志；把 teacher loss、加权 aux loss、total loss 分列；B/非活跃窗口字段明确 null/空而非 0 混用。
5. **绑定与可复现性加固**：config 增 canonical SHA 并写入 summary/checkpoint；`validate_config`/`validate_summary`/`inspect_checkpoint` 校验完整 C1 超参（LR/wd/min_lr/warmup/clip/eval_every/no_amp/optimizer/world_size）、commit/impl_version、encoder 文件 SHA、bank SHA；resume 对 commit/impl 不一致拒绝（或显式 override 并记录）。Run3 三臂使用同一 commit（或证明 inactive 分支等价）；固定 GPU 独占/记录并发；若要求可复现，开启并验证确定性设置。
6. **Run3 计划与审批一致性**：修复 README/plan/工具三处审批语义冲突；在 Python 入口或强制包装脚本层检查 plan 批准；freeze/test 在工具内校验 manifest/config_sha/完整诊断；`test.py --split test` 拒绝未冻结 checkpoint/非 manifest 入口。Run3 gates 以 Best Val F1≥B+0.5pp、IoU 严格同向、tail20≥B−0.3pp 重验（IoU 是否允许等于 0 需预注册明确），I2/E2 的对照臂（E2_WEIGHT 等）不得跳过。

### P1（影响证据质量/后续决策）

- 重新在 Run3 前跑一遍当前 commit 的完整 pytest + GPU smoke（不要引用记录的 87 passed/8-8）；为新增统计口径/审批校验/诊断 schema 加回归测试。
- 对 `tools/diagnose_v2.py` 输出加 `valid`/`status` 字段和失败落盘规则（失败写 `.error.json`）；`summarize_v2_val.py`/`build_v2_freeze.py` 继续拒绝任何带 errors/空 num_images/placeholder seed 的文件，并把诊断采样率/置信度写入报告。
- 记录 bank 资产 provenance 与复用时间（`created_utc` 早于训练；`fresh_fit` 语义写清），冻结时再次校验服务器 bank SHA 与 train_list_sha。
- 清理/标注本地脏工作树与未跟踪输出；Run2 全部 raw logs/diagnostics 按规范同步并在报告里记录 commit/sha；避免 Run3 开始时混用未提交改动。

### P2（记录/流程卫生）

- 在 Run2 记录中保留本次追加的审计证据索引、stub 隔离命令与“未完成机制门”状态；不要改写历史数值。
- 若后续要解释 I2/E2 差异，需先有 controls 和相同 commit 的重训 B；不要用单 seed 的 0.15pp 做机制因果结论。
- 保存失败/被拒的中间产物（stub 隔离副本、queued job logs）以便追溯，不要覆盖早期失败证据。

---

## 7. 审计证据索引

### 7.1 已读取文件（本地/代码）

- 规范与记录：`docs/已归档的想法和快照/v1_tier/TIER-CD_Run3_DSH.txt`（§1、§3、§7 及全文相关条目）、`docs/experiments/v1_tier/Run2_设计与执行记录.md`（132 行，审计前 SHA256 `1ba95cb3...`）、`docs/experiments/v1_tier/Run2_plan.json`、`docs/experiments/v1_tier/Run1_设计与执行记录.md`（记录/对照引用）。
- 代码（HEAD 4971dee / `.tmp/run2_head` 提取）：`models/innovations/ictpd_v2.py`（82–114、250–321、327–462、464–607）、`models/innovations/ecsr_v2.py`（45–133、145–206）、`models/innovations/ecsr.py::real_structure`、`models/innovations/common.py::InnovationStats`、`models/engine.py`（21–25、227–267、340–471、475–534）、`models/model.py`（130–138、154–233）、`models/train.py`（48、199–273、322–395、396–537、660–706、707–782、802–844）、`models/test.py`（43–52、81–115、136–182、202–205）、`tools/diagnose_v2.py`（58、74–80、345、357–580、704–752、820–885、1025–1054）、`tools/summarize_v2_val.py`（65–78、296–453、456–535、570–755、1086–1180、1312–1477、1527–1765、2069–2098、2292–2325、2889–2917）、`tools/build_v2_freeze.py`（57、147、211、347–410、456、603、806）、`train_scripts/v1_tier/Run2/{common,prepare_bank,train_one,train_screen,train_confirm,train_all,diagnose_one,smoke,freeze,test_one,test_all}.sh` 与 `README.md`（32–34、53–72、108–113）。
- 输出（本地）：三臂 `config.json`、`summary.json`、`complexity.json`、`train_log.csv`（全部 200 行解析）、`innovation_stats.jsonl`（全部 200 行解析）、`grad_diag.jsonl`（I2/E2）、`diagnostics_val_best.json`（B stub）；I2/E2/B 目录清单（PowerShell `Get-ChildItem`）。
- 对照（Run1）：`outputs/v1_tier/Run1_I_sysu_seed42_strict/SYSU-CD-256/diagnostics_val_best.json` 的 scale 键结构（验证记录 §3 “stage0/stage1” 与 Run1 工具键 `0`/`1` 一致）。

### 7.2 使用命令/脚本（临时，不写入受控文件）

- PowerShell：`Get-ChildItem outputs/v1_tier`、`Select-String`（config/summary/CSV/stub 行号）、`Get-FileHash`（stub/config/记录 SHA256）。
- Python（`.tmp/audit_inspect.py`、`.tmp/audit_logs.py`、`.tmp/audit_stats.py`、`.tmp/audit_final.py`、`.tmp/audit_independent.py` 等临时脚本）：解析 JSON/CSV/JSONL；调用 HEAD 的 `summarize_v2_val.py::validate_config`；计算 tail20、Δ、均值/计数/门比率。
- Git：`git log`/`git status`/`git diff --stat d27bdc4..434d50f`/`git diff d27bdc4..HEAD -- models tools train_scripts tests`/`git show HEAD:...`。
- 临时文件：`.tmp/run2_head/` 为 HEAD 文件提取快照，`.tmp/audit_*` 为审计脚本/输出；这些不属于 Run2 交付物，已在收尾时清理（不触碰 `outputs/v1_tier`）。

### 7.3 关键数值/原件校验和

| 原件 | SHA256 或数值 |
|---|---|
| B `diagnostics_val_best.json`（692 B stub） | `24b2528f3a1dec9d810ba5cdf1d90218b7674e0cc78e633ad595b397c118a1d1` |
| B `config.json` | `73c82c3ea2c6f3504e1e9e8922ba05113b36cc3bdf6daae78eb8e9932c29bb6a` |
| I2 `config.json` | `14f098c3768b9c4ad665b78637e69d5ad3183381b175466b45511f406b367b2d` |
| E2 `config.json` | `e494dce7b5b21e41f01d2037efafc290180ad8d31c1a9d3c3c1298107496eadd` |
| B/I2/E2 best ckpt SHA256（summary 记录，本地无权重可重算） | `4870bb16...` / `d062e94f...` / `476a4ca6...` |
| I2 bank SHA256（config 记录，本地无资产） | `fbe9987cea3f0b8090d93ac1535f98e68e64e19afc9d7dcb6a425ba94b8ec44c` |
| I2/E2 `grad_diag.jsonl` 行数 | 4 / 3 |

### 7.4 缺失/待补清单

- 三臂 `diagnostics_val_last.json`（全部缺失）；I2/E2 `diagnostics_val_best.json`（缺失）；B best 诊断（仅 stub，待隔离+重跑）；`Run2_screen_report.json`（缺失）。
- B `grad_diag.jsonl`（缺失）；E2 epoch5 teacher-only 的梯度诊断（缺失）。
- 每尺度 `i2_stage2_*`/`i2_stage3_*` 训练日志（未落盘）；ICTPD raw excess AUROC/门控拒绝分解/峰值内存 reserved；ECSR per-action precision/coverage、阈值曲线、CF 实测一致性、selector 曲线（训练日志/诊断均缺）。
- 服务器端：`fb8bc6f` 是否已上传并成功补跑诊断；bank 文件 SHA 复核；Run2 best/last 权重与冻结 manifest；服务器是否发生过 test 访问（本地无 test 产物，但无服务器审计线索）。
- 本地 `Run2_*` 输出未 git 跟踪；`outputs/_smoke/.../smoke_report.json` 被未提交修改；Run3 未提交改动导致工作树脏，审计以 HEAD 快照为准。

---

*本报告为只读审计产物；除记录文件与新增本报告外，未修改任何文件，未执行 git add/commit/push。*
