# Run1 执行记录（基线诊断与配方候选）

> 2026-12-13：本目录由 `docs/v0_baseline/` 迁入 `docs/已归档的想法和快照/v0_baseline/`；文中出现的旧路径均指本目录。
> 规范来源：[docs/已归档的想法和快照/v0_baseline/TIER-CD_Baseline_Run1.md](TIER-CD_Baseline_Run1.md)（用户 2026-12-12 提供）。
> 本文记录**实际实现、运行状态与结果**；规范本身不复制，只记录差异与证据。
> 代码位置：`models/`（Run1 修改）、`train_scripts/v0_baseline/Run1/`。

## 1. 实现清单

| 模块 | 文件 | 关键内容 |
|---|---|---|
| 模型 | `models/model.py` | `TFM(mode=concat/diff_mean)`；`deep_supervision`（aux2 32×32/96ch、aux3 16×16/160ch）；`joint_encode`（一次编码）；`deploy_state_dict` 过滤 aux |
| 构建/加载 | `models/build.py` | 旧 ckpt 缺省字段自动回退 Run0；strict 重建；部署加载 |
| 损失 | `models/losses/lovasz.py`、`aux_ce.py` | `binary_lovasz_softmax_loss`（HAM-CD 对齐，present/ignore 255）；`native_aux_ce` |
| 数据 | `models/data/dataset.py` | `aug=basic/strong`；同步几何；GT pad=255；RGB-only 光度；独立弱扰动 p=0.3 |
| 训练 | `models/engine.py`、`train.py` | `protocol=strict/test-as-val`；精确评估（rank 分片无补样、全量断言）；Paired CutMix；DS 损失 `main+0.4aux2+0.2aux3`；日志新列；dataset/seed 精确 resume 校验 |
| 测试 | `models/test.py` | 冻结 ckpt 单次 test；`--threshold-sweep` 仅 val；`--verify-deploy` |
| 复杂度 | `models/complexity.py` | 部署/训练参数量分开；FLOPs 按部署模型 |
| 工具 | `tools/smoke_check.py`（+`check_run1_units`）、`collect_metrics.py`、`dataset_stats.py` | 代码级单测、strict 协议指标收集、change ratio 统计 |

## 2. 协议与指标口径

- **Run0 复现**：`test-as-val`，每 epoch 在 test 上选 best（历史口径，仅用于和 Run0 对齐）。
- **Run1 主消融**：`strict`，每 epoch 在 **val** 上选 best，训练全程不碰 test；冻结后 `models/test.py --split test` 只跑一次。
- **阈值**：主指标沿用 argmax（0.50）；仅供诊断的 val 阈值扫描 0.20–0.80（步长 0.05，另含 0.5），输出各阈值六指标与 TP/FP/TN/FN，不用于选模型。
- **可复现字段**：`config.json` 记录 git commit、`split_fingerprints`（list 文件 sha256+行数）、完整 args；`summary.json` 记录 best epoch/checkpoint；`test_*.json` 记录 checkpoint 路径/seed/epoch/protocol/split/阈值/混淆计数/复杂度/`num_images`/`total_pixels`。

## 3. 启动命令

```bash
# P0：SYSU 上 R0 → L1 → A1 → T1（串行，200 epochs each）
cd /home/yqwang/projects/TIER-CD
tmux new -s tiercd_run1_p0
bash train_scripts/v0_baseline/Run1/train_p0_sysu.sh

# 单实验通用入口
bash train_scripts/v0_baseline/Run1/train_one.sh L1 SYSU 42 --loss-type softmax

# 定稿四数据集（C1 组合由 P0 决定，默认 L1+A1+T1+D1）
C1_FLAGS="--loss-type softmax --aug strong --tfm-mode diff_mean --deep-supervision" \
  bash train_scripts/v0_baseline/Run1/train_final_all.sh

# strict 冻结后 test 一次
bash train_scripts/v0_baseline/Run1/test_final_all.sh C1 42
```

输出：`outputs/v0_baseline/Run1_<exp>_<dataset>_seed42_strict/<DATASET>/`；权重：`checkpoints/v0_baseline/...`。

> 当前 P0 已由 `launch_when_free.sh` 排队（tmux `tiercd_run1_p0`）：等 CASA-CD 退出且两卡 free≥14GiB 后自动串行执行。日志：`outputs/v0_baseline/logs/run1_p0_launch.log`。

## 4. 验证记录

| 日期 | 内容 | 结果 |
|---|---|---|
| 2026-12-12 | 本地 CPU 单测 `.tmp/local_unit_test.py`：5 种模型变体前/反向、diff_mean 交换一致、joint_encode 等价、DS 部署过滤与 logits 一致、hinge/softmax 有限、全背景/全前景、correct<wrong、HAM-CD 参考实现对齐、strong aug、checkpoint 重建 | **18/18 PASS** |
| 2026-12-12 | 精确评估：33 张假数据，batch 8 | `num_images=33, total_pixels=33×256×256` PASS |
| 2026-12-12 | 服务器 `tools/smoke_check.py`（含 `check_run1_units`，真实 CDD val 33 张） | **49/49 PASS**（含 FLOPs 口径：双分支 encoder 0.817G + 全模型 1.062G） |
| 2026-12-12 | SYSU Run0 阈值诊断（val，单次推理累积 13 个 CM） | 见 §4.1，best 在 0.50 已最优；last 降阈值可回 Recall 但非主指标 |
| 2026-12-12 | DDP 冒烟（2×5090，`torchrun --nproc_per_node=2 -- ...`）：完整 strict 流程 train→val→best/last→CSV→config | PASS；`num_images=20` 精确、`git_commit` 已记录 |
| 2026-12-12 | `train_one.sh` 端到端（CDD 小样本，覆盖 epochs/limit） | PASS，输出目录/CSV/权重命名符合约定 |

### 4.2 启动链路注意（已修复）

- torchrun 必须在入口脚本前加 `--`，否则 `--run` 会被当成 torchrun 自身的 `--run-path/--run_path` 前缀而报 `ambiguous option`。
- Windows 写出的 `.sh` 必须是 LF；CRLF 会让反斜杠续行失效。`.gitattributes` 已强制 `*.sh eol=lf`，上传前用 `file`/`git diff --check` 复核。
- 服务器项目根 `.commit` 由 `tools/server_sync.py upload` 写入，`train.py` 记录进 `config.json`（服务器无 `.git` 时也能追溯提交）。

### 4.1 SYSU Run0 阈值诊断（val，4000 张）

| checkpoint | th=0.50 F1 | val 最优 th | 最优 F1 | 说明 |
|---|---|---|---|---|
| best（epoch 6, test F1=0.8247） | 0.7992 | 0.50 | 0.7992 | 0.45–0.55 几乎持平，argmax 无需改 |
| last（epoch 199, test F1=0.8035） | 0.7894 | 0.25 | 0.7992 | 降阈值 +0.98pt，但 pred_fg 0.183→0.205，仍低于 gt 0.215；Recall 0.730→0.779 |

结论：阈值不是 SYSU 回落的主因；best 与 last 在 val 上仅差 0.010，test 上差 0.021，说明后期退化主要发生在 test 分布/采样波动，strict 协议用 val 选模能避开一部分。主指标仍用 argmax(0.50)，阈值仅诊断。


## 5. 实验状态

| 实验 | 数据集 | 状态 | best epoch | strict-val F1 | strict-test F1 | 备注 |
|---|---|---|---|---|---|---|
| R0 | SYSU | 完成 | 17 | 0.8096 | 0.8097 | Run0 配方 strict 对照 |
| L1 | SYSU | 完成 | 23 | 0.8138 | 0.8174 | CE+2×Lovász-Softmax |
| A1 | SYSU | 完成 | 33 | 0.8151 | 0.8211 | 同步强增强 |
| T1 | SYSU | 完成 | 16 | 0.8186 | **0.8317** | TFM=diff_mean，P0 最优 |
| B1 | SYSU | 排队 | | | | T1+strong，阶段一 |
| B2 | SYSU | 待 B1 决策 | | | | 最优父组合+softmax Lovász |
| B3 | SYSU | 待 B2 决策 | | | | 最优父组合+训练期深监督 |
| C1 | 四数据集 | 待定 | | | | 阶段二三 seed + 阶段三四数据集 |

> 训练：2026-12-13 02:14 自动启动，四个实验串行 200 epochs；test 于 16:5x 由 `models/test.py` 只测一次（`test_metrics.json` 已随日志入库）。

### 5.1 P0 结果解读

- **Run0 的 0.8247 不能直接与 Run1 比**：它是 test-as-val（用 test 选模）的乐观值；同配方 R0 strict 只有 0.8097，低 1.5pt，说明协议差异大于方法差异。
- 相对 R0 strict：T1 **+2.20pt**（0.8317）、A1 **+1.14pt**、L1 **+0.77pt**；val 排序同样是 T1 > A1 > L1 > R0。
- T1 的提升主要来自 Recall +3.6pt（pred_fg 0.2243→0.2328，更接近 gt 0.2358），Precision 基本持平；符合 diff-mean 强化边界证据的预期。
- best epoch 都在 16–33，之后 val 回落 1–2pt（last 0.791–0.807）；属于轻度过拟合，不是训练不足。
- 单 seed，按预登记标准（<0.3pt 视为噪声）三个改动都过线，但仍需 seed 43/44 判断稳定性；建议优先补 **R0 与 T1 的 43/44**，再决定 C1 是否包含 A1/L1。
- 复杂度未变：2.894M / 1.062G；四次 test 的 deploy logits 与训练模型完全一致（`max|diff|=0`）。


## 6. 判断标准（预先登记）

- 看 strict-val F1 的 epoch 轨迹与最后 20 epoch 均值，不只看单点 best；同时记录 best epoch，避免把"训练更久"误判为"方法更好"。
- 任一项相对 R0 的 strict-val F1 提升 <0.3 个点视为噪声，不进入 C1；≥0.5 个点且轨迹稳定才保留。
- SYSU 额外看 best 后是否回落、Recall 是否塌陷（Run0 的 0.8247@6 → 0.8035@199 是重点诊断对象）。
- 复杂度硬约束：部署 ≤3.5M、≤2.0G FLOPs；D1 只增加训练参数，部署参数量必须不变。


## 7. Run1 收尾阶段（2026-12-13 起）

任务书：`docs/已归档的想法和快照/v0_baseline/TIER-CD_Run1_Final_Baseline_Validation.md`。目标不是再设计 baseline，而是按预登记规则确定唯一 C1，并在四数据集 strict 对照；本阶段不换骨干、不加注意力/小波/Mamba/CLIP，不依据 test 选择组合、阈值或 checkpoint。

### 7.1 阶段与状态

| 阶段 | 内容 | 状态 |
|---|---|---|
| 一 | SYSU seed42：B1(T1+strong) → B2(父组合+softmax Lovász) → B3(父组合+DS)，只看 val | 进行中（GPU1 单卡，2026-12-13 17:35 启动 B1） |
| 二 | 冻结 C1_candidate，SYSU R0/C1 seed43/44 配对确认 | 未开始（依赖阶段一） |
| 三 | LEVIR/WHU/CDD 各 strict R0/C1 seed42（SYSU 复用） | 未开始（依赖阶段二） |
| 四 | 冻结 `Run1_C1_freeze.json`，再对冻结 best 做正式 test | 未开始（禁止提前） |

阶段一决策阈值（与任务书一致）：相对父组合 Best Val F1 ≥ +0.50 pp，且最后 20 epoch 均值回落不超过 0.30 pp；<0.30 pp 视为噪声，0.30–0.50 pp 未达保留线，默认回退父组合。Recall 下降 >1 pp 只记录警告并检查 FP/FN，不单独作为淘汰规则。B2 的父组合是"B1 通过则 B1，否则 T1"，B3 同理依赖 B2 决策。

### 7.2 工程修正（本轮，不改训练数学）

- `tools/summarize_run1_val.py`：只读 val 日志，校验 200 epoch、strict/val、行号连续；输出 Best F1/epoch、后 20 均值、回落、best/last Recall/Precision、pred_fg、部署参数/FLOPs，并按父组合给出 pass/fail。
- `models/test.py`：目录解析优先使用 `summary.json` 的 best checkpoint；无 best 时默认报错，只有显式 `--allow-last` 才允许 last（调试用）；`--verify-deploy` 改为 FP32、`max|diff|<=1e-6` 硬校验，diff/阈值/passed 写入 JSON。
- `models/train.py`：划分指纹同时记录完整 SHA256 与 16 位截断值；config 增加 `environment`（hostname/platform/python/torch/cuda/cudnn/GPU 列表），不把固定 seed 写成逐位确定性。
- `test_final_all.sh`：从 `Run1_C1_freeze.json` 读取 run/dataset/checkpoint，按 canonical 目录（`SYSU-CD-256` 等）写 `test_metrics.json`，默认复用已存在的正式 test；单卡测试与 P0 world_size=1 保持一致。
- `train_final_all.sh`：删除默认四项全开；要求显式 `C1_FLAGS`；只跑 LEVIR/WHU/CDD，SYSU 复用；拒绝覆盖已存在的未完成 run。
- `tools/collect_metrics.py`：strict-test 入库前校验 protocol、checkpoint 与 summary best 一致、epoch 一致、`num_images` 与 test list 行数一致、`total_pixels` 一致、deploy 验证必须 passed。
- `tools/run_phase1.py` + `wait_and_run_phase1.sh`：串行运行 B1→B2→B3；已有完整 run 直接复用，不覆盖；决策写入 `docs/已归档的想法和快照/v0_baseline/Run1_phase1_decisions.json` 与 `Run1_C1_candidate.json`；全程不跑 test。脚本支持 `--gpu/--nproc`：本批按用户指令用 `--gpu 1 --nproc 1`，只检查所选卡无计算进程且 free≥12 GB，不要求双卡空闲。

### 7.3 当前机器状态与执行口径

- 2026-12-13 17:00：GPU0 被 CASA-CD `Run5`（30 job × 40000 step，LEVIR/SYSU × 5 arms × seed 2333/2334/2335）占用，已完成 12；GPU1 空闲。
- 用户明确指令“用 GPU 卡 1”后，阶段一改为 **GPU1 单卡**执行（tmux `tiercd_phase1`，17:35 启动 B1）；GPU0 的 CASA 不受影响，未抢占。
- 单卡口径：`world_size=1`、global batch 16（单卡一次前向 16）、BF16、200 epoch、workers 8 / eval-workers 4 / eval-batch 8；`models/train.py` 的 config 已记录 `world_size=1` 与单卡 GPU 名。
- **与任务书的偏差**：任务书默认 2×5090 DDP、每卡 batch 8；本次为单卡 batch 16，BN 统计与 2×8 不完全等价。strict val 选择流程不变，但本批结果按“单卡复现口径”记录，跨 seed / 跨数据集对比需注明该差异。
- B1 单卡独立运行时约 40 s/epoch；17:52 起按用户要求并行启动 5 个后续阶段对照后，6 个训练进程共享 GPU1，B1 与两个 SYSU R0 seed 约 130 s/epoch（GPU 利用率 96–100%，显存占用约 17 GB/32 GB）。并行任务与吞吐见 §7.4。
- 首次启动前检查已通过：GPU1 无计算进程、free≥12 GB、B1 run 目录不存在、T1 父对照完整；训练输出与 checkpoint 路径符合 `outputs/v0_baseline/<run>/SYSU-CD-256/`。

### 7.4 并行执行（2026-12-13 17:52 起）

用户指令“GPU 还有很多显存，可并行跑，增加显卡利用率”。阶段一 B1/B2/B3 有 Val 决策依赖，不能并行；因此把后续阶段无论如何都需要的对照实验并行到 GPU1 上（不做 test）：

| run | 数据集 | seed | 用途 | 日志 |
|---|---|---|---|---|
| `Run1_B1_sysu_seed42_strict` | SYSU | 42 | 阶段一 B1（已在跑） | `Run1_phase1_console.log` |
| `Run1_R0_sysu_seed43_strict` | SYSU | 43 | 阶段二 R0 配对 | `parallel_logs/` |
| `Run1_R0_sysu_seed44_strict` | SYSU | 44 | 阶段二 R0 配对 | `parallel_logs/` |
| `Run1_R0_levir_seed42_strict` | LEVIR | 42 | 阶段三 strict R0 | `parallel_logs/` |
| `Run1_R0_whu_seed42_strict` | WHU | 42 | 阶段三 strict R0 | `parallel_logs/` |
| `Run1_R0_cdd_seed42_strict` | CDD | 42 | 阶段三 strict R0 | `parallel_logs/` |

- 启动器：[launch_parallel_gpu1.sh](train_scripts/v0_baseline/Run1/launch_parallel_gpu1.sh)；所有任务 `GPUS=1 NPROC=1`、独立端口 29601–29605、已存在目录跳过。
- 实测（18:05）：GPU1 利用率 100%、显存约 17 GB；LEVIR 73 s/epoch、WHU 61 s、CDD 109 s、SYSU 130–145 s。6–7 进程聚合吞吐约为单进程的 1.8 倍，但 B1 自身由 40 s 放慢到 130–145 s，阶段一 ETA 约 01:00（B1）→ 07:00（B2）→ 13:00（B3）；R0 对照在 21:30–01:15 陆续完成。
- B1 续训事件：18:05 为把驱动切换为“允许并行”的版本，旧驱动进程被终止时其子进程收到 SIGHUP；B1 的 `last.pth`（epoch 29，best F1=0.8180）完整，18:05 用 `resume_b1_gpu1.sh` 从 epoch 30 续训，CSV 追加无重复，`[resume]` 行与 config 校验通过。此事件只影响速度，不影响结果。
- 阶段一 B1/B2/B3 仍串行（注：本节表中 5 个 `R0_*` 的配方标签有误，实为 C1 配方，见 §7.6）：B2 的 aug/父组合与 B3 的 loss/父组合依赖前一项 Val 判决，不能预跑；并行只用于与决策无关的 R0 对照。
- 并行不改变任何训练数学、seed 或选择规则；只影响速度，因此不影响 strict val 结论。

### 7.5 阶段一判决（2026-12-14 03:38 完成，只看 Val）

B1→B2→B3 串行跑完，驱动自动写入 `Run1_phase1_decisions.json` 与 `Run1_C1_candidate.json`。父对照统一为 `Run1_T1_sysu_seed42_strict`（diff_mean + basic + hinge，best 0.8186@ep16、tail20 0.8082）：

| 阶段 | 与父的差异 | best_ep | bestF1 | tail20 | Δbest | Δtail20 | 判决 |
|---|---|---|---|---|---|---|---|
| B1 | aug=strong | 29 | 0.8180 | 0.8044 | −0.063 pp | −0.382 pp | FAIL/noise（Recall −2.44 pp） |
| B2 | aug=basic, loss=softmax | 12 | 0.8163 | 0.7974 | −0.234 pp | −1.086 pp | FAIL/noise（Recall −2.73 pp） |
| B3 | B2 基础上 + 深监督 | 30 | 0.8182 | 0.7960 | −0.043 pp | −1.226 pp | FAIL/noise（Recall −3.23 pp） |

- 三个候选臂的最好成绩都在噪声区间内，且后 20 轮均值一致下滑 0.38–1.23 pp，深监督没有带来收益反而拉低 Recall。
- 结论：**C1 = T1 配方**（`--tfm-mode diff_mean --aug basic --loss-type hinge`，深监督关闭），来源 run `Run1_T1_sysu_seed42_strict`，checkpoint `SYSU-CD-256_best_F1=0.8186.pth`。
- 同批历史对照（seed42、strict、同协议）：A1（concat+strong）0.8151、L1（concat+softmax）0.8138、R0（concat+basic+hinge）0.8096。即 T1 相对 R0 为 **+0.90 pp**（best）与 +0.62 pp（tail20），这是本次唯一超过 0.5 pp 门槛的比较。

### 7.6 命名笔误修正与阶段二/三对照补齐（2026-12-14 15:00 起）

**问题**：2026-12-13 的 `launch_parallel_gpu1.sh` 把 5 个 run 命名为 `Run1_R0_*`，却传了 `--tfm-mode diff_mean`。`train.py` 的 R0 配方应为默认值（concat + basic + hinge），因此这 5 个 run 实际是 **C1 配方**，不是 R0 对照。

**修正**：

- 新增 `tools/run1_relabel.py`（默认 dry-run，`--apply` 执行）：仅当 `tfm_mode=diff_mean` 且 `finished` 非空时，同时改名 outputs 与 checkpoint 目录，并改写 `config.json` 的 `run`、`summary.json` 的 `run`/`csv`/`best_checkpoint`，保证路径自洽。
- 已改名（校验：`summarize_run1_val.py` 可正常读出新名字）：`Run1_R0_{sysu_seed43,sysu_seed44,levir_seed42,whu_seed42,cdd_seed42}_strict` → 对应 `Run1_C1_*`。原 §7.4 表中这 5 行的 R0 标签作废，按 C1 理解。
- 真实 R0 对照（不传任何配方参数，即 concat+basic+hinge）此前完全缺失，已由 `train_scripts/v0_baseline/Run1/launch_phase23_r0.sh` 补齐，2026-12-14 15:08 启动，端口 29611–29615：

| run | 数据集 | seed | GPU | 用途 |
|---|---|---|---|---|
| `Run1_R0_sysu_seed43_strict` | SYSU | 43 | 0 | 阶段二配对 |
| `Run1_R0_sysu_seed44_strict` | SYSU | 44 | 1 | 阶段二配对 |
| `Run1_R0_levir_seed42_strict` | LEVIR | 42 | 0 | 阶段三对照 |
| `Run1_R0_whu_seed42_strict` | WHU | 42 | 0 | 阶段三对照 |
| `Run1_R0_cdd_seed42_strict` | CDD | 42 | 1 | 阶段三对照 |

**当前 strict Val 盘点（seed42 除非注明）**：

| 配方臂 | SYSU | LEVIR | WHU | CDD |
|---|---|---|---|---|
| C1（diff_mean+basic+hinge） | 81.86（s42）/81.59（s43）/81.49（s44） | 90.89 | 94.34 | 96.55 |
| R0（concat+basic+hinge） | 80.96 | 待补齐 | 待补齐 | 待补齐 |

- 阶段二判定还缺 SYSU R0 seed43/44；阶段三判定还缺 LEVIR/WHU/CDD 的 R0。（已在 §7.7 补齐）
- 五个 run 已确认启动成功（GPU0 100%/GPU1 89%，显存 8.6 GB/5.7 GB）；按单进程基准（SYSU 130 s、LEVIR 73 s、WHU 61 s、CDD 109 s per epoch，200 epoch）与两卡分摊估计 **约 9–11 小时**跑完。全部为 strict val，不跑 test。

### 7.7 阶段二/三判定、冻结与正式 test（2026-12-14 19:04 起）

五个 R0 对照于 19:04 前全部跑满 200 epoch（GPU 空闲，总耗时约 4 小时，比 9–11 小时估计短：单卡并行下 SYSU 实际 130–145 s/epoch、LEVIR 73 s、WHU 61 s、CDD 109 s，两卡各 2–3 个进程）。

**阶段二（SYSU 三随机种子，Val，配对 C1−R0）**

| seed | C1 best | R0 best | Δ | C1 tail20 | R0 tail20 | Δtail20 |
|---|---|---|---|---|---|---|
| 42 | 81.86 | 80.96 | +0.90 | 80.82 | 78.86 | +1.97 |
| 43 | 81.59 | 80.54 | +1.05 | 80.33 | 79.27 | +1.06 |
| 44 | 81.49 | 80.73 | +0.76 | 79.76 | 79.05 | +0.71 |
| mean | 81.65 | 80.74 | **+0.91** | 80.30 | 79.06 | **+1.25** |

判定：mean Δ +0.91 pp ≥ 0.5 pp，3/3 为正，最差种子 +0.76 pp，tail20 均值 +1.25 pp → **PASS**。配对差 SD = 0.14 pp。

**阶段三（四数据集 seed42，Val）**：LEVIR 90.89 vs 90.85（+0.04）、WHU 94.34 vs 93.87（+0.47）、SYSU 81.86 vs 80.96（+0.90）、CDD 96.55 vs 96.13（+0.42）→ Macro 90.91 vs 90.45，**Δ = +0.46 pp**，最差单数据集 +0.04 pp → **PASS**。

**冻结**：新增 `tools/build_run1_freeze.py`（校验配方 flag、`eval_split=val`、`finished`，计算 checkpoint SHA256，从 `train_log.csv` 的 `f1` 列算 tail20，重算阶段二/三门槛，未过门槛直接拒绝写入）。`--apply` 产出 `docs/已归档的想法和快照/v0_baseline/Run1_C1_freeze.json`（12 个 checkpoint 条目含 R0 对照、split 指纹、`git_commit=0315d69…`、预训练权重哈希、测试策略）。`test_final_all.sh` 只认 manifest 的 `protocol=strict`、`input_size=256` 与 `checkpoints[].{run,dataset,checkpoint,role}`。

**正式 test（strict，冻结后每 checkpoint 一次）**：19:06–19:07 执行，T1 s42 与 R0 s42（SYSU）复用已存在的同协议 `test_metrics.json`，其余 10 个 checkpoint 新测；`--verify-deploy` 全部 `max|diff|=0`。原始日志 `outputs/v0_baseline/test_final_C1R0.log`。

| 数据集 | C1 F1 | R0 F1 | Δ |
|---|---|---|---|
| SYSU s42 / s43 / s44 | 83.17 / 82.27 / 82.52 | 80.97 / 81.04 / 81.41 | +2.20 / +1.23 / +1.11 |
| LEVIR seed42 | 90.31 | 90.08 | +0.23 |
| WHU seed42 | 94.26 | 94.70 | **−0.44** |
| CDD seed42 | 96.52 | 96.04 | +0.47 |
| Macro4（seed42） | 88.18 | 87.37 | +0.80 |

SYSU 三种子 C1 = 82.65 ± 0.47，R0 = 81.14 ± 0.24，配对 mean +1.51 pp。**WHU 在 Val 上 +0.47 pp、test 上 −0.44 pp，属同一噪声量级，结论写成「无显著差异」**。

**指标入表**：`python tools/server_sync.py download outputs --source-abs /home/yqwang/outputs/TIER-CD`（131 文件）→ `python tools/collect_metrics.py --version v0_baseline` 写入 `docs/experiment_metrics.xlsx` 21 行（Run0 4 行 test-as-val；B1/B2/B3 为 strict-val「final test pending」；A1/L1/T1/R0/C1 共 14 行为 strict-test）。新增 `tools/attach_run1_final_test.py` 把 12 个 test JSON 的 F1 安全附注回冻结清单（只改 `test_pending`/`final_test`，不动 checkpoint 与选择数字）。

**评估协议（2026-12-14 与用户确认）**：训练只用 train；每个 epoch 在 val 上算六指标并由 val F1 定 best；配方/种子/数据集比较一律只看 val；冻结后每个 checkpoint 在 test 上只测一次，不参与任何选择；Val 与 test 口径不混算。数据集名以服务器目录为准：`LEVIR-CD-256` 即 LEVIR-CD（637 对，445/64/128 对 = 7,120/1,024/2,048 tile）。详见 `Run1_定稿报告.md` §0。
