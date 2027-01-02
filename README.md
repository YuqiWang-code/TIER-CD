# TIER-CD

**面向轻量化遥感变化检测的三元干预式证据解耦与结构修复网络**

Triadic Intervention-based Evidence Disentanglement and Repair for Lightweight Remote Sensing Change Detection

> 本仓库是 TIER-CD 的科研工程仓库。文中所有指标均为**实际实验记录**或明确标注的**研究目标**；未实际运行的结论一律标注为“待验证”。
>
> **Run10 已完成（2027-01-02）**　四库 16 组 strict-val 训练、80 份诊断与两阶段 51+51/51 队列任务全部完成（GPU0，无失败、无 OOM）：LEVIR **91.0162%**（E，+0.2486 pp）、SYSU **82.7596%**（E，+0.1212 pp）、WHU **94.9433%**（E，+0.0965 pp）、CDD **96.9124%**（E，+0.0048 pp）。四库最高均为单独的 ECSR-v10（E），但均未达 +0.50 pp 性能门；I 与 ALL 四库均低于 B。仅 LEVIR/SYSU 的 E 六项齐升，模块贡献仅 SYSU ECSR 通过。双数据集总门未通过，未冻结候选，未访问 test。
>
> [设计与执行记录](docs/experiments/v1_tier/Run10_设计与执行记录.md) · [预注册计划](docs/experiments/v1_tier/Run10_plan.json) · [启动与恢复](train_scripts/v1_tier/Run10/README.md) · [研究方案](docs/temporary/TIER-CD_Run10_双时相反事实证据与零均值结构修复及基线稳定化方案.md)
>
> **Run9 已完成（2026-12-29）**　LEVIR-CD 以 ECSR 单模块 F1 最高（**90.9313%**），SYSU-CD 以 ICTPD 单模块最高（**81.5649%**）。联合组相对同库基线分别为 −0.0202 和 +0.2821 pp。双数据集总门未通过，未冻结候选，未访问 test。
>
> [Run9 结果](#35-run9-配对消融) · [设计与执行记录](docs/experiments/v1_tier/Run9_设计与执行记录.md#6-执行结果) · [正式报告](docs/experiments/v1_tier/Run9_main_report.json) · [预注册计划](docs/experiments/v1_tier/Run9_plan.json)
>
> **Run8 已完成（2026-12-28）**　LEVIR-CD 联合组 ALL 六项齐升，最佳验证 F1 为 **91.0544%**，比基线高 0.1619 pp。SYSU-CD 单独使用 ECSR 的 E 组最高（**81.3364%**），ALL 为 **81.3084%**，比基线高 0.1432 pp。两库均未达到 +0.50 pp 的 F1 门槛，未冻结候选，未访问 test。
>
> [Run8 结果](#34-run8-配对消融) · [设计与执行记录](docs/experiments/v1_tier/Run8_设计与执行记录.md) · [正式报告](docs/experiments/v1_tier/Run8_main_report.json) · [指标表](docs/experiment_metrics.xlsx)
>
> **Run7 已完成（2026-12-27）**　LEVIR-CD 和 SYSU-CD 各四组均完成 200 轮 strict-val 训练，40 份诊断齐全。两库均由单独使用 ECSR 的 E 组取得最高 F1。联合组 ALL 相对基线分别提升 **0.0516 pp** 和 **0.2779 pp**，仅 SYSU-ALL 六项齐升。六个非基线组均未达到 +0.50 pp 的 F1 门槛。未冻结候选，未访问 test。
>
> [Run7 结果](#33-run7-配对消融) · [设计与执行记录](docs/experiments/v1_tier/Run7_设计与执行记录.md) · [正式报告](docs/experiments/v1_tier/Run7_main_report.json) · [指标表](docs/experiment_metrics.xlsx)
>
> **Run5（2026-12-22，screen B/P/R）**：最佳 F1：B 81.592 / P 81.295 / R 81.666；相对 B 的 F1 差值：P −0.297 pp、R +0.074 pp；R 相对 P +0.372 pp。预注册判定：P 仅 `performance` 失败；R `performance` 失败且六项齐升门（`delivery_six_metrics_all_positive`）失败（Precision/OA/Kappa 为负），`vs_control` 通过；`candidate_next_stage_allowed=false`，按停止规则 `action=continue`、`pause_module=false`，**module 阶段（E5/I5）尚未批准、未训练**。详见 [Run5 设计与执行记录](docs/experiments/v1_tier/Run5_设计与执行记录.md) 与 [Run5_screen_report.json](docs/experiments/v1_tier/Run5_screen_report.json)。
>
> **Run6 实现要点（2026-12-22 准备；12-23 审核修复；12-24 完成）**：按 [Run6 改进方案](docs/temporary/TIER-CD_Run6_双时相证据解耦与结构修复改进方案.md) 完成 `models/innovations/ictpd_v6.py`、`ecsr_v6.py` 与 `model.py`/`engine.py`/`train.py` 的 v6 接入，以及 `tools/{diagnose_v6,summarize_v6_val,queue_run6,smoke_run6}.py`、`tools/collect_metrics.py` Run6 校验和 `train_scripts/v1_tier/Run6/` 全套脚本。已完成代码审核修复：Q50 下限与 used 分位数快照、BF16 重放精度一致、四组共用 B 参考预测窗口、诊断完整性与未舍入指标汇总、训练顺序 B→I→E→ALL、diagnose_v6 掩码设备一致、smoke 审批前后均可复核、diagnose_one.sh `all` 缺失 epoch 检查点非零退出等。本地 CPU 验证：**427 passed**、`tools/smoke_run6.py --device cpu` 通过、queue/summarize/collect_metrics dry-run 通过。执行：2026-12-23 在 GPU0 启动（后因显存竞争转 GPU1 串行队列）；LEVIR K=16 原型库已在 CPU 构建并回填 sha256 `528fb720...`，`I_SYSU` 经 `--reset-failed` 恢复补跑，2026-12-24 08:52 CST 确认队列 49/49 completed、报告完整。
>
> **历史进展**：
> - 2026-12-17：Run4（ICTPD v4 有向路由 / ECSR v4 相邻配对）screen 五臂完成（B 81.40 / A 81.32 / I4 81.23 / E4_POINT 81.60 / E4 81.28）；候选门全 fail，未进入下一阶段、未访问 test；Run5 方案据此提出“E4_POINT 单点监督 + E5_REGION 真实错误区域修复 + I5 跨时相证据选样”。各轮结果见 [实验记录](docs/experiments/v1_tier/)。
> - 2026-12-16：Run3（路由/证据/ICTPD v3/ECSR v3）screen 完成（门 fail）；Run2（ICTPD v2/ECSR v2 + pulse）screen 完成（B 81.44 / I2 81.29 / E2 81.29，未过门）。
> - 2026-12-15：Run1（ICTPD/ECSR 原版）B/I/E 三臂 strict val / test 定稿并归档：SYSU 82.65、LEVIR 90.31、WHU 94.26、CDD 96.52（F1，C1 严格测试）；快照 `docs/已归档的想法和快照/v1.0_models_metrics_snapshot_20261215.txt`。
> - 2026-12-14：v0_baseline strict C1 四数据集定稿（test）：SYSU 83.17（seed42）、LEVIR 90.31、WHU 94.26、CDD 96.52，部署 2.894M / 1.062G FLOPs；快照 `v0.1_models_metrics_snapshot_20261214.txt`。
> - 2026-12-12：Run 0 Baseline（test-as-val）完成：LEVIR 0.9007 / WHU 0.9457 / SYSU 0.8247 / CDD 0.9567。

新对话/新成员请先读 [AGENTS.md](AGENTS.md)：项目背景、目录职责、长期维护文档、GitHub 与服务器信息入口都在那里。

## 1. 研究任务与硬约束

| 项目 | 约定 |
|---|---|
| 任务 | 全监督遥感二值变化检测（Binary Change Detection，BCD） |
| 输入 | 配准后的 RGB 双时相图像 `T1, T2 ∈ R^{B×3×256×256}` |
| 输出 | `256×256` 单通道二值变化图（或双类别 logits） |
| 骨干 | 预训练、T1/T2 共享权重、默认全量微调；冻结仅作对照 |
| 部署参数量 | **严格 < 5M（硬约束）**，Run10 的 C10 为 2.925610M，C1 为 2.894018M |
| 部署计算量 | C10 实测 1.120770048G、C1 实测 1.062109184G FLOPs（fvcore 原始计数，一次融合乘加计作一次操作，双输入 256×256） |
| 训练期机制 | ICTPD / ECSR 等辅助模块只在训练期生效，部署时完全移除；筛选焦点是**召回与误检同时改善** |
| 数据集 | LEVIR-CD、SYSU-CD、WHU-CD、CDD-CD（256×256 版本；本仓库目录名 LEVIR-CD-256 等） |

### 1.1 指标目标（研究目标，非已取得结果）

| 数据集 | 变化类 F1 目标 (%) | 关注重点 |
|---|---:|---|
| LEVIR-CD | > 92.00 | 建筑小目标、边界、误检 |
| SYSU-CD | > 84.00 | 复杂场景、伪变化、区域完整性 |
| WHU-CD | > 95.00 | 建筑边界、区域完整性、严重类别不平衡 |
| CDD-CD | > 98.00 | 外观变化鲁棒性、跨域泛化 |
| Macro F1 | > 92.25 | 四库逐一达标时的算术平均下界，仍需逐库判定 |

使用未舍入的变化类 F1，在候选冻结后以一次 strict-test 判定。与预训练编码器方法比较时，分别列明预训练来源、数据划分、评价协议及复杂度口径。达到预设目标与公开排名分开报告。

### 1.2 指标口径与协议

- 六项指标 `Recall / Precision / OA / F1 / IoU / Kappa` 均由整个验证/测试集累计的 `TP/FP/FN/TN` 计算，不是逐图 F1 平均；`argmax` 判决（不做阈值调参）。
- `strict`（默认，Run1 起）：每 epoch 只在官方 **val** 上评估并按**未舍入 F1** 选 best（同分取更早轮）；test 只在候选冻结后由 `models/test.py --split test` 运行一次。`test-as-val`（Run0）仅用于与 ChangeMamba/HAM-CD 体系对照，存在选模偏差。
- 每个 epoch 记录：`Recall` · `Precision` · `OA` · `F1` · `IoU` · `Kappa` · `Params(M)` · `FLOPs(G)`（后两项结构确定后复测）。
- 每组保留 best 与 last 权重；Run5 额外保留 epoch 10/30/59 诊断检查点与固定 256 对 val 子集诊断（错误分组、阈值扫描、同图像素转移、±20% 局部/光度扰动、参考模型对比）。
- 多种子正式结论至少 3 个 seed（42/43/44），报告 mean ± std 与配对增量；不挑最高单 seed。

## 2. 方法框架

```text
T1 / T2 (RGB 256×256)
      │
共享轻量预训练 Encoder（MobileNetV2，4 个尺度：64/96/160/256）
      │
TFM：Concat / 均值差融合 / Run3–Run4 的路由差分门控
      │
ICTPD：双向原型预测 + 成像干预稳定性（仅训练期辅助；Run5 教师仅输出训练权重）
      │
ECSR：真实误差引导的结构选择 / 反事实修复 / 区域与邻域保护损失（仅训练期辅助）
      │
共享由粗到细轻量 Decoder（FusionBlock ×3）
      │
1×1 预测头 + 双线性上采样 → 256×256 变化图（部署仅此 C1 路径）
```

- **ICTPD（Intervention-aware Cross-Temporal Predictability Disentanglement）**：用双向离散语义预测与保持标签的成像干预，把共有语义、真实变化、无关差异做任务导向的功能性分离。Run2–Run4 逐步改为可验证的脉冲式辅助；Run5 I5 仅作为难例权重教师（stop-grad）。
- **ECSR（Error-Guided Counterfactual Structural Repair）**：用训练集上的真实误差画像，在特征空间主动构造结构缺陷，由同一个 Decoder 学习补漏、去误、保持正确结构。Run4 的 `E4_POINT`（单点监督）和 Run5 的 `E5_REGION`（四组区域+邻域保护）、E5（双向 ±20% 局部差分干预）是当前主线。
- 统一主线是**变化判别准确性 + 空间结构完整性 + 极低部署复杂度**。研究约束原文档已归档：[项目指令](docs/已归档的想法和快照/TIER-CD_Project_Instructions.md)；Run5 设计原文见 [Run5 改进方案](docs/temporary/TIER-CD_Run5_轻量化变化检测改进方案.md)。

## 3. 当前状态

| 事项 | 状态 |
|---|---|
| 本地仓库 / GitHub 远端 | ✅ 已初始化并推送（main） |
| 目录结构与职责 | ✅ 已建立（见 [AGENTS.md](AGENTS.md) 与 §4） |
| 服务器环境 | ✅ `tiercd` conda（Python 3.10.21，torch 2.14.0+cu132），2×RTX 5090，BF16 通过；Run7、Run8 使用 GPU1，Run9 使用 GPU0 |
| 数据集审计 | ✅ 四数据集完整、互斥、无缺失；变化像素比已实测（见 [服务器环境与数据说明](docs/TIER-CD_服务器环境与数据说明.md)） |
| 预训练权重 | ✅ MobileNetV2 ImageNet 权重已就位于 `/share_datasets/yqwang/pretrained_weight/torchvision/mobilenet_v2-b0353104.pth` |
| 指标表 | ✅ [实验指标汇总](docs/experiment_metrics.xlsx) 共 88 条，v0_baseline 21 条、v1_tier 67 条。Run10 新增 16 组 strict-val，四库公共前缀不单独入表。 |
| 代码/指标快照 | ✅ [v1.6（2026-12-29）](docs/已归档的想法和快照/v1.6_models_metrics_snapshot_20261229.txt) 收录 51 条 v1_tier 指标、39 份模型源码及说明与 Run9 结果；Run10 完成后的 v1.7 见归档更新。历史版本见[归档索引](docs/已归档的想法和快照/README.md)。 |
| 文献索引 | 🟡 五类目录已建（见 [文献索引](docs/参考文献/文献索引.md)） |
| v0 Baseline 代码与 Run0 | ✅ `models/` 当前代码；Run0 记录见 [Run0_baseline](docs/experiments/Run0_baseline.md) |
| Run1（ICTPD/ECSR 原版） | ✅ strict val B/I/E 对照与 C1 定稿 test 完成；未过门，原版停用（[记录](docs/experiments/v1_tier/Run1_设计与执行记录.md)） |
| Run2（v2 + pulse） | ✅ screen 完成（B 81.44 / I2 81.29 / E2 81.29），未过门（[记录](docs/experiments/v1_tier/Run2_设计与执行记录.md)、[审计](docs/experiments/v1_tier/Run2_审计报告.md)） |
| Run3（路由/证据 v3） | ✅ screen 完成，未过门（[记录](docs/experiments/v1_tier/Run3_设计与执行记录.md)） |
| Run4（路由 v4/配对 v4） | ✅ screen 五臂完成，未过门（[记录](docs/experiments/v1_tier/Run4_设计与执行记录.md)） |
| **Run5（E5_REGION/E5/I5）** | 🟡 代码、工具、脚本、plan 与文档就绪（404 tests，本地/服务器 smoke 通过）；**screen（B/P/R）已完成，P/R 未过全部门槛**；module（E5/I5）待审阅批准（[记录](docs/experiments/v1_tier/Run5_设计与执行记录.md)、[plan](docs/experiments/v1_tier/Run5_plan.json)） |
| **Run6（ICTPD-v6 / ECSR-v6 2×2 消融）** | ✅ 8 臂训练、40 份诊断与汇总全部完成（2026-12-24 08:52 CST）；所有非 B 臂 `performance` 门 fail，`six_metrics_all_positive` 全 false；`module_contribution` 仅按 combined increment 规则 pass（LEVIR single_positive=false），test 未访问（[记录](docs/experiments/v1_tier/Run6_设计与执行记录.md)、[report](docs/experiments/v1_tier/Run6_main_report.json)、[plan](docs/experiments/v1_tier/Run6_plan.json)） |
| **Run7（配对消融）** | ✅ GPU1 串行完成 [51/51 个任务](outputs/v1_tier/Run7_queue_state.json)，含 2 个前缀、8 组训练、40 份验证诊断和 1 次汇总。双数据集总门未通过，见[正式报告](docs/experiments/v1_tier/Run7_main_report.json)。 |
| **Run8（证据与结构分工）** | ✅ GPU1 并行队列 [51/51 项完成](outputs/v1_tier/Run8_queue_state.json)，耗时 11 小时 35 分 24 秒。含 2 个前缀、8 组训练、40 份验证诊断及 1 次汇总。[服务器 CPU](docs/experiments/v1_tier/Run8_cpu_smoke_v2.json) 和 [GPU1 BF16](docs/experiments/v1_tier/Run8_gpu_smoke_v2.json) 冒烟测试通过。 |
| **Run10（双时相反事实证据与零均值结构修复）** | ✅ GPU0 两阶段队列 [51/51 + 51/51 完成](outputs/v1_tier/Run10_queue_state.json)（2027-01-02 19:49 CST）：16 组训练、80 份诊断、2 份报告。四库均未过 +0.50 pp 性能门，未冻结候选，test 未访问（[记录](docs/experiments/v1_tier/Run10_设计与执行记录.md#7-gpu0-执行记录)、[main](docs/experiments/v1_tier/Run10_main_report.json)、[extension](docs/experiments/v1_tier/Run10_extension_report.json)、[plan](docs/experiments/v1_tier/Run10_plan.json)）。 |
| **Run9（同向证据分配与局部结构修复）** | ✅ GPU0 并行队列 [51/51 项完成](outputs/v1_tier/Run9_queue_state.json)，耗时 14 小时 34 分 19 秒。含 2 个前缀、8 组训练、40 份验证诊断和 1 次汇总。[服务器 CPU](docs/experiments/v1_tier/Run9_cpu_smoke.json) 和 [GPU0 BF16](docs/experiments/v1_tier/Run9_gpu_smoke.json) 严格冒烟通过。 |
| 最终 test（Run2–Run9） | ⏳ 未运行（未产生通过预注册门槛并冻结的候选）；Run1 test 已定稿 |

### 3.1 Run5 screen 指标（SYSU-CD-256 strict-val，seed 42，200 轮，GPU1）

| 臂 | 最佳轮 | Precision | Recall | F1 | IoU | OA | Kappa | Tail20 F1 | 相对 B 的 F1 (pp) | 门槛 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| B（C1 全关） | 17 | 83.9531 | 79.3596 | 81.5917 | 68.9071 | 92.2905 | 76.7209 | 79.7305 | — | 基线 |
| P（E4_POINT 复用） | 14 | 84.8687 | 78.0093 | 81.2946 | 68.4843 | 92.2712 | 76.4348 | 79.5887 | −0.297 | performance fail |
| R（E5_REGION） | 17 | 82.2308 | 81.1093 | 81.6662 | 68.9947 | 92.1595 | 76.6800 | 79.6501 | +0.074 | performance、六项齐升 fail；vs_control 通过 |

> 表格为未舍入值乘 100 后显示 4 位小数；精确值与差值见 [Run5_screen_report.json](docs/experiments/v1_tier/Run5_screen_report.json)。测试集始终未访问。

### 3.2 Run6 8 臂 strict-val 指标（seed 42，200 轮）

| 数据集 | 臂 | 最佳轮 | Precision | Recall | F1 | IoU | OA | Kappa | Tail20 F1 | 门槛 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| LEVIR-CD-256 | B | 131 | 91.1189 | 90.8046 | 90.9615 | 83.4214 | 99.2427 | 90.5663 | 90.7821 | 基线 |
| LEVIR-CD-256 | I（ICTPD-v6） | 162 | 91.2506 | 90.5329 | 90.8904 | 83.3019 | 99.2384 | 90.4930 | 90.7036 | performance fail |
| LEVIR-CD-256 | E（ECSR-v6） | 127 | 91.0993 | 90.6637 | 90.8810 | 83.2861 | 99.2365 | 90.4825 | 90.6321 | performance fail |
| LEVIR-CD-256 | ALL | 143 | 91.0875 | 90.7036 | 90.8952 | 83.3099 | 99.2374 | 90.4972 | 90.7100 | performance fail |
| SYSU-CD-256 | B | 8 | 83.1277 | 78.9683 | 80.9946 | 68.0597 | 92.0213 | 75.9496 | 79.5567 | 基线 |
| SYSU-CD-256 | I（ICTPD-v6） | 24 | 83.9192 | 78.4537 | 81.0945 | 68.2007 | 92.1246 | 76.1280 | 79.1096 | performance fail（F1 +0.100；Tail20 −0.447） |
| SYSU-CD-256 | E（ECSR-v6） | 23 | 84.1871 | 78.3855 | 81.1828 | 68.3258 | 92.1768 | 76.2526 | 79.4415 | performance fail（F1 +0.188） |
| SYSU-CD-256 | ALL | 27 | 85.0472 | 77.9674 | 81.3536 | 68.5680 | 92.3053 | 76.5175 | 79.4587 | performance fail（F1 +0.359） |

> 表格为未舍入值乘 100 后显示 4 位小数；精确值、六项差值、Tail20 与门控见 [Run6_main_report.json](docs/experiments/v1_tier/Run6_main_report.json)。测试集未访问。

### 3.3 Run7 配对消融

每库四组共用前五轮 C1 状态。B 为基线，I 仅启用 ICTPD-v7，E 仅启用 ECSR-v7，ALL 同时启用两者。表中六项均取各组最佳验证 F1 所在轮（×100），epoch 从 0 开始。ΔF1 以同库 B 为参照，按未舍入值计算。

| 数据集 | 组别 | Epoch | Recall | Precision | OA | F1 | IoU | Kappa | ΔF1 (pp) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LEVIR | B | 137 | 90.5354 | 91.2524 | 99.2386 | 90.8925 | 83.3055 | 90.4952 | — |
| LEVIR | I | 146 | 90.0465 | 91.6737 | 99.2391 | 90.8528 | 83.2388 | 90.4559 | −0.0397 |
| LEVIR | E | 146 | 89.7025 | 92.2821 | 99.2530 | **90.9740** | 83.4425 | 90.5845 | +0.0815 |
| LEVIR | ALL | 140 | 90.9786 | 90.9096 | 99.2396 | 90.9441 | 83.3921 | 90.5472 | +0.0516 |
| SYSU | B | 30 | 77.8045 | 84.8294 | 92.2258 | 81.1652 | 68.3009 | 76.2788 | — |
| SYSU | I | 16 | 81.1503 | 81.7656 | 92.0456 | 81.4568 | 68.7148 | 76.3937 | +0.2915 |
| SYSU | E | 49 | 78.6808 | 84.6176 | 92.3308 | **81.5413** | 68.8352 | 76.7093 | +0.3761 |
| SYSU | ALL | 57 | 77.9417 | 85.2739 | 92.3532 | 81.4431 | 68.6954 | 76.6397 | +0.2779 |

LEVIR-ALL 的 Recall 提高 0.4431 pp，Precision 下降 0.3428 pp。SYSU-ALL 六项均提高，末 20 轮平均 F1 比 B 高 0.5360 pp。两库 ALL 的最佳 F1 分别低于 E 组 0.0300 和 0.0982 pp。按独立与叠加增量均为正的规则，只有 LEVIR 上的 ECSR 通过模块贡献判定。

[预注册计划](docs/experiments/v1_tier/Run7_plan.json) · [诊断与判定](docs/experiments/v1_tier/Run7_设计与执行记录.md#7-执行结果) · [训练脚本](train_scripts/v1_tier/Run7/README.md)

### 3.4 Run8 配对消融

每库四组共用 epoch 0–4 的 C1 状态，seed 42，batch 16，训练 200 轮。B 为基线，I 和 E 分别启用 ICTPD-v8 和 ECSR-v8，ALL 同时启用两者。SYSU 四组从 epoch 60 起共用弱光度增强。表中六项均取各组全量 strict-val 最佳 F1 所在轮（×100），epoch 从 0 开始。ΔF1 由未舍入值减去同库 B 得到。

| 数据集 | 组别 | Epoch | Recall | Precision | OA | F1 | IoU | Kappa | ΔF1 (pp) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LEVIR | B | 137 | 90.5354 | 91.2524 | 99.2386 | 90.8925 | 83.3055 | 90.4952 | — |
| LEVIR | I | 146 | 90.1769 | 91.7747 | 99.2486 | 90.9688 | 83.4337 | 90.5768 | +0.0763 |
| LEVIR | E | 144 | 90.6478 | 91.1304 | 99.2373 | 90.8885 | 83.2987 | 90.4904 | −0.0040 |
| LEVIR | ALL | 153 | 90.5428 | 91.5719 | 99.2534 | **91.0544** | 83.5779 | 90.6649 | +0.1619 |
| SYSU | B | 30 | 77.8045 | 84.8294 | 92.2258 | 81.1652 | 68.3009 | 76.2788 | — |
| SYSU | I | 10 | 79.8095 | 82.7972 | 92.0831 | 81.2759 | 68.4578 | 76.2584 | +0.1107 |
| SYSU | E | 16 | 79.5860 | 83.1655 | 92.1366 | **81.3364** | 68.5436 | 76.3585 | +0.1712 |
| SYSU | ALL | 31 | 77.6347 | 85.3470 | 92.3153 | 81.3084 | 68.5039 | 76.4854 | +0.1432 |

LEVIR 的 ALL 比 E 高 0.1660 pp，比 I 高 0.0857 pp。SYSU 的 ALL 比 E 低 0.0280 pp，相对 B 的 Recall 下降 0.1698 pp。两库 ALL 的末 20 轮平均 F1 分别比 B 高 0.2061 和 0.2011 pp。按独立与叠加增量均为正的规则，LEVIR 仅 ICTPD 通过贡献门，SYSU 仅 ECSR 通过。双数据集总门未通过。

[预注册计划](docs/experiments/v1_tier/Run8_plan.json) · [诊断与判定](docs/experiments/v1_tier/Run8_设计与执行记录.md#8-执行结果) · [训练脚本](train_scripts/v1_tier/Run8/README.md)

### 3.5 Run9 配对消融

每库共用 epoch 0–4 的 C1 前缀，seed 42，batch 16，共 200 轮。I 表示 ICTPD-v9，E 表示 ECSR-v9。SYSU 四组自 epoch 60 保留独立弱光度增强，将骨干学习率高于下限的部分减半。六项指标均来自全量 strict-val 最佳 F1 所在轮（×100）。Epoch 从 0 开始，ΔF1 由未舍入值减去同库 B 得到。

| 数据集 | 组别 | Epoch | Recall | Precision | OA | F1 | IoU | Kappa | ΔF1 (pp) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LEVIR | B | 137 | 90.5354 | 91.2524 | 99.2386 | 90.8925 | 83.3055 | 90.4952 | — |
| LEVIR | I | 160 | 90.2325 | 91.4877 | 99.2378 | 90.8557 | 83.2437 | 90.4581 | −0.0368 |
| LEVIR | E | 106 | 90.9668 | 90.8958 | 99.2386 | **90.9313** | 83.3706 | 90.5339 | +0.0388 |
| LEVIR | ALL | 180 | 90.2757 | 91.4769 | 99.2389 | 90.8723 | 83.2716 | 90.4753 | −0.0202 |
| SYSU | B | 30 | 77.8045 | 84.8294 | 92.2258 | 81.1652 | 68.3009 | 76.2788 | — |
| SYSU | I | 16 | 81.7375 | 81.3931 | 92.0453 | **81.5649** | 68.8689 | 76.4934 | +0.3997 |
| SYSU | E | 53 | 77.5585 | 85.1839 | 92.2642 | 81.1926 | 68.3396 | 76.3368 | +0.0274 |
| SYSU | ALL | 30 | 78.4116 | 84.7275 | 92.3092 | 81.4473 | 68.7014 | 76.6057 | +0.2821 |

LEVIR 的 ALL 比 E 低 0.0589 pp，SYSU 的 ALL 比 I 低 0.1176 pp。仅 LEVIR 的 ECSR 和 SYSU 的 ICTPD 通过各自的贡献门。两库 ALL 均未达到 +0.50 pp 的增益要求。SYSU 基线末 20 轮平均 F1 为 79.5550%，较 Run8 低 0.0805 pp，未观察到预期的后期稳定化。

[正式报告](docs/experiments/v1_tier/Run9_main_report.json) · [配对诊断与门控](docs/experiments/v1_tier/Run9_设计与执行记录.md#6-执行结果) · [训练脚本](train_scripts/v1_tier/Run9/README.md)

### 3.6 Run10 四库消融

四库共用 C10 配方（预训练骨干、双向局部对应与五路上下文；ICTPD-v10 稀疏前景证据；ECSR-v10 零均值修复、正确内部像素保护），每库按 0–4 轮公共前缀后分叉为 B/I/E/ALL，seed 42，batch 16，200 轮。六项指标取全量 strict-val 最佳 F1 所在轮（×100），epoch 从 0 开始，ΔF1 由未舍入值减去同库 B 得到。

| 数据集 | 组别 | Epoch | Recall | Precision | OA | F1 | IoU | Kappa | ΔF1 (pp) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LEVIR | B | 106 | 90.1426 | 91.4015 | 99.2305 | 90.7677 | 83.0960 | 90.3662 | — |
| LEVIR | I | 154 | 89.9794 | 91.2227 | 99.2162 | 90.5968 | 82.8100 | 90.1879 | −0.1709 |
| LEVIR | E | 133 | 90.6068 | 91.4294 | 99.2494 | **91.0162** | 83.5136 | 90.6246 | +0.2486 |
| LEVIR | ALL | 136 | 89.9461 | 91.2341 | 99.2154 | 90.5855 | 82.7911 | 90.1761 | −0.1822 |
| SYSU | B | 8 | 81.7439 | 83.5526 | 92.6052 | 82.6384 | 70.4135 | 77.9413 | — |
| SYSU | I | 5 | 81.7356 | 82.3866 | 92.3057 | 82.0598 | 69.5774 | 77.1625 | −0.5786 |
| SYSU | E | 10 | 81.9176 | 83.6190 | 92.6520 | **82.7596** | 70.5896 | 78.0912 | +0.1212 |
| SYSU | ALL | 6 | 81.5182 | 83.1775 | 92.4715 | 82.3395 | 69.9806 | 77.5562 | −0.2989 |
| WHU | B | 115 | 93.8351 | 95.8805 | 99.4976 | 94.8468 | 90.1986 | 94.5827 | — |
| WHU | I | 34 | 92.7033 | 95.6149 | 99.4310 | 94.1366 | 88.9227 | 93.8377 | −0.7102 |
| WHU | E | 114 | 94.0758 | 95.8270 | 99.5062 | **94.9433** | 90.3734 | 94.6838 | +0.0965 |
| WHU | ALL | 125 | 91.8158 | 95.8864 | 99.4027 | 93.8070 | 88.3363 | 93.4933 | −1.0398 |
| CDD | B | 199 | 97.0597 | 96.7560 | 99.2566 | 96.9076 | 94.0007 | 96.4851 | — |
| CDD | I | 190 | 96.5770 | 96.6609 | 99.1888 | 96.6189 | 93.4590 | 96.1580 | −0.2887 |
| CDD | E | 199 | 97.0213 | 96.8038 | 99.2581 | **96.9124** | 94.0098 | 96.4908 | +0.0048 |
| CDD | ALL | 199 | 96.7440 | 96.4440 | 99.1812 | 96.5938 | 93.4120 | 96.1284 | −0.3138 |

四库最高 F1 均为 E（ECSR-v10），但增益 +0.0048 至 +0.2486 pp 均低于 +0.50 pp 门槛；I 与 ALL 均低于 B。仅 LEVIR、SYSU 的 E 六项齐升；仅 SYSU 的 ECSR 通过模块贡献门。四库总门未通过，未冻结候选，test 未访问。

[四库记录](docs/experiments/v1_tier/Run10_设计与执行记录.md#7-gpu0-执行记录) · [main 报告](docs/experiments/v1_tier/Run10_main_report.json) · [extension 报告](docs/experiments/v1_tier/Run10_extension_report.json) · [预注册计划](docs/experiments/v1_tier/Run10_plan.json)

## 4. 目录结构

```text
TIER-CD/
├─ models/                     # 模型、数据、训练/测试入口（每次迭代在此修改；见 models/README.md）
├─ train_scripts/              # 训练/诊断/汇总/队列/测试启动脚本（README + <Version>/<Run>/）
│  ├─ v0_baseline/Run0|Run1/   # Run0 test-as-val 四数据集；Run1 strict C1 定稿
│  └─ v1_tier/Run1…Run10/       # 每轮的训练、诊断、汇总和队列入口
├─ tools/                      # 服务器同步、指标、快照、原型库、诊断、队列与 smoke
├─ tests/                      # 本地 CPU 测试（pytest）
├─ outputs/                    # 与服务器 /home/yqwang/outputs/TIER-CD 同步的运行日志/配置/诊断（Git 跟踪）
├─ docs/
│  ├─ TIER-CD_服务器环境与数据说明.md   # 服务器、环境、数据、路径（长期维护，先读）
│  ├─ experiment_metrics.xlsx           # 指标汇总（长期维护；由 collect_metrics.py 写入）
│  ├─ experiments/                     # 正式实验记录：README + Run0_baseline.md + v1_tier/Run1–Run10 记录、计划及已完成轮次的报告
│  ├─ temporary/                       # 当前讨论稿/待验证方案（Run5–Run10 方案和索引）
│  ├─ 已归档的想法和快照/               # 归档文档 + models/指标 txt 快照（v0.1/v1.0–v1.7）+ v0_baseline/、v1_tier/
│  ├─ 参考文献/                         # 分类 PDF + 文献索引.md
│  └─ 网页版需求/                       # 网页版 ChatGPT 项目设置文本
├─ AGENTS.md                    # 新对话交接文档（项目背景/目录职责/长期维护入口/GitHub/服务器）
├─ README.md
├─ .tmp/                        # 本地临时文件、一次性脚本（不入库、不同步）
├─ .vscode/sftp.json            # 服务器连接配置（含密码，已 gitignore；只保留 sftp.example.json 模板）
└─ .gitignore / .gitattributes / .pytest_cache
```

## 5. 服务器、数据与同步

完整信息见 [TIER-CD 服务器环境与数据说明](docs/TIER-CD_服务器环境与数据说明.md)；服务器操作速查见 [AGENTS.md](AGENTS.md)。

| 用途 | 服务器路径 |
|---|---|
| 项目代码 | `/home/yqwang/projects/TIER-CD/`（远端 `outputs` 为 `/home/yqwang/outputs/TIER-CD` 的软链） |
| 训练日志 / 实验输出 | `/home/yqwang/outputs/TIER-CD/` |
| best / last / 诊断权重 | `/share_datasets/yqwang/checkpoints/TIER-CD/` |
| 预训练权重 | `/share_datasets/yqwang/pretrained_weight/torchvision/mobilenet_v2-b0353104.pth` |
| 数据集 | `/share_datasets/CD/<LEVIR-CD|WHU-CD|SYSU-CD|CDD>-256/` |

连接：`ssh yqwang@172.18.232.202`（RSML-3；密钥/密码见本地 `.vscode/sftp.json`，禁止提交）。环境：`/home/yqwang/miniforge3/envs/tiercd/bin/python`。共享 GPU 按当轮计划分配。Run9 的训练和诊断使用物理 GPU0（`CUDA_VISIBLE_DEVICES=0`）。

同步（本地执行）：

```bash
python tools/server_sync.py upload                        # 默认 models tools train_scripts docs tests README.md AGENTS.md 等并更新远端 .commit
python tools/server_sync.py download outputs --source-abs //home/yqwang/outputs/TIER-CD
python tools/server_sync.py exec "source ~/miniforge3/etc/profile.d/conda.sh && conda activate tiercd && python tools/smoke_run5.py --device cpu --skip-train"
```

### 5.1 输出与权重命名

```text
/home/yqwang/outputs/TIER-CD/<Version>/<Run>/<Dataset>/
├─ config.json / complexity.json
├─ train_log.csv / innovation_stats.jsonl / grad_diag.jsonl (Run3+)
├─ summary.json                # best F1/epoch（未舍入）、最后一行指标、best/last 权重路径
└─ diagnostics_val_{best,last}.json、diagnostics_val_epoch_{010,030,059}.json (Run5–Run10 正式分支)

/share_datasets/yqwang/checkpoints/TIER-CD/<Version>/<Run>/<Dataset>/
├─ <Dataset>_best_F1=0.xxxx.pth
├─ last.pth
└─ diagnostic_epoch_XXX.pth (Run5–Run10 指定)
```

Run10 示例为 `Run10_ALL_SYSU_seed42_strict`。本地保留 CSV、JSON、JSONL 与任务文本日志，权重仅留在服务器。

## 6. 实验工作流

1. 在 `models/` 修改/新增代码；结构或模式变化同步更新 `models/README.md`、tests 与对应 Run 文档。
2. 在 `train_scripts/v1_tier/RunN/` 固化脚本与预注册 plan（`docs/experiments/v1_tier/RunN_plan.json`），先本地 pytest+smoke，再同步服务器做 smoke。
3. 按 plan 阶段审批（`stage.approved=true`）后，用对应物理卡的队列脚本调度。Run10 入口为 [queue_gpu0.sh](train_scripts/v1_tier/Run10/queue_gpu0.sh)，训练日志写入 `$OUTPUT_ROOT/v1_tier/RunN_logs/`。
4. 训练结束先 `diagnose_one`，再 `summarize` 生成 `RunN_<stage>_report.json`，检查 gates / stop-rule / 六项差值；不通过不进入下一阶段，不接触 test。
5. 将输出同步回本地（`server_sync download`），运行 `python tools/collect_metrics.py --version v1_tier` 写入 [指标表](docs/experiment_metrics.xlsx)（Run3–Run9 行会校验 run 名、impl_version/协议/种子/模式）。
6. 把结论、失败原因、下一阶段决定写入 Run 记录；需要归档时用 `tools/build_snapshot.py` 生成 `v<X.Y>_models_metrics_snapshot_YYYYMMDD.txt` 放入 [归档区](docs/已归档的想法和快照/)。
7. 提交并推送 GitHub（代码、脚本、tests、xlsx、docs、outputs 文本产物）；随后 `server_sync.py upload` 并核对远端 `.commit`。

## 7. 仓库约定

- 代码只在 `models/` 修改；`train_scripts/` 只放启动/调度脚本，不复制模型代码；一次性脚本放 `.tmp/`（不入库）。
- 每次迭代改 `models/` 后必须跑 `python -m pytest tests -q`。Run10 自检使用 `python tools/smoke_run10.py --device cpu`。
- 训练脚本使用计划指定的物理卡，固定 `--protocol strict`、单卡全局 batch 16、200 轮、seed 42（主）；Run5 的完整固定项见 [Run5 设计与执行记录](docs/experiments/v1_tier/Run5_设计与执行记录.md) §2。
- 临时文档放 `docs/temporary/`；阶段结束后按 `docs/temporary/README.md` 移入 `docs/已归档的想法和快照/` 并在文件头注明归档日期/替代文档。
- checkpoint、预训练权重、大型数据集只留服务器；`.vscode/sftp.json` 含密码，禁止提交（仓库只保留 `sftp.example.json`）。
- 任何“零额外部署开销”“参数 <5M”“FLOPs 下降”等结论都必须有 `model_complexity()` 实测记录；未运行写“未验证”。
- 负结果、失败 seed、调参过程保留在实验记录中，不筛除、不伪造；Run0–Run5 的全部 gate 失败记录均保留。

## 8. 链接

- GitHub：<https://github.com/YuqiWang-code/TIER-CD>
- 新对话交接：[AGENTS.md](AGENTS.md)
- 服务器与数据：[docs/TIER-CD_服务器环境与数据说明.md](docs/TIER-CD_服务器环境与数据说明.md)
- 指标表：[docs/experiment_metrics.xlsx](docs/experiment_metrics.xlsx)
- [实验记录](docs/experiments/README.md) · [Run7 设计与执行记录](docs/experiments/v1_tier/Run7_设计与执行记录.md) · [Run7 汇总](docs/experiments/v1_tier/Run7_main_report.json)
- [Run9 双时相证据分配与局部结构修复](docs/temporary/TIER-CD_Run9_双时相证据分配与局部结构修复及基线稳定化方案.md) · [预注册计划](docs/experiments/v1_tier/Run9_plan.json)
- [Run10 双时相反事实证据与零均值结构修复](docs/temporary/TIER-CD_Run10_双时相反事实证据与零均值结构修复及基线稳定化方案.md) · [预注册计划](docs/experiments/v1_tier/Run10_plan.json) · [设计与执行记录](docs/experiments/v1_tier/Run10_设计与执行记录.md)
- [Run8 双时相证据与结构修复分工及基线稳定化方案](docs/temporary/TIER-CD_Run8_双时相证据与结构修复分工及基线稳定化方案.md) · [预注册计划](docs/experiments/v1_tier/Run8_plan.json)
- [Run7 基线稳定性与双模块改进方案](docs/temporary/TIER-CD_Run7_基线稳定性与双模块改进方案.md) · [预注册计划](docs/experiments/v1_tier/Run7_plan.json)
- 归档与快照：[docs/已归档的想法和快照/README.md](docs/已归档的想法和快照/README.md)
- 文献索引：[docs/参考文献/文献索引.md](docs/参考文献/文献索引.md)
- 研究约束原件（已归档）：[docs/已归档的想法和快照/TIER-CD_Project_Instructions.md](docs/已归档的想法和快照/TIER-CD_Project_Instructions.md)
