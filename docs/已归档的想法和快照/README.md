# docs/已归档的想法和快照/ —— 归档区

## 用途

1. 归档不再使用的 Markdown 文档（旧方案、废弃路线、阶段性总结、研究约束原件）；
2. 保存“每迭代版本的代码 + 指标”快照，便于脱离 Git 快速回看某一版模型实现。

## 内容索引

| 路径 | 内容 |
|---|---|
| `v0.1_models_metrics_snapshot_20261214.txt` | v0.1（v0_baseline / Run1 定稿）代码 + 指标快照：21 行指标（test-as-val / strict-val / strict-test 分列）、`models/` 全部源码、冻结配方与复杂度 |
| `v1.0_models_metrics_snapshot_20261215.txt` | v1.0（v1_tier / Run1）代码 + 指标快照：3 行 strict-val 指标（B/I/E，SYSU seed42，阶段 A 未过门、未跑 test）、`models/` 全部源码（含 innovations）、Run1 配方与 bank 信息 |
| `v1.1_models_metrics_snapshot_20261216.txt` | v1.1（v1_tier / Run2+Run3）代码 + 指标快照：11 行 strict-val 指标（Run1 3 + Run2 3 + Run3 5，SYSU seed42，Run2/Run3 screen 门均 fail、未冻结、未跑 test）、`models/` 全部源码（含 innovations v2/v3 与 EvidenceRouter）、Run3 pulse 配方/各臂结果/bank/复杂度与队列入口 |
| `v1.2_models_metrics_snapshot_20261222.txt` | v1.2（v1_tier / Run4+Run5）代码 + 指标快照：19 行 v1_tier strict-val 指标（Run1 3 + Run2 3 + Run3 5 + Run4 5 + Run5 screen 3：B/P/R，Run5 门未过、未冻结、未访问 test）、`models/` 全部源码（含 innovations v4/v5、v5 训练/诊断接入）、Run4/Run5 配方、门判定与产物说明 |
| `v1.3_models_metrics_snapshot_20261224.txt` | v1.3（v1_tier / Run6）代码 + 指标快照：27 行 v1_tier strict-val 指标（Run6 新增 8 臂：LEVIR/SYSU × ALL/E/I/B，所有非 B 臂 performance 门 fail、未冻结、未访问 test）、`models/` 全部源码（含 innovations v6、v6 训练/诊断接入）、Run6 固定协议/审核修复/最终结果/门控/产物说明 |
| [v1.4_models_metrics_snapshot_20261227.txt](v1.4_models_metrics_snapshot_20261227.txt) | v1.4（Run7，提交 `80b6a13`）收录 35 条 v1_tier 指标、33 份模型源码与说明、两库八组配对消融及 40 份诊断的汇总结论。仅 SYSU-ALL 六项齐升，双数据集总门未通过。 |
| [v1.5_models_metrics_snapshot_20261228.txt](v1.5_models_metrics_snapshot_20261228.txt) | v1.5（Run8，提交 `196dee3`，训练版本 `958a1a1`）收录 43 条 v1_tier 指标、36 份模型源码与说明、两库八组配对消融及 40 份诊断的汇总结论。LEVIR-ALL 六项齐升，SYSU 的 E 组 F1 最高，双数据集总门未通过。 |
| [v1.6_models_metrics_snapshot_20261229.txt](v1.6_models_metrics_snapshot_20261229.txt) | v1.6（Run9，提交 `386af82`，训练版本 `61c33aa`）收录 51 条 v1_tier 指标、39 份模型源码与说明、两库八组配对消融和 40 份诊断的汇总结论。LEVIR 的 E 组和 SYSU 的 I 组取得各库最高 F1，双数据集总门未通过。 |
| [v1.7_models_metrics_snapshot_20270102.txt](v1.7_models_metrics_snapshot_20270102.txt) | v1.7（Run10，提交 `795928f`，训练版本 `run10-evidence-2`，部署 C10）收录 67 条 v1_tier 指标、43 份模型源码与说明、四库 16 组消融和 80 份诊断的汇总结论。四库最高 F1 均为 E（ECSR-v10），增量 +0.0048~+0.2486pp 均未过 +0.50pp 性能门，未冻结候选，test 未访问。 |
| `项目初始化记录.md` | 项目建立时的目录、环境与数据核验记录 |
| `TIER-CD_Project_Instructions.md` | 研究约束原件（2026-12-21 自 `docs/temporary/` 归档；长期约束见根目录 README §1） |
| `TIER-CD_Run3_训练复盘与轻量化六指标改进方案.md` | Run3 后的六指标复盘与改进思路（已归档） |
| [v0_baseline/](v0_baseline/) | HAM-CD 源码核验、基线任务书、[执行记录](v0_baseline/Run1_执行记录.md)、[冻结清单](v0_baseline/Run1_C1_freeze.json)、[定稿报告](v0_baseline/Run1_定稿报告.md) 与 `v1_tier/` 归档前的基线过程文档 |
| [v1_tier/](v1_tier/) | ICTPD 与 ECSR 的 Run1–Run3 设计及实施任务书（Run4–Run9 记录在 `docs/experiments/v1_tier/`，Run5–Run9 方案在 `docs/temporary/`） |

## 阶段文档索引

2026-12-16 首次归档 Run1–Run3 任务书；2026-12-21/22 用户整理将项目指令与 Run3 复盘移入本区。当前方案见[临时文档](../temporary/README.md)，正式结果见[实验记录](../experiments/README.md)。

| 阶段 | 历史文档 | 现行说明或执行结果 |
|---|---|---|
| 项目初始化 | [初始化记录](项目初始化记录.md) | [服务器环境与数据说明](../TIER-CD_服务器环境与数据说明.md) |
| v0 基线 | [HAM-CD 源码核验](v0_baseline/HAM-CD_源码核验.md) · [Run1 任务书](v0_baseline/TIER-CD_Baseline_Run1.md) · [收尾与冻结方案](v0_baseline/TIER-CD_Run1_Final_Baseline_Validation.md) | [Run1 定稿报告](v0_baseline/Run1_定稿报告.md) |
| v1 Run1 | [创新模块实施方案](v1_tier/TIER-CD_v1_TIER_Run1_创新模块实施方案.md) | [Run1 设计与执行记录](../experiments/v1_tier/Run1_设计与执行记录.md) |
| v1 Run2 | [审计与迭代方案](v1_tier/TIER-CD_v1_tier_Run2_Audit_and_Iteration.md) | [Run2 设计与执行记录](../experiments/v1_tier/Run2_设计与执行记录.md) |
| v1 Run3 | [Run3 任务书](v1_tier/TIER-CD_Run3_DSH.txt) | [Run3 设计与执行记录](../experiments/v1_tier/Run3_设计与执行记录.md) |
| v1 Run4 | （方案以 `Run4_plan.json` 与正式记录留档） | [Run4 设计与执行记录](../experiments/v1_tier/Run4_设计与执行记录.md) |
| v1 Run5 | 方案在 [临时文档](../temporary/TIER-CD_Run5_轻量化变化检测改进方案.md) | [Run5 设计与执行记录](../experiments/v1_tier/Run5_设计与执行记录.md) |
| v1 Run6 | 方案在 [临时文档](../temporary/TIER-CD_Run6_双时相证据解耦与结构修复改进方案.md) | [Run6 设计与执行记录](../experiments/v1_tier/Run6_设计与执行记录.md) · [Run6_main_report](../experiments/v1_tier/Run6_main_report.json) |
| v1 Run7 | [基线稳定性与双模块改进方案](../temporary/TIER-CD_Run7_基线稳定性与双模块改进方案.md) | [Run7 设计与执行记录](../experiments/v1_tier/Run7_设计与执行记录.md) · [Run7_main_report](../experiments/v1_tier/Run7_main_report.json) |
| v1 Run8 | [双时相证据与结构修复分工及基线稳定化方案](../temporary/TIER-CD_Run8_双时相证据与结构修复分工及基线稳定化方案.md) | [Run8 设计与执行记录](../experiments/v1_tier/Run8_设计与执行记录.md) · [Run8_main_report](../experiments/v1_tier/Run8_main_report.json) |
| v1 Run9 | [双时相证据分配与局部结构修复及基线稳定化方案](../temporary/TIER-CD_Run9_双时相证据分配与局部结构修复及基线稳定化方案.md) | [Run9 执行结果](../experiments/v1_tier/Run9_设计与执行记录.md#6-执行结果) · [Run9_main_report](../experiments/v1_tier/Run9_main_report.json) |

## 快照格式

每个版本一个 txt，命名：

```text
v<主版本>.<次版本>_models_metrics_snapshot_YYYYMMDD.txt
```

内容顺序：

1. 版本号、日期、Git commit、一句话变更说明；
2. `docs/experiment_metrics.xlsx` 中该版本的全部结果（转成文本表格）；
3. `models/` 下所有源码文件（按路径排序，`===== 文件路径 =====` 分隔）；
4. 关键配置与训练脚本要点（`tools/build_snapshot.py --section-file` 可自定义）。

生成器：

```bash
python tools/build_snapshot.py --version 1.2 --metrics-version v1_tier \
  --summary "Run4 + Run5 screen（B/P/R）后代码与指标" \
  --section-file .tmp/section4_text.txt --out docs/已归档的想法和快照/v1.2_models_metrics_snapshot_20261222.txt
```

## 规则

- 快照生成后不再修改；新迭代生成新快照；
- 被归档的 md 在文件头注明“已归档 + 日期 + 替代文档”；
- 快照文件可能较大，但属于文本，允许提交 Git；权重与日志快照不放入本目录；
- 2026-12-21 用户已把 `TIER-CD_Project_Instructions.md` 与 `TIER-CD_Run3_训练复盘与轻量化六指标改进方案.md` 整理到本区（未提交的整理改动不要回滚）。
