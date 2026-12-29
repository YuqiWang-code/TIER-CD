# docs/temporary/ —— 临时文档

存放当前讨论稿和待验证的实验方案；实验结果以[正式实验记录](../experiments/README.md)为准。

## 当前文档

- [Run9 双时相证据分配与局部结构修复及基线稳定化方案](TIER-CD_Run9_双时相证据分配与局部结构修复及基线稳定化方案.md) 根据 Run8 八组全量曲线、40 份诊断和 72 条梯度记录，分析两库叠加差异。提出同图同向分配 ICTPD 梯度、扩展 ECSR 的正常输出监督，并单独降低 SYSU 后期骨干学习率。含固定样本测算和八组实验设计。2026-12-29 两库八组完成，LEVIR 以 E 组最佳，SYSU 以 I 组最佳。双数据集总门未通过。见[执行结果](../experiments/v1_tier/Run9_设计与执行记录.md#6-执行结果)和[正式报告](../experiments/v1_tier/Run9_main_report.json)。
- [Run8 双时相证据与结构修复分工及基线稳定化方案](TIER-CD_Run8_双时相证据与结构修复分工及基线稳定化方案.md) 以四库轻量模型为参照，依据 Run7 八组训练、40 份诊断和固定样本重算，采用 ICTPD 剩余证据质量补偿、ECSR 多距离边界配对和前景内分层补缺。SYSU 四组共用后期弱光度。2026-12-28 两库八组完成，LEVIR-ALL 六项齐升，SYSU 由 E 组取得最高 F1，双数据集总门未通过。见[执行结果](../experiments/v1_tier/Run8_设计与执行记录.md#8-执行结果)与[汇总报告](../experiments/v1_tier/Run8_main_report.json)。
- [Run7 基线稳定性与双模块改进方案](TIER-CD_Run7_基线稳定性与双模块改进方案.md) 根据 Run6 训练曲线与 40 份诊断，提出共用前五轮训练状态、ICTPD 双视图冲突加权与 ECSR 正常预测修复。两库八组已完成，SYSU-ALL 六项齐升，双数据集总门未通过。见[正式记录](../experiments/v1_tier/Run7_设计与执行记录.md)与[汇总报告](../experiments/v1_tier/Run7_main_report.json)。
- [Run6 双时相证据解耦与结构修复改进方案](TIER-CD_Run6_双时相证据解耦与结构修复改进方案.md) 保留双模块设计和 2024–2026 年期刊调研。两库八组消融已完成，见 [Run6 正式记录](../experiments/v1_tier/Run6_设计与执行记录.md)。
- [Run5 轻量化变化检测改进方案](TIER-CD_Run5_轻量化变化检测改进方案.md) 保留 E5/E5_REGION/I5 原始设计与预注册口径。B/P/R 已完成，见 [Run5 正式记录](../experiments/v1_tier/Run5_设计与执行记录.md)。

## 已归档（2026-12-21/22）

- `TIER-CD_Project_Instructions.md`（研究约束原件）与 `TIER-CD_Run3_训练复盘与轻量化六指标改进方案.md` 已移入[已归档的想法和快照](../已归档的想法和快照/README.md)，不再作为当前任务书；长期约束请以 README §1 与归档原件为准。

## 归档规则

阶段结束后，将旧任务书和过程性文档移入[已归档的想法和快照](../已归档的想法和快照/README.md)，并在归档文件头注明归档日期与替代文档。长期维护的说明和指标表保留在 `docs/` 顶层。
