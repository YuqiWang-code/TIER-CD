# docs/experiments/ —— 正式实验记录

每个有结论的实验一份 Markdown，命名：`Run<编号>_<简称>.md`（例：`Run0_baseline.md`）。

## 最新实验

[Run10 设计与执行记录](v1_tier/Run10_设计与执行记录.md)与[计划](v1_tier/Run10_plan.json)已就绪。主阶段和扩展阶段各 51 项，已批准在 GPU0 依次执行。SYSU 独立对照另计 2 项，未批准。

[Run9 配对消融](v1_tier/Run9_设计与执行记录.md#6-执行结果)于 2026-12-29 完成，两库八组均已写入[指标表](../experiment_metrics.xlsx)。[正式报告](v1_tier/Run9_main_report.json)覆盖 40 份验证诊断。LEVIR 以 E 组 F1 最高（90.9313%），SYSU 以 I 组最高（81.5649%）。ALL 相对本库 B 分别为 −0.0202 和 +0.2821 pp。双数据集总门未通过，未冻结候选，未访问 test。

[Run9 预注册计划](v1_tier/Run9_plan.json) · [服务器 CPU 冒烟](v1_tier/Run9_cpu_smoke.json) · [GPU0 BF16 冒烟](v1_tier/Run9_gpu_smoke.json) · [队列状态](../../outputs/v1_tier/Run9_queue_state.json)

[Run8 双时相证据与结构修复分工](v1_tier/Run8_设计与执行记录.md#8-执行结果)于 2026-12-28 完成。两库八组 strict-val 均已写入[指标表](../experiment_metrics.xlsx)，[正式报告](v1_tier/Run8_main_report.json)汇总 40 份诊断。LEVIR-ALL 六项齐升，F1 达 91.0544%（+0.1619 pp）。SYSU-ALL 的 F1 为 81.3084%（+0.1432 pp），Recall 降低 0.1698 pp。两库均未达到[预注册计划](v1_tier/Run8_plan.json)要求的 +0.50 pp，未冻结候选，未访问 test。

[Run7 配对消融](v1_tier/Run7_设计与执行记录.md) 于 2026-12-27 完成。两库八组 strict-val 均已写入[指标表](../experiment_metrics.xlsx)，[正式报告](v1_tier/Run7_main_report.json)收录 40 份诊断的汇总与门控判定。SYSU-ALL 六项齐升，两库 ALL 均未达到 F1 提升 0.50 pp 的要求。

## 模板

```markdown
# Run0 Baseline

- 日期：
- 代码版本（Git commit）：
- 假设 / 目的：
- 配置差异：
- 数据集与协议：
- 随机种子：
- 训练日志：/home/yqwang/outputs/...
- 权重：/share_datasets/yqwang/checkpoints/TIER-CD/...

## 结果（test）

| Dataset | Recall | Precision | OA | F1 | IoU | Kappa | Params 部署(M) | FLOPs(G) |
|---|---|---|---|---|---|---|---|---|
| LEVIR-CD-256 | | | | | | | | |

## 结论

- 一句话结论：
- 原因分析：
- 下一步：
- 是否进入指标表：是/否
```

## 规则

- 数字必须来自服务器实际运行，附日志路径；
- 失败的实验也记录（假设、现象、原因），避免重复踩坑；
- 与 `docs/experiment_metrics.xlsx` 同步：表中一行对应这里的一次完整实验。
