# docs/experiments/ —— 正式实验记录

每个有结论的实验一份 Markdown，命名：`Run<编号>_<简称>.md`（例：`Run0_baseline.md`）。

## 最新实验

[Run8 双时相证据与结构修复分工](v1_tier/Run8_设计与执行记录.md)采用 `run8-evidence-2`，已完成服务器 CPU 与 GPU1 BF16 冒烟、固定样本重算。[主阶段](v1_tier/Run8_plan.json)已批准。GPU1 按空闲显存并行调度两库的 2 个前缀、8 组训练和 40 份验证诊断，完成后汇总。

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
