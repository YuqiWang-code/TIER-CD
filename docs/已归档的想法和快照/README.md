# docs/已归档的想法和快照/ —— 归档区

## 用途

1. 归档不再使用的 Markdown 文档（旧方案、废弃路线、阶段性总结）；
2. 保存“每迭代版本的代码 + 指标”快照，便于脱离 Git 快速回看某一版模型实现。

## 内容索引

| 路径 | 内容 |
|---|---|
| `v0.1_models_metrics_snapshot_20261214.txt` | v0.1（v0_baseline / Run1 定稿）代码 + 指标快照：21 行指标（test-as-val / strict-val / strict-test 分列）、`models/` 全部源码、冻结配方与复杂度 |
| `v1.0_models_metrics_snapshot_20261215.txt` | v1.0（v1_tier / Run1）代码 + 指标快照：3 行 strict-val 指标（B/I/E，SYSU seed42，阶段 A 未过门、未跑 test）、`models/` 全部源码（含 innovations）、Run1 配方与 bank 信息 |
| `v1.1_models_metrics_snapshot_20261216.txt` | v1.1（v1_tier / Run2+Run3）代码 + 指标快照：11 行 strict-val 指标（Run1 3 + Run2 3 + Run3 5，SYSU seed42，Run2/Run3 screen 门均 fail、未冻结、未跑 test）、`models/` 全部源码（含 innovations v2/v3 与 EvidenceRouter）、Run3 pulse 配方/各臂结果/bank/复杂度与队列入口 |
| `v0_baseline/` | v0 基线 Run1 执行记录（协议、B1/B2/B3、阶段二/三判定、正式 test）、冻结清单 `Run1_C1_freeze.json`、定稿报告 `Run1_定稿报告.md`，2026-12-13 由 `docs/v0_baseline/` 迁入 |

## 快照格式

每个版本一个 txt，命名：

```text
v<主版本>.<次版本>_models_metrics_snapshot_YYYYMMDD.txt
```

内容顺序：

1. 版本号、日期、Git commit、一句话变更说明；
2. `docs/experiment_metrics.xlsx` 中该版本的全部结果（转成文本表格）；
3. `models/` 下所有源码文件（按路径排序，`===== 文件路径 =====` 分隔）；
4. 关键配置 YAML 与训练脚本要点。

## 规则

- 快照生成后不再修改；新迭代生成新快照；
- 被归档的 md 在文件头注明“已归档 + 日期 + 替代文档”；
- 快照文件可能较大，但属于文本，允许提交 Git；权重与日志快照不放入本目录。
