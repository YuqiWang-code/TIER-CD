# docs/experiments/ —— 正式实验记录

每个有结论的实验一份 Markdown，命名：`Run<编号>_<简称>.md`（例：`Run0_baseline.md`）。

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
