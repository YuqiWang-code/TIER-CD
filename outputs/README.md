# outputs/ —— 本地训练日志镜像

本目录与服务器 `/home/yqwang/outputs/TIER-CD/` 对应，通过 `python tools/server_sync.py download` 拉取。

## 目录对应

```text
本地 outputs/<Version>/<RunName>/<Dataset>/seed<SEED>/
服务器 /home/yqwang/outputs/TIER-CD/<Version>/<RunName>/<Dataset>/seed<SEED>/
```

每个实验目录应包含：

- `train.log`：每个 epoch 的 loss 与 test 六指标（Recall/Precision/OA/F1/IoU/Kappa）+ 当前 Params(M)/FLOPs(G)；
- `metrics.csv`：逐 epoch 结构化指标，便于画图；
- `config.yaml`：本次实验的完整配置快照；
- `tensorboard/`：可选。

## 规则

- 只同步日志与小型结果文件；权重、大数组不下载（在服务器路径记录）；
- `outputs/` 中的日志默认不提交 Git（`.gitignore` 已排除 `*.tfevents.*` 等），需要长期保存的结论写入 `docs/experiments/` 与 `docs/experiment_metrics.xlsx`。
