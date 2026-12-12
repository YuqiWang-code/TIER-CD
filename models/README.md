# models/ —— TIER-CD 代码

所有模型、数据、训练、测试代码都放在本目录，每次迭代直接在这里修改（历史版本通过 `docs/已归档的想法和快照/` 的代码快照与 Git 提交回溯）。

## 建议结构（Run 0 开始逐步建立）

```text
models/
├─ tiercd/
│  ├─ __init__.py
│  ├─ backbones/        # mobilenetv2.py / emotiny.py / tinynext.py，统一输出 4 尺度
│  ├─ modules/
│  │  ├─ tfs.py         # 时序融合（Concat / Diff / Cross-Attn）
│  │  ├─ decoder.py     # 深到浅轻量解码器
│  │  ├─ ictpd.py       # 创新1：干预条件三元证据解耦（训练期）
│  │  └─ ecsr.py        # 创新2：证据一致性结构修复（训练期）
│  ├─ losses.py         # CE / Lovász / Dice / ICTPD / ECSR
│  ├─ metrics.py        # TP/FP/TN/FN → Recall/Precision/OA/F1/IoU/Kappa
│  ├─ complexity.py     # Params / FLOPs 统计
│  ├─ data/             # Dataset、增强、list 读取
│  └─ engine/           # train / validate / test 循环
├─ configs/             # YAML：模型、数据、优化器、loss 权重、协议
├─ train.py
├─ test.py
└─ infer.py
```

## 约定

- 骨干必须输出 4 个尺度（stride 4/8/16/32），并显式记录预训练权重路径与缺失键；
- 部署路径只包含最终推理必需的模块；训练期辅助模块（ICTPD/ECSR）不得进入部署模型的 state_dict 统计；
- 任何复杂度数字由脚本实测生成，写进 `docs/experiment_metrics.xlsx` 与实验记录；
- 不在 `models/` 放数据、日志、权重；这些走 `/share_datasets/`、`/home/yqwang/outputs/TIER-CD/`、`/share_datasets/yqwang/checkpoints/TIER-CD/`。
