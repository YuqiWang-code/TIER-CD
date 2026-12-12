# train_scripts/ —— 训练与测试启动脚本

每个版本、每个 Run、每个数据集（必要时每个种子）一个脚本，按目录分层存放，禁止所有实验共用一个脚本。

## 目录格式

```text
train_scripts/
└─ <Version>/                 # 如 Run0_baseline、Run1_backbone
   └─ <RunName>/              # 如 mobilenetv2_concat
      ├─ train_levir_seed42.sh
      ├─ train_sysu_seed42.sh
      ├─ test_levir_seed42.sh
      └─ README.md            # 该 Run 的假设、配置差异、启动命令、结果链接
```

## 脚本约定

```bash
#!/usr/bin/env bash
set -euo pipefail
source ~/miniforge3/etc/profile.d/conda.sh
conda activate tiercd
cd /home/yqwang/projects/TIER-CD
export CUDA_VISIBLE_DEVICES=0

python -m models.train \
  --config models/configs/run0_levir.yaml \
  --seed 42 \
  --output-dir /home/yqwang/outputs/TIER-CD/Run0_baseline/mobilenetv2_concat/levir/seed42
```

- 日志与权重写到 `/home/yqwang/outputs/TIER-CD/<Version>/<RunName>/<Dataset>/seed<SEED>/`；
- best 权重复制到 `/share_datasets/yqwang/checkpoints/TIER-CD/`，文件名必须含 `F1=0.xxxx`，例如
  `TIERCD_Run0_LEVIR_seed42_epoch12_F1=0.9123.pth`，同目录只保留 best 与 `last.pth`；
- 测试脚本复用训练脚本的环境与配置，显式写 `--checkpoint` 绝对路径；
- 脚本本身提交 Git；脚本里不得出现密码。
