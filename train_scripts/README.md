# train_scripts/ —— 训练与测试启动脚本

每个版本、每个 Run、每个数据集一个入口脚本，按目录分层存放，禁止所有实验共用一个脚本。

## 目录

```text
train_scripts/
└─ v0_baseline/
   ├─ Run0/                     # 2026-12-12 首次基线（四数据集，test-as-val）
   │  ├─ train_levir.sh ... train_all.sh
   │  └─ test_all.sh
   └─ Run1/                     # 基线诊断与配方候选（strict 主协议）
      ├─ train_one.sh           # 通用单实验入口
      ├─ train_p0_sysu.sh       # P0：R0/L1/A1/T1 on SYSU
      ├─ train_final_all.sh     # C1 四数据集
      └─ test_final_all.sh      # strict 冻结后 test 一次
```

## 约定

- 服务器项目目录 `/home/yqwang/projects/TIER-CD`，环境 `tiercd`，双卡 `torchrun --nproc_per_node=2`。
- 输出：`/home/yqwang/outputs/TIER-CD/<Version>/<Run>/<DATASET>/`；
  权重：`/share_datasets/yqwang/checkpoints/TIER-CD/<Version>/<Run>/<DATASET>/`，只保留
  `<DATASET>_best_F1=0.xxxx.pth` 与 `last.pth`。
- `protocol=strict` 时训练只评 val，test 由 `models/test.py` 在冻结后跑一次；`test-as-val` 仅用于 Run0 复现。
- 脚本本身提交 Git；脚本里不得出现密码。
- 启动前先 `bash tools/server_sync.sh`（或 `python tools/server_sync.py upload`）同步代码。

## 常用命令

```bash
# Run1 单实验
bash train_scripts/v0_baseline/Run1/train_one.sh L1 SYSU 42 --loss-type softmax

# Run1 P0 串行
bash train_scripts/v0_baseline/Run1/train_p0_sysu.sh

# 定稿测试
bash train_scripts/v0_baseline/Run1/test_final_all.sh C1 42
```
