# tools/ —— 长期使用的工具

| 工具 | 用途 |
|---|---|
| `server_sync.py` | 本地 ↔ 服务器同步（paramiko SFTP），上传代码/文档，下载 outputs；自动忽略大文件与本地凭据 |
| `remote_run.py` | 在服务器后台启动/查看/停止训练任务，日志写入 `<remotePath>/logs/` |
| `dataset_stats.py` | 数据集划分、完整性、变化像素比统计（需在服务器 tiercd 环境运行） |
| `smoke_check.py` | 服务器环境 + 数据集 + 预训练权重 + 骨干前向/FLOPs 的端到端自检 |
| `collect_metrics.py` | 从 `outputs/*/*/*/train_log.csv` 汇总 best 指标，写入 `docs/experiment_metrics.xlsx` |

## 常用命令

```bash
# 同步代码与文档
python tools/server_sync.py upload models tools train_scripts docs README.md
# 下载训练日志（远端绝对路径；Git Bash 下用 // 前缀避免 MSYS 把 /home 转成 C:/Users/...）
python tools/server_sync.py download outputs --source-abs //home/yqwang/outputs/TIER-CD

# 远端执行
python tools/server_sync.py exec "source ~/miniforge3/etc/profile.d/conda.sh && conda activate tiercd && python tools/smoke_check.py"

# 后台训练（或直接用 train_scripts 里的脚本 + tmux）
python tools/remote_run.py start --name run0_levir_s42 --gpu 0 --cmd "torchrun --nproc_per_node=2 --master_port=29521 -- models/train.py --dataset LEVIR --version v0_baseline --run Run0_levir_seed42"
python tools/remote_run.py list
python tools/remote_run.py tail --name run0_levir_s42 --lines 80
python tools/remote_run.py stop --name run0_levir_s42

# 汇总指标（先下载 outputs；--dry-run 只打印）
python tools/collect_metrics.py --dry-run
python tools/collect_metrics.py
```

## 约定

- 工具只放通用、可复用的脚本；一次性的分析脚本放 `.tmp/`（不提交）。
- 所有工具读取 `.vscode/sftp.json`，该文件含密码，已在 `.gitignore` 中排除。
- 改动工具后先在本地 `python -m py_compile`，再同步到服务器验证。
- `server_sync.py` 的 `download` 默认从项目根下的相对路径取；同步项目之外的绝对目录用 `--source-abs`。
