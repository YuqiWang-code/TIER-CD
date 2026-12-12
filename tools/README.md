# tools/ —— 长期使用的工具

| 工具 | 用途 |
|---|---|
| `server_sync.py` | 本地 ↔ 服务器同步（paramiko SFTP），上传代码/文档，下载 outputs；自动忽略大文件与本地凭据 |
| `remote_run.py` | 在服务器后台启动/查看/停止训练任务，日志写入 `<remotePath>/logs/` |
| `dataset_stats.py` | 数据集划分、完整性、变化像素比统计（需在服务器 tiercd 环境运行） |
| `smoke_check.py` | 服务器环境 + 数据集 + 预训练权重 + 骨干前向/FLOPs 的端到端自检 |

## 常用命令

```bash
# 同步代码与文档
python tools/server_sync.py upload models tools train_scripts docs README.md
python tools/server_sync.py download outputs

# 远端执行
python tools/server_sync.py exec "source ~/miniforge3/etc/profile.d/conda.sh && conda activate tiercd && python tools/smoke_check.py"

# 后台训练
python tools/remote_run.py start --name run0_levir_s42 --gpu 0 --cmd "python -m models.train --config models/configs/run0_levir.yaml"
python tools/remote_run.py list
python tools/remote_run.py tail --name run0_levir_s42 --lines 80
python tools/remote_run.py stop --name run0_levir_s42
```

## 约定

- 工具只放通用、可复用的脚本；一次性的分析脚本放 `.tmp/`（不提交）。
- 所有工具读取 `.vscode/sftp.json`，该文件含密码，已在 `.gitignore` 中排除。
- 改动工具后先在本地 `python -m py_compile`，再同步到服务器验证。
