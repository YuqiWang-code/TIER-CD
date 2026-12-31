# tools/ —— 长期使用的工具

## Run10

- [计划](../docs/experiments/v1_tier/Run10_plan.json)和[队列](queue_run10.py)区分 main、extension 与 raw，预演为 51、51 和 2 项。按[运行说明](../train_scripts/v1_tier/Run10/README.md)启动。
- [训练前验证](smoke_run10.py)检查 C10 部署、16 组分支、SYSU EMA、断点恢复与诊断。GPU 严格模式使用四库各 32 个训练批次测梯度与显存。自动预检遇到 CUDA 显存不足时，队列保留卡锁并提高预检空闲门槛至至少 8,192 MiB，等待后重试，其他错误停止。
- [诊断](diagnose_v10.py)使用同库固定的 256 对 val，ALL 同时匹配 B/I/E，覆盖 4 个视图、对象和跨轮净纠错。[汇总](summarize_v10_val.py)从全量逐轮计数恢复六项和门控，单列四库目标差、主阶段历史对比与独立的 raw 判定。
- [指标收集](collect_metrics.py)仅接收两阶段配对通过且完成 200 轮的正式组，排除 PREFIX 与 RAW。

## Run9

- [配对队列](queue_run9.py)读取[计划](../docs/experiments/v1_tier/Run9_plan.json)，与 Run8 复用依赖调度。预演 `python tools/queue_run9.py --dry-run` 可查看 2 个前缀、8 次分支训练、40 次诊断和 1 次汇总。
- [冒烟](smoke_run9.py)检查 10 条训练命令、八组部署、两库 ALL 的 59→60 断点、SYSU 四组跨轮诊断。服务器加 `--strict-assets` 核验原型库和多进程配对。GPU0 下记录五个阶段与 ALL 恢复步的分配、保留显存峰值及本进程步末显存。
- [近 FP 受压量](run9_fp_pressure.py) 在服务器项目根目录用 `python -m tools.run9_fp_pressure` 复算。读取两库 Run8-ALL 三个固定检查点和 val，按总转移量归一，输出 [A/B/C 结果](../docs/experiments/v1_tier/Run9_fp_pressure.json)。
- [诊断](diagnose_v9.py)固定起点像素，对照 I/B、E/B、ALL/E 的起点与终点，区分共同错误、原有分歧、弱 TP 损伤和新增修复。仅使用 val。
- [汇总](summarize_v9_val.py)重算全量六项和预注册门，统计分轮梯度、分区净纠错和 SYSU 相对 Run8 的召回恢复、综合稳定化与同起点对照。先用 `--dry-run` 预览。完成后再通过 [指标收集](collect_metrics.py) 写入正式结果。Run7–Run9 的日期取队列中各训练任务完成的北京时间，缺少队列记录时沿用训练日志的修改日期。

## Run8

- [queue_run8.py](queue_run8.py) 根据[计划](../docs/experiments/v1_tier/Run8_plan.json)编排两库八组、两个公共前缀、40 份诊断和最终汇总。`--dry-run` 可在批准前预演。启动与恢复见[脚本说明](../train_scripts/v1_tier/Run8/README.md)。
- [smoke_run8.py](smoke_run8.py) 检查 10 条命令、八组配对和部署、两库 ALL 的 59→60 恢复、SYSU-ALL 的 B/E/跨轮转移与证据分桶。服务器 `--strict-assets` 另以真实预训练权重和原型验证，并用 8 个 worker 核对 SYSU 四组光度切换后的样本顺序、图像和标签。合成输入、检查点只留在临时目录。
- [diagnose_v8.py](diagnose_v8.py) 区分自选区域、B 公共窗、ALL 对 E 的转移。跨轮只比较 10→30、30→59、59→199，在去重后的起点候选上分开报告支持、反向、零支持三类及 I7 对照。全程使用 val。
- [summarize_v8_val.py](summarize_v8_val.py) 从全量混淆矩阵重算六项。核对配对、错误分区、同类 B/E 与跨轮参考的独立计数。每个辅助分支 12 条梯度，分轮报告范数比与余弦中位数。分段汇总补偿前后方向梯度、分距离配对、内部分层覆盖与重放损伤。主门与模块贡献分开判定。
- [collect_metrics.py](collect_metrics.py) 仅接纳配对通过且完成 200 轮的 Run8 正式分支。PREFIX 不入表。历史 Run7 保留原有的 9 条梯度口径。

## Run7

- [queue_run7.py](queue_run7.py) 读取 [预注册计划](../docs/experiments/v1_tier/Run7_plan.json)。同卡串行处理 2 个公共前缀、8 组训练、40 份 val 诊断和 1 次汇总。未审批时可以预演。
- [smoke_run7.py](smoke_run7.py) 解析 10 条训练命令，用合成数据验证 8 组前后向、梯度和部署一致性，并复测 C1。服务器增加 `--strict-assets` 校验两库原型文件。
- [diagnose_v7.py](diagnose_v7.py) 按检查点类型匹配 B，分析冲突权重、光度翻转、窗口覆盖与同图修复。前缀最佳权重标明证据尚未启用。
- [summarize_v7_val.py](summarize_v7_val.py) 核对公共前缀、教师预热期配对、五类验证诊断和启用模块分支的九条梯度记录。六项指标与训练共用全量混淆矩阵公式，另报分段轨迹、连续五轮均值、Tail20 和独立模块贡献。指标表只收配对通过、完整记录 200 轮的正式分支。

```bash
python tools/smoke_run7.py --device cpu
python tools/queue_run7.py --output-root outputs --dry-run
python tools/summarize_v7_val.py --output-root outputs --dry-run
```

## 通用与历史工具

| 工具 | 用途 |
|---|---|
| `server_sync.py` | 本地 ↔ 服务器同步（paramiko SFTP）：`upload`（默认 `models tools train_scripts docs tests README.md AGENTS.md .gitignore .gitattributes`，并写远端 `.commit`）、`download`（默认 `outputs`）、`exec`（远端命令）、`check`；自动忽略 `.vscode`、`.tmp`、权重等大文件 |
| `remote_run.py` | 在服务器后台启动/查看/停止训练任务，日志写入 `<remotePath>/logs/` |
| `dataset_stats.py` | 数据集划分、完整性、变化像素比统计（需在服务器 tiercd 环境运行） |
| `smoke_check.py` | 服务器环境 + 数据集 + 预训练权重 + 骨干前向/FLOPs 的端到端自检 |
| `collect_metrics.py` | 从 `outputs/<version>/*/*/train_log.csv` 汇总 best 指标写入 `docs/experiment_metrics.xlsx`；支持 `--version <v>`、`--dry-run`；Run3–Run6 行校验 run 名/impl_version/protocol/seed/modes 与 summary best_f1 |
| `build_snapshot.py` | 将 `models/` 全部源码 + 指定 metrics-version 的 xlsx 指标合成 `docs/已归档的想法和快照/vX.Y_models_metrics_snapshot_YYYYMMDD.txt`；`--section-file` 可替换第 4 部分 |
| `build_ictpd_bank.py` | 构建 K=16 训练集原型库 tar.gz（Run2/Run4/Run5 共用 SYSU 冻结资产；Run6 另需构建 LEVIR-CD-256 库并回填 `Run6_plan.json` sha256） |
| `build_ictpd_v4_stats.py` | 从 Run3 固定 val 子集生成 Run4 ICTPD v4 中心统计（Run5 不使用） |
| `build_run1_freeze.py` / `build_v1_freeze.py` / `build_v2_freeze.py` / `build_v3_freeze.py` | 各轮资产/权重/结果冻结清单生成（Run4/5 的冻结配置在 `docs/experiments/v1_tier/Run4_asset_freeze.json` 与 `Run5_plan.json`） |
| `diagnose_v1.py` … `diagnose_v6.py` | 固定验证子集机制诊断；Run5 `diagnose_v5.py`（schema `run5-diagnostics-1`）；Run6 `diagnose_v6.py`（schema `run6-diagnostics-1`）：六项 staged 指标、阈值扫描、四组错误/子类统计、同图像素转移、±20% 局部/光度扰动、I6 证据与参考模型对比；只读 val。Run6 必须给 `--reference-checkpoint`（同数据集 B best），四组错误/重放/光度窗口统一由 B 参考预测生成；`--reference-config` 用于兼容旧清洗后 checkpoint 的输入配置 |
| `summarize_run1_val.py` / `summarize_v1_val.py` … `summarize_v6_val.py` | 汇总各臂 strict-val 指标并评估预注册门槛；Run5 支持 `--check-run`、`--emit-stage`、`--dry-run`（schema `run5-screen-report-1`）；Run6 输出 schema `run6-report-1`（performance/six_metrics/module_contribution/interaction + identity 校验），支持 `--dry-run`、`--emit-stage`（当前 stage 只允许 `main`）；完整性缺失/损坏诊断记入 errors 并非零退出（`--dry-run` 返回 0） |
| `queue_run4.py` / `queue_run5.py` / `queue_run6.py` / `queue_gpu1.py` | GPU1-only 串行队列（等 GPU1 空闲内存；train→diagnose→summarize；`run/status/reset-failed/--dry-run`）；Run5 队列强制 stage 及其 `requires` 前序审批；Run6 队列执行 GLIR 8 臂（49 任务：每臂 train+5 diagnostics+末 summarize）并要求 `main.approved=true`（dry-run 除外） |
| `smoke_run2.py` … `smoke_run6.py` | 本地 CPU / 服务器 smoke：资产、plan、脚本存在性、模型/模式前向反向、部署参数与合并一致性；Run5 支持 `--skip-train`（缺 bank）与 `--device cpu`；Run6 默认校验 8 臂配置、无训练 forward/backward 与部署/训练参数，`--device cpu` 可在本地运行（不访问真实数据/权重） |

## 常用命令

```bash
# 同步代码与文档（默认项）
python tools/server_sync.py upload
# 下载训练输出（远端绝对路径；Git Bash 下用 // 前缀避免 MSYS 路径转换）
python tools/server_sync.py download outputs --source-abs //home/yqwang/outputs/TIER-CD

# 远端执行（非交互 shell）
python tools/server_sync.py exec "source ~/miniforge3/etc/profile.d/conda.sh && conda activate tiercd && cd /home/yqwang/projects/TIER-CD && python tools/smoke_run5.py --device cpu --skip-train"

# 汇总指标（先 dry-run 预览；写入后 proposals 不自动审批 stage）
python tools/collect_metrics.py --version v1_tier --dry-run
python tools/collect_metrics.py --version v1_tier

# Run6 历史配方自检
python tools/smoke_run6.py --device cpu
python tools/queue_run6.py --plan docs/experiments/v1_tier/Run6_plan.json --output-root .tmp/run6_out --dry-run
python tools/summarize_v6_val.py --plan docs/experiments/v1_tier/Run6_plan.json --output-root .tmp/run6_out --dry-run

# 生成 v1.2 快照（先提交代码与指标表，使快照记录正确 HEAD）
python tools/build_snapshot.py --version 1.2 --metrics-version v1_tier \
  --summary "Run4 + Run5 screen 后 models 源码与 v1_tier 指标" \
  --section-file .tmp/section4_text.txt \
  --out docs/已归档的想法和快照/v1.2_models_metrics_snapshot_20261222.txt
```

## 约定

- 工具只放通用、可复用的脚本；一次性的分析脚本放 `.tmp/`（不提交）。
- 所有需要服务器的工具读取 `.vscode/sftp.json`（含密码，已 gitignore）。`server_sync.py` 的 `download` 默认取项目相对路径；同步项目之外绝对目录用 `--source-abs`。
- 改动工具后先在本地 `python -m py_compile` 并运行 `python -m pytest tests -q`（当前 425 passed）；Run6 相关工具改后跑 `tests/test_tools_v6.py`、`tests/test_innovations_v6.py` 与 `python tools/smoke_run6.py --device cpu`。`collect_metrics.py` 的最佳轮由 `train_log.csv` 的 TP/FP/FN/TN 经 `models.metrics.metrics_from_counts` 重算未舍入 F1 选择（仅缺 counts 时回退 CSV F1）。
- `diagnose_*` 只允许 `--split val`；`summarize_*` 只读运行产物，不修改训练输出。
- 服务器 GPU1-only 策略由 `queue_run4.py`/`queue_run5.py`/`queue_run6.py` 与 `train_scripts/v1_tier/RunN/common.sh` 强制；不得新增默认使用 GPU0 的入口。
