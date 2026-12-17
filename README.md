# TIER-CD

**面向轻量化遥感变化检测的三元干预式证据解耦与结构修复网络**

Triadic Intervention-based Evidence Disentanglement and Repair for Lightweight Remote Sensing Change Detection

> 本仓库是 TIER-CD 的科研工程仓库。文中所有指标均为**研究目标**，不是已经取得的实验结果；未实际运行的结论一律标注为“待验证”。
>
> 当前状态（2026-12-17）：**v1_tier Run4（ICTPD v4 中心对照有向路由 / ECSR v4 相邻配对排序）screen 五臂已在服务器 GPU1 完成并生成正式报告**。SYSU-CD-256 seed42 strict-val Best F1：B 81.40 / A 81.32 / I4 81.23 / E4_POINT 81.60 / E4 81.28；I4、E4 的预注册 performance、vs_control、delivery 与机制门全部 fail，按停止规则不进入下一阶段、不访问 test、未冻结；详见 [Run4 设计与执行记录](docs/experiments/v1_tier/Run4_设计与执行记录.md)，五臂 strict-val 行已写入 [指标表](docs/experiment_metrics.xlsx)。训练与诊断仅使用服务器物理 GPU1（GPU0 未触碰）。
>
> 当前状态（2026-12-16）：**v1_tier Run2（ICTPD v2 / ECSR v2 + pulse）screen 三臂已完成并审计，Run3（路由专家 + 教师蒸馏 v3）已实现并通过本地 177 项测试与 18/19 本地冒烟**（bf16 项仅 CUDA）；Run2 screen 结果：SYSU seed42 严格 val 下 B 81.44 / I2 81.29 / E2 81.29（best F1），I2 与 E2 未通过预注册性能门（未达 +0.5 pp），未扩展 IE2；Run2 审计见 [Run2 审计报告](docs/experiments/v1_tier/Run2_审计报告.md)，Run3 实现、预注册门与执行状态见 [Run3 设计与执行记录](docs/experiments/v1_tier/Run3_设计与执行记录.md)。Run3 训练与诊断全部限定在服务器物理 GPU1（禁止占用 GPU0），经 `train_scripts/v1_tier/Run3/queue_gpu1.sh` 单一队列控制器调度。
>
> 当前状态（2026-12-15）：**v1_tier Run1 已按 strict 协议完成 val/test 定稿并归档；Run2（修复版 ICTPD v2 / ECSR v2 + pulse 日程）已开始**。Run1 B/I/E（SYSU seed42 strict val）best F1 = 81.41 / 81.73 / 81.55，未通过预注册门，未继续 IE2；Run1 定稿 test：SYSU 82.65、LEVIR 90.31、WHU 94.26、CDD 96.52（F1）。Run1 models 与指标快照见 `docs/已归档的想法和快照/v1.0_models_metrics_snapshot_20261215.txt`。Run2 本地 87 项测试与服务器 8/8 启动前检查通过，SYSU seed42 screen（B / I2 / E2）已在 GPU0 启动，详见 [Run2 设计与执行记录](docs/experiments/v1_tier/Run2_设计与执行记录.md)。
>
> 当前状态（2026-12-14）：**v1_tier 已进入首轮训练**。ICTPD/ECSR 已按实施方案接入（本地 55 项单测通过，服务器单卡/双卡冒烟通过，部署图 2.894M / 1.062G 实测无漂移）；SYSU-CD seed42 的 B/I/E 三臂正在共享服务器上并行训练，val 结果决定 IE 是否开跑，test 只在冻结清单登记后运行一次。
>
> 当前状态（2026-12-12）：**Run 0 Baseline 已完成**。四数据集 200 epoch 顺序训练完毕（12:21→21:01，约 8h40m）：LEVIR F1 0.9007 / WHU 0.9457 / SYSU 0.8247 / CDD 0.9567；模型 2.894M / 1.062G FLOPs @256。Run 0 暴露的主要问题是 SYSU 在 epoch 6 即达到 best、随后过拟合，作为 Run 1 的改进输入。

## 1. 研究任务与硬约束

| 项目 | 约定 |
|---|---|
| 任务 | 全监督遥感二值变化检测（Binary Change Detection，BCD） |
| 输入 | 配准后的 RGB 双时相图像 `T1, T2 ∈ R^{B×3×256×256}` |
| 输出 | `256×256` 单通道二值变化图（或双类别 logits） |
| 骨干 | 预训练、T1/T2 共享权重、默认全量微调；冻结仅作对照 |
| 部署参数量 | **严格 < 5M（硬约束）**，争取 ≈3M 或更低 |
| 部署计算量 | 初始目标 ≈3G FLOPs，以实际统计为准，不作为未验证承诺 |
| 训练期机制 | ICTPD / ECSR 的辅助模块优先在部署时完全移除，且需实测验证 |
| 数据集 | LEVIR-CD、SYSU-CD、WHU-CD、CDD-CD（256×256 版本） |

### 1.1 指标目标

| 数据集 | 变化类 F1 目标 (%) | 关注重点 |
|---|---:|---|
| LEVIR-CD | ≥ 92.00 | 建筑小目标、边界、误检 |
| SYSU-CD | ≥ 84.00 | 复杂场景、伪变化、区域完整性 |
| WHU-CD | ≥ 95.00 | 建筑边界、区域完整性、严重类别不平衡 |
| CDD-CD | ≥ 97.00 | 外观变化鲁棒性、跨域泛化 |
| Macro F1 | ≥ 92.00 | 四数据集 F1 的算术平均 |

以上为研究目标。需在相同数据划分、评价协议和复杂度口径下持续核查公开工作，不得写成已证明的 SOTA。

### 1.2 每个 epoch 必须记录的指标

在 **test 划分**上直接评估（Test-as-Val 协议，见 §7），每个 epoch 记录：

`Recall` · `Precision` · `OA` · `F1` · `IoU` · `Kappa` · `Params(M)` · `FLOPs(G)`

其中 Params/FLOPs 在模型结构确定后统计一次并在指标表中复用；结构变化时必须重新统计。选模以 test F1 为准（与 ChangeMamba 体系一致），同时明确该结果的“测试集参与选模”偏差。

## 2. 方法框架（待验证）

```text
T1 / T2 (RGB 256×256)
      │
共享轻量预训练 Encoder（4 个尺度：64/32/16/8）
      │
ICTPD：Common / Change / Nuisance 三元证据解耦
      │        └── 训练期：双向离散语义预测 + 成像条件干预 + Nuisance 监督
      │
ECSR：真实误差引导的反事实结构修复（仅训练期）
      │
共享由粗到细轻量 Decoder
      │
1×1 预测头 + 双线性上采样 → 256×256 变化图
```

- **ICTPD（Intervention-aware Cross-Temporal Predictability Disentanglement）**：用双向离散语义预测与保持标签的成像干预，把共有语义、真实变化、无关差异做任务导向的功能性分离。
- **ECSR（Error-Guided Counterfactual Structural Repair）**：用训练集上的真实误差画像，在特征空间主动构造结构缺陷，由同一个 Decoder 学习补漏、去误、保持正确结构。

统一主线是**变化判别准确性 + 空间结构完整性 + 极低部署复杂度**。完整设计、公式、消融与风险见 [项目指令](docs/temporary/TIER-CD_Project_Instructions.md)。

## 3. 当前状态

| 事项 | 状态 |
|---|---|
| 本地仓库 / GitHub 远端 | ✅ 已初始化并推送 |
| 目录结构与职责 | ✅ 已建立（见 §4） |
| 服务器环境 | ✅ `tiercd` conda 环境，2×RTX 5090 可用，BF16 通过 |
| 数据集审计 | ✅ 四数据集完整、互斥、无缺失；变化像素比已实测（见服务器文档） |
| 预训练权重 | ✅ MobileNetV2 ImageNet 已下载至共享目录；其余骨干待核验 |
| 指标表 | ✅ `docs/experiment_metrics.xlsx` 已录入 Run 0 四数据集指标 |
| 文献索引 | 🟡 五类目录已建，19/24 篇 PDF 已归档（6 篇为用户提供版权副本）；其余 5 篇仅记链接（详见 [文献索引](docs/参考文献/文献索引.md)） |
| HAM-CD 源码核验 | ✅ [HAM-CD_源码核验](docs/已归档的想法和快照/v0_baseline/HAM-CD_源码核验.md)：配方可复用，但官方循环/评估有缺陷（单 epoch、2000 iter 评估不触发） |
| 网页版项目设置 | ✅ [TIER-CD_ChatGPT项目设置.txt](docs/网页版需求/TIER-CD_ChatGPT项目设置.txt)：可直接粘贴到 ChatGPT 项目 |
| v0 Baseline 代码 | ✅ `models/`：MobileNetV2 + Concat TFM + 轻量 Decoder，2.894M / 1.062G @256 |
| Run 0 Baseline | ✅ 完成：LEVIR 0.9007 / WHU 0.9457 / SYSU 0.8247 / CDD 0.9567（F1，test-as-val），记录见 [Run0_baseline](docs/experiments/Run0_baseline.md) |
| Run 1 基线（strict） | ✅ B/I/E 三臂完成 strict val+test 并归档；val 门未过（B 81.41 / I 81.73 / E 81.55 vs 历史 T1 81.86）；定稿 test：SYSU 82.65、LEVIR 90.31、WHU 94.26、CDD 96.52；见 [Run1_v1_tier_Run1_设计与执行记录](docs/experiments/v1_tier/Run1_设计与执行记录.md) |
| ICTPD / ECSR（Run1 原版） | 🟡 已接入并完成三臂；val 未通过预注册门，原版机制停用；ICTPD 诊断与 ECSR 教师损害见 [Run1 设计与执行记录](docs/experiments/v1_tier/Run1_设计与执行记录.md) 与 `outputs/v1_tier/Run1_*/diagnostics_val_*.json` |
| ICTPD v2 / ECSR v2（Run2） | 🟡 代码/工具/脚本完成（本地 87 项测试、服务器 smoke 8/8）；SYSU seed42 screen（B / I2 / E2）已在 GPU0 启动；详见 [Run2 设计与执行记录](docs/experiments/v1_tier/Run2_设计与执行记录.md) |

## 4. 目录结构

```text
TIER-CD/
├─ models/                     # 所有实验代码；每次迭代都在这里修改
│  ├─ model.py                 # TIERBaseline：TFM(concat/diff_mean) / FusionBlock / 双时相融合
│  ├─ build.py                 # 按 ckpt args 重建模型、部署权重过滤与 strict 加载
│  ├─ backbones/               # MobileNetV2 预训练骨干（timm/torchvision 权重）
│  ├─ losses/                  # CE + Lovász（binary hinge 与 softmax 两种）、辅助深监督 CE
│  ├─ data/                    # A/B/label + list 数据集，basic/strong 增强与归一化
│  ├─ metrics.py               # 全局混淆矩阵 → 6 指标
│  ├─ complexity.py            # fvcore Params / FLOPs
│  ├─ engine.py                # DDP、BF16、warmup+cosine、训练/评估循环
│  ├─ train.py / test.py       # 入口
│  └─ README.md                # 代码组织约定
├─ train_scripts/              # 每个版本、每个 Run 的训练/测试启动脚本
│  └─ <Version>/<Run>/         # 例如 TIER-CD-Baseline/Run1/train_levir.sh
├─ tools/                      # 长期使用的工具（服务器同步、远程执行、数据统计等）
├─ outputs/                    # 与服务器 /home/yqwang/outputs/TIER-CD 同步
├─ docs/
│  ├─ TIER-CD_服务器环境与数据说明.md   # 服务器、环境、数据集、路径（长期维护，先读）
│  ├─ experiment_metrics.xlsx            # 每次迭代的指标汇总（长期维护）
│  ├─ 网页版需求/                         # 给网页版 ChatGPT 的项目设置与需求文本
│  ├─ 参考文献/                          # 分类 PDF + 文献索引.md
│  ├─ experiments/                      # 每个版本/Run 的正式实验记录
│  ├─ temporary/                        # 项目指令、当前复盘与待验证方案
│  └─ 已归档的想法和快照/                # 归档文档 + 代码/指标快照（含 v0_baseline/、v1_tier/）
├─ .tmp/                       # 本地临时文件、一次性脚本（不入库）
├─ .vscode/sftp.json           # 服务器连接配置（含密码，已被 .gitignore 排除）
├─ .vscode/sftp.example.json   # 连接配置模板
└─ README.md
```

## 5. 服务器与数据

完整信息见 [TIER-CD 服务器环境与数据说明](docs/TIER-CD_服务器环境与数据说明.md)。

| 用途 | 服务器路径 |
|---|---|
| 项目代码 | `/home/yqwang/projects/TIER-CD/` |
| 训练日志 / 实验输出 | `/home/yqwang/outputs/TIER-CD/` |
| best / last 权重 | `/share_datasets/yqwang/checkpoints/TIER-CD/` |
| 预训练权重 | `/share_datasets/yqwang/pretrained_weight/` |
| 数据集 | `/share_datasets/CD/` |

连接：`ssh yqwang@172.18.232.202`（密钥已配置；密码见本地 `.vscode/sftp.json`）。训练环境：`conda activate tiercd`。

### 5.1 权重与日志命名

```text
/home/yqwang/outputs/TIER-CD/<Version>/<Run>/<Dataset>/
├─ config.json                # 完整参数快照
├─ complexity.json           # Params / FLOPs
├─ train_log.csv              # 每 epoch：loss、6 指标、Params(M)、FLOPs(G)、耗时
└─ summary.json               # best F1、结束时间

/share_datasets/yqwang/checkpoints/TIER-CD/<Version>/<Run>/<Dataset>/
├─ <Dataset>_best_F1=0.xxxx.pth   # 文件名直接写 F1，方便人工查看
└─ last.pth                       # optimizer/epoch/best_f1，用于续训
```

**只保留 best 与 last**，其余中间权重及时清理；大文件不下载到本地，只在文档/指标表中记录服务器路径。

> 目录中的 `<Run>` 是实际运行名：脚本显式传 `--run` 时用该值；不传时 `train.py` 自动生成 `Run0_<dataset>_seed<seed>`（例如 `Run0_levir_seed42`），避免同版本多数据集重跑时互相覆盖。

## 6. 实验工作流

1. 在 `models/` 中修改/新增代码；结构变化必须在 `models/README.md` 或对应 Run 文档记录。
2. 在 `train_scripts/<Version>/<Run>/` 写 `train_<dataset>.sh` 与 `test_<dataset>.sh`，固定 seed、数据路径、超参、GPU 编号、输出路径。
3. 用 SFTP（`.vscode/sftp.json`，手动上传）或 `python tools/server_sync.py upload ...` 同步代码到服务器。
4. 服务器 `tmux` + `conda activate tiercd` 启动训练；日志重定向到 `/home/yqwang/outputs/TIER-CD/...`。
5. Run0 复现用 `test-as-val`（每 epoch 在 test 上评估并选 best）；Run1 起主消融用 `strict`（每 epoch 只在 val 上选 best，冻结后 `models/test.py --split test` 只跑一次），6 项指标与 Params/FLOPs 仍每 epoch 记录。
6. 训练结束后把日志同步回本地：
   ```bash
   python tools/server_sync.py download
   ```
7. 把该 Run 的指标写入 `docs/experiment_metrics.xlsx`，把配置、结论、失败原因写入 `docs/experiments/<Version>/<Run>/README.md`。
8. 需要归档时，将 `models/` 代码与指标表整合为 txt 快照，连同阶段文档放入 `docs/已归档的想法和快照/`。
9. 代码、文档、指标表、实验记录提交 GitHub；权重与事件文件不入库。

## 7. 评价协议与指标口径

### 7.1 双协议

| 协议 | 用途 | 说明 |
|---|---|---|
| **Legacy / Test-as-Val** | 与 ChangeMamba / HAM-CD 体系对照；本仓库默认 | 每个 epoch 用 test 评估并按 F1 选模。结果存在测试集参与选模偏差，不能称为独立盲测 |
| **Strict / Train-Val-Test** | 可靠科研结论 | 用官方 val 划分做模型选择与早停，test 只在最终固定后评估一次 |

四数据集均已有 `list/val.txt`，可直接支持 strict 协议。两种协议的结果分开记录，不得把 Test-as-Val 的结果改名为严格泛化结果。

### 7.2 指标定义

- 基于整个数据集累计的 `TP/FP/TN/FN` 计算，**不是逐图 F1 的简单平均**：
  - `Precision = TP/(TP+FP)`，`Recall = TP/(TP+FN)`
  - `F1 = 2TP/(2TP+FP+FN)`，`IoU = TP/(TP+FP+FN)`
  - `OA = (TP+TN)/(TP+FP+TN+FN)`
  - `Kappa = (OA - p_e)/(1 - p_e)`，`p_e` 由混淆矩阵边际概率计算
- 二值化：双类别输出取 `argmax`；单通道输出固定阈值 `0.5`。默认关闭 TTA，若开启需单独注明。
- 效率：`Params` 区分部署/训练/可训练；共享 Encoder 只计一次。`FLOPs` 统计双时相完整推理路径，注明 1 MAC = 2 FLOPs 的换算与 profiler 未覆盖的算子。
- 多种子：正式结论至少 3 个 seed，报告 mean ± std 与配对增量；不挑最高单 seed。

## 8. 版本与脚本约定

| 约定 | 说明 |
|---|---|
| 版本目录 | `train_scripts/<Version>/<Run>/`，如 `TIER-CD-Baseline/Run1` |
| 每 Run 三件套 | `README.md`（目的/配置/结论）、`train_*.sh`、`test_*.sh` |
| 命名 | 数据集用 `levir/sysu/whu/cdd`；变体加后缀，如 `train_levir_nobackbone.sh` |
| 固定项 | 数据划分、增强、优化器、预算、评价脚本在同一对比组内保持一致 |
| 随机种子 | 42、123、3407（至少三种，配对比较） |
| 环境记录 | 脚本内注释 conda 环境、GPU、启动命令、git commit |

## 9. 参考文献

所有参考文献/参考工作的名称与链接统一登记在 [文献索引](docs/参考文献/文献索引.md)；PDF 按主题放入 `docs/参考文献/<分类>/`。2026 年条目与未正式出版条目一律先标“待核验”，不得直接作为正式引用。

## 10. 首轮计划

| 阶段 | 内容 | 完成判据 |
|---|---|---|
| P0 源码核验 | HAM-CD 训练/数据代码、Loss、迭代定义、预训练加载、评价协议；补核 M2M-LINet、ChangeViT | 配置来源表 + 差异清单 |
| P1 骨干核查 | MobileNetV2 / EMOv2-2M / TinyNeXt-M 的官方权重、四级输出 shape、许可、算子可用性 | 权重加载报告 + Params/FLOPs 表 |
| P2 Run 0 | 简单 Baseline（Concat+1×1 TFM、轻量四级 Decoder、1×1 Head）、数据加载、CE+2×Lovász、训练/验证/测试、日志与 checkpoint | 端到端短训 + 指标正确性检查 |
| P3 Run 1 | 相同训练配方下比较骨干，部署 <5M | 多数据集短训对比 |
| P4 之后 | ICTPD（Run 3）→ ECSR（Run 4）→ 组合与消融（Run 5/6） | 见项目指令 §9 |

## 11. 项目规范

- 代码只在 `models/` 中修改；`train_scripts/` 只放启动脚本，不复制模型代码。
- 临时文档放 `docs/temporary/`；归档文档与快照放 `docs/已归档的想法和快照/`。
- 临时文件、一次性工具放 `.tmp/`，不入库、不同步。
- checkpoint、预训练权重、大型数据集只留在服务器；本地仅记录路径。
- `.vscode/sftp.json` 含服务器密码，**禁止提交**；仓库只保留 `sftp.example.json`。
- 任何“零额外部署开销”“参数量 <5M”“FLOPs 下降”等结论都必须有实测记录；未运行就写“未验证”。
- 负结果、失败 seed、调参过程保留在实验记录中，不筛除、不伪造。

## 12. 链接

- GitHub：<https://github.com/YuqiWang-code/TIER-CD>
- 项目指令：[docs/temporary/TIER-CD_Project_Instructions.md](docs/temporary/TIER-CD_Project_Instructions.md)
- 服务器与数据：[docs/TIER-CD_服务器环境与数据说明.md](docs/TIER-CD_服务器环境与数据说明.md)
- 文献索引：[docs/参考文献/文献索引.md](docs/参考文献/文献索引.md)
- 指标表：[docs/experiment_metrics.xlsx](docs/experiment_metrics.xlsx)
