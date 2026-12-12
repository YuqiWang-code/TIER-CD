# TIER-CD 服务器环境与变化检测数据说明

> 用途：TIER-CD 项目在 RSML-3 服务器上的环境、目录、数据集与运行约定的唯一参考。写 DataLoader、配路径、加载预训练权重、启动训练前先读本文件。
> 核验：2026-12-12，全部数值来自服务器实际命令与脚本输出，不是历史记录转抄。
> 关联：[项目 README](../README.md) · [初始化记录](temporary/项目初始化记录.md) · [文献索引](参考文献/文献索引.md)

## 1. 服务器环境

| 项目 | 实测值 |
|---|---|
| 主机名 | `RSML-3` |
| 地址 | `172.18.232.202`，SSH 端口 22，用户 `yqwang` |
| 系统 | Ubuntu 22.04.5 LTS，内核 `6.8.0-138-generic`，x86_64 |
| CPU | AMD Ryzen Threadripper 7960X 24-Core（48 线程） |
| 内存 | 62 GiB |
| 系统盘 | `/dev/nvme0n1p2` 3.7 TB，已用 2.4 TB，可用 1.2 TB（68%） |
| GPU | **2 × NVIDIA GeForce RTX 5090**，每卡 32 GB（32607 MiB） |
| 计算能力 | `sm_120`（Blackwell） |
| 驱动 / CUDA | Driver 595.80；系统 CUDA Toolkit 13.2（`/usr/local/cuda-13.2`） |
| GPU 互联 | 无 NVLink（`nvidia-smi topo -m` 显示 `NODE`，经 PCIe/NUMA）；多卡用 DDP |
| 网络 | 可直连 GitHub、HuggingFace（`curl -I` 返回 200），可直接下载预训练权重 |
| 常用工具 | git 2.34.1、gcc/g++ 11.4、make、tmux 3.2a、wget、`~/.local/bin/nvitop` |

> GPU 为多项目共享。2026-12-12 11:53 快照：GPU0 已用 10.7 GB、GPU1 已用 18.9 GB，利用率 98%/93%。启动训练前先用 `nvidia-smi` 确认空闲显存，不要假设整卡可用。
>
> 登录：本地 `~/.ssh/config` 已配置 `Host 172.18.232.202` 与 `id_ed25519` 密钥，可直接 `ssh 172.18.232.202`。密码保存在本地 `.vscode/sftp.json`（已被 `.gitignore` 排除，禁止提交）。

### 1.1 Conda 环境

Conda 安装在 `/home/yqwang/miniforge3`。`~/.bashrc` 末尾会自动 `conda activate tools`，但**非交互式 shell 不会执行该段**，脚本中必须先显式初始化：

```bash
source ~/miniforge3/etc/profile.d/conda.sh
conda activate tiercd
```

| 环境 | 定位 | 关键版本（2026-12-12） |
|---|---|---|
| `tools` | 登录/监控工具（默认激活） | 无 torch；`nvitop` 在 `~/.local/bin/nvitop` |
| `cd_base` | 通用 CV / CNN / Transformer 模板 | Python 3.10.21；Torch 2.14.0+cu132；torchvision 0.29.0 |
| `mamba_base` | Mamba / SSM 模板（冻结） | Torch 2.14.0+cu132 |
| `casacd` | CASA-CD 项目环境 | 由 `cd_base` clone，额外补 einops/opencv/fvcore |
| **`tiercd`** | **TIER-CD 项目环境（2026-12-12 由 `cd_base` clone）** | 见下表 |

`tiercd` 实测：

| 组件 | 版本 / 状态 |
|---|---|
| Python | 3.10.21 |
| PyTorch | 2.14.0+cu132 |
| torchvision | 0.29.0+cu132 |
| CUDA runtime | 13.2；`torch.cuda.is_available()` = True |
| GPU 可见数 | 2 |
| BF16 | `torch.cuda.is_bf16_supported()` = True |
| timm | 1.0.29 |
| einops | 0.8.2 |
| opencv | opencv-python-headless 5.0.0.93 |
| numpy / pandas / scipy | 2.2.6 / 2.3.3 / 1.15.2 |
| tensorboard | 2.21.0 |
| 额外安装 | openpyxl 3.1.5、fvcore 0.1.5、thop 0.1.1、ptflops 0.7.5 |

> 新论文项目一律 `conda create -n <env> --clone cd_base`，不污染 `base`。`tiercd` 已按此建立；如环境损坏可删除后重建，重建脚本记录在 `train_scripts/` 对应 Run 的 README 中。

### 1.2 环境冒烟结果（2026-12-12）

- `python tools/smoke_check.py`：**30 项全部 PASS**（torch/CUDA/双卡/BF16、四数据集 12 个 list 与划分总数、权重加载、骨干前向与 FLOPs、三个输出目录可写），耗时约 3 s。
- RTX 5090 `sm_120` 上完成 BF16 4096×4096 矩阵乘与 MobileNetV2 前向，结果有限、无算子报错。
- 预训练文件 `mobilenet_v2-b0353104.pth` 是 `{'state_dict','source'}` 包装，内部为 **features 权重**（312 key，无 `features.` 前缀），需加载到 `model.features`；完整模型 `state_dict` 加载会因缺少 `features.` 前缀而失败。
- `model.features` 参数量 **2.2239 M**；完整 MobileNetV2（含 classifier）**3.5049 M**。输入 `2×3×256×256` 输出 `2×1280×8×8`。
- fvcore 统计共享骨干双分支 encoder（2×256×256）为 **1.634 G FLOPs**——这提示“<3G FLOPs”目标下，双分支 256 输入本身开销已占一半以上，解码器与头部必须非常轻，正式结构需重新核算。
- 四级特征 shape（torchvision 自带 block 编号）实测：

| 尺度 | block | 输出 shape | 通道 |
|---|---|---|---:|
| stride 4 | 3 | `2×24×64×64` | 24 |
| stride 8 | 6 | `2×32×32×32` | 32 |
| stride 16 | 13 | `2×96×16×16` | 96 |
| stride 32 | 18 | `2×1280×8×8` | 1280 |

> 这是 torchvision 默认切法，不代表最优接口；stride 32 也可取 block 17（320 通道，8×8）。正式骨干接口在 Run 1 中确定并记录。timm 1.0.29 **未注册 EMOv2 / TinyNeXt**，若选用需引入官方代码并核查算子兼容性。

## 2. 目录约定（TIER-CD）

| 用途 | 路径 |
|---|---|
| 项目代码 | `/home/yqwang/projects/TIER-CD/` |
| 训练日志 / 实验输出 | `/home/yqwang/outputs/TIER-CD/` |
| best / last 权重 | `/share_datasets/yqwang/checkpoints/TIER-CD/` |
| 预训练权重 | `/share_datasets/yqwang/pretrained_weight/` |
| 数据集 | `/share_datasets/CD/` |
| 本地项目 | `F:\Code_Repositories_2\CursorCode\TIER-CD\`（与服务器代码目录对应） |

目录职责与本地一致：`models/` 放全部实验代码，`train_scripts/` 放每个版本每个 Run 的训练/测试启动脚本，`tools/` 放长期工具，`docs/` 放文档与指标表。服务器上的 `outputs/` 与本地 `outputs/` 通过 `tools/server_sync.py` 同步；checkpoint 与预训练权重不下载。

### 2.1 当前预训练权重

```text
/share_datasets/yqwang/pretrained_weight/
└─ torchvision/
   └─ mobilenet_v2-b0353104.pth    # 9.14 MB，torchvision IMAGENET1K_V1
```

加载已用 `tools/smoke_check.py` 验证：文件为 `{'state_dict','source'}` 包装的 features 权重（312 key），加载进 `mobilenet_v2().features` 成功；完整模型 state_dict 因缺 `features.` 前缀不能直接加载。后续新权重直接下载到该目录下按 `来源/文件名` 分类，并在 `docs/experiment_metrics.xlsx` 或 Run 文档记录路径与校验值。**不要在项目目录内重复保存预训练权重。**

### 2.2 权重与日志命名

```text
/home/yqwang/outputs/TIER-CD/<Version>/<Run>/<Dataset>/
├─ config.json           # 完整参数快照
├─ complexity.json       # Params(M) / FLOPs(G)
├─ train_log.csv         # 每 epoch：loss、Recall Precision OA F1 IoU Kappa、Params(M)、FLOPs(G)、耗时
└─ summary.json          # best F1、结束时间

/share_datasets/yqwang/checkpoints/TIER-CD/<Version>/<Run>/<Dataset>/
├─ <Dataset>_best_F1=0.xxxx.pth   # F1 写进文件名，便于直接查看
└─ last.pth                       # optimizer/epoch/best_f1，仅用于续训
```

## 3. 四个数据集

数据集根目录 `/share_datasets/CD/`，均为 256×256 切块：

| 数据集 | 总样本 | Train / Val / Test | A/B 格式 | Label 格式 | 变化像素比 Train | Val | Test |
|---|---:|---:|---|---|---:|---:|---:|
| CDD-CD-256 | 15,998 | 10,000 / 2,998 / 3,000 | JPG | JPG(L) | 12.239% | 12.001% | 12.344% |
| LEVIR-CD-256 | 10,192 | 7,120 / 1,024 / 2,048 | PNG | PNG(L) | 4.589% | 4.197% | 5.094% |
| SYSU-CD-256 | 20,000 | 12,000 / 4,000 / 4,000 | PNG | PNG(L) | 21.341% | 21.529% | 23.583% |
| WHU-CD-256 | 7,434 | 5,947 / 743 / 744 | PNG | PNG(L) | 4.304% | 4.927% | 3.968% |

以上比例由 `tools/dataset_stats.py` 在 2026-12-12 实测：label 读取为灰度，按 `label >= 128` 判为变化，统计全 split 累计变化像素 / 总像素。

**审计结论**：四个数据集的 `A/B/label` 目录文件数与 `list/*.txt` 完全一致（15,998 / 10,192 / 20,000 / 7,434），list 中每个样本在 A/B/label 均存在，读取错误 0；三个 split 互斥且覆盖全集。

### 3.1 Label 编码（关键）

| 数据集 | Label 灰度值 | 二值化约定 |
|---|---|---|
| LEVIR-CD / SYSU-CD / WHU-CD | 仅 `0` 与 `255` | `label > 0` 或 `>= 128` 等价 |
| CDD-CD | JPEG，0–255 共 256 个灰度级 | **必须 `label >= 128`**，不能 `== 255` |

CDD 阈值敏感性（train 划分变化像素比）：`>0: 12.814%`，`>=64: 12.432%`，`>=128: 12.239%`，`==255: 11.700%`。因此 CDD 上的阈值为**评价口径的一部分**，组间比较必须一致。

> 历史文档（CASA-CD 的 RSML-3 说明）记录的是 11.9 / 4.1 / 21.1 / 3.4，与本次实测不一致，可能来自不同阈值或口径。本项目一律使用本文件实测值与 `>=128` 约定。

### 3.2 DataLoader Contract（必读）

- 结构：`<dataset>/{A,B,label}/` + `<dataset>/list/{train,val,test}.txt`；A=T1，B=T2，label=二值 mask。
- **用 `list/*.txt` 中的样本名（含扩展名）构造 A/B/label 路径**，禁止 `os.listdir` 自然顺序配对。
- A/B/label 必须共享同一几何增强（翻转、旋转、裁剪）；颜色/归一化不作用于 label；label 缩放用最近邻。
- 归一化必须与预训练骨干匹配；未确认前不要自定义统计量。RGB 通道顺序需与权重来源一致（torchvision 为 RGB，部分仓库为 BGR）。
- 验证/测试不做随机增强；默认关闭 TTA。
- 训练集统计（变化像素比、类别权重、原型、错误画像）只能用 train 构建；val 用于 strict 协议选模，test 只用于最终评价或 Test-as-Val 记录。

### 3.3 目录中的历史文件（不要误用）

- **LEVIR-CD-256**：根目录另有 `list_train.txt`、`list_val.txt`、`list_test.txt`、`all_levir_list.txt`，是旧划分；默认使用 `list/` 下那套。还有 `_s8bfinal_list.txt`、`_s9afinal_list.txt` 临时残留。
- **WHU-CD-256**：`list/` 内有 5%–100% 半监督划分（如 `10_train_supervised.txt`），本项目的全监督主实验使用 `list/train.txt`；根目录 `WHU_CD/`、`sample_*.png` 不属于标准划分。
- **SYSU-CD-256**：根目录 `_s8bfinal_list.txt`、`_s9afinal_list.txt`、`_tmp_list.txt` 为其他实验残留。
- **CDD-CD-256**：label 为 JPEG，存在压缩中间灰度，见 §3.1。

## 4. 同步与运行约定

### 4.1 本地 ↔ 服务器

| 内容 | 方向 | 方式 |
|---|---|---|
| `models/`、`train_scripts/`、`tools/`、`docs/`、`README.md` | 本地 → 服务器 | 编辑器 SFTP（`.vscode/sftp.json`，手动上传）或 `python tools/server_sync.py upload` |
| `outputs/` 日志与指标 | 服务器 → 本地 | `python tools/server_sync.py download` |
| best / last 权重 | 不下载 | 仅记录 `/share_datasets/yqwang/checkpoints/TIER-CD/...` 路径 |
| 预训练权重、数据集 | 不下载 | 服务器共享目录直接读取 |

`.vscode/sftp.json` 的 `ignore` 已排除 `outputs/**`、`.tmp/**`、权重与 PDF，避免把日志反向传回服务器。`.vscode/sftp_other.json` 指向另一台服务器（RSML-1），TIER-CD 不使用。

### 4.2 训练启动

```bash
ssh 172.18.232.202
tmux new -s tiercd          # 训练必须放 tmux，避免 SSH 断开中断
source ~/miniforge3/etc/profile.d/conda.sh
conda activate tiercd
cd /home/yqwang/projects/TIER-CD
# 注意 -- 分隔 torchrun 参数与训练脚本参数（否则 --run 与 torchrun 的 --run-path 冲突）
torchrun --nproc_per_node=2 --master_port=29521 -- models/train.py --dataset LEVIR ...
```

- 脚本内固定 `CUDA_VISIBLE_DEVICES`，先 `nvidia-smi` 看显存；当前 `models/train.py` 每 epoch 在 test 上评估并把指标写入 `train_log.csv`。
- 长训练用 tmux/nohup + `tee`；退出前确认进程与日志仍在写。
- best 权重名为 `<Dataset>_best_F1=0.xxxx.pth`，`last.pth` 每 epoch 覆盖用于续训；训练结束运行 `test_*.sh` 复测并保存 `test_metrics.json`。

**Run 0（已完成，2026-12-12 12:21 → 21:01）**：tmux `tiercd_run0` 按 LEVIR → WHU → SYSU → CDD 顺序执行 `train_scripts/v0_baseline/Run0/train_all.sh`，每数据集 200 epoch、2×5090 DDP、global batch 16，约 8h40m。实际输出目录为 `v0_baseline/Run0_<dataset>_seed42/<Dataset>/`（脚本显式传 `--run`），日志在 `v0_baseline/<Run>/` 根下、指标在 `<Run>/<Dataset>/train_log.csv`，权重 `/share_datasets/yqwang/checkpoints/TIER-CD/v0_baseline/<Run>/<Dataset>/`。best F1：LEVIR 0.9007 / WHU 0.9457 / SYSU 0.8247 / CDD 0.9567。`outputs` 已软链到 `/home/yqwang/outputs/TIER-CD`，`python tools/server_sync.py download outputs` 可直接同步。

### 4.3 本地工具（2026-12-12 已实测）

| 命令 | 作用 | 验证结果 |
|---|---|---|
| `python tools/server_sync.py check` | 列出远端项目目录 | 成功，5 个目录 |
| `python tools/server_sync.py upload tools docs` | 上传代码/文档（忽略权重与 `sftp.json`） | 9/9 文件 |
| `python tools/server_sync.py exec "<命令>"` | 远端执行 | 成功运行 smoke_check |
| `python tools/remote_run.py start/status/tail/list/stop` | 后台训练管理（`nohup setsid`，日志写 `logs/<name>.log`） | start/status/tail/list 实测通过 |
| `python tools/dataset_stats.py --root /share_datasets/CD` | 数据划分与变化比统计 | 输出与 §3 一致 |
| `python tools/smoke_check.py` | 30 项环境/数据/权重/骨干自检 | 30 PASS / 0 FAIL |

> `remote_run.py` 启动命令内部会 `source conda.sh && conda activate <env>`，默认 `tiercd`；日志目录为 `<remotePath>/logs/`。

## 5. 权威来源优先级

出现冲突时按以下顺序采信：

**服务器实际文件 / 实测输出 > `list/*.txt` > 本文件 > 项目代码 / README > 原始数据集官网 / 论文**

修改本文件前必须先复测；历史数字不要直接覆盖实测值，应注明口径差异。
