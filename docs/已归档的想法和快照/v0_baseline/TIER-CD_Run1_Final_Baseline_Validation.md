# TIER-CD｜Run1 收尾实验与最终 Baseline 冻结方案

> 已归档 · 2026-12-16　冻结结果见[Run1 定稿报告](Run1_定稿报告.md)。

> 执行对象：本地 DSH / 代码执行代理。本文是实施任务书，不是已经完成的实验报告。
> 核查日期：2026-12-13；仓库：https://github.com/YuqiWang-code/TIER-CD
> 核查依据：当前 main 的 `docs/v0_baseline/Run1_执行记录.md`、`models/`、`train_scripts/v0_baseline/Run1/` 与 P0 四组真实日志。P0 配置记录的训练 commit 为 `28024562dd028d1ed6c3d75d1ce59209433d24c0`。
> 本阶段统一沿用 `version=v0_baseline`，实验名仍为 Run1，不开启 ICTPD/ECSR，不引入新骨干。
> 目录变更（2026-12-13）：执行记录与冻结清单已迁至 `docs/已归档的想法和快照/v0_baseline/`；本文中出现的 `docs/v0_baseline/` 均按新位置理解。

## 1. 任务目标与范围

当前训练框架已可用，下一阶段的任务不是重新设计 baseline，而是确定一个足够强、稳定、轻量、可复现的公共对照模型。完成以下闭环：

1. 验证已有效的 Diff-Mean TFM 与强数据增强是否互补；在此基础上判断 Lovász-Softmax 和训练期深监督是否值得保留。
2. 在 SYSU 上完成最终候选与 R0 的三随机种子配对验证，避免把单次涨点当成确定收益。
3. 使用同一模型结构、同一训练配方，在 LEVIR、WHU、SYSU、CDD 四个数据集完成 strict 验证；为另外三个数据集补齐同协议 R0 对照。
4. 冻结唯一最终 baseline（C1），保存配置、代码版本、日志、权重路径和部署复杂度。随后 ICTPD 与 ECSR 的所有主消融均从 C1 出发，不再从旧 Run0 出发。

禁止事项：不换 MobileNetV2；不额外引入注意力、小波、Mamba、CLIP 或其他结构；不在此阶段探索 CutMix、SyncBN、Joint Encoding、学习率/epoch 网格搜索；不依据 test 结果选择组合、阈值或重选 checkpoint。既有 Run0 和 P0 产物不得删除或覆盖。

## 2. 当前实验依据（已完成，不必重新执行 seed42 的 P0）

全部为 SYSU-CD-256，strict，seed=42，双时相 256×256，200 epochs。

| 实验 | 单项改动 | Best Val F1 (%) | Test F1 (%) | Val 后20轮均值 (%) | Best epoch（0-based） |
|---|---|---:|---:|---:|---:|
| R0 | 原始 Concat + Hinge + Basic | 80.9587 | 80.9702 | 78.8566 | 17 |
| L1 | Lovász-Softmax | 81.3806 | 81.7369 | 79.7590 | 23 |
| A1 | Strong augmentation | 81.5065 | 82.1054 | 79.7125 | 33 |
| T1 | Diff-Mean TFM | 81.8636 | 83.1730 | 80.8226 | 16 |

T1 对 R0：Val F1 +0.9049 pp、Test F1 +2.2028 pp、Test IoU +3.1682 pp、Recall +3.6406 pp；部署 2,894,018 参数、fvcore 1.062109184 G。T1 是当前首选起点，但不等于最终定稿。L1 的单项 Val 提升仅 +0.4219 pp，低于预先登记的 +0.5 pp 保留线，不能根据 Test 涨点直接采用。

Run0 SYSU 的 82.47% 是 test-as-val，不得作为 strict 消融的 R0。其余三个数据集历史 Run0 也是 test-as-val，必须补 strict R0 才能进行公平的跨数据集改进比较。

P0 已经公开了多个 SYSU test 结果；历史四数据集 Run0 也反复使用 test 选模。后续采用 val 决策可以阻止进一步泄漏，但不能把这些既有 test 描述为从未被项目接触过的独立盲测集。最终论文如实披露历史探索与冻结后的评估协议，不私自重划 test。

## 3. 固定训练与评估口径

| 配置项 | 固定值 |
|---|---|
| 数据 | `/share_datasets/CD/{LEVIR,WHU,SYSU,CDD}-CD-256`；既有 list/train.txt、val.txt、test.txt |
| 输入 | T1、T2 各 `[B,3,256,256]`；GT `[B,256,256]`，0/1；训练 padding 255 忽略 |
| 骨干 | 共享 MobileNetV2，ImageNet 权重 `mobilenet_v2-b0353104.pth`，全量微调 |
| Decoder | 保持现有四级融合及主预测头不变 |
| Epoch | 200；每轮完整 train pass（drop_last 沿用现有实现）；不改变 cosine 总步数 |
| Batch | global 16，2×5090 DDP，每卡8；BF16；workers=8，eval-workers=4，eval-batch-size=8 |
| 优化器 | AdamW；backbone LR=1e-4，head LR=3e-4，weight decay=5e-4 |
| 调度 | warmup 5 epochs，cosine 到 1e-6；clip_grad=1 |
| 损失权重 | CE + 2×指定 Lovász；若启用 D1，额外 0.4×aux2 CE + 0.2×aux3 CE |
| 增强 | basic 或 strong，使用现有实现；CutMix=0；SyncBN=false；joint_encode=false |
| 选模 | strict，每 epoch 全量 val；最大 Val F1 对应 best；相同 F1 保留最早 epoch |
| 评估阈值 | argmax（0.50）；本阶段不做阈值搜索 |
| 随机种子 | 探索用42；确认用42、43、44；同一 seed 的 R0/C1 配对比较 |
| 复杂度 | 双时相 256×256 单样本、fvcore 同口径；部署参数 ≤3.5M、FLOPs ≤2.0G |

运行前核查两卡空闲、当前服务器代码与本地提交一致、预训练文件存在、list 指纹与 P0 一致。新实验全部从 ImageNet 预训练初始化，而不是从 R0/T1 的训练权重继续微调。首次启动使用新 run 名，确认不存在旧目录；中断后仅以原参数 `--resume auto` 继续，不能把不同组合续训到同一目录。保存随机种子不等于 GPU 逐位确定性，记录实际环境及续训情况。

## 4. 阶段一：SYSU 定向组合验证（seed42，只看 Val）

### 4.1 实验矩阵

| 编号 | TFM | 增强 | Lovász | 深监督 | 父对照 | 是否运行 |
|---|---|---|---|---|---|---|
| T1 | diff_mean | basic | hinge | 否 | R0 | 已完成 |
| B1 | diff_mean | strong | hinge | 否 | T1 | 必做 |
| B2 | 与选中的 B1/T1 相同 | 与父相同 | softmax | 否 | 通过筛选的父组合 | 必做 |
| B3 | 与当前最优父组合相同 | 与父相同 | 与父相同 | 是 | 通过筛选的父组合 | 必做 |

解释：B1 只测试 A1 在 T1 上的增量；B2 只测试 L1 在当前最优组合上的增量；B3 只测试 D1。任何未通过的项不得被默认带入下一项。该顺序属于有预算约束的逐步组合筛选，不是全因子交互分析，不声称找到了所有可能组合的全局最优。

### 4.2 选择规则（执行前固定）

对每个候选，比较其父组合的全量 Val 轨迹，不读新候选的 test：

- 主判据：Best Val F1 提升 ≥0.50 个百分点（原始小数差 ≥0.005）。
- 稳定性判据：最后20 epoch 的 Val F1 均值相对父组合下降不得超过0.30 pp（原始小数差 ≥−0.003）。
- 同时记录 best checkpoint 的 Recall、Precision、IoU、Kappa、OA，以及预测前景比例、FP、FN。若 Recall 下降超过1 pp，检查是否出现明显漏检或 Precision/Recall 失衡；若确认结构性退化，不保留该项，写明原因。
- 增益 <0.30 pp 视为噪声候选，0.30～不足0.50 pp 视为未达到保留标准；均默认回退父组合，不追加调参。
- 复杂度/训练正确性不通过则直接排除。D1 必须证明部署时无 aux 权重、部署主 logits 与训练模型 eval 主 logits 一致。
- 不对比不同损失形式的绝对训练 Loss 数值；Hinge 与 Softmax 的数值尺度不同。

候选都不通过时，直接将 T1 作为 C1 候选，不为追求更高数字无限追加实验。上述门槛是项目执行决策，不是统计显著性标准；三种子配对阶段再确认稳定性。

### 4.3 实际执行命令

现有 `train_scripts/v0_baseline/Run1/train_one.sh` 已支持全部所需开关，不必重写模型。以下命令在服务器项目根目录执行，确保新实验目录不存在；不要并发启动占用同样两张卡的任务。B1、B2、B3 完成后分别分析 val 再执行下一条。

```bash
cd /home/yqwang/projects/TIER-CD
S=train_scripts/v0_baseline/Run1/train_one.sh
# B1: T1 + A1
bash "$S" B1 SYSU 42 --tfm-mode diff_mean --aug strong --loss-type hinge --resume none
```

B2：如果 B1 通过，`AUG=strong`；否则 `AUG=basic`。将判断和实际值写入执行记录，再运行：

```bash
AUG=strong  # 示例：B1 通过；否则改为 basic
bash "$S" B2 SYSU 42 --tfm-mode diff_mean --aug "$AUG" --loss-type softmax --resume none
```

B3：保留上一轮已通过的增强；若 B2 通过则 `LOSS=softmax`，否则 `LOSS=hinge`。

```bash
LOSS=softmax  # 示例：B2 通过；否则改为 hinge
bash "$S" B3 SYSU 42 --tfm-mode diff_mean --aug "$AUG" --loss-type "$LOSS" --deep-supervision --resume none
```

以上示例变量必须由真实 Val 结果填入，不能直接照抄 strong/softmax。B3 不通过则关闭 `--deep-supervision`。整个阶段只运行训练（其内部已每轮评估 val），不运行 `test_final_all.sh`，不生成 B1/B2/B3 的 test_metrics.json。

### 4.4 汇总日志（建议新建 tools/summarize_run1_val.py）

最小功能：读取每个 canonical 数据集目录的 `config.json`、`summary.json`、`train_log.csv`、`complexity.json`；仅接收 `protocol=strict`、`eval_split=val`、完整 200 epoch 的正式 run。打印 Best F1、Best epoch、后20轮均值、回落、best/last Recall 与 Precision、部署/训练 Params、FLOPs、父对照的增量。保留六位小数参与判定，显示时再转为百分数。只读日志，不扫描 test_metrics.json。

核心计算可直接采用：

```python
import csv
import statistics
from pathlib import Path


def read_val(log: Path):
    with log.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 200
    assert [int(r["epoch"]) for r in rows] == list(range(200))
    assert all(r["protocol"] == "strict" and r["eval_split"] == "val" for r in rows)
    best = max(rows, key=lambda r: float(r["f1"]))
    f1 = float(best["f1"])
    tail = statistics.mean(float(r["f1"]) for r in rows[-20:])
    return {
        "best_epoch": int(best["epoch"]), "best_f1": f1,
        "last20_f1": tail, "drop": f1 - tail,
        "best_recall": float(best["recall"]),
        "best_precision": float(best["precision"]),
        "last_recall": float(rows[-1]["recall"]),
        "last_precision": float(rows[-1]["precision"]),
    }
```

实际接入时结合 config/summary 核查协议、完整性、best checkpoint；不要以 CSV 四舍五入后的文件名替代 summary 的真实 checkpoint 路径。按父组合保存 B1/B2/B3 的 pass/fail 决策与理由。

## 5. 阶段二：三随机种子配对确认

阶段一选出唯一候选后，先冻结其配方为 `C1_candidate`，不先跑 test。记录来自哪个 seed42 run（T1/B1/B2/B3）以及完整开关；若已有 seed42 run 的 config 完全一致，直接复用其日志和权重路径，不重训、不复制伪造一个 C1 run。

补充 SYSU 的 R0 seed43、44，以及候选 seed43、44。seed42 R0 已存在。若候选恰好是 T1，seed42 仍直接复用既有 T1。示例：

```bash
# C1_FLAGS 必须替换为阶段一冻结的真实配方；以下不是默认推荐结果。
C1_FLAGS=(--tfm-mode diff_mean --aug strong --loss-type hinge)
# 仅当 B3 通过才执行：C1_FLAGS+=(--deep-supervision)
for seed in 43 44; do
  bash "$S" R0 SYSU "$seed" --resume none
  bash "$S" C1 SYSU "$seed" "${C1_FLAGS[@]}" --resume none
done
```

以同 seed 的 Best Val F1 计算 `delta_s = C1_s - R0_s`，报告三组原始值、均值、样本标准差（n−1）和配对差值。不得用每组最高 seed 代替平均值。冻结前建议硬性确认：

- 三种子平均配对 Val F1 提升 ≥0.5 pp，且至少2/3种子为正；无单种子下降超过0.5 pp。
- 三种子后20轮均值的平均配对差不低于 −0.3 pp；无 NaN、评估缺样、部署越界。

如果通过，冻结候选。若未通过且候选不是 T1，优先只补 T1 seed43/44（复用 T1/R0 seed42 及已完成 R0 对照），按同一标准确认；不重新遍历组合。若 T1 也未通过，停止宣布提升已稳定，暂时保留 R0 为可用对照，记录失败，提交人工研究决策；不得通过重复更换 seed 或看 test 找出好数字。

三种子只是初步稳定性证据，不声称已经证明统计显著性。若阶段一因资源限制不能补所有种子，应标记“临时 baseline”，不可将稳定性写成既成事实。

## 6. 阶段三：四数据集 strict 定稿

以通过阶段二的同一配方在四数据集验证，均使用 seed42；SYSU 复用已完成的候选及 R0 seed42，不重训。对 LEVIR、WHU、CDD 各跑一次 strict R0 和 C1。这样既可取得完整四数据集结果，也可判断提升是否跨数据集有效，而不是混用历史 test-as-val。

```bash
# 必须与阶段二冻结的 C1_FLAGS 完全一致，不根据数据集单独调参。
for ds in LEVIR WHU CDD; do
  bash "$S" R0 "$ds" 42 --resume none
  bash "$S" C1 "$ds" 42 "${C1_FLAGS[@]}" --resume none
done
```

跨数据集验收使用四数据集 Best Val F1：建议 Macro F1 相对同协议 R0 提升 ≥0.3 pp，且不存在单数据集下降超过0.5 pp。若未通过，不能声称四数据集通用增强；记录具体退化并提交人工定稿决策，不按单数据集改用不同结构、不自动增加新实验。若符合指标及复杂度要求，生成冻结清单（见第8节），之后才能运行正式 test。此处 Macro 判据是新增执行建议，不代表已经验证的数值或必须达到的 SOTA。

历史 Run0 的 LEVIR=90.07%、WHU=94.57%、SYSU=82.47%、CDD=95.67% 仅作参考。阶段目标 LEVIR 91.5%、WHU 95%、SYSU 84%、CDD 97% 是研究目标，不是 strict 冻结的硬门槛，更不是需要通过反复测试追逐的阈值。

## 7. 代码和脚本修改清单（最小改动）

当前 `models/model.py`、`models/data/dataset.py`、`models/losses/lovasz.py`、`models/engine.py`、`models/build.py` 已实现所需开关。收尾阶段原则上**不改算法主体**。下列是为避免误跑与误记录而需要检查/修正的工程项；改动后先 smoke test，不改训练数学逻辑。

| 文件 | 操作 |
|---|---|
| `models/model.py` | 保留 concat/diff_mean 与 DS 开关，T1 的 abs diff + mean 计算不变。D1 仅训练态输出辅助 logits；eval 输出 Tensor。不要改变 Run0 默认值。 |
| `models/build.py` | 保留从 checkpoint args 重建模型与 strict load；部署构建关闭 DS，过滤 `aux2.`、`aux3.`。 |
| `models/engine.py` | 保持 strict val、argmax、全量 DDP 评估；使用现有 DS loss；核查全 ignore 与非有限 loss 冒烟测试，不引入新的损失超参。 |
| `models/train.py` | 保留所有 CLI 开关，核查 resume 配置和日志一致性；新增配置前禁止旧 run 被覆盖。记录完整 commit、环境、数据指纹；若现有 sha256 只存16位，应注明截断，不把它描述为完整 SHA256。 |
| `models/test.py` | 正式 test 必须指定冻结清单中的真实 best checkpoint，不允许静默 fallback 到 last；增强 `--verify-deploy`，FP32 max abs diff ≤1e-6（超出报错），将 diff 和通过标记写入 JSON；正式 test 优先直接使用 deploy 模型，保持评估 argmax/BF16 与已有实验一致。 |
| `models/complexity.py` | 继续用 fvcore 统计双输入部署模型，记录 unsupported ops；说明逐元素 abs/sub/add 等可能不计入该口径，不宣称物理实际计算量完全不变。 |
| `train_scripts/v0_baseline/Run1/train_one.sh` | 现有入口可直接使用；保留 `torchrun ... -- models/train.py` 中的分隔符、LF 行尾；日志落入 canonical 数据集目录。 |
| `train_scripts/v0_baseline/Run1/train_final_all.sh` | 删除默认四项全开组合。要求显式冻结 flags；训练前检查配方及已完成的 run，SYSU 不重复运行。可不使用该脚本而使用本文单实验命令。 |
| `train_scripts/v0_baseline/Run1/test_final_all.sh` | 修复输出目录（现状使用 `$ds` 如 `SYSU`，不是 `SYSU-CD-256`）；从冻结清单读取每个 checkpoint，避免假设 SYSU seed42 一定叫 C1。 |
| `tools/collect_metrics.py` | 已区分 strict-val/strict-test；增加 test JSON 与 config/summary/checkpoint 的一致性检查，不误用错误目录或陈旧结果。 |
| `tools/summarize_run1_val.py` | 新增只读验证集组合汇总（第4.4节），输出选择证据。 |
| `tools/smoke_check.py` | 复用现有检查，必要时增补 canonical 输出目录、冻结 checkpoint 和部署一致性测试。 |

特别注意：当前 `test_final_all.sh` 将 `test_metrics.json` 写入 `.../<run>/SYSU/` 等短目录，而指标收集读取 `.../<run>/SYSU-CD-256/test_metrics.json`。这会造成正式 test 已完成却显示 strict-val pending。修正方式：

```bash
case "$ds" in
  LEVIR) canonical=LEVIR-CD-256 ;;
  WHU)   canonical=WHU-CD-256 ;;
  SYSU)  canonical=SYSU-CD-256 ;;
  CDD)   canonical=CDD-CD-256 ;;
  *) exit 1 ;;
esac
out="$ROOT/$run/$canonical"
```

同时正式 test 的 checkpoint 路径必须来自冻结清单，而不是凭 run 名猜测。保留 `models/test.py --checkpoint "$ckpt" --output "$out/test_metrics.json"`。若采用 Python 读取冻结 JSON 生成命令，应使用 `subprocess.run([...], check=True)` 而非拼接未经转义的 shell 命令。

## 8. 冻结 C1 配置和最终 test

### 8.1 冻结产物

新建 `docs/v0_baseline/Run1_C1_freeze.json`（机器可读）及 `docs/v0_baseline/Run1_定稿报告.md`（人可读）。JSON 至少包含：

- `baseline_id: C1`、训练 commit、代码版本、protocol=strict、输入尺寸、完整 model/training flags、seed 列表、数据划分指纹、预训练权重路径及哈希（服务器实际计算）。
- 每个数据集与 seed 的真实 run 名、best epoch、best val F1、best checkpoint 绝对路径、权重 SHA256、config/log/complexity 路径；R0 对照单列。
- 组合选择理由、三种子确认结果、四数据集 Val 判定、冻结时间；是否 DS、部署/训练参数量、FLOPs 及统计口径。

先写入并提交冻结清单，再测试。禁止先看 test 再生成冻结清单。已有 SYSU seed42 若复用 T1 等历史 run，则以真实 run 名引用；不得重命名既有 checkpoint，也不得把同一结果作为两次独立实验。对已存在且与冻结 checkpoint/hash/协议完全匹配的 test JSON 直接复用，注明历史已测；不重复运行。对于尚未测试的冻结 C1 和正式 R0 对照，每个 seed/checkpoint 只执行一次最终 test。P0 已测的 R0 seed42 与 T1 seed42 同样适用复用规则。

### 8.2 最终测试命令

以清单的真实路径替换变量（示例）。单卡测试与 P0 test_metrics 的 world_size=1 保持一致；若使用 DDP，应确认全量、不重复、指标一致。保留 BF16 与 0.5 阈值。

```bash
# 在已激活 tiercd 环境的项目根目录执行；变量从冻结清单获取。
# ds=SYSU；ckpt=真实 best.pth；out=真实 canonical 日志目录
CUDA_VISIBLE_DEVICES=0 python models/test.py \
  --dataset "$ds" --checkpoint "$ckpt" --split test \
  --verify-deploy --eval-batch-size 8 --output "$out/test_metrics.json"
```

对每个正式 test 检查：

1. JSON 的 dataset、seed、epoch、protocol、split、checkpoint 与冻结清单一致；无 limit；num_images 等于 test list 长度。输入全部256×256且无 ignore 的评估集，`total_pixels=num_images×256×256`，混淆计数和一致。
2. 六项指标全部来自同一个混淆矩阵；F1=2IoU/(1+IoU)，Recall/Precision 与 TP/FP/FN 一致；argmax 阈值固定。
3. 部署权重不含训练辅助头，deploy 参数和计算量符合预算。随机输入部署等价通过；有条件时另用真实 val 小批次验证 FP32 logits 一致（不使用 test 调参）。
4. `summary.json` 的 best epoch/path 与 test JSON 一致；如 `test_pending` 尚未更新，可在成功测试后记录独立最终状态或安全更新该字段，不改原 best 数字。

同步 outputs、更新指标表：

```bash
# 本地同步命令依当前 tools/server_sync.py 使用；Git Bash 保留 // 前缀
python tools/server_sync.py download outputs --source-abs //home/yqwang/outputs/TIER-CD
python tools/collect_metrics.py --version v0_baseline --dry-run
python tools/collect_metrics.py --version v0_baseline
```

正式结果表分开列：历史 test-as-val、strict-val 选模、strict-test 定稿。不要混算均值。对 seed42 四数据集计算 Macro F1/IoU；对 SYSU 三种子单独报告 mean±sample SD、配对增益及各 seed 六指标。其他三个数据集目前只要求 seed42，不把它们描述成三种子验证。

## 9. 交付与停止条件

### 9.1 必须交付

- `docs/v0_baseline/Run1_执行记录.md` 更新真实状态，记录 B1/B2/B3 各自父对照、配置、Val 轨迹、通过/回退原因。
- `docs/v0_baseline/Run1_C1_freeze.json`：唯一最终配方和所有实际 checkpoint 的对应关系。
- `docs/v0_baseline/Run1_定稿报告.md`：组合实验、SYSU 三种子配对统计、四数据集 strict 对比、六指标、复杂度、历史 test 暴露说明、失败实验说明。
- `docs/experiment_metrics.xlsx`：按真实 run/protocol 记录，不覆盖旧 Run0 行；C1 复用历史 run 的映射在报告中说明。
- `outputs/v0_baseline/`：每次正式训练保存 config、complexity、summary、CSV、console.log，冻结 test 保存 canonical 目录内的 test_metrics.json。
- 服务器 checkpoint：保留每次 run 的 best 与 last；冻结 C1 的 best 权重不得被后续创新 run 覆盖。GitHub 不上传大权重，只记录路径和哈希。

### 9.2 验收清单

- [ ] B1/B2/B3 全部有明确 val 决策，没有在组合筛选中使用新的 test 指标。
- [ ] SYSU R0/C1 三种子配对完成并达到稳定性标准；如不通过，按第5节回退/报告。
- [ ] 四数据集 C1 与 R0 均有同协议 seed42 对照；满足第6节，或明确记录未通过并请求定稿决策。
- [ ] 部署参数 ≤3.5M、FLOPs ≤2.0G；训练辅助头可删除；部署一致性通过。
- [ ] 冻结清单已提交，正式 test 结果可追溯到其中的 best 权重。
- [ ] 所有候选结果均如实记录；没有改测试集、筛 seed、用 test 重选配方。
- [ ] 代码和训练脚本可复现，冒烟检查通过；指标表能够正确读取 canonical JSON。

完成上述项目后停止 baseline 调优。后续创新点统一对照：C1、C1+ICTPD、C1+ECSR、C1+ICTPD+ECSR。训练/评价协议和 seed 配对保持一致，部署硬约束回归项目总目标（≤5M、约≤3G），训练辅助模块单独统计并在部署删除。不要提前把 D1、A1、L1 的增益写成论文创新贡献。

## 10. 实验预算与执行顺序

正常路径新增 13 次正式训练：B1/B2/B3 共3次；SYSU R0/C1 seed43/44 共4次；其余三个数据集的 strict R0/C1 共6次。复用既有 seed42 结果；测试、冒烟不计入正式训练次数。若 C1 候选在三种子确认失败，且需要回退 T1，最多再补2次 SYSU 训练。任何其他扩展先提出明确假设，不自动启动。

资源安排：串行训练，使用已有双卡环境，不与其他项目抢占 GPU。先完成阶段一再决定后续 flags；先完成阶段二再启动四数据集定稿；先冻结再正式 test。不要提前启动默认四项全开的 C1。

## 11. 核查来源

- [Run1 执行记录](https://github.com/YuqiWang-code/TIER-CD/blob/main/docs/v0_baseline/Run1_执行记录.md)
- [P0 实验日志目录](https://github.com/YuqiWang-code/TIER-CD/tree/main/outputs/v0_baseline)
- [模型实现](https://github.com/YuqiWang-code/TIER-CD/blob/main/models/model.py)
- [模型构建与部署](https://github.com/YuqiWang-code/TIER-CD/blob/main/models/build.py)
- [训练入口](https://github.com/YuqiWang-code/TIER-CD/blob/main/models/train.py)
- [评估入口](https://github.com/YuqiWang-code/TIER-CD/blob/main/models/test.py)
- [Run1 脚本](https://github.com/YuqiWang-code/TIER-CD/tree/main/train_scripts/v0_baseline/Run1)
- [指标收集](https://github.com/YuqiWang-code/TIER-CD/blob/main/tools/collect_metrics.py)

本文件基于 GitHub 已同步代码和日志编写，未连接服务器执行新实验；新增实验编号、选择阈值、三种子与跨数据集验收条件均为本次研究设计，必须在执行前记录，不是已经取得的实验结果。若服务器实际代码更新，先比对差异，保持实验变量可追溯。
