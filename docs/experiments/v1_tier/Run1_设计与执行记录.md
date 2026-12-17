# v1_tier Run1 设计与执行记录

状态：**阶段 A（SYSU seed42 的 B/I/E）已完成，§4.1 阶段 A 门未通过**。本文件的结构、假设与通过规则在第一次正式训练前确定；
运行索引、诊断摘要与决策日志在结果出现后追加，任何数字都必须来自实际产物（`summary.json`、
`train_log.csv`、`test_metrics.json`、`diagnostics_val.json`），不得预填或事后补写。

- 代码版本：`v1_tier`（以 `models/train.py --version v1_tier` 的 `V1_C1` 为准）
- 实验协议：`strict`，单卡，全局 batch 16，crop 256，200 epoch，无 `--limit-*`
- 数据集：SYSU-CD-256（筛选）→ LEVIR-CD-256 / WHU-CD-256 / CDD-CD-256（确认）
- 选择依据：**只看验证集**；测试集只在 freeze 清单登记后运行一次
- 上级规范：`docs/已归档的想法和快照/v1_tier/TIER-CD_v1_TIER_Run1_创新模块实施方案.md` §6–§7

## 1. 目的

回答两个问题，且只在验证集上回答：

1. ICTPD（原型语义目标 + 干预稳定性）能否在严格 C1 配方内带来稳定的验证集增益，
   且增益不是来自少学预测头、也不是来自“不加扰动”的退化版本？
2. ECSR（结构选择性反事实修复）能否在严格 C1 配方内带来稳定增益，
   且收益高于加权误差控制与去掉反事实的替代版本？
3. 两者同时打开时是否互补（IE 不低于 max(I, E)，理想情况下有正交互作用）。

## 2. 实验臂

`--innovation-start 5 --innovation-ramp 5`、`--ictpd-weight .10 --ecsr-weight .10` 为所有臂的固定值；
除下表两列开关外，其余 CLI 参数与 B 臂完全一致（`train_one.sh` 已固化）。

| 臂 | `--ictpd-mode` | `--ecsr-mode` | 角色 | 主要用途 |
|---|---|---|---|---|
| B  | off      | off      | 基线 | 严格 C1 对照，所有 delta 的分母 |
| I  | full     | off      | 机制 | ICTPD 主实验 |
| E  | off      | full     | 机制 | ECSR 主实验 |
| IE | full     | full     | 联合 | 互补性 / 交互作用 |
| I_NOPRED   | no_pred   | off | 消融 | 去掉原型预测目标，检验语义目标是否必要 |
| I_NOINTERV | no_interv | off | 消融 | 去掉干预稳定性，检验扰动一致性是否必要 |
| E_WEIGHT   | off | weight   | 消融 | 用加权误差控制替代结构选择性修复 |
| E_NOCF     | off | no_cf    | 消融 | 去掉反事实块，检验反事实监督是否必要 |

运行名固定为 `Run1_<ARM>_<dataset 小写>_seed<seed>_strict`，例如
`Run1_IE_sysu_seed42_strict`。输出与权重：

```text
/home/yqwang/outputs/TIER-CD/v1_tier/<RUN>/<canonical>/
/share_datasets/yqwang/checkpoints/TIER-CD/v1_tier/<RUN>/<canonical>/
/share_datasets/yqwang/checkpoints/TIER-CD/v1_tier/assets/<canonical>/ictpd_bank_k16.pth
```

## 3. 假设与判定方向

| 编号 | 假设 | 支持证据 | 反驳证据 |
|---|---|---|---|
| H1 | SYSU seed 42 上 B 臂可复现 v0 的调参后水平（±0.3 pp） | B 的 best val F1 与 v0 同配方记录相差 ≤0.3 pp | 相差 >0.3 pp，说明 C1 流程/环境有漂移，先查流程再谈创新 |
| H2 | I 臂相对 B 有正向机制信号 | best val F1 ≥ +0.5 pp 且 IoU 同向，tail-20 均值跌幅 ≤0.3 pp | 增益 <+0.5 pp 或后期不稳定 |
| H3 | ICTPD 的收益来自“原型预测 + 干预稳定性”两者 | I 比 I_NOPRED、I_NOINTERV 各高 ≥0.2 pp | 消融追平 I，说明增益来自其他因素 |
| H4 | E 臂收益来自“结构选择性 + 反事实” | E 比 E_WEIGHT、E_NOCF 各高 ≥0.2 pp | 替代版本追平或更好 |
| H5 | IE 互补，不是重复计费 | IE ≥ max(I, E)，目标 +0.3 pp；交互项 `F1_IE - F1_I - F1_E + F1_B` 记录为正 | IE 低于 max(I, E) −0.1 pp 或交互项为负 |
| H6 | 机制诊断与 F1 同向 | ICTPD 的稳定/变化细胞 surprise 分离度、ECSR 的 repair_rate 与 damage_rate 在有效臂上明显优于对照 | 诊断指标无差异，即使 F1 提升也按“未解释增益”处理 |

## 4. 事前通过规则（pre-registered）

以下规则在第一次训练前写定，不因看到中间结果而调整；任何调整必须写入 §8 决策日志并说明理由。

1. **阶段 A（SYSU seed 42）**：I 或 E 的 best val F1 相对 B ≥ **+0.5 pp**，IoU 变化同向，
   且最后 20 个 epoch 的平均 F1 相对 B 的跌幅 ≤ **0.3 pp**，才进入 stage B；否则停止该机制。
2. **消融线**：只有 I 同时优于 I_NOPRED、I_NOINTERV（各 ≥ +0.2 pp），才把 I 的增益归因给
   “原型预测 + 干预稳定性”；E 对 E_WEIGHT、E_NOCF 同理。+0.2 pp 只作为继续投入的下限，
   不作为显著性结论。
3. **联合**：IE 必须 **不低于** max(I, E)（允许 −0.1 pp 噪声），目标为 +0.3 pp；
   否则优先按“机制冲突”处理而不是“叠加失败”。
4. **多种子**：42/43/44 三个种子的平均 delta ≥ **+0.5 pp**，且至少 **2/3** 个种子为正，
   才允许把该机制写入跨数据集阶段。
5. **跨数据集**：LEVIR/WHU/CDD 的 seed 42 上方向一致；若某数据集显著为负（<−0.5 pp），
   记录例外并在结论中显式说明，不静默挑数据集。
6. **效率**：所有臂在 256×256 的部署图必须与 B 完全一致（`2,894,018` params / `1,062,109,184` FLOPs）；
   可训练参数、峰值显存、wall time、FPS 单独报告，不混入 F1 结论。
7. **测试集纪律**：测试只对 `Run1_freeze.json` 中登记且经人工确认的 arm 运行一次；
   不允许用测试集结果回头选模型、调超参或决定是否续跑。测试协议固定为 strict、best epoch、阈值 0.5。

## 5. 运行索引

> 状态取值：未启动 / 训练中 / 已训练 / 诊断完成 / 已 freeze / 已测试 / 失败。结果列从产物复制，
> 不做手工修约；空值表示尚未产生。

| 阶段 | 臂 | 数据集 | 种子 | 运行名 | 状态 | best val F1 | tail-20 | 备注 |
|---|---|---|---|---|---|---|---|---|
| A | B  | SYSU | 42 | `Run1_B_sysu_seed42_strict`  | 已训练 | 81.41 | 80.12 | H1 未支持：比 v0 T1 81.86 低 0.45 pp（world_size 2→1，见 §8）；best@9，IoU 68.65 |
| A | I  | SYSU | 42 | `Run1_I_sysu_seed42_strict`  | 已训练 | 81.73 | 79.43 | H2 未过：ΔF1 +0.32 / ΔIoU +0.45；tail-20 跌幅 2.30（B 为 1.30）；best@12 |
| A | E  | SYSU | 42 | `Run1_E_sysu_seed42_strict`  | 已训练 | 81.55 | 79.89 | H4 未过：ΔF1 +0.13 / ΔIoU +0.19；tail-20 跌幅 1.66（B 为 1.30）；best@24 |
| A | IE | SYSU | 42 | `Run1_IE_sysu_seed42_strict` | 未启动 | — | — | 仅在 I/E 有正向信号后 |
| B | B  | SYSU | 43 | `Run1_B_sysu_seed43_strict`  | 未启动 | — | — | 需 `APPROVED=1` |
| B | I  | SYSU | 43 | `Run1_I_sysu_seed43_strict`  | 未启动 | — | — | 需 `APPROVED=1` |
| B | E  | SYSU | 43 | `Run1_E_sysu_seed43_strict`  | 未启动 | — | — | 需 `APPROVED=1` |
| B | IE | SYSU | 43 | `Run1_IE_sysu_seed43_strict` | 未启动 | — | — | 需 `APPROVED=1` |
| B | B  | SYSU | 44 | `Run1_B_sysu_seed44_strict`  | 未启动 | — | — | 需 `APPROVED=1` |
| B | I  | SYSU | 44 | `Run1_I_sysu_seed44_strict`  | 未启动 | — | — | 需 `APPROVED=1` |
| B | E  | SYSU | 44 | `Run1_E_sysu_seed44_strict`  | 未启动 | — | — | 需 `APPROVED=1` |
| B | IE | SYSU | 44 | `Run1_IE_sysu_seed44_strict` | 未启动 | — | — | 需 `APPROVED=1` |
| C | B  | LEVIR | 42 | `Run1_B_levir_seed42_strict` | 未启动 | — | — | 需 `APPROVED=1` |
| C | I  | LEVIR | 42 | `Run1_I_levir_seed42_strict` | 未启动 | — | — | 需 `APPROVED=1` |
| C | E  | LEVIR | 42 | `Run1_E_levir_seed42_strict` | 未启动 | — | — | 需 `APPROVED=1` |
| C | IE | LEVIR | 42 | `Run1_IE_levir_seed42_strict` | 未启动 | — | — | 需 `APPROVED=1` |
| C | B  | WHU | 42 | `Run1_B_whu_seed42_strict` | 未启动 | — | — | 需 `APPROVED=1` |
| C | I  | WHU | 42 | `Run1_I_whu_seed42_strict` | 未启动 | — | — | 需 `APPROVED=1` |
| C | E  | WHU | 42 | `Run1_E_whu_seed42_strict` | 未启动 | — | — | 需 `APPROVED=1` |
| C | IE | WHU | 42 | `Run1_IE_whu_seed42_strict` | 未启动 | — | — | 需 `APPROVED=1` |
| C | B  | CDD | 42 | `Run1_B_cdd_seed42_strict` | 未启动 | — | — | 需 `APPROVED=1` |
| C | I  | CDD | 42 | `Run1_I_cdd_seed42_strict` | 未启动 | — | — | 需 `APPROVED=1` |
| C | E  | CDD | 42 | `Run1_E_cdd_seed42_strict` | 未启动 | — | — | 需 `APPROVED=1` |
| C | IE | CDD | 42 | `Run1_IE_cdd_seed42_strict` | 未启动 | — | — | 需 `APPROVED=1` |

消融臂（I_NOPRED、I_NOINTERV、E_WEIGHT、E_NOCF）不预登记到上表：只有当 §4.2 的消融线被触发时，
才在 `train_confirm.sh` 中显式登记运行，并在本表补行。

## 6. 机制诊断

每次训练结束、进入下一阶段之前，对参与比较的臂运行（只读验证集，不产生选择依据以外的信息）：

```bash
python tools/diagnose_v1.py --run Run1_I_sysu_seed42_strict --dataset SYSU \
  --checkpoint /share_datasets/yqwang/checkpoints/TIER-CD/v1_tier/Run1_I_sysu_seed42_strict/SYSU-CD-256/<best>.pth \
  --output /home/yqwang/outputs/TIER-CD/v1_tier/Run1_I_sysu_seed42_strict/SYSU-CD-256 \
  --png-dir /home/yqwang/outputs/TIER-CD/v1_tier/Run1_I_sysu_seed42_strict/SYSU-CD-256/diagnostics --png-max 4
```

产物 `diagnostics_val.json` 的必读字段：

- `ictpd.scales.*.stable.mean_e` / `changed.mean_e`：稳定/变化细胞的 surprise 分离度；
- `ictpd.scales.*.intervention.strength_1.mean_*_reliability`：干预稳定性（越小越不稳定）；
- `ictpd.scales.*.feature_collapse.p1.constant_channel_ratio`：投影特征是否坍缩；
- `ictpd.scales.*.prototype_q.uniform_fraction` / `unique_argmax_clusters`：原型是否退化为均匀分布；
- `ecsr.teacher.repair_rate` / `damage_rate` 及 `change_correct`、`background_correct` 分组；
- `ecsr.teacher.reliable.coverage`、`boundary_band.damage_rate`、`remaining.fp/fn`；
- `ecsr.teacher.counterfactual.target_agreement`（固定种子）。

诊断解读规则：ICTPD 若在 I 臂上稳定细胞的 surprise 显著低于变化细胞、且干预稳定性随强度下降但仍 >0.5，
视为“语义目标生效”；ECSR 若 repair_rate 明显高于 0 且 damage_rate 低于基线 FP 比例，视为“选择性修复生效”。
这些只用于解释，不替代 §4 的 val F1 规则。

## 7. Freeze 与最终测试

### 7.1 汇总训练结果（不写死任何期望值）

```bash
python tools/collect_metrics.py --version v1_tier --dry-run     # 本地冒烟
python tools/collect_metrics.py --version v1_tier               # 服务器
```

### 7.2 生成冻结清单

```bash
python tools/build_v1_freeze.py --apply --arms B I E IE \
  --manifest docs/experiments/v1_tier/Run1_freeze.json
```

校验项（任一不通过即拒写）：`version=v1_tier`、`protocol=strict`、200 epoch、`limit_train/test=0`、
`train_log.csv` 0..199 连续、`summary.json` 的 best epoch/F1 与日志一致、seed、数据集指纹、
C1 参数、innovation 模式与权重、`world_size=1`、最优权重的真实路径与 sha256、
部署图 params/FLOPs 等于 `2,894,018 / 1,062,109,184`；ICTPD 臂额外校验 bank sha256。
清单记录 `status="frozen"`、`test_pending`、每臂 `config/summary/checkpoint_sha256`。

### 7.3 测试（仅清单内、仅一次）

```bash
GPUS=0 bash train_scripts/v1_tier/Run1/test_all.sh
```

`test_one.sh` 先 `--check-entry`（路径 + sha256 + 协议），再 `sha256sum -c`，再 `models/test.py --verify-deploy`，
最后 `--check-test` 校验 dataset/seed/epoch/路径/阈值 0.5/split/num_images/total_pixels/deploy_verify/params/flops。
结果写入 `.../test_metrics.json`；如需把测试结果回填进清单，使用
`python tools/build_v1_freeze.py --check-test <RUN> <DS> <JSON> --apply`。

## 8. 决策日志

| 日期 | 决策 | 理由 | 影响 |
|---|---|---|---|
| 设计期 | 采用 §7.1 的 8 臂结构，B/I/E/IE 为主，4 个消融臂按需触发 | 控制单卡时间预算，同时保留机制归因能力 | 消融臂不进入默认运行表 |
| 设计期 | 通过规则按 §7.2 数值预注册（+0.5 / −0.3 / +0.2 / 2-of-3） | 避免看到结果后调整判据 | 任何调整需在本表登记 |
| 设计期 | 测试集只允许 `Run1_freeze.json` 登记臂，结果不可用于选型 | 防止测试集泄露 | 清单生成前不得运行 `test_all.sh` |
| 设计期 | 创新损失固定 `start=5, ramp=5, weight=.10`，不参与调参 | 初版只验证机制方向，不做预算内调参 | 若方向为正，权重留给后续 Run 调整 |
| 2026-12-15 | 记录阶段 A 结果：I best val F1 +0.32 pp、E +0.13 pp（相对同环境 B），均 < +0.5 pp；IoU 同向（+0.45 / +0.19）；tail-20 平均 F1 相对 B 的跌幅差 I +1.00 pp、E +0.36 pp（均 >0.3 pp） | 按 §4.1 预注册规则判定 | 阶段 A 门未通过：停止 I/E 机制；不进入 stage B（seeds 43/44 与跨数据集），不启动 IE，不运行测试（test_pending 保持 true） |
| 2026-12-15 | 记录 H1 未支持：B 81.41 vs v0 T1 81.86 = −0.45 pp（>0.3 pp） | config 逐项核对：唯一影响训练的差异是 `world_size`（v0 T1=2，DDP 2 卡每 rank batch 8；v1 B=1，单卡 batch 16），其余 C1 配方一致；同 seed 下 epoch 0 起 f1 即不同（−1.65 pp，200 epoch 内最大 2.16 pp），属 BN 统计量/梯度平均方式随并行度改变，不是实现回归 | 臂内比较继续以同环境 B 为基准；不再声明 B 与 v0 T1 数值逐点相等；若要做跨版本对比需统一 world_size 重跑 B |

> 运行开始后，本表只追加、不删除；被后续决策推翻的条目保留并注明“已由 <日期> 条目取代”。

## 9. 偏差与风险记录

- 本文件与配套脚本由代码代理生成，尚未在服务器 conda 环境下执行过任何训练；首次运行前需按 §10 检查。
- 服务器脚本需手工 `chmod +x train_scripts/v1_tier/Run1/*.sh`（仓库未记录可执行位）。
- v1 首轮 B/I/E 为单卡（`world_size=1`），与 v0 Run1 T1（`world_size=2`）不同，H1 因此未支持（见 §8）。
- 阶段 A 三臂均未见 H2/H4 要求的 +0.5 pp 增益，且后期稳定性（tail-20 跌幅）均差于 B；在获得用户明确指示前不追加任何 v1 训练臂，测试集不触碰。
- 诊断中的固定随机种子（干预 0.5/1.0、反事实）只保证单机复现；不同 GPU/驱动下浮点运算可能有微小差异，
  因此诊断只比较同一批运行的相对大小，不跨机器比较绝对值。
- ICTPD bank 由 `prepare_bank.sh` 在训练集上拟合一次，多 arm/多 seed 复用；若更换 encoder 权重或
  train list，必须重新生成并让旧资产校验失败（不得静默覆盖）。

## 10. 首次运行前检查清单

```bash
bash -n train_scripts/v1_tier/Run1/*.sh                       # 语法
python tools/build_v1_freeze.py --help                        # CLI
python tools/diagnose_v1.py --help                            # CLI
python tools/collect_metrics.py --version v1_tier --dry-run   # 本地冒烟
GPUS=0 bash train_scripts/v1_tier/Run1/prepare_bank.sh SYSU   # 生成/复用 bank
```

服务器上确认：conda 环境 `tiercd`、`/share_datasets/CD` 下四个数据集的 `list/{train,val,test}.txt`、
`.commit` 文件或 `TIERCD_GIT_COMMIT` 环境变量、输出/权重根目录可写。

## 11. 相关文件

- `train_scripts/v1_tier/Run1/{prepare_bank,train_one,train_screen,train_confirm,train_all,test_one,test_all}.sh`
- `tools/build_v1_freeze.py`、`tools/diagnose_v1.py`
- 产物：`docs/experiments/v1_tier/Run1_freeze.json`（freeze 后生成，本文件不预置）
- 归档规则：结论确定后按 `docs/experiments/README.md` 模板写一份 `Run<编号>_<简称>.md`，失败结果一并记录。
