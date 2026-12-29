# models/ —— TIER-CD 代码

所有模型、数据、训练、测试代码都放在本目录，每次迭代直接在这里修改（历史版本通过 `docs/已归档的想法和快照/` 的代码快照与 Git 提交回溯）。

## Run10 主图与训练分工

[Run10 记录](../docs/experiments/v1_tier/Run10_设计与执行记录.md) · [训练与恢复](../train_scripts/v1_tier/Run10/README.md)

`--impl-version 10 --architecture C10` 共享预训练 MobileNetV2，在 1/8 和 1/16 做交换对称的局部匹配。1/8 解码特征经五路上下文汇集，区域裕量与 4×4 块内零均值细节共同输出。部署模型为 2,925,610 参数、1.120770048 GFLOPs。ICTPD-v10 使用三图配对和稀疏前景，辅助前向固定 BN 统计。ECSR-v10 用跨块边和正确像素保护训练细节分支。两项均无独立训练参数。四库各四组，同库共用 0–4 轮，5–119 轮按同一日程启用辅助项。

SYSU 从 epoch 5 起每 10 步更新一次 EMA，衰减 0.99。`model` 用于验证、诊断和部署，`online_model` 随优化器恢复。其他库和 SYSU 前缀用在线权重验证。SYSU 置信约束从 epoch 20 开始，B10-raw 可从 epoch 19 独立恢复。

## 当前结构（v1_tier，Run10）

```text
models/
├─ __init__.py
├─ model.py                  # TIERBaseline、TFM、FusionBlock、C10 对称匹配、上下文和细节头
├─ build.py                  # 按 ckpt args 重建模型、部署权重过滤与 strict 加载
├─ backbones/
│  ├─ __init__.py
│  └─ mobilenetv2.py         # 共享预训练 MobileNetV2，4 个尺度，C10 另取 1/2 特征
├─ losses/
│  ├─ __init__.py
│  └─ lovasz.py              # binary Lovász hinge（logit margin）
├─ innovations/              # 训练期辅助模块，部署时完全剥离（C1 / C10）
│  ├─ common.py              # wmean/cell_targets/freeze_bn_stats/make_generator/stream_seed/stream_generator/InnovationStats
│  ├─ ictpd.py               # 原型语义目标 + 成像干预稳定性（Run1 原版）
│  ├─ ecsr.py                # 真实误差结构选择/反事实修复（real_structure 等共用函数）
│  ├─ ictpd_v2.py / ecsr_v2.py  # Run2：修复版 ICTPD/ECSR + pulse
│  ├─ ictpd_v3.py / ecsr_v3.py  # Run3：路由证据 + 教师蒸馏 v3
│  ├─ ictpd_v4.py / ecsr_v4.py  # Run4：中心对照有向路由 + 相邻配对排序
│  ├─ ictpd_v5.py / ecsr_v5.py  # Run5：E5_REGION/E5（选窗+邻域保护/±20% 双向干预）与 I5（跨时相证据权重）
│  ├─ ictpd_v6.py / ecsr_v6.py  # Run6 原型证据加权、最差视图局部重放
│  ├─ ictpd_v7.py / ecsr_v7.py  # Run7 双视图冲突加权、可修复错误和脆弱邻域
│  ├─ ictpd_v8.py / ecsr_v8.py  # Run8 剩余错误证据、结构约束和双侧损伤统计
│  ├─ ictpd_v9.py / ecsr_v9.py  # 同图同向梯度分配、弱 TP 保护与原窗扣重
│  └─ ictpd_v10.py / ecsr_v10.py # 三图与稀疏证据、零均值修复与内部保护
├─ data/
│  ├─ __init__.py
│  └─ dataset.py             # A/B/label + list 与 T1/T2/GT 两种布局；basic/strong 增强
├─ metrics.py                # 全局混淆矩阵 → Recall/Precision/OA/F1/IoU/Kappa
├─ complexity.py             # fvcore Params / FLOPs
├─ engine.py                 # DDP、BF16、warmup+cosine、train/eval、pulse、创新统计、checkpoint
├─ run7.py                   # Run7–10 公共前缀、配对核查、成本与分项梯度
├─ run8.py                   # 全量验证错误分区、探针轮次和 SYSU 对照起点
├─ run10.py / run10_objects.py # EMA、置信项、梯度、区域与细节翻转、对象分组
├─ run9.py                   # 分类头加权梯度差额与余弦
├─ train.py                  # torchrun 训练入口，impl-version 2–10，strict val 选模
├─ test.py                   # 加载 best/last，--split val|test，输出 test_metrics.json 或 val 指标
└─ README.md
```

## 当前入口（训练脚本已固化配方）

`train_scripts/v0_baseline/Run0|Run1`：历史基线（test-as-val / strict C1）。
`train_scripts/v1_tier/Run1…Run10` 存放各轮入口。Run10 用 `--run10-prefix` 训练每库的共同前缀，从 epoch 5 分叉。主阶段 `main` 与扩展阶段 `extension` 使用相同的 C10 和 `v10_full` 模式，入口及独立对照见 [Run10 脚本](../train_scripts/v1_tier/Run10/README.md)。

Run9 采用 [Run9 脚本](../train_scripts/v1_tier/Run9/README.md) 和 `--impl-version 9`。每库先用 `--run9-prefix` 完成 C1 的 epoch 0–4，四组分叉后继续到 199。总步数按 200 轮计算。前缀包含历史最佳权重、BN 和主优化器动量。I/ALL 先从预训练编码器初始化原型参考，再载入共同起点。新组从前缀派生，同组断点恢复使用 `--resume auto`。

Run9 使用 `run9-evidence-1` 与 `v9_full`。E 在正常图只选一次原窗。I 按原始选区扣重，按图、按方向调出中档错误的至多 1/4 和深错的至多 1/2，临界正支持最多增加 1/2。E 的新增内部 FN 避开 I 保留的正支持，近 FP 压制按最弱相邻 TP 降权，原窗临界 FP 不调出。新增监督不改变重放或归一化分母。两支均可完整剥离。

四个探针轮保留共享参数梯度，并用同一次前向测量相对 v8 的分类头梯度差。SYSU 四组自 epoch 60 起保留独立弱光度，把骨干学习率超过 1e−6 的部分减半。骨干 BN 的可训练 γ、β 随 encoder 参数组一起降速，BN 继续更新运行统计，更新规则不变。每步由原曲线计算，保留 AdamW 动量和主组顺序。详见 [Run9 记录](../docs/experiments/v1_tier/Run9_设计与执行记录.md)。

Run8 的 `v8_full`（`run8-evidence-2`）在正常分支计算一次 E8 选区。两个模块都从部署图剥离，推理仍为 C1。

- E8 沿用平方根配额和双侧净损伤约束。边界锚点保留 1 像素全部合法对，另取最近有效 2–4 像素环上一个弱正确异类参考，两层共享度权。内部 TP 的截断裕量只沿前景八连通传播，1–4 步和 5–8 步的结构占比分别为 0.25 和 0.125。损伤保护半径固定为 4。
- I8 融合 C/V/N 并只扣除 E8 实际选中的同向错误。取原始和剩余正支持质量的均值，分母下界为 1 和剩余候选数的四分之一，再限制单侧梯度。剩余候选数包含零支持像素。用原始分母作同批解析对照，分别记录无剩余支持及被 E8 扣空的批次比例。

epoch 5–9 对比 B/I 与 E/ALL。epoch 10、20、30、59 在首、中、末批测量共享参数梯度。epoch 60 起关闭辅助模块，SYSU 训练集以 0.30 概率对两个时相独立做弱光度增强，LEVIR 保持 basic。每轮在创建非持久 worker 前设置 epoch。训练光度、教师干预、选窗与数据顺序各用独立随机流。详见 [Run8 正式记录](../docs/experiments/v1_tier/Run8_设计与执行记录.md)。

I7 的 `v7_full` 从两视图一致的原型冲突中给内部 FN 和远 FP 增权。E7 的 `v7_full` 用自适应选窗和两次无梯度重放找可修复错误及易受伤的 TP/TN。二者在正常 margin 上回传，峰值分别为 0.008、0.025。详见 [Run7 正式记录](../docs/experiments/v1_tier/Run7_设计与执行记录.md)。

Run7 的 `i_weight_eff` 与 `e_weight_eff` 分别记录该轮学生损失系数。I7 增权均值和非零比例按各区域累计像素数计算，空区域留空。显存峰值在每个训练 epoch 开始时重置，分支峰值取该分支训练区间的最大值。

```bash
# 单次 strict 训练（示例：Run5 screen 的 B 臂；完整参数由 train_one.sh 组装）
torchrun --nproc_per_node=1 --master_port=29651 -- models/train.py \
  --dataset SYSU --version v1_tier --run Run5_B_sysu_seed42_strict --protocol strict \
  --impl-version 5 --epochs 200 --batch-size 16 --eval-every 1 --save-diagnostic-epochs 10,30,59 \
  --output-root /home/yqwang/outputs/TIER-CD --ckpt-root /share_datasets/yqwang/checkpoints/TIER-CD

# 固定权重 val 测试 / 部署一致性
python models/test.py --dataset SYSU --version v1_tier --run <RUN> --split val
python models/test.py --dataset SYSU --version v1_tier --run <RUN> --split test --verify-deploy
```

命令行数据集别名：`LEVIR | WHU | SYSU | CDD`，映射到 `/share_datasets/CD/*-256`；`canonical_dataset()` 统一写日志/权重路径。

## 约定

- 骨干输出 4 个尺度（stride 4/8/16/32）；MobileNetV2 默认加载 ImageNet 权重（312/312、missing=0）。
- 严格部署参数 < 5M；Run1–Run4 的部署图固定为 C1 2.894018M 参数 / 1.062109184G FLOPs，`train.py` 每次启动复测，漂移拒绝训练；Run4 的 router v3 曾临时把部署图改为 2.902276M / 1.066586G FLOPs（仅 Run4 A/I4 臂），Run5–9 关闭路由、回到 C1，Run10 使用 C10。`test.py --verify-deploy` 比对部署图与完整模型 logits（max|diff|≤1e-6）。
- 训练期辅助项（ICTPD/ECSR/深监督）通过 `AUX_PREFIXES=("aux2.","aux3.","ictpd.","ecsr.")` 与 `deploy_state_dict()` 剥离，不得进入部署 state_dict 统计；辅助模块在 `fork_rng(devices=[])` 中初始化，避免影响主图初始化。
- `--impl-version` 1–4 为历史 Run1–Run4 语义；`--impl-version 5`（`run5-evidence-1`）校验 Run5 固定协议：router=off、pulse、start=5/ramp=5/decay=30/end=60、ictpd_weight=0、ecsr_weight=0.05、ecsr/ictpd_student_start=5、evidence_start=10，v5 ictpd（`v5_full`/`v5_no_interv`/`v5_shuffle`）与 ECSR（`v5_evidence`/`v5_joint`）配对；`--impl-version 6`（`run6-evidence-1`）校验 Run6 2×2 消融固定协议：仅 off/`v6_full`，router=off、pulse start5/ramp5/decay30/end60、`ictpd_weight`/`ecsr_weight` 有效值 0.025（对应模式开启时）、`ictpd_student_start=10`、`ecsr_student_start=5`、`evidence_start=10`。Run5/Run6 模式见 `model.py` 的 `ICTPD_MODES`/`ECSR_MODES`；选窗/教师证据全程 detach，辅助重放不改 BN running stats。v6 分位数：`commit_epoch` 在 `q50/q90` 保存原始经验分位数（诊断用），有效下界 `q50_eff=max(0,q50)` 仅用于 `active=(q90-q50_eff)>1e-6` 与证据 a/b（Q90 保留原值，不截断）；`begin_epoch` 把已提交 raw 快照到 `used_*`，教师与学生只读 used_*（因此 epoch 10 起教师使用 epoch 9 的已提交统计）；checkpoint 同时保存 raw 与 used。ECSR v6 的三视图重放与正常前向使用相同 autocast 精度（BF16 训练不额外降为 FP32）；CPU BF16 零强度重放与正常输出 max diff ≤1e-3。
- `train_log.csv` 记录主损失、6 指标、学习率、耗时与各辅助分项；`innovation_stats.jsonl`、`grad_diag.jsonl` 记录分项统计与梯度诊断；`summary.json` 记录 best F1/epoch 与最终 best/last 指标。
- 协议：`protocol=strict` 时每 epoch 只在 val 上评 6 项指标并按**未舍入 F1** 选 best（同分取更早轮），test 只在冻结后由 `models/test.py --split test` 跑一次；`test-as-val` 仅用于 Run0 复现。每 epoch 每图指标不用于选模。
- 数据增强只作用于 train；label 二值化：LEVIR/WHU/SYSU `>0`、CDD `>=128`；标签 255 在损失与指标中忽略。
- checkpoint：best 文件名带 `F1=xxxx` 并保留 `last.pth`（optimizer/epoch/best_f1 用于续训）；Run5–Run10 按 `--save-diagnostic-epochs` 另存 `diagnostic_epoch_XXX.pth`。大文件不下载到本地，只记录 `/share_datasets/yqwang/checkpoints/TIER-CD/` 路径。
- 不在 `models/` 放数据、日志、权重；数据走 `/share_datasets/CD/`，日志走 `/home/yqwang/outputs/TIER-CD/`，权重走 `/share_datasets/yqwang/checkpoints/TIER-CD/`。
- 已知偏差：Lovász 为 logit 版、HAM-CD 为 softmax 概率版（见 `docs/已归档的想法和快照/v0_baseline/HAM-CD_源码核验.md` §2.1）；做损失消融时单列。
- 修改模型后本地运行 `python -m pytest tests -q` 和 `python tools/smoke_run9.py --device cpu`，服务器 GPU1 使用 `--device cuda --strict-assets`。
