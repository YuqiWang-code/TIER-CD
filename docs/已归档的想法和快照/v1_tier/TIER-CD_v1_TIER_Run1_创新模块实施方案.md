# TIER-CD v1｜ICTPD + ECSR：Run1 创新模块设计与实施任务书

> 已归档 · 2026-12-16　实验结果见[Run1 设计与执行记录](../../experiments/v1_tier/Run1_设计与执行记录.md)。

- 仓库：https://github.com/YuqiWang-code/TIER-CD
- 核查：2026-12-14，GitHub main tree `acc3581472fb0402ed37a4087168d1ba0f89b9f4`（tree SHA，不是 commit SHA）
- 执行对象：本地 DSH / 服务器代码代理
- 新版本：`v1_tier`；服务器脚本：`train_scripts/v1_tier/Run1/`
- 状态：设计与实现规范，尚未修改仓库或训练新模块。代码块中的独立函数给出可实现逻辑，涉及现有类的部分为明确插入位置的补丁片段；代理需完成接入及测试。

## 0. 任务结论与边界

**Baseline 至此冻结，不再优化 v0_baseline。** 在最终 C1 的基础上正式研究两个训练期机制：

1. ICTPD（Intervention-aware Cross-Temporal Predictability Disentanglement，干预感知跨时相可预测性证据解耦）：在 Stage2/Stage3 的双时相投影特征上建立条件预测、光度干预和变化证据约束，分别识别可预测稳定信息、真实变化证据与外观扰动响应。主模型真正使用受约束的通道，训练后删除条件预测器、原型锚点参考编码器和辅助读出头。
2. ECSR（Error-driven Counterfactual Structural Repair，真实错误驱动反事实结构修复）：在 Decoder1/Decoder2 上，使用当前主预测的真实 FP/FN 定位局部结构错误，训练 Add/Remove/Keep 修复教师，在同一影像下构造部分真实错误被修复的反事实掩码，约束修复的方向与局部性；将可靠修复信号蒸馏回原主分类头。推理时删除完整修复教师。

两模块首版均保持 C1 部署图与参数形状完全不变，目标部署 2.894018M、1.062109184G（fvcore，两个 256×256 输入）。不加入新的推理注意力、复杂解码器、频域、外部遥感教师或 SAM。不改变 C1 的训练配方以免混淆创新收益。两模块可以独立开启，并能检查它们是否真正作用于主网络。

第一轮目标是验证机制，而不是强行把所有新想法一次实现为最终论文结构。下列权重、阈值、通道分配为事前登记的候选初值，不是实验结论。

## 1. 已冻结 C1 的真实状态（必须先读）

源码与记录：

- `docs/已归档的想法和快照/v0_baseline/Run1_C1_freeze.json`
- `docs/已归档的想法和快照/v0_baseline/Run1_定稿报告.md`
- `docs/已归档的想法和快照/v0_baseline/Run1_phase1_decisions.json`
- `models/model.py`、`models/engine.py`、`models/train.py`、`models/build.py`、`models/test.py`

C1 = 原 T1：`tfm_mode=diff_mean, aug=basic, loss_type=hinge, lovasz_weight=2.0, deep_supervision=false, cutmix_prob=0, joint_encode=false, sync_bn=false`。

注意：定稿报告把 hinge 描述成 Softmax+Lovász-Softmax 的文字不够准确；实际 `engine.py` 是二类 CE + 2×`binary_lovasz_loss`（Binary Lovász-Hinge）。必须按实际代码和 config，不要切换到 `binary_lovasz_softmax_loss`。

| 数据集 | Recall | Precision | OA | F1 | IoU | Kappa | Best Val F1 | seed42 实际训练 world size |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SYSU | 82.64 | 83.71 | 92.11 | 83.17 | 71.19 | 78.02 | 81.86 | 2 |
| LEVIR | 89.18 | 91.47 | 99.03 | 90.31 | 82.33 | 89.80 | 90.89 | 1 |
| WHU | 93.08 | 95.47 | 99.55 | 94.26 | 89.14 | 94.02 | 94.34 | 1 |
| CDD | 96.59 | 96.45 | 99.14 | 96.52 | 93.27 | 96.03 | 96.55 | 1 |

strict-test、seed42、256×256；根据四行四舍五入数字重新计算 Macro F1≈91.07%（R0≈90.45%，提升约0.62 pp）；归档报告的 88.18/87.37 属算术错误，正式表应从 JSON 重算，历史文件不静默覆盖。SYSU 三种子 test F1=83.17/82.27/82.52，82.65±0.47；seed42 双卡、43/44 单卡，所以这不是统一 BN 口径的纯 seed 变化。冻结清单每条 checkpoint 的 world_size 比顶层默认值更可信。WHU test 相对 R0 下降0.44 pp，不能声称四数据集全面提升。B1/B2/B3 未通过，绝不重新纳入强增强、Softmax-Lovász 或普通深监督。定稿报告中建议的缩短训练日程也不在本轮执行。

新实验全部单卡 batch16（与 C1 大部分实验一致），为 SYSU seed42 在新代码下运行 `B` 对照；其他数据集也按同一新代码重跑 B，便于严格配对。冻结 C1 仍是历史基线，不被 B 覆盖。所有新模型从同一 ImageNet MobileNetV2 初始化重新训练，不从已训练的 C1 best 权重 warm-start。冻结 C1 仅用于历史对照，不作为新模型的教师。初始权重、seed、训练步数、GPU 类型、数据指纹一致，strict：train 训练、val 选模、冻结后 test 一次。

## 2. 结构总览与具体插入位置

现有 `DEFAULT_CHANNELS=(64,96,160,256)`；encoder 原始输出通道 `(24,32,96,1280)`，尺寸分别为 64/32/16/8。`proj` 将两帧共享投影至 64/96/160/256；TFM 接收 abs diff 与 mean，Decoder 从粗到细。不得改变这些通道、原主干模块名或参数形状。

```text
T1 ─┐                        p1[0..3]
    ├─ shared MobileNetV2 ─ shared proj ─┬─ four Diff-Mean TFMs ─ d4(256,8,8)
T2 ─┘                        p2[0..3]    │                          │
                                         │                 d3(160,16,16)
       TRAIN ONLY                        │                          │
       ICTPD on p1/p2[1,2] ◄─────────────┘                   d2(96,32,32) ─┐
       clean + photometric intervention                              │       │
       fixed semantic anchors + conditional predictor         d1(64,64,64) ─┼─► ECSR teacher
       common/change subspace losses                                 │       │    P, Add/Remove/Keep
       gradients into shared encoder/proj                         head 1×1   │    real errors + CF repair
                                                                      │       │
                                                               upsample 256  │
                                                                      │       │
                                                           main logits ◄─────┘ KD gradient
                                                                      │
                                                               change mask
```

| 位置 | 输入 | 职责 | 是否部署新增 |
|---|---|---|---|
| ICTPD-s2 | p1[1], p2[1]：B×96×32×32 | 区分局部稳定/变化/外观证据 | 否 |
| ICTPD-s3 | p1[2], p2[2]：B×160×16×16 | 跨时相语义条件预测 | 否 |
| ECSR | d1 B×64×64×64、d2 B×96×32×32、main B×2×256×256 | 真实局部结构修复及向主路径迁移 | 否 |

ICTPD 不在 stride32 上单独监督（太粗），也不在 stride4 上做原型预测（纹理干扰大）。ECSR 优先作用于浅层解码器，不承担全局变化分类职责。两模块联合时，ECSR 不直接使用 ICTPD 的辅助得分，保证独立消融，不引入循环依赖。

## 3. 创新点一 ICTPD：具体机制

### 3.1 核心假设

变化不是两时相特征差异的同义词；不可预测也不是变化的同义词。条件预测误差可能来自真实变化、外观变化、配准、遮挡或模型误差。因此必须同时观测：

- 跨时相条件可预测性：某时相信息能否预测另一时相的语义原型分布。
- 外观干预响应：改变光照/对比度但保持几何和变化标签不变后，预测误差是否稳定。
- 变化标签：真实变化与未变化（用于训练监督和可靠性加权，不作为主预测或条件预测器输入）。

拟验证：稳定共性子空间更容易跨时相预测，变化子空间保留对真实变化敏感而对外观干预稳定的证据。Run1 不宣称完全独立或可识别的三潜变量因果解耦；nuisance 用实际观测的干预响应表示，而非额外塞一组部署通道。完整名称中的 evidence disentanglement 指有操作定义且可测量的证据分工。

### 3.2 不改部署图的通道子空间

在 s2/s3 对现有投影 p 按通道前后各一半划分：

```python
common, change = p.chunk(2, dim=1)
# s2: common=48, change=48; s3: common=80, change=80
```

TFM 仍以完整 p1/p2 做 `[abs(p1-p2), (p1+p2)/2] -> 原有 Conv-BN-ReLU`；不增加层，也不人为丢掉通道。通过不同训练目标诱导子空间功能分工，主路径使用这两组特征。必须通过第3.7节的干预验证确定 decoder 确实依赖 change 组，否则只允许称为辅助特征约束，不能宣称解耦成功。

### 3.3 固定语义原型锚点（避免自预测坍缩）

不能让预测器和目标分布一起无约束训练：两者可能收敛到同一个常量。Run1 使用与学生相同的 **ImageNet 预训练 MobileNetV2 冻结参考编码器**，不使用 C1 权重或额外数据，训练期间 `eval()` + `requires_grad_(False)` + `no_grad`。从它的原始 s2/s3 特征分别构造 K=16 的固定归一化中心 `bank2[16,32]`、`bank3[16,96]`。

新增 `tools/build_ictpd_bank.py`，参数 `--dataset --data-root --encoder-weights --output --seed 2026`。实现要求：

1. 使用现有 `ChangeDetectionDataset(..., split='train', train=False, crop_size=256)`，读取训练集、不使用 mask/val/test；按固定 seed=2026 从训练 list 无放回抽 512 对（不足则全量），两帧均取；不受主训练 seed 影响。
2. 每帧每尺度随机抽 64 个位置的原始 reference 特征，FP32、L2 normalize；固定独立 RNG，最多 65,536 个 token/尺度。用 PyTorch 实现 spherical k-means：固定 seed 从 token 初始化 K=16 中心，最大 cosine assignment、按簇求均值再归一化，25轮；空簇从当前最难拟合 token 重置，不能用零向量。记录各簇计数；校准 token 非零、每尺度至少 K 个不同 token。
3. 保存 `{'bank2': tensor, 'bank3': tensor, 'meta': {...}}`，包含 canonical dataset、train list SHA256、预训练权重 SHA256、采样 seed、K、温度、簇计数与算法版本。存服务器 `/share_datasets/yqwang/checkpoints/TIER-CD/v1_tier/assets/<canonical>/ictpd_bank_k16.pth`，另记录文件哈希。各数据集和所有训练 seed 复用同一锚点。不能用 test 的 token 拟合。
4. 模型内 reference encoder 在构建时以 `pretrained=False, weights_path=None` 创建，首次新训练将学生刚加载的 ImageNet `encoder.state_dict()` strict 复制给 reference；从 bank 文件复制 buffers。训练 checkpoint 保存 reference 与 bank；测试 `load_model` 只依赖 checkpoint，不再要求外部 bank 或预训练文件。部署时删掉整棵 `ictpd.*`（含 reference/banks）。

锚点计算：`u = normalize(f_ref, dim=1)`；`q_t = softmax(cosine(u,bank)/0.10, dim=1)`。每个位置 q∈R^16 是稳定参考分布，不是 GT 类别或保证真实地物类别的语义标签。参考编码器不使用随机增强之外的外部信息；它在同一干净训练 batch 上计算一次两帧的目标。额外训练计算必须单独报告，不能宣称免费训练。若目标簇坍缩或分布无区分，先停止该机制，不用 test 调 K。

### 3.4 条件预测与双向惊异度

每尺度 `H_s: common_dim -> 32 -> K`，采用 DW3×3（groups=common_dim）+ PW1×1 + GELU + PW1×1，无 BN。共享用于两个方向：

`r_2|1 = H_s(c1)`，`r_1|2 = H_s(c2)`，预测的是对侧同位置原型分布。

GT 下采样用 `avg_pool2d`（或 adaptive_avg_pool2d）计算前景覆盖率 y 与有效比例 v；忽略255。仅在纯未变化有效 cell（y≤0.05且v≥0.99）对条件预测器计算双向 KL。变化位置不强迫跨时相预测成功；预测误差全图计算，作为可预测性的观测指标。共同特征额外使用归一化余弦距离，在稳定 cell 对齐。避免预测器从 GT 或对侧 feature 偷看目标。

`e = 0.5 * (KL(q2 || softmax(r_2|1)) + KL(q1 || softmax(r_1|2)))`，减去目标自身熵而不是用 CE 绝对值，以免把参考原型分布的不确定性误当惊异。令 `s = 1 - exp(-max(e,0))`。所有用于改变权重的 e/s 必须 detach，阻止模型通过人为操纵惊异降低 loss。

### 3.5 受控外观干预（只在辅助路径）

独立对 T1/T2 的 RGB 施加小幅 brightness/contrast/channel gain，不使用几何、遮挡或标签修改。现有输入为 ImageNet normalized：先乘 std 加 mean 回到[0,1]，再用每张图独立因子（brightness ±0.04；contrast [0.90,1.10]；channel gain [0.95,1.05]），clip，重新 normalize。每 batch 构造一个干预双时相。只走共享 encoder/proj 的 s2/s3，不走第二次主 Decoder、不用该影像额外做 main CE，主输入与 C1 相同。

干预 pass 需要梯度，但临时把 encoder/proj 的 BN 设为 eval，恢复原状态，防止辅助影像额外更新 C1 的 running stats；不能将整段 `no_grad`。clean 路径先执行，reference 也始终 eval。`nn.BatchNorm2d`/`_BatchNorm` 状态在 context manager `try/finally` 中恢复（这是真实需要恢复的资源状态）。若实现优化为早停在 s3，需确认 MobileNetV2Encoder 内切点和原输出完全一致；首版允许跑完整 encoder 后取 s2/s3，先确保正确。

由扰动后的 common 得到 `e_g`，计算 `r = exp(-abs(e_g-e))`（detach），即条件惊异的干预稳定性；另记录 `n = mean(abs(normalize(p_g)-normalize(p)))` 为特征干预响应。n 是操作性 nuisance 指标，不是所有现实外观因素的完整真值。低 r 表示外观扰动影响了条件惊异，不能作为强变化证据。高 e 且高 r 在变化 cell 更值得利用；高 e 的未变化 cell 是 hard negative，不能误判为真实变化。

变化读出 `G_s(abs(z1-z2)) -> 1`，其中 z 是 change 半通道，`G_s=Conv1×1(change_dim,1)`，只在训练使用。目标为 cell 前景覆盖率 y（软标签）。clean 与 intervention 两个读出均接受相同 y；clean 采用预测可靠性加权：

`w_pos = 1 + 0.5*s*r`；`w_neg = 1 + 0.5*max(s,1-r)`；分别对前景/背景 BCE 分项做归一化再平均（无该类则只用存在项），不丢弃低 surprise 的真变化。另用 `L_inv` 约束 clean/干预的归一化 common、change 表征和变化读出；clean 作为 stop-grad 目标。common 对干预不变、change 对干预不变并不等价于二者相同，跨时相稳定约束只施加于 common 的未变化 cell，变化读出只用 change。

### 3.6 具体实现（models/innovations/ictpd.py）

下面为核心可实现代码，使用现有 PyTorch 即可；reference 的创建/加载和 forward 集成见第5节。所有数学计算 FP32，外层 encoder 可 BF16。权重采用两尺度等权平均，避免 32×32 自动压倒16×16。

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from contextlib import contextmanager


def wmean(x, w):
    return (x * w).sum() / w.sum().clamp_min(1e-6)


def cell_targets(mask, size):
    valid = (mask != 255).float().unsqueeze(1)
    fg = (mask == 1).float().unsqueeze(1)
    v = F.adaptive_avg_pool2d(valid, size)
    y = F.adaptive_avg_pool2d(fg, size) / v.clamp_min(1e-6)
    return y, v


def balanced_bce(logit, y, valid, wp, wn):
    # Soft target fractional class balancing; absent class contributes zero.
    a, b = valid*y, valid*(1-y)
    lp = wmean(F.softplus(-logit), a*wp)
    ln = wmean(F.softplus(logit), b*wn)
    count = (a.sum()>0).float() + (b.sum()>0).float()
    return (lp+ln) / count.clamp_min(1)


def kl_map(logits, q):
    return (q * (q.clamp_min(1e-8).log() - logits.float().log_softmax(1))).sum(1, keepdim=True).clamp_min(0)


def cosdist(a, b):
    return (1-F.cosine_similarity(a.float(), b.float(), dim=1, eps=1e-6)).unsqueeze(1)


@contextmanager
def freeze_bn_stats(*roots):
    bns = [m for root in roots for m in root.modules()
           if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    states = [m.training for m in bns]
    for m in bns:
        m.eval()
    try:
        yield
    finally:
        for m, state in zip(bns, states):
            m.train(state)


def photometric(x, generator):
    x = x.float()
    mean = x.new_tensor([.485,.456,.406])[None,:,None,None]
    std = x.new_tensor([.229,.224,.225])[None,:,None,None]
    rgb = x*std+mean
    b = rgb.shape[0]
    def uni(ch, lo, hi):
        return torch.rand(b,ch,1,1,device=x.device,generator=generator)*(hi-lo)+lo
    bright, contrast, gain = uni(1,-.04,.04), uni(1,.90,1.10), uni(3,.95,1.05)
    center = rgb.mean((2,3), keepdim=True)
    rgb = ((rgb-center)*contrast+center+bright)*gain
    return (rgb.clamp(0,1)-mean)/std


class PredictScale(nn.Module):
    def __init__(self, channels, k=16):
        super().__init__()
        c = channels//2
        self.predict = nn.Sequential(nn.Conv2d(c,c,3,padding=1,groups=c),
                                     nn.Conv2d(c,32,1),nn.GELU(),nn.Conv2d(32,k,1))
        self.read = nn.Conv2d(c,1,1)

    def forward(self, p1, p2, g1, g2, q1, q2, mask, mode='full'):
        c1,z1 = p1.float().chunk(2,1); c2,z2 = p2.float().chunk(2,1)
        cg1,zg1 = g1.float().chunk(2,1); cg2,zg2 = g2.float().chunk(2,1)
        y,v = cell_targets(mask,p1.shape[-2:])
        stable = ((y<=.05)&(v>=.99)).float()
        e = .5*(kl_map(self.predict(c1),q2)+kl_map(self.predict(c2),q1))
        eg = .5*(kl_map(self.predict(cg1),q2)+kl_map(self.predict(cg2),q1))
        s = (-torch.expm1(-e.detach())).clamp(0,1)
        reliability = torch.exp(-(eg.detach()-e.detach()).abs())
        pred = wmean(.5*(e+eg),stable)
        common = wmean(cosdist(c1,c2),stable)
        a = self.read((z1-z2).abs()); ag = self.read((zg1-zg2).abs())
        wp = 1+.5*s*reliability
        wn = 1+.5*torch.maximum(s,1-reliability)
        if mode == 'no_pred':
            pred = pred*0
            wp,wn = torch.ones_like(s),torch.ones_like(s)
        if mode == 'no_interv':
            pred = wmean(e,stable)
            wp,wn = 1+.5*s,1+.5*s
        # weights affect hard examples within each class, not overall prevalence
        change = balanced_bce(a,y,v,wp,wn)
        if mode != 'no_interv':
            change = .5*(change+balanced_bce(ag,y,v,wp,wn))
        inv = wmean(.25*(cosdist(cg1,c1.detach())+cosdist(cg2,c2.detach())
                         +cosdist(zg1,z1.detach())+cosdist(zg2,z2.detach())),v)
        inv = inv + wmean((ag.sigmoid()-a.detach().sigmoid()).abs(),v)
        if mode == 'no_interv':
            inv = inv*0
        total = .4*pred+.2*common+1.0*change+.2*inv
        stats = {'ictpd_pred':pred.detach(),'ictpd_common':common.detach(),
                 'ictpd_change':change.detach(),'ictpd_inv':inv.detach(),
                 'ictpd_surprise':wmean(s,v).detach(),
                 'ictpd_reliability':wmean(reliability,v).detach()}
        return total,stats


def prototype_q(feat, bank):
    # bank: K x raw_encoder_channels, normalized fixed buffers
    feat = F.normalize(feat.float(),dim=1,eps=1e-6)
    bank = F.normalize(bank.float(),dim=1,eps=1e-6)
    return (F.conv2d(feat,bank[:,:,None,None])/.10).softmax(1).detach()
```

补齐 `ICTPD(nn.Module)`：内部 `scales=nn.ModuleList([PredictScale(96),PredictScale(160)])`、`reference=MobileNetV2Encoder(weights_path=None,pretrained=False)`（核对实际签名），`register_buffer('bank2',torch.zeros(16,32))`、`bank3` 同理；冻结 reference，forward 时始终 `reference.eval()`；以 clean t1/t2 在 no_grad 下提取两个尺度 q。接收 clean 与 intervention 的 p 列表；对 i=1,2 调对应 PredictScale，返回两尺度平均 loss 和平均 stats。另输出机制统计的分子分母（见下）。`no_interv` 可以仍执行相同辅助 forward 作为计算量控制，但其输出仅作诊断，inv 及干预分支训练项均为零；`no_pred` 保留相同干预、readout、common/变化目标，不使用惊异加权或条件预测梯度，避免把普通增强和额外读出收益误认成预测收益。若 mode=full，则每尺度参与预测/读出梯度。

注意：`PredictScale` 的 loss 本身需在 `torch.autocast(..., enabled=False)` 下调用（尤其 KL、soft BCE、prototype q），整个模型 forward 外层 BF16 并不会自动保证精度。`wmean` 空区返回保持 autograd 的0，不按 rank 跳过 forward。实际工程可将共用 wmean/cell_targets 放 `models/innovations/common.py`。保留独立 CUDA generator 的初始 seed 与状态，见5.4。

### 3.7 机制验收（仅 train/val，绝不能用 test 选择）

1. **预测性检验**：在固定 val 影像子集上用 GT 只分组统计，stable/changed 的 e 分布、AUROC（只作诊断）、参考原型使用率/熵、条件预测 KL；stable KL 需优于全局边缘分布预测（边缘分布只能从 train bank 校准 token 计算）。不能用 e 高就判变化。
2. **干预稳定性检验**：固定弱光度和稍强但标签保持的光度干预，记录各组 e、r、n、读出差、主模型 change margin 差，计算受扰动前后的 val F1；同一扰动种子对 B/I/IE。额外记录常量、全零特征比例，防止靠所有特征不变获得虚假稳定性。
3. **子空间干预**：eval 时在 TFM 前仅对 s2/s3 change 组，将两时相该组同时替换为它们的均值，保持 common 和其余尺度不变；再对同等通道数量的 common 做相同操作。比较真变化区域主 foreground margin 降幅、未变化区误改率、原始 F1 降幅；与 B 的任意同尺寸半通道作对照。操作会去掉该组时相差异但保留均值，不能声称隔离所有语义。需要实际证明 change 组对变化预测贡献更集中；可附固定 train 线性读出、val 评估，不能在 val 拟合 probe。
4. **反证**：若 I_full 和 I_no_pred 同等，则条件预测未体现独立价值；若 I_full 与 I_no_interv 相同或更差，则干预感知未体现价值；若仅 auxiliary readout 精度高而主 F1 不升，则模块不通过。若只有普通辅助监督效果，不包装为完整解耦。

## 4. 创新点二 ECSR：真实错误驱动的反事实结构修复

### 4.1 核心假设

普通 CE/Lovász 关注逐像素分类与区域 IoU，无法显式区分结构错误（局部漏检、孔洞、边界偏移、伪小岛）和正确区域。ECSR 只针对当前真实错误中具有局部结构特征的部分学习修复，不把任意合成形态学掩码当作模型真实错误，也不强制大面积语义错误全部由局部模块解决。

关键问题：训练一个能修掩码的头并不意味着主网络部署后能修复。因此必须让修复教师产生可靠的软目标，对原 `main logits` 直接蒸馏；同时教师 loss 对共享 d1/d2 回传，主推理头保持不变。teacher 的修复图只作训练和机制诊断，不是正式推理结果。

### 4.2 从真实预测提取结构错误

对主 logits detached 得到 `p=softmax(main.float(),dim=1)[:,1:2]`；`P=(p>0.5)`，与二类 argmax 在平局一致。GT `Y=(mask==1)`、valid mask。真实 `FN=(~P)&Y&valid`，`FP=P&(~Y)&valid`，correct=(P==Y)&valid。不能从 GT 直接生成一个随机掩码冒充 P。

GPU 上用最大池化实现 dilation/erosion、opening/closing，半径 r=2,4（5×5/9×9）。形态学只用来确定已有错误是否有局部结构证据，不添加随机噪声：

- FN 近边界：FN ∩ dilation(P,4)，局部断裂/漏边。
- FN 孔洞/缺口：FN ∩ (closing(P,4)\P)。
- FN 小/细变化：FN ∩ (Y\opening(Y,2))，是形态学残差，不等同严格连通域面积。
- FP 近 GT：FP ∩ dilation(Y,4)，边界外溢。
- FP 小岛/细毛刺：FP ∩ (P\opening(P,2))。

合并得到 S_add、S_remove；它们分别严格是 FN/FP 子集、互斥。其余错误只受主 loss 监督，不参与 ECSR action/蒸馏。统计覆盖率，避免结构错误选择过稀或几乎覆盖全部错误。valid 边缘应排除邻域含 ignore 的位置；C1 的 basic 不产生 ignore，但实现必须兼容255。这里不宣称严格拓扑连通性约束或精确孔洞检测；验证时另用连通域/边界指标量化。

### 4.3 三原子操作及训练期修复教师

教师 `R(d1,d2,p,P_input)`，不输入 GT、S_add、S_remove、FN/FP 或采样位置。唯一额外掩码输入为实际预测 P 或训练反事实候选 P_cf。结构：

```text
d1(64,64,64) ─────────────────────┐
d2(96,32,32) → 1×1 96→24 → up 64 ├─ concat 90ch → 1×1 32 → GN(4) → GELU
avg_pool(p.detach(),64) (1ch) ──────┤          → DW3×3 32 → GN → GELU
avg_pool(P_input,64) (1ch) ─────────┘          → 1×1 3 → bilinear to 256
```

输出 `Q=softmax(action_logits)`，顺序 `[Keep, Add, Remove]`。训练标签：真实正确区域 Keep=0，S_add=1，S_remove=2；非结构性错误/无效像素 ignore。分别按存在的三类平均 CE，防止背景 Keep 吞掉 Add/Remove。不要直接在教师输入中附带 GT-derived selector，否则教师可抄答案。教师用 d1/d2（非 detach）使梯度回传 decoder；p/P 必须 detach，防止模型改变原预测以操纵错误标签或通过教师 loss 走捷径。

修复后前景概率 `R_soft = (1-P_input)*Q_add + P_input*(1-Q_remove)`，对应从背景添加、从前景删除；不允许 Add 将已有前景改为背景、Remove 将已有背景改为前景。Hard repair 使用 action argmax：背景且 Add→1、前景且 Remove→0，其余保持原值。单独测 hard repair 的操作效果，不将 teacher 修复后结果计入正式模型 F1。

### 4.4 反事实结构输入：部分真实错误被修复

保持 T1/T2、d1/d2、原概率 p 不变。在真实错误区域内按 16×16 的块采样 Bernoulli(0.5) mask，选择 S_add/S_remove 的一部分作干预 T。`P_cf = where(T,Y,P)`；其余像素完全保持。它是对 **已发生真实结构错误的部分 oracle 修复干预**，不是人为生成错误，也不是声称真实世界反事实可观测。教师输入不包含 T/GT，只看到 P_cf；正确修复后的像素 action 应从 Add/Remove 转为 Keep，尚未修复的错误仍需操作。对 P_cf 用同样的结构错误筛选规则会产生新候选的结构变化，首版为严格对照：在原 S 中未被 T 修复的剩余位置定义 Add/Remove，原正确与 T 修复位置定义 Keep，不额外扩大监督集合。两条路径用同一教师参数。

反事实 loss：`L_action = 0.5*(CE_real + CE_cf)`；`L_cf_cons = mean_abs(R_soft_real - R_soft_cf)`，仅在原正确区 + 原 S（相同理想修复目标）上，且真实分支作为 detach 目标。这个 consistency 不要求在未知大错误上保持一致；初始 teacher 不可信时主要靠有标签 action CE 学习。对照 `E_no_cf` 禁用反事实输入/consistency，仅真实 P 分支，验证 CF 是否有增量。

### 4.5 可靠修复蒸馏（保证部署主模型受益）

只用真实 P 分支（绝不使用带 oracle 修复的 P_cf）作为教师。在真实 S_add 中 teacher 的前景概率≥0.7 才可蒸馏；在 S_remove 中概率≤0.3 才可蒸馏。用 detached teacher soft map 做 `BCEWithLogits(main[:,1]-main[:,0], target)`；按 Add/Remove 两类归一化再平均。正确区域不加修改目标，仍有 C1 主 CE/Lovász 保护；教师自身 Keep CE 负责学习保留正确结构。每个样本/每类没有合格像素时，KD=0，禁止降阈值强行补样。记录可靠像素数量与 teacher 实际修复/误改率。

这本质是结构选择的自蒸馏；它可能只相当于给困难像素加权。因此必须比较 `E_weight`（同结构错误集合 S 上直接以 GT 做 balanced BCE，没有 teacher、CF），以及 `E_no_cf`。不能只有 E_full vs B 就声称反事实机制成立。E_weight 用相同外层 schedule 与 KD 权重；它对全部 S 监督，而 E_full 只对可靠 S 蒸馏，因此另记录监督像素数；若需要严格数量匹配的对照，预先用 E_full train 日志得到每 epoch 每类可靠比例，再在 E_weight 中按比例对 S 随机抽样，不能按 val/test 结果调比例。

### 4.6 具体实现（models/innovations/ecsr.py）

以下核心函数与模块可直接落地，依赖共用 `wmean` 或本文件自行定义。FP32 计算 action 与 KD，教师卷积可在外层 BF16。

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from .common import wmean


def dilate(x,r):
    # outside image is treated as background
    return F.max_pool2d(F.pad(x.float(),(r,r,r,r),value=0),2*r+1,1)>0.5


def erode(x,r):
    return ~dilate(~x,r) & (F.avg_pool2d(F.pad(torch.ones_like(x,dtype=torch.float32),
                           (r,r,r,r),value=0),2*r+1,1) >= 1-1e-6)


def opening(x,r):
    return dilate(erode(x,r),r)


def closing(x,r):
    return erode(dilate(x,r),r)


@torch.no_grad()
def real_structure(p,mask):
    P = p>.5
    Y = (mask==1).unsqueeze(1)
    V = (mask!=255).unsqueeze(1)
    # Don't select structural errors close to unknown labels; dependency radius <= 8.
    safe = V & ~dilate(~V,8)
    fn = (~P)&Y&V; fp = P&(~Y)&V
    add = fn & safe & (dilate(P,4) | (closing(P,4)&~P) | (Y&~opening(Y,2)))
    rem = fp & safe & (dilate(Y,4) | (P&~opening(P,2)))
    correct = (P==Y)&V
    return P,Y,V,fn,fp,add,rem,correct


def action_targets(add,rem,correct):
    a = torch.full_like(add[:,0],255,dtype=torch.long)
    a[correct[:,0]]=0; a[add[:,0]]=1; a[rem[:,0]]=2
    return a


def balanced_action(logits, targets):
    logp = F.log_softmax(logits.float(),1)
    losses, present = [], []
    for c in range(3):
        w=(targets==c).float()
        losses.append(wmean(-logp[:,c],w)); present.append((w.sum()>0).float())
    return torch.stack(losses).sum()/torch.stack(present).sum().clamp_min(1)


def soft_repair(q, P):
    return (~P).float()*q[:,1:2] + P.float()*(1-q[:,2:3])


def balanced_error_bce(margin,target,add,rem):
    x=F.binary_cross_entropy_with_logits(margin.float(),target.float(),reduction='none')
    a,b=add.float(),rem.float()
    count=(a.sum()>0).float()+(b.sum()>0).float()
    return (wmean(x,a)+wmean(x,b))/count.clamp_min(1)


class ECSR(nn.Module):
    def __init__(self):
        super().__init__()
        self.low = nn.Conv2d(96,24,1)
        self.teacher=nn.Sequential(nn.Conv2d(90,32,1),nn.GroupNorm(4,32),nn.GELU(),
             nn.Conv2d(32,32,3,padding=1,groups=32),nn.GroupNorm(4,32),nn.GELU(),nn.Conv2d(32,3,1))

    def repair(self,d1,d2,p,P):
        h=d1.shape[-2:]
        low=F.interpolate(self.low(d2),size=h,mode='bilinear',align_corners=False)
        pp=F.adaptive_avg_pool2d(p,h)
        pm=F.adaptive_avg_pool2d(P.float(),h)
        x=torch.cat([d1,low,pp.to(d1.dtype),pm.to(d1.dtype)],dim=1)
        return F.interpolate(self.teacher(x),size=P.shape[-2:],mode='bilinear',align_corners=False)

    def forward(self,d1,d2,main,mask,generator,mode='full'):
        margin=main[:,1:2].float()-main[:,0:1].float()
        p=margin.detach().sigmoid()
        P,Y,V,fn,fp,add,rem,correct=real_structure(p,mask)
        target=action_targets(add,rem,correct)
        a=self.repair(d1,d2,p,P)
        q=a.float().softmax(1); sr=soft_repair(q,P)
        action=balanced_action(a,target)
        cf=action*0
        if mode=='full':
            h,w=P.shape[-2:]
            sample=torch.rand(P.shape[0],1,(h+15)//16,(w+15)//16,
                              device=P.device,generator=generator)<.5
            sample=sample.repeat_interleave(16,2).repeat_interleave(16,3)[:,:,:h,:w]
            edited=sample&(add|rem)
            Pcf=torch.where(edited,Y,P)
            target_cf=action_targets(add&~edited,rem&~edited,correct|edited)
            a_cf=self.repair(d1,d2,p,Pcf)
            action=.5*(action+balanced_action(a_cf,target_cf))
            sr_cf=soft_repair(a_cf.float().softmax(1),Pcf)
            cf=wmean((sr_cf-sr.detach()).abs(),(add|rem|correct).float())
        reliable_add=add&(sr.detach()>=.7)
        reliable_rem=rem&(sr.detach()<=.3)
        kd=balanced_error_bce(margin,sr.detach(),reliable_add,reliable_rem)
        total=.5*action+.2*cf+1.0*kd
        # Store counts (not per-batch ratios); aggregate across dataset/ranks.
        with torch.no_grad():
            op=q.argmax(1,keepdim=True)
            hard=(P&~(op==2))|((~P)&(op==1))
            stats={'ecsr_action':action.detach(),'ecsr_cf':cf.detach(),'ecsr_kd':kd.detach(),
                   'ecsr_fn':fn.sum(),'ecsr_fp':fp.sum(),'ecsr_add':add.sum(),'ecsr_remove':rem.sum(),
                   'ecsr_reliable_add':reliable_add.sum(),'ecsr_reliable_remove':reliable_rem.sum(),
                   'ecsr_fixed':((hard==Y)&(add|rem)).sum(),
                   'ecsr_correct':correct.sum(),'ecsr_damaged':((hard!=Y)&correct).sum()}
        return total,stats


def error_weight_control(main,mask):
    margin=main[:,1:2].float()-main[:,0:1].float()
    P,Y,V,fn,fp,add,rem,correct=real_structure(margin.detach().sigmoid(),mask)
    return balanced_error_bce(margin,Y,add,rem)
```

`E_no_cf` 调 `mode='no_cf'`；`E_weight` 不构建 ECSR teacher，forward 直接使用 error_weight_control，外层仍乘 λ_E。`ecsr_stats` 的 count 应在 epoch 累加（全局 sum），不是均值。正确区域可能极多，额外报告 boundary band 内误改率与变化正确区域误改率，避免背景面积稀释损伤。原始 p/P 与 oracle 分支全部只在训练和诊断时出现，正式 test 只主 logits。

### 4.7 机制验收

- 固定 val 采集 B/E/IE 主预测图、FN/FP、小目标召回、边界 F1（2px 容差，同时报 precision/recall）、连通域面积分组（GT 面积 1–64、65–256、>256 像素；按 GT object 与 prediction overlap≥0.5 GT area 记召回，明确这是自定义诊断）。固定阈值，不调 test。
- 诊断时用真实 P 输入 teacher，不用 oracle P_cf，记录 `repair_rate = fixed / |S|`、`damage_rate = damaged / |correct|`；另按真变化正确区、背景正确区分组。报告剩余 FP/FN、可靠修复覆盖率。该诊断单独在 val 上执行，不作为正式模型结果。
- 反事实对照：在 val 的同一真实 P 上进行固定 seed 的部分修复，检查被修复区域的 Add/Remove→Keep 转换率和未编辑区域的非预期改动率。E_no_cf 是否弱于 E_full 决定是否有独立反事实价值。只在人工干预的 mask 轴上做反事实，不外推到真实世界因果结论。
- **主模型** 必须在去掉 teacher 的 strict val 上改善 F1/IoU 或明确结构诊断；如果只有 teacher 修复图涨点而部署主模型不涨，ECSR 失败，不偷偷把 teacher 放回部署。

## 5. models/ 的代码落地规范

### 5.1 目录

```text
models/
  model.py                  # 保留 TIERBaseline、TFM、FusionBlock；接入可选辅助模块
  build.py                  # 模型构造、恢复、部署剥离
  train.py                  # CLI、build_model、初始化资产、日志、resume
  engine.py                 # main loss + innovation losses、ramp、统计
  test.py                   # frozen checkpoint -> deploy -> 正式评估
  complexity.py             # 原接口复用；增加训练开销记录（独立工具亦可）
  data/dataset.py           # 不改 C1 增强；复用 mean/std 和 canonical mapping
  losses/                   # CE/Hinge 不改
  innovations/
    __init__.py
    common.py               # wmean、cell_targets、freeze_bn_stats、局部 RNG 工具
    ictpd.py                # PredictScale、ICTPD、photometric、prototype_q
    ecsr.py                 # 结构错误、修复教师、CF、KD、error weight control
```

新模块命名 `ictpd` 与 `ecsr`，不要创建新的重复 backbone 或 decoder 主体。`models/` 默认参数仍精确复现旧 Run0；v1 脚本显式选择 C1。

### 5.2 `models/model.py`

给 `TIERBaseline.__init__` 在原参数末尾新增 `ictpd_mode='off', ecsr_mode='off'`；合法模式：ICTPD off/full/no_pred/no_interv；ECSR off/full/no_cf/weight。C1/v1 初始实验禁止同时开旧 deep_supervision（它未通过消融），但历史 checkpoint 仍能开启。原有 encoder/proj/tfm/dec/head 的创建顺序保持，辅助模块在 `self.head` 等原模块之后构建，且使用 `torch.random.fork_rng(devices=[])` 隔离 CPU 初始化随机数消耗（GPU 上构建时需包含对应 CUDA devices）。reference 与 bank 在 `__init__` 创建形状，首次训练另外初始化，避免 test 时依赖外部路径。

```python
# 在现有 TIERBaseline.__init__ 尾部追加，先 import ICTPD,ECSR
self.ictpd_mode=ictpd_mode
self.ecsr_mode=ecsr_mode
if (ictpd_mode!='off' or ecsr_mode!='off') and deep_supervision:
    raise ValueError('v1 does not mix innovations with failed C1 deep supervision')
with torch.random.fork_rng(devices=[]):
    if ictpd_mode!='off':
        self.ictpd=ICTPD()
    if ecsr_mode in ('full','no_cf'):
        self.ecsr=ECSR()
```

保持原 `encode` 与 clean forward 的全部数学。forward 签名追加 keyword-only `mask=None, aux_generator=None`。训练引擎启用创新时调用 `model(t1,t2,mask=mask,aux_generator=...)`（必须通过 DDP wrapper）。在原 `main=F.interpolate(...)` 后、原 DS return 之前插入：

```python
# main, p1, p2, d1, d2 are the existing clean tensors
if self.training and (self.ictpd_mode!='off' or self.ecsr_mode!='off'):
    assert mask is not None and aux_generator is not None
    losses,stats={},{}
    if self.ictpd_mode!='off':
        # reference consumes clean views; its own forward is no_grad + eval
        with freeze_bn_stats(self.encoder,self.proj):
            fg1,fg2=self.encode(photometric(t1,aux_generator),photometric(t2,aux_generator))
            pg1=[proj(f) for proj,f in zip(self.proj,fg1)]
            pg2=[proj(f) for proj,f in zip(self.proj,fg2)]
        with torch.autocast(device_type=t1.device.type,enabled=False):
            losses['ictpd'],s=self.ictpd(t1.float(),t2.float(),p1,p2,pg1,pg2,mask,
                                        mode=self.ictpd_mode)
        stats.update(s)
    if self.ecsr_mode in ('full','no_cf'):
        losses['ecsr'],s=self.ecsr(d1,d2,main,mask,aux_generator,mode=self.ecsr_mode)
        stats.update(s)
    elif self.ecsr_mode=='weight':
        losses['ecsr']=error_weight_control(main,mask)
    return main, {'innovation_losses':losses,'innovation_stats':stats}
# 原 DS 逻辑原样保留；eval 任何创新模式只返回 main tensor
```

实际 ECSR FP32 action/KD 数值块需显式禁用 autocast 或确认相关运算 FP32；teacher conv 可 BF16。ICTPD reference 的 FP32 额外前向成本记录；若显存不足，优先只抽每 batch 固定4对做 ICTPD（另设版本并对所有 I 系列公平），不能私下减 global batch。不要在第一轮默认采用抽样。DFP/无 GT 的 eval 不应调用任何辅助模块。避免 BN 辅助 forward 修改 buffer 造成 autograd version 错误：clean 后的 eval-BN 不写 running stats；如果 DDP 仍有 buffer 版本问题，先用单卡复现，不能用 `detach` 整段干预绕过梯度。

`AUX_PREFIXES` 扩展为 `('aux2.','aux3.','ictpd.','ecsr.')`。`deploy_state_dict` 原 prefix 过滤逻辑复用。无论单模块、联合、机制消融，删除辅助后部署 state 的 key 和形状必须与 C1 完全一致。

### 5.3 `models/build.py`、`models/train.py`、`models/test.py`

现有 `models/train.py` 直接构造 `TIERBaseline`，并没有实际调用 `build_model`；此次要统一。`model_config(args_dict)` 增加两个 mode，旧 args 缺失默认 off。`build_deploy_model` 强制 `deep_supervision=False, ictpd_mode='off', ecsr_mode='off'`，保留 diff_mean/joint_encode。`load_model` 构建完整训练图并 strict-load；`load_deploy_model` 过滤辅助 state 后 strict-load。训练 reference 不需要梯度，`build_optimizer` 已跳过 `requires_grad=False`，其余 auxiliary head 自然归到 head LR，不另设 optimizer。

CLI 新增：

```python
p.add_argument('--ictpd-mode',choices=('off','full','no_pred','no_interv'),default='off')
p.add_argument('--ecsr-mode',choices=('off','full','no_cf','weight'),default='off')
p.add_argument('--ictpd-bank',default=None)  # 仅首次新训练时需要
p.add_argument('--ictpd-weight',type=float,default=.10)
p.add_argument('--ecsr-weight',type=float,default=.10)
p.add_argument('--innovation-start',type=int,default=5)
p.add_argument('--innovation-ramp',type=int,default=5)
```

这些 flags 纳入 config、resume core_config；同时校验已有 epochs、batch、seed、world size、optimizer、scheduler 等关键字段。`args.version=v1_tier` 时强制 strict、C1 flags、crop=256、global batch=16、200 epoch（smoke 除外）、不启用 DS/CutMix/SyncBN/joint_encode；不要改变旧版本逻辑。创建模型用 `build_model(vars(args), encoder_weights=args.encoder_weights, pretrained=True)`；首次 `ictpd_mode!='off'` 时校验 bank 与 dataset/train split/pretrained hash 一致，再初始化 reference 与 bank。续训先恢复完整 checkpoint，不依赖外部 bank 再覆盖其中的 buffers；若需要用 bank 文件校验来源，校验 hash 但不重新拟合。`build_deploy_model(vars(args))` 负责 complexity；模型初始化与 complexity 的随机输入用 fork_rng 隔离，所有实验同规则。

`models/test.py` 的当前实现虽然构建了 deploy，却实际 `evaluate(model,...)`；正式评估和阈值诊断改为 `evaluate(deploy,...)`，旧模型 eval 等价。`--verify-deploy` 现有 FP32 max abs diff≤1e-6 校验保留；另用固定 val 小批量验证，不使用 test 选择。测试不需 bank/reference 预训练文件（完整 checkpoint 包含其状态）。若只想交付 deploy 权重，可另存 `{'model':deploy_state_dict(...),'args':部署args,'epoch':...,'best_f1':...}`，将 modes 和 DS 显式设 off、保留原训练 run/hash 元数据；正式 test 仍指定冻结的完整 best 并经过滤，以保持训练/部署参数量记录。不要用 `strict=False`。

### 5.4 `models/engine.py::train_one_epoch`

现有 `out=model(t1,t2)` 后会把 tuple 第二项误当 DS，必须明确区分 dict 与旧 DS tuple。主损失一行不改：`CE + args.lovasz_weight*binary_lovasz_loss(logits,mask,ignore=255)`。旧 DS 仍按原逻辑。v1 使用 epoch schedule（0-based）：epoch0–4 λ=0，epoch5–9 从0.2至1，epoch≥9为1；即 `ramp=max(0,min(1,(epoch-start+1)/ramp_epochs))`。辅助分支从 epoch0 就 forward，λ=0 时仍将 0×loss 放入 graph，确保 DDP find_unused_parameters=False 不出错；不提前用 GT 导致 warmup 的训练差异。ECSR 早期可学习吗？本方案 λ=0 时教师也不更新，避免未成形预测，epoch5 开始共同更新；可靠 gate 防止未学会教师的 KD。辅助 AdamW 在零梯度阶段仍可能衰减参数，记录实际行为，不能描述为严格冻结权重；若需要冻结则单独设计，不在本轮修改。

```python
# train_one_epoch 的主循环内，迁移 t1/t2/mask 后
# generator 以 seed/epoch/rank/step 确定，独立于 DataLoader 全局 RNG
# 为 I 和 E 分配独立 generator（避免联合时 CF 随机序列因 I 改变）；
# 推荐 forward 接收 dict {'ictpd':gen_i,'ecsr':gen_e}，上文片段对应替换。
gens={}
for name,salt in [('ictpd',101),('ecsr',203)]:
    gen=torch.Generator(device=device)
    gen.manual_seed((int(args.seed)*1000003+epoch*100003+step*101+get_rank()*17+salt)%(2**63-1))
    gens[name]=gen
innov=(args.ictpd_mode!='off' or args.ecsr_mode!='off')
with torch.autocast(device_type='cuda',dtype=torch.bfloat16,enabled=amp):
    out=model(t1,t2,mask=mask,aux_generator=gens) if innov else model(t1,t2)
# 保持旧 logits/aux 解包；若 aux 为 dict 则取 innovation_losses
# 先完成现有 main_loss 与旧 DS loss 的计算，再追加：
if isinstance(aux,dict):
    ramp=max(0.,min(1.,(epoch-args.innovation_start+1)/args.innovation_ramp))
    for name,auxloss in aux['innovation_losses'].items():
        weight=args.ictpd_weight if name=='ictpd' else args.ecsr_weight
        loss=loss+weight*ramp*auxloss
```

将第5.2节中的 photometric 参数替换 `aux_generator['ictpd']`，ECSR 替换 `aux_generator['ecsr']`。默认 λ_I=λ_E=.10，I 内部 `.4 pred+.2 common+1 change+.2 inv`，E 内部 `.5 action+.2 CF+1 KD`。先只使用这一组权重，不从 test 网格搜索。`aux_loss=0` 也必须有限；对 main/aux loss 和梯度检查 NaN/Inf，报错带 run/epoch/step。保持原 BF16、clip grad=1、AdamW 和 cosine200，不把短日程或额外主监督混入。

日志：新增 `ictpd_loss,ecsr_loss,innovation_ramp`、各分项、结构错误计数、可靠覆盖率、教师 fixed/damaged count、干预分组指标。每 epoch loss 均值按 batch 聚合，count 用全局 sum；DDP 下对 numerator/denominator all_reduce 后算比例。全背景/无错误/无稳定 cell 时仍返回有梯度的0，不按 batch 动态跳过已构建头。固定 val 诊断不要跑训练损失梯度、不要更新 reference/BN，也不要在正式 eval 路径返回 aux。单独实现 `tools/diagnose_v1.py`，显式 `--split val`；加载 checkpoint，按模块真实 forward 抽取中间特征，`no_grad`，指定固定样本名单/hash，输出 `diagnostics_val.json` 和少量对比 PNG。不能靠将 model.train() 打开辅助模块做诊断（BN 状态会错）；提供单独 `diagnose` 函数显式调用训练模块的无梯度计算。

## 6. train_scripts：新版本的实际服务器启动脚本

**新建 `train_scripts/v1_tier/Run1/`**。`v0_baseline` 不改名、不删除，Run1 在新版本下重新编号。目录建议如下：

```text
train_scripts/v1_tier/Run1/
  prepare_bank.sh        # 训练集原型校准资产
  train_one.sh           # 单个 B/I/E/IE 或机制对照
  train_screen.sh        # SYSU seed42 初步验证
  train_confirm.sh       # SYSU seeds43/44（人工通过后）
  train_all.sh           # LEVIR/WHU/CDD 完整消融（人工通过后）
  test_one.sh            # 指定已冻结 checkpoint 的正式测试
  test_all.sh            # 读取 v1 freeze manifest 逐个执行测试
```

其余新建 `docs/experiments/v1_tier/Run1_设计与执行记录.md`、`Run1_freeze.json`；`outputs/v1_tier/Run1_<ARM>_<dataset>_seed<seed>_strict/<canonical>/`；checkpoint 根目录原样。服务器工作目录 `/home/yqwang/projects/TIER-CD`，conda `tiercd`，数据 `/share_datasets/CD`。以仓库脚本为准，不把本地 Windows 路径写入服务器。脚本全部 LF、`chmod +x`，不将多个同卡训练同时启动。以下为脚本完整内容（需先完成上述新增 Python 接口）。

### 6.1 `prepare_bank.sh`

```bash
#!/usr/bin/env bash
set -euo pipefail
source ~/miniforge3/etc/profile.d/conda.sh
conda activate tiercd
cd /home/yqwang/projects/TIER-CD
export CUDA_VISIBLE_DEVICES=${GPUS:-0}
ds=${1:?dataset LEVIR/WHU/SYSU/CDD}
case "$ds" in
  LEVIR) canonical=LEVIR-CD-256;; WHU) canonical=WHU-CD-256;;
  SYSU) canonical=SYSU-CD-256;; CDD) canonical=CDD-CD-256;; *) exit 2;;
esac
asset="/share_datasets/yqwang/checkpoints/TIER-CD/v1_tier/assets/$canonical/ictpd_bank_k16.pth"
mkdir -p "$(dirname "$asset")"
# build_ictpd_bank.py 默认 encoder 权重路径须直接 import DEFAULT_WEIGHTS；
# 已有资产校验元信息与 hash 一致后复用，不一致则失败而非静默覆盖。
python tools/build_ictpd_bank.py --dataset "$ds" --data-root /share_datasets/CD \
  --seed 2026 --output "$asset"
```

### 6.2 `train_one.sh`

```bash
#!/usr/bin/env bash
set -euo pipefail
source ~/miniforge3/etc/profile.d/conda.sh
conda activate tiercd
cd /home/yqwang/projects/TIER-CD
ARM=${1:?B/I/E/IE/I_NOPRED/I_NOINTERV/E_WEIGHT/E_NOCF}
DS=${2:?LEVIR/WHU/SYSU/CDD}
SEED=${3:-42}
RESUME=${RESUME:-none}
export CUDA_VISIBLE_DEVICES=${GPUS:-0}
PORT=${PORT:-29581}
case "$DS" in
 LEVIR) canonical=LEVIR-CD-256;; WHU) canonical=WHU-CD-256;;
 SYSU) canonical=SYSU-CD-256;; CDD) canonical=CDD-CD-256;; *) exit 2;;
esac
case "$ARM" in
 B) im=off; em=off;; I) im=full; em=off;; E) im=off; em=full;;
 IE) im=full; em=full;; I_NOPRED) im=no_pred; em=off;;
 I_NOINTERV) im=no_interv; em=off;; E_WEIGHT) im=off; em=weight;;
 E_NOCF) im=off; em=no_cf;; *) exit 2;;
esac
RUN="Run1_${ARM}_${DS,,}_seed${SEED}_strict"
OUTROOT=/home/yqwang/outputs/TIER-CD
CKROOT=/share_datasets/yqwang/checkpoints/TIER-CD
out="$OUTROOT/v1_tier/$RUN/$canonical"
ck="$CKROOT/v1_tier/$RUN/$canonical"
if [[ "$RESUME" == none && ( -e "$out/config.json" || -e "$ck/last.pth" ) ]]; then
  echo "Refusing overwrite: $RUN; use RESUME=auto only to continue same run" >&2; exit 3
fi
extra=()
if [[ "$im" != off && "$RESUME" == none ]]; then
  bank="$CKROOT/v1_tier/assets/$canonical/ictpd_bank_k16.pth"
  [[ -f "$bank" ]] || { echo "Missing bank: $bank" >&2; exit 4; }
  extra+=(--ictpd-bank "$bank")
elif [[ "$im" != off ]]; then
  # same path metadata for resume; actual restored buffers from checkpoint
  extra+=(--ictpd-bank "$CKROOT/v1_tier/assets/$canonical/ictpd_bank_k16.pth")
fi
exec torchrun --nproc_per_node=1 --master_port="$PORT" -- models/train.py \
  --dataset "$DS" --version v1_tier --run "$RUN" --protocol strict --seed "$SEED" \
  --data-root /share_datasets/CD --output-root "$OUTROOT" --ckpt-root "$CKROOT" \
  --epochs 200 --batch-size 16 --crop-size 256 --workers 8 --eval-workers 4 \
  --eval-batch-size 8 --lr-backbone 0.0001 --lr-head 0.0003 --weight-decay 0.0005 \
  --warmup-epochs 5 --min-lr 0.000001 --clip-grad 1.0 --eval-every 1 \
  --tfm-mode diff_mean --aug basic --loss-type hinge --lovasz-weight 2.0 --cutmix-prob 0 \
  --ictpd-mode "$im" --ecsr-mode "$em" --ictpd-weight .10 --ecsr-weight .10 \
  --innovation-start 5 --innovation-ramp 5 --resume "$RESUME" "${extra[@]}"
```

不添加 `--deep-supervision`、`--sync-bn`、`--joint-encode`；均默认 false。单卡使用 torchrun nproc=1 与旧单卡脚本一致。若希望两个 GPU 分开串行队列，分别使用 GPUS=0 PORT=29581 与 GPUS=1 PORT=29582，不能两进程写同一 run。若 CUDA_VISIBLE_DEVICES 用户已经设置，显式传 GPUS，脚本不自动挑卡。主训练不增加 limit 参数；冒烟用独立 run 和 Python 入口，不进入正式表。

### 6.3 `train_screen.sh`

```bash
#!/usr/bin/env bash
set -euo pipefail
D=/home/yqwang/projects/TIER-CD/train_scripts/v1_tier/Run1
bash "$D/prepare_bank.sh" SYSU
for arm in B I E; do bash "$D/train_one.sh" "$arm" SYSU 42; done
# 先检查 B/I/E 的 val 与机制诊断；通过后单独启动 IE。
# bash "$D/train_one.sh" IE SYSU 42
```

首批只有 B/I/E 三个完整实验；先确认各自作用，再跑 IE（不直接全开）。随后对正向模块执行针对性机制控制：

```bash
D=train_scripts/v1_tier/Run1
# 只有 I 初步有效才继续这两个对照
bash "$D/train_one.sh" I_NOPRED SYSU 42
bash "$D/train_one.sh" I_NOINTERV SYSU 42
# 只有 E 初步有效才继续这两个对照
bash "$D/train_one.sh" E_WEIGHT SYSU 42
bash "$D/train_one.sh" E_NOCF SYSU 42
# 两模块均具备正向证据后
bash "$D/train_one.sh" IE SYSU 42
```

如果只有一个成功，不硬凑两创新点；保留失败日志，联合只在有明确互补假设时再执行。若双方单独弱但结构诊断互补，可另行登记一次 IE 探索，不把联合增益归因到任一模块。

### 6.4 `train_confirm.sh`

```bash
#!/usr/bin/env bash
set -euo pipefail
D=/home/yqwang/projects/TIER-CD/train_scripts/v1_tier/Run1
[[ ${APPROVED:-0} == 1 ]] || { echo 'Review val screening first; set APPROVED=1'; exit 2; }
# args explicitly state validated arms; full two-module plan: B I E IE
[[ $# -gt 0 ]] || exit 2
for seed in 43 44; do
 for arm in "$@"; do bash "$D/train_one.sh" "$arm" SYSU "$seed"; done
done
```

调用 `APPROVED=1 bash .../train_confirm.sh B I E IE`（必须先通过 screening）。若只验证一个，传 B I 或 B E；不把未通过者放入论文主表。

### 6.5 `train_all.sh`

```bash
#!/usr/bin/env bash
set -euo pipefail
D=/home/yqwang/projects/TIER-CD/train_scripts/v1_tier/Run1
[[ ${APPROVED:-0} == 1 && $# -gt 0 ]] || { echo 'Freeze arms using val first'; exit 2; }
for ds in LEVIR WHU CDD; do
  for arm in "$@"; do
    case "$arm" in I|IE|I_NOPRED|I_NOINTERV) bash "$D/prepare_bank.sh" "$ds"; break;; esac
  done
  for arm in "$@"; do bash "$D/train_one.sh" "$arm" "$ds" 42; done
done
```

双模块最终论文级消融用 `APPROVED=1 bash .../train_all.sh B I E IE`。如果只想先看跨数据集最终效果，可传 B IE，后补 I/E，但不能省掉机制消融却宣称每个模块跨域有效。正常完整路径新增：SYSU seed42 主四臂4次 + 机制对照4次 + seeds43/44 主四臂8次 + 三数据集主四臂12次，共28次；最先仅3次，逐步通过后才释放预算。不要一次性跑28个实验。

### 6.6 `test_one.sh`（只测 freeze 清单中的条目）

先由 `tools/build_v1_freeze.py`（第7节）生成 manifest。每个测试条目包含 dataset_key、canonical、run、seed、checkpoint、checkpoint_sha256、summary、expected_best_epoch、protocol、config。`test_one.sh` 参数是 run、dataset、checkpoint、sha256，必须由 test_all 或已冻结清单校验后调用。正式测试只读主 deploy 模型。路径不得从 rounded F1 推测。

```bash
#!/usr/bin/env bash
set -euo pipefail
source ~/miniforge3/etc/profile.d/conda.sh
conda activate tiercd
cd /home/yqwang/projects/TIER-CD
export CUDA_VISIBLE_DEVICES=${GPUS:-0}
run=${1:?frozen run}; ds=${2:?dataset}; ck=${3:?absolute checkpoint}; hash=${4:?sha256}
manifest=docs/experiments/v1_tier/Run1_freeze.json
# 校验 manifest membership（新增工具中实现 --check-entry）；拒绝探索 run。
python tools/build_v1_freeze.py --manifest "$manifest" --check-entry "$run" "$ds" "$ck" "$hash"
case "$ds" in LEVIR) canonical=LEVIR-CD-256;; WHU) canonical=WHU-CD-256;;
 SYSU) canonical=SYSU-CD-256;; CDD) canonical=CDD-CD-256;; *) exit 2;; esac
printf '%s  %s\n' "$hash" "$ck" | sha256sum -c -
out="/home/yqwang/outputs/TIER-CD/v1_tier/$run/$canonical/test_metrics.json"
if [[ -f "$out" ]]; then
  python tools/build_v1_freeze.py --manifest "$manifest" --check-test "$run" "$ds" "$out"
  exit 0
fi
python models/test.py --dataset "$ds" --version v1_tier --checkpoint "$ck" \
  --split test --eval-batch-size 8 --workers 4 --crop-size 256 --verify-deploy --output "$out"
python tools/build_v1_freeze.py --manifest "$manifest" --check-test "$run" "$ds" "$out"
```

### 6.7 `test_all.sh`

```bash
#!/usr/bin/env bash
set -euo pipefail
cd /home/yqwang/projects/TIER-CD
source ~/miniforge3/etc/profile.d/conda.sh
conda activate tiercd
export GPUS=${GPUS:-0}
python - <<'PY'
import json,subprocess
from pathlib import Path
p=Path('docs/experiments/v1_tier/Run1_freeze.json')
m=json.loads(p.read_text(encoding='utf-8'))
assert m['status']=='frozen' and m['protocol']=='strict'
s='train_scripts/v1_tier/Run1/test_one.sh'
for x in m['checkpoints']:
    subprocess.run(['bash',s,x['run'],x['dataset_key'],x['checkpoint'],x['checkpoint_sha256']],check=True)
PY
```

调用示例：

```bash
# 从服务器项目根目录执行，日志由训练程序自身落盘。
GPUS=0 PORT=29581 bash train_scripts/v1_tier/Run1/train_screen.sh
# 中断续训（不是新训练）：
GPUS=0 PORT=29581 RESUME=auto bash train_scripts/v1_tier/Run1/train_one.sh I SYSU 42
# 冻结后才执行：
GPUS=0 bash train_scripts/v1_tier/Run1/test_all.sh
```

## 7. 实验决策、日志与冻结

### 7.1 首轮假设及对照

| Arm | C1 | ICTPD | ECSR | 目的 |
|---|---|---|---|---|
| B | ✓ | off | off | 同代码同硬件新对照 |
| I | ✓ | full | off | 条件预测及干预解耦是否有效 |
| E | ✓ | off | full | 真实错误反事实修复能否迁移到主模型 |
| IE | ✓ | full | full | 两机制是否互补 |
| I_NOPRED | ✓ | no_pred | off | 去掉条件预测及惊异加权，保留干预和读出 |
| I_NOINTERV | ✓ | no_interv | off | 去掉干预监督与干预可靠性，保留条件预测 |
| E_WEIGHT | ✓ | off | weight | 直接结构错误加权监督是否已足够 |
| E_NOCF | ✓ | off | no_cf | 仅真实错误修复，去掉反事实 |

所有正式训练固定 C1 的 200 epoch、seed配对、AdamW、global batch16、单卡5090、BF16、strict、固定 argmax。首次首要目标 SYSU（真实场景变化/召回问题）；I 若主要改善伪变化、E 若主要改善细节，应分别在 LEVIR/WHU 上诊断。主实验只用 val 作决策，test 冻结后测。历史 test 已暴露于项目，不宣称全新独立盲测。

### 7.2 事前通过规则

- 首轮 SYSU seed42：相对 B 的 Best Val F1 至少 +0.5 pp 且 IoU 同向、后20轮均值不下降超过0.3 pp，才进入多种子；若 F1 未达0.5但有强结构诊断证据，标记机制候选而非涨点成功，允许一次预登记复验。单次随机 seed 不能证明稳定提升。
- I 的机制对照：I vs I_NOPRED、I_NOINTERV 必须有符合假设的预测性、干预稳定性、子空间贡献差异；主 Val F1 同向优于简化对照（可把 +0.2 pp 作为继续验证线，不当作显著性门槛）。如果 no_pred 已完全等效，优先否定条件预测价值。
- E 的机制对照：E vs E_WEIGHT、E_NOCF，至少有更强的结构修复/保留和主预测收益；教师在真实 P 上的修复率高于简化对照，且正确区损伤率不恶化。仅 hard-example weighting 有效时，ECSR 不成立。
- 联合 IE 相对 max(I,E) 不应明显退化，目标 Val F1 再增≥0.3 pp；报告交互量 `F1_IE - F1_I - F1_E + F1_B`，不把非加性自动称为协同。若干扰严重，先分别保留，不增结构修补。
- 多种子：SYSU 42/43/44 同种子配对，主模块平均增益≥0.5 pp、至少2/3正向；三种子只是稳定性证据。LEViR/WHU/CDD seed42 完成后记录六指标和 Macro，不要求所有数据集先达 SOTA；没有明显的跨集收益就如实报告。论文目标 F1（LEVIR92、SYSU84、WHU95、CDD97）为研究方向，不作为反复试 test 的理由。
- 效率：部署 2,894,018 params 和 1,062,109,184 fvcore FLOPs 应与 B 完全一致（统计工具版本/不支持 ops 一致）。实际训练参数包含 reference（冻结）与 heads，另报 trainable params、GPU peak memory、每 epoch wall time、总耗时；部署 FPS/latency 同卡、batch1、相同 precision、warmup 和同步计时。

失败优先诊断：I 的 bank usage/conditional KL 是否有效、干预是否过强、共性/变化两组是否坍缩；E 的真实结构错误覆盖、可靠 gate 是否几乎永不触发、teacher 是否误改正确区域。先看证据，再决定一次单变量后续 Run2，不在 Run1 无限制搜权重或训练轮数。

### 7.3 `tools/build_v1_freeze.py` / `tools/collect_metrics.py`

新 freeze 工具只读指定 run 的 config、summary、train_log、complexity，检查 strict/200 epochs/no limit、epoch0..199、best epoch/val F1、seed、dataset fingerprint、C1 flags、mode、world=1、实际 best 路径和文件 hash；只接收已人工确认的 arm 列表，不扫描 test 数字选模型。用 `--apply --arms B I E IE --manifest ...` 写 JSON（若阶段预算减少，应按明确登记的运行列表处理，不凭空补齐）。`--check-entry RUN DS CKPT HASH` 验证在清单且 hash/路径/协议一致；`--check-test RUN DS JSON` 验证 dataset、seed、epoch、checkpoint、threshold=.5、split=test、protocol=strict、num_images、total_pixels、部署校验、参数量/FLOPs；旧测试文件不一致报错不重跑覆盖。文件哈希、实际 commit、参考 bank hash、环境、选模依据写清单。输出 `status=frozen` 前不得运行正式 test。

保持 `tools/collect_metrics.py --version v1_tier` 可用；查验不会仅处理 v0_baseline 或把 val 当 test。版本、run、seed、protocol 必须区分；新增模块 flags 和部署/训练复杂度，诊断单独汇总，6指标仍来自全局混淆矩阵。对历史 Macro 算术错误只在新报告中修正并注明，不改历史 checkpoint。现有同步使用 `python tools/server_sync.py download outputs --source-abs /home/yqwang/outputs/TIER-CD`（Git Bash 路径转义按已有工具说明），然后 `python tools/collect_metrics.py --version v1_tier --dry-run`、正式汇总。

## 8. 实现顺序与验收（交给 DSH 的执行清单）

1. 备份并确认 C1 freeze，创建 v1_tier 分支/目录，不重写旧 baseline。先把 B 的 build/train/test 接口统一；固定 tensor + 固定 seed 检查旧 C1 checkpoint eval 输出逐元素一致。
2. 实现 `common.py`、bank 校准工具和 ICTPD，先做人工 tensor 单测：均匀预测的 KL、完美 q 的 KL≈0、全部255、全稳定/全变化、独立光度几何位置保持、reference 不更新、辅助 BN 不修改 running stats、p1/p2 两组都有预期梯度。bank 只读 train，测试无外部 bank 仍能 strict load。初始主路径与 B 在同 seed 权重相同。
3. 实现 ECSR，造人工 GT/P：漏小目标、挖孔、边界扩张、小岛、完整正确、无变化、全前景、ignore。断言 add⊆FN、remove⊆FP、两者互斥；反事实只编辑真实 S，teacher 不能读 GT-derived selector；可靠 gate 无像素时 KD=0；梯度只经 d1/d2 和主 KD 回流，P/teacher target 无梯度。检查 Add/Remove/Keep 操作逻辑和 correct damage 计算。
4. 接入 train CLI、engine、build/deploy、test 与日志。对 B/I/E/IE、各机制控制分别单卡前后向及短 train+val smoke；尝试双卡小样本验证无 unused-param / BN buffer version error（正式实验仍单卡）。`find_unused_parameters=False` 下零监督类别仍参与 graph。测试保存 best/last、完整续训、恢复时无外部 bank、部署删除全部 aux，部署 strict-load 与 logits 等价；`models/test.py --verify-deploy` 通过。复杂度统计 no None，eval 不运行辅助，参数 key 与 C1 一致。
5. 记录训练 peak memory/time；若超过5090容量，优先优化 reference no_grad、只取需要尺度、activation checkpoint（对所有 I arms 相同），不暗改 batch 或 C1 训练配方；必要时提交资源障碍再决定。避免为隐藏训练成本只报部署 FLOPs。
6. 按脚本只执行 B/I/E SYSU seed42，再读 val 及诊断决定是否跑机制对照、IE、多种子。未通过项不继续全数据集。所有结论先记录假设与结果，再提交代码和日志。
7. 最终 freeze，test 一次，形成 Run1 报告；后续 Run2 只针对失败证据做一个主变量改动，不覆盖 Run1。

### 交付文件

- 完整 `models/innovations/` 实现与上述主文件最小补丁。
- `tools/build_ictpd_bank.py`、`tools/diagnose_v1.py`、`tools/build_v1_freeze.py`，更新 smoke 和指标汇总。
- `train_scripts/v1_tier/Run1/` 七个服务器脚本（完整命令与退出条件）。
- `docs/experiments/v1_tier/Run1_设计与执行记录.md`、`Run1_freeze.json`（未冻结前不要伪造）、所有 config/summary/CSV/complexity、diagnostics_val.json、test_metrics.json（冻结后）。
- 更新 README：C1 路径、v1 训练/部署差异、精确运行方式。GitHub 不上传训练大权重；服务器只保留各 run best/last 和必要资产、权重 hash。

## 9. 参考文献与创新边界（已核验公开出处，待深入对照）

以下工作是机制参考而不是直接性能比较；仓库已保存相关文献索引。2026-12-14 通过公开论文页面核验标题与 venue/DOI（可获得者）。此轮没有完整逐行复核全部竞争论文正文和代码，不能据此宣称全球首创；正式写作前必须精读 FCdDNet、UAFDcd、SeCoR 与 Phoenix，逐项对照输入、监督、预测/干预、部署方式及训练目标，记录重合点。

- Ke et al., **Rethinking Multi-view Representation Learning via Distilled Disentangling**, CVPR 2024，DOI 10.1109/CVPR52733.2024.02528，[官方源码](https://github.com/Guanzhou-Ke/MRDD) / [arXiv](https://arxiv.org/abs/2403.10897)。借鉴共同信息的跨视图预测能力；ICTPD 用双时相条件原型分布、受控光度干预及真实变化标签，且部署不运行预测器。
- Liu et al., **Multimodal Disease Progression Modeling via Spatiotemporal Disentanglement and Multiscale Alignment**, NeurIPS 2025，[正式 proceedings](https://proceedings.neurips.cc/paper_files/paper/2025/hash/bfe27c959fda8112520479539c69360f-Abstract-Conference.html)。静态与动态信息分工的跨域启发，不声称该论文已验证本项目的光度干预。
- Bin Wang et al., **FCdDNet: Feature cross-domain decoupling network for remote sensing change detection**, Pattern Recognition 177 (2026), 113259，[DOI](https://doi.org/10.1016/j.patcog.2026.113259)。已明确其使用 shared/unique separator、原型对比、push-pull；故本项目不能以原型或特征分组本身为创新。需要证明条件预测方向、干预可靠性和部署图不变有独立贡献。
- **UAFDcd: Uncertainty-Aware Feature Decoupling Network for Remote Sensing Change Detection**, TGRS 2026，[IEEE](https://ieeexplore.ieee.org/abstract/document/11554085/)，DOI 10.1109/TGRS.2026.3701174（仓库索引记录；正式卷期作者待复核）。不确定性感知解耦直接竞争，不能以不确定性加权本身为创新。
- Jiang et al., **Gate to the Vessel: Residual Experts Restore What SAM Overlooks**, NeurIPS 2025，[正式 proceedings](https://proceedings.neurips.cc/paper_files/paper/2025/hash/97a0f7d7fc2c26732943860241af1c7a-Abstract-Conference.html)。启发结构不确定区域的局部修复；ECSR 的重点是实际二值 CD 错误、三操作、反事实部分修复及训练期蒸馏，而非部署额外专家。
- Kim & Hwang, **Learning from Adversity: Semantic-Aware Mask Refinement through Adversarial Perturbation (Phoenix)**, ECCV 2026（正式卷期/DOI待确认），[项目页](https://phoenix-eccv26.github.io/)、[arXiv 2607.29059](https://arxiv.org/abs/2607.29059)。其公开介绍使用 embedding attack 构造语义扰动并做 contrastive refinement；ECSR 不生成攻击式噪声，而从真实 FP/FN 出发对部分错误作受控修复。差异仍需正文/源码确认。
- **SeCoR: Evidence-Guided Selective Correction for Lightweight Remote Sensing Change Detection**, IEEE JSTARS 2026，[DOI](https://doi.org/10.1109/JSTARS.2026.3721954)（正式作者/卷期待确认）。同领域选择性纠错直接竞争；必须对照它是否已经做真实错误监督、局部反事实与训练期删除修复器，不能仅凭模块名字声称不同。

**最后说明**：本方案已依据最新冻结清单、实际 models/ 源码与现有服务器路径制定；没有访问服务器或执行新代码，没有新实验指标。具体设计、超参、版本名及收尾门槛为本次提出的研究决策。ICTPD 的固定参考 encoder 会增加训练开销，ECSR 的 oracle CF 仅是训练干预，两个模块都必须通过机制反证和部署一致性才能成为正式论文创新。
