# TIER-CD v1_tier / Run2：Run1 源码审计、失败原因与下一版完整实施方案

> 已归档 · 2026-12-16　实验结果见[Run2 设计与执行记录](../../experiments/v1_tier/Run2_设计与执行记录.md)。

- 日期：2026-12-15
- 仓库：[YuqiWang-code/TIER-CD](https://github.com/YuqiWang-code/TIER-CD)
- 审计快照：`12e6824f2c44af09ad940c52139c8daeaec06857`（main，提交信息 `docs(v1_tier): 记录阶段 A 结果与门判定；新增 summarize_v1_val`）。B/I/E 的实际训练 commit 为 `754857317be4e8b7bf44947952d0890e3006b398`。
- 执行对象：本地 DSH / 代码代理。本文件是实施任务书，不是已经完成的 Run2 实验报告。
- 新脚本目录：`train_scripts/v1_tier/Run2/`。不另立 v2，不覆盖 `v0_baseline`、`v1_tier/Run1` 或旧权重。

## 0. 结论与执行要求

**Run1 两个创新点均未达到预注册通过线，暂不运行 IE，不进入跨数据集训练，不做 test。下一轮不应只把两个模块权重从 0.10 改成 0.05，也不应直接删除其中一个点。现有实现存在可定位的机制缺陷，先修正机制，再验证是否真的有科研价值。**

- ICTPD：保留跨时相条件预测与干预，但从「强制半通道预测 + 全区域不变性 + 弱重加权」改为「同帧误差校准的跨时相不可预测性 + 可靠证据定向约束」。不把绝对预测误差当变化，也不强迫所有区域外观不变。
- ECSR：保留当前主模型产生的真实错误与反事实修复，但从「高召回低精度的修复教师 + 软蒸馏」改为「代价敏感、允许拒绝的修复筛选器 + 仅可信修复监督」，反事实必须同时更新概率和硬掩码；教师与主模型梯度分离。
- 共同策略：主模型、基本数据增强、CE+2×Lovász-Hinge、200 epoch cosine、单卡 batch16 不变；创新梯度在后期退出，避免持续拟合训练集的辅助目标。旧机制同日程对照必须保留，不能把日程变化算成结构创新。
- 预期部署：严格保持 C1 的 2,894,018 参数及 fvcore 1,062,109,184 统计值；实际需验证，不能只用理论值。不要换骨干、加频域、外部大模型或推理时修复网络。

执行代理先读本次快照的模型、训练入口、工具、Run1 执行记录及 B/I/E 真实日志；先完成诊断与单测，再运行首轮矩阵。下文参数为 Run2 预注册初值，未经服务器实测。任何失败均记录，不为涨点偷偷调整 test、换随机种子或更改 C1。

## 1. Run1 实验事实（直接从 config.json / train_log.csv 计算）

三臂均 SYSU-CD-256、train 12000 / val 4000 / test 4000，strict、seed42、单 RTX 5090、batch16、BF16、200 epoch、每轮750步，C1 `diff_mean + basic + hinge`。创新 start=5、ramp=5、weight=.10。日志均200行，未见正式 test JSON；无 IE 或机制消融正式结果。

| 实验 | Best Val F1 (%) | Best epoch (0-based) | Best Recall | Best Precision | Last F1 | Tail20 F1 mean | ΔBest vs B (pp) | ΔTail20 vs B (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B | 81.4134 | 9 | 80.0049 | 82.8725 | 79.5702 | 80.11819 | — | — |
| I | 81.7289 | 12 | 79.6201 | 83.9523 | 78.5437 | 79.42896 | +0.3155 | -0.68923 |
| E | 81.5457 | 24 | 80.2251 | 82.9104 | 79.5351 | 79.88510 | +0.1323 | -0.23309 |

Best→tail20 回落：B 1.29521 pp、I 2.29994 pp、E 1.66060 pp。注意原 Run1 §4.1 写的是「最后20轮平均F1相对B跌幅≤0.3pp」，按 tail20 直接差，E 的 -0.23309 pp 实际通过该稳定性子项；执行记录却使用 best→tail 回落差（E +0.36539 pp）判定其稳定性失败。两种定义不同。E 仍因 Best +0.1323<+0.5 失败，结论不变。Run2 同时报告两者，分别定义，避免混用。

| epoch | B F1 (%) | I F1 (%) | E F1 (%) |
|---:|---:|---:|---:|
| 0 | 72.3729 | 72.2584 | 72.3047 |
| 4 | 79.0540 | 77.1489 | 78.3892 |
| 9 | 81.4134 | 79.7915 | 81.1940 |
| 12 | 80.5354 | 81.7289 | 80.9513 |
| 24 | 81.1282 | 81.6343 | 81.5457 |
| 49 | 79.9504 | 79.7007 | 79.7795 |
| 99 | 80.4275 | 79.7218 | 80.0334 |
| 149 | 80.1521 | 79.9754 | 80.2228 |
| 199 | 79.5702 | 78.5437 | 79.5351 |

三个臂后期 Recall 均低于最佳点，I 最后一轮 Recall 71.4554%，B 为73.0260%，I 不是通过提升召回获益。不能从单种子断言 I/E 必然无效或过拟合根因唯一，但足以确认本轮未通过。

### 1.1 训练额外负担

| 模型 | 全部训练图参数（包括冻结参考编码器） | 部署参数 | 部署 FLOPs |
|---|---:|---:|---:|
| B | 2.894018M | 2.894018M | 1.062109184G |
| I | 5.124516M | 2.894018M | 1.062109184G |
| E | 2.899805M | 2.894018M | 1.062109184G |

I 额外 2.230498M 主要为冻结 MobileNetV2 参考网络，并不等于全部可训练参数。当前 `train_params_m` 实际统计全部参数。Run2 分列 `train_graph_params`、`trainable_params`、`frozen_params`、`deploy_params`，记录峰值显存、每 epoch 秒数、实际训练总时间；不能声称辅助训练免费。

### 1.2 baseline 的口径

冻结 C1 的 SYSU seed42 历史 T1 为双卡2×8，Run1 B 为单卡16，不能把 81.8636→81.4134 的差直接归为代码回归；Run1 日志认为并行度是差异来源，尚未做严格逐步重放。Run2 继续使用单卡16，不改历史 baseline，比较 Run2 同版本 B。三臂在辅助 ramp=0 的 epoch0–4 已经不完全一致：I epoch4 比 B 低1.9051 pp。这是一个真实的公平性风险，不应仅凭随机种子和初始权重相同就声称完全配对。详见第5节。

## 2. models/ 逐文件审计：问题、证据、严重性

| 文件/函数 | 当前问题 | 结论与优先级 |
|---|---|---|
| `innovations/ictpd.py::PredictScale.forward` | e 只在 stable cells 优化，未校准参考原型不可预测性；s、reliability detach 后仅以1～1.5倍权重进入 change BCE | P0 机制弱：不可预测性不是主模型的直接变化证据 |
| 同上 `wp/wn` | `wmean` 分别用各类权重和归一化；若 s/reliability 近似常数，重权几乎抵消 | P0，不能把加权描述为明显改变类别先验 |
| 同上 `inv` | 所有有效区域、两半特征全部做外观一致性；弱独立扰动可能含有真实可辨别信息，固定半通道分配限制表示 | P0 假设；并未证明 common/change 真正解耦 |
| `model.py::forward` + `freeze_bn_stats` | clean 使用 train BN，干预分支使用 eval BN；两分支差异混入 BN 统计模式差异 | P0，干预量不纯；必须同一 BN 模式比较 |
| `ictpd.py::balanced_bce` | 所有分数只用于另一个辅助 read head，未要求部署 TFM/head 使用该证据 | P0；主梯度虽能到 encoder/proj，但不存在使用保证 |
| `ictpd.py::ICTPD._prototype_targets` + `model.py` | 两次完整参考编码、两次完整干预编码，实际只用 stride8/16；no_interv/no_pred 仍做大量无效运算 | P1 训练成本，消融不够纯 |
| `ecsr.py::balanced_action` | Keep/Add/Remove 每类等权；正确区域远多于结构错误，导致错误操作代价过低，且 Keep 未分正确前景/背景 | P0，有日志支持高损害 |
| `ecsr.py::real_structure` | add/rem 是形态学启发式子集，并非完整连通域拓扑；opening/closing 对边缘与细长物体敏感 | P1，不能直接声称精确识别“小目标/孔洞/拓扑” |
| `ecsr.py::repair` | 在64×64 d1 上预测 action，双线性到256；不保证亚4像素边界修复，且 d1/d2 live 梯度让错误教师反向塑造主特征 | P0/P1；教师高损害时可能污染主模型，待隔离验证 |
| `ecsr.py::cf_edit/forward` | P_cf 修改后仍传原始 p；同一位置概率与硬预测矛盾，教师可利用非真实反事实输入；`cf` 在 add/rem/correct 上均匀平均，正确像素主导 | P0 确定缺陷 |
| `ecsr.py::balanced_error_bce` | 可靠集合很小时仍各类独立平均到满额；GT 事后筛选导致 unreliable 的错误不参与，却没有惩罚教师接受了多少正确区域 | P0；KD loss 看似稳定不等于教师可靠 |
| `engine.py::train_one_epoch` | ramp=0 仍执行辅助 forward/backward，辅助参数可能有零张量梯度并受 AdamW decay；统一 clip 把辅助梯度计入主模型预算；辅助损失晚期相对 main 越来越重 | P0 公平性/梯度预算 |
| `engine.py::make_generator` 调用 | seed 算式 step*101、salt=101/203、rank*17，未明确域隔离且可存在跨组合碰撞；仅单卡已运行 | P2；改为显式 hash 种子，避免争用全局 RNG |
| `innovations/common.py::InnovationStats` | fixed/damage rate 记录的是 batch 比率均值，不是全 epoch 全局比率；没有 val 机制诊断同步产物 | P1；计数全局重算，现阶段不推断多卡统计 |
| `train.py::load_ictpd_bank` | fresh 只检查 dataset，resume 只有传入非空 SHA 才检查；Run1 config 中 `ictpd_bank_sha=""`，脚本也不传 SHA | P0 复现缺口，bank 被换可不被拒绝 |
| `train.py::core_config` / resume | 只检查部分模式、seed、协议，未检查创新权重、日程、bank、LR、world_size 等；先写 config 后检查 checkpoint | P0 可能覆盖真实配置；auto 无 last 时回退 fresh |
| `train.py::validate_v1` | C1 校验未包含优化器相关完整参数、world_size、eval_every、AMP 等；仅依赖脚本约束 | P1，Run2 正式入口强制锁定 |
| `train.py` / `complexity.py` | `train_params` 含冻结参数；构建 deploy model 本身在 RNG fork 之外；只校验参数/FLOPs 并不足以证明图/输出等价 | P1；完善统计与一致性测试 |
| `build.py` / `test.py` | 训练/部署分离的框架合理，应保留；需扩展 Run2 mode、实际以 deploy 模型正式评估，并记录 model version/checkpoint hash | P1 |

已经做对的地方：主路径未改变，辅助前缀能剥离；固定 train-only 原型 bank，使用独立随机数发生器；strict val 选模、DDP eval 无重复；原版 Run1 未通过门就停下，没有错误地继续 IE 或 test。Run2 不推翻这些基础设施。

## 3. ICTPD：为什么初版无明显收益，Run2 如何重构

### 3.1 日志证据与边界

| epoch | pred | common | change | inv | surprise | reliability |
|---:|---:|---:|---:|---:|---:|---:|
| 5 | .808656 | .436952 | .592793 | .067352 | .552741 | .952210 |
| 12 | .688490 | .379473 | .449456 | .079298 | .502231 | .956076 |
| 49 | .665909 | .261399 | .367972 | .073841 | .491583 | .959872 |
| 199 | .656834 | .138770 | .337737 | .074793 | .486889 | .958570 |

common 继续下降、预测误差趋于平台，而 Val F1 恶化。可靠性长期约0.95～0.96，不能直接说它失去区分度（需要分组分布），但说明平均干预响应非常弱。bank 的聚类计数并不均匀坍缩（bank2/bank3 的16个簇均有样本），不能据此推断实际训练投影未坍缩。未发现同步的 `diagnostics_val.json`；尚未看到 stable/changed surprise 的 AUROC、真实特征干预响应或预测器对主模型的因果证据，因此不能断言这些机制已经生效或完全无效。

后期加权创新项 0.1×.643183=.0643183，占 main=.269465 的约23.9%；best epoch 12 仅约7.1%。这是损失数值比，不是梯度比，但说明固定权重随训练下降而相对变重，值得做梯度测量。

### 3.2 Run2 核心假设：相对条件惊异度，而不是绝对不可预测性

保留现有 Stage2/Stage3（投影96/160通道，32×32/16×16）、原型 bank k16、参考编码器。第一版 Run2 仍用等分 common/change，避免把通道配比也变成新变量。不再强制完整投影半通道全部同向一致；约束仅施加到可信单元。名称 ICTPD 保持，但 Run2 实验 mode 使用 `v2_full`。

设投影特征 p_t=[c_t,z_t]，固定参考编码器从原始图像生成 q_t（概率分布）。共享预测器 h(c_t) 输出 K 类 logits。预测器首先学会预测同帧语义（所有充分有效单元），并在确定未变单元上学跨帧预测。避免要求变化区的 c_t 预测真实变化之后的语义。

- stable：前景覆盖 y≤0.05，valid≥0.99。
- changed：y≥0.5，valid≥0.99。混合/边界格不用于强语义证据；仍由 C1 main loss 监督，小目标不能被当作背景。
- `self_err = 0.5*(KL(q1||h(c1))+KL(q2||h(c2)))`。
- `cross_err = 0.5*(KL(q2||h(c1))+KL(q1||h(c2)))`。
- `excess = cross_err - self_err`（保留有符号诊断值；用于正证据时才截为非负）。这样可扣除原型本身难预测造成的误差，但仍非严格因果量；需实际验证。
- 在同一 eval BN 模式下对 clean 与干预的投影特征计算 excess_clean、excess_aug。可靠性 `r = exp(-abs(excess_aug-excess_clean)/tau)`，tau=.5 初始值；要求同帧误差不太大 (`self_err≤1.0`)、`excess_clean` 与 `excess_aug` 同号或接近0（阈值≤.1）。可靠性高并不自动代表变化；必须再检查 label 与 excess 方向一致。
- stable 可信证据：两视图 |excess|≤.1；changed 可信证据：两视图 excess≥.2；两者均需 r≥.7、self_err≤1.0（clean/aug）。阈值为预注册初值，不在 test 调整。记录覆盖率；若连续5轮 changed 覆盖低于1%，停止该机制并分析，不能把零损失当成功。

关键差别：预测器自身只负责估计可预测性，不靠变化区域的强制高 surprise 分类损失制造“完美分离”。使用 stop-gradient 的证据 gate 约束实际送入 TFM 的通道，并将可靠证据通过主 logits 的原生尺度池化读出直接影响部署预测。不能只训练可被删除的 read head。

### 3.3 Run2 损失定义与梯度

在 `models/innovations/ictpd_v2.py` 新增独立实现，复用原 `prototype_q`、`kl_map`、`cell_targets`、`photometric`、`PredictScale.predict` 的轻量预测器结构，保留旧 ictpd.py 不变。新类 `ICTPDV2` 继承 ICTPD 的 bank/reference 初始化及目标生成方法，替换 `scales` 为两尺度新 head；若需避免额外构造，直接复用父类初始化后替换即可，不改变已加载 checkpoint 的 old mode 类型。

主路径 clean p1/p2 使用原 train BN，预测器 h 输入这两组 clean common（梯度流入 proj/encoder），损失：

`L_pred = 0.5*mean_valid(self_err) + 0.5*mean_stable(cross_err)`。

同模式校准：用冻结 BN 的 encoder/proj 计算 clean_eval 与 aug_eval（只到 stage3，clean_eval stop-gradient，aug_eval 可梯度）；h 在两个 eval-mode 特征上计算误差；用于 gate 的值全部 detach。不用 train-mode 的误差与 eval-mode 的误差直接相减。

令归一化差异 `d_c=cosdist(c1,c2)`、`d_z=cosdist(z1,z2)`，以真实 GT 和可靠证据选择区域；约束真实主路径通道：

- `L_common = mean_reliable_stable(d_c)`（仅可信 stable，不强迫变化区 c 同质）。
- `L_rank = mean_reliable_stable(relu(d_z-d_c-0.1)) + mean_reliable_changed(relu(0.2+d_c-d_z))`，要求变化区 z 比 c 有更大差异，同时稳定区不允许 z 无端放大差异。不是把所有变化单元当 hard negative。
- `L_inv = mean_reliable_stable(0.5*(cosdist(c_aug1,c_eval1)+cosdist(c_aug2,c_eval2)))`。clean_eval 特征 detach，变化通道不再做全图硬一致性。no_interv 使用 clean_eval 证据，L_inv=0，不跑 aug。可在下一轮单独验证 changed-z 的温和不变性，本轮不加。
- `L_main_evidence`：将真实 main 的 logit margin 池化到每一尺度，对可靠 stable/changed 格分别做 `softplus(m)`/`softplus(-m)`；权重为 r，分母使用对应 stable/changed 总数而不是通过 gate 的数量，避免少量可信格产生满额梯度。可靠 changed 的目标用 y≥.5 的正类读出，混合格不参与。不是额外预测头；梯度直接到 decoder/head/TFM/encoder。

`L_I2 = 0.35 L_pred + 0.15 L_common + 0.25 L_rank + 0.10 L_inv + 0.50 L_main_evidence`。两尺度均值，所有计算 FP32，外部 weight=.05（小于 Run1 .10），5→9 warm ramp，30→60 衰减归零，详见第5节。权重与日程的共同控制另列，避免把降权误认为机制有效。若干预评估过慢，可先在 smoke 测单尺度，但正式 I2 仍用两尺度，不偷偷改。

下面为核心实现片段（接口明确，需结合现有类完成接线，不是已运行的新模型）：

```python
# models/innovations/ictpd_v2.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from .common import cell_targets, wmean
from .ictpd import ICTPD, PredictScale, kl_map, cosdist


def pair_errors(predict, c1, c2, q1, q2):
    l1, l2 = predict(c1.float()), predict(c2.float())
    se = .5 * (kl_map(l1, q1) + kl_map(l2, q2))
    ce = .5 * (kl_map(l1, q2) + kl_map(l2, q1))
    return se, ce, ce-se


def covered_mean(loss, gate, base, reliability=None):
    w = gate.float()
    if reliability is not None:
        w = w * reliability.detach().float()
    return (loss.float() * w).sum() / base.float().sum().clamp_min(1.)


def evidence_gates(se, excess, se_aug, excess_aug, stable, changed, mode):
    with torch.no_grad():
        if mode == 'v2_no_pred':
            # GT-only control: no prototype-based selection; matched coverage control separately.
            return stable, changed, torch.ones_like(excess)
        if mode == 'v2_no_interv':
            se_aug, excess_aug = se, excess
        r = torch.exp(-(excess_aug - excess).abs() / .5)
        good = (r >= .7) & (se <= 1.) & (se_aug <= 1.)
        gs = stable & good & (excess.abs() <= .1) & (excess_aug.abs() <= .1)
        gc = changed & good & (excess >= .2) & (excess_aug >= .2)
    return gs, gc, r


class PredictScaleV2(nn.Module):
    def __init__(self, channels, k=16):
        super().__init__()
        c = channels // 2
        self.predict = nn.Sequential(
            nn.Conv2d(c,c,3,padding=1,groups=c), nn.Conv2d(c,32,1),
            nn.GELU(), nn.Conv2d(32,k,1))

    def forward(self, p1, p2, ev1, ev2, g1, g2, q1, q2, mask, main, mode):
        c1,z1 = p1.float().chunk(2,1); c2,z2 = p2.float().chunk(2,1)
        e1,_ = ev1.float().detach().chunk(2,1); e2,_ = ev2.float().detach().chunk(2,1)
        a1,_ = g1.float().chunk(2,1); a2,_ = g2.float().chunk(2,1)
        y,v = cell_targets(mask,p1.shape[-2:])
        valid = v >= .99
        stable = valid & (y <= .05); changed = valid & (y >= .5)
        if mode == 'v2_no_pred':
            # Predictor is not needed, and no reference encoder/bank is constructed in final implementation.
            zero = torch.zeros_like(y)
            pred = c1.sum()*0.
            se0=ea0=se1=ea1=zero
        else:
            se,ce,_ = pair_errors(self.predict,c1,c2,q1,q2)
            pred = .5*wmean(se,valid.float())+.5*wmean(ce,stable.float())
            with torch.no_grad():
                se0,_,ea0=pair_errors(self.predict,e1,e2,q1,q2)
                se1,_,ea1=pair_errors(self.predict,a1.detach(),a2.detach(),q1,q2)
        gs,gc,r=evidence_gates(se0,ea0,se1,ea1,stable,changed,mode)
        dc,dz=cosdist(c1,c2),cosdist(z1,z2)
        cm=covered_mean(dc,gs,stable,r)
        rank=covered_mean(F.relu(dz-dc-.1),gs,stable,r)+covered_mean(F.relu(.2+dc-dz),gc,changed,r)
        inv=covered_mean(.5*(cosdist(a1,e1)+cosdist(a2,e2)),gs,stable,r)
        if mode=='v2_no_interv': inv=inv*0.
        margin=main[:,1:2].float()-main[:,0:1].float()
        m=F.adaptive_avg_pool2d(margin,p1.shape[-2:])
        evidence=.5*(covered_mean(F.softplus(m),gs,stable,r)+covered_mean(F.softplus(-m),gc,changed,r))
        loss=.35*pred+.15*cm+.25*rank+.10*inv+.50*evidence
        stats={'i2_pred':pred.detach(),'i2_common':cm.detach(),'i2_rank':rank.detach(),
               'i2_inv':inv.detach(),'i2_evidence':evidence.detach(),
               'i2_stable_n':stable.sum(),'i2_changed_n':changed.sum(),
               'i2_gs_n':gs.sum(),'i2_gc_n':gc.sum(),
               'i2_excess_stable_sum':(ea0*stable).sum(),
               'i2_excess_changed_sum':(ea0*changed).sum()}
        return loss,stats
```

实现说明：`v2_no_pred` 必须不构造、不计算 predictor/ref/bank（上段 class 为共用计算示意，构造时传 mode 并条件创建 `self.predict`）；仍需 clean_eval/aug_eval 做一致性对照。为避免 GT-only 全覆盖造成 loss 大小不等，另做 `v2_match`：从 stable/changed 真值格随机抽取与 full gate 相同的每类数量，保持同分母和 r 权重的经验分布（以固定随机种子随机置换权重），其余损失与 full 相同，预测器仍训练但 gate 不使用其语义位置。这样可隔离“证据位置”收益。`v2_no_pred` 是额外监督对照，`v2_match` 是更严格的选择机制对照；前者不是等覆盖的消融。no_interv 不生成干预、令 g=ev，`L_inv=0`，记录实际计算成本。所有 mode 的部署图完全一致。

注意 `wmean` 对空集合输出0；前景/背景各类计数要单独统计。predictor 概率分布在 no_grad gate 中只计算一次缓存（不要重复计算不必要分支）。预测目标 q 来自同一固定 train-only bank，q1/q2 对干预仍用 clean 参考目标，不把增强当作变化标签。

### 3.4 验证 ICTPD 是否真的有效

- 全量 val：逐尺度记录 raw cross/self/excess 的 stable/changed 分布、AUROC（直方图或精确累积）、prototype entropy/usage、gate coverage、gate 按真实标签的交叉表；必须额外报告“不使用标签过滤”的 raw evidence AUC，不能在 GT gate 后自证有效。
- 独立光度强度 0、0.5、1.0：同 BN 模式，使用同一随机方向按强度插值；比较 stable 的 excess 假阳性率、changed 的 evidence 召回、主预测 FP/FN 变化。可预测性和外观稳定性要共同解释。
- 对部署 C1 图进行 feature ablation 诊断：在固定 val 样本只将 stage2/3 的 z 差异置零、保持均值与 c 差异不变，另做 c 差异置零；重新走 TFM/decoder。比较主 logits 变化与 F1/Recall。不是将输入图像改为错误标签；这是模型内部干预而非因果真值。B 也按相同半通道划分测，防止随机通道效应被包装成解耦。
- 初始机制门：changed raw excess AUROC≥.60、changed gate coverage≥1%（每尺度累计，连续5轮低于门则预警并停止扩展）；full 优于 matched gate 和 no_interv，才声称原型预测与干预贡献。若预测器不具区分力，停止继续堆预测器，不再靠标签选择“制造”证据。

## 4. ECSR：真实错误修复失去选择性，Run2 纠正教师设计

### 4.1 用训练计数重算，而非看 batch 平均

E 的 epoch24（best Val）真实结构错误候选 Add=4,797,608，Remove=5,845,084，正确像素=767,070,965；教师修复 10,305,069，损害 67,332,296。由此：

- 候选结构错误修复率约96.83%；正确像素损害率约8.78%。
- 损害像素是修复像素约6.53倍，净变化约 -57,027,227 像素。
- 接受候选（reliable_add + reliable_remove）9,730,017 / 10,642,692，约91.43%；该比例不是操作精度，因为统计只在真实结构错误子集内。
- epoch199 修复4,290,445，损害30,131,921，正确像素781,910,885；损害率约3.85%，损害仍是修复的约7.02倍。教师越来越熟悉训练错误，却仍不是有效的选择性修复器。

上述计数为训练 epoch 中模型不断更新时的在线统计，不是固定 checkpoint 全量 val 结果；不能用它直接宣称 test 下降来自教师，但高损害是真实的。E 最后一轮有效辅助损失=.1103131，main=.234561，比值约47.0%；epoch24 约13.5%。损失数值不等于梯度，需测 norm。

### 4.2 E2：代价敏感、可拒绝、反事实一致的错误筛选器

保留 `real_structure` 作为可复现的结构候选定义，修正边缘标注/评估，不能将形态学筛选等价为精确拓扑。先不引入连通域 CPU 循环或新依赖；用 256 mask 计算候选，继续用 d1/d2 轻量教师。保留部署零额外计算。新增 `models/innovations/ecsr_v2.py`，`ECSRV2` 继承 Run1 `ECSR` 的 `repair` 网络结构，重写训练 loss/选择机制。

**关键变化一：分离梯度。** `repair(d1.detach(),d2.detach(),p.detach(),P)`。教师单独优化，不让 action/CF loss 直接修改主模型的 encoder/decoder。主模型只接受通过验证的真实错误修复信号。E2 teacher 训练 loss 与 main 创新 loss 分开；teacher 可在 e5～9 学习而不修改主模型，主损失 e10 才开始 E2 修复。不要让 teacher grad 参与主模型 clip。

**关键变化二：学习拒绝而非追求 Add/Remove recall。** Keep 分 correct-FG、correct-BG；每组均值，另对每组最高损失20%的正确像素做 hard keep，拒绝无依据操作。初值权重 `2*keep_mean + 1*keep_hard + 0.5*(add_mean+rem_mean)`（present 类缺失不除以虚假计数）。非结构 FP/FN 仍不作为 Keep 真值，保持 ignore，主 CE/Lovász 负责。Keep 不能只看总体正确率，因为全背景会掩盖前景误伤。所有合法 action 操作由 P 决定：P=0 只能 Add，P=1 只能 Remove。

**关键变化三：反事实必须物理一致。** 只在真实错误的 16×16 块子集修正，`p_cf = where(edited, 1-p, p)`，`P_cf=p_cf>0.5`；对 p==0.5 的 Add 显式设 0.5001，保证 P_cf 与 Y 一致；未编辑像素严格不变。teacher 两次都读 d1/d2（同一原图特征），只改变预测状态。编辑后正确像素目标 Keep；剩余候选仍是 Add/Remove。CF 损失仅在 edited 上计算 Keep CE，并在未编辑候选上做原 action 监督，额外对未编辑、离编辑区域至少8px的邻近结构候选做弱 consistency（可先省略后一项，不在全图 correct 上做均匀 L1）。反事实分支的监督来自 train GT，仅用于模拟训练状态；推理没有 GT，也没有 teacher。

**关键变化四：真正的接受条件。** q=softmax(action logits)。Add 接受 `P=0 & q_add≥.90 & q_add-q_keep≥.30 & q_add>q_remove`；Remove 对称。该 gate 不读取标签；诊断时先对全图 gate 计算 TP_repair/FP_damage/非结构修复，之后才用 GT 选择允许进入学生 loss 的真实结构错误。教师高 recall 不再被当作可靠性。学生只对 `accepted_add & add` 或 `accepted_rem & rem` 施加真实标签 BCE，分母是各方向全部结构候选数（不按接受数归一化）；用 q 操作置信度 detach 作权重。这样 sparse gate 不会产生满额梯度。严格讲这是“反事实训练的选择性错误监督”，不是普通软标签 KD；如果效果只等同于 matched error BCE，就不能宣传为纠错蒸馏创新。

### 4.3 E2 核心代码片段

```python
# models/innovations/ecsr_v2.py
import torch
import torch.nn.functional as F
from .ecsr import ECSR, real_structure, action_targets, cf_edit, dilate
from .common import wmean


def group_mean(x, masks):
    total=x.sum()*0.; n=0
    for m in masks:
        if m.any():
            total=total+wmean(x,m.float()); n+=1
    return total/max(n,1)


def hard_keep(x, masks):
    total=x.sum()*0.; n=0
    # each image, each true-correct class; avoid top-k over the whole batch.
    for i in range(x.shape[0]):
        for m in masks:
            vals=x[i][m[i]]
            if vals.numel():
                k=max(1,int(.2*vals.numel()))
                total=total+vals.topk(k).values.mean(); n+=1
    return total/max(n,1)


def teacher_cost(logits, add, rem, correct, P):
    lp=-F.log_softmax(logits.float(),1)
    keep=[correct & P, correct & ~P]
    k=group_mean(lp[:,0:1],keep)
    h=hard_keep(lp[:,0:1],keep)
    a=wmean(lp[:,1:2],add.float()); r=wmean(lp[:,2:3],rem.float())
    return 2*k+h+.5*(a+r)


def coherent_cf(p,P,Y,add,rem,generator):
    p_cf_hard,edited=cf_edit(P,Y,add,rem,generator)
    p_cf=torch.where(edited,1-p,p)
    p_cf=torch.where(edited & Y,p_cf.clamp_min(.5001),p_cf)
    p_cf=torch.where(edited & ~Y,p_cf.clamp_max(.5),p_cf)
    assert torch.equal(p_cf>.5,p_cf_hard)
    return p_cf,p_cf_hard,edited


def accepted_actions(q,P):
    keep,add,rem=q.split(1,dim=1)
    ga=(~P)&(add>=.90)&(add-keep>=.30)&(add>rem)
    gr=P&(rem>=.90)&(rem-keep>=.30)&(rem>add)
    return ga,gr


def sparse_student_loss(margin,add,rem,ga,gr,q):
    pa=ga&add; pr=gr&rem
    a=(F.softplus(-margin)*pa.float()*q[:,1:2]).sum()/add.sum().clamp_min(1)
    r=(F.softplus(margin)*pr.float()*q[:,2:3]).sum()/rem.sum().clamp_min(1)
    present=(add.any().float()+rem.any().float()).clamp_min(1)
    return (a+r)/present


class ECSRV2(ECSR):
    def forward(self,d1,d2,main,mask,generator=None,mode='v2_full'):
        margin=main[:,1:2].float()-main[:,0:1].float()
        p=margin.detach().sigmoid()
        P,Y,V,fn,fp,add,rem,correct=real_structure(p,mask)
        # Do not backpropagate teacher training into C1.
        logits=self.repair(d1.detach(),d2.detach(),p,P)
        teacher=teacher_cost(logits,add,rem,correct,P)
        cf=teacher.new_zeros(())
        if mode!='v2_no_cf':
            p_cf,P_cf,edited=coherent_cf(p,P,Y,add,rem,generator)
            logits_cf=self.repair(d1.detach(),d2.detach(),p_cf,P_cf)
            cf=teacher_cost(logits_cf,add&~edited,rem&~edited,correct|edited,P_cf)
            keep_edit=wmean(-F.log_softmax(logits_cf.float(),1)[:,0:1],edited.float())
            teacher=.5*(teacher+cf)+.5*keep_edit
        q=logits.detach().float().softmax(1)
        ga,gr=accepted_actions(q,P)
        student=sparse_student_loss(margin,add,rem,ga,gr,q)
        with torch.no_grad():
            accepted=(ga|gr)&V
            fixed=accepted&((ga&Y)|(gr&~Y))
            damaged=accepted&correct
            stats={'e2_teacher':teacher.detach(),'e2_cf':cf.detach(),'e2_student':student.detach(),
                   'e2_add_n':add.sum(),'e2_remove_n':rem.sum(),
                   'e2_acc_add_n':(ga&V).sum(),'e2_acc_remove_n':(gr&V).sum(),
                   'e2_struct_fixed_n':((ga&add)|(gr&rem)).sum(),
                   'e2_fixed_n':fixed.sum(),'e2_damage_n':damaged.sum(),
                   'e2_correct_n':correct.sum(),'e2_correct_fg_n':(correct&P).sum(),
                   'e2_correct_bg_n':(correct&~P).sum(),
                   'e2_damage_fg_n':(damaged&P).sum(),'e2_damage_bg_n':(damaged&~P).sum()}
        return student,teacher,stats
```

片段的 `hard_keep` 可能增加 GPU 同步与 topk 开销，先实测；可改为每张图在 d1 原生网格中选困难 Keep、再对原像素汇总，但不得混入本轮未声明的结构变量。`torch.no_grad` 内计数统计不参与反向。训练时 `coherent_cf` 的 assert 可放进单测以减少同步，正式代码保持数学一致。

`v2_no_cf`：同 teacher cost、gate、student loss，移除 CF；不偷改教师损失整体权重。`v2_weight`：同真实结构候选、不构造 teacher，使用 `sparse_student_loss` 的全候选 gate、q=1，并将整体系数固定到训练计划；这是纯错误加权上限对照，但覆盖不等。`v2_match`：构造、训练与 full 同样的 teacher，使用其每图每类通过 GT 核实的接受数 k，在同图同类全部结构错误中用独立 generator 随机抽 k，随机重排对应 q 权重，再训练学生；这样控制 teacher 训练成本与错误监督数量，只移除选择位置的含义。若 full 不优于此组，不能声称“精确选择”的创新收益。

### 4.4 机制验收

在固定 val best/last 上离线跑 teacher（不参与正式部署指标），按 full gate 不看 GT 先接受，再算：

`accepted_precision=fixed/(fixed+damaged)`，`net_gain=fixed-damaged`，`structural_coverage=struct_fixed/(add_n+rem_n)`，`damage_fg/bg=damage_fg/bg/correct_fg/bg`。分别报告 Add/Remove、正确 FG/BG、边界带/内部、非结构修复、候选覆盖。空分母记 null，而非0%或100%。

首轮机制门（工程筛选阈值）：val accepted precision≥.90、net_gain>0、正确 FG/BG damage 均≤0.5%、结构覆盖≥5%，并且主模型 F1 通过第7节。阈值固定，不根据 test 或反复 val 调门；如果 gate 全拒绝，不能凭 damage=0 称成功。CF 的专门证据：edited 区操作变成 Keep 的比例、未编辑结构候选的一致性、P_cf/p_cf 一致性；与 no_cf 对照。如果 teacher 在 val 仍大量误伤，停止 E2，不去调低 threshold 追 coverage。

## 5. 公共训练机制与 models/ 修改实施清单

### 5.1 模型构建：版本兼容，不覆盖 Run1

| 文件 | 必须修改 | 保持不变 |
|---|---|---|
| `models/innovations/ictpd_v2.py` | 新增 `PredictScaleV2`、`ICTPDV2`、`v2_full/v2_no_pred/v2_no_interv/v2_match` 分支；可复用原 reference/bank 初始化 | Run1 `ictpd.py` |
| `models/innovations/ecsr_v2.py` | 新增 `ECSRV2`、代价敏感 teacher、coherent CF、接受 gate、`v2_full/v2_no_cf/v2_weight/v2_match` | Run1 `ecsr.py` |
| `models/innovations/common.py` | 增加独立随机流、全局计数汇总及 Run2 日程函数；保留旧接口 | cell_targets、wmean、原模式 |
| `models/innovations/__init__.py` | 导出新类 | 旧导出 |
| `models/backbones/mobilenetv2.py` | 可新增 `forward_until(x, stage=3)`，只执行 `TAPS[:stage]`；使用相同 features 权重，不改变 `forward` | 原四层特征 taps 和主路径 |
| `models/model.py` | 扩展 mode 枚举；构造相应新类；创新分支增加 `innovation_active`/`student_active` 参数与 teacher_loss 返回字段 | TFM、Decoder、主分类头及 `ictpd.*`/`ecsr.*` 剥离前缀 |
| `models/build.py` | 解析新 mode；从 checkpoint args 恢复 exact 类型；部署 mode 均设 off | 老 checkpoint 缺字段按旧默认值 |
| `models/engine.py` | 新 loss 日程、辅助 optimizer group、分离梯度裁剪、运行时间与计数；旧路径原样保留 | CE+2×Hinge、BF16、AdamW、主 LR/cosine、主评估 |
| `models/train.py` | CLI、Run2 校验、resume/asset provenance、日志 schema、训练/可训练/冻结参数统计 | strict 选模与完整200轮 |
| `models/test.py` | 以实际 deploy model 运行正式六指标；校验完整/部署输出一致性；JSON 添加 ckpt hash、version、run、模式 | `argmax`、256、strict、全 split |
| `models/complexity.py` | 补充参数分类、未支持算子、可选训练显存/吞吐；部署值严格等于 C1 | 原 fvcore 双输入计数口径 |
| `models/data/dataset.py`、`losses/` | 不改训练配方 | 原 mask、同步增强和 loss |

新 mode 用相同的 `ictpd.` / `ecsr.` 属性名；`AUX_PREFIXES` 不需再扩展。旧 mode `full/no_pred/no_interv/no_cf/weight` 仍走原类。新实现不可改写旧类的 state_dict 名称，以免历史 checkpoint 无法加载。新增 `--innovation-policy legacy|pulse`，默认 legacy；Run2 使用 pulse；旧机制日程对照也使用 pulse。新增 `--innovation-decay-start 30 --innovation-end 60 --ecsr-student-start 10`。`--innovation-start 5 --innovation-ramp 5 --ictpd-weight .05 --ecsr-weight .05`。不要以 run 名猜测构造方式；mode 和 policy 都来自 config/checkpoint。

`ICTPDV2` 的 bank/reference 仅在 `v2_full/v2_no_interv/v2_match` 创建。`v2_no_pred` 不加载 bank、不构造冻结 encoder，只做 GT-only gate 与 feature constraints。`validate_v1` / `load_ictpd_bank` 共用 `needs_bank(mode)`，不要继续用 `mode!='off'` 一刀切。用于 old pulse 的 `full` 仍需要 bank。两尺度 head 通过 `model.py` 传入 `main`。参考 encoder 使用 `forward_until` 时，完整 reference state_dict 保留以兼容当前 bank/预训练加载（因此截断执行减少计算，不自动减少模型参数）；后续可独立删除 reference 后段，但不属于本轮必要改动。

`model.py` 新路径核心伪代码（需接入已有 forward，保留 old 路径的真实实现）：

```python
# 原 main 路径先完整执行，生成 p1,p2,d1,d2,main。
# eval / deployment 永远直接 return main。
# 在 pulse 模式中 innovation_active=False 时直接 return main，不进入任何辅助 forward。
if self.training and innovation_active:
    losses, teacher_losses, stats = {}, {}, {}
    if self.ictpd_mode.startswith('v2_'):
        # 两种视图必须相同 BN 模式；只执行 stage1-3；proj[:3]。
        with freeze_bn_stats(self.encoder,self.proj):
            with torch.no_grad():
                ev1,ev2 = self.project_until3(t1,t2)
            if self.ictpd_mode == 'v2_no_interv':
                g1,g2 = ev1,ev2
            else:
                g1,g2 = self.project_until3(photometric(t1,gens['ictpd']),
                                            photometric(t2,gens['ictpd']))
        with torch.autocast(device_type=t1.device.type,enabled=False):
            losses['ictpd'], s = self.ictpd(t1,t2,p1,p2,ev1,ev2,g1,g2,mask,main,
                                           mode=self.ictpd_mode,generator=gens['ictpd_gate'])
        stats.update(s)
    # old ICTPD modes 走原分支，并遵循 pulse 的 active/ramp。
    if self.ecsr_mode in ('v2_full','v2_no_cf','v2_match'):
        with torch.autocast(device_type=t1.device.type,enabled=False):
            s_loss,t_loss,s = self.ecsr(d1.float(),d2.float(),main.float(),mask,
                                       gens['ecsr'],mode=self.ecsr_mode)
        if student_active: losses['ecsr']=s_loss
        teacher_losses['ecsr']=t_loss
        stats.update(s)
    # v2_weight 不建 teacher，直接计算候选上的学生损失；old ECSR 保留原分支。
    return main, {'innovation_losses':losses,'teacher_losses':teacher_losses,
                  'innovation_stats':stats}
```

其中 `project_until3` 新增为简单方法：对 T1、T2 分别 `encoder.forward_until(x,3)`，按索引 `self.proj` 做三层投影；单卡且 joint_encode=False。`photometric` 用原归一化公式，但将所有输入与目标辅助损失算为 FP32；主 BN 分支保持原 BF16 流程。`freeze_bn_stats` 只禁止 running stats 更新，不冻结 affine 参数；注意 eval clean 使用 `no_grad`，aug 分支有梯度。`v2_match` 采样应在各样本各类别内进行，generator 分别独立，避免 IE 组合改变 I/E 抽样。实际函数签名与测试必须统一，不把以上接线伪代码直接当可运行文件。

### 5.2 日程与梯度预算

原 Run1 的创新损失从 epoch5 到199 都存在；后期相对 CE+Lovász 的数值占比明显增加。Run2 保持主200轮，不改 cosine 总步数，创新梯度采取有限窗口（pulse）：

| epoch（0-based） | 主损失 | I2 主梯度 | E2 teacher | E2 学生梯度 |
|---|---|---|---|---|
| 0–4 | 正常 | 关闭（不 forward） | 关闭 | 关闭 |
| 5–9 | 正常 | .2→1×.05 | 单独训练 | 关闭 |
| 10–14 | 正常 | .05 | 单独训练 | .2→1×.05 |
| 15–29 | 正常 | .05 | 单独训练 | .05 |
| 30–59 | 正常 | 线性衰减至0 | 单独训练 | 同步衰减 |
| 60–199 | 正常 | 关闭（不 forward） | 关闭 | 关闭 |

```python
def pulse(epoch,start,ramp,decay_start=30,end=60):
    if epoch<start or epoch>=end:
        return 0.
    rise=min(1.,(epoch-start+1)/max(ramp,1))
    fade=1. if epoch<decay_start else (end-epoch)/(end-decay_start)
    return rise*fade
```

I2 用 start=5，E2 student 用 start=10。旧机制同日程对照 I1P/E1P 也用 start5/10、.05、相同 end；旧 ECSR 的 teacher 与学生原本耦合，因此 E1P 的整个旧 E loss 从10开始，不能将 E1P 与 E2 的差异归结为单一子损失；精确归因靠 E2 内部机制消融。E2 teacher 从5开始，其 loss 不乘主创新 .05，单独 optimizer group，初始 lr=head LR=3e-4，使用同一 cosine；参数使用 AdamW，wd=5e-4。对于 I2 predictor，仍通过 `L_I2` 学习，辅助参数使用相同 head LR。统一使用原 BF16 + FP32 loss，不引入 GradScaler 或 EMA teacher。

对 pulse 模式，`optimizer.zero_grad(set_to_none=True)` 后不执行 inactive 模块，保证这些参数 grad=None，AdamW 不更新；而不是乘0后仍计算 forward。正式 Run2 强制 world_size=1（DDP legacy 不改），避免动态 unused parameters 的隐患。optimizer 在原 backbone/head 两组之后仅当存在可训练辅助参数才加 `aux` 组，`name='aux'`、`base_lr=args.lr_head`，主组参数顺序与 B 一致；teacher/ICTPD 参数冻结部分不加入 optimizer。`loss.backward()` 后 main 参数与 aux 参数分别 `clip_grad_norm_(...,1.)`；保证 E2 teacher 不消耗主模型梯度额度；旧 legacy 路径保持原裁剪方式。每隔50步记录 pre-clip norm，并在第5、10、30、59、60轮的首个完整 batch，使用 `autograd.grad(...,retain_graph=True,allow_unused=True)` 测 `main_loss` 与加权 innovation loss 在 proj/TFM/decoder 参数上的梯度范数和 cosine（在正常 backward 前；不逐步开启、不要污染 `.grad`）；若梯度范数连续两个采样点超过 main 的0.5倍，或方向强冲突，记录为诊断，不自动改权重。主损失、teacher loss、主创新有效权重分别写 CSV/JSONL。

E2 在 epoch60 后 teacher 冻结，后期 student 变化可能让 teacher 与当前主模型不匹配。机制诊断应同时看 best（若 best 在60以后，必须明确 teacher 为早期冻结状态）和 last，另保存 epoch59 的只读诊断 checkpoint 或在 epoch59 当轮完成一次全量 val 诊断；不增加可选 best，不用于 test 选模。常规保留 best/last，额外机制快照只在确需时归档一次。

### 5.3 RNG、统计及初始化一致性

- 在 CPU/CUDA 的 `torch.random.fork_rng` 内构建整个辅助和 deploy model（包括初始化，而非只包含 complexity forward）。训练主模型参数初始化、数据 shuffle、worker augmentation 的 RNG 与辅助开关无关。若当前 `build_loaders` 已有独立 DataLoader generator 则复用，否则用独立 `torch.Generator().manual_seed(seed)` 给 train loader；worker_init_fn 沿用，保留原 B 数据顺序或明确记录新 B 对照的改变。val 不消耗 train generator。新数据随机策略如改变历史 B 轨迹必须重跑 B，不以旧 B 数字代替。
- 用 `hashlib.sha256(f'{seed}:{epoch}:{step}:{rank}:{stream}'.encode()).digest()` 的前8字节转整数 mod 2**63-1，创建设备 generator；stream=`ictpd_view`,`ictpd_gate`,`ecsr_cf`,`ecsr_gate`。不用 Python 内建 hash（跨进程随机），不要用全局 torch.manual_seed 重置。
- 正式训练前做一次单卡确定性小测：B/I2/E2/IE2 同 seed、同固定 batch，禁 AMP 并打开 deterministic，0–4 warmup 或 active=False 的 initial weights、main logits、main gradients、BN buffers、一步 optimizer 更新全部一致（FP32 ≤1e-6）。检查同样 shuffle 的首批文件名。生产 BF16 仍沿用现有设置，不能承诺逐位复现；记录真实偏差。
- 所有计数用 int64 累计，诊断指标按 epoch 的分子/分母重新算；不要把每 batch rate 的均值当全局率。`InnovationStats` 识别 `_n`、`_sum`，另外对分组统计显式注册；记录每尺度而非简单将两尺度混合。新的 `innovation_stats.jsonl` 每 epoch 一行（未激活时计数0/指标 null），CSV 加 `innovation_policy,i_weight_eff,e_weight_eff,e_teacher_loss,main_grad_norm,aux_grad_norm,peak_alloc_mb,train_graph_params_m,trainable_params_m,frozen_params_m` 与每机制计数。避免每个 step 对多项调用 `.item()` 导致同步；按设备累积、每打印窗口/epoch 统一转 CPU。

### 5.4 修复 checkpoint 与 bank 复现漏洞（必须先于正式训练）

1. `train.py`：将 resume 路径解析、现有 config/summary/last 校验移到创建/覆盖输出文件之前；`RESUME=auto` 必须真实存在 last、config、CSV，缺一报错，不自动 fresh。`resume=none` 必须拒绝已有任何正式结果目录/权重，避免覆盖半成品；由脚本/入口共同检查一次。
2. `core_config` 对 Run2 使用完整 immutable fields：dataset, version, run, protocol, seed, world_size, epochs, batch_size, crop_size, data_root, encoder_weights/hash, split hashes, optimizer LR/WD/min LR, warmup, grad clip, AMP, eval_every, aug, loss type/weight, tfm, sync_bn, joint_encode, deep_supervision, cutmix, mode, innovation_policy/start/ramp/decay/end/ecsr_student_start/weights, bank hash, git commit/实现版本。resume 可改变 GPU index、port、日志频率但不可改变模型语义与训练预算。核对旧 config 和 checkpoint args 之后才允许加载 optimizer；原 config 不覆盖，另追加 resume_history.jsonl。
3. `load_ictpd_bank`：fresh 与 resume 均严格检查 meta.dataset、split=train、train_list_sha256、encoder_weights_sha256、k=16、temperature=.1、algorithm_version=`ictpd-bank-v1`、seed=2026；拒绝缺失字段；校验 tensor finite、shape、非零归一化范数。首次加载后将实测 hash 写入 `args.ictpd_bank_sha` 再保存 checkpoint，resume 从 checkpoint 的 hash 与原 config 核对实际资产，不能只相信调用者传值。Run2 `prepare_bank.sh` 复用已经存在且匹配的 bank，不覆盖旧资产；使用新算法才另起名称。
4. 保存 epoch checkpoint 增加 CPU RNG、CUDA RNG、train generator 状态；loader 若使用 persistent_workers，无法简单保存 worker 内部 RNG，至少明确 epoch 可重放的 worker seed 策略并做 resume 对照。原来 `save_checkpoint` 没有 RNG 状态，不能把既有 resume 宣称为 bitwise。使用临时文件+`os.replace` 写 last/best；保证 summary/CSV/checkpoint epoch 一致；不自动删除旧失败日志。崩溃后有不一致时明确失败，人工恢复，不自动选择另一个 epoch。
5. `models/test.py` 校验 ckpt.args.dataset 与 CLI canonical 一致，strict 只运行冻结清单登记的 best；`--verify-deploy` 必须在 FP32 固定输入及少量真实 val 样本验证 full eval vs deploy eval max abs diff≤1e-6，输出实际差值。正式 test 用 deploy 模型，记录 checkpoint sha256、run、seed、epoch、protocol、split、阈值、num_images、total_pixels、六指标与混淆矩阵。不能根据 test 诊断选 checkpoint。对于训练期 teacher，测试不加载任何外部 bank，只依靠 checkpoint state 或 deploy state。

## 6. train_scripts 审计与 Run2 目录填充

### 6.1 当前 Run1 脚本问题

| 脚本 | 问题 / 本轮应做的处理 |
|---|---|
| `train_one.sh` | 固化 .10/5/5 且没有 end；resume auto 不强制 last 存在；没有传 bank SHA；GPUS 可传多卡字符串但 torchrun 始终1进程；新建 Run2 入口锁定单卡并检查参数、文件及 hash |
| `prepare_bank.sh` | 资产路径合理，复用而非重建；构建工具可 force 覆盖，Run2 入口绝不传 force；train 再次验证完整 provenance |
| `train_screen.sh` | B/I/E 串行是正确做法；只靠注释人工控制 IE，不执行诊断、不自动 gate；Run2 增加有明确审批的阶段入口，首轮只跑 B/I2/E2 |
| `train_confirm.sh` | `APPROVED=1` 仅是人工开关，任意 arm 列表可能包含失败或无 B 对照的组合；只允许由 val 决策 JSON 登记的候选，自动补齐配对 B |
| `train_all.sh` | 跨数据集需要先检查 SYSU 多种子和机制线；不应仅凭 APPROVED 就遍历全部臂；先冻结候选清单，每个数据集复用同一配方，明确 B 对照 |
| `test_one.sh` / `test_all.sh` | 清单/hash/已测跳过逻辑值得保留；Run2 必须使用独立 manifest 与 Run2 validator，写入临时 JSON 并校验后原子发布 |
| `launch_screen_when_idle.sh` | 仅以显存/util 两次轮询判断空闲，不能阻止其他项目同时抢卡；且独立启动 I 时不准备 bank。Run2 不默认使用该轮询，要求用户在服务器确认独占 GPU 并使用 flock 防止同项目脚本抢卡 |

额外问题：`tools/build_v1_freeze.py` 的 RUN_RE、run_name、ARM_ORDER、固定 epoch、默认 manifest 等针对 Run1。仅改 `--manifest` 为 Run2 不会自动支持新命名；`tools/diagnose_v1.py` 依赖旧 PredictScale/teacher 逻辑并带 fallback，会把新机制错误诊断成旧语义。不能直接复用旧脚本不修改工具。第8节给出准确接线规范。

### 6.2 新目录结构

```text
train_scripts/v1_tier/
├── Run1/                         # 完整保留
└── Run2/
    ├── README.md                 # 命令、门、复现约束
    ├── common.sh                 # 环境、数据集、臂映射、路径、GPU lock
    ├── prepare_bank.sh           # train-only 资产校验/复用
    ├── smoke.sh                  # 实际服务器冒烟（独立目录）
    ├── train_one.sh              # 单正式 run
    ├── train_screen.sh           # SYSU B/I2/E2
    ├── diagnose_one.sh           # best/last 的 val 诊断
    ├── train_confirm.sh          # 只跑通过 val 门的批准计划
    ├── train_all.sh              # 通过多种子/机制门后才跨数据集
    ├── freeze.sh                 # val-only 清单冻结
    ├── test_one.sh               # 仅清单中的一个 checkpoint
    └── test_all.sh               # 顺序测试清单中的所有 checkpoint
models/innovations/
├── ictpd.py                      # Run1
├── ecsr.py                       # Run1
├── ictpd_v2.py                   # Run2
└── ecsr_v2.py                    # Run2
tools/
├── diagnose_v2.py
├── summarize_v2_val.py
├── build_v2_freeze.py
└── smoke_run2.py
docs/experiments/v1_tier/
├── Run2_设计与执行记录.md
├── Run2_plan.json                # 各阶段经过 val 审核才生成/更新
└── Run2_freeze.json              # 通过门后生成，不预置假结果
```

以下 shell 为拟新增文件的完整内容，依赖第5、8节实现的 CLI 与工具，代码代理需先完成这些接口。服务器使用 bash、conda tiercd、原路径和 canonical dataset。所有 `.sh` 保存 LF，使用 `bash` 调用（不依赖 chmod），执行 `for f in .../*.sh; do bash -n "$f" || exit; done`。避免 `bash -n *.sh` 只解析首个文件。

### 6.3 `Run2/common.sh`

```bash
#!/usr/bin/env bash
set -euo pipefail
ROOT=/home/yqwang/projects/TIER-CD
OUTROOT=/home/yqwang/outputs/TIER-CD
CKROOT=/share_datasets/yqwang/checkpoints/TIER-CD
DATAROOT=/share_datasets/CD
ENC=/share_datasets/yqwang/pretrained_weight/torchvision/mobilenet_v2-b0353104.pth
D="$ROOT/train_scripts/v1_tier/Run2"
PLAN="$ROOT/docs/experiments/v1_tier/Run2_plan.json"
MANIFEST="$ROOT/docs/experiments/v1_tier/Run2_freeze.json"
GPUS=${GPUS:-0}
PORT=${PORT:-29681}
[[ "$GPUS" =~ ^[0-9]+$ ]] || { echo 'Run2 requires exactly one GPU index' >&2; exit 2; }
export CUDA_VISIBLE_DEVICES="$GPUS"
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate tiercd
cd "$ROOT"

canonical_ds() {
  case "$1" in
    LEVIR) echo LEVIR-CD-256 ;;
    WHU) echo WHU-CD-256 ;;
    SYSU) echo SYSU-CD-256 ;;
    CDD) echo CDD-CD-256 ;;
    *) echo "Unknown dataset: $1" >&2; return 2 ;;
  esac
}
arm_modes() {
  im=off; em=off
  case "$1" in
    B) ;;
    I2) im=v2_full ;;
    E2) em=v2_full ;;
    IE2) im=v2_full; em=v2_full ;;
    I1P) im=full ;;
    E1P) em=full ;;
    I2_NOPRED) im=v2_no_pred ;;
    I2_NOINTERV) im=v2_no_interv ;;
    I2_MATCH) im=v2_match ;;
    E2_WEIGHT) em=v2_weight ;;
    E2_NOCF) em=v2_no_cf ;;
    E2_MATCH) em=v2_match ;;
    *) echo "Unknown arm: $1" >&2; return 2 ;;
  esac
}
needs_bank() { [[ "$1" != off && "$1" != v2_no_pred ]]; }
run_name() { printf 'Run2_%s_%s_seed%s_strict' "$1" "${2,,}" "$3"; }
bank_path() { printf '%s/v1_tier/assets/%s/ictpd_bank_k16.pth' "$CKROOT" "$1"; }
# flock held until process exits; only prevents cooperating Run2 scripts on this host.
# It cannot reserve GPUs against other projects: user must confirm nvidia-smi first.
lock_gpu() {
  mkdir -p "$HOME/.cache/tiercd-locks"
  exec 9>"$HOME/.cache/tiercd-locks/gpu${GPUS}.lock"
  flock -n 9 || { echo "GPU $GPUS already locked by TIER-CD" >&2; exit 5; }
}
```

### 6.4 `Run2/prepare_bank.sh`

```bash
#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
ds=${1:?dataset LEVIR/WHU/SYSU/CDD}
canonical=$(canonical_ds "$ds")
asset=$(bank_path "$canonical")
lock_gpu
mkdir -p "$(dirname "$asset")"
python tools/build_ictpd_bank.py --dataset "$ds" --data-root "$DATAROOT" \
  --encoder-weights "$ENC" --seed 2026 --output "$asset"
sha256sum "$asset"
```

### 6.5 `Run2/train_one.sh`

```bash
#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
arm=${1:?ARM}; ds=${2:?DATASET}; seed=${3:-42}
[[ $# -le 3 && "$seed" =~ ^(42|43|44)$ ]] || { echo 'Formal seeds: 42/43/44; no extra flags' >&2; exit 2; }
canonical=$(canonical_ds "$ds")
arm_modes "$arm"
run=$(run_name "$arm" "$ds" "$seed")
out="$OUTROOT/v1_tier/$run/$canonical"
ck="$CKROOT/v1_tier/$run/$canonical"
resume=${RESUME:-none}
case "$resume" in
  none) [[ ! -e "$out" && ! -e "$ck" ]] || { echo "Existing run: $run" >&2; exit 3; } ;;
  auto) [[ -f "$ck/last.pth" && -f "$out/config.json" && -f "$out/train_log.csv" ]] || { echo 'Cannot resume: missing files' >&2; exit 3; } ;;
  *) echo 'RESUME must be none or auto' >&2; exit 2 ;;
esac
# First screen is pre-registered; every later run needs explicit val-only plan.
if [[ "$ds:$seed:$arm" != SYSU:42:B && "$ds:$seed:$arm" != SYSU:42:I2 && "$ds:$seed:$arm" != SYSU:42:E2 ]]; then
  python tools/summarize_v2_val.py --plan "$PLAN" --check-run "$run"
fi
extra=()
if needs_bank "$im"; then
  asset=$(bank_path "$canonical")
  [[ -f "$asset" ]] || { echo "Missing $asset; run prepare_bank.sh first" >&2; exit 4; }
  hash=$(sha256sum "$asset" | cut -d' ' -f1)
  extra+=(--ictpd-bank "$asset" --ictpd-bank-sha "$hash")
fi
lock_gpu
exec torchrun --nproc_per_node=1 --master_port="$PORT" -- models/train.py \
  --dataset "$ds" --version v1_tier --run "$run" --protocol strict --seed "$seed" \
  --data-root "$DATAROOT" --output-root "$OUTROOT" --ckpt-root "$CKROOT" --encoder-weights "$ENC" \
  --epochs 200 --batch-size 16 --crop-size 256 --workers 8 --eval-workers 4 --eval-batch-size 8 \
  --lr-backbone 0.0001 --lr-head 0.0003 --weight-decay 0.0005 --warmup-epochs 5 --min-lr 0.000001 \
  --clip-grad 1.0 --eval-every 1 --tfm-mode diff_mean --aug basic --loss-type hinge --lovasz-weight 2.0 \
  --cutmix-prob 0 --ictpd-mode "$im" --ecsr-mode "$em" --ictpd-weight .05 --ecsr-weight .05 \
  --innovation-policy pulse --innovation-start 5 --innovation-ramp 5 \
  --innovation-decay-start 30 --innovation-end 60 --ecsr-student-start 10 \
  --resume "$resume" "${extra[@]}"
```

`train_one.sh` 不接受随意额外 flags；探索改参数使用新 arm/Run，不在旧目录写同名结果。上述 bank hash 仅确保调用时资产完整，resume 还必须和 checkpoint/config 内历史 hash 比对，见5.4。入口生成目录前应再次检查（解决两次并发请求的竞争）。

### 6.6 `Run2/smoke.sh`

```bash
#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
bash "$D/prepare_bank.sh" SYSU
lock_gpu
python tools/smoke_run2.py --dataset SYSU --device cuda --data-root "$DATAROOT" \
  --encoder-weights "$ENC" --bank "$(bank_path SYSU-CD-256)" \
  --output "$OUTROOT/_smoke/v1_tier/Run2_$(date +%Y%m%d_%H%M%S)"
```

smoke 工具单独写 `_smoke` 目录，不进入正式汇总；验证所有 mode 的 build/forward/backward/部署和 resume，不用 test。详见第8.4节。

### 6.7 `Run2/train_screen.sh`

```bash
#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
[[ ${APPROVED:-0} == 1 ]] || { echo 'Set APPROVED=1 after smoke and Run1 diagnostics' >&2; exit 2; }
bash "$D/prepare_bank.sh" SYSU
for arm in B I2 E2; do
  bash "$D/train_one.sh" "$arm" SYSU 42
  bash "$D/diagnose_one.sh" "$arm" SYSU 42 best
  bash "$D/diagnose_one.sh" "$arm" SYSU 42 last
done
python tools/summarize_v2_val.py --stage screen --output-root "$OUTROOT" --plan "$PLAN"
```

如果单次 screen 中断，不直接重跑全脚本覆盖已有 run；单独 `RESUME=auto bash .../train_one.sh I2 SYSU 42`，再补诊断、汇总。未运行的臂仍 `RESUME=none`。

### 6.8 `Run2/diagnose_one.sh`

```bash
#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
arm=${1:?ARM}; ds=${2:?DATASET}; seed=${3:-42}; kind=${4:-best}
canonical=$(canonical_ds "$ds"); run=$(run_name "$arm" "$ds" "$seed")
out="$OUTROOT/v1_tier/$run/$canonical"
case "$kind" in
  best) ck=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["best_checkpoint"])' "$out/summary.json") ;;
  last) ck="$CKROOT/v1_tier/$run/$canonical/last.pth" ;;
  *) exit 2 ;;
esac
[[ -f "$ck" ]]
lock_gpu
python tools/diagnose_v2.py --dataset "$ds" --run "$run" --checkpoint "$ck" \
  --split val --data-root "$DATAROOT" --batch-size 8 --workers 4 --seed 2026 \
  --output "$out/diagnostics_val_${kind}.json"
```

### 6.9 `Run2/train_confirm.sh` 与 `Run2/train_all.sh`

```bash
#!/usr/bin/env bash
# train_confirm.sh: takes stage=controls or seeds or joint
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
[[ ${APPROVED:-0} == 1 ]] || { echo 'Requires approved validation plan' >&2; exit 2; }
stage=${1:?controls/seeds/joint}
case "$stage" in controls|seeds|joint) ;; *) exit 2 ;; esac
# The tool emits TSV: arm, dataset key, seed; only explicitly approved pending runs.
items=$(python tools/summarize_v2_val.py --plan "$PLAN" --emit-stage "$stage")
[[ -n "$items" ]] || { echo 'No approved pending runs'; exit 0; }
while IFS=$'\t' read -r arm ds seed; do
  bash "$D/train_one.sh" "$arm" "$ds" "$seed"
  bash "$D/diagnose_one.sh" "$arm" "$ds" "$seed" best
  bash "$D/diagnose_one.sh" "$arm" "$ds" "$seed" last
done <<< "$items"
python tools/summarize_v2_val.py --stage "$stage" --output-root "$OUTROOT" --plan "$PLAN"
```

```bash
#!/usr/bin/env bash
# train_all.sh: only after SYSU mechanism + seed gates
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
[[ ${APPROVED:-0} == 1 ]] || { echo 'Requires cross-dataset approval' >&2; exit 2; }
items=$(python tools/summarize_v2_val.py --plan "$PLAN" --emit-stage cross)
[[ -n "$items" ]] || { echo 'No approved pending cross-dataset runs'; exit 0; }
while IFS=$'\t' read -r arm ds seed; do
  arm_modes "$arm"
  if needs_bank "$im"; then bash "$D/prepare_bank.sh" "$ds"; fi
  bash "$D/train_one.sh" "$arm" "$ds" "$seed"
  bash "$D/diagnose_one.sh" "$arm" "$ds" "$seed" best
done <<< "$items"
python tools/summarize_v2_val.py --stage cross --output-root "$OUTROOT" --plan "$PLAN"
```

计划工具输出 TSV 时 stdout 只能写待运行项，诊断信息写 stderr；shell 不使用未检查退出码的 process substitution。已经完成的正式 run 只可复用并补诊断，不重训。计划状态校验第8节定义。

### 6.10 `Run2/freeze.sh` / `test_one.sh` / `test_all.sh`

```bash
#!/usr/bin/env bash
# freeze.sh
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
[[ ${APPROVED:-0} == 1 ]] || { echo 'Requires explicit freeze approval' >&2; exit 2; }
python tools/build_v2_freeze.py --plan "$PLAN" --manifest "$MANIFEST" \
  --output-root "$OUTROOT" --ckpt-root "$CKROOT" --data-root "$DATAROOT" --apply
```

```bash
#!/usr/bin/env bash
# test_one.sh <RUN> <DATASET> <CKPT> <SHA256>
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
run=${1:?RUN}; ds=${2:?DATASET}; ck=${3:?CKPT}; hash=${4:?SHA256}
canonical=$(canonical_ds "$ds")
python tools/build_v2_freeze.py --manifest "$MANIFEST" --check-entry "$run" "$ds" "$ck" "$hash"
printf '%s  %s\n' "$hash" "$ck" | sha256sum -c -
out="$OUTROOT/v1_tier/$run/$canonical/test_metrics.json"
lock_gpu
if [[ -f "$out" ]]; then
  python tools/build_v2_freeze.py --manifest "$MANIFEST" --check-test "$run" "$ds" "$out"
  exit 0
fi
# Keep an interrupted test artifact for investigation, rather than silently overwrite.
tmp="${out%.json}.pending.json"
[[ ! -e "$tmp" ]] || { echo "Pending test needs validation: $tmp" >&2; exit 3; }
python models/test.py --dataset "$ds" --version v1_tier --checkpoint "$ck" \
  --split test --data-root "$DATAROOT" --eval-batch-size 8 --workers 4 --crop-size 256 \
  --verify-deploy --output "$tmp"
python tools/build_v2_freeze.py --manifest "$MANIFEST" --check-test "$run" "$ds" "$tmp"
mv "$tmp" "$out"
python tools/build_v2_freeze.py --manifest "$MANIFEST" --check-test "$run" "$ds" "$out" --apply
```

```bash
#!/usr/bin/env bash
# test_all.sh
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
[[ ${APPROVED:-0} == 1 ]] || { echo 'Test only after freeze approval' >&2; exit 2; }
python - "$MANIFEST" "$D" <<'PY'
import json, subprocess, sys
m=json.load(open(sys.argv[1],encoding='utf-8'))
assert m['status']=='frozen' and m['protocol']=='strict' and m['round']=='Run2'
for x in m['checkpoints']:
    subprocess.run(['bash',sys.argv[2]+'/test_one.sh',x['run'],x['dataset_key'],
                    x['checkpoint'],x['checkpoint_sha256']],check=True)
PY
```

## 7. Run2 科研实验计划（控制预算，不一次性跑满）

### 7.1 阶段0：先补 Run1 诊断，不需要重训

使用原训练 commit 对应的旧模式和现有 `tools/diagnose_v1.py`，以 `summary.json` 真实 best path 及 last.pth，分别对 B/I/E 的 val 全量诊断。若当前 main 与训练 commit 的模型语义不同，建立只读临时 checkout 或使用旧 commit，不能修改 Run1 权重。核对实际诊断 schema 与 error/warnings（不能 fallback 后视为机制有效）。保存到 Run1 canonical 输出目录 `diagnostics_val_best.json`、`diagnostics_val_last.json`；如旧工具只允许输出目录而默认文件名固定，先输出到各自子目录避免覆盖。分析 ICTPD raw surprise 分离度与 teacher damage，验证第3/4节假设。若结果表明原缺陷不是主要原因，仍优先修正确定的代码缺陷，但在决策记录里注明。不得开启 test。

### 7.2 阶段A：3次正式训练（SYSU seed42）

| arm | mode I / E | 目的 | 备注 |
|---|---|---|---|
| B | off/off | Run2 同版本 C1 对照 | 必做，验证入口无回归 |
| I2 | v2_full/off | 校准 surprise + evidence 定向约束 | 只开 I |
| E2 | off/v2_full | 拒绝式修复与一致反事实 | 只开 E |

B 相对 Run1 单卡 B（81.4134）的差异超过0.3 pp 时先查环境/初始化/数据顺序；不把这次变差误归给机制。新 B 仍是 Run2 所有主结论的分母。即使 I2/E2 best 有提升，也必须看 tail20、Recall/Precision 和机制 gate。

预注册通过线：`Best Val F1 Δ≥+0.5 pp`、IoU 同向、`ΔTail20≥−0.3 pp`；另记录 `drop = Best−Tail20` 及 `drop_candidate−drop_B`，若后者>0.5 pp 标记不稳定并查曲线；不拿它替代 tail20 判据。机制门按3.4/4.4。两个条件（性能、机制）均满足才批准下一阶段。

若两者均失败：停止 IE2 和跨数据集；输出失败原因及诊断，不因没有涨点而增加新模块。若只有一者通过，仅推进该机制。若机制指标有改善但 F1 未通过，可按实验预算只补对应 I1P/E1P 与 B 对比，确认日程或模块仍无收益；不得放宽主通过线。

### 7.3 阶段B：同日程旧机制与关键消融（先 seed42）

对通过 A 的机制执行以下配对，固定 .05/pulse，不选 test：

| 通过机制 | 需要的对照 | 回答的问题 |
|---|---|---|
| I2 | I1P（旧 full 同日程） | 改进是否只是降低权重和提前退出？ |
| I2 | I2_MATCH | 原型不可预测证据的空间位置是否真正有效？ |
| I2 | I2_NOINTERV | 干预是否提供独立贡献？ |
| E2 | E1P（旧 full 同日程） | 新 teacher/反事实是否优于仅降权？ |
| E2 | E2_MATCH | 教师选择是否优于相同数量/权重的普通错误监督？ |
| E2 | E2_NOCF | coherent CF 是否有独立贡献？ |

I2_NOPRED、E2_WEIGHT 可用于对照额外监督上限，优先 matched 版本；不是同时默认运行的第七/八臂。通过机制要求 full 对各核心机制消融有≥0.2 pp 的 Val F1 优势、机制诊断同向，且 full 比旧同日程版本更好（至少0.2 pp，初步经验门，不是统计显著性）。若 I1P/E1P 更好，说明日程可能是关键，不把当前复杂新机制定稿。任何控制臂的收益都如实记录，不自动反向选择。

### 7.4 阶段C：多种子、联合与跨数据集

对每个通过 B 的单机制，在 SYSU 补 seed43/44 的 B + 通过臂，已有 B 复用（每个 seed 一个）。平均配对 best Val F1 Δ≥0.5 pp，至少2/3种子为正，无一低于−0.5 pp；tail20 平均差≥−0.3 pp。报告均值±样本 SD 与每个配对差，不能称统计显著。

若两个单机制均通过，才在 seed42 跑 IE2，使用相同随机流、相同日程，比较 `F1_IE2-max(F1_I2,F1_E2)` 与 interaction=`F1_IE2-F1_I2-F1_E2+F1_B`。IE2 不低于 max−0.1 pp，目标+0.3 pp，同时两套机制诊断均通过，才补 seed43/44。联合不通过则保留单机制结论，不再盲目增权重。

跨 LEVIR、WHU、CDD 的 seed42，各跑 B 与最终入选机制；若双机制均作为论文主贡献，则四臂 B/I2/E2/IE2 应全部验证，但需先确认 SYSU，通过后才执行。跨数据集目标：F1/IoU 改进总体同向，无一个数据集下降超过0.5 pp；个别失败如实列出，不能改配置后继续把不同配方当统一方法。比较仅基于 val；冻结后正式 test 一次，报告所有六指标、复杂度、训练成本、seed、划分协议。

预算：必做3次200轮训练。每个通过机制追加3个关键控制（最多6次），多种子阶段若仅一个机制通过新增4次；两个机制都过新增6次，加联合最多3次；跨数据集单机制新增6次，双机制四臂新增12次。所有后续均受门约束，不是强制35次。没有效果就停，保留 C1。

## 8. 工具接线、审批与验收（必须真实实现，不是仅建立空脚本）

### 8.1 `tools/diagnose_v2.py`

可复用 `diagnose_v1.py` 的数据加载、直方图、可视化和 forward_core，但 mode dispatch 必须直接调用新实现（或其暴露的 `evidence_maps` / `repair_maps` 方法）。不能 silent fallback 到旧公式。命令支持第6.8节全部参数；只允许 split=train/val，固定完整 val 不 shuffle、不增强；`load_model` strict 加载。JSON schema：

- `version,round,run,dataset,seed,epoch,checkpoint,checkpoint_sha256,split,num_images,total_pixels,mode,diagnostic_schema_version,errors`；错误非空则返回非零退出码。
- `main.metrics` 六指标、混淆计数；`ictpd.scales.{stage2,stage3}` 记录 self/cross/excess 分布、AUROC、coverage、prototype usage、BN-matched photometric response、feature intervention；分别报告未看 GT 的证据和利用 GT 的 gate。`ecsr` 记录 gate repair/damage/coverage/precision/net gain、FG/BG、CF edit consistency，计数累计后计算比率。没有该机制时 `available=false`，空分母为 null。
- `diagnostics_val_best/last.json` 不互相覆盖；输出必须记录使用的真实 checkpoint hash。需要可视化时仅选固定 val 样本（固定 seed/索引），输出 T1/T2/GT/Pred/FP/FN/evidence，非挑图。不要将 teacher 修复后的指标混入 main 指标。

### 8.2 `tools/summarize_v2_val.py` / `Run2_plan.json`

实现以下接口：`--stage screen|controls|seeds|joint|cross --output-root ... --plan ...` 汇总 val，只读 config/summary/train_log/diagnostics；严格校验200轮连续、协议、seed、模型配方、真实 best path/epoch、相同 split fingerprints；显示 best/tail20/drop/recall/precision/IoU、诊断门、原始小数差（不先四舍五入）。报告写 `docs/experiments/v1_tier/Run2_<stage>_report.json`，可生成候选计划但不自动批准。

计划 schema 建议如下（初始值没有假实验）：

```json
{
  "round": "Run2",
  "protocol": "strict",
  "stages": {
    "controls": {"approved": false, "runs": [], "evidence": []},
    "seeds": {"approved": false, "runs": [], "evidence": []},
    "joint": {"approved": false, "runs": [], "evidence": []},
    "cross": {"approved": false, "runs": [], "evidence": []}
  },
  "freeze": {"approved": false, "runs": [], "evidence": []}
}
```

每项 run 使用 `{"arm":"I2_MATCH","dataset":"SYSU","seed":42,"run":"Run2_I2_MATCH_sysu_seed42_strict"}`，此处仅示例字段，不表示该臂已经批准。`evidence` 保存实际 val 报告路径/hash、通过门的依据、人工批准时间。`--check-run RUN` 必须检查 run 在已批准且前序门满足的阶段；`--emit-stage STAGE` 仅输出对应阶段已批准、尚无完整结果的 run，先检查配对 B、重复 run、依赖和 gate 结论，已完成 run 不重复；半完成 run 明确提示单独 resume，不自动重启。不要把用户手动设置 APPROVED=1 当作机制通过证据。可以由用户在代码代理中审核 plan 并批准，工具不自行设置 true。

### 8.3 `tools/build_v2_freeze.py`

保留 `build_v1_freeze.py` 不动。提取/复用 sha256、read_json、read_csv、六指标校验、dataset canonical、`check_entry`、`check_test` 的通用逻辑；新 validator 处理 `Run2_<ARM>_<ds>_seed<seed>_strict`，采用新 arm map、pulse 配方、epoch200/world1、stage gates 与 plan。不要简单全局搜索替换 Run1→Run2 后忽略不同语义。

- `--plan --manifest --output-root --ckpt-root --data-root --apply`：只在 freeze.approved=true 且前序报告 hash、val gate、配对 B、诊断门真实有效时，读取明确登记的 run；校验 config、完整 CSV、summary、best ckpt hash、bank hash（需要时）、split 指纹、部署整数 Params/FLOPs、limit=0、seed/epoch/protocol/policy、实验臂。输出 `round=Run2,status=frozen,protocol=strict,checkpoints`。每 entry 包含 `run,dataset_key,seed,arm,checkpoint,checkpoint_sha256,expected_best_epoch,best_val_f1,train_log,config,summary,diagnostics,params_m,flops_g,test_pending`。不允许通过 force 绕过门。freeze 前先 dry-run（无 --apply）可审查计划。
- `--check-entry RUN DS CKPT HASH`：文件真实存在、与冻结 entry 精确一致；再次 hash，拒绝未登记/旧 run。
- `--check-test RUN DS JSON [--apply]`：检查 checkpoint path/hash、epoch、seed、split、dataset、round/version、threshold=.5、deploy_verify=true、world_size=1、样本数和混淆计数与 split 一致、六指标及复杂度；校验通过后可原子附加 final_test 元数据，不修改冻结的选择证据。若已有完全相同 JSON，复用，绝不重复 test。原 Run1 的 test 文件不得由 Run2 入口处理。

`tools/collect_metrics.py` 审核其 run 正则和 `version` 分支；若已有通用扫描仅需验证 Run2 正确纳入。strict-val 与 strict-test 分开，`_smoke` 绝不纳入，机制失败仍可收录 val，不伪造 test。保持旧行/工作簿不被覆盖。

### 8.4 `tools/smoke_run2.py`：服务器必须通过的检查

1. 语法：`python -m compileall -q models tools`，每个 bash `bash -n`。导入并枚举 B/I2/E2/IE2/I1P/E1P/消融的 mode；全部新参数可解析。
2. 旧权重：历史 C1、Run1 I/E checkpoint strict 加载、部署过滤和 FP32 输出一致。无外部 bank 也能进行 test 加载（完整 ckpt 已包含 reference/bank）。
3. Synthetic 测试：GT 全背景/全前景/混合/ignore，空候选，p=0.5，mask 边缘；无 NaN/Inf、无对全背景虚假前景约束；CF `P_cf==(p_cf>.5)`，仅真实候选被编辑，未编辑完全相同。E gate 无标签输入；teacher loss 对 main 参数梯度 None/0，student loss 对 teacher 参数梯度 None/0；matched coverage 两臂各样本各类别计数和权重集合相同。
4. ICTPD：`q1=q2` 时 excess≈0；随机对换 q1/q2 测符号/相对值；blank/empty gate 可反传且输出有限；full/no_interv 的 BN clean/aug 模式一致、BN buffers 不被干预 pass 更新；no_pred 不创建参考网络；不信任全0 bank；aux gate 无梯度，主证据 loss 能传到 head/TFM；同帧误差与跨帧误差分别记录。时相交换的 clean evidence 应对称。
5. 日程：epoch0/4/5/9/10/14/29/30/59/60/199 的有效权重正确；inactive 时 hook 确认无辅助 forward、grad=None、辅助参数不发生 weight decay。E teacher warmup 无学生梯度。B 与各 arm 主路径首步一致。检查 gradient clipping 分组、non-finite loss 检查。
6. 真实数据：固定少量 train/val 样本，单卡 BF16 完成至少2个有效创新 batch，覆盖 full 和 ablation，正常记录时间/显存/计数；检查 CUDA OOM，若 I2 太重优先优化参考/干预截断与不必要重复 pass，不偷偷改变正式 batch。
7. Resume：模拟保存/恢复一小轮；修改 mode、bank sha、weight、schedule、world_size、split hash 时必须在写 config 前失败；auto 缺 last 失败；旧 config 不改变。单独测 checkpoint 加载与部署 logits 一致性、实际 Params=2,894,018、fvcore FLOPs=1,062,109,184（同统计口径）；训练图参数分项正确。
8. 脚本：使用假 run/plan 验证未批准 arm 不启动，空计划安全退出、GPU lock 冲突拒绝、错误 canonical/checkpoint hash 拒绝、未冻结 test 不运行、已测复用、pending 文件不覆盖。不得为 smoke 访问 test。

## 9. 执行命令和交付

在服务器实际确认 GPU 空闲后：

```bash
cd /home/yqwang/projects/TIER-CD
D=train_scripts/v1_tier/Run2
for f in "$D"/*.sh; do bash -n "$f" || exit; done
GPUS=0 bash "$D/smoke.sh"
# 完成 Run1 val 诊断和 smoke 验收后，首轮正式训练
APPROVED=1 GPUS=0 bash "$D/train_screen.sh"
# 仅在人工审核 val 报告、填好 plan 后，执行相应通过阶段
APPROVED=1 GPUS=0 bash "$D/train_confirm.sh" controls
APPROVED=1 GPUS=0 bash "$D/train_confirm.sh" seeds
# 两个单机制都通过才有 joint 阶段
APPROVED=1 GPUS=0 bash "$D/train_confirm.sh" joint
APPROVED=1 GPUS=0 bash "$D/train_all.sh"
# 通过门且冻结计划明确后才测试
APPROVED=1 bash "$D/freeze.sh"
APPROVED=1 GPUS=0 bash "$D/test_all.sh"
```

如果需要 nohup，必须在服务器确认独占卡后用 `nohup env APPROVED=1 GPUS=0 bash "$D/train_screen.sh" > /tmp/tiercd_run2_screen.log 2>&1 &`；这只是用户服务器的启动示例，本次审计未执行。运行失败先查看 console/train log，按原 run resume，不重跑成功项。

本地同步后更新指标表（以现有工具 help 为准，Git Bash 绝对路径可能需要 `//`）：

```bash
python tools/server_sync.py download outputs --source-abs /home/yqwang/outputs/TIER-CD
python tools/collect_metrics.py --version v1_tier --dry-run
python tools/collect_metrics.py --version v1_tier
```

交付文件：

- `docs/experiments/v1_tier/Run2_设计与执行记录.md`：事前假设、运行矩阵、失败与门判定、所有配置和决策变化；引用本审计快照。
- 新 `models/innovations/*_v2.py`、公共接口改动、Run2 十二个目录文件、四个新工具，保留 Run1 兼容。
- `outputs/v1_tier/Run2_*` 下 config/summary/complexity/train_log/innovation_stats/diagnostics；正式 freeze 后才有 test_metrics。
- 所有 checkpoint 路径及 hash；不在 GitHub 上传大权重；baseline 不重新定稿。

**本轮的停止规则：**如果在明确修复预测证据与误伤问题后仍没有≥0.5 pp 的同协议 Val 增益，或机制消融无法证明独立贡献，就不要继续把这个机制作为论文创新强行叠加。下一次迭代应基于机制诊断重新提出假设，而不是扩大搜索范围。两个机制能否保留分别决定，不必强制同时成功。

## 10. 可核查来源与本次局限

以下均固定到此次 GitHub main commit（不是可随时漂移的 main 链接）：

- [Run1 设计与执行记录](https://github.com/YuqiWang-code/TIER-CD/blob/12e6824f2c44af09ad940c52139c8daeaec06857/docs/experiments/v1_tier/Run1_设计与执行记录.md)
- [Run1 B/I/E 配置、日志、复杂度](https://github.com/YuqiWang-code/TIER-CD/tree/12e6824f2c44af09ad940c52139c8daeaec06857/outputs/v1_tier)
- [ICTPD](https://github.com/YuqiWang-code/TIER-CD/blob/12e6824f2c44af09ad940c52139c8daeaec06857/models/innovations/ictpd.py) · [ECSR](https://github.com/YuqiWang-code/TIER-CD/blob/12e6824f2c44af09ad940c52139c8daeaec06857/models/innovations/ecsr.py) · [common](https://github.com/YuqiWang-code/TIER-CD/blob/12e6824f2c44af09ad940c52139c8daeaec06857/models/innovations/common.py)
- [model](https://github.com/YuqiWang-code/TIER-CD/blob/12e6824f2c44af09ad940c52139c8daeaec06857/models/model.py) · [build](https://github.com/YuqiWang-code/TIER-CD/blob/12e6824f2c44af09ad940c52139c8daeaec06857/models/build.py) · [engine](https://github.com/YuqiWang-code/TIER-CD/blob/12e6824f2c44af09ad940c52139c8daeaec06857/models/engine.py) · [train](https://github.com/YuqiWang-code/TIER-CD/blob/12e6824f2c44af09ad940c52139c8daeaec06857/models/train.py)
- [Run1 scripts](https://github.com/YuqiWang-code/TIER-CD/tree/12e6824f2c44af09ad940c52139c8daeaec06857/train_scripts/v1_tier/Run1)
- [build_v1_freeze](https://github.com/YuqiWang-code/TIER-CD/blob/12e6824f2c44af09ad940c52139c8daeaec06857/tools/build_v1_freeze.py) · [diagnose_v1](https://github.com/YuqiWang-code/TIER-CD/blob/12e6824f2c44af09ad940c52139c8daeaec06857/tools/diagnose_v1.py) · [build_ictpd_bank](https://github.com/YuqiWang-code/TIER-CD/blob/12e6824f2c44af09ad940c52139c8daeaec06857/tools/build_ictpd_bank.py)

本次已通过 GitHub 读取实际代码、脚本、三臂完整日志及配置，重新计算了若干统计；未连接服务器运行训练、读取实际 checkpoint 或生成真实 val 机制诊断。Run2 的阈值、日程、算法结构与审批规则是本次提出的待验证设计，不是已实测最优参数。尤其 I2 的 gate 覆盖与 E2 的选择精度可能失败，已明确停止条件；它们的论文原创性不能仅由本次代码审计确认，后续需结合相关竞争论文正文与源码核对。本文的核心片段及完整 shell 是供代码代理实施的规范，需完成接口、单测、真实 smoke 后才可启动正式训练；未直接修改 GitHub。
