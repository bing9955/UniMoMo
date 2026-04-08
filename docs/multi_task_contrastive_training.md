# 多任务训练 + 对比学习：UniMoMo 框架扩展指南

本文档面向有深度学习与药物设计背景的技术读者，介绍如何在 UniMoMo 现有框架上设计并引入**多任务训练**和**对比学习**。文档仅包含设计思路与配置示例，**不修改核心训练/模型代码**，所有示例均可结合实际仓库结构落地实施。

---

## 目录

1. [背景与动机](#1-背景与动机)
2. [多任务训练](#2-多任务训练)
   - 2.1 [概念说明](#21-概念说明)
   - 2.2 [任务头设计思路](#22-任务头设计思路)
   - 2.3 [多任务损失组合方式](#23-多任务损失组合方式)
3. [对比学习](#3-对比学习)
   - 3.1 [概念说明](#31-概念说明)
   - 3.2 [正负样本构造建议](#32-正负样本构造建议)
   - 3.3 [损失函数选择](#33-损失函数选择)
4. [为什么对 UniMoMo 有帮助](#4-为什么对-unimomo-有帮助)
5. [与现有代码的对接方式](#5-与现有代码的对接方式)
6. [示例配置](#6-示例配置)
   - 6.1 [YAML 配置片段](#61-yaml-配置片段)
   - 6.2 [Python 伪代码示例](#62-python-伪代码示例)
7. [推荐分阶段训练策略](#7-推荐分阶段训练策略)
8. [参考资料](#8-参考资料)

---

## 1. 背景与动机

UniMoMo 是一个统一的全原子 3D 分子生成框架，其骨干网络（backbone）通过两阶段训练获得：

1. **IterAE（迭代自编码器）**：由 `configs/IterAE/train.yaml` 与 `trainer/iterae_trainer.py` 控制，学习将原子级 3D 结构压缩至块（block）级潜在表示；
2. **LDM（潜在扩散模型）**：由 `configs/LDM/train.yaml` 与 `trainer/ldm_trainer.py` 控制，在潜在空间中学习以蛋白口袋为条件的扩散生成过程。

当前训练目标以**生成重建质量**（坐标损失、类型损失、KL 散度等）为主。通过引入多任务训练和对比学习，可以在不改动核心模型结构的前提下，显著提升骨干网络的表征质量，进而改善下游的生成性能与泛化能力。

---

## 2. 多任务训练

### 2.1 概念说明

**多任务训练**（Multi-task Learning, MTL）是指在同一 UniMoMo backbone 上，同时（或交替）优化多个相关任务，让不同任务的梯度信号共同塑造模型的表示空间。对于 UniMoMo，可以考虑以下三类任务：

| 任务类型 | 任务描述 | 对应损失 |
|---|---|---|
| **生成任务**（Generation） | 给定蛋白口袋，重建或去噪分子的原子坐标与类型 | 重建损失、扩散去噪损失（已有） |
| **性质预测**（Property Prediction） | 给定蛋白–配体复合体的潜在表示，预测结合亲和力（Kd/IC50/docking score）、QED、SA 等 | 回归/分类损失（MSE、BCE 等） |
| **对比学习**（Contrastive Learning） | 通过正负样本对，强化表示空间中"结合匹配"的几何结构 | InfoNCE、triplet loss 等 |

通过多任务联合训练，模型不仅学习生成合理的 3D 结构，还被迫学习对药物性质和蛋白–配体互补性敏感的表示。

### 2.2 任务头设计思路

在现有架构中，可以在 IterAE 编码器输出的**块级潜在表示** `Zh`（形状 `[N_block, d_latent]`）上挂载轻量级"任务头"，无需修改编码器与解码器主干：

```
IterAE Encoder
      │
      ▼
  Zh [N_block, d_latent]   ← 共享表示（以图/池化聚合为分子级向量）
      │
  ┌───┴────────────┬──────────────────┐
  ▼                ▼                  ▼
生成任务头        性质预测头          对比学习头
(已有解码器)    (MLP 回归/分类)    (相似度打分/对比损失)
```

**共享分子级表示的聚合方式**（可选其一）：

- **均值池化**：`mol_repr = mean(Zh[ligand_blocks])`，简单高效；
- **注意力池化**：用一个可学习的 query token 对 `Zh` 做 cross-attention；
- **[CLS] token**：在编码时在配体序列头部添加特殊 token，读取其输出作为分子表示。

**性质预测头**示例（轻量 MLP）：

```python
# 以实际 d_latent 为准（例如，configs/IterAE/train.yaml 中 latent_size=8、hidden_size=512，请以实际配置为准）
class PropertyHead(nn.Module):
    def __init__(self, d_latent: int, n_props: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(d_latent, 256),
            nn.SiLU(),
            nn.Linear(256, n_props),
        )
    def forward(self, mol_repr):  # mol_repr: [batch, d_latent]
        return self.mlp(mol_repr)  # [batch, n_props]
```

### 2.3 多任务损失组合方式

#### 方式一：加权求和（推荐入门方式）

$$\mathcal{L}_\text{total} = w_\text{gen} \cdot \mathcal{L}_\text{gen} + w_\text{prop} \cdot \mathcal{L}_\text{prop} + w_\text{contrast} \cdot \mathcal{L}_\text{contrast}$$

- 权重可以在配置中设置（见第 6 节示例），训练初期建议优先保证生成任务收敛（$w_\text{gen}$ 较大），再逐步增大辅助任务权重；
- 现有 `configs/IterAE/train.yaml` 中的 `model.loss_weights` 字段已包含 `contrastive_loss: 0.0`，说明框架预留了对比学习开关，直接调整该权重即可激活。

#### 方式二：分阶段训练（适合计算资源有限或任务冲突较强的场景）

| 阶段 | 训练目标 | 参考脚本 |
|---|---|---|
| Phase 1 | 仅生成任务（重建 + KL），充分预热 backbone | `bash scripts/train_pipe.sh ./ckpts/phase1 configs/IterAE/train.yaml configs/LDM/train.yaml` |
| Phase 2 | 冻结 backbone，仅训练性质预测头 | 修改 `train.py` 调用时传入冻结参数（`--freeze_backbone`），以实际仓库支持为准 |
| Phase 3 | 全参数微调：生成 + 性质预测 + 对比学习联合优化 | 使用多任务配置文件（见第 6 节） |

#### 方式三：GradNorm 动态权重（进阶）

使用 [GradNorm](https://arxiv.org/abs/1711.02132) 或 PCGrad 等算法自动平衡多任务梯度，避免某一任务梯度主导训练，适用于任务之间存在明显冲突的情况。

---

## 3. 对比学习

### 3.1 概念说明

**对比学习**（Contrastive Learning）通过构造**正样本对**（应在表示空间中靠近）和**负样本对**（应远离），用对比损失显式地塑造表示空间的几何结构。

在蛋白–配体场景下，对比学习的核心目标是：

> 让"真实结合的蛋白–配体对"在表示空间中相互靠近，  
> 让"不匹配的蛋白–配体对"在表示空间中相互远离。

这使得模型学到的潜在表示不仅能重建结构，还能**编码结合相容性**的物理化学信息。

### 3.2 正负样本构造建议

#### 正样本

- **真实蛋白–配体复合体**：数据集（PepBench、CrossDocked、SAbDab）中已有的蛋白–配体共晶结构，即 `(pocket_i, ligand_i)`；
- **数据增强正样本**：对同一复合体施加小幅刚体扰动（平移 < 1 Å，旋转 < 5°），生成近似正样本，增强表示的姿态不变性。

#### 负样本

以下几类负样本难度递增，可以混合使用：

| 类型 | 构造方式 | 特点 |
|---|---|---|
| **随机配体**（Easy） | 从同一 mini-batch 中随机选取不同复合体的配体，组成 `(pocket_i, ligand_j)`（$i \neq j$） | 实现简单，硬负样本比例低 |
| **错配口袋**（Medium） | 用形状相似但序列不同的蛋白口袋替换，例如同一蛋白家族的不同成员 | 增加语义难度 |
| **错误姿态**（Medium） | 将真实配体随机旋转/平移至远离结合位点的位置（> 5 Å 偏移） | 考验模型对结合姿态的敏感性 |
| **解码生成分子**（Hard） | 将 UniMoMo 生成的但未被 docking 验证的分子作为负样本 | 提供来自模型分布的硬负样本 |
| **活性诱饵**（Hard） | 来自 DUD-E / DUD-AD 等基准的已知非活性分子（decoys） | 最接近真实虚拟筛选场景 |

> **批内负采样（In-batch Negatives）**：对于随机配体类型的负样本，无需额外构造数据集，可以直接在每个 mini-batch 内以 batch 内其他样本作为负例，计算 $N \times N$ 相似度矩阵，实现高效对比学习。

### 3.3 损失函数选择

#### InfoNCE（推荐）

$$\mathcal{L}_\text{InfoNCE} = -\frac{1}{N}\sum_{i=1}^{N} \log \frac{\exp(\text{sim}(p_i, l_i) / \tau)}{\sum_{j=1}^{N} \exp(\text{sim}(p_i, l_j) / \tau)}$$

其中 $p_i$ 为蛋白口袋表示，$l_i$ 为配体表示，$\text{sim}(\cdot)$ 为余弦相似度，$\tau$ 为温度超参数（通常初始化为 0.07 或 0.1）。InfoNCE 等价于在 $N$ 个负样本中做 softmax 分类，计算高效，且与 batch size 正相关（batch 越大，负样本越多，训练信号越丰富）。

#### Triplet Loss（适合小批量场景）

$$\mathcal{L}_\text{triplet} = \max\left(0,\ d(p, l^+) - d(p, l^-) + \alpha\right)$$

其中 $d(\cdot)$ 为欧氏距离，$l^+$ 为正样本配体，$l^-$ 为负样本配体，$\alpha$ 为 margin（通常取 0.2–1.0）。Triplet loss 的优点是每个样本仅需要一个正例和一个负例，适合样本不均或 batch size 较小的情况。

---

## 4. 为什么对 UniMoMo 有帮助

| 优势 | 说明 |
|---|---|
| **提升表征质量** | 对比学习迫使模型在潜在空间中编码蛋白–配体结合相容性，而非仅仅记忆结构重建，使表示更具物理意义 |
| **增强泛化能力** | 多任务学习让模型从多个角度理解同一分子，减少对训练集特定分布的过拟合，改善在新靶点/新骨架上的表现 |
| **提高数据效率** | 性质预测等辅助任务可以利用已有实验数据（Ki、IC50、QED 标注等）为生成任务提供额外监督信号，减少对纯生成数据的依赖 |
| **改善生成多样性** | 对比学习产生的均匀分布的表示空间有助于 LDM 阶段的扩散模型更好地覆盖分子化学空间，提升生成多样性 |
| **与现有框架天然兼容** | `configs/IterAE/train.yaml` 中已预留 `contrastive_loss: 0.0` 权重接口，激活成本极低 |

---

## 5. 与现有代码的对接方式

以下是基于当前仓库结构（以实际文件为准）的推荐对接方式：

### 5.1 在 IterAE 阶段引入对比学习

`configs/IterAE/train.yaml` 的 `model.loss_weights` 中已有 `contrastive_loss: 0.0`，说明 `models/IterVAE/` 下的模型（`CondIterAutoEncoder`）在前向传播中已经有对比损失的计算逻辑（当权重为 0 时不影响训练）。

**激活步骤**：将 `contrastive_loss: 0.0` 改为所需权重，例如 `contrastive_loss: 0.1`。

### 5.2 添加性质预测头

建议新建配置文件 `configs/IterAE/train_multitask.yaml`（参见第 6 节），在 `model` 配置中增加 `property_prediction` 相关字段，并在 `models/IterVAE/` 对应的模型类中添加性质预测头的挂载逻辑（可通过 `enable_property_prediction` 布尔开关控制是否启用）。

### 5.3 训练入口

使用现有的 `train.py` 入口，配合新配置文件启动：

```bash
# 单卡（调试用）
python train.py --gpus 0 --config configs/IterAE/train_multitask.yaml

# 多卡（正式训练，以 8 卡为例）
GPU=0,1,2,3,4,5,6,7 bash scripts/train.sh configs/IterAE/train_multitask.yaml \
    --trainer.config.save_dir=./ckpts/multitask_ae
```

其中 `scripts/train.sh` 是仓库已有的分布式训练脚本（以实际仓库文件为准）。

---

## 6. 示例配置

### 6.1 YAML 配置片段

以下为推荐的多任务 + 对比学习配置文件 `configs/IterAE/train_multitask.yaml` 的核心片段，基于 `configs/IterAE/train.yaml` 扩展，**仅展示新增或修改的部分**：

```yaml
# configs/IterAE/train_multitask.yaml
# 基于 configs/IterAE/train.yaml，新增多任务与对比学习相关配置

# ============================================================
# 数据集配置（与 configs/IterAE/train.yaml 保持一致，此处省略）
# ============================================================

model:
  class: CondIterAutoEncoder   # 保持不变，与现有仓库一致
  # ---- 原有字段保持不变 ----
  encoder_type: EPT
  decoder_type: EPT
  embed_size: 512
  hidden_size: 512
  latent_size: 8
  edge_size: 64
  k_neighbors: 9
  encoder_opt:
    n_rbf: 64
    cutoff: 10.0
    n_layers: 6
    n_head: 8
    use_edge_feat: true
    pre_norm: true
    efficient: false
    vector_act: layernorm
  decoder_opt:
    n_rbf: 64
    cutoff: 10.0
    n_layers: 6
    n_head: 8
    use_edge_feat: true
    pre_norm: true
    efficient: false
    vector_act: layernorm

  # ---- 多任务开关（新增） ----
  enable_generation: true            # 主生成任务（重建 + KL），默认开启
  enable_property_prediction: true   # 性质预测辅助任务
  enable_contrastive: true           # 对比学习辅助任务

  # ---- 损失权重（修改 contrastive_loss，新增 property_loss） ----
  loss_weights:
    # 原有生成任务损失
    Zh_kl_loss: 0.6
    Zx_kl_loss: 0.8
    atom_coord_loss: 1.0
    block_type_loss: 1.0
    local_distance_loss: 0.5
    bond_loss: 0.5
    bond_length_loss: 0.0
    # 对比学习损失（原有字段，由 0.0 改为非零以激活）
    contrastive_loss: 0.1
    # 性质预测损失（新增字段）
    property_loss: 0.05

  # ---- 性质预测头配置（新增） ----
  property_prediction_opt:
    # 预测目标：可选 docking_score、qed、sa、logp 等，以实际数据标注为准
    targets:
      - docking_score   # 回归，MSE 损失
      - qed             # 回归，MSE 损失
    hidden_dim: 256     # MLP 隐层维度
    dropout: 0.1

  # ---- 对比学习配置（新增） ----
  contrastive_opt:
    loss_type: InfoNCE   # 可选 InfoNCE 或 triplet
    temperature: 0.07    # InfoNCE 温度参数 τ
    # triplet_margin: 0.5  # 仅 loss_type=triplet 时使用
    negative_strategy: in_batch   # in_batch（批内负采样）或 hard（硬负采样）
    # 若使用 in_batch，负样本来自当前 batch 内其他复合体的配体
    # 若使用 hard，需额外配置负样本数据集路径（见下方注释）
    # hard_neg_index: ./datasets/molecule/CrossDocked/processed/hard_neg_index.txt

  # ---- 其他原有字段 ----
  prior_coord_std: 1.0
  coord_noise_scale: 1.0
  pocket_mask_ratio: 0.05
  decode_mask_ratio: 0.0
  kl_on_pocket: false
  discrete_timestep: false

# ---- Warmup 仍保持（对多任务训练稳定性尤为重要） ----
trainer:
  class: IterAETrainer
  criterion: loss
  config:
    max_epoch: 250
    save_topk: 10
    val_freq: 10
    save_dir: ./ckpts/multitask_ae
    grad_clip: 1.0
    patience: 10
    warmup: 4000   # 多任务训练建议适当延长 warmup
    metric_min_better: true
    proj_name: UniMoMo
    logger: tensorboard

    optimizer:
      class: AdamW
      lr: 1.0e-4

    scheduler:
      class: ReduceLROnPlateau
      factor: 0.8
      patience: 5
      mode: min
      frequency: val_epoch
      min_lr: 5.0e-6

load_ckpt: ''   # 或填入 Phase 1 预训练的 AE 检查点路径，用于微调
```

> **说明**：`enable_generation`、`enable_property_prediction`、`enable_contrastive` 布尔开关以及 `property_prediction_opt`、`contrastive_opt` 等新字段，**仅属于配置层面的扩展建议**，供研究者在计划集成新任务时参考。若需要真正落地，可在 `models/IterVAE/` 对应的模型类中增加相应读取与处理逻辑——推荐以 `getattr(config, 'enable_contrastive', False)` 的方式安全读取，使新字段在未提供时自动退化为默认行为，实现向后兼容，同时不影响现有代码的正常运行。

---

### 6.2 Python 伪代码示例

以下伪代码展示如何在 UniMoMo 的训练 loop 中集成多任务损失，**以现有 `trainer/iterae_trainer.py` 的 `share_step` 方法为参照**：

```python
# 伪代码：多任务 IterAE 训练步骤
# 文件位置建议：trainer/iterae_trainer.py（在现有 share_step 基础上扩展）

def share_step(self, batch, batch_idx, val=False):
    """
    多任务训练步骤（伪代码）。
    在现有生成任务损失基础上，可选地加入性质预测损失和对比学习损失。
    """
    cfg = self.model_config  # 从模型配置中读取多任务开关

    # ======================================================
    # Step 1: 前向传播，获取潜在表示与各任务损失字典
    # ======================================================
    loss_dict = self.model(**batch)  # 现有生成任务损失（重建 + KL 等）

    # ======================================================
    # Step 2: 性质预测损失（可选）
    # ======================================================
    if getattr(cfg, 'enable_property_prediction', False) and not val:
        # mol_repr: 聚合后的分子级潜在表示，[batch_size, d_latent]
        # 由 IterAE encoder 输出的 Zh（块级）均值池化得到
        mol_repr = batch['mol_repr']           # 推荐在模型 forward 中将 Zh 均值池化后存入 batch，
                                               # 也可在 collate_fn 中预计算（但需要已有编码器权重）
        prop_targets = batch['prop_targets']   # [batch_size, n_props]，需要数据集提供标注

        prop_pred = self.model.property_head(mol_repr)   # [batch_size, n_props]
        prop_loss = F.mse_loss(prop_pred, prop_targets, reduction='mean')
        loss_dict['property_loss'] = prop_loss

    # ======================================================
    # Step 3: 对比学习损失（可选）
    # ======================================================
    if getattr(cfg, 'enable_contrastive', False):
        # pocket_repr: 蛋白口袋的聚合潜在表示，[batch_size, d_latent]
        # ligand_repr: 配体的聚合潜在表示，[batch_size, d_latent]
        pocket_repr = batch['pocket_repr']
        ligand_repr = batch['ligand_repr']

        contrast_loss = self._infonce_loss(
            pocket_repr, ligand_repr,
            temperature=cfg.contrastive_opt.get('temperature', 0.07)
        )
        loss_dict['contrastive_loss'] = contrast_loss

    # ======================================================
    # Step 4: 加权求和，得到最终损失
    # ======================================================
    w = self.model_config.loss_weights  # 从配置中读取各任务权重

    total = torch.tensor(0.0, device=next(iter(loss_dict.values())).device)
    for key, val_loss in loss_dict.items():
        weight = w.get(key, 1.0)
        total = total + weight * val_loss

    loss_dict['total'] = total

    # ======================================================
    # Step 5: 日志记录（与现有逻辑一致）
    # ======================================================
    log_type = 'Validation' if val else 'Train'
    for key in loss_dict:
        self.log(f'{key}/{log_type}', loss_dict[key], batch_idx, val)

    return total


def _infonce_loss(self, pocket_repr, ligand_repr, temperature=0.07):
    """
    InfoNCE 对比损失（批内负采样）。
    正样本对：(pocket_repr[i], ligand_repr[i])，即同一复合体中的口袋与配体。
    负样本对：(pocket_repr[i], ligand_repr[j])，i ≠ j，来自同一 mini-batch。

    Args:
        pocket_repr: [N, d]，蛋白口袋表示（L2 归一化后）
        ligand_repr: [N, d]，配体表示（L2 归一化后）
        temperature: 温度超参数 τ

    Returns:
        scalar loss
    """
    # L2 归一化
    pocket_repr = F.normalize(pocket_repr, dim=-1)
    ligand_repr  = F.normalize(ligand_repr,  dim=-1)

    # 计算相似度矩阵 [N, N]
    logits = torch.matmul(pocket_repr, ligand_repr.T) / temperature

    # 对角线为正样本（口袋 i 与配体 i 对应）
    labels = torch.arange(logits.size(0), device=logits.device)

    # 双向对称损失（pocket→ligand + ligand→pocket）
    loss_p2l = F.cross_entropy(logits, labels)
    loss_l2p = F.cross_entropy(logits.T, labels)
    return (loss_p2l + loss_l2p) / 2
```

> **使用说明**：
> - `batch['mol_repr']`、`batch['pocket_repr']`、`batch['ligand_repr']` 等字段需要在数据预处理或模型 `forward` 的中间产物中填充；
> - `batch['prop_targets']` 需要在数据集类（如 `data/dataset_wrapper.py` 中的 `MoleculeDataset` 等）中从标注文件读取；
> - 若使用已有的 `SEED` 和 `setup_seed`（`utils/random_seed.py`），建议在对比学习的负样本随机采样中也固定随机种子，以保证训练的可复现性。

---

## 7. 推荐分阶段训练策略

综合考虑训练稳定性与最终性能，建议按以下步骤执行：

```
Phase 1（热身，~100 epoch）
  ├── 使用原始 configs/IterAE/train.yaml
  ├── 目标：充分训练生成骨干，建立合理的潜在空间基础
  └── 参考命令：
      GPU=0,1,2,3,4,5,6,7 bash scripts/train_pipe.sh \
          ./ckpts/unimomo_phase1 \
          configs/IterAE/train.yaml \
          configs/LDM/train.yaml

Phase 2（多任务微调，~150 epoch）
  ├── 使用新增的 configs/IterAE/train_multitask.yaml
  ├── 加载 Phase 1 的 AE 检查点：load_ckpt: ./ckpts/unimomo_phase1/AE_unimomo_phase1/...
  ├── 目标：在生成质量基础上，同时优化对比表示与性质预测
  └── 参考命令：
      GPU=0,1,2,3,4,5,6,7 bash scripts/train.sh \
          configs/IterAE/train_multitask.yaml \
          --trainer.config.save_dir=./ckpts/unimomo_multitask \
          --load_ckpt=./ckpts/unimomo_phase1/AE_unimomo_phase1/version_0/checkpoint/best.ckpt

Phase 3（LDM 训练，使用多任务 AE）
  ├── 使用原始 configs/LDM/train.yaml
  ├── 加载 Phase 2 的多任务 AE 检查点（model.autoencoder_ckpt）
  └── 参考命令：
      bash scripts/train.sh configs/LDM/train.yaml \
          --model.autoencoder_ckpt=./ckpts/unimomo_multitask/version_0/checkpoint/best.ckpt \
          --trainer.config.save_dir=./ckpts/unimomo_ldm_multitask
```

> **注意**：上述路径和命令仅为示意，以实际仓库的 `scripts/train.sh`、`scripts/train_pipe.sh` 支持的参数格式为准。参数覆写语法（如 `--model.autoencoder_ckpt`）参考 `utils/config_utils.py` 中的 `overwrite_values` 函数。

---

## 8. 参考资料

- UniMoMo 论文：[UniMoMo: Unified Generative Modeling of 3D Molecules for De Novo Binder Design](https://arxiv.org/pdf/2503.19300)
- InfoNCE 原始论文：[Representation Learning with Contrastive Predictive Coding (Oord et al., 2018)](https://arxiv.org/abs/1807.03748)
- SimCLR：[A Simple Framework for Contrastive Learning (Chen et al., 2020)](https://arxiv.org/abs/2002.05709)
- CLIP：[Learning Transferable Visual Models From Natural Language Supervision (Radford et al., 2021)](https://arxiv.org/abs/2103.00020)（跨模态对比学习参考）
- MolCLR：[Molecular Contrastive Learning of Representations via Graph Neural Networks (Wang et al., 2022)](https://arxiv.org/abs/2102.10056)（分子对比学习参考）
- GradNorm：[GradNorm: Gradient Normalization for Adaptive Loss Balancing (Chen et al., 2018)](https://arxiv.org/abs/1711.02132)
- PCGrad：[Gradient Surgery for Multi-Task Learning (Yu et al., 2020)](https://arxiv.org/abs/2001.06782)
