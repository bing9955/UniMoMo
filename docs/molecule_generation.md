# 小分子生成

本文档系统介绍 UniMoMo 框架中与**小分子生成**相关的设计、实现与使用方法，面向熟悉深度学习和基础药物设计的技术读者。

---

## 1. 整体定位

UniMoMo 的核心目标是：**用单一的统一生成模型，同时覆盖小分子、肽段、抗体 CDR 等多类生物分子的从头设计（*de novo* binder design）**。在小分子生成方向，UniMoMo 主要聚焦于以下任务：

- **结构基础药物设计（Structure-based Drug Design, SBDD）**：给定蛋白受体的三维结合口袋（pocket），从头生成能与之结合的小分子配体，并以三维原子坐标+化学键的形式输出完整的分子结构。
- **配体 3D 构象生成**：在分子图已知的情况下，生成合理的三维构象（由统一模型的解码器完成）。

与传统小分子生成方法相比，UniMoMo 的主要优势在于：

| 维度 | 传统方法（SMILES/2D 图模型） | UniMoMo |
|---|---|---|
| 分子表示 | SMILES 字符串或 2D 分子图 | **全原子 3D 坐标 + 化学键**，一体化表示 |
| 结构合理性 | 需借助 2D→3D 构象搜索（如 RDKit ETKDG） | 直接在三维空间中生成，坐标、原子类型、化学键联合建模 |
| 受体条件 | 多数基于 2D 打分函数或 docking 后处理 | **蛋白口袋作为上下文节点**直接注入模型，条件在生成过程中全程生效 |
| 多模态统一 | 小分子、肽段、抗体往往需要独立模型 | **单一模型**同时处理小分子、肽段、抗体 CDR，底层物理假设一致 |

---

## 2. 主要模块与目录结构

小分子生成涉及以下核心目录和文件：

```
UniMoMo/
├── models/
│   ├── IterVAE/
│   │   ├── model.py          # CondIterAutoEncoder：全原子条件迭代变分自编码器（阶段一）
│   │   ├── map.py            # block→atom 的映射工具
│   │   └── tools.py          # 辅助函数（如碰撞规避）
│   ├── LDM/
│   │   ├── ldm.py            # LDMMolDesign：潜变量扩散模型（阶段二）
│   │   ├── diffusion/
│   │   │   ├── dpm_full.py   # 连续+离散 DPM 全模式扩散
│   │   │   └── transition.py # 扩散转移矩阵定义
│   │   └── data_utils.py     # 批数据辅助工具
│   └── modules/
│       ├── GET/              # Geometric Equivariant Transformer（等变图注意力网络）
│       │   ├── get.py
│       │   └── encoder.py
│       ├── EPT/              # 等变位置 Transformer（用于解码器）
│       ├── nn.py             # 基础网络组件（BlockEmbedding、MLP、GINEConv 等）
│       └── diffusion/        # 离散时间步扩散辅助
├── data/
│   ├── molecule.py           # MoleculeDataset：小分子数据集类
│   ├── bioparse/             # 生物分子解析（PDB/SDF 读取、层次结构、词表等）
│   └── mmap_dataset.py       # 内存映射数据集（大规模训练用）
├── scripts/
│   ├── data_process/molecule/
│   │   ├── crossdocked.py    # CrossDocked2020 数据预处理脚本
│   │   └── topscience.py     # 其他数据集预处理
│   ├── metrics/mol.sh        # 小分子评估脚本（调用 CBGBench）
│   └── train_pipe.sh         # 两阶段训练流水线
├── configs/
│   ├── IterAE/train.yaml     # IterVAE 训练配置（含小分子数据）
│   ├── LDM/train.yaml        # LDM 训练配置（含小分子数据）
│   └── test/test_mol.yaml    # 小分子推理测试配置
├── generate.py               # 推理入口（论文复现）
└── api/
    ├── generate.py           # 用户友好的 API 推理入口
    └── demo/config.yaml      # 示例配置（含 Molecule 模板）
```

---

## 3. 小分子的表示方式

UniMoMo 将小分子（以及蛋白、肽段）统一抽象为 **"块（Block）+ 原子（Atom）"的层次结构**，而不是直接以原子图或 SMILES 操作：

- **Block（块）**：对于小分子，一个 block 对应分子中的一个**功能性片段（fragment/residue-like unit）**，类似于把小分子分解为若干化学砖块；对于蛋白/肽段，一个 block 对应一个氨基酸残基。每个 block 有一个**块类型（block type）**标识，由词表 `data/bioparse/vocab.py`（`VOCAB`）统一管理。
- **Atom（原子）**：每个 block 包含若干原子，每个原子具有：
  - **原子类型**（`A`，整数索引，由 `VOCAB.get_num_atom_type()` 确定总数）
  - **三维笛卡尔坐标**（`X`，形状 `[Natom, 3]`）
- **化学键**（`bonds`）：以 `[Nbonds, 3]` 的张量存储，每行为 `[src_atom, dst_atom, bond_type]`，键类型共 5 种：`None(0)`、单键 `(1)`、双键 `(2)`、三键 `(3)`、芳香键 `(4)`。
- **位置 ID**（`position_ids`）：对于蛋白/肽段，记录序列位置；**对于小分子，统一设为 0**（无序列顺序，强调空间结构而非序列）。
- **生成掩码**（`generate_mask`）：`0` 表示蛋白口袋上下文节点（固定），`1` 表示待生成的小分子节点。

**数据来源**：训练和测试所用小分子均来自 [CrossDocked2020](https://github.com/gnina/models/tree/master/data/CrossDocked2020) 数据集，经由 [`scripts/data_process/molecule/crossdocked.py`](../scripts/data_process/molecule/crossdocked.py) 解析和预处理后，存储为内存映射格式（mmap），由 [`data/molecule.py`](../data/molecule.py) 中的 `MoleculeDataset` 类加载。

---

## 4. 模型架构

UniMoMo 的小分子生成采用**两阶段流水线**：

```
         ┌──────────────────────────────────────────────────────────┐
阶段一    │           CondIterAutoEncoder（IterVAE）                  │
         │  全原子条件迭代变分自编码器                                │
         │  输入：真实分子（原子类型 A、坐标 X、块类型 S、化学键 bonds）│
         │  输出：块级潜变量 Zh [Nblock, d_latent]                    │
         │         块级坐标潜变量 Zx [Nblock, 3]                      │
         └──────────────────────────────────────────────────────────┘
                              │ Zh, Zx（潜变量）
                              ▼
         ┌──────────────────────────────────────────────────────────┐
阶段二    │              LDMMolDesign（LDM）                          │
         │  潜变量扩散模型（Latent Diffusion Model）                  │
         │  在 Zh、Zx 的潜变量空间内做扩散，从噪声逐步还原            │
         │  采样后调用 IterVAE 解码器还原完整三维分子结构             │
         └──────────────────────────────────────────────────────────┘
```

### 4.1 阶段一：CondIterAutoEncoder（`models/IterVAE/model.py`）

- **类型**：条件变分自编码器（Conditional VAE）+ 迭代解码
- **编码器**：采用 **GET（Geometric Equivariant Transformer）**，即 E(3)-等变图注意力网络（`models/modules/GET/`），对全原子图进行消息传递，同时处理口袋节点（条件）和小分子节点（待编码）。等变性保证了旋转和平移不变的特征提取。
- **潜变量**：
  - `Zh`：块级特征潜变量，通过线性层（`Wh_mu`、`Wh_log_var`）参数化为高斯分布，满足 KL 正则。
  - `Zx`：块级坐标潜变量，以原子级坐标的均值作为块坐标，通过 `Wx_log_var` 参数化各向同性高斯分布（保持等变性）。
- **解码器**：同样采用等变图网络（EPT，`models/modules/EPT/`），以 Zh、Zx 为初始条件，迭代细化原子坐标，并预测原子类型、键类型。
- **损失函数**（在 `CondIterAutoEncoder` 的 `loss_weights` 中配置）：

  | 损失项 | 含义 |
  |---|---|
  | `Zh_kl_loss` | 块特征潜变量的 KL 散度正则化 |
  | `Zx_kl_loss` | 坐标潜变量的 KL 散度正则化 |
  | `atom_coord_loss` | 原子坐标重构损失（MSE/Smooth L1） |
  | `block_type_loss` | 块类型分类交叉熵损失 |
  | `bond_loss` | 化学键类型分类损失 |
  | `contrastive_loss` | 口袋–配体表征对比损失（促进配体与口袋的特征对齐） |
  | `local_distance_loss` | 局部距离约束损失（在低噪声步下约束空间几何） |
  | `bond_length_loss` | 化学键长约束损失（可选） |

### 4.2 阶段二：LDMMolDesign（`models/LDM/ldm.py`）

- **类型**：潜变量扩散模型（Latent Diffusion Model，LDM）
- **扩散空间**：在 IterVAE 编码得到的 `(Zh, Zx)` 潜变量空间中执行扩散，而非直接对原子坐标做扩散，大幅降低维度并利用 VAE 的结构先验。
- **扩散模型骨干**（`models/LDM/diffusion/dpm_full.py`）：
  - 对连续的坐标潜变量 `Zx` 使用 **高斯扩散（Gaussian DDPM）**；
  - 对离散/连续的特征潜变量 `Zh` 同样使用高斯扩散。
  - 反向去噪网络接收口袋节点的条件嵌入（`cond_embedding`），通过图注意力消息传递在潜变量空间做去噪预测。
- **条件嵌入**（`topo_embedding` + `position_encoding` + `is_aa_embed`）：
  - 蛋白口袋的原子类型与键信息通过 `topo_gnn`（GINEConv）聚合为块级嵌入，**仅口袋节点有非零拓扑嵌入**，小分子节点拓扑嵌入置零（待生成）；
  - 配合位置编码、氨基酸/非氨基酸标识嵌入，通过 MLP 融合为最终条件嵌入。
- **损失函数**：扩散去噪损失，分为特征项 `loss_H` 和坐标项 `loss_X`，加权求和：
  ```
  total_loss = h_loss_weight * loss_H + loss_X
  ```

---

## 5. 训练流程

两阶段训练通过 [`scripts/train_pipe.sh`](../scripts/train_pipe.sh) 串联执行：

```bash
GPU=0,1,2,3,4,5,6,7 bash scripts/train_pipe.sh \
    ./ckpts/unimomo \
    ./configs/IterAE/train.yaml \
    ./configs/LDM/train.yaml
```

- **阶段一**：训练 `CondIterAutoEncoder`，使用 [`configs/IterAE/train.yaml`](../configs/IterAE/train.yaml) 中指定的多任务数据（小分子 CrossDocked + 肽段 PepBench/ProtFrag + 抗体 SAbDab），模型对三类分子统一学习块级潜变量的编解码。
- **阶段二**：冻结 IterVAE 权重，训练 `LDMMolDesign`，使用 [`configs/LDM/train.yaml`](../configs/LDM/train.yaml) 中相同的多任务数据，在潜变量空间学习条件扩散。
- **硬件需求**：完整训练需要 8 张 80G GPU，约 2～3 天。可通过设置环境变量 `TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1` 加速。

### 数据预处理

```bash
export PREFIX=./datasets/molecule

# 1. 下载并解压 CrossDocked2020
mkdir -p ${PREFIX}/CrossDocked
tar zxvf ${PREFIX}/CrossDocked/crossdocked_pocket10.tar.gz -C ${PREFIX}/CrossDocked

# 2. 处理为 mmap 格式并生成训练/验证/测试划分
python -m scripts.data_process.molecule.crossdocked \
    --split ${PREFIX}/CrossDocked/split_by_name.pt \
    --data_dir ${PREFIX}/CrossDocked/crossdocked_pocket10 \
    --out_dir ${PREFIX}/CrossDocked/processed
```

处理结果保存于 `${PREFIX}/CrossDocked/processed/`，包含 `train_index.txt`、`valid_index.txt`、`test_index.txt`。`MoleculeDataset` 支持按口袋空间大小动态采样小分子 block 数量（通过 `SizeSamplerByPocketSpace`），使得训练时分子大小与口袋尺寸相匹配。

---

## 6. 推理/采样流程

### 6.1 论文实验复现

使用 [`generate.py`](../generate.py) 脚本，配置文件为 [`configs/test/test_mol.yaml`](../configs/test/test_mol.yaml)：

```bash
python generate.py \
    --config configs/test/test_mol.yaml \
    --ckpt /path/to/checkpoint.ckpt \
    --gpu 0 \
    --save_dir ./results/mol
```

- **输入**：CrossDocked 测试集中的蛋白口袋（来自预处理后的 mmap 数据）。
- **输出**：`./results/mol/candidates/` 目录下每个口袋对应的生成小分子（每个口袋默认生成 100 个候选），以 SDF 或 JSONL 格式保存。

### 6.2 用户自定义 API

通过 [`api/generate.py`](../api/generate.py) 和 YAML 配置文件，可对自定义目标蛋白生成小分子：

```yaml
# api/demo/config.yaml（片段）
templates:
  - class: Molecule   # 指定生成小分子
    # 可选：通过 size_min / size_max 控制生成分子的块数范围
    # size_min: 5
    # size_max: 15
```

运行：

```bash
python -m api.generate \
    --config api/demo/config.yaml \
    --ckpt checkpoints/model.ckpt \
    --save_dir api/demo/generations \
    --gpu 0
```

- **输入**：包含参考蛋白-配体复合物的 PDB 文件（用于定位结合口袋）以及目标链 ID。
- **输出**：生成的小分子三维结构（SDF 文件），保存于指定 `--save_dir` 目录。

### 6.3 推理流程详解

1. **口袋提取**：从 PDB 复合物中根据参考配体位置，截取给定距离内的蛋白口袋残基。
2. **尺寸采样**：`SizeSamplerByPocketSpace` 根据口袋的三维空间体积估计合理的小分子块数。
3. **生成掩码设置**：口袋节点 `generate_mask=0`（固定上下文），小分子节点 `generate_mask=1`（待生成）。
4. **LDM 采样**：在潜变量空间从高斯噪声出发，通过多步去噪得到 `(Zh_0, Zx_0)`。
5. **IterVAE 解码**：将潜变量传入 IterVAE 解码器，迭代细化原子坐标、预测原子类型和化学键，生成完整三维分子结构。
6. **后处理与输出**：将生成结果转换为 SDF 格式，保存。

---

## 7. 条件小分子生成

UniMoMo 的条件来源是**蛋白受体的三维口袋结构**。条件信息通过以下机制注入：

### 7.1 条件编码

- **口袋节点作为上下文**：蛋白口袋的每个残基（块）被添加到网络的输入图中，`generate_mask=0`，与待生成的小分子节点共同参与消息传递。
- **等变图网络上的直接交互**：在 IterVAE 的编/解码器中，口袋节点和小分子节点通过 E(3)-等变 GNN（GET/EPT）进行**跨节点消息传递**，口袋的几何和化学信息直接影响小分子节点的特征更新。
- **拓扑嵌入（topo_embedding）**：在 LDM 的条件模块中，口袋节点的原子类型和键信息通过 `GINEConv` 汇聚为块级拓扑嵌入（小分子节点拓扑嵌入置零），作为扩散去噪网络的条件输入。

### 7.2 条件注入机制

条件嵌入最终由三部分组成，通过 MLP 融合后输入扩散主干：

```
cond_embedding = MLP(
    concat(position_encoding, topo_embedding, is_aa_embedding)
)
```

- `position_encoding`：基于块的序列位置的正弦位置编码（肽段/蛋白有序，小分子置 0）；
- `topo_embedding`：口袋侧的原子/键拓扑信息（通过 GINEConv 聚合）；
- `is_aa_embedding`：标识该块是否为标准氨基酸（区分蛋白残基与小分子片段）。

在扩散去噪的每一步中，口袋节点的 `cond_embedding` 始终保持有效，使扩散过程对口袋结构保持全程感知。

### 7.3 与多模态部分的交互

UniMoMo 统一模型的关键在于：小分子、肽段、抗体 CDR 共用**同一套底层块级表示和等变网络**，口袋条件同样通过上述机制对所有模态生效。小分子片段（block）与氨基酸残基（block）的本质区别仅在于：

- 词表（VOCAB）中的块类型不同（氨基酸 vs. 小分子 fragment）；
- 位置 ID 设置不同（氨基酸有序列位置，小分子均为 0）；
- 原子数和化学键的统计特性不同。

其余的编码、扩散、解码流程完全共享，体现了"物理一致性"（local geometry and interactions）这一统一建模假设。

---

## 8. 评估

小分子生成质量通过 [CBGBench](https://github.com/EDAPINENUT/CBGBench) 进行全面评估，包含 Vina Dock、QED、SA、Lipinski 等多项指标：

```bash
conda activate cbgbench  # 使用 CBGBench 独立环境

# 修改 scripts/metrics/mol.sh 中的路径
# CBGBENCH_REPO=/path/to/CBGBench
# DATA_DIR=/path/to/CrossDocked/crossdocked_pocket10

bash scripts/metrics/mol.sh ./results/mol/candidates
```

---

## 参考链接

- 论文：[UniMoMo: Unified Generative Modeling of 3D Molecules for *De Novo* Binder Design](https://arxiv.org/pdf/2503.19300)
- 主要代码入口：
  - 数据预处理：[`scripts/data_process/molecule/crossdocked.py`](../scripts/data_process/molecule/crossdocked.py)
  - 小分子数据集类：[`data/molecule.py`](../data/molecule.py)
  - IterVAE 模型：[`models/IterVAE/model.py`](../models/IterVAE/model.py)
  - LDM 模型：[`models/LDM/ldm.py`](../models/LDM/ldm.py)
  - 训练配置（IterVAE）：[`configs/IterAE/train.yaml`](../configs/IterAE/train.yaml)
  - 训练配置（LDM）：[`configs/LDM/train.yaml`](../configs/LDM/train.yaml)
  - 推理配置：[`configs/test/test_mol.yaml`](../configs/test/test_mol.yaml)
  - 推理脚本：[`generate.py`](../generate.py)、[`api/generate.py`](../api/generate.py)
  - 评估脚本：[`scripts/metrics/mol.sh`](../scripts/metrics/mol.sh)
