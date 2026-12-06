# 基于自适应跨模态门控的多源条件扩散 Transformer 图像生成方法研究（MS-DiT）

> **课程大作业报告** | 骨干架构：Diffusion Transformer (DiT) | 任务：多源可控图像生成（Image Generation） | 公开数据集：STL-10 (64×64)

---

## 一、研究背景与问题定义

### 1.1 研究背景

图像生成（Image Generation）是计算机视觉领域最具挑战性的核心任务之一，在数字内容创作、虚拟仿真、医学影像增强与遥感数据合成等场景中具有广泛应用。近年来，以 **扩散模型（Diffusion Models）** 和 **流匹配（Flow Matching / Rectified Flow）** 为代表的迭代式生成范式在生成质量、训练稳定性及模式覆盖率上全面超越了传统生成对抗网络（GAN）和变分自编码器（VAE）。

在骨干网络演进方面，**Diffusion Transformer（DiT）** 将 Vision Transformer 引入扩散生成过程，利用全局自注意力机制替代传统 U-Net 的局部卷积操作，展现出卓越的全局结构建模能力与扩展定律（Scaling Law）特性，已成为新一代视觉生成模型（如 Stable Diffusion 3、Flux、Sora）的主流骨干架构。

### 1.2 单源生成的局限性与多源信息融合的必要性

尽管 DiT 在无条件或单类别条件图像生成中取得了显著进展，但**仅依赖单一高层类别标签（Single-Source Semantic Conditioning）** 进行生成存在明显瓶颈：
1. **空间布局不可控**：仅给出“飞机”或“汽车”等类别标签时，模型无法约束目标的空间位置、姿态与几何轮廓。
2. **外观与光照随机性过强**：单源类别语义缺乏中层色彩布局与背景氛围信息，导致生成结果与期望视觉风格偏差较大。
3. **简单拼接融合的模态冲突**：若直接将多种条件图在输入端进行通道拼接（Channel Concatenation），由于不同模态在频率特性（高频几何边缘 vs. 低频空间色彩）与信息密度上存在显著异构性，静态拼接难以在去噪的不同阶段和不同空间区域动态平衡各模态贡献，容易引发纹理模糊或伪影。

### 1.3 本文研究目标

针对上述问题，本文在公开自然图像数据集 **STL-10（64×64）** 上，提出了一种 **基于自适应跨模态门控的多源条件扩散 Transformer（Multi-Source Conditioned Diffusion Transformer, MS-DiT）**。核心工作包括：
- **多源异构条件构建**：将图像生成分解为三类互补信息源的协同融合——**高层类别语义（Semantic）**、**底层几何边缘结构（Structural Edge）** 与 **中层低频色彩布局（Chromatic Color Layout）**。
- **核心融合模块设计（ACMG-DiT Block）**：在 DiT 骨干网络中引入**双源交叉注意力（Dual-Source Cross-Attention）** 与 **自适应时空门控机制（Adaptive Spatial-Timestep Gating）**，使网络能够依据当前流匹配时间步 $t$ 与局部图像内容，动态分配结构源与色彩源的融合权重。
- **系统消融与多维度特征可视化**：设计 4 组严格对照消融实验，结合 **交叉注意力热力图、门控权重时空演化分析、流匹配去噪轨迹、t-SNE 特征空间分布** 与 **多源解耦可控编辑**，从定量与可解释性两个维度充分验证所提模块的有效性。

---

## 二、核心算法与理论基础

### 2.1 Diffusion Transformer（DiT）骨干架构

DiT 将带噪图像 $x_t \in \mathbb{R}^{C \times H \times W}$ 划分为大小为 $p \times p$ 的不重叠图像块（Patches），通过线性/卷积投影映射为长度为 $N = (H/p) \times (W/p)$、维度为 $D$ 的视觉 Token 序列 $X \in \mathbb{R}^{N \times D}$，并叠加二维正弦-余弦位置编码 $E_{\text{pos}}$。

与标准 ViT 不同，DiT 采用 **adaLN-Zero（Adaptive Layer Normalization with Zero-Initialization）** 将时间步嵌入 $e_t$ 与类别语义嵌入 $e_y$ 注入每一层的归一化层与残差分支：
$$\text{adaLN}(h, c) = (1 + \gamma(c)) \odot \text{LayerNorm}(h) + \beta(c)$$
其中 $c = e_t + e_y$，$\gamma(c), \beta(c)$ 以及残差缩放系数 $\alpha(c)$ 均由零初始化的线性映射生成。这种设计保证网络在训练初期近似恒等映射，极大提升了深层 Transformer 生成模型的收敛稳定性。

### 2.2 Rectified Flow（校正流 / 条件流匹配）生成理论

相比传统 DDPM 弯曲的随机扩散轨迹，**Rectified Flow（Flow Matching）** 直接构建高斯先验噪声 $x_0 \sim \mathcal{N}(0, I)$ 与真实数据样本 $x_1 \sim p_{\text{data}}$ 之间的直线插值路径：
$$x_t = (1 - t) x_0 + t x_1, \quad t \in [0, 1]$$
该直线路径对应的目标瞬时速度场恒为常数向量 $v^*(x_t, t) = \frac{dx_t}{dt} = x_1 - x_0$。训练阶段，神经网络 $v_\theta(x_t, t, \mathcal{C})$ 在多源条件 $\mathcal{C} = \{c_{\text{sem}}, c_{\text{edge}}, c_{\text{color}}\}$ 引导下最小化条件流匹配均方误差（MSE）损失：
$$\mathcal{L}_{\text{FM}}(\theta) = \mathbb{E}_{t \sim \mathcal{U}(0,1),\, x_0 \sim \mathcal{N}(0,I),\, (x_1, \mathcal{C})} \left[ \left\| v_\theta(x_t, t, \mathcal{C}) - (x_1 - x_0) \right\|_2^2 \right]$$
推理生成阶段，仅需从标准高斯噪声 $x_0 \sim \mathcal{N}(0, I)$ 出发，沿常微分方程（ODE）$\frac{dx_t}{dt} = v_\theta(x_t, t, \mathcal{C})$ 使用二阶中点法（Midpoint / RK2）积分至 $t = 1$，即可在较少步数（如 40 步）内高效生成高质量图像：
$$x_{t + \frac{\Delta t}{2}} = x_t + \frac{\Delta t}{2} v_\theta(x_t, t, \mathcal{C}), \qquad x_{t + \Delta t} = x_t + \Delta t \cdot v_\theta\!\left(x_{t + \frac{\Delta t}{2}},\, t + \frac{\Delta t}{2},\, \mathcal{C}\right)$$

---

## 三、方法与模型架构介绍（MS-DiT）

### 3.1 总体架构设计

MS-DiT 的整体计算流程如下图所示。系统以 6 层 DiT Transformer 为主干（隐藏维度 $D=256$，注意力头数 $H=8$，图像块大小 $p=4$，空间 Token 数 $N=16\times 16=256$），通过独立条件分词器（Condition Tokenizer）对多源空间条件编码，并在每个 **ACMG-DiT Block** 中实现动态跨模态交互融合。

```mermaid
flowchart LR
    subgraph Sources["多源输入信息 (Multi-Source Inputs)"]
        S1["Source 1: 类别语义 c_sem\n(10类自然目标标签)"]
        S2["Source 2: 结构边缘 c_edge\n(Sobel梯度 + Laplacian 2×64×64)"]
        S3["Source 3: 色彩布局 c_color\n(8×8低频平滑色彩图 3×64×64)"]
        XT["带噪图像 x_t + 时间步 t\n(3×64×64)"]
    end

    subgraph Encoders["模态编码与分词 (Tokenization)"]
        E1["Class + Sinusoidal\nTimestep Embedder"]
        E2["Structure Tokenizer\n(Conv3x3 + GroupNorm + Patch)"]
        E3["Color Tokenizer\n(Conv3x3 + GroupNorm + Patch)"]
        EX["Image Patch Embedder\n(p=4 -> 256 Tokens + 2D Pos)"]
    end

    subgraph Backbone["ACMG-DiT 骨干网络 (×6 Transformer Blocks)"]
        SA["adaLN-Zero\nMulti-Head Self-Attention"]
        CA1["Cross-Attention\n(Visual → Edge)"]
        CA2["Cross-Attention\n(Visual → Color)"]
        GATE["Adaptive Spatial-Timestep Gate\n(g_edge, g_color = Softmax(MLP([X||c_t])))"]
        FFN["adaLN-Zero\nFeed-Forward MLP"]
    end

    OUT["Unpatchify Final Layer\n预测速度场 v_θ(x_t, t, C)"]

    S1 --> E1
    XT --> E1
    XT --> EX
    S2 --> E2
    S3 --> E3

    EX --> SA
    E1 --> SA
    SA --> CA1
    SA --> CA2
    E2 --> CA1
    E3 --> CA2
    CA1 --> GATE
    CA2 --> GATE
    E1 --> GATE
    GATE --> FFN
    E1 --> FFN
    FFN --> OUT
```

### 3.2 多源互补信息构建

对于每幅归一化至 $[-1, 1]$ 的 RGB 图像 $I \in \mathbb{R}^{3 \times 64 \times 64}$，提取三类解耦的互补信息源：
1. **高层类别语义源（$c_{\text{sem}}$）**：STL-10 的 10 类离散语义标签（`airplane, bird, car, cat, deer, dog, horse, monkey, ship, truck`），训练时以 $10\%$ 概率随机置为空类别（Null Token）以支持无分类器引导（CFG）。
2. **底层几何结构源（$c_{\text{edge}} \in \mathbb{R}^{2 \times 64 \times 64}$）**：对灰度亮度图分别施加 Sobel 梯度幅值算子 $\sqrt{G_x^2 + G_y^2}$ 与二阶 Laplacian 细节算子 $|\nabla^2 I_{\text{gray}}|$，并按单图幅值归一化，精确刻画目标轮廓与高频几何结构而不泄露色彩信息。
3. **中层色彩布局源（$c_{\text{color}} \in \mathbb{R}^{3 \times 64 \times 64}$）**：通过 $8 \times 8$ 自适应平均池化剥离高频纹理与边缘，再经双线性插值平滑上采样至 $64 \times 64$，仅保留区域色调、光照氛围与全局配色方案。

### 3.3 核心模块：自适应跨模态门控扩散块（ACMG-DiT Block）

在第 $l$ 个 ACMG-DiT Block 中，输入视觉 Token 序列 $X^{(l)} \in \mathbb{R}^{B \times N \times D}$ 与条件嵌入 $c_t = e_t + e_y \in \mathbb{R}^{B \times D}$ 依次经过以下三步：

1. **全局视觉自注意力（Self-Attention）**：
   $$\tilde{X} = X^{(l)} + \alpha_{\text{sa}}(c_t) \odot \text{MHSA}\big(\text{adaLN}(X^{(l)}, c_t)\big)$$
2. **双源跨模态交叉注意力与自适应时空门控（Dual-Source Cross-Attention + ACMG）**：
   将视觉特征 $\hat{X} = \text{LN}(\tilde{X})$ 作为 Query，分别与结构 Token $T_{\text{edge}}$ 和色彩 Token $T_{\text{color}}$ 计算多头交叉注意力：
   $$\Delta X_{\text{edge}} = \text{MHCA}(\hat{X}, T_{\text{edge}}, T_{\text{edge}}), \qquad \Delta X_{\text{color}} = \text{MHCA}(\hat{X}, T_{\text{color}}, T_{\text{color}})$$
   随后，引入**时空感知门控网络（Spatial-Timestep Gating Network）**，联合局部视觉 Token 状态 $\hat{X}_i$ 与当前去噪时间步/语义条件 $c_t$，为每个空间位置 $i \in \{1, \dots, N\}$ 动态预测归一化融合权重：
   $$[g_{\text{edge}, i},\, g_{\text{color}, i}] = \text{Softmax}\Big(\text{MLP}_{\text{gate}}\big([\hat{X}_i \,\|\, c_t]\big)\Big), \qquad g_{\text{edge}, i} + g_{\text{color}, i} = 1$$
   最终通过零初始化残差门 $\alpha_{\text{cross}}(c_t)$ 完成自适应多源融合：
   $$X_{\text{fused}} = \tilde{X} + \big(1 + \alpha_{\text{cross}}(c_t)\big) \odot \Big(g_{\text{edge}} \odot \Delta X_{\text{edge}} + g_{\text{color}} \odot \Delta X_{\text{color}}\Big)$$
3. **前馈网络精炼（FFN）**：
   $$X^{(l+1)} = X_{\text{fused}} + \alpha_{\text{mlp}}(c_t) \odot \text{FFN}\big(\text{adaLN}(X_{\text{fused}}, c_t)\big)$$

> [!TIP]
> **模块优势分析**：相比直接通道拼接（`DiT-Concat`），ACMG-DiT 将结构与色彩解耦在独立的交叉注意力通路中，并借助时空自适应门控 $(g_{\text{edge}}, g_{\text{color}})$ 实现了两层动态调节——**在时间维度上**随去噪进程动态切换“先定全局色调、后精修高频轮廓”的权重；**在空间维度上**在物体边缘区域自动提升结构权重、在平滑背景区域提升色彩权重。

---

## 四、实验设置与定量结果分析

### 4.1 公开数据集与实验配置

- **数据集**：**STL-10**（Stanford 公开自然图像数据集，10 类自然目标与场景，共 13,000 张有标签彩色图像）。所有图像双三次缩放至 $64 \times 64$，按类别分层划分为 **10,000 张训练集**（每类 1,000 张）与 **3,000 张严格留出测试集**（每类 300 张）。定量评估在测试集的分层子集（每类 100 张，共 **1,000 张测试样本**）上进行。
- **训练细节**：硬件为单卡 **NVIDIA A100-SXM4-80GB**，启用 `bfloat16` 混合精度加速；优化器采用 `AdamW`（$\text{lr}=3\times 10^{-4}$，余弦退火至 $10^{-5}$，weight decay $=0.01$），Batch Size $= 128$，所有对比模型均统一训练 **60 Epochs**，并维护衰减率为 $0.995$ 的指数移动平均（EMA）权重用于推理采样；采样采用 **40 步二阶 Midpoint ODE 求解器**。
- **评价指标**：全面涵盖像素/结构保真度、条件一致性与特征分布真实感 6 项指标：
  1. **PSNR (dB) ↑** 与 **SSIM ↑**：生成图像与真实目标图像的峰值信噪比与结构相似性；
  2. **Edge-r ↑（边缘一致性）**：生成图像与目标图像 Sobel 边缘图的皮尔逊相关系数；
  3. **Color-MAE ↓（色彩保真误差）**：生成图像与目标图像 $8 \times 8$ 低频色彩布局的 L1 误差；
  4. **FFD ↓（Fréchet Feature Distance）**：基于在 STL-10 真实训练集上独立训练的 4 层 CNN 特征提取器（真实测试集分类准确率达 `66.80%`）计算的真实与生成特征分布 Fréchet 距离（类似 FID，无外部权重依赖）；
  5. **CAS (%) ↑（Classification Accuracy Score）**：使用上述独立分类器对生成图像进行类别识别的准确率，衡量生成图像的语义可辨识度。

### 4.2 消融实验对比设计

为严格验证多源信息与所提 ACMG 融合模块的贡献，构建 4 组共享相同 DiT 骨干超参数（`depth=6, dim=256, heads=8, patch=4`）的对照模型：
- **`DiT-Semantic`**：仅输入高层类别语义的单源 DiT 基线（采样时使用 CFG=2.0）。
- **`DiT-Sem+Edge`**：融合类别语义 + 边缘结构的双源 Cross-Attention DiT。
- **`DiT-Concat`**：同时融合全部三源信息，但采用输入端通道拼接（`3+2+3=8` 通道）的基线融合方法。
- **`MS-DiT`（本文方法）**：完整双源交叉注意力 + 自适应时空门控融合（ACMG-DiT）。

### 4.3 定量实验结果对比

| 模型配置 | 融合方式 | 参数量 | PSNR (dB) ↑ | SSIM ↑ | Edge-r ↑ | Color-MAE ↓ | FFD ↓ | CAS (%) ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `DiT-Semantic`（单源基线） | 仅类别语义 (adaLN) | 7.36M | 9.81 | 0.1650 | 0.0526 | 0.2243 | 2.44 | 74.80* |
| `DiT-Sem+Edge`（双源） | 语义 + 边缘交叉注意力 | 9.47M | 11.97 | 0.3350 | 0.8345 | 0.1758 | 4.37 | 52.80 |
| `DiT-Concat`（三源基线） | 三源早期通道拼接 | 7.38M | 21.85 | 0.6875 | 0.9211 | 0.0160 | 1.24 | 63.20 |
| **`MS-DiT`（本文提出）** | **双源交叉注意力 + ACMG 门控** | **11.58M** | **22.16** | **0.6996** | **0.9227** | **0.0105** | **0.93** | **64.20** |

> *注：`DiT-Semantic` 在采样时启用了 CFG=2.0 以增强类别原型特征，因此分类器打分（CAS=74.80%）偏高，但其生成结果与目标图像的空间和色彩毫无对齐（PSNR 仅 9.81 dB，Edge-r 仅 0.0526）；在所有多源可控生成模型（CFG=1.0）中，本文 `MS-DiT` 的 CAS 达到 **64.20%**，最接近真实 STL-10 测试集上限（**66.80%**）。*

![Quantitative Ablation Study and Loss Curves](outputs/figures/fig2_ablation_and_curves.png)

### 4.4 定量结果深度分析

1. **多源互补信息的巨大增益**：从 `DiT-Semantic` 到 `DiT-Sem+Edge`，引入结构边缘源使边缘一致性 Edge-r 从 `0.0526` 跃升至 `0.8345`（+0.7819），SSIM 翻倍（`0.1650 -> 0.3350`）；进一步引入色彩布局源后，PSNR 暴增超过 **+10 dB**（`11.97 -> 22.16 dB`），SSIM 跃升至 `0.6996`，充分证明了“语义 + 结构 + 色彩”三源信息的高度互补性。
2. **ACMG 融合模块显著优于简单通道拼接**：对比使用完全相同三源输入的 `DiT-Concat` 与本文 `MS-DiT`，`MS-DiT` 在全部 6 项指标上实现全面超越：
   - **分布真实感大幅提升**：Fréchet Feature Distance（FFD）由 `1.24` 降至 **`0.93`**（相对降低 **25.0%**）；
   - **色彩还原精度显著提高**：Color-MAE 由 `0.0160` 降至 **`0.0105`**（相对降低 **34.4%**）；
   - **像素与结构双优**：PSNR 提升 `+0.31 dB`（`21.85 -> 22.16 dB`），SSIM 提升 `+0.0121`（`0.6875 -> 0.6996`），语义识别率 CAS 提升 `+1.00%`（`63.20% -> 64.20%`）。

---

## 五、特征可视化与模块有效性分析

为直观验证所提多源融合方法及 ACMG-DiT 模块的内部工作机制，本节从生成画质对比、跨模态注意力分布、自适应门控时空演化、流匹配去噪轨迹、t-SNE 特征空间分布及多源解耦可控编辑六个维度开展可视化分析。

### 5.1 多源生成定性效果对比

![Qualitative Multi-Source Controllable Image Generation Comparison](outputs/figures/fig1_generation_gallery.png)

如图所示，跨 8 个不同 STL-10 自然类别（飞机、鸟类、汽车、猫、狗、马、轮船、卡车）的留出测试集生成结果清晰地展现了各方法的差异：
- **`DiT-Semantic`**：仅能生成模糊的类别抽象纹理，空间布局与真实目标完全无关。
- **`DiT-Sem+Edge`**：能够准确还原飞机机身、小狗轮廓与轮船船体等几何边界，但由于缺乏色彩源约束，生成的背景和物体色调往往与真实场景偏差较大（如将蓝天绿草渲染成灰红色）。
- **`DiT-Concat`**：虽能同时保留轮廓与大致色调，但在高频细节处（如飞机的机翼与登机桥、轮船的船身、汽车车轮与猫的面部纹理）存在轻微的块状模糊与色彩串扰。
- **`MS-DiT`（本文方法）**：生成的图像边缘锐利、色彩过渡自然且纹理细腻，与真实 STL-10 图像在几何结构与光影氛围上均高度吻合。

### 5.2 Transformer 自注意力与双源交叉注意力可视化

![Self-Attention vs Dual-Source Cross-Modal Attention Maps](outputs/figures/fig3_cross_attention_maps.png)

对 MS-DiT 末层在去噪中后期（$t=0.70$）的注意力权重进行空间投影可视化（$16 \times 16$ Token 网格），可以清晰观察到三类注意力通路的**功能解耦与互补分工**：
- **自注意力（Self-Attention）**：高度聚焦于前景主体目标的核心语义区域（如飞机机身与机翼交叉处、轿车车身中部、猫的面部与马的躯干），负责维持全局对象一致性。
- **结构边缘交叉注意力（Cross-Attn: Edge）**：响应集中在目标的边界轮廓及高梯度转折区域，主动从结构源中检索精确的几何约束信息。
- **色彩布局交叉注意力（Cross-Attn: Color）**：呈现出大面积的平滑区域响应（例如清晰区分开“飞机主体”与“四周蓝天背景”，或“马身”与“背景围栏”），负责将低频配色与环境光照注入视觉 Token。

### 5.3 自适应跨模态门控（ACMG）的时空动态演化分析

![Adaptive Cross-Modal Gating Timestep and Spatial Analysis](outputs/figures/fig4_adaptive_gate_dynamics.png)

图 4 揭示了所提 **ACMG 自适应门控模块** 在时间与空间两个维度上的物理可解释性：
1. **时间维度的动态权重迁移（图 4a）**：在 64 张测试图像上的统计曲线表明，随着流匹配时间步从纯噪声（$t=0.05$）推进至清晰图像（$t=0.95$），结构门控权重 $g_{\text{edge}}$ 从 **`0.6753`** 单调上升至 **`0.7497`**，而色彩门控权重 $g_{\text{color}}$ 从 **`0.3247`** 平滑下降至 **`0.2503`**。这一规律高度符合人类视觉与扩散生成的“由粗到细（Coarse-to-Fine）”机理——**前期更依赖色彩源确立全局基调与背景氛围，后期则将权重向结构源倾斜以精修锐利的物体边缘和细节纹理**。
2. **空间维度的自适应感知（图 4b）**：底部的 $16 \times 16$ 空间门控热力图直观勾勒出了飞机剪影、汽车车身、马匹轮廓与海天分界线，证明门控网络并非对整幅图像施加均一标量，而是实现了像素/块级的精细自适应模态加权。

### 5.4 Rectified Flow 去噪生成轨迹可视化

![MS-DiT Rectified Flow Denoising Trajectory](outputs/figures/fig5_denoising_trajectory.png)

图 5 展示了 `MS-DiT` 从标准高斯白噪声（$t=0.00$）经 40 步二阶中点 ODE 积分演化至最终图像（$t=1.00$）的完整轨迹：在 $t=0.20$ 时便已快速确立主体的空间位置与整体色彩分布；在 $t=0.40 \sim 0.60$ 阶段物体结构轮廓迅速清晰；在 $t=0.80 \sim 1.00$ 阶段高频细节与材质光泽完成最终收敛，充分体现了 Rectified Flow 直线路径的高效性与稳定性。

### 5.5 生成特征空间 t-SNE 可视化分析

![t-SNE Feature Space Visualization](outputs/figures/fig6_tsne_feature_space.png)

将独立 CNN 特征提取器在 1,000 张生成测试图像上提取的 256 维高层语义特征经 t-SNE 降维至二维平面，并计算聚类紧致度指标（Silhouette Score 轮廓系数 ↑ 与 Davies-Bouldin Index ↓）：
- 在相同三源输入条件下，**`MS-DiT` 的特征空间轮廓系数（`0.0279`）高于 `DiT-Concat`（`0.0253`），Davies-Bouldin 指数更低（`3.5824` vs. `3.7078`）**，说明经过 ACMG 跨模态融合生成的图像不仅在像素级更逼真，其高层语义表征的类内紧致度与类间可分性也优于简单拼接基线。
- （`DiT-Semantic` 虽因 CFG=2.0 强引导产生了较高轮廓系数 `0.0880`，但这是以牺牲样本多样性与空间可控性、坍缩向单一类别模板为代价的。）

### 5.6 多源解耦可控图像编辑演示

![Disentangled Multi-Source Control Demo](outputs/figures/fig7_disentangled_control.png)

为验证模型真正学会了多源信息的解耦融合而非简单记忆原图，我们在推理阶段**固定目标的几何结构边缘源（汽车、飞机、轮船、马）与类别语义，替换为 4 组完全不同的外部色彩布局源**。从图 7 可以看出，`MS-DiT` 在严格保持原目标几何轮廓与姿态不变的前提下，成功将 4 种迥异的色调风格（暖沙蓝、复古棕灰、暗调红蓝、冷调海蓝）自然迁移到生成图像中，展现出出色的多源解耦可控生成能力。

---

## 六、结论与展望

### 6.1 结论

本文围绕“以 Transformer 为骨干网络，通过多源信息融合解决计算机视觉任务并开展特征可视化验证”的要求，设计并实现了面向多源可控图像生成的 **MS-DiT（基于自适应跨模态门控的扩散 Transformer）**，在公开自然图像数据集 **STL-10（64×64）** 上完成了端到端训练、消融对比与可视化分析。主要结论如下：
1. **三源互补融合显著提升可控生成质量**：相较于单源语义 DiT（PSNR `9.81 dB`、SSIM `0.1650`）与双源语义+边缘 DiT（PSNR `11.97 dB`、SSIM `0.3350`），融合高层语义、底层边缘结构与中层色彩布局后，生成质量实现跨越式提升（PSNR 达 **`22.16 dB`**，SSIM 达 **`0.6996`**，边缘一致性达 **`0.9227`**）。
2. **ACMG 跨模态门控机制有效解决异构模态冲突**：相比简单通道拼接（`DiT-Concat`），本文提出的双源交叉注意力 + 自适应时空门控（ACMG-DiT）在分布真实感 FFD 上降低 **25.0%**（`1.24 -> 0.93`），色彩误差 Color-MAE 降低 **34.4%**（`0.0160 -> 0.0105`），且在 PSNR、SSIM、Edge-r 与 CAS 指标上全面占优。
3. **特征可视化充分印证模块物理可解释性**：交叉注意力热力图验证了结构通路与色彩通路的明确分工；自适应门控动态分析揭示了去噪过程“前期重全局色调、后期重精细轮廓”的权重演化规律（$g_{\text{edge}}: 0.675 \to 0.750$）；多源替换编辑实验进一步证明了模型具备良好的结构-色彩解耦控制能力。

### 6.2 未来展望

后续工作可从以下方向进一步拓展：
- **潜空间高分辨率扩展**：结合预训练 VAE 将 MS-DiT 迁移至潜空间（Latent Diffusion），以较低计算开销支持 $256 \times 256$ 或 $512 \times 512$ 高清多源图像生成；
- **引入线性复杂度 Mamba 混合骨干**：探索在深层高分辨率 Token 序列中结合 Vision Mamba（SSM）与 Transformer 交叉注意力，进一步降低长序列自注意力的二次计算复杂度；
- **拓展自然语言与深度图等更多源条件**：将 CLIP 文本特征或单目深度估计图接入 ACMG 门控网络，实现更通用的开放世界多模态可控图像生成。

---

## 附录：项目代码结构与复现说明

完整方案代码位于 `/home/temp/xiangsi/ms_dit_gen/`，目录结构清晰、模块解耦：
- `ms_dit_gen/data.py`：STL-10 数据集加载、分层划分与多源条件提取（Sobel/Laplacian 边缘 + 8×8 低频色彩布局）。
- `ms_dit_gen/model.py`：DiT 骨干网络、ConditionTokenizer、ACMG-DiT Block（双源交叉注意力 + 自适应时空门控）及 4 种消融模式实现。
- `ms_dit_gen/metrics.py`：PSNR、SSIM、边缘一致性、色彩误差及独立 CNN 特征评估器（FFD & CAS）。
- `ms_dit_gen/train_and_eval.py`：Rectified Flow 训练流程、EMA 权重维护、40 步 Midpoint ODE 采样与全套消融评估脚本。
- `ms_dit_gen/visualize.py`：自动生成上述全部 7 张高分辨率实验与特征可视化图表。

**GitHub 项目地址：** [https://github.com/a5577/ms_dit_gen](https://github.com/a5577/ms_dit_gen)
