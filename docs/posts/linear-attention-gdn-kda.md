---
title: "线性注意力的原理与优化思路：以 GDN 和 KDA 为例"
description: "从固定大小的状态矩阵到门控、分块推导与算子优化。"
sidebar: false
aside: right
outline: [2, 2]
pageClass: asb-reading
editLink: false
lastUpdated: false
tags: [model-architecture, operators]
---

<div class="asb-story-header">
  <div class="asb-story-breadcrumb"><a href="./index.md">← 返回文章列表</a></div>
  <h1 id="linear-attention-gdn-kda" tabindex="-1">线性注意力的原理与优化思路：以 GDN 和 KDA 为例</h1>
  <p class="asb-story-subtitle"><strong>从固定大小的状态矩阵到门控、分块推导与算子优化。</strong></p>
</div>

自回归解码时，标准 Attention 要为每个新 token 读取此前缓存的 Key 和 Value。序列越长，KV Cache 越大，每步读取的数据也越多。GDN 和 KDA 用一个大小与序列长度无关的矩阵来保存历史的摘要。每来一个 token，就更新这个矩阵，再从更新后的状态读出结果。

GDN 和 KDA 都用门控衰减旧状态，再根据预测值与当前 Value 的差来修正状态。逐 token 更新时，每一步都依赖上一步的结果，直接执行会限制并行度。下文先推导状态更新，再看怎样把递推改写成分块矩阵计算，以及这种改写为 NPU 的数据搬运和流水调度带来哪些优化机会。

推导以每个注意力头的 $Q,K,V$、衰减和更新系数为已知输入，集中说明注意力核心的前向计算。

## 一、从完整历史到固定状态

### 1.1 标准 Attention 的历史访问成本

忽略 batch 和 head，令

$$
Q,K\in\mathbb{R}^{N\times d_k},\qquad V\in\mathbb{R}^{N\times d_v}.
$$

标准缩放点积 Attention 写成

$$
O=\mathrm{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V.
$$

自回归场景还需要因果 mask。全序列计算中的分数关系规模随 $N^2$ 增长；即使 FlashAttention 不显式把整个分数矩阵写回显存，计算依赖仍然存在。解码时保留的 KV cache 随历史增长，每个新 token 需要访问对应的历史 KV。

可以把 Query 理解成查询条件、Key 理解成匹配特征、Value 理解成要取出的内容。模型可以根据当前问题查询历史，但持续增长的记录会增加计算和访存压力。

### 1.2 线性注意力怎样用固定大小的状态读取历史

一次注意力计算可以先问两个问题：**跟当前 Query 有关的是哪些内容？这些内容要取多少？** 在全量 Softmax Attention 中，当前 Query 和每个可见位置的 Key 打分，Softmax 把分数变成权重，再用权重对各位置的 Value 做加权和。Key 提供的是匹配特征，不是位置编号；Softmax 也不是硬筛选，它会给所有未被遮住的位置分配权重。

线性注意力换了一个思路：**先把历史累积进 H，等 Query 来了再读。** 先看不带 Softmax 的点积加权。省略 batch 和 head 维度，设当前 Query 能看到 N 个 token：K 的形状是 N × dₖ，V 的形状是 N × dᵥ。计算 KᵀV 时沿这 N 个位置求和，得到形状为 dₖ × dᵥ 的 H；序列维度 N 不在 H 里。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 520px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大图片：整段可见前缀的 K 为 N × d_k，V 为 N × d_v，K 转置乘 V 沿 N 求和，得到 d_k × d_v 的 H"><img width="520" height="194" src="../public/diagrams/linear-attention-gdn-kda/linear-state-shape.svg" alt="整段可见前缀的 K 为 N × d_k，V 为 N × d_v，K 转置乘 V 沿 N 求和，得到 d_k × d_v 的 H" loading="lazy" /></button></div>
  <figcaption><div align="center">整段的 K 是 N × dₖ，V 是 N × dᵥ。KᵀV 沿 N 求和，得到 dₖ × dᵥ 的状态 H。</div></figcaption>
</figure>
</div>

因果注意力中，每个位置只使用自己能看到的前缀。不必为下一个位置重新计算整段的 KᵀV，只要把新 token 的贡献加到 H 上。这个过程中，H 不增加行或列：

$$
\begin{aligned}
H_t&=H_{t-1}+k_t^\top v_t, \\
H_{-1}&=0.
\end{aligned}
$$

当前 Query 来了，直接乘 H。展开后可以看到，这与先把当前 Query 和每条 Key 做点积，再对各条 Value 加权求和，得到的是同一个结果：

$$
\begin{aligned}
q_tH_t &=q_t\left(\sum_{i=0}^{t}k_i^\top v_i\right)\\
      &=\sum_{i=0}^{t}(q_tk_i^\top)v_i.
\end{aligned}
$$

这个例子只说明为什么能先写 H、再用 Query 读。它没有复现标准 Softmax：标准 Softmax 对每个点积取指数后再归一化，不能按上面的方式直接移括号。需要做归一化的线性注意力还会另外累积一份状态，用于计算分母。

GDN 和 KDA 也先更新状态再读取，但写入不只是相加：它们先衰减旧状态，再用预测误差修正它。读出时用当前 Query 乘更新后的 H，再乘模型规定的缩放系数，不使用上述归一化分母：

$$
o_t=s\thinspace q_tH_t.
$$

下文采用行向量约定。单个 token 的 Query、Key 和 Value 都是行向量；状态矩阵的行对应 Key 通道，列对应 Value 通道：

$$
\begin{aligned}
q_t,k_t &\in \mathbb{R}^{1\times d_k},\\
v_t &\in \mathbb{R}^{1\times d_v},\\
H_t &\in \mathbb{R}^{d_k\times d_v}.
\end{aligned}
$$

**「线性」说的是整段序列的计算量。** 设序列长为 $N$，固定每头的 Key 和 Value 维度，只比较注意力核心。全量因果 Softmax 注意力的第 1 个 Query 看 1 个位置，第 2 个看 2 个，第 $N$ 个看 $N$ 个。一共要计算 $1+2+\cdots+N=N(N+1)/2$ 对 Query–Key 分数，所以整段计算量是 $O(N^2)$。

GDN 和 KDA 则从上一份 $H$ 出发，用当前 token 更新一次，再用 Query 读出。不论这是第 10 个还是第 10,000 个 token，读写的都是一个 $d_k\times d_v$ 矩阵，不需要重新扫描历史。每步的计算量由头维度决定，对序列长度来说是 $O(1)$；一共更新 $N$ 次，所以整段是 $O(N)$。第 3 节会把多次更新合到块里做；块大小固定时，块数仍随序列长度线性增长。

**$H$ 大小固定，说的是解码时保留的历史状态。** 每条序列、每层、每个状态头只需保留当前这份 $H$，而不是为每个历史 token 单独缓存一组 K/V。序列长度翻倍，GDN/KDA 的核心计算量约翻倍，但这份矩阵不会变大。这不意味着整次前向只做一次更新，也不意味着训练时保存的中间激活不随长度增长。

### 1.3 固定状态需要遗忘，也需要修正

前面的线性注意力例子只做加法：新的外积写进矩阵后，旧贡献不会随时间衰减，写入时也不检查状态是否已经能预测当前 Value。GDN 和 KDA 在状态更新里加入了两个机制：

- **遗忘**：过时内容应当衰减，避免无限累积。
- **修正**：如果旧状态已经能预测当前信息，就不必重复写入；预测错误时，需要写入修正量。

GDN 与 KDA 将门控遗忘和 Delta 更新结合起来，主要差别在于遗忘的粒度。

## 二、GDN/KDA 的逐 token 更新

### 2.1 标量遗忘与逐通道遗忘

GDN 使用每个 token、每个相关 head 的标量衰减：

$$
\widetilde H_t=\alpha_tH_{t-1},\qquad 0\lt \alpha_t\lt 1.
$$

KDA 将其细化到 Key 通道。用对数域参数表示衰减：

$$
\begin{aligned}
\gamma_t &\in\mathbb{R}^{d_k},\qquad \gamma_{t,r}\le0,\\
D_t &=\mathrm{diag}(e^{\gamma_t}),\\
\widetilde H_t &=D_tH_{t-1}.
\end{aligned}
$$

左乘 $D_t$ 表示对本篇 $H_t$ 约定中的不同行衰减。若换用转置后的状态定义，公式的左右位置也要随之调整。

这里的「Key 通道」是单个头的 Key 向量中一个分量。以 Kimi Linear 48B-A3B-Instruct 为例，KDA 层有 32 个头，每头的 Key 和 Value 都是 128 维。一个 token 的 Key 投影先输出 4096 个数（32 × 128），再拆成 32 个 128 维向量。

每个头的状态矩阵 H 是 128 行、128 列。每来一个 token，KDA 为每个头计算 128 个衰减系数：第 1 个缩放 H 的第 1 行，第 2 个缩放第 2 行，以此类推。同一行的 128 个元素共用一个系数。相比之下，GDN 每头只用一个系数缩放整个矩阵。

128 是模型配置指定的头维度，不由序列长度决定，也不必等于隐藏维度除以头数。头数和 Value 维度不变时，Key 维度越大，H 的行越多，每步更新和读取的成本也越高。

<div align="center">

| 维度 | GDN | KDA |
| --- | --- | --- |
| 遗忘系数 | 每头一个标量 | 每头一个向量 |
| 遗忘粒度 | 整个状态统一缩放 | Key 通道分别缩放 |
| 状态更新 | 衰减后执行 Delta 写回 | 衰减后执行 Delta 写回 |
| 实现关注点 | 标量累计衰减 | 通道累计衰减与更多中间计算 |

</div>

连续衰减的乘积可以写成对数域的和：

$$
\prod_{i=0}^{C-1}D_i
=\mathrm{diag}\left(\exp\left(\sum_{i=0}^{C-1}\gamma_i\right)\right).
$$

这有利于构造 Chunk 内累计衰减。指数保证数学上的正值，实际低精度运算仍要处理下溢和数值范围。

### 2.2 Delta 规则：先预测，再写回残差

预测、残差、状态更新与输出分别为：

$$
\widehat v_t=k_t\widetilde H_t,\qquad z_t=v_t-\widehat v_t,
$$

$$
\begin{aligned}
H_t&=\widetilde H_t+\beta_tk_t^\top z_t, \\
o_t&=s\thinspace q_tH_t.
\end{aligned}
$$

 $\beta_t$ 决定本次修正强度。其范围和参数化应以具体模型为准；本文的直观示例取 $0\le\beta_t\le1$ 。门控与更新系数通常由模型计算并学习，不是实现算子时随意选择的调优参数。

在简单外积累加的记忆中，查询具有如下形式：

$$
k_t\left(\sum_jk_j^\top v_j\right)
=\sum_j(k_tk_j^\top)v_j.
$$

若 Key 归一化，点积可解释为余弦相似度。这个等式帮助理解关联查询；GDN/KDA 的实际历史传播还要计入遗忘和残差修正。

例如，若状态已经能预测某条信息，则 $z_t$ 很小，重复写入也很弱；若预测与当前 Value 不符，残差将引导状态修正。语义通常分布在多个特征维度上，不能把一个通道机械理解成一个事实槽。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 640px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大图片：H 状态矩阵的通道衰减、残差外积与写回示例"><img width="1120" height="790" src="../public/diagrams/linear-attention-gdn-kda/state-matrix-example.svg" alt="H 状态矩阵的通道衰减、残差外积与写回示例" loading="lazy" /></button></div>
  <figcaption><div align="center">H 状态矩阵的通道衰减、残差外积与写回示例</div></figcaption>
</figure>
</div>

图中采用两行两列状态展示一次完整更新。每行对应一个 Key 通道，每列对应一个 Value 通道；先按行衰减，再由当前 Key 与预测残差构造写回外积。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 570px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大图片：门控、预测与 Delta 写回的数据依赖"><img width="960" height="520" src="../public/diagrams/linear-attention-gdn-kda/state-update.svg" alt="门控、预测与 Delta 写回的数据依赖" loading="lazy" /></button></div>
  <figcaption><div align="center">门控、预测与 Delta 写回的数据依赖</div></figcaption>
</figure>
</div>

### 2.3 Delta 写回为什么是这个形式

将衰减后的状态记为 $\widetilde H_t$ ，固定当前 $k_t,v_t$ ，考虑单步关联记忆的重建损失：

$$
\ell_t(H)=\frac12\lVert k_tH-v_t\rVert_2^2.
$$

其矩阵梯度与 $H$ 同形状：

$$
\nabla_H\ell_t(H)=k_t^\top(k_tH-v_t).
$$

在 $\widetilde H_t$ 上做一步步长为 $\beta_t$ 的梯度更新：

$$
\begin{aligned}
H_t&=\widetilde H_t-\beta_t k_t^\top(k_t\widetilde H_t-v_t) \\
&=\widetilde H_t+\beta_t k_t^\top z_t.
\end{aligned}
$$

这里的“学习率”描述状态的在线更新，不是外层训练优化器的学习率。这也解释了为什么写回的是预测残差，而不是无条件累加整个 Value。

### 2.4 把一步更新写成仿射变换

代入残差可得：

$$
\begin{aligned}
H_t&=(I-\beta_tk_t^\top k_t)D_tH_{t-1} \\
&\quad+\beta_tk_t^\top v_t.
\end{aligned}
$$

记

$$
\begin{aligned}
T_t&=(I-\beta_tk_t^\top k_t)D_t, \\
G_t&=\beta_tk_t^\top v_t,
\end{aligned}
$$

就有 $H_t=T_tH_{t-1}+G_t$ 。这里 $T_t\in\mathbb{R}^{d_k\times d_k}$ ， $G_t$ 与状态同形状。矩阵乘法的顺序不能任意交换。

下一节先把块内残差整理成三角系统。第四节再回到这种仿射表示，说明状态如何在块与块之间传递。

## 三、Chunk 化：从残差递推到三角求解

### 3.1 固定符号、边界与维度

严格逐 token 更新会产生长依赖链。长序列 prefill 或训练中，可以将 $C$ 个 token 组成一块，转成块内矩阵计算与块间状态传播。 $C=64$ 表示一次组织 64 个 token，不表示 FLOPs 自动减少 64 倍。

从 Chunk 入口开始，第 0 个 token 先读取入口状态并写回残差，第 1 个 token 再读取更新后的状态。依此推进，最后一次写回得到出口状态。展开递推时，可以把当前位置看到的信息拆成两部分：衰减后的入口状态，以及块内更早位置的写入。

一个 Chunk 内的编号为 $i=0,\ldots,C-1$ ，入口为 $H_{-1}=h_{\mathrm{entry}}$ 。为避免连乘边界含混，定义

$$
\begin{aligned}
R_{i:j}&=D_iD_{i-1}\cdots D_j\quad(i\ge j), \\
R_{i:i+1}&=I,\qquad P_i=R_{i:0}.
\end{aligned}
$$

所有 $D_i$ 都是对角矩阵，但与 $k_j^\top k_j$ 一般不可交换。以下展开只将**纯衰减**归入 $R$ ，不将 Delta 因子混进去。

- $q_i,k_i$ 是 $1\times d_k$；$v_i,z_i$ 是 $1\times d_v$。它们分别是行向量输入和真实残差。
- $H_i,h_{\mathrm{entry}}$ 是 $d_k\times d_v$，表示状态。
- $D_i,R_{i:j},P_i$ 是 $d_k\times d_k$，表示对角衰减及累计传播。
- $B,Z,\mathcal V$ 是 $C\times d_v$，按 token 堆叠。
- $E,U$ 是 $C\times d_k$，表示 Key、Query 的入口传播系数。
- $L,M,S_\triangle$ 是 $C\times C$，表示块内系数与三角系统逆。
- $W$ 是 $d_k\times C$，表示残差向出口状态写回的系数。

此处 $U,M,W$ 按本节定义使用，第三节末会给出与论文符号的对应关系。

### 3.2 先展开状态，再推导残差系数

从 $H_i=D_iH_{i-1}+\beta_i k_i^\top z_i$ 开始展开前两个位置：

$$
H_0=D_0h_{\mathrm{entry}}+\beta_0k_0^\top z_0,
$$

$$
\begin{aligned}
H_1&=D_1D_0h_{\mathrm{entry}} \\
&\quad+D_1\beta_0k_0^\top z_0+\beta_1k_1^\top z_1.
\end{aligned}
$$

据此对 $i$ 归纳可得

$$
\begin{aligned}
H_i&=P_ih_{\mathrm{entry}} \\
&\quad+\sum_{j=0}^{i}R_{i:j+1}\thinspace \beta_jk_j^\top z_j.
\end{aligned}
$$

归纳时，将 $H_{i-1}$ 左乘 $D_i$ ，再加当前写入项即可；最后一项 $j=i$ 的 $R_{i:i+1}=I$ ，因此当前残差写入不会再经过当前 $D_i$ 衰减。

预测发生在当前写入之前，所以应代入 $\widetilde H_i=D_iH_{i-1}$ ，不是直接代入更新后的 $H_i$ ：

$$
\begin{aligned}
\widetilde H_i&=P_ih_{\mathrm{entry}} \\
&\quad+\sum_{j\lt i}R_{i:j+1}\thinspace \beta_jk_j^\top z_j.
\end{aligned}
$$

进而

$$
\begin{aligned}
z_i&=v_i-k_i\widetilde H_i \\
&=\underbrace{v_i-k_iP_ih_{\mathrm{entry}}}_{b_i} \\
&\quad-\sum_{j\lt i}\underbrace{(k_iR_{i:j+1}\beta_jk_j^\top)}_{L_{ij}}z_j.
\end{aligned}
$$

由此定义

$$
L_{ij}=\begin{cases}
k_iR_{i:j+1}\,\beta_jk_j^\top,&j\lt i,\\
0,&j\ge i.
\end{cases}
$$

 $L_{ij}$ 是标量。这里出现的是历史写入强度 $\beta_j$ ，因为 $Z$ 保存未乘写入强度的原始残差；后面改用加权残差时， $\beta$ 的位置会变化。

### 3.3 堆叠成单位下三角系统

前三个位置的等式是

$$
\begin{aligned}
z_0&=b_0, \\
z_1&=b_1-L_{10}z_0, \\
z_2&=b_2-L_{20}z_0-L_{21}z_1.
\end{aligned}
$$

即

$$
\begin{bmatrix}
1&0&0\\
L_{10}&1&0\\
L_{20}&L_{21}&1
\end{bmatrix}
\begin{bmatrix}z_0\\
z_1\\
z_2\end{bmatrix}
=\begin{bmatrix}b_0\\
b_1\\
b_2\end{bmatrix}.
$$

矩阵的第几行，就对应第几个 token 的残差方程。对角线的 1 来自当前残差本身，对角线以下的系数表示更早位置的写入影响。

一般地，定义 $E_{i,:}=k_iP_i$ 、 $\mathcal V_{i,:}=v_i$ ，有

$$
\begin{aligned}
B&=\mathcal V-Eh_{\mathrm{entry}}, \\
(I+L)Z&=B, \\
Z&=S_\triangle B, \\
S_\triangle&=(I+L)^{-1}.
\end{aligned}
$$

严格下三角 $C\times C$ 矩阵满足 $L^C=0$ ，因此还有有限展开

$$
\begin{aligned}
S_\triangle&=I-L+L^2-\cdots \\
&\quad+(-1)^{C-1}L^{C-1}.
\end{aligned}
$$

这证明了代数上的可逆性，**不保证数值条件良好**，也不建议按该级数直接实现。真实内核可以使用前向替换、分块三角求解、UT 重排等方法。把递推写成三角系统，也不是让所有残差突然彼此独立，而是为分块和矩阵化提供新的计算形式。

### 3.4 出口状态：纯衰减与残差写入相加

令 $P=P_{C-1}$ ，并按列构造

$$
W_{:,j}=R_{C-1:j+1}\thinspace \beta_jk_j^\top.
$$

对状态展开式取 $i=C-1$ ：

$$
h_{\mathrm{next}}=Ph_{\mathrm{entry}}+WZ.
$$

第一项的 $P$ 只有纯衰减；Delta 对入口状态的影响已经藏在 $Z=S_\triangle(\mathcal V-Eh_{\mathrm{entry}})$ 中。若把此处 $P$ 换成完整单步转移 $T_i$ 的连乘，同时保持相同的 $WZ$ ，就会重复计算修正。

### 3.5 输出：包含当前 token 的下三角系数

将状态展开式左乘 $s q_i$ ：

$$
\begin{aligned}
&o_i=s\Biggl(q_iP_ih_{\mathrm{entry}} \\
&\quad+\sum_{j\le i}q_iR_{i:j+1}\thinspace \beta_jk_j^\top z_j\Biggr).
\end{aligned}
$$

定义 $U_{i,:}=q_iP_i$ ，并令

$$
M_{ij}=\begin{cases}
q_iR_{i:j+1}\,\beta_jk_j^\top,&j\le i,\\
0,&j\gt i,
\end{cases}
$$

得到

$$
O=s\left(Uh_{\mathrm{entry}}+MZ\right).
$$

输出有两路贡献：Query 读取经累计衰减的入口状态，再叠加块内截至当前位置的残差写入。两路贡献相加后统一乘输出缩放系数。

 $L$ 是**严格下三角**，因为预测只包含历史写入； $M$ 是**含对角线的下三角**，因为输出读取已经写入当前 token 的 $H_i$ 。特别地， $M_{ii}=\beta_iq_ik_i^\top$ 。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 650px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大图片：残差系数 L 与输出系数 M 的因果三角结构"><img width="1120" height="640" src="../public/diagrams/linear-attention-gdn-kda/causal-triangles.svg" alt="残差系数 L 与输出系数 M 的因果三角结构" loading="lazy" /></button></div>
  <figcaption><div align="center">残差系数 L 与输出系数 M 的因果三角结构</div></figcaption>
</figure>
</div>

横轴是历史写入位置，纵轴是当前计算位置。预测当前 Value 时尚未写入当前残差，因此 L 的对角线为零；输出读取已经完成当前写入的状态，因此 M 保留对角线。

这里 $M$ 未吸收 $s$ ，所以两项都要缩放。若实现把缩放提前乘进 Query，就要同步修改 $U$ 和 $M$ 。本文 $s$ 在一次算子调用中为常量，逐 token 不同缩放需要对应的对角矩阵。

### 3.6 从残差系统到 WY/UT 表示

为了与 [Kimi Linear 第 3.1 节](https://arxiv.org/html/2510.26692v1#S3.SS1)的计算形式对应，先区分累计衰减、Key 因子和加权残差。

设累计衰减行向量为 $p_i=\exp(\sum_{r=0}^{i}\gamma_r)$ ， $P_i=\mathrm{diag}(p_i)$ 。在所有 $p_{i,r}\gt 0$ 的实数条件下，定义逐元素缩放

$$
\begin{aligned}
\widetilde k_i&=k_i\odot p_i, \\
\overline k_i&=k_i\oslash p_i, \\
\widetilde q_i&=q_i\odot p_i.
\end{aligned}
$$

于是 $R_{i:j+1}=\mathrm{diag}(p_i\oslash p_j)$ 。令

$$
\begin{aligned}
\Lambda&=\mathrm{StrictTril}(\widetilde K\overline K^\top), \\
\Delta&=\mathrm{diag}(\beta_0,\ldots,\beta_{C-1}),
\end{aligned}
$$

便有 $L=\Lambda\Delta$ ， $E=\widetilde K$ 。若改用加权残差 $\mathcal R=\Delta Z$ ，在原三角系统左乘 $\Delta$ ：

$$
(I+\Delta\Lambda)\mathcal R=\Delta(\mathcal V-Eh_{\mathrm{entry}}).
$$

从而定义

$$
\begin{aligned}
\mathcal T&=(I+\Delta\Lambda)^{-1}\Delta, \\
\mathcal U&=\mathcal T\mathcal V,\qquad \mathcal W=\mathcal T E, \\
\mathcal R&=\mathcal U-\mathcal W h_{\mathrm{entry}}.
\end{aligned}
$$

推导中只乘 $\Delta$ ，无需计算 $\beta_i$ 的倒数，因此也适用于 $\beta_i=0$ 。恒等式

$$
\mathcal T=\Delta(I+\Lambda\Delta)^{-1}=\Delta S_\triangle
$$

可由 $(I+\Delta\Lambda)\Delta=\Delta(I+\Lambda\Delta)$ 得到，解释了两套公式中 $\beta_i$ 与 $\beta_j$ 看似不同的位置。

下面的 $G$ 表示块出口的 Key 写入系数，不是 2.4 节中单步仿射更新的 $G_t$。

$$
\begin{aligned}
G&=P\overline K^\top\in\mathbb R^{d_k\times C}, \\
N&=\mathrm{Tril}(\widetilde Q\overline K^\top)\in\mathbb R^{C\times C}.
\end{aligned}
$$

由于 $W=G\Delta$ 、 $M=N\Delta$ 、 $U=\widetilde Q$ ，出口与输出变成

$$
\begin{aligned}
h_{\mathrm{next}}&=Ph_{\mathrm{entry}} \\
&\quad+G(\mathcal U-\mathcal W h_{\mathrm{entry}}),
\end{aligned}
$$

$$
\begin{aligned}
O&=s\left[\widetilde Qh_{\mathrm{entry}}\right. \\
&\qquad\left.+N(\mathcal U-\mathcal W h_{\mathrm{entry}})\right].
\end{aligned}
$$

- $\mathcal T$ 对应论文式 (6) 的三角变换矩阵 M，不是这里的输出系数 $M$。
- $\mathcal U,\mathcal W$ 对应式 (7) 的 U、W，不是这里的 $U$、$W$。
- $\mathcal U-\mathcal W h_{\mathrm{entry}}$ 对应式 (8)–(9) 的 pseudo-value（加权残差）。
- $P,G$ 向块出口传播累计衰减与 Key 写入因子。

把三角系统逐行展开，还可得到

$$
\begin{aligned}
\mathcal U_{i,:}&=\beta_i\left(v_i-\sum_{j\lt i}\Lambda_{ij}\mathcal U_{j,:}\right),\\
\mathcal W_{i,:}&=\beta_i\left(E_{i,:}-\sum_{j\lt i}\Lambda_{ij}\mathcal W_{j,:}\right).
\end{aligned}
$$

这说明 WY 中的辅助行向量如何由同一个三角变换得到。论文和实现可能采用不同的状态方向、下标和因子命名；对照实现时应核对维度与衰减端点，而不只比较字母名称。

累计衰减比值是代数说明，不是直接写内核的数值建议。 $p_i$ 可能下溢，除法也可能放大误差。实际实现需要考虑对数域、局部重标定或更小的子块；前面直接使用 $R_{i:j+1}$ 的推导不需要构造全块累计值的商。

### 3.7 最小边界与验证范围

当 $C=1$ 时， $L=0$ 、 $S_\triangle=I$ ，且

$$
\begin{aligned}
Z&=v_0-k_0D_0h_{\mathrm{entry}}, \\
h_{\mathrm{next}}&=D_0h_{\mathrm{entry}}+\beta_0k_0^\top Z,
\end{aligned}
$$

$$
\begin{aligned}
O&=s q_0D_0h_{\mathrm{entry}}+s\beta_0(q_0k_0^\top)Z \\
&=s q_0H_0.
\end{aligned}
$$

这能直接检查当前 token 的衰减端点、写回位置和输出缩放。当 $\beta_i=0$ 时，该 token 不写回，但仍可能遗忘；当 $D_i=I$ 时，退化为无遗忘的 Delta 更新。尾块不足 $C$ 时，以实际块长构造局部矩阵；若采用 padding，则必须屏蔽虚假 token 的衰减和写入，不能只在最后裁剪输出。

上述变形在实数代数中等价，浮点结合顺序和求解方式仍会导致差异。可逆性、float64 对照、低精度误差与真实 Kernel 正确性是不同层次的验证，不能相互替代。

## 四、仿射表示与 Context Parallelism

### 4.1 从残差形式提取入口系数

对第 $c$ 个 Chunk，将 $h_{\mathrm{entry}}$ 写为 $h_c$ ，代入 $Z=S_\triangle\mathcal V-S_\triangle Eh_c$ ：

$$
\begin{aligned}
h_{c+1}&=Ph_c+WZ\\
&=Ph_c+WS_\triangle\mathcal V\\
&\phantom{={}}{}-WS_\triangle Eh_c\\
&=(P-WS_\triangle E)h_c\\
&\phantom{={}}{}+WS_\triangle\mathcal V.
\end{aligned}
$$

所以

$$
\begin{aligned}
\mathcal A_c&=P-WS_\triangle E=P-G\mathcal W, \\
F_c&=WS_\triangle\mathcal V=G\mathcal U,
\end{aligned}
$$

$$
h_{c+1}=\mathcal A_ch_c+F_c.
$$

各项维度为 $(d_k\times d_k)\cdot(d_k\times d_v)+(d_k\times d_v)$ 。在该层输入、Key、Value、门控已确定的前提下， $\mathcal A_c,F_c$ 不依赖实际入口状态，可先行计算。 $\mathcal A_c$ 包含 Delta 修正，通常不是对角矩阵。

### 4.2 用完整转移连乘交叉检查

从 $H_i=T_iH_{i-1}+G_i$ 独立展开，得到另一组表达：

$$
\mathcal A_c=T_{C-1}T_{C-2}\cdots T_0,
$$

$$
F_c=\sum_{j=0}^{C-1}(T_{C-1}\cdots T_{j+1})G_j.
$$

当 $j=C-1$ 时，空连乘为 $I$ 。这一路使用原始写入 $G_j=\beta_jk_j^\top v_j$ ；第三节使用的则是残差写入 $\beta_jk_j^\top z_j$ 。两条路线在各自完整配对时等价，不能将其中一条的传播因子和另一条的写入项混搭。

### 4.3 有序仿射组合与结合律

令 $f_1(h)=\mathcal A_1h+F_1$ ， $f_2(h)=\mathcal A_2h+F_2$ 。先执行第一段再执行第二段：

$$
\begin{aligned}
&f_2(f_1(h)) \\
&=(\mathcal A_2\mathcal A_1)h+\mathcal A_2F_1+F_2.
\end{aligned}
$$

定义 $g_i=(\mathcal A_i,F_i)$ ，则

$$
g_2\circ g_1=(\mathcal A_2\mathcal A_1,\mathcal A_2F_1+F_2).
$$

三段按任意括号合并，都得到

$$
\begin{aligned}
&(g_3\circ g_2)\circ g_1 \\
&=g_3\circ(g_2\circ g_1) \\
&=\big(\mathcal A_3\mathcal A_2\mathcal A_1, \\
&\qquad \mathcal A_3\mathcal A_2F_1+\mathcal A_3F_2+F_3\big).
\end{aligned}
$$

单位元为 $(I,0)$ 。组合可结合但一般不可交换，前缀扫描必须保持序列顺序；不同扫描树的浮点结果也不保证位级相同。

### 4.4 前缀结果怎样变成真实入口状态

定义第 $c$ 个 Chunk **之前**的 exclusive prefix。用上标 $\mathrm{pre}$ 表示只包含前序 Chunk 的前缀摘要：

$$
\begin{aligned}
\Pi_0&=(I,0), \\
\Pi_c&=g_{c-1}\circ\cdots\circ g_0 \\
&=(A_c^{\mathrm{pre}},F_c^{\mathrm{pre}}).
\end{aligned}
$$

全局初始状态为 $h_0$ ，那么

$$
h_c=A_c^{\mathrm{pre}}h_0+F_c^{\mathrm{pre}}.
$$

之后将真实 $h_c$ 代回该块的 $Z=S_\triangle(\mathcal V-Eh_c)$ 和输出公式，才得到实际输出。**只有前缀状态摘要，还没有完成所有 token 的输出。**

以三张卡和十个 Chunk 为例：

- 卡 0（Chunk 0～3）：区间摘要是 $g^{(0)}=g_3\circ\cdots\circ g_0$；之前没有区间，前缀为 $(I,0)$，本地入口是 $h_0$。
- 卡 1（Chunk 4～6）：区间摘要是 $g^{(1)}=g_6\circ\cdots\circ g_4$；前缀为 $g^{(0)}$，本地入口是 $g^{(0)}(h_0)$。
- 卡 2（Chunk 7～9）：区间摘要是 $g^{(2)}=g_9\circ\cdots\circ g_7$；前缀为 $g^{(1)}\circ g^{(0)}$，本地入口是 $(g^{(1)}\circ g^{(0)})(h_0)$。

上面的例子中，$g(h)$ 表示把摘要中的仿射变换应用到状态。卡内还需恢复各 Chunk 的入口与输出，可选择局部递推或局部前缀。一个空区间的摘要是 $(I,0)$ ，并不会清零前序状态。

这给出了一种数学上可行的 CP 分解；实际系统可按状态维度、通信开销与硬件选择具体实现。稠密 $\mathcal A$ 占 $O(d_k^2)$ ， $F$ 占 $O(d_kd_v)$ ；一般组合包含 $O(d_k^3)$ 的矩阵乘与 $O(d_k^2d_v)$ 的状态项乘法，还要计入通信、局部输出、临时存储及反向传播。因而“可做扫描”不等于“扫描一定更便宜”。

## 五、NPU 算子优化思路

### 5.1 根据依赖划分 Stage

分块把一部分递推变成了矩阵运算。到了昇腾 NPU，矩阵乘通常由 Cube 执行，逐元素运算和归约通常由 Vector 执行。一个 head 的下一次矩阵乘如果必须等它的 Vector 结果，Cube 就要等待。下面先标出依赖，再看独立 head 怎样填补等待。

先用一组简化计算说明依赖关系：

$$
\begin{aligned}
U&=AB,\quad R=U\odot g+b, \\
Y&=RC,\quad P=DE,\quad S=FG.
\end{aligned}
$$

 $U\rightarrow R\rightarrow Y$ 是依赖链， $P,S$ 只依赖各自输入，可以前移，为 Vector 处理期间提供其他 Cube 工作。这组变量用来说明调度关系，具体 KDA 实现还需要按自身中间量逐项映射。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 700px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大图片：Cube 与 Vector 的依赖，以及独立工作填补等待窗口"><img width="960" height="470" src="../public/diagrams/linear-attention-gdn-kda/stage-dependencies.svg" alt="Cube 与 Vector 的依赖，以及独立工作填补等待窗口" loading="lazy" /></button></div>
  <figcaption><div align="center">Cube 与 Vector 的依赖，以及独立工作填补等待窗口</div></figcaption>
</figure>
</div>

<div align="center">

| Stage | 主要工作 | 必须先就绪的输入 |
| --- | --- | --- |
| 1 | Cube 计算 U、P、S | 各自矩阵输入 |
| 2 | Vector 计算 R | U、门控与 bias |
| 3 | Cube 计算 Y | R 与 C |

</div>

套回图里的多 head 流水：第一个 head 在 Vector 上处理时，Cube 可以先算第二个 head 已经就绪的矩阵乘。第一个 head 的 Vector 结果准备好后，再提交它的后续矩阵乘。这种交错依赖多个 head 的独立性，也需要片上空间同时容纳它们各自的中间结果。

以一个 Cube 和两个 Vector 执行单元为例。只有一个 head 时，它的 Vector 阶段会占用其中一个执行单元，后续矩阵乘还要等该阶段完成。处理四个 head 时，可由 AIV0 负责 h0、h2，AIV1 负责 h1、h3，同时让 Cube 优先执行已经就绪的矩阵乘。可重叠的工作来自不同 head，同一 head 内的依赖顺序照旧。

### 5.2 Stage 与片上驻留一起设计

按消费者和资源约束安排中间量：

- 尽量将便于独立调度的 Cube 与 Vector 阶段分开；这是一种设计方法，不是所有实现必须遵守的硬规则。
- Cube 只消费已经就绪的输入，计算结果转成下次 Cube 输入时，要计入相应数据搬运与格式转换。
- UB 中连续的 Vector 链可在合适条件下合并，不必按每个数学表达式拆 Stage。
- 下游是 Vector 时评估 UB 驻留，下游是 Cube 时评估 L1 或芯片支持的对应通路；跨 Core、跨 Kernel 或容量不足时再考虑 GM 交接。
- L0C、L1、UB 和 GM 的可用通路依赖芯片代际，不能将某个架构的经验当成通用规则。

多 head 编组需要更多驻留空间。令 $h$ 为编组 head 数，简化估计为

$$
\begin{aligned}
B_{\mathrm{resident}}(h)&=B_{\mathrm{fixed}} \\
&\quad+h(B_{\mathrm{io}}+B_{\mathrm{mid}}).
\end{aligned}
$$

还应分别计算 $B_{\mathrm{L}1}(h)$ 与 $B_{\mathrm{UB}}(h)$ ，对照各自预算，并加入双缓冲、对齐和实际生命周期。4 head 可能比 2 head 更能覆盖延迟，也可能因容量或并行度下降而更慢，需要结合 shape 和 profiling 比较。

判断流水是否有效，要同时观察 AIC/AIV 的忙碌区间、数据搬运、依赖等待和端到端耗时。单个计算单元利用率很高，也可能掩盖其他阶段的瓶颈；比较不同方案时需要固定 shape、精度、芯片与测量口径。

### 5.3 融合：减少不必要的 GM 往返

未融合链路可能反复执行“GM 读入 → 片上计算 → 中间结果写回 GM → 下个 Kernel 再读入”。中间数据若可以在片上完成生命周期，融合就有机会减少这些往返和 launch/同步开销。

可以把前向或反向中的多个阶段合并为较大的 Kernel，再比较寄存器压力、L1/UB 占用、同步与实际并行度。前向和反向的依赖与保存需求不同，不能因为一个前向融合成功，就假设反向也采用同一方案。

### 5.4 将三角问题变成适合 Cube 的块运算

第三节把块内依赖写成了单位下三角系统。如果实现选择显式构造三角逆，可以把一部分工作改写成分块矩阵乘。前向替换等其他实现不必显式求逆。

对三角矩阵

$$
X=\begin{bmatrix}X_{11}&0\\
X_{21}&X_{22}\end{bmatrix},
$$

有

$$
X^{-1}=\begin{bmatrix}
X_{11}^{-1}&0\\
-X_{22}^{-1}X_{21}X_{11}^{-1}&X_{22}^{-1}
\end{bmatrix}.
$$

这个分块公式可以直接由 $XY=I$ 推出来。令

$$
\begin{aligned}
&Y=\begin{bmatrix}A&0\\B&D\end{bmatrix}, \\
&XY=\begin{bmatrix}X_{11}A&0\\X_{21}A+X_{22}B&X_{22}D\end{bmatrix} \\
&\phantom{XY}=I.
\end{aligned}
$$

对角块给出 $A=X_{11}^{-1}$ 、 $D=X_{22}^{-1}$ ；左下块给出

$$
\begin{aligned}
X_{22}B&=-X_{21}X_{11}^{-1}, \\
B&=-X_{22}^{-1}X_{21}X_{11}^{-1}.
\end{aligned}
$$

因此负号和三个矩阵的顺序都由块乘约束确定，而非可随意调整的记法。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 650px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大图片：分块下三角求逆，从两个对角块的逆 A、D 组装左下块 B"><img width="960" height="300" src="../public/diagrams/linear-attention-gdn-kda/triangular-inverse-blocks.svg" alt="分块下三角求逆，从两个对角块的逆 A、D 组装左下块 B" loading="lazy" /></button></div>
  <figcaption><div align="center">分块下三角求逆，从两个对角块的逆 A、D 组装左下块 B</div></figcaption>
</figure>
</div>

在 64×64 的例子里，可以先用 Vector 求两个 32×32 对角块的逆，再让 Cube 做左下块合并所需的矩阵乘。 左下块的公式涉及三个矩阵，通常需要两次二元 GEMM 或对应的融合实现。

将适合矩阵化的部分交给 Cube，并为关键运算选择合适累加精度，是可探索的优化方向。直接减小 Chunk Size 可能省去部分合并工作，但 Chunk 数量、状态传播和调度成本又会上升，应比较完整路径。

## 六、把公式、数据流与验证接起来

GDN/KDA 的理解路径可以沿着同一组对象展开：门控作用于旧状态，Delta 写入真实残差，Chunk 三角系统解决块内依赖，仿射组合再把跨块传播拆成可准备与需衔接的工作。落到硬件时，对应问题变成中间量放在哪里、哪个计算单元消费、何时同步，以及用多少独立 head 覆盖等待。

性能优化是否成立，需要同时回答数学结果、片上资源和实际执行三个问题。结合律给出可能的重排，容量与数据通路决定能否实现，高精度参考和 profiling 则判断实现是否正确、是否值得。

这些讨论回答了单层怎样高效汇总历史。如果模型还需要按原位置检索历史，就要看递推层如何和其他注意力层搭配。

## 七、从 GDN/KDA 到混合注意力

前六节解释的是单层算子。本节换到模型层面，看看为什么还要搭配能按位置读历史的注意力层。如果任务需要回查很久以前的某个 token，模型还可以在少量层保留可按位置查询的 KV，或保留由多个位置压缩成的条目。比较这些设计时，可以分别问：每层保留什么，怎样筛选历史，计算注意力时最终读到什么？

要看清这点，先把同样的 8,192 个 token 分别放进两种支持检索的缓存。
### 同一段历史，压缩索引与压缩主 KV 的区别

设有 8,192 个历史 token，每 4 个组成一组，并用 512 个组作为示例预算，先忽略近期滑窗和不完整块。若像 GLM 的 IndexPool 或 Qwen 的 QSA 一样给池化后的索引 key 打分，索引器从 2,048 个候选组中选出 512 组。随后展开组内位置，计算注意力时最多可读取 2,048 个位置的 KV。若像 DeepSeek-V4-Flash 的 CSA 一样先压缩主 KV，候选规模同样约为 2,048，但选中的 512 项会直接作为压缩 KV 参与注意力计算。

因此，即使两种方法都写着“四倍压缩”，全局主缓存的大小和读取粒度也可能不同。保留位置级 KV 的稀疏层，可以在选中块里读取具体位置。保留压缩条目的层，则用更少的长期缓存保留远端信息，并通过局部滑窗补充近期细节。在一些混合架构中，GDN/KDA 用固定状态承担多数层的历史建模，混合架构还能在必要的层提供更细粒度的历史访问。

按这个区分再看常见设计：

<table align="center">
<thead><tr><th scope="col">方法与模型</th><th scope="col">存什么，怎样读</th></tr></thead>
<tbody>
<tr><td><strong>KDA</strong><br>Kimi Delta Attention<br />GLM-5.3-Flash、Kimi K3</td><td>固定大小的循环状态，容量与序列长度无关。<br /><strong>逐 key 通道遗忘</strong>。在 GDN 的 Delta 更新上细化遗忘粒度。</td></tr>
<tr><td><strong>GDN</strong><br>Gated DeltaNet<br />Qwen3.8-Flash-Next</td><td>固定大小的循环状态，容量与序列长度无关。<br /><strong>门控遗忘 + Delta 写回</strong>。先衰减旧状态，再用预测误差修正状态。</td></tr>
<tr><td><strong>DSA</strong><br>DeepSeek Sparse Attention<br />DeepSeek-V3.2、GLM-5.3-Flash</td><td>主 KV 按 token 位置保留，随序列长度增长。<br /><strong>选 Top-K token</strong>。经典 DSA 用 Lightning Indexer 打分。GLM-5.3-Flash 的 IndexPool 变体先给块打分，再读取选中位置的主 KV。</td></tr>
<tr><td><strong>QSA</strong><br>Qwen Sparse Attention<br />Qwen3.8-Flash-Next</td><td>主 KV 按 token 位置保留，索引按 micro-block 存储。<br /><strong>选 Top-K micro-block</strong>。先给池化后的索引 key 打分，再把入选块展开为 token 位置，读取对应的主 KV。</td></tr>
<tr><td><strong>Gated MLA</strong><br>Gated Multi-head Latent Attention<br />Kimi K3</td><td>每个 token 缓存低秩 latent 和实现所需的附加分量，仍随序列长度增长。<br /><strong>压缩每个 token 的 KV 表示</strong>。注意力覆盖全部可见位置，用 sigmoid 门调制注意力输出。</td></tr>
<tr><td><strong>CSA</strong><br>Compressed Sparse Attention<br />DeepSeek-V4</td><td>全局主 KV 约 4:1 压缩，另有局部滑窗。<br /><strong>先压缩主 KV，再选 Top-K 条目</strong>。计算注意力时读取入选的压缩条目和局部窗口。</td></tr>
<tr><td><strong>HCA</strong><br>Heavily Compressed Attention<br />DeepSeek-V4</td><td>全局主 KV 约 128:1 压缩，另有局部滑窗。<br /><strong>在压缩条目上做稠密注意力</strong>。读取全部可见的全局压缩条目和局部窗口。</td></tr>
</tbody>
</table>

固定大小的循环状态适用于 GDN/KDA 单层单请求的增量推理。两者把历史写进同一个状态，无法按原 token 位置逐项读取。表中的压缩倍率描述全局主 KV 在序列维度的条目数，滑窗与索引缓存另算。







[GLM-5.3-Flash 配置](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/main/config.json) · [IndexPool 位置展开](https://naatyu.github.io/atlas/training/frontier-recipes/) · [DeepSeek-V3.2](https://arxiv.org/abs/2512.02556) · [Kimi K3 模型卡](https://huggingface.co/moonshotai/Kimi-K3) · [Qwen3.8-Flash-Next 模型卡](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) · [QSA 位置展开](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/attention/qsa/kernel.py) · [DeepSeek-V4 §2.3](https://arxiv.org/html/2606.19348v1#S2.SS3)

### 两种循环层与全局层的组合

Kimi K3 交错布置 KDA 和 Gated MLA。Block AttnRes 在层块之间传递表示。 [Kimi K3 技术报告图 2，经 Latent Light 引用](https://latentlit.com/architectures/models/kimi-k3/#a-map-of-the-computation)

Qwen3.8-Flash-Next 的每组主干含三层 GDN 和一层 QSA。四条 Gated Residual 分支用于跨层传递信息。 [Qwen 团队发布的架构图](https://github.com/QwenLM/Qwen3.8-Flash-Next)

各模型怎样选择交错比例、索引粒度与跨层残差流，见[《混合注意力架构》](./hybrid-attention-architecture.md)。

## 附录：把算子开发经验放进 Agent 工作流

### 先固定语义，再生成工程

前面的推导有两个可以直接验收的结果：逐 token 更新和 Chunk 路径应给出同样的输出与最终状态。把它写成实际算子时，可以用 Agent 串联接口核对、代码、编译与测试，但每一步仍须围绕这些验收对象，不能让两个实现互相当作唯一依据。

新算子从确认接口和建立 CPU 标杆开始。优化已有算子时，可以带着现有接口、实现和性能基线，从本次改动影响的阶段继续。

<table align="center">
<thead>
<tr>
<th>步骤</th>
<th>输入与产物</th>
<th>需要检查的内容</th>
</tr>
</thead>
<tbody>
<tr>
<td>接口确认</td>
<td>

数学公式、shape、dtype、layout、状态约定 → `api.md`

</td>
<td>ACLNN、Host、Tiling 参数与模型调用一致；初始/最终状态和可选参数完整</td>
</tr>
<tr>
<td>CPU 标杆</td>
<td>逐 token 数学定义 → 高精度参考</td>
<td>输出、最终状态、梯度、非整 Chunk 和非零初态；空输入按接口约定处理</td>
</tr>
<tr>
<td>方案设计</td>
<td>公式依赖 → Stage、容量和同步设计</td>
<td>Cube/Vector 依赖、head 编组、Chunk Size、L1/UB/L0C/GM 数据流、双缓冲</td>
</tr>
<tr>
<td>工程开发</td>
<td>方案 → Kernel、Host、Tiling 与构建</td>
<td>先中间量，再单 Chunk，再跨 Chunk，再完整前后向</td>
</tr>
<tr>
<td>性能迭代</td>
<td>固定负载与 profiling → 调整方案</td>
<td>AIC/AIV 忙闲、MTE2/MTE3、等待、GM 往返，以及 API 与设备时间的差异</td>
</tr>
<tr>
<td>交付验收</td>
<td>可复现实验与项目规定的工具 → 报告</td>
<td>精度、确定性、内存安全、编译运行、完整交付件与维护者评审</td>
</tr>
</tbody>
</table>

精度、确定性和内存安全等验收可使用目标项目支持的 ATK 等工具，具体流程以项目要求为准。CPU 高精度标杆用于守住数学定义，也应独立检查其正确性；优化版本和参考一起抄错公式，无法通过“互相一致”发现问题。

### 一个可以复用的任务描述

> 根据提供的公式、输入输出和目标硬件，先整理 ACLNN、Host、Tiling 接口及状态语义。以逐 token 定义建立高精度 CPU 参考，再推导 Chunk 路径并交叉核对。根据真实依赖设计 Cube/Vector Stage，分别估算 L1/UB 与双缓冲容量，比较 2 head、4 head 和不同 Chunk Size。逐阶段开发、编译、验证；依据 profiling 调整瓶颈，每次改动后重新检查输出、状态和梯度。最终提交性能基线、确定性及内存安全结果，并保留复现命令和环境。

多 head、融合和 Cube 化是候选方案，不能作为预先保证最优的答案。Agent 的作用是减少重复实现与搜索成本，开发者仍需要判断公式、资源所有权、测量口径和最终取舍。

## 参考资料

- [Transformers are RNNs](https://proceedings.mlr.press/v119/katharopoulos20a.html)：线性注意力的递推与归一化。
- [Gated Delta Networks: Improving Mamba2 with Delta Rule](https://arxiv.org/abs/2412.06464)：门控 Delta 更新与块化计算。
- [Kimi Linear: An Expressive, Efficient Attention Architecture](https://arxiv.org/abs/2510.26692)：细粒度门控、WY/UT 与 Chunk 算法。
- [Kimi Linear 48B-A3B-Instruct 模型配置](https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Instruct/blob/main/config.json)：KDA 的头数和头维度。

## 资料与许可

本文参考 zhangfeng1133 的 [CSDN 文章](https://blog.csdn.net/zhangfeng1133/article/details/171210599)，相关改编按 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) 分享。本文重组了章节与符号，修订了输出缩放和仿射组合公式，并补充状态展开、WY/UT 对应、并行边界条件与辅助图。课程背景见 [CANN 官方视频](https://www.bilibili.com/video/BV1fXyWzFENE)。
