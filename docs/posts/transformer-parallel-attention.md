---
title: Transformer 的多维并行与跨卡通信
description: 从单卡 Transformer 的张量形状出发，推导 TP、DP、PP、SP、CP、EP 的切分与通信，以 8 GPU 示例串联 Ring/Tree Attention 和 NCCL 通信成本。
sidebar: false
aside: right
outline: [2, 2]
pageClass: asb-reading
editLink: false
lastUpdated: false
tags: [hardware-communication, training]
---

<div class="asb-story-header">
  <div class="asb-story-breadcrumb"><a href="./index.md">← 返回文章列表</a></div>
  <h1 id="并行方式" tabindex="-1">Transformer 的多维并行与跨卡通信</h1>
  <p class="asb-story-subtitle"><strong>Transformer 并行方式与 Attention 实现</strong></p>
  <p class="asb-story-deck">如何把一个 Transformer 拆到多张 GPU 上？沿着每个张量的切分轴，理解 TP、DP、PP、SP、CP、EP 的计算分工、跨卡依赖和通信代价。</p>
</div>

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure asb-figure--cover" style="--asb-figure-width: 780px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大图片：并行方式的原创矢量概念图：从单卡 Transformer 的 Attention 和 FFN 到 TP、PP、DP、CP、EP、SP 切分轴，再到四张 GPU 的分布式执行"><img width="780" height="298" src="../public/diagrams/parallel-overview.svg" alt="并行方式的原创矢量概念图：从单卡 Transformer 的 Attention 和 FFN 到 TP、PP、DP、CP、EP、SP 切分轴，再到四张 GPU 的分布式执行" /></button></div>
  <figcaption><div align="center">从单卡计算到分布式并行的六种切分方式</div></figcaption>
</figure>
</div>

假如单卡放不下整个 Transformer，可以把不同层放到不同 GPU；如果单层也太大，就得进一步沿张量维度切开。每次切分都要回答三个问题：每张卡存什么、算什么、什么时候要交换数据。

全文使用同一组记号和一个 8 GPU 示例，从单卡公式开始推导切分、通信和进程组；再讨论长上下文 Attention 为何需要跨设备交换 K/V 或归约 Softmax 状态。FlashAttention 演进及 KV Cache 分层管理属于相关但不同的问题，放在文末延伸部分。

## 一　Transformer 并行的目标与切分维度

单卡运行 Transformer，至少要容纳模型权重、激活、KV Cache；训练还涉及梯度与优化器状态。即使显存足够，单卡算力、内存带宽或上下文长度也可能成为瓶颈。

不同并行技术分担的对象并不相同：

<table align="center">
<thead>
<tr>
<th>约束或目标</th>
<th>优先考虑</th>
<th>核心切分与新增依赖</th>
</tr>
</thead>
<tbody>
<tr>
<td>增加样本吞吐</td>
<td>DP</td>
<td>每个副本处理不同样本；训练时同步梯度或分片状态</td>
</tr>
<tr>
<td>单层权重 / GEMM 太大</td>
<td>TP</td>
<td>按 Head 或矩阵特征切；产生归约或收集通信</td>
</tr>
<tr>
<td>模型层数太多</td>
<td>PP</td>
<td>按层切；跨 Stage 传激活与梯度</td>
</tr>
<tr>
<td>TP 组中激活重复占用显存</td>
<td>SP</td>
<td>在部分算子之间切 Token；必要时 AllGather / ReduceScatter</td>
</tr>
<tr>
<td>长上下文无法在单卡高效计算</td>
<td>CP</td>
<td>切上下文 Token；Attention 需要跨卡访问 K/V 的贡献</td>
</tr>
<tr>
<td>MoE 专家太多</td>
<td>EP</td>
<td>按专家分配；需要 Token Dispatch / Combine</td>
</tr>
</tbody>
</table>

这些是<strong>逻辑上的计算与数据分工</strong>，不等于 NCCL 必须采用何种 Ring / Tree 通信算法。DP、TP、PP、CP、EP 在条件合适时可以组合；SP 在 Megatron 常见实现中通常复用 TP 组，并非总是新增独立维度。

### 从单层切分到多维组合

2019 年的 Megatron-LM 用 TP 拆开 Transformer 层内的大矩阵，降低单卡的权重和计算负担。在常见实现里，Attention 和 FFN 都有层内集合通信；当每层的通信模式相同时，一个阶段负责的层越多，每个 microbatch 触发的 TP 集合通信就越多。也因此，TP 通常优先放在 NVLink 等高速互联的节点内，跨节点时更容易受带宽和延迟限制。

到 2021 年，Megatron 已经公开展示了 TP、PP、DP 的组合：TP 分担单层，PP 把层分给不同阶段，DP 让多个模型副本并行处理样本。PP 在相邻阶段之间传 microbatch 的激活和反向的激活梯度，不必为跨阶段分工在每层做集合通信，因此常用来跨节点扩展；通信量和流水线空闲时间仍取决于模型与调度。DeepSpeed 也有三维并行，ZeRO 则是沿数据并行组切分训练状态的技术，不是 TP、PP、DP 的另一种叫法。

并行方式还在解决不同的瓶颈。Megatron 风格的 SP 在 2022 年的论文中就已有介绍，用于减少 TP 组内重复保存的激活；CP 把长序列分给多卡，Attention 仍要处理跨卡的上下文依赖；EP 把 MoE 的路由专家分给多卡。这里按瓶颈理解这几种方式，不把它们当作先后替代的版本。

### 用两张卡区分 DP 和 TP

假设同一个训练批次里有样本 A 和 B，先只看这两张卡之间怎么分工。

- **数据并行（DP）分样本。** 普通 DP 在两张卡上各放一份完整权重。GPU 0 用完整模型处理 A，GPU 1 用完整模型处理 B。反向传播时同步两张卡算出的梯度，使模型副本按同一份梯度更新。这样会多占用总显存来存模型副本，换来同时处理更多样本，提高的是吞吐量，不是单条样本的计算速度。普通 DP 仍要求一份模型能放进单卡。
- **张量并行（TP）分同一层的计算。** 两张卡共同处理 A 和 B，不是各拿走一半样本。比如把线性层的权重按输出特征切成两份，每张卡都用 A 和 B 的输入计算自己负责的输出特征。换一种切法，卡上得到的也可能是同一输出的部分和，需要相加；是否立刻拼接或归约，取决于切法和后续计算。TP 可以降低单卡持有的权重和计算量，代价是层内需要跨卡通信。

接下来的八卡示例把两者组合起来：两个 DP 副本处理不同样本，而一个副本内部的 TP 卡共同计算同一层。这里的“副本”指整个模型副本，不是指一张卡。

### 六种并行下，每张卡存什么？

下表只看所列策略本身带来的变化，SP 一行以 Megatron 的 TP+SP 为准。KV Cache 指推理时保存的缓存，激活、梯度和优化器状态主要看训练。均匀切分时的“约为几分之一”只适用于被切分的部分，不是整卡峰值显存的比例。

<table align="center">
<thead><tr><th scope="col">切分策略</th><th scope="col">每张卡持有的状态</th></tr></thead>
<tbody>
<tr><th scope="row">TP</th><td><strong>切层内张量</strong><br /><strong>权重：</strong>保留各层；可分片的矩阵约为 1/TP，Norm 等参数可复制。<br /><strong>KV Cache：</strong>标准 MHA 可按 KV head 均分；GQA/MQA 不一定能均分，部分实现会复制 KV head。<br /><strong>激活：</strong>Attention 和 FFN 内部的部分张量按 head 或特征切；未开启 SP 时，层内部分边界的残差流及其 Norm、Dropout 输入仍在 TP 组内复制。<br /><strong>梯度与优化器状态：</strong>分片权重对应的梯度和优化器状态也分片；复制的参数不满足统一的 1/TP。</td></tr>
<tr><th scope="row">PP</th><td><strong>切层</strong><br /><strong>权重：</strong>只持有本阶段的层；层数均匀不代表参数量均匀。<br /><strong>KV Cache：</strong>同一请求只缓存本阶段各层的 K/V；各层规格一致且层数均分时，约为 1/PP。<br /><strong>激活：</strong>保存本阶段所需激活；峰值还取决于同时在途的 microbatch、调度和重计算。<br /><strong>梯度与优化器状态：</strong>只对应本阶段持有的参数。</td></tr>
<tr><th scope="row">DP</th><td><strong>切样本</strong><br /><strong>权重：</strong>普通 DP 每个副本都有完整的逻辑模型；只用 DP 时每卡一份。<br /><strong>KV Cache：</strong>推理副本各自缓存所服务的请求，不因 DP 切分同一请求的 K/V。<br /><strong>激活：</strong>每卡只保存本地样本的激活；单个样本的层内张量不因 DP 切分。<br /><strong>梯度与优化器状态：</strong>普通 DP 每个副本保留完整梯度和优化器状态，并在更新前同步梯度；ZeRO 按阶段分片。</td></tr>
<tr><th scope="row">CP</th><td><strong>切上下文 token</strong><br /><strong>权重：</strong>参数不因 CP 分片。<br /><strong>KV Cache：</strong>如果推理实现也沿 token 分片缓存，持久 K/V 可约为 1/CP；训练中本地 K/V 分片不等于推理 KV Cache。<br /><strong>激活：</strong>逐 token 的激活在均分时约为 1/CP；Attention 的临时缓冲取决于通信实现。<br /><strong>梯度与优化器状态：</strong>梯度贡献需跨 CP 组汇总；参数梯度和优化器状态本身不因 CP 分片。</td></tr>
<tr><th scope="row">SP</th><td><strong>在 TP 组内切部分激活的 token</strong><br /><strong>权重：</strong>沿用 TP 的权重布局，不再切一遍。<br /><strong>KV Cache：</strong>沿用 Attention 的 TP 布局，SP 本身不切缓存。<br /><strong>激活：</strong>Norm、Dropout 和残差路径上的部分激活沿 token 切；进入相应 GEMM 前会聚集 token，不是整层激活都除以 TP。<br /><strong>梯度与优化器状态：</strong>沿用 TP 布局；SP 不新增梯度或优化器状态分片。</td></tr>
<tr><th scope="row">EP</th><td><strong>切路由专家</strong><br /><strong>权重：</strong>各卡只放分配给自己的路由专家；均匀分配时专家数约为 1/EP。Attention 和共享专家不由 EP 这一维切分。<br /><strong>KV Cache：</strong>EP 本身不改变 Attention 的 KV Cache 布局。<br /><strong>激活：</strong>专家计算处理所有被派发到本地专家的 token，也包括其他卡发来的 token；峰值随路由和负载变化。<br /><strong>梯度与优化器状态：</strong>本地持有路由专家的梯度和优化器状态；非路由专家部分遵循其自身的并行布局。</td></tr>
</tbody>
</table>

ZeRO 的三阶段是逐步增加分片范围：Stage 1 分优化器状态，Stage 2 再分梯度，Stage 3 也分参数。分片大小说的是各卡所持有的状态，不能直接用来估算计算时临时聚合后的显存峰值。

### 八 GPU 组合并行示例

假设一个用于<strong>讲解张量形状</strong>的稠密 Transformer：

<table align="center">
<thead>
<tr>
<th>参数</th>
<th>示例值</th>
</tr>
</thead>
<tbody>
<tr>
<td>GPU 总数</td>
<td>8</td>
</tr>
<tr>
<td>Transformer 层数</td>
<td>24</td>
</tr>
<tr>
<td>隐藏维度 H</td>
<td>4096</td>
</tr>
<tr>
<td>Attention Head 数 Nₕ / Head 宽度 Dₕ</td>
<td>32 / 128</td>
</tr>
<tr>
<td>FFN 中间维度 F</td>
<td>11008</td>
</tr>
<tr>
<td>序列长度 S</td>
<td>4096</td>
</tr>
<tr>
<td>逻辑并行配置</td>
<td>DP = 2，TP = 2，PP = 2</td>
</tr>
<tr>
<td>每个 DP 副本的 Microbatch 大小 b</td>
<td>2</td>
</tr>
</tbody>
</table>

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure asb-figure--cover" style="--asb-figure-width: 820px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大图片：8 GPU DP × TP × PP 示例中的进程组与流水阶段"><img width="820" height="395" src="../public/diagrams/parallel-8gpu-layout.svg" alt="8 GPU DP × TP × PP 示例中的进程组与流水阶段" loading="lazy" /></button></div>
  <figcaption><div align="center">8 GPU 逻辑并行拓扑：两个 DP 副本，每个副本划分两个 PP Stage，每个 Stage 包含一个两卡 TP 组</div></figcaption>
</figure>
</div>

对于这个示例，每个 PP Stage 负责约 12 层；每个 TP Rank 负责 16 个 Attention Head、5504 个 FFN 中间特征。DP 两个副本处理不同的样本。

该配置用于推导张量形状与通信量，并非某款模型的推荐部署。示例省略词嵌入、负载不均、优化器分片、显存余量和流水线气泡等因素。

## 二　单卡 Transformer 的计算与张量布局

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure asb-figure--source" style="--asb-figure-width: 690px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大图片：单卡 Transformer Attention 与 FFN 前向数据流"><img width="690" height="275" src="../public/images/parallel/figure-1.svg" alt="单卡 Transformer 的 Attention 与 FFN 前向计算流程" loading="lazy" /></button></div>
  <figcaption><div align="center">单卡 Transformer 的 Attention 与 FFN 计算流程</div></figcaption>
</figure>
</div>

设 X 的布局为 [B, S, H]。B 是 batch，S 是 token 数，H 是模型宽度，L 是 block 层数，F 是 FFN 中间宽度。Nₕ 是 MHA 的 head 数，Dₕ 是每个 head 的宽度，A = Nₕ · Dₕ 是合并后的 Attention 宽度。线性层的权重写成 [输入宽度, 输出宽度]，批和序列可展平为 M = B · S 行。前向公式省略 bias 和 dropout。

### Attention 的计算公式

$$
\begin{aligned}
Q &= X W_Q,\quad K = X W_K \\
V &= X W_V \\
S_h &= \frac{Q_h\enspace K_h^{\mathsf T}}{\sqrt{D_h}} + \mathrm{Mask} \\
O_h &= \mathrm{softmax}_{\mathrm{key}}(S_h)\enspace V_h \\
Y &= \mathrm{Concat}_{\mathrm{heads}}(O_h)\enspace W_O
\end{aligned}
$$

自注意力先做 Q、K、V 三组投影。MHA 的每组权重为 [H, A]，输出各重排成 [B, S, Nₕ, Dₕ]。逐 head 的分数形状为 [S, S]。因果掩码将未来 key 的分数设为 −∞，softmax 沿 key 轴计算。各 head 输出为 [S, Dₕ]，拼接并做输出投影后回到 [B, S, H]。

### FFN 的计算公式

**普通 FFN**先做上投影和激活，再做下投影：

$$
\begin{aligned}
U &= \phi(X\enspace W_{\mathrm{up}}) \\
Y &= U\enspace W_{\mathrm{down}}
\end{aligned}
$$

**SwiGLU** 多了一条门控分支。两条分支的输出逐元素相乘，再做下投影：

$$
\begin{aligned}
G &= \mathrm{SiLU}(X W_{\mathrm{gate}}) \\
U &= G \odot (X W_{\mathrm{up}}) \\
Y &= U\enspace W_{\mathrm{down}}
\end{aligned}
$$

上投影和下投影的权重形状为 [H, F] 和 [F, H]。展平后激活依次为 [M, H] → [M, F] → [M, H]。SwiGLU 的 gate 和 up 沿同一中间宽度 F 切分，逐元素乘法在本地完成。

常见 Pre-Norm 残差流写作 X′ = X + Attention(Norm(X))，Y = X′ + FFN(Norm(X′))；归一化在子层之前，见 [Pre-Norm 与 Post-Norm](./transformer-pre-post-norm.md)。

在这个计算图中，<strong>Attention 沿 Token 混合信息，FFN 沿特征变换表示</strong>。因此，对 FFN/投影层进行特征分片，与对上下文 Token 进行分片，产生的通信依赖完全不同。接下来先研究最基本的矩阵切法。

## 三　张量并行：GEMM 切分与通信依赖

TP 的核心不是“每张卡算一半”这么简单，而是要问：<strong>两张卡产出的结果是彼此不同的列，还是相同输出位置上的部分和？</strong> 前者可能直接供后续算子消费；后者最终必须归约。

### Column Parallel 与 Row Parallel GEMM

同一个 GEMM 有两种常见 TP 切法。设 X 的形状为 [M, K]，权重 W 为 [K, N]，TP 组大小为 T。

先写单卡的目标 $Y=XW$，再检查多卡布局的三个位置：

1. **输入：分别看 $X$ 和 $W$ 在哪。** $W$ 通常在模型加载或初始化时就按 TP rank 放好，纯 TP 的每次前向直接读本地权重分片。$X$ 是随 microbatch 来的新激活，要看上游交来的是整份、token 分片，还是特征分片，再决定是否需要搬运。
2. **本地计算：看切的是哪条轴。** 切 $N$，各卡算出不同的输出列；切 $K$，各卡算出同一组输出位置的部分和。
3. **输出：看下游要怎样的 $Y$。** 不同列可原样交给后续分片计算，也可拼齐；同一位置的部分和必须相加，但相加之后可以全卡各留一份，也可以各留一片。

<strong>按输出特征 N 切（Column Parallel）。</strong> 各 rank 做 [M, K] × [K, N / T] → [M, N / T]，得到不同的输出列。下游可直接消费分片时就保持原布局。只有下游需要完整输出时，才沿输出特征做 AllGather。图中默认输入已经就位；下文区分 GEMM 前的激活通信与 GEMM 后的输出收集。

<strong>按输入特征 K 切（Row Parallel）。</strong> 各 rank 做 [M, K / T] × [K / T, N] → [M, N]，得到同一组输出位置的部分和。完整结果需要跨 rank 相加。若每个 rank 都要完整结果，用 AllReduce。若下游只保留本 rank 的 token 段，用 ReduceScatter，输出 [M / T, N]。

Dense FFN 通常把这两种切法连用。第一层按输出特征切，本地激活后直接交给第二层，第二层按输入特征切。Attention 的常规 MHA 投影沿用相同思路，Q、K、V 投影按整颗 head 分配输出特征，输出投影再归约各 rank 的部分和。

Attention 与 FFN 的典型 TP 实现都可以由 Column Parallel 和 Row Parallel 两种 GEMM 组合得到。下面分别沿 Head 和 FFN 中间维度推导。

#### 同一个 GEMM，三种通信 {#tp-gemm-collectives}

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 820px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大图片：双卡 GEMM 的切分轴与三种集合通信"><img width="1120" height="957" src="../public/diagrams/tp-gemm-collectives.svg" alt="同一个两行两列矩阵乘：切 N 后如需完整结果则拼列；切 K 后要按位置加部分和，可以让每卡保留完整结果，也可以让各卡只留自己的 token 行" loading="lazy" /></button></div>
  <figcaption><div align="center">两张卡算同一个 GEMM。切 N 产出不同的列；切 K 产出相同位置的部分和。点图可查看每张卡的具体数值和输出形状。</div></figcaption>
</figure>
</div>

图中使用 $Y=XW$，所以 $W$ 的形状是 $[K,N]$。PyTorch Linear 把权重存成 $[N,K]$，计算时使用转置，因此光说“横切”或“竖切”容易把逻辑轴看反。**先问本地结果是不同位置的成品，还是同一个位置的部分和，再问下游要完整结果还是分片。** 切 N 时，图里的 AllGather 是“下游需要完整输出”才走的路线；如果分片直接接下一层行并行，前向不必做这次收集。

**GEMM 前还有一笔可能发生的激活通信。** 切 N 只分了权重的输出特征，每张卡还需要同一批 token 的完整输入 $X$。这份输入是否要传，取决于上游的布局：

- **$X$ 已在各 TP rank 上复制**：本层直接读取本地副本，不需要再做一次 Broadcast。比如上一层行并行的 AllReduce 就可能已经给每卡留下完整激活；那笔通信在上一层。
- **完整的 $X$ 只在一个 rank 上**：若其余 rank 都需要整份输入，可由源 rank 做 Broadcast。这是这一种输入布局的处理方式，不是列并行的固定步骤。
- **$X$ 沿序列分在各 rank 上（Megatron TP+SP）**：通常在列并行 GEMM 前沿序列 AllGather，使每卡看到本次 GEMM 所需的 token。GEMM 后若还要收集，则是沿输出特征 $N$ 拼 $Y$ 的列，和前者不是同一次通信。

切 K 时，每张卡只需要与自己权重行分片对齐的输入特征。如果上游列并行已经产出这份分片，就直接消费，不必先收齐整份 $X$ 再拆开。

输入特征片对齐以后，AllReduce 与 ReduceScatter 使用同一批切 K 的局部 GEMM 结果。区别不在乘法，而在**归约的结果留在哪里**：AllReduce 让两张卡各留一份完整输出；图中开启 SP 的 ReduceScatter 让两张卡各拿一个 token 段，无需先在每卡生成一份完整输出再丢掉一半。这里展平了 batch 维，令 $M$ 就是单条样本的 token 数；真实实现按序列轴分片，不是沿输出特征 $N$ 分。以上只讲前向，反向还要看梯度的布局。

### Attention Head 切分与输出归约

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure asb-figure--source" style="--asb-figure-width: 760px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大图片：张量并行的 Attention Head 切分与部分和归约"><img width="760" height="318" src="../public/diagrams/tp-attention-heads.svg" alt="TP Attention 的 Head 切分和两个 GPU 的输出投影部分和归约矢量图" loading="lazy" /></button></div>
  <figcaption><div align="center">Tensor Parallelism：每卡处理部分 Attention Head，输出投影后归约部分和</div></figcaption>
</figure>
</div>

每个 rank 的 Q、K、V 权重按输出特征列切为 [H, A / T]，都处理完整 S 个 token。MHA 的每张卡负责 Nₕ / T 个完整 head，head 宽度 Dₕ 不变。本地分数形状为 [B, Nₕ / T, S, S]。本地 head 拼成 [M, A / T]，乘本地输出投影权重 [A / T, H] 得到 [M, H] 部分和。纯 TP 用 AllReduce 求和，TP+SP 用 ReduceScatter 求和并把 token 分回各卡。对 GQA/MQA，KV head 数比 Q head 少，KV 如何分布或复制要看实现。

### FFN 中间特征切分与输出归约

第一层每卡做 [M, H] × [H, F / T] → [M, F / T]；各卡产出不同特征列，激活在本地做。第二层每卡做 [M, F / T] × [F / T, H] → [M, H]；各卡产出同一组输出位置的部分和。纯 TP 走 AllReduce，TP+SP 走 ReduceScatter。开启 SP 时，Q、K、V 或 FFN 第一层入口先 AllGather，恢复本线性层所需的 token。

以上示例采用均匀切分，默认投影维度可整除 TP 度。GQA/MQA 因 KV Head 数较少，不应直接假设每个 Rank 都能得到同样数量的 KV Head；部分实现会复制 KV Head 或采用其他布局。

<strong>通信依赖的来源：</strong> Column Parallel 后各卡拥有不同列，Row Parallel 后各卡拥有同一输出位置的部分和。通信来自下游算子所要求的<strong>数据布局变化</strong>，而不是为了满足某个通信框架的固定套路。

## 四　数据并行、流水线并行与序列并行

TP 减少了单卡处理的特征宽度，但它没有减少模型层数，也不自动提高不同样本之间的并行度。因此需要再引入几种分工方式。

单卡既可以把样本合成一个 batch，也可以把一条计算链从头跑到尾。DP 拆开前一件事，PP 拆开后一件事。用两张卡对照，最容易看出通信对象为什么不同。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 820px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大图片：两卡 DP 与 PP 的计算对照：同步同一参数的梯度或点对点传阶段边界激活"><img width="1120" height="595" src="../public/diagrams/dp-pp-dataflow.svg" alt="两卡 DP 与 PP 的计算对照：同步同一参数的梯度或点对点传阶段边界激活" loading="lazy" /></button></div>
  <figcaption><div align="center">DP 的两个副本同步对应参数的梯度；PP 的两个阶段分别持有不同的层，前向传激活，反向传激活梯度。</div></figcaption>
</figure>
</div>

### Data Parallel：复制计算路径，切分样本

DP 的基本形式是让每个副本拥有一套完整的逻辑模型，对不同样本执行前向与反向。对于前面的 8 GPU 示例，DP=2 并不代表每张 GPU 都有完整模型：每个<strong>四卡 DP 副本</strong>内部还做 TP=2 和 PP=2。训练时，在<strong>相同 TP、PP 坐标</strong>的 Rank 之间同步对应参数的梯度。若采用 ZeRO/FSDP 等技术，状态的所有权与通信路径还会改变。

### Pipeline Parallel：按层分阶段

PP 把连续的一组完整 block 放到每个阶段。在未叠加 TP、SP 或 CP 的例子里，阶段之间点对点传递形状 [b, S, H] 的 microbatch 激活。反向沿相反方向传激活梯度。多个 microbatch 可以同时在不同阶段运行。

在 8 GPU 示例中，Stage 0 计算第 0–11 层，Stage 1 计算第 12–23 层。若暂时忽略 TP/SP 对阶段边界布局的影响，一个 Microbatch 的边界激活形状为 $[2, 4096, 4096]$。使用 BF16，每次单向传输的激活大小记为 $M_{\mathrm{act}}$：

$$
\begin{aligned}
M_{\mathrm{act}} &= 2\times4096^2\times 2\,\mathrm{B} \\
                 &= 64\,\mathrm{MiB}.
\end{aligned}
$$

这只是<strong>一个 Microbatch 的单个 Stage 边界激活</strong>，不包括反向梯度、额外通信或流水调度开销。PP 的关键工程问题是 Microbatch 数量、Stage 负载均衡与 Pipeline Bubble。


### Sequence Parallel：让部分激活不必在整个 TP 组复制

在 Megatron 风格的 TP+SP 中，常将 Norm / 残差等位置的激活沿序列维保留为 $[B, S/T, H]$。进入需要完整 Token 的 Column Parallel GEMM 前，先在 TP 组 AllGather；Row Parallel GEMM 后使用 ReduceScatter，直接把输出恢复成 Token 分片。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 760px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：TP 组中 Sequence Parallel 的 Token 聚集与归约分片形状"><img width="760" height="502" src="../public/diagrams/sequence-parallel-layout.svg" alt="TP 组中 Sequence Parallel 的 Token 聚集与归约分片形状" loading="lazy" /></button></div>
  <figcaption><div align="center">AllGather 恢复完整 Token，Row Parallel 产生部分和，ReduceScatter 求和后重新保留各自的 Token 分片。</div></figcaption>
</figure>
</div>

具体接回上面的两卡 GEMM：每张卡先拿一个 token 的完整特征；列并行投影前沿序列 AllGather，恢复两个 token；后面的行并行投影将两卡对同一位置的贡献相加，ReduceScatter 再让每卡只留一个 token。中间不是把每张卡的输出特征拼齐。

这解释了一个容易混淆的点：<strong>SP 和 CP 都出现“Token 切分”，但它们的目的和 Attention 跨卡依赖并不相同。</strong> SP 常用于降低 TP 场景中的激活冗余；CP 则要让超长上下文的 Attention 跨卡完成。

## 五　上下文并行与专家并行

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 660px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：张量并行切 Head 和上下文并行切 Token 的局部形状"><img width="660" height="282" src="../public/diagrams/tp-cp-shapes.svg" alt="张量并行切 Head 和上下文并行切 Token 的局部形状" loading="lazy" /></button></div>
  <figcaption><div align="center">标准 MHA 中，TP 沿 Head 维分组，CP 沿序列维分段；每个 Head 的宽度 Dₕ 不变。</div></figcaption>
</figure>
</div>

### Context Parallel：切 Token，但 Attention 还要看到全局上下文

CP 中每卡只负责 S / C 个 query token，head 数不因 CP 自身减少。FFN 逐 token 算本地分片。Attention 则跨卡取得可见的 K、V。计算全局分数的逻辑块形状为 [B, Nₕ, S / C, S]，可以逐块计算。

把四个 token 按连续位置分给两张卡。对于因果 Attention，GPU 0 上的前两个 Query 不能看后两个 token；GPU 1 上的后两个 Query 却都需要 GPU 0 的 K/V。切的是输出 token 的归属，不是把注意力限制在本卡内。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 820px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大图片：两卡 CP 因果示例：后半段 Query 需要前半段 KV，前半段不能访问未来"><img width="1120" height="395" src="../public/diagrams/cp-causal-dataflow.svg" alt="两卡 CP 因果示例：后半段 Query 需要前半段 KV，前半段不能访问未来" loading="lazy" /></button></div>
  <figcaption><div align="center">箭头画的是因果 Attention 的逻辑依赖，不是某个通信实现的逐步轨迹。各卡仍只保留自己负责的 Query 输出。</div></figcaption>
</figure>
</div>

设四张 GPU 组成 CP 组，每张卡持有 $S/4$ 个 Query 和相应的本地 K/V。对于本地 Query，它的注意力分母仍取决于<strong>所有可见 Key</strong>，而不是只有本地的 $S/4$ 个 Key。因此 CP 的通信不仅是“把输入分开”，还必须实现跨 GPU 的 Attention。

接下来要解决的是归一化：无论把 K/V 分片送到 Query 所在 GPU，还是留在原卡计算局部贡献，每个 Query 的最终权重都要用同一个全局分母。

### Expert Parallel：把 Token 派发到拥有专家权重的 GPU

EP 中 E 代表专家总数，Tₑ 代表路由到专家 e 的 token 数。若专家权重完整放在一张卡上，本地专家做 [Tₑ, H] → [Tₑ, Fₑ] → [Tₑ, H]。流程是 Dispatch → 专家 GEMM → Combine。如果同一个专家还做专家 TP，Megatron 的 All-to-All dispatcher 可以在这两次 EP 通信之间，插入专家 GEMM 前的 AllGather 和 GEMM 后的 ReduceScatter。

单卡时，每个 token 也要把它选中的专家输出加权相加，例如取两个专家时得到 $y_t=a_0E_0(x_t)+a_1E_1(x_t)$。仅做 EP 时，切的是这两个专家的权重归属，而不是权重矩阵的 K 或 N：Dispatch 将 token 送到有相应专家的卡，Combine 按原 token 身份收回贡献。下面的两卡 Top-2 图已经把这条往返画出；这里的加权相加不是 TP 组对同形状矩阵做一次 AllReduce。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 780px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：两个 Token 经 Top-2 路由派发到专家，再按原位置合并"><img width="780" height="439" src="../public/diagrams/expert-parallel-dispatch.svg" alt="两个 Token 经 Top-2 路由派发到专家，再按原位置合并" loading="lazy" /></button></div>
  <figcaption><div align="center">一个 Token 可发往多个专家；不同专家的输出返回后，按该 Token 对应的路由权重与逆映射完成合并。</div></figcaption>
</figure>
</div>

与 CP 的 Token-to-Token 注意力依赖不同，EP 的跨 GPU 通信来自 <strong>Router 选出的 Token-to-Expert 映射</strong>。实际通信量取决于专家分布、Token 数、Top-k 与负载不均；不是简单由专家数 $E$ 除以 EP 度就能判断耗时。没有 MoE 层的稠密模型也不需要 EP。

## 六　分布式 Attention 与跨设备归一化

要理解 Ring 与 Tree Attention，先回答一个问题：<strong>一个 Query 的 Key 分散在多张 GPU 上，为什么不能把每张卡独立计算的 Softmax 输出直接相加？</strong>

因为 Softmax 的分母是对<strong>全部可见 Key</strong>计算的。各 GPU 只对自己的 Key 归一化，会得到不同的局部分母；它们的局部输出直接求和或取平均，一般不等于全局 Attention。

可以用只有两个 Key 的例子看出差别：GPU 0 持有 $s_0=0,v_0=0$，GPU 1 持有 $s_1=2,v_1=10$。各 GPU 对自己的唯一 Key 做 Softmax，局部输出分别为 0 和 10；直接取平均得到 5。然而真正的全局输出是

$$
O=\frac{e^0\cdot 0+e^2\cdot 10}{e^0+e^2}\approx 8.81.
$$

因此，跨 GPU 需要合并的不只是“算完的向量”，还包括能够恢复全局 Softmax 归一化权重的信息。

### Online Softmax：将全局归一化变成可合并的状态

先固定一个 batch、head 和 query。令 sᵢ 为该 query 对第 i 个可见 key 的注意力分数，pᵢ 为归一化后的权重。Online Softmax 要在分块扫描时恢复的，就是下面这个全局权重。

$$
\begin{aligned}
p_i &= \frac{\exp(s_i)}{\sum_j \exp(s_j)} \\
m &= \max_j s_j \\
p_i &= \frac{\exp(s_i-m)}{\sum_j \exp(s_j-m)}
\end{aligned}
$$

求和沿 key 维进行。分子和分母同乘 exp(−m)，结果相同，并能避免指数上溢。掩码位置的权重为 0。下面的 Online Softmax 把跨所有可见 key 的归一化改成逐块更新。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure asb-figure--source" style="--asb-figure-width: 760px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大图片：Online Softmax 的跨块归一化状态更新"><img width="760" height="319" src="../public/diagrams/online-softmax.svg" alt="Online Softmax 逐块遍历 KV Tile，并更新运行最大值、指数和与加权输出的原创矢量数据流图" loading="lazy" /></button></div>
  <figcaption><div align="center">Online Softmax：逐块扫描 KV 并维护归一化状态</div></figcaption>
</figure>
</div>

$$
\begin{aligned}
m' &= \max(m,\enspace  \max s_j) \\
\alpha &= e^{m-m'} \\
w_j &= e^{s_j-m'} \\
\ell' &= \alpha\enspace \ell + \sum_j w_j \\
a' &= \alpha\enspace a + \sum_j w_j\enspace V_j \\
O &= \frac{a'}{\ell'}
\end{aligned}
$$

固定某个 Query 行，j 是当前块内有效 Key 的下标，不是块编号。sⱼ 是该 Key 的分数，Vⱼ 是对应的 Value，wⱼ 是以当前最大值为基准的未归一化权重。每行维护运行最大值 m、指数和 ℓ、未归一化的加权和 a，初始为 (−∞, 0, 0)。

把旧累积量乘 α，是为了把旧块和新块的指数权重放在同一个最大值基准下。第一个有效块的旧权重取零。全部有效块处理完后 O = a / ℓ。全掩码块可跳过，全掩码行的输出由实现约定，这里取零。

### FlashAttention 的分块前向过程

以下是核心前向的数据流，略去投影层、dropout、反向和硬件调度细节。m、ℓ 按 query 行更新，a 的每行是一个 value 向量。

```python
for Q_i in query_tiles(Q):
    m ← -∞, l ← 0, a ← 0
    for (K_j, V_j) in key_value_tiles(K, V):
        s ← Q_i @ transpose(K_j) / sqrt(D_h) + mask(i, j)
        for r in rows_with_visible_keys(s):
            m_new ← max(m[r], max(s[r]))
            alpha ← exp(m[r] - m_new)
            p ← exp(s[r] - m_new)
            l[r] ← alpha * l[r] + sum(p)
            a[r] ← alpha * a[r] + p @ V_j
            m[r] ← m_new
    write O_i ← a / l for rows with l > 0, else 0
```

Q、K、V 按 tile 搬到片上，分数和概率就地消费，避免把完整 [S, S] 写入 HBM。密集 Attention 仍有平方级计算。伪代码说明的是分块和归一化原则，实际 kernel 会改变循环顺序、并行方式和流水排程。

把单卡分块过程延伸到多卡，每张 GPU 都可以对本地 K/V 计算 $(m,\ell,a)$。局部最大值与指数和不能直接求和，但可以通过<strong>最大值重标定</strong>合并；这正是下面 Tree Attention 使用的数学基础。

不过分布式 Attention 不一定都选择传输统计量：Ring Attention 的主要做法是让 K/V 块流向保留 Query 的 GPU，然后在 Query 所在 GPU 上持续更新 Online Softmax 状态。下面先对比它们各自交换的数据。

### Ring、Tree 与 Ulysses 的通信对象

当上下文被切到多个 GPU 时，每个 Query 都需要汇聚所有可见 Key 的贡献。不同算法对通信对象的选择，决定了性能特征。

### Ring Attention：K/V 分片轮转

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure asb-figure--source" style="--asb-figure-width: 680px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大图片：四 GPU Ring Attention 的 K/V 分片轮转"><img width="680" height="271" src="../public/images/parallel/figure-5.svg" alt="四 GPU Ring Attention 中的 K/V 分片轮转" loading="lazy" /></button></div>
  <figcaption><div align="center">Context Parallelism 中的 Ring Attention 数据交换</div></figcaption>
</figure>
</div>

设 CP 组有 C 个 rank。rank r 保留本地 Qᵣ，大小是 [B, S / C, Nₕ, Dₕ]，并持有自己的 Kᵣ、Vᵣ。每轮用当前 K、V 块计算局部 Attention，同时把 K、V 转给环上的邻居并接收下一块。mask 决定哪些 query-key 对有效。各 rank 用前面的 Online Softmax 合并各块的贡献，计算结束时只产生自己 query 分片的输出。

<strong>这里的 Ring 不是 Ring AllGather。</strong> Ring Attention 沿设备环传递 K/V 分片，让每个 Query 分片依次访问全局上下文；Ring AllGather 则是集合通信的一种实现算法，传输的可能是线性层输入激活。两者可以使用相似的网络拓扑，但通信对象、计算依赖和最终目的并不一样。

### Tree Attention：Softmax 统计量的树形归约

Ring Attention 的思路是把 K/V 分片沿环传到需要计算的位置；另一条路线是不搬运整段 K/V，而是让设备分别计算当前 Query 对本地 K/V 分片的贡献，再对结果进行归约。<strong>Tree Attention</strong>（这里指 *Topology-aware Decoding for Long-Context Attention on GPU Clusters*）主要面向分布式长上下文 <strong>decode</strong>，利用树形归约以及分层互连来降低跨设备传输与同步开销。

假设各 GPU 持有不同的 K/V 分片，而本次解码的 Query 可以在参与计算的设备上获得。GPU `r` 对其本地可见的 Key 计算三个统计量：局部最大值 `m_r`、以该最大值为基准的指数和 `l_r`，以及尚未归一化的加权向量 `a_r`。这是前文 Online Softmax 的同一套数学量。两组统计量 `A`、`B` 可以按以下公式合并：

$$
\begin{aligned}
m &= \max(m_A,m_B) \\
\ell &= e^{m_A-m}\ell_A + e^{m_B-m}\ell_B \\
a &= e^{m_A-m}a_A + e^{m_B-m}a_B \\
O &= a/\ell
\end{aligned}
$$

这使得 Attention 结果能够按树形结构逐层归约：设备不必传输完整的历史 K/V，只需交换与当前 Query 对应的归约统计量（具体实现还需计入 Query 的分发等开销）。归约时仍需处理因果掩码、数值稳定性和全掩码行等情况。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure asb-figure--cover" style="--asb-figure-width: 780px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大图片：Ring Attention 通过环形传递 KV 分片；Tree Attention 计算局部统计量后执行树形归约的原创矢量对比图"><img width="780" height="313" src="../public/diagrams/ring-vs-tree-attention.svg" alt="Ring Attention 通过环形传递 KV 分片；Tree Attention 计算局部统计量后执行树形归约的原创矢量对比图" loading="lazy" /></button></div>
  <figcaption><div align="center">Ring 与 Tree Attention 的通信思路对比</div></figcaption>
</figure>
</div>

两者不能简单判断“哪个总是更快”：Ring Attention 的长序列训练 / prefill 路径与 Tree Attention 重点优化的长上下文 decode 路径并不完全相同，性能也受互连拓扑、序列长度、批大小和实现细节影响。

参考：[Tree Attention 原论文](https://arxiv.org/abs/2408.04093) · [代码实现](https://github.com/Zyphra/tree_attention)

### Ulysses：基于 All-to-All 的维度重排

还有一种不同的分布式 Attention 思路：<strong>DeepSpeed Ulysses</strong> 在设备间进行 All-to-All，使数据由序列维切分转换为 Head 维切分；每张卡随后对自己的 Head 计算 Attention，再进行反向的 All-to-All 还原布局。

可以这样归纳：<strong>Ring 交换 K/V 块，Tree 归约 Attention 统计量，Ulysses 重排切分布局。</strong> 它们解决的是跨设备获取全局上下文的问题，但具体通信方式不同。实际系统还可以组合多种方法。

参考：[DeepSpeed Ulysses](https://arxiv.org/abs/2309.14509)

::: tip 同名概念：Tree-structured Attention
上面的 Tree Attention 是一种<strong>跨设备的精确 Attention 归约算法</strong>。在推测解码、多分支推理或 Agent RL 中，“Tree Attention”还可能指根据<strong>共享前缀 / 树状生成路径</strong>复用计算的技术，例如 [DeFT](https://arxiv.org/abs/2404.00242) 和 [AREAL-DTA](https://arxiv.org/abs/2602.00482)。后者的“Tree”来自输入序列的分叉关系，而不是 GPU 归约拓扑。两类算法不能混为一谈。
:::

<table align="center">
<thead>
<tr>
<th>方法</th>
<th>跨卡主要交换什么</th>
<th>适合从哪个角度理解</th>
</tr>
</thead>
<tbody>
<tr>
<td>Ring Attention</td>
<td>K/V 分片</td>
<td>保留本地 Query，边接收 K/V 边算并累积</td>
</tr>
<tr>
<td>Tree Attention</td>
<td>Query 分发及每个 Query 的局部 Attention 统计量</td>
<td>KV 留在持有它的 GPU，上层合并 Softmax 状态</td>
</tr>
<tr>
<td>Ulysses</td>
<td>经 All-to-All 重排的序列 / Head 分片</td>
<td>先改变布局，再执行局部 Head Attention</td>
</tr>
</tbody>
</table>

<strong>Ring Attention ≠ NCCL Ring AllReduce，Tree Attention ≠ NCCL Tree AllReduce。</strong> 前者是完成 Attention 的算法与数据依赖，后者是通信库实现集合操作时可能采用的拓扑 / 算法。通信库内部使用什么 Ring、Tree 或其他算法，不能直接从 Attention 名称反推。

对于长上下文、单步 Query 很少的 Decode，发送与 Query 数相关的统计量可能比沿环搬运大块历史 K/V 更有利；而 Prefill/训练的大块 Query 计算和硬件互连会改变性能权衡。不能脱离 Query 长度和设备拓扑直接断言哪一种总是更快。

## 七　多维并行进程组与通信成本

把前文分工写成坐标：$(d,p,t)$ 分别对应 DP、PP、TP。8 GPU 示例的 $D=2,P=2,T=2$；固定其他坐标、只改变 $t$ 得到 TP 组；只改变 $p$ 得到 PP 流水；只改变 $d$ 得到对应参数分片的 DP 同步组。

若再引入独立 CP 维度，可扩展为 $(d,p,t,c)$。但 <strong>SP 通常复用 TP 组</strong>，不能盲目把 SP 度再乘进 GPU 总数；EP 的具体映射还要考虑 Expert DP、Expert TP 等框架选择。

### TP AllReduce 的通信量示例

在示例中，单个 Microbatch 的输出激活形状是 $[2, 4096, 4096]$，BF16 大小约为 <strong>64 MiB</strong>。使用 TP=2、且不启用 SP 的 Row Parallel 输出投影时，每个 Rank 各持有这个形状的部分和，因此需要归约后才能让两个 Rank 都获得完整结果。

对于理想化 Ring AllReduce、组大小 $R=2$、每 Rank 完整张量大小 $U=64\enspace \mathrm{MiB}$，单 Rank 发送量为：

$$
2\frac{R-1}{R}U = 64\enspace \mathrm{MiB}.
$$

接收量相同；真实时间还受到通信启动、链路拓扑、内核融合和重叠程度影响。这个公式不能直接代替端到端性能测量。

### Ring 集合通信的每 Rank 数据量

设通信组有 R 个 rank，完整逻辑张量大小为 U 字节，均匀分成 R 块。以下计量每个 rank 发出的 payload，接收量相同。若统计收发总量，需要再乘以 2。

<strong>Ring AllGather</strong>：单 rank 输入 U/R，输出 U。每轮发送 U/R，共 R−1 轮，发送量为 (R−1)·U/R。

<strong>Ring ReduceScatter</strong>：单 rank 输入 U，归约后保留 U/R。每轮发送 U/R，共 R−1 轮，发送量为 (R−1)·U/R。

<strong>Ring AllReduce</strong>：单 rank 输入和输出都是 U。先做 ReduceScatter，再做 AllGather，发送量为 2·(R−1)·U/R。

对应 TP+SP 的 AllGather，U 是收齐后的输入激活大小。对于 GEMM 后的 ReduceScatter 或 AllReduce，U 是每 rank 的完整部分和张量大小。这两处的 U 要分别按张量形状计算。

### 通信与计算重叠的布局约束

典型入口依赖是 <strong>AllGather → GEMM</strong>，先收齐算子要求的输入；出口依赖是 <strong>GEMM → ReduceScatter / AllReduce</strong>，先得到部分和再归约。拆成更小的 Chunk 后，某些输入收集、计算与输出归约可能流水化；但是否能重叠，要看 Buffer 生命周期、流同步、通信协议与硬件资源竞争。

### NCCL：通信算法还依赖具体拓扑与协议

以下列出 NCCL 的一些关键环节，帮助把前面 AllGather、ReduceScatter、AllReduce 的逻辑通信映射到实际执行。<strong>注意：这不是一次 AllReduce 必定按顺序执行的七个固定阶段</strong>。初始化、拓扑发现、协议选择、通道组织、GPU Kernel 与网络传输在不同硬件和协议下的执行路径可能不同。

<strong>NCCL 通信路径涉及的典型组件</strong>

<table align="center">
<thead>
<tr>
<th>阶段</th>
<th>核心操作</th>
<th>备注</th>
</tr>
</thead>
<tbody>
<tr>
<td>初始化（建链）</td>
<td>初始化通信域及连接资源</td>
<td>单节点通信路径取决于硬件互连，不一定使用 TCP</td>
</tr>
<tr>
<td>拓扑发现</td>
<td>发现 GPU 和网络互连拓扑</td>
<td>NVLink、PCIe、InfiniBand 等</td>
</tr>
<tr>
<td>Ring/Tree 等通信组织</td>
<td>根据算法和拓扑组织通信关系</td>
<td>具体选择因规模与硬件而异</td>
</tr>
<tr>
<td>Channel 分配</td>
<td>分块并安排多路传输</td>
<td>通道数和各通道分到的数据量取决于实现</td>
</tr>
<tr>
<td>Proxy 线程</td>
<td>某些通信协议或网络路径需要 CPU 端 Proxy 协作</td>
<td>并非每个 Channel 都必然有独立线程</td>
</tr>
<tr>
<td>QP 建立</td>
<td>RDMA 网络路径可能需要建立 Queue Pair</td>
<td>单机 NVLink/PCIe 路径不一定涉及 QP</td>
</tr>
<tr>
<td>数据传输</td>
<td>通过选定协议与互连传输数据</td>
<td>RDMA 只是可能的传输方式之一</td>
</tr>
</tbody>
</table>

#### 同样是 AllReduce，NCCL 怎么选算法？

AllReduce 规定的是<strong>各卡把数据归约后都拿到结果</strong>。Ring 和 Tree 则是实现同一个操作的不同走法：Ring 让数据块沿环逐步归约和分发；Tree 让数据沿树汇总，再把结果向下分发。支持对应硬件和通信路径时，NVLS、NVLSTree 或 CollNet 也可能参与选择。

NCCL 默认会对可用的<strong>算法与协议组合</strong>估算时间。算法决定数据怎么在卡之间走（如 Ring、Tree）；协议决定数据怎么分块和传送（如 Simple、LL、LL128）。同一个 TP 组，两次 AllReduce 的消息大小不同，就可能选出不同的组合。小消息更在意启动和逐步通信的延迟，树形方案可能占优；大消息更在意有效带宽，环形方案可能占优。这不是固定规则，也没有一个适用于所有机器的切换阈值：参与的卡数、节点间链路和可用协议都会影响结果。

`NCCL_ALGO` 和 `NCCL_PROTO` 可以限制候选，方便做对照实验；通常先观察默认选择，用 `NCCL_DEBUG=INFO` 和 `NCCL_DEBUG_SUBSYS=TUNING` 查看调优信息。完整建连顺序与 Ring 的算例见 [NCCL 通信怎么选](./nccl-allreduce-communication.md)。

## 八　八 GPU 示例的前向与反向流程

沿一个 Microbatch 的数据流，可以将 8 张 GPU 的前向与反向执行对应到以下阶段：

1. <strong>DP 分样本。</strong> 两个 DP 副本获得不同的 Microbatch；每个副本由四张 GPU 合作执行同一个逻辑模型。
2. <strong>PP 分层。</strong> Stage 0 计算前 12 层，随后把边界激活传给 Stage 1；Stage 1 计算后 12 层。
3. <strong>TP 分算子。</strong> 每个 Stage 的两张 GPU 各负责 16 个 Attention Head 和 5504 个 FFN 中间特征；输出投影产生相同位置的部分和，通过 TP 归约形成下一算子所需布局。
4. <strong>反向沿相反依赖传播。</strong> PP 在阶段之间传回激活梯度；TP 的各个分片分别计算局部梯度和必要的集合通信。
5. <strong>DP 同步梯度。</strong> 在对应 TP / PP 坐标之间，对相同参数分片的梯度执行同步或使用相应的分布式优化器方案更新状态。

本示例是<strong>稠密模型</strong>且 CP=EP=1。因此不会发生跨 GPU 的专家 Dispatch，也不需要 Ring/Tree Attention 的 CP 数据流。如果后续把上下文再沿 CP=2 切分，必须重新计算 world size、每 Rank Q/K/V 形状以及跨设备 Attention 的通信代价；不能在原有 8 GPU 拓扑上凭空再添一个独立维度。

### 关键机制辨析

<strong>Q：Column Parallel 后是不是一定要 AllGather？</strong> 不一定。若下游直接消费分片（例如紧接的 Row Parallel），可以保持分片；是否收集取决于布局需求。

<strong>Q：为什么 Row Parallel 经常接 AllReduce / ReduceScatter？</strong> 因为各 Rank 计算的是同一输出位置的不同部分和，需要跨 Rank 求和。下一阶段是否保留完整 Token 决定归约后的输出布局。

<strong>Q：为什么 Ring/Tree Attention 不能直接等同于 NCCL 的 Ring/Tree？</strong> 因为前者规定 Attention 如何组织 Query、K/V 与 Softmax 统计量；后者是集合通信的一种底层实现路线，两者处于不同抽象层。

## 结论：并行的核心是数据所有权与依赖

从单卡到多卡，最重要的不是列出多少种并行名称，而是把每个边界写成三个问题：

- <strong>谁拥有参数与激活？</strong> 按样本、层、特征、Token，还是专家切分？
- <strong>算子需要什么输入布局？</strong> 是本地独立可算、需要别的分片，还是需要归约同一输出位置的部分和？
- <strong>交换什么，交换多少，何时交换？</strong> 是激活、梯度、K/V、路由 Token，还是 Softmax 统计量？通信能否与计算重叠？

这套判断方法可以继续用于理解分布式训练、长上下文推理、MoE 路由和强化学习后训练框架中的训推数据流。

## 扩展：Attention Kernel 与 KV Cache 管理

以下内容与并行设计相关，但属于<strong>不同抽象层</strong>：FlashAttention 主要关注单 GPU Attention 的 IO / Kernel 执行，PagedAttention 关注推理 KV Cache 的逻辑块映射，LMCache / Mooncake / HiCache 关注缓存的层次与跨系统迁移。它们可以和 TP / CP 等并行策略同时存在，不应混作并行度的独立轴。

### FlashAttention v1–v4 演进

<div class="asb-table-kicker">FlashAttention 各版本的核心优化</div>

<table align="center">
<thead>
<tr>
<th>版本</th>
<th>主要改变</th>
</tr>
</thead>
<tbody>
<tr>
<td>FA1</td>
<td>IO 分块与在线归一化，降低 HBM 流量。</td>
</tr>
<tr>
<td>FA2</td>
<td>改善线程块和 warp 的工作分配，减少非矩阵乘操作。</td>
</tr>
<tr>
<td>FA3</td>
<td>面向 Hopper，利用 TMA 和 Tensor Core 异步流水，支持 FP8 路径。</td>
</tr>
<tr>
<td>FA4</td>
<td>面向 Blackwell，联合设计算法和流水，使用指数近似等手段缓解计算单元增长不均衡。</td>
</tr>
</tbody>
</table>

<strong>各版本的变化可归纳为：</strong>

<strong>v1 · 减少显存读写。</strong> 分块加载 Q、K、V，用 Online Softmax 在片上累积结果，避免把整张注意力矩阵写回 HBM。

<strong>v2 · 改善并行和线程分工。</strong> 增加沿序列维的并行度，调整线程块内的 warp 分工，减少非矩阵乘操作和共享内存通信。

<strong>v3 · 面向 Hopper 的异步流水。</strong> 将数据搬运、矩阵乘与 Softmax 交错执行，结合 warp specialization，并提供 FP8 路径。

<strong>v4 · 面向 Blackwell 的流水与归约。</strong> 使用更大的 tile 和异步 MMA，减少指数计算与重缩放开销，并用 Tensor Memory 和双 CTA MMA 降低反向共享内存流量和原子累加开销。

### MHA、GQA、MQA、MLA 如何影响并行布局与 KV 体积

这些名称描述模型结构。用 n、k 表示 query 和 KV head 数。在均匀分组下，每组 n / k 个 query head 共享一个 KV head。MHA 有 k = n，GQA 有 1 < k < n，MQA 有 k = 1。等宽 K、V、每元素 w 字节时，普通 KV payload 为 2 · k · Dₕ · w 字节每 token 每层，忽略框架副本和分配开销。

MLA（Multi-head Latent Attention）使用低秩潜变量压缩 KV。以 DeepSeek-V2 为例，缓存可保留宽度 Lᵥ 的 KV latent 和宽度 R 的独立 RoPE key 分量。两者精度相同时，对应的 payload 是 (Lᵥ + R) · w。实现可以吸收部分上投影，避免每步都显式展开全部历史 K、V。

对于 TP 切分，必须核对 Q Head 数、KV Head 数与 TP 度的整除关系；GQA/MQA 的 KV Head 很少时，具体实现可能采取复制、共享或其他策略，而不是强行平均分配。

### PagedAttention 与多级 KV Cache

推理服务还需要解决另一个独立问题：历史 K/V 怎样存放、查找、复用并迁移，而不是只考虑一次 Attention 如何在 GPU 之间计算。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure asb-figure--source" style="--asb-figure-width: 680px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大图片：PagedAttention 逻辑 KV 块到物理块的映射"><img width="680" height="271" src="../public/images/parallel/figure-4.svg" alt="PagedAttention 中逻辑 KV 块与物理存储块的映射" loading="lazy" /></button></div>
  <figcaption><div align="center">PagedAttention 的 KV Cache 块映射</div></figcaption>
</figure>
</div>

PagedAttention 关注的是 KV Cache 的<strong>逻辑位置与物理存储块之间的映射</strong>，不是新的一种跨 GPU Attention 并行轴。若每个 KV block 容纳 J 个 token，逻辑位置 t 的块号是 floor(t/J)，块内偏移是 t mod J。块表把逻辑块号映射到物理块，物理块可不连续。请求增长时按需申请，支持前缀共享，减少碎片和预留浪费。每个有效 token 的 KV payload 由模型结构和精度决定。

### LMCache、Mooncake 与 HiCache：缓存管理的不同层次

<div class="asb-table-kicker">KV Cache 相关系统对比</div>

<table align="center">
<thead>
<tr>
<th>项目</th>
<th>是什么</th>
<th>层级</th>
</tr>
</thead>
<tbody>
<tr>
<td>LMCache</td>
<td>独立的 KV Cache 管理层，挂在 vLLM/SGLang 外面</td>
<td>

引擎外置的"存储中间件"

</td>
</tr>
<tr>
<td>Mooncake</td>
<td>以 KVCache 为中心的分离式推理架构（PD 分离 + 分布式缓存池）</td>
<td>集群级架构</td>
</tr>
<tr>
<td>HiCache</td>
<td>SGLang 内置的三级缓存模块</td>
<td>引擎内部机制</td>
</tr>
</tbody>
</table>

<strong>LMCache：引擎外置的 KV Cache 管理层。</strong> 它关注 KV Cache 跨请求的复用、卸载和跨存储层迁移。常见层级包括 GPU HBM（活跃工作集）、CPU DRAM（热缓存）、本地 SSD / NVMe，以及远端存储。前缀复用、缓存卸载和 Prefill/Decode 间的传输是相关但不同的使用方式。

<strong>Mooncake：面向 Prefill/Decode 分离的分布式 KV Cache 架构。</strong> 它利用集群的 CPU 内存、存储设备与网络资源，跨 Prefill 和 Decode 阶段传输、管理 KV Cache，从系统级减少重复计算和资源闲置。

<strong>HiCache：推理引擎内的分层缓存机制。</strong> 可以按 GPU HBM、CPU 主机内存和外部 / 分布式存储的层级理解。它与 PagedAttention 不是互斥方案：前者关注缓存层次与迁移，后者关注 KV 的逻辑块和物理块映射。

## 参考资料与进一步阅读

[Megatron Core 并行指南](https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/parallelism-guide.html) · [Megatron Core 上下文并行](https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/features/context_parallel.html) · [Megatron Core MoE Dispatcher](https://docs.nvidia.com/megatron-core/developer-guide/latest/apidocs/core/core.transformer.moe.token_dispatcher.html)

[早期 Megatron-LM](https://arxiv.org/abs/1909.08053) · [Megatron 的三维并行](https://arxiv.org/abs/2104.04473) · [Megatron 序列并行](https://arxiv.org/abs/2205.05198) · [DeepSpeed 流水线与三维并行](https://www.deepspeed.ai/tutorials/pipeline/) · [ZeRO](https://arxiv.org/abs/1910.02054)

[GQA](https://arxiv.org/abs/2305.13245) · [DeepSeek-V2 与 MLA](https://arxiv.org/abs/2405.04434) · [FlashAttention](https://arxiv.org/abs/2205.14135) · [FA2](https://arxiv.org/abs/2307.08691) · [FA3](https://arxiv.org/abs/2407.08608) · [FA4](https://arxiv.org/abs/2603.05451)

[PagedAttention](https://arxiv.org/abs/2309.06180) · [Ring Attention](https://arxiv.org/abs/2310.01889) · [DeepSpeed Ulysses](https://arxiv.org/abs/2309.14509)

[NCCL 性能估算](https://github.com/NVIDIA/nccl/blob/master/docs/contrib/architecture/learning/en/math-and-performance.md) · [NCCL 环境变量](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html#nccl-algo)
