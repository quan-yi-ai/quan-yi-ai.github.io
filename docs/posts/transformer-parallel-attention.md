---
title: Transformer 的多维并行与跨卡通信
description: 从单卡 Transformer 的张量形状出发，推导 TP、DP、PP、SP、CP、EP 的切分与通信，以 8 卡示例串联 Ring/Tree Attention 和 NCCL 通信成本。
sidebar: false
aside: right
outline: [2, 2]
pageClass: asb-reading
editLink: false
lastUpdated: false
tags: [training]
---

<div class="asb-story-header">
  <div class="asb-story-breadcrumb"><a href="./index.md">← 返回文章列表</a></div>
  <h1 id="并行方式" tabindex="-1">Transformer 的多维并行与跨卡通信</h1>
</div>

拿 8 张 GPU 训练一个 24 层 Transformer。先把卡分成两个四卡队伍，每队接不同样本（DP=2）。跟着其中一个 microbatch 看：它先跑前 12 层，再跑后 12 层（PP=2）；每段各用两张卡，两张卡一起算同一层（TP=2）。**同一个 microbatch，为什么有时候要给另一张卡整份激活，有时候只要把两份部分和相加？** 前者是换一段模型继续算，后者是共同算完同一个输出。这就是本文要区分的两种跨卡依赖。

先看一个 microbatch 在这套配置下如何完成前向和反向传播，再拆开看 TP 为什么要把部分和加起来，以及上下文太长时，Attention 又为什么需要交换 K/V 或归约 Softmax 状态。

## 8 卡并行示例：前向与反向传播 {#八-八-gpu-示例的前向与反向流程}

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure asb-figure--cover" style="--asb-figure-width: 820px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大图片：8 卡并行示例中的进程组与流水阶段"><img width="820" height="395" src="../public/diagrams/parallel-8gpu-layout.svg" alt="8 卡并行示例中的进程组与流水阶段" loading="lazy" /></button></div>
  <figcaption><div align="center">8 卡并行拓扑：两个 DP 副本，每个副本划分两个 PP Stage，每个 Stage 包含一个两卡 TP 组</div></figcaption>
</figure>
</div>

### 一个 microbatch 怎么走完前向和反向

沿一个 Microbatch 的数据流，可以将 8 张 GPU 的前向与反向执行对应到以下阶段：

1. <strong>DP 分样本。</strong> 两个 DP 副本获得不同的 Microbatch；每个副本由四张 GPU 合作执行同一个逻辑模型。
2. <strong>PP 分层。</strong> Stage 0 计算前 12 层，随后把边界激活传给 Stage 1；Stage 1 计算后 12 层。
3. <strong>TP 分算子。</strong> 每个 Stage 的两张 GPU 各负责 16 个 Attention Head 和 5504 个 FFN 中间特征；输出投影产生相同位置的部分和，通过 TP 归约形成下一算子所需布局。
4. <strong>反向沿相反依赖传播。</strong> PP 在阶段之间传回激活梯度；TP 的各个分片分别计算局部梯度和必要的集合通信。
5. <strong>DP 同步梯度。</strong> 在对应 TP / PP 坐标之间，对相同参数分片的梯度执行同步或使用相应的分布式优化器方案更新状态。

本示例是<strong>稠密模型</strong>且 CP=EP=1。因此不会发生跨 GPU 的专家 Dispatch，也不需要 Ring/Tree Attention 的 CP 数据流。如果再加独立的 CP=2，且 DP、PP、TP 都不变，就需要 16 张卡；如果仍只有 8 张卡，则要降低其他维度或重新安排进程组。两种做法都需要重新计算每个 rank 的 Q/K/V 形状和跨卡通信量。

### 8 卡并行配置 {#八-gpu-组合并行示例}

这 8 张卡按 DP=2、PP=2、TP=2 划分。后文计算投影矩阵形状、估算通信量和划分进程组时，都沿用下表中的参数。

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

对于这个示例，每个 PP Stage 负责约 12 层；每个 TP Rank 负责 16 个 Attention Head、5504 个 FFN 中间特征。DP 两个副本处理不同的样本。

该配置用于推导张量形状与通信量，并非某款模型的推荐部署。起初只考虑均匀切分的 Transformer block；词表并行、训练调度、参数分片与整步通信量在后续分别展开。

## 一　Transformer 并行的目标与切分维度

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure asb-figure--cover" style="--asb-figure-width: 780px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大图片：并行方式的原创矢量概念图：从单卡 Transformer 的 Attention 和 FFN 到 TP、PP、DP、CP、EP、SP 切分轴，再到四张 GPU 的分布式执行"><img width="780" height="298" src="../public/diagrams/parallel-overview.svg" alt="并行方式的原创矢量概念图：从单卡 Transformer 的 Attention 和 FFN 到 TP、PP、DP、CP、EP、SP 切分轴，再到四张 GPU 的分布式执行" /></button></div>
  <figcaption><div align="center">从单卡计算到分布式并行的六种切分方式</div></figcaption>
</figure>
</div>

开始选分工前，先找是什么放不下或跑不动。在 8 卡例子里，PP 分的是层，TP 分的是层内矩阵，DP 则用额外的模型副本提高吞吐。如果压力来自长序列或路由专家，继续加 DP 副本未必能解决。下表把几种切法放回各自的瓶颈：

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
<td>参数、梯度和优化器状态的常驻显存太大</td>
<td>FSDP（Fully Sharded Data Parallel，全分片数据并行）/ ZeRO</td>
<td>沿 DP 组分片训练状态；按需聚合参数、归约梯度，不新增计算并行维</td>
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

开头的 8 卡示例把两者组合起来：两个 DP 副本处理不同样本，而一个副本内部的 TP 卡共同计算同一层。这里的“副本”指整个模型副本，不是指一张卡。

### 多维并行下，每张卡存什么？ {#六种并行下-每张卡存什么}

两卡例子已经分清了按样本和按特征切分。把同样的判断扩到 8 卡：先确认一份模型由哪些卡合算，再看权重、激活和缓存有没有随这条轴一起切。下表只看所列策略本身带来的变化，SP 一行以 Megatron 的 TP+SP 为准。KV Cache 指推理时保存的缓存，激活、梯度和优化器状态主要看训练。均匀切分时的“约为几分之一”只适用于被切分的部分，不是整卡峰值显存的比例。

<table align="center">
<thead><tr><th scope="col">切分策略</th><th scope="col">每张卡持有的状态</th></tr></thead>
<tbody>
<tr><th scope="row">TP</th><td><strong>切层内张量</strong><br /><strong>权重：</strong>保留各层；可分片的矩阵约为 1/TP，Norm 等参数可复制。<br /><strong>KV Cache：</strong>标准 MHA 可按 KV head 均分；GQA/MQA 不一定能均分，部分实现会复制 KV head。<br /><strong>激活：</strong>Attention 和 FFN 内部的部分张量按 head 或特征切；未开启 SP 时，层内部分边界的残差流及其 Norm、Dropout 输入仍在 TP 组内复制。<br /><strong>梯度与优化器状态：</strong>分片权重对应的梯度和优化器状态也分片；复制的参数不满足统一的 1/TP。</td></tr>
<tr><th scope="row">PP</th><td><strong>切层</strong><br /><strong>权重：</strong>只持有本阶段的层；层数均匀不代表参数量均匀。<br /><strong>KV Cache：</strong>同一请求只缓存本阶段各层的 K/V；各层规格一致且层数均分时，约为 1/PP。<br /><strong>激活：</strong>保存本阶段所需激活；峰值还取决于同时在途的 microbatch、调度和重计算。<br /><strong>梯度与优化器状态：</strong>只对应本阶段持有的参数。</td></tr>
<tr><th scope="row">DP</th><td><strong>切样本</strong><br /><strong>权重：</strong>普通 DP 每个副本都有完整的逻辑模型；只用 DP 时每卡一份。<br /><strong>KV Cache：</strong>推理副本各自缓存所服务的请求，不因 DP 切分同一请求的 K/V。<br /><strong>激活：</strong>每卡只保存本地样本的激活；单个样本的层内张量不因 DP 切分。<br /><strong>梯度与优化器状态：</strong>普通 DP 每个副本保留完整梯度和优化器状态，并在更新前同步梯度；ZeRO 按阶段分片。</td></tr>
<tr><th scope="row">FSDP / FSDP2</th><td><strong>沿 DP 组切训练状态</strong><br /><strong>权重：</strong>全分片时，每个 rank 常驻约 1/DP，计算前临时聚合当前模块的参数。<br /><strong>KV Cache：</strong>不负责推理 KV Cache 的切分。<br /><strong>激活：</strong>各 rank 保存本地样本需要的激活，FSDP 本身不切分激活。<br /><strong>梯度与优化器状态：</strong>梯度 ReduceScatter 后由对应 rank 更新本地参数分片和优化器状态。完整模块参数、临时梯度、预取缓冲和激活仍会形成显存峰值。</td></tr>
<tr><th scope="row">CP</th><td><strong>切上下文 token</strong><br /><strong>权重：</strong>参数不因 CP 分片。<br /><strong>KV Cache：</strong>如果推理实现也沿 token 分片缓存，持久 K/V 可约为 1/CP；训练中本地 K/V 分片不等于推理 KV Cache。<br /><strong>激活：</strong>逐 token 的激活在均分时约为 1/CP；Attention 的临时缓冲取决于通信实现。<br /><strong>梯度与优化器状态：</strong>梯度贡献需跨 CP 组汇总；参数梯度和优化器状态本身不因 CP 分片。</td></tr>
<tr><th scope="row">SP</th><td><strong>在 TP 组内切部分激活的 token</strong><br /><strong>权重：</strong>沿用 TP 的权重布局，不再切一遍。<br /><strong>KV Cache：</strong>沿用 Attention 的 TP 布局，SP 本身不切缓存。<br /><strong>激活：</strong>Norm、Dropout 和残差路径上的部分激活沿 token 切；进入相应 GEMM 前会聚集 token，不是整层激活都除以 TP。<br /><strong>梯度与优化器状态：</strong>沿用 TP 布局；SP 不新增梯度或优化器状态分片。</td></tr>
<tr><th scope="row">EP</th><td><strong>切路由专家</strong><br /><strong>权重：</strong>各卡只放分配给自己的路由专家；均匀分配时专家数约为 1/EP。Attention 和共享专家不由 EP 这一维切分。<br /><strong>KV Cache：</strong>EP 本身不改变 Attention 的 KV Cache 布局。<br /><strong>激活：</strong>专家计算处理所有被派发到本地专家的 token，也包括其他卡发来的 token；峰值随路由和负载变化。<br /><strong>梯度与优化器状态：</strong>本地持有路由专家的梯度和优化器状态；非路由专家部分遵循其自身的并行布局。</td></tr>
</tbody>
</table>

[ZeRO 论文](https://arxiv.org/abs/1910.02054)提出的三阶段是逐步增加分片范围：Stage 1 分优化器状态，Stage 2 再分梯度，Stage 3 也分参数。分片大小说的是各卡所持有的状态，不能直接用来估算计算时临时聚合后的显存峰值。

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

#### 同一个 GEMM，三种通信 {#tp-gemm-collectives}

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 820px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大图片：双卡 GEMM 的切分轴与三种集合通信"><picture data-full-figure><source media="(max-width: 640px)" srcset="../public/diagrams/mobile/tp-gemm-collectives.svg" width="390" height="880" /><img width="1120" height="957" src="../public/diagrams/tp-gemm-collectives.svg" alt="同一个两行两列矩阵乘：切 N 后如需完整结果则拼列；切 K 后要按位置加部分和，可以让每卡保留完整结果，也可以让各卡只留自己的 token 行" loading="lazy" /></picture></button></div>
  <figcaption><div align="center">两张卡算同一个 GEMM。切 N 产出不同的列；切 K 产出相同位置的部分和。点图可查看每张卡的具体数值和输出形状。</div></figcaption>
</figure>
</div>

图中使用 $Y=XW$，所以 $W$ 的形状是 $[K,N]$。PyTorch Linear 把权重存成 $[N,K]$，计算时使用转置，因此光说“横切”或“竖切”容易把逻辑轴看反。**先问本地结果是不同位置的成品，还是同一个位置的部分和，再问下游要完整结果还是分片。** 切 N 时，图里的 AllGather 是“下游需要完整输出”才走的路线；如果分片直接接下一层行并行，前向不必做这次收集。

**GEMM 前还有一笔可能发生的激活通信。** 切 N 只分了权重的输出特征，每张卡还需要同一批 token 的完整输入 $X$。这份输入是否要传，取决于上游的布局：

- **$X$ 已在各 TP rank 上复制**：本层直接读取本地副本，不需要再做一次 Broadcast。比如上一层行并行的 AllReduce 就可能已经给每卡留下完整激活；那笔通信在上一层。
- **完整的 $X$ 只在一个 rank 上**：若其余 rank 都需要整份输入，可由源 rank 做 Broadcast。这是这一种输入布局的处理方式，不是列并行的固定步骤。
- **$X$ 沿序列分在各 rank 上（Megatron TP+SP）**：通常在列并行 GEMM 前沿序列 AllGather，使每卡看到本次 GEMM 所需的 token。GEMM 后若还要收集，则是沿输出特征 $N$ 拼 $Y$ 的列，和前者不是同一次通信。

切 K 时，每张卡只需要与自己权重行分片对齐的输入特征。如果上游列并行已经产出这份分片，就直接消费，不必先收齐整份 $X$ 再拆开。

输入特征片对齐以后，AllReduce 与 ReduceScatter 使用同一批切 K 的局部 GEMM 结果。区别不在乘法，而在**归约的结果留在哪里**：AllReduce 让两张卡各留一份完整输出；图中开启 SP 的 ReduceScatter 让两张卡各拿一个 token 段，无需先在每卡生成一份完整输出再丢掉一半。本例假设 batch size $B=1$、序列长度 $S=2$，此时 $M=2$。一般情况下展平后的 $M=B\times S$；SP 按序列轴分片，不是沿输出特征 $N$ 分。前向的通信决定张量布局，反向按相应梯度依赖传递，具体见本节 MLP 前反向。

### Attention Head 切分与输出归约

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure asb-figure--source" style="--asb-figure-width: 760px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大图片：张量并行的 Attention Head 切分与部分和归约"><img width="760" height="318" src="../public/diagrams/tp-attention-heads.svg" alt="TP Attention 的 Head 切分和两个 GPU 的输出投影部分和归约矢量图" loading="lazy" /></button></div>
  <figcaption><div align="center">Tensor Parallelism：每卡处理部分 Attention Head，输出投影后归约部分和</div></figcaption>
</figure>
</div>

每个 rank 的 Q、K、V 权重按输出特征列切为 [H, A / T]，都处理完整 S 个 token。MHA 的每张卡负责 Nₕ / T 个完整 head，head 宽度 Dₕ 不变。本地分数形状为 [B, Nₕ / T, S, S]。本地 head 拼成 [M, A / T]，乘本地输出投影权重 [A / T, H] 得到 [M, H] 部分和。纯 TP 用 AllReduce 求和，TP+SP 用 ReduceScatter 求和并把 token 分回各卡。对 GQA/MQA，KV head 数比 Q head 少，KV 如何分布或复制要看实现。


#### GQA 的 KV Head 分片与复制

32 个 Query Head、4 个 KV Head 的 GQA 例子中，每组 8 个 Query Head 共享一对 K/V。沿用 Head 宽度 128，TP2 时，每卡可以负责 16 个 Q Head 和 2 个 KV Head，保持每个 Query Head 对 KV Group 的归属关系。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 820px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大图片：32 个 Q Head 与 4 个 KV Head 的两种 TP 布局。TP8 情形显示一种可能的 KV 复制方式。"><picture data-full-figure><source media="(max-width: 640px)" srcset="../public/diagrams/mobile/parallel-gqa-heads.svg" width="420" height="580" /><img width="820" height="523" src="../public/diagrams/parallel-gqa-heads.svg" alt="32 个 Q Head 与 4 个 KV Head 的两种 TP 布局。TP8 情形显示一种可能的 KV 复制方式。" loading="lazy" /></picture></button></div>
  <figcaption><div align="center">32 个 Q Head 与 4 个 KV Head 的两种 TP 布局。TP8 情形显示一种可能的 KV 复制方式。</div></figcaption>
</figure>
</div>

TP8 时如果各卡有 4 个 Q Head，则一个 KV Group 覆盖的 Q Head 会分布到两张卡。支持这种布局的推理实现可以让这两张卡各保留同一个 KV Head 的副本，从而各自执行本地 Attention；理论上不能再直接写每卡 KV Head 数=4/8。训练框架也可能在投影或 Attention 入口引入额外聚集来构造所需的 K/V，因此图展示的是一种可行的复制布局，不是所有框架的唯一路径。应检查实际 Q/K/V 权重布局、缓存头数、TP 约束和复制梯度同步。

### FFN 中间特征切分与输出归约

第一层每卡做 [M, H] × [H, F / T] → [M, F / T]；各卡产出不同特征列，激活在本地做。第二层每卡做 [M, F / T] × [F / T, H] → [M, H]；各卡产出同一组输出位置的部分和。纯 TP 走 AllReduce，TP+SP 走 ReduceScatter。开启 SP 时，Q、K、V 或 FFN 第一层入口先 AllGather，恢复本线性层所需的 token。

以上示例采用均匀切分，默认投影维度可整除 TP 度。

<strong>通信依赖的来源：</strong> Column Parallel 后各卡拥有不同列，Row Parallel 后各卡拥有同一输出位置的部分和。通信来自下游算子所要求的<strong>数据布局变化</strong>，而不是为了满足某个通信框架的固定套路。


#### MLP 的前向与反向通信

沿用开头的 8 卡配置，取一个 TP2 组，暂不开 SP。一个 Microbatch 有 M=2×4096=8192 行，隐藏维度 H=4096，中间维度 F=11008。普通两层 MLP 的权重分别是 [H,F] 和 [F,H]。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 820px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大图片：纯 TP 下两层 MLP 前向与反向通信：中间特征在本地传递，前向输出和反向输入梯度归约。"><img width="820" height="688" src="../public/diagrams/parallel-mlp-forward-backward.svg" alt="纯 TP 下两层 MLP 前向与反向通信：中间特征在本地传递，前向输出和反向输入梯度归约。" loading="lazy" /></button></div>
  <figcaption><div align="center">纯 TP 下两层 MLP 前向与反向通信：中间特征在本地传递，前向输出和反向输入梯度归约。</div></figcaption>
</figure>
</div>

第一层列切：两卡都读取完整 X=[8192,4096]，分别持有 W1=[4096,5504]，得到各自的中间特征 [8192,5504]。激活函数是逐元素操作，因此可以直接在本地执行。第二层行切：两卡分别持有 W2=[5504,4096]，使用本地中间特征得到 [8192,4096] 的部分和。最后一次 AllReduce 才将完整输出恢复到两卡。

为什么不反过来先行切再列切？第一层行切时两卡各得到 [8192,11008] 的部分和，在非线性激活之前必须把它们求和，否则计算的是不同的函数；第二层列切后如果残差分支要求完整输出，还需 AllGather。按 BF16、理想双卡 Ring、每卡发送的 payload 统计：

| 前向布局 | 第一层输出处 | 第二层输出处 | 每卡发送量 |
| --- | --- | --- | ---: |
| 先列切，再行切 | 不通信 | AllReduce | 64 MiB |
| 先行切，再列切 | AllReduce | AllGather | 172 + 32 = 204 MiB |

两种方案都假设输入和最终输出在 TP 组中复制，且不算其他层。上表针对普通两矩阵 FFN；SwiGLU 有 Gate/Up 两组权重，必须按相同的输出通道分片。例如 F=8、TP2 时，Rank 0 同时持有 Gate、Up 的通道 0–3，Rank 1 同时持有两者的通道 4–7。SiLU(Gate) 与 Up 是对应通道逐元素相乘，因此不需要在中间通信。Down 的输入行分片与这些通道一一对应。若将 Gate/Up 合为一组 GEMM，物理权重打包仍需保持这个对应关系。

反向时，令 dY 为输出梯度。行并行的 W2 持有输入特征分片，因此各卡用完整 dY 计算本地中间梯度，再用局部输入及 dY 算自己的 dW2，不需要为这个 dW2 做 TP 归约。列并行的 W1 则用局部中间梯度计算 dW1 和对完整 dX 的部分贡献；dX 必须跨 TP 组相加。

| 位置 | 纯 TP | TP + SP |
| --- | --- | --- |
| 第一层列并行前向 | 输入已复制，无通信 | AllGather 输入 Token |
| 第二层行并行前向 | AllReduce 部分输出 | ReduceScatter 部分输出 |
| 第二层行并行反向 | 完整 dY 已就位 | AllGather dY |
| 第一层列并行反向 | AllReduce dX 部分和 | ReduceScatter dX 部分和 |

这是常见 Megatron TP 线性层的通信语义；TP+SP 的反向操作与前向的数据布局互为伴随。dW 由本地参数分片对应的激活和梯度计算，之后仍需沿 DP 维同步。

反向实际执行还可能有另一条 AllGather：如果列并行前向只保存了本地 Token 分片 X，那么计算 dW1=XᵀdZ 前必须重新收集 X。在 Megatron 的可训练权重线性层实现中，这次收集可与 dX 的计算重叠；它不同于行并行反向用于恢复 dY 的 AllGather。因此上表是数据布局的基本通信，不是所有后端的完整 Kernel 或 collective 次数清单。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 820px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大图片：TP+SP 反向中两个独立 AllGather"><img width="820" height="359" src="../public/diagrams/parallel-sp-backward.svg" alt="TP+SP反向：行并行输出梯度聚集和列并行保存输入的恢复是不同依赖。" loading="lazy" /></button></div>
  <figcaption><div align="center">TP+SP 反向的两条 AllGather：dY 恢复完整 Token，X 恢复供权重梯度计算。</div></figcaption>
</figure>
</div>

Attention 的 QKV 和输出投影也有同样的列→行结构，因此纯 TP 的标准 Transformer block（QKV 投影合并）有前向两次、反向两次针对隐藏激活的 AllReduce（不计特殊算子、重计算和其他额外同步）。

线性层实现可对照 Megatron 的 [ColumnParallelLinear、RowParallelLinear 与反向保存输入的恢复](https://github.com/NVIDIA/Megatron-LM/blob/core_v0.16.0/megatron/core/tensor_parallel/layers.py#L467-L560)。权重在 PyTorch 中常按 [out,in] 存储，切分轴要按实际计算 Y=XW 理解，而不是看存储矩阵的横竖。


### 词表并行：Embedding、LM Head 与 Cross Entropy

除了 Attention 和 FFN，输入词嵌入与输出词表投影也可以占据大量权重。以词表大小 V=4、TP2 为小例子，Rank 0 持有 Token ID 0、1 的 Embedding 行，Rank 1 持有 2、3 的行。输入 ID=2 时，只有 Rank 1 查出真实向量，Rank 0 对该位置提供零向量；组内求和得到完整 Embedding。开启 SP 时也可把归约结果分到各自的 Token 段。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 820px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大图片：词表切分后，Embedding 归约向量，Cross Entropy 归约每个 Token 的统计量。"><img width="820" height="502" src="../public/diagrams/parallel-vocab.svg" alt="词表切分后，Embedding 归约向量，Cross Entropy 归约每个 Token 的统计量。" loading="lazy" /></button></div>
  <figcaption><div align="center">词表切分后，Embedding 归约向量，Cross Entropy 归约每个 Token 的统计量。</div></figcaption>
</figure>
</div>

LM Head 按词表维切分后，每卡只生成自己负责的 logits。训练时没有必要为了 Cross Entropy 把整个 [M,V] 的 logits 拼回。设一次预测的 logits 分别是 Rank 0：[0,1]、Rank 1：[2,3]，目标 Token ID 为 2。各卡先通过 MAX 归约得到全局最大值 m=3，再通过 SUM 归约合并 exp(logit−m) 的局部和，并获取目标 logit 的唯一贡献。于是

$$
L=\log\left(e^{-3}+e^{-2}+e^{-1}+1\right)+3-2\approx1.4402.
$$

每个 Token 只需归约少量统计量，而不是传整份词表 logits。实际实现可能合并 SUM 通信；反向每卡计算本地词表分片的梯度，输出投影对输入隐藏状态的部分梯度仍按 TP 布局归约。如果 PP 首尾共享 Embedding 与 LM Head 权重，各持有共享权重的阶段还需要相应的梯度同步；不能将其混入普通 block 的通信计数。可对照 Megatron [词表并行 Cross Entropy](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/tensor_parallel/cross_entropy.py)。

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

DP 的基本形式是让每个副本拥有一套完整的逻辑模型，对不同样本执行前向与反向。对于前面的 8 卡示例，DP=2 并不代表每张 GPU 都有完整模型：每个<strong>四卡 DP 副本</strong>内部还做 TP=2 和 PP=2。训练时，在<strong>相同 TP、PP 坐标</strong>的 Rank 之间同步对应参数的梯度。若采用 ZeRO/FSDP 等技术，状态的所有权与通信路径还会改变。


#### 梯度同步、参数分片与通信重叠

沿用两个 DP 副本，对相同 PP Stage、相同 TP 切片上的参数做同步。这里的「完整参数」是该 DP 组所负责的 TP/PP 局部参数，而不是整模型。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 820px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大图片：DP、分布式优化器和参数分片的不同通信对象及其生命周期。"><img width="820" height="399" src="../public/diagrams/parallel-dp-state.svg" alt="DP、分布式优化器和参数分片的不同通信对象及其生命周期。" loading="lazy" /></button></div>
  <figcaption><div align="center">DP、分布式优化器和参数分片的不同通信对象及其生命周期。</div></figcaption>
</figure>
</div>

普通 DDP 在每个副本中保存完整的局部参数、梯度和优化器状态。反向计算出某个梯度 Bucket 后，可以启动 AllReduce，与尚未计算的其他层反向重叠。若一个优化器 Step 包含四次 Microbatch，可推迟到最后一次反向才同步已经累积的梯度；实际 Bucket 数和启动时机取决于框架配置。

Megatron 的 Distributed Optimizer 在 DP 组中分片优化器状态。典型过程是反向阶段 ReduceScatter 梯度，各 rank 只更新自己负责的参数片，更新后再 AllGather 参数，使下一轮计算所需的本地模型权重可用。参数收集可以按层提前启动并在下一轮前向中重叠。

FSDP / ZeRO-3 进一步让参数常驻时也分片。计算一个层前先 AllGather 参数；如果前向结束就重新分片释放完整参数，那么反向时要再次收集；如果保留，则可省去第二次收集，但增加激活存续期间的显存开销。反向产生的参数梯度通常 ReduceScatter 给各自的所有者。这里的 AllGather 对象是参数，不是 TP+SP 入口的 Token 激活。

对应实现：[Megatron Distributed Optimizer](https://docs.nvidia.com/megatron-core/developer-guide/0.17.0/user-guide/features/dist_optimizer.html)、[PyTorch FSDP](https://docs.pytorch.org/docs/main/distributed/fsdp.fully_shard.html)。ZeRO-1、2、3 的状态分片范围不同，不能只凭阶段名称断定所有实现具有完全相同的通信时序。

#### FSDP 的参数生命周期和 ZeRO

以下为全分片模式且前向之后立即重新分片的示意。两卡处理不同样本：

```text
                rank 0                  rank 1
常驻            W0                      W1
前向前               └─ 参数 AllGather ─┘
计算前向        样本 A × W               样本 B × W
前向后          释放完整 W               释放完整 W
反向前               └─ 参数 AllGather ─┘
计算反向        A 的局部梯度             B 的局部梯度
反向后               └─ 梯度 ReduceScatter ─┘
参数更新        更新 W0                  更新 W1
```

<table align="center">
<thead><tr><th>方案</th><th>权重常驻</th><th>梯度</th><th>优化器状态</th><th>常见通信</th></tr></thead>
<tbody>
<tr><td>DDP</td><td>复制</td><td>复制</td><td>复制</td><td>梯度 AllReduce</td></tr>
<tr><td>ZeRO-1</td><td>复制</td><td>通常复制</td><td>分片</td><td>梯度同步、更新后参数同步</td></tr>
<tr><td>ZeRO-2</td><td>复制</td><td>分片</td><td>分片</td><td>梯度 ReduceScatter、更新后参数 AllGather 等</td></tr>
<tr><td>ZeRO-3 / FSDP 全分片</td><td>分片</td><td>分片</td><td>分片</td><td>计算前参数 AllGather、反向梯度 ReduceScatter</td></tr>
<tr><td>FSDP2</td><td>全分片或混合分片</td><td>与参数布局对应</td><td>与本地参数分片对应</td><td>按模块聚合、预取参数与归约梯度</td></tr>
</tbody>
</table>

这里的复制或分片是相对于同一 DP 组的局部计算模型，不是相对于 TP/PP 分工之前的整个模型。FSDP2 同样支持全分片，也支持后面介绍的混合分片。

#### FSDP2 与 TP、PP 的进程组

FSDP2 用 DTensor（分布式张量）表示逐参数分片，通过 `fully_shard` 划分模块的参数聚合单元；FSDP1 常将若干参数合成 FlatParameter。FSDP 与 ZeRO-3 都可以分片常驻参数、梯度和优化器状态，但具体预取、释放和同步时序并不相同。叠加 TP 和 PP 时，FSDP 只聚合**同一 PP Stage、同一 TP 坐标**的参数片，不会把整个模型临时拼回一张卡。

沿用开头的 8 卡、TP2 × PP2 × DP2 例子，按 `tp-pp-dp` 排列 rank：

```text
                        PP Stage 0               PP Stage 1
DP 副本 0                GPU 0、1      ──P2P──→     GPU 2、3
DP 副本 1                GPU 4、5      ──P2P──→     GPU 6、7

TP 组    (0,1) (2,3) (4,5) (6,7)
PP 组    (0,2) (1,3) (4,6) (5,7)
FSDP 组  (0,4) (1,5) (2,6) (3,7)
```

其中 GPU 0 和 GPU 4 各持有相同 TP 权重分片的一部分。计算前，这两张卡互相 AllGather，恢复同一份 TP 分片，再分别处理两个 DP 副本的样本。FSDP 复用 DP 轴，总卡数仍是 8，不再额外乘一个 FSDP 度。

假设本层逻辑权重为 `W[4096,8192]`，按 BF16 计为 64 MiB。TP2 沿输出特征切出两份，每份 32 MiB；FSDP2 再把每份的常驻存储摊到两个 DP rank，每卡 16 MiB，用时聚合回 32 MiB。这是形状示意；FSDP2 默认沿实际存储张量的第 0 维切，不一定对应逻辑矩阵的同一条轴。

<table align="center">
<thead><tr><th>固定 8 卡的布局</th><th>本层每个参与 rank 常驻权重</th><th>本层 GEMM 前聚合后的权重</th><th>计算分工</th></tr></thead>
<tbody>
<tr><td>FSDP8</td><td>8 MiB</td><td>64 MiB</td><td>每卡独立处理本地样本</td></tr>
<tr><td>FSDP4 × TP2</td><td>8 MiB</td><td>32 MiB</td><td>两卡共同计算同一副本的输出特征</td></tr>
<tr><td>FSDP2 × TP2 × PP2</td><td>16 MiB</td><td>32 MiB</td><td>两卡共同计算本阶段；本层仅在四张卡上</td></tr>
</tbody>
</table>

最后一行，本层只在一个 Stage 的四张卡上；若两段参数量均衡，整模型的常驻权重仍近似均摊到八张卡。以上只算权重。实际峰值还取决于存储和计算精度、梯度及优化器状态、激活、当前和预取模块的聚合缓冲。比较不同布局时，也要按实际 DP 副本数重新对齐全局 batch。FSDP8 与 FSDP4 × TP2 的常驻权重相同，但后者恢复的单层权重和每个 rank 对同一本地微批的线性层计算量都约减半；代价是增加 TP 激活通信。

FSDP 不会自动切分每个样本的层内计算、上下文或激活。因此即使常驻模型状态已经均摊，也仍有与其他策略组合的必要。

<table align="center">
<thead><tr><th>组合</th><th>解决的问题</th><th>通信与布局约束</th></tr></thead>
<tbody>
<tr><td>FSDP + TP</td><td>单层临时权重或 GEMM 仍然过大</td><td>固定 TP 坐标聚合权重，TP 组另做层内激活通信</td></tr>
<tr><td>FSDP + PP</td><td>模型太深，分阶段减少每卡持有的层数</td><td>PP 传激活和激活梯度，FSDP 在同一 Stage 内同步；考虑流水线气泡和在途激活</td></tr>
<tr><td>FSDP + SP</td><td>TP 组的 Norm、残差等激活重复占用显存</td><td>SP 的 AllGather 收集激活，FSDP 的 AllGather 收集权重；SP 通常复用 TP 组</td></tr>
<tr><td>FSDP + CP</td><td>单条长序列的 Attention 与激活压力过大</td><td>CP 交换 K/V 或 Attention 统计量；同身份参数的梯度需要汇总各上下文片段</td></tr>
<tr><td>FSDP + EP / ETP</td><td>专家太多或单个专家矩阵太大</td><td>EP 分专家，ETP 分专家矩阵，FSDP 沿相应 Expert-DP 域分片同一专家的对应参数</td></tr>
<tr><td>FSDP + 激活检查点</td><td>反向所需保存的激活仍然过大</td><td>用重计算换显存，不新增并行轴；与权重聚合和预取时序共同决定峰值</td></tr>
</tbody>
</table>

具体组合仍取决于框架调度与进程组支持，例如 [PyTorch TP 与 FSDP2 教程](https://docs.pytorch.org/tutorials/intermediate/TP_tutorial.html)。

#### HSDP 的节点内分片与跨节点复制

HSDP（Hybrid Sharded Data Parallel，混合分片数据并行）将分片限制在高速通信域。两台机器各有四张卡时，可以在每台机器内做四路 FSDP，再跨节点复制两份相同的分片布局。参数 AllGather 留在机内；梯度在机内 ReduceScatter 后，跨机对同一份参数分片的梯度做 AllReduce。相对全局 FSDP8，HSDP 用更多常驻存储换取更少跨节点的参数聚合，但梯度同步仍然跨机。若各状态按相同方式分片并在节点间复制，每个 rank 常驻的是局部模型对应状态的 1/4，而不是 1/8。

```text
节点 A    [ W0 | W1 | W2 | W3 ]  ←→ 节点内聚合/分片
             ⇅    ⇅    ⇅    ⇅     对应分片的跨节点梯度同步
节点 B    [ W0 | W1 | W2 | W3 ]  ←→ 节点内聚合/分片
```

### Pipeline Parallel：按层分阶段

PP 把连续的一组完整 block 放到每个阶段。在未叠加 TP、SP 或 CP 的例子里，阶段之间点对点传递形状 [b, S, H] 的 microbatch 激活。反向沿相反方向传激活梯度。多个 microbatch 可以同时在不同阶段运行。

在 8 卡示例中，Stage 0 计算第 0–11 层，Stage 1 计算第 12–23 层。若暂时忽略 TP/SP 对阶段边界布局的影响，一个 Microbatch 的边界激活形状为 $[2, 4096, 4096]$。使用 BF16，每次单向传输的激活大小记为 $M_{\mathrm{act}}$：

$$
\begin{aligned}
M_{\mathrm{act}} &= 2\times4096^2\times 2\,\mathrm{B} \\
                 &= 64\,\mathrm{MiB}.
\end{aligned}
$$

这是一个 microbatch 在一个 stage 边界的逻辑激活大小，不是 PP 组的总通信量。若激活沿 SP 分片或在多个 TP rank 上重复发送，需要按实际每条 P2P 边的张量布局重新统计；反向的激活梯度也另计。PP 的关键工程问题是 Microbatch 数量、Stage 负载均衡与 Pipeline Bubble。


#### Pipeline 调度：GPipe 与 1F1B

仍使用两个 PP Stage，每个 DP 副本在一次优化器 Step 中处理 4 个 Microbatch。两种调度都要保证本轮前向使用同一版本权重，等所有梯度累积完成后再更新。下图假设两个 Stage 的一次前向和反向耗时均为一个时间单位，忽略 P2P 通信时间，用于比较执行依赖。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 820px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大图片：两个 Stage、四个 Microbatch 的 GPipe 与 1F1B 理想调度时序。"><picture data-full-figure><source media="(max-width: 640px)" srcset="../public/diagrams/mobile/parallel-pipeline-schedule.svg" width="420" height="730" /><img width="820" height="475" src="../public/diagrams/parallel-pipeline-schedule.svg" alt="两个 Stage、四个 Microbatch 的 GPipe 与 1F1B 理想调度时序。" loading="lazy" /></picture></button></div>
  <figcaption><div align="center">两个 Stage、四个 Microbatch 的 GPipe 与 1F1B 理想调度时序。</div></figcaption>
</figure>
</div>

GPipe 先完成所有前向，再依次反向；Stage 0 必须保留前面各 Microbatch 的激活，直到对应反向开始。1F1B 在填满流水线之后交替执行 Forward 和 Backward，较早释放已反向完成的激活。在该理想例子中，两种方案都是 10 个时隙，每个 Stage 工作 8 个时隙，空闲率为 20%；区别主要是激活生命周期，不是 1F1B 必然减少同样条件下的空泡。

对 P 个均衡 Stage、m 个 Microbatch 的理想非交错流水线，常用空泡比例为 (P−1)/(m+P−1)，前提是各 Stage 的相应计算阶段均衡、不计通信和额外等待。P=2、m=4 即 1/5。增加 Microbatch 数可摊薄填充和排空，但也改变每个 Step 的工作量或 Microbatch Shape；VPP 将物理 Stage 进一步拆成交错的虚拟阶段，可能减少空泡，同时增加通信边界。真实吞吐还要看 F/B 时长差异、Stage 负载不均、激活重计算及 P2P 的实际重叠。流水调度与气泡推导见 [Megatron-LM 的流水线并行论文](https://arxiv.org/abs/2104.04473)。

### Sequence Parallel：让部分激活不必在整个 TP 组复制

在 Megatron 风格的 TP+SP 中，常将 Norm / 残差等位置的激活沿序列维保留为 $[B, S/T, H]$。进入需要完整 Token 的 Column Parallel GEMM 前，先在 TP 组 AllGather；Row Parallel GEMM 后使用 ReduceScatter，直接把输出恢复成 Token 分片。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 760px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：TP 组中 Sequence Parallel 的 Token 聚集与归约分片形状"><picture data-full-figure><source media="(max-width: 640px)" srcset="../public/diagrams/mobile/sequence-parallel-layout.svg" width="390" height="622" /><img width="760" height="502" src="../public/diagrams/sequence-parallel-layout.svg" alt="TP 组中 Sequence Parallel 的 Token 聚集与归约分片形状" loading="lazy" /></picture></button></div>
  <figcaption><div align="center">AllGather 恢复完整 Token，Row Parallel 产生部分和，ReduceScatter 求和后重新保留各自的 Token 分片。</div></figcaption>
</figure>
</div>

仍沿用 8 卡配置中的 TP2 组：B=2、S=4096、H=4096。SP 入口每张卡保存 [2,2048,4096] 的激活；AllGather 后恢复为 [2,4096,4096]（展平 M=8192）。列并行投影使用完整 Token，但只算本卡输出特征，行并行再产生 [2,4096,4096] 的部分和。ReduceScatter 求和后各卡恢复 [2,2048,4096]。中间不需要拼齐各卡的 FFN 输出特征。

这解释了一个容易混淆的点：<strong>SP 和 CP 都出现“Token 切分”，但它们的目的和 Attention 跨卡依赖并不相同。</strong> SP 常用于降低 TP 场景中的激活冗余；CP 则要让超长上下文的 Attention 跨卡完成。

## 五　上下文并行与专家并行

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 660px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：张量并行切 Head 和上下文并行切 Token 的局部形状"><picture data-full-figure><source media="(max-width: 640px)" srcset="../public/diagrams/mobile/tp-cp-shapes.svg" width="390" height="420" /><img width="660" height="282" src="../public/diagrams/tp-cp-shapes.svg" alt="张量并行切 Head 和上下文并行切 Token 的局部形状" loading="lazy" /></picture></button></div>
  <figcaption><div align="center">标准 MHA 中，TP 沿 Head 维分组，CP 沿序列维分段；每个 Head 的宽度 Dₕ 不变。</div></figcaption>
</figure>
</div>

### Context Parallel：切 Token，但 Attention 还要看到全局上下文

CP 中每卡只负责 S / C 个 query token，head 数不因 CP 自身减少。FFN 逐 token 算本地分片。Attention 则要合并所有可见 K/V 对本地 Query 的贡献。不叠加 TP 时，本地 Query 对全局 Key 的逻辑分数形状是 [B, Nₕ, S / C, S]；实际可以分块计算，不必分配整张分数矩阵。

把四个 token 按连续位置分给两张卡。对于因果 Attention，GPU 0 上的前两个 Query 不能看后两个 token；GPU 1 上的后两个 Query 都依赖 GPU 0 上前两个 token 的 K/V。这里用连续分片示意因果依赖，不表示实际训练总把连续的一段交给一张卡。切的是输出 token 的归属，不是把注意力限制在本卡内。[Megatron Core 的 CP 实现](https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/features/context_parallel.html)

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 820px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大图片：两卡 CP 因果示例：后半段 Query 需要前半段 KV，前半段不能访问未来"><img width="1120" height="395" src="../public/diagrams/cp-causal-dataflow.svg" alt="两卡 CP 因果示例：后半段 Query 需要前半段 KV，前半段不能访问未来" loading="lazy" /></button></div>
  <figcaption><div align="center">箭头画的是因果 Attention 的逻辑依赖，不是某个通信实现的逐步轨迹。各卡仍只保留自己负责的 Query 输出。</div></figcaption>
</figure>
</div>

设四张 GPU 组成 CP 组，每张卡持有 $S/4$ 个 Query 和相应的本地 K/V。对于本地 Query，它的注意力分母仍取决于<strong>所有可见 Key</strong>，而不是只有本地的 $S/4$ 个 Key。因此 CP 的通信不仅是“把输入分开”，还必须实现跨 GPU 的 Attention。

接下来要解决的是归一化：无论把 K/V 分片送到 Query 所在 GPU，还是留在原卡计算局部贡献，每个 Query 的最终权重都要用同一个全局分母。


因果 Attention 的负载并不随连续 Token 分片均匀分配。假设一条 8 Token 序列沿 CP2 连续切分，前 4 个 Query 的可见 Key 对数为 1+2+3+4=10，后 4 个为 5+6+7+8=26。如果采用首尾配对分片，Rank 0 持有位置 1、2、7、8，Rank 1 持有 3、4、5、6，两组均有 18 对；这说明为何某些 CP 实现采用均衡的双端序列切分。该计数是因果依赖对数，不是实测耗时。反向需要将远端 Query 产生的 dK、dV 贡献归回拥有对应 K、V 的 Rank；共享参数在不同 CP 片段上产生的梯度也需汇总。

#### DP、CP 与 FSDP 的分组边界

CP 组的 rank 分工处理同一个样本，因此 CP 度不计入全局 batch 的数据副本数。以 TP2 × CP2 × DP2 为例，若 rank 按 TP、CP、DP 由内到外排列，GPU 0 分别与 GPU 1 做 TP、与 GPU 2 做 CP、与 GPU 4 处理不同样本。在同步同一权重的梯度时，需要汇总不同样本和同一样本的不同上下文片段。有些框架将 DP 和 CP rank 合在共享参数的状态分片或梯度同步组中，这并不增加独立样本副本。样本长度、Packing 和动态 Microbatch 还会造成各 DP rank 的有效 token 数不同。通信顺序要保持一致；如果训练目标是有效 token 的平均损失，就应按全局有效 token 数归一化，而不是无条件平均各 rank 的局部 loss。

### Expert Parallel：把 Token 派发到拥有专家权重的 GPU

EP 中 E 代表专家总数，Tₑ 代表路由到专家 e 的 token 数。若专家权重完整放在一张卡上，本地专家做 [Tₑ, H] → [Tₑ, Fₑ] → [Tₑ, H]。流程是 Dispatch → 专家 GEMM → Combine。如果同一个专家还做专家 TP，[Megatron 的 All-to-All dispatcher](https://docs.nvidia.com/megatron-core/developer-guide/latest/apidocs/core/core.transformer.moe.token_dispatcher.html) 可以在这两次 EP 通信之间，插入专家 GEMM 前的 AllGather 和 GEMM 后的 ReduceScatter。

单卡时，每个 token 也要把它选中的专家输出加权相加，例如取两个专家时得到 $y_t=a_0E_0(x_t)+a_1E_1(x_t)$。仅做 EP 时，切的是这两个专家的权重归属，而不是权重矩阵的 K 或 N：Dispatch 将 token 送到有相应专家的卡，Combine 按原 token 身份收回贡献。下面的两卡 Top-2 图已经把这条往返画出；这里的加权相加不是 TP 组对同形状矩阵做一次 AllReduce。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 780px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：两个 Token 经 Top-2 路由派发到专家，再按原位置合并"><img width="780" height="439" src="../public/diagrams/expert-parallel-dispatch.svg" alt="两个 Token 经 Top-2 路由派发到专家，再按原位置合并" loading="lazy" /></button></div>
  <figcaption><div align="center">一个 Token 可发往多个专家；不同专家的输出返回后，按该 Token 对应的路由权重与逆映射完成合并。</div></figcaption>
</figure>
</div>

与 CP 的 Token-to-Token 注意力依赖不同，EP 的跨 GPU 通信来自 <strong>Router 选出的 Token-to-Expert 映射</strong>。实际通信量取决于专家分布、Token 数、Top-k 与负载不均；不是简单由专家数 $E$ 除以 EP 度就能判断耗时。没有 MoE 层的稠密模型也不需要 EP。

### 专家张量并行（ETP）与片上 Tiling

EP 决定不同专家归属哪些计算组；ETP（Expert Tensor Parallelism）切分某个专家的权重矩阵。以 8 个专家、4 张卡为例，EP4×ETP1 时每卡放两个完整专家；EP2×ETP2 时两个计算组各有四个专家，每个专家由组内两张卡共同计算。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 480px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大图片：专家 FFN 的完整计算、ETP 跨卡切分与卡内 Tiling"><img width="480" height="730" src="../public/diagrams/parallel-etp-tiling.svg" alt="单个专家的完整计算、ETP 跨卡切分与卡内 Tiling" loading="lazy" /></button></div>
  <figcaption><div align="center">单个专家的完整计算、ETP 跨卡切分与卡内 Tiling；示意 F=8。</div></figcaption>
</figure>
</div>

图中只展示数学切分关系，不限定实际 Kernel 的分块大小。

假设某个专家被分配 Tₑ 个 Token，输入宽 H，中间宽 F。ETP2 的每张卡持有 Gate、Up 的相同 F/2 通道子集，对应矩阵形状是 [H,F/2]；局部 SwiGLU 结果为 [Tₑ,F/2]。Down 权重按行切为 [F/2,H]，每卡得到 [Tₑ,H] 的部分和，需要按 ETP 的输出布局归约（可为 AllReduce 或相应的 ReduceScatter 等）。EP Combine 再按路由映射将专家贡献返给 Token 所属 Rank；具体通信可能融合或重排，但数学依赖不变。

卡内如果又将这 F/2 个中间通道切成若干 Tile，Gate/Up 的对应通道仍可独立完成 SwiGLU，Down 对应的 K 段产生局部部分和。卡内累加与跨卡归约的数学原理相同，但前者受片上存储、核心布局和累加顺序限制，后者受互连及参数分片限制。即使单卡 GM 容量无限，有限的片上缓冲仍可能要求 Tiling；这不代表 MegaMoE 的具体 Tile 选择由 ETP 决定。

### Expert-DP 的梯度同步与状态分片

以 EP4 × Expert-DP2 为例，两个 EP 组各持有同一套专家身份，组内不同 rank 放不同专家并负责 Dispatch、Combine；同一专家的两份副本，才在对应的 Expert-DP 组同步梯度，或分片其训练状态。如果专家内部还做 ETP，状态分组还要固定 ETP 坐标。Attention、Router 与共享专家按各自的参数布局处理，不能把 EP、ETP 和 Expert-DP 再乘到 Dense 层的并行配置上。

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

把单卡分块过程延伸到多卡，每张 GPU 都可以对本地 K/V 计算 $(m,\ell,a)$。局部指数和是在各自的最大值基准上计算的，不能直接相加；先把它们换到共同基准，再求和。这也是下面分布式 Decode 所用的归约思路。

不过分布式 Attention 不一定都选择传输统计量：Ring Attention 的主要做法是让 K/V 块流向保留 Query 的 GPU，然后在 Query 所在 GPU 上持续更新 Online Softmax 状态。下面先对比它们各自交换的数据。

### Ring、Tree 与 Ulysses 的通信对象

当上下文被切到多个 GPU 时，每个 Query 都需要汇聚所有可见 Key 的贡献。不同算法对通信对象的选择，决定了性能特征。

#### Ring Attention：K/V 分片轮转

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure asb-figure--source" style="--asb-figure-width: 680px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大图片：四 GPU Ring Attention 的 K/V 分片轮转"><img width="680" height="271" src="../public/images/parallel/figure-5.svg" alt="四 GPU Ring Attention 中的 K/V 分片轮转" loading="lazy" /></button></div>
  <figcaption><div align="center">Context Parallelism 中的 Ring Attention 数据交换</div></figcaption>
</figure>
</div>

在 [Ring Attention](https://arxiv.org/abs/2310.01889) 中，设 CP 组有 C 个 rank。rank r 保留本地 Qᵣ，大小是 [B, S / C, Nₕ, Dₕ]，并持有自己的 Kᵣ、Vᵣ。每轮用当前 K、V 块计算局部 Attention，同时把 K、V 转给环上的邻居并接收下一块。mask 决定哪些 query-key 对有效。各 rank 用前面的 Online Softmax 合并各块的贡献，计算结束时只产生自己 query 分片的输出。

<strong>这里的 Ring 不是 Ring AllGather。</strong> Ring Attention 沿设备环传递 K/V 分片，让每个 Query 分片依次访问全局上下文；Ring AllGather 则是集合通信的一种实现算法，传输的可能是线性层输入激活。两者可以使用相似的网络拓扑，但通信对象、计算依赖和最终目的并不一样。

#### Tree Attention：Softmax 统计量的树形归约

Ring Attention 的思路是把 K/V 分片沿环传到需要计算的位置；另一条路线是不搬运整段 K/V，而是让设备分别计算当前 Query 对本地 K/V 分片的贡献，再对结果进行归约。<strong>Tree Attention</strong>（这里指 *Topology-aware Decoding for Long-Context Attention on GPU Clusters*）主要面向分布式长上下文 <strong>decode</strong>，利用树形归约以及分层互连来降低跨设备传输与同步开销。

假设各 GPU 持有不同的 K/V 分片，而本次解码的 Query 可以在参与计算的设备上获得。GPU `r` 对其本地可见的 Key 计算三个统计量：局部最大值 $m_r$、以该最大值为基准的指数和 $\ell_r$，以及尚未归一化的加权向量 $a_r$。这是前文 Online Softmax 的同一套数学量。两组统计量 `A`、`B` 可以按以下公式合并：

$$
\begin{aligned}
m &= \max(m_A,m_B) \\
\ell &= e^{m_A-m}\ell_A + e^{m_B-m}\ell_B \\
a &= e^{m_A-m}a_A + e^{m_B-m}a_B \\
O &= a/\ell
\end{aligned}
$$

上式是可按树合并的数学形式，并不要求通信库直接归约一个三元组。[Tree Decoding 的实现方案](https://arxiv.org/html/2408.04093#S5.SS2)先让本地 FlashAttention 返回局部输出和 log-sum-exp（LSE）。各卡对 LSE 做一次 MAX AllReduce，得到共同基准，再把局部输出和各自的归一化质量换到这一基准，对分子、分母分别做 SUM AllReduce。历史 K/V 留在原卡；Query 若不在各卡上，要另计分发。数学上等价不意味着浮点执行逐位相同；全掩码行也要单独处理。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure asb-figure--cover" style="--asb-figure-width: 780px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="查看完整原图：Ring 和 Tree Attention 的通信对照"><picture data-full-figure><source media="(max-width: 640px)" srcset="../public/diagrams/mobile/ring-vs-tree-attention.svg" width="360" height="362" /><img width="780" height="313" src="../public/diagrams/ring-vs-tree-attention.svg" alt="Ring Attention 通过环形传递 KV 分片；Tree Attention 计算局部统计量后执行树形归约的原创矢量对比图" loading="lazy" /></picture></button></div>
  <figcaption><div align="center">Ring 与 Tree Attention 的通信思路对比</div></figcaption>
</figure>
</div>

两者不能简单判断“哪个总是更快”：Ring Attention 的长序列训练 / prefill 路径与 Tree Attention 重点优化的长上下文 decode 路径并不完全相同，性能也受互连拓扑、序列长度、批大小和实现细节影响。

#### Ulysses：基于 All-to-All 的维度重排

还有一种不同的分布式 Attention 思路：<strong>DeepSpeed Ulysses</strong> 在设备间进行 All-to-All，使数据由序列维切分转换为 Head 维切分；每张卡随后对自己的 Head 计算 Attention，再用一次逆向的 All-to-All 还原原先的序列分片。这两次通信都发生在 Attention 前向中，不是指反向传播。

可以这样归纳：<strong>Ring 交换 K/V 块，Tree 归约 Attention 统计量，Ulysses 重排切分布局。</strong> 它们解决的是跨设备获取全局上下文的问题，但具体通信方式不同。实际系统还可以组合多种方法。

参考：[DeepSpeed Ulysses](https://arxiv.org/abs/2309.14509)

<strong>同名概念：Tree-structured Attention。</strong> 上面的 Tree Attention 是一种<strong>跨设备的精确 Attention 归约算法</strong>。在推测解码、多分支推理或 Agent RL 中，“Tree Attention”还可能指根据<strong>共享前缀 / 树状生成路径</strong>复用计算的技术，例如 [DeFT](https://arxiv.org/abs/2404.00242) 和 [AREAL-DTA](https://arxiv.org/abs/2602.00482)。后者的“Tree”来自输入序列的分叉关系，而不是 GPU 归约拓扑。两类算法不能混为一谈。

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

对于长上下文、单步 Query 很少的 Decode，发送与 Query 数相关的统计量可能比沿环搬运大块历史 K/V 更有利；而 Prefill/训练的大块 Query 计算和硬件互连会改变性能权衡。

## 七　多维并行进程组与通信成本

把前文分工写成坐标：$(d,p,t)$ 分别对应 DP、PP、TP。8 卡示例的 $D=2,P=2,T=2$；固定其他坐标、只改变 $t$ 得到 TP 组；只改变 $p$ 得到 PP 流水；只改变 $d$ 得到对应参数分片的 DP 同步组。

若再引入独立 CP 维度，可扩展为 $(d,p,t,c)$。但 <strong>SP 通常复用 TP 组</strong>，不能盲目把 SP 度再乘进 GPU 总数；EP 的具体映射还要考虑 Expert DP、Expert TP 等框架选择。


### Rank 编排顺序与实际网络拓扑

TP、PP、DP、CP 的切分对象与执行依赖是第一层概念；初始化进程组时选择 Rank 编排顺序，是另一层概念。一个模型层不会因为 order 字符串把 TP 写在 PP 前面，就变成先运行 TP 再运行 PP。order 决定多维坐标如何对应 global rank，从而决定哪些设备一起通信。

仍使用 TP2×DP2×PP2，总共 8 张卡，假设机器 A 固定放 Rank 0–3，机器 B 放 Rank 4–7，约定 order 中左侧维度变化最快：

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 820px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大图片：Rank 编排不同，机内 TP 组不变，跨机 DP/PP 组发生变化。"><picture data-full-figure><source media="(max-width: 640px)" srcset="../public/diagrams/mobile/parallel-rank-order.svg" width="420" height="621" /><img width="820" height="538" src="../public/diagrams/parallel-rank-order.svg" alt="Rank 编排不同，机内 TP 组不变，跨机 DP/PP 组发生变化。" loading="lazy" /></picture></button></div>
  <figcaption><div align="center">Rank 编排不同，机内 TP 组不变，跨机 DP/PP 组发生变化。</div></figcaption>
</figure>
</div>

| 并行组 | tp-dp-pp | tp-pp-dp |
| --- | --- | --- |
| Rank 公式 | r=t+2d+4p | r=t+2p+4d |
| TP（机内） | (0,1)、(2,3)、(4,5)、(6,7) | (0,1)、(2,3)、(4,5)、(6,7) |
| DP | (0,2)、(1,3)、(4,6)、(5,7)（机内） | (0,4)、(1,5)、(2,6)、(3,7)（跨机） |
| PP | (0,4)、(1,5)、(2,6)、(3,7)（跨机） | (0,2)、(1,3)、(4,6)、(5,7)（机内） |

两种配置的 TP 组都在机器内部；第一种 PP 跨机、DP 机内，第二种 DP 跨机、PP 机内。没有改变模型逻辑，也没有改变每种 collective 所需的数学操作，却改变了数据经过的物理链路。实际还要根据 TP 每层的通信频率、DP 梯度 Bucket 大小和 PP 激活传输计算代价，而不是只记 order 的名字。

一般的多维 Rank 线性化是：每个坐标乘以它左侧各维并行度的乘积，再求和。例如 TP2×CP2×DP2×PP1，可按 tp-cp-dp 编排：r=t+2c+4d。此时 Rank 0 的 TP 组为 (0,1)，CP 组为 (0,2)，DP 组为 (0,4)，对应参数的梯度可能在 DP×CP 组合组内归约，CP 不产生另一份独立训练样本。

MoE 模型通常在相同设备上形成两套分组。常见 Megatron 布局中，非专家层按 TP×CP×DP×PP 分组，路由专家层按 ETP×EP×EDP×PP 分组。ETP 切单个专家的权重，EP 分布专家，EDP 同步同一专家分片的梯度。举例：8 卡、TP2×DP4×CP1×PP1，取 ETP2×EP2×EDP2×PP1，同样占 8 卡；若专家布局采用 etp-ep-edp，Rank 0 的 ETP 组为 (0,1)、EP 组为 (0,2)、EDP 组为 (0,4)。这是示意的合法正交分组，并非所有 Megatron 配置都使用此顺序；EP、ETP、CP、PP 的实际组合需满足框架的约束。不能在 Dense 卡数公式后再盲目乘上 EP。详见 [Megatron RankGenerator](https://docs.nvidia.com/megatron-core/developer-guide/0.17.1/apidocs/core/core.parallel_state.html)。

Megatron 常规 Rank 初始化顺序是 `tp-cp-ep-dp-pp`，其中非专家层的 RankGenerator 使用 CP（EP=1），专家层的 RankGenerator 使用 EP（CP=1），并将对应的张量维设为 ETP。因此 CP 在 EP 前面不表示两种通信必须依次执行，也不表示 CP 优先级高于 EP。常见训练入口还支持 `tp-cp-ep-pp-dp`，但两套分组必须满足实现中的兼容约束。TP 通信频繁，通常优先放在机内 NVLink 域；EP 的 Dispatch/Combine 同样昂贵，资源允许时尽量把 ETP×EP 一起放在高速域。PP 只在 Stage 边界交接，通常放外层，但并不是必然最后。可用每个组的实际字节数、频次和链路带宽选择拓扑，而不是认为 TP 天生必须在最内层。 对应 [Megatron 训练初始化的 order 选择](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/training/initialize.py)。

对于 ETP×EP 的拓扑取舍，假设两台机器各两张卡、ETP2×EP2。ETP-EP 时 ETP 组 (0,1)、(2,3) 在机内，而 EP 组 (0,2)、(1,3) 跨机；EP-ETP 则正好互换。这是理论 Rank 映射对照，不是宣称 Megatron 默认训练入口支持任意 order。更常见的目标是让 ETP 和 EP 的通信组都留在 NVLink 等高速域，并令较外层的 PP/DP 跨机。

### TP AllReduce 的通信量示例

回到开头负责同一层的那两张卡。每一张卡在 Row Parallel 投影里只处理自己那部分输入特征，但两张卡都对同一个形状 $[2, 4096, 4096]$ 的输出贡献部分和。此处不启用 SP，且下游两张卡都需要完整的结果，因此用 AllReduce 相加。每卡的 BF16 部分和约为 <strong>64 MiB</strong>，和前面算出的 PP 边界激活同形，但这里传数据是为求和，不是把同一批数据交给下一段模型。

对于理想化 Ring AllReduce、组大小 $R=2$、每 Rank 完整张量大小 $U=64\enspace \mathrm{MiB}$，单 Rank 发送量为：

$$
2\frac{R-1}{R}U = 64\enspace \mathrm{MiB}.
$$

接收量相同；真实时间还受到通信启动、链路拓扑、内核融合和重叠程度影响。这个公式不能直接代替端到端性能测量。

### Ring 集合通信的每 Rank 数据量

设通信组有 R 个 rank，完整逻辑张量大小为 U 字节，均匀分成 R 块。以下计量每个 rank 发出的 payload，接收量相同。若统计收发总量，需要再乘以 2。

- **Ring AllGather**：单 rank 输入 U/R，输出 U。每轮发送 U/R，共 R−1 轮，发送量为 (R−1)·U/R。
- **Ring ReduceScatter**：单 rank 输入 U，归约后保留 U/R。每轮发送 U/R，共 R−1 轮，发送量为 (R−1)·U/R。
- **Ring AllReduce**：单 rank 输入和输出都是 U。先做 ReduceScatter，再做 AllGather，发送量为 2·(R−1)·U/R。

对应 TP+SP 的 AllGather，U 是收齐后的输入激活大小。对于 GEMM 后的 ReduceScatter 或 AllReduce，U 是每 rank 的完整部分和张量大小。这两处的 U 要分别按张量形状计算。


### 一个训练 Step 的通信总账

回到开篇 8 卡 Dense 示例。为了量化不同 Rank 编排对链路的影响，先构造一套可以手算的基线：TP2、DP2、PP2，24 层 MHA Transformer，每 Stage 12 个 block；H=4096，普通两层 FFN 的 F=11008；每个 DP 副本每 Step 跑 4 个 Microbatch，每个 2×4096 Token，Global Batch Size=16。QKV 采用合并投影，关闭 SP、CP、EP 和重计算；激活、激活梯度为 BF16，DP 梯度同步为 FP32；不计词嵌入、LM Head、Norm、Bias 和共享权重等额外通信。使用理想双卡 Ring，所有数字以每 Rank 发出的 payload 为口径，接收量相同。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 820px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大图片：8 卡算例中每个 Rank 的 TP、PP、DP 逻辑发送量。"><img width="820" height="468" src="../public/diagrams/parallel-step-traffic.svg" alt="8 卡算例中每个 Rank 的 TP、PP、DP 逻辑发送量。" loading="lazy" /></button></div>
  <figcaption><div align="center">8 卡算例中每个 Rank 的 TP、PP、DP 逻辑发送量。</div></figcaption>
</figure>
</div>

隐藏激活 U=2×4096×4096×2 B=64 MiB。

- TP：标准 block 的 Attention、MLP 各在前向输出和反向输入梯度处归约一次，合计 4 次 AllReduce。一个 Stage 12 个 block、4 个 Microbatch，单 Rank 4×12×4=192 次逻辑 AllReduce；每次发送 U，合计 12288 MiB（12 GiB）。
- PP：对每个 Microbatch，Stage 0 向 Stage 1 发送前向激活，Stage 1 向 Stage 0 发送反向梯度。每个 PP Rank 每 Step 向另一 Stage 发送 4×64=256 MiB，并接收相同大小。这里假设纯 TP 的边界激活在 TP Rank 上复制，按实际两条 rank 对 rank 的 P2P 边分别计量，不是一个副本只传一次。
- DP：普通 MHA 的 Q/K/V/O 共 4H² 个权重；两层普通 FFN 共 2HF 个权重。每 TP Rank 每 block 持有 (4H²+2HF)/2=78,643,200 个参数，12 层合计 943,718,400 个参数。FP32 梯度大小 3600 MiB。假设四个 Microbatch 的梯度累积完后进行一次逻辑 AllReduce，每 Rank 发送 3600 MiB；实现可以按 Bucket 分多次发送。SwiGLU 的权重数是其他口径，不能套用这笔账。

| 通信维度 | 每 Rank 逻辑传输 | 每 Rank 发送量 |
| --- | --- | ---: |
| TP | 192 次 AR | 12288 MiB |
| PP | 4 次 P2P 发送 | 256 MiB |
| DP | 1 次完整梯度 AR（可能多个 Bucket） | 3600 MiB |
| 合计 | 三种逻辑 payload | 16144 MiB |

若使用上节的 tp-dp-pp，理想情况下只有 PP 的这部分数据跨机，8 张卡合计发出 2048 MiB；若采用 tp-pp-dp，则 DP 跨机，合计发出 28800 MiB。TP 仍在机内。这些都是发送端累加的逻辑有效数据，不包含同一消息在多跳网络中的重复计量、协议开销及真实物理链路的竞争。

通信耗时不等于把总字节数除以某一个带宽：每种通信要采用对应拓扑的算法带宽，并加入启动延迟和串并行依赖。设某次操作的有效发送量为 U，匹配口径的有效带宽为 B，启动成本为 a，可用 a+U/B 估算一阶耗时。要计算整个 Step 的额外耗时，还应按实际关键路径而不是所有通信时间相加，因为通信可能彼此并行或与 GEMM 重叠。

改变 SP、Distributed Optimizer 等方案后，需要重新代入各个边界的实际张量和 collective 类型：例如 TP+SP 的一对匹配 AG/RS 的理想 Ring 发送量等于一次同大小 AR，但相关 GEMM、激活占用和重叠机会不同；分布式优化器将 DP 梯度归约改为 RS 并增加更新后参数 AG，梯度和参数的精度也可能不同。按同样 943,718,400 个参数，DP2 的 FP32 梯度 RS 每 Rank 发送 1800 MiB，BF16 更新权重 AG 发送 900 MiB，共 2700 MiB；这不是 DDP 基线的附加通信，而是替代路径。若 SP 边界发送的激活沿 Token 均分，PP 的单边消息从 64 MiB 变为 32 MiB，还应按实际 P2P 布局重算。

#### 同一算例启用 FSDP2 后的通信量

仍沿用上面的 DP2、每 Step 四个 microbatch，以及每 rank 943,718,400 个 TP/PP 局部参数。若参数聚合用 BF16、梯度归约用 FP32，单次逻辑 AllGather 和 ReduceScatter 的发送量分别为 900 MiB 和 1800 MiB。这里把这一 Stage 的各模块通信加总，不代表每次实际聚合整个 Stage。

如果每个 microbatch 前向后都重新分片，且反向也重新聚合参数，四个 microbatch 的参数发送量为 7200 MiB。每次反向都同步梯度时，参数和梯度共发送 14400 MiB；若只在 Step 末同步一次梯度，共发送 9000 MiB，代价是此前可能需要保留未分片的累积梯度。上面的 DDP 口径是每 Step 发送 3600 MiB 梯度。这些数字只比较同一个 DP 轴，不包含不变的 TP 和 PP 通信，也不代表实际耗时。若前向后保留完整模块权重、跨 Microbatch 复用参数，或改变梯度归约精度，就需要重新统计。FSDP 参数聚合处于各模块计算的输入依赖上，不能仅比较总字节数，还要看预取、链路拓扑和 HBM 带宽争用。

### 通信与计算重叠的布局约束

典型入口依赖是 <strong>AllGather → GEMM</strong>，先收齐算子要求的输入；出口依赖是 <strong>GEMM → ReduceScatter / AllReduce</strong>，先得到部分和再归约。拆成更小的 Chunk 后，某些输入收集、计算与输出归约可能流水化；但是否能重叠，要看 Buffer 生命周期、流同步、通信协议与硬件资源竞争。

以下区分前向与反向的通算融合位置。TP 部分以 TP=2、8 个 token、隐藏维度 H=4096 为例；EP 部分说明专家路由的数据依赖。反向中，dY、dX、dW 分别表示线性层的输出梯度、输入梯度和权重梯度。

<table align="center">
<thead><tr><th>融合算子</th><th>阶段</th><th>模型位置</th><th>生产者与消费者</th><th>选择条件及张量布局</th></tr></thead>
<tbody>
<tr><td>AllGather + GEMM</td><td>前向</td><td>Attention QKV、FFN Gate/Up 投影输入端</td><td>通信生产输入，GEMM 消费</td><td>TP+SP：沿 token 维收集输入；两卡各 [4,4096] → 各 [8,4096]</td></tr>
<tr><td>GEMM + AllReduce</td><td>前向</td><td>Attention O、FFN Down 投影输出端</td><td>GEMM 生产部分和，通信归约</td><td>纯 TP：下游需要完整输出；两卡各 [8,4096] 部分和 → 各 [8,4096] 完整输出</td></tr>
<tr><td>GEMM + ReduceScatter</td><td>前向</td><td>Attention O、FFN Down 投影输出端</td><td>GEMM 生产部分和，通信归约并分片</td><td>TP+SP：下游可按 token 执行；两卡各 [8,4096] 部分和 → 各 [4,4096] 不同 token 的结果</td></tr>
<tr><td>Dispatch + Grouped GEMM</td><td>前向</td><td>MoE 专家 Gate/Up 投影输入端</td><td>Dispatch 路由 token，专家 GEMM 消费</td><td>EP：将 token 发送到选中的专家所在 rank</td></tr>
<tr><td>Grouped GEMM + Combine</td><td>前向</td><td>MoE 专家 Down 投影输出端</td><td>专家 GEMM 生产输出，Combine 按来源返还、加权汇总</td><td>EP：恢复原 token 的归属与顺序</td></tr>
<tr><td>AllGather + GEMM</td><td>反向</td><td>Attention O、FFN Down 投影的反向输入端</td><td>通信收集 dY，GEMM 计算局部 dX 或 dW</td><td>TP+SP：两卡各 [4,4096] 的 dY → 各 [8,4096]</td></tr>
<tr><td>GEMM + AllReduce</td><td>反向</td><td>Attention QKV、FFN Gate/Up 的输入梯度计算之后</td><td>GEMM 生产 dX 部分和，通信归约</td><td>纯 TP：两卡各 [8,4096] 部分和 → 各 [8,4096] 完整 dX</td></tr>
<tr><td>GEMM + ReduceScatter</td><td>反向</td><td>Attention QKV、FFN Gate/Up 的输入梯度计算之后</td><td>GEMM 生产 dX 部分和，通信归约并分片</td><td>TP+SP：两卡各 [8,4096] 部分和 → 各 [4,4096] 的完整 dX</td></tr>
<tr><td>Dispatch + Grouped GEMM</td><td>反向</td><td>MoE 专家 Down 投影的反向输入端</td><td>通信分发输出梯度，专家 GEMM 计算梯度</td><td>EP：前向 Combine 的反向，按原路由及权重将梯度传给对应专家</td></tr>
<tr><td>Grouped GEMM + Combine</td><td>反向</td><td>MoE 专家 Gate/Up 的输入梯度计算之后</td><td>专家 GEMM 生产输入梯度，Combine 返回并累加</td><td>EP：前向 Dispatch 的反向，恢复 token 的归属与顺序</td></tr>
</tbody>
</table>

AR 和 RS 出现在相同的投影之后，区别在于下游需要完整激活还是 token 分片。典型 Ring AllReduce 可分为 ReduceScatter 和 AllGather；TP+SP 将两步分开，在中间进行能沿 token 独立执行的 Norm、残差等操作，下一次列并行 GEMM 前再 AllGather。RS 不一定比 AR 更快，要结合后续布局判断。

在 TP+SP 中，列并行层前向的 AllGather 对应反向的 ReduceScatter，行并行层前向的 ReduceScatter 对应反向的 AllGather。纯 TP 则在行并行层前向归约输出，在列并行层反向归约输入梯度。反向还存在另一种重叠方式：在同步 dX 时并行计算不依赖归约结果的 dW。这里讨论的是 TP/EP 激活及其梯度的通信，与 DP/FSDP 的参数和权重梯度同步不同。

这些是典型生产者与消费者的依赖关系，不代表每种融合在所有训练、推理框架中都已实现或始终更快。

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

[NCCL 的 `NCCL_ALGO` 和 `NCCL_PROTO`](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html#nccl-algo) 可以限制候选，方便做对照实验；通常先观察默认选择，用 `NCCL_DEBUG=INFO` 和 `NCCL_DEBUG_SUBSYS=TUNING` 查看调优信息。完整建连顺序与 Ring 的算例见 [NCCL 通信怎么选](./nccl-allreduce-communication.md)。

### 关键机制辨析

<strong>Q：Column Parallel 后是不是一定要 AllGather？</strong> 不一定。若下游直接消费分片（例如紧接的 Row Parallel），可以保持分片；是否收集取决于布局需求。

<strong>Q：为什么 Row Parallel 经常接 AllReduce / ReduceScatter？</strong> 因为各 Rank 计算的是同一输出位置的不同部分和，需要跨 Rank 求和。下一阶段是否保留完整 Token 决定归约后的输出布局。

<strong>Q：为什么 Ring/Tree Attention 不能直接等同于 NCCL 的 Ring/Tree？</strong> 因为前者规定 Attention 如何组织 Query、K/V 与 Softmax 统计量；后者是集合通信的一种底层实现路线，两者处于不同抽象层。

### 选择组合并行配置

- 从模型结构和真实 GEMM Shape 出发：隐藏维度、FFN 中间维度、Q/KV Head 数、层数、专家数与路由分布。训练区分前向、输入梯度与权重梯度，推理区分 Prefill 和 Decode。再按瓶颈确定 TP、PP、CP、EP、DP 的计算分工，以及 SP 与 FSDP/ZeRO/HSDP 的存储布局。
- 分别估算每个 rank 的常驻和峰值显存：权重、梯度、优化器状态、保存激活、参数聚合、预取、通信临时区与负载偏差；训练考虑重计算和梯度累积，推理另算 KV Cache。
- 核对各通信组的参数身份和物理拓扑。估算每次通信对象的实际大小、频次和跨链路带宽，再沿执行关键路径衡量能否重叠。
- 对照实验保持全局有效 token 数、精度及目标质量一致，核对梯度归一化和数值结果后再比较吞吐、MFU 和显存峰值。换并行配置恢复 Checkpoint 或同步 Rollout 权重时，按实际参数身份和分片布局重新分布。

## 结论：并行的核心是数据所有权与依赖

从单卡到多卡，最重要的不是列出多少种并行名称，而是把每个边界写成三个问题：

- <strong>谁拥有参数与激活？</strong> 按样本、层、特征、Token，还是专家切分？
- <strong>算子需要什么输入布局？</strong> 是本地独立可算、需要别的分片，还是需要归约同一输出位置的部分和？
- <strong>交换什么，交换多少，何时交换？</strong> 是激活、梯度、K/V、路由 Token，还是 Softmax 统计量？通信能否与计算重叠？

## 扩展：Attention Kernel 与 KV Cache 管理

前面用一份 64 MiB 的激活说明跨卡归约；这不等于 Attention 的所有访存。回到同一批 token，单卡可能先把打分与归一化放进片上完成（FlashAttention），随后还要决定历史 KV 在 HBM 中怎么分配（PagedAttention），以及未留在本地的前缀怎样找回来（分层缓存）。这些优化和 TP / CP 可以同时使用，并不修改前文的并行坐标。

### FlashAttention 与并行轴的区别

FlashAttention 通过片上分块和 Online Softmax 降低单卡 Attention 的访存成本，不负责决定 Token 或 Head 在多卡之间如何分布。FA1→FA2 改进 IO 与并行，FA3/FA4 围绕异步搬运、Tensor Core 与 Softmax 的流水和新硬件资源继续优化。这些是单卡 Kernel 优化，与 TP/CP、Ring Attention 可以组合；更多结构见 [注意力机制总览](./attention-mechanisms-guide.md)。

### MHA、GQA、MQA、MLA 如何影响并行布局与 KV 体积

这些名称描述模型结构。用 n、k 表示 query 和 KV head 数。在均匀分组下，每组 n / k 个 query head 共享一个 KV head。MHA 有 k = n，GQA 有 1 < k < n，MQA 有 k = 1。等宽 K、V、每元素 w 字节时，普通 KV payload 为 2 · k · Dₕ · w 字节每 token 每层，忽略框架副本和分配开销。

MLA（Multi-head Latent Attention）使用低秩潜变量压缩 KV。以 [DeepSeek-V2](https://arxiv.org/abs/2405.04434) 为例，缓存可保留宽度 Lᵥ 的 KV latent 和宽度 R 的独立 RoPE key 分量。两者精度相同时，对应的 payload 是 (Lᵥ + R) · w。实现可以吸收部分上投影，避免每步都显式展开全部历史 K、V。

对于 TP 切分，必须核对 Q Head 数、KV Head 数与 TP 度的整除关系；GQA/MQA 的 KV Head 很少时，具体实现可能采取复制、共享或其他策略，而不是强行平均分配。

### Prefill Context Parallel 与 Decode Context Parallel

训练 CP 切分同一样本的上下文。推理里，Prefill Context Parallel（PCP）主要将长 prompt 的 Query 和 token 计算分到多张卡；Decode Context Parallel（DCP）主要将同一请求的历史 KV Cache 沿 token 分片。解码时各卡读取本地 K/V，计算同一个 Query 的局部贡献，再合并归一化所需的统计量和输出。以 vLLM 为例，DCP 可以复用已有设备，不应把 DCP 度再乘进总卡数；兼容条件和实际数据交换取决于 Attention 实现。

例如 MQA 只有一个 KV head，head 维度为 128。若缓存 4096 个 token，BF16 的每层 K/V payload 为 2 MiB（K 和 V 各一份，每元素 2 B）。假设 TP4 复制了四份相同的 KV Cache，每卡各存 2 MiB；启用沿 token 均匀分片的 DCP4 后，每卡约存 0.5 MiB。它也分担长上下文的 KV 读取，但增加对局部 Attention 结果的通信，短上下文未必更快。

### PagedAttention 与多级 KV Cache

推理服务还需要解决另一个独立问题：历史 K/V 怎样存放、查找、复用并迁移，而不是只考虑一次 Attention 如何在 GPU 之间计算。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure asb-figure--source" style="--asb-figure-width: 680px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大图片：PagedAttention 逻辑 KV 块到物理块的映射"><img width="680" height="271" src="../public/images/parallel/figure-4.svg" alt="PagedAttention 中逻辑 KV 块与物理存储块的映射" loading="lazy" /></button></div>
  <figcaption><div align="center">PagedAttention 的 KV Cache 块映射</div></figcaption>
</figure>
</div>

[PagedAttention](https://arxiv.org/abs/2309.06180) 关注的是 KV Cache 的<strong>逻辑位置与物理存储块之间的映射</strong>，不是新的一种跨 GPU Attention 并行轴。若每个 KV block 容纳 J 个 token，逻辑位置 t 的块号是 floor(t/J)，块内偏移是 t mod J。块表把逻辑块号映射到物理块，物理块可不连续。请求增长时按需申请，支持前缀共享，减少碎片和预留浪费。每个有效 token 的 KV payload 由模型结构和精度决定。

### LMCache、Mooncake 与 HiCache：缓存管理的不同层次

假设同一份长前缀下次还会用到，但它已经挪出当前 GPU 的 HBM。块表只说明在当前引擎如何定位一块数据；要找回前缀，还得确定谁管理别处的副本。下面三种做法区别就在于这个边界。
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
<td>引擎外的存储中间件</td>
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

三者分别从引擎外存储层、PD 分离的集群缓存池、引擎内多级缓存解决复用与迁移；相关存储层包括 GPU HBM、CPU DRAM、本地或远端存储。它们与 PagedAttention 的块管理不是互斥方案，也不直接改变模型并行维度。更多缓存机制见 [Prefill、Decode 与 KV Cache](./prefill-decode-kv-cache.md)。
