---
title: "Online Softmax 与分组量化的分块累积原理"
description: "用分块示意图和手算解释这两种方法怎样减少等待。"
sidebar: false
aside: right
outline: [2, 2]
pageClass: asb-reading
editLink: false
lastUpdated: false
tags: [operators]
---

<div class="asb-story-header">
  <div class="asb-story-breadcrumb"><a href="./index.md">← 返回文章列表</a></div>
  <h1 id="online-softmax-group-quantization" tabindex="-1">Online Softmax 与分组量化的分块累积原理</h1>
  <p class="asb-story-subtitle"><strong>Softmax 要修正旧累计，分组量化不回头改上一组的 scale。</strong></p>
</div>

Online Softmax 和分组量化有一个共同点：**不用等整行数据都看完，先到手的一小块就能往下算。** Online Softmax 可以先算这一块的指数和加权结果，再随着后续数据到来更新。如果量化比例（scale）需要按当前输入计算，分组量化就只等一组数据到齐，不必等整行。前者改的是计算顺序，在实数算术下结果不变；后者把数值舍入到低精度，结果是近似。

## Online Softmax：分块计算同一行的 Softmax

### 从 Softmax 的定义开始

在 Attention 里，每个 Query 都对应一行分数。记 $s_j$ 为它与第 $j$ 个可见 Key 的分数，$p_j$ 为对应的权重。Softmax 把每个分数取指数，再除以这一整行的指数和：

$$
p_j = \mathrm{softmax}(s)_j = \frac{e^{s_j}}{\sum_k e^{s_k}}
$$

一行至少有一个有效分数时，得到的权重非负、加起来等于 1；被遮蔽的位置权重为 0。记 $v_j$ 为第 $j$ 个位置的 Value。Attention 把每个 $v_j$ 乘以权重 $p_j$ 再相加，这就是这一行的输出。

分数很大时，直接取指数可能溢出。稳定的做法是先找整行最大值 *m*，再从每个分数里减去它。相当于给分子和分母都乘以同一个数，所以权重不变：

$$
\begin{aligned}
m &= \max_j s_j,\\
p_j &= \frac{e^{s_j-m}}{\sum_k e^{s_k-m}}.
\end{aligned}
$$

### Online Softmax：把找最大值和算分母合成一遍

把普通稳定 Softmax 按最直接的方式写成三遍：**先找整行最大值，再求指数和，最后逐个除以指数和得到权重**。直接按整行最大值平移时，必须先知道这个最大值；第一块数据到手时，还不知道后面有没有更大的分数。Online Softmax 的办法是先用「到目前为止的最大值」来算，后面遇到更大的值再修正。

用第一个含有效位置的块初始化基准和指数和，开头若有整块被遮蔽，直接跳过。设处理下一块 $B$ 前，已有最大值 $m_{\mathrm{old}}$ 和指数和 $D_{\mathrm{old}}$。新的基准 $m_{\mathrm{new}}$ 取旧最大值和块内最大值中较大的一个；本块的分数直接按新基准取指数，得到贡献 $D_B$。

$D_{\mathrm{old}}$ 还在旧基准下，不能直接和 $D_B$ 相加。关键是：对任意一个旧分数，从「减去旧最大值」换成「减去新最大值」，指数都会乘上同一个倍数 *r*。把这个倍数提到求和外面，**只用把旧的指数和乘一次，不用回头重算旧分数**。

$$
\begin{aligned}
r &= e^{m_{\mathrm{old}}-m_{\mathrm{new}}} \\
e^{s_j-m_{\mathrm{new}}} &= r\,e^{s_j-m_{\mathrm{old}}}
\end{aligned}
$$

$$
\begin{aligned}
D_B &= \sum_{j\in B} e^{s_j-m_{\mathrm{new}}} \\
D_{\mathrm{new}} &= rD_{\mathrm{old}} + D_B
\end{aligned}
$$

如果新块没有刷新最大值，*r* 就是 1，直接加即可。到这里，最大值和分母已经能在同一遍里求完。**如果要输出 Softmax 的每个权重，仍得等最终分母确定，再生成这一行权重。**

### 放进 Attention：不用先生成整行权重

Attention 最终需要的是各个 Value 的加权和，不需要单独输出这行权重。因为这一行的所有权重共用一个分母 *D*，可以先累加「指数乘 Value」得到分子 *N*，最后只除一次。新块的分子贡献 $N_B$ 用新基准来算；旧分子里的指数也都要换基准，所以同样乘 *r*。

$$
\begin{aligned}
N_B &= \sum_{j\in B} e^{s_j-m_{\mathrm{new}}}v_j \\
N_{\mathrm{new}} &= rN_{\mathrm{old}} + N_B
\end{aligned}
$$

这样每个 Query 只要随块更新最大值、分母 *D* 和分子 *N*。最后一块处理完且至少有一个有效 Key 时，输出就是 *N / D*。若某个块全被 mask，跳过它的贡献，不要直接计算 $-\infty-(-\infty)$；若整行都被 mask，则没有可归一化的权重，输出由算子约定。例如 [FlashAttention 的接口](https://github.com/Dao-AILab/flash-attention#how-to-use-flashattention)约定这类行的输出为零。

### 手算对照：两种方法都得到同一个结果

取一行分数 0、ln 2、ln 4，对应的 Value 用三个标量 2、4、8 来演示。**ln 是自然对数**：e 的 ln 2 次方等于 2，e 的 ln 4 次方等于 4。这里用对数当分数只是为了方便手算，真实的 Attention 分数不需要先取对数。

**先算整行。** 最大值是 ln 4，减掉它再取指数得到 ¼、½、1。用它们加权 2、4、8，分子得到 10.5，分母相加得到 1.75，结果是 10.5 ÷ 1.75 = 6。

**再按块算。** 把 0、ln 2 放进第一块，ln 4 放进第二块。第一块先以 ln 2 为基准，指数是 ½、1，得到分母 1.5、分子 5。留下这两个累计值和最大值，不必留每个位置的指数。

第二块的分数 ln 4 更大，基准从 ln 2 换成 ln 4。旧指数原来除以 2，现在应该除以 4，所以**旧分子 5、旧分母 1.5 都乘 ½**。新块以 ln 4 为基准，指数是 1，所以分子加 8，分母加 1：

$$
\frac{5 \times \frac{1}{2} + 8}{1.5 \times \frac{1}{2} + 1} = \frac{10.5}{1.75} = 6
$$

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 525px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：示意：第二块出现更大分数，先把旧分子和分母乘二分之一再合并"><img width="420" height="312" src="../public/diagrams/online-softmax-group-quantization/softmax-running-example.svg" alt="示意：第二块出现更大分数，先把旧分子和分母乘二分之一再合并" loading="lazy" /></button></div>
  <figcaption><div align="center">图 1｜同一行 Attention 的手算示意。第二块改变了整行的基准，旧累计也要跟着改。</div></figcaption>
</figure>
</div>

FlashAttention 把每一块的打分、指数和加权 Value 接着做，省下的是把整张分数或权重矩阵写入显存、再读回来做下一步的开销。密集 Attention 中，每个 Query 仍然要和所有可见 Key 算点积；结果在实数算术下相同，不保证与另一种执行顺序逐位一致。

## 分组量化：一块数据齐了，就能先量化这一块

### 朴素做法：整行共用一个 scale

量化时，要用有限个整数近似表示原来的数值。这里用对称四位整数举例，只用 −7 到 7。scale 是相邻两个整数反量化后相差的数值。记 $G$ 为共用 scale 的数据范围，$s$ 为该组 scale，$x_i$ 为原值，$q_i$ 为量化后的整数，$\hat{x}_i$ 为反量化后的近似值。整行共用一个 scale 时，先用这行的最大绝对值定 scale，让幅度最大的值刚好映射到 7 或 −7；其他值除以 scale 后取最近整数，读回来时再乘回 scale。下面的 scale 公式只适用于组内至少有一个非零值；若全为零，直接令量化整数全为零，并按实现约定给 scale 取一个非零值，避免除以零。

$$
\begin{aligned}
s &= \frac{\max_{i \in G}|x_i|}{7} \\
q_i &= \mathrm{round}(x_i/s) \\
\hat{x}_i &= q_i s
\end{aligned}
$$

### 分组量化：不必等整行数据到齐

如果 scale 由当前输入的最大绝对值决定，整行量化就得先看完这一行。分组量化沿用同一个公式，只把共用 scale 的范围 $G$ 改成一个矩阵块。以激活矩阵为例，行是 token，列是隐藏通道。每行按 128 列分组时，前 128 个值到齐，就能算出这一组的 scale 并生成量化结果，不必等后面的通道。也可以同时切行和列，例如用 128 × 128 的块。

### 手算对照：整行量化与分组量化

比如一行激活是 [1, 3, 48, 80]。如果整行共用一个 scale，就是 80 ÷ 7。量化后得到 [0, 0, 4, 7]，反量化约是 [0, 0, 45.71, 80]。80 把整行的量化步长拉大了，1 和 3 都被舍入到 0。

同一行改成两组：[1, 3] 和 [48, 80]。只拿到前两个值时，就能用 3 ÷ 7 把第一组量化为 [2, 7]，不用等 48 和 80。第二组到齐后，再用 80 ÷ 7 量化，第一组的结果不用改。这个例子里，第一组反量化约是 [0.86, 3]，比整行量化更接近原值；代价是要多存一个 scale。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 525px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：示意：整行共用步长时小值成零，分组后第一组有自己的步长"><img width="420" height="267" src="../public/diagrams/online-softmax-group-quantization/quantization-scale-example.svg" alt="示意：整行共用步长时小值成零，分组后第一组有自己的步长" loading="lazy" /></button></div>
  <figcaption><div align="center">图 2｜同一行激活的量化示意。与上图不同，第二组的数再大，也不会改写第一组。</div></figcaption>
</figure>
</div>

### 用到 GEMM：各块乘回 scale，再累加

用量化后的数据做矩阵乘法（GEMM）时，先看一个输出元素。它是一条点积，可以沿求和的方向拆成几段。以对称量化、激活和权重在求和方向上切在相同位置为例：$g$ 是组号，$a_k$、$w_k$ 是该段的低精度激活和权重。先算每段的点积 $p_g$，乘回该组激活和权重各自的 scale $s_{A,g}$、$s_{W,g}$，再加成输出元素 $C$：

$$
\begin{aligned}
p_g &= \sum_{k\in g} a_k w_k \\
C &= \sum_g p_g\, s_{A,g}\, s_{W,g}
\end{aligned}
$$

另举一个点积的例子：两段的低精度点积是 5 和 8，对应的两个 scale 的乘积分别是 ½ 和 2。第一段的贡献是 5 × ½ = 2.5，第二段是 8 × 2 = 16，总和是 18.5。不能先把 5 和 8 加起来再统一乘一个 scale，因为两段的乘数不同。

把 scale 乘在每段点积上，和先把这段的激活、权重反量化再做点积，在实数算术下是等价的。这让算子可以直接读取低精度值和 scale，不必先把整个输入矩阵展开成高精度。量化时已经舍入掉的精度，乘回 scale 也找不回来。

**两者相似在于都缩短了开始处理第一块的等待。** Online Softmax 的第一块只是先算出部分结果：整行最大值还可能变，旧累计可能要修正。分组量化的第一块则可以先做完：它的 scale 只取决于这一块，后面的组不会改它。更早算出部分结果，不等于整个算子一定更快；还要看分组大小、scale 的读写和算子的实现。

参考：[Online Softmax 原论文 §3](https://arxiv.org/html/1805.02867#S3) · [Stanford CS336 课件：分块计算 Softmax](https://cs336.stanford.edu/spring2025-lectures/nonexecutable/2025%20Lecture%205%20-%20GPUs.pdf#page=49) · [FlashAttention-2 §3.1.1](https://proceedings.iclr.cc/paper_files/paper/2024/file/98ed250b203d1ac6b24bbcf263e3d4a7-Paper-Conference.pdf#page=5) · [DeepGEMM 的分块 scale 约定](https://github.com/deepseek-ai/DeepGEMM/blob/main/docs/scaling-factor-format.md#11-quantization-recipe)
