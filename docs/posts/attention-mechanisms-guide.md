---
title: "注意力机制：从多头注意力到线性、稀疏与混合架构"
description: "从头共享、稀疏读取和固定状态理解不同注意力设计。"
sidebar: false
aside: right
outline: [2, 2]
pageClass: asb-reading
editLink: false
lastUpdated: false
tags: [model-architecture, inference]
---

<div class="asb-story-header">
  <div class="asb-story-breadcrumb"><a href="./index.md">← 返回文章列表</a></div>
  <h1 id="attention-mechanisms-guide" tabindex="-1">注意力机制：从多头注意力到线性、稀疏与混合架构</h1>
</div>

一段 8,192 token 的代码历史已经处理完。生成下一 token 时，模型还能回到第 100 个位置，看那里的一条类型声明吗？标准因果自注意力会给每个历史位置留出可单独读取的数据；历史变长，缓存和每一步的读取量也随之增加。

先把过程缩成三个位置：第 3 个 token 的 Query 和第 1、2、3 个 token 的 Key 算权重，再按权重汇总各自的 Value。第 1、2 个 token 的 Query 已经用过，后面还要留的是它们的 Key 和 Value。这就是 KV Cache。

**注意力怎么分类？** 可以先分清三个问题：

- **历史怎么保留？** 有的机制按位置保留 KV，或把多条 KV 压成一个块条目。线性注意力里的 GDN、KDA 则把历史写进固定大小的递推状态，不再回头逐条查 KV。
- **KV 怎么组织？** MHA、MQA、GQA 的区别在于多少个 Query 头共享一组 KV；MLA 改的是每个位置的 KV 用什么表示。这些设计本身不决定要读哪些位置。
- **这一轮读哪些位置？** 全量注意力读取所有可见位置；稀疏注意力只读一部分。滑动窗口注意力（SWA）按距离选最近的位置，DeepSeek 稀疏注意力（DSA）按相关性筛选。

这些分类可以交叉。一层可以用 **GQA + SWA**，也可以用 **MLA + DSA**；同一个模型的不同层还可以搭配不同机制，这就是后面说的混合注意力。

## 1. MHA、MQA、GQA：同一个 token 要存几组 KV？

### 1.1 标准公式：多头到底多在哪里？

这里比较三种 Query 头到 KV 头的对应关系：多头注意力（MHA）一对一，多查询注意力（MQA）全部共享，分组查询注意力（GQA）组内共享。先用 MHA 写清各头怎样算出结果，再看后两种布局改变了什么。

MHA 先让每个头独立计算，再把各头的输出合并。输入序列记作 $X$，头编号记作 $h$，Query 头数记作 $H_q$。每个头用自己的投影矩阵生成 Query、Key 和 Value：

$$
\begin{aligned}
Q_h&=XW_h^Q,\\
K_h&=XW_h^K,\\
V_h&=XW_h^V.
\end{aligned}
$$

$$
\begin{aligned}
A_h&=\mathrm{softmax}\left(M+\frac{Q_hK_h^\top}{\sqrt{d_k}}\right), \\
Z&=\mathrm{Concat}_{h=1}^{H_q}(A_hV_h), \\
O&=ZW^O.
\end{aligned}
$$

先计算单头权重：以 $d_k$ 表示单头 Key 的维度，分数除以 $\sqrt{d_k}$，并用掩码 $M$ 排除未来位置，再对每个 Query 的可见位置做 Softmax。接着用各头的权重汇总 Value，拼接成 $Z$，再做一次输出投影得到 $O$。**Query 和 Key 决定各位置的权重，Value 决定按这个权重取回什么。**

### 1.2 不减 Query 头，只改 KV 怎么共享

在自回归解码里，历史 Key 和 Value 已经算过，可以缓存起来。下一个 token 仍会重新产生各头的 Query。MQA 和 GQA 的共同想法是：保留这些不同的 Query，但减少历史要存的 K/V 组数。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 720px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大图片：从左至右是 MHA 一头一组 KV、GQA 每组 Query 共享 KV、MQA 所有 Query 共享一组 KV"><img width="1848" height="608" src="../public/diagrams/attention-mechanisms-guide/gqa-head-sharing.png" alt="从左至右是 MHA 一头一组 KV、GQA 每组 Query 共享 KV、MQA 所有 Query 共享一组 KV" loading="lazy" /></button></div>
  <figcaption><div align="center">图 1：三种布局的 Query 头数相同，变化只在它们连到的 KV 头。来源：<a href="https://aclanthology.org/2023.emnlp-main.298/">Ainslie 等，EMNLP 2023，图 2</a>（截取；<a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>）。</div></figcaption>
</figure>
</div>

- **MHA（Multi-Head Attention，2017）**：每个 Query 头对应一套独立的 K/V 投影。
- **MQA（Multi-Query Attention，2019）**：所有 Query 头共用一套 K/V。Query 投影仍然各不相同，因此不同头读同一组 KV，也能得到不同的权重。代价是它们不能各自维护独立的历史 K/V 表示。
- **GQA（Grouped-Query Attention，2023）**：把 Query 头分成若干组，每组共享一套 K/V。一个组就是 MQA；每头单独成组就是 MHA。以 32 个 Query 头和 8 个 KV 头为例，每 4 个 Query 头共用一组。GQA 在结构上介于两者之间，虽然论文晚于 MQA。

减少 KV 头数，直接省的是缓存。以单层、单请求为例，8,192 个 token、K 和 V 每头各 128 维、BF16，不计对齐和元数据：MHA 的 32 个 KV 头需要 **128 MiB**，GQA 的 8 个头需要 **32 MiB**，MQA 的 1 个头需要 **4 MiB**。上下文长度不变时，缓存量和 KV 头数成正比。

如果 KV 头越减越少，少到不同 GPU 都用了同一头，是不是每步都要跨卡读 KV？GQA 分的是 Query 头，不直接规定 GPU 布局。按头做张量并行（TP）时，例如把 32 个 Query 头、8 个 KV 头均匀分到 4 张卡，每卡的 8 个 Query 头和它们需要的 2 个 KV 头放在同一张卡上，不用跨卡找 KV。如果一个 GQA 组分到两张卡，常见做法是在两张卡上各留一份共享 KV。如果跨卡分的是**历史位置**，那才是另一个问题。上下文并行（CP）切的是序列里的 token：如果前半段在卡 0、后半段在卡 1，卡 1 的 Query 要看前半段时，就需要跨卡传 KV，或由各卡用本地 KV 算一部分再合并结果。

## 2. MLA：每个 token 缓存什么？

**MLA（Multi-Head Latent Attention）** 把优化对象从 KV 的份数换成每个位置存的表示。GQA 让一个组直接读同一套完整 K/V；MLA 先把每个位置的输入投影成一份低维表示，再用各头自己的投影生成内容 Key 和 Value。对位置 $i$ 的输入 $x_i$，$W_D$ 负责降维，$U_K^{(h)}$、$U_V^{(h)}$ 分别是第 $h$ 个头的内容 Key 和 Value 投影：

$$
\begin{aligned}
c_i^{\mathrm{KV}}&=x_iW_D,\\
k_i^{(h)}&=c_i^{\mathrm{KV}}U_K^{(h)},\\
v_i^{(h)}&=c_i^{\mathrm{KV}}U_V^{(h)}.
\end{aligned}
$$

推理时，内容部分的 Key 升维可以移到 Query 侧；Value 部分则可以先加权 latent，再升维。这两步分别利用内积的结合方式和加权求和的线性性。记 $q_t^{(h)}$ 为位置 $t$ 的内容 Query，$a_{ti}^{(h)}$ 为它分配给位置 $i$ 的注意力权重：

$$
\begin{aligned}
&q_t^{(h)}(k_i^{(h)})^\top \\
&=\left(q_t^{(h)}(U_K^{(h)})^\top\right)(c_i^{\mathrm{KV}})^\top, \\
&\sum_i a_{ti}^{(h)}v_i^{(h)} \\
&=\left(\sum_i a_{ti}^{(h)}c_i^{\mathrm{KV}}\right)U_V^{(h)}.
\end{aligned}
$$

移动的是内容投影。实际计算权重时，先把内容分数和位置分数相加，再进行缩放和 Softmax。位置部分不能随意按同样的方式挪：如果先对每个历史 Key 的内容分量做位置相关的旋转，就不能把内容升维统一吸收到当前 Query。MLA 因此另设一条旋转位置编码（RoPE）分支，实际缓存 **KV latent 加共享的位置 Key**。以 DeepSeek-V2 的 512 维 latent、64 维位置 Key 为例，按 BF16 计算为每 token、每层 1,152 字节；对照上节的缓存账本，要注意两处不是同一模型配置。

普通稠密 MLA 还是在所有可见位置上做 Softmax，历史里也还是每个位置一条 latent。它只让一个位置更省，下一个问题是：当前 Query 是否有必要读完所有位置？

## 3. 稀疏注意力：减少参与一次读取的位置

稀疏注意力先确定当前 Query 要看哪些历史位置，再只用这些位置的 Key 和 Value 计算注意力。常见的 Softmax 稀疏机制等价于把未选中的位置在掩码里设为负无穷。它仍会归一化，只是分母改成入选项的指数和。因此，把稠密 Attention 中没选中的 Value 置零而不重算分母，并不能得到同样的结果。

- **固定规则**：因果滑窗（SWA）只读取当前位置和最近的一段历史。固定规则也可以是按间隔读取，或者额外指定少量全局位置；这些规则不需要根据每个 Query 重新给全部历史打分。若这一层以后也不读窗外位置，旧 KV 就可以淘汰。
- **按输入动态选位置或块**：以 DeepSeek-V3.2 在 MLA 上实现的 DeepSeek Sparse Attention（DSA）为例，索引器先给可见的历史位置打分，再只用得分最高的 K 个位置的压缩 KV 计算注意力。Qwen 稀疏注意力（QSA）则先选由若干 token 组成的块，再用入选块内各 token 的 KV 计算注意力。即使最后只用 K 个位置，筛选时仍可能要给所有候选位置打分；这一步没选中的位置，下一步仍可能入选。
- **先压缩历史，再选要读的条目**：DeepSeek-V4 的压缩稀疏注意力（CSA）先把多个位置压成一个 KV 条目，再在压缩条目中做筛选，另保留近期滑窗。与 QSA 不同，远端命中的是摘要，不会展开成原来每个 token 的 KV。同一报告里的高倍率压缩注意力（HCA）则读所有可见压缩条目，因此压缩不等于稀疏。

**FlashMLA** 是 DeepSeek 的注意力算子库，不是另一种注意力机制。以 DSA 的稀疏计算为例，索引器先挑出要看的历史位置，FlashMLA 的算子接收入选位置和 KV 缓存，只用对应的条目计算注意力。也就是说，DSA 决定读哪里，FlashMLA 负责把这一步算快。

对同一段 8,192-token 历史，长度为 512 的滑窗只读最近 512 个位置；动态选 512 个位置能读到更远，但不能因此丢掉其余位置；每 4 个 token 压成一个 KV 条目后再选 512 项，读的是 512 个摘要。这里比的是实际读到的对象，不是显存字节或实测速度。第 100 个位置早已不在最近 512 个 token 里，滑窗这时读不到；动态筛选仍可能选中它，跨位置压缩路径即使命中，也只能取到它所属组的摘要。固定滑窗的总计算也可以随长度线性增长，但它仍保留一个可按位置查的窗口，这与下一节用固定状态汇总历史不同。

## 4. 线性注意力：不再逐条读取历史

稀疏注意力仍在按位置查历史。因果 Linear Transformer 则保留归一化，换掉打分规则：先分别映射 Query 和 Key，再用映射后的内积打分。因为当前 Query 的特征对所有历史位置都一样，可以把它分别从分子和分母的求和里提出：

$$
o_t=
\frac{\phi(q_t)\left(\sum_{i\le t}\phi(k_i)^\top v_i\right)}
     {\phi(q_t)\left(\sum_{i\le t}\phi(k_i)\right)^\top}.
$$

括号里的两份和不依赖当前 Query。分子对应一个累积 Key 与 Value 外积的矩阵，分母对应一个累积 Key 特征的向量。它们可以各自递推：

$$
\begin{aligned}
S_t&=S_{t-1}+\phi(k_t)^\top v_t,\\
b_t&=b_{t-1}+\phi(k_t),\\
o_t&=\frac{\phi(q_t)S_t}{\phi(q_t)b_t^\top}.
\end{aligned}
$$

从空历史开始，两份状态初始化为零。若特征映射让所有分数为正，输出依然是 Value 的加权平均。固定特征宽度和 Value 维度时，状态大小不随序列变长，每步不需要重扫历史。**这是新打分规则下的精确改写，而不是原 Softmax 的等价实现。** Linear Transformer 与 Performer 都用了特征内积，但 Performer 的随机特征目标是逼近原来的 Softmax 核，有限特征仍是近似。

用两个位置就能算出差别：令一维 Query 为 1，两个 Key 分别为 1 和 2，对应的 Value 为 0 和 3。线性注意力这边取恒等映射，归一化权重为 1/3 和 2/3，输出为 2；换成递推状态算，也是 6 除以 3。标准 Softmax 对点积 1 和 2 取指数，输出约为 2.193。两种结果都是加权平均，但对第二个位置给了不同的权重。

这些模型也不都用同一种状态更新。关键是**旧状态怎么保留，新信息怎么写**：

<table align="center">
<thead><tr><th>方法</th><th>旧状态</th><th>新信息</th></tr></thead>
<tbody>
<tr><td>Linear Transformer</td><td>不显式衰减</td><td>累加外积，并另存归一化状态</td></tr>
<tr><td>RetNet / GLA</td><td>RetNet 按头预设衰减速率；GLA 用输入决定门控衰减</td><td>累加新外积，不先预测 Value</td></tr>
<tr><td>DeltaNet</td><td>没有独立的衰减门</td><td>先读出当前 Key 对应的预测，只写入预测残差</td></tr>
<tr><td>GDN / KDA</td><td>输入相关衰减，GDN 每头一个系数，KDA 细化到 Key 通道</td><td>先衰减，再做 Delta 残差更新；不是上面带分母的读出</td></tr>
</tbody>
</table>

GDN 和 KDA 先衰减旧状态，再用当前 Key 从中读出对 Value 的预测。预测与实际 Value 的差就是残差。以下用行向量 $k_t,v_t$；$\widetilde H_t$ 是衰减后的状态，$\beta_t$ 控制残差写回的强度：

$$
\begin{aligned}
\widehat v_t &=k_t\widetilde H_t,\\
H_t &=\widetilde H_t+\beta_t k_t^\top(v_t-\widehat v_t).
\end{aligned}
$$

如果旧状态已能预测当前 Value，残差接近零，就不必再写一遍。GDN 用一个头内共享的标量缩放旧矩阵；KDA 对 Key 通道分别缩放，相当于给矩阵不同行单独设置遗忘速率。它们从更新后的状态读出，不使用上面 Linear Transformer 的归一化分母。

递推层只维护一份状态。无论信息来自第 100 个还是第 8,000 个 token，当前 Query 都从这份状态读出结果，不能像动态稀疏注意力那样选中原始位置、单独读取它的 KV。混合结构可以用递推层传递历史信息，同时让部分层保留按位置读取的能力。

如果想进一步了解 GDN 和 KDA 如何更新状态，以及怎样把逐 token 递推改写成分块计算，可以接着读[《线性注意力的原理与优化思路：以 GDN 和 KDA 为例》](./linear-attention-gdn-kda.md)。

## 5. 混合注意力：为什么同一个模型要用不同的层？

### 5.1 跨层搭配：让不同的层各做一件事

如果所有层都做全局注意力，每层都要维护沿上下文增长的历史。如果所有层都改成循环状态，又没有一层能直接读取远处位置的 KV。**跨层混合**就是用固定状态层传递上下文，同时在部分层保留按位置读取的能力。不同模型对后者的选择不一样：

<table align="center">
<thead><tr><th>架构</th><th>层怎么搭配</th><th>怎样读取远处的历史</th></tr></thead>
<tbody>
<tr><td>Kimi Linear</td><td>Kimi Linear 48B-A3B 的前 24 层按 3 层 KDA、1 层全局 MLA 交错，最后 3 层按 2 层 KDA、1 层全局 MLA 排列</td><td>KDA 通过状态传递历史；MLA 层能读所有可见位置的压缩 KV，不需要先做 Top-K</td></tr>
<tr><td>Qwen3.8-Flash-Next</td><td>每 3 层 GDN 配 1 层 QSA</td><td>QSA 先选 micro-block，再读入选块里的 token；远处的位置只有在所属块入选时才会被读取</td></tr>
<tr><td>DeepSeek-V4</td><td>主要搭配 CSA 与 HCA，并保留局部窗口路径</td><td>对远处历史，CSA 选压缩条目，HCA 扫高倍率压缩后的摘要；这也是混合注意力，但不是线性层加稀疏层</td></tr>
</tbody>
</table>

假设四层都采用相同配置的全局注意力，就要保留四份位置历史。改成「三层循环状态＋一层全局注意力」后，要保留**三份固定状态和一份位置历史**。如果那一层改为动态稀疏，每次计算注意力时读取的 KV 会更少，但只要未来还可能选中任意位置，位置缓存就不能因为这一步没读而丢掉。也不能把位置层少了四分之三直接当成显存少了四分之三：循环状态、每条 KV 的宽度和索引缓存都要算进去。

### 5.2 同层混合：一次输出同时走稀疏和线性两条路

不是所有混合都发生在层与层之间。还可以在**同一个注意力层**里，让少数关键位置或块走稀疏分支细读，同时让线性分支汇总更广范围的信息，最后合并输出。两条路分别承担「读细节」和「补覆盖」，不等于简单把两种结果相加就能复原完整 Softmax，具体还要看筛选、归一化和融合方式。SLA 和 SLA2 是这类设计的研究例子，主要面向视频扩散 Transformer，不把其结果外推到自回归 LLM。

在自回归语言模型里，Infini-attention 用分段实现了同层混合：同一层在当前段内做因果 Softmax，用同一个 Query 从前面各段累积的固定状态里读，再用每个头学习到的系数融合两路输出。前面各段的历史通过状态影响输出，不再逐位置读取。这和动态 Top-K 从旧段挑出原 token 再细读不同。

还有一种容易混淆的做法：MoM 把 token 路由给少数独立的递推记忆，另外保留共享记忆。它的 Top-K 选的是**更新和读取哪些记忆状态**，不是**读取哪些历史 token**。看到「稀疏线性注意力」这个名称，先问稀疏具体发生在哪个对象上，再判断它是否保留可查的位置历史。

## 6. 用三个问题读一种新注意力

回到开头的类型声明。GQA 让第 100 个位置少存几组 KV，MLA 让这个位置的表示更紧凑。在稠密配置下，两者仍能逐位置读全部可见历史。动态稀疏可以这轮不读、下轮再选中，但前提是那个位置的表示还在；跨位置压缩只留摘要。固定状态也可能传递这条声明的信息，却不能按位置取回它自己的 KV。

拿到一种新结构，可以先核对缓存的存储单位，再顺着一个 Query 看它实际访问什么，最后确认没被访问的旧位置以后还能不能查。如果模型用了混合注意力，就按层或分支分别问。

## 主要参考资料

- **多头与 KV 共享**：[Transformer](https://arxiv.org/abs/1706.03762)、[MQA](https://arxiv.org/abs/1911.02150)、[GQA 原论文及插图](https://aclanthology.org/2023.emnlp-main.298/)。图 1 沿用论文原图，许可为 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。
- **潜在 KV 与动态稀疏**：[DeepSeek-V2 §2.1](https://arxiv.org/html/2405.04434v5#S2.SS1)、[DeepSeek-V3.2](https://arxiv.org/abs/2512.02556)、[DeepSeek-V4 §2.3](https://arxiv.org/html/2606.19348v1#S2.SS3)、[FlashMLA（支持 V3.2 的版本）](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/README.md)。
- **线性与混合**：[Linear Transformer](https://proceedings.mlr.press/v119/katharopoulos20a.html)、[Gated DeltaNet](https://arxiv.org/abs/2412.06464)、[Kimi Linear](https://arxiv.org/abs/2510.26692)、[Infini-attention](https://arxiv.org/html/2404.07143v2#S3.SS1)。
