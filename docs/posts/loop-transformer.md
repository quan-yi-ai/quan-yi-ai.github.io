---
title: "从 GLM-5.4 看 Loop Transformer：模型架构与训练推理系统的变化"
description: "讨论循环层如何影响参数共享、推理缓存、训练和后训练。"
sidebar: false
aside: right
outline: [2, 2]
pageClass: asb-reading
editLink: false
lastUpdated: false
tags: [model-architecture, inference, training, operators]
---

<div class="asb-story-header">
  <div class="asb-story-breadcrumb"><a href="./index.md">← 返回文章列表</a></div>
  <h1 id="loop-transformer" tabindex="-1">从 GLM-5.4 看 Loop Transformer：模型架构与训练推理系统的变化</h1>
  <p class="asb-story-subtitle"><strong>讨论循环层如何影响参数共享、推理缓存、训练和后训练。</strong></p>
</div>

## 一、GLM-5.4 发布：为什么重新关注循环计算

2026 年 11 月 23 日，智谱在[GLM-5.4 发布文章](https://zhuanlan.zhihu.com/p/2108260136485646580)中介绍了 Loop Transformer：让部分层共享权重并重复执行，在已有基座上增加有效计算深度。这将循环语言模型从研究原型推向了大型旗舰模型的架构讨论。

GLM-5.4 的架构图提供了一个具体例子：同一个 token 可以在共享层中反复更新表示。理解这一点之前，先把循环增加的计算量和另外两种增加计算量的方式分开。

大模型增加推理计算，通常有几种不同方式：扩大模型，使一次前向执行更多计算；生成更长的思维链，使一个任务经历更多解码步；或者在输出下一个 token 前，让内部表示再经过若干轮处理。Loop Transformer 关注第三条路径。

从计算结构看，一个 token 可以先获得初步表示，再通过共享核心反复更新。增加的是内部计算深度，外部 token 序列仍按自回归方式推进。它与长思维链可以结合，也带来新的成本分配问题：有限的参数被调用得更多，激活、KV 和调度状态应该怎样管理？

要理解这些变化，可以先看循环架构的一般形式和已有模型，再回到 GLM-5.4 的官方结构图，最后分别分析推理、训练、算子与后训练框架的适配。

## 二、Loop Transformer：用共享权重扩展计算深度

### 2.1 参数量、执行深度与生成长度

先忽略 Attention 的跨 token 依赖，将循环核心记作 $F_\theta$，输入前段记作 $P$，输出后段记作 $C$。一个简化的固定两轮模型是：

$$
\begin{aligned}
h_0&=P(x),\qquad h_1=F_\theta(h_0), \\
h_2&=F_\theta(h_1),\quad y=C(h_2).
\end{aligned}
$$

为突出参数共享，这里暂时省略残差、状态注入、归一化和门控。

假设三个部分的参数量分别为 $P_{\mathrm{pre}}$、$P_{\mathrm{core}}$、$P_{\mathrm{post}}$，循环 $R$ 轮时，参数量近似为：

$$
\begin{aligned}
P_{\mathrm{total}}&=P_{\mathrm{pre}}+P_{\mathrm{core}} \\
&\quad+P_{\mathrm{post}}+P_{\mathrm{extra}},
\end{aligned}
$$

其中 $P_{\mathrm{extra}}$ 包括新增门控等参数。相反，忽略复用优化时的前向计算成本近似为：

$$
\begin{aligned}
C_{\mathrm{forward}}&\approx C_{\mathrm{pre}}+R C_{\mathrm{core}} \\
&\quad+C_{\mathrm{post}}.
\end{aligned}
$$

共享权重提高了参数使用效率，重复调用仍需执行矩阵运算和注意力计算。实际延迟由每轮算量、缓存流量、批量和同步开销共同决定。

这还解释了两种“多想一会儿”的区别。更长的思维链增加外部 token 数；循环深度增加单个 token 内部的计算。只计算模型执行阶段、不计排队和网络开销时，可以粗略写成：

$$
T_{\mathrm{model}}\approx T_{\mathrm{prefill}}+\sum_{t=2}^{N_{\mathrm{out}}}T_{\mathrm{decode},t}.
$$

这里把第一个输出 token 的打分计入 prefill，之后的 token 再分别计入 decode。Loop 可能增加单 token 成本，也可能改变完成任务所需的输出长度。只有在任务质量、硬件和请求条件可比时，才能讨论端到端收益；不能仅凭输出 token 变少判断推理更快。

### 2.2 从 ChatGPT 中的 GPT‑6 Astra 到 GLM-5.4

先看读者熟悉的 ChatGPT。ChatGPT 是产品入口，其模型与版本会变化。[OpenAI 的 GPT‑6 Astra 发布说明](https://openai.com/index/gpt-6-astra/)明确将 Astra 提供给 ChatGPT 用户，因此 Astra 与这里的讨论直接相关。

[The Information 报道 Astra 采用 recurrent depth / looped Transformer](https://www.theinformation.com/articles/secret-technique-behind-openais-astra-model-sparks-security-concerns)。这是媒体报道的架构信息。OpenAI 的上述官方发布材料没有给出循环层范围、轮次数或 KV 共享规则，不能据此推导 Astra 的具体执行结构，也不能将这一说法推广为所有 ChatGPT 模型的共同架构。

<table align="center">
<thead>
<tr>
<th>大家熟悉的模型与产品</th>
<th>与循环计算的关联</th>
<th>可以据此讨论到哪一步</th>
</tr>
</thead>
<tbody>
<tr>
<td>ChatGPT 中的 GPT‑6 Astra</td>
<td>官方确认其进入 ChatGPT；循环架构的说法来自上述媒体报道</td>
<td>用于理解旗舰模型关注内部计算深度的行业背景，具体循环与缓存实现仍缺少官方结构资料</td>
</tr>
<tr>
<td>智谱 GLM-5.4</td>
<td>官方文章与完整架构图公开了共享核心的两轮执行</td>
<td>可以沿图解释门控、索引复用、两路 KV 和联合归一化，并据此分析系统适配</td>
</tr>
</tbody>
</table>

这使问题从“一个研究模型能否循环计算”，转向更实际的工程问题：当旗舰模型反复调用共享核心时，训练与推理系统怎样表达这些调用？相同参数在不同轮次接收到不同状态，激活与 KV 不能只按物理层编号管理；增加内部计算后，也需要重新衡量单 token 成本与完整任务成本。

本文后续的具体架构分析以 GLM-5.4 官方原图为依据。其固定两轮、独立门控、第一轮稀疏信息与第二轮滑窗的组合，不能直接套到 Astra 或其他模型上。框架需要支持循环计算这一类执行方式，同时保留每个模型各自的状态与缓存语义。

### 2.3 从模型循环到系统状态

两轮共享核心参数，各自处理不同的隐状态，并可能读取不同的缓存。下面沿 GLM-5.4 的官方原图追踪两轮计算中的状态和缓存，第四节再把这些变化对应到各类框架。

## 三、GLM-5.4 架构：沿官方原图理解两轮计算

[智谱发布原文](https://zhuanlan.zhihu.com/p/2108260136485646580) · [查看原架构图](https://pic4.zhimg.com/v2-65ab809e7beafcc214ac582adbf3d45b_1440w.jpg)

即使不打开原图，也可以先分清两条路径：隐藏状态从前段进入共享核心，跑完两轮才进入后段和 LM Head；第一轮另外把可复用的稀疏索引和 KV 交给第二轮。第二轮使用同一套核心参数，但输入和可读缓存都与第一轮不同。

### 3.1 从左下角出发，读懂两个方向的数据流

黑色连线携带模型状态：左下输入，向上经过第一轮，再绕到右下执行第二轮，最后向上输出。绿色连线表示可复用的稀疏索引或缓存信息。读图时先沿黑线理解计算顺序，再沿绿线追踪复用了什么。

<table align="center">
<thead>
<tr>
<th>原图位置</th>
<th>模块与标注</th>
<th>阅读要点</th>
</tr>
</thead>
<tbody>
<tr>
<td>左下</td>
<td>Input Embedding</td>
<td>图中同时标出文本嵌入与投影后的 24 层 ViT 特征；视觉特征在这里与文本表示接入后续计算</td>
</tr>
<tr>
<td>左侧中部</td>
<td>Prelude，L1–26</td>
<td>先处理输入，产生进入循环段的状态 x0</td>
</tr>
<tr>
<td>左上</td>
<td>Loop Pass 1，L27–54</td>
<td>首次调用中间 28 层，得到候选 h1，再经 Damp Gate 1 写回为 x1</td>
</tr>
<tr>
<td>中央</td>
<td>State x1 / Per-Layer Cache</td>
<td>两条不同的传递：x1 是第二轮输入；缓存分支保留各层可复用的 KV latent 和 top-k 信息</td>
</tr>
<tr>
<td>右下</td>
<td>Loop Pass 2，L27–54，Shared weights</td>
<td>再次调用同一组中间层；第二轮查询结合第一轮稀疏缓存与本轮滑窗，得到候选 h2，再经独立门控得到 x2</td>
</tr>
<tr>
<td>右上</td>
<td>Coda，L55–78</td>
<td>循环结束后继续处理 x2，经 Final RMSNorm 和 LM Head 输出预测</td>
</tr>
</tbody>
</table>

由此可以把完整路径读成：输入 → 前段 → 第一轮核心与门控 → 第二轮共享核心与门控 → 后段 → 输出。第二轮只重复执行循环核心，输入嵌入、前段和后段各执行一次。

### 3.2 State 与 Cache：同一张图里的两类复用

图中央的 State x1 与绿色 Per-Layer Cache 很容易混淆。x1 是上一轮最终形成的隐状态，作为下一轮继续计算的起点；缓存则按循环段的层保留注意力所需的信息。前者回答“下一轮从哪个状态开始”，后者回答“这一层的注意力可以读取哪些已有表示”。

复用缓存后，第二轮仍以更新后的状态计算自己的 Query，并形成新的候选状态，只是其注意力不必重建一整份长上下文存储。

### 3.3 图里的 Indexer 为什么不是每层都有

先看 Prelude：L1–2 标着各层拥有自己的 Indexer；L3–26 按四层一组，图中用乘 6 表示重复。Loop Pass 1 的 28 层画成七组，Coda 的 24 层画成六组。组内带 Indexer 的层计算 top-k 索引，其他标着 w/o Indexer 的层沿绿色连线复用索引。

因此原图展示了两种不同范围的复用：组内跨层复用索引，以及第二轮跨循环复用第一轮信息。Loop Pass 2 标明不再执行 Indexer，还将注意力内部展开为 Two-Bank Sparse MLA。MLA 使用压缩 KV 表示，其缓存容量与布局需要按具体存储形式分析。

这张图给出了索引与缓存的共享边界；具体存储布局取决于模型实现。

### 3.4 共享参数后，有效深度增加了多少

门控、KV 缓存与稀疏索引分别控制状态更新、存储增量和检索开销。在展开这些机制前，可以先计算重复执行带来的有效深度变化。

先作一个理想化计数：前段 26 层、循环段 28 层、后段 24 层，则物理层数为：

$$
L_{\mathrm{physical}}=26+28+24=78.
$$

循环段执行两轮后，一次前向经过的层调用次数为：

$$
\begin{aligned}
L_{\mathrm{effective}}&=26+2\times28+24 \\
&=106.
\end{aligned}
$$

按图中的层范围计算，有效层调用数为 106，独立层权重仍对应 78 层。中间层两次接收不同隐状态，因此产生不同结果。

GLM-5.4 采用固定两轮循环；智谱将按 token 难度分配不同计算量列为后续方向。当前门控调节的是状态写入幅度，两轮计算仍然执行。

### 3.5 门控更新：稳定新增的循环计算

将预训练网络的一段重复执行，会改变后续层接收到的激活分布。如果直接将重复计算的结果全部写回，原模型熟悉的残差尺度可能被破坏。

智谱公开图将每轮更新画成：

$$
x_i=x_{i-1}+\beta_i\left(h_i-x_{i-1}\right).
$$

$h_i$ 表示该轮产生的候选状态，$\beta_i$ 决定从旧状态向候选状态前进多少。原图中的 RMSNorm、Linear 和 sigmoid 构成门控分支，输出控制候选变化的写回比例。

当 $\beta_i$ 接近零时，写回较少；接近一时，结果更接近候选状态。官方文章描述，第一轮倾向于较温和地建立上下文状态，第二轮更充分地写入精炼结果；困难位置的门控行为也有差异。这种跨轮分工来自模型训练后的门控行为。

工程上应区分两件事：

- **写入幅度**：这轮算完后，多少候选变化进入残差流。
- **执行深度**：这轮是否真的执行了，是否允许停止。

小门值不自动减少 GEMM 或 Attention 计算。只有模型和 Runtime 明确支持跳过计算或提前退出，才可能兑现对应的执行成本变化。

### 3.6 KV 与稀疏索引：控制第二轮的额外成本

对某个循环层，可以把第 r 轮产生的 Key 写成：

$$
K^{(r)}=H^{(r)}W_K.
$$

即使 $W_K$ 相同，只要 $H^{(1)}$ 与 $H^{(2)}$ 不同，两个 Key 通常就不同。Value 同理。因此，“权重共享”与“KV 共享”是两个不同的架构决定。

#### 3.6.1 一个容量模型

假设循环段有 $L_c$ 层，上下文长度为 $T$，每层每 token 保存 $b$ 字节 KV，并执行 $R$ 轮。这里 $b$ 是有效存储成本，不假定标准 MHA 的头布局，也不把 MLA 等结构硬套进同一个精确常数。

朴素地保留各轮完整 KV：

$$
M_{\mathrm{naive}}=R L_c T b.
$$

若所有轮次都与第一轮共享长程存储，而额外轮次仅维护最大长度为 $W$ 的局部窗口，一个理想化的容量模型为：

$$
\begin{aligned}
W_{\mathrm{eff}}&=\min(T,W),\\
M_{\mathrm{shared}}&\approx L_cb\left[T+(R-1)W_{\mathrm{eff}}\right].
\end{aligned}
$$

这只是理解容量阶数的简化模型，没有计入稀疏索引、分页对齐、元数据和其他层。真实容量要看 KV 是否压缩、长程缓存实际保留范围以及运行时布局。

当上下文长度 $T$ 远大于窗口大小 $W$ 时，新增窗口比新增整份上下文便宜得多。但这种共享必须由模型的注意力语义和训练共同支撑，不能由缓存管理器自行决定。

#### 3.6.2 Two-Bank Sparse MLA：两路 KV 的联合读取

回到智谱原图的 Loop Pass 2，先看最底部的三个输入框：Pass 1 Prefix 是第一轮缓存，Pass 2 SWA KV 是本轮滑窗缓存，Query Q 则由第二轮当前状态产生。三者在 Two-Bank Sparse MLA 中汇合，再进入本轮后续计算。

公开说明和架构图给出了更具体的方案：第二轮复用第一轮选中的稀疏 KV，同时维护第二轮自己的局部滑窗 KV。图中标注 top-k 为 2048、局部窗口为 128 token。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 640px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大图片：第二轮读取第一轮稀疏信息与自身局部窗口"><img width="1100" height="650" src="../public/diagrams/loop-transformer/kv-two-bank.svg" alt="第二轮读取第一轮稀疏信息与自身局部窗口" loading="lazy" /></button></div>
  <figcaption><div align="center">第二轮读取第一轮稀疏信息与自身局部窗口</div></figcaption>
</figure>
</div>

两路中允许包含同一个 token 位置，因为它们来自不同轮次的表示。按位置去重会丢掉表示来源这一维信息。

原图还明确画出了在两路候选上进行一次联合 softmax。设两路 logits 分别为 $s_p$ 与 $s_w$，联合归一化为：

$$
Z=\sum_j e^{s_{p,j}}+\sum_k e^{s_{w,k}},
$$

$$
o=\frac{\sum_j e^{s_{p,j}}V_{p,j}+\sum_k e^{s_{w,k}}V_{w,k}}{Z}.
$$

两路候选使用共同的归一化分母；分块实现也需要合并归一化统计量。

这里最值得学习的系统思想是：对远处上下文复用已有表示，对近处信息保留本轮更新。减少 KV 成本来自模型结构和缓存语义的配合，并非“所有 Loop Transformer 天然只需一份 KV”。

#### 3.6.3 索引复用省掉什么

第二轮直接使用第一轮索引器选出的稀疏位置，省掉重复选索引的开销。但第二轮仍需要计算自己的查询、读取 KV 并完成注意力。复用检索结果不能解释成注意力免费，更不能解释成整轮没有成本。

#### 3.6.4 三项设计如何落到执行状态

门控、缓存与索引复用共同决定了执行时需要维护的状态：门控需要保留轮次身份，缓存需要区分表示来源，索引需要有明确的生产者与复用范围。

原文还报告了特定 30B 对照中的计算预算与输出长度观察。这些结果提供了研究线索，但不能与前文 106/78 的层调用比例直接比较：前者讨论训练方案和特定评测，后者只是一次前向的结构计数。本文的工程分析因此分别讨论模型质量、训练成本和服务成本，而不把其中任意一项代替另一项。

## 四、架构变化如何传到四类基础设施

沿第三节图里同一个 token 的第二轮看：它会再次调用那份共享权重，但要用更新后的隐状态，并同时读取第一轮的长程 KV 和本轮的局部 KV。这一次读写，决定了推理调度何时能推进，算子需要哪些缓存输入，训练为什么要把两次调用的梯度加回同一份参数，也决定后训练怎样重放当时真正执行的路径。下面按这一个 token 在不同环节遇到的问题展开。

<table align="center">
<thead><tr><th scope="col">架构变化</th><th scope="col">推理 / 算子</th><th scope="col">训练 / 后训练</th></tr></thead>
<tbody>
<tr><td>核心权重重复使用</td><td><strong>推理：</strong>表达轮次并复用已装载权重。<br /><strong>算子：</strong>同一算子重复执行，优化调度与中间读写。</td><td><strong>训练：</strong>多次调用贡献累加到共享参数。<br /><strong>后训练：</strong>导出及更新时保持共享权重映射。</td></tr>
<tr><td>各轮状态不同</td><td><strong>推理：</strong>保存隐状态和就绪前沿。<br /><strong>算子：</strong>正确选择输入、缓存来源与地址。</td><td><strong>训练：</strong>保存或重计算各轮激活。<br /><strong>后训练：</strong>重放时使用一致的执行配置。</td></tr>
<tr><td>KV 跨轮共享或分开存储</td><td><strong>推理：</strong>扩展缓存分配、有效性和回收。<br /><strong>算子：</strong>支持多 bank、滑窗及相关 mask。</td><td><strong>训练：</strong>前向与梯度遵循相同注意力语义。<br /><strong>后训练：</strong>更新权重后处理旧 KV 与隐状态。</td></tr>
<tr><td>固定或可变执行深度</td><td><strong>推理：</strong>固定循环，或支持退出与重组 batch。<br /><strong>算子：</strong>为支持的路径管理 Graph 和动态 metadata。</td><td><strong>训练：</strong>训练深度分布及停止目标与模型匹配。<br /><strong>后训练：</strong>对齐生成策略、logprob 与实际选中深度。</td></tr>
</tbody>
</table>

表把这些责任分开，方便查阅。接下来先看服务引擎：第二轮还没算完时，它能不能暂先照顾另一个请求？这要区分 GLM-5.4 的固定两轮，与确实支持逐 token 退出的其他循环模型。

## 五、推理框架：从完整 forward 到可管理的循环进度

### 5.1 让循环边界进入调度器

GLM-5.4 固定执行两轮，不能根据门控大小把请求提前踢出 batch。换成支持自适应退出的模型，调度器才会面对这样的场景：三个请求的当前 token 分别需要 1、2、4 轮。若把一个初始 batch 固定到最深轮，浅请求完成后，后面的轮次只剩少数请求，计算可能不足以填满设备。

暴露循环边界后，引擎可以在每轮结束时重新组批。上例中，A 需要一轮，B 需要两轮，C 需要四轮。前两轮跑完后，A、B 已退出。若此时新请求 D 的第一轮已经就绪，C 的第三轮和 D 的第一轮就可以进入同一个兼容批次。两个请求共用核心权重，但分别携带各自的轮次、token 位置和 KV 映射。

vllm-rlt 是以循环级执行为中心的独立推理引擎。它借鉴 vLLM 的工程设计，在开源循环模型上将深度进度纳入调度与状态管理。

它的公开架构将职责分为：

<table align="center">
<thead><tr><th scope="col">组件</th><th scope="col">职责与边界</th></tr></thead>
<tbody>
<tr><td>StageClient / StageWorker</td><td>调用侧通道、工作进程与服务循环。<br /><strong>边界：</strong>调用侧轮询不等于远程执行模型。</td></tr>
<tr><td>StageEngine</td><td>驱动调度、提交、收集与资源退役。<br /><strong>边界：</strong>提交成功不等于 GPU 完成。</td></tr>
<tr><td>Scheduler</td><td>选择操作、token 范围、深度和请求进度。<br /><strong>边界：</strong>不直接调用 ModelRunner。</td></tr>
<tr><td>Executor / Runner</td><td>提交计算、准备输入、事件和缓冲区。<br /><strong>边界：</strong>缓冲区需留到消费者结束。</td></tr>
<tr><td>KVCacheManager</td><td>页、映射、有效性与引用。<br /><strong>边界：</strong>有物理页不等于内容可读。</td></tr>
</tbody>
</table>

一个重要细节是：暴露循环边界，不意味着每轮必须做一次 GPU 到 CPU 同步。连续多轮仍可在一次提交中执行；是否拆开要取决于重组 batch 的收益与额外调度成本。

### 5.2 Prompt 分块后多了什么依赖

将 Prompt 分成 C0、C1、C2 三块，并执行三轮。用 $C_i^{(r)}$ 表示第 $i$ 块在第 $r$ 轮的计算。在一个简化的逐深度缓存模型中，该任务至少需要：

1. 本块上一轮的隐状态已经产生。
2. 本轮所需的更早位置 KV 已经就绪。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 690px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大图片：Prompt 分块与循环深度构成的波前依赖"><img width="1100" height="650" src="../public/diagrams/loop-transformer/wavefront.svg" alt="Prompt 分块与循环深度构成的波前依赖" loading="lazy" /></button></div>
  <figcaption><div align="center">Prompt 分块与循环深度构成的波前依赖</div></figcaption>
</figure>
</div>

上面的波前图展示了同一请求的计算依赖。C1 第一轮可以在 C0 第一轮完成后就绪；C0 第二轮也可能就绪。是否把它们放在同一批，仍取决于操作类型、预算和缓存布局。

vllm-rlt 的波前分块 Prefill 批处理（WCPB）按循环深度记录已就绪的前缀范围。一个批次只执行一种操作（PRELUDE 或 RECURRENT），但需要同一种操作的兼容非投机 Prefill 和 Decode 工作可以混在同一批。WCPB 不支持 SHARED KV 布局，因为这种布局的跨位置依赖顺序不同。

这也说明“支持 Loop 模型”“支持 WCPB”“支持任意 KV 共享方案”不是同一回事。GLM-5.4 的跨轮稀疏 KV 与局部滑窗，需要根据自身读取语义重新分析依赖，不能直接套用另一个模型的调度器。

### 5.3 按轮次管理缓存有效性

vllm-rlt 的 LAST_EXITED 为不同循环深度保留物理存储平面；token 提前退出后，会将最后已计算深度的内容补到跳过的平面，并维护有效性。SHARED 使用一个平面，不需要相同的补拷贝。这些布局展示了循环模型的另一组缓存选择，可与前文 GLM-5.4 的两路读取对照理解。

不管使用哪个布局，拿回刚才同一个 token 的下一轮来检查：看见页表里有地址，并不能证明所需的 KV 已写入，或者它所属的 stream 已经结束。下面把这条依赖拆成四个可核对的状态。

<table align="center">
<thead>
<tr>
<th>状态</th>
<th>能证明什么</th>
<th>尚不能证明什么</th>
</tr>
</thead>
<tbody>
<tr>
<td>已分配</td>
<td>存储容量及地址存在</td>
<td>相应位置已写好</td>
</tr>
<tr>
<td>已写入</td>
<td>对应位置内容已产生</td>
<td>其他 stream 已等待写入完成</td>
</tr>
<tr>
<td>可读取</td>
<td>正确位置、版本和依赖已满足</td>
<td>所有消费者已经结束</td>
</tr>
<tr>
<td>可回收</td>
<td>引用、传输与 GPU 消费均已结束</td>
<td>仅凭请求结束不能判断</td>
</tr>
</tbody>
</table>

例如一个请求取消了，但跨设备传输或另一个 stream 仍在读 KV，立刻复用页面就可能破坏别的计算。引用计数和逻辑完成标记也不能代替 GPU 事件依赖。

### 5.4 从模型适配到请求生命周期

对于只要求固定轮数的基线，可以先在一次完整 forward 内执行循环，并按模型要求维护 KV。需要循环级混批、细粒度退出或多阶段执行时，则要把边界向调度器暴露。

<table align="center">
<thead>
<tr>
<th>推理模块</th>
<th>需要扩展的内容</th>
<th>正确性条件</th>
</tr>
</thead>
<tbody>
<tr>
<td>Request State</td>
<td>token 范围、轮次、隐状态位置与停止策略</td>
<td>每次恢复都继续正确的状态</td>
</tr>
<tr>
<td>Scheduler</td>
<td>根据上一轮状态和本轮 KV 前沿判断任务就绪</td>
<td>同批工作使用兼容的操作与缓存语义</td>
</tr>
<tr>
<td>Batch Metadata</td>
<td>每行携带深度、位置、页表及缓存来源</td>
<td>同权重 batch 内不同深度也能读到各自的数据</td>
</tr>
<tr>
<td>Executor / Runner</td>
<td>分离提交、GPU 完成与结果回收，允许多轮连续执行</td>
<td>消费者结束前保留状态和缓冲区</td>
</tr>
<tr>
<td>Prefix Cache</td>
<td>在缓存身份中纳入必要的模型配置、深度语义和参数版本</td>
<td>查到相同文本时也要满足表示兼容性</td>
</tr>
<tr>
<td>抢占与取消</td>
<td>保存已完成前沿，处理未完成计算及传输引用</td>
<td>恢复不越过依赖，取消不提前复用页面</td>
</tr>
</tbody>
</table>

对 GLM-5.4，固定两轮与两路 Attention 是模型执行的基础；对支持深度决策的循环模型，退出判断还会影响下一批工作。适配可以分步开展：先复现模型数学和固定执行路径，再增加循环级资源调度。

### 5.5 PD 分离要传什么

传统 Prefill/Decode 分离已经需要明确 KV 的传输与接收完成。循环模型还可能需要隐藏状态、循环进度和布局元信息，具体取决于阶段切在哪里。

接收端不能因为“消息已收到”就执行：还要检查输入、KV、计算名额和事件都满足。vllm-rlt 文档记录的 PD 支持范围包含同机 CUDA 配置，具体模型与后端组合需按支持矩阵选择。

## 六、训练框架：共享参数、展开梯度与分布式执行

### 6.1 循环展开与共享参数的梯度

推理只需把第二轮算完并输出 token；训练还要把两次调用对共享权重的影响算回来。循环可沿深度展开成一张计算图，两处执行位置仍引用同一份参数。

设共享模块一共调用 $R$ 次，第 $r$ 次的输出为 $u_r=F_\theta(u_{r-1})$，损失为 $\mathcal L$。总梯度是各次调用对同一份参数的贡献之和：

$$
\frac{d\mathcal L}{d\theta}
=\sum_{r=1}^{R}
\bar u_r
\frac{\partial F_\theta(u_{r-1})}{\partial\theta}.
$$

这里的偏导只看本次调用对参数的直接依赖，把该次输入 $u_{r-1}$ 当作固定值。$\bar u_r$ 是反传到这次调用输出的梯度，已包含后续循环传回的影响；不能将每一轮当成互不依赖的独立 loss。共享参数的自动求导通常会累加这些贡献，但模型实现与参数导出必须保持共享关系，不能在训练或同步时意外变成多份独立权重。

训练代价也要拆开看：

- 参数及优化器状态主要取决于实际参数量；共享核心不按轮数复制这些状态。
- 激活来自展开后的执行路径，保存成本可能随轮数增加。
- Activation Checkpointing 可以用重计算换激活内存，代价是额外计算。
- 梯度路径变长，激活尺度与稳定性需要专门处理；GLM-5.4 的门控更新正与这一动机相关。

智谱采用的路径是在已完成预训练的基座上继续训练，使其适应循环结构。已有权重提供起点，新增的循环与门控则需要在训练中学会协同。

FSDP、Megatron 等训练栈中的通用梯度同步与参数分片仍可复用。模型适配主要涉及共享参数表示、循环展开、模型并行切分、激活重计算和权重导出。

### 6.2 训练框架具体需要怎样适配

训练前向需要显式表示前段、循环核心、状态更新和后段。循环核心应由同一份参数重复调用，每轮激活与门控则保留各自的计算身份。若通过复制模块来“展开模型”，需要确保复制的只是执行位置，参数仍被正确绑定。

<table align="center">
<thead>
<tr>
<th>适配位置</th>
<th>具体变化</th>
<th>原因</th>
</tr>
</thead>
<tbody>
<tr>
<td>模型定义与加载</td>
<td>保存物理层编号、循环范围、输入注入与门控配置</td>
<td>展开深度与实际参数集合不再一一对应</td>
</tr>
<tr>
<td>自动求导与优化器</td>
<td>累加各轮参数梯度；每个共享参数只有对应的优化器状态和一次更新</td>
<td>避免把循环调用误当成多份独立参数</td>
</tr>
<tr>
<td>Activation Checkpointing（激活重计算）</td>
<td>选择按层或按循环边界保存，重计算时恢复该轮状态与随机性</td>
<td>多轮前向扩大激活占用</td>
</tr>
<tr>
<td>数据与张量并行</td>
<td>复用相应分布式原语，核对共享参数的分片、汇总与装载映射</td>
<td>参数身份要在各 rank 上保持一致</td>
</tr>
<tr>
<td>流水线并行</td>
<td>明确循环核心放在哪个 stage，以及多次调用如何计入 stage 负载</td>
<td>按物理层均分可能低估循环 stage 的计算量</td>
</tr>
<tr>
<td>保存、恢复与导出</td>
<td>同时保留参数共享关系和循环配置</td>
<td>只保存权重数值不足以还原执行语义</td>
</tr>
</tbody>
</table>

以 GLM-5.4 图中的计算结构作负载示意：若三个流水线 stage 分别放 26 层前段、28 层核心和 24 层后段，中间 stage 每个 microbatch 会调用核心两次。物理层数量接近，并不意味着三个 stage 的执行时间接近。具体切分应按计算与通信成本衡量；这是一种分布式适配分析，并非其实际训练部署。

### 6.3 如何验证训练适配

先在小模型、固定轮数下对齐前向，再比较共享参数的完整梯度，最后比较同一个优化器步骤后的参数。这样能区分误差来自前向、梯度累加还是更新过程。激活重计算与多卡分片应在这个基础上加入，避免同时改变多个因素。

对于可变深度模型，还要固定本次采样到的训练深度及其停止规则。比较两次训练计算时，双方必须执行可比较的展开路径。

## 七、算子与后端：实现跨轮状态和缓存语义

### 7.1 哪些数学原语可以继续使用

回到第二轮的 Query：算子要做的 GEMM、RMSNorm、FFN 和激活没有凭空改变。新的地方是每次从哪里取状态、哪些缓存该读、哪些输出该写回。尤其是两路 KV 同时参与归一化时，后端就要保留两路 KV 各自的来源和可见性，不能只按 token 位置混在一起。

### 7.2 Attention 的接口和数据路径

对于 GLM-5.4 公开设计，Attention 后端至少需要理解稀疏候选、两路 KV、窗口更新以及联合 softmax。对于通用循环 Runtime，还要处理深度相关页表、有效位置、异步事件与退出后的状态。

CUDA Graph 同样要匹配稳定的地址和受支持的形状或 bucket。增加循环深度后，持久缓冲区、metadata 和 Graph replay 的生命周期必须一起检查。Graph、异步与投机路径需要分别验证形状、事件及状态生命周期。

融合优化的动机则很直接：重复循环会重复放大零碎 kernel 启动和中间张量读写开销。适合融合的逐元素更新或激活可以减少这部分成本，但是否有收益仍要通过具体工作负载测量。智谱也将核心算子融合列为降低循环开销的一项措施。

### 7.3 四类具体改动

<table align="center">
<thead>
<tr>
<th>算子或执行路径</th>
<th>需要怎样变化</th>
<th>关键检查</th>
</tr>
</thead>
<tbody>
<tr>
<td>Attention 读写</td>
<td>输入深度、页表、有效长度和缓存 bank；区分哪些轮次写入哪些位置</td>
<td>因果范围、轮次来源、滑窗边界和联合归一化一致</td>
</tr>
<tr>
<td>门控及状态更新</td>
<td>实现逐 token 门控，将候选变化写回对应残差状态</td>
<td>门控粒度、轮次身份与数值精度一致</td>
</tr>
<tr>
<td>融合与持久缓冲区</td>
<td>合并适合的逐元素操作，复用中间存储，减少反复读写</td>
<td>复用前上一位消费者已经结束</td>
</tr>
<tr>
<td>Graph 与后端实现</td>
<td>按受支持的形状和执行路径建立 Graph，向不同后端传递同一套语义</td>
<td>页表、动态输入、事件与量化 scale 正确</td>
</tr>
</tbody>
</table>

以两路 Attention 为例，可以分别在两个 bank 上计算局部 Softmax 统计量，再合并结果。设第 $i$ 路的最大值、相对该最大值的指数和、未归一化的 Value 加权和分别为 $m_i$、$l_i$、$o_i$。取 $m=\max(m_1,m_2)$，则：

$$
\begin{aligned}
l&=e^{m_1-m}l_1+e^{m_2-m}l_2,\\
o&=\frac{e^{m_1-m}o_1+e^{m_2-m}o_2}{l}.
\end{aligned}
$$

这里 $o_1,o_2$ 是各自相对局部最大值累积的未归一化 Value 和。空 bank 的贡献应置零，避免计算负无穷减负无穷；全部候选均被掩码时的输出需要按模型约定处理。这个合并公式给出一种满足联合归一化的计算方式；可以据此设计分块 kernel，并与直接拼接候选的参考实现对拍。

对于量化 KV，读取时还需选取正确 bank 与位置的 scale。对多 stream 执行，KV 写入、状态更新与后续 Attention 之间需要明确事件依赖。循环次数越多，错误的复用或缺失依赖越容易跨轮传播。

### 7.4 优化前后的验证顺序

先验证同一输入下 Attention 输出与门控结果，再覆盖页边界、窗口边界、不同循环深度及混合请求。数值对齐后，才比较 kernel 时间、HBM 流量、单请求时延和高并发吞吐；kernel 数量减少本身不足以说明服务变快。

## 八、RL 后训练框架：对齐采样、概率与参数版本

当第二轮产出的 token 成为一次 RL 采样，训练侧收到的不只是文字。它还要知道生成这个 token 时用了哪个权重版本、执行到哪一轮，以及概率究竟由什么路径计算；否则，用来更新的训练分数可能和当初的生成策略对不上。

一个典型闭环是：

Trainer 更新参数 → 发布一个完整权重版本 → Rollout 生成 token 与概率 → 计算奖励和优势 → Trainer 重放并更新。

循环模型在这个闭环里增加了深度、退出策略和内部状态。仅返回最终文本的 HTTP 接口，通常不足以完成严格的训练对齐。

### 8.1 概率必须对应实际生成的 token 与策略

训练侧至少要拿到输入输出 token ID、selected-token logprob、有效采样配置、终止原因及请求身份。还要区分未经采样变换的模型分布与 temperature、top-k 等操作后的采样分布。

若启用自适应退出，循环深度和退出策略也会影响输出分布。训练重放不能无声地换成另一种深度配置，再把得到的 logprob 当成同一策略的概率。

### 8.2 权重更新不能只做到“张量已经拷贝”

设本次 rollout 使用版本 v，训练得到版本 v+1。一次请求不能前几轮用旧权重、后几轮用新权重，却仍被标成同一版本。

工程上需要明确更新边界：何时停止接纳或暂停请求，何时发布完整版本，哪些状态失效，失败后如何恢复。Prefix KV 与循环隐状态由旧权重计算得到，一般不能直接在新版本下复用，除非有明确的兼容依据。

共享核心还要求正确的权重映射：模型导出时“多个展开位置引用一个参数”的关系，不能在训练与推理之间丢掉。

### 8.3 接入训练框架，需要补齐哪些能力

沿这份样本回到 Trainer，接入循环推理引擎时可以先核对返回的 token、概率和请求状态，再核对训练模型怎样表达共享权重，以及更新后的权重怎样原样导回推理侧。闭环正确以后，才适合验证提前退出等性能优化。

<table align="center">
<thead>
<tr>
<th>工作范围</th>
<th>需要解决的问题</th>
<th>验证方式</th>
</tr>
</thead>
<tbody>
<tr>
<td>Rollout 输出与请求控制</td>
<td>token 与概率对齐；并发、取消和暂停时结果及资源归属明确</td>
<td>比较输出 token、对应分数、终止原因及清理后的请求状态</td>
</tr>
<tr>
<td>完整权重发布</td>
<td>保持循环参数共享，原子地切换策略版本，处理旧缓存与失败恢复</td>
<td>更新前后分别生成，检查版本、状态失效及失败路径</td>
</tr>
<tr>
<td>训练框架适配</td>
<td>在 verl/FSDP、vime 等训练栈中表达循环前向与共享参数，完成权重转换</td>
<td>参考前向与梯度对拍、多轮训练、保存与恢复</td>
</tr>
<tr>
<td>训练驱动的推理优化</td>
<td>学习退出预测或浅层 draft，在质量约束下减少实际执行成本</td>
<td>同时报告质量、执行深度、接受长度、延迟及显存</td>
</tr>
</tbody>
</table>

接入具体训练栈时，可以依次检查这些能力，复用引擎已有接口，再补足目标模型需要的适配。

例如，权重同步接口即使能完成一次更新，也还需要验证连续训练迭代中的状态生命周期；框架能加载模型，也不代表共享参数的梯度和导出语义已正确。对于已有的提前退出、CUDA Graph、异步和投机路径，还应逐项检查训练接入后的兼容性。

### 8.4 N+2 与浅层 draft 分别在学什么

N+2 退出预测是在第 N 轮利用已可得信息，预测能否在 N+2 轮退出；执行仍需到 N+2，并使用该轮状态输出。它不表示在 N 轮立刻停止。评估要同时报告选中的退出深度和设备实际执行深度，否则预执行浪费会被隐藏。

浅层 draft 则尝试用较少循环提出候选，再由目标路径验证。有效收益取决于接受长度、可复用状态、验证成本与回滚开销。它还需要目标概率与接受规则的正确实现，不能把“浅层输出很像深层输出”当成分布正确性的证明。

退出预测与浅层 draft 都将训练目标延伸到了执行成本：在保持任务质量的条件下，学习更有效的计算分配。

## 九、从模型结构到系统实现

Loop Transformer 带来的系统机会可以分成三层。第一层是把模型执行正确：参数共享、门控、KV 读取和状态更新必须忠实于具体模型。第二层是把可调度的边界暴露出来：请求、token、深度、前沿与缓冲区都要有明确语义。第三层才是用退出、投机、融合和训练优化提升效率。

每层都应有自己的证据：

<table align="center">
<thead>
<tr>
<th>问题</th>
<th>最小证据</th>
</tr>
</thead>
<tbody>
<tr>
<td>模型数学是否一致</td>
<td>固定输入和深度下，与参考实现对拍</td>
</tr>
<tr>
<td>KV 语义是否正确</td>
<td>跨 chunk、深度、退出和回收路径的验证</td>
</tr>
<tr>
<td>训练接入是否成立</td>
<td>logprob 对齐、梯度、同步后生成与恢复</td>
</tr>
<tr>
<td>异步优化是否有效</td>
<td>GPU 事件与缓冲区生命周期正确，再看性能</td>
</tr>
<tr>
<td>是否更省成本</td>
<td>同硬件、同负载和质量约束下的延迟、吞吐及显存</td>
</tr>
</tbody>
</table>

回到开头的问题：Loop 的关键并不只是让权重再用一次。GLM-5.4 的公开设计展示了如何在重复计算时控制状态尺度、复用长程信息并减少重复索引；vllm-rlt 展示了另一组开源模型上，如何将循环深度纳入调度和资源管理。将两者分清，再分析它们共同暴露的系统问题，才有可能从模型结构走到可验证的工程改进。

## 参考资料

1. [智谱：GLM-5.4：瞄向泛Coding，首个Loop Transformer带来的惊喜](https://zhuanlan.zhihu.com/p/2108260136485646580)；[原架构图](https://pic4.zhimg.com/v2-65ab809e7beafcc214ac582adbf3d45b_1440w.jpg)。
2. [vllm-rlt README](https://github.com/InferMatrixLab/vllm-rlt/blob/main/README.md)：模型支持和验证边界。
3. [Stage / Loop 执行架构](https://github.com/InferMatrixLab/vllm-rlt/blob/main/docs/unified_execution.md)：组件职责与提交生命周期。
4. [WCPB](https://github.com/InferMatrixLab/vllm-rlt/blob/main/docs/split-prefill-wavefront.md)：分块、深度前沿和缓存布局约束。
5. [KV Cache walkthrough](https://github.com/InferMatrixLab/vllm-rlt/blob/main/docs/kv_cache_walkthrough.md)：容量、有效性、退出补齐与回收。

6. [OpenAI：GPT‑6 Astra 发布说明](https://openai.com/index/gpt-6-astra/)：模型与 ChatGPT 的产品关系。
7. [The Information：OpenAI Technique in ‘Astra’ Model Sparks Security Concerns](https://www.theinformation.com/articles/secret-technique-behind-openais-astra-model-sparks-security-concerns)：Astra 循环架构的媒体报道，非官方架构披露。

进一步阅读实现，可以沿 Scheduler 的工作选择、Executor 的计算提交、ModelRunner 的执行与 KVCacheManager 的缓存管理追踪完整路径。
