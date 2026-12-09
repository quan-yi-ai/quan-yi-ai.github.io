---
title: "从 GLM-5.4 看 Loop Transformer：模型架构与训练推理系统的变化"
description: "为什么 78 层要算 106 次，以及第二轮怎样复用第一轮的 KV 和索引。"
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
</div>

<div id="一、glm-5-4-发布-为什么重新关注循环计算" aria-hidden="true"></div>

## 一、78 层为什么要算 106 次？

GLM-5.4 发布时，智谱把 Loop Transformer 用到了旗舰模型上。最直观的变化是：它的语言主干有 78 个不同的 Transformer 层。前 26 层和后 24 层各跑一次，只有中间第 27–54 层整段跑两遍：**26 + 28 × 2 + 24 = 106 次层计算**。

中间 28 层用同一套权重连续跑两遍，第二遍接着处理第一遍的结果。

<div id="二、loop-transformer-用共享权重扩展计算深度" aria-hidden="true"></div>
<div id="_2-1-参数量、执行深度与生成长度" aria-hidden="true"></div>
<div id="_2-3-从模型循环到系统状态" aria-hidden="true"></div>

## 二、同一组权重，为什么第二遍算出不同的结果？

**Loop Transformer 的核心是让一组层跑多轮，轮与轮之间复用权重，但每轮都在更新隐藏状态。** 这样不必为每轮增加一套参数，就能增加一个 token 经历的计算深度；它不是为了减少单次前向的算量。

把前 26 层的输出记作 $x_0$，中间 28 层记作 $F_\theta$。第一遍用 $x_0$ 算出候选状态 $h_1$，门控写回一部分更新得到 $x_1$；第二遍再用同一个 $F_\theta$ 处理 $x_1$。权重不变，输入变了，所以得到的新隐藏状态、Query 和本轮 KV 也可以不同。

每轮门控的作用是控制写入幅度。以第 $i$ 轮为例，$h_i$ 是本轮候选状态，门值 $\beta_i$ 决定往候选状态靠近多少：

$$
x_i = x_{i-1} + \beta_i(h_i-x_{i-1}).
$$

智谱观察到，第一轮通常更保守，第二轮写入更多更新。门值小也不是跳过计算：GLM-5.4 的中间层仍固定跑两遍。

<div id="三、glm-5-4-架构-沿官方原图理解两轮计算" aria-hidden="true"></div>
<div id="_3-1-从左下角出发-读懂两个方向的数据流" aria-hidden="true"></div>
<div id="_3-2-state-与-cache-同一张图里的两类复用" aria-hidden="true"></div>
<div id="_3-3-图里的-indexer-为什么不是每层都有" aria-hidden="true"></div>
<div id="_3-4-共享参数后-有效深度增加了多少" aria-hidden="true"></div>
<div id="_3-5-门控更新-稳定新增的循环计算" aria-hidden="true"></div>
<div id="_3-6-kv-与稀疏索引-控制第二轮的额外成本" aria-hidden="true"></div>
<div id="_3-6-1-一个容量模型" aria-hidden="true"></div>
<div id="_3-6-2-two-bank-sparse-mla-两路-kv-的联合读取" aria-hidden="true"></div>
<div id="_3-6-3-索引复用省掉什么" aria-hidden="true"></div>
<div id="_3-6-4-三项设计如何落到执行状态" aria-hidden="true"></div>

## 三、看官方总图：第二轮从哪儿取数据？

<div id="glm54-official-architecture" class="asb-figure-wrap" align="center">
<figure class="asb-figure asb-figure--source" style="--asb-figure-width: 820px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：智谱 GLM-5.4 Loop Transformer 官方完整架构图"><img width="1280" height="960" src="../public/images/figures/glm-5-4-official-architecture.png" alt="GLM-5.4 完整架构：前 26 层、中间 28 层共享权重运行两轮、后 24 层，以及分轮门控、稀疏索引和双路缓存" loading="lazy" /></button></div>
  <figcaption><div align="center">GLM-5.4 官方架构总图。黑线传隐藏状态，绿线传可复用的缓存和索引。图源：<a href="https://docs.z.ai/guides/llm/glm-5.4#the-loop-architecture">智谱官方开发文档</a>。</div></figcaption>
</figure>
</div>

**先沿黑线走。** 从左下角输入到前 26 层，经过左上第一轮和门控得到 `x₁`。黑线把 `x₁` 送到右下，第二轮沿同一组 28 层再算一次，然后由右上后 24 层接到 LM Head。

**两轮还是串行跑的。** 图右下的「两路」不是两轮同时算，而是第二轮做一次 Attention 时，同一个 Query 有两个 KV 来源：

- **Pass 1 Prefix（KV Latent + Top-k）**：KV Latent 是第一轮留下的压缩 KV 表示；Top-k 是第一轮的索引器选出的位置编号。图里 $k=2{,}048$，表示最多选 2,048 个位置。第二轮按这些编号读第一轮的 KV，不再重新选一遍。
- **Pass 2 SWA KV（128-token window）**：这是第二轮自己算出的近期 KV。滑窗注意力（SWA）按距离取当前 Query 可见的最近最多 128 个位置，不按得分排，所以 **128 是窗口长度，不是 Top-k**。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 640px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大图片：第二轮读取第一轮稀疏信息与自身局部窗口"><img width="1100" height="650" src="../public/diagrams/loop-transformer/kv-two-bank.svg" alt="第二轮读取第一轮稀疏信息与自身局部窗口" loading="lazy" /></button></div>
  <figcaption><div align="center">第二轮读取第一轮稀疏信息与自身局部窗口</div></figcaption>
</figure>
</div>

第二轮用自己的 Query 给这两组候选一起打分，再对**所有分数做一次 Softmax**。这不是把两轮各自的结果拿来归一化，而是让两个 KV 来源在第二轮的同一次 Attention 里共享同一个分母。同一个位置也可以在两组里各出现一次，因为它们是两轮各自算出的表示。举个小例子：如果分数都相同，第一组有两个值 2，第二组有一个值 8，一起归一化得到 (2 + 2 + 8) ÷ 3 = 4；分别归一化再平均会得到 5。

省下的是第二轮的整份长上下文缓存和重复索引检索。**第二轮的 Query、Attention 和局部 KV 仍要计算。** 这是 GLM-5.4 设计好的读取规则，不是框架看到权重共享就能自行复用。

<div id="四、架构变化如何传到四类基础设施" aria-hidden="true"></div>
<div id="六、训练框架-共享参数、展开梯度与分布式执行" aria-hidden="true"></div>
<div id="_6-1-循环展开与共享参数的梯度" aria-hidden="true"></div>
<div id="_6-2-训练框架具体需要怎样适配" aria-hidden="true"></div>
<div id="_6-3-如何验证训练适配" aria-hidden="true"></div>
<div id="七、算子与后端-实现跨轮状态和缓存语义" aria-hidden="true"></div>
<div id="_7-1-哪些数学原语可以继续使用" aria-hidden="true"></div>
<div id="_7-2-attention-的接口和数据路径" aria-hidden="true"></div>
<div id="_7-3-四类具体改动" aria-hidden="true"></div>
<div id="_7-4-优化前后的验证顺序" aria-hidden="true"></div>
<div id="八、rl-后训练框架-对齐采样、概率与参数版本" aria-hidden="true"></div>
<div id="_8-1-概率必须对应实际生成的-token-与策略" aria-hidden="true"></div>
<div id="_8-2-权重更新不能只做到-张量已经拷贝" aria-hidden="true"></div>
<div id="_8-3-接入训练框架-需要补齐哪些能力" aria-hidden="true"></div>
<div id="_8-4-n-2-与浅层-draft-分别在学什么" aria-hidden="true"></div>
<div id="九、从模型结构到系统实现" aria-hidden="true"></div>

## 四、训练、推理、算子可能要改哪里？

这不是训练框架里加一个循环就完了。把这套模型接到现有系统时，三个地方各有一个具体问题：

- **训练**：参数只能有一份；反向传播时，两轮对同一参数的梯度要累加。模型切分、保存和恢复也要保住这个共享关系。
- **推理**：KV Cache 要区分第一轮的长程表示和第二轮的局部窗口。若把 Prompt 分块调度，还要跟踪每个块走到第几轮、需要的历史是否已经就绪。
- **算子**：Attention 要能读两路 KV。两路可分别分块算，但最终要合并 Softmax 统计量，不能各做一遍归一化再平均。

<div id="五、推理框架-从完整-forward-到可管理的循环进度" aria-hidden="true"></div>
<div id="_5-1-让循环边界进入调度器" aria-hidden="true"></div>
<div id="_5-2-prompt-分块后多了什么依赖" aria-hidden="true"></div>
<div id="_5-3-按轮次管理缓存有效性" aria-hidden="true"></div>
<div id="_5-4-从模型适配到请求生命周期" aria-hidden="true"></div>
<div id="_5-5-pd-分离要传什么" aria-hidden="true"></div>

## 五、推理框架：vLLM-RLT 如何调度循环计算

vLLM-RLT 是面向循环语言模型的推理引擎。它的重点不是把输入切块，而是**把一轮循环当作可单独调度的工作**。例如请求 A 等跑第二轮，请求 B 等跑第一轮；如果都就绪，而且下一步都要跑同一组共享层，就可以把它们放进同一批。这叫按循环深度做连续批处理（Continuous Depth Batching，CDB）。

有两项设计直接为循环模型服务：

- **状态要能留到下一轮。** 一轮算完先留住隐藏状态，让调度器能暂停这个请求，再从下一轮接着跑。
- **KV 要知道是哪一轮的。** 以项目支持的 Ouro 为例，有些 token 可以提早结束循环；如果后面的 token 还要跑更深，就需要明确怎样读取前面 token 的 KV。项目支持用该 token 最后实际算出来的 KV 补到更深的位置。固定跑两轮的 GLM-5.4 没有这个提前退出的问题，但有自己规定的跨轮 KV 读取方式。

<strong>WCPB（Wavefront Chunked Prefill Batching，波前分块 Prefill 组批）</strong>是轮级调度在 Prefill 阶段的一个用法。Prefill 就是处理输入、建立 KV Cache。普通模型也能把长输入切成 C0、C1、C2；循环模型多了一层依赖：算 C1 的第二轮，既要等 C1 的第一轮状态，也要等这轮需要的 C0 历史 KV。调度器逐块、逐轮看哪些工作已经就绪，再给就绪且操作兼容的块组批。图中的就绪范围一格格往前推进，这就是「波前」。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 690px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大图片：Prompt 分块与循环深度构成的波前依赖"><img width="1100" height="650" src="../public/diagrams/loop-transformer/wavefront.svg" alt="Prompt 分块与循环深度构成的波前依赖" loading="lazy" /></button></div>
  <figcaption><div align="center">Prompt 分块与循环深度构成的波前依赖</div></figcaption>
</figure>
</div>

图中画的是通用的三轮分块例子。GLM-5.4 和 Ouro 等模型属于同一类：同一组层会在单个 token 的前向里反复执行。但 GLM-5.4 固定跑两轮，第二轮读第一轮的稀疏 KV 加自己的局部窗口；Ouro 可以提前退出。GLM-5.4 没列在项目公开的支持模型中，不能把这张图当作它的部署路径，也不能假定它的缓存能直接套用。
