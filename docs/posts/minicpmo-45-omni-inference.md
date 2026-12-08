---
title: MiniCPM-o 4.5：多模态语音推理的三阶段架构与性能边界
description: 从 vLLM、vLLM-Omni、vLLM-Ascend 的框架分工出发，解析 MiniCPM-o 4.5 Thinker、Talker、Code2Wav 及流式音频推理的调度和性能瓶颈。
sidebar: false
aside: right
outline: [2, 2]
pageClass: asb-reading
editLink: false
lastUpdated: false
tags: [inference, model-architecture]
---

<div class="asb-story-header">
  <div class="asb-story-breadcrumb"><a href="./index.md">← 返回文章列表</a></div>
  <h1 id="minicpmo-architecture" tabindex="-1">MiniCPM-o 4.5：多模态语音推理的三阶段架构与性能边界</h1>
  <p class="asb-story-subtitle"><strong>从模型分阶段执行到 NPU 后端和流式数据交付</strong></p>
  <p class="asb-story-deck">多模态语音生成不再是一次 LLM Decode。理解 vLLM-Omni 的 Thinker、Talker 与 Code2Wav，需要同时看模型语义、不同 Stage 的执行方式、跨 Stage 数据路由，以及 Ascend NPU 的硬件适配边界。</p>
</div>

同一条语音请求中，语言模型负责理解输入并生成中间表示，语音模块据此产生音频编码，最后由解码模块还原波形。首段声音什么时候能播出，取决于中间表示和音频编码何时可以交给下游。先看 MiniCPM-o 4.5 怎样组织多模态输入和语音输出，再看 vLLM-Omni 如何部署这条管线。

下文对照 [vLLM-Omni](https://github.com/vllm-project/vllm-omni) 的公开代码，区分模型内部结构与服务阶段，并用首段音频延迟和完整响应耗时定位瓶颈。


## Omni-Flow：在同一时间轴上看、听和说

MiniCPM-o 4.5 的模型设计以 Omni-Flow 将音视频输入、语言表示和语音输出放在共享时间轴上。多模态 Encoder 持续处理输入，语言主干结合视听表示和历史状态产生文本及控制信息，再由交错式语音解码与流式 Flow Matching Decoder 恢复音频。这一模型层面的全双工结构，需要与下文的服务阶段拆分分别理解。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 680px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：MiniCPM-o 4.5 Omni-Flow 官方全模态流式架构"><img width="680" height="495" src="../public/images/figures/minicpmo-45-omni-inference-01.png" alt="MiniCPM-o 4.5 Omni-Flow 官方全模态流式架构" loading="lazy" /></button></div>
  <figcaption><div align="center">Omni-Flow 的编码器、全双工语言主干、交错语音解码与流式波形恢复。来源：<a href="https://openbmb.cn/en/model/minicpm-o-4-5">OpenBMB / MiniCPM-o 4.5</a>。</div></figcaption>
</figure>
</div>

TDM（时分复用）把并行到达的音频、视频等输入按时间分组，组织成语言主干可以处理的序列。官方说明中的 1 Hz 指主动交互判断的频率。视频和音频的输入切片，以及波形输出分片，各自有单独的时间粒度。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 680px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：MiniCPM-o TDM 输入主动发言判断和流式输出"><img width="680" height="425" src="../public/diagrams/minicpm-tdm.svg" alt="MiniCPM-o TDM 输入主动发言判断和流式输出" loading="lazy" /></button></div>
  <figcaption><div align="center">共享时间轴允许模型一边说话一边继续接收输入。依据 <a href="https://openbmb.cn/en/model/minicpm-o-4-5">官方模型说明</a>。</div></figcaption>
</figure>
</div>

<span id="二、thinker-→-talker-→-code2wav-一次语音输出的真实阶段" aria-hidden="true"></span>

## 一、Thinker → Talker → Code2Wav：一次语音输出的真实阶段

根据公开的 [MiniCPM-o 4.5 Pipeline 定义](https://github.com/vllm-project/vllm-omni/blob/main/vllm_omni/model_executor/models/minicpmo_4_5/pipeline.py)，完整语音输出的三阶段结构可以概括为（只返回文本的 Thinker-only 配置不在此列）：

1. <strong>Thinker（Stage 0）</strong>：处理多模态输入和语言生成，产出文本相关表示、隐藏状态或下游条件。
2. <strong>Talker（Stage 1）</strong>：根据来自 Thinker 的条件自回归地产生 Codec Token 或 Codec Chunk。
3. <strong>Code2Wav（Stage 2）</strong>：将音频 Codec 表示转换为最终波形。在该部署中，先由 CFM 相关解码器恢复声学特征，再由声码器生成波形。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure asb-figure--cover" style="--asb-figure-width: 740px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大 MiniCPM-o 4.5 三阶段流程"><img width="740" height="463" src="../public/diagrams/minicpm-three-stage.svg" alt="MiniCPM-o 4.5 Thinker Talker Code2Wav 三阶段推理图" loading="lazy" /></button></div>
  <figcaption><div align="center">语言理解与文本生成、音频 Token 生成、波形恢复是不同的计算阶段。</div></figcaption>
</figure>
</div>

### 需要强调的版本差异

在一些较早的 vLLM-Omni 版本中，可以看到 <strong>Thinker → Talker+Token2Wav</strong> 的两阶段实现；而更新的公开 Pipeline 文档明确描述 <strong>Thinker → Talker → Code2Wav</strong> 三阶段拆分。阅读源码和做性能对比时，必须记录 Commit / Release 版本，不能将两个架构的结果直接混合比较。

源码和公开 Recipe 可参见 [当前三阶段配置](https://github.com/vllm-project/vllm-omni/blob/main/recipes/OpenBMB/MiniCPM-o-4_5.md)。

<span id="一、三个代码库在解决不同问题" aria-hidden="true"></span>

## 二、三个代码库在解决不同问题

现在假设 Talker 已经生成了这条请求的第一段 Codec Chunk，下一步是把它交给 Code2Wav。跨阶段交接属于 vLLM-Omni；阶段内什么时候执行请求会用到 vLLM 的运行时抽象；真正落到 NPU 执行，又需要 vLLM-Ascend 提供设备适配。同一段数据经过三层，每层要解决的问题不同。

<table align="center">
<thead>
<tr>
<th>组件</th>
<th>主要职责</th>
<th>不应归因给它的能力</th>
</tr>
</thead>
<tbody>
<tr>
<td>vLLM</td>
<td>基础推理引擎、请求调度与部分执行抽象</td>
<td>不代表所有多模态 Stage 的业务语义都由 vLLM Core 处理</td>
</tr>
<tr>
<td>vLLM-Omni</td>
<td>多 Stage Pipeline、Stage 配置、跨阶段数据流与多模态模型适配</td>
<td>不直接替代设备底层算子实现</td>
</tr>
<tr>
<td>vLLM-Ascend</td>
<td>Ascend NPU 硬件平台、后端算子与执行环境适配</td>
<td>不自动定义 MiniCPM-o 的音频生成算法</td>
</tr>
</tbody>
</table>

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure asb-figure--cover" style="--asb-figure-width: 620px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大多模态推理软件栈"><img width="620" height="378" src="../public/diagrams/minicpm-stack.svg" alt="vLLM、vLLM-Omni 与 vLLM-Ascend 的功能边界" /></button></div>
  <figcaption><div align="center">模型 Pipeline、通用推理运行时与硬件后端是三个需要分别分析的层次。</div></figcaption>
</figure>
</div>

在实际实现中，Stage 之间可以通过明确的 Schema 交付 Tensor、Token 或其他元数据；具体哪些对象会被物化、如何放置到 Shared Memory、何时同步，受执行后端和部署配置影响。

## 三、Scheduler、Executor、Worker、Model Runner 各自负责什么？

Chunk 到达 Code2Wav 后，也不会立刻自己在设备上执行。Scheduler 先确定这一轮是否处理它；Executor 把计划交给对应 Worker，Worker 再通过 Model Runner 准备输入和执行模型。沿这一轮看，各角色的分工是：

- <strong>Scheduler</strong>：管理一个阶段内部或框架层面的请求推进，决定哪些请求在当前计算批次中执行。
- <strong>Executor</strong>：将需要运行的模型计算分派给对应 Worker，协调执行资源。
- <strong>Worker</strong>：表示特定设备与分布式环境上的执行实例，管理与设备相关的上下文。
- <strong>Model Runner</strong>：准备模型输入，执行 Forward / Decode，并处理与计算图、设备 Kernel、缓存有关的逻辑。

这些名字是<strong>运行时角色</strong>，不是模型的固定三阶段。Thinker、Talker 和 Code2Wav 可能各有不同的计算与状态需求，因此“有三个 Stage”不等于“有三个 GPU”或“有三套完全相同的 Scheduler”。

### 为什么跨 Stage 路由不能只是直接传 Tensor？

一个请求对应的 Talker Codec Chunk 必须送到<strong>同一个请求关联的</strong> Code2Wav 状态中。流式音频还需要处理边界 Chunk、参考声音条件和请求完成时的缓存清理。如果跨阶段只按执行完成顺序拼接数据，就可能在并发场景破坏请求对应关系。

当前公开实现描述了 Talker → Code2Wav 的按请求路由 Chunk 路径；部署配置和 Connector 选择决定具体的内存交付机制。

## 四、语音推理的延迟来自哪里？

音频生成很容易被一项指标误导：<strong>首个音频 Chunk 延迟</strong>和<strong>完整波形生成总耗时</strong>不是一回事。

若只看服务端生成完整音频，并暂时忽略排队、网络和阶段重叠，可以把串行耗时近似写成：

$$
\begin{aligned}
T_{\text{serial}} &\approx T_{\text{preprocess}}+T_{\text{thinker}} \\
&\quad +T_{\text{talker}}+T_{\text{code2wav}} \\
&\quad +T_{\text{handoff}}.
\end{aligned}
$$

这里的 $T_{\text{handoff}}$ 只记阶段间的数据交付开销，已计入某一阶段的时间不要再加一次。这是便于定位开销的<strong>串行概念模型</strong>，不代表完整服务耗时的上界。如果 Talker 可以持续输出 Codec Chunk，Code2Wav 又能在下一个 Chunk 到达前处理上一块，两个阶段可以流水化重叠；完整请求的 Critical Path 不再等于各阶段耗时的简单加和。

### Talker：Token 依赖与采样效率

Talker 如果以自回归方式产生 Codec Token，其生成步数、一次 Forward 覆盖的 Codec 帧数、KV Cache 和调度 Batch 形状都会影响延迟。不能简单将“音频 10 秒”直接等同于固定的 Token 个数，除非已知该版本的采样率、Codec 帧率和具体配置。

### Code2Wav：与普通 LLM 不同的计算负载

这个 Code2Wav 路径里，CFM（Conditional Flow Matching）负责连续生成，DiT 是其中估计速度场的网络，声码器把声学特征变成波形。它们并不是三种互斥的波形生成方案。运行时要分别看 CFM 积分步数、每步算子提交开销，以及声码器和数据搬运；不能用 Talker 的 token 解码速度解释这一阶段。

对 NPU 场景，是否捕获 NPUGraph、Graph Key 是否按 Shape 区分，以及哪些预处理需要保持 Eager，均属于独立的性能与正确性问题。公开 Recipe 中，Stage 2 只捕获确定性的 CFM DiT 估计器，并按具体形状缓存图；声码器里的随机相位生成与请求状态维护仍在 eager 路径。不能因该阶段使用图，就把整个 Stage 2 或整条流水线都当成已捕获。

## 五、如何评估优化是否真的有效？

建议为一条请求记录以下事件：接收并完成预处理、Thinker 首 Token/结束、Talker 首 Codec/结束、Code2Wav 首 Waveform Chunk/结束、完整响应完成。

<table align="center">
<thead>
<tr>
<th>测量指标</th>
<th>能回答的问题</th>
</tr>
</thead>
<tbody>
<tr>
<td>First Text Token Latency</td>
<td>Thinker 何时开始产生有效输出？</td>
</tr>
<tr>
<td>First Audio Chunk Latency</td>
<td>客户端何时收到首个可解码的音频分片？若测实际出声，另记播放器首次播放时刻。</td>
</tr>
<tr>
<td>End-to-End Response Latency</td>
<td>整条请求何时结束？</td>
</tr>
<tr>
<td>Stage p50/p95</td>
<td>各阶段的延迟分布如何？定位尾延迟原因时，要回看同一请求的时间线。</td>
</tr>
<tr>
<td>Codec Chunk Size / Queue Wait</td>
<td>跨阶段传输与背压是否限制吞吐？</td>
</tr>
<tr>
<td>NPU / GPU Memory Peak</td>
<td>多 Stage 共置是否产生显存竞争？</td>
</tr>
<tr>
<td>Throughput at Concurrency N</td>
<td>资源利用率与 Batch 效率如何变化？</td>
</tr>
</tbody>
</table>

优化应先定位瓶颈：例如调小 Talker 的 Chunk Size 可能改善首音频延迟，却也可能增加调度/Connector 调用次数；Stage2 减少 Kernel Launch 开销可能改善波形生成，但无法解决 Stage0 很慢的请求。

## 六、Ascend NPU 平台需要单独验证的边界

前面提到，Code2Wav 在公开 Recipe 中只捕获部分 CFM 计算。到了 Ascend，验证应从这条具体路径开始，而不是假定换个设备就能得到同样的图捕获和交接效果。在 Ascend 上运行多 Stage 管线时，至少要明确设备支持、NPU Attention Backend、Torch NPU 算子兼容、模型分片与 Graph 执行模式。CPU → NPU 的输入搬运、Stage 间共享内存、异步事件同步和混合精度也可能导致与 CUDA 不同的性能表现。

特别是 <strong>NPUGraph 的 Capture / Replay 地址与形状要求</strong>，不能只把 CUDA 上的执行路径逐字迁移为 NPU 行为。每个 Stage 可以有不同的可捕获范围；当 Python 请求状态、随机过程或动态 Buffer 生命周期不满足要求时，相应部分需要保留 Eager 执行。

## 七、总结：将模型结构与部署配置分离

MiniCPM-o 4.5 不是一条普通 LLM 的连续 Decode：Thinker、Talker 与 Code2Wav 有不同的输入、输出、状态和性能瓶颈。真正的系统设计必须同时明确<strong>模型阶段边界</strong>、<strong>运行时 Worker/Executor 边界</strong>以及<strong>硬件平台边界</strong>。

无论使用单 GPU 共置还是多 GPU 分离，都应该保持跨阶段的请求关联、正确的缓冲区与同步语义，并分别测量首音频延迟与完整请求吞吐。

## 参考资料

[vLLM-Omni 官方仓库](https://github.com/vllm-project/vllm-omni) · [MiniCPM-o 4.5 Pipeline](https://github.com/vllm-project/vllm-omni/blob/main/vllm_omni/model_executor/models/minicpmo_4_5/pipeline.py) · [MiniCPM-o 4.5 部署 Recipe](https://github.com/vllm-project/vllm-omni/blob/main/recipes/OpenBMB/MiniCPM-o-4_5.md) · [vLLM-Ascend](https://github.com/vllm-project/vllm-ascend)

本文中的阶段耗时模型是概念拆分，不包含原始硬件的实测数字，也不构成某个优化 PR 的性能承诺。具体 Stage 划分和配置请与使用的 Release / Commit 核对。
