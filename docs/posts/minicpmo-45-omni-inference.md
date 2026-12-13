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
</div>

第一段声音什么时候能播？Thinker 先产生可供后续使用的文本侧表示，Talker 再生成音频 Codec Token。等 Talker 凑出第一段可消费的 Codec Chunk，Code2Wav 才能把它变成波形。弄清这里在等什么，才能判断一个优化省的是首包等待，还是后续音频生成的时间。

## 一、Thinker → Talker → Code2Wav：一次语音输出的真实阶段

根据公开的 [MiniCPM-o 4.5 Pipeline 定义](https://github.com/vllm-project/vllm-omni/blob/main/vllm_omni/model_executor/models/minicpmo_4_5/pipeline.py)，完整语音输出的三阶段结构可以概括为（只返回文本的 Thinker-only 配置不在此列）：

1. <strong>Thinker（Stage 0）</strong>：处理多模态输入和语言生成，产出文本相关表示、隐藏状态或下游条件。
2. <strong>Talker（Stage 1）</strong>：根据来自 Thinker 的条件自回归地产生 Codec Token 或 Codec Chunk。
3. <strong>Code2Wav（Stage 2）</strong>：将音频 Codec 表示转换为最终波形。在该部署中，先由基于 Conditional Flow Matching（CFM）训练的解码器生成声学特征，再由声码器生成波形。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure asb-figure--cover" style="--asb-figure-width: 740px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大 MiniCPM-o 4.5 三阶段流程"><img width="740" height="463" src="../public/diagrams/minicpm-three-stage.svg" alt="MiniCPM-o 4.5 Thinker Talker Code2Wav 三阶段推理图" loading="lazy" /></button></div>
  <figcaption><div align="center">语言理解与文本生成、音频 Token 生成、波形恢复是不同的计算阶段。</div></figcaption>
</figure>
</div>

### 两阶段与三阶段部署 {#需要强调的版本差异}

在一些较早的 vLLM-Omni 版本中，可以看到 <strong>Thinker → Talker+Token2Wav</strong> 的两阶段实现；而更新的公开 Pipeline 文档明确描述 <strong>Thinker → Talker → Code2Wav</strong> 三阶段拆分。阅读源码和做性能对比时，必须记录 Commit / Release 版本，不能将两个架构的结果直接混合比较。

[vLLM-Omni 的 MiniCPM-o 4.5 部署说明](https://github.com/vllm-project/vllm-omni/blob/main/recipes/OpenBMB/MiniCPM-o-4_5.md)同时列了两种服务方式：普通 Chat Completions 是一问一答；Realtime 双工会话则能在输出音频时继续接收输入。只看到接口分段返回语音，不能据此判断它支持双工。

<div id="一、三个代码库在解决不同问题" aria-hidden="true"></div>

### Omni-Flow：在同一时间轴上看、听和说

Omni-Flow 讲的是模型怎样一边接收输入、一边输出语音。下面要跟的是第一段音频在服务框架里的交接，不必先弄懂这套时间轴。

<details>
<summary>模型背景：Omni-Flow 与 TDM 图解</summary>

MiniCPM-o 4.5 的模型设计以 Omni-Flow 将音视频输入、语言表示和语音输出放在共享时间轴上。多模态 Encoder 持续处理输入，语言主干结合视听表示和历史状态产生文本及控制信息，再由交错式语音解码与流式 Flow Matching Decoder 恢复音频。这一模型层面的全双工结构，需要与下文的服务阶段拆分分别理解。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 680px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：MiniCPM-o 4.5 Omni-Flow 官方全模态流式架构"><img width="680" height="495" src="../public/images/figures/minicpmo-45-omni-inference-01.png" alt="MiniCPM-o 4.5 Omni-Flow 官方全模态流式架构" loading="lazy" /></button></div>
  <figcaption>对照同一个时间轴：底部是持续输入的音视频，顶部是同时输出的波形。<br><a style="display:inline" href="https://openbmb.cn/en/model/minicpm-o-4-5">OpenBMB · MiniCPM-o 4.5</a></figcaption>
</figure>
</div>

TDM（时分复用）把并行到达的音频、视频等输入按时间分组，组织成语言主干可以处理的序列。官方说明中的 1 Hz 指主动交互判断的频率。视频和音频的输入切片，以及波形输出分片，各自有单独的时间粒度。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 680px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：MiniCPM-o TDM 输入主动发言判断和流式输出"><img width="680" height="425" src="../public/diagrams/minicpm-tdm.svg" alt="MiniCPM-o TDM 输入主动发言判断和流式输出" loading="lazy" /></button></div>
  <figcaption><div align="center">1 Hz 对应发言判断，和音频的切片、播放分片不是同一个频率。</div></figcaption>
</figure>
</div>

</details>

<div id="二、thinker-→-talker-→-code2wav-一次语音输出的真实阶段" aria-hidden="true"></div>

## 二、三个代码库在解决不同问题

现在假设 Talker 已经生成了这条请求的第一段 Codec Chunk，下一步是把它交给 Code2Wav。跨阶段交接属于 vLLM-Omni；阶段内什么时候执行请求会用到 vLLM 的运行时抽象；真正落到 NPU 执行，又需要 [vLLM-Ascend](https://github.com/vllm-project/vllm-ascend) 提供设备适配。同一段数据经过三层，每层要解决的问题不同。

Chunk 已经生成却进不了 Code2Wav，先看 vLLM-Omni 的阶段交接。如果到了设备才报错或变慢，再顺着运行时查 vLLM-Ascend 的算子和图执行。先分到正确的一层，比先认熟三个仓库的目录有用。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure asb-figure--cover" style="--asb-figure-width: 620px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大多模态推理软件栈"><img width="620" height="378" src="../public/diagrams/minicpm-stack.svg" alt="vLLM、vLLM-Omni 与 vLLM-Ascend 的功能边界" /></button></div>
  <figcaption><div align="center">模型 Pipeline、通用推理运行时与硬件后端是三个需要分别分析的层次。</div></figcaption>
</figure>
</div>

在实际实现中，Stage 之间可以通过明确的 Schema 交付 Tensor、Token 或其他元数据；具体哪些对象会被物化、如何放置到 Shared Memory、何时同步，受执行后端和部署配置影响。

## 三、Scheduler、Executor、Worker、Model Runner 各自负责什么？

Talker 把第一段 Codec Chunk 交过来，Code2Wav 还不一定马上开始算。Scheduler 要先把它选进这一轮，Executor 把执行计划交给该阶段对应的 Worker；在设备进程里，Model Runner 才准备输入，先生成声学特征，再用声码器合成波形。这段时间里可能有两种完全不同的等待：Chunk 排着队没被选中，或者已经上设备、波形还没算完。查首包就从这两个位置分开计时。

这些是运行时角色，和模型的三个阶段不是一一对应。三个 Stage 不等于三张卡，也不等于三套完全相同的 Scheduler。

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

这个 Code2Wav 路径里，CFM 是训练方法，DiT 是训练得到的速度场网络。推理时按 Codec 提供的条件，多次调用 DiT 并沿预测的速度更新连续状态，得到声学特征；声码器再把特征变成波形。排查这一阶段要分别看积分步数、单步开销和声码器耗时；Talker 的 token 生成速度不能代替这三个读数。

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

首块和后续块的大小要分开看。首块设得更小，Talker 通常更早凑齐足够的 Codec 帧；如果后续块也缩小，整段生成还可能多几次调度和 Connector 交接。更少的 Code2Wav Kernel Launch 只能减少波形阶段的开销，省不掉 Thinker 或 Talker 尚未产出条件的等待。

## 六、Ascend NPU 平台需要单独验证的边界

把第一段 Chunk 送进 Code2Wav 时，哪些工作值得捕获成图？以 vLLM-Omni 的 [Ascend NPUGraph 实现 #5604](https://github.com/vllm-project/vllm-omni/pull/5604) 为例，Stage 2 的外层 Runner 仍是 eager，里面的 CFM DiT 估计器按输入签名捕获和回放。该实现没有捕获 HiFT 声码器，也不把请求状态管理放进图里。其他版本或后端可以分别捕获更多组件，不能用这条实现概括所有 Code2Wav 路径。看 trace 时，先确认慢的是图内的重复计算、图外的工作，还是等待上游交付，不能把它们都归成「NPUGraph 没生效」。

换到 Ascend 部署，拿同一类 Chunk 验证 Capture / Replay 所需的地址和形状是否稳定；再换一个真实会遇到的 Chunk 长度，确认会命中另一份图、捕获新的签名，还是按图缓存上限退回 eager。签名未命中和捕获失败是两种情况，不能把进程恢复都当成普通回退。跨 Stage 的同步、设备拷贝和后端算子要分别核对，不能把 CUDA 上的测量直接当成 NPU 的结论。

## 七、总结：将模型结构与部署配置分离

回到第一段声音：如果 Talker 还没凑够 Chunk，就查生成与分块；如果 Chunk 已交到 Code2Wav，先分清它在队列里，还是已经开始做波形合成。把这些时间点用同一个请求 ID 对齐，再分别报首包和整段吞吐。否则即使整体数字变好了，也说不出是哪段少等了。
