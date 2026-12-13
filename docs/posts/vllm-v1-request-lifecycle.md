---
title: "vLLM V1 的请求调度与执行"
description: "沿一次请求和一轮模型执行，区分 API 前端、EngineCore、Scheduler、KVCacheManager、Executor 与 OutputProcessor。"
tags: [inference]
sidebar: false
aside: right
outline: [2, 2]
pageClass: asb-reading
editLink: false
lastUpdated: false
---

<div class="asb-story-header">
  <div class="asb-story-breadcrumb"><a href="./index.md">← 返回文章列表</a></div>
  <h1 id="vllm-v1-request-lifecycle" tabindex="-1">vLLM V1 的请求调度与执行</h1>
  <p class="asb-story-subtitle"><strong>谁决定这一轮算什么，谁真正执行，谁把 token 变成客户端看到的文字？</strong></p>
</div>

A 刚发来一条长 prompt；B 已经在流式输出，还没说完。下一轮 GPU 应该继续为 B 解码，还是拿一部分预算处理 A 的 prompt？谁给它们分 KV Cache？等 GPU 回来，谁判断 B 是否结束，又是谁把那几个 token 转成文字发出去？

这些问题对应不同模块。下面沿一轮 vLLM V1 在线服务执行，看两条请求怎样进批，B 的新 token 又怎样变成客户端看到的文本。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 590px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大 vLLM V1 请求链路"><img width="660" height="364" src="../public/diagrams/vllm-v1-request-flow.svg" alt="API 前端预处理后将请求送到 EngineCore；Scheduler 做调度并管理 KV 使用，经 Executor 调用 GPU Worker；返回的结构化结果经前端 OutputProcessor 变成客户端输出。" loading="lazy" /></button></div>
  <figcaption><div align="center">图 1：A 有待算的 prompt，B 已在 Decode。图只画一轮，Scheduler 更新完状态后还要继续排下一轮。</div></figcaption>
</figure>
</div>

## 1. 请求先到 API 前端，不是直接到 Scheduler

客户端发来的是 messages、生成参数，有时还有图片或音频。在线服务的前端负责处理接口协议、渲染模型所需的输入格式，并准备 token ID、采样参数或多模态输入所需的元数据。以 V1 异步路径为例，AsyncLLM 侧的 InputProcessor 把这些输入规范化为 EngineCore 能处理的请求。

随后，前端通过内部的 <code>EngineCoreClient</code> 把请求发给 EngineCore。AsyncLLM 在发送前先注册请求的前端状态和输出队列，保证结果回来时有队列可写。这里的 **EngineCoreClient 是引擎前端访问 Core 的内部接口**，不是发 HTTP 的外部客户端，也不决定请求怎么组批。

## 2. 执行前，Scheduler 决定这一轮算哪些 token

Scheduler 并不是只挑一张「请求名单」。它还得记录每条请求有哪些 token 已算过、还有多少工作要做、本轮可以分给它多少 token 预算，以及放得下多少 KV。可以把它理解成给下一轮模型执行排一张工作单。

假设这一轮只有 5 个 token 的计算预算。Scheduler 先检查已经在运行的请求，给正在 Decode 的 B 分 1 个 token。在分块 Prefill 开启且 KV 块够用的示意场景中，Scheduler 可以把其余 4 个位置给 A，A、B 就能同轮执行。这里的数字只说明工作单如何分配。调度器实际按每条请求还差多少 token 要算来分配，不是固定把批次切成两个阶段。下一轮会重新决策：完成的请求退出，新的请求可以进入。这就是<strong>连续批处理（Continuous Batching）</strong>的关键，不必等整批请求全结束再换下一批。是否实际把 Prefill 和 Decode 混在同一轮，取决于配置、预算和当时有哪些请求。

**KVCacheManager 解决的是这些 token 的 KV 写在哪里、哪些已经可用、何时能回收。** 调度时，Scheduler 会向它查可复用的前缀、申请本轮所需的块。GPU Worker 再按块表读写实际的 KV 张量。PagedAttention 让逻辑上连续的 KV 可以分布在不同物理块；连续批处理则决定这一轮有哪些请求一起算。两者配合，但<strong>一个管 KV 如何寻址，一个管如何安排本轮工作</strong>。缓存的分配与复用可接着看[《从 Prefill、Decode 到 KV Cache》](./prefill-decode-kv-cache.md)。

## 3. Executor 把计划发给 Worker，GPU 才开始计算

EngineCore 拿到本轮计划后，通过 Executor 把工作交给各 Worker。Executor 把已排好的工作分发给 Worker，并组织各 rank 执行；它不重新选择要进批的请求，也不替 Worker 执行 GPU 算子。Worker 中的 ModelRunner 根据计划准备本轮的 token、位置、块表和 Attention 元数据，再执行模型前向，得到需要出结果的各位置的 logits。执行端随后按采样设置选择 token，返回本轮生成的 token ID。执行和采样在代码里可以是两个调用；这里沿普通文本生成路径讲，不展开多轮重叠或投机解码。

在这个例子里，A 的这段 prompt 没算到输入末尾，只推进输入计算；B 的一步会返回一个新 token ID。若同时有多张卡，执行结果仍按请求对应回同一张工作单。

## 4. 执行后，Scheduler 更新状态，前端才负责回包

GPU 返回本轮结果后，EngineCore 让 Scheduler 处理 <code>update_from_output</code>：消费这轮执行结果，追加已生成的 token ID，并处理 EOS、长度上限等停止条件。计算进度并非等 GPU 返回才第一次更新：Scheduler 发出计划时就先计入本轮安排的 token，必要时再根据实际结果修正。请求结束后，Core 会走资源回收流程。还能继续的请求留在调度状态里，下一轮再安排。发回前端的是<strong>结构化的请求结果</strong>，不是 Scheduler 直接拼完的文本。

前端的 OutputProcessor 按请求增量反分词，把 token ID 转成文本片段，并处理 stop string 和输出聚合。如果 B 的结束条件是一段文字而不是 EOS，前端会在反分词后匹配；如果 Core 还没结束 B，前端会通知 Core 停掉它。AsyncLLM 将结果递给调用方，在线 API 再负责把它封装成 HTTP 响应或 SSE 流式事件。要看性能，也应区分引擎内计时和客户端计时：引擎看到的首 token 和用户收到首个输出不是同一个时间点，中间还有队列、后处理和传输等边界。

## 参考资料

- [vLLM V1 架构概览：前端、EngineCore 与 GPU Worker](https://docs.vllm.ai/en/stable/design/arch_overview/)
- [EngineCore 的单轮处理](https://github.com/vllm-project/vllm/blob/f78f6b8ce773430e1be5a82b33471e3aadbc1f4f/vllm/v1/engine/core.py#L712-L741) · [Scheduler 的更新路径](https://github.com/vllm-project/vllm/blob/f78f6b8ce773430e1be5a82b33471e3aadbc1f4f/vllm/v1/core/sched/scheduler.py#L2561-L2680)
- [AsyncLLM 的前端输出循环](https://github.com/vllm-project/vllm/blob/f78f6b8ce773430e1be5a82b33471e3aadbc1f4f/vllm/v1/engine/async_llm.py#L888-L969) · [OutputProcessor](https://github.com/vllm-project/vllm/blob/f78f6b8ce773430e1be5a82b33471e3aadbc1f4f/vllm/v1/engine/output_processor.py#L848-L918)
