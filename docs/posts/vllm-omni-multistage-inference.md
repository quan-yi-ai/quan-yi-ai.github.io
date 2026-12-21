---
title: vLLM-Omni：三类 Stage 与多阶段推理
description: 从 Qwen3-Omni、BAGEL、Cosmos 和 MiniCPM-o 4.5 看 Stage 编排、分块交接、KV Cache 和全双工会话。
sidebar: false
aside: right
outline: [2, 3]
pageClass: asb-reading
editLink: false
lastUpdated: false
tags: [inference]
---

<div class="asb-story-header">
  <div class="asb-story-breadcrumb"><a href="./index.md">← 返回文章列表</a></div>
  <h1 id="vllm-omni-multistage-inference" tabindex="-1">vLLM-Omni：三类 Stage 与多阶段推理</h1>
</div>

## 为什么 vLLM-Omni 需要在 vLLM 架构上做扩展

vLLM-Omni 的源码大量复用了 vLLM 的架构设计。以其复用的 vLLM 自回归推理路径为例，为了完成一个新的用户请求，请求会依次经过 Scheduler、Executor、Worker 和 Model Runner 四个部分。

<figure class="asb-figure asb-figure--cover" style="--asb-figure-width: 820px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：vLLM V1 自回归执行链路"><img width="1720" height="390" loading="lazy" src="../public/images/figures/vllm-omni-multistage-inference/01.png" alt="vLLM V1 自回归执行链路" /></button></div>
  <figcaption>vLLM V1 自回归执行链路。原图见《如何为 vLLM-Omni 提交核心代码》技术稿。</figcaption>
</figure>

Scheduler 负责决定每一轮哪些请求以及哪些 token 进入当前 batch。 在 vLLM V1 中，Scheduler 调用 `KVCacheManager` 分配和回收缓存槽位，真正计算并写入 K、V 的是设备上的模型执行。

- 请求级调度：决定哪些用户请求这一步进入 batch、哪些请求继续等待。

- Token 级调度：决定每个请求这一步处理多少个 token，例如 prefill 处理一段 prompt，decode 通常处理新的 token。

- KV Cache 资源管理：查看和管理请求已经占用的 KV blocks，并判断继续计算还需要申请多少新的 KV Cache 空间；资源不足时让请求等待或进行 preemption。

Executor 负责将调度好的任务派发给对应的计算资源，并收集执行结果。拿到 Scheduler 设计好的任务后，在多卡并行场景（如 TP、PP）下，Executor 会将任务分发给不同的 Worker 执行，并收集各个 Worker 的执行结果返回给上层。

Worker 负责管理对应算力卡上的模型和计算资源。Worker 会在 GPU 上加载模型权重、管理 KV Cache 等资源，接收 Executor 分发的任务，并调用 Model Runner 执行模型计算。

Model Runner 负责实际进行模型推理。

- 准备模型输入：将本轮需要计算的 token 组织成模型输入，并准备 position、KV Cache 访问映射以及 Attention 计算所需的运行时信息。

- 执行模型计算：调用模型各层完成 forward，包括 Attention、GEMM、RMSNorm、MoE 等算子，并根据运行配置使用 eager execution 或 CUDA Graph。

- 生成推理结果：根据模型输出的 logits 进行 sampling，生成新的 token，并将结果返回上层，用于后续调度和下一轮推理。

一些全模态模型会把理解、生成和解码拆成不同阶段，组合自回归模型、扩散模型或声码器。各阶段的执行节奏不同，框架也要处理阶段之间的交接。表 1 对比了传统自回归模型与全模态模型的主要区别。

| 对比项 | vLLM：自回归模型 | vLLM-Omni：全模态模型 |
| --- | --- | --- |
| 模型结构 | 单一自回归 Transformer | 多 Stage，可能组合 AR、DiT、VAE、Diffusion |
| 输入 | Token | Token、音频、图像、视频或中间表示 |
| 输出 | Token | Token、音频、图像、视频 |
| 生成方式 | 逐 Token 生成 | 可采用 AR、Diffusion、DiT 等方式 |
| 停止条件 | EOS、最大生成长度或其他停止条件 | 不一定有 EOS，可由固定生成步数或 Stage 完成条件结束 |

全模态模型完成一次请求时，通常需要依次调用多个 stage，例如 AR、DiT、VAE 等。但传统vLLM 的一个 Engine 通常只对应一个模型实例，因此无法直接在一个 Engine 中管理多个stage，并完成它们之间的请求调度。

另外，为了提高吞吐，同一个 stage 还可能需要部署多个副本。而传统 vLLM 即使使用 TP、PP 等多卡并行，多个 Worker 也只是共同执行同一个模型实例，而不是多个独立副本，这与在同一条多阶段流水线里为某个 Stage 单独调度多个副本，是两种不同的并行方式。

下面按 Qwen3-Omni、BAGEL、Cosmos 和 MiniCPM-o 的顺序看框架的演进。

## Qwen3-Omni：多 Stage 与流水线重叠

<figure class="asb-figure asb-figure--cover" style="--asb-figure-width: 820px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：Qwen3-Omni 的三个阶段与文本、音频输出"><img width="1281" height="441" loading="lazy" src="../public/images/figures/vllm-omni-multistage-inference/02.png" alt="Qwen3-Omni 的三个阶段与文本、音频输出" /></button></div>
  <figcaption>Qwen3-Omni 的三个阶段与文本、音频输出。原图见《如何为 vLLM-Omni 提交核心代码》技术稿。</figcaption>
</figure>

以 Qwen3-Omni 为例，一次语音回复要经过三个阶段：Thinker 负责理解输入并自回归生成文本，Talker 自回归生成音频 codec token，Code2Wav 则通过非自回归声码器将 codec token 转换为音频波形。三个 stage 的模型权重、并行策略和 batch 节奏均不同，这些阶段需要单独组织，再由框架把一次请求串起来。

为此，vLLM-Omni 在前端与 vLLM 后端之间增加了 Orchestrator。Orchestrator 根据 PipelineConfig 完成 stage 之间的请求路由、数据转发和结果汇总；每个 stage 则由独立的 Stage Pool 管理，可以部署一个或多个模型副本。自回归 Stage 复用 vLLM 的核心执行能力。Code2Wav 是非自回归的波形生成阶段，不照搬前两段的逐 token 执行路径。

```text
原来：前端 → 后端
现在：前端 → Orchestrator → 多个 Stage Pool → 对应后端
```

这种设计同时支持不同 stage 的独立部署和扩缩容。例如 PD 分离，以及多模态模型中的图像理解、文本生成和图像生成，都可以统一抽象为不同 stage，并分别配置计算资源和副本数量。

<figure class="asb-figure asb-figure--cover" style="--asb-figure-width: 820px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：整段交接与分块交接的时序对比"><img width="1025" height="617" loading="lazy" src="../public/images/figures/vllm-omni-multistage-inference/03.png" alt="整段交接与分块交接的时序对比" /></button></div>
  <figcaption>整段交接与分块交接的时序对比。原图见《如何为 vLLM-Omni 提交核心代码》技术稿。图中并发 64 的标注与正文单并发数据不是同一组；这里用这张图看交接时序，不据图中数字推导提速。</figcaption>
</figure>

此外，vLLM-Omni 引入了 chunk 级流水线重叠。如果 Thinker、Talker 和Code2Wav 完全串行执行，首个音频输出需要等待前面的 stage 完成；开启 async_chunk 后，上游产生一个 chunk 后即可立即发送给下游，使三个 stage 尽可能并行执行。

[vLLM-Omni 官方测试](https://docs.vllm.ai/projects/vllm-omni/en/v0.34.0/design/feature/async_chunk/#performance)使用 H800、开启 CUDA Graph，单并发下跑了 50 条随机文本请求，Code2Wav batch size 为 1。启用 `async_chunk` 后，平均首个音频包延迟（TTFP）从 6.46 s 降到 0.52 s，平均端到端延迟从 6.58 s 降到 6.18 s。这组结果主要体现了更早拿到音频，不意味着整条流水线快了 12 倍。

在 decode 阶段，Thinker 可以逐 token 向下游传递结果；Talker 生成的 codec token 则累积到一定数量后发送给 Code2Wav。为了进一步降低首包延迟，第一个音频 chunk 使用更小的codec frame 数量，使用户能够更早听到第一段音频。

## BAGEL：Stage 之间怎么传 KV Cache

BAGEL 是字节跳动 Seed 团队于 2025 年开源的多模态模型，能够同时支持文生图、图生图、文生文和图生文。其总参数量约为 14B，规模相对适合个人研究与部署，因此也常被用于world model、VLA 等方向的探索。BAGEL 的核心特点是将自回归模型（AR）与 DiT 组合在同一模型中，并在两个阶段之间共享 KV Cache；在图像生成阶段，还需要使用 CFG（Classifier-Free Guidance）提升生成质量。

这一结构首先带来了新的 stage 间通信需求。此前 Qwen3-Omni 的不同 stage 主要传递token 或 hidden states，而 BAGEL 的 AR Stage 与 DiT Stage 之间需要直接传递 KV Cache。这里要传的是图像生成阶段所需的条件 KV，不是单个 Engine 内部的缓存块管理。vLLM 在 P/D 分离等场景也支持跨进程 KV 传输，但那是不同的交接路径。为支持 DiT，vLLM-Omni 新增了独立的 Diffusion Stage。其整体架构沿用了 vLLM 的设计，同样包含 Scheduler、Executor、Worker 和 Model Runner，从而形成vllm_omni/diffusion/ 下的一套 Diffusion 推理框架。在源码中可以看到，支持 AR 和Diffusion 的两套目录结构基本对应。

针对跨 stage 的 KV Cache 传输，vLLM-Omni 又增加了 OmniConnector，通过共享内存、Mooncake、RDMA 等后端实现 KV Cache 等大规模中间数据的高效传输。在这一阶段，Diffusion Stage 并没有引入 KV Cache Manager，因为传入的 KV 在当前计算完成后即可释放，不需要像 AR 阶段一样长期维护。

CFG 则采用了另一种设计方式。CFG 要求一个正向请求同时对应一个负向请求。如果直接将这一逻辑加入 Engine 内部，Scheduler、KV Cache Manager 和 Worker 等组件都需要增加CFG 特例。因此 vLLM-Omni 将 CFG 请求的创建和配对放在 Engine 外部：收到正向请求后自动创建对应的负向请求，由 Orchestrator 等待两者都准备完成后，再一起发送给 DiT。

## Cosmos：Diffusion 的 KV Cache 怎么跨 chunk 保留

Cosmos 3 是 NVIDIA 于 2026 年发布的面向 Physical AI 的全模态世界模型。它采用MoT架构，可用于世界理解、未来预测、视频生成和机器人策略学习等任务。其生成过程不是一次性完成整段视频，而是按照时间顺序逐步生成后续内容。

这类世界模型通常采用因果、逐 chunk 的生成方式。模型每次生成一小段视频帧，生成后续chunk 时需要参考之前已经生成的内容，因此可以实现边生成边输出。与普通 Diffusion 一次完成整个生成过程不同，这种模式更接近 AR 模型的 prefill + decode：首先处理初始上下文，之后不断基于历史状态生成新的 chunk。

因此，在 Diffusion Stage 中也需要像 AR 框架一样加入 KV Cache 管理。此前 BAGEL 的 DiT 在一次计算结束后即可释放传入的 KV，因此并不需要 KV Cache Manager；而世界模型需要在同一个请求的多个 chunk 之间持续保留 KV Cache，使后续 chunk 能够复用之前生成内容的 KV。

具体改动主要集中在 Scheduler、KV Cache Manager 和 Worker。Scheduler 在 prefill 之后支持逐 chunk decode；新增 Diffusion KV Cache Manager，负责 KV Cache 的分配、复用和淘汰；Worker 则需要在多个 chunk 之间持续持有 KV Cache，而不是每个 chunk 执行结束后立即释放。Executor 和 Model Runner 的整体执行逻辑基本保持不变。

Diffusion KV Cache 的实现比较简单，直接复用了 vLLM 原有的 AR KV Cache 管理能力。DiffusionKVCacheManager 对 vLLM V1 的 KVCacheManager 进行了封装，而没有重新实现一套完全独立的缓存系统。

这也体现了前面架构抽象的价值。已有的多 stage 编排、跨 stage 数据传输和 Diffusion 执行框架可以直接复用，因此支持世界模型时只需要补充跨 chunk 的 KV Cache 生命周期管理。

## MiniCPM-o 4.5：从一次性请求到持续会话

以 MiniCPM-o 4.5 为代表的全双工模型，可以在持续接收用户音频的同时生成语音回复。用户的音频不会在一次请求后结束，而是被不断切成新的 chunk 输入模型；模型则会生成控制token，自主决定当前应该继续说话还是保持沉默。

这与传统推理请求的执行方式不同。传统 vLLM 通常按照“请求进入 → prefill → decode → 返回结果 → 请求结束”的方式运行，而全双工要求一个 session 长时间存在，并且在模型生成输出的过程中，用户仍然可以继续向这个 session 写入新的音频。因此，vLLM-Omni 首先将前端改造成 streaming 模式，使同一个请求可以持续接收新的输入。

在模型内部，这个持续会话按照一个个 tick 向前推进。每个 tick 到来时，runtime 会处理这一段时间中新收到的音频，同时继续处理模型当前需要生成的 token。例如：

```text
tick 0：收到 audio chunk 0 → 模型计算
tick 1：收到 audio chunk 1 + 继续生成 token → 模型计算
tick 2：收到 audio chunk 2 + 继续生成 token → 模型计算
...
```

因此，同一个请求不会严格分成“先完成 prefill，再一直 decode”两个阶段，而是可能随着新音频不断到来，在多个 tick 中交替处理新的输入和已有生成状态。

这也是为什么全双工并不需要重新设计一套 Scheduler。vLLM 已有的 chunked prefill 本身就是按照 token budget 推进计算：Scheduler 只需要决定当前这一步计算多少 token，而不必把请求严格区分成“prefill 请求”或“decode 请求”。因此，同一个请求在不同 tick 中改变计算形态时，原有的调度机制仍然可以继续使用。

“什么时候听、什么时候说”也不是 Scheduler 决定的，而是模型自己通过控制 token 决定。例如模型在某个 tick 判断用户仍在讲话，就输出保持沉默的控制信号；如果判断现在应该回答，就继续生成语音 token。这样用户在模型讲话过程中重新开口时，新音频只需要进入后续 tick，模型便可以自主决定是否停止当前输出，因此打断不需要额外设计复杂的调度机制。

不同全双工模型对控制 token 和会话状态的定义可能并不相同，因此 vLLM-Omni 没有把这些模型特有规则写进通用 serving 层，而是通过 duplex adapter 进行适配。通用 serving 只负责维护持续的音频流和 session；如何解释控制 token、什么时候继续生成、什么时候保持沉默等规则，则由每个模型自己的 adapter 实现。

```text
Streaming Frontend
        ↓
长期存在的 Session
        ↓
每个 tick 持续加入新音频
        ↓
AR Stage
        ↓
模型输出控制 token
        ↓
继续说 / 保持沉默
```

## vLLM-Omni 的整体架构

经过 Qwen3-Omni、BAGEL、世界模型和全双工等需求的扩展，vLLM-Omni 已从单模型推理框架演进为支持多 stage、多执行类型和多副本的全模态推理框架。

```text
Frontend
   ↓
AsyncOmniEngine
   ↓
Orchestrator
   ↓
StageRuntime
   ↓
AR Stage / Diffusion Stage / ...
   ↕
OmniConnector
```

其中，AsyncOmniEngine 负责引擎启动和请求入口，Orchestrator 负责跨 stage 路由，StageRuntime 负责 stage 的部署和副本管理，具体模型计算则由 AR 或 Diffusion 执行框架完成。

### 三类 Stage

Stage 是 vLLM-Omni 的核心抽象，可以理解为一个独立的逻辑执行单元，拥有自己的模型组件、执行方式和计算资源。Stage 不等于进程，也不一定只包含一个模型模块。

目前主要支持三种执行类型：

| 执行类型 | 含义 | 典型场景 |
| --- | --- | --- |
| `LLM_AR` | 自回归执行，复用 vLLM | Thinker、Talker |
| `LLM_GENERATION` | 非自回归生成，每次调用处理本次输入 | Code2Wav |
| `DIFFUSION` | Diffusion / DiT 执行 | BAGEL、世界模型 |

每个模型通过 StagePipelineConfig 描述各个 stage 的执行类型、输入来源和输出，从而定义整个 pipeline。

### 模型结构与部署配置分离

| 配置 | 负责什么 |
| --- | --- |
| `PipelineConfig` | Stage 拓扑、执行类型、模型能力 |
| `DeployConfig` | GPU 放置、副本、并行度、显存和 Connector |
| `VllmOmniConfig` | 将前两者解析为运行时配置 |

因此，同一模型中的不同 stage 可以分别配置 GPU、显存比例、batch 和采样参数。

### 四个核心运行时组件

| 组件 | 主要职责 |
| --- | --- |
| `AsyncOmniEngine` | 启动引擎、接收请求和返回结果 |
| `Orchestrator` | 管理请求并负责跨 Stage 路由 |
| `StageRuntime` | 管理 Stage 的实例、副本和生命周期 |
| `OmniConnector` | 在 Stage 之间传输 Tensor、KV Cache 等数据 |

其中，Orchestrator 负责决定数据去哪里，OmniConnector 只负责数据传输，从而将路由逻辑和通信逻辑解耦。

### AR 与 Diffusion 执行框架

AR Stage 尽可能复用原生 vLLM，包括 Scheduler、KV Cache、Worker 和 Model Runner 等能力。Diffusion Stage 则参考 vLLM 的结构实现了一套独立框架，同样包含 Scheduler、Executor、Worker 和 Model Runner，并增加 denoising step、Diffusion KV Cache、CacheDiT、TeaCache 等 Diffusion 特有能力。

不同 Stage 之间通过 OmniConnector 通信：

| 场景 | Connector |
| --- | --- |
| 单机 | `SharedMemoryConnector` |
| 多机 TCP | `MooncakeStoreConnector` |
| 多机 RDMA | `MooncakeTransferEngineConnector` / `MoriTransferEngineConnector` |
