---
title: "AR 与 DiT 的推理有什么不同？从生成依赖到 Qwen3-Omni"
description: "对比自回归解码和 DiT 去噪的计算、掩码与并行，再拆解 Qwen3-Omni 的三阶段语音链路。"
tags: [inference, model-architecture]
sidebar: false
aside: right
outline: [2, 2]
pageClass: asb-reading
editLink: false
lastUpdated: false
---

<div class="asb-story-header">
  <div class="asb-story-breadcrumb"><a href="./index.md">← 返回文章列表</a></div>
  <h1 id="ar-dit-omni-inference" tabindex="-1">AR 与 DiT 的推理有什么不同？从生成依赖到 Qwen3-Omni</h1>
  <p class="asb-story-subtitle"><strong>看清模型每一步在等待什么，才能选对并行和加速方式</strong></p>
</div>

文本生成往往在已有序列末尾继续写一个 token；典型的图像 DiT 则从一张带噪的潜变量网格出发，每一步都更新这张网格。两者都有先后依赖，但<strong>等待的东西不同</strong>：AR 等上一步生成的内容，DiT 等上一步更新后的潜变量。

AR（Autoregressive，自回归）是生成方式；DiT（Diffusion Transformer）是用 Transformer 处理去噪等连续生成步骤的架构。架构不决定训练目标：例如 Stable Diffusion 3 用 Transformer 做 Rectified Flow，推理时逐步更新潜变量，但不能据此把 Flow Matching 当作所有 DiT 的必选项。**多模态也不是 AR 的反面。** 同一个模型可以理解图像或音频，再以自回归方式生成语音。Qwen3-Omni 正好说明，不能只凭输入输出的模态判断计算路径。

## 1. 对比六个维度：生成一步在做什么？

| 维度 | 自回归模型 | 图像 DiT |
| --- | --- | --- |
| 使用场景 | 文本最常见，也可生成语音 codec、图像 token 等离散序列 | 常见于图像、视频等连续信号的生成 |
| 生成过程 | 根据历史预测下一个 token；常用 KV Cache 避免重算历史状态 | 从噪声潜变量出发，反复预测并更新整张网格 |
| 常见瓶颈 | 长输入的 Prefill 往往偏算力，小 batch 的 Decode 往往偏显存带宽 | 大网格每步做大量 GEMM 和 Attention，常偏算力；激活读写、通信和分辨率也可能成为瓶颈 |
| 序列长度 | 输入、输出长度都随请求变化；生成时上下文逐步增长 | 给定某个请求的分辨率、帧数和 patch 设置，去噪过程中视觉网格通常固定 |
| Attention 掩码 | 因果注意力：只能看当前和更早的位置 | 典型图像 DiT 对当前视觉网格用双向自注意力，不施加因果掩码 |
| 并行方式 | DP 分请求；TP／EP 分层内计算；PP 分层；CP／SP 分上下文或序列 | 可用 TP、DP 和适用模型的 EP，还常见序列并行、CFG 分支并行、HSDP 与 VAE Patch 并行 |

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 660px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大 AR 与 DiT 生成过程对照图"><img width="660" height="456" src="../public/diagrams/ar-dit-generation-flow.svg" alt="AR 先得到下一个 token 再推进序列，DiT 每步更新整张潜变量网格而不追加 patch，两者都需要等待上一步。" loading="lazy" /></button></div>
  <figcaption><div align="center">图 1：AR 改变序列长度，DiT 在同一张网格上迭代。单步里能并行处理多个位置，不代表相邻去噪步能任意并行。</div></figcaption>
</figure>
</div>

### 因果掩码和双向注意力，为什么不一样？

在标准 decoder self-attention 里，下标从 0 开始时，输入位置 i 可以看位置 0 到 i，**包括当前位置**。这一行的输出用来预测下一个 token，即位置 i+1。反过来，以「正在预测的目标位置 i」来数，它只能依赖位置 0 到 i−1。两种说法的下标对象不同，并不矛盾。这也解释了为什么训练时可以并行计算整条已知序列，生成时却不能提前读到未来输出。KV Cache 让这条路径更快，它不是自回归成立的前提。

典型图像 DiT 的一轮去噪已经拿到了**整张当前带噪网格**，预测的是各 patch 应怎样更新。视觉位置之间通常可以互相看，不是允许模型偷看未来的干净图像。「无因果掩码」也不等于所有 DiT 对所有 token 做一张完整注意力矩阵；视频模型可以把空间和时间注意力分开，有些模型还会用局部窗口、稀疏或分块规则。

### 为什么 DiT 不直接用 AR 的 KV Cache？

AR 旧位置的状态在严格因果的同一条生成轨迹中不会被后续 token 改写，因此能不断追加新位置的 K/V。DiT 下一轮处理的是**更新过的网格和新的去噪时间步**，旧 patch 的算子输入变了，不能直接拿上一轮整张图的 K/V 当精确结果。固定的文本条件在某些实现里可以复用；也有方案缓存跨步变化较小的中间结果，用一定误差换计算量。这和 AR 的逐位置精确复用是两件事。

## 2. 并行方式：先问它切的是哪一维

GPU 加到两张，是为了让两个人同时拿到结果，还是让一个人的请求跑得更快？先假设两个用户各发来一条请求：有两个完整副本时，可以一张卡处理一个请求，两个人不用排同一个队。这就是 DP；单个请求每一步串行延续的依赖并没有变。

再只留一条请求。文本 AR 这一步必须承接上一个 token；若同一层太重，两张卡就合作算这个位置，而不是一张卡猜下一个、一张卡算再下一个。图像 DiT 则不同：这一步开始时整张带噪潜变量网格已知，两张卡可以分担网格里的不同位置，交换注意力所需信息，再一起完成这次去噪。下一步还是要等这一步的更新结果。

### AR：把请求、层、层内计算或上下文拆开

- **DP（数据并行）**：在模型副本间分配不同请求；主要扩服务吞吐，不会自动缩短单条请求的每步计算。
- **TP（张量并行）**：拆一层内部的大矩阵、Attention 头等，各卡共同算同一层。
- **EP（专家并行）**：仅在 MoE 层分布专家；Router 选完专家，还要 Dispatch 和 Combine。普通稠密层没有专家可切。
- **PP（流水线并行）**：不同设备持有连续的层；靠并发批次填充流水线，不是把同一条生成轨迹的相邻 token 一次全解出来。
- **CP／SP（上下文／序列并行）**：都利用序列维度，但不同框架命名不完全一样。以 Megatron 的术语为例，CP 切长上下文并交换跨卡 Attention 所需的信息；SP 往往配 TP，在归一化等位置上切分部分激活。不要只凭缩写认定两者等价。

### DiT：还可以按视觉序列、条件分支和解码阶段拆

沿刚才那张图继续看：拆网格是在去噪器内部切序列；把有条件预测和无条件预测交给两张卡，是让同一个去噪步内的两条预测分支并行；把 VAE 的图像块切开，则已经是在去噪结束后解码像素。同样叫「并行」，三种做法省的是不同阶段的时间。下表留作查阅。

| 方式 | 切分对象与用途 |
| --- | --- |
| TP、EP | TP 分一层内部的张量；有 MoE 专家的 DiT 才能用 EP 分专家 |
| DP | 不同模型副本处理不同图像或视频请求，和拆一张图的 patch 是两回事 |
| Ulysses、Ring Attention、USP | 都和序列并行有关。Ulysses 通过 All-to-All 在「本地序列、全部头」与「完整序列、部分头」之间变换；Ring Attention 保留本地 Query，让各卡依次交换分片 K/V，再合并局部结果；USP 可以组合 Ulysses 与 Ring，不是再乘上的一个独立切分维度 |
| CFGP（CFG 并行） | 若模型每个去噪步需要分别算有条件和无条件的预测，可让不同卡算不同分支，再合成引导结果；没有这类分支的模型无需这么切 |
| HSDP（混合分片数据并行） | 对模型权重做分片、需要时聚合参与前向；主要是解决单卡放不下，与 TP 直接拆算子不是一回事 |
| VAE Patch 并行 | 针对 VAE 编解码的空间区域或特征图并行，不是切 DiT 去噪里的视觉 token；部分实现还要处理边界重叠与拼接 |

vLLM-Omni 的命令行里，<code>--usp</code> 是 <code>--ulysses-degree</code> 的别名，而不是在 Ulysses、Ring 之外再多乘一个并行度。VAE Patch 并行也可复用既有进程组，不应直接当成额外的卡数乘数。

这些名字不能当成一组可以随意叠加的开关。比如某些版本的 vLLM-Omni 会限制 HSDP 和其他并行方式的组合；VAE Patch 并行也受模型与 VAE 后端限制。要核对的是**具体模型、框架版本和张量在哪个阶段流动**。

### DiT 是不是不能量化？

切分能用上更多设备；如果问题是每步的计算或搬运太贵，还可以考虑量化。DiT 也能量化，但反复去噪时，低比特误差可能传到后续步骤，图片或视频的细节、文字、提示词对齐和跨帧一致性都值得检查。但这不等于模型只能用高精度。公开的 SVDQuant 就在 FLUX.1 上做过 4-bit 权重与激活量化。工程上可以从少量敏感层保留高精度、对其他部分尝试量化做起，再用同一组提示词和采样配置测质量、时延与显存。没有验证前，不要把某个模型的可用位宽推广到所有 DiT。

## 3. Qwen3-Omni：多模态，也可以主要走自回归生成

多模态服务不一定沿着上一节的图像去噪路径走。比如，用户用语音问 Qwen3-Omni 一个问题，系统可以边生成边把语音传回来。首包能不能早点播，不是只看语言模型多快写出答案。还要顺着这段语音向下看：理解输入的结果怎么变成编码，编码又要等到什么时候才能解成波形。

1. **Thinker**：理解输入，生成文本和后续语音需要的中间表示。它的结果不只是给一个外置 TTS 传一段最终文案。
2. **Talker**：生成离散语音 codec 的主码，并结合 Code Predictor 预测其他码本的编码。这里得到的是音频编码，不是可直接播放的波形。
3. **Code2Wav**：把 codec 编码解码成可播放的 PCM 波形。Qwen3-Omni 技术报告明确写的是轻量因果卷积网络，用它替代了此前更重的块级扩散，以便从第一个 codec 帧开始流式合成。**这个阶段不能当成图像 DiT 的去噪循环。**

## 4. vLLM-Omni 的优化分别省了哪段时间？

沿同一条语音请求看，最直接的等待来自阶段交接：Talker 已经产出第一小段 codec，Code2Wav 就有机会开始，不必等一整条语音。这正是 Async Chunk 解决的问题。首段开始传递后，还有两类开销：设备反复接收短小计算、CPU 准备下一段输出。CUDA Graph 和异步输出物化分别减少这些等待。并发加上来后，如果瓶颈变成某一阶段的队列，再考虑只给这个阶段增配副本。下表把这些手段放回各自生效的位置。

| 优化 | 实际做什么 | 主要影响 |
| --- | --- | --- |
| 多阶段部署 | Thinker、Talker、Code2Wav 可以分开调度、配置设备；是否放在不同卡上取决于部署，不是三个阶段必须独占三张卡 | 避免把资源配给同一瓶颈；也要付阶段间交接和排队的成本 |
| CUDA Graph | 对支持的阶段和输入形状捕获并重放 GPU 工作，减少重复提交算子的开销。Qwen3-Omni 的 CUDA 配置允许相应阶段使用图；Code2Wav 有内层形状桶和回退路径 | 降低重复发起工作的开销，不代表整个端到端服务能被一张图捕获 |
| Async Chunk | 上游交出下游已经能处理的一小段数据，下游就开始工作。Thinker 向 Talker 传中间表示，Talker 向 Code2Wav 传 codec；后一级不必等前一级把整条请求算完 | 缩短首个 PCM 包的等待，也能让不同阶段在后续片段上重叠 |
| 异步输出物化 | 在支持的路径上，把设备到主机的数据拷贝和跨阶段 payload 的整理从 AR 前向热路径上移开。消费者仍要等对应的数据就绪信号 | 减少等待 CPU 整理输出占住下一步计算的时间，不是完全没有同步 |
| Stage Replicas | 某个阶段排队严重时，可以按部署配置为该阶段多配副本，让不同请求分流。公开示例就有 Thinker 一个副本、Talker 和 Code2Wav 各两个副本的配置 | 改善瓶颈阶段的排队与吞吐，不等于把一条请求的同一阶段拆成张量并行 |
| Hot-path cleanup | 这是优化类别，不是统一的开关。例如 Talker 不需要把 Code2Wav 不消费的隐藏状态反复拷到 CPU；新输出路径已接管的 payload 也不应再序列化一遍 | 去掉每步重复的拷贝、组装或序列化，减轻调度与输出开销 |

**Async Chunk 和异步输出不是同一件事。** 前者决定「下游何时拿到第一段可以开始计算的数据」；后者决定「准备这份输出时，是否阻塞下一轮计算」。客户端还要打开流式输出，才能尽早接到生成的 PCM。首包延迟（TTFP）可以按请求发出到首个 PCM 包到达来算；若要衡量用户何时真正听到声音，还要考虑播放器缓冲和首包内的前导静音，不要拿两种口径混比。

回到开头：要是模型不断追加输出，就先看下一步依赖、KV 访存和生成间隔；要是反复更新网格，就先看单步的视觉序列、需要运行的分支和去噪步数。遇到 Qwen3-Omni 这种多阶段模型，再沿着**文本语义 → codec → 波形**找首包到底在等谁。把依赖画清楚后，才知道应该切分、重叠，还是只给最忙的阶段多配一份资源。

## 参考资料

- [Transformer 原论文：因果掩码](https://proceedings.neurips.cc/paper/7181-attention-is-all-you-need.pdf) · [DiT 原论文](https://openaccess.thecvf.com/content/ICCV2023/html/Peebles_Scalable_Diffusion_Models_with_Transformers_ICCV_2023_paper.html) · [Stable Diffusion 3：Rectified Flow Transformer](https://arxiv.org/abs/2403.03206)
- [vLLM-Omni 扩散并行：序列并行](https://docs.vllm.ai/projects/vllm-omni/en/latest/user_guide/diffusion/parallelism/sequence_parallel/) · [CFG 并行](https://docs.vllm.ai/projects/vllm-omni/en/latest/user_guide/diffusion/parallelism/cfg_parallel/) · [扩散并行配置源码](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/vllm_omni/diffusion/data.py#L260-L468)
- [SVDQuant：扩散模型低比特量化](https://proceedings.iclr.cc/paper_files/paper/2025/hash/f34f0630c33be15b8c89426bb8056798-Abstract-Conference.html) · [TeaCache：跨去噪步缓存的示例](https://openaccess.thecvf.com/content/CVPR2025/papers/Liu_Timestep_Embedding_Tells_Its_Time_to_Cache_for_Video_Diffusion_CVPR_2025_paper.pdf)
- [Qwen3-Omni 技术报告](https://arxiv.org/abs/2509.17765) · [vLLM-Omni 三阶段配置](https://github.com/vllm-project/vllm-omni/blob/7e33b86057c3de494c76fabc38f249844efe939b/vllm_omni/model_executor/models/qwen3_omni/pipeline.py#L36-L95) · [语音推理性能优化说明](https://github.com/vllm-project/vllm-omni/blob/7e33b86057c3de494c76fabc38f249844efe939b/docs/design/qwen3_omni_tts_performance_optimization.md) · [异步输出物化设计](https://github.com/vllm-project/vllm-omni/blob/7e33b86057c3de494c76fabc38f249844efe939b/docs/design/feature/omni_async_output_materialization.md) · [阶段副本部署示例](https://github.com/vllm-project/vllm-omni/blob/7e33b86057c3de494c76fabc38f249844efe939b/examples/online_serving/qwen3_omni/README.md#L70-L120)
