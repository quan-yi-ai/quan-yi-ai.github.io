---
title: "从 Prefill、Decode 到 KV Cache：vLLM 和 SGLang 怎么复用前缀？"
description: "从一条请求出发，解释 PD 分离的延迟指标，再分清 KV 的分块存储与跨请求前缀复用。"
tags: [inference, hardware-communication]
sidebar: false
aside: right
outline: [2, 2]
pageClass: asb-reading
editLink: false
lastUpdated: false
---

<div class="asb-story-header">
  <div class="asb-story-breadcrumb"><a href="./index.md">← 返回文章列表</a></div>
  <h1 id="prefill-decode-kv-cache" tabindex="-1">从 Prefill、Decode 到 KV Cache：vLLM 和 SGLang 怎么复用前缀？</h1>
  <p class="asb-story-subtitle"><strong>同一条请求怎样接着生成，不同请求又怎样少算一段前缀？</strong></p>
</div>

一个长 prompt 刚进服务，另一个请求正在逐个生成 token。如果把两者放在一起跑，长 prompt 的计算可能拖慢正在生成的请求。把它们拆到不同的 GPU 上，这个争抢可以缓解，但新问题来了：**前一张卡算好的历史状态，后一张卡怎么拿来接着用？**

这个状态就是 KV Cache。先沿着一条请求看它怎么生成和交接，再看 vLLM 与 SGLang 怎样在显存里存它，以及不同请求有相同前缀时能复用到哪里。

## 1. Prefill 处理已知输入，Decode 逐步扩展它

<strong>Prefill（预填充）</strong>处理的是输入 prompt。它不是 Prefix（前缀）的另一个叫法：Prefix 指一串 token 的开头，可能是一段固定系统提示词，也可能是上一轮对话的历史。Prefill 是处理输入的计算阶段。

输入 token 已经全部知道。虽然因果注意力规定每个位置只能看自己及更早的位置，一次前向仍可以并行处理多个输入位置。模型在每一层为这些位置算出 Key 和 Value。到了输入末尾，通常也拿到了生成第一个输出 token 所需的 logits。

<strong>Decode（解码）</strong>是自回归的：必须先选出一个输出 token，才能用它推进下一步。这里说的是 token，不一定是一个汉字或一个英文单词。处理新位置时，模型计算当前位置的 Query、Key 和 Value，用 Query 读取可见历史的 K/V，并把当前位置的 K/V 追加进缓存。这样就不用为了每个新 token，把旧位置的 K/V 再计算一遍。**缓存省掉的是历史 K/V 的重复计算，不是历史 K/V 的读取。**

为什么常听到「Prefill 偏算力、Decode 偏带宽」？长 prompt 可以把多个位置的计算聚在一起，权重读入后能被更多位置复用，往往更容易吃满算力。低 batch 的 Decode 每一步只给每个请求推进少量 token，读模型权重和历史 KV 的开销往往更显眼。但这不是固定规则：短 prompt、大 batch、长上下文、模型结构和算子实现都可能改变瓶颈。

## 2. PD 分离：减少两类工作互相抢资源，但要搬 KV

<strong>PD 分离</strong>是把 Prefill 和 Decode 分到不同的执行资源。Prefill Worker 处理输入，Decode Worker 接过需要的 KV 数据和请求状态，再接着生成。分离前就有 KV Cache；**分离新增的是跨 Worker 的交接，不是发明了 KV Cache**。Decode Worker 通常要把数据写进自己管理的槽位，不能直接拿对方的本地 GPU 地址来用。

判断拆分有没有用，至少看两个量：

| 指标 | 衡量什么 | 读数时要注意什么 |
| --- | --- | --- |
| TTFT（Time to First Token） | 从发出请求到收到第一个输出 token 的时间 | 客户端口径通常包括排队、网络与服务端处理，不是纯 Prefill 算子时间 |
| TPOT（Time per Output Token） | 去掉第一个输出 token 后，其余输出平均每个 token 用多久 | 单位通常是 ms/token；它是延迟，不是显存或链路带宽，也不是服务端总吞吐 |

例如客户端在 **0.3 秒**收到首 token，**1.1 秒**收到第 9 个也是最后一个 token。剩下 8 个 token 合计用了 0.8 秒，平均 TPOT 是 **100 ms/token**。只有一个输出 token 时，没有其后的间隔，不能用这个算法算 TPOT。平均值也可能掩盖个别停顿，所以关心流式体验时，还可以看相邻输出之间的延迟分布。

拆分后，Decode 不必和长 Prefill 争同一批 GPU，两边也可以选不同的并行方式和批大小。代价是 KV 传输、等待交接和两边负载不均。**首 token 之前发生的开销会影响 TTFT；若首 token 已经发出，之后才等待 KV，就可能先表现为首、次 token 间隔变长。** 所以不能只看某一个阶段变快了没有，也不能说分离一定同时提高吞吐、降低延迟。实际对照应在相同请求分布、并发和资源预算下看 TTFT、TPOT、吞吐和尾延迟。

## 3. 把「放在哪里」和「是否算过」分开

KV Cache 里存的不是「每个字符对应一个向量」。对于这里讨论的常规因果注意力，它存的是**按位置、按层计算出的 K 和 V**。就算两处 token ID 相同，只要前面的序列或位置不同，那里的状态也不能直接互换。

理解缓存管理时，可以分别问两个问题：

1. **分配：这个请求下一段 KV 写到哪里？** 不给每个请求预留足以装下最长序列的一整段连续显存，而是从显存池分配槽位或页。逻辑上相邻 token 的 KV 可以落在不同物理块。引擎通常启动时就划好显存池；「按需」是给请求按需领用池里的位置，不是每步都向 CUDA 新申请一块显存。这样能减少按最大长度预留的浪费，但用块分配时，尾块仍可能留有没填满的位置。
2. **复用：这段前缀以前算过吗？** 如果另一个请求留下的 KV 还在，并且前缀及必要的模型、请求条件匹配，新请求就有机会引用它，只算没有命中的后缀。

两者不是同一项优化。**同一请求的 Decode** 复用自己早先算出的 KV，不需要另一个请求参与；**跨请求的前缀缓存**，才要查「是否还有可共享的那份历史」。请求结束后也不一定立即清空 KV：释放该请求的引用，可保留的前缀可以继续缓存，等池子需要空间时再淘汰。

## 4. vLLM 和 SGLang：物理存储思路相近，查找入口不同

### vLLM：PagedAttention 管块，前缀缓存按内容查块

PagedAttention 让注意力根据块表读取 KV：请求看到的是按顺序排列的逻辑块，但块表可以把它们指向不连续的物理块。<strong>PagedAttention 不是前缀哈希本身</strong>；即使不开跨请求自动前缀缓存，也可以分块管理同一个请求的 KV。

打开自动前缀缓存后，在常见的按完整块匹配的路径里，vLLM 用**父块哈希、当前块的 token ID、必要的额外标识**构成当前块的缓存键。父块部分很重要：当前块里的 token 一样，但之前的前缀不一样，不能把它们当作同一份 KV。命中的块可共享；两个请求分叉后，各自往自己的后缀位置写。活跃引用结束后，缓存块可以先留在池中，空间紧张、块被重新分配时再淘汰。

块大小由版本、配置和后端决定，**16 是下面的例子，不是所有 vLLM 部署的统一默认值**。部分符合条件的混合模型布局还会区分物理块大小与更细的前缀匹配粒度。

### SGLang：Radix Tree 沿 token 前缀找已有槽位

RadixAttention 的前缀缓存可以用压缩前缀树来理解。树里可以把一整段 token ID 存成同一段索引，**不是每个 token 都要建一个节点，也不是树节点本身存放整块 KV 数据**。查找时沿 token 序列匹配，拿到对应的 KV 槽位索引；在一段中间分叉时，可以拆分索引上的节点，而不必复制历史 KV。实际的 KV 仍由显存池和分配器管理。

普通 RadixCache 的页大小为 1 时，可以按 token 粒度匹配；按多 token 页存储的路径会对齐到可缓存的完整页。所以「SGLang 永远按单 token 命中」也不准确。活动请求引用的缓存会被保护，空闲后是否保留以及何时淘汰，由缓存策略和可用空间决定。

### 同样的 19 个共享 token，比较一次

假设两个请求前 **19 个 token** 完全一样，第 20 个开始不同，缓存里已经有可用前缀。在 vLLM 采用 **16-token 块、只按完整块匹配**的示例下，可以命中前 16 个 token；在 SGLang 采用**页大小为 1 的普通 RadixCache**的示例下，可以匹配前 19 个。这说的是**已有 KV 可匹配的长度**，不是保证执行时跳过多少计算；比如有的实现即使完整前缀命中，也需要处理末尾位置来拿下一 token 的 logits。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 660px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大两种 KV 前缀匹配粒度的对照图"><img width="660" height="438" src="../public/diagrams/kv-prefix-match-granularity.svg" alt="两条请求共享前 19 个 token。示例中按完整 16-token 块匹配可以命中 16 个，按单 token 匹配可以命中 19 个。" loading="lazy" /></button></div>
  <figcaption><div align="center">图 1：19 个 token 的共同前缀，在两组示例配置下分别匹配 16 和 19 个。这是粒度差异，不是框架性能排名。</div></figcaption>
</figure>
</div>

在多轮对话或树状分支里，如果分叉常落在块或页的中间，细粒度匹配有机会多复用一小段。如果共享前缀本来就很长而且边界对齐，或者缓存被淘汰、请求落到了没这份缓存的 Worker，实际收益就会不同。要比较两个框架，得固定模型、请求分布、缓存容量和部署方式，再看命中的 token 数及 TTFT，不能仅凭索引是树还是哈希表判高下。

## 5. 回到那条长 prompt：三种「复用」别混在一起

- **一条请求往后生成**：读历史 KV，只为新位置写 KV。
- **另一条请求来了**：查共同前缀，能命中就少算一段 Prefill。
- **同一条请求做 PD 分离**：让 Decode Worker 拿到它需要的 KV；这是跨 Worker 交接，不等于自动能复用上一轮对话。若 Decode 侧已经有可复用的前缀，支持这种协作的实现可以只传缺的那一段，但不能把它当成所有配置的默认行为。

长 prompt 影响正在生成的请求，先看调度和 TTFT／TPOT；同样的前缀反复被计算，再查匹配粒度、淘汰和请求落在哪个 Worker。分清是哪一层的问题，才知道应该调 PD 划分、显存池，还是前缀缓存。

## 参考资料

- [DistServe：分离 Prefill 与 Decode](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin) · [vLLM Benchmark：TTFT 与 TPOT 的口径](https://docs.vllm.ai/en/stable/benchmarking/cli/)
- [PagedAttention 论文](https://arxiv.org/abs/2309.06180) · [vLLM 前缀缓存设计](https://docs.vllm.ai/en/latest/design/prefix_caching/) · [vLLM 分离式 Prefill](https://docs.vllm.ai/en/latest/features/disagg_prefill/)
- [vLLM 缓存块大小的后端解析](https://github.com/vllm-project/vllm/blob/f78f6b8ce773430e1be5a82b33471e3aadbc1f4f/vllm/platforms/interface.py#L797-L829) · [混合 KV 布局的匹配粒度](https://github.com/vllm-project/vllm/blob/f78f6b8ce773430e1be5a82b33471e3aadbc1f4f/vllm/v1/core/kv_cache_utils.py#L824-L905)
- [SGLang 论文：RadixAttention](https://arxiv.org/abs/2312.07104) · [SGLang RadixCache 匹配与页对齐源码](https://github.com/sgl-project/sglang/blob/05a02ef3703c7460afa681dc27940adbc757ab65/python/sglang/srt/mem_cache/radix_cache.py#L408-L461) · [SGLang Decode 侧可选前缀复用](https://github.com/sgl-project/sglang/blob/05a02ef3703c7460afa681dc27940adbc757ab65/python/sglang/srt/disaggregation/decode.py#L1833-L1850)
