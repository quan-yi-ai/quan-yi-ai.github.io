---
title: "MoE 的 TP、EP 与 DeepEP：一个 token 怎样跑完专家层？"
description: "沿一个 token 解释共享专家、权重切分、两次通信与 DeepEP 的数据布局。"
tags: [operators, inference, hardware-communication]
sidebar: false
aside: right
outline: [2, 2]
pageClass: asb-reading
editLink: false
lastUpdated: false
---

<div class="asb-story-header">
  <div class="asb-story-breadcrumb"><a href="./index.md">← 返回文章列表</a></div>
  <h1 id="moe-tp-ep-deepep" tabindex="-1">MoE 的 TP、EP 与 DeepEP：一个 token 怎样跑完专家层？</h1>
  <p class="asb-story-subtitle"><strong>先找专家，再弄清楚权重在哪、token 要去哪。</strong></p>
</div>

一个 token 本来在 GPU 0，Router 选中了专家 1 和专家 5。两张卡如果各放一部分完整专家，就要把 token 送到远端专家；如果两张卡各放每个专家的一半，它们就一起算两个专家，再把各自的部分和相加。先用这两张卡分清谁在算什么，再把专家移到另一台机器，看看同一个 token 为什么不一定要在跨机链路上发两份。

## 1. Transformer Block 里，MoE 替换的是 FFN

以 DeepSeek-V3 的 MoE 层为例，MLA 负责注意力，后面的 FFN 用 MoE。输入到 FFN 的同一个 token 走两条支路：

- **路由专家**：Router 算出各专家的分数，从路由专家中选 Top-K，再给选中的专家输出配上组合权重。选谁和输出乘多大是两件事；在 DeepSeek-V3，负载均衡 bias 用于选择，组合权重来自不加该 bias 的原始亲和分数，再归一化。
- **共享专家**：每个 token 都经过，不参加路由专家的 Top-K 竞争。共享专家的输出加到路由专家的加权输出上，随后接回残差。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 660px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大示意图"><img width="660" height="300" src="../public/diagrams/moe-block-shared-routed.svg" alt="图 1：DeepSeek-V3 的 MoE 路径简图。共享专家总会执行，Top-K 只在路由专家里选。" loading="lazy" /></button></div>
  <figcaption><div align="center">图 1：DeepSeek-V3 的 MoE 路径简图。共享专家总会执行，Top-K 只在路由专家里选。</div></figcaption>
</figure>
</div>

DeepSeek-V3 的 MoE 层有 **1 个共享专家、256 个路由专家，每个 token 选择 8 个路由专家**。这样，专家参数总量可以很大，每个 token 却只计算其中一部分。说「相近计算预算下可以容纳更多参数」是指结构上的机会，不等于同延迟、同吞吐或同显存：所有权重仍要有地方放，还有路由、通信和负载不均的成本。

### Router、GEMM 和通信不一定用同一种精度

| 环节 | DeepSeek-V3 报告与 DeepEP V1 示例的口径 |
| --- | --- |
| Router | 技术报告把门控列为保留 BF16／FP32 等原精度的组件，没有规定所有 Router 路径一律 FP32。投影、分数与 Top-K 也可以分别有不同精度。 |
| Dispatch | 报告的 FP8 训练方案把专家 up-projection 的输入激活先量化再发；DeepEP V1 benchmark 同样有 FP8 dispatch 示例。除了激活，还要携带尺度和必要元数据。 |
| 专家 GEMM | 大量线性运算使用 FP8 混合精度；乘法输入、累加和输出的精度是不同的事。 |
| Combine | 报告的训练方案与该 DeepEP V1 示例用 BF16 回传，不表示所有框架、所有版本只能用 BF16。 |

先量化再发，发送的是 FP8 激活加尺度；如果到了接收端才量化，链路上搬的仍是原精度的数据。量化是否划算，还要算量化开销、元数据和精度影响。

## 2. 两张卡、八个专家：TP 切专家内部，EP 切专家集合

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 660px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大示意图"><img width="660" height="325" src="../public/diagrams/moe-tp-vs-ep-two-gpu.svg" alt="图 2：两张卡放八个路由专家。TP 每卡放每个专家的一部分；EP 每卡放四个完整专家。" loading="lazy" /></button></div>
  <figcaption><div align="center">图 2：两张卡放八个路由专家。TP 每卡放每个专家的一部分；EP 每卡放四个完整专家。</div></figcaption>
</figure>
</div>

### 纯 TP：算同一批 token，但每张卡只算专家的一部分

以常见的 SwiGLU FFN 切法为例，up/gate 投影按输出通道切，down 投影沿相同的中间通道切输入。各 rank 在本地算自己的 up/gate、SwiGLU 和 down 部分，最后把 down 的部分和合起来。输入已在 TP 组各 rank 上时，**不用为每个 token 再做一次按专家目的地的 All-to-All**。两张卡都拿到相同 token 和路由决定，然后各算专家 1、专家 5 的各自切片。输出通常用 AllReduce 求和；若输出也按序列分布，可用 ReduceScatter 等相应实现。

同一批路由分到 TP 切片后，rank 间工作通常更整齐，但专家间 token 数仍会不均。TP 越大，专家矩阵越窄，不是「所有 GEMM 都把 K 切小」：**up/gate 缩的是输出维度，down 缩的才是归约维度 K**。切片过窄会影响 GEMM 效率，通信也可能越来越显眼。

### 纯 EP：token 去找专家，专家算完再把结果送回来

GPU 0 放专家 0–3，GPU 1 放专家 4–7。若 token 原本在 GPU 0 且路由到专家 1、专家 5，专家 1 在本地算；dispatch 只需把远端需要的激活发到 GPU 1。专家算完，需要把结果按来源和路由映射汇总到原 token 的输出位置。合并时必须保留每条路由的组合权重；具体实现可以在发送前先做本地的部分汇总，不要求把每个专家的输出原样传回。两次通信是 **dispatch 和 combine**，不是把同一份结果做两次 AllReduce；实际通常是动态、不等长的 All-to-All 式交换，可以由专用 kernel 实现。

EP 保留更完整的专家 GEMM，适合把大量专家分散到多卡。代价是每个专家的 GEMM 行数由真正路由到它的 token 决定。小 batch 或路由倾斜时，一些卡可能很忙，另一些卡几乎没活。**global batch 小于 EP 大小并不意味着不能运行**：一个序列的 Prefill 可以有很多 token，一个 token 也可路由到多个专家。更该看每轮有效 token、各专家分到的行数、活跃 rank 数，以及最慢 rank 的耗时。

### TP 和 EP 一起用，或者 Attention 用 DP

如果确实为同一个 MoE FFN 设 **专家内 TP4 × EP8**，可以理解成 8 个专家分组，每组有 4 个 rank 共同算专家切片。沿 EP 维度交换 token，沿专家内 TP 维度合并部分结果。不要把它和「Attention TP4 / MoE EP8」混成同一种布局：同一批 GPU 可以在 Attention 和 MoE 使用不同的分组方式。若 Attention 侧用 DP，不同 rank 或副本先处理各自的请求/token；进入 MoE 后，再按专家位置交换这些激活，这就是常说的 DP Attention + EP MoE。

选型不能用「想降 TTFT 就选 TP」一刀切。跨机、小 batch 时，EP 的发送启动和稀疏小 GEMM 可能是负担；大 token 批次、专家规模大或具备快互连时，EP 的完整 GEMM 可能更划算。固定资源和负载，分别看 [TTFT、TPOT](./llm-performance-metrics.md)、吞吐和通信占比，再决定怎么配。

## 3. 共享专家的权重一定每张卡都有吗？

**共享的是计算规则：每个 token 都要算它。不规定物理放在哪张卡。** 常见做法和代价不同：

| 放置方式 | token 怎么算共享专家 |
| --- | --- |
| 本地复制 | 原本拥有该 token 的 rank 就地算，不为共享分支额外跨卡发激活；代价是多份权重。不要在多个副本算出同一输出后重复相加。 |
| 在计算组内按 TP 切片 | 组内 rank 协同执行共享 FFN，再归约部分结果，切片不等于复制整份。 |
| 当作总被选中的逻辑专家，单独部署或放多个副本 | token 随路由数据发到承载 rank，必要时把总是热门的共享专家分摊到多个物理副本。 |

两个真实例子：DeepSeek-V3 的参考推理代码给路由专家按 rank 分组，共享 MLP 则用列并行和行并行切片，独立归约，再把共享结果和路由结果相加；技术报告里的生产 **Decode** 则把共享专家当作每次都选中的第 9 个专家，与冗余专家一起部署到专门的一部分 GPU 上。报告说 320 卡里有 64 卡承载**共享和冗余专家合计**，不能把这 64 张都算成共享专家。普通路由专家的热点副本和重放置见 [EPLB](./eplb-expert-parallel-load-balancing.md)。

## 4. DeepEP V1：Normal 和 Low Latency 针对两类工作

保留前面的路由结果，**只改专家摆放**：token 仍在源节点 A，这次把专家 1、5 分别放到另一台机器的 B0、B1 两张卡上。现在两个专家都要吃同一份激活。问题变成：一定要跨机发两份，还是可以只发到节点 B，再由节点内链路分给两张卡？下面比较的是 DeepEP V1 的两条路径，不是 DP+EP 的通用规定。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 660px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大示意图"><img width="660" height="315" src="../public/diagrams/deepep-v1-delivery-paths.svg" alt="图 3：跨节点示意。Normal 可先跨机发一份再节点内分发；早期 Low Latency 路径直达目标 rank。" loading="lazy" /></button></div>
  <figcaption><div align="center">图 3：跨节点示意。Normal 可先跨机发一份再节点内分发；早期 Low Latency 路径直达目标 rank。</div></figcaption>
</figure>
</div>

- **Normal（常用于训练或 Prefill）**：跨节点时，按目标节点归并，再经高速网卡 RDMA 发给目标节点上的中转 rank，接着通过节点内 NVLink 分发给真正承载专家的 GPU。在刚才的摆法里，跨机链路可以只送一份 token 数据，到节点 B 后再分给 B0、B1。同一目标 rank 上命中两个专家，也不必为跨 rank 传输复制两份激活，但本地仍要计算这两个专家。
- **Low Latency（常用于 Decode）**：如果这一轮只发少量 token，等中转也可能影响延迟。早期 V1 跨机例子用 RDMA 直接发给目标 rank，在这个摆法里就是直接送给 B0、B1，少一层中转。后来 V1 也补了可用时的节点内 NVLink P2P 路径。节点内 GPU 互连和 GPU 到本地网卡的 PCIe、跨节点 RDMA 是不同层，不能把三者当成同一段链路，也不能把任意 PCIe 拓扑当成这套 kernel 的通用替代。文档里 **128 tokens** 是一组 benchmark 的配置，不是所有版本的切换阈值。

## 5. Rank-major 和 Expert-major：描述的是缓冲怎么排

刚才那份激活到了 B0，仍然要交给专家 1。B0 同时还会收到别的 rank 为它的其他专家发来的 token：通信可以按来源 rank 放，Grouped GEMM 却要让同一个专家的输入放在一起。下面另取接收卡上的两个本地专家 E0、E1，具体看同一批记录怎样换顺序。来自 R0 的 T0、T2 发给 E0，T1 发给 E1；来自 R1 的 T4 发给 E0，T5 发给 E1。若每个分组固定三个槽，同样的记录可以这样组织：

| 布局 | 槽位示意 | 下游为什么关心 |
| --- | --- | --- |
| 按来源 rank 分组（rank-major） | R0：[T0，T1，T2]；R1：[T4，T5，空] | 容易按对端领用或回收一段通信缓冲。 |
| 按本地专家分组（expert-major） | E0：[T0，T2，T4]；E1：[T1，T5，空] | 同一专家的输入相邻，便于 grouped GEMM。 |

这里的空槽只是固定容量或对齐占位，不是一个 token。一个 token 命中多个本地专家时，链路上可只发一次，GEMM 视图中仍可能出现多条路由记录。实际 buffer 还可以是「先专家、再来源 rank」，或接收后重排；上表用来读布局，不是给所有 DeepEP 版本规定 ABI。Combine 还要保留来源位置，才能把专家结果送还正确的 token。

把整个过程串起来：**模型决定选谁，权重布局决定去哪，通信布局决定怎么搬，GEMM 布局决定怎么算。** 通信 API 的双边、单边以及 NCCL 的 AllReduce 算法另见 [NCCL 通信](./nccl-allreduce-communication.md)。

## 参考资料

- [DeepSeek-V3 技术报告 §2 与架构原图](https://arxiv.org/html/2412.19437#S2) · [§3：跨节点通信、混合精度与推理部署](https://arxiv.org/html/2412.19437#S3)
- [DeepSeek-V3 参考推理代码](https://github.com/deepseek-ai/DeepSeek-V3/blob/main/inference/model.py)
- [DeepEP V1.2.1 文档](https://github.com/deepseek-ai/DeepEP/tree/v1.2.1) · [V1 Low Latency 的 NVLink 支持](https://github.com/deepseek-ai/DeepEP/pull/173) · [DeepEP 当前接口](https://github.com/deepseek-ai/DeepEP)
