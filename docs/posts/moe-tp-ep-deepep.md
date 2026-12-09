---
title: "MoE 并行：TP、EP、DP+EP 与 DeepEP"
description: "用同一个 token 对比专家权重切片、跨节点派发与返回，再拆开 DeepEP 的通信路径。"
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
  <h1 id="moe-tp-ep-deepep" tabindex="-1">MoE 并行：TP、EP、DP+EP 与 DeepEP</h1>
</div>

同一个 token 选中了专家 E1 和 E5。<strong>张量并行（TP）</strong>把每个专家拆到多张卡，卡之间需要汇总部分结果；<strong>专家并行（EP）</strong>把不同专家放到不同卡，需要把 token 激活发给专家，再把结果送回来。两者也能一起用；要看通信搬什么，先看权重怎么摆。

## 1. Transformer Block 里，MoE 替换的是 FFN

以 DeepSeek-V3 的 MoE 层为例，MLA 负责注意力，后面的 FFN 用 MoE。输入到 FFN 的同一个 token 走两条支路：

- **路由专家**：Router 算出各专家的分数，从路由专家中选 Top-K，再给选中的专家输出配上组合权重。选谁和输出乘多大是两件事；在 DeepSeek-V3，负载均衡 bias 用于选择，组合权重来自不加该 bias 的原始亲和分数，再归一化。
- **共享专家**：每个 token 都经过，不参加路由专家的 Top-K 竞争。共享专家的输出加到路由专家的加权输出上，随后接回残差。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure asb-figure--source" style="--asb-figure-width: 690px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：DeepSeek-V3 论文架构图：左侧 Transformer Block，右上是含共享和路由专家的 DeepSeekMoE，右下是 MLA"><img width="1687" height="1357" src="../public/images/figures/moe-original/deepseek-v3-basic-architecture.png" alt="DeepSeek-V3 论文架构图：左侧 Transformer Block，右上是含共享和路由专家的 DeepSeekMoE，右下是 MLA" loading="lazy" /></button></div>
  <figcaption><div align="center">图 1：看右上角的 DeepSeekMoE。绿色共享专家绕过 Top-K，蓝色路由专家按 Router 选择后加权。图源：<a href="https://arxiv.org/html/2412.19437v2#S2.F2">DeepSeek-V3 技术报告图 2</a>。</div></figcaption>
</figure>
</div>

DeepSeek-V3 的 MoE 层有 **1 个共享专家、256 个路由专家，每个 token 选择 8 个路由专家**。这样，专家参数总量可以很大，每个 token 却只计算其中一部分。说「相近计算预算下可以容纳更多参数」是指结构上的机会，不等于同延迟、同吞吐或同显存：所有权重仍要有地方放，还有路由、通信和负载不均的成本。

## 2. 两张卡、八个专家：TP 切专家内部，EP 切专家集合

| 布局 | GPU 0 的专家权重 | GPU 1 的专家权重 | 本例的跨卡数据 |
| --- | --- | --- | --- |
| TP2 | E0–E7 的第一片 | E0–E7 的第二片 | E1、E5 各自的输出部分和 |
| EP2 | 完整 E0–E3 | 完整 E4–E7 | E5 所需的 token 激活，以及 E5 的输出 |

### 纯 TP：算同一批 token，但每张卡只算专家的一部分

以常见的 SwiGLU FFN 切法为例，up/gate 投影按输出通道切，down 投影沿相同的中间通道切输入。各 rank 在本地算自己的 up/gate、SwiGLU 和 down 部分，最后把 down 的部分和合起来。输入已在 TP 组各 rank 上时，**不用为每个 token 再做一次按专家目的地的 All-to-All**。两张卡都拿到相同 token 和路由决定，然后各算专家 1、专家 5 的各自切片。输出通常用 AllReduce 求和；若输出也按序列分布，可用 ReduceScatter 等相应实现。

同一批路由分到 TP 切片后，rank 间工作通常更整齐，但专家间 token 数仍会不均。TP 越大，专家矩阵越窄，不是「所有 GEMM 都把 K 切小」：**up/gate 缩的是输出维度，down 缩的才是归约维度 K**。切片过窄会影响 GEMM 效率，通信也可能越来越显眼。

### 纯 EP：token 去找专家，专家算完再把结果送回来

GPU 0 放专家 0–3，GPU 1 放专家 4–7。若 token 原本在 GPU 0 且路由到专家 1、专家 5，专家 1 在本地算；dispatch 只需把远端需要的激活发到 GPU 1。专家算完，需要把结果按来源和路由映射汇总到原 token 的输出位置。合并时必须保留每条路由的组合权重；具体实现可以在发送前先做本地的部分汇总，不要求把每个专家的输出原样传回。两次通信是 **dispatch 和 combine**，不是把同一份结果做两次 AllReduce；实际通常是动态、不等长的 All-to-All 式交换，可以由专用 kernel 实现。

EP 保留更完整的专家 GEMM，适合把大量专家分散到多卡。代价是每个专家的 GEMM 行数由真正路由到它的 token 决定。小 batch 或路由倾斜时，一些卡可能很忙，另一些卡几乎没活。**global batch 小于 EP 大小并不意味着不能运行**：一个序列的 Prefill 可以有很多 token，一个 token 也可路由到多个专家。更该看每轮有效 token、各专家分到的行数、活跃 rank 数，以及最慢 rank 的耗时。

### TP 和 EP 一起用，或者 Attention 用 DP

**专家内 TP4 × EP8** 表示 8 个专家分组，每组 4 个 rank 共同算专家切片：沿 EP 维度交换 token，沿专家内 TP 维度合并部分结果。这不同于 Attention TP + MoE EP（NVIDIA 指南记作 TEP）；后者说的是 Attention 和 MoE 各自采用什么布局。

### 两台节点，每台两张卡：Attention DP4 + MoE EP4

四张卡在 Attention 阶段各自处理一批请求，持有同一套 Attention 权重；在 MoE 阶段复用这四张卡，但每卡只放两个完整路由专家。这就是 **Attention DP + MoE EP**，[NVIDIA TensorRT-LLM 指南](https://nvidia.github.io/TensorRT-LLM/latest/developer-guide/moe-perf-guide.html)记作 DEP。这里的 DP4 和 EP4 描述同一批 GPU 在两个阶段的分工，**不是 DP4 × EP4 共 16 张卡**。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 744px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：两台节点各两张 GPU；GPU 0 的 token 在本地运行 Attention 和专家 E1，远端 GPU 2 算 E5 后返回"><img width="744" height="324" src="../public/diagrams/moe-attention-dp4-ep4-two-nodes.svg" alt="两台节点各两张 GPU；GPU 0 的 token 在本地运行 Attention 和专家 E1，远端 GPU 2 算 E5 后返回" loading="lazy" /></button></div>
  <figcaption><div align="center">图 2：假定路由器选中 E1 和 E5。只画这一枚 token 的跨机交换；同一 EP 组里的其他 token 可走别的路径。</div></figcaption>
</figure>
</div>

GPU 0 的 token 先在本地做 Attention 和 Router；E1 本地算，E5 所需激活发到节点 B 的 GPU 2。E5 算完把输出送回 GPU 0，再按路由权重合并。图中的 EP 交换按目的地派发，不是把 Attention 的 KV Cache 复制到专家卡。真实规模下，[DeepSeek 发布的推理配置](https://github.com/deepseek-ai/open-infra-index/blob/main/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md#large-scale-cross-node-expert-parallelism-ep)给出了 Decode 的 MLA DP144 与路由专家 EP144，对应 18 台 × 8 GPU；那份运行配置与技术报告中的早期部署方案不是同一配置。

DP+EP 也不保证更快。跨机、小 batch 时，EP 的通信启动和稀疏小 GEMM 可能更贵；固定同一负载，分别看 [TTFT、TPOT](./llm-performance-metrics.md)、吞吐和通信耗时。

## 3. 共享专家的权重一定每张卡都有吗？

**共享的是计算规则：每个 token 都要算它。不规定物理放在哪张卡。** 常见做法和代价不同：

| 放置方式 | token 怎么算共享专家 |
| --- | --- |
| 本地复制 | 原本拥有该 token 的 rank 就地算，不为共享分支额外跨卡发激活；代价是多份权重。不要在多个副本算出同一输出后重复相加。 |
| 在计算组内按 TP 切片 | 组内 rank 协同执行共享 FFN，再归约部分结果，切片不等于复制整份。 |
| 当作总被选中的逻辑专家，单独部署或放多个副本 | token 随路由数据发到承载 rank，必要时把总是热门的共享专家分摊到多个物理副本。 |

两个真实例子：DeepSeek-V3 的参考推理代码给路由专家按 rank 分组，共享 MLP 则用列并行和行并行切片，独立归约，再把共享结果和路由结果相加；技术报告里的生产 **Decode** 则把共享专家当作每次都选中的第 9 个专家，与冗余专家一起部署到专门的一部分 GPU 上。报告说 320 卡里有 64 卡承载**共享和冗余专家合计**，不能把这 64 张都算成共享专家。普通路由专家的热点副本和重放置见 [EPLB](./eplb-expert-parallel-load-balancing.md)。

## 4. DeepEP V1：Normal 和 Low Latency 针对两类工作

现在保持 E1、E5 的路由决定不变，但把两者都放到节点 B：E1 在 B0，E5 在 B1。节点 A 的源卡 A0 如何送同一份激活？下面比较 [DeepEP V1](https://github.com/deepseek-ai/DeepEP/tree/v1.2.1) 两条路径。**DeepEP 是通信库，DP+EP 是并行布局**；同一个布局可以选择不同的通信实现。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 744px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：DeepEP V1 跨机 Dispatch：同样两台节点各两卡，Normal 发送一份后机内分发，早期 Low Latency 分别直发目标卡"><img width="744" height="384" src="../public/diagrams/deepep-two-node-dispatch-comparison.svg" alt="DeepEP V1 跨机 Dispatch：同样两台节点各两卡，Normal 发送一份后机内分发，早期 Low Latency 分别直发目标卡" loading="lazy" /></button></div>
  <figcaption><div align="center">图 3：同一源 token、同一对目标专家，仅比较这个摆放下的 Dispatch。Normal 的 B0 是示意中转卡，不是所有拓扑的固定配置。</div></figcaption>
</figure>
</div>

- **Normal（常用于训练或 Prefill）**：跨节点时，按目标节点归并，再经高速网卡 RDMA 发给目标节点上的中转 rank，接着通过节点内 NVLink 分发给真正承载专家的 GPU。在刚才的摆法里，跨机链路可以只送一份 token 数据，到节点 B 后再分给 B0、B1。同一目标 rank 上命中两个专家，也不必为跨 rank 传输复制两份激活，但本地仍要计算这两个专家。
- **Low Latency（常用于 Decode）**：如果这一轮只发少量 token，等中转也可能影响延迟。早期 V1 跨机例子用 RDMA 直接发给目标 rank，在这个摆法里就是直接送给 B0、B1，少一层中转。后来 V1 也补了可用时的节点内 NVLink P2P 路径。节点内 GPU 互连和 GPU 到本地网卡的 PCIe、跨节点 RDMA 是不同层，不能把三者当成同一段链路，也不能把任意 PCIe 拓扑当成这套 kernel 的通用替代。文档里 **128 tokens** 是一组 benchmark 的配置，不是所有版本的切换阈值。

### Router、GEMM 和通信不一定用同一种精度

| 环节 | DeepSeek-V3 报告与 DeepEP V1 示例的口径 |
| --- | --- |
| Router | 技术报告把门控列为保留 BF16／FP32 等原精度的组件，没有规定所有 Router 路径一律 FP32。投影、分数与 Top-K 也可以分别有不同精度。 |
| Dispatch | 报告的 FP8 训练方案把专家 up-projection 的输入激活先量化再发；DeepEP V1 benchmark 同样有 FP8 dispatch 示例。除了激活，还要携带尺度和必要元数据。 |
| 专家 GEMM | 大量线性运算使用 FP8 混合精度；乘法输入、累加和输出的精度是不同的事。 |
| Combine | 报告的训练方案与该 DeepEP V1 示例用 BF16 回传，不表示所有框架、所有版本只能用 BF16。 |

先量化再发，发送的是 FP8 激活加尺度；如果到了接收端才量化，链路上搬的仍是原精度的数据。量化是否划算，还要算量化开销、元数据和精度影响。

## 5. Rank-major 和 Expert-major：描述的是缓冲怎么排

刚才那份激活到了 B0，仍然要交给专家 1。B0 同时还会收到别的 rank 为它的其他专家发来的 token：通信可以按来源 rank 放，Grouped GEMM 却要让同一个专家的输入放在一起。下面另取接收卡上的两个本地专家 E0、E1，具体看同一批记录怎样换顺序。来自 R0 的 T0、T2 发给 E0，T1 发给 E1；来自 R1 的 T4 发给 E0，T5 发给 E1。若每个分组固定三个槽，同样的记录可以这样组织：

| 布局 | 槽位示意 | 下游为什么关心 |
| --- | --- | --- |
| 按来源 rank 分组（rank-major） | R0：[T0，T1，T2]；R1：[T4，T5，空] | 容易按对端领用或回收一段通信缓冲。 |
| 按本地专家分组（expert-major） | E0：[T0，T2，T4]；E1：[T1，T5，空] | 同一专家的输入相邻，便于 grouped GEMM。 |

这里的空槽只是固定容量或对齐占位，不是一个 token。一个 token 命中多个本地专家时，链路上可只发一次，GEMM 视图中仍可能出现多条路由记录。实际 buffer 还可以是「先专家、再来源 rank」，或接收后重排；上表用来读布局，不是给所有 DeepEP 版本规定 ABI。Combine 还要保留来源位置，才能把专家结果送还正确的 token。

[NCCL 通信](./nccl-allreduce-communication.md)另讲了双边和单边通信、集合算法，以及它们与物理互连的关系。

## 参考资料

- [DeepSeek-V3 技术报告 §3：跨节点通信、混合精度与推理部署](https://arxiv.org/html/2412.19437v2#S3)
- [DeepSeek-V3 参考推理代码](https://github.com/deepseek-ai/DeepSeek-V3/blob/main/inference/model.py)
- [DeepEP V1 Low Latency 的 NVLink 支持](https://github.com/deepseek-ai/DeepEP/pull/173) · [DeepEP 当前接口](https://github.com/deepseek-ai/DeepEP)
