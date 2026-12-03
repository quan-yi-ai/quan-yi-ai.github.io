---
title: "NCCL 通信怎么选：从 Ring AllReduce 到对称内存"
description: "分清集合语义、算法、协议与互连，理解对称窗口和单边通信改变了什么。"
tags: [hardware-communication, operators]
sidebar: false
aside: right
outline: [2, 2]
pageClass: asb-reading
editLink: false
lastUpdated: false
---

<div class="asb-story-header">
  <div class="asb-story-breadcrumb"><a href="./index.md">← 返回文章列表</a></div>
  <h1 id="nccl-allreduce-communication" tabindex="-1">NCCL 通信怎么选：从 Ring AllReduce 到对称内存</h1>
  <p class="asb-story-subtitle"><strong>同样是四张卡把数据求和，为什么会选不同的通信路径？</strong></p>
</div>

同一个 TP 组，Decode 每步的 AllReduce 可能只搬一个很小的激活张量，Prefill 一次却要搬很多 token 的数据。同样是求和，前者更怕启动和同步慢，后者更怕带宽吃不满。NCCL 选择的是怎样完成这次求和，不是改了求和的语义。

## 1. 先分清语义、算法、协议和链路

| 层次 | 它回答的问题 | 例子 |
| --- | --- | --- |
| 集合操作 | 输入和输出怎样分布？ | AllReduce 让每个 rank 都拿到全量归约结果；All-to-All 让每个 rank 交换自己的分片。 |
| 算法 | 经过哪些 rank，在哪里汇总？ | Ring、Tree、NVLS、NVLSTree、CollNetDirect／CollNetChain。 |
| 协议 | NCCL 内部怎样组织传输和同步？ | Simple、LL、LL128。并不是每种算法和链路都支持任意组合。 |
| 拓扑与传输 | 数据实际走什么？ | 节点内 NVLink 或支持的 PCIe P2P；节点间可能走 IB/RoCE，也取决于具体插件和网络。 |

逻辑上的 Ring 或 Tree 可以映射到多种物理拓扑；物理 Mesh、模型并行的 DeviceMesh，也不是 NCCL 通信算法名。MoE 的 dispatch 和 combine 是按目的地交换数据，不能因为 TP 常用 AllReduce，就把 MoE 的两次交换也叫归约。

## 2. Ring 和 Tree：一个把带宽摊开，一个缩短通信深度

设 4 个 rank 各有一份长度相同的待求和张量。Ring AllReduce 可以理解成两步：

1. **ReduceScatter**：把每份输入分成 4 块，邻居之间分轮发送和累加。3 轮后，每个 rank 手里有一个已汇总完毕的块。
2. **AllGather**：再沿环传播这 4 个结果块，3 轮后每个 rank 都拿到完整结果。

假设每个 rank 的输入大小是 $B$ 字节，不计协议开销，这个例子每个 rank 向外发送 $2\times3/4\times B$ 字节，也接收同样多。通道和分块可以让多段数据流水起来，不等于每轮都启动一个 GPU kernel、先调用一次拷贝 API，再等 CPU 发下一棒。Ring 常是大消息的带宽基线，也能跨多种拓扑，但这不能推出它一定是推理里最常用的路径；实际服务也可能用框架自己的 AllReduce。

Tree 沿树汇总，再把结果传回去；树的深度随 rank 数增长较慢，NCCL 还可以用双二叉树避免单树内部节点长期成为热点。小消息时，少等几轮可能比追带宽重要。CollNet 系列则利用支持集合操作的网络插件，NVLS 和 NVLSTree 利用具备相应能力的 NVLink SHARP。异构、多节点系统上，本地归约与跨机阶段可以组合；**实现可以跨机，不代表 NVSwitch 替代了网卡**。

## 3. LL、LL128 和 Simple 为什么不能固定选一个？

LL 和 LL128 主要面向降低传输和同步延迟，Simple 常用于追求大消息的有效带宽。实际组合取决于消息字节数、rank 数、拓扑、NCCL 版本、是否存在特定硬件能力及其它可用路径。LL128 尤其不能在平台不支持时强开。Ring 不要求用对称窗口 API 才能运行，但「从不注册 buffer」也不对：普通通信与用户缓冲注册是不同机制，NCCL 还可以用注册优化受支持的路径。

要判断线上选了什么，先在真实 rank 数和拓扑下看默认选择，并对比目标消息大小附近的延迟与带宽。可用 NCCL 的 TUNING 日志及 profiler 观察，在隔离实验里再用 NCCL_ALGO / NCCL_PROTO 限候选做对照；不要把某台机器的分界线写成所有系统的默认值。还要区分独立通信基准跑得多快，和通信同计算重叠后，模型关键路径是否真的缩短。

## 4. 对称内存：用同一个逻辑偏移定位不同 rank 的缓冲

可以把它记成 **「rank + 已注册窗口 + 偏移」**。例如 rank 0 和 rank 1 都登记了一段同用途的缓冲；访问 rank 1 窗口中的偏移 256，就定位到 rank 1 对应的存储，不是把 rank 0 的普通裸指针直接拿到 rank 1 也一定能解引用。在支持的本地访问域里，GPU kernel 可以拿到映射后的远端地址，用 load/store 访问对端数据。NCCL Device API 支持的 LSA（Load/Store Accessible）既包括 NVLink，也包括部分具备 CUDA P2P 的 PCIe 拓扑；跨网有 GIN 等另外的访问机制，不能把普通本地 load/store 延伸成任意跨机访问。

**对称内存提供的是寻址与注册条件，不是 AllReduce 算法。** 专用 kernel 可以直接读对应 peer 的缓冲来归约、减少中间转发；另一些实现会选择其他分块或传输路径，并非一律一次 kernel、没有拷贝、没有 CPU 代理。要区分三个概念：

| 概念 | 改变了什么 |
| --- | --- |
| 对称窗口 | 数据在哪、设备怎样找到它。 |
| NVLink SHARP／NVLS | 在硬件和拓扑允许时，把支持的归约工作放到 NVLink 域的网络能力上，减少 GPU 侧承担的归约工作。 |
| Copy Engine（CE） | 在支持的路径上，把数据搬运交给复制引擎；和硬件做加法不是一件事。 |

记在笔记里的 Ring「16–32 个 SM」或对称路径「少于 6 个 SM」，没有对应的 GPU、消息尺寸和 kernel 跟踪就不能当通用参数。SM/CTA 使用取决于算法、通道和实现；NVLS 卸载某段归约也不等于端到端没有 GPU kernel。大消息究竟哪种快，同样要测，不能只按是否对称下结论。

## 5. 单边 All-to-All：不配对 Receive，不等于不等数据

这里的单边、双边说的是**谁发起操作**，不是数据只能向一个方向走。

- **双边 Send/Recv**：A 发给 B 时，B 也提交匹配的接收，例如 ncclSend 和 ncclRecv。一次 All-to-All 可以把多组发送和接收成组提交。
- **单边 Put/Get**：A 可以主动写入 B 已注册、提前留好位置的缓冲（Put），或在相应 API 下主动读远端（Get），对端不必为每条消息提交匹配的 Receive。以 NCCL 的 ncclPutSignal 为例，发送方写入远端并发出信号，接收方仍需确认信号或用相应同步，等数据就绪后才能读。双方也都可以同时发起 Put。

这正好接上 MoE 的 dispatch：如果已有每个来源 rank 的目标槽位，发送方可以直接把 token 写到对应位置。接收方还需要知道有效数量、目的专家，以及数据什么时候可用；**单边解决的是怎么到达，不替代路由、布局、缓冲复用和完成同步**。这些上层步骤见 [MoE 的 TP、EP 与 DeepEP](./moe-tp-ep-deepep.md)。

## 参考资料

- [NCCL：集合操作](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html) · [NCCL_ALGO 与 NCCL_PROTO](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html#nccl-algo) · [NVIDIA NCCL 双二叉树说明](https://developer.nvidia.com/blog/massively-scale-deep-learning-training-nccl-2-4/)
- [NCCL Device API：LSA、Multimem 和 GIN](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/deviceapi.html) · [NCCL 用户缓冲与窗口注册](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/bufferreg.html)
- [NCCL 点对点文档：双边和单边示例](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/p2p.html)
