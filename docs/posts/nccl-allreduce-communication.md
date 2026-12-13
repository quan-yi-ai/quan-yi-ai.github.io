---
title: "NCCL 集合通信与算法选择"
description: "分清集合语义、算法、协议与互连，理解对称窗口和单边通信改变了什么。"
tags: [hardware-communication]
sidebar: false
aside: right
outline: [2, 3]
pageClass: asb-reading
editLink: false
lastUpdated: false
---

<div class="asb-story-header">
  <div class="asb-story-breadcrumb"><a href="./index.md">← 返回文章列表</a></div>
  <h1 id="nccl-allreduce-communication" tabindex="-1">NCCL 集合通信与算法选择</h1>
</div>

在同一个 TP 组里，Decode 和 Prefill 都可能调用 AllReduce。小消息常先受启动和同步开销限制，大消息更看有效带宽。NCCL 为什么会给两次求和选不同的算法？先把数据要去哪、谁和谁传、走哪条链路分开。

## 1. 先分清语义、算法、协议和链路

| 层次 | 它回答的问题 | 例子 |
| --- | --- | --- |
| 集合操作 | 输入和输出怎样分布？ | AllReduce 让每个 rank 都拿到全量归约结果；All-to-All 让每个 rank 给不同目的 rank 发不同分片，并收齐各个来源给自己的分片。 |
| 算法 | 经过哪些 rank，在哪里汇总？ | Ring、Tree、NVLS、NVLSTree、CollNetDirect／CollNetChain、PAT。 |
| 协议 | NCCL 内部怎样组织传输和同步？ | Simple、LL、LL128。并不是每种算法和链路都支持任意组合。 |
| 拓扑与传输 | 数据实际走什么？ | 节点内 NVLink 或支持的 PCIe P2P；节点间可能走 IB/RoCE，也取决于具体插件和网络。 |

逻辑上的 Ring 或 Tree 可以映射到多种物理拓扑；物理 Mesh、模型并行的 DeviceMesh，也不是 NCCL 通信算法名。MoE 的 dispatch 和 combine 是按目的地交换数据，不能因为 TP 常用 AllReduce，就把 MoE 的两次交换也叫归约。

### 通信域初始化与第一次 AllReduce {#communicator-first-allreduce}

以一个有 4 张 GPU 的 TP 组为例。先把三个问题分开：**通信域决定谁参加，Ring 或 Tree 决定参与者按什么顺序协作，传输连接决定相邻的 rank 怎样交换数据。** 它们不是一回事。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 660px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大 NCCL 建连流程图"><img width="660" height="310" src="../public/diagrams/nccl-setup-data-path.svg" alt="NCCL 双泳道：Host 通过 bootstrap 交换 rank 和连接信息，建连后将连接描述拷到 GPU。运行时 GPU 按描述执行归约，张量走 GPU P2P 或网络传输。" loading="lazy" /></button></div>
  <figcaption>从通信域到 AllReduce。Bootstrap 交换初始化信息，H2D 同步连接描述，真正的张量走传输路径。三种流量不要混在一起看。</figcaption>
</figure>
</div>

1. **创建通信域：先定哪四张卡参加。** 框架先划分 TP 组。以每卡一个进程为例，其中一个进程调用 `ncclGetUniqueId()`，通过上层的 Store 或 MPI 把 ID 分给组员。各进程选择自己的 CUDA device，再以同一 ID、相同的组大小和各自的组内 rank 调用 `ncclCommInitRank()`。组内 rank 不一定等于机器上的设备编号，更不是最终的 Ring 次序。
2. **Bootstrap：让进程找到彼此并交换初始化信息。** NCCL 用引导通道交换 rank 的身份和连接所需的信息，例如本地 GPU、节点和网络端点的信息。即使日志里出现 bootstrap ring，它也不是接下来搬业务张量的 AllReduce ring。
3. **规划路径并准备连接：确定谁跟谁传、通过什么传。** NCCL 探测 GPU、NVLink、PCIe 和网卡等，结合各 rank 的信息，构造 Ring、Tree 等候选路径，再安排到多个 channel（可并行工作的逻辑通道）上。需要互通的邻居会准备 send/recv 端点，按拓扑使用 GPU P2P、共享内存或网络等传输机制。逻辑邻居不一定物理直连，通信域内也不是每一对 rank 都需要为 AllReduce 建数据连接。启用运行时建连时，一些连接可以留到首次使用相应路径时再建。
4. **写入 GPU 连接状态：不是再建一条链。** 以常规连接路径为例，Host 建好端点后，把 GPU 执行所需的连接描述（`ncclConnInfo`）拷到设备端，包括缓冲区地址和同步状态的引用。源码里看到的这次 H2D 是复制描述，不是在搬 AllReduce 的输入。
5. **调用 AllReduce，张量才开始走数据路径。** 各 rank 按一致的集合操作顺序提交 `ncclAllReduce(..., comm, stream)`。NCCL 根据本次操作和消息大小，从可用路径中选择算法、协议和通道，在 CUDA stream 上执行。比如同机 P2P 可由 GPU 访问对端显存；跨机的经典路径可能由 Host proxy 推进网卡操作，支持 GPUDirect RDMA 时，网卡可直接读写 GPU 显存，不必让张量经 CPU 内存中转。API 返回不代表 GPU 已完成：同一条 stream 上的后续算子按顺序执行，跨 stream 则要用事件等方式建立依赖。

所以，**Host 和 Device 确实都要准备，但不是分别建两套数据链**。接下来假设 NCCL 选了 Ring，看真正开始传以后，四张卡怎样分轮归约和传播结果。

## 2. Ring、Tree 与网络归约

设 4 个 rank 各有一份长度相同的待求和张量。Ring AllReduce 可以理解成两步：

1. **ReduceScatter**：把每份输入分成 4 块，邻居之间分轮发送和累加。3 轮后，每个 rank 手里有一个已汇总完毕的块。
2. **AllGather**：再沿环传播这 4 个结果块，3 轮后每个 rank 都拿到完整结果。

这 6 轮是算法上的逻辑步骤。通道和分块可以让多段数据流水起来，不等于每轮都启动一个 GPU kernel、先调用一次拷贝 API，再等 CPU 发下一棒。Ring 常是大消息的带宽基线，也能跨多种拓扑，但这不能推出它一定是推理里最常用的路径；实际服务也可能用框架自己的 AllReduce。

小消息时，少等几轮可能比追带宽重要；Tree 用更短的逻辑深度来解决这个问题。

### 用 α–β 模型把通信量换成时间 {#collective-cost-model}

令 $p$ 为组内 rank 数，$n$ 为每个 rank 的输入字节数，$\alpha$ 是一轮通信近似的固定启动成本，$\beta$ 是每字节传输时间（约为瓶颈处有效带宽的倒数）。若关键路径有 $s$ 轮、瓶颈链路上不能重叠的传输折算为 $v$ 字节，可写成：

$$
T \approx s\alpha + v\beta .
$$

用**同一组四卡梯度**比较两种路径。每个 rank 都有 A、B、C、D 四块梯度，共 $n$ 字节；目标是每个 rank 都拿到四块的全局归约结果。如果训练要平均，可以在求和后除以 rank 数，这不改变数据分布。

- **集中归约再广播：** 三张卡把各自的四块送给 rank 0；rank 0 加上自己的梯度，再向三张卡各发一份完整结果。root 接收 $3n$ 字节，再发送 $3n$ 字节。如果聚合、广播各只算一轮启动、两阶段前后串行且 root 的带宽是共同瓶颈，简化为 $2\alpha+6n\beta$；如果逐个串行启动，则是 $6\alpha+6n\beta$。没有指定启动与并行假设，就不能只给一个公式。
- **Ring：** ReduceScatter 后，可以把四张卡持有的结果记作 A 的全局和、B 的全局和、C 的全局和、D 的全局和。每张卡在第一阶段向环的后继发送三次四分之一张量；第二阶段再传三次，传播已归约的块。也就是每张卡发 $6n/4=1.5n$ 字节，没有一张卡要收发所有人的完整张量。

一般 $p$ 卡的理想等分 Ring：

$$
T_{\mathrm{ring}} \approx 2(p-1)\alpha
  + 2\frac{p-1}{p}\,n\beta .
$$

第一项是两阶段加起来的启动成本；第二项是单 rank 发送的数据量乘以每字节传输时间。每个 rank 接收同样多，这里假定发送和接收可以重叠，不在带宽项里再乘一次 2。用 [nccl-tests](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md) 对照时，先区分 algbw（算法数据量除以时间）和 busbw（乘集合操作换算系数）。四卡 AllReduce 的换算系数是 1.5；这是归一化口径，不是逐条物理链路的实测带宽。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure asb-figure--source" style="--asb-figure-width: 690px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：NCCL 官方双二叉树图，两个树交换内部节点和叶子的角色"><img width="800" height="443" src="../public/images/figures/nvidia-nccl-double-tree.png" alt="NCCL 官方双二叉树图，两个树交换内部节点和叶子的角色" loading="lazy" /></button></div>
  <figcaption><div align="center">同一 rank 在两棵树里至多有一次担任中继。<a href="https://developer.nvidia.com/blog/massively-scale-deep-learning-training-nccl-2-4/">NVIDIA NCCL 2.4 原图</a></div></figcaption>
</figure>
</div>

双二叉树把消息分两份，两个互补逻辑树并行。图里在一棵树有孩子的 rank，在另一棵树是叶子；中继职责不集中在同一批 rank。每半份数据从叶到根，再由根回到叶，理想通信深度约为两倍树高。这里的“树形”描述逻辑顺序，不是让所有卡把张量完整地发给同一个 root；真实带宽项还受分块流水、两棵树共享的链路和拓扑限制，不能把树当成固定的 AVL 实现，也不能承诺固定倍数。

Ring 和 Tree 比的是各 rank 如何协作；如果支持在互连上做部分归约，就不必让所有工作都由 rank 自己完成。跨节点时，**CollNet** 可通过支持集合语义的网络插件，在节点内先归约，再利用支持的网络继续归约和分发。**NVLS / NVLSTree** 都能利用 NVLink SHARP。NVLSTree 把 NVLink 域内的归约与节点间 Tree 连接起来；具备相应网络支持时，NVLS 也可以将 NVLink SHARP 与 IB SHARP 组合。两种 SHARP 的作用范围不同。

也有的优化并不针对完整 AllReduce。比如只做 AllGather 或 ReduceScatter 时，**PAT**（Parallel Aggregated Trees）是面向多 rank、小到中等消息的候选之一。[NCCL 2.23.4 最初的 PAT 实现](https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2262/release-notes/rel_2-23-4.html)覆盖每节点一张 GPU 的 AllGather 和 ReduceScatter；不应据此推断任意版本和拓扑都会选 PAT。选好算法，也还没决定这次传输用什么协议。

## 3. LL、LL128 与 Simple 的选择

LL 和 LL128 主要面向降低传输和同步延迟，Simple 常用于追求大消息的有效带宽。实际组合取决于消息字节数、rank 数、拓扑、NCCL 版本、是否存在特定硬件能力及其它可用路径。LL128 尤其不能在平台不支持时强开。Ring 不要求用对称窗口 API 才能运行，但「从不注册 buffer」也不对：普通通信与用户缓冲注册是不同机制，NCCL 还可以用注册优化受支持的路径。

建连可以复用，但不能由此推断 NCCL 会对每一种相同规格都永久缓存一个算法。要判断线上选了什么，先在真实 rank 数和拓扑下看默认选择，并对比目标消息大小附近的延迟与带宽。可用 NCCL 的 TUNING 日志及 profiler 观察，在隔离实验里再用 NCCL_ALGO / NCCL_PROTO 限候选做对照；不要把某台机器的分界线写成所有系统的默认值。还要区分独立通信基准跑得多快，和通信同计算重叠后，模型关键路径是否真的缩短。

## 4. 对称内存如何寻址

可以把它记成 **「rank + 已注册窗口 + 偏移」**。例如 rank 0 和 rank 1 都登记了一段同用途的缓冲；访问 rank 1 窗口中的偏移 256，就定位到 rank 1 对应的存储，不是把 rank 0 的普通裸指针直接拿到 rank 1 也一定能解引用。在支持的本地访问域里，GPU kernel 可以拿到映射后的远端地址，用 load/store 访问对端数据。NCCL Device API 支持的 LSA（Load/Store Accessible）既包括 NVLink，也包括部分具备 CUDA P2P 的 PCIe 拓扑；跨网有 GIN 等另外的访问机制，不能把普通本地 load/store 延伸成任意跨机访问。

**对称内存提供的是寻址与注册条件，不是 AllReduce 算法。** 专用 kernel 可以直接读对应 peer 的缓冲来归约、减少中间转发；另一些实现会选择其他分块或传输路径，并非一律一次 kernel、没有拷贝、没有 CPU 代理。要区分三个概念：

| 概念 | 改变了什么 |
| --- | --- |
| 对称窗口 | 数据在哪、设备怎样找到它。 |
| NVLink SHARP／NVLS | 在硬件和拓扑允许时，把支持的归约工作放到 NVLink 域的网络能力上，减少 GPU 侧承担的归约工作。 |
| Copy Engine（CE） | 在支持的路径上，把数据搬运交给复制引擎；和硬件做加法不是一件事。 |

SM/CTA 使用量取决于算法、通道和实现，不能脱离 GPU、消息大小和实际 kernel 给出固定值。NVLS 卸载一部分归约也不等于端到端没有 GPU kernel。要比较哪种路径更快，应在目标拓扑和消息范围下同时测耗时与 SM 占用。

## 5. 单边 All-to-All 的数据与完成信号

这里的单边、双边说的是**谁发起操作**，不是数据只能向一个方向走。

- **双边 Send/Recv**：A 发给 B 时，B 也提交匹配的接收，例如 ncclSend 和 ncclRecv。一次 All-to-All 可以把多组发送和接收成组提交。
- **单边 Put/Get**：A 可以主动写入 B 已注册、提前留好位置的缓冲（Put），或在相应 API 下主动读远端（Get），对端不必为每条消息提交匹配的 Receive。在 [NCCL 2.29 起提供的单边接口](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/p2p.html#one-sided-communication)中，目标端先用 `ncclCommWindowRegister` 注册窗口；发送方用 `ncclPutSignal` 写入并发信号；接收方用 `ncclWaitSignal` 建立消费依赖。它不用为每条数据提交 Receive，但仍要先让对端确认接收槽位已经可写。双方也都可以同时发起 Put。

这正好接上 MoE 的 dispatch：如果已有每个来源 rank 的目标槽位，发送方可以直接把 token 写到对应位置。接收方还需要知道有效数量、目的专家，以及数据什么时候可用；**单边解决的是怎么到达，不替代路由、布局、缓冲复用和完成同步**。这些上层步骤见 [MoE 的 TP、EP 与 DeepEP](./moe-tp-ep-deepep.md)。

## 补充：进程编号和通信原语

### torchrun 进程编号与通信组

举例：2 台机器，每台 8 个进程且各绑定 1 张 GPU。全局 **WORLD_SIZE=16**，**RANK=0…15**；每台的 **LOCAL_RANK=0…7**、**LOCAL_WORLD_SIZE=8**。在每节点一个 Worker Group 的常见部署中，**GROUP_RANK** 对应节点编号。GPU 是进程按可见设备绑定的，rank 不是物理 GPU 编号，也不是某个 TP/DP 子组的组内编号。Rendezvous 负责把进程在启动时组织到一起，不是大张量的数据中转站。挂起排查时至少拿到全局 rank、节点、组和最后到达的通信操作。

PyTorch 传统 DataParallel 常用单进程多卡；DDP 的 CUDA 常见做法是每卡一进程，便于绑定设备、分离 Python 调度和建立一一对应的 rank。多进程也避开经典 CPython 构建中共享 GIL 的争用，但不是因为 GPU 运算被 GIL 锁住，更不代表每个进程只允许访问一张卡。FSDP 全称 **Fully Sharded Data Parallel**：沿数据并行组分片参数等训练状态，常见 FSDP2 路径按需 AllGather 参数，反向后 ReduceScatter 梯度。它是训练策略，不是网络拓扑。

### Send、Recv 和集合通信分别承诺什么？

点对点操作约定参与的两个 rank；集合操作约定整组的数学结果。PyTorch 的 **send/recv** 与 **isend/irecv** 分别提供阻塞接口与返回 Work 的异步接口；异步可以先提交其他工作，但不能在操作完成前修改发送缓冲或读取未就绪的结果。GPU 上还要遵守对应后端的 stream 与 Work 同步语义，不能仅看 Python 调用返回。管道、信号量和共享内存可用于同机控制与中转，但不提供跨 GPU 的集合语义。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 680px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：阻塞与非阻塞点对点通信的缓冲依赖"><img width="680" height="262" src="../public/diagrams/nccl-p2p-buffer-timing.svg" alt="阻塞与非阻塞点对点通信的缓冲依赖" loading="lazy" /></button></div>
  <figcaption><div align="center">示意图。虚线区间可提交不依赖通信结果的工作；接收方消费结果、发送方复用缓冲，都要满足对应的完成条件。</div></figcaption>
</figure>
</div>

集合原语则看结果落在哪儿：**Broadcast** 把 root 的输入复制给所有 rank；**Reduce** 只把归约结果交给 root，**AllReduce** 给所有人；**Scatter/Gather** 在 root 和各 rank 间拆／收分片，**AllGather** 则让每个 rank 都拿到全部分片；**ReduceScatter** 先归约、再让各 rank 只保留自己的结果片。操作语义不指定物理传输的连接方式。

## 参考资料

- [NCCL 通信域与初始化](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/communicators.html) · [NCCL 初始化数据结构与传输源码](https://github.com/NVIDIA/nccl/blob/master/src/transport.cc) · [CUDA stream 语义](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/streams.html)
- [NCCL：集合操作](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html) · [NCCL_ALGO 与 NCCL_PROTO](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html#nccl-algo)
- [NCCL Device API：LSA、Multimem 和 GIN](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/deviceapi.html) · [NCCL 用户缓冲与窗口注册](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/bufferreg.html)
- [PyTorch torchrun 编号](https://docs.pytorch.org/docs/stable/elastic/run.html) · [PyTorch FSDP2](https://docs.pytorch.org/docs/stable/distributed.fsdp.fully_shard.html) · [机内和跨机数据路径](./gpu-server-interconnect.md)
- 图示与写作参考：锦恢的 [通信原语与 NCCL](https://zhuanlan.zhihu.com/p/2070850476703273991)；本文按 PyTorch 和 NCCL 的语义核验并重新绘制。
