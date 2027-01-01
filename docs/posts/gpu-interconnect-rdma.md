---
title: "GPU 互联与 RDMA 通信基础"
description: "从 NUMA、PCIe 和 NVLink 走到 IB/RoCE、GPUDirect RDMA、设备发起通信与 NCCL/HCCL，并结合 DeepEP 的两级去重与分层转发理解 MoE 专家通信。"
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
  <h1 id="gpu-interconnect-rdma" tabindex="-1">GPU 互联与 RDMA 通信基础</h1>
</div>

大模型的训练与推理通常运行在由多张加速器组成的计算系统上。张量并行需要在计算过程中交换激活和部分和，数据并行需要同步梯度，专家并行需要将 Token 发送到不同专家；分离部署的 Prefill 和 Decode 还需要交换 KV Cache。

从框架发起一次张量交换，到另一张卡能够使用收到的数据，中间要经过通信软件、内存访问与同步机制，以及实际承载数据的互联硬件。硬件决定数据能够经过哪些路径，通信机制决定如何访问目标内存，软件则组织各 Rank 的数据交换及其与计算的依赖。理解整个通信架构，需要从服务器内部的设备拓扑开始，再扩展到多机网络和模型的分布式执行。

## 1. 物理互联与设备拓扑

### 1.1 主机架构：CPU、NUMA 与 PCIe

PCIe（Peripheral Component Interconnect Express）是服务器中连接 CPU、GPU、网卡及存储设备的通用高速互联。设备通过 PCIe Root Complex 和 Switch 接入系统。在双路服务器中，不同设备可能连接到不同 CPU Socket，这就形成了不同的内存访问路径。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 900px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：NVIDIA H200 HGX 8 卡服务器的 PCIe 与 NUMA 拓扑"><img width="900" height="559" src="../public/images/figures/gpu-interconnect-rdma/h200-numa-topology.png" alt="NVIDIA H200 HGX 8 卡服务器的 PCIe 与 NUMA 拓扑" loading="lazy" /></button></div>
  <figcaption><strong>图 1｜</strong>NVIDIA H200 HGX 8 卡服务器的 PCIe 与 NUMA 拓扑。来源：<a href="https://docs.nvidia.com/ai-enterprise/planning-resource/optimizing-vm-configuration-ai-inference/system-setup-and-install/">NVIDIA AI Enterprise，System Setup and Installation</a>。</figcaption>
</figure>
</div>

图中 NUMA Node 0 与 Node 1 分别归属于两个 CPU Socket。NUMA（Non-Uniform Memory Access，非一致性内存访问）描述 CPU 核访问不同物理内存时的距离差异：每个 Socket 连接本地 DRAM，访问另一 Socket 的 DRAM 往往需要经过 CPU 间互联。一个 Socket 也可以根据硬件配置划分多个 NUMA Node。

图中 GPU G0 和网卡 N0 连接同一个 PCIe Switch；G0 和 N2 在同一个 Socket 下的不同 Switch；G0 和 N4 分别归属不同 Socket。设备之间的数据路径随物理距离而变化。

| 路径 | 数据可能怎样走 | 为什么有差异 |
| --- | --- | --- |
| G0 ↔ N0 | 同 PCIe Switch 下的 P2P | 跳数少，避免经 CPU Root 转发 |
| G0 ↔ N2 | 同 Socket 的多个 PCIe 层级 | 可能经过 Root Complex；带宽和读写性能受具体平台限制 |
| G0 ↔ N4 | 不同 Socket / NUMA | 可能需要跨 CPU 互联，PCIe P2P 或 GPUDirect RDMA 可能不可用 |

这些是该 H200 示例的拓扑关系。不同服务器的 PCIe Switch、GPU、NIC 数量以及 NUMA 划分都可能不同。

NUMA 优化不只影响 CPU 代码。Host staging、CPU proxy、数据加载、控制线程和 NIC 的访问都可能受内存与设备放置影响。例如 CPU 线程运行在 Socket 1，但其主要 DMA Buffer 在 Socket 0 的 DRAM，容易引入额外的远端内存访问。合理的进程绑核、Host Buffer 分配和 GPU/NIC 配对能够减少这部分开销。

### 1.2 加速器互联：PCIe P2P、NVLink 与 NVSwitch

GPU 之间也可以使用 PCIe Peer-to-Peer（P2P）直接访问对端设备内存，减少主机内存中转。PCIe P2P 能否使用取决于拓扑、硬件、驱动及系统配置。在计算密集型的多 GPU 系统中，为了提高卡间通信带宽，还会部署专门的加速器互联。

NVIDIA NVLink 是面向芯片间高速数据交换的互联技术。GPU 可以通过 NVLink 直连，也可以经 NVLink Switch 接入一个高速交换域。这样，多张 GPU 不必为每一对都分别配置直连链路。NVLink-C2C 是 NVLink 技术在芯片间互联上的一种应用，例如 Grace CPU 与 Blackwell GPU 的连接，其带宽口径需与 GPU-GPU NVLink 区分。

如果 G0 和 G4 处于不同 CPU NUMA 域，却同属于一个 NVLink 互联域，GPU-GPU 数据仍可走 NVLink，不必经过两个 CPU Socket。反过来，GPU-GPU 可以快速通信，也不意味着 G0 和 G4 附近的所有 NIC 都与 G0 同样亲近。

因此，服务器的 GPU-GPU 互联拓扑和 GPU-NIC 的 PCIe 拓扑需要分别考虑。跨 CPU NUMA 域的 GPU 如果处于同一 NVLink 域，可以直接交换数据；而 GPU 访问另一 NUMA 域的网卡时，仍需根据 PCIe 路径判断性能和可达性。

### 1.3 昇腾 HCCS 与 NPU 互联

昇腾系统在设备互联层使用 HCCS（Huawei Cache Coherent System）等高速链路，承担 NPU 间数据交换；CPU 与 NPU 等设备也可以通过 PCIe 连接。HCCS 与 NVIDIA NVLink 面向相似的加速器互联需求，具体协议、拓扑、带宽和设备接口则由各自硬件与产品代际决定。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 842px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：昇腾官方通信优化文档的 16p 设备拓扑"><img width="842" height="538" src="../public/images/figures/gpu-interconnect-rdma/ascend-hccs-topology.png" alt="昇腾官方通信优化文档的 16p 设备拓扑" loading="lazy" /></button></div>
  <figcaption><strong>图 2｜</strong>昇腾官方通信优化文档的 16p 设备拓扑。来源：<a href="https://www.hiascend.com/doc_center/source/zh/Pytorch/60RC1/ptmoddevg/trainingmigrguide/performance_tuning_0034.html">Ascend Extension for PyTorch：通信基础概述</a>。</figcaption>
</figure>
</div>

图中蓝线为 HCCS，两组八卡分别采用相应互联结构；其他连接由 PCIe 描述。与 NVIDIA 的例子一样，部署分布式任务前，需要先识别该机器实际的设备互联域和主机侧拓扑。

### 1.4 从单机拓展到多节点与机架级互联

为了将模型扩展到单台服务器之外，传统集群通常在节点内通过加速器互联交换数据，再由 NIC 接入外部网络。两种路径的带宽、时延、跳数和资源分配条件均不同。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 900px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：多个计算节点通过 RDMA 网络互联的拓扑"><img width="900" height="323" src="../public/images/figures/gpu-interconnect-rdma/nvidia-multinode-rdma.png" alt="多个计算节点通过 RDMA 网络互联的拓扑" loading="lazy" /></button></div>
  <figcaption><strong>图 3｜</strong>多个计算节点通过 RDMA 网络互联的拓扑。来源：<a href="https://developer.nvidia.com/blog/?p=88550">NVIDIA NVSHMEM 3.0 技术博客，Figure 2</a>。</figcaption>
</figure>
</div>

图中 Node A 内的两张 GPU 通过 NVSwitch 互联。A 与 B 之间的数据则由源 NIC 经网络交换机传给目标 NIC，再到达目标设备内存。图中的 IB/RoCE/EFA Switch 代表节点间网络；具体如何访问 GPU 显存将在后文展开。

### 1.5 NVLink 机架级互联与跨机架网络

加速器互联域也在不断扩大。以 NVIDIA GB200 NVL72 为例，18 个计算托盘共 72 张 GPU，经 NVLink Switch 组成机架级互联域。多个计算节点在支持的配置下可以直接使用同一张 NVLink Fabric 交换数据。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 900px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：DGX GB200 NVL72 机架与 NVLink Switch 拓扑"><img width="900" height="576" src="../public/images/figures/gpu-interconnect-rdma/gb200-nvl72-rack.jpg" alt="DGX GB200 NVL72 机架与 NVLink Switch 拓扑" loading="lazy" /></button></div>
  <figcaption><strong>图 4｜</strong>DGX GB200 NVL72 机架与 NVLink Switch 拓扑。来源：<a href="https://developer.nvidia.com/blog/enabling-multi-node-nvlink-on-kubernetes-for-gb200-and-beyond/">NVIDIA Multi-Node NVLink 技术博客，Figure 1</a>。</figcaption>
</figure>
</div>

当系统从一个 NVL72 机架扩展到多个机架时，仍然可能以网卡通过 RDMA 网络连接多个 NVLink 域。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 900px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：多个 NVL72 机架通过 RDMA 网络连接"><img width="900" height="401" src="../public/images/figures/gpu-interconnect-rdma/nvl72-multi-rack.png" alt="多个 NVL72 机架通过 RDMA 网络连接" loading="lazy" /></button></div>
  <figcaption><strong>图 5｜</strong>多个 NVL72 机架通过 RDMA 网络连接。来源：<a href="https://developer.nvidia.com/blog/?p=88550">NVIDIA NVSHMEM 3.0 技术博客，Figure 4</a>。</figcaption>
</figure>
</div>

对训练和推理系统而言，服务器与机架的物理边界只是第一步，还需要确定 Rank 所属高速互联域以及 NIC 的可达性。TP 每层常发生集合通信，通常优先安排在较高速的互联域；大规模 EP 还要综合专家容量、跨域通信及负载均衡。

前面讨论了 GPU 和网卡之间的物理连接。接下来以一次跨机张量传输为例：假设 GPU A 完成了一段计算，需要将 BF16 激活张量（8 × 4096，共 64 KiB）发送给另一台服务器上的 GPU B，而两张卡不处于同一个 NVLink 互联域。张量如何经过网卡和网络到达目标显存，收到数据后又如何通知 GPU B 开始计算？下面沿着这条路径展开。

## 2. 网络传输与远程内存访问

### 2.1 InfiniBand 与 RoCE

GPU A 和 GPU B 不处于同一个高速互联域时，需要由两台服务器各自的网卡（NIC）和网络交换机建立连接。前面的图 3 展示了这种拓扑：源网卡将数据发到网络，交换机向目标转发，目标网卡再接收。大模型集群中常见的网络体系包括 InfiniBand（IB）和 RoCE（RDMA over Converged Ethernet）。IB 原生支持 RDMA，而 RoCE 则在以太网上实现 RDMA 传输。

| 对比 | InfiniBand | RoCE |
| --- | --- | --- |
| 网络 | 原生 InfiniBand 交换网络 | IEEE Ethernet 网络 |
| 传输 | IB 传输体系 | RoCE v1 在二层以太网上，RoCE v2 封装在 UDP/IP 上 |
| 常见优势 | 成熟的高性能计算互联与流量控制体系 | 可以使用成熟的 Ethernet 网络生态，v2 支持 IP 路由 |
| 工程要求 | NIC、交换机、子网及路由管理 | 拥塞控制、流量优先级和丢包控制；PFC、ECN 的配置按网络方案确定 |

两种网络的选择影响网络设备、路由和拥塞控制方式，实际性能还取决于端口速率、拓扑、GPU/NIC 亲和性及消息大小。但对于这份 64 KiB 张量，无论经过 IB 还是 RoCE，网络最终都要把数据从源 NIC 送到目标 NIC。目标 NIC 收到数据后应该写入哪个地址、谁来发起写入，则需要进一步了解 RDMA。

参考：[NVIDIA RDMA Aware Networks Programming User Manual](https://docs.nvidia.com/rdma-aware-networks-programming-user-manual-1-7.pdf)、[NVIDIA RoCE 文档](https://docs.nvidia.com/networking-ethernet-software/cumulus-linux-43/Network-Solutions/RDMA-over-Converged-Ethernet-RoCE/)。

### 2.2 RDMA：从本地 Buffer 到远端 Buffer

先暂时不考虑 GPU 显存，假设这份张量已经复制到了服务器 A 的 Host Buffer，服务器 B 也准备好了接收 Buffer。普通 Socket 通信需要应用程序和操作系统网络栈协作，接收端还需要处理数据交付。RDMA（Remote Direct Memory Access，远程直接内存访问）允许网卡访问事先注册和授权的内存。例如，服务器 A 可以通过 RDMA Write 直接指定服务器 B 的目标内存地址，由网卡完成数据传输，B 的 CPU 不需要为每次写入执行应用层拷贝。

为了完成这次写入，双方需要先准备通信资源，然后提交实际的传输请求。

1. **准备内存。** A 和 B 分别注册源、目标 Buffer，建立 Memory Region（MR）。注册后获得内存访问 Key，B 将授权的远端地址和 rkey 等信息提供给 A。

2. **建立通信队列。** 双方创建并配置 Queue Pair（QP），为后续工作请求建立通信上下文。这里选择可靠连接上的 RDMA Write。

3. **提交写请求。** A 告诉本地网卡从哪个地址读、向远端哪个地址写、传输多长的数据。在工作队列中，这些信息以 Work Queue Element（WQE）的形式描述。本次长度就是 64 KiB。

4. **通知网卡并执行。** 提交方更新队列并触发 Doorbell。源 NIC 根据工作项读取源 Buffer，将数据发至目标 NIC，由目标 NIC 写入指定的远端 Buffer。

5. **确认完成。** 提交侧可根据相应完成事件判断何时安全重用源 Buffer；接收方还需要约定的通知和内存可见性机制，才能开始使用目标 Buffer。

| 通信资源 | 在上述过程中的作用 |
| --- | --- |
| MR（Memory Region） | 注册源／目标内存区域，允许 NIC 按权限访问 |
| lkey / rkey | 本地和远端内存访问的保护标识 |
| QP（Queue Pair） | 组织通信工作队列和传输上下文 |
| WQE（Work Queue Element） | 描述操作类型、地址、长度、访问 Key 等 |
| Doorbell | 通知 NIC 有新的工作项需要处理 |
| CQ / CQE | 完成队列及完成事件，报告工作请求的完成情况 |

RDMA 不只支持远端写入，也支持远端读取，以及传统的 Send / Receive 消息交换。区别在于数据方向，以及目标 Buffer 的指定方式。普通 RDMA Write 由发起方指定远端地址，不要求接收端为这一笔操作预先提交对应的 Receive；而 Send 需要接收方准备好接收资源。

| 操作 | 数据方向 | 接收端是否需要提前贴对应 Receive |
| --- | --- | --- |
| RDMA Write | 本地内存 → 远端内存 | 普通 Write 不需要；Write with Immediate 需要对应 Receive 资源 |
| RDMA Read | 远端内存 → 本地内存 | 不需要对应 Receive |
| Send / Receive | 本地发送 Buffer → 对端接收 Buffer | 接收方需要准备 Receive |

至此，两台服务器之间已经具备了直接访问远端注册内存的能力。不过，对于我们的 GPU 张量，若 RDMA 只能访问 Host Buffer，那么源 GPU 仍需先把数据复制到主机内存，目标主机也还需要把收到的数据复制回 GPU 显存。下一步便是把网卡能够访问的内存从 Host DRAM 扩展到 GPU 显存。

## 3. 设备端数据与控制通路

### 3.1 GPUDirect RDMA：显存直达的数据通路

沿用前面的 64 KiB 张量，没有 GPUDirect RDMA 时，一种典型的 Host staging 路径是：

- GPU A 显存 → Host A 内存 → NIC A → 网络 → NIC B → Host B 内存 → GPU B 显存。

即使服务器之间已经走 RDMA，两端 GPU 与 Host 之间仍分别存在一次 64 KiB 数据拷贝。这些额外搬运会占用 PCIe 和 Host 内存带宽，并引入缓冲区管理和同步开销。

GPUDirect RDMA 将 GPU 显存纳入 NIC 可直接访问的范围。在硬件、驱动和内存注册支持的条件下，源 NIC 直接从 GPU A 的显存读取数据，目标 NIC 直接向 GPU B 的显存写入数据。传输路径缩短为：

- GPU A 显存 → NIC A → 网络 → NIC B → GPU B 显存。

两端不再需要为有效载荷准备 Host staging Buffer，也不需要执行额外的 GPU-to-Host 和 Host-to-GPU 数据拷贝。网卡承担实际的网络数据搬运，IB 或 RoCE 依然负责节点间的网络传输。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 625px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：GPUDirect RDMA 在两个 GPU 节点之间传输数据"><img width="625" height="190" src="../public/images/figures/gpu-interconnect-rdma/gpudirect-rdma.png" alt="GPUDirect RDMA 在两个 GPU 节点之间传输数据" loading="lazy" /></button></div>
  <figcaption><strong>图 6｜</strong>GPUDirect RDMA 在两个 GPU 节点之间传输数据。来源：<a href="https://developer.nvidia.com/blog/streamlining-kubernetes-networking-in-scale-out-gpu-clusters-with-the-new-nvidia-network-operator-1-0/">NVIDIA Network Operator 技术博客，Figure 1</a>。</figcaption>
</figure>
</div>

图 6 中可以沿着两端 GPU 和网卡之间的连接理解上述过程。显存直达并不意味着可以忽略 GPU/NIC 的物理位置。例如第 1 节 H200 拓扑中的 G0，优先选择邻近的 N0；跨 PCIe Root 或 CPU Socket 时，P2P 的可达性和性能仍取决于具体平台。接收 GPU 也必须在相应同步机制保证写入可见之后，才读取目标显存。

参考：[CUDA GPUDirect RDMA 文档，Supported Systems](https://docs.nvidia.com/cuda/gpudirect-rdma/)。

### 3.2 IBGDA：设备发起的网络通信

GPUDirect RDMA 省掉了经过 Host DRAM 的张量拷贝，但第 2.2 节中的工作请求并没有消失：每次传输仍要填写 WQE、通知 NIC，并处理完成事件。这些操作属于通信的控制通路，张量本身经过的路径则是数据通路。接下来要解决的问题是，能不能让 GPU 自己完成通信请求的提交，从而减少 CPU 的参与？

以 NVSHMEM 的传统 IBRC（CPU proxy）路径为例，GPU A 的 Kernel 产生一块结果后，将通信请求写入供 CPU 代理线程处理的队列。代理线程读取请求，提交 WQE、触发 NIC 并处理完成信息。实际的 64 KiB 张量仍可由 NIC 直接从 GPU 显存读出，无需 CPU 拷贝；但每次通信请求的提交依赖 CPU 代理。如果将大张量切为许多小块，或者 MoE Decode 频繁交换少量 Token，CPU 代理的处理速度就可能限制整体通信吞吐。

IBGDA（InfiniBand GPUDirect Async）进一步优化这条控制路径。经典的 GPU 发起模式利用 GPUDirect Async Kernel-Initiated（GDA-KI）能力，将工作队列等相关控制缓冲区放到 GPU 可直接访问的位置，使 SM 可以提交通信工作项、触发 NIC，并处理相应的完成信息。GPU Kernel 生产数据后即可发起通信，不必等待 CPU proxy 逐次代为提交。网络上真正搬运有效载荷的仍然是 NIC；CPU 仍可负责连接、资源和内存注册等初始化工作，也存在 CPU 协助的实现变体。

NVIDIA DOCA GPUNetIO 的 RDMA Write 实验给出了这两种控制通路的直观对照。图 7 中由 CPU 向网卡发布工作项；图 8 中则由 GPU 的 CUDA 线程发布，通过 Block 内同步协调提交。它们用于说明 CPU 发起与 GPU 发起的区别，并非 NVSHMEM IBGDA 的逐行源码流程。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 900px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：IB Verbs RDMA Write 测试中由 CPU 发布 WQE、Doorbell 并等待完成"><img width="900" height="494" src="../public/images/figures/gpu-interconnect-rdma/rdma-cpu-post.png" alt="IB Verbs RDMA Write 测试中由 CPU 发布 WQE、Doorbell 并等待完成" loading="lazy" /></button></div>
  <figcaption><strong>图 7｜</strong>IB Verbs RDMA Write 测试中由 CPU 发布 WQE、Doorbell 并等待完成。</figcaption>
</figure>
</div>

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 625px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：DOCA GPUNetIO RDMA Write 中，CUDA 线程并行提交工作项，Block 同步后由指定线程 Commit 和 Flush"><img width="625" height="397" src="../public/images/figures/gpu-interconnect-rdma/rdma-gpu-post.png" alt="DOCA GPUNetIO RDMA Write 中，CUDA 线程并行提交工作项，Block 同步后由指定线程 Commit 和 Flush" loading="lazy" /></button></div>
  <figcaption><strong>图 8｜</strong>DOCA GPUNetIO RDMA Write 中，CUDA 线程并行提交工作项，Block 同步后由指定线程 Commit 和 Flush。</figcaption>
</figure>
</div>

图 7、8 来源：[NVIDIA DOCA GPUNetIO 技术博客](https://developer.nvidia.com/blog/?p=83998)。IBGDA 的原始实现与 CPU proxy 对照见 [NVIDIA NVSHMEM 与 GPUDirect Async](https://developer.nvidia.com/blog/improving-network-performance-of-hpc-systems-using-nvidia-magnum-io-nvshmem-and-gpudirect-async)。

| 机制 | GPU 数据经过 Host DRAM？ | 谁提交通信请求？ | 适合场景 |
| --- | --- | --- | --- |
| Host staging | 通常需要 | CPU / Host Runtime | 不支持 GPU 直达的通用路径 |
| GPUDirect RDMA + CPU 控制 | 不需要 | CPU / Proxy | 大块数据、传统网络提交路径 |
| GPUDirect RDMA + GPU 发起 | 不需要 | GPU Kernel 直接参与提交 | 细粒度交换、长驻 Kernel、通算融合 |

现在再回到 GPU A 向 GPU B 发送张量的例子：IB 或 RoCE 提供跨机网络，RDMA 允许 NIC 直接访问远端注册内存，GPUDirect RDMA 进一步将数据通路延伸到 GPU 显存，IBGDA 则让 GPU 更直接地管理通信请求。对分块通算融合而言，计算 Kernel 每生产一块数据就可以提交相应的传输；接收端通过正确的同步协议获得就绪信号，再读取该块数据。消息变小后，提交、Doorbell、排队和同步等固定开销往往更加重要，因此设备发起通信在细粒度交换中尤其有价值。提交、轮询、打包和规约等仍可能消耗 SM 资源，使用设备发起通信也需要考虑这些开销。

## 4. 通信软件层：集合通信与远程访问

### 4.1 集合通信原语

前面以两张 GPU 的一次张量传输为例，说明了数据如何经过网络到达目标显存，以及由谁发起传输。实际分布式模型还需要多个 Rank 按照一定的模式交换数据。例如，TP 的每张卡可能需要取得其他 Rank 的激活，或将各卡计算的部分和归约为完整输出。集合通信库将这一类交换、拼接和规约封装成统一操作。NVIDIA 的 NCCL 和昇腾的 HCCL 分别针对各自设备的拓扑及通信资源实现这些操作。

| 通信原语 | 输入与输出 | 大模型典型用途 |
| --- | --- | --- |
| AllGather | 各 Rank 的分片 → 每 Rank 获得完整拼接结果 | FSDP 层参数聚合；TP + SP 的 QKV / GateUp 输入 |
| ReduceScatter | 各 Rank 的部分结果 → 归约后分片 | FSDP 梯度；TP + SP 输出层 |
| AllReduce | 各 Rank 局部结果 → 每 Rank 获得归约结果 | DP 梯度同步；无 SP 的 TP Row Parallel 输出 |
| All-to-All | 每 Rank 根据目标 Rank 组织不同数据 → 交换后的分片 | MoE Expert Parallel |
| Send / Recv | 两个 Rank 间的消息送达 | Pipeline Parallel、点对点数据交换 |

### 4.2 NVIDIA NCCL

NCCL（NVIDIA Collective Communications Library）根据通信域、物理拓扑、消息大小及算法规划多个 GPU 的实际数据传输。一次 Collective 内可以同时利用不同互联路径，例如在节点内经 NVLink 交换，在节点间经过 NIC 使用 IB 或 RoCE。Ring、Tree 等算法规定参与者如何交换数据，Channel 则为并行通信提供逻辑数据流；最终映射到实际链路和执行资源。

例如一个 4 Rank 的 Ring AllReduce，如果每 Rank 输入 64 MiB，理想 Ring 在 ReduceScatter 和 AllGather 两个阶段各有 3/4 数据量发送。每个 Rank 的单向逻辑发送量为：

$$
V_{\mathrm{AR}}=2\frac{P-1}{P}S
=2\times\frac{3}{4}\times64\ \mathrm{MiB}=96\ \mathrm{MiB}
$$

其中 P 为 Rank 数，S 为每 Rank 输入完整张量大小。单向接收量通常同样为 96 MiB。实际物理流量还可能经历交换、路由、对齐、控制包等，不能直接等同于硬件端口计数。

参考：[NCCL Collective Operations](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html)、[NCCL 环境变量与拓扑选路](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)、[nccl-tests 带宽定义](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md)。

### 4.3 昇腾 HCCL

HCCL（Huawei Collective Communication Library）与 NCCL 位于相同的通信软件层，为昇腾集群提供集合通信和点对点通信接口。上层框架可以用 AllReduce、AllGather、ReduceScatter、Send/Receive 等操作表达 DP、TP、PP、EP 的数据交换需求。下层按照软硬件版本使用 HCCS、RoCE、PCIe 等实际互联路径。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 628px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：CANN 9.0 文档中的 HCCL 软件架构"><img width="628" height="591" src="../public/images/figures/gpu-interconnect-rdma/hccl-software-architecture.png" alt="CANN 9.0 文档中的 HCCL 软件架构" loading="lazy" /></button></div>
  <figcaption><strong>图 9｜</strong>CANN 9.0 文档中的 HCCL 软件架构。来源：<a href="https://www.hiascend.com/doc_center/source/zh/canncommercial/900/programug/acldevg/aclcppdevg_000537.html">昇腾官方集合通信文档</a>。</figcaption>
</figure>
</div>

图中 HCCL 将通信算子提供给上层 AI 框架，HCOMM 负责拓扑、通信资源管理、传输和同步等基础能力。对于框架开发者，适配 NCCL 或 HCCL 需要遵循对应的通信接口；对于通信内核开发者，则需要进一步利用本平台的设备互联、数据搬运和同步机制。

### 4.4 NVSHMEM 与设备端远程内存编程

NVSHMEM 基于 OpenSHMEM 的分区全局地址空间（Partitioned Global Address Space，PGAS）模型。各 PE（Processing Element）分配自己的 Symmetric Memory，通过 PE ID 和对称对象表达远端访问；普通 Private Memory 不因使用 NVSHMEM 而自动变成可任意远端访问的共享内存。对称地址也不要求不同 GPU 的物理内存地址完全相同。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 414px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：NVSHMEM 的 PGAS 与私有内存模型"><img width="414" height="204" src="../public/images/figures/gpu-interconnect-rdma/nvshmem-memory-model.png" alt="NVSHMEM 的 PGAS 与私有内存模型" loading="lazy" /></button></div>
  <figcaption><strong>图 10｜</strong>NVSHMEM 的 PGAS 与私有内存模型。来源：<a href="https://developer.nvidia.com/blog/scaling-scientific-computing-with-nvshmem/">NVIDIA Scaling Scientific Computing with NVSHMEM，Figure 1</a>。</figcaption>
</figure>
</div>

它提供单边 Put/Get、Atomic、Signal 及集合操作等，并允许从 CUDA Kernel 内发起通信。对于逐 Tile 的通算融合，可以让计算方生产一段结果后通知远端消费者，避免每个 Block 都返回 Host 再发起一次通信。

注意单边写并不等于没有同步。接收方在预定 Slot 上等待就绪信号，发送方须依据 API 的顺序和可见性保证发布信号。例如 NVSHMEM 的带 Signal 的 Put 原语、Fence、Quiet 和 Wait 各自有具体的作用范围；不能把 Fence 等同于远端已收到数据，更不能把本地完成当作所有 PE 的全局 Barrier。

| 功能 | NCCL | NVSHMEM |
| --- | --- | --- |
| 常用抽象 | 通信域内 Collective / P2P | PGAS 中远程地址、Put/Get、Signal 等 |
| 常见组织粒度 | 张量或 Tensor Chunk | 可细到 Tile、Token、Flag 等 |
| GPU 内发起 | 取决于 NCCL 的版本与设备接口 | CUDA Kernel 内通信是主要能力之一 |
| 选择场景 | 标准 DP、TP、PP 等通信 | 自定义细粒度生产者—消费者通信、融合算子 |

集合通信接口通常面向一个 Rank 组的张量操作，而 NVSHMEM 的远程内存访问接口便于将通信嵌入生产者与消费者之间更细粒度的计算依赖。对于同时存在标准集合通信和自定义通信 Kernel 的系统，可以组合使用这些能力；NVSHMEM 可利用机内的高速互联，也可通过网络访问跨机 PE。参考：[NVSHMEM API](https://docs.nvidia.com/nvshmem/api/latest/using.html)。

## 5. 模型通信层：MoE 专家并行

### 5.1 Expert Parallelism 的 Dispatch 与 Combine

MoE 模型进一步引入了与模型结构相关的通信模式。Router 根据每条 Token 动态选择 Top-K 专家，而专家分散在不同 Rank 上，因此每个 Rank 的发送量、接收量及专家计算负载都可能变化。通用 All-to-All 提供基础交换能力；面向专家并行的 DeepEP 与 NCCL EP 则进一步组织专家 Token 布局、打包、返回映射，以及通信和专家计算之间的依赖。

一次前向的逻辑流程：

1. Router 选出 Expert ID 和权重。

2. Dispatch 按 Expert 所在 Rank 打包和传输 Token，并保留原始 Token 与 Top-K Slot 映射。

3. 专家端执行 Grouped GEMM、激活和后续计算。

4. Combine 把专家结果返回源 Rank，依据路由权重归并。

5. 原始 Token 得到这一层 MoE 的输出，交给下一层计算。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 650px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：JAX Transformer Engine 的两卡 Expert Parallelism 数据流（Top-2）"><img width="650" height="787" src="../public/images/figures/gpu-interconnect-rdma/te-jax-moe-dispatch-combine.png" alt="JAX Transformer Engine 的两卡 Expert Parallelism 数据流（Top-2）" loading="lazy" /></button></div>
  <figcaption><strong>图 11｜</strong>JAX Transformer Engine 的两卡 Expert Parallelism 数据流（Top-2）。来源：<a href="https://developer.nvidia.com/blog/accelerating-dropless-moe-training-in-jax-with-nvidia-transformer-engine/">NVIDIA Dropless MoE Training with Transformer Engine，Figure 3</a>。</figcaption>
</figure>
</div>

图中 GPU 0 持有 Expert 0、1，GPU 1 持有 Expert 2、3；各专家收到的 Token 数不同，Expert 3 可以为空。Dispatch 完成跨卡交换后，Grouped GEMM 按有效专家分组计算，中间经过激活，最后 Combine 返回并恢复原 Token 顺序。该实现采用 **NCCL EP**（[NVIDIA/nccl-extensions](https://github.com/NVIDIA/nccl-extensions)）。它在 NCCL 基础上针对不规则专家通信和 Token 去重进行优化；DeepEP 则提供另一套专用专家通信实现。两者都服务于相同的 Dispatch / Combine 数据流。

### 5.2 专家通信的两级去重与分层转发

DeepSeek-V3 技术报告 §3.2.2 给出了真实的机内外协同案例：训练集群使用机内 NVLink、机间 IB；报告中的相关链路速度为 160 GB/s 与 50 GB/s。模型使用节点受限路由，先向目标节点对应的 GPU 发出数据，再通过机内 NVLink 转发到实际承载专家的 GPU。这个策略利用网络与机内带宽差异，减少跨机重复数据并流水处理。

DeepEP 的 Dispatch 可以利用同一个 Token 被多个专家共享这一特点，避免重复传输输入激活。为了同时看清 Rank 和互联域两个层次，下面假设 GPU A0 产生一个隐藏维度 H=4096 的 BF16 Token，其激活大小为：

$$
S=4096\times2\ \mathrm{B}=8192\ \mathrm{B}=8\ \mathrm{KiB}
$$

#### 5.2.1 从 Expert ID 到目标 Rank

设 A、B、C 三台机器各有 8 张 GPU，分别处于不同的 Scale-up 互联域。全局 Rank 依次为 0–7、8–15、16–23。为了便于说明，假设每张卡连续分配 4 个专家。Router 为该 Token 选择 Top-4：Expert 40、41、52、68。

| Expert ID | 目标 GPU | 全局 Rank | 目标 Scale-up 域 |
| --- | --- | ---: | --- |
| 40 | B2 | 10 | B |
| 41 | B2 | 10 | B |
| 52 | B5 | 13 | B |
| 68 | C1 | 17 | C |

四个专家都需要相同的输入激活，但具有独立的权重和路由权重。若直接按 Expert ID 发送，就会传输四份相同的激活。目标 Expert ID 可以映射到目标 Rank：本例按连续编号分配，Rank = Expert ID 整除 4。因此目标 Rank 序列是 [10, 10, 13, 17]。再按照每域 8 张 GPU 映射到目标域，得到 [B, B, B, C]。

这两次映射揭示了两个层次的重复：两个专家位于同一 Rank，三个专家位于同一互联域。实际系统按 EP 通信组及其逻辑拓扑计算这些映射，不能简单用服务器的 CPU NUMA 编号代替。

#### 5.2.2 Rank 级去重：同一张卡只收到一份激活

Direct Dispatch 按目标 Rank 发送数据。当多个 Top-K 专家的目标 Rank 相同时，只需为这一 Rank 分配一个通信槽位，并发送一份激活，保留完整的专家选择和路由权重信息供接收端使用。

具体到本例，Rank 10 虽然包含 Expert 40 和 41，但只需要接收一次；Rank 13 和 Rank 17 各接收一次。三个目的 Rank 各收到 8 KiB，跨机发送的激活量由 32 KiB 降至 24 KiB。

源码中的计数阶段分别统计选择某个专家的 Token 数，以及去重后的目标 Rank Token 数。在发送阶段，Warp 内不同 Lane 持有各个 Top-K Expert ID，先计算目标 Rank，再用 PTX 去重函数 ptx::deduplicate 识别重复的 Rank。每个不同的目标 Rank 只由一个符合条件的 Lane 获得接收槽位（atomicAdd 分配），随后该槽位对应一次激活传输。能直接使用 NVLink 的目标通过 TMA 写入，其余通过 GIN RDMA Put 写入。参见 [Direct Dispatch 的计数与去重](https://github.com/deepseek-ai/DeepEP/blob/main/deep_ep/include/deep_ep/impls/ep/dispatch.cuh#L92-L105)、[槽位分配](https://github.com/deepseek-ai/DeepEP/blob/main/deep_ep/include/deep_ep/impls/ep/dispatch.cuh#L315-L345)与[实际发送](https://github.com/deepseek-ai/DeepEP/blob/main/deep_ep/include/deep_ep/impls/ep/dispatch.cuh#L358-L389)。

#### 5.2.3 互联域级去重：跨域只发一次，再在域内分发

Rank 级去重后，B2 和 B5 仍是两个不同 Rank，Direct 模式需要分别跨机发送。如果两个 Rank 位于同一个高速 NVLink 互联域，Hybrid 还可以进一步按照 Scale-out 对端域去重。

第一层在 GPU A0 上按照目标域而不是目标 Rank 分配跨域发送槽位。B 域的三个专家选择合并为一次跨域传输，C 域也为一次。以对应 Rail 中转为例，A0 通过 RDMA 发送至 B0 和 C0，各 8 KiB。

第二层发生在目标域内部。B0 从跨域接收 Buffer 读取激活与 Top-K 专家信息，仅保留属于 B 域的目标专家，再计算其实际目标 GPU。Expert 40、41 对应 B2，Expert 52 对应 B5。此处再次按照目标 Scale-up Rank 去重，通过 NVLink 向 B2、B5 各发送一份。C0 则转发到 C1。中转任务由相应 Rail 的 Rank 分担，不是把整个节点的所有数据集中到一块 GPU。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 960px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：DeepEP Dispatch 的两级去重与专家展开"><img width="960" height="540" src="../public/images/figures/gpu-interconnect-rdma/berkeley-deepep-dedup-and-expand.png" alt="DeepEP Dispatch 的两级去重与专家展开" loading="lazy" /></button></div>
  <figcaption><strong>图 12｜</strong>DeepEP Dispatch 的两级去重与专家展开。来源：<a href="https://scalable-ai.eecs.berkeley.edu/F2026/assets/lecture_slides/lecture7.pdf#page=52">UC Berkeley Scalable AI Systems，Lecture 7，第 52 页</a>。</figcaption>
</figure>
</div>

图中采用另一组 Rank 编号：Rank 0 的 Token x 命中本域的 Expert A 和远端域的 Expert B、C、D，B 与 C 同在 Rank 25。第一层（DEDUP 1）只向远端域中转 Rank 24 发送一次 x；第二层（DEDUP 2）经 NVLink 向 Rank 25、27 发送。Rank 25 只接收一份 x，随后展开为 B、C 两条专家输入。图右侧进一步以 x、u、v 三个 Token 说明如何根据目标 Rank 整理发送布局，再恢复按专家分组的 GEMM 输入。

在 V2 Hybrid 源码中，第一次去重依据 stored_dst_scaleout_rank_idx（目标 Scale-out 域），第二次去重依据 stored_dst_scaleup_rank_idx（域内目标 Rank）；两次均可看到 ptx::deduplicate，后续分别走 Rail 组中的 GIN Put 和域内 TMA Store。参见 [跨域去重与发送](https://github.com/deepseek-ai/DeepEP/blob/main/deep_ep/include/deep_ep/impls/ep/hybrid_dispatch.cuh#L392-L451)、[域内专家映射](https://github.com/deepseek-ai/DeepEP/blob/main/deep_ep/include/deep_ep/impls/ep/hybrid_dispatch.cuh#L551-L557)及[域内去重与发送](https://github.com/deepseek-ai/DeepEP/blob/main/deep_ep/include/deep_ep/impls/ep/hybrid_dispatch.cuh#L583-L595)。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 900px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：NVIDIA Hybrid-EP 中单个 CUDA Block 的 Dispatch 数据流水"><img width="900" height="426" src="../public/images/figures/gpu-interconnect-rdma/nvidia-hybrid-ep-dispatch-pipeline.png" alt="NVIDIA Hybrid-EP 中单个 CUDA Block 的 Dispatch 数据流水" loading="lazy" /></button></div>
  <figcaption><strong>图 13｜</strong>NVIDIA Hybrid-EP 中单个 CUDA Block 的 Dispatch 数据流水。来源：<a href="https://developer.nvidia.com/blog/optimizing-communication-for-mixture-of-experts-training-with-hybrid-expert-parallel/">NVIDIA Optimizing Communication for Mixture-of-Experts Training with Hybrid Expert Parallel，Figure 2</a>。</figcaption>
</figure>
</div>

这个实现的 RDMA Warp Group 负责在相同 Rail 的跨节点 Rank 间传递数据；G2S（Global-to-Shared）Warp Group 将本地和远端到达的 Token 读入 SM 内的 FIFO，S2G（Shared-to-Global）Warp Group 根据路由写入域内目标 GPU 的输出位置。它展示的是 NVIDIA Hybrid-EP 的具体流水实现，帮助理解分层转发为何能够与片上搬运重叠，不是 DeepEP V2 的内核结构图。

| 传输组织方式 | 跨域有效激活 | 发生的传输 |
| --- | ---: | --- |
| 按专家逐份发送（无去重） | 4 × 8 KiB = 32 KiB | B2 两份，B5 一份，C1 一份 |
| Direct：Rank 级去重 | 3 × 8 KiB = 24 KiB | B2、B5、C1 各一份 |
| Hybrid：域级与 Rank 级去重 | 2 × 8 KiB = 16 KiB | 跨域给 B、C 各一份；域内转发至目标 Rank |

这里仅统计跨域发送的有效激活，不包含路由元数据、量化 Scale、Padding、信号和额外的域内转发。相对逐专家发送，Rank 级去重减少 25%，Hybrid 减少 50%；相对已经按 Rank 去重的 Direct，Hybrid 又减少 8 KiB，即约 33.3%。这是根据示例拓扑计算的理论有效载荷，不是实际性能测试。若每个目标 Rank 都位于不同域，域级去重就不再带来这部分节省；即使能减少跨域数据量，也仍需权衡额外的域内转发和同步成本。

#### 5.2.4 接收端如何恢复专家计算

虽然 B2 只收到一份激活，但 Expert 40 和 41 仍然必须各自进行计算。DeepEP 因此分别保留两种计数：Rank 侧的去重 Token 数，以及 Expert 侧的实际 Token 数。本例 B2 的 Rank 接收数为 1，但两个专家各有一个有效 Token，合计仍有两条专家输入。

V2 的 EPBuffer 支持普通接收布局和 expanded layout。普通布局保留一次接收的激活及其 Top-K 专家索引；设置 do_expand=True 时，接收端的 Dispatch Copy Epilogue 按专家将有效激活展开到 Grouped GEMM 所需的专家连续区域。例如 B2 的一份激活会在专家 40、41 的输入区域各占一个有效槽位；如果存在对齐要求，还需考虑专家输入之间的 Padding。EPHandle 持有源 Token ID、接收槽位与专家布局信息，后续 Combine 根据这些映射将各专家输出返回原始 Rank 并完成加权归约。

所以，去重发生在 Dispatch 的传输阶段，节省的是重复输入激活的网络搬运。它既不减少真实的专家 GEMM 次数，也不代表接收端不需要展开、复制或在 Combine 中处理每条专家贡献。源码参见 [EPHandle 的 Rank 与 Expert 计数](https://github.com/deepseek-ai/DeepEP/blob/main/deep_ep/buffers/ep.py#L28-L61)和[接收张量分配与 Copy Epilogue](https://github.com/deepseek-ai/DeepEP/blob/main/csrc/buffers/ep.hpp#L696-L768)。

参考：[DeepSeek-V3 Technical Report，§3.2.2](https://arxiv.org/html/2412.19437v1#S3.SS2.SSS2)。

### 5.3 DeepEP 的吞吐与低延迟路径

DeepEP 早期按照任务负载设计两套专家通信接口；V2 将两者统一，并把通信选路与接收布局分开配置。理解这种演进，可以先看 V1 在训练和推理 Decode 分别遇到了什么问题，再看 V2 如何解决。

#### 5.3.1 V1：Normal 与 Low-Latency

训练和 Prefill 通常一次处理更多 Token，希望充分利用链路带宽；Decode 每轮需要处理的新增 Token 相对较少，每一层 MoE 通信都可能阻塞下一步生成，更在意消息传输时延。V1 针对这两类场景分别提供 `dispatch/combine` 和 `low_latency_dispatch/low_latency_combine`，使用 NVSHMEM 等底层通信能力。

| 比较 | V1 Normal | V1 Low-Latency |
| --- | --- | --- |
| 常见负载 | 训练、较大批量 Prefill | 小批次 Decode |
| 设计重点 | 总带宽、机内外分层流水 | 短消息与单步延迟 |
| 通信方式 | 跨 NVLink 域时由 RDMA 和 NVLink 分层转发 | 最初采用直接 RDMA；后续也支持机内 NVLink P2P |
| 接收布局 | 处理动态 Token 数，按接收量安排布局 | 按最大 Token 容量预分配，配合专家有效 Token 计数 |
| 权衡 | 中转和局部归约开销 | 可能增加跨机重复流量和 Buffer 容量 |

Normal 的分层转发对应上一节的例子：先按目标节点去重发送 Token，再通过节点内的高速链路转发。最早的 Low-Latency 则尽可能直接到达目标 GPU，省去层间转发。后续 V1 已经支持机内直接走 NVLink P2P，所以不能将 V1 Low-Latency 一概理解为任何数据都经 RDMA。这项改动由 [PR #173](https://github.com/deepseek-ai/DeepEP/pull/173) 合入，在 [V1.2.1 README](https://github.com/deepseek-ai/DeepEP/blob/v1.2.1/README.md) 中有明确记录。纯 RDMA 接收 Hook 的后台重叠也不能无条件推广到加入 NVLink P2P 的所有配置。

#### 5.3.2 V2：统一接口，按互联拓扑选择 Hybrid 或 Direct

目前 DeepEP 主仓 README 已列出 V2.6。V2 最初用 ElasticBuffer 统一高吞吐和低延迟操作；V2.5 将其拆分为 EPBuffer 等专用 Buffer，并移除了 V1 API 和 NVSHMEM 依赖。训练、Prefill 和 Decode 的专家通信均通过 EPBuffer.dispatch / EPBuffer.combine 实现。

底层则换成 NCCL 的 GIN（GPU-Initiated Networking）设备通信接口。DeepEP 可以复用已有的 NCCL 通信域，在自定义 GPU Kernel 内直接使用远程读写和信号等能力，并通过 TMA（Tensor Memory Accelerator）组织数据搬运。这不是简单地将专家通信替换成一个通用 NCCL All-to-All：专家 Token 的打包、路由、转发及 Combine 仍由 DeepEP 组织。参见 [DeepEP V2.5 合入记录](https://github.com/deepseek-ai/DeepEP/pull/763) 与 [NCCL Device API](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/deviceapi.html)。

V2 仍然有两类实际选路方式，通过创建 EPBuffer 时的 allow_hybrid_mode 配置。它区分的是通信拓扑，而不再直接等价于 V1 的 Normal / Low-Latency。

| V2 选路 | 数据如何传输 | 性能特点 |
| --- | --- | --- |
| Hybrid（allow_hybrid_mode=True，允许分层） | 跨 Scale-out 域的 RDMA 传输与目标 Scale-up 域内 NVLink 转发相结合 | 可以按远端域去重，减少对外网络流量，适用于大规模跨域 EP |
| Direct（allow_hybrid_mode=False） | 直接发送至目标 Rank；能走 NVLink 的对端用 NVLink，其余由 RDMA 访问 | 避免额外的分层转发，适合部分小规模或时延敏感的拓扑 |

上一节的 Top-4 算例展示了两种路径的关键差异：Direct 依据三个不同目标 Rank 去重，跨域有效激活为 24 KiB；Hybrid 进一步按 B、C 两个域去重，跨域有效激活为 16 KiB，再由目标域内的 GPU 完成转发。这两种模式在域内可利用 NVLink，区别在于数据是否先按照互联域聚合发送。

对应源码：[EPBuffer 配置](https://github.com/deepseek-ai/DeepEP/blob/main/deep_ep/buffers/ep.py#L208-L237)、[Direct Dispatch 中的 NVLink TMA 与 RDMA Put](https://github.com/deepseek-ai/DeepEP/blob/main/deep_ep/include/deep_ep/impls/ep/dispatch.cuh#L358-L389)、[Hybrid 的跨域发送](https://github.com/deepseek-ai/DeepEP/blob/main/deep_ep/include/deep_ep/impls/ep/hybrid_dispatch.cuh#L411-L451)及[域内转发](https://github.com/deepseek-ai/DeepEP/blob/main/deep_ep/include/deep_ep/impls/ep/hybrid_dispatch.cuh#L583-L615)。V2 在通信资源上还根据拓扑、估算流量与带宽计算所需 SM 和 QP 数量，调用方可覆盖估计值。

#### 5.3.3 V2：训练、Prefill 与 Decode 的差别在哪里

选定通信拓扑之后，还有一个与 Token 数量直接相关的问题：每个专家实际收到了多少 Token，如何为 Grouped GEMM 准备接收张量。不同请求的路由结果会不断变化，V2 用 dispatch 的 do_cpu_sync 参数区分两种接收方式。

| 接收方式 | 常见场景 | 实际处理 |
| --- | --- | --- |
| do_cpu_sync=True | 训练、Prefill | CPU 等待获得实际接收数量，再处理精确大小的输出与专家布局 |
| do_cpu_sync=False | Decode | 按预先设置的最大 Token 容量分配输出；有效计数保留在 GPU，由后续 Grouped GEMM 读取 expert prefix sum 确定各专家范围 |

例如，假定一个扩展接收 Buffer 中，某专家只有 3 个有效 Token，而容量允许更多 Token。GPU 侧的专家计数和布局元数据决定后续 GEMM 哪些位置真正有效；容量中未使用的区域不是有效输入。expert_alignment 决定专家之间的对齐，do_zero_padding 用于清除对齐空隙，并不把未使用容量变成有效 Token。这样 Decode 可以避免为了获取每一轮接收数量而进行一次 CPU 等待，但仍需要等待真正的通信完成后才能读取数据。

V2 还支持通过 previous_event 表达输入依赖，通过 async_with_compute_stream 将通信放在独立通信流上，并借助 defer_epilogue 将接收拷贝或最终归约延后到框架等待结果时执行，让中间有机会插入其他计算。这些能力与 Hybrid / Direct 选路可以组合使用。动态路由发生变化时仍需新的 Dispatch；仅在路由布局保持有效时才可利用 EPHandle 复用布局。

因此，新版仍然针对高吞吐和低延迟进行优化，但它们不再是两套固定对应训练与 Decode 的 API。Hybrid / Direct 负责选路，CPU / GPU 接收计数负责动态布局，SM / QP 配置和异步依赖负责资源及重叠。框架可以根据实际规模组合这些配置；不能将“训练必用 Hybrid、Decode 必用 Direct”作为固定规则。与 V1 纯 RDMA 接收 Hook 的后台传输不同，当前 V2 EP Dispatch / Combine 仍需要 GPU SM 参与。

参考：[DeepEP 主仓接口与 V2.6 更新](https://github.com/deepseek-ai/DeepEP/blob/main/README.md#interfaces-and-examples)、[dispatch 参数及返回值](https://github.com/deepseek-ai/DeepEP/blob/main/deep_ep/buffers/ep.py#L595-L668)。

### 5.4 Combine 的归约顺序与数值确定性

在多个 GPU 上计算同一个 Token 的专家输出时，先到达的结果不一定来自编号最小的专家。如果将网络到达先后直接作为原子累加顺序，浮点加法的结合顺序可能改变，导致结果在不同 Batch、不同网络路径或不同并行策略下发生数值差异。

通用的确定性设计是使用逻辑 Token ID、Top-K Slot 等稳定映射，将各专家贡献写入确定的接收位置；根据正确的可见性与同步协议确保数据可读，再根据固定顺序和累加精度计算结果。若发送端已先对多个专家形成局部部分和，目标端不能仅通过改接收顺序恢复原本逐专家的浮点规约树，必须在整个计算通信链路约定数值语义。

DeepEP V2 的 EPBuffer 也提供两个与此相关的配置。deterministic=True 会在 Dispatch 后对接收 Token 排序并同步更新槽位映射，稳定接收布局；allow_multiple_reduction=False 则禁止 Combine 在多个阶段提前归约，将归约集中到最终 Combine epilogue，以提高数值精度，但可能增加传输量。这两个选项分管接收顺序和归约方式，不能单凭打开其中一个就认定任意并行度、任意 Kernel 的训推结果逐位一致。V2.6 还支持输出 FP32 的 Combine 接口。参考：[EPBuffer 选项](https://github.com/deepseek-ai/DeepEP/blob/main/deep_ep/buffers/ep.py#L208-L237)、[Dispatch 确定性排序](https://github.com/deepseek-ai/DeepEP/blob/main/deep_ep/buffers/ep.py#L113-L200)、[Combine 接口](https://github.com/deepseek-ai/DeepEP/blob/main/deep_ep/buffers/ep.py#L803-L846)。

因此，只有通信到达、局部规约、接收端加权累加使用一致的数值规则，才能建立相应范围的确定性保证。具体需要结合后端实现、数据精度和并行配置验证。

## 6. 端到端通信路径与性能分析

### 6.1 设备拓扑与实际选路

先确定 Rank 对应 GPU，然后从 GPU 到 GPU、GPU 到 NIC 分别看拓扑。NVIDIA 系统可以使用：

```bash
nvidia-smi topo -m
numactl --hardware
lspci -tv
ibv_devices
rdma link
```

| nvidia-smi topo -m 标记 | 含义 |
| --- | --- |
| NV# | 通过一组绑定的 NVLink 连接 |
| PIX | 通过单个 PCIe Switch |
| PXB | 通过多个 PCIe Switch，不经过 PCIe Host Bridge |
| PHB | 经过 PCIe Host Bridge |
| NODE | 同 NUMA Node 下经过 PCIe Host Bridge 之间的互联 |
| SYS | 跨 NUMA 的系统互联 |

拓扑显示的是可能的设备路径类型，不直接等于实测带宽。继续核对 NCCL 拓扑日志、GPU/NIC 绑定和实际启用的 GDR 路径。参考：[NVIDIA SMI 文档](https://docs.nvidia.com/deploy/nvidia-smi/)。

### 6.2 通信带宽与消息粒度

假设一张 NIC 的单端口标称单向链路速度为 400 Gb/s，则理论字节速率是：

$$
B_{\mathrm{port}}=400/8=50\ \mathrm{GB/s}
$$

这是单向标称物理端口能力，不是实际某个 AllReduce 的速度。对于多 Rank 算法，先计算发送的数据量，再除以通信时间获得对应口径的有效带宽。对于路由转发、多 NIC、多跳交换，逻辑有效数据量、硬件链路累计字节和瓶颈端口的吞吐都是不同的统计对象。

可以将一段独立通信时间粗略拆成固定开销与传输开销：

$$
T_{\mathrm{comm}}\approx\alpha+\frac{V}{B_{\mathrm{effective}}}
$$

其中 alpha 表示提交、排队和同步等固定成本，V 是当前统计口径的数据量。大块数据的重点是 B，小块数据则可能更受 alpha 和 NIC 消息处理能力限制。在 MoE 中还要看各 Rank 的 Token 分布以及最后一个 Rank 的完成时间，在通算融合中要看通信产生的等待、SM 竞争及 HBM 带宽竞争。

### 6.3 典型模型通信场景

| 场景 | 通常优先考虑 | 关键验证 |
| --- | --- | --- |
| 同机多 GPU 的大张量 AllReduce | NVLink / NVSwitch 上的 NCCL 或对应 HCCL 路径 | 选择的算法、Channel、有效带宽 |
| GPU 与 NIC 位于不同 NUMA | 优化 GPU/NIC 配对、CPU 与 Host Buffer 亲和 | 真实 PCIe 路径，GDR 是否可用 |
| 跨服务器传大块 Tensor / KV | IB 或 RoCE 上的 GPUDirect RDMA | NIC 带宽、数据布局、传输完成及槽位生命周期 |
| 逐 Tile 通算重叠 | 通信库或 NVSHMEM 的设备端能力 | Producer / Consumer 的 Flag、资源争用和重叠 |
| MoE 训练、Prefill | 面向吞吐的 Expert Dispatch / Combine | Token 分布、跨机字节、Padding、最慢 Rank |
| MoE Decode | 面向低延迟的专家通信 | 小消息、直接路径、尾延迟、设备发起及同步 |
| 跨 NVL72 机架 | 机架内 NVLink、机架间 RDMA 的拓扑感知方案 | 实际互联域、跨域数据量与 Rank 放置 |
