---
title: "GPU 服务器与集群互连"
description: "用 DGX A100 的拓扑区分 PCIe、NVLink 和节点间 RDMA，算一遍多轨网络的端口与带宽。"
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
  <h1 id="gpu-server-interconnect" tabindex="-1">GPU 服务器与集群互连</h1>
</div>

从 GPU 0 搬一块张量到 GPU 7，同一台 DGX A100 可以走 NVLink 和 NVSwitch；如果 GPU 7 在另一台 DGX A100 上，张量则要从计算网卡出节点；采用 HDR InfiniBand 组网时，它会穿过 IB 交换网络。看懂一台机器的 PCIe 树和 NVLink 交换域，再看机间网卡怎么接，才知道瓶颈在哪段。

## 一、节点内的 PCIe 树与 NVLink 交换域

CPU 经本地内存控制器访问系统 DRAM；PCIe Root Complex 则连接 CPU 一侧和 PCIe 设备。GPU 自带显存，网卡负责跨机通信，本地 SSD 放数据、权重或 Checkpoint。**SSD 是存储设备；NVMe 是访问非易失性存储的协议。** 本地 NVMe SSD 常经 PCIe 连接，但并非所有 SSD 都用 NVMe。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure asb-figure--source" style="--asb-figure-width: 760px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：DGX A100 官方系统拓扑：PCIe 根端、八张 GPU、计算网卡和 NVSwitch"><img width="901" height="599" src="../public/images/figures/nvidia-dgx-a100-topology.png" alt="DGX A100 官方系统拓扑：PCIe 根端、八张 GPU、计算网卡和 NVSwitch" loading="lazy" /></button></div>
  <figcaption><div align="center">先找 GPU 所在的 PCIe Switch，再沿下方的连线看 NVSwitch 交换域。<a href="https://docs.nvidia.com/dgx/dgxa100-user-guide/introduction-to-dgxa100.html#dgx-a100-system-topology">NVIDIA DGX A100 官方拓扑</a></div></figcaption>
</figure>
</div>

读图时找两套连线。上面的 PCIe 树把 CPU、网卡、GPU 和本地存储连起来；下面的 NVSwitch 给 GPU 之间另开一条路。同一张 GPU 同时接进两套网络，走 NVLink 的卡间流量不必占 PCIe 上行；发往节点外的流量则要找到网卡。两颗 CPU 各有本地 DRAM；线程访问另一插槽的内存时要多经过插槽互联（例如 Intel UPI 或 AMD Infinity Fabric）。这就是 NUMA 布局需要核查的原因，但一个插槽不一定只暴露一个 NUMA 域。

## 二、节点内 GPU 通信：NVLink 与 PCIe P2P

- **PCIe P2P**：支持对端访问时，数据可以在设备间传递，不必落进系统 DRAM。经过 Root Complex 不等于由 CPU 核手工复制。不能直接访问时，通信库可能通过主机的锁页内存（Pinned Memory）中转，多一段 D2H、H2D，并占用主机内存带宽。
- **同一 PCIe Switch**：支持本地转发时，GPU 间流量不一定上行到 CPU。多卡同时访问 CPU 或其他上行设备时，才可能争同一条上行链路。[DGX A100 的 GPU 到 PCIe 交换芯片](https://developer.nvidia.com/blog/defining-ai-innovation-with-dgx-a100/)用 Gen4 ×16，理论上每方向约 31.5 GB/s。作为代际对照，[PCIe 5.0 ×16](https://pcisig.com/what-bit-rates-does-pcie-50-specification-support-and-how-does-it-compare-prior-pcie-generations) 约 **63 GB/s 单向**，扣了线路编码、未扣完整包开销，是理论速率。
- **NVLink Bridge 与 NVSwitch**：桥接器给指定 GPU 对提供路径。八张卡两两桥接是四组快路径，不是一个八卡全互通 NVLink 域。例如 DGX-1 的 Hybrid Cube Mesh 每卡直连四个邻居，路径与带宽不一定对称。DGX A100 则用 6 颗 NVSwitch 接 8 个 A100 SXM4，每 GPU 有 12 条 NVLink，任意 GPU 对经交换结构可达。SXM 使用底板内部走线，不用外置桥。

实际选机器时，PCIe、SXM、NVL 等产品名称不能代替查拓扑：有外置 NVLink Bridge 的卡可能仅为特定 GPU 对提供快路径；SXM 设备通常通过底板上的链路相连；NVL 是具体产品的配置标识，不是第三种传输协议，也不保证拓扑相同。看产品规格还得分清带宽的统计口径：按 [NVIDIA 参考架构](https://docs.nvidia.com/reference-architectures/hgx-ai-factory-h100-h200-b200/components)，H100 SXM 的 NVLink 标称 **900 GB/s**，B200 为 **1,800 GB/s**，都是双向聚合值。要估 AllReduce 的单向发送时间，不能把这个值直接和 PCIe 单向带宽放在一个分母里。

### 用 topo 确认 GPU 对和网卡

先找你想测的 GPU 对，再看 [`nvidia-smi topo -m`](https://docs.nvidia.com/deploy/nvidia-smi/) 的那一格。**NV#** 表示路径聚合了相应数目的 NVLink；**PIX / PXB** 都不经过 Host Bridge，前者经过单个 PCIe Switch，后者经过多个 PCIe Switch。若显示 **PHB、NODE、SYS**，则分别涉及 Host Bridge、同一 NUMA 域内多个 Host Bridge 之间的连接、跨 NUMA 互联。`nvidia-smi topo -mp` 隐去 NVLink，只显示 PCIe 视图，适合接着核对 GPU 到 NIC 的距离；同机 CUDA P2P 可另测，可达不等于快。一个典型排查顺序是：先比较同机 GPU 对的带宽，再固定两台机器和各自近侧网卡做跨机测量，最后用 nccl-tests 按实际 rank 布局运行。这样才能区分 GPU 间链路慢、选错网卡和网络拥塞。

### TP8 算例：64 MiB 为什么变成 112 MiB？

假设 1 条样本 × 4,096 token × 8,192 个 BF16 分量。BF16 每分量 2 字节，待归约张量为 **64 MiB**。8 个 rank 跑 Ring AllReduce，单 rank 发送 64 MiB × 2 × 7/8 = **112 MiB**，接收量也相同。若举例按每层四次同尺寸归约、48 层计，单 rank 发送 **21 GiB**；调用次数和形状取决于真实并行实现，不是 Transformer 的固定配置。

要在 0.25–0.50 秒窗口内发完，单 rank 发送侧平均需 **42–84 GiB/s**。这是给定时间预算下的需求，不是实测，也还没算启动、协议开销或计算重叠。如果把这个假设搬到一台 GPU 走单条 PCIe 5.0 ×16 的机器上，并且这些流量都要经过这条链路，84 GiB/s 仍超过约 59 GiB/s 的单向理论上限。这个对照不是在给 DGX A100 标 Gen5。反过来，如果实测的有效发送带宽是 50 GiB/s，那么传完 21 GiB 约需 0.42 秒；通信能和计算重叠多少，要另看两条时间线。系数从哪来，见 [NCCL 成本模型](./nccl-allreduce-communication.md#collective-cost-model)。

## 三、节点间 GPU 通信：RDMA 与网卡位置

同一块张量跨节点时，先分清网卡访问的是主机内存还是显存。<strong>RDMA（Remote Direct Memory Access，远程直接内存访问）</strong>让网卡直接访问已注册的缓冲区；GPUDirect RDMA 进一步让网卡直接访问已注册的 GPU 显存。对比两种路径：

- **主机中转**：把源显存的数据复制到本机 DRAM，网卡再经网络发送；对端网卡先写入主机 DRAM，再复制进目标显存。
- **GPUDirect RDMA**：网卡从已注册的源显存取数据，经网络送给对端网卡，由对端网卡写入已注册的目标显存。不经过主机 DRAM，不等于没有内存注册、连接建立或完成同步。[NVIDIA：GPUDirect RDMA](https://docs.nvidia.com/cuda/gpudirect-rdma/)

网卡离哪张 GPU 近仍然重要。若 GPU 和网卡在同一个 PCIe Switch 下，平台支持本地 P2P 时可以在交换机内转发；若网卡挂在远端插槽，实际路径可能经过 Host Bridge 和插槽互联，甚至无法做预想中的 GDR。先查 GPU–NIC 拓扑，再把“网卡是 200 Gb/s”当作上限：单端口线速换算约 25 GB/s，未扣协议开销。双端口卡两端同时跑，也要共享同一张网卡的 PCIe 链路带宽。

| 名称 | 它解决什么 |
| --- | --- |
| InfiniBand（IB） | 面向高性能互连的网络技术，包括网卡与交换机，原生支持 RDMA。 |
| RoCE | 在以太网上跑 RDMA；RoCEv2 使用 UDP/IP，可跨三层，性能依赖拥塞控制和组网。 |
| iWARP | 以 TCP 为典型传输的另一种 RDMA 协议栈。 |
| EFA | AWS EC2 的 [Elastic Fabric Adapter](https://docs.aws.amazon.com/us_en/AWSEC2/latest/UserGuide/efa.html)；其低延迟路径使用 SRD，在支持的实例和软件栈上可用 GPUDirect RDMA。不是 IB 或 RoCE 的别名。 |

## 四、集群网络：多轨与 Leaf–Spine

**Rail 是并行的网络平面**：把各台服务器的同编号网卡接到同一平面。以八轨为例：每台八卡服务器接 8 个计算网络端口，每轨一口。[DGX A100 的网络配置](https://docs.nvidia.com/dgx/dgxa100-user-guide/network-config.html)支持最多 8 张单口计算网卡；存储和管理端口另算。下面只算单层网络的端口预算。若每轨恰用一台 40 口 [QM8700](https://www.nvidia.com/en-us/networking/infiniband/qm8700/)，且全部端口连接服务器、不留上行或管理端口，上限是 40 台、320 张 GPU。这个数字来自端口预算，不是所有 8-Rail 设计的容量上限。部署时计算、存储和管理还可能用不同网络；不能把服务器总网口数都当成计算 Rail。[原文的 8-Rail 算例](https://kirigaya.cn/blog/article?seq=387)

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 680px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：多轨网络与单轨 Leaf–Spine 的路径对照"><img width="680" height="366" src="../public/diagrams/gpu-interconnect-rail-network.svg" alt="多轨网络与单轨 Leaf–Spine 的路径对照" loading="lazy" /></button></div>
  <figcaption><div align="center">示意图。上：两台服务器的同编号网卡接入同一轨。下：只展开 Rail 0，跨 Leaf 走一层 Spine；Rail 1 的链路不在这个转发路径中。</div></figcaption>
</figure>
</div>

超过单台交换机的端口数，可以按 Rail 加 Leaf/Spine：服务器接 Leaf，跨 Leaf 的流量经 Spine 转发；多级 Clos 还能追加交换层。Fat Tree 一般用多条上行组成足够的汇聚带宽，而不是一定无超卖。A100 SuperPOD 是实际多级网络的例子，其参考架构把计算、存储、带内管理和带外管理分开。[NVIDIA DGX SuperPOD A100 参考架构](https://www.nvidia.com/content/dam/en-zz/Solutions/data-center/gated-resources/nvidia-dgx-superpod-a100.pdf)

用端口数就能看出扩容的代价：假设 Leaf 有 40 个同速端口，32 个给服务器、8 个给上行，**下行与上行带宽比就是 4:1**。同一 Leaf 内的流量不必走 Spine；多台服务器同时把流量发往另一个 Leaf，就会在上行相争。若改成 20 下行、20 上行，这层不再有静态超卖，但 Leaf 能接的服务器少了，Spine 端口和布线也更吃紧。规模继续增大可以再加 Core 层；能接上多少卡，不等于能让多少卡同时以满带宽跨叶通信。

即使知道跨 Leaf 走哪条上行，定位慢点时还得确认通信库实际上用了哪张网卡、哪种后端。网卡也需要软件接入。例如 EFA 环境可经 AWS OFI NCCL 插件和 libfabric 接入，IB／RoCE 常见的是 verbs 路径。OFI 是软件接口，不是物理拓扑。排查时结合拓扑、NCCL 的 INIT／NET／GRAPH 日志与实测；只看到 NET/IB 字样不一定能区分 IB 和 RoCE。

回到 TP8 算例：如果 8 个 rank 分布在接入不同 Leaf 的两台服务器上，就不能只用节点内带宽来估算传完 21 GiB 的耗时。先核对哪些张量块真的跨节点，跨节点的流量是否经过同一组网卡和上行；再看通信与计算重叠后的实际步时。

