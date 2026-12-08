---
title: "从一台 GPU 服务器到集群：数据到底走哪条路？"
description: "先查拓扑，再谈带宽。"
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
  <h1 id="gpu-server-interconnect" tabindex="-1">从一台 GPU 服务器到集群：数据到底走哪条路？</h1>
  <p class="asb-story-subtitle"><strong>先查拓扑，再谈带宽。</strong></p>
</div>

同样是八张 GPU，有的服务器任意两卡都能走 NVLink 交换网络，有的只有四组双卡快，换个通信对就绕回 PCIe。区别不在 GPU 数量，而在**一份数据从源显存出发，要穿过哪些链路、这些链路还被谁共用**。先画一台机器，再扩到多台。

## 一、CPU、内存、GPU、网卡和磁盘怎么接？

CPU 经本地内存控制器访问系统 DRAM；PCIe Root Complex 则连接 CPU 一侧和 PCIe 设备。GPU 自带显存，网卡负责跨机通信，本地 SSD 放数据、权重或 Checkpoint。**SSD 是存储设备；NVMe 是访问非易失性存储的协议。** 本地 NVMe SSD 常经 PCIe 连接，但并非所有 SSD 都用 NVMe。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 760px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：双路服务器的 DRAM、PCIe 根端和设备归属"><img width="760" height="342" src="../public/diagrams/gpu-server-numa.svg" alt="双路服务器的 DRAM、PCIe 根端和设备归属" loading="lazy" /></button></div>
  <figcaption><div align="center">实际 GPU、网卡和 SSD 挂在哪个根端口，取决于服务器设计。</div></figcaption>
</figure>
</div>

NUMA 是非一致内存访问：CPU 访问本地 DRAM 和访问另一插槽管理的 DRAM，路径和代价可能不同。双路机器常把 GPU 与网卡分别挂在两侧，但一个插槽可以暴露多个 NUMA 域，同一域内的 PCIe 路径也不保证一样。Intel 服务器的插槽互联可用 UPI，AMD EPYC 的跨插槽连接属于 Infinity Fabric 体系；该不该绑核、绑内存或选近侧网卡，要看实机拓扑。

## 二、同机两张卡，为什么不一定走同一条路？

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 800px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：四张 GPU 分别连根端口或共用同一 PCIe Switch"><img width="800" height="365" src="../public/diagrams/gpu-server-local-links.svg" alt="四张 GPU 分别连根端口或共用同一 PCIe Switch" loading="lazy" /></button></div>
  <figcaption><div align="center">左：跨根端口 P2P 取决于平台。右：同一交换机内可本地转发，共享上行只限制走上行的流量。</div></figcaption>
</figure>
</div>

- **PCIe P2P**：支持对端访问时，数据可以在设备间传递，不必落进系统 DRAM。经过 Root Complex 不等于由 CPU 核手工复制。不能直接访问时，通信库可能通过主机的锁页内存（Pinned Memory）中转，多一段 D2H、H2D，并占用主机内存带宽。
- **同一 PCIe Switch**：支持本地转发时，GPU 间流量不一定上行到 CPU。多卡同时访问 CPU 或其他上行设备时，才可能争同一条上行链路。PCIe 5.0 ×16 约 **63 GB/s 单向**，扣了线路编码、未扣完整包开销，是理论速率；48–58 GB/s 不作为配置不明时的实测结论。
- **NVLink Bridge 与 NVSwitch**：桥接器给指定 GPU 对提供路径。八张卡两两桥接是四组快路径，不是一个八卡全互通 NVLink 域。例如 DGX-1 的 Hybrid Cube Mesh 每卡直连四个邻居，路径与带宽不一定对称。DGX A100 则用 6 颗 NVSwitch 接 8 个 A100 SXM4，每 GPU 有 12 条 NVLink，任意 GPU 对经交换结构可达。SXM 使用底板内部走线，不用外置桥。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 820px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：八张 A100 两两桥接与八卡 NVSwitch 交换域"><img width="820" height="386" src="../public/diagrams/gpu-eight-card-nvlink-fabric.svg" alt="八张 A100 两两桥接与八卡 NVSwitch 交换域" loading="lazy" /></button></div>
  <figcaption><div align="center">上图是四组独立桥接；下图是 DGX A100 的交换域。每张 SXM4 GPU 的 12 条 NVLink 合并画成一根示意线。</div></figcaption>
</figure>
</div>

按 [NVIDIA 参考架构的规格](https://docs.nvidia.com/reference-architectures/hgx-ai-factory-h100-h200-b200/components)，H100 SXM 的 NVLink 总带宽标称 **900 GB/s**，B200 为 **1,800 GB/s**；这是产品的双向聚合口径，不能直接跟 PCIe 单向或某根 NVLink 比。HCCS、A800 之类的跨型号对照同样要注明方向、链路数和型号。DGX B300 规格列的是 **14.5 kW 整机功耗**，不是任意八卡机器的满载实测，也不是液冷要求。往一台机箱加更多卡，要权衡供电、散热、布线和单节点故障影响；八卡不是硬上限。

### 先读拓扑，再测带宽

运行 `nvidia-smi topo -m`。**PIX** 表示至多经过一个 PCIe Bridge，**PXB** 经多个 PCIe bridge／switch 而不经 Host Bridge，**PHB** 经 Host Bridge，**NODE** 经同一 NUMA 域中多个 Host Bridge 之间的连接，**SYS** 还经 NUMA 域间的互联，**NV#** 表示聚合了相应数目的 NVLink。它只分类路径，不能代替 CUDA P2P 能力检查或实际带宽测试；集体通信则另用 nccl-tests。

### TP8 算例：64 MiB 为什么变成 112 MiB？

假设 1 条样本 × 4,096 token × 8,192 个 BF16 分量。BF16 每分量 2 字节，待归约张量为 **64 MiB**。8 个 rank 跑 Ring AllReduce，单 rank 发送 64 MiB × 2 × 7/8 = **112 MiB**，接收量也相同。若举例按每层四次同尺寸归约、48 层计，单 rank 发送 **21 GiB**；调用次数和形状取决于真实并行实现，不是 Transformer 的固定配置。

要在 0.25–0.50 秒窗口内发完，单 rank 发送侧平均需 **42–84 GiB/s**。这是给定时间预算下的需求，不是实测，也还没算启动、协议开销或计算重叠。若这些流量都得经过同一条 PCIe 5.0 ×16 链路，84 GiB/s 已超过该链路约 59 GiB/s 的单向理论上限。反过来，如果实测的有效发送带宽是 50 GiB/s，那么传完 21 GiB 约需 0.42 秒；通信能和计算重叠多少，要另看两条时间线。系数从哪来，见 [NCCL 成本模型](./nccl-allreduce-communication.md#collective-cost-model)。

## 三、出服务器之后，哪一步还需要主机？

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 760px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：跨机路径对照：主机内存中转与 GPUDirect RDMA"><img width="760" height="282" src="../public/diagrams/gpu-servers-network-path.svg" alt="跨机路径对照：主机内存中转与 GPUDirect RDMA" loading="lazy" /></button></div>
  <figcaption><div align="center">GPUDirect RDMA 去掉数据的主机中转，不等于去掉建连、注册与完成同步。</div></figcaption>
</figure>
</div>

普通主机中转先把 GPU 数据搬到发送端 DRAM，经网络到接收端 DRAM，再写入显存。复制、协议栈和拥塞都会影响耗时。**RDMA** 让网卡在协议和权限允许时直接读写已注册的内存；**GPUDirect RDMA** 把支持范围扩到 GPU 显存，仍可能由主机建立连接和推进传输。

| 名称 | 它解决什么 |
| --- | --- |
| InfiniBand（IB） | 面向高性能互连的网络技术，包括网卡与交换机，原生支持 RDMA。 |
| RoCE | 在以太网上跑 RDMA；RoCEv2 使用 UDP/IP，可跨三层，性能依赖拥塞控制和组网。 |
| iWARP | 以 TCP 为典型传输的另一种 RDMA 协议栈。 |
| EFA | AWS EC2 的 Elastic Fabric Adapter；其低延迟路径使用 SRD，在支持的实例和软件栈上可用 GPUDirect RDMA。不是 IB 或 RoCE 的别名。 |

## 四、从两台服务器扩展到机架

把每台服务器的第 0 张网卡接到平面 0、第 1 张接到平面 1，是一种 **多轨（multi-rail）** 组网；目的在于让流量并行，前提是 GPU 到本地网卡的路径合理、上行和交换能力跟得上。规模扩大后常用 Leaf/Spine，多级 Clos 是这类网络的组织方式；Fat Tree 强调向上层保有足够的汇聚带宽。它们不是 NCCL 算法名。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 800px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：由两张网卡分出两条轨，再把单条轨扩成两层 Clos"><img width="800" height="366" src="../public/diagrams/gpu-ib-rails-and-clos.svg" alt="由两张网卡分出两条轨，再把单条轨扩成两层 Clos" loading="lazy" /></button></div>
  <figcaption><div align="center">同色链路属于同一 Rail；右图只展开 Rail 0。跨叶路径是源 Leaf → Spine → 目标 Leaf。</div></figcaption>
</figure>
</div>

用端口数就能看出扩容的代价：假设 Leaf 有 40 个同速端口，32 个给服务器、8 个给上行，**下行与上行带宽比就是 4:1**。同一 Leaf 内的流量不必走 Spine；多台服务器同时把流量发往另一个 Leaf，就会在上行相争。若改成 20 下行、20 上行，这层不再有静态超卖，但 Leaf 能接的服务器少了，Spine 端口和布线也更吃紧。规模继续增大可以再加 Core 层；能接上多少卡，不等于能让多少卡同时以满带宽跨叶通信。

即使知道跨 Leaf 走哪条上行，定位慢点时还得确认通信库实际上用了哪张网卡、哪种后端。网卡也需要软件接入。例如 EFA 环境可经 AWS OFI NCCL 插件和 libfabric 接入，IB／RoCE 常见的是 verbs 路径。OFI 是软件接口，不是物理拓扑。排查时结合拓扑、NCCL 的 INIT／NET／GRAPH 日志与实测；只看到 NET/IB 字样不一定能区分 IB 和 RoCE。

回到前面的 TP8 算例：如果归约跨了 Leaf，同一条上行可能同时承载多个作业的流量；节点内测得的带宽就不能直接代入跨机时间。张量大小固定时，Ring 的单 rank 发送量趋近于两份输入，所有 rank 的发送量之和才近似随卡数增长。步时还取决于有多少流量跨机、拥塞、同步深度及重叠。判断一组服务器能否训练某个模型，还得交代每卡显存、序列长度、精度、优化器状态和并行切分；光看卡数不够。

参考：[NVIDIA 拓扑图例](https://docs.nvidia.com/deploy/nvidia-smi/) · [DGX A100 交换域](https://docs.nvidia.com/datacenter/tesla/fabric-manager-user-guide/) · [DGX B300 规格](https://docs.nvidia.com/dgx/dgxb300-user-guide/introduction-to-dgxb300.html) · [PCI-SIG](https://pcisig.com/what-bit-rates-does-pcie-50-specification-support-and-how-does-it-compare-prior-pcie-generations) · [GPUDirect RDMA](https://docs.nvidia.com/cuda/gpudirect-rdma/) · [AWS EFA](https://docs.aws.amazon.com/us_en/AWSEC2/latest/UserGuide/efa.html) · [NVM Express](https://nvmexpress.org/specification/nvme-over-pcie-transport-specification/)

图示与写作参考：锦恢的 [GPU 集群基本结构与多机组网拓扑](https://zhuanlan.zhihu.com/p/2066185773435589967)；本文图示为重绘，硬件规格以厂商文档为准。
