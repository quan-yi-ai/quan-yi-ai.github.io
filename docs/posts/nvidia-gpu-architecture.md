---
title: "NVIDIA GPU 架构详解"
description: "NVIDIA GPU 芯片组成、CUDA 线程层级、SM 与 Warp 调度，以及 Tensor Core、WGMMA、Tensor Memory 和 2-CTA MMA。"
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
  <h1 id="nvidia-gpu-architecture" tabindex="-1">NVIDIA GPU 架构详解</h1>
</div>

光数 CUDA Core，判断不了一个 Kernel 能跑多快。计算单元要等数据到位，也要等调度器发指令；做矩阵乘加时，还要看输入和累加结果存在哪里。这篇文章讲芯片的组成、计算单元如何访存和调度，以及 Tensor Core 的数据路径。

## 1. GPU 芯片的组成与演进

V100、A100 和 H100 的单颗计算裸片都在 800 多平方毫米，晶体管却从 211 亿增至 800 亿；B200 改用两颗裸片，合计 2,080 亿。要看懂这个变化，先分清封装和裸片，再看裸片内部如何组织计算和访存。

一块 H100 GPU 的封装里，中央是负责计算的 GPU 裸片（die），周围是几堆 HBM 显存。GPU 裸片和 HBM 经硅中介层互连，位于同一个封装，但不是同一颗裸片。这里说的芯片面积，是计算裸片的面积，不是整块封装的面积。

### 1.1 GPU 芯片由哪些部件组成

H100 的完整框图里，L2 缓存横贯中间，上下是 8 个 GPC，每个 GPC 有 9 个 TPC，每个 TPC 有 2 个 SM，一共 144 个。左右两侧是 HBM 内存控制器。图上的 PCIe、NVLink 和 GigaThread Engine 则分别承担对外通信和芯片内部的工作分发。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 900px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：NVIDIA H100 完整芯片官方框图（1999 × 893）"><img width="900" height="402" src="../public/images/figures/nvidia-gpu-architecture/h100-full-chip.png" alt="NVIDIA H100 完整芯片官方框图（1999 × 893）" loading="lazy" /></button></div>
  <figcaption><strong>图 1-1｜NVIDIA 官方 H100 完整芯片框图。</strong> 图中 144 个 SM 是完整设计数，不是 H100 SXM 的实际启用数。<a href="https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/">来源：NVIDIA Hopper 架构，图 3</a></figcaption>
</figure>
</div>

**计算单元。** SM（Streaming Multiprocessor）执行指令，CUDA 的 Thread Block（线程块，也称 CTA，Cooperative Thread Array）在 SM 上运行。TPC（Texture Processing Cluster）和 GPC（Graphics Processing Cluster）把 SM 组织成更大的硬件分组。GigaThread Engine 负责芯片层面的工作分发；Warp Scheduler 则在 SM 内发射 Warp 指令。线程块如何分派到 SM、多个线程块如何协作，在第 2 节展开。

**缓存与显存。** L1 和 Shared Memory 位于 SM 内，L2 则由各个 SM 共享。全局内存读取在缓存中未命中时，才经内存控制器访问 HBM。[CUDA Programming Guide](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-c-programming-guide/index.html)

**对外接口。** PCIe 常用于连接主机，NVLink 可连接其他 GPU。这些对外接口和连接本卡 HBM 的内存控制器是两套不同的通路。

<div style="max-width: 100%; overflow-x: auto;">
<table style="display: table; width: auto; max-width: 100%; margin: 1rem auto;">
<thead><tr><th style="text-align:left">GPU</th><th style="text-align:center">计算 die 数</th><th style="text-align:right">计算 die 面积</th><th style="text-align:right">晶体管总数</th><th style="text-align:center">工艺</th><th style="text-align:right">完整设计 SM</th></tr></thead>
<tbody>
<tr><td style="text-align:left">V100</td><td style="text-align:center">1</td><td style="text-align:right">815 mm²</td><td style="text-align:right">211 亿</td><td style="text-align:center">12 nm FFN</td><td style="text-align:right">84</td></tr>
<tr><td style="text-align:left">A100</td><td style="text-align:center">1</td><td style="text-align:right">826 mm²</td><td style="text-align:right">542 亿</td><td style="text-align:center">N7</td><td style="text-align:right">128</td></tr>
<tr><td style="text-align:left">H100</td><td style="text-align:center">1</td><td style="text-align:right">814 mm²</td><td style="text-align:right">800 亿</td><td style="text-align:center">4N</td><td style="text-align:right">144</td></tr>
<tr><td style="text-align:left">B200</td><td style="text-align:center">2</td><td style="text-align:right">不列单颗值</td><td style="text-align:right">2,080 亿</td><td style="text-align:center">4NP</td><td style="text-align:right">160</td></tr>
<tr><td style="text-align:left">B300</td><td style="text-align:center">2</td><td style="text-align:right">不列单颗值</td><td style="text-align:right">2,080 亿</td><td style="text-align:center">4NP</td><td style="text-align:right">160</td></tr>
</tbody>
</table>
</div>

**表 1-1｜完整设计的代际对照。** 前三行面积是单颗计算 die；末两行的晶体管和 SM 都按两颗 die 合计。SM 是架构完整设计数，不代表出厂启用数。工艺名称也不是晶体管的实际宽度。[Volta 白皮书](https://images.nvidia.com/content/volta-architecture/pdf/volta-architecture-whitepaper.pdf)

<div style="max-width: 100%; overflow-x: auto;">
<table style="display: table; width: auto; max-width: 100%; margin: 1rem auto;">
<thead><tr><th style="text-align:left">产品</th><th style="text-align:right">启用 SM</th><th style="text-align:right">L2 容量</th><th style="text-align:left">L2 如何分区</th></tr></thead>
<tbody>
<tr><td style="text-align:left">V100</td><td style="text-align:right">80</td><td style="text-align:right">6 MB</td><td style="text-align:left">未分成左右两半</td></tr>
<tr><td style="text-align:left">A100</td><td style="text-align:right">108</td><td style="text-align:right">40 MB</td><td style="text-align:left">同一颗 die 内分两半</td></tr>
<tr><td style="text-align:left">H100 SXM</td><td style="text-align:right">132</td><td style="text-align:right">50 MB</td><td style="text-align:left">同一颗 die 内分两半</td></tr>
<tr><td style="text-align:left">B200</td><td style="text-align:right">148</td><td style="text-align:right">126 MB</td><td style="text-align:left">两颗 die 各一半</td></tr>
<tr><td style="text-align:left">B300（实测配置）</td><td style="text-align:right">148</td><td style="text-align:right">126 MiB</td><td style="text-align:left">两颗 die 各约一半</td></tr>
</tbody>
</table>
</div>

**表 1-2｜各代产品启用的 SM 与 L2。** 完整设计的 SM 数见表 1-1。表里列的是特定产品配置。B300 行采用实测配置的启用 SM 数和整颗 GPU 的 L2 容量，不能套用到所有 Blackwell Ultra 产品。[B300 测试配置](https://arxiv.org/html/2611.07535v2#S2.SS1)

### 1.2 成品 GPU 为什么只启用部分 SM

<div style="max-width: 100%; overflow-x: auto;">
<table style="display: table; width: auto; max-width: 100%; margin: 1rem auto;">
<thead><tr><th style="text-align:left">H100 口径</th><th style="text-align:right">SM</th><th style="text-align:right">HBM 堆数</th><th style="text-align:right">L2</th></tr></thead>
<tbody>
<tr><td style="text-align:left">完整芯片设计</td><td style="text-align:right">144</td><td style="text-align:right">6</td><td style="text-align:right">60 MB</td></tr>
<tr><td style="text-align:left">H100 SXM</td><td style="text-align:right">132</td><td style="text-align:right">5</td><td style="text-align:right">50 MB</td></tr>
<tr><td style="text-align:left">H100 PCIe</td><td style="text-align:right">114</td><td style="text-align:right">5</td><td style="text-align:right">50 MB</td></tr>
</tbody>
</table>
</div>

**表 1-3｜H100 完整设计与产品启用配置。** GH100 是 H100 使用的裸片代号。[NVIDIA Hopper 规格与完整芯片图](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)

**少启用的 SM 不全是坏的：良率和产品分档都会影响启用数。** 大裸片更容易碰到晶圆缺陷。设计时留出余量，测试后停用有缺陷的单元，也可停用部分完好单元，让同一型号按统一规格出货。

如果缺陷落在关键共享电路上，关掉一个 SM 也救不回来。完整 A100 有 128 个 SM，常见产品启用 108 个，相差 20 个（一个 GPC 的 16 个再加 4 个），但仅凭数量不能推断实际关了哪些位置。

对普通程序，先按产品实际可用的 SM 判断资源。对要求把多个 Block 放在同一 GPC 的 Thread Block Cluster，还要考虑这个 GPC 能容下多大的组；不能光拿整卡的 SM 总数相除。

### 1.3 L2 缓存和交叉开关

**交叉开关（crossbar）是 SM 与 L2 之间的片上互连。** 以 A100 为例，L2 由多个切片组成，一次访存的地址决定要找哪个 L2 切片。假设左侧 GPC 里的 SM 在读一块矩阵：归属切片在左侧，请求就经本侧的交叉开关到 L2；归属切片在右侧，而左侧又没有缓存副本，请求就要走跨区连线。两侧的 SM 都能访问整块 L2，所以它仍是共享缓存。两侧 L2 都没命中时，再经对应的内存控制器去 HBM。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 730px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：A100 同一颗裸片上的本侧和跨区访问"><img width="730" height="275" src="../public/images/figures/nvidia-gpu-architecture/a100-l2-crossbar.png" alt="A100 同一颗裸片上的本侧和跨区访问" loading="lazy" /></button></div>
  <figcaption><strong>图 1-2｜A100 的本侧与跨区访问。</strong> 蓝线是本侧路径；访问另一半的 L2 切片，还要走橙色的跨区连线。两半 L2 都在同一颗 die 上。</figcaption>
</figure>
</div>

A100 用两个较小的交叉开关连接本侧 GPC 和 L2，再保留跨区通路。**这样省去大量横穿裸片的长连线，代价是本侧和跨区访问的延迟不同。** [NVIDIA Ampere 架构](https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/) · [Hopper Tuning Guide](https://docs.nvidia.com/cuda/hopper-tuning-guide/)

固定发请求的 SM、改变访问地址，DGNA 测得 A100 本侧／对侧 L2 命中为 **218／379 个时钟周期**，H100 为 **295／470 个周期**。这是微基准结果，不是固定延迟规格。[DGNA：A100 与 H100 的 L2 NUMA 实验](https://arxiv.org/abs/2607.19922)

**跨区取回的数据可以在本侧 L2 留副本。** 左侧 SM 首次跨区取回数据后，如果副本仍有效，再读同一地址就能在左侧命中。代价是两侧若各保留一份，会多占 L2 空间。A100 和 H100 都观察到了这个行为。[NVIDIA：GPU 内存局部性](https://developer.nvidia.com/blog/accelerating-data-processing-with-nvidia-multi-instance-gpu-and-numa-node-localization/#memory_hierarchy_in_nvidia_gpus) · [DGNA：L2 读写实验](https://arxiv.org/html/2607.19922v1)

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 900px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：完整 GA100 裸片的官方功能框图"><img width="900" height="451" src="../public/images/figures/nvidia-gpu-architecture/a100-full-chip.png" alt="完整 GA100 裸片的官方功能框图" loading="lazy" /></button></div>
  <figcaption><strong>图 1-3｜NVIDIA 的 A100 完整芯片框图。</strong> 中间是同一颗 die 内的两半 L2。对照上图看：A100 分隔的是片内缓存与布线，下面的 B200 分隔的是两颗 die。</figcaption>
</figure>
</div>

### 1.4 B200 为什么采用双裸片

**为了在单颗面积接近光刻曝光上限（reticle limit）时继续扩大计算面积，B200 把两颗裸片放进同一个封装。** V100、A100 和 H100 已接近这个上限，过去主要靠工艺提高晶体管密度。

把表里的晶体管数除以裸片面积，V100 约是 **2,590 万/mm²**，H100 约是 **9,830 万/mm²**。面积近似不变，整体密度提高了约 3.8 倍。

B200 和 B300 用 **NV-HBI** 在封装内部把两颗 die 连成一块逻辑 GPU，NVIDIA 公布的片间互连带宽是 **10 TB/s**，两颗 die 共 **2,080 亿个晶体管**，采用 TSMC 4NP。两边各有计算、L2 和 HBM 接口；软件使用的是一块 GPU。片间高速、缓存一致不等于跨 die 访问与本地访问完全一样。NV-HBI 连的是同一封装里的两颗 die，NVLink 连的是对外设备，别把两个名字混用。[NVIDIA Blackwell 架构](https://www.nvidia.com/en-us/data-center/technologies/blackwell-architecture/)

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 820px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：NVIDIA Blackwell Ultra 的双裸片官方架构图"><img width="820" height="534" src="../public/images/figures/nvidia-gpu-architecture/blackwell-ultra-dual-die.webp" alt="NVIDIA Blackwell Ultra 的双裸片官方架构图" loading="lazy" /></button></div>
  <figcaption><strong>图 1-4｜Blackwell Ultra 双裸片对照。</strong> 中央标着 NV-HBI 的接缝才是两颗裸片之间的互连，两边都能找到 GPC、L2 和 HBM 控制器。它与 B200 的双裸片设计可作结构上的对照，但这是 <strong>Blackwell Ultra</strong> 的图，图中的 288 GB、峰值算力等不是 B200 规格。<a href="https://developer.nvidia.com/blog/inside-nvidia-blackwell-ultra-the-chip-powering-the-ai-factory-era/">NVIDIA Blackwell Ultra 架构，图 1</a></figcaption>
</figure>
</div>

对照两张图，先看中间那条线：A100 总图的中线连的是同一颗 die 内的两个 L2 分区；Blackwell 图的中线连的是两颗实际的 die。**连线太长**解释了为什么单 die 要分区；**单颗面积接近曝光上限**解释了 B200 为什么用双 die。两个问题相关，但不是一回事。

**10 TB/s 的片间互连带宽**和显存带宽对应不同流量，不能用两者的比值判断跨 die 访问是否会成为瓶颈。在一项 B200 微基准里，绕过 L1 测得本地与跨裸片 L2 访问分别约为 364 和 725 个周期。这是该测试的结果，不是 NVIDIA 标称延迟。[B200 L2 延迟实测，图 5](https://arxiv.org/html/2609.24270v1#S6.SS1.SSS1)

用 [V100 SXM2](https://images.nvidia.com/content/technologies/volta/pdf/tesla-volta-v100-datasheet.pdf) 和 [HGX B200](https://www.nvidia.com/en-us/data-center/hgx/) 的单 GPU 规格对照：显存带宽从 **0.9 TB/s** 到最高 **8 TB/s**，约 9 倍；稠密 FP16 Tensor Core 峰值从 **125 TFLOPS** 到约 **2,250 TFLOPS**，约 18 倍。B200 的算力按 HGX 表的八卡稀疏峰值除以 16 折算，不是 GEMM 实测。算力增长快于显存带宽，能否在片上复用矩阵块就更重要。

整卡有多少 SM，与单个 SM 能同时驻留多少线程，是两个问题。

## 2. CUDA 线程层级与 SM 的执行结构

RTX 4090 标有 16,384 个 CUDA Core，分布在 128 个 SM 里，每个 SM 有 128 条 FP32 执行通道。一个 SM 最多却能同时驻留 48 个 Warp，也就是 1,536 个线程。**驻留**指线程已经在 SM 上占有资源、可以等待或继续执行；不等于 1,536 个线程同一拍都在做乘法。[NVIDIA Ada 架构白皮书](https://images.nvidia.com/aem-dam/Solutions/Data-Center/l4/nvidia-ada-gpu-architecture-whitepaper-V2.02.pdf) · [Ada Tuning Guide](https://docs.nvidia.com/cuda/archive/12.4.1/ada-tuning-guide/index.html)

### 2.1 Grid、CTA、Warp 与 SM 的映射关系

CUDA 用 Grid、Block 和 Thread 表达并行工作，GPU 则用 SM 及其内部执行资源完成这些工作。两者是软件组织与硬件执行的关系，不是相同层级的部件。

- **Grid（网格）**：一次 Kernel Launch 提交的所有线程块。
- **CTA（Thread Block，线程块）**：分配到一个 SM 的工作单元。同一 CTA 内的线程共享该线程块分配的 Shared Memory，可以通过块内屏障同步。
- **Warp**：一个 CTA 按线程的线性编号划分得到的执行组，每组 32 个线程；最后一组不足 32 个时，未使用的 lane 不执行有效工作。
- **SM（Streaming Multiprocessor）**：实际承载 CTA 的硬件。资源允许时，同一个 SM 可以同时驻留多个 CTA，内部的 Warp Scheduler 从就绪 Warp 中选择指令发射。

例如，把后面的 32 × 48 灰度图交给一个 Grid，使用每 CTA 256 个线程，每个线程处理一个像素：Grid 里需要 6 个 CTA，每个 CTA 内有 8 个 Warp。全部 48 个 Warp 不一定在同一个 SM 上。GPU 给不同 SM 分派 CTA，一个 CTA 的全部线程在同一 SM 上执行；一个 SM 能同时驻留多少 CTA，取决于线程数、Warp 数、寄存器、Shared Memory 与硬件的 Block 数上限。当前驻留的 CTA 完成后，资源可用于后续 CTA，所以 Grid 的 Block 数可以远大于整卡的 SM 数。

从 Hopper 开始，**Thread Block Cluster（线程块簇）** 增加了一个可选的协作层级。同一 Cluster 内的 CTA 保证在同一 GPC 内共同调度，可同步并访问彼此的 Shared Memory（Distributed Shared Memory，DSMEM）。每个 CTA 仍属于一个 SM，其他 Cluster 并不自动共享这些地址。Blackwell 的 2-CTA MMA 利用这种跨 CTA 的协作能力，让两个 SM 共同完成一次矩阵乘加，具体的数据复用方式见第 6.3 节。[CUDA Programming Guide：编程模型](https://docs.nvidia.com/cuda/archive/13.1.0/cuda-programming-guide/01-introduction/programming-model.html)

### 2.2 一行像素为什么只需要一条指令

把一张 32 × 48 的灰度图调亮：每个线程读一个像素，乘 2 后用 `min(亮度, 255)` 限制上限，再写回。一行正好 32 个线程，由一个 Warp 执行同一条乘法指令，各 lane 用自己的数据，例如 80 × 2 或 180 × 2。原亮度从 128 起才会超过 255；这几步是算法，不一定各对应一条机器指令。

这就是 **SIMT（Single Instruction, Multiple Threads）**：程序按线程写，硬件通常按 Warp 发射；每个线程仍有各自的数据。规格里的 CUDA Core 指执行单元，不是一颗能自己取指、独立运行程序的 CPU 核。读取和写回也不是这 32 条 FP32 通道在做，它们走 Load/Store 单元。[CUDA Programming Guide：SIMT](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-c-programming-guide/index.html#simt-architecture)

### 2.3 同一个 Warp 里只有 8 个像素要封顶

假设一行有 8 个像素翻倍后大于 255。如果这段代码真的生成了分支，执行封顶路径时，硬件用掩码（mask）只让这 8 个 lane 生效；其余 24 个不改变结果。回到共同的写回路径时，32 个线程各自写出自己的值。如果两条分支路径都有工作，同一个 Warp 上要分别执行相应路径，有用的 lane 变少，这就是 Warp Divergence。实际编译器也可能把短分支变成谓词指令，或把封顶写成无分支的最小值运算；这张图只说明掩码在做什么。

如果同一个 Warp 中恰好 16 个线程走 if、16 个走 else，两条路径各有 10 条指令，那么这个简化例子要分别发出两组共 **20 条**，每组只有一半 lane 生效。对比所有线程同走一条路径时，只发那条路径的 **10 条**。这才是分支分化损失的来源；不同 Warp 选择不同路径本身并不是这类 Warp 内分化。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 730px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：Warp 分支掩码：8 个 lane 生效"><img width="730" height="245" src="../public/images/figures/nvidia-gpu-architecture/warp-active-mask.png" alt="Warp 分支掩码：8 个 lane 生效" loading="lazy" /></button></div>
  <figcaption><strong>图 2-1｜分支掩码。</strong> 这一条封顶指令只有 8 ÷ 32 = 25% 的 lane 生效；其余 lane 保留翻倍后、未封顶的值。这个比例只描述这一条指令，不能当作整个程序的利用率。</figcaption>
</figure>
</div>

### 2.4 第一个 Warp 等数据，寄存器不搬家

**Warp 0 发出读取后，要等像素值回来才能乘；这时 Warp 1、2 可以先发自己的读取。** 它们已经驻留在 SM 上，换一个 Warp 发指令不用把寄存器搬进搬出，也不是抢占整个 GPU 程序。

等待期间，Warp 仍占着驻留槽和寄存器：地址、亮度等值留在寄存器里，执行进度和等待状态由 SM 保管。

### 2.5 延迟隐藏：等待还在，只是不让执行单元干等

一个调度器轮流给 12 个 Warp 发指令。简化模型里，每个 Warp 做四步：读像素、乘、把结果限制在 255、写回。第 1–12 拍各发一次读取，读取发出后有 11 拍不能发依赖它的指令，所以 Warp 0 到第 13 拍才能发乘法。

<div style="max-width: 100%; overflow-x: auto;">
<table style="display: table; width: auto; max-width: 100%; margin: 1rem auto;">
<thead><tr><th style="text-align:center">发射拍</th><th style="text-align:left">这个调度器在做什么</th></tr></thead>
<tbody>
<tr><td style="text-align:center">1–12</td><td style="text-align:left">给 Warp 0–11 依次发出读取</td></tr>
<tr><td style="text-align:center">13–24</td><td style="text-align:left">依次发出乘法</td></tr>
<tr><td style="text-align:center">25–36</td><td style="text-align:left">依次发出封顶</td></tr>
<tr><td style="text-align:center">37–48</td><td style="text-align:left">依次发出写回</td></tr>
</tbody>
</table>
</div>

**表 2-1｜12 个 Warp 的简化发射时间线。** 逐个做完需 12 × (4 + 11) = **180 拍**，其中 132 拍没有发射；交错后需 **48 拍**。3.75 倍是本例的时间比，不是 RTX 4090 实测。没有就绪 Warp，或目标单元没空时，仍会停。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 730px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：12 个 Warp 逐拍交错发射图"><img width="730" height="383" src="../public/images/figures/nvidia-gpu-architecture/warp-latency-hiding.png" alt="12 个 Warp 逐拍交错发射图" loading="lazy" /></button></div>
  <figcaption><strong>图 2-2｜12 个 Warp 的错开发射。</strong> 每行是一个 Warp；底部把各行占用的发射槽合在同一条时间线上。</figcaption>
</figure>
</div>

### 2.6 把四个分区拼回一个 SM

NVIDIA GeForce RTX 4090 采用 Ada Lovelace 架构，它的每个 SM 都分成四个处理分区，每个分区有自己的 Warp Scheduler、发射单元和寄存器堆，也有 32 条可执行 FP32 的通道（其中 16 条兼做 INT32）。全 SM 共 65,536 个 32 位寄存器，四个分区共享配置为 L1 Cache／Shared Memory 的 128 KiB 片上存储。[NVIDIA Ada 架构白皮书：SM 框图](https://images.nvidia.com/aem-dam/Solutions/Data-Center/l4/nvidia-ada-gpu-architecture-whitepaper-V2.02.pdf) · [Ada Tuning Guide：片上存储](https://docs.nvidia.com/cuda/archive/12.4.1/ada-tuning-guide/index.html)

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 540px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：NVIDIA 官方 Ada Lovelace SM 架构图"><img width="540" height="777" src="../public/images/figures/nvidia-gpu-architecture/ada-sm.png" alt="NVIDIA 官方 Ada Lovelace SM 架构图" loading="lazy" /></button></div>
  <figcaption><strong>图 2-3｜NVIDIA 官方 Ada Lovelace SM 框图。</strong> 从上往下看，每个分区都有 L0 指令缓存、Warp Scheduler、Dispatch 和 16,384 个 32 位寄存器。FP32、INT32、LD/ST、SFU 和 Tensor Core 是不同执行资源；最下面的 L1／Texture Cache／Shared Memory 由四个分区共用。<a href="https://www.nvidia.cn/geforce/news/rtx-40-series-vram-video-memory-explained/">来源：NVIDIA GeForce 技术文章</a></figcaption>
</figure>
</div>

<div style="max-width: 100%; overflow-x: auto;">
<table style="display: table; width: auto; max-width: 100%; margin: 1rem auto;">
<thead><tr><th style="text-align:left">观察范围</th><th style="text-align:left">数字</th><th style="text-align:left">这些数字在数什么</th></tr></thead>
<tbody>
<tr><td style="text-align:left">整卡 RTX 4090</td><td style="text-align:left">128 个启用的 SM；16,384 个 CUDA Core</td><td style="text-align:left">128 SM × 128 条 FP32 通道</td></tr>
<tr><td style="text-align:left">一个 SM 的执行通道</td><td style="text-align:left">4 个分区 × 32 条 = 128</td><td style="text-align:left">每个分区 16 条 FP32 专用，16 条 FP32／INT32 共用</td></tr>
<tr><td style="text-align:left">一个 SM 的 Warp</td><td style="text-align:left">48 × 32 = 1,536 个线程</td><td style="text-align:left">驻留上限，不是同拍实际执行的线程数</td></tr>
<tr><td style="text-align:left">一个 SM 的寄存器堆</td><td style="text-align:left">65,536 个 32 位寄存器，合 256 KiB</td><td style="text-align:left">每区 16,384 个，合 64 KiB；是线程状态的存放空间</td></tr>
<tr><td style="text-align:left">一个 SM 的 L1／Shared Memory</td><td style="text-align:left">128 KiB 统一空间；Shared Memory 可配置到 100 KiB/SM</td><td style="text-align:left">SM 的四个分区共用；不是线程的寄存器</td></tr>
</tbody>
</table>
</div>

**表 2-2｜RTX 4090 的数字怎么对上。** 理想情况下四个调度器每拍可各发射一条就绪的 Warp 指令。全卡驻留线程的架构上限是 128 × 1,536 = **196,608**；实际要看每个 Block 的资源配置，不是每拍完成的线程数。容量按 1 KiB = 1,024 字节换算。[NVIDIA Ada 架构白皮书](https://images.nvidia.com/aem-dam/Solutions/Data-Center/l4/nvidia-ada-gpu-architecture-whitepaper-V2.02.pdf) · [Ada Tuning Guide](https://docs.nvidia.com/cuda/archive/12.4.1/ada-tuning-guide/index.html)

回到第 2.1 节的像素例子：每个 CTA 有 256 个线程，也就是 8 个 Warp。RTX 4090 单 SM 最多驻留 48 个 Warp，因此只按 Warp 数计算，最多可驻留六个这样的 CTA；实际分派并不保证六块都在同一个 SM。如果换一个 kernel，每线程要 64 个寄存器，单看寄存器预算，65,536 ÷ 64 = **1,024 个线程**，最多 32 个 Warp，只有 48 个驻留槽的 **2/3**。实际还要看寄存器分配粒度、Shared Memory 和 Block 限额。换句话说，想用更多 Warp 来隐藏延迟，先要有地方放它们的状态。

## 3. Warp 调度与指令依赖

驻留的 Warp 只能由所属分区的调度器发射；能不能发，还要看指令依赖和执行单元。

### 3.1 Warp 0 和 4 为什么会互相抢

在这组实验里，**Warp 0 和 4 共用一个调度器，都就绪时一拍只能发一条；Warp 0 和 1 分属两个调度器，可以同一拍各发一条。**

<div style="max-width: 100%; overflow-x: auto;">
<table style="display: table; width: auto; max-width: 100%; margin: 1rem auto;">
<thead><tr><th style="text-align:left">测试</th><th style="text-align:right">Warp 0 和 1</th><th style="text-align:right">Warp 0 和 4</th></tr></thead>
<tbody>
<tr><td style="text-align:left">乘法互不依赖</td><td style="text-align:right">约 14 万拍</td><td style="text-align:right">约 27 万拍</td></tr>
<tr><td style="text-align:left">每次乘法依赖上一次的结果</td><td style="text-align:right">约 53 万拍</td><td style="text-align:right">约 53 万拍</td></tr>
</tbody>
</table>
</div>

**表 3-1｜同一个 SM、同样的乘法次数，只换 Warp 编号。** 表中是两个 Warp 跑完整段循环的总周期，不是单条指令延迟。该实验按 Warp 槽位号对 4 取余分配分区，不是 CUDA 通用保证。[Warp 分区微基准](https://www.bilibili.com/video/BV1tx15zDE7R/)

乘法有依赖时，一个 Warp 发完要等约 4 拍才能发下一条，另一个 Warp 可以利用这段空档，所以表中第二行没有变慢。实验在同一分区放 1–4 个这样的 Warp 时都约耗 50 万拍，放第 5 个才增至约 60 万拍。

另一组实验把 **16 个单 Warp Block** 放在同一 SM，四个分区各得到 4 个 Warp；反过来，只有一个 32 线程 Block 时，只能占用一个分区。分区不是按整个 Block 绑定的。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 730px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：Warp 发射前的三个就绪条件"><img width="730" height="240" src="../public/images/figures/nvidia-gpu-architecture/warp-issue-conditions.png" alt="Warp 发射前的三个就绪条件" loading="lazy" /></button></div>
  <figcaption><strong>图 3-1｜Warp 发射前的三个检查。</strong> 静态间距是「等够几拍」：上一条指令的 Stall Count 由编译器写入，规定这个 Warp 最早何时能发下一条。动态依赖是「等结果回来」：例如 Load 何时完成要看命中哪级缓存，用它结果的乘法必须等硬件把对应的依赖计数器清零。两项都满足后，目标执行单元还得有空。</figcaption>
</figure>
</div>

### 3.2 固定延迟：编译器写 Stall Count

下面换成一段调亮反汇编：乘数是 1.5，前一节用乘 2 来说明分支掩码。

**Stall Count 是上一条指令给同一 Warp 留的最短发射间距。** 下面这七条 SASS 指令的间距之和为 **23 个周期**，其中 7 个周期发指令；这个时间尚未计入动态访存等待。

<div style="max-width: 100%; overflow-x: auto;">
<table style="display: table; width: auto; max-width: 100%; margin: 1rem auto;">
<thead><tr><th style="text-align:center">序号</th><th style="text-align:left">SASS</th><th style="text-align:left">工作</th><th style="text-align:right">Stall Count</th><th style="text-align:left">动态依赖</th></tr></thead>
<tbody>
<tr><td style="text-align:center">1</td><td style="text-align:left"><code>IMAD</code></td><td style="text-align:left">算像素下标</td><td style="text-align:right">4</td><td style="text-align:left"></td></tr>
<tr><td style="text-align:center">2</td><td style="text-align:left"><code>IMAD.WIDE</code></td><td style="text-align:left">算读地址</td><td style="text-align:right">6</td><td style="text-align:left"></td></tr>
<tr><td style="text-align:center">3</td><td style="text-align:left"><code>LDG</code></td><td style="text-align:left">读亮度</td><td style="text-align:right">1</td><td style="text-align:left">登记 2 号</td></tr>
<tr><td style="text-align:center">4</td><td style="text-align:left"><code>IMAD.WIDE</code></td><td style="text-align:left">算写地址</td><td style="text-align:right">1</td><td style="text-align:left">不依赖这次读取</td></tr>
<tr><td style="text-align:center">5</td><td style="text-align:left"><code>FMUL</code></td><td style="text-align:left">亮度乘 1.5</td><td style="text-align:right">5</td><td style="text-align:left">等 2 号</td></tr>
<tr><td style="text-align:center">6</td><td style="text-align:left"><code>FMNMX</code></td><td style="text-align:left">与 255 取较小值</td><td style="text-align:right">5</td><td style="text-align:left"></td></tr>
<tr><td style="text-align:center">7</td><td style="text-align:left"><code>STG</code></td><td style="text-align:left">写回</td><td style="text-align:right">1</td><td style="text-align:left"></td></tr>
</tbody>
</table>
</div>

**表 3-2｜调亮像素的七条 SASS 指令。** 第 3 条 LDG 的 Stall Count 为 1，不表示 Load 一个周期就完成；第 5 条 FMUL 还得等这笔读取的动态依赖。

一组 RTX A6000 微基准测得，连续依赖的 FMUL 发射间隔是 **4 个周期**。像素封顶示例的乘法后则留了 **5 个周期**。在两组指令组合中，把相应的间距手动缩短一个周期，消费者就读到了旧值。这里数的是生产者与消费者的依赖间距，并不是有足够多独立指令时的平均发射间隔。Scoreboard 负责跟踪指令依赖，不必把它理解成每个寄存器都配一份完整账本。

### 3.3 可变延迟：登记请求，等结果回来再销账

同一条 Load 命中不同层级，等待时间可能差很多。一组微基准给出的量级是 **L1 约 40 个周期、L2 约 256 个周期、显存约 550 个周期**，不能拿来替所有访存填固定延迟。以图里的六个 Dependency Counter 为例，Load 发出时登记到 2 号，结果可用时销账；依赖它的浮点乘要等 2 号归零。第 4 条指令计算写地址，不使用 Load 的结果，可以先发。

把 L1 等待代入这七条指令，单个 Warp 独占分区的示例时间线共有 **61 个周期**，其中 **54 个周期没有发射新指令**。这是这组依赖关系和假定时序的结果，不是所有 L1 命中的固定开销。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 730px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：LDG 动态依赖和第 2 号计数器"><img width="730" height="262" src="../public/images/figures/nvidia-gpu-architecture/load-dependency.png" alt="LDG 动态依赖和第 2 号计数器" loading="lazy" /></button></div>
  <figcaption><strong>图 3-2｜LDG 到 FMUL 的动态依赖。</strong> 对照表中的第 3、4、5 条，看 2 号计数器何时登记、何时清零。</figcaption>
</figure>
</div>

最后还要有空闲执行单元。RTX 4090 的一个分区有 **16 条 FP32 专用通道、16 条 FP32／INT32 共用通道**，所以一个 Warp 的 FP32 指令可以用到 32 条通道，INT32 只能用其中 16 条。一组吞吐测试测得，浮点乘、整数乘加、整数异或的平均发射间隔分别为 **1.02、2.01、1.97 个周期**；浮点和整数流交错时为 **1.08 个周期**。这些是多条指令的平均值，不是单条依赖指令等待结果的延迟。[NVIDIA Ada 白皮书](https://images.nvidia.com/aem-dam/Solutions/Data-Center/l4/nvidia-ada-gpu-architecture-whitepaper-V2.02.pdf)

## 4. Tensor Core 的矩阵乘加

一组 [RTX A6000 的矩阵乘法基准](https://www.bilibili.com/video/BV1dJ1Cz7Eo9/)用两个 **8192 × 8192** 的矩阵（M = N = K = 8,192）比较普通计算通道与 Tensor Core，后者约快 **3.7 倍**。这是该 16 位矩阵乘法测试的结果，不是峰值吞吐比。两种执行方式的差别，可以在一个 **16 × 16** 的输出块、K = 16 的一批乘加中看清。

### 4.1 同一块输入为什么要读很多次

A 和 B 分别取 16 × 16 个元素，共 **512** 个输入。输出有 **256** 个元素，每个做 16 次乘加，一共 **4,096 次 FMA**。A 中一个元素会乘上 B 的 16 个不同列元素；B 中一个元素也会被 A 的 16 行复用。**FMA（Fused Multiply-Add）** 是融合乘加运算，按常用口径每次计 2 FLOP。

A100 的一个分区有 16 条 FP32 通道。`FFMA` 是 NVIDIA 的 FP32 融合乘加机器指令；一个 Warp 发一条 `FFMA`，32 个线程各做一次 FMA，4,096 ÷ 32 = **128 条 Warp 指令**；32 个 lane 通过 16 条通道分两拍执行，算术通道的下界是 **256 拍**。每条指令还得提供两个乘数与旧累加值，并写回结果。这里数的是指令与逻辑操作数，不是实测的寄存器堆物理访问次数。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 730px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：A100 HMMA：B 和输出按列切成两半"><img width="730" height="345" src="../public/images/figures/nvidia-gpu-architecture/hmma-output-tiles.png" alt="A100 HMMA：B 和输出按列切成两半" loading="lazy" /></button></div>
  <figcaption><strong>图 4-1｜16 × 16 输出的两个 16 × 8 区域。</strong> 第一条 HMMA 用 A 的全部 16 行和 B 的左 8 列，得到 D 的左 8 列；第二条仍用同一块 A，换成 B 的右 8 列。横切的是 N，不是把 K 分两半。同一个 D 元素跨多批累加时，才沿 K 换下一批 A 列、B 行。</figcaption>
</figure>
</div>

### 4.2 两条 HMMA 如何做完这块输出

[反汇编示例](https://www.bilibili.com/video/BV1dJ1Cz7Eo9/)里有 8 条 `LDG.E` 读、2 条 `HMMA.16816.F32` 乘加、4 条 `STG.E.64` 写。每条 HMMA 计算一个 16 × 8 输出块，K = 16，即 **2,048 次 FMA**；输入是 16 位，累加是 FP32。按 A100 单分区峰值 **256 FMA/周期**，两条 HMMA 的算术工作量是 **16 个周期**，不含搬运和等待。

Tensor Core 不用逐次发标量乘加：送入一块数据，一个 A 元素可在指令内部复用于 8 个输出列，一个 B 元素复用于 16 个输出行。普通 FFMA 也能复用寄存器里的输入，不是每次都去显存取。这次对照的 256 个输出相同，不代表任意输入和累加顺序都逐位相同。

<div style="max-width: 100%; overflow-x: auto;">
<table style="display: table; width: auto; max-width: 100%; margin: 1rem auto;">
<thead><tr><th style="text-align:left">指标：同一分区、同一块 4,096 次 FMA</th><th style="text-align:right">普通通道</th><th style="text-align:right">Tensor Core</th></tr></thead>
<tbody>
<tr><td style="text-align:left">完成乘加的 Warp 指令</td><td style="text-align:right">128 条 FFMA</td><td style="text-align:right">2 条 HMMA</td></tr>
<tr><td style="text-align:left">计算段每 lane 的 32 位操作数槽位</td><td style="text-align:right">512</td><td style="text-align:right">28</td></tr>
<tr><td style="text-align:left">只按算术吞吐折算</td><td style="text-align:right">256 拍</td><td style="text-align:right">16 拍</td></tr>
</tbody>
</table>
</div>

**表 4-1｜普通通道与 Tensor Core 的操作数对照。** 按每个 lane 数逻辑操作数：128 条 FFMA 各有 3 个输入、1 个输出，共 512 个槽位。按 [NVIDIA PTX 的 `mma.m16n8k16` 矩阵片段定义](https://docs.nvidia.com/cuda/parallel-thread-execution/#warp-level-matrix-fragment-mma-16816-float)，每条 MMA 的 A、B 分别占 4、2 个打包槽位（每槽两个 16 位值），FP32 累加输入 C 和结果 D 各占 4 个槽位。因此两条 MMA 共 2 × (4 + 2 + 4 + 4) = 28 个槽位。这里只数计算指令的逻辑输入和输出，不是不同寄存器的数量、整个 Warp 的计数或物理寄存器堆读写次数。

<div style="max-width: 100%; overflow-x: auto;">
<table style="display: table; width: auto; max-width: 100%; margin: 1rem auto;">
<thead><tr><th style="text-align:left">硬件</th><th style="text-align:right">每个 SM 的 FP16 Tensor Core 峰值（稠密）</th></tr></thead>
<tbody>
<tr><td style="text-align:left">V100</td><td style="text-align:right">512 FMA/拍</td></tr>
<tr><td style="text-align:left">A100</td><td style="text-align:right">1,024 FMA/拍</td></tr>
<tr><td style="text-align:left">H100</td><td style="text-align:right">2,048 FMA/拍</td></tr>
<tr><td style="text-align:left">B200</td><td style="text-align:right">4,096 FMA/拍</td></tr>
</tbody>
</table>
</div>

**表 4-2｜代际比较。** 只比较每 SM、每拍、稠密 FP16，不混入低精度或结构化稀疏。Ampere 起还支持 **TF32**：可以从 FP32 输入出发，用 TF32 乘法精度和 FP32 累加；这不等于执行全 FP32 精度的乘法。[NVIDIA Ampere 架构](https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/)

## 5. Hopper 的 Warpgroup 矩阵乘加

**H100 的 Tensor Core 更快，旧指令搬小块数据就更容易跟不上。** Hopper 引入了 WGMMA（Warpgroup Matrix Multiply-Accumulate）：同一线程块内编号从 4 的倍数起的四个连续 Warp（128 个线程）组成一个 Warpgroup，共同发出一条矩阵乘加指令。 在同一块卡的 [16 位 GEMM 基准](https://www.bilibili.com/video/BV1EYkHzEEib/)里，HMMA 和 WGMMA 路径分别达到同一理论峰值的 **65% 和 88%**，相差 23 个百分点，实际吞吐约为原来的 **1.35 倍**。

按同一份算术工作量估算，这两条旧 HMMA 的 4,096 次乘加在 A100 一个分区是 16 拍，在 H100 对应峰值下是 8 拍；同一个小 tile 却还有合计 14 条机器指令要发。实际内核可以重叠或重新排布那些指令，所以不能拿 8/14 去推开头的实测利用率。

### 5.1 A、B 留在 Shared Memory，发指令时交地址

在旧例子里，Warp 先把 A、B 搬到线程寄存器，再让 Tensor Core 读。在这里采用的 **共享内存 × 共享内存**变体里，程序先把 A、B 放到 Shared Memory，WGMMA 带的是两个 **descriptor**，描述矩阵块在哪里、怎样排布。Tensor Core 可以直接取用，不必让各线程先把整块操作数抄进寄存器。WGMMA 也有 A 来自寄存器的变体；不能把这一点写成所有 WGMMA 都固定从 Shared Memory 读两边。

### 5.2 一条指令做大多少，按 M × N × K 算

沿用相同矩阵乘法，换成 **128 × 256** 输出，先只累加 K = 16 这一批。总量是 **524,288 次 FMA**。旧 HMMA 每条做 16 × 8 × 16 = **2,048** 次，要发 **256 条**；用 Hopper 的 **m64n256k16** 变体，每条覆盖 **262,144** 次，两个 Warpgroup 各算 64 行，只要 **2 条**。这才是「单条指令 128 倍」对应的形状。换成 **m64n128k16** 时，单条只有 131,072 次 FMA，是旧例子的 **64 倍**。两种形状不能混写。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 730px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：同一输出块在 A100、H100、B200 上的切法"><img width="730" height="302" src="../public/images/figures/nvidia-gpu-architecture/mma-tiling-generations.png" alt="同一输出块在 A100、H100、B200 上的切法" loading="lazy" /></button></div>
  <figcaption><strong>图 5-1｜同一块输出的三种切法。</strong> A100 切成 8 个行段 × 32 个列段；H100 由两个 Warpgroup 各算 64 行；B200 的示例指令覆盖整块。三种路径都只对同一批 K = 16 进行部分累加。</figcaption>
</figure>
</div>

形状变大也改变了块内复用：对于这里选的两个指令形状，一项 A 乘到的输出列数从 **8** 增到 **256**，一项 B 参与的输出行数从 **16** 增到 **64**。这是单条指令里的使用次数，不是显存读次数。

### 5.3 发出后可以做别的，到用结果时再等

WGMMA 是异步矩阵乘加。当前批还在算时，可以用另一块缓冲区准备下一批 A、B。用 `wgmma.commit_group` 提交一组操作；读累加结果或覆盖这组操作仍在用的输入缓冲区之前，用 `wgmma.wait_group` 等对应的组完成。PTX 指令族叫 **WGMMA**（如 `wgmma.mma_async`），Hopper 反汇编里看到的是 **HGMMA**。[NVIDIA PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/#asynchronous-warpgroup-level-matrix-multiply-accumulate-instructions)

每个 64 × 256 输出块有 16,384 个 FP32 累加值，由 Warpgroup 的 128 个线程分摊，即 **每线程 128 个累加值**。输出块越大，寄存器压力越高。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 730px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：Hopper WGMMA 与下一批数据准备的重叠"><img width="730" height="258" src="../public/images/figures/nvidia-gpu-architecture/wgmma-overlap.png" alt="Hopper WGMMA 与下一批数据准备的重叠" loading="lazy" /></button></div>
  <figcaption><strong>图 5-2｜本批计算与下一批准备重叠。</strong> 按单 SM 的稠密 FP16 峰值，262,144 ÷ 2,048 = <strong>128 个周期</strong>的算术工作量。这不是指令完成延迟；图只表示哪些工作有机会重叠。</figcaption>
</figure>
</div>

## 6. Blackwell 的 Tensor Memory 与 2-CTA MMA

仍用 **128 × 256** 的输出块。用 FP32 累加，需要 **128 × 256 × 4 = 131,072 字节 = 128 KiB**。一块 SM 的寄存器堆有 **256 KiB**；单是这块累加结果就占一半。如果均摊给 128 个线程，每线程得放 **256 个 FP32 累加值**，已经超过每线程 255 个寄存器的上限，还没给地址和临时量留位置。Hopper 的示例拆成两个 Warpgroup，合计 256 个线程。

### 6.1 不再拿线程的寄存器保存中间结果

以 B200（SM100）为例，每个 SM 都有 **Tensor Memory（TMEM）**，容量为 **128 lane × 512 列 × 4 字节 = 256 KiB**。Tensor Core 把中间累加结果留在 TMEM，不用线程寄存器存这块结果；要做后处理时，再用 `tcgen05.ld` 读回寄存器。RTX 5090 同样属于 Blackwell，但它是 SM120，不走这里的 `tcgen05` 路径。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 730px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：128×256 累加结果在 TMEM 中的位置"><img width="730" height="328" src="../public/images/figures/nvidia-gpu-architecture/tmem-layout.png" alt="128×256 累加结果在 TMEM 中的位置" loading="lazy" /></button></div>
  <figcaption><strong>图 6-1｜128 × 256 的 FP32 累加块占用一半 TMEM。</strong> 图中覆盖全部 128 行、256 列；画在左侧不表示实际地址必须从第 0 列起。</figcaption>
</figure>
</div>

### 6.2 同一个输出块从 256 条变成 2 条、再到 1 条

这里比较的是单 CTA 的 B200 `tcgen05.mma.cta_group::1` 路径，一条 MMA 由 **一个线程发出**，并由 Tensor Core 并行执行整个 tile；这不等于负责准备数据、申请/释放 TMEM 或读回结果的也只有一个线程。指令带 A/B 的 descriptor 和目标 TMEM 地址。若 K = 16，**128 × 256 × 16 = 524,288** 次 FMA，以单 SM 稠密 FP16 峰值 **4,096 FMA/拍**换算是 **128 拍的算术工作量**，不是一次完整指令的实测延迟。

<div style="max-width: 100%; overflow-x: auto;">
<table style="display: table; width: auto; max-width: 100%; margin: 1rem auto;">
<thead><tr><th style="text-align:left">示例指令与单条 M×N×K</th><th style="text-align:right">发几条</th><th style="text-align:left">谁发</th><th style="text-align:left">A、B 从哪读</th><th style="text-align:left">FP32 累加存哪</th></tr></thead>
<tbody>
<tr><td style="text-align:left">A100 HMMA：16×8×16</td><td style="text-align:right">256</td><td style="text-align:left">1 个 Warp</td><td style="text-align:left">线程寄存器</td><td style="text-align:left">线程寄存器</td></tr>
<tr><td style="text-align:left">H100 WGMMA：64×256×16</td><td style="text-align:right">2</td><td style="text-align:left">4 个 Warp</td><td style="text-align:left">Shared Memory</td><td style="text-align:left">线程寄存器</td></tr>
<tr><td style="text-align:left">B200 tcgen05.mma：128×256×16</td><td style="text-align:right">1</td><td style="text-align:left">1 个线程</td><td style="text-align:left">Shared Memory</td><td style="text-align:left">TMEM</td></tr>
</tbody>
</table>
</div>

**表 6-1｜同一块 128×256 输出、K = 16 的三条路径。** 指令数不计搬运、等待和写回。后两行列的是这里采用的 Shared Memory 输入变体；「谁发」指一条 MMA 的发射者，不是整个内核的线程数。在一组 [内核编译对照](https://www.bilibili.com/video/BV1FMkRzyEyN/)中，H100 某个内核每线程用了约 90 个寄存器，其中 64 个装累加值；B200 示例约 16 个。两例 tile 和实现不同，这些是编译结果，不是架构固定用量。

实际流程是先申请 TMEM 列、准备 Shared Memory 中的 A/B，再逐批发 MMA，让 Tensor Core 更新同一块累加结果。最后一批完成后读回做后处理，再释放 TMEM。

### 6.3 两个 CTA 如何协同计算并减少输入搬运

单个 SM 的 Shared Memory 和 TMEM 容量有限。Blackwell SM100 可以让两个位于不同 SM 的 CTA 结对，由 Leader CTA 的一个线程发出 `tcgen05.mma.cta_group::2`，启动两个 SM 的 Tensor Core 协同完成同一块矩阵乘加。不是 Leader 独自完成计算、另一侧只等待。

以 [NVIDIA CUTLASS 的 2-SM GEMM 示例](https://github.com/NVIDIA/cutlass/blob/main/examples/cute/tutorial/blackwell/04_mma_tma_2sm_sm100.cu) 为例，两个 CTA 分别安排自己的 TMA（Tensor Memory Accelerator，用于异步搬运矩阵块）数据准备。各自把所需的 A、B 分片放入本地 Shared Memory，数据就绪后由 Leader 发 MMA；硬件联合消费两侧输入，分别更新两个 SM 的 TMEM。累加完成后，两侧各自的线程再读取本地 TMEM、执行后处理和写回。这里的协作发生在同一 GPU 的两个 SM 之间，不是跨 GPU 的 NVLink 通信，也不等于把另一侧数据先复制到 Leader 的 Shared Memory 再算。

为什么要这样做？固定输出形状为 **256 × 256**，只看 K = 16 的一次 FP16 乘加、FP32 累加。A 为 256 × 16，B 为 16 × 256，D 为 256 × 256。若两个 SM 独立计算，上下各负责 D 的 128 行，每侧需要 4 KiB 的 A 和完整的 8 KiB 的 B，共 12 KiB。采用 2-CTA MMA 时，A 仍按行分给两侧，B 按列分成两份，每侧只准备 4 KiB 的 B，A+B 一共 8 KiB。两个 SM 的计算量不变，合计少在 Shared Memory 摆放一份 8 KiB 的 B。

两侧的 Tensor Core 都需要用到完整 B 的逻辑数据，只是 B 的物理存储分布在两个 SM 的 Shared Memory 中。这种 2-CTA MMA 的硬件协作不同于普通 CTA 通过 DSMEM 显式读写对端，也不同于 TMA Multicast 将同一份数据复制到多个 CTA 的 Shared Memory。它减少了重复准备和存放同一输入块的需求，并不意味着 SM 之间没有数据传递，或 HBM 实测流量、Kernel 延迟按上述容量等比例下降。

CUTLASS 示例使用 256 × 256 × 16 的单条 2-SM MMA，实际 K tile 为 64，因此累计 4 条这样的 MMA。数据准备、计算完成通知和 Buffer 复用都需要同步，不能用一条指令的数量估算整个 Kernel 的耗时。[NVIDIA PTX ISA：Tensor Memory 与 tcgen05](https://docs.nvidia.com/cuda/parallel-thread-execution/#tensorcore-5th-generation-family-of-instructions)

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 730px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：2-CTA：A 按行和 B 按列分摊"><img width="730" height="347" src="../public/images/figures/nvidia-gpu-architecture/two-cta-tiling.png" alt="2-CTA：A 按行和 B 按列分摊" loading="lazy" /></button></div>
  <figcaption><strong>图 6-2｜2-CTA 的 A、B 和输出怎么切。</strong> 下半块 D 也需要 B 的左半，上半块同样需要 B 的右半；每个 SM 的结果按输出行划分，不是一个只算左列、另一个只算右列。</figcaption>
</figure>
</div>

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 580px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：两个 SM 各算或 2-CTA 的输入摆放量"><img width="580" height="201" src="../public/images/figures/nvidia-gpu-architecture/two-cta-input-bytes.png" alt="两个 SM 各算或 2-CTA 的输入摆放量" loading="lazy" /></button></div>
  <figcaption><strong>图 6-3｜2-CTA 每个 SM 少摆放 4 KiB 的 B。</strong> 这里数的是 Shared Memory 中的输入量，不是 kernel 的提速比例。</figcaption>
</figure>
</div>

**MegaMoE 中的实际分工。** 上面的 FP16 算例是 CUTLASS 的通用 M 维切分，不是 MegaMoE 的具体布局。在 DeepGEMM 的 SM100 FP8/FP4 MegaMoE 推理实现中，MMA 采用 SwapAB，将权重 B 的描述符作为指令的第一个操作数。在逻辑 GEMM 坐标中，两个 CTA 分别搬运激活 A 的不同 M 子块和权重 B 的不同 N Block，各自写回对应的 N Block。相比两个独立的 N Block，结对计算使两侧共享激活 A 的逻辑数据；这时应讨论 A 的复用，而不是直接套用前面节省 B 的 8 KiB 数字。两个 CTA 的 TMA Load Warp 都参与数据准备，用 Barrier 标记就绪；Leader 的 MMA Issue Warp 选出一个线程，在 K 循环中逐条发出 2-SM MMA，而不是整次 GEMM 只发一条指令。[DeepGEMM MegaMoE SM100 推理实现](https://github.com/deepseek-ai/DeepGEMM/blob/main/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference.cuh)

MegaMoE 还在同一个融合 Kernel 里安排不同 Warp 处理跨 Rank 的 Token Dispatch、GEMM 输入准备、MMA 发射和 Epilogue。EP 的跨 GPU 通信与两个 SM 的矩阵乘协作属于不同层级；2-CTA MMA 不能单独实现跨 Rank 的通算融合。[DeepGEMM MegaMoE 发布说明](https://github.com/deepseek-ai/DeepGEMM/pull/304)
