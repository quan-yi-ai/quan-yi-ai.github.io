---
title: "从 DRAM 到 HBM：为什么显存带宽跑不满？"
description: "沿一次读请求走进 DRAM，再用 Roofline 看瓶颈。"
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
  <h1 id="dram-hbm-roofline" tabindex="-1">从 DRAM 到 HBM：为什么显存带宽跑不满？</h1>
</div>

显存拖慢一个 kernel，并不总是因为带宽跑不满。有时链路空着，GPU 没发出足够多的读请求；有时链路很忙，搬的却是程序用不到的字节。前一种要想办法增加访存并发，后一种要少搬数据。先跟着一次没命中缓存的读请求走进 DRAM，再用一个假设的 2 TB/s 链路算清楚这两笔账。

## 一、DRAM 的层次怎么读？

DRAM 全称 Dynamic Random Access Memory。「动态」指存储单元的电荷会泄漏，需要刷新；「随机访问」指可以按地址访问，不是说任意地址都一样快。主机 DDR 常见的视图是：**内存控制器 → 通道 → DIMM（内存条）→ Rank → DRAM 芯片 → Bank → 行列阵列 → Cell**。一个 Rank 是一起响应命令的一组芯片或芯片逻辑组织，不是单颗芯片里的一级地址；DRAM Bank 也不是 CUDA shared-memory bank。

系统访问没被缓存满足时，地址转换得到的物理地址交给内存控制器。控制器用本机的地址映射选通道、Rank、Bank、行与列，发命令，请求的数据按突发传输返回；**不是 CPU 每次直接从内存条取一个 bit**。DIMM 说的是 DDR 内存条的组织，GPU HBM 用多 Die 堆叠与多通道，并不套用主机 DIMM 层级。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 740px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：DRAM 的 wordline、bitline 和行缓冲"><img width="740" height="342" src="../public/diagrams/dram-wordline-row-buffer.svg" alt="DRAM 的 wordline、bitline 和行缓冲" loading="lazy" /></button></div>
  <figcaption><div align="center">激活一行后，再选列读写；wordline 和 bitline 的交点对应存储单元。</div></figcaption>
</figure>
</div>

## 二、一次读为什么有时快、有时慢？

1. **ACT（Activate）** 打开目标 Bank 的一行，wordline 选中该行，经 bitline 与感放把整行内容读入行缓冲并恢复单元电荷。
2. **READ / WRITE** 选择已打开行中的列，接口一次传一串相邻数据节拍，而不是单个比特。
3. **PRE（Precharge）** 关闭当前行、让位线回到下一次激活所需的状态。同 Bank 的另一行需要先 PRE，再 ACT；**不同 Bank 有各自的行状态**，并不需要因为访问另一个 Bank 就把原来的行关掉。

同一个 Bank 里的下一次读，如果还在打开的那一行，可以直接选列；落到另一行，就要关旧行、开新行。行冲突、读写换向和刷新都会挤占本来可以服务数据的时间。另有一种损失不是空等：一次 READ 会返回一个 burst。如果只有一小段是程序需要的，链路上即使有传输，有效数据的带宽也不一定高。

<details>
<summary>备查：DDR 的 burst 数字</summary>

DDR2 常见 BL4/BL8，DDR3、DDR4 常见 BL8，DDR5 常见 BL16；一些配置也有 burst chop 等选项。这里的 BL 表示每次命令的数据传输节拍数，不是字节数。刷新窗口和总线换向间隔也要按代际及器件配置查，不能套一个固定值。

</details>

## 三、内存交织与 HBM：怎样让更多请求同时推进？

内存交织把不同地址分散到不同通道或 Bank。举个示意：连续四个缓存块可以轮流映射到 Bank 0、1、2、3，从而让一个 Bank 等激活时，其他 Bank 还有活可干。但若步幅刚好反复命中同一个 Bank，就可能失去并行；若分散过头又破坏了行局部性，也未必赚。实际地址位或哈希映射由硬件决定，示例不是某颗芯片的地址表。

HBM 仍需要足够多的 **outstanding requests（已发出但尚未完成的请求）**，否则线程等数据时，带宽也闲着。可以用「目标带宽 × 平均请求延迟」粗估所需的在途字节数，再除以每个请求的平均字节数，得到所需的请求并发量。

例如，假设目标是 2 TB/s、平均请求延迟为 200 ns，则需要约 400 kB 的数据同时在途；若每个请求平均搬 256 B，就是约 1,600 个并发请求。这些是算例，不是某款 GPU 的实测。拿到真实 kernel 的 profile 时，可以先看同一个计时窗口里的实际 DRAM 字节数和耗时，再用合并访存与缓存命中指标解释这些字节。只有在确认请求确实走到这一级后，才值得追问在途请求是否足够。

这些请求从 SM 一侧经过片上互连 NoC（Network-on-Chip），再到缓存、内存控制器和 HBM。不是每个请求都要过 HBM：命中缓存的数据不用再读显存。因此，接下来算 Roofline 时，要用**真正经过所分析层级的字节数**，不能把前述所有请求都记到 HBM 账上。这里讨论的是读写路径；虚拟地址、分配器和显存卸载另见[显存复用机制](./gpu-memory-full-stack.md)。

## 四、Roofline：先问每搬一字节能算多少

取某个访存层级（例如 HBM），算法在这一层发生的流量为 $D$ 字节，完成的浮点运算为 $F$ 次，计算强度 $I=F/D$。令 $P$ 为 kernel 的计算性能，$P_{\mathrm{peak}}$ 为对应精度的计算峰值、$B_{\mathrm{mem}}$ 为这一层的带宽上限：

$$
P \le \min\!\left(P_{\mathrm{peak}},\, B_{\mathrm{mem}} I\right).
$$

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 740px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：Roofline 带宽斜线、计算平台与转折点"><img width="740" height="324" src="../public/diagrams/roofline-compute-memory.svg" alt="Roofline 带宽斜线、计算平台与转折点" loading="lazy" /></button></div>
  <figcaption><div align="center">转折点等于计算峰值除以带宽，并不是计算强度的上限。</div></figcaption>
</figure>
</div>

在假设的 **200 TFLOP/s** 算力、**2 TB/s** 带宽下，转折点是 100 FLOP/字节。一个强度为 25 FLOP/字节的 kernel，即使把带宽吃满，也只能到 50 TFLOP/s；提高复用、少读几次，比只提高乘法吞吐更可能有用。即使图上属于计算侧，也可能实际卡在指令调度、并行度或同步，不能只靠图定性。

<details>
<summary>备查：算力与带宽的单位</summary>

单条形状为 16×8×16 的矩阵乘按 FMA 计两次浮点运算，可数出 4,096 FLOP。这是每条指令的工作量，不是 Tensor Core 每周期的吞吐；换算某个 SKU 的峰值还需要核对发射率、执行单元和时钟。带宽可用「每秒传输次数 × 总线位宽 ÷ 8」核算；规格若已给有效传输率，不要再乘一次双沿因子。

</details>

回到开头：在途读不够，先看并发和访问模式；链路忙却搬了很多低复用或用不上的字节，就先减实际 DRAM 流量。Roofline 回答的是减少这笔流量有没有机会提高性能；估算一轮推理耗时见[性能指标](./llm-performance-metrics.md)。

片上 NoC 不等于 Die-to-Die（裸片间互连）或 Chip-to-Chip（芯片间互连，边界按产品语境）；这两者也不是 DRAM 的 Bank 或 Channel。跨服务器的数据路径另见[GPU 服务器与集群互连](./gpu-server-interconnect.md)。

参考：[Micron DDR4／DDR5 规格对照](https://www.micron.com/products/memory/dram-components/ddr5-sdram) · [NVIDIA Nsight Compute：Roofline 与访存指标](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)。
