---
title: "DRAM 的组织与访存机制"
description: "以 DDR 为例讲清 Channel、Rank 和 Bank，比较一次读的行命中、行冲突与 Bank 交织。"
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
  <h1 id="dram-hbm-roofline" tabindex="-1">DRAM 的组织与访存机制</h1>
</div>

同样是读 DRAM，有的请求只要发一条 READ，有的却要先关掉一行，再打开另一行。区别在于请求落在哪个 **Bank**，以及该 Bank 的 **Row Buffer** 当前打开了哪一行。

## 一、DRAM 的层次怎么读？

DRAM 全称 **Dynamic Random Access Memory**。「动态」指存储单元的电荷会漏，需要定期刷新。以主机 DDR4 为例，从控制器往存储单元看：

**Memory Controller → Channel → Rank → DRAM Device → Bank Group → Bank → Row / Column → Cell**

<table align="center">
  <thead><tr><th scope="col">层级</th><th scope="col">它是什么，决定什么</th></tr></thead>
  <tbody>
    <tr><th scope="row">Memory Controller</th><td>把物理地址映射到 Channel、Rank、Bank Group、Bank、Row 和 Column，安排读写、刷新和命令发出顺序。</td></tr>
    <tr><th scope="row">Channel</th><td>控制器的一路外部接口，有自己的数据通路。不同 Channel 可以并行传数据；同一 Channel 下的 Rank 共享数据通路，能交错推进命令，但不能同时在同一组数据线上各发一份完整数据。</td></tr>
    <tr><th scope="row">Rank / DRAM Device</th><td>Rank 是一起响应命令的一组 DRAM 器件。以常见的 64-bit、非 ECC 配置为例，8 颗 x8 Device 同时各提供 8 bit，凑齐一次数据拍的 64 bit。控制器选的是 Rank，并不是从中任选一颗芯片来读。</td></tr>
    <tr><th scope="row">Bank Group</th><td>DDR4 在单颗器件内部给 Bank 分组。分组会影响命令间隔。例如连续列命令在同一 Bank Group 内受 tCCD_L 约束，跨组则看 tCCD_S。一个组不是共用一个 Row Buffer。</td></tr>
    <tr><th scope="row">Bank</th><td>一组可分别激活和预充电的行列阵列，各有自己的开行状态。不同 Bank 可以保持不同的行打开。</td></tr>
    <tr><th scope="row">Row / Column / Cell</th><td>Cell 是存一个 bit 的单元；Row 决定打开哪一排，Column 决定从打开的行里取哪一段。一条 READ 返回的是一串数据拍（burst），不是一个 Cell 的一个 bit。</td></tr>
  </tbody>
</table>

上面列的是接口和芯片组织，不是物理地址里一串固定顺序的位。哪些地址落到同一个 Bank，要看控制器的映射。DDR 内存条是装器件的模块，不是通用的 DRAM 寻址层级；HBM 也不套用内存条的结构。[AMD：DRAM Addressing](https://docs.amd.com/r/en-US/pg313-network-on-chip/DRAM-Addressing)

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 740px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：DRAM 的 wordline、bitline 和行缓冲"><img width="740" height="342" src="../public/diagrams/dram-wordline-row-buffer.svg" alt="DRAM 的 wordline、bitline 和行缓冲" loading="lazy" /></button></div>
  <figcaption><div align="center">激活一行后，再选列读写；wordline 和 bitline 的交点对应存储单元。</div></figcaption>
</figure>
</div>

## 二、同一个 Bank 为什么有时读得更慢？

控制器先发 **ACT（Activate）** 打开一行，感放经由 bitline 感测并恢复该行单元的电荷，当前行留在 Row Buffer。**READ** 从已打开的行选列并返回一个 burst。要在同一个 Bank 换行，得先发 **PRE（Precharge）** 关闭旧行并预充电，再发 ACT 打开新行。

| 请求到达时目标 Bank 的状态 | 需要发的命令 | 结果 |
| --- | --- | --- |
| 目标行已打开 | READ | Row Hit：直接读列 |
| 没有行打开 | ACT → READ | 先开行，不用关旧行 |
| 打开的是另一行 | PRE → ACT → READ | Row Conflict：先关旧行，再开新行 |

这里说的 **DRAM Bank 冲突**，具体是第三种 **Row Conflict（行冲突）**。同 Bank、同一打开行不是冲突；不同 Bank 也不需要为了彼此而关行。如果旧行已经可以关，换行仍要等预充电完成（tRP）和新行打开到可发 READ（tRCD）；行命中省的是这两段，不是没有读延迟。控制器排队、刷新、上一条操作尚未允许关行和读写换向也会增加等待。这也不是 CUDA Shared Memory 的 Bank Conflict。

### 把交替访问的两行分到不同 Bank

假设 Bank 起初都是关闭的，依次读 **A₀ → B₀ → A₁ → B₁**。A₀ 和 A₁ 是同一行的两列，B₀ 和 B₁ 是另一行的两列。这里假设控制器按请求顺序发读、不提前关闭行，也不计刷新。如果两行都在 Bank 0，读完 A₀ 后，每次切换都得给 Bank 0 换行，四次读合计 **4 次 ACT、3 次 PRE**。换一种数据布局，把 A 留在 Bank 0、B 放到 Bank 1，各开一次行就能保持两行同时打开；后两次直接读列，合计 **2 次 ACT、0 次 PRE**。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 760px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：同 Bank 换行与分到两个 Bank 的对照"><img width="760" height="424" src="../public/diagrams/dram-bank-row-conflict.svg" alt="四次交替读：同 Bank 时 A、B 两行反复切换；分到两个 Bank 后两个行缓冲各保持一行" loading="lazy" /></button></div>
  <figcaption><div align="center">访问顺序没变，变的是两组数据的 Bank 归属。示例按行保持打开计算，不计末尾清理；没有假设两次 READ 能同时占用同一 Channel 的数据通路。</div></figcaption>
</figure>
</div>

这是 **Bank Interleaving（Bank 交织）** 带来收益的一种情形。真实硬件怎么从地址选 Bank，取决于控制器，不能把示意图当地址映射表。如果访问本来就连续命中同一打开行，也没必要为了分散而破坏行局部性。


### DRAM 地址交织与 GPU 片上 Swizzle

上一例把 A、B 分到了两个 DRAM Bank。实际能不能这样分，要看**控制器如何从物理地址算出 Bank 编号**。一种做法是将地址的不同位段做异或（XOR），让原本会集中到同一个 Bank 的固定步长访问分散开。这是 DRAM 地址映射，不是由 CUDA Kernel 把 HBM 中已存好的数据挪一遍。具体映射随平台而变，也不保证所有访问都更好；如果请求本来就在反复命中一行，打散后不一定划算。

NVIDIA 的 **Shared Memory Swizzle** 解决的是另一处冲突。Shared Memory 是 SM 内的片上 SRAM，不是 HBM 里的 DRAM；它的 Bank 没有前面那套开行、关行的过程。比如一个 Warp 按列读取片上的 tile：32 个线程各读一个不同的 32 位字，行距恰好是 32 个字。因为连续的 32 位字依次落到 32 个 Bank，同一列不同的行就会反复落到同一个 Bank，不能在同一次事务里并行读出。Swizzle 不改逻辑上的行列，只改元素在 Shared Memory 里的地址，让这些线程读到不同的 Bank。同一事务中多个线程读取同一个字可以广播，不是这里说的多个不同地址争用同一个 Bank。

用 4 个 Bank 的简化模型看地址怎么变：设每行 4 个字，原来第 0 列在四行里的字地址是 0、4、8、12，取模 4 都是 Bank 0。如果每行把物理列号设成「逻辑列号 XOR 行号」，第 0 列的新地址就是 0、5、10、15，分别落到 Bank 0、1、2、3；同一行里的四个位置也没有重复。写入和读出都必须按这套映射。这是用来说明原理的例子，不是 NVIDIA TMA 的实际地址公式。

在支持 TMA 的 NVIDIA GPU 上，搬运引擎可以在 Global Memory → Shared Memory 时按所选模式重排数据，反向搬运时还原布局。也可以由软件按约定计算 Shared Memory 地址。这个思路不依赖 TMA，但能否消除冲突，要看实际 Bank 映射、访问宽度以及线程如何分工。Warp Shuffle（如 `__shfl_sync`）则是在 Warp 内交换线程的寄存器值；它能绕过某些原本需要 Shared Memory 的通信，却不会改变任何 Bank 的地址映射。[CUDA Shared Memory Swizzling](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/async-copies.html#shared-memory-bank-swizzling)


其他加速器还会把 **Shuffle Unit** 做成计算阵列前的硬件模块。它做的是通路之间的重排：例如四个 SRAM Bank 各读出一个操作数，顺序是 A₀、A₁、A₂、A₃，但阵列这一拍的四个输入口需要 A₂、A₀、A₃、A₁，重排网络就把已经能并行读出的数据送到对应输入口。不一定要先在 SRAM 里写一份重排后的副本。[Gemmini 的阵列前转置单元](https://github.com/ucb-bar/gemmini#architecture)是一个同类例子，官方称它为 Transposer，不是 Shuffle Unit。

**只重排读出来的数据，不能让一个单读口 Bank 同一拍吐出两个不同的字。** 要避免冲突，可以预先重排布局，让这一拍的请求落到不同 Bank；如果请求仍然撞到同一 Bank，硬件也可以先仲裁、再分拍发出。[HiSparse 的 Shuffle Unit](https://www.csl.cornell.edu/~zhiruz/pdfs/spmv-fpga2022.pdf)就是后一类例子：它在稀疏矩阵向量乘的计算数据通路里动态处理 Bank 冲突，不把有冲突的访问当作可以同时完成。这里的 Shuffle Unit 是硬件，不是 NVIDIA 的 Warp Shuffle 指令；Swizzle 则描述数据布局如何重排。

## 三、HBM 的 Channel 并行

**HBM（High Bandwidth Memory）** 仍然是 DRAM。它把多个 DRAM Die 堆叠起来，用宽接口和多个 Channel 提高总带宽，而不是让每个 Bank 的开行延迟消失。一次 GPU 读取若在缓存命中，就不用走到 HBM；到达 HBM 控制器的请求才能用上这些 Channel 和 Bank。

例如 [Micron HBM3E 的单栈规格](https://www.micron.com/products/memory/hbm/hbm3e)有 16 个 Channel，每个分成两个 Pseudo Channel。32 个 Pseudo Channel 不等于 32 条全宽物理 Channel；这里说的是一栈，不是整张 GPU 的通道总数。

更多 Channel 提高的是**可并行服务的上限**。地址集中到少数 Bank，或者 GPU 没有足够多的未完成请求（outstanding requests），其他通路仍可能空着；反过来，有多个 Bank 可推进，也仍要遵守各自的命令间隔和 Channel 的总线限制。

要从算子角度判断带宽或算力谁先到上限，见[《大模型性能指标》的 Roofline 小节](./llm-performance-metrics.md#字节数、带宽与-roofline)。
