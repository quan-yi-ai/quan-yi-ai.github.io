---
title: GEMM 性能分析与优化
description: 从矩阵形状推导计算量、访存量和 Roofline，再看分块、数据复用与搬运计算重叠。
sidebar: false
aside: right
outline: [2, 3]
pageClass: asb-reading
editLink: false
lastUpdated: false
tags: [operators, inference]
---

<div class="asb-story-header">
  <div class="asb-story-breadcrumb"><a href="./index.md">← 返回文章列表</a></div>
  <h1 id="gemm-performance-analysis" tabindex="-1">GEMM 性能分析与优化</h1>
</div>

分析 GEMM 性能，先算要做多少次乘加、要搬多少数据，再看搬运和计算能否重叠。理论上限用来判断优化方向，测量用来确认真正的瓶颈。

## 1. 从矩阵形状推导计算量与数据量

输入矩阵 A 的形状是 `M×K`，B 的形状是 `K×N`，结果 C 的形状是 `M×N`。M 和 N 是输出的行数和列数，K 是每个输出元素的累加长度。每个输出元素做 K 次乘加；一次融合乘加（FMA）计 2 次浮点运算。

用大写 S 表示单个元素占用的字节数，右下标 A、B、C 指对应的矩阵。例如 A 是 BF16，A 对应的单元素字节数就是 2。假设 A 和 B 最初不在缓存，各从高带宽显存（HBM）读一次，C 只写一次，不读旧值。这样即可估算总运算量 F、最少搬运量，以及两者相除得到的理想算术强度。

$$
\begin{aligned}
F &= 2MNK,\\
Q_{\min} &= S_A\,MK+S_B\,KN+S_C\,MN,\\
I_{\mathrm{ideal}} &= \frac{F}{Q_{\min}}.
\end{aligned}
$$

在本文中，**计算访存比**指 **算术强度（Arithmetic Intensity）**，即浮点运算量除以跨所分析存储层级的读写字节数，单位是 FLOP/字节。NVIDIA 的 GEMM 指南把 A、B 的读取和 C 的写回都计入分母：A、B、C 都是每元素 2 字节时，分母为 `2×(MK + KN + MN)`。其中 `MN` 是新 C 的写回，不是旧 C 的读取。上式的「理想」指按这些矩阵各读写一次估算，不是实测流量。[Nsight Compute：算术强度与 Roofline](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#roofline-charts)；[NVIDIA GEMM 指南：公式推导](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/#math-and-memory-bounds)。

若 A、B、C 都用 BF16，每个元素占 2 字节，理想算术强度就化为 `MNK/(MK+KN+MN)`，单位是 FLOP/字节。FP32 累加和 FP32 输出要分开：累加值留在片上，不增加显存读写；最终以 FP32 写回，C 才占 `4MN` 字节。若还要读旧 C，或从显存读取量化比例因子、零点及填充数据，也要计入相应流量。

**算例：M=N=K=128。** 矩阵乘执行 `2×128³=4,194,304 FLOPs`。BF16 的 A/B 各读 32 KiB，FP32 的 C 写 64 KiB。合计 128 KiB，强度为 **32 FLOP/字节**。若还要读旧 FP32 C，流量变为 192 KiB，主 GEMM 强度降为 **21.33 FLOP/字节**，这里未计入输出阶段的逐元素运算。

## 2. Roofline：从算术强度判断瓶颈

**Roofline 是性能上限模型，算术强度是横轴上的量。** `P` 是对应精度和执行路径的算力上限（FLOP/s），`BW` 是所选存储层级的带宽上限（字节/s）。用该层的流量 `Q` 算 `I = F/Q`，用算子耗时 `T` 算实测性能 `Perf = F/T`。带宽给出的斜线是 `BW×I`，算力给出的水平线是 `P`，两条线的交点叫折点。[NVIDIA Nsight Compute：Roofline 图与折点](<https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#roofline-charts>)

$$
\mathrm{Perf}\le \min(P,\mathrm{BW}\,I),\qquad T\ge \max\!\left(\frac{F}{P},\frac{Q}{\mathrm{BW}}\right),\qquad I_{\mathrm{knee}}=\frac{P}{\mathrm{BW}}.
$$

性能不能超过带宽上限 `BW×I`，也不能超过算力上限 P。时间式取两项中较大的一个，只给出理想下界。若搬运和计算完全串行，则在这个简化模型中，两项耗时相加。分析 HBM、L2 或片上存储时，各自用对应的流量和带宽。[NVIDIA GEMM 性能指南](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/)。

### 固定 K 和 N：M 如何改变瓶颈

设 `N=K=4096`，BF16 输入/输出、FP32 片上累加。假设 `P=200 TFLOP/s`、`BW=2 TB/s`，折点为 **100 FLOP/字节**（1 TB=10¹² 字节，1 MiB=2²⁰ 字节）。例如 `M=16`，`F=536,870,912 FLOPs`；A、B、C 依次为 128 KiB、32 MiB、128 KiB，合计 32.25 MiB，故 `I≈15.88`。

| M | 理想 HBM 流量 | 强度（FLOP/字节） | 计算下界（µs） | 搬运下界（µs） | 模型判断 |
| ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 32.016 MiB | 1.00 | 0.17 | 16.79 | 带宽侧 |
| 16 | 32.25 MiB | 15.88 | 2.68 | 16.91 | 带宽侧 |
| 128 | 34 MiB | 120.47 | 21.47 | 17.83 | 计算侧，靠近折点 |
| 4096 | 96 MiB | 1365.33 | 687.19 | 50.33 | 计算侧 |

<figure class="asb-figure asb-figure--cover" style="--asb-figure-width: 820px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：图 1：NVIDIA Nsight Compute Roofline 官方示例"><img width="1007" height="610" loading="lazy" src="../public/images/figures/gemm-performance-analysis/01.png" alt="图 1：NVIDIA Nsight Compute Roofline 官方示例" /></button></div>
  <figcaption><strong>图 1. NVIDIA Nsight Compute 的 Roofline 示例。</strong> 横轴是算术强度（FLOP/字节），不含时间；纵轴是性能（FLOP/秒，图中以十亿为单位）。斜线是带宽给出的性能上限，水平线是峰值算力上限，交点是折点。图中的点是工具示例，不是上表的 GEMM 算例。<a href="https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#roofline-charts">NVIDIA 官方图解</a>。</figcaption>
</figure>

这组形状的理想算术强度为 `4096M/(4096+2M)`。令强度等于 100，可得 `M=409600/3896≈105.13`，所以整数 `M≥106` 才越过折点。小 M 时，32 MiB 的权重主导流量，理想算术强度约等于 M。合并共用权重的请求可增加复用，但会引入拼批等待；缓存命中和重复读都会改变实际 HBM 流量。

## 3. GEMM 的常见优化手段

**读得更顺、在片上多用几次。** 先检查相邻线程的全局内存访问是否连续，再把 A、B 分块搬进共享内存，供多个输出元素复用。如果热点是共享内存 bank conflict，再用 padding 或共享内存 swizzle（重排块内地址）；它与全局访存合并不是一回事。 比如 32 个 bank、32 位元素，32 个线程按列读共享内存：行跨度为 32 个元素时，各线程读不同地址，却落到同一个 bank；补到 33 就能错开。这里说的共享内存 swizzle 是改块内地址；CTA swizzle 改的是输出块的访问顺序，目的是让相邻任务更容易复用 L2 中的数据。

**让搬运和计算重叠。** 两个缓冲交替使用：算当前块时，预取下一块。增大 tile 或加深缓冲会额外占寄存器和共享内存，可能让同一个 SM 能同时跑的线程块变少，不是越大越好。 例如 BF16 的一个 A 分块为 `64×32`，一个 B 分块为 `32×128`，每级缓冲约 12 KiB，双缓冲约 24 KiB，不含对齐和其他开销。若只把 K 方向的分块加深到 64，每级升到 24 KiB，但这个层级的算术强度不变：运算量和输入字节数一起翻倍。

<figure class="asb-figure asb-figure--cover" style="--asb-figure-width: 820px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：图 2：CUTLASS GEMM 主循环的数据搬运与计算流水"><img width="3640" height="1265" loading="lazy" src="../public/images/figures/gemm-performance-analysis/02.png" alt="图 2：CUTLASS GEMM 主循环的数据搬运与计算流水" /></button></div>
  <figcaption><strong>图 2. CUTLASS GEMM 主循环。</strong> 一块数据在做矩阵计算时，下一块数据可以继续搬到片上。<a href="https://docs.nvidia.com/cutlass/4.8.1/media/docs/cpp/efficient_gemm.html#pipelining">NVIDIA CUTLASS：Pipelining</a>。</figcaption>
</figure>

**减少中间结果的读写。** 把 bias、激活等操作和 GEMM 输出融合，可以少一次写回、再读，以及一次 kernel 启动。小 M 时输出本身不大，如果慢在反复读权重，优先解决权重流量。

验证时，固定 shape、精度、布局和缓存状态，对拍结果后与库基线比延迟；如果改法还引入了重排或归约，就把它们一起计时。
