---
title: "DeepSeek 算子库更新总览：DeepGEMM、FlashMLA 与 DeepEP"
description: "按组件拆解算子、通信与运行边界。"
sidebar: false
aside: right
outline: [2, 2]
pageClass: asb-reading
editLink: false
lastUpdated: false
tags: [operators, hardware-communication]
---

<div class="asb-story-header">
  <div class="asb-story-breadcrumb"><a href="./index.md">← 返回文章列表</a></div>
  <h1 id="deepseek-operator-library-updates" tabindex="-1">DeepSeek 算子库更新总览：DeepGEMM、FlashMLA 与 DeepEP</h1>
  <p class="asb-story-subtitle"><strong>按组件拆解算子、通信与运行边界。</strong></p>
</div>

2026 年 11 月 26—27 日，DeepSeek 的多个算子库集中合入更新。先看 DeepGEMM 怎样调整 MoE 的融合与调度，再看 FlashMLA 的稀疏注意力融合，最后区分 DeepEP 的传输和 DeepSelect 的 Top-K 选择。正文先给重点与固定提交，再按组件解释改动。每条性能相关描述都要区分 CUDA 与 Ascend，以及源码中的变化与实际测出来的收益。

## 一、最值得读的三条变化

- **DeepGEMM 的 Mega MoE** 将可选 RMSNorm 接到 combine 之后，同时调整低延迟调度、dispatch 拉取和 combine 写回。适合沿 dispatch → 专家计算 → combine 追踪数据与同步。
- **FlashMLA 的 Ascend 950 融合路径** 将 Query 预处理、稀疏 Attention 和输出量化放进一个内核。下文用源码和参考实现标出两次 RoPE 的位置，以及仍然存在的显存读写。
- **DeepEP 与 DeepEP-Ascend** 扩展了通信缓冲区、冗余专家映射和 FP32 combine。DeepEP 的变化还包括跨通信域的收发与 CUDA Graph 支持，Ascend 版本则涉及通信底座、ACLGraph 与恢复。

## 二、六个库的更新范围

下表日期按 GitHub 的 UTC 合入时间记录。阅读以固定提交为基线，避免后续主分支变化混入本次讨论。

<table align="center">
<thead><tr><th scope="col">库 / PR</th><th scope="col">更新标题与合入记录</th></tr></thead>
<tbody>
<tr><td><a href="https://github.com/deepseek-ai/DeepGEMM/pull/525">DeepGEMM</a></td><td>Public release 26/11/26<br />2026-11-26 · <code>09e7d8e7edfb</code></td></tr>
<tr><td><a href="https://github.com/deepseek-ai/DeepGEMM-Ascend/pull/35">DeepGEMM-Ascend</a></td><td>Public Release 2026/11<br />2026-11-26 · <code>fd5d22d85e17</code></td></tr>
<tr><td><a href="https://github.com/deepseek-ai/DeepEP/pull/841">DeepEP</a></td><td>DeepEP V2.6<br />2026-11-27 · <code>091d50833086</code></td></tr>
<tr><td><a href="https://github.com/deepseek-ai/DeepEP-Ascend/pull/32">DeepEP-Ascend</a></td><td>DeepEP-Ascend V1.1<br />2026-11-27 · <code>f5ea3045ba7f</code></td></tr>
<tr><td><a href="https://github.com/deepseek-ai/FlashMLA/pull/255">FlashMLA</a></td><td>Add Fused Kernel and head128 Support for Ascend, and Optimize the Ascend Sparse Kernels<br />2026-11-26 · <code>fd9baddd0982</code></td></tr>
<tr><td><a href="https://github.com/deepseek-ai/DeepSelect/pull/37">DeepSelect</a></td><td>Add FP32 TopK Kernel for Ascend<br />2026-11-26 · <code>e90f113014a2</code></td></tr>
</tbody>
</table>

## 三、逐库拆解：融合、通信与 Top-K

### DeepGEMM：融合范围与执行调度都在变化

依据 [PR #525](https://github.com/deepseek-ai/DeepGEMM/pull/525)：

- Mega MoE inference 增加 combine 后可选的 RMSNorm，支持 BF16/FP32 输出。
- GEMM 增加 FP8 stochastic rounding，以及 BF16、FP8/FP4 GEMM 的 `[1, N]` bias。
- 实验接口增加 BF16 GEMM 与 SwiGLU、bias、add、RMSNorm 的融合组合，以及 Newton–Schulz、segmented GEMM 和 `v41f_qkv_lora`、`v41f_wv_o_proj` 解码融合内核。
- Mega MoE 优化低延迟执行、batched dispatch pulling、atomic traffic 和 combine reduce 的 streaming stores。
- 调整 L2 swizzle、TMA store stage；Mega mHC 优化 norm partitioning、转换和 exp。
- 补齐 async global proxy fence 与尾任务排空；mHC split barrier 移除对 `%gridid` 的依赖，处理 CUDA Graph replay 安全性。
- Mega MoE 推理接口改为 `*_inference`，旧接口通过 compat 保留；`mega_mhc` 仅支持 Shifted mode。

沿 Mega MoE 主路径看，带 RMSNorm 的 combine 扩大了单个入口处理的范围；批量拉取和写回修改影响执行路径；fence 和尾任务排空则关系到数据何时可见、何时可以结束任务。比较性能时需要固定输出配置和同步条件，不把多做或少做的工作算成 kernel 本身的加速。

#### mHC 与 Mega mHC：四条残差流怎样穿过模型 {#mhc-mega-mhc}

普通 Pre-Norm Transformer 把一条残差流向后传递，每个子层执行 $x+F(\mathrm{RMSNorm}(x))$。mHC 改的是这条主干：以四路为例，每个 token 从 Embedding 的一份 $d$ 维向量初始化出四条流，此后在子层之间传递 $X\in\mathbb{R}^{4\times d}$。四条流不是四个注意力头，也不是四层。Attention 和 FFN 仍各自只接收一份 $d$ 维输入，最终进入输出头前，V4 用独立的 mHC Head 合并四路，V4.1 则用最后一个 FFN 产出的读入系数合并。

先看原版 mHC 如何包住一个子层 $F$。读入系数 $A$（$1\times4$）把四条流加权成一份；$B$（$4\times4$）混合四条旧流；$C$（$4\times1$）把子层输出按不同权重加回四路。用行向量表示每条流，可写成：

$$
\begin{aligned}
u &= AX,\\
y &= F(\mathrm{RMSNorm}(u)),\\
X_{\mathrm{next}} &= BX + Cy.
\end{aligned}
$$

这里的 **Pre / Post** 是在子层前读入、在子层后写回，不是 Pre-Norm / Post-Norm 的分类。mHC 的约束加在 $B$ 上：用 Sinkhorn 归一化使它近似双随机，即元素非负、各行与各列的和接近 1。Attention 和 FFN 各有一套系数。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 820px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大图片：mHC 与 Mega mHC 的完整数据流"><img width="1120" height="1475" src="../public/diagrams/deepseek-mhc-mega-mhc-dataflow.svg" alt="上半图从 Embedding 经过 Attention 和 FFN 跟踪四条残差流直至输出；下半图对比 Attention 到 FFN 交界的原版 mHC 和单趟 Mega mHC" loading="lazy" /></button></div>
  <figcaption><div align="center">上半图追踪四条残差流的起点和终点；下半图对比两种路径在 Attention → FFN 交界如何生成同一形状的子层输入。点图可放大。</div></figcaption>
</figure>
</div>

**V4.1 的单趟设计改了谁提供读入系数。** 以 Attention → FFN 为例，原版先把 Attention 的输出写回残差流 $X$，再从 $X$ 算出 FFN 自己的 $A$，最后用它加权读取 $X$。FFN 的读入因此要等系数算好。V4.1 改用 Attention 子层已算好的 $A$ 来读同一份 $X$。处理 $X$ 的同时，仍可计算 FFN 自己的系数：其中新的 $A$ 留给下一子层读入，$B$、$C$ 用于当前 FFN 写回。只把读入系数的使用向后移一个子层，不把三类系数一起移。这是模型依赖的改变，不是把 V4 的原公式原样换个执行顺序。

**Mega mHC 是这个边界的融合实现，不替代 Attention 或 FFN。** 在 V4.1 的解码路径上，一个 kernel 把上一子层的 Post、下一子层的读入和输入 RMSNorm 接起来，避免为这个读入再把整组更新后的残差流从显存读一遍。若下一子层是 MoE，归一化后的激活还要送去路由与专家计算。MegaGate 只是 MoE 路由的融合实现，可用普通路由替代；可选的是融合实现，不是路由本身。这处输入 RMSNorm 也不是上文 Mega MoE 在 combine 之后可选的 RMSNorm。

本次 DeepGEMM 更新优化了 Mega mHC 的归一化分区、BF16 转换和指数计算，并调整分片同步以支持安全的 CUDA Graph replay。**这次发布的 `mega_mhc` 入口仅保留 Shifted mode**。图中的原版用于说明数据依赖，不代表这个版本仍提供两种模式。减少中间张量读写，也不等于整层或端到端有同样比例的提速。

### DeepGEMM-Ascend：相似目标下的另一套实现

依据 [PR #35](https://github.com/deepseek-ai/DeepGEMM-Ascend/pull/35)：

- Mega MoE 增加 combine 后融合 FP32 RMSNorm、masked route、low_latency 和通过 base 复用 symmetric buffer。
- 新增 Shifted Mega mHC、BF16 Mega Gate，涉及输出精度、batch-invariant deterministic mode 和 NPU Graph replay。
- 增加 FP8 随机舍入、batched SYRK/SYMM；HC prenorm GEMM 增加 FP32 输入与显式 partial-sum 输出。
- 增加实验性解码融合内核；优化大 EP、路由倾斜时的低延迟执行和 MQA logits pipeline。
- 最低 CANN 要求升级至 9.3.0。

阅读时对照 CUDA 版本的输入输出、同步和缓冲区契约，不以接口名称相同推定底层实现相同。

### DeepEP：通信对象与执行模式扩展

依据 [PR #841](https://github.com/deepseek-ai/DeepEP/pull/841)：

- EPBuffer resizing、FP32 combine 输出和更宽松的 hidden alignment。
- 冗余专家映射生成及 scale-out 支持，synthetic TopK routing。
- NVLink、RDMA、hybrid 的 bucket send_recv，CP ring_send_recv，reduce_scatter 的显式目标累加。
- NVLink all_reduce 消除 register spills，copy-engine collectives 支持 CUDA Graph capture。
- CUDA driver wrappers 迁移至 DeepJIT。

核心问题是：通信缓冲区何时能变，映射如何影响专家负载，精度要求如何进入 combine，以及计算与通信怎样同步。

### DeepEP-Ascend：通信底座、图执行与故障恢复

依据 [PR #32](https://github.com/deepseek-ai/DeepEP-Ascend/pull/32)：

- HCOMM bootstrap、拓扑发现和 UBMEM channel 移除对 HCCL runtime 的依赖，改用 PyTorch ProcessGroup 与 topoaddrinfo。
- 增加 AICPU、hybrid barrier、可恢复错误报告和 host-wait abort recovery。
- 扩展 bucket collectives、ACLGraph capture 和 stand-by buffer takeover。
- 支持 EPBuffer resizing、FP32 combine、冗余专家相关映射、权重预取和梯度归约。

这里“移除 HCCL runtime 依赖”有明确组件范围，不能直接扩写成整个系统完全不用 HCCL。

### FlashMLA：一次需要单独展开的注意力融合

依据 [PR #255](https://github.com/deepseek-ai/FlashMLA/pull/255)：

- 为 Ascend 950 增加 norm + RoPE + attention + RoPE + cast 融合内核。
- Ascend prefill 和 decoding 支持 `h_q = 128`。
- 优化 Ascend sparse prefill/decoding，另有少量 NVIDIA 内核调整。

`h_q = 128` 指 query heads 数量，不能写成 head dimension 为 128。重大融合主要属于这里明确标注的 Ascend 路径，也不能概括成 CUDA 注意力实现全部重写。

#### FlashMLA 融合前后怎样传递数据

参考实现先准备 Query，再计算稀疏 Attention，最后处理输出。第一次 RoPE 作用于 **Query 的旋转通道**。第二次作用于 **Attention 输出的旋转通道**，使用同一 Query 位置对应的旋转表做共轭旋转。输出随后转换为 FP8 并附带分组 scale。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 650px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大图片：FlashMLA 的两次 RoPE 与 FP8 输出"><img width="650" height="430" src="../public/diagrams/deepseek-flashmla-fused-flow.svg" alt="Query 预处理后与 KV 和稀疏索引一起进入注意力，结果做共轭 RoPE 后分组转为 FP8" loading="lazy" /></button></div>
  <figcaption><div align="center">第一次 RoPE 作用于 Query，第二次共轭 RoPE 作用于注意力输出；最终写回 FP8 数据与分组 scale。</div></figcaption>
</figure>
</div>

<table align="center">
<thead>
<tr>
<th>数据</th>
<th>分段参考实现</th>
<th>Ascend 950 融合路径</th>
</tr>
</thead>
<tbody>
<tr>
<td>RoPE 之后的 Query 片段</td>
<td>先显式准备 Query，再交给 Attention</td>
<td>Vector 侧在 UB 完成 Query RoPE，将片段传入 L1 供后续计算</td>
</tr>
<tr>
<td>Attention 输出片段</td>
<td>先得到输出张量，再做输出 RoPE</td>
<td>在输出流水中处理归一化、共轭 RoPE 和分组转换，直接写回 FP8 输出数据</td>
</tr>
<tr>
<td>KV、最终输出与 scale</td>
<td>KV 是 Attention 输入，输出数据和 scale 是结果</td>
<td>仍从全局内存读取相应 KV，仍写回输出数据。源码还有 scale scratchpad 的全局内存往返</td>
</tr>
</tbody>
</table>

表中左侧按测试的参考计算分段，右侧按 Ascend 内核的实际读写追踪。估算融合节省的显存访问时，先找出消除的中间张量读写，再计入仍需读取的 KV、最终输出以及 scale 临时缓冲区的往返。

[Python 接口](https://github.com/deepseek-ai/FlashMLA/blob/fd9baddd09827bf67344647b6d7645ed2ea60a26/flash_mla/fused_norm_rope_attn_rope_cast.py) · [参考实现](https://github.com/deepseek-ai/FlashMLA/blob/fd9baddd09827bf67344647b6d7645ed2ea60a26/tests/test-fused-norm-rope-attn-rope-cast.py#L103) · [Ascend 内核](https://github.com/deepseek-ai/FlashMLA/blob/fd9baddd09827bf67344647b6d7645ed2ea60a26/csrc/ascend_kernels/prefill/sparse/kernel_body.h#L1562)

### DeepSelect：选择操作也值得单独看

[PR #37](https://github.com/deepseek-ai/DeepSelect/pull/37) 为 Ascend 增加 FP32 Top-K。FP32 输入支持返回 int32 或 int64 索引，可按结果值降序排列；BF16 输入只支持 int32 索引，不支持按值排序。两种排序选项及返回值约束见[固定提交的接口说明](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2/README.md)。性能仍需按输入宽度与 K 单独验证。

<span id="三、接下来怎么读源码" aria-hidden="true"></span>

## 四、接下来怎么读源码

<table align="center">
<thead>
<tr>
<th>路径</th>
<th>优先核对</th>
</tr>
</thead>
<tbody>
<tr>
<td>Mega MoE 与 DeepEP</td>
<td>画出 dispatch、专家 GEMM、combine 与可选 RMSNorm 的数据流。标注专家映射、缓冲区所有权、等待点以及恢复路径。</td>
</tr>
<tr>
<td>Mega Gate、mHC 与低精度 GEMM</td>
<td>对齐 Shifted mode 的依赖与张量形状。检查 scale、bias、随机舍入的生效位置，以及批不变性和 Graph replay 的适用条件。</td>
</tr>
<tr>
<td>FlashMLA</td>
<td>分开看 prefill 与 decode。按张量形状、dtype 和实际内存路径估算融合边界的流量，再用固定硬件、head 数、序列长度测量时延。</td>
</tr>
<tr>
<td>DeepSelect</td>
<td>对照 FP32 TopK 的设备实现和测试，检查输入规模、K 及 dtype 是否触发不同路径。</td>
</tr>
</tbody>
</table>

读每条路径时，先固定提交和输入形状，再对照接口、实现与测试。性能结论以可复现的测量条件和数据为准。
