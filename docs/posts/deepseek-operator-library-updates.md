---
title: "DeepSeek 算子库更新总览：DeepGEMM、FlashMLA 与 DeepEP"
description: "从输入到输出看算子融合、通信与运行边界。"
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
</div>

一个 token 要送给两个专家。**专家分数需要整块写回显存吗？两份专家结果合并后，还要再读一遍才能做归一化吗？** DeepSeek 在 2026 年 11 月 26—27 日更新的算子库，分别动了这两个位置：MegaGate 省的是路由中间量的读写，Mega MoE 的部分推理路径把可选 RMSNorm 接到 Combine 尾部。专家所在的卡还是得拿到激活，专家计算和最终写回也没有消失。

再用一个 Decode Query 看另一个边界：先是索引器打分，接着选出 Top-K 历史位置，FlashMLA 才读取对应的 KV。发版记录和源码只说明哪些步骤改了；下面区分 CUDA 与 Ascend 的实现，也不把少读一次中间量直接当成实测提速。

这篇有两种读法：用下方的六库 PR 表查更新和版本；要看机制，就沿自己关心的数据走：

- **MoE 的一条激活**：[MegaGate 选专家](#mega-gate) → [DeepEP 跨卡搬数据](#deepep-dataflow) → [Mega MoE 组织专家计算、合并与尾部归一化](#mega-moe)。这里把通信职责和融合入口分开讲，不是说它们在每套实现中都是连续的三次调用。
- **Decode 的一个 Query**：[解码投影准备 Q 和 KV](#v41-projection) → 索引器打分 → [DeepSelect 选历史位置](#deepselect-topk) → [FlashMLA 按选中的位置读 KV](#flashmla-flow)。这是工作分工，不能据此认为下面的 CUDA 与 Ascend 示例能直接拼在一起跑。
- **跨层与算子尾部**：想看残差经过子层怎么读写，读 [mHC](#mhc-mega-mhc)；只想查乘积写回前还算了什么，读 [GEMM 尾处理](#gemm-epilogues)。

<div id="一、最值得读的三条变化" aria-hidden="true"></div>

<div id="二、六个库的更新范围" aria-hidden="true"></div>

## 一、六个库的更新范围

下文按这次发布的固定提交分析。版本表给出每个库对应的合入 PR 和提交；各库小节里的改动清单可用来逐项查证，数据流示例只展开其中最能说明机制的路径。

<details>
<summary>六个库的 PR、固定提交与 UTC 合入时间</summary>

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

</details>

<div id="三、逐库拆解-融合、通信与-top-k" aria-hidden="true"></div>

## 二、逐库拆解：融合、通信与 Top-K

### DeepGEMM：融合范围与执行调度都在变化

先跟着刚进 MoE 层的 token，看路由的中间 logits 为什么不必整块写回。

#### MegaGate：从激活得到专家 ID 和权重 {#mega-gate}

MegaGate 从归一化后的 token 激活读取 $T\times d$ 张量，乘路由权重得到 $T\times E$ 个专家 logits，再把每个 token 的 $K$ 个专家 ID 和合并权重交给 MoE。$T$ 是 token 数，$d$ 是隐藏宽度，$E$ 是候选专家数。分开的实现会把逐专家 logits 写回供路由算子读取；融合实现把路由 GEMM、专家打分、偏置、Top-K 和权重计算串在同一 kernel 里，不需要交接整块 logits。

以固定提交的 CUDA 测试为例，先用 $\sqrt{\mathrm{softplus}}$ 将 logits 变成得分。偏置只参与选谁；选中的专家用未加偏置得分归一化，再乘路由缩放系数。比如三个专家原始得分是 0.4、0.3、0.2，第三个有 0.3 的排名偏置，Top-2 会选第三个和第一个。若缩放是 1，两者权重分别是 $1/3$ 和 $2/3$，不是用 0.5 和 0.4 归一化。路由不是专家 GEMM，这个打分函数也不是所有模型的通用规则。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 760px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大图片：MegaGate 融合前后如何从激活得到专家 ID 和权重"><img width="1040" height="551" src="../public/diagrams/deepseek-mega-gate-flow.svg" alt="MegaGate 融合前后如何从激活得到专家 ID 和权重" loading="lazy" /></button></div>
  <figcaption><div align="center">融合省去逐专家 logits 的中间写读；专家 ID 和权重仍要交给 MoE。</div></figcaption>
</figure>
</div>

#### Mega MoE：从分发、专家计算到合并 {#mega-moe}

接着看刚才那个 token：MegaGate 选中了第三个和第一个专家，权重分别是 $1/3$ 和 $2/3$。Dispatch 把激活送到持有这两个专家的 rank；各专家用自己的参数做 up/gate 投影、SwiGLU 和 down 投影。如果第一个专家算出 $y_1$、第三个专家算出 $y_3$，Combine 要按原 token 对齐两份结果，得到 $(2/3)y_1+(1/3)y_3$。这个式子描述合并的数学结果，不规定权重一定由 Combine kernel 乘上。

参考路径分别执行 EP dispatch、专家计算和 EP combine。若启用 Norm，还会从显存读回合并结果，再做归一化；这一步才是下面的融合要省掉的中间读写。融合入口组织分块拉取、专家计算与合并写回；本次调整了低延迟调度、批量拉取、原子访问和 streaming store。在支持该功能的低精度路径上，Combine 尾部可选 RMSNorm，最后写 BF16 或 FP32，不要把这个能力套到所有输入精度。仍需读权重、跨卡传输和写回最终输出；fence 和尾任务排空保证数据可见及正确收尾，不是新增数学算子。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 760px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大图片：Mega MoE 从分发、专家计算到合并写回的基线与融合路径"><img width="1040" height="551" src="../public/diagrams/deepseek-mega-moe-flow.svg" alt="Mega MoE 从分发、专家计算到合并写回的基线与融合路径" loading="lazy" /></button></div>
  <figcaption><div align="center">MegaGate 决定发给谁，Mega MoE 负责送过去、计算并收回来。可选 RMSNorm 位于 Combine 之后。</div></figcaption>
</figure>
</div>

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

#### 解码投影：Attention 前后的两条 GEMM 链 {#v41-projection}

`v41f_qkv_lora` 用在 **Attention 之前**。上游提供激活、投影与归一化权重、位置和缓存槽号。参考路径先得到合并的低秩 Q/KV 投影，再分两路：Q 分支归一化并量化，做第二次投影得到 Query（测试也覆盖带 indexer Query 的输出）；KV 分支归一化、旋转并转换，写入指定缓存槽和对应 scale。融合的是前处理与投影，不是 Query 与历史 KV 的注意力计算。

`v41f_wv_o_proj` 用在 **Attention 之后**。参考路径把分组的 FP8 激活及 scale 与对应 $W_v$ 做分组投影，产生 FP8 中间量及 scale，再展平各组交给输出 GEMM；融合入口接收两组投影权重，最终写出 BF16 隐藏状态。两者都属实验接口；这里的 dtype 和布局按 CUDA 固定测试解释，不直接套到 Ascend。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 760px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大图片：V4.1 的融合投影分别位于 Attention 前后"><img width="1040" height="641" src="../public/diagrams/deepseek-v41-projection-flow.svg" alt="V4.1 的融合投影分别位于 Attention 前后" loading="lazy" /></button></div>
  <figcaption><div align="center">前置投影产生 Query 并更新 KV 缓存；后置投影把分组表示合回模型宽度。</div></figcaption>
</figure>
</div>

#### GEMM 尾处理与其余实验接口 {#gemm-epilogues}

- **FP8 随机舍入、行广播 bias**。随机舍入发生在支持的 FP8 输出转换，改变落在哪个可表示数上，不是把 GEMM 的乘加改成随机计算。GEMM 的 `[1, N]` bias 按输出列给偏置，沿 token／行广播。这是两项独立能力。
- **BF16 GEMM + SwiGLU**。GEMM 生成 gate、up 两部分，SwiGLU 输出 $\mathrm{SiLU}(\mathrm{gate})\odot\mathrm{up}$，通常交给后续 down 投影。融合在尾部消费两半结果，不要求把完整双宽中间量交给独立 SwiGLU；没有把 down 投影也融合进去。
- **BF16 GEMM + 残差加法 + RMSNorm**。有 bias、无 bias 是两个实验变体。先把投影加到旧残差，再归一化；固定测试检查原位更新的未归一化残差和独立的归一化输出，融合后两份结果仍要留下。
- **HC prenorm GEMM**。输入是展平后的残差流和系数投影权重，输出矩阵乘积及逐行平方和。显式 split-K 输出每段的部分矩阵积、部分平方和，交给下游归约。它不是 mHC 的整个读写过程。
- **分段 FP8 GEMM**。输入沿 $K$ 维按 256 分段，段间物理 stride 可以更大，同时传入量化 scale。输出仍是一份矩阵乘积。变化是输入读取布局，不是输出分段，也不是 MoE 的 grouped GEMM。
- **批量 Newton–Schulz、SYRK 与 SYMM**。实验入口做一次多项式更新：从 $X$ 得到 Gram 矩阵 $G=XX^\mathsf{T}$，再用由 $I,G,G^2$ 组成的多项式左乘 $X$。参考路径可用 SYRK（这里算 $XX^\mathsf{T}$）和 SYMM（对称矩阵左乘）分段表达。Ascend 更新引入独立的 batched SYRK/SYMM 接口，不要把这两项都叫新融合，也不要把 Newton–Schulz 和 mHC 的 Sinkhorn 混为一谈。

<details>
<summary>DeepGEMM：版本改动备查</summary>

依据 [PR #525](https://github.com/deepseek-ai/DeepGEMM/pull/525)：

- Mega MoE inference 增加 combine 后可选的 RMSNorm，支持 BF16/FP32 输出。
- GEMM 增加 FP8 stochastic rounding，以及 BF16、FP8/FP4 GEMM 的 `[1, N]` bias。
- 实验接口增加 BF16 GEMM 与 SwiGLU、bias、add、RMSNorm 的融合组合，以及 Newton–Schulz、segmented GEMM 和 `v41f_qkv_lora`、`v41f_wv_o_proj` 解码融合内核。
- Mega MoE 优化低延迟执行、batched dispatch pulling、atomic traffic 和 combine reduce 的 streaming stores。
- 调整 L2 swizzle、TMA store stage；Mega mHC 优化 norm partitioning、转换和 exp。
- 补齐 async global proxy fence 与尾任务排空；mHC split barrier 移除对 `%gridid` 的依赖，处理 CUDA Graph replay 安全性。
- Mega MoE 推理接口改为 `*_inference`，旧接口通过 compat 保留；`mega_mhc` 仅支持 Shifted mode。

</details>

### DeepGEMM-Ascend：相似目标下的另一套实现

CUDA 路径讲清了数据会经过哪些步骤；到了 Ascend，优化目标接近，但能融到何处、如何捕获图和何时同步需要按各自后端看。

Ascend 的 **MQA logits** 读索引器的 Query 和历史 Key，算的是候选打分，输出可交给 DeepSelect 选 Top-K；它不等同于 FlashMLA 后续对 Value 做加权求和。此次优化的是打分路径的流水。MegaGate 的 batch-invariant deterministic mode、Mega mHC 的 NPU Graph replay 与 CUDA 的能力也应按各自接口核对。

<details>
<summary>DeepGEMM-Ascend：版本改动备查</summary>

依据 [PR #35](https://github.com/deepseek-ai/DeepGEMM-Ascend/pull/35)：

- Mega MoE 增加 combine 后融合 FP32 RMSNorm、masked route、low_latency 和通过 base 复用 symmetric buffer。
- 新增 Shifted Mega mHC、BF16 Mega Gate，涉及输出精度、batch-invariant deterministic mode 和 NPU Graph replay。
- 增加 FP8 随机舍入、batched SYRK/SYMM；HC prenorm GEMM 增加 FP32 输入与显式 partial-sum 输出。
- 增加实验性解码融合内核；优化大 EP、路由倾斜时的低延迟执行和 MQA logits pipeline。
- 最低 CANN 要求升级至 9.3.0。

</details>

### DeepEP：通信对象与执行模式扩展

回到发往另一张卡的 token：前面谈的是把几段工作排进一个融合入口，接着单看通信要负责什么。

核心问题是：通信缓冲区何时能变，映射如何影响专家负载，精度要求如何进入 combine，以及计算与通信怎样同步。

#### DeepEP 的输入输出：通信不等于专家计算 {#deepep-dataflow}

Dispatch 接收激活和路由信息，把 token 数据及元数据交给专家所在 rank；Combine 接收**已经算好的**专家贡献，按映射返回 token 所在 rank 并归约。DeepEP 本身不负责专家 GEMM。FP32 combine 是输出精度能力；放宽对齐是布局能力，不等于减少传输量。

| 原语或能力 | 输入到输出 | 这次变化 |
| --- | --- | --- |
| Bucket `send_recv` | 发送缓冲 → 对端接收缓冲 | 恢复 NVLink、RDMA 与混合域传输，不做归约 |
| CP `ring_send_recv` | 自己的片段送后继，从前驱接收 | 给下一轮 CP 计算提供片段，不是 Ring AllReduce |
| `reduce_scatter` | 多 rank 的输入 → 每个 rank 的归约结果分片 | 可显式向目标累加，区别于覆盖 |
| NVLink `all_reduce` | 多 rank 的输入 → 所有人都拿完整归约结果 | 减少寄存器溢出，不改变归约语义 |
| Copy-engine collectives | 已有通信缓冲 → 对应通信结果 | 增加 CUDA Graph 捕获支持 |

`EPBuffer` 调整大小、冗余专家映射、合成路由分别影响缓冲容量、专家放置和测试输入；它们不是另一批融合算子。

<details>
<summary>DeepEP：版本改动备查</summary>

依据 [PR #841](https://github.com/deepseek-ai/DeepEP/pull/841)：

- EPBuffer resizing、FP32 combine 输出和更宽松的 hidden alignment。
- 冗余专家映射生成及 scale-out 支持，synthetic TopK routing。
- NVLink、RDMA、hybrid 的 bucket send_recv，CP ring_send_recv，reduce_scatter 的显式目标累加。
- NVLink all_reduce 消除 register spills，copy-engine collectives 支持 CUDA Graph capture。
- CUDA driver wrappers 迁移至 DeepJIT。

</details>

### DeepEP-Ascend：通信底座、图执行与故障恢复

同样的 dispatch 和 combine 到 Ascend 上，需要自己的建连、队列和故障恢复路径。

这里“移除 HCCL runtime 依赖”有明确组件范围，不能直接扩写成整个系统完全不用 HCCL。

#### Ascend 路径：同名原语，设备结论分开 {#deepep-ascend-dataflow}

确定性 FP32 `all_reduce` 把完整归约结果给所有参与 rank；`reduce_scatter` 只给各自的结果分片；`all_gather` 拼齐现有分片但不求和。这次扩展了这些原语的通信域，为 AIV `all_gather` 增加 ACLGraph 捕获，并加入通用 `send_recv`、CP 环转发与备用缓冲接管。专家权重预取把参数送往需要副本的 rank；梯度归约则把副本的梯度贡献合回去。HCOMM、拓扑发现与故障恢复属于运行底座，不代表 CUDA 与 Ascend 的实现相同。

<details>
<summary>DeepEP-Ascend：版本改动备查</summary>

依据 [PR #32](https://github.com/deepseek-ai/DeepEP-Ascend/pull/32)：

- HCOMM bootstrap、拓扑发现和 UBMEM channel 移除对 HCCL runtime 的依赖，改用 PyTorch ProcessGroup 与 topoaddrinfo。
- 增加 AICPU、hybrid barrier、可恢复错误报告和 host-wait abort recovery。
- 扩展 bucket collectives、ACLGraph capture 和 stand-by buffer takeover。
- 支持 EPBuffer resizing、FP32 combine、冗余专家相关映射、权重预取和梯度归约。

</details>

### FlashMLA：一次需要单独展开的注意力融合

索引已经选出了历史位置，接下来是谁读 KV、谁写出量化结果？这个融合接口分别有 Prefill 和 Decode 入口：前者接收 BF16 KV 张量，后者读分页 FP8 KV Cache。下面比较的是两者共有的处理步骤，表里列的是 Ascend 实现中的数据搬运，不能把它当成所有后端的访存账本。

这里的 128 指 Query 头数，不是每个头的维度。重大融合主要属于这里明确标注的 Ascend 路径，也不能概括成 CUDA 注意力实现全部重写。

#### FlashMLA 融合前后怎样传递数据 {#flashmla-flow}

输入是 Query、KV 缓存、已选出的稀疏索引以及 RoPE 表。参考实现先准备 Query，再按索引读取对应的 KV 计算稀疏 Attention，最后处理输出。第一次 RoPE 作用于 **Query 的旋转通道**。第二次作用于 **Attention 输出的旋转通道**，使用同一 Query 位置对应的旋转表做共轭旋转。输出随后转换为 FP8 并附带分组 scale。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 535px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大图片：FlashMLA 的两次 RoPE 与 FP8 输出"><img width="535" height="354" src="../public/diagrams/deepseek-flashmla-fused-flow.svg" alt="Query 预处理后与 KV 和稀疏索引一起进入注意力，结果做共轭 RoPE 后分组转为 FP8" loading="lazy" /></button></div>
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

<details>
<summary>FlashMLA：版本改动备查</summary>

依据 [PR #255](https://github.com/deepseek-ai/FlashMLA/pull/255)：

- 为 Ascend 950 增加 norm + RoPE + attention + RoPE + cast 融合内核。
- Ascend Prefill 和 Decode 支持 128 个 Query 头。
- 优化 Ascend sparse prefill/decoding，另有少量 NVIDIA 内核调整。

</details>

### DeepSelect：选择操作也值得单独看

FlashMLA 的输入已经带着选好的历史位置；往上游追一步，给定索引器打好的分数，谁来返回这些位置？[PR #37](https://github.com/deepseek-ai/DeepSelect/pull/37) 为 Ascend 增加 FP32 Top-K。FP32 输入支持返回 int32 或 int64 索引，可按结果值降序排列；BF16 输入只支持 int32 索引，不支持按值排序。两种排序选项及返回值约束见[固定提交的接口说明](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2/README.md)。性能仍需按输入宽度与 K 单独验证。

#### DeepSelect：Top-K 选的是现成分数 {#deepselect-topk}

DeepSelect 读的是已经算好的逐行分数，例如稀疏索引器给出的历史候选分数，或采样流程的候选分数。它对每行有效范围选出 $K$ 个候选，按接口返回索引和值；历史索引交给后续 Attention 去读 KV，采样候选交回采样链路。比如输入 `[0.2, 0.8, 0.4]`，取 Top-2 且按值降序，返回索引 `[1, 2]` 和分数 `[0.8, 0.4]`。按值降序与按索引升序是不同选项。

这次新增的是 **Ascend FP32 选择路径**，不是把索引器打分或 Attention 合进来。它也不同于 MegaGate：后者从激活出发，自己算专家分数，还要输出路由权重。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 760px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大图片：DeepSelect 从现成候选分数选 Top-K，再把索引交给下游"><img width="1040" height="551" src="../public/diagrams/deepseek-deepselect-flow.svg" alt="DeepSelect 从现成候选分数选 Top-K，再把索引交给下游" loading="lazy" /></button></div>
  <figcaption><div align="center">DeepSelect 连接打分和消费，不负责打分；图中的精度和排序条件指这次新增的 Ascend FP32 路径。</div></figcaption>
</figure>
</div>


<div id="四、接下来怎么读源码" aria-hidden="true"></div>

## 三、接下来怎么读源码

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
