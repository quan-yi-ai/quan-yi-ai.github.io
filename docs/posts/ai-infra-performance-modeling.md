---
title: "AI Infra 性能建模：硬件与算子、通信、训练、推理、RL 后训练与集群调度"
description: "用公式和算例讲清 AI Infra 里的取舍：如何选硬件、分块和隐藏通信，如何分配训练与推理资源，以及多久存一次 Checkpoint。"
tags: [hardware-communication, operators, training, inference, agentic]
sidebar: false
aside: right
outline: [2, 4]
pageClass: asb-reading
editLink: false
lastUpdated: false
---

<div class="asb-story-header">
  <div class="asb-story-breadcrumb"><a href="./index.md">← 返回文章列表</a></div>
  <h1 id="ai-infra-performance-modeling" tabindex="-1">AI Infra 性能建模：硬件与算子、通信、训练、推理、RL 后训练与集群调度</h1>
</div>

在算子优化中，算子库通常会结合目标硬件的算力、带宽和片上存储容量，对不同分块和调度方案的计算量、数据搬运量与资源占用做估算。估算的结果用来选择调度策略，算子再按选定的策略执行。

这种用模型辅助决策的做法不只用在算子里。多卡训练里，估算通信能与多少计算重叠，才知道改流水线是否有用；推理里，估算 KV 的容量和读取速度，才能决定并发开到多少；RL 后训练里，要预测接下来会有多少 Prefill 和 Decode 工作，再算挪卡能不能省下等待。不同层面用的模型不一样，但都得回答一个具体问题：根据这个估算，原来的策略要不要改？

## 1 硬件：应该加算力，还是加带宽？

### 1.1 Roofline 把计算与搬运放在同一张账上

设一个算子做 F 次浮点运算、在 HBM（高带宽显存）搬运 Q 字节。P 是对应精度的算力上限，B 是 HBM 带宽上限。算术强度 I = F ÷ Q；耗时 T 至少是计算与搬运两项下界中较大的那个，即使两者能理想重叠也是如此。拐点对应的算术强度等于峰值算力除以 HBM 带宽。 [Roofline 原始模型](https://amcr.lbl.gov/departments/computer-science-department/ppan/roofline-performance-model/)

$$
T \ge \max\!\left(\frac{F}{P},\frac{Q}{B}\right),\qquad I_{\mathrm{ridge}}=\frac{P}{B}
$$

假设峰值 100 TFLOP/s、带宽 2 TB/s，拐点就是 50 FLOP/字节。对于 1 GFLOP、假设要搬运 100 MB 的操作，计算至少 10 微秒，搬运至少 50 微秒。只翻倍算力，50 微秒这条下界不变；若复用能把 HBM 流量减半，搬运下界降到 25 微秒，算术强度从 10 升到 20 FLOP/字节，带宽给出的性能上限从 20 升到 40 TFLOP/s。要验证的是有效 HBM 流量和耗时，理论下界减半不代表实测耗时减半。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 505px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：NERSC Roofline 工作区间：左侧受带宽限制，右侧受算力上限限制"><img width="625" height="478" src="../public/images/figures/ai-infra-performance-modeling/roofline.png" alt="NERSC Roofline 工作区间：左侧受带宽限制，右侧受算力上限限制" loading="lazy" /></button></div>
  <figcaption>图 1.1　拐点左侧由 HBM 带宽限制，右侧由峰值算力限制。图展示的是读法，不标前面算例的两个数值点。<a href="https://docs.nersc.gov/tools/performance/roofline/#roofline-performance-model">NERSC Roofline 文档</a></figcaption>
</figure>
</div>

### 1.2 硬件选型：不能只看单个算子

扩大 SRAM 可能让更多块留在片上；加宽 HBM 可能帮小批量 Decode，却不一定缓解跨卡通信。硬件建模把候选配置代入整层或全模型，分别算映射、带宽、容量和排程，再比较延迟或成本。研究框架 LLMCompass 还加入了芯片面积成本模型。这类模拟应先在已有硬件对照算子与端到端耗时，再拿来比较未部署的配置。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 497px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：LLMCompass：用模型定义和硬件描述共同估算排程与性能"><img width="497" height="260" src="../public/images/figures/ai-infra-performance-modeling/llmcompass.png" alt="LLMCompass：用模型定义和硬件描述共同估算排程与性能" loading="lazy" /></button></div>
  <figcaption>图 1.2　左侧输入模型和硬件描述，中间枚举映射与调度，再由架构模拟器估性能；面积由独立模型估算。这就是把不同硬件方案放进同一套估算里比较的过程。<a href="https://arxiv.org/html/2312.03134v1#S1.F1">LLMCompass 论文</a></figcaption>
</figure>
</div>

**Step-3：Attention 和 FFN 要不要用同一种卡？** StepFun 用每秒卡价分别除以峰值算力和 HBM 带宽，得到单位 FLOP 和单位搬运成本。Attention 核心取这两项估算成本中较大的一项，再加前后投影；分离部署的 FFN 假定受算力限制，只按 FLOP 计。按 [Step-3 表 6](https://arxiv.org/html/2507.19427#S4.SS2) 的估算，只用一种卡时，8K 上下文选 H800 最省，32K 则换成 H20。若 Attention 用 H20、FFN 用 H800，每百万输出 token 的估算成本分别从 0.063 降到 0.055 美元、从 0.154 降到 0.129 美元。这里用的是报告假定的租价和峰值性能，并假设跨机通信完全与计算重叠；没被藏住的通信或空闲都会吃掉这部分差额。

## 2 算子与编译器：分块、双缓冲和融合省在哪里？

### 2.1 GEMM 分块：什么时候值得用双缓冲？

选 GEMM 的分块和缓冲方案时，先算输入要占多少片上空间。设 tile 的三个维度是 m、n、k，A 和 B 每个元素占 s 字节，预留 d 组输入缓冲。不计对齐和其他开销，输入缓冲容量为：

$$
S_{\mathrm{input}}=d\,s\,(mk+kn)
$$

以 FP16 GEMM 为例，固定输出块 m = n = 128，整个归约维度 K = 128，留给输入缓冲的空间是 24 KiB。若每轮取 k = 32，一组 A/B tile 占 16 KiB，两组要 32 KiB，所以只能用单缓冲。改成 k = 16 后，一组占 8 KiB，能放下两组，但计算同一块输出要从 4 轮变成 8 轮。两种方案的总计算量相同，区别在于切了几轮、每轮要等多久。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 820px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：CUTLASS 软件流水线：全局加载、共享内存读取与矩阵计算错位并行"><img width="3718" height="1341" src="../public/images/figures/ai-infra-performance-modeling/cutlass-pipeline.png" alt="CUTLASS 软件流水线：全局加载、共享内存读取与矩阵计算错位并行" loading="lazy" /></button></div>
  <figcaption>图 2.1　三排分别是全局内存搬运、共享内存到寄存器和计算。当前 tile 计算时，下一块的数据已经在搬；图里第二条加载路径也做了流水化；下面只把搬运和计算简化成两段，便于比较。<a href="https://developer.nvidia.com/blog/cutlass-linear-algebra-cuda/#software-pipelining">NVIDIA CUTLASS 技术文档</a></figcaption>
</figure>
</div>

令 R 为归约轮数，L 和 C 是搬运与计算单轮的时间。单缓冲不能提前覆盖当前输入槽；双缓冲在首轮搬运后，可以让下一轮搬运和当前轮计算并行。假设相邻轮能理想重叠，不计同步和驻留变化，则：

$$
T_{\mathrm{single}}\approx R(L+C),\qquad T_{\mathrm{double}}\approx L+(R-1)\max(L,C)+C.
$$

举一组假设的单轮时间：k = 32 时搬运 3 微秒、计算 4 微秒，单缓冲总计 4 × (3 + 4) = 28 微秒。k = 16 时搬运 2 微秒、计算 2.5 微秒，双缓冲总计 2 + 7 × 2.5 + 2.5 = 22 微秒。但如果小块降低了计算效率，每轮要算 3.5 微秒，双缓冲就变成 30 微秒，反而该选大块单缓冲。上卡时用各候选的实际搬运与计算时间校准，还要看同步和额外共享内存是否减少了每个 SM 能同时驻留的线程块。

### 2.2 FlashAttention：Query 块切多大？

FlashAttention 在片上分块算分数，用在线 Softmax 更新每行的统计量和输出，不必把整张分数矩阵写回 HBM。不过在以 Query 块为外层的实现中，同一份 K/V 可能被不同的 Query 块重复读取。块怎么切，要看省下的分数流量能不能抵掉多读的 K/V。

以单头、非因果 Attention 为例：序列长 N，头维 D，K 和 V 每元素占 sₖᵥ 字节，会把分数写回 HBM 的基线中，每个分数占 sₛ 字节。假设每个 Query 块独立扫完 K/V、不靠缓存复用，Bₘ 是一个 Query 块的行数。比较时先只算分数写读和 K/V 读取，不计两边都有的 Q 读取、输出写回等流量。

$$
Q_{\mathrm{scores}}=2N^2s_s,\qquad Q_{\mathrm{KV,tiled}}\approx \left\lceil\frac{N}{B_m}\right\rceil\,2NDs_{\mathrm{KV}}.
$$

取 N = 4,096、D = 128，分数和 K/V 都按 FP16 算。一遍 K/V 是 2 MiB，完整分数矩阵写一次再读一次是 64 MiB。如果基线只扫一遍 K/V，这两项合计 66 MiB。Query 块取 64 行，要扫 64 遍 K/V，约 128 MiB；取 128 行，要扫 32 遍，约 64 MiB。在这组假设下，省掉分数矩阵还不足以让 64 行方案胜出，128 行才刚低于基线。若两种块都放得下，就先测 128 行；但它也要为更多 Query 保留输出累加器，若因此压低 SM 驻留，或实际 K/V 多在 L2 命中，光比这个字节数就不能决定快慢。可在 Triton 实现 中固定 `BLOCK_N`、改变 `BLOCK_M`，实测 DRAM 流量和耗时。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 820px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：FlashAttention 论文图 1：HBM 与 SRAM 间的分块"><img width="1920" height="747" src="../public/images/figures/ai-infra-performance-modeling/flashattention.png" alt="FlashAttention 论文图 1：HBM 与 SRAM 间的分块" loading="lazy" /></button></div>
  <figcaption>图 2.2　<a href="https://arxiv.org/html/2205.14135#S1.F1">FlashAttention 论文图 1</a>。关键是中间的分块图：Q、K、V 的小块搬入 SRAM 计算，不把完整的注意力矩阵写回 HBM。两侧的硬件参数和 GPT‑2 耗时对比是原图的案例，不是前文算例的输入；图中的循环顺序也不必与 Triton 实现相同。</figcaption>
</figure>
</div>

### 2.3 算子融合：省下的搬运够不够抵掉新增开销？

三个逐元素算子串联时，可以保留三个 kernel，也可以把它们合成一个。若不融合，两份各 16 MiB 的中间结果都要写回 HBM 再读一次；融合若能把中间结果留在片上，就少搬 64 MiB。假设这段搬运在关键路径上、不与其他计算重叠，有效带宽为 2 TB/s，少搬的字节除以带宽，就是融合能省下的约 34 微秒。

这 34 微秒就是选方案的界线。如果更大的 kernel 因寄存器占用等原因多花 20 微秒，融合仍净省约 14 微秒；如果多花 40 微秒，融合反而慢约 6 微秒，应该保留拆分。若实测原来的中间结果大多命中 L2，或者融合改变了并行度，就用实际 HBM 流量和 kernel 时间重算，不能沿用这个界线。这里是在比较两个候选实现，不是说某个编译器会按这组数字自动融合。

## 3 通信与通算融合：少传、快传、隐藏等待

### 3.1 α–β 模型与拓扑

点对点传 N 字节，先付一次启动延迟 α，再付 N ÷ B 的传输时间，B 是每个方向的有效带宽。比较两种简化的 AllReduce：**Ring** 先 ReduceScatter 再 AllGather，p 个 rank 共做 2(p − 1) 轮，每轮每卡发送 N ÷ p 字节；**二叉 Tree** 先向根归约，再向叶广播，假设 p 为 2 的幂、每阶段走 log₂p 轮，每条边传完整 N 字节。

令 β = 1/B，为每字节的传输时间。假设同一轮的不同链路能并行，暂不计归约计算、链路争用或分块流水化。两种方案的时间估算为：

$$
\begin{aligned}
T_{\mathrm{ring}} &\approx 2(p-1)\left(\alpha+\frac{\beta N}{p}\right),\\
T_{\mathrm{tree}} &\approx 2\log_2(p)\left(\alpha+\beta N\right).
\end{aligned}
$$

取 8 张卡、α = 2 微秒、B = 50 GB/s。每卡输入 4 KiB 时，Ring 约 28.1 微秒，Tree 约 12.5 微秒，Tree 少付几轮启动成本。换成 1 MiB，Ring 约 64.7 微秒，Tree 约 137.8 微秒，Ring 传输的字节更少。这套参数下，交叉点约在 184 KiB。

这不是 NCCL 的切换阈值。实际 Tree 可能分块、流水化，机内机外的延迟和带宽也不同；要用同一组卡扫消息大小，再看交叉点有没有移动。 [集体通信代价与算法选择](https://doi.org/10.1177/1094342005051521)

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 675px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：四卡 Ring AllReduce 的 ReduceScatter 与 AllGather"><img width="2043" height="855" src="../public/images/figures/ai-infra-performance-modeling/ring-allreduce.png" alt="四卡 Ring AllReduce 的 ReduceScatter 与 AllGather" loading="lazy" /></button></div>
  <figcaption>图 3.1a　四张 GPU 的 Ring AllReduce。沿时间线看：上半段每张卡从前一个邻居接收一块，加上自己对应位置的数据，再交给下一个邻居；蓝红两段交界处，每张卡各得到一块归约完成的结果。下半段只复制和转发这些块，直到每张卡都有完整结果。图上的原语步骤和正文数的通信轮次口径不同；正文比较的是每一阶段各 p − 1 轮、每轮每卡发送 N/p 字节。<a href="https://arxiv.org/html/2507.04786v3#S3.F4">Demystifying NCCL，图 4</a></figcaption>
</figure>
</div>

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 625px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：NCCL 的两棵互补二叉树"><img width="625" height="346" src="../public/images/figures/ai-infra-performance-modeling/nccl-double-tree.png" alt="NCCL 的两棵互补二叉树" loading="lazy" /></button></div>
  <figcaption>图 3.1b　NCCL 用互补的两棵二叉树，让不同 rank 分担内部节点工作。这是实际实现的拓扑；上面的 α–β 算例只用简化单树比较轮数，不把两个模型的耗时混用。<a href="https://developer.nvidia.com/blog/massively-scale-deep-learning-training-nccl-2-4/">NVIDIA NCCL 技术报告</a></figcaption>
</figure>
</div>

### 3.2 DeepEP：同一个 token 对同一个节点不必重复过网

同一个 token 要发给同一台远端机器上的多张卡时，可以逐卡跨机直发，也可以跨机只发给一张接收卡，再走机内 NVLink 分发。设一个 token 占 S 字节，跨机与机内的有效带宽分别为 Bᵢᵦ 和 Bₙᵥ。假设直发的 m 份数据共用同一个跨机带宽预算，分层方案按机内也搬 m 份估算；如果接收卡自己就用其中一份，实际转发量可以更小。

$$
T_{\mathrm{direct}}\approx\frac{mS}{B_{\mathrm{IB}}},\qquad
T_{\mathrm{hier}}\approx\max\!\left(\frac{S}{B_{\mathrm{IB}}},\frac{mS}{B_{\mathrm{NV}}}\right),\qquad
\frac{mS}{B_{\mathrm{NV}}}\le\frac{S}{B_{\mathrm{IB}}}\iff m\le\frac{B_{\mathrm{NV}}}{B_{\mathrm{IB}}}.
$$

第二个式子估的是连续发送多个 token 时，跨机和机内流水线能充分重叠的稳态节拍，不是单个 token 的到达时间。带入 DeepSeek-V3 的 IB 50 GB/s、NVLink 160 GB/s，机内要搬三份时，3S ÷ 160 小于 S ÷ 50，机内能跟上跨机，跨机也从传三份降为一份。这就是选择「跨机去重、机内分发」的依据。160 ÷ 50 = 3.2 是在这个模型里机内转发不成为瓶颈的平均份数，不是端到端加速比，也不是超过就切回直发的阈值。[DeepSeek-V3 技术报告 §3.2.2](https://arxiv.org/html/2412.19437v2#S3.SS2.SSS2)

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 820px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：UCCL-EP 论文中的 DeepEP 高吞吐通信时间线"><img width="920" height="238" src="../public/images/figures/ai-infra-performance-modeling/deepep.png" alt="UCCL-EP 论文中的 DeepEP 高吞吐通信时间线" loading="lazy" /></button></div>
  <figcaption>图 3.2　R 是跨节点 RDMA，C 是节点内 NVLink 搬运。先看两种搬运发生在哪里，再看它们怎样交错；这张图说明的是高吞吐模式的路径，不给出前文三张卡的流量数。<a href="https://arxiv.org/html/2512.19849v2#S2.F3">UCCL-EP 论文对 DeepEP 的示意</a></figcaption>
</figure>
</div>

### 3.3 DualPipe：能不能从关键路径上移走通信？

公式里不带撇号的两项是通信和计算独立运行的耗时，带撇号的两项是并发时各自的耗时；同步开销另算，不能假设已经藏进重叠窗口。只有重叠后的窗口比原来短，才有收益：

$$
T_{\mathrm{serial}}=T_{\mathrm{comm}}+T_{\mathrm{comp}},\qquad T_{\mathrm{overlap}}\approx\max(T'_{\mathrm{comm}},T'_{\mathrm{comp}})+T_{\mathrm{sync}}
$$

同一块 token 要先收到才能算专家 GEMM，但上一块已就绪的 GEMM 可以和下一块 dispatch 重叠。计算、通信各 100 微秒时，该窗口串行是 200 微秒，理想完全重叠是 100 微秒。若并发使计算升到 125 微秒、通信仍在 125 微秒内结束，再加 10 微秒不可重叠的同步，窗口就是 135 微秒。整步还要算流水线首尾和其他阶段。

验证时用相同 token 路由和批大小比较关闭重叠、开启重叠和不同分块，查看关键路径上还裸露了多少通信，以及 GEMM 有没有变慢。 PyTorch Inductor 的重叠调度也用计算和集合通信的耗时估算候选时间窗，再决定异步通信及等待点怎么排。它调整的是通算重叠，不是决定要不要融合算子。[Inductor 重叠调度源码](https://github.com/pytorch/pytorch/blob/main/torch/_inductor/fx_passes/overlap_scheduling.py#L129-L228)

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 820px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：DeepSeek-V3 论文图 4：DualPipe 通算重叠"><img width="1920" height="201" src="../public/images/figures/ai-infra-performance-modeling/dualpipe.png" alt="DeepSeek-V3 论文图 4：DualPipe 通算重叠" loading="lazy" /></button></div>
  <figcaption>图 3.3　<a href="https://arxiv.org/html/2412.19437v2#S3.F4">DeepSeek-V3 技术报告图 4</a>。看最左边：上排在做一个微批的 MLP 输入梯度，下排同时在为另一个微批做前向 Dispatch。F 是前向，B 是对输入求梯度，W 是对权重求梯度。</figcaption>
</figure>
</div>

### 3.4 MegaMoE：多少互连带宽能把通信藏住？

DeepSeek-V4 把 Dispatch、专家计算和 Combine 放进同一个流水化 kernel，按 wave 调度专家。当前 wave 做矩阵乘法时，下一个 wave 在收输入，上一个 wave 在回传结果。CUDA 实现在 DeepGEMM 中叫 MegaMoE；这和 DeepEP 的分层转发不是一回事。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 820px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：DeepSeek-V4：按 wave 重叠 Dispatch、计算与 Combine"><img width="1674" height="650" src="../public/images/figures/ai-infra-performance-modeling/megamoe.png" alt="DeepSeek-V4：按 wave 重叠 Dispatch、计算与 Combine" loading="lazy" /></button></div>
  <figcaption>图 3.4　最下方是按 wave 排开的时间线：下一个 wave 在 Dispatch，当前 wave 在算矩阵乘，上一个 wave 在 Combine。图中的理论加速比按 V4-Flash 估算；下面的带宽门槛采用 V4-Pro 的参数。<a href="https://arxiv.org/html/2606.19348v1#S3.F5">DeepSeek-V4 技术报告</a></figcaption>
</figure>
</div>

在 V4‑Pro 的估算里，h 是模型隐藏维度，d = 3072 是专家 FFN 的中间维度，M 是同一个专家收到的 token 数。按行向量写，输入 X 的形状是 [M, h]。Gate 和 Up 分别用自己的 [h, d] 权重矩阵与 X 相乘，各得到 [M, d]；对 Gate 的输出做激活，再与 Up 的输出逐元素相乘，形状仍是 [M, d]。Down 用 [d, h] 的权重把它投影回 [M, h]。这里的 Gate 是专家 FFN 内部的门控，不是选专家的 Router。

拿 Gate 来数：一共有 M × d 个输出元素，每个元素是长度为 h 的点积。按一次乘加计 2 FLOPs，Gate 的矩阵乘约为 2Mdh FLOPs，Up 相同。Down 则有 M × h 个输出元素，每个做长度为 d 的点积，也是约 2Mhd FLOPs。三次合计约 6Mhd，除以 M，才得到一个 token 过一个专家的 6hd FLOPs。这里没算激活和逐元素乘法。

通信也按一个 token 过一个专家来算：FP8 Dispatch 传 h 字节，BF16 Combine 传 2h 字节，共 3h。设 C 为峰值算力（FLOP/s），B 为互连带宽（字节/秒）。要让搬运时间不超过计算时间，理想条件是：

$$
\frac{3h}{B}\le\frac{6hd}{C}
\quad\Longleftrightarrow\quad
\frac{C}{B}\le\frac{6hd}{3h}=2d=6144\;\mathrm{FLOP/byte}
$$

按同一带宽口径，100 GB/s 就对应约 614 TFLOP/s 的平衡点。算力再高，通信可能只能藏住一部分；即使低于这条线，也要看wave 的划分、同步和资源争用，不能直接得到加速比。另一个口径是实测：技术报告对比未融合基线，在常规推理负载中报告了 1.50–1.73 倍，在低延迟场景中最高 1.96 倍。它们不是由 6144 推出来的。（见图 3.4 所引技术报告 §3.1。）

## 4 分布式训练：谁决定一步要等多久？

### 4.1 选择并行方式与流水线切分

张量并行（TP）切层内计算，引入层内集合通信；流水线并行（PP）切模型层，有 stage 间传输和气泡；数据并行（DP）让各副本处理不同样本，随后同步梯度；上下文并行（CP）切长序列，注意力要交换或访问其他分片的 K/V。比较方案时应把算子时间、张量字节数、激活峰值和跨机边界算在同一个 step 上，不能只比 GPU 数。

在 stage 耗时相同、microbatch 大小固定且忽略通信争用时，设 p 为 stage 数，m 为 microbatch 数。

先用前向看时间从哪里来。设每个 stage 处理一个 microbatch 都要一拍，四个 stage 串联，输入两个 microbatch：A 和 B。表里的「空」表示该 stage 这一拍没有工作。

| 拍 | Stage 1 | Stage 2 | Stage 3 | Stage 4 |
| --- | --- | --- | --- | --- |
| 1 | A | 空 | 空 | 空 |
| 2 | B | A | 空 | 空 |
| 3 | 空 | B | A | 空 |
| 4 | 空 | 空 | B | A |
| 5 | 空 | 空 | 空 | B |

盯住最后一列：A 必须先经过前三个 stage，Stage 4 才能接到它，所以前面有 3 拍空着；A、B 到了以后，Stage 4 连续算 2 拍。每个 stage 都干了 2 拍、但整条流水线从开工到 B 出来共 5 拍，气泡占比就是 (5 − 2) ÷ 5 = 3/5。其他 stage 也各空 3 拍，只是空在不同位置。

推广到 p 个 stage，第一个 microbatch 先走 p − 1 拍才到最后一个 stage；此后最后一个 stage 连续处理 m 个 microbatch，所以总时间为 p − 1 + m 拍，有效计算为 m 拍，两者相减就是 p − 1 拍气泡。下面图里的非交错 1F1B 同时有前向和反向。在均衡、忽略通信的模型中，下式的两个时间下标分别代表单个 microbatch 在每个 stage 上的前向和反向耗时。气泡时间除以气泡与有效计算的总时间，约去共同的前反向耗时，就得到同一个比例：

$$
\begin{aligned}
T_{\mathrm{bubble}} &\approx (p-1)(t_{\mathrm{f}}+t_{\mathrm{b}}),\\
T_{\mathrm{busy}} &\approx m(t_{\mathrm{f}}+t_{\mathrm{b}}),\\
f_{\mathrm{bubble}} &= \frac{T_{\mathrm{bubble}}}{T_{\mathrm{bubble}}+T_{\mathrm{busy}}}
\approx \frac{p-1}{m+p-1}.
\end{aligned}
$$

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 625px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：Megatron 非交错 1F1B：前向、反向与空闲阶段"><img width="625" height="185" src="../public/images/figures/ai-infra-performance-modeling/megatron-1f1b.png" alt="Megatron 非交错 1F1B：前向、反向与空闲阶段" loading="lazy" /></button></div>
  <figcaption>图 4.1　蓝色是前向，绿色是反向，灰色是流水线气泡。固定 4 个 stage，公式估算 4 个 microbatch 时气泡占 3/7，8 个时占 3/11。若是同一批数据细分成更多 microbatch，每个 microbatch 的 GEMM 也变小，气泡比例下降不等于 step 一定更快。图里是非交错 1F1B；从上往下看，越靠前的设备在开始反向前做了越多次前向。<a href="https://developer.nvidia.com/blog/scaling-language-model-training-to-a-trillion-parameters-using-megatron/">NVIDIA Megatron 技术文章</a></figcaption>
</figure>
</div>

### 4.2 DP：token 数相同，算力负载未必相同

同样四条样本，怎么分给两个数据并行（DP）rank，才能让慢的一方早点完成？这里用四条假设的独立序列来算：24、16、16、8 Ki token（1 Ki = 1,024）。[verl 的负载函数](https://github.com/verl-project/verl/blob/24385f9dea3c6a746e6e71cff1751fe0352348a7/verl/utils/tensor/seqlen_balancing.py#L25-L42)先用一层稠密 Transformer 的前向计算来估算每条样本的负载。设序列有效长度为 L，隐藏维度为 H，下面只数主要的矩阵乘，一次乘加先计为一次。

**线性投影：12H²L。** 输入是 L × H 的矩阵。Q、K、V 和 Attention 输出投影各乘一个 H × H 的权重矩阵。每次有 L × H 个输出，每个输出要做长度为 H 的点积，四次共 4LH²。普通两层 FFN 先从 H 投影到 4H，再从 4H 投影回 H，两次各需 4LH²，共 8LH²。两部分相加就是 12H²L。每个 token 都做同样大小的投影，所以这一项随长度线性增长。

**注意力矩阵乘：2HL²。** 先算 QKᵀ：每个 head 有 L × L 个分数，每个分数是长度为该 head 维度的点积；加总所有 head，得到 L²H。再用注意力权重乘 V：每个输出位置、每个通道都对 L 个位置做加权求和，加总得到另一个 L²H。这两次矩阵乘合起来就是 2HL²。这里按完整的 L × L 矩阵估算，没有单独扣除因果 mask 遮住的区域。

如果一次乘加按 2 FLOPs 计，两项一起翻倍，相对负载不变。verl 用的是分组用的分数，不是模型实测 FLOPs。把 12H²L + 2HL² 同除以 2H，得到 6HL + L²；固定 H = 4,096，线性项的系数就是 6 × 4,096 = 24,576：

$$
w(L)=24576L+L^2
$$

手算时，把 L 写成 8,192x，也就是 8 Ki token 的 x 倍。因为 24,576 = 3 × 8,192，两项同除以 8,192²，分数就变成 3x + x²。逐条代入：24 Ki 得 3 × 3 + 3² = 18；16 Ki 得 3 × 2 + 2² = 10（两条都是 10）；8 Ki 得 3 × 1 + 1² = 4。每个 rank 的负载是所分样本的分数之和，不是先加序列长度再平方。按原顺序分，两个 rank 分别是 18 + 10 = 28 和 10 + 4 = 14；把最长和最短放在一起，分别变成 18 + 4 = 22 和 10 + 10 = 20。后一种分法两边都是 32 Ki token，但平方项分别是 3² + 1² = 10 和 2² + 2² = 8，所以估计负载仍不完全一样。

启用 `balance_batch` 时，[verl 的 Ray SFT 训练器](https://github.com/verl-project/verl/blob/24385f9dea3c6a746e6e71cff1751fe0352348a7/verl/trainer/sft_trainer_ray.py#L311-L335) 按估算代价重分组，保持各 rank 样本数相同，再按新分组训练。算例里 28 降到 22 只是最慢 rank 的估计负载变化；实际效果要用同一批样本的各 rank 耗时、同步等待和整步时间来判断。

slime 处理的是训练打包：`--balance-by-flops` 根据模型配置估每条样本的前向 FLOPs，计入注意力、稠密层、路由与共享专家，以及输出头。它先按 FLOPs 将样本装进 micro-batch，再由同步启用的 `--balance-data` 把 micro-batch 分给各 DP rank。与 4.2 的 verl 例子不同，这里有两次分组。token 上限只用来估需要几组，不硬性约束每组，所以 FLOPs 分得均匀也仍可能超显存。 [前向 FLOPs 估算](https://github.com/THUDM/slime/blob/8ec3d9edd9d19ac08e989770dad502f9e3d4db89/slime/utils/flops_utils.py#L70-L131) · [分组实现](https://github.com/THUDM/slime/blob/8ec3d9edd9d19ac08e989770dad502f9e3d4db89/slime/utils/dp_schedule.py#L51-L76)

### 4.3 MoE：按热度放专家，不是按长度分样本

专家并行（EP）可以用上一段时间的路由计数，估计下一段各专家会收到多少 token，再比较不同的摆放方案。假设每张卡处理一个 token 的成本相近，暂不计通信，那么这一步专家计算要等最忙的卡做完。

设 nₑ 是专家 e 预计收到的 token 数，Eᵣ 是第 r 张卡上的专家集合。把同一张卡上的预计 token 数相加，再取所有卡中的最大值。要选的是这个最大值最小的摆法。

$$
L_r=\sum_{e\in E_r} n_e,\qquad L_{\max}=\max_r L_r
$$

假设四个专家分别会收到 45、25、20、10 个 token，两张卡各放两个专家，不复制。交换两张卡的编号不算新方案，所以只有三种摆法：

| 卡 0 | 卡 1 | 最忙卡的负载（token） |
| --- | --- | ---: |
| 45 + 25 = 70 | 20 + 10 = 30 | 70 |
| 45 + 20 = 65 | 25 + 10 = 35 | 65 |
| 45 + 10 = 55 | 25 + 20 = 45 | **55** |

三种摆法都要处理 100 个 token。把最热和最冷的专家放在一起，最忙卡只需处理 55 个 token，因此优先试 55/45。真实的布局还要检查跨机流量、专家 GEMM 效率和副本占用的显存，不能把最忙卡的 token 数降幅当成整步耗时降幅。 [DeepSeek EPLB 实现](https://github.com/deepseek-ai/EPLB)

### 4.4 分片、重算还是卸载

训练放不下时，先算哪张卡最吃紧、显存花在了哪里。把参数、梯度、优化器状态和激活分开算，才能选对办法：模型状态太大，可以用 ZeRO 把它分到多张卡上；如果峰值主要来自激活，可以少存一些，在反向时重算。分片或重算后仍放不下，再考虑把部分数据卸载到 CPU 内存或 SSD，并算一算搬运会不会拖慢训练。

**先算最重的 rank。** 先按流水线切分，把每层和 embedding、MTP 等模块归到实际所在的 stage。对 stage s，Nₜₚ 是可按 TP 均分的参数量，Nₑₓₚ 是可按 EP 和 ETP 均分的路由专家参数量，Nᵣₑₚ 是该 stage 每个 rank 各留一份的参数量。这三项都按切分前的参数个数计。假设各组内均匀分片、每个权重占 w 字节，则：

$$
N_{\mathrm{rank}}(s)\approx\frac{N_{\mathrm{TP}}(s)}{\mathrm{TP}}+\frac{N_{\mathrm{exp}}(s)}{\mathrm{EP}\times\mathrm{ETP}}+N_{\mathrm{rep}}(s)
$$

$$
M_{\mathrm{weight,max}}\approx w\,\max_s N_{\mathrm{rank}}(s)
$$

例如 BF16 权重的 w 为 2 字节。Megatron 的源码用平均分层近似，并在估算最重分片时额外计入 embedding 和 MTP；如果实际分层不均匀，就按每个 stage 的实际配置分别算。这里只估权重显存，判断能不能训练，还得加上梯度、优化器状态、激活和临时缓冲。 [Megatron 最重分片估算源码](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/training/theoretical_memory_usage.py#L244-L264)

**再算卸载要等多久。** 设 Q 是下次使用前要搬回显存的字节数，B 是有效带宽，T₍窗口₎ 是实际可用的预取时间。若搬运能从窗口起点开始，并与这段计算充分重叠，露在关键路径上的等待为：

$$
T_{\mathrm{copy}}=\frac{Q}{B},\qquad T_{\mathrm{wait}}=\max(0,\ T_{\mathrm{copy}}-T_{\mathrm{window}})
$$

例如搬回 8 GiB，按 25 GB/s 计算，要用 8 × 2³⁰ 字节除以 25 × 10⁹ 字节/秒，约为 344 毫秒。预取窗口若只有 200 毫秒，即使完全用上，仍要额外等约 144 毫秒。

如果搬运无法与计算重叠，还可以用 ZeRO‑Infinity 的模型从效率目标倒推带宽。I 是每步计算量除以要搬的某类数据的字节数，C 是不受搬运限制时的可达算力，B 是这类数据的有效带宽。单独看这一类数据，效率 η 就是计算时间占计算与搬运总时间的比例：

$$
\eta=\frac{IB}{IB+C},\qquad B_{\mathrm{required}}=\frac{\eta}{1-\eta}\frac{C}{I}
$$

先把训练计算量和搬运量都折算到每个权重。序列长 1024、每卡 batch 为 1，一次处理 1024 个 token。在线性层的近似下，每个权重对每个 token 的前向计算是一次乘加，计 2 FLOP；反向约是前向的两倍，激活重算再做一次前向。因此每个权重对应的训练计算量约为 2 × (1 + 2 + 1) × 1024 = 8192 FLOP。

算参数与梯度时，前向、重算、反向各读一次 FP16 权重，再写一次 FP16 梯度，共 4 × 2 = 8 字节，所以 I = 8192 ÷ 8 = 1024 FLOP/字节。算优化器状态时，按算例每个参数对应约 16 字节的状态，更新时读写各一次，共 32 字节，所以 I = 8192 ÷ 32 = 256 FLOP/字节。两次除法用的都是整步训练的计算量，换的是要搬运的数据。

目标效率为 80% 时，每算 4 毫秒，最多只能花 1 毫秒搬数据。把 η = 0.8 代入上式，带宽就是 4C ÷ I。以 V100 上的参考可达算力 70 TFLOP/s 计算，搬参数和梯度需要 4 × 70 × 10¹² ÷ 1024 ≈ 273 GB/s；搬优化器状态则是 4 × 70 × 10¹² ÷ 256 ≈ 1.09 TB/s。后一种要约四倍带宽，因为同样的计算量对应约四倍搬运量。

两笔账是分开算的，不能相加当成硬件要求；它们用来筛掉带宽明显不够的卸载方案。最后仍要实测最吃紧的单卡显存峰值和整步耗时。 [ZeRO‑Infinity §4，公式 6、9、10](https://arxiv.org/html/2104.07857#S4)

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 630px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：ZeRO-Infinity：优化器状态带宽与估算计算效率"><img width="2061" height="1216" src="../public/images/figures/ai-infra-performance-modeling/zero-infinity.png" alt="ZeRO-Infinity：优化器状态带宽与估算计算效率" loading="lazy" /></button></div>
  <figcaption>图 4.4　固定每卡 batch，沿对应的曲线从目标效率往横轴读，就能估算搬运优化器状态需要多少带宽。这里的效率是模型算出的计算时间占比，不是实测加速比。 <a href="https://arxiv.org/html/2104.07857#S4.F3">ZeRO-Infinity</a></figcaption>
</figure>
</div>

## 5 推理：怎样在延迟要求下提高吞吐？

### 5.1 Prefill、Decode 和 KV 容量

Prefill 一次处理多个输入 token，权重常能被更多 token 复用；Decode 每步对同一请求只推进少量 token，低批量时权重和历史 KV 流量更容易占主导。哪段受算力或访存限制，要代入批大小、上下文长度、模型结构和实测吞吐。

设层数为 n、KV 头数为 h、每头维度为 d、每元素 s 字节、已缓存长度为 L。在同一条序列上，按普通 K/V 均逐 token 保存计算：

$$
M_{\mathrm{KV}}=2nhdsL
$$

以标准 KV 缓存为例：32 层、8 个 KV 头、每头 128 维、FP16，K 和 V 各一份，每 token 占 128 KiB。假设扣掉权重、激活和运行时余量后，可用的 KV 预算是 24 GiB。请求按峰值 8,192 token 预留时，每条 1 GiB，最多放 24 条；若都要支持 32,768 token，每条 4 GiB，只能放 6 条。同样一组卡如果要兼顾长短请求，就不能设一个与上下文无关的并发上限。这是忽略分配开销、前缀共享和滑动窗口的容量账，不是吞吐预测。

**vLLM：给 KV 留多少显存。** 估算定容时，vLLM 先从显存预算扣掉权重、峰值激活和其他开销，再把余量分给 KV。启用可扩展 KV Cache 时，先预留虚拟地址，等预热和计算图捕获完成后，再按实测可用显存确定物理容量。手动指定 `kv_cache_memory_bytes` 则直接用该预算。[vLLM 缓存配置](https://docs.vllm.ai/en/latest/configuration/engine_args/#cacheconfig)

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 720px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：PagedAttention 论文中的 A100 显存组成与批大小对照"><img width="823" height="448" src="../public/images/figures/ai-infra-performance-modeling/pagedattention.png" alt="PagedAttention 论文中的 A100 显存组成与批大小对照" loading="lazy" /></button></div>
  <figcaption>图 5.1　左图把固定驻留的模型权重、随请求变化的 KV 和临时激活分开。右图再看显存能容纳多大的 batch。图用的是 A100 上的 13B 模型，不是上面 1 GiB 的教学算例。<a href="https://arxiv.org/html/2309.06180v1#S1.F1">PagedAttention 论文</a></figcaption>
</figure>
</div>

### 5.2 Prefill 与 Decode 的配卡和分块

组批能提高设备利用率，也会产生排队或让长 Prefill 挤占 Decode。首 token 延迟（TTFT）衡量提交请求到首 token 的时间；TPOT 是首 token 之后每个输出 token 的平均耗时；要看生成中间哪一步卡住，还得看相邻 token 的间隔（TBT／ITL）。模型需要同时带上请求到达、长度分布、批处理规则和 KV 传输。

用下标 P、D 分别指 Prefill、Decode，n 表示实例数，r 表示单实例处理率。假设各实例独立扩展，暂不计 KV 搬运，端到端容量由较慢的一侧限制：

$$
\lambda_{\mathrm{max}}\approx \min(n_{\mathrm{P}}r_{\mathrm{P}},n_{\mathrm{D}}r_{\mathrm{D}})
$$

先只算容量。假设一张 Prefill 卡每秒处理 4 个同样的请求，一张 Decode 卡每秒处理 2 个。固定 6 张卡，3+3 受 Decode 限制，容量是 6 请求/秒；2+4 两边都是 8 请求/秒。这个结果还没告诉我们一个请求要等多久。

再把同一批四个请求在时刻 0 同时送入系统，按先到先服务。假设 Prefill 一次占卡 250 毫秒，并产出首 token；随后 Decode 每 50 毫秒出一个 token，共再生成 10 个。这个算例忽略 KV 搬运和跨请求组批，延迟目标设为 TTFT 不超过 500 毫秒、TPOT 不超过 60 毫秒。

- **3 张 P、3 张 D**：前三个请求在 250 毫秒出首 token，随后占满三张 D 卡直到 750 毫秒。第 4 个请求 500 毫秒就有首 token，却要等到 750 毫秒才能开始 Decode。首 token 到末 token 共 750 毫秒，分到 10 个输出间隔，TPOT 是 75 毫秒。只有 3 个请求同时达标。

- **2 张 P、4 张 D**：前两个请求 250 毫秒出首 token，后两个要等到 500 毫秒，但四个请求都无需等待 D 卡，TPOT 都是 50 毫秒。四个请求同时达标，不过第 3 个请求的 TTFT 比原来多了 250 毫秒（第 4 个不变）。

如果把 TTFT 上限收紧到 300 毫秒，3+3 有 3 个请求同时达标，2+4 只有 2 个。配卡要按延迟目标判断；实际部署还要把请求到达时间、长度分布、批处理和 KV 传输一起放进模拟，再用回放校准。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 820px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：DistServe 论文：不同请求速率下，Prefill 的首 token 延迟如何随并行方式变化"><img width="2200" height="856" src="../public/images/figures/ai-infra-performance-modeling/distserve.png" alt="DistServe 论文：不同请求速率下，Prefill 的首 token 延迟如何随并行方式变化" loading="lazy" /></button></div>
  <figcaption>图 5.2　DistServe 在两张 A100 上跑 66B 模型的 Prefill：左图是实测，低请求速率时算子内并行的首 token 延迟更低，到达率升高后，流水线并行反而更好；右图改变算子内并行的加速系数 K，比较模型预测的结果。这里比较的是 Prefill 内部的并行方式，不是前面六张卡的 P/D 配比算例。<a href="https://arxiv.org/html/2401.09670v3#S3.F4">DistServe：Prefill 并行方案</a></figcaption>
</figure>
</div>

如果 Prefill 和 Decode 仍共用一组卡，另一种决策是每轮能塞多少 Prefill token。Sarathi‑Serve 先保留正在 Decode 的请求，再用剩余的 token 预算跑 Prefill 小块。把 prompt 切成 N 块，第一块的 KV 在后续要再读 N−1 次，第二块再读 N−2 次；切太碎会增加读流量和固定开销。预算也不能无限加大：一轮太长会拉大 Decode 的相邻 token 间隔。论文用 Vidur 对候选预算做 profiling 并模拟，找出满足相邻 token 延迟要求、服务能力最高的配置。它还记录了某些形状从 256 加到 257 个 token 后，Prefill 耗时上升 32% 的现象，因此不能只按 token 数线性外推。 [Sarathi‑Serve §4.3](https://arxiv.org/html/2403.02310#S4.SS3)

**SGLang：同样多 token，为什么后面的 Prefill 块要变短？** 流水线并行下，块长不变时，越靠后的块要处理越长的前缀，单块耗时也会变长。各块在流水线上的节奏不一，等待就会传到下游 stage。SGLang 用实测拟合累计时间 f(L)，再按增量时间选下一块大小 Δ：

$$
f(L+\Delta)-f(L)\approx f(\Delta_0)-f(0)
$$

Δ₀ 是首块大小。若只为展示量级，取 f(L) 与 L² 成正比、首块与已处理前缀均为 2,000 token，则下一块约为 828 token；真实调度使用实测拟合，并做平滑，不直接用这个数字。 [SGLang Dynamic Chunking](https://docs.sglang.io/docs/advanced_features/pipeline_parallelism#guidance-about-dynamic-chunking)

### 5.3 投机解码：接受率高不等于跑得快

把一轮草稿生成与验证的总耗时记为 T（下标 round），该轮提交的 token 数记为 K。长时间运行后，总耗时除以总提交量，才可与普通 Decode 的逐 token 时间比较：

$$
T_{\mathrm{per\ token}}\approx\frac{\mathbb E[T_{\mathrm{round}}]}{\mathbb E[K]}
$$

固定模型、请求和并发，若普通 Decode 每步 4 毫秒，投机解码一轮 10 毫秒，平均提交 3 个 token 就是约 3.33 毫秒/token；只提交 2 个则是 5 毫秒/token。提交数包含纠正或额外提交的 token，不能只数草稿通过了几个。这个比值描述逐 token 的平均时间，并发服务的整体吞吐还要单独看。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 650px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：投机解码论文：接受率与草稿成本共同决定最优草稿长度"><img width="840" height="664" src="../public/images/figures/ai-infra-performance-modeling/speculative-decoding.png" alt="投机解码论文：接受率与草稿成本共同决定最优草稿长度" loading="lazy" /></button></div>
  <figcaption>图 5.3　横轴是草稿接受概率，纵轴是最优草稿长度。沿 80% 看：草稿单步从目标模型单步耗时的 1% 增至 10%，最优长度从 14 降到 6。这是验证能并行完成时的模型结果，不是端到端实测。<a href="https://proceedings.mlr.press/v202/leviathan23a/leviathan23a.pdf#page=5">投机解码论文</a></figcaption>
</figure>
</div>

### 5.4 SSD KV：选块和读取能否赶在注意力前？

把冷 KV 放到 SSD 能省 HBM，但第 n 层的注意力开始前，必须选好 KV 块，并把 HBM 里缺的块读回来。如果第 n 层启用了两层前瞻，MFlashKV 就用第 n−2 层进入 MoE 前的状态启动选块。第 n−2 层的 MoE 和整个第 n−1 层都可以与这段工作重叠。选完并确认哪些块不在 HBM 里，才能提交 SSD 读取。选块每晚完成一微秒，留给读盘和回填的时间就少一微秒。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 820px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：MFlashKV 时间线（层号改用 n）"><img width="2170" height="725" src="../public/images/figures/ai-infra-performance-modeling/mflashkv-timeline.png" alt="MFlashKV 时间线（层号改用 n）" loading="lazy" /></button></div>
  <figcaption>图 5.4　沿图从左到右看：紫色选块与第 n−2 层的 MoE 重叠，绿色读盘与第 n−1 层计算重叠，读完以后第 n 层的 Attention 才能继续。图示只表示先后和重叠；下面算例的微秒数不是论文测量值。改自 <a href="https://arxiv.org/html/2612.09588v1#S5.F8">MFlashKV 技术报告：执行时间线</a></figcaption>
</figure>
</div>

令 W 为前面两段模型计算给出的时间窗口，S 为选块与缓存规划时间，F 为从提交 SSD 读请求到整批缺块回填 HBM 的时间。在计算主路不因并发而变慢、选块和读取串行的简化模型下，额外等待就是两段耗时超出 W 的部分：

$$
W=T^{\mathrm{MoE}}_{n-2}+T^{\mathrm{layer}}_{n-1},\qquad T_{\mathrm{wait}}=\max(0,S+F-W)
$$

用一个简化算例看这两条路径。假设前面的 MoE 和下一层分别耗时 30 和 70 微秒，目标 Attention 原定在第 100 微秒开始，读盘和回填固定用 65 微秒。

| 路径 | 开始 | 切换 | 完成 | 目标 Attention |
| --- | ---: | ---: | ---: | ---: |
| 模型计算：MoE → 下一层 | 0 µs | 30 µs | 100 µs | 最早 100 µs |
| 选块较慢：选块 → SSD 读取与回填 | 0 µs | 45 µs | 110 µs | 110 µs，多等 10 µs |
| 选块缩短：选块 → SSD 读取与回填 | 0 µs | 30 µs | 95 µs | 100 µs，不用等 |

SSD 的读取速度没有变。把选块和规划从 45 微秒缩到 30 微秒，读请求就能早 15 微秒发出，原来超出的 10 微秒也就藏进了模型计算。MFlashKV 用 Softmax Pool 和 FP4 压缩索引，减少索引扫描开销。这里的时间是算例，线上仍要量最晚一批缺块的到达时间和 TPOT。

## 6 RL 后训练：等轨迹、挪资源，还是让训练先跑？

### 6.1 长尾与异步

Rollout 是用策略生成训练轨迹。Agent 轨迹的时间可能花在模型生成，也可能花在工具、环境或奖励计算。同步更新若必须等全批轨迹完成，就由最慢的一条决定何时能开始。

对同一时刻开始的一批轨迹，第 i 条完成所需时间为 Tᵢ；要凑齐这批再更新时，决定等待的是最大值，不是均值：

$$
T_{\mathrm{batch}}=\max_i T_i
$$

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 640px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：TailRoll：请求时延长尾与同步 rollout 的 GPU 空等"><img width="740" height="634" src="../public/images/figures/ai-infra-performance-modeling/tailroll.png" alt="TailRoll：请求时延长尾与同步 rollout 的 GPU 空等" loading="lazy" /></button></div>
  <figcaption>图 6.1　上图中位数约 5 秒、P99 约 86 秒；下图是一轮同步 rollout，最快完成的引擎闲下来后，整轮仍要等最后一个请求到约 94 秒。这两个图分别是分布和单轮轨迹，不是异步前后的加速对比。<a href="https://arxiv.org/html/2611.22206v1">TailRoll 论文</a></figcaption>
</figure>
</div>

8 条轨迹中，若 7 条在 20 秒完成、1 条要 60 秒，平均是 25 秒，整批仍要等 60 秒。长尾如果在等工具，单给生成加卡并不能省掉这 40 秒。异步运行能让训练更早开始，但训练消费的轨迹可能来自较旧策略；要结合批次完成速度、版本差分布和训练质量，决定允许多少轨迹在队列里等待。

### 6.2 Forge V2：预测出来的时间要能改变决策

AFlow 根据会话状态预测工具还要跑多久、会返回多少 token。Forge 调度器结合 Prefill 与 Decode 的实测处理能力，只在预计收益超过切换成本、且达到设定阈值时才提前调整配比。切换的是 **rollout 内的 Prefill 和 Decode**，不是把 rollout 卡交给训练。

假设工具返回后有一波同等长度的请求同时就绪。每张 Prefill 卡 1 秒处理一个请求，每张 Decode 卡 0.5 秒处理一个。现有 4 张 P、12 张 D；可改到 8 张 P、8 张 D，但切换期间假设整池停 8 秒。两个方案的 Decode 都能接住每一波 Prefill，最后一波再花 0.5 秒收尾。

- **96 个请求**：不切需要 24 波 Prefill，加收尾共 24.5 秒；切换后是 12 波，加 8 秒切换与 0.5 秒收尾，共 20.5 秒，省 4 秒。

- **32 个请求**：不切只要 8.5 秒；切换后要 12.5 秒，反而慢 4 秒。

在这个算例里，切换后要省下超过 8 波 Prefill 才值得。正好省 8 波时两边一样快；实际成本模型还会设净收益阈值，避免预测一有波动就反复切换。真实系统还要看请求分批返回、内容长度误差、切换期间哪些卡仍可服务，以及 Decode 会不会变成新瓶颈。上面的时间和请求量是算例，不是 Forge 的实测或固定阈值。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 820px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：MiniMax Forge V2 图 2：预测式 Rollout 调度"><img width="5875" height="2233" src="../public/images/figures/ai-infra-performance-modeling/forge-v2.webp" alt="MiniMax Forge V2 图 2：预测式 Rollout 调度" loading="lazy" /></button></div>
  <figcaption>图 6.2　右上角的负载曲线区分两种情况：短尖峰由队列吸收，持续的 Prefill 负载上升才值得考虑提前切卡。右下角是另一项决策：在低延迟池的并发预算内，结合预计剩余工作量和对训练窗口的阻塞程度选轨迹；并不是谁剩的 token 多就一定先加速谁。<a href="https://www.minimax.cn/blog/forge-v2">MiniMax Forge V2</a></figcaption>
</figure>
</div>

## 7 容错：Checkpoint 多久存一次？

设同步写一次 Checkpoint 占用 C 秒，系统平均每 M 秒发生一次中断，且中断在间隔内近似均匀。保存间隔为 τ 时，单位时间大约损失 C ÷ τ 的写入开销，再加 τ ÷ (2M) 的预期重算开销。平衡两项得到一阶近似：

$$
\tau \approx \sqrt{2CM}
$$

例如保存阻塞 120 秒、系统平均 24 小时中断一次，估计间隔约 76 分钟。异步写入、有争用或故障成簇时，需用实际停顿、持久化窗口和故障数据重估，不能把这个间隔当成固定配置。 [Young/Daly Checkpoint 模型](https://doi.org/10.1016/j.future.2004.11.016)

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 530px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：Checkpoint 写入开销和故障重算的折中"><img width="828" height="635" src="../public/images/figures/ai-infra-performance-modeling/checkpoint.jpg" alt="Checkpoint 写入开销和故障重算的折中" loading="lazy" /></button></div>
  <figcaption>图 7.1　往左是检查点太频繁，时间花在写盘；往右是间隔太长，故障后要重算更多。最低点解释了为什么存在折中间隔，不对应上面算出来的 76 分钟。<a href="https://www.ittc.ku.edu/~sun/publications/fgcs24.pdf#page=2">Checkpoint 策略综述</a></figcaption>
</figure>
</div>
