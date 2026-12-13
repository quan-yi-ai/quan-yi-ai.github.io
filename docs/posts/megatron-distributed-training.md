---
title: Megatron 模型接入与分布式训练
description: 以 Qwen3-32B 的两机 16 卡配置为例，说明模型权重怎么接入、各 rank 如何分工，以及 Megatron 怎样走完一次训练更新。
sidebar: false
aside: right
outline: [2, 3]
pageClass: asb-reading
editLink: false
lastUpdated: false
tags: [training]
---

<div class="asb-story-header">
  <div class="asb-story-breadcrumb"><a href="./index.md">← 返回文章列表</a></div>
  <h1 id="megatron-distributed-training" tabindex="-1">Megatron 模型接入与分布式训练</h1>
</div>

两台机器各有 8 张卡，怎么合起来训一份 Qwen3-32B？第一台存第 0–31 层，第二台存第 32–63 层，同机的 8 张卡再分每层的权重。例如第二台的一张卡只拿第 40 层 QKV 权重的一片，算对应的输出分片。前向越过第 31 层时，机器间交接的是激活；反向交回的是激活梯度，不会临时把下一层权重搬过去。

下面先看这片 QKV 怎么从 Hugging Face Checkpoint 装到卡上，再跟一个微批走前向、反向和参数更新。训练入口以 Megatron Bridge v0.7.0 为例。

## 1. 模型接入：从 Hugging Face 到各个 rank

接入已有的 Hugging Face（HF）模型时，Megatron Bridge 先把模型结构翻译成 Megatron 能用的配置。Megatron Core 再按选定的并行布局，为每个 rank 建立本地模块（本例每个 rank 对应一张 GPU）。如果要沿用 HF 的预训练权重，Bridge 还会把 Checkpoint 中的权重转换并加载到各 rank 的分片中。只读取模型配置不会加载权重。

<div id="meg-table-0"><table align="center" style="max-width:572px;margin-inline:auto;table-layout:fixed;overflow-wrap:anywhere" class="table table-sm meg-table" aria-label="Megatron 组件与职责"><colgroup><col style="width:34%"><col></colgroup><thead><tr><th class="text-center" scope="col">组件</th><th scope="col">主要职责</th></tr></thead><tbody><tr><th class="text-center" scope="row">Megatron Core</th><td>提供模型组件、并行进程组、通信和调度。</td></tr><tr><th class="text-center" scope="row">Megatron Bridge</th><td>提供训练配方，转换 HF 配置和权重。</td></tr><tr><th class="text-center" scope="row">Megatron-LM</th><td>提供基于 Core 的参考训练脚本和循环。</td></tr></tbody></table></div>

Bridge 配方和 Megatron-LM 脚本都可以作为训练入口，两者不用串起来。

Transformer Engine 是 Core 可调用的算子库；NeMo AutoModel 则是另一条以 Hugging Face 接口为主的分布式训练路线。接入 Megatron 模型不需要先经过 AutoModel。

### Qwen3-32B 的一层 QKV 怎么加载

1. **区分架构与并行配置。** [Qwen3-32B 的模型配置](https://huggingface.co/Qwen/Qwen3-32B/blob/main/config.json)有 64 层、隐藏宽度 5120、64 个 Q 头和 8 个 KV 头，头维为 128。把每层分给 8 张卡做张量并行（TP=8）、把全模型切成两个流水阶段（PP=2），则是这次训练选择的布局。

2. **确定这层在哪些卡上。** 从 0 开始给层编号，64 层前后各分 32 层，编号为 40 的层落在第二个流水阶段。这一阶段的 8 张卡各自建立该层的本地权重分片。

3. **把权重填进各卡分片。** Hugging Face 分开存 `q_proj`、`k_proj` 和 `v_proj`，Core 在这个例子中用一份融合的 QKV 权重。Bridge 按分组查询注意力（GQA）重排成 `Q 组 0、K₀、V₀，Q 组 1、K₁、V₁，…`：每卡分到 8 个 Q 头、1 个 K 头和 1 个 V 头，共 10 个头，因此权重分片是 `10 × 128 = 1280` 行、`5120` 列。不能先把三份权重直接拼在一起再均分，否则 Q 和对应的 KV 头不一定落在同一张卡。

### 接入新模型时改哪里

- **同一家族，只换规模或 Checkpoint：** 通常只需换模型配置、选训练配方和并行布局。

- **计算结构能复用，权重布局不同：** 在 Bridge 补配置和权重映射，例如合并 Q/K/V，或合并门控 MLP 的 gate/up 权重。

- **引入新计算或跨卡依赖：** 在 Core 或自定义模型模块中实现计算、反向和分片通信，再在 Bridge 接好权重。

- **只替换更快的算子：** 若数学语义、权重布局和分片不变，通常只改 Core 的计算后端，不改 Bridge 映射。

接完先用相同输入对比 Hugging Face 和 Core 的输出，再验证目标并行配置下的前向、反向及 Checkpoint 保存与恢复。导入 Hugging Face 权重只初始化模型；恢复训练还要处理优化器、迭代计数和随机状态。

## 2. Megatron 的并行方式

把开头的分工写成配置：每层矩阵由同一台机器的 8 张卡分担，TP=8；两台机器各跑一段，PP=2。两段加起来才是一份模型，所以 DP=1；这份配方也没有启用跨组切上下文的 CP（CP=1），也没有启用 TP 组内的 SP。图 1 的三栏是独立示意；本例只组合了其中的 TP 和 PP，不存在第二份数据并行副本。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 820px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="查看完整原图：TP、PP、DP 的切分与通信"><picture data-full-figure><source media="(max-width: 640px)" srcset="../public/diagrams/mobile/megatron-parallel-types.svg" width="360" height="340" /><img width="1560" height="733" src="../public/diagrams/meg-megatron-tp-pp-dp-v5.svg" alt="TP、PP、DP 分别在切什么" loading="lazy" /></picture></button></div>
  <figcaption><div align="center">图 1：TP、PP、DP 的切分对象和跨卡通信。</div></figcaption>
</figure>
</div>

**TP：切 K 要相加。** 写成 `Y[M,N] = X[M,K] × W[K,N]`，每卡持有沿 K 轴切出的 `W` 分片和对应的 `X` 分片。八张卡对 `Y` 的同一批位置算出部分和，因此要逐元素相加。若每卡都要完整 `Y`，就用 AllReduce；如果下游只要各卡自己的 token 分片，可用 ReduceScatter 边求和边分发。

**切 N 要拼接。** 各卡持有不同的输出列，每卡计算时都要拿到完整 `X`。若 `X` 只在一张卡上，先广播；若上游已复制，就不必再广播；若上游已通过序列并行（SP）把 token 分到组内各卡，则先沿 token 维 AllGather。各卡所得的 `Y` 列互不重叠，无需相加：只有下游要完整 `Y`，才沿 N 做 AllGather。PyTorch 通常把线性层权重存成 `[N,K]`，判断切法要看哪条轴是收缩维，别只看图上横切还是竖切。

**PP：微批怎么让两个阶段同时干活？** 微批从 batch 里切，不切模型层或单条样本。比如一个副本这一步处理 8 条样本，每 2 条一组，就有 `m0` 到 `m3` 四个微批。`F0`、`B0` 分别是 `m0` 的前向和反向。第 1 格只有 Stage 0 在算 `F0`；第 2 格 Stage 1 接着算 `F0`，Stage 0 同时开始算 `F1`。到第 4 格，Stage 0 收到 `m0` 的梯度开始 `B0`，Stage 1 同时算 `F1`。

每个阶段有 8 拍计算和 2 拍空闲。空泡相对有效计算是 25%，占流水线总时间则是 20%；图 7 展开了同一次迭代的完整时间线。

**DP：对齐同一参数的梯度。** 只启用普通 DP 时，每张卡各有一份完整模型，处理不同样本。它们对同一参数算出的梯度可能不同，因此用 AllReduce 按梯度桶（bucket）聚合，再各自更新参数，让副本保持一致。

本文的 16 卡配置只有一份由 TP 和 PP 切开的模型，DP=1，不做跨副本梯度同步。保持 TP、PP、CP 不变扩到 32 卡时，才有两份 16 卡副本；此时只在两份副本中持有同一参数分片的卡之间同步。若启用 Megatron 的分布式优化器，则可用 ReduceScatter 把归约后的梯度分给负责更新的卡，再通过 AllGather 让更新后的参数可用。

### 长序列和 MoE：上下文并行与专家并行

同一层内还有两种分法：如果长序列的激活放不下，可以把一条样本的 token 分到不同卡；如果 MoE 的专家太多，可以把不同专家分到不同卡。前者是 CP，后者是 EP。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 820px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：上下文并行与专家并行"><img width="1560" height="655" src="../public/diagrams/meg-megatron-cp-ep.svg" alt="上下文并行与专家并行" loading="lazy" /></button></div>
  <figcaption><div align="center">图 2：CP 在 Attention 中交换 K/V；EP 按路由派发 token，再回传专家结果。</div></figcaption>
</figure>
</div>

**左栏 · CP：每张卡持有的不是一条完整序列。** 一条 128K token 的样本在 CP=4 时，每张卡负责 32K token，保存这部分 token 的激活和本地 K/V。逐 token 的线性层和归一化可以在本地计算；Attention 不行，因为本卡的 Q 也可能需要别卡的 K/V。因果 Attention 只看允许访问的位置，不会因为跨卡就看到未来 token。图中用连续段画出分片大小；实际可以把序列前后段交错分配，以平衡因果 Attention 的计算量。

**CP 决定每张卡负责哪些 token；Attention 的通信方式可以另外选。** 蓝色环路画的是 Megatron 的 `p2p` 路径：K/V 块沿环传递，各卡用本地 Q 边收边算，用 Online Softmax 合并各块的贡献。这与 Ring Attention 的思路相近，不必先把整段 K/V 拼齐。`all_gather` 则是先收齐 K/V 再算。哪种更合适取决于序列长度、显存和互联。两机 16 卡的 Qwen3-32B 示例使用 4K 序列，CP=1。

**右栏 · EP：蓝箭头发 token，橙箭头送回结果。** 图中 8 个专家分在 4 张卡上。路由器在各卡本地决定 token 要去哪里；如果 GPU 0 上的一个 token 选中 GPU 2 的 E5，就把该 token 的隐藏向量发给 GPU 2。E5 算完后，结果发回 GPU 0，恢复原 token 顺序；如果一个 token 选了多个专家，就按路由权重合并各专家输出。

图里用的是 All-to-All dispatcher：前向的 dispatch 和 combine 各做一次 All-to-All，反向也有对应的数据交换。专家放得均匀，不代表 token 会分得均匀；如果许多 token 同时选 E5，GPU 2 就可能成为这一层的瓶颈。前面的 Qwen3-32B 是稠密模型，没有专家路由，因此不用 EP。

图里讨论的是 Megatron 怎么组织训练卡。若换成长上下文解码，还可以让 K/V 留在原卡，让各卡为同一个 Q 算局部结果，再沿树合并 Softmax 的统计量。这是 Tree Attention 解决的问题，不是 Megatron 训练的 `cp_comm_type` 选项。与这里沿环传 K/V 的做法有何区别，见[分布式 Attention 与跨设备归一化](./transformer-parallel-attention.md#六-分布式-attention-与跨设备归一化)。

### SP 和 CP：8 个 token 在一层里怎么走

两者都从激活的序列维切分，但切完之后不一样。SP 只让 TP 组内的一部分激活免于重复存放；CP 则让不同 TP 组在整层中分头处理不同 token。代码任务读入长文件、多模态模型把大量视觉 token 送入 Transformer 时，增加的是单条样本的序列长度，这正是 CP 要分摊的维度。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 820px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：SP 与 CP 的逐卡对照"><img width="1560" height="815" src="../public/diagrams/meg-megatron-sp-cp.svg" alt="SP 与 CP 的逐卡对照" loading="lazy" /></button></div>
  <figcaption><div align="center">图 3：同一层在 TP=2、TP=2 加 SP、TP=2 × CP=2 三种配置下的激活与权重布局。W₀ 和 W₁ 代表同一个投影的两份 TP 权重分片。</div></figcaption>
</figure>
</div>

**第一行 · 只有 TP。** G0 和 G1 各有一份完整的 token 1–8 激活，以及不同的权重分片。进入投影时 X 已经齐了，不需要先收集。到行并行投影的出口，两张卡对同一组输出算出部分和，由 AllReduce 求和，让两张卡都拿到完整结果。

**第二行 · TP 加 SP。** 卡数和权重切法都没变，但 LayerNorm、Dropout 等逐 token 操作用的激活不必再复制：G0 留 token 1–4，G1 留 5–8。列并行投影前沿 token 维 AllGather，让两张卡都能对 token 1–8 计算各自的权重分片；到行并行出口用 ReduceScatter 求和，再按 token 分回两张卡。被切开的那部分激活每卡约为原来的 1/TP，不是整个模型或整层都减半。对相同张量和同一 TP 组，一次 Ring AllReduce 的理论传输量与一对匹配的 ReduceScatter、AllGather 相当；实际耗时和重叠不一定一样。

**第三行 · TP 加 CP，不开 SP。** G0/G1 是一套 TP 组，合算 token 1–4；G2/G3 是另一套，合算 token 5–8。两组都要有 W₀ 和 W₁，因此 G0/G2 的权重分片相同，G1/G3 的也相同。QKV 投影和 MLP 不用把两个序列片段先拼回去，各自算本组 token；原有的 TP 通信留在组内。只有算 Attention 时，才由 G0↔G2、G1↔G3 这两对对应的 rank 交换所需 K/V。反向也要处理从其他 CP 分片传来的 K/V 梯度，不能只交换权重梯度。同一参数在不同序列片段上产生的梯度还要归约。

SP 可以和 CP 同时开启。那时 SP 的 AllGather 只在各自的 TP 组内收齐本组负责的 token，不会把另一组的 token 也拼回来。

### 五种并行策略怎么共用同一批卡

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 820px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：Megatron 五种并行策略与卡数"><img width="1400" height="630" src="../public/diagrams/meg-megatron-parallel-groups.svg" alt="Megatron 五种并行策略与卡数" loading="lazy" /></button></div>
  <figcaption><div align="center">图 4：Qwen3-32B 两机 16 卡的并行布局。五行分别描述同一批 GPU 的分工，不代表五组额外的卡。AG 是 AllGather，RS 是 ReduceScatter。</div></figcaption>
</figure>
</div>

**同一批卡，两套分组。** 在这里讨论的常规布局中，Attention 等非专家计算按 `TP × PP × DP × CP` 分组；MoE 的专家计算按 `ETP × EP × PP × EDP` 重新分组。ETP 切单个专家内的权重，EP 分布不同专家，EDP 复制同一专家分片。两式描述的是同一总卡数，不能在第一式末尾再乘 EP。`tp-cp-ep-dp-pp` 是 rank 编排顺序，不是总卡数公式。SP 复用 TP 组，也不新增卡。

**固定卡数时，要在权重和激活之间取舍。** 原配置 `8 × 2 × 1 × 1 = 16`。只把 CP 从 1 调到 2，其他并行度不变，就要 32 卡；4,096 个 token 分到两个 CP rank，每个负责 2,048 个。若仍用 16 卡，一个布局是 `TP4 × PP2 × DP1 × CP2`：每阶段仍用同一节点的 8 张卡。按节点内编号，0–3 和 4–7 各成一个 TP4 组。两组持有相同的四份权重分片，各算 2,048 个不同的 token；0↔4、1↔5、2↔6、3↔7 是 CP 通信伙伴。与 TP8 相比，每卡这部分权重从 1/8 变成 1/4，但负责的 token 减半，Attention 还要交换所需的 K/V。TP 和 CP 是否跨节点看进程组的实际放置，不由并行方式的名字决定。

#### MoE Parallel Folding：两种 Attention 布局，同一个专家池

看一个独立的 16 卡 MoE 例子：PP=1，每层 8 个专家。Attention 侧 TP 固定为 2，剩下的卡可以给更多 DP 副本，也可以用 CP 分摊长序列。按 [Megatron Core 的 MoE Parallel Folding](https://docs.nvidia.com/megatron/moe) 到专家计算时，两种布局都可以按 `ETP2 × EP8 × EDP1 = 16` 重新分组。

<div id="meg-table-1"><table align="center" style="max-width:572px;margin-inline:auto;table-layout:fixed;overflow-wrap:anywhere" class="table table-sm meg-table" aria-label="两种 Attention 布局"><colgroup><col style="width:34%"><col></colgroup><thead><tr><th class="text-center" scope="col">Attention 侧布局</th><th scope="col">同样 16 张卡，怎么处理输入</th></tr></thead><tbody><tr><th class="text-center" scope="row">TP2 × CP1 × DP8</th><td>8 路输入，每路用 2 张卡。</td></tr><tr><th class="text-center" scope="row">TP2 × CP2 × DP4</th><td>4 路输入，每路用 4 张卡；两组 TP 各算一段。</td></tr></tbody></table></div>

以第二行为例，同一路输入的两组 TP rank 在 Attention 中交换必要的 K/V。到 MoE，路由器对 token 选专家，dispatcher 把 token 的隐藏向量送到相应专家，计算完再把结果送回 token 原来的位置。**CP 改的是序列归谁算，EP 改的是专家放在哪些卡上；SP 仍复用 TP 组处理部分激活，不另占卡。** 这些是同一批 rank 的两套逻辑分组，不是把 CP 变成 EP，也不意味着两种方案的通信量或吞吐相同。

### 流水线并行：按 PP rank 切层

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 820px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：PP 分层和相邻 stage 的通信"><img width="1400" height="520" src="../public/diagrams/meg-megatron-pp-layer-placement.svg" alt="PP 分层和相邻 stage 的通信" loading="lazy" /></button></div>
  <figcaption><div align="center">图 5：PP 决定一张卡有哪些层，TP 决定这张卡持有这些层的哪一片权重。</div></figcaption>
</figure>
</div>

这里的 `pp_rank` 是流水阶段编号，不是全局 GPU 编号。同一阶段的 8 个 rank 都构建同一段层，但各自持有不同的 TP 权重分片。用从 0 开始的编号，`pp_rank=0` 构建 `[0, 32)`，`pp_rank=1` 构建 `[32, 64)`。图里的除法只适用于均分；首尾阶段还分别承担 embedding 与输出头，实际布局可以按负载调整。

#### 相邻流水阶段之间怎么通信

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 820px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：PP 调度器的前向和反向收发"><img width="1400" height="592" src="../public/diagrams/meg-megatron-pp-schedule.svg" alt="PP 调度器的前向和反向收发" loading="lazy" /></button></div>
  <figcaption><div align="center">图 6：一个微批在两个流水阶段间的前向与反向依赖。左侧展示调度器的职责，不是 Megatron 的源码函数。</div></figcaption>
</figure>
</div>

首段用输入 token 计算 embedding，中间阶段接收上游的激活作为本段输入，末段用输出和标签计算 loss。反向时，每段计算本地参数的梯度，并把对输入激活的梯度传回上一段。模型执行本地计算；调度器安排相邻阶段之间的点对点收发，并决定多个微批的前后向如何交错。这里说的是 **PP 边界通信**，不包括层内的 TP 等通信。

PP 通常使用 NCCL 点对点收发，TP 则在层内频繁做集合通信。本例让高频 TP 留在节点内、把 PP 放在节点间。NCCL 是通信库，点对点是收发方式；跨节点底层可以走 InfiniBand／RoCE 的 RDMA，也可以走 TCP，取决于配置。跨节点不代表 PP 流量一定小：单条边界消息的大小由实际送出的激活或梯度的形状和 dtype 决定，还要看序列长度、微批大小与张量是否分片。

#### 1F1B：预热、稳态交替与排空

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 820px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：1F1B 逐拍调度与空泡比例"><img width="1400" height="604" src="../public/diagrams/meg-megatron-1f1b-warmup.svg" alt="1F1B 逐拍调度与空泡比例" loading="lazy" /></button></div>
  <figcaption><div align="center">图 7：两阶段、四微批的非交错 1F1B。F0 和 B0 对应同一个微批；图中的阶段色带标的是整体进度，不同 stage 不必同一拍进入稳态。</div></figcaption>
</figure>
</div>

**空泡在等什么？** 第 3 拍，stage 0 已做完 F0 和 F1，但 B0 的梯度要等 stage 1 完成这一拍才回来；所以 stage 0 到第 4 拍才能做 B0。第 9 拍同理，stage 0 在等最后一份梯度。第 10 拍完成 B3，流水线排空，随后做本轮参数更新。`m = GBS / (MBS × DP)`，其中 GBS 是一次更新的全局样本数，MBS 是每个数据并行副本每微批的样本数。固定 PP 时，增加 m 延长的是中间交替计算的部分，不是让开头先做完更多轮前向。

**25% 和 20% 都对，分母不同。** 理想、均衡的非交错流水线中，p 个阶段、m 个微批时，空泡除以有效计算是 `(p−1)/m`，空泡除以流水线总时间是 `(p−1)/(m+p−1)`。图中分别是 `2/8` 和 `2/10`。固定 m 时，多跑几个优化器步不会改变这个比例；真实训练中的通信、阶段负载不均和参数更新开销也不包含在图里的 10 拍中。

在相同阶段数和微批数的理想条件下，普通 1F1B 不比先做完所有前向的 GPipe 少空泡。区别是它更早开始反向，因此不用把所有微批的待反向激活都攒起来。图里的 stage 0 同时最多有 2 个已完成本阶段前向、还没做本阶段反向的微批，不用为全部 4 个微批同时保留这部分激活。

## 3. 训练流程

卡上的层和权重都定好了，接下来是谁送入第一批数据、谁等微批梯度都齐了才更新？图 8 从启动到训练循环画出这条调用链：Bridge 管配置与训练循环，Core 调度每个微批的前后向，评估和 Checkpoint 则按外层配置触发。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 820px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：Megatron Bridge 训练主链"><img width="1400" height="480" src="../public/diagrams/meg-bridge-training-main.svg" alt="Megatron Bridge 训练主链" loading="lazy" /></button></div>
  <figcaption><div align="center">图 8：从训练入口到参数更新。<code>setup()</code> 在训练循环之前执行；评估和保存按各自的间隔触发，不是每个微批都做。</div></figcaption>
</figure>
</div>

### 3.1 AutoBridge、ModelConfig 和 ConfigContainer

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 820px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：AutoBridge、ModelConfig 与 ConfigContainer"><img width="1400" height="422" src="../public/diagrams/meg-bridge-training-objects.svg" alt="AutoBridge、ModelConfig 与 ConfigContainer" loading="lazy" /></button></div>
  <figcaption><div align="center">图 9：AutoBridge 负责模型接入，ModelConfig 描述要建的模型，ConfigContainer 汇总整场训练的配置。</div></figcaption>
</figure>
</div>

在这个 Qwen3 配方里，`cfg.model` 是 `ModelConfig`，不是已经放在 GPU 上的模型。TP、PP、CP 等属于模型配置；DP 不能只看这一字段，要结合启动时的进程总数计算。两机共 16 个 rank，TP8 × PP2 × CP1 占满 16 卡，因此 DP=1。模型分片在初始化进程组后，才按实际 rank 建起来。

### 3.2 Recipe：模型选型与训练默认值

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 820px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：Qwen3-32B 预训练 Recipe"><img width="1400" height="480" src="../public/diagrams/meg-bridge-training-recipe.svg" alt="Qwen3-32B 预训练 Recipe" loading="lazy" /></button></div>
  <figcaption><div align="center">图 10：Qwen3-32B 预训练配方的骨架及默认值。伪代码只展示配置如何组装，不是启动脚本。</div></figcaption>
</figure>
</div>

[Bridge v0.7.0 的 Qwen3-32B 配方](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/04ce2b3efd6f2e387fc244e9f37afd0a1f7952fb/src/megatron/bridge/recipes/qwen/h100/qwen3.py#L513-L589)从通用模板出发，指定 Qwen3 的模型配置和 tokenizer，再覆盖并行度、序列长度、激活重算与 DDP 等设置。默认学习率先预热 500 步到 `3e-4`，再余弦衰减到 `3e-5`。SFT 使用另一套默认配置，例如打包的 SQuAD 数据和较低的学习率；从底座开始还是从断点续训，要看 Checkpoint 配置。

这个配方里 GBS=32、MBS=2，配上 DP=1，每次更新有 16 个微批。第二章的 4 个微批只是为了把 1F1B 的每一拍画清楚。配方默认用 mock 数据；指定 `--dataset` 会切换数据集配置，之后的 `KEY=VALUE` 仍可覆盖相应字段。

### 3.3 AutoBridge：翻译配置，不等于加载权重

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 820px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：AutoBridge 翻译 Qwen3-32B 模型配置"><img width="1400" height="530" src="../public/diagrams/meg-bridge-training-autobridge.svg" alt="AutoBridge 翻译 Qwen3-32B 模型配置" loading="lazy" /></button></div>
  <figcaption><div align="center">图 11：AutoBridge 根据 HF 架构选到 Qwen3Bridge，把通用字段和家族约定合成 <code>ModelConfig</code>；配方再指定并行方式。</div></figcaption>
</figure>
</div>

`get_model_config()` 只回答要建什么模型。比如 HF 的 8 个 KV 头映射为 8 个 query groups，显式的 `head_dim=128` 映射为 `kv_channels=128`，不会用 `5120 ÷ 64` 重新推算。RMSNorm 的 epsilon 来自 HF 配置，Q/K 归一化等架构约定则由 Qwen3Bridge 补齐。

**模型长什么样，与参数从哪里来，是两件事。** 用 HF 配置写配方，不代表已经拿到了 HF 权重。没有指定权重导入，也没有命中续训 Checkpoint 时，预训练可以从随机初始化开始；若要从已有权重起步，还需要明确走对应的加载路径。

### 3.4 Setup：建立模型、优化器和数据迭代器

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 820px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：Megatron Bridge setup 装配顺序"><img width="1400" height="572" src="../public/diagrams/meg-bridge-training-setup.svg" alt="Megatron Bridge setup 装配顺序" loading="lazy" /></button></div>
  <figcaption><div align="center">图 12：Bridge v0.7.0 的主要装配顺序。先准备 Checkpoint 管理器，不等于此时就加载了 Checkpoint。</div></figcaption>
</figure>
</div>

`run_recipe.py` 先应用数据集选择和命令行覆盖，再将最终的数据序列长度同步到模型，并调整 packing 相关配置。`finetune()` 检查权重来源后复用 `pretrain()` 的主体。`pretrain()` 更新运行时配置、建立 `GlobalState`，然后由 `setup()` 构建训练所需的对象。混合精度设置可能改写模型参数或 PP 通信的 dtype；排查两端收发类型时，应检查运行时的 `pipeline_dtype`，不能只看 Recipe 初值。

`setup()` 先建立进程组，然后按 rank 构建和包装本地模型，再根据实际参数建立优化器和学习率调度器。需要续训时，先恢复步数和已消费样本数等进度，再建立数据迭代器，使它从对应位置继续。按 epoch 配置的任务可能先构建数据集以推算训练步数；这和按恢复后的进度建立迭代器是两件事。

全参数路径通常先建模型和优化器，再按配置加载底座权重或训练状态。PEFT／LoRA 的底座加载和 adapter 注入走分布式包装前的钩子，让后续包装与优化器看到最终的参数集合。用配方驱动这条路径时，在配置里指定权重来源即可，不需要在训练脚本中再手动加载一次。

### 3.5 数据：从文本或 JSONL 到 batch

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 820px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：Megatron 预训练与 SFT 数据路径"><img width="1400" height="518" src="../public/diagrams/meg-bridge-training-data.svg" alt="Megatron 预训练与 SFT 数据路径" loading="lazy" /></button></div>
  <figcaption><div align="center">图 13：预训练与文本 SFT 的数据路径。GBS 是一次参数更新处理的数据条目数，条目是原样本还是打包后的序列，取决于对应的数据加载方式。</div></figcaption>
</figure>
</div>

**预训练。** 换成实际语料后，用 `preprocess_data.py` 把语料转为索引数据；数据路径指向 `.bin` 和 `.idx` 共用的前缀，而不是其中一个文件。`GPTDataset` 从 token 流中取固定长度窗口；窗口不必在文档边界结束。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 820px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：预训练跨文档切窗与因果注意力"><img width="1400" height="537" src="../public/diagrams/meg-bridge-pretrain-window.svg" alt="预训练跨文档切窗与因果注意力" loading="lazy" /></button></div>
  <figcaption><div align="center">图 13a：定长窗口可以包含文档 A 的尾部、文档结束标记（EOD）和文档 B 的头部。右侧橙色格子表示本窗口内跨 EOD 可见的位置，灰色表示未来位置。</div></figcaption>
</figure>
</div>

本例读取 4,097 个 token，前 4,096 个作为 `tokens`，后 4,096 个作为 `labels`。最后多读的那个 token 只提供最后一位的标签，不增加输入长度。图中画的是连续 token 流中的两个相邻窗口，不表示训练时 dataloader 会按这个顺序访问它们。

这里 `dataset.reset_attention_mask=False`、`dataset.reset_position_ids=False`：B 的 query 能看到同一窗口内更早的 A，位置编号也不会在 EOD 后归零；但它仍看不到未来位置。每个独立窗口的位置编号从 0 开始。若要在 EOD 处隔离同一窗口内的文档，可显式启用 `dataset.reset_attention_mask`；是否重置位置编号是另一项设置。

**文本 SFT。** `--dataset local-jsonl` 从 `dataset.dataset_root` 下读取 `training.jsonl`，还可提供 `validation.jsonl` 和 `test.jsonl`。默认把 `input` 和 `output` 作为提示与回答；多轮 `messages` 要显式选 chat 预处理。常见设置通过 `loss_mask` 只监督回答；这是损失范围，不等同于 attention 的可见范围。

**离线 packing 不等于预训练切窗。** 它把多条短样本装进同一条训练序列以减少 padding，结果先落盘，collate 时再提供 `cu_seqlens` 等边界信息，防止样本互相看到。示例 SFT 配方的 GBS=8 数的是打包序列，不能直接与通用 SFT 模板的 GBS=128 换算。切到 `local-jsonl` 后默认不打包；如要离线打包，需启用 `dataset.enable_offline_packing` 并确认打包长度和 `train.micro_batch_size=1`。比较时要看参与计算、参与监督的 token 数，不能只看 GBS。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 820px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：SFT Packing 装包与分块因果注意力"><img width="1400" height="580" src="../public/diagrams/meg-bridge-sft-packing.svg" alt="SFT Packing 装包与分块因果注意力" loading="lazy" /></button></div>
  <figcaption><div align="center">图 13b：SFT 把 5 条独立样本装进 2 个包。左侧条带按 token 长度画；右侧把包 2 缩成 12 格，只用于对照样本边界与注意力矩阵。</div></figcaption>
</figure>
</div>

**先装箱，再隔离。** 图中演示容量是 4,096，先按长度降序，再把每条样本放入第一个装得下的包。包 1 用了 3,800 个 token，包 2 用了 3,500 个。右图用 `[0, 4, 7, 10, 12]` 示意累计边界，最后一段是占位 padding，不是第四条真实样本。运行时通过 `cu_seqlens` 等元数据告诉 Attention 哪些 token 属于同一条样本；不需要真的构造图中的稠密矩阵。实际 Qwen3-32B SFT 配方的序列长度是 2,048，离线打包默认用 `first_fit_shuffle`，即先打乱再按 first-fit 放入，不按长度降序。

**不直接算 prompt 的 loss，不代表不计算 prompt。** 在只监督回答的设置里，`loss_mask` 让 prompt 和 padding 对应的目标不直接计入损失。回答仍能通过本样本的 Attention 读取 prompt，梯度也可以经过这条依赖回传。右图的斜线只表示 padding，不保证所有算子都跳过了它的计算。PP 或 CUDA Graph 能否使用取决于具体打包路径和运行配置，不是所有 packing 的共同限制。

### 3.6 训练步：累积多个微批的梯度后更新参数

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 820px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：Megatron train_step 的梯度累积与更新"><img width="1400" height="470" src="../public/diagrams/meg-bridge-training-step.svg" alt="Megatron train_step 的梯度累积与更新" loading="lazy" /></button></div>
  <figcaption><div align="center">图 14：<code>train_step()</code> 调用 Core 调度微批，再调用优化器。训练循环在外层决定何时记录、评估和保存。</div></figcaption>
</figure>
</div>

Bridge 清理梯度缓冲并准备数据，再调用 Core 的 `forward_backward_func`。调度器决定各 stage 何时计算、何时收发。对这个 GPT 任务，`forward_step` 取当前 stage 需要的 batch 字段、调用本地模型，返回模型输出与绑定了当前 `loss_mask` 的 loss 回调。末 stage 用回调计算任务 loss；跨 stage 发的是激活或激活梯度，不是 Python 函数。

一组微批前后向完成并做好必要的梯度同步后，才调用 `optimizer.step()`；更新成功才推进学习率调度器。以预训练配方的 GBS=32、MBS=2、DP=1 为例，本轮累积 16 个微批，不是更新 16 次。换用模型通常能复用这层训练循环；换任务或输入格式时，先核对 dataset 产出的字段与 `forward_step` 要读取的字段是否匹配。

### 3.7 Checkpoint：从底座初始化，还是从断点续训

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 820px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：Megatron Checkpoint 初始化、续训与保存"><img width="1400" height="570" src="../public/diagrams/meg-bridge-training-checkpoint.svg" alt="Megatron Checkpoint 初始化、续训与保存" loading="lazy" /></button></div>
  <figcaption><div align="center">图 15：Bridge v0.7.0 训练入口的 Checkpoint 参数映射。命令片段只展示权重来源和恢复选项，其他模型、数据和分布式参数沿用同一配方。</div></figcaption>
</figure>
</div>

**从底座开新任务。** 把 HF 底座目录传给 `--pretrained_checkpoint`，并用 `checkpoint.load=null` 清掉 Recipe 继承的续训路径。这样从底座装入模型权重，训练进度从 step 0 开始，不接着底座的优化器或随机数状态跑。反过来，如果预训练既没有底座来源，也没有可恢复的训练 Checkpoint，就按配方随机初始化。

**接着上次的运行续训。** 用 `--load_dir` 指向 Megatron 原生 Checkpoint 目录，而不是 HF 底座目录。[Bridge 的加载逻辑](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/04ce2b3efd6f2e387fc244e9f37afd0a1f7952fb/src/megatron/bridge/training/checkpointing.py#L2909-L2934)把 HF 目录限制在底座初始化。续训还要求原生 Checkpoint 已保存所需的优化器、调度进度和随机数状态，且加载开关没有禁用它们。若要沿用保存时的学习率计划，设置 `scheduler.use_checkpoint_opt_param_scheduler=true`。从 step 500 恢复、总目标为 1,000 步时，下一步是 501。复用命令时必须删掉原来的 `checkpoint.load=null`，因为`run_recipe.py` 先处理 `--load_dir`，再应用直接字段覆盖；后者会把续训路径清空。

**保存是单独配置的。** `--save_dir` 只改写入位置，`--save_interval` 控制周期；换了保存目录不代表加载目录跟着变。只用 mock 数据检查启动时，可以把 `checkpoint.load` 和 `checkpoint.save` 都设为 `null`，并且不指定底座，就不会按这两条常规路径续训或写出 Checkpoint。
