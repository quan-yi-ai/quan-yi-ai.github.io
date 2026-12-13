---
title: "EPLB：MoE 推理怎样把热门专家的负载摊到多张卡？"
description: "从两卡例子出发，区分 Router 选专家、前向选副本与周期重排，再对照 vLLM、SGLang 的实现。"
tags: [inference]
sidebar: false
aside: right
outline: [2, 2]
pageClass: asb-reading
editLink: false
lastUpdated: false
---

<div class="asb-story-header">
  <div class="asb-story-breadcrumb"><a href="./index.md">← 返回文章列表</a></div>
  <h1 id="eplb-expert-parallel-load-balancing" tabindex="-1">EPLB：MoE 推理怎样把热门专家的负载摊到多张卡？</h1>
</div>

两张 GPU 各有两个专家槽位，最忙那张卡却要处理 90 个 token，另一张只有 10 个。只把热门专家挪过去，还是有一张卡要单独消化 80 个 token。**EPLB（Expert Parallelism Load Balancer，专家并行负载均衡）** 重排专家权重，必要时为热门专家放多个副本，再把路由流量分给副本；它不需要重新训练 Router，也不把一个 token 改派给权重不同的逻辑专家。

## 1. 两张卡：为什么复制的是 A？

从最简单的 Top-1 路由开始，暂不计共享专家和通信。这一轮的 100 个 token 中，80 个选了 A，10 个选了 B，10 个选了 C。GPU 0 放 A 和 B；GPU 1 放 C，还有一个空位。只看专家需要处理的 token 数，两张卡就是 90 对 10。

在 GPU 1 放一份 **A 的相同权重**，再让原本路由到 A 的 token 分别去两个副本。假设恰好各分 40 个，两张卡就都处理 50 个 token。模型里还是只有三个逻辑专家；新增的是一个物理副本和它占据的权重槽位。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 700px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：EPLB 算例的负载条形图：原来两卡分别处理 90 与 10 个 token；复制 A 的权重并均分后，两卡分别处理 50 个"><img width="700" height="320" src="../public/diagrams/eplb-gpu-token-load-before-after.svg" alt="EPLB 算例的负载条形图：原来两卡分别处理 90 与 10 个 token；复制 A 的权重并均分后，两卡分别处理 50 个" loading="lazy" /></button></div>
  <figcaption><div align="center">图 1：条长表示各 GPU 处理的 token 数。复制的是 A 的权重，原来的 80 个 A token 分开执行；没有重复计算。</div></figcaption>
</figure>
</div>

50 对 50 是均分的算例，不是实测，也不是静态放置能保证的结果。如果该步 A 按 50 对 30 分，两张卡的实际负载就是 60 对 40。

## 2. 先算放置，再让前向消费这份映射

[DeepSeek 开源的 EPLB](https://github.com/deepseek-ai/EPLB)是一个**放置算法**。它吃进去的是每个逻辑专家的预计负载和可用的物理槽位，给出每个专家的副本数和位置。一个直观的理解是：如果某专家预计有 80 个 token，有两份副本，规划时可先按每份预计 40 个来算。DeepSeek 的实现反复给「预计负载 ÷ 当前副本数」最大的专家增加副本，再把副本按负载分配到设备。专家组数能被节点数整除时，这份实现先放置专家组，再在节点内复制和分配到 GPU；不能均分时走全局放置。这是在规划权重去哪里，不是在每步查哪张卡最闲。

DeepSeek 的官方算例里，每层有 12 个逻辑专家，加 4 个副本槽位。以第一层为例，图中专家 5 同时出现在 Node 0 的 GPU 0 和 GPU 1 上：两个槽位各自装着一份相同的专家权重，但各自处理分到的 token。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure asb-figure--source" style="--asb-figure-width: 760px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：DeepSeek EPLB 专家副本放置原图"><img width="1534" height="234" src="../public/images/figures/moe-original/deepseek-eplb-example.png" alt="DeepSeek EPLB 分层放置：两台机器各有四张 GPU，每张 GPU 有两个专家槽位，重复的编号表示同一逻辑专家的副本" loading="lazy" /></button></div>
  <figcaption><div align="center">图 2：每行是一层 MoE；左右各是一个节点，每个蓝色竖栏是一张 GPU。重复编号表示副本。<a href="https://github.com/deepseek-ai/EPLB#interface-and-example">DeepSeek EPLB 原图</a></div></figcaption>
</figure>
</div>

规划完成后，框架要维护两套信息：**逻辑专家对应哪些物理槽位**，以及**各槽位实际装的是谁的权重**。前向过程可以这样读：

1. **Router 选逻辑专家。** 这个 token 还是选 A，通常也沿用 Router 给 A 的组合权重。
2. **本次前向查当前映射。** 在 A 可用的副本里选一个，把逻辑专家 ID 换成执行要用的物理 ID。具体位置可能在 Router 输出之后，也可能和选专家的算子写在一起。
3. **Dispatch 和专家 GEMM 执行。** 按物理位置发送 token、计算专家输出，再按组合权重聚合。一个选中的逻辑专家只需执行一个副本。

因此，**前向里确实有 EPLB 相关操作，但它是在用放置结果，不是在每次调用 MoE 算子前重新做全局放置**。需要调整时，应把已准备好的权重与新映射配套切换；只改表、不搬权重，token 就有可能被送去算另一个专家。

除复制热门专家，**重新摆放已有专家**也能化解热点。下图给出 NVIDIA TensorRT-LLM Wide-EP 的一个例子：把 GPU 2 的较热专家与 GPU 3 的较冷专家互换。它展示的是迁移权重，不是前面 A 专家的复制算例。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure asb-figure--source" style="--asb-figure-width: 680px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：NVIDIA Wide-EP 原图：EPLB 在三张 GPU 间重排不同热度的专家，缓解最忙卡的负载"><img width="1280" height="720" src="../public/images/figures/moe-original/nvidia-wide-ep-figure-4.gif" alt="NVIDIA Wide-EP 原图：EPLB 在三张 GPU 间重排不同热度的专家，缓解最忙卡的负载" loading="lazy" /></button></div>
  <figcaption><div align="center">图 3：GPU 2 的 C 槽和 GPU 3 的 E 槽交换所装的专家，槽位总数不变。<a href="https://developer.nvidia.com/blog/scaling-large-moe-models-with-wide-expert-parallelism-on-nvl72-rack-scale-systems/">NVIDIA Wide-EP 动图</a></div></figcaption>
</figure>
</div>

## 3. 推理框架在什么时候做这些事？

框架要把放置算法接入三处：模型加载、MoE 前向、重平衡检查。下面以所引源码版本的常见路径为例；后端不同，映射和统计可以处在不同的调用点。两边都通过 `--enable-eplb` 启用此功能，前提是模型、后端及 EP 配置支持。

### vLLM：前向使用映射，按引擎 step 判断何时重排

启用 EP 并打开 EPLB 后，GPU Model Runner 注册模型，EPLB 状态先建立初始专家表，并为负载计数和重排准备缓冲。以所引版本的常规启动路径为例，先给每个逻辑专家一个物理槽，再把额外槽位按逻辑专家编号轮流填入。模型加载权重时，按照初始布局给各 rank 装入相应专家的权重。**这一步有初始布局，但不代表已经知道哪个专家在线上更热。**

在普通 BaseRouter 路径，Router 照常计算逻辑 Top-K 专家及权重，然后用当前专家表把逻辑 ID 映射到物理槽。参考 Triton 实现是在该专家的副本里按 token 行号做哈希选择，并在允许记录的窗口里统计实际命中的槽位，不是每次都去查「哪张 GPU 现在最空」。

引擎的 EPLB step 会维护统计窗口，并在重平衡周期到达时，把物理槽的计数归回逻辑专家，再跨 rank 汇总，用来计算下一版放置。同步路径搬完权重再更新映射；支持的异步路径可以分层准备权重，等 EP 组内参与 rank 都就绪后，才把这一层的权重与映射一起切换。这里的间隔按**引擎 step**计，不是每多少个 token 调一次重排。

### SGLang：支持带初始布局启动，再用服务期间的统计调整

非草稿模型的 ModelRunner 初始化时会准备专家位置元数据和统计记录器，启用 EPLB 时还会创建 EPLBManager。初始布局可以用默认分布，也可以导入已知的物理到逻辑映射；如果提供过去统计的专家负载，还可以在启动时据此计算一版布局。这不是说每次冷启动都得先跑一轮线上 profiling。

在普通 Top-K 路径里，Router 输出逻辑 ID 后，分发前按当前层的位置元数据转换物理 ID，并记录专家统计。在线 EPLBManager 在符合条件的前向结束后推进计数；到重平衡间隔才读累计分布；例如记录出的负载均衡度已经高于阈值时，可以跳过这次重排。若要调整，更新的是专家权重以及对应的位置表，不只是改一张映射表。层比较多时，更新也可以分成几批。它不是每来一个请求就全模型重排一次。

SGLang 的 MegaGate 路径也可以把副本映射合进路由内核，输出物理 ID 与组合权重；仍然使用已有的布局。

## 4. 怎么判断有没有赚到？

回到两张卡：原来最忙的卡处理 90 个 token，样例里的新布局让它变成 50 个，整层仍要执行 100 次 token–专家计算；减少的是**最忙卡的工作量**，不是全层计算量。是否能缩短这一步，还要看最忙卡原本是不是关键路径，以及副本带来的额外权重占用、重排搬运和 Dispatch 路线变化。

做对照时，固定模型、卡数、请求组成和并发设置。先看**每卡的 token 分布和最忙卡的耗时**，再看 **Dispatch／Combine 的通信时间、端到端吞吐和尾延迟**，同时记下副本吃掉了多少显存、重排窗口有没有出现延迟尖峰。仅凭专家计数变均匀，还不能下结论说服务更快。

## 参考资料

- [vLLM EPLB 配置](https://docs.vllm.ai/en/stable/serving/expert_parallel_deployment/)；源码：[初始放置与状态](https://github.com/vllm-project/vllm/blob/f78f6b8ce773430e1be5a82b33471e3aadbc1f4f/vllm/distributed/eplb/eplb_state.py#L445-L462) · [Router 物理映射与统计](https://github.com/vllm-project/vllm/blob/f78f6b8ce773430e1be5a82b33471e3aadbc1f4f/vllm/model_executor/layers/fused_moe/eplb_triton.py#L20-L46) · [重平衡 step](https://github.com/vllm-project/vllm/blob/f78f6b8ce773430e1be5a82b33471e3aadbc1f4f/vllm/distributed/eplb/eplb_state.py#L794-L846)
- [SGLang Expert Parallelism](https://docs.sglang.io/docs/advanced_features/expert_parallelism)
- SGLang 源码：[ModelRunner 初始化](https://github.com/sgl-project/sglang/blob/05a02ef3703c7460afa681dc27940adbc757ab65/python/sglang/srt/model_executor/model_runner.py#L879-L923) · [Top-K 输出处理](https://github.com/sgl-project/sglang/blob/05a02ef3703c7460afa681dc27940adbc757ab65/python/sglang/srt/layers/moe/topk.py#L2711-L2748) · [EPLBManager 重平衡](https://github.com/sgl-project/sglang/blob/05a02ef3703c7460afa681dc27940adbc757ab65/python/sglang/srt/eplb/eplb_manager.py#L94-L179) · [MegaGate 融合路径](https://github.com/sgl-project/sglang/blob/05a02ef3703c7460afa681dc27940adbc757ab65/python/sglang/srt/layers/moe/mega_gate.py#L175-L234)
