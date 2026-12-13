---
title: TransferQueue：RL 训推分离中的样本读写
description: 用一组 GRPO 样本说明 TransferQueue 怎样判断字段就绪、交付样本，以及 MooncakeStore 怎样跨节点取回数据。
sidebar: false
aside: right
outline: [2, 2]
pageClass: asb-reading
editLink: false
lastUpdated: false
tags: [training]
---

<div class="asb-story-header">
  <div class="asb-story-breadcrumb"><a href="./index.md">← 返回文章列表</a></div>
  <h1 id="transferqueue" tabindex="-1">TransferQueue：RL 训推分离中的样本读写</h1>
</div>

同一道题，Rollout（采样）生成了 A、B、C、D 四条回答。A 一写好，奖励进程就能先给它打分；但 D 的奖励还没到，Trainer（训练进程）就不能拿这四条做这一次 GRPO 更新。**TransferQueue 是强化学习后训练中的样本交接层：先查需要的字段齐不齐，再取实际数据。** 下文以 [v0.2.0](https://github.com/Ascend/TransferQueue/releases/tag/v0.2.0) 为准。

<div id="一、训推分离与-rl-数据管理需求" aria-hidden="true"></div>
<div id="一次-grpo-更新-同一道题的四条回答怎么走" aria-hidden="true"></div>
<div id="四、基于-dataflow-的异步任务编排" aria-hidden="true"></div>

<div id="策略版本与一步异步约束" aria-hidden="true"></div>
<div id="microbatch-采样与负载均衡" aria-hidden="true"></div>

## 一、为什么要按字段判断样本就绪？

这组样本不是一次写完的：采样进程先写回答，奖励进程读到哪条就可以先给哪条打分，再把分数写回同一条样本。奖励进程只要 A 的回答和评估输入就能开工；训练进程却要比较同题四条回答的表现，因此要等这一组所需的字段全齐。**同一条样本能不能读，要看读的人准备用它做什么。**

<div align="center" class="asb-figure-wrap asb-figure-wrap--compact">
<figure class="asb-figure asb-figure--cover" style="--asb-figure-width: 650px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="查看完整原图：四个样本的字段就绪和消费状态"><picture data-full-figure><source media="(max-width: 640px)" srcset="../public/diagrams/mobile/transferqueue-field-state.svg" width="360" height="287" /><img width="650" height="339" src="../public/diagrams/tq-sample-lifecycle.svg" alt="四个样本的字段就绪和消费状态矩阵" loading="lazy" /></picture></button></div>
  <figcaption><div align="center">按样本和字段组织的就绪状态示例（非运行时截图）</div></figcaption>
</figure>
</div>

这种交接方式让采样和打分可以重叠，不必等四条回答全部生成才开始评分。但哪些回答属于同一组、允许训练使用多旧的策略采样结果、何时同步新权重，仍由训练框架决定。TransferQueue 不替算法做这些决定。

<details>
<summary>展开：多组样本的原始工作流与异步时间线</summary>

<div align="center" class="asb-figure-wrap asb-figure-wrap--compact">
<figure class="asb-figure asb-figure--cover" style="--asb-figure-width: 720px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大图片：Rollout、Reward 和 Trainer 使用 TransferQueue 交接样本字段"><img width="720" height="458" src="../public/diagrams/tq-figure-1.svg" alt="Rollout、Reward 和 Trainer 使用 TransferQueue 交接样本字段" loading="lazy" /></button></div>
  <figcaption><div align="center">计算任务与数据系统解耦：生产者写入样本，消费者按字段就绪状态读取</div></figcaption>
</figure>
</div>

<div align="center" class="asb-figure-wrap asb-figure-wrap--compact">
<figure class="asb-figure" style="--asb-figure-width: 320px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：多 Rollout 和多 Update 的动态数据路由"><img width="320" height="279" src="../public/images/figures/transferqueue-01.png" alt="多 Rollout 和多 Update 的动态数据路由" loading="lazy" /></button></div>
  <figcaption><div align="center">TransferQueue 在生产端与消费端之间动态重组数据流。<a href="https://zhuanlan.zhihu.com/p/1930244241625449814">知乎 @小波基 · TransferQueue 原图</a></div></figcaption>
</figure>
</div>

<div align="center" class="asb-figure-wrap asb-figure-wrap--compact">
<figure class="asb-figure asb-figure--cover" style="--asb-figure-width: 700px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大图片：从 Prompt 到 Rollout Reward Trainer 的 DataFlow"><img width="700" height="518" src="../public/diagrams/tq-figure-4.svg" alt="从 Prompt 到 Rollout Reward Trainer 的 DataFlow" loading="lazy" /></button></div>
  <figcaption><div align="center">字段就绪驱动任务消费，但 Iteration 边界仍由上层管理</div></figcaption>
</figure>
</div>

<div align="center" class="asb-figure-wrap asb-figure-wrap--compact">
<figure class="asb-figure" style="--asb-figure-width: 735px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：传统工作流与 TransferQueue 流式 DataLoader 的重叠"><img width="735" height="448" src="../public/images/figures/transferqueue-05.png" alt="传统工作流与 TransferQueue 流式 DataLoader 的重叠" loading="lazy" /></button></div>
  <figcaption><div align="center">按字段就绪推进不同阶段，提供流水线重叠机会。横轴与箭头为机制示意，图中的 End-to-End Benefit 不是本文设备上的实测值。<a href="https://zhuanlan.zhihu.com/p/1933259599953232589">知乎 @小波基 · 算法编排原图</a></div></figcaption>
</figure>
</div>

</details>

<div id="二、transferqueue-的控制面与数据面" aria-hidden="true"></div>
<div id="三、put-get-请求的完整执行路径" aria-hidden="true"></div>

<div id="样本索引、字段就绪与消费状态" aria-hidden="true"></div>
<div id="put-索引分配、字段存储与状态更新" aria-hidden="true"></div>
<div id="get-元数据选择与字段读取" aria-hidden="true"></div>
<div id="多-storageunit-路由与结果顺序恢复" aria-hidden="true"></div>
<div id="七、transferqueue-核心源码路径" aria-hidden="true"></div>

## 二、Trainer 怎么取走一组样本？

D 的分数要写进存储后端，写完才向 Controller 更新就绪状态。Trainer 取数也分两步：

1. **先查控制面。** Controller 按请求字段和消费任务筛选样本；奖励进程读过 A，并不等于训练任务也已经消费了 A。如果采样策略按完整 GRPO 组取数，D 的奖励还没写好、又没有别的完整组，v0.2.0 的 `get_meta` 就立即返回空 `BatchMeta`，而不是挂起等齐。调用方要检查是否为空；该版本的 `StreamingDataset` 已包含重试。D 补齐后，返回选中的样本索引和字段描述。这些索引和描述叫**元数据（metadata）**。
2. **再读数据面。** Trainer 凭索引从存储后端取回回答、奖励、训练所需的 Tensor 等**实际数据（payload）**。查状态没有搬动整批 Tensor；查到索引也不等于数据已经送达。

<div align="center" class="asb-figure-wrap asb-figure-wrap--compact">
<figure class="asb-figure asb-figure--cover" style="--asb-figure-width: 760px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大图片：Producer、Controller、StorageManager 和 StorageUnit 的 PUT GET 时序图"><img width="760" height="396" src="../public/diagrams/tq-put-get-sequence.svg" alt="Producer、Controller、StorageManager 和 StorageUnit 的 PUT GET 时序图" loading="lazy" /></button></div>
  <figcaption><div align="center">先取 Metadata，再取 Payload；写入同样区分索引状态与实际字段的传输</div></figcaption>
</figure>
</div>

这里还有一个要分清的失败场景：v0.2.0 的 [Python Controller 普通 fetch 路径](https://github.com/Ascend/TransferQueue/blob/64c0e2740fff62b034fdc18b5f2d8dd7540ded5d/transfer_queue/controller.py#L1450-L1475)在选中样本时就按任务登记消费，不等 payload 读成功。因此「没选到样本」可以继续查；「已经选中、后来读数据失败」要按上层的恢复规则处理，不能当作前一种情况重试。

<details>
<summary>展开：控制面架构原图与存储单元路由</summary>

<div align="center" class="asb-figure-wrap asb-figure-wrap--compact">
<figure class="asb-figure" style="--asb-figure-width: 580px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：TransferQueue 控制平面数据平面和训练推理角色"><img width="580" height="355" src="../public/images/figures/transferqueue-02.png" alt="TransferQueue 控制平面数据平面和训练推理角色" loading="lazy" /></button></div>
  <figcaption><div align="center">Actor、Reference、Reward、Rollout Controller 与 StorageUnit 的交互。图中虚线与实线区分控制与数据关系。<a href="https://zhuanlan.zhihu.com/p/1930244241625449814">知乎 @小波基 · 原图</a></div></figcaption>
</figure>
</div>

<div align="center" class="asb-figure-wrap asb-figure-wrap--compact">
<figure class="asb-figure" style="--asb-figure-width: 570px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：StorageUnit 上按样本行字段列组织的并发读写"><img width="570" height="360" src="../public/images/figures/transferqueue-03.png" alt="StorageUnit 上按样本行字段列组织的并发读写" loading="lazy" /></button></div>
  <figcaption><div align="center">字段分布到多个 StorageUnit，并允许不同阶段并发读写不同样本字段。<a href="https://zhuanlan.zhihu.com/p/1930244241625449814">知乎 @小波基 · 原图</a></div></figcaption>
</figure>
</div>

<div align="center" class="asb-figure-wrap asb-figure-wrap--compact">
<figure class="asb-figure asb-figure--cover" style="--asb-figure-width: 670px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大图片：Global Index 通过取模路由至两个 StorageUnit 并按原始位置组装"><img width="670" height="349" src="../public/diagrams/tq-storage-routing.svg" alt="Global Index 通过取模路由至两个 StorageUnit 并按原始位置组装" loading="lazy" /></button></div>
  <figcaption><div align="center">示例使用两个 Unit，演示按索引路由和输出位置恢复；不是固定的物理集群拓扑</div></figcaption>
</figure>
</div>

</details>

<div id="五、存储后端-simplestorage-与-mooncakestore" aria-hidden="true"></div>
<div id="六、rdma、零拷贝与性能验证" aria-hidden="true"></div>
<div id="mooncakestore-的分层存储与远程传输" aria-hidden="true"></div>

<div id="simplestorage-的索引存储与访问" aria-hidden="true"></div>
<div id="同一份图像特征-怎样少存、少传" aria-hidden="true"></div>
<div id="适用场景与瓶颈" aria-hidden="true"></div>
<div id="配置示意与必要条件" aria-hidden="true"></div>
<div id="存储后端的选型维度" aria-hidden="true"></div>
<div id="样本存储与模型显存管理的区别" aria-hidden="true"></div>
<div id="预注册-bufferpool-为什么能加速-mooncakestore" aria-hidden="true"></div>
<div id="性能验证方法" aria-hidden="true"></div>
<div id="八、总结-transferqueue-的能力与系统边界" aria-hidden="true"></div>
<div id="controller-与传输层的后续演进" aria-hidden="true"></div>
<div id="参考资料" aria-hidden="true"></div>

## 三、样本存在哪，跨节点怎么取？

Trainer 的读法不变，真正保存和传输字段的是存储后端。这里比较两种：**SimpleStorage** 和 **MooncakeStore**。

**SimpleStorage** 主要用主机内存，v0.2.0 默认用 ZeroMQ（ZMQ）收发实际数据。比如四条图文回答共用同一份图像特征，可以先把图像特征写入公共分区，再用 `kv_link` 让四条样本引用同一份字段。如果一次只需要部分帧，SimpleStorage 的 GET Parser 还能在存储侧先切片再传；减少的是返回给消费端的数据，不是让底层存储只读对应片段。这分别解决「存几份」和「传多少」。

**MooncakeStore** 用键来存取样本字段。假设 Trainer 要取 D 的回答，而存着它的是另一台机器。D 还在主机内存时，就从内存取；如果启用了 SSD Offload，且 D 的内存副本已被驱逐，Trainer 仍用同一个键，持有 SSD 副本的 Mooncake 进程会先把它读进缓冲区，再按配置把数据发到读取端。**SSD 决定数据存在哪一层，TCP 或 RDMA 决定数据怎么过网。** 走 RDMA 不代表 SSD 直达 GPU，也不代表读完会自动在共享内存里再留一份副本。[Mooncake SSD Offload 说明](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/docs/source/deployment/ssd/ssd-offload.md)

<div align="center" class="asb-figure-wrap asb-figure-wrap--compact">
<figure class="asb-figure" style="--asb-figure-width: 740px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：SimpleStorage 与 MooncakeStore 的存储和传输路径"><img width="740" height="470" src="../public/diagrams/tq-backend-paths.svg" alt="SimpleStorage 与 MooncakeStore 的存储和传输路径" loading="lazy" /></button></div>
  <figcaption><div align="center">基础 CPU 内存路径与可配置的分层 KV / TCP / RDMA 路径；实际拷贝与 Staging 由后端、字段和配置决定。</div></figcaption>
</figure>
</div>

选后端时，分开看容量与传输。v0.2.0 修复的是**启用 SSD 后数据已写盘、DRAM 却没能回收**的问题。项目的双节点 RDMA 验证写入了 240 个 8 MiB 的对象，总量超过 1.50 GiB 的 DRAM；从另一节点抽查的 56 个对象全部逐位一致，其中 40 个已经从 DRAM 驱逐。这个实验验证了部分对象从 DRAM 驱逐后仍能跨机读回，不是 SSD 延迟或吞吐的对照测试。[修复与验证记录](https://github.com/Ascend/TransferQueue/pull/254)

<details>
<summary>展开：后端选择与 RDMA 暂存示意</summary>

RDMA 传输需要网卡能访问的注册内存。预注册 BufferPool 把缓冲区提前备好，分摊每次读写的分配和注册开销；读到的 Tensor 仍可能需要拷进暂存区。v0.2.0 扩展了 CPU Tensor 写入和非 Tensor 读写的复用路径。发布测试里，两节点 RoCE 的 Large Simple 吞吐比 v0.1.8 提高 36.8%，其中 PUT 达到 180 Gbps。这些是后端的测试结果，不能用来推算训练加速比。

<div align="center" class="asb-figure-wrap asb-figure-wrap--compact">
<figure class="asb-figure asb-figure--cover" style="--asb-figure-width: 620px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大图片：StorageManager 对多个 Backend 暴露统一数据操作"><img width="620" height="310" src="../public/diagrams/tq-figure-7.svg" alt="StorageManager 对多个 Backend 暴露统一数据操作" loading="lazy" /></button></div>
  <figcaption><div align="center">相同逻辑数据请求可以交由不同后端处理，但它们的内存与网络路径不同</div></figcaption>
</figure>
</div>

<div align="center" class="asb-figure-wrap asb-figure-wrap--compact">
<figure class="asb-figure asb-figure--cover" style="--asb-figure-width: 690px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大图片：Tensor 从生产端到网络、接收端的可能内存路径"><img width="690" height="359" src="../public/diagrams/tq-memory-path.svg" alt="Tensor 从生产端到网络、接收端的可能内存路径" loading="lazy" /></button></div>
  <figcaption><div align="center">启用 RDMA 不等于全流程没有 CPU Staging、布局转换和额外拷贝</div></figcaption>
</figure>
</div>

</details>

排查时看 Trainer 卡在哪一步：**没拿到索引，查字段是否齐、样本有没有被选中；拿到索引却没收到数据，查存储和传输。** Rust Controller 改的是前一步，为什么选 Rust 以及如何读性能数据，见[TransferQueue 重构](./transferqueue-python-cpp-rust.md)。
