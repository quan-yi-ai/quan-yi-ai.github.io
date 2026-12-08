---
title: TransferQueue：RL 训推分离中的样本读写
description: 从一条 RL 经验样本的写入、状态更新到微批消费，理解 TransferQueue 的控制面、数据面、异步编排和跨节点存储路径。
sidebar: false
aside: right
outline: [2, 2]
pageClass: asb-reading
editLink: false
lastUpdated: false
tags: [training, hardware-communication]
---

<div class="asb-story-header">
  <div class="asb-story-breadcrumb"><a href="./index.md">← 返回文章列表</a></div>
  <h1 id="transferqueue" tabindex="-1">TransferQueue：RL 训推分离中的样本读写</h1>
  <p class="asb-story-subtitle"><strong>从一条经验样本出发，拆解 RL 流式数据系统</strong></p>
  <p class="asb-story-deck">在 Rollout、Reward 与 Trainer 分开运行时，谁负责决定哪些样本已经就绪、由谁消费，又怎样把真实 Tensor 高效地送到下一个任务？从控制面与数据面的分工理解 TransferQueue。</p>
</div>

假设 Rollout 已经写入回答，但 Reward 还没写入分数。只需要回答来做打分的任务可以读取它，训练任务却可能还要等待分数和 Logprobs。TransferQueue 跟踪这些字段的就绪状态，并把选中样本的数据送给提出请求的任务。

下文跟着这一批样本走：先查哪些字段就绪，再决定哪些数据要存、要传，以及怎么传。以 [v0.2.0 正式版](https://github.com/Ascend/TransferQueue/releases/tag/v0.2.0) 为版本边界，分别看控制面的等待与编码、SimpleStorage 的共享字段和传输层，以及 MooncakeStore 的 RDMA 缓冲。它们省的是不同的开销。

## 一、训推分离与 RL 数据管理需求

先把 RL 更新看成一个闭环：**用当前策略生成样本 → 给样本打分并准备训练字段 → 用这一批样本更新策略 → 把新权重同步给下一轮 Rollout。** TransferQueue 管的是中间这条样本通道：它跟踪哪些字段已写好、哪些任务读过、实际数据从哪儿取。它不生成回答、不算奖励或梯度，也不是 Trainer 把新权重发回 Rollout 的通道。Rollout、Reward 和 Trainer 可以共享 GPU 分时运行，也可以部署在不同资源上。

分离式架构是常见的工程选择之一，其核心是让 Actor Rollout 和 Actor Update 使用不同的计算资源。它的潜在动机包括提升资源利用效率、降低切换开销，以及复用现有训推集群；是否更优仍取决于负载与集群条件。

从计算特性来看，训练往往有大量矩阵乘运算，而推理 Decode 阶段常受 KV Cache 访问与内存带宽影响。模型规模、批大小和序列长度会改变各自的瓶颈，因此资源分离可能更容易针对不同阶段独立调优。

在部分共置式实现中，Rollout 与 Update 交替运行还可能涉及模型状态加载、卸载与 Resharding，因为训练与推理的最优并行布局未必一致。模型越大、并行策略越复杂，这些切换成本越值得单独测量。

跨节点传输解决的是怎么搬数据；训练端还要决定现在能搬哪一批。同一个 Global Batch 里，有的样本已有 Response，有的还缺 Reward。Trainer 只能从所需字段都就绪的样本中选取数据，策略版本与准入规则则由训练框架管理。

因此，系统需要明确三类职责：谁维护全局样本状态、谁决定哪个任务消费哪些样本、谁负责传输真实 Tensor。TransferQueue 正是在这些边界上提供统一的数据管理机制。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure asb-figure--cover" style="--asb-figure-width: 720px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大图片：Rollout、Reward 和 Trainer 使用 TransferQueue 交接样本字段"><img width="720" height="458" src="../public/diagrams/tq-figure-1.svg" alt="Rollout、Reward 和 Trainer 使用 TransferQueue 交接样本字段" loading="lazy" /></button></div>
  <figcaption><div align="center">计算任务与数据系统解耦：生产者写入样本，消费者按字段就绪状态读取</div></figcaption>
</figure>
</div>

上图是一条样本在几个阶段之间的交接；有多组 Rollout 和 Update 同时运行时，下一张图展示数据如何在它们之间重新分配。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 720px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：多 Rollout 和多 Update 的动态数据路由"><img width="720" height="627" src="../public/images/figures/transferqueue-01.png" alt="多 Rollout 和多 Update 的动态数据路由" loading="lazy" /></button></div>
  <figcaption><div align="center">TransferQueue 在生产端与消费端之间动态重组数据流。图中署名：知乎 @小波基；来源：<a href="https://zhuanlan.zhihu.com/p/1930244241625449814">TransferQueue 介绍</a>。</div></figcaption>
</figure>
</div>

## 二、TransferQueue 的控制面与数据面

TransferQueue 将<strong>控制面</strong>与<strong>数据面</strong>分离。控制面由 Controller 跟踪分区、样本索引、各字段的生产/消费状态与 Batch 选择；数据面由 StorageManager 与 StorageUnit 承载字段的存储、读取和传输。Ray 可以承担进程启动、发现等基础设施职责，但频繁的数据读写不等于每次都经过 Ray 对象传输。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 660px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：TransferQueue 控制平面数据平面和训练推理角色"><img width="660" height="404" src="../public/images/figures/transferqueue-02.png" alt="TransferQueue 控制平面数据平面和训练推理角色" loading="lazy" /></button></div>
  <figcaption><div align="center">Actor、Reference、Reward、Rollout Controller 与 StorageUnit 的交互。图中虚线与实线区分控制与数据关系。来源：<a href="https://zhuanlan.zhihu.com/p/1930244241625449814">知乎 @小波基</a>。</div></figcaption>
</figure>
</div>

### 样本索引、字段就绪与消费状态

把一个 Global Batch 看成一张逻辑表：<strong>行是样本索引，列是 Prompt、Response、Reward、Logprobs 等字段</strong>。不同任务接力生产字段，Controller 维护相应状态；真实字段值存放在数据面，而不是把所有 Tensor 都塞进 Metadata。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure asb-figure--cover" style="--asb-figure-width: 650px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大图片：四个样本的字段就绪和消费状态矩阵"><img width="650" height="339" src="../public/diagrams/tq-sample-lifecycle.svg" alt="四个样本的字段就绪和消费状态矩阵" loading="lazy" /></button></div>
  <figcaption><div align="center">按样本和字段组织的就绪状态示例（非运行时截图）</div></figcaption>
</figure>
</div>

就绪表只记录逻辑状态，真正的字段值可以分散在不同 StorageUnit 上。下一张图展示这些字段怎样被并发读写。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 760px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：StorageUnit 上按样本行字段列组织的并发读写"><img width="760" height="480" src="../public/images/figures/transferqueue-03.png" alt="StorageUnit 上按样本行字段列组织的并发读写" loading="lazy" /></button></div>
  <figcaption><div align="center">字段分布到多个 StorageUnit，并允许不同阶段并发读写不同样本字段。来源：<a href="https://zhuanlan.zhihu.com/p/1930244241625449814">知乎 @小波基</a>。</div></figcaption>
</figure>
</div>

例如，某 Trainer 要求字段 `response`、`reward` 和 `logprobs`，那么仅有 Prompt 或 Response 的样本都不能直接满足该请求。<strong>Ready 不是一个笼统的“样本完成”布尔值，而要结合请求字段和消费任务判断。</strong> 消费状态也需要区分 Task，不能把一个任务消费过直接理解成所有下游任务都不可再读。

## 三、PUT / GET 请求的完整执行路径

沿用回答与奖励分开产出的例子。本节先追踪生产方怎样写字段、更新就绪状态，再看训练方怎样按要求选出样本并取回数据。调用路径对应 [TransferQueueClient](https://github.com/Ascend/TransferQueue/blob/main/transfer_queue/client.py)、[Python Controller](https://github.com/Ascend/TransferQueue/blob/main/transfer_queue/controller.py) 和 [AsyncSimpleStorageManager](https://github.com/Ascend/TransferQueue/blob/main/transfer_queue/storage/managers/simple_storage_manager.py)，聚焦正常读写流程。

### PUT：索引分配、字段存储与状态更新

1. <strong>生产者发起写入</strong>。调用客户端的 `async_put(data, metadata=...)`；当没有 Metadata 时，客户端可以借助 Controller 的 `GET_META(mode="insert")` 获取或分配 Global Index。
2. <strong>数据面选择 StorageUnit</strong>。SimpleStorageManager 根据全局索引路由，把字段值发送给对应的 StorageUnit。
3. <strong>控制面更新字段状态</strong>。写入完成后的 Metadata / 生产状态通知使消费者能判断哪些字段已经就绪；要区分实际 Payload 落盘（或落内存）和 Metadata 就绪这两个事件。

这里的 `BatchMeta` 不是样本内容本身。它记录索引、字段 Schema 等信息，为后续读写提供依据。

### GET：元数据选择与字段读取

读取操作首先向 Controller 请求满足条件的 Batch Metadata：

```python
# 示例调用形状来自 TransferQueueClient API；省略 tq.init() 等初始化
meta = await client.async_get_meta(
    data_fields=["response", "reward", "logprobs"],
    batch_size=4,
    partition_id="train_0",
    mode="fetch",
    task_name="trainer",
)
if meta.size:
    batch = await client.async_get_data(meta)
```

对应的核心源码职责：

1. **Client 发出 Metadata 请求**：[`async_get_meta`](https://github.com/Ascend/TransferQueue/blob/ba2dd86154bd87c561f73ac3587d74084549f96a/transfer_queue/client.py#L272)。发送 `GET_META` ZMQ 请求，接收 `BatchMeta`。
2. **Controller 选样本并标记消费**：[`get_metadata`](https://github.com/Ascend/TransferQueue/blob/ba2dd86154bd87c561f73ac3587d74084549f96a/transfer_queue/controller.py#L1382)。执行 `fetch` 时，筛选字段已就绪且尚未被当前任务消费的索引；按 Sampler 的结果登记消费并生成 Metadata。
3. **Client 发起 Tensor 读取**：[`async_get_data`](https://github.com/Ascend/TransferQueue/blob/ba2dd86154bd87c561f73ac3587d74084549f96a/transfer_queue/client.py#L503)。根据 `BatchMeta` 调用 StorageManager 的读取方法。
4. **StorageManager 按索引路由**：[`get_data`](https://github.com/Ascend/TransferQueue/blob/ba2dd86154bd87c561f73ac3587d74084549f96a/transfer_queue/storage/managers/simple_storage_manager.py#L739)。将索引转发到相应 StorageUnit，读完后按原顺序组装。
5. **StorageUnit 返回数据**：[`get_data`](https://github.com/Ascend/TransferQueue/blob/ba2dd86154bd87c561f73ac3587d74084549f96a/transfer_queue/storage/simple_storage.py#L219)。按字段名和 Global Index 读取对应的数据。

**v0.2.0：没取到就绪样本，立即返回空 `BatchMeta`（`size == 0`）。** 比如 Trainer 还缺 Reward，这次 `get_meta()` / `async_get_meta()` 不会在 Controller 里等 Reward 写回来。等数据的是调用方：`StreamingDataset` 已内置重试，自定义调用方要判断空结果并安排重试。旧的 `polling_mode` 在这版已弃用且不再生效。这样，消费者的等待不会占住 Controller，挡在生产者的就绪通知前面。

空结果和读取失败不是一回事。上面追踪的 Python 路径在选中样本时就登记消费，不等 Tensor 读完或训练完成。**空结果可以重新查询；已经选中、随后读数据失败，要按上层的消费与重试规则处理**，不能当成同一种重试。

查到样本后，Controller 要把索引和字段描述送回客户端。**MessagePack 是这里的二进制编码格式，不是传 Tensor 的网络协议。** v0.2.0 的 Controller ZMQ 回复改用原生 MessagePack，而不是 Python `pickle`。样本 tag 应是字符串键的字典，值用 `None`、布尔、64 位整数、浮点、字符串、字节、列表和同类嵌套字典；自定义 Python 对象先转换。Controller、Client 和 Storage 进程应一起升级。若版本升级还要恢复旧 Checkpoint，先核对其中的非原生元数据；另外，不要依赖 Controller ZMQ 回复携带 `BatchMeta.extra_info`，该通道不返回它。[v0.2.0 兼容性说明](https://github.com/Ascend/TransferQueue/releases/tag/v0.2.0)

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure asb-figure--cover" style="--asb-figure-width: 760px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大图片：Producer、Controller、StorageManager 和 StorageUnit 的 PUT GET 时序图"><img width="760" height="396" src="../public/diagrams/tq-put-get-sequence.svg" alt="Producer、Controller、StorageManager 和 StorageUnit 的 PUT GET 时序图" loading="lazy" /></button></div>
  <figcaption><div align="center">先取 Metadata，再取 Payload；写入同样区分索引状态与实际字段的传输</div></figcaption>
</figure>
</div>

### 多 StorageUnit 路由与结果顺序恢复

假设一次 GET 请求的 Global Index 顺序是 `[12, 7, 4, 9]`。使用两个 SimpleStorageUnit 且按 `global_index % 2` 路由：SU0 接收 `[12, 4]`，SU1 接收 `[7, 9]`。数据可能先后从不同 Unit 返回，但消费者预期的 Batch 顺序仍是 `[12, 7, 4, 9]`。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure asb-figure--cover" style="--asb-figure-width: 670px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大图片：Global Index 通过取模路由至两个 StorageUnit 并按原始位置组装"><img width="670" height="349" src="../public/diagrams/tq-storage-routing.svg" alt="Global Index 通过取模路由至两个 StorageUnit 并按原始位置组装" loading="lazy" /></button></div>
  <figcaption><div align="center">示例使用两个 Unit，演示按索引路由和输出位置恢复；不是固定的物理集群拓扑</div></figcaption>
</figure>
</div>

这段逻辑在 [`_group_by_hash`](https://github.com/Ascend/TransferQueue/blob/ba2dd86154bd87c561f73ac3587d74084549f96a/transfer_queue/storage/managers/simple_storage_manager.py#L305) 中明确可见：一边记录各 Unit 需要的 `global_indexes`，一边保留它们在原 Batch 的 `batch_positions`。<strong>并发读写不仅要搬对数据，还要把它放回正确位置。</strong>

## 四、基于 DataFlow 的异步任务编排

有了样本索引、字段就绪状态和按需读取机制，就可以让不同阶段的计算任务按自身进度推进，而不要求每次都由上游直接调用下游 RPC。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure asb-figure--cover" style="--asb-figure-width: 700px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大图片：从 Prompt 到 Rollout Reward Trainer 的 DataFlow"><img width="700" height="518" src="../public/diagrams/tq-figure-4.svg" alt="从 Prompt 到 Rollout Reward Trainer 的 DataFlow" loading="lazy" /></button></div>
  <figcaption><div align="center">字段就绪驱动任务消费，但 Iteration 边界仍由上层管理</div></figcaption>
</figure>
</div>

### 一次 GRPO 更新：同一道题的四条回答怎么走？

假设当前策略版本是 v17，一道图文题采四条回答。下面是教学例子，字段名与角色怎么划分要看具体训练框架，不代表所有 GRPO 部署都一样。

1. **准备输入。** 主控把 Prompt 放进本轮数据流。这四条轨迹可共用一份图像特征：若使用 SimpleStorage 的 `kv_link`，先把特征存入公共分区，再由四个样本链接引用；回答、奖励各存各的。这不是推理引擎的 KV Cache，也不是四条轨迹共享一份生成结果。
2. **Rollout 出样本。** 推理 Worker 用 v17 生成 A、B、C、D，回写 Response，并记录生成时的策略版本。训练需要的 token 概率按框架方案记录或补算；若配置还需要参考策略的 Logprobs，就由相应的计算角色另行产出。TransferQueue 只记录字段就绪和交付字段，不计算这些概率。
3. **Reward 打分并凑齐一组。** A 最早完成，Reward 只需要读到 A 的回答和评估输入，就能先写分数；不用等 D。可 GRPO 要用同一 Prompt 下回答的相对表现算优势，因此在这个例子里，D 的分数未出，训练端还不能把 A 当作可独立开训的一整组。**单条可以打分，和整组可以训练，是两个不同的就绪条件。** 组大小和策略版本的准入由训练框架/采样策略决定。
4. **Trainer 取数、更新参数。** 框架确认能取的数据后，先用 `GET_META` 拿索引和字段描述，再取真正的 Tensor。没数据时 v0.2.0 返回空 `BatchMeta`，由客户端继续等；控制面用 MessagePack 编码元数据，**没有用它搬整批 Tensor**。拿到一组有效样本后，训练侧依配置计算优势、执行前后向并更新 Actor，训练批次还可以再拆成 Microbatch。若只需部分图像帧，可让 SimpleStorage 的 GET Parser 在存储侧先切片；字节走哪条网络路径由存储后端决定。
5. **同步权重，开始下一轮。** Trainer 得到 v18，训练框架把新权重同步给 Rollout。若前后两轮重叠，v17 的未完成轨迹能不能用于后续更新，是框架的版本与算法约束，不是 TransferQueue 看见字段都齐了就能决定的事。

这就能判断慢在哪里：还差 D 的奖励，要看 Rollout/Reward 的长尾；组已凑齐但拿索引慢，看 **Controller、Sampler 和 Metadata RPC**；索引已经拿到但 Tensor 到得晚，看 **StorageUnit、Parser、传输后端和 BufferPool**；如果是在等 v18 生效，则去看**权重同步**，别查样本队列。更完整的算法与框架角色见[大模型 RL 后训练框架](./rl-posttraining-frameworks.md)；对照实现时可看 [TransferQueue 训练流程示例](https://github.com/Ascend/TransferQueue/blob/v0.2.0/recipe/simple_use_case/single_controller_demo.py) 与 [verl 的 TransferQueue 文档](https://github.com/verl-project/verl/blob/main/docs/data/transfer_queue.md)。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 735px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：传统工作流与 TransferQueue 流式 DataLoader 的重叠"><img width="735" height="448" src="../public/images/figures/transferqueue-05.png" alt="传统工作流与 TransferQueue 流式 DataLoader 的重叠" loading="lazy" /></button></div>
  <figcaption><div align="center">按字段就绪推进不同阶段，提供流水线重叠机会。横轴与箭头为机制示意，图中的 End-to-End Benefit 不是本文设备上的实测值。来源：<a href="https://zhuanlan.zhihu.com/p/1933259599953232589">知乎 @小波基 · 算法编排</a>。</div></figcaption>
</figure>
</div>

### 策略版本与一步异步约束

DataFlow 让<strong>任务执行时间</strong>更灵活，但不自动保证 On-policy 条件。所谓“一步异步”，通常是让训练使用由上一策略版本生成的数据；它是一种需要明确约束的调度方式，并非 TransferQueue 的默认语义或所有算法都能无条件接受的策略。

例如要在训练更新模型时继续运行 Rollout，就必须知道每条样本由哪一个策略版本生成，并制定样本准入、权重更新和旧数据清理规则。<strong>数据系统提供状态与交付能力，算法层决定可接受的策略滞后。</strong>

### Microbatch 采样与负载均衡

Response 长度不同会造成每个 DP Worker 的 Token 工作量不同。合理的采样和 Microbatch 分配有机会减少长尾等待，而不仅是平均分配相同数目的样本。能否实现及收益大小取决于 Sampler 的具体实现、元数据字段和运行配置。

## 五、存储后端：SimpleStorage 与 MooncakeStore

完成 Batch 选择之后，下一问题是<strong>真实 Tensor 存放在哪里、怎么跨节点交付</strong>。StorageManager 把上层请求与不同 Backend 分开，数据面并不是 Controller 内部的一个普通 Python List。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure asb-figure--cover" style="--asb-figure-width: 620px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大图片：StorageManager 对多个 Backend 暴露统一数据操作"><img width="620" height="310" src="../public/diagrams/tq-figure-7.svg" alt="StorageManager 对多个 Backend 暴露统一数据操作" loading="lazy" /></button></div>
  <figcaption><div align="center">相同逻辑数据请求可以交由不同后端处理，但它们的内存与网络路径不同</div></figcaption>
</figure>
</div>

### SimpleStorage 的索引存储与访问

SimpleStorage 是默认的存储后端，以 CPU 内存为主，也可配置本地 SSD Offload。它以多个 SimpleStorageUnit 组织样本数据，AsyncSimpleStorageManager 负责协调；StorageUnit 可分布在不同 Ray 节点上。v0.2.0 把网络部分拆给 `PayloadTransfer`，默认实现仍是 ZMQ，不因此承诺端到端零拷贝。

在基础实现里，`StorageUnitData.put_data` 以 Global Index 为 Key 写入每个字段，`get_data` 根据字段名与索引读回结果。多个 StorageUnit 分担存储与网络请求，并不等于每个 Unit 都保存一份完整的 Global Batch。

#### 同一份图像特征，怎样少存、少传？

假设同一道看图题采出四条 Rollout。四个回答、四份分数各不相同，但图像特征相同。**`kv_link` 解决「存几份」**：先把 `features` 写入公共分区，再让每条样本的 `features` 链到同一份值；`response` 和 `score` 仍各写各的。读样本时，上层可以同时拿到公共字段和私有字段。这是显式建立引用，不是自动按内容查重，也不保证每个接收端只收一次。删掉样本链接后，可另行回收不再被引用的公共值。[共享字段示例](https://github.com/Ascend/TransferQueue/blob/v0.2.0/tutorial/07_shared_fields.py)

**存储侧 Parser 解决「本次要送哪些值」**。PUT 可以只传 StorageUnit 能访问的文件路径，由它读文件、解码后存下；GET 则可以在 StorageUnit 上选出需要的帧或 Tensor 行，再发送结果。比如这次只要第 0、2 行，就不必把整个 Tensor 送回客户端才切。GET 不修改已存数据；PUT/GET 的 Parser 都不改变样本数、顺序和字段名。节省的是客户端与存储端之间未用到的 Payload，存储端仍要承担读文件或切片开销。[Parser 示例](https://github.com/Ascend/TransferQueue/blob/v0.2.0/tutorial/08_data_parser.py)

剩下的才是**字节怎么过网**。`PayloadTransfer` 把监听、请求和关闭（`listen` / `request` / `shutdown`）从存储逻辑里分出去：StorageUnit 仍决定存什么、切什么，传输后端决定怎么收发。v0.2.0 默认是 `ZmqPayloadTransfer`，并去掉了旧 SimpleStorageUnit 的 ZMQ Proxy 转发一跳；RDMA、UCX、NIXL 是可以接入的方向，不是这个版本给 SimpleStorage 自带的网络实现。MooncakeStore 的 RDMA 属于另一条路径。[传输接口](https://github.com/Ascend/TransferQueue/blob/v0.2.0/transfer_queue/storage/payload_transfer/base.py) · [v0.2.0 发布说明](https://github.com/Ascend/TransferQueue/releases/tag/v0.2.0)

这几个名字不在同一层：ZMQ 用来收发消息；RDMA 是网卡访问远端已注册内存的能力；[UCX](https://github.com/openucx/ucx/blob/master/docs/source/index.rst) 是通信库，可在适用条件下使用 TCP、InfiniBand 或 RoCE；[NIXL](https://github.com/ai-dynamo/nixl/blob/main/docs/BackendGuide.md) 是数据传输库，可以用 UCX 等作为底层插件。即便以后写了一个 NIXL 适配器，也还要看实际选了哪种传输路径。

#### 适用场景与瓶颈

- 优点：依赖相对少、部署与调试成本低；很适合本地调试、功能验证和初期分布式训练。
- 限制：经典内存路径主要使用 CPU DRAM；跨节点传输、序列化和 Host↔GPU 拷贝可能成为吞吐瓶颈，启用可选 SSD 路径时还需分析磁盘 I/O。
- <strong>分布式能力</strong>：SimpleStorage 可通过多个 StorageUnit 分担存储与请求，并不局限于单机字典。

### MooncakeStore 的分层存储与远程传输

MooncakeStore 是 TransferQueue 的高性能 KV 型存储 Backend，支持层次化存储及可配置的 TCP/RDMA 数据传输。它通常需要额外的 Mooncake 软件组件、元数据协调服务、内存段配置以及网络能力。文档将其标为 beta，具体接口和配置应以所用版本为准。

MooncakeStore 更像一个可远程访问的共享数据层：写入方以 Key 标识数据，读取方使用对应 Key/元信息找到数据。和 SimpleStorage 一样，训练框架可以通过上层统一接口访问它，但底层的数据放置、迁移和传输路径不同。

#### 配置示意与必要条件

```yaml
backend:
  storage_backend: MooncakeStore
  MooncakeStore:
    protocol: rdma          # 也可配置为 tcp
    use_gdr: false         # GPU Direct RDMA 另有硬件要求
    metadata_server: localhost:50050
    master_server_address: localhost:50051
```

上述配置用于说明关键参数，并非完整部署文件。MooncakeStore 的实际传输协议以配置为准：启用该后端不意味着必然使用 RDMA，GPUDirect RDMA 还依赖受支持的 GPU、NIC、驱动与初始化条件。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 740px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：SimpleStorage 与 MooncakeStore 的存储和传输路径"><img width="740" height="470" src="../public/diagrams/tq-backend-paths.svg" alt="SimpleStorage 与 MooncakeStore 的存储和传输路径" loading="lazy" /></button></div>
  <figcaption><div align="center">基础 CPU 内存路径与可配置的分层 KV / TCP / RDMA 路径；实际拷贝与 Staging 由后端、字段和配置决定。</div></figcaption>
</figure>
</div>

### 存储后端的选型维度

<div class="asb-table-kicker">SimpleStorage 与 MooncakeStore 对比</div>

<table align="center">
<thead>
<tr>
<th>评估项</th>
<th>SimpleStorage</th>
<th>MooncakeStore</th>
</tr>
</thead>
<tbody>
<tr>
<td>核心定位</td>
<td>易使用的 CPU 内存存储后端</td>
<td>支持分层存储和可配置网络传输的 KV 后端</td>
</tr>
<tr>
<td>网络路径</td>
<td>原有实现以 ZMQ 为主</td>
<td>可根据配置选择 TCP / RDMA</td>
</tr>
<tr>
<td>部署前提</td>
<td>相对较少的外部依赖</td>
<td>需要额外组件、元信息服务与内存段配置</td>
</tr>
<tr>
<td>重点核对</td>
<td>CPU 拷贝、序列化、网络瓶颈</td>
<td>RDMA/GDR 是否真的启用、注册与缓冲区开销</td>
</tr>
<tr>
<td>性能结论</td>
<td>需结合实测</td>
<td>不能仅凭后端名称断言一定更快</td>
</tr>
</tbody>
</table>

选择后端不能仅看“是否支持 RDMA”。需要结合真实的字段类型、单次 Payload 大小、并发量、网络资源、部署维护成本和训练端的等待时间。

### 样本存储与模型显存管理的区别

<div class="asb-table-kicker">样本存储与显存卸载对比</div>

<table align="center">
<thead>
<tr>
<th>对象</th>
<th>TransferQueue Storage Backend</th>
<th>TMS / Selective Offload</th>
</tr>
</thead>
<tbody>
<tr>
<td>管理内容</td>
<td>Prompt、Response、Reward、Logprobs 等经验样本字段</td>
<td>模型参数或其他参与训练/推理的 GPU 内存占用</td>
</tr>
<tr>
<td>主要目标</td>
<td>解耦生产者与消费者，组织样本状态、存储和传输</td>
<td>控制模型内存驻留，支持训推切换或资源复用</td>
</tr>
<tr>
<td>核心问题</td>
<td>样本何时就绪、由谁消费、怎样跨节点移动</td>
<td>何时卸载 / 恢复、地址与缓冲区如何保持有效</td>
</tr>
<tr>
<td>二者关系</td>
<td>可以与内存管理工具同时使用</td>
<td>不替代经验样本的数据系统</td>
</tr>
</tbody>
</table>

这两类机制可以配合使用：TransferQueue 把已就绪的样本交给 Trainer，Selective Offload 则在切换到 Rollout 时回收训练状态占用的 GPU 显存。

## 六、RDMA、零拷贝与性能验证

在上面的 GET 例子里，Trainer 已拿到 `[12, 7, 4, 9]` 的元数据。选出索引之后，剩下的延迟来自真实字段值送到消费端。即便都能走 RDMA，同一份 Tensor 是否先进入主机缓冲、最终是否还要复制到 GPU，也会改变这次 GET 的成本。分析这条路径，需要分别明确四个问题：<strong>源数据位于哪块内存、有没有中间 Buffer、网络使用哪种协议、最终 Tensor 在哪块设备上供训练消费。</strong>

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure asb-figure--cover" style="--asb-figure-width: 690px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大图片：Tensor 从生产端到网络、接收端的可能内存路径"><img width="690" height="359" src="../public/diagrams/tq-memory-path.svg" alt="Tensor 从生产端到网络、接收端的可能内存路径" loading="lazy" /></button></div>
  <figcaption><div align="center">启用 RDMA 不等于全流程没有 CPU Staging、布局转换和额外拷贝</div></figcaption>
</figure>
</div>

<div class="asb-table-kicker">RDMA、零拷贝与 GPUDirect 的区别</div>

<table align="center">
<thead>
<tr>
<th>概念</th>
<th>含义</th>
<th>不能直接推断的事</th>
</tr>
</thead>
<tbody>
<tr>
<td>RDMA</td>
<td>在支持的网络、内存注册与协议条件下进行远程内存访问</td>
<td>使用 RDMA 不代表全链路零拷贝</td>
</tr>
<tr>
<td>CPU Host Buffer</td>
<td>数据可先经过可访问、可注册的 CPU 内存缓冲区</td>
<td>可能仍存在 CPU 复制或布局转换</td>
</tr>
<tr>
<td>GPUDirect RDMA</td>
<td>在硬件与驱动支持下，让 NIC 直接访问 GPU 相关内存</td>
<td>不代表应用层没有序列化、Staging 或额外拷贝</td>
</tr>
<tr>
<td>End-to-end Zero Copy</td>
<td>需要逐段确认数据路径与内存所有权</td>
<td>不能只看网络协议名称作出判断</td>
</tr>
</tbody>
</table>

例如：即使网络阶段使用 RDMA，某个 Tensor 也可能先被复制到 CPU 的已注册缓冲区，再经网络传输。真正想证明“GPU 到 GPU 零拷贝”，需要检查每个缓冲区的位置、数据转换/序列化步骤，以及源和目的端的 GPU Direct 路径。

TransferQueue 的 Mooncake GDR 文档明确指出：GDR 是可选路径，依赖 protocol: rdma、use_gdr: true 以及硬件支持；它还会为每个启用 GDR 的进程准备固定 GPU staging buffer。因而即使使用 GDR，也不应把整条训练数据流水线简化成“永远没有拷贝”。

### 预注册 BufferPool 为什么能加速 MooncakeStore？

RDMA 网卡要访问一段内存，应用得先准备网卡可访问的注册缓冲区。如果每次 PUT 都临时申请并注册，成本就会跟请求数一起增长。**预注册 BufferPool 是提前注册一组缓冲区，传输前借一块，等网络操作结束再归还。** 它摊薄的是缓冲区注册和分配的成本，不意味着原始 Tensor 天生就在那块缓冲区，也不等于 GPU 到 GPU 零拷贝。

v0.2.0 将这个做法扩到 CPU Tensor PUT（`use_put_buffer_pool: true` 显式打开），以及 RDMA 下的非 Tensor GET/PUT。非 Tensor PUT 可以把序列化结果直接写进借来的缓冲区，省掉先写临时缓冲、再拷进去的一步。官方与 v0.1.8 的对比中，Large Simple 吞吐提升 **36.8%**，其 PUT 达 **180 Gbps**；Large Complex 提升 **19.9%**。这是指定负载下后端的数字，不是 Controller 的 req/s，更不是整个训练的加速比。[发布说明与性能报告入口](https://github.com/Ascend/TransferQueue/releases/tag/v0.2.0)

**SSD Offload 则在管冷数据留在哪。** 它不是给 RDMA 准备的 BufferPool。v0.2.0 移除了会阻碍 MooncakeStore 驱逐对象的硬编码长租期；启用并正确配置 SSD Offload 后，才有从 DRAM 驱逐并使用 SSD 的路径，不等于默认把数据全写盘。

### 性能验证方法

性能评估应固定模型、采样数量、响应长度、GPU 数、节点和网络条件，综合观测：Rollout→Trainer 交付延迟（p50/p95）、单位时间可交付样本数、CPU DRAM 峰值、GPU 占用、序列化耗时、网络吞吐和 Trainer 等待数据的空闲时间。还要区分冷启动与稳态，避免把元数据服务启动时间混进每批传输耗时。

后续验证建议将延迟拆成三个层次：Controller Metadata RPC 延迟、Storage Backend 传输延迟，以及从 Rollout 完成到 Trainer 实际可用 Batch 的<strong>端到端交付延迟</strong>。一项后端网络加速不一定等价于训练吞吐同比例提高。

## 七、TransferQueue 核心源码路径

下列源码入口分别对应前文讨论的元数据选择、样本路由和字段访问流程。

1. [`interface.py`](https://github.com/Ascend/TransferQueue/blob/main/transfer_queue/interface.py)：先看对训练和推理 Worker 暴露的 API。
1. [`client.py`](https://github.com/Ascend/TransferQueue/blob/main/transfer_queue/client.py)：分别跟进读取 Metadata、读取 Payload 与写入这三条请求。
1. [`controller.py`](https://github.com/Ascend/TransferQueue/blob/main/transfer_queue/controller.py)：看如何筛选已就绪、未消费的索引，以及怎样把候选交给 Sampler。
1. [`simple_storage_manager.py`](https://github.com/Ascend/TransferQueue/blob/main/transfer_queue/storage/managers/simple_storage_manager.py)：看 Global Index 怎样路由到 Unit，以及怎样恢复 Batch 顺序。
1. [`simple_storage.py`](https://github.com/Ascend/TransferQueue/blob/main/transfer_queue/storage/simple_storage.py)：跟踪字段值怎样按 Index 写入与取回。
1. [`config.yaml`](https://github.com/Ascend/TransferQueue/blob/main/transfer_queue/config.yaml)：最后核对实际启用的存储后端、协议和内存选项。

<strong>阅读时要注意版本边界。</strong> 这些路径和行为按公开源码快照整理，正常读写示例追踪的是 Python Controller 路径。其他 Controller 后端或未来版本的采样、模块位置与接口可能不同。项目代码的提交版本和运行配置决定实际行为。

## 八、总结：TransferQueue 的能力与系统边界

TransferQueue 的核心价值可以归结为三件事：用全局样本索引和字段状态管理生产/消费；让不同计算任务按需组装 Microbatch；使数据路由与具体的 Storage Backend 解耦。

训练框架决定每批需要什么样本、允许使用哪些策略版本；TransferQueue 按请求字段和所配置的 Sampler 选出并交付样本。实际搬运速度取决于后端、通信配置和硬件条件。

性能诊断需要区分 Trainer 等待 Controller 选择样本与等待 Storage Backend 搬运 Tensor 两种情况。是由于字段就绪不齐导致 Batch 被阻塞，还是网络与拷贝真的达到了瓶颈？这些问题对应不同的优化方向。

### Controller 与传输层的后续演进

v0.2.0 的 Rust Controller 是可选后端：预构建 Linux wheel 已带扩展，库默认仍是 Python。发布所说的最高 421× 衡量的是单 Controller 的元数据 RPC，不是这里的 Tensor 数据面。Python 热路径、为什么不能据此判定 C++ 会慢，以及如何读这组测试，见 [《TransferQueue 为什么用 Rust，而不是 C++？》](./transferqueue-python-cpp-rust.md)。

## 参考资料

TransferQueue README：[github.com/Ascend/TransferQueue](https://github.com/Ascend/TransferQueue)

TransferQueue 配置文件（默认 SimpleStorage、MooncakeStore 配置）：[github.com/Ascend/TransferQueue/blob/main/transfer_queue/config.yaml](https://github.com/Ascend/TransferQueue/blob/main/transfer_queue/config.yaml)

MooncakeStore Client 源码：[github.com/Ascend/TransferQueue/blob/main/transfer_queue/storage/clients/mooncake_client.py](https://github.com/Ascend/TransferQueue/blob/main/transfer_queue/storage/clients/mooncake_client.py)

Mooncake GPUDirect RDMA 使用说明：[github.com/Ascend/TransferQueue/blob/main/docs/storage_backends/mooncake_gdr.md](https://github.com/Ascend/TransferQueue/blob/main/docs/storage_backends/mooncake_gdr.md)

verl TransferQueue 文档：[github.com/verl-project/verl/blob/main/docs/data/transfer_queue.md](https://github.com/verl-project/verl/blob/main/docs/data/transfer_queue.md)

Relax Selective Offload PR #85：[github.com/redai-studio/Relax/pull/85](https://github.com/redai-studio/Relax/pull/85)

这些架构图用于解释数据流与组件边界，不代表运行时 Profiling 结果；关于吞吐、延迟和零拷贝的结论，应以具体设备与部署条件下的测试为准。
