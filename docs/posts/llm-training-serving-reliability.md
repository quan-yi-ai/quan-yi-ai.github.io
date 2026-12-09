---
title: "大模型训练与推理的调优和容错"
description: "训练要把进度恢复出来，推理要把流量接住。"
tags: [training, inference]
sidebar: false
aside: right
outline: [2, 3]
pageClass: asb-reading
editLink: false
lastUpdated: false
---

<div class="asb-story-header">
  <div class="asb-story-breadcrumb"><a href="./index.md">← 返回文章列表</a></div>
  <h1 id="llm-training-serving-reliability" tabindex="-1">大模型训练与推理的调优和容错</h1>
  <p class="asb-story-subtitle"><strong>训练要把进度恢复出来，推理要把流量接住。</strong></p>
</div>

扩到更多机器，首先要分清两件事：**健康时跑得多快，出故障后多久能重新提供有效产出。** 训练和在线推理都要关心这两件事，但它们需要保住的状态不同。训练要保住更新进度，推理要尽快把新请求交给健康副本。比如同一台机器变慢，训练可能是整组 rank 开始等某一步，推理则可能是发给这个副本的请求首 token 变慢。先找等待发生在哪；如果机器随后掉线，再看哪些进度或请求能恢复。

## 一、训练：速度、扩展效率和训练结果分开看

先判断慢的是**单步执行**、**扩到更多卡后的吞吐**，还是**故障和等待吃掉的有效运行时间**。训练 loss、梯度范数和任务评估则用来核对训练有没有按预期推进，不能拿来代替性能指标。MFU、扩展效率和有效训练时间的定义及算例统一放在[大模型性能指标](./llm-performance-metrics.md)。

扩卡时尤其容易把「MFU 的相对比例」当成「实测吞吐扩展效率」。两者不是同一个指标；要建立对应，需要先对齐每卡峰值和每 token 的 FLOPs 口径。如果中途改了 batch、序列长度或并行布局，还要注明这些变化，否则不好判断是扩卡收益还是工作负载变化。

### 优化按瓶颈做，不按功能清单做

- **内存或搬运慢**：Offload 省显存，但会增加数据传输；重计算省激活，换来额外前向。显存允许时，可以少卸载、减少不必要重算；但先看峰值和稳定性。
- **矩阵太小、设备没吃满**：调 microbatch、梯度累积或全局 batch。全局 batch 改大会改变训练行为；要把每步更快、每秒 token 更多、到达同一质量更快分开。
- **跨卡等得久**：调整 TP／PP／DP 等组的放置与切分。例如高频 TP 尽量留在更快的互联域，按实测找计算通信重叠机会。多 stream 不必然带来重叠，还要有独立的工作和资源，并用事件保证依赖。

同一项目里先调 offload、再调并行、再调多流，几轮百分比通常各有基线，不能相加，也不能把某个全局 batch 分界当通用结论。先锁定基线，分别量每一步。

## 二、训练容错：检测到故障，怎么回到一个一致的训练步？

如果训练刚才还只是几步跑得慢，后来不再推进，接下来要确定是节点掉线，还是节点在线但这次作业卡住。监控要分两层：**节点侧**看 GPU／网卡、进程和系统的健康；**作业侧**看训练进度、心跳、集合通信超时、loss/梯度异常与 Checkpoint 提交状态。节点不健康时，可以隔离或重调度；作业挂起但节点在运行时，要按 rank 和操作序列定位，而不是只看 GPU 利用率。

Checkpoint 要分清保存、恢复和异步写入这三个问题：

1. **保存**：在一致的训练步提取各 rank 的状态，序列化并持久化。要能接续训练，通常还需要优化器、学习率调度、步数，以及需要复现时的数据游标和随机数等状态，不只是模型权重。
2. **恢复**：选最近一份**已完整提交**的 Checkpoint，加载并还原训练状态；是否能换卡数恢复，要看格式和框架支持的重分片，不能假定每份 rank 文件到新布局都能直接装。
3. **异步保存**：先将稳定快照放到 CPU 等暂存区，再由后台线程或进程持久化，与后续训练重叠。快照准备是否也能异步取决于实现；保存过程中不能读到正在更新的混合版本。退出前等最后一次持久化完成，失败或半写入的目录不能当最新可恢复版本。

频繁保存减少故障后重做的步数，但消耗 CPU 内存、I/O 和网络。评估异步保存时要分开量**主线程停顿**、**写入完成时间**和**恢复回退量**。

<div align="center" class="asb-figure-wrap" id="checkpoint-recovery-figure">
<figure class="asb-figure" style="--asb-figure-width: 640px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大插图：异步 Checkpoint 尚未提交时，故障后回退到上一份完整版本"><img width="640" height="290" src="../public/diagrams/training-checkpoint-commit-recovery.svg" alt="异步 Checkpoint 尚未提交时，故障后回退到上一份完整版本" loading="lazy" /></button></div>
  <figcaption><div align="center">图 1：示例中训练已越过 step 120，但该步的 Checkpoint 尚未提交。恢复点取决于最近一次完整提交，而不是最新生成或仍在写入的快照。</div></figcaption>
</figure>
</div>

## 三、推理：用端到端指标定位，再选择优化层

换到在线服务，先看变慢的副本能否正常产出。如果它还能继续生成，沿一条请求就能把等待分开：首 token 慢，先拆排队和 Prefill；开始输出后才变慢，再看 Decode 与同步。若单请求还快但总吞吐低，则看批次有多满、KV 是否成了并发上限。TTFT、TPOT、系统输出 tokens/s 各回答不同问题，别用峰值 GPU 利用率替用户体验作结论。

| 从哪层下手 | 常见手段 | 先判断的代价 |
| --- | --- | --- |
| 模型与生成算法 | 量化、蒸馏、剪枝、投机解码、MoE 和稀疏注意力 | 质量校验、额外验证、路由与通信；模型架构也不是可以无代价切换的开关。 |
| 算子与执行 | QKV／MLP 融合、FlashAttention 或 FlashMLA、CUDA Graph | 访存、形状覆盖和输出一致性；Graph 主要减少提交开销，和融合不是一件事。 |
| 显存与 KV | 分块分配、前缀复用、显存布局和 KV 传输 | 缓存容量、命中率、跨节点传输以及版本/引用管理。 |
| 调度与并发 | 静态或连续批处理、Chunked Prefill、PD 分离 | 吞吐对 TTFT／尾延迟的影响；阶段分离还要交接 KV。 |
| 基础设施 | TP／PP／DP／CP／SP／EP 放置、NUMA／链路、NCCL、容器与观测 | 用 trace、队列长度、延迟分位和通信基准定位，容器封装本身不是加速。 |

实现细节分别见 [KV Cache 与 PD 分离](./prefill-decode-kv-cache.md)、[投机解码](./speculative-decoding-guide.md)和[GPU 互联拓扑](./gpu-server-interconnect.md)。前面这些优化针对还能正常产出的副本；如果一个副本突然离线，要分别处理新流量和正在执行的请求。

## 四、推理容错：新请求能迁走，不代表生成到一半也能接上

先检测到副本不可用，再停止向它路由新流量，最后由编排层按策略替换或恢复。例如在 Kubernetes 常见配置中，Pod readiness 持续失败、状态传播到 EndpointSlice 后，Service 通常不再把新流量分到这个副本；这不会即时切断已有连接，也不会迁移已经开始的请求。节点故障检测、污点和驱逐涉及不同控制器与超时。Node Problem Detector 报告节点异常，但不等于自动迁移整段推理状态。隔离后需要确认健康副本的容量，防止一次故障把其余副本也压满。

**已经开始执行的请求是另一件事。** 服务端如果没有可恢复的请求状态或 KV，原来的生成通常要失败、重试或重算；已经流给用户的内容也不能假装没有发生。设计重试时需要定义请求 ID、幂等/去重、重试边界，以及超时和降级策略。训练容错优先保住可重启的一致快照，在线推理优先保住流量与服务可用性，两者的恢复目标不同。

参考：[PyTorch Distributed Checkpoint](https://docs.pytorch.org/docs/stable/distributed.checkpoint.html) · [异步保存指南](https://docs.pytorch.org/tutorials/recipes/distributed_async_checkpoint_recipe.html) · [Kubernetes 节点状态](https://kubernetes.io/docs/reference/node/node-status/) · [Node Problem Detector](https://kubernetes.io/docs/tasks/debug/debug-cluster/monitor-node-health/)。
