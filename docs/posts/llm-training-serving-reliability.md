---
title: "大模型训练与推理的调优和容错"
description: "训练要把进度恢复出来，推理要把流量接住。"
tags: [training, inference, hardware-communication]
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

扩到更多机器，首先要分清两件事：**健康时跑得多快，出故障后多久能重新提供有效产出。** 训练和在线推理都要关心这两件事，但它们需要保住的状态不同。训练要保住更新进度，推理要尽快把新请求交给健康副本。

## 一、训练：速度、扩展效率和训练结果分开看

| 观察什么 | 怎么看 | 容易混淆的地方 |
| --- | --- | --- |
| 每步耗时和吞吐 | s/step 是耗时；训练 tokens/s 是计时窗口内完成的 token 数除以时间。 | 梯度累积、全局 batch、有效 token 和 padding 的口径要对齐。 |
| 有效训练时间占比 | 有效推进训练的时间 ÷ 总计时窗口，也可以用 1 减去无效时间占比。 | 先定义是否把启动、故障等待、回滚重做、评估、保存算进去。不能和 MFU 混用。 |
| MFU 与扩展效率 | MFU 看每秒完成的模型 FLOPs 占理论峰值多少；扩展效率看每多加一份资源，吞吐增加了多少。 | 分母必须说明卡型、数量、精度和基线。Dense、MoE 没有统一达标线。 |
| 训练质量 | loss 看目标函数变化，梯度范数看更新前的数值状态，任务正确率看适用的评估结果。 | 梯度范数不是准确度；loss 也不能代替任务质量。 |

一个可比的线性度口径：以单机总吞吐 10,000 tokens/s 为基线，8 台同规格机器实测 72,000 tokens/s，则扩展效率是 **90%**。固定总问题规模和按资源扩大负载是不同实验；增长途中改了 batch、序列长度、精度或并行布局，必须报出来。对比 32 到 1024、2048 卡时，若只给「MFU 比例」，它不自动等价于实测吞吐线性度；只有工作量口径和每卡峰值一致时才能建立对应。指标定义和计算口径见[大模型性能指标](./llm-performance-metrics.md)。

### 优化按瓶颈做，不按功能清单做

- **内存或搬运慢**：Offload 省显存，但会增加数据传输；重计算省激活，换来额外前向。显存允许时，可以少卸载、减少不必要重算；但先看峰值和稳定性。
- **矩阵太小、设备没吃满**：调 microbatch、梯度累积或全局 batch。全局 batch 改大会改变训练行为；要把每步更快、每秒 token 更多、到达同一质量更快分开。
- **跨卡等得久**：调整 TP／PP／DP 等组的放置与切分。例如高频 TP 尽量留在更快的互联域，按实测找计算通信重叠机会。多 stream 不必然带来重叠，还要有独立的工作和资源，并用事件保证依赖。

同一项目里先调 offload、再调并行、再调多流，几轮百分比通常各有基线，不能相加，也不能把某个全局 batch 分界当通用结论。先锁定基线，分别量每一步。

## 二、训练容错：检测到故障，怎么回到一个一致的训练步？

监控要分两层：**节点侧**看 GPU／网卡、进程和系统的健康；**作业侧**看训练进度、心跳、集合通信超时、loss/梯度异常与检查点提交状态。节点不健康时，可以隔离或重调度；作业挂起但节点在运行时，要按 rank 和操作序列定位，而不是只看 GPU 利用率。

检查点的完整流程可以记成三步：

1. **保存**：在一致的训练步提取各 rank 的状态，序列化并持久化。要能接续训练，通常还需要优化器、学习率调度、步数，以及需要复现时的数据游标和随机数等状态，不只是模型权重。
2. **恢复**：选最近一份**已完整提交**的检查点，加载并还原训练状态；是否能换卡数恢复，要看格式和框架支持的重分片，不能假定每份 rank 文件到新布局都能直接装。
3. **异步保存**：先将稳定快照放到 CPU 等暂存区，再由后台线程或进程持久化，与后续训练重叠。快照准备是否也能异步取决于实现；保存过程中不能读到正在更新的混合版本。退出前等最后一次持久化完成，失败或半写入的目录不能当最新可恢复版本。

频繁保存减少故障后重做的步数，但消耗 CPU 内存、I/O 和网络。评估异步保存时要分开量**主线程停顿**、**写入完成时间**和**恢复回退量**。

## 三、推理：用端到端指标定位，再选择优化层

首 token 慢先拆排队和 Prefill；逐 token 慢看 Decode 与同步；总吞吐低还要看批次有多满、KV 是否成为并发上限。TTFT、TPOT、系统输出 tokens/s 各回答不同问题，别用峰值 GPU 利用率替用户体验作结论。

| 从哪层下手 | 常见手段 | 先判断的代价 |
| --- | --- | --- |
| 模型与生成算法 | 量化、蒸馏、剪枝、投机解码、MoE 和稀疏注意力 | 质量校验、额外验证、路由与通信；模型架构也不是可以无代价切换的开关。 |
| 算子与执行 | QKV／MLP 融合、FlashAttention 或 FlashMLA、CUDA Graph | 访存、形状覆盖和输出一致性；Graph 主要减少提交开销，和融合不是一件事。 |
| 显存与 KV | 分块分配、前缀复用、显存布局和 KV 传输 | 缓存容量、命中率、跨节点传输以及版本/引用管理。 |
| 调度与并发 | 静态或连续批处理、Chunked Prefill、PD 分离 | 吞吐对 TTFT／尾延迟的影响；阶段分离还要交接 KV。 |
| 基础设施 | TP／PP／DP／CP／SP／EP 放置、NUMA／链路、NCCL、容器与观测 | 用 trace、队列长度、延迟分位和通信基准定位，容器封装本身不是加速。 |

实现细节分别见 [KV Cache 与 PD 分离](./prefill-decode-kv-cache.md)、[投机解码](./speculative-decoding-guide.md)和[GPU 互联拓扑](./gpu-server-interconnect.md)。

## 四、推理容错：新请求能迁走，不代表生成到一半也能接上

先检测到副本不可用，再停止向它路由新流量，最后由编排层按策略替换或恢复。Kubernetes 的 readiness 影响 Service 是否向 Pod 分流；节点故障检测、污点和驱逐涉及不同控制器与超时。Node Problem Detector 报告节点异常，但不等于自动迁移整段推理状态。隔离后需要确认健康副本的容量，防止一次故障把其余副本也压满。

**在飞请求是另一件事。** 服务端如果没有可恢复的请求状态或 KV，原来的生成通常要失败、重试或重算；已经流给用户的内容也不能假装没有发生。设计重试时需要定义请求 ID、幂等/去重、重试边界，以及超时和降级策略。训练容错优先保住可重启的一致快照，在线推理优先保住流量与服务可用性，两者的恢复目标不同。

参考：[PyTorch Distributed Checkpoint](https://docs.pytorch.org/docs/stable/distributed.checkpoint.html) · [异步保存指南](https://docs.pytorch.org/tutorials/recipes/distributed_async_checkpoint_recipe.html) · [Kubernetes 节点状态](https://kubernetes.io/docs/reference/node/node-status/) · [Node Problem Detector](https://kubernetes.io/docs/tasks/debug/debug-cluster/monitor-node-health/)。
