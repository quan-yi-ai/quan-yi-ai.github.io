---
title: "大模型训练与推理的调优和容错"
description: "区分训练吞吐、推理延迟与故障恢复，说明 Checkpoint 提交和服务流量切换的边界。"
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
</div>

训练出故障，要把进度恢复出来；推理出故障，要先把新流量接住。两边调优也在量不同的东西：训练看一步花了多久、扩卡后吞吐有没有跟上；推理看请求是迟迟没出第一个 token，还是开始输出后才变慢。

## 一、训练：速度、扩展效率和训练结果分开看

从 32 卡扩到 2,048 卡，卡数多了 64 倍。扩展效率要看新旧两次的总 token/s 之比，再除以 64；两次要用同一口径数 token，改了全局 batch 或序列长度就明说。每步时间能用于找瓶颈，但两边每步处理的 token 数不同时，不能只比秒/步。MFU 衡量每秒完成的模型 FLOPs 占设备理论峰值的比例；它也不是扩展效率。计算口径见[大模型性能指标](./llm-performance-metrics.md)。

吞吐更高不等于更快得到同样的模型。比如调大了全局 batch，单秒处理的 token 多了，仍要对照 loss 和任务评估，才能判断达到同一效果所需的时间。

### 先定位显存、计算还是通信瓶颈

显存有余量时，可以试着少做激活重算，或少把数据卸载到主机。前者省下重跑前向的时间，后者省下设备和主机之间的数据搬运。如果是矩阵太小、GPU 吃不满，可以试着调大 microbatch、减少梯度累积次数，先固定全局 batch 做对照。

如果时间花在通信上，先看高频张量并行通信有没有跨机，再看已经就绪的梯度通信能不能与后续反传重叠。两个 stream 可能仍在争用同一批硬件资源。用 profiler 确认通信是否与计算重叠，再看每步耗时有没有下降。

## 二、训练容错：检测到故障，怎么回到一个一致的训练步？

作业停了，先分清节点有故障，还是节点还在线但训练卡在某一步。前者看 GPU、网卡和节点状态；后者看训练步有没有推进，查各 rank 最后执行到了哪次通信。

图里，step 100 的 Checkpoint 已经写完，step 120 的快照还在后台写，两份快照都保存在节点掉线后仍可访问的存储上。此时节点掉线，即使其他卡已经跑过 step 120，也只能从 step 100 恢复，不能挑各卡上看起来最新的文件凑成一份。

<div align="center" class="asb-figure-wrap" id="checkpoint-recovery-figure">
<figure class="asb-figure" style="--asb-figure-width: 570px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大插图：异步 Checkpoint 尚未提交时，故障后回退到上一份完整版本"><img width="570" height="294" src="../public/diagrams/training-checkpoint-commit-recovery.svg" alt="异步 Checkpoint 尚未提交时，故障后回退到上一份完整版本" loading="lazy" /></button></div>
  <figcaption><div align="center">训练已越过 step 120；该份快照没有提交，所以只能从 step 100 恢复。</div></figcaption>
</figure>
</div>

要接着训练，存的不只是权重。各 rank 的权重和优化器分片要属于同一步，还要带上步数和学习率调度；要按原来的数据顺序续跑，也得保存数据游标和随机状态。恢复这些状态不保证逐位一致，换并行配置或使用非确定性算子都可能改变执行结果。异步保存先固定这一步的快照，再让后台写入与后续训练重叠。正常退出前要等最后一次写完，不是发出请求就算存好了。[PyTorch 异步保存指南](https://docs.pytorch.org/tutorials/recipes/distributed_async_checkpoint_recipe.html)

## 三、推理：用端到端指标定位，再选择优化层

先看三个数：TTFT 是等第一个 token 的时间，TPOT 是后续 token 的平均输出间隔，输出 token/s 看整套服务每秒送出多少 token。首 token 慢，先分清是排队还是 Prefill；首 token 正常、后面才慢，就看 Decode 的计算、KV 读取和同步。

比如长 Prompt 的 Prefill 压住了同一批正在 Decode 的请求，可以试着分块：短一些的 Prefill 工作更容易与 Decode 交错，但长请求自己的 TTFT 也可能变长。如果是在重复算同一段前缀，先查[前缀复用](./prefill-decode-kv-cache.md)能不能省掉这段计算，不必从换模型或换算子起步。

## 四、推理容错：新请求能迁走，不代表生成到一半也能接上

假设 A、B 两个副本在接请求，A 生成到一半掉线。先把 A 从新流量入口摘掉，B 有余量才能接过来；替换副本准备好以后再接单。比如 Kubernetes 的普通 Service 不会把 readiness 失败的 Pod 当作可接新请求的后端，但它不负责恢复原连接上的生成进度。[Kubernetes Pod 生命周期](https://kubernetes.io/docs/concepts/workloads/pods/pod-lifecycle/)

A 已经发给用户的那段文本还在。若服务支持接续，B 需要知道客户端已收到哪些 token，还要恢复生成状态。原来的 KV 不在时，可以用相同的模型权重对已有 token 重做 Prefill；但只重建 KV 不会恢复随机采样状态，也不能替服务端判断哪个输出片段已经发过。没有这套机制时，重新发起是一次重试，不是从 A 那里自动接上。
