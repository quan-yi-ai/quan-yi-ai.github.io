---
title: vLLM Ascend 架构与推理性能优化
description: 优化从两个问题入手：目标并发放不放得下，放得下之后又在哪里等。
sidebar: false
aside: false
pageClass: asb-reading
editLink: false
lastUpdated: false
tags: [inference, operators]
---

<div class="asb-story-header">
  <div class="asb-story-breadcrumb"><a href="./index.md">← 返回文章列表</a></div>
  <h1 id="vllm-ascend-inference-optimization" tabindex="-1">vLLM Ascend 架构与推理性能优化</h1>
</div>

<div class="asb-figure-wrap">
<figure class="asb-figure">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：课件第 5 页"><img width="1672" height="890" loading="eager" src="../public/images/figures/vllm-ascend-inference-optimization/slide-05.png" alt="课件第 5 页" /></button></div>
  <figcaption>课件第 5 页</figcaption>
</figure>
</div>

这张图先把框架和后端分开。vLLM 的 Scheduler 决定本轮处理哪些请求，Executor 和 Model Runner 把计划变成一次模型执行；Ascend 插件接入设备侧的 Attention、MoE、通信和算子。顺着这条分工往下，就能看到一条请求实际经过哪些环节。

<div class="asb-figure-wrap">
<figure class="asb-figure">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：课件第 9 页"><img width="1672" height="890" loading="lazy" src="../public/images/figures/vllm-ascend-inference-optimization/slide-09.png" alt="课件第 9 页" /></button></div>
  <figcaption>课件第 9 页</figcaption>
</figure>
</div>

请求经过 Tokenize 后进入 Scheduler。组 batch 时，一轮既受请求数限制，也受可调度的 token 数限制；模型完成 forward 和采样后，结果才回到服务端。这里把执行链路走了一遍，下一张把这段时间拆成首 token 的等待和后续生成的间隔。

<div class="asb-figure-wrap">
<figure class="asb-figure">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：课件第 10 页"><img width="1672" height="890" loading="lazy" src="../public/images/figures/vllm-ascend-inference-optimization/slide-10.png" alt="课件第 10 页" /></button></div>
  <figcaption>课件第 10 页</figcaption>
</figure>
</div>

TTFT 看请求发出后多久收到首 token；TPOT 看首 token 之后平均多久出一个。图里的吞吐估算把并发和这两段时间放在一起：权重、KV Cache 等显存开销会限制能同时跑多少请求，首 token 和后续生成的速度则决定这批请求多久跑完。

<div class="asb-figure-wrap">
<figure class="asb-figure">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：课件第 11 页"><img width="1672" height="890" loading="lazy" src="../public/images/figures/vllm-ascend-inference-optimization/slide-11.png" alt="课件第 11 页" /></button></div>
  <figcaption>课件第 11 页</figcaption>
</figure>
</div>

优化从两个问题入手：目标并发放不放得下，放得下之后又在哪里等。前者要算权重和 KV Cache 怎么占显存，后者要看算子下发、设备计算和通信谁拖住了关键路径。下面两张时间线先区分 Host 和 Device。

<div class="asb-figure-wrap">
<figure class="asb-figure">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：课件第 15 页"><img width="1672" height="890" loading="lazy" src="../public/images/figures/vllm-ascend-inference-optimization/slide-15.png" alt="课件第 15 页" /></button></div>
  <figcaption>课件第 15 页</figcaption>
</figure>
</div>

对比下方两条时间线，先看 NPU 有没有活干。左边 Host 可以提前把任务下发，Device 仍在执行；右边 Device 已经做完，下一项任务却还没到。只有后一种情况，缩短 Host 下发时间才直接填得上这段空隙。

<div class="asb-figure-wrap">
<figure class="asb-figure">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：课件第 16 页"><img width="1672" height="890" loading="lazy" src="../public/images/figures/vllm-ascend-inference-optimization/slide-16.png" alt="课件第 16 页" /></button></div>
  <figcaption>课件第 16 页</figcaption>
</figure>
</div>

实际 trace 里，看到 NPU 有空档还不能直接判为 Host Bound。沿着下发连线追上一轮结束到下一轮提交之间发生了什么，再看是否在等线程、同步或数据传输。确认任务已经及时到达、但 Device 执行仍长，才该转去查算子本身。

<div class="asb-figure-wrap">
<figure class="asb-figure">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：课件第 18 页"><img width="1672" height="920" loading="lazy" src="../public/images/figures/vllm-ascend-inference-optimization/slide-18.png" alt="课件第 18 页" /></button></div>
  <figcaption>课件第 18 页</figcaption>
</figure>
</div>

先用左表的算子名、输入形状、数据类型和执行时长找到真正拖慢这一轮的算子，再用右表的 Cube、Vector、Scalar 和搬运计数缩小范围。某条流水线占比高只是线索；比如长上下文如果主要卡在 KV 容量或读取，光盯着矩阵算力就帮不上忙。

<div class="asb-figure-wrap">
<figure class="asb-figure">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：课件第 22 页"><img width="1672" height="920" loading="lazy" src="../public/images/figures/vllm-ascend-inference-optimization/slide-22.png" alt="课件第 22 页" /></button></div>
  <figcaption>课件第 22 页</figcaption>
</figure>
</div>

这三个方法拆的是不同的东西。PCP 拆长 prompt 的 prefill 工作量，DCP 把 decode 要访问的 KV 分给多卡后合并 Attention 结果，LayerSplit 则组织不同层的 KV 驻留和跨层搬运。要是问题在于大部分 KV 都留在卡上、每步却只读少数，下一张的 HiSparse 更对症。

<div class="asb-figure-wrap">
<figure class="asb-figure">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：课件第 23 页"><img width="1672" height="920" loading="lazy" src="../public/images/figures/vllm-ascend-inference-optimization/slide-23.png" alt="课件第 23 页" /></button></div>
  <figcaption>课件第 23 页</figcaption>
</figure>
</div>

HiSparse 的前提是稀疏 Attention 每步只用选中的 Top-K KV。设备显存够时可以继续保留完整 KV；不够时，Host 保存全量，Device 留下部分常驻或热 KV，只有本轮选中且未命中的才搬回来。这是在管理一个请求的 KV 驻留，下一张讲的是不同请求之间怎么复用 KV。

<div class="asb-figure-wrap">
<figure class="asb-figure">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：课件第 24 页"><img width="1672" height="920" loading="lazy" src="../public/images/figures/vllm-ascend-inference-optimization/slide-24.png" alt="课件第 24 页" /></button></div>
  <figcaption>课件第 24 页</figcaption>
</figure>
</div>

两个请求有相同前缀时，Prefix Cache 可以复用前一个请求算好的 KV，少做一段 prefill。池子扩大后能留下更多前缀，但是否省时间，还要看请求有没有重复、取回比重算快不快。接下来的 DSpark 要省的不是 prefill，而是生成这些新 token 时的 decode 时间。

<div class="asb-figure-wrap">
<figure class="asb-figure">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：课件第 25 页"><img width="1672" height="920" loading="lazy" src="../public/images/figures/vllm-ascend-inference-optimization/slide-25.png" alt="课件第 25 页" /></button></div>
  <figcaption>课件第 25 页</figcaption>
</figure>
</div>

DSpark 先提出多个候选 token，再由目标模型验证。每轮实际接受的 token 越多，越有机会摊薄一次目标模型执行的成本；草稿生成和验证本身也要花时间。即使投机有效，短算子频繁下发造成的空档还可能在，ACL Graph 处理的是这部分。

<div class="asb-figure-wrap">
<figure class="asb-figure">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：课件第 26 页"><img width="1672" height="920" loading="lazy" src="../public/images/figures/vllm-ascend-inference-optimization/slide-26.png" alt="课件第 26 页" /></button></div>
  <figcaption>课件第 26 页</figcaption>
</figure>
</div>

ACL Graph 把可捕获的一串设备操作录下来，后续命中时重放，减少逐算子下发。验证时要看 trace 里有没有实际 graph 执行，以及下发导致的间隙是否缩短，不能只看开关。它省的是一轮执行里的提交工作，下一张则把调度挪到另一轮计算的时间窗里。

<div class="asb-figure-wrap">
<figure class="asb-figure">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：课件第 27 页"><img width="1672" height="920" loading="lazy" src="../public/images/figures/vllm-ascend-inference-optimization/slide-27.png" alt="课件第 27 页" /></button></div>
  <figcaption>课件第 27 页</figcaption>
</figure>
</div>

对照三条时间线，重点看 Engine Core 什么时候准备下一轮计划。同步时，它要等 Worker 返回结果再往下走；异步时，Worker 跑当前轮，Engine Core 可以先准备下一轮不依赖当前结果的部分。这能减少空档，但如果有一张卡本身干的活比别的卡多，还得解决负载不均。

<div class="asb-figure-wrap">
<figure class="asb-figure">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：课件第 28 页"><img width="1672" height="920" loading="lazy" src="../public/images/figures/vllm-ascend-inference-optimization/slide-28.png" alt="课件第 28 页" /></button></div>
  <figcaption>课件第 28 页</figcaption>
</figure>
</div>

当路由反复选中同一批专家时，部分卡算完也得等最忙的卡。EPLB 通过重排专家和增加热点副本来分担负载，收益要看最慢 rank 的执行和等待有没有缩短。这和最后一张 Super Kernel 不同：前者在卡之间重新分活，后者在一张卡内减少小任务反复启动。

<div class="asb-figure-wrap">
<figure class="asb-figure">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：课件第 29 页"><img width="1672" height="920" loading="lazy" src="../public/images/figures/vllm-ascend-inference-optimization/slide-29.png" alt="课件第 29 页" /></button></div>
  <figcaption>课件第 29 页</figcaption>
</figure>
</div>

Super Kernel 把一组有依赖的子核放在一个设备端入口下，由任务队列按顺序调用。图里 K1、K2、K3 仍要计算，省的是中间反复启动和调度的间隙。读回前面的 trace，如果瓶颈已经在长算子或卡间通信，就不能指望这一步把那段时间也省掉。
