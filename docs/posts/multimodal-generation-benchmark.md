---
title: 多模态文生图性能基准：如何测量 AR、DiT 与 VAE？
description: 从 AR+DiT+VAE 混合流水线出发，设计阶段级 Profiling、离线/在线 Benchmark、负载 Sweep 和可复现的性能报告。
sidebar: false
aside: right
outline: [2, 2]
pageClass: asb-reading
editLink: false
lastUpdated: false
tags: [inference]
---

<div class="asb-story-header">
  <div class="asb-story-breadcrumb"><a href="./index.md">← 返回文章列表</a></div>
  <h1 id="multimodal-generation-benchmark" tabindex="-1">多模态文生图性能基准：如何测量 AR、DiT 与 VAE？</h1>
</div>

MammothModa2 的一组历史测量里，单张 A800、1024×1024、并发 1，把去噪从 50 步减到 25 步，客户端平均请求时间只从 **96.3 秒降到 85.2 秒**。步数减半，用户只少等 11.1 秒。要找剩下的时间去哪了，得把这一张图从请求入队一直跟到编码回包。

## 一、为什么文生图 Benchmark 需要拆分阶段？

在这个例子里，AR 生成后续阶段所需的 token 或条件，DiT 对潜变量逐步去噪，VAE 再将潜变量解码成图像。图像编码和响应发送由服务层处理。

<strong>Prompt → AR Conditioning / Token Generation → DiT Denoising → VAE Decode → Image Encoding → Serving Response。</strong>

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure asb-figure--cover" style="--asb-figure-width: 720px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大文生图分阶段性能链路"><img width="720" height="341" src="../public/diagrams/multimodal-benchmark-stages.svg" alt="AR、DiT、VAE、Serving 阶段的性能测量范围" /></button></div>
  <figcaption><div align="center">测量范围应覆盖 AR、DiT、VAE 与服务层之间的数据交付和同步开销。</div></figcaption>
</figure>
</div>

先看这份历史报告的两组记录。去噪步数减半，AR 的工作却还在。另一组分段计时也指向 AR 是优先要查的阶段，但这两份记录不是同一条 trace，不能拼成一个请求的耗时明细。

| 原报告测了什么 | 结果 | 能说明什么 |
| --- | --- | --- |
| 客户端：单张 A800-SXM4 80 GB，1024×1024，50 步去噪，并发 1 | 平均端到端延迟 96.3 秒 | 从客户端发起这次测量，到收完并解析 HTTP 回包。不是单独的 GPU 时间，也不包括客户端把 base64 解码成图像。 |
| 服务端：另一组覆盖多个测试配置的分阶段统计，取同样分辨率与并发条件的记录 | AR 约 78.9 秒，DiT 阶段约 17.2 秒，AR 约占这组阶段合计的 82% | 这组记录的主要耗时在 AR；DiT 阶段计时不等于 50 步去噪算子的纯计算。不能拿 96.3 减 96.1 推出 HTTP 或调度开销。 |

知道哪段是主要候选瓶颈后，再看该阶段有哪些变量值得量：

<table align="center">
<thead>
<tr>
<th>Stage</th>
<th>代表性工作负载</th>
<th>需要重点观察</th>
</tr>
</thead>
<tbody>
<tr>
<td>AR</td>
<td>自回归生成 token 或条件表示</td>
<td>Prefill、Decode、KV Cache 与组批</td>
</tr>
<tr>
<td>DiT</td>
<td>反复运行 Transformer，更新带噪潜变量</td>
<td>去噪步数、输入形状、Attention 与设备执行开销</td>
</tr>
<tr>
<td>VAE</td>
<td>把潜变量解码成像素</td>
<td>卷积、上采样及其显存峰值</td>
</tr>
<tr>
<td>Serving</td>
<td>数据路由、图片编码与响应</td>
<td>排队、序列化和网络返回</td>
</tr>
</tbody>
</table>

不能把各阶段的 GPU 算子耗时之和直接当成端到端延迟。排队和数据搬运会增加等待；多个阶段重叠时，其耗时也不能直接相加。要找的是一条请求从进入服务到返回结果必须经过的关键路径。

## 二、怎样正确测量 Stage Latency？

一个常见错误是把 Python 中两次 `time.time()` 的差当作 GPU Kernel 时间。CUDA / NPU 等设备计算可能是异步执行的：CPU API 返回不等于设备已完成任务。

如果要解释上面的 11.1 秒，客户端计时用来确认用户实际少等了多久；服务端和设备计时才用来判断少等的是去噪、排队，还是阶段间交接。三把尺子的起止点不同：

<strong>GPU Kernel / Stage 计算时间</strong>：选择设备 Event 或适当的 Profiler，明确同步边界，避免在每个微小 Kernel 后随意全设备同步改变负载。

<strong>服务端请求耗时</strong>：在同一服务端用单调时钟记录收到请求到交付最终响应的时间，覆盖服务端排队、计算、跨 Stage 搬运和编码。报告中注明「交付」是写入响应还是刷新最后一个字节。

<strong>客户端端到端延迟</strong>：在发压客户端用单调时钟记录实际发出请求到读完最终响应的时间，覆盖网络往返和服务端处理。若发送前存在发压队列，将其等待时间单独记录。

<strong>阶段跨设备等待</strong>：用同一请求 ID 关联发送、接收及开始消费的事件。只有时间戳来自同一时钟，或已经过跨设备时钟对齐，才能直接用两端时间戳相减；否则分别报告各端可测的传输和排队区间。

如果某两个 Stage 可并行重叠，不能直接把各阶段单独测量值相加当作请求端到端延迟。

下图把 CPU 提交与设备执行放在同一条概念时间轴上。设备上的 Event 必须放在需要测量的工作两侧，并在读取结果前确保其完成；多 Stream 还需要覆盖相应依赖。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 800px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：CPU 提交、设备 Event 与服务端和客户端的计时边界"><img width="800" height="436" src="../public/diagrams/benchmark-async-timing.svg" alt="CPU 提交、设备 Event 与服务端和客户端的计时边界" loading="lazy" /></button></div>
  <figcaption><div align="center">设备 Event 记录 Stream 内的执行区间。服务端到响应交付为止，客户端到读完响应为止。各自使用同一侧的时钟计算耗时。</div></figcaption>
</figure>
</div>

## 三、建立一个有辨识力的负载矩阵

如果只改去噪步数，测到的是那一组分辨率、提示词和并发下的效果。换成更大的图，瓶颈可能转到 VAE 或显存；服务收到更多请求，耗时又可能主要花在排队。负载矩阵就是把这些变量分开测：

1. <strong>输出分辨率</strong>：不同尺寸影响 DiT Latent Token 数、VAE 解码内存与像素处理成本。
2. <strong>去噪迭代步数</strong>：DiT Stage 的多次迭代可能对延迟近似线性贡献，但具体实现还受到缓存/图优化等影响。
3. <strong>Prompt 长度和模型生成参数</strong>：影响 AR Prefill 和 Decode。
4. <strong>并发请求数</strong>：改变排队、组批和 GPU 利用率。固定并发与固定到达率是两种不同的发压方法，横向对比应使用相同的负载模式。

此外还应固定 Seed / Sampling 选项、模型权重、Precision、硬件、Runtime Version、Cache Warmup、图形捕获与 Power State。否则很难将 A/B 测量差异归因到某项代码修改。

### 哪些指标值得保留？

<table align="center">
<thead>
<tr>
<th>指标</th>
<th>用途</th>
</tr>
</thead>
<tbody>
<tr>
<td>客户端端到端 p50 / p95 / p99</td>
<td>客户端观测的典型延迟和尾延迟</td>
</tr>
<tr>
<td>服务端请求耗时 p50 / p95 / p99</td>
<td>服务端排队、执行和响应交付的总体耗时</td>
</tr>
<tr>
<td>Stage AR / DiT / VAE Latency</td>
<td>对比不同模型阶段的成本</td>
</tr>
<tr>
<td>Requests/s 或 Images/s</td>
<td>稳态总体吞吐</td>
</tr>
<tr>
<td>Queue Time</td>
<td>观察排队与 Batch 形成</td>
</tr>
<tr>
<td>GPU HBM / 主机内存峰值</td>
<td>识别尺寸与并发导致的内存风险</td>
</tr>
<tr>
<td>GPU Kernel Launch 数</td>
<td>判断是否存在 Launch-Heavy 小算子</td>
</tr>
<tr>
<td>同步和复制时间</td>
<td>检查跨 Stage 传输的隐含成本</td>
</tr>
</tbody>
</table>

## 四、离线与在线 Benchmark 不可混用

即使测的是同一组分辨率和去噪步数，从代码里直接跑生成，与让用户端通过 HTTP 发出请求，时间轴也不是一回事。解释局部变化时可以用离线测量，判断用户实际少等多久则要回到在线口径。

<strong>离线生成</strong>通常用于隔离单模型或单 Stage 的执行开销，适合找出固定形状下的 Kernel 瓶颈。

<strong>在线 Serving</strong>同时记录两套时间。服务端覆盖请求入队、调度、跨 Stage Connector 和响应编码，客户端测到最终响应读完。即使离线 Kernel 更快，客户端 p95 仍可能受 AR、排队或网络限制。

比较两套数据时应明确各自的起止时间戳，避免把不同口径的“Latency”放进同一张表里。

## 五、一次 A/B 优化实验应长什么样？

回到开头，即使确认 DiT 是变快的那一段，也还不能把整条请求的改善归给某个算子。假设优化目标是 DiT Stage 的一段 Attention Kernel，可以这样做 A/B：

<strong>Baseline</strong>：固定模型、生成参数和硬件，执行足够预热和多轮测量，记录分阶段耗时、端到端耗时与显存。

<strong>Variant</strong>：仅改变目标 Kernel 或编译选项，其余条件保持一致。验证数值正确性与输出质量在约定范围内。

<strong>分析</strong>：先看 DiT Stage 是否出现稳定收益；再看 Stage 占端到端 Critical Path 的比例；最后看不同并发与分辨率下的 p50/p95 和吞吐是否同步改善。

如果 DiT Latency 减少而总体吞吐不变，需要检查是否存在 AR Stage、VAE、队列或资源竞争造成的新瓶颈。不要将局部加速比例直接换算为全链路加速比例。

## 六、Profiling 的正确性与成本

上述对比需要先确认观测手段没有改变被测对象。Profiler 本身可能改变调度、同步和缓存行为。应该将短期高精度 Profiling 与长期低开销生产指标区分开，比较 Profiling 开启和关闭时的性能差异，并记录具体工具版本。

对于真实项目，报告中至少需要留下配置文件、Commit SHA、环境、模型版本、样本输入、测量脚本、Warmup 次数与原始数据。只有可复现的 Baseline，才能支撑后续优化的真实 A/B 对比。

## 七、用 MammothModa2 对齐两套计时口径

用前面的测量边界回看 96.3 秒和 85.2 秒，就能知道为什么不能用去噪步数之比直接推端到端耗时。MammothModa2 的旧版在线文生图路径可以拆成：**HTTP 请求接入 → 构造并调度生成请求 → AR 生成视觉条件 → 传给 DiT 去噪 → VAE 解码 → 编码并返回图像**。部署 YAML 声明各阶段使用什么配置；服务启动时解析配置、拉起引擎和准备 HTTP 接口，跑过真实请求预热后，才开始下面这组计时。**启动开销不计入这次稳态请求延迟**，所以不必把启动命令抄进结果分析。

请求到达后，HTTP 解析、构造请求、排队和调度仍然可能发生；这些是请求路径上的服务开销。AR 和 DiT 则是模型计算与阶段交接的主体。要把两类开销拆开，应用同一请求的 ID 关联时间点，在相同或已对齐的时钟下比较；不要把一个包含全部阶段的 Handler 耗时，再和它内部的 GPU 耗时相加。

那张表里的两份记录不能拼成一条时间线：服务端的 78.9 秒与 17.2 秒来自单独一组统计，不是客户端那笔 96.3 秒请求的内部打点。要查网络或调度耗时，得在同一次请求上把这些边界打出来。

同一报告的步数扫描还给出一个直观结果：并发 1、1024×1024 下，把 DiT 从 50 步减到 25 步，客户端均值从 96.3 秒降到 85.2 秒，并没有减半。改变的是去噪步数，不是整条链路的一半；这组数据也没有证明两种步数的图像质量等价。

这是 **PR #7293 报告里的历史部署口径**，它的适配修复和基准记录不等于一次经证明的性能加速。后来 DiT 运行路径另有迁移，比较新旧部署时要在同一口径下重测。

[公开基准报告及测量条件](https://github.com/vllm-project/vllm-omni/blob/65f5a1d5b32e3d51b5dd2e758bcfb7e9dbfc2c24/benchmarks/diffusion/performance_dashboard/mammoth_moda2_serving_performance.md#L96-L154) · [客户端计时代码](https://github.com/vllm-project/vllm-omni/blob/65f5a1d5b32e3d51b5dd2e758bcfb7e9dbfc2c24/benchmarks/diffusion/backends.py#L265-L322)

## 八、总结

如果再跑一遍这组 50 步和 25 步的对照，我会在每条请求上同时记录客户端回包、AR 完成、DiT 起止和编码结束，并固定分辨率、并发和预热状态。这样才能知道 11.1 秒主要省在哪一段；图像质量要另做对照，不能从延迟里推出来。

## 参考资料

[vLLM-Omni](https://github.com/vllm-project/vllm-omni) · [PyTorch Profiler](https://docs.pytorch.org/docs/stable/profiler.html) · [CUDA Events](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__EVENT.html)

MammothModa2 的数字来自公开报告中的历史配置，用来说明计时边界，不代表当前版本、其他硬件或其他请求负载的性能。
