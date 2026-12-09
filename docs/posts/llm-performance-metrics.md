---
title: "大模型性能指标"
description: "大模型训练与推理指标的定义、计算方法和影响因素。"
tags: [training, inference]
sidebar: false
aside: right
outline: [2, 2]
pageClass: asb-reading
editLink: false
lastUpdated: false
---

<div class="asb-story-header">
  <div class="asb-story-breadcrumb"><a href="./index.md">← 返回文章列表</a></div>
  <h1 id="llm-performance-metrics" tabindex="-1">大模型性能指标</h1>
</div>

## 1. 快查

| 指标 | 衡量什么 | 单位 |
| --- | --- | --- |
| <span style="white-space: nowrap; word-break: normal; overflow-wrap: normal">MFU</span> | 实测训练速度折算成模型算力后，占硬件理论峰值的比例 | % |
| <span style="white-space: nowrap; word-break: normal; overflow-wrap: normal">TTFT</span> | 发出请求到收到首个输出 token 的时间 | ms 或 s |
| <span style="white-space: nowrap; word-break: normal; overflow-wrap: normal">TPOT</span> | 首个输出 token 之后，平均每多收到一个 token 的间隔 | ms/token |

## 2. 训练：MFU 怎么算？

**定义。** MFU（Model FLOPs Utilization）衡量模型训练所需的浮点运算量，相对于设备在同一时间内按峰值可完成的运算量。

**怎么算。** 一步的模型 FLOPs ÷（该步实测耗时 × 所有参与设备的峰值 FLOP/s 之和）。

$$
\mathrm{MFU}
=
\frac{F_{\mathrm{step}}}{T_{\mathrm{step}}\,P_{\mathrm{peak}}}
$$

这里 $F_{\mathrm{step}}$ 是每步的模型训练 FLOPs，$T_{\mathrm{step}}$ 是实测步耗时（秒），$P_{\mathrm{peak}}$ 是参与设备的峰值 FLOP/s 之和。

例如 8 张同型号 GPU，每张按所选精度的稠密峰值 **1,000 TFLOP/s** 计。一步的模型训练计算量估算为 **16,000 TFLOP**，实测该步耗时 **5 秒**，那么：

$$
\mathrm{MFU} = \frac{16\,000}{5 \times 8 \times 1\,000}=40\%
$$

**什么会改变读数。** 重算、通信和等待会拉长步耗时；采用 PaLM 的口径时，激活重算不加到 MFU 的分子里，计入重算的是 HFU。MoE 要按每个 token 实际激活的专家估算模型 FLOPs，不能用全部专家参数代替激活量。同一份模型工作不能因为跨 TP/PP 切分而重复计数。比较时注明模型 FLOPs 估算方法、计时窗口和峰值精度（如 BF16 稠密峰值）。Dense 和 MoE 都没有统一的 MFU 达标线。

### 训练：扩展线性度和有效训练时间 {#_5-训练-扩展线性度和有效训练时间}

- **扩展线性度** = 扩容后的总吞吐 ÷（基线总吞吐 × 资源倍数）。2 台扩到 8 台，资源倍数是 4；吞吐涨到原来的 3.2 倍，线性度是 80%。通信和负载不均会影响读数，比较时要说明批大小是否跟着资源扩大。
- **有效训练时间占比** = 实际推进训练的时间 ÷ 总计时窗口。100 小时里有效推进 90 小时，就是 90%。要说明故障重做、评估及保存 Checkpoint 的时间怎么归类。

## 3. 推理：TTFT 和 TPOT 分别从哪里开始计时？

### TTFT：首 token 延迟

**定义与计算。** TTFT（Time to First Token）= 客户端收到首个输出 token 的时刻 − 发出请求的时刻。例如发出请求 0.4 秒后收到首 token，TTFT 就是 400 ms。

**什么会改变读数。** 客户端的 TTFT 可包含网络、排队、预处理和 Prefill。输入变长、队列变长或前缀缓存命中情况变化，读数都可能改变。和服务端数据对比时，先确认两端计时起点相同；首个空包不算首 token。

### TPOT：首 token 之后的平均输出间隔

**定义与计算。** TPOT（Time per Output Token）按请求计算：从收到首 token 到收到最后一个 token 的时间，除以首 token 之后的间隔数。总共输出 $N_{\mathrm{out}}$ 个 token 就有 $N_{\mathrm{out}}-1$ 个间隔：

$$
\mathrm{TPOT}
=
\frac{T_{\mathrm{end}}-\mathrm{TTFT}}{N_{\mathrm{out}}-1}
$$

$T_{\mathrm{end}}$ 和 TTFT 采用同一个计时起点。第 1 个 token 在 0.4 秒到，第 11 个在 1.2 秒到，TPOT = 800 ms ÷ 10 = **80 ms/token**。只输出一个 token 时没有可算的间隔。

<div align="center" class="asb-figure-wrap" id="request-timing-figure">
<figure class="asb-figure" style="--asb-figure-width: 640px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大插图：客户端请求、首 token 与第 11 个 token 的计时区间"><img width="640" height="306" src="../public/diagrams/llm-metrics-request-timeline.svg" alt="客户端请求、首 token 与第 11 个 token 的计时区间" loading="lazy" /></button></div>
  <figcaption><div align="center">图 1：首 token 在 400 ms 处到达，第 11 个 token 在 1,200 ms 处到达。TPOT 的分母是首个输出之后的 10 个间隔；中间各点仅示意，不是实测。</div></figcaption>
</figure>
</div>

**什么会改变读数。** 并发、上下文长度、批处理和调度会改变输出间隔。TPOT 是平均值，可能掩盖中途停顿；若一个流式回包携带多个 token，也不能把回包间隔当成逐 token 的间隔。比较压测结果时注明输出长度分布、并发或到达率，以及报的是均值还是分位数。

## 4. 推理：怎样估算一次 Decode 迭代的耗时？

**定义与计算。** Decode 迭代耗时是引擎完成一轮调度批次的时间。先定清边界：若只测 GPU 前向，用 GPU 事件记录这一轮的开始和结束；若测整个迭代，则要按工具口径注明是否包含调度和采样。它不是单请求的 TPOT。

**估算与变化。** 计算受限时，可用本轮 FLOPs ÷ 同类形状的有效 FLOP/s 粗估。比如 2 TFLOP ÷ 200 TFLOP/s = 10 ms。访存受限时，改看本轮搬运字节数 ÷ 有效带宽。批大小、上下文长度和投机验证实际处理的位置数都会改变工作量；估算值不等同于实测结果。

## 参考资料

- [PaLM §4.1：MFU 与 HFU 的计算口径](https://jmlr.org/papers/volume24/22-1144/22-1144.pdf)
- [Megatron Core 论文：MoE Parallel Folding 的训练实测](https://arxiv.org/abs/2504.14960)
- [vLLM Benchmark CLI：客户端延迟指标](https://docs.vllm.ai/en/stable/benchmarking/cli/)
