---
title: "大模型性能指标：MFU、TTFT 与 TPOT 怎么看？"
description: "从训练效率到推理延迟，给出指标的计算口径、可复算例子与对比条件。"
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
  <h1 id="llm-performance-metrics" tabindex="-1">大模型性能指标：MFU、TTFT 与 TPOT 怎么看？</h1>
  <p class="asb-story-subtitle"><strong>训练看算力用了多少，推理看用户等了多久。</strong></p>
</div>

训练报告说「MFU 40%」，推理报告说「TPOT 100 ms」，两组数字回答的是不同的问题。前者用硬件峰值作分母，问训练做模型计算有多快；后者用输出 token 数作分母，问一条请求收到首 token 以后还要等多久。先对齐分母和计时边界，再比较数字。

## 1. 快查

| 指标 | 回答的问题 | 常用单位 |
| --- | --- | --- |
| MFU（Model FLOPs Utilization） | 实测训练速度折算成模型计算量，占硬件理论峰值多少？ | % |
| TTFT（Time to First Token） | 从发出请求到收到首个输出 token 等了多久？ | ms 或 s |
| TPOT（Time per Output Token） | 首个输出 token 之后，平均每多收到一个 token 要多久？ | ms/token |

## 2. 训练：MFU 怎么算？

MFU 先按模型结构估算训练本身需要做多少浮点运算，再用实测步耗时换成每秒模型计算量。用两者和参加这次训练的设备峰值比较：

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

这是示例，不是某款 GPU 的实测结果。分子按整个训练作业在这一步处理的数据计算，不能把被 TP 或 PP 切开执行的同一份模型工作重复计入。分母要注明精度和峰值口径，例如 BF16、无结构化稀疏；不能因为模型用了 MoE，就拿 GPU 的结构化稀疏峰值当分母。

**模型 FLOPs 不等于硬件实际执行的 FLOPs。** 以 PaLM 的口径为例，MFU 按模型前向和反向所需的计算估算，不把激活重算加到分子；重算花的时间仍算在步耗时里。PaLM 同时报告了计入重算的 HFU（Hardware FLOPs Utilization）。后者更高，不代表重算让训练更快。比较报告时还要对齐计时窗口，比如是否包含优化器更新、是否排除启动与保存检查点的步骤。

### Dense 和 MoE 可以用固定目标区间吗？

不能把「Dense 50%–80%、MoE 30%–50%」当成跨模型、硬件和规模的达标线。公开结果可以当参照，但要连配置一起读：PaLM 540B 在 6,144 颗 TPU v4 上按含注意力的口径报告 **46.2% MFU**；Megatron Core 的 MoE Parallel Folding 论文在 H100 上报告 Mixtral 8×22B 最高 **49.3%**、Qwen2-57B-A14B 最高 **39.0%**。这几组配置不同，不适合拿来直接排高低。

MoE 的模型计算量应按实际执行的结构估算：注意力、共享模块、路由与每个 token 激活的专家要按各自口径算，不能把所有路由专家的参数都当作每个 token 都参与计算。专家间的 token 分配不均、小矩阵乘法和跨卡通信会拉长步耗时，可能压低 MFU；但仅看 MFU 不能定位是哪一个慢。比较同一个训练任务，先对齐模型 FLOPs 算法、精度、序列长度、全局 batch 和卡数，再配合看每步耗时、tokens/s；定位瓶颈时再看计算、通信和等待各占多少。

## 3. 推理：TTFT 和 TPOT 分别从哪里开始计时？

**TTFT** 从客户端发出请求算到收到首个输出 token。客户端压测的数字通常包含排队、网络、服务端预处理和 Prefill 等，不是 GPU 上的纯 Prefill 时间。对照服务端 TTFT 时，先确认两边计时起点和流式首包的取法一致。

**TPOT** 描述收到首 token 后的平均输出间隔。按 vLLM 在线压测文档的口径，一条请求有至少两个输出 token 时：

$$
\mathrm{TPOT} =
\frac{T_{\mathrm{end}}-\mathrm{TTFT}}{N_{\mathrm{out}}-1}
$$

$T_{\mathrm{end}}$ 是客户端端到端耗时，$N_{\mathrm{out}}$ 是输出 token 数。

假如在 **0.4 秒**时收到首 token，第 **11 个**输出 token 在 **1.2 秒**时收到，且请求此时结束，那么 TTFT 是 **400 ms**，TPOT 是 **80 ms/token**：首 token 之后的 **10 个间隔**合计 **800 ms**。只输出一个 token 时，没有这个区间，不应把它当作一条 TPOT 为零的样本参与平均。

TPOT 是一条请求的平均值，可能掩盖流式输出中间的一次长停顿。要查卡顿，看相邻 token 的间隔分布；要看服务总产出，另报所有请求合计的输出 tokens/s。比较两次压测时，至少对齐输入与输出长度分布、到达率或并发、硬件以及缓存冷热，并注明报的是均值还是 P95。想看这些时间具体花在哪，见[从 Prefill、Decode 到 KV Cache](./prefill-decode-kv-cache.md)。

## 参考资料

- [PaLM §4.1：MFU 与 HFU 的计算口径](https://jmlr.org/papers/volume24/22-1144/22-1144.pdf)
- [Megatron Core 论文：MoE Parallel Folding 的训练实测](https://arxiv.org/abs/2504.14960)
- [vLLM Benchmark CLI：客户端延迟指标](https://docs.vllm.ai/en/stable/benchmarking/cli/)
