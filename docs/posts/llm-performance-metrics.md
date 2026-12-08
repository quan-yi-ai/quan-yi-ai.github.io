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

训练报告说「MFU 40%」，推理报告说「TPOT 100 ms/token」，两组数字回答的是不同的问题。前者把实测训练速度折算成每秒模型计算量，再除以硬件理论峰值；后者衡量首 token 之后的平均输出间隔。先对齐分母和计时边界，再比较数字。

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

这是示例，不是某款 GPU 的实测结果。分子按整个训练作业在这一步处理的数据计算，不能把被 TP 或 PP 切开执行的同一份模型工作重复计入。分母要注明精度和峰值口径，例如「BF16 稠密峰值」（不计结构化稀疏加速）；不能因为模型用了 MoE，就拿 GPU 的结构化稀疏峰值当分母。

**模型 FLOPs 不等于硬件实际执行的 FLOPs。** 以 PaLM 的口径为例，MFU 按模型前向和反向所需的计算估算，不把激活重算加到分子；重算花的时间仍算在步耗时里。PaLM 同时报告了计入重算的 HFU（Hardware FLOPs Utilization）。后者更高，不代表重算让训练更快。比较报告时还要对齐计时窗口，比如是否包含优化器更新、是否排除启动与保存 Checkpoint 的步骤。

### Dense 和 MoE 可以用固定目标区间吗？

不能把「Dense 50%–80%、MoE 30%–50%」当成跨模型、硬件和规模的达标线。公开结果可以当参照，但要连配置一起读：PaLM 540B 在 6,144 颗 TPU v4 上按含注意力的口径报告 **46.2% MFU**；Megatron Core 的 MoE Parallel Folding 论文在 H100 上报告 Mixtral 8×22B 最高 **49.3%**、Qwen2-57B-A14B 最高 **39.0%**。这几组配置不同，不适合拿来直接排高低。

MoE 的模型计算量应按实际执行的结构估算：注意力、共享模块、路由与每个 token 激活的专家要按各自口径算，不能把所有路由专家的参数都当作每个 token 都参与计算。专家间的 token 分配不均、小矩阵乘法和跨卡通信会拉长步耗时，可能压低 MFU；但仅看 MFU 不能定位是哪一个慢。比较同一个训练任务，先对齐模型 FLOPs 算法、精度、序列长度、全局 batch 和卡数，再配合看每步耗时、tokens/s；定位瓶颈时再看计算、通信和等待各占多少。

### 训练：扩展线性度和有效训练时间 {#_5-训练-扩展线性度和有效训练时间}

前面的 MFU 看单个训练作业把理论算力变成了多少有效计算。如果要判断增加机器后多做了多少工作，就要换一个分母；若作业因故障暂停，还得计算长时间窗口里真正推进了多久。以相同型号、相同单机配置为基线，扩展效率可以写成 **多机总吞吐 ÷（机器数 × 单机总吞吐）**。如果基线不止一台，机器数应换成相对于基线的资源倍数。线性度接近 100% 表示资源加了多少倍，吞吐也接近增加多少倍；它不表示每张卡接近理论峰值。另一个指标 **有效训练时间占比** 是有效推进时间占总计时窗口的比例，须说明停机、评估、重做和保存的归属。关于训练质量、调优以及服务故障恢复，见[大模型训练与推理的调优和容错](./llm-training-serving-reliability.md)。

## 3. 推理：TTFT 和 TPOT 分别从哪里开始计时？

**TTFT** 从客户端发出请求算到收到首个输出 token。客户端压测的数字通常包含排队、网络、服务端预处理和 Prefill 等，不是 GPU 上的纯 Prefill 时间。对照服务端 TTFT 时，先确认两边计时起点和流式首包的取法一致。

**TPOT** 描述收到首 token 后的平均输出间隔。按 vLLM 在线压测文档的口径，一条请求有至少两个输出 token 时：

$$
\mathrm{TPOT} =
\frac{T_{\mathrm{end}}-\mathrm{TTFT}}{N_{\mathrm{out}}-1}
$$

$T_{\mathrm{end}}$ 是从同一起点计到最后一次有效输出的客户端耗时（取决于压测工具口径），$N_{\mathrm{out}}$ 是输出 token 数。不要把客户端清理连接的时间混进最后一个输出间隔。

假如在 **0.4 秒**时收到首 token，第 **11 个**输出 token 在 **1.2 秒**时收到，且请求此时结束，那么 TTFT 是 **400 ms**，TPOT 是 **80 ms/token**：首 token 之后的 **10 个间隔**合计 **800 ms**。只输出一个 token 时，没有这个区间，不应把它当作一条 TPOT 为零的样本参与平均。

<div align="center" class="asb-figure-wrap" id="request-timing-figure">
<figure class="asb-figure" style="--asb-figure-width: 640px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大插图：客户端请求、首 token 与第 11 个 token 的计时区间"><img width="640" height="306" src="../public/diagrams/llm-metrics-request-timeline.svg" alt="客户端请求、首 token 与第 11 个 token 的计时区间" loading="lazy" /></button></div>
  <figcaption><div align="center">图 1：首 token 在 400 ms 处到达，第 11 个 token 在 1,200 ms 处到达。TPOT 的分母是首个输出之后的 10 个间隔；中间各点仅示意，不是实测。</div></figcaption>
</figure>
</div>

TPOT 是一条请求的平均值，可能掩盖流式输出中间的一次长停顿。要查卡顿，看相邻流式输出的时间间隔；一次输出若包含多个 token，这个间隔不能当成逐 token 到达时间。要看服务总产出，另报所有请求合计的输出 tokens/s。比较两次压测时，至少对齐输入与输出长度分布、到达率或并发、硬件以及缓存冷热，并注明报的是均值还是 P95。想看这些时间具体花在哪，见[从 Prefill、Decode 到 KV Cache](./prefill-decode-kv-cache.md)。

## 4. 推理：怎样估算一次 Decode 迭代的耗时？

前面两个指标从请求侧计时，这里换到引擎内部：**一次调度选出一批请求，这一轮 GPU 要处理多少位置，实测花了多久？** 连续批处理下，每轮参加的请求和位置数都可能变化。单轮耗时不是单请求的 TPOT，也不是端到端吞吐。

这里用 **FLOPs** 表示浮点运算次数，用 **FLOP/s** 表示每秒浮点运算次数。厂商也可能用大写 **FLOPS** 表示速率；有歧义时，直接看有没有「每秒」。峰值和实测速率的单位相同，不是大小写决定哪个是硬件峰值。

若这轮主要受计算限制，可以先估总运算量，再除以这类形状能达到的有效算力：

$$
\begin{aligned}
T_{\mathrm{compute}} &\approx \frac{F_{\mathrm{batch}}}{P_{\mathrm{eff}}},\\
P_{\mathrm{eff}} &= \eta P_{\mathrm{peak}}.
\end{aligned}
$$

其中 $F_{\mathrm{batch}}$ 是本轮运算量，$P_{\mathrm{peak}}$ 是相应精度下的硬件峰值，$\eta$ 是用同类工作负载估计的有效算力占比。若用本轮实测耗时反推 $P_{\mathrm{eff}}$，得到的是事后折算，不是独立的延迟预测。也不宜把 SM 活跃比例、矩阵效率等指标未经定义直接相乘。

例如只看一次固定形状的目标模型验证前向：若普通 Decode 每个请求处理一个新位置，验证一条长度为 $k$ 的草稿时每个请求在常见打包方式下处理 $1+k$ 个位置（一个基准输入加上实际送入验证的草稿），则共有 $B(1+k)$ 个位置。这个近似要求每条请求实际验证长度相同；不同长度按各请求分别求和。有了位置数，可以粗估线性层工作量；注意力还与各请求上下文长度有关，且以上不含 Draft、采样或调度。实际提交的 token 数由接受长度决定，不等于处理的位置数。

举个示意：8 条请求每条验证 4 个草稿位置，目标前向一共处理约 40 个位置。如果估算这一轮为 2 TFLOP，有效算力为 200 TFLOP/s，计算侧估时就是 $2/200=0.01$ 秒，即 **10 ms**。这是计算侧算例，不是实测，也不能直接当成用户的输出间隔。

如果瓶颈是权重和 KV 的访存，就还得估**读取多少字节、能达到多少带宽**。以相同轮次分别算「工作量 ÷ 峰值算力」和「流量 ÷ 峰值带宽」，两者的较大值是理想化的耗时下限，因为计算和搬运有可能重叠，不能把两个下界直接相加。实际效果再看单轮 trace、请求 TPOT 和服务总输出 tokens/s。投机解码的 Draft、Verify 和提交量见[投机解码如何加速 LLM 生成？](./speculative-decoding-guide.md)。

## 参考资料

- [PaLM §4.1：MFU 与 HFU 的计算口径](https://jmlr.org/papers/volume24/22-1144/22-1144.pdf)
- [Megatron Core 论文：MoE Parallel Folding 的训练实测](https://arxiv.org/abs/2504.14960)
- [vLLM Benchmark CLI：客户端延迟指标](https://docs.vllm.ai/en/stable/benchmarking/cli/)
