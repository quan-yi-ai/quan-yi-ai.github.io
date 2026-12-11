---
title: "大模型性能指标"
description: "从算子、训练到在线推理：常用指标怎么计时、怎么算、怎么比较。"
tags: [training, inference, operators]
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

“慢”可以指一个算子执行时间长、训练每秒处理的有效 token 少，也可以指用户收到首个 token 太晚。三者的计时边界不同。先选要测的对象，再报数据量、时间和资源；否则，即使用的是同一个指标名，也可能在比较不同的东西。

| 层级 | 从哪里取数 | 先看什么 |
| --- | --- | --- |
| 算子 | GPU 事件或 Kernel Profiler，固定形状和精度 | 耗时、有效算力、实测显存带宽 |
| 训练 | 稳态训练日志，按完整优化器步统计 | 有效 token 吞吐、MFU、扩展线性度 |
| 推理 | 压测客户端时间戳和输出 token 计数 | 首 token、输出间隔、尾延迟、满足服务目标的吞吐 |

## 1. 算子：一次 GEMM 怎么测？

以单卡 $C=AB$ 为例，$A$ 为 $M$ 行 $K$ 列，$B$ 为 $K$ 行 $N$ 列。假设 $M=N=K=4096$，A/B/C 都用 BF16 储存，乘法为 BF16、累加为 FP32；不读取旧 C。下面的耗时、搬运量和硬件峰值都是示例，不是实测。

### 耗时与有效算力

先预热，排除首次编译、缓存初始化等开销。在同一条 CUDA stream 上，用两次 CUDA Event 包住一批相同调用，同步结束事件后读时间，再除以调用次数；重复取中位数。直接用 CPU 时间包住异步调用，量到的可能只是提交时间。若用 [Nsight Compute](https://docs.nvidia.com/nsight-compute/ProfilingGuide/) 分析 Kernel，使用其报告的 GPU duration，不要把 Profiler 的重放开销算进 CUDA Event 时间。若调的是包含多个 Kernel 的算子，两端事件要覆盖整条执行路径；多流时，结束事件必须等相关流完成。若只看单一 Kernel，则对齐 Profiler 里的同一 Kernel。

通常把一次乘加计为 2 FLOPs，因此 $F=2MNK$。若一次执行耗时 0.50 ms，则有效算力为：

$$
P = \frac{2\times 4096^3}{0.00050}
  \approx 275\ \mathrm{TFLOP/s}.
$$

它是按数学工作量算出的速率，不是按硬件指令逐条统计的速率。和峰值比较时，使用同一 GPU、同一计算精度的稠密峰值，不拿稀疏峰值或别的 dtype 当分母。

### 字节数、带宽与 Roofline

算法账面上，BF16 每元素 2 字节，读一遍 A 和 B、写一遍 C 共 $2(MK+KN+MN)$ 字节，即 96 MiB。这个数字只说明接口上有多少数据，**不是显存计数器读数**：跨调用的 L2 缓存命中可减少 DRAM 流量，重读和中间结果则可能增加流量。分清两种带宽：

- **有效带宽**：算法字节 ÷ 算子耗时。本例约 201 GB/s，适合拿相同算法和数据量对比。
- **实测 DRAM 带宽**：从 Nsight Compute 的 Memory Workload Analysis 取 DRAM 读和写字节，两者相加后除以同一 Profile 的 Kernel 耗时。假设该次 Profile 记录 120 MiB、耗时也为 0.50 ms，则实测约 252 GB/s。显存带宽利用率（BWU）是该带宽 ÷ 设备显存峰值带宽；若峰值为 2,000 GB/s，则约 12.6%。不要把这个比例与工具直接报告的持续峰值百分比混用。

算术强度是每搬运一字节做多少运算。画 **DRAM Roofline** 时，横轴用同一 Kernel 的 FLOPs ÷ 实测 DRAM 字节，纵轴用 FLOPs ÷ 耗时。这里按数学 FLOPs 计算，横轴约 1,092 FLOP/B；使用 Profiler 自带图表时，按它的硬件计数口径读取。用 $I$ 表示算术强度，$P_{\mathrm{peak}}$ 表示计算峰值，$BW_{\mathrm{peak}}$ 表示 DRAM 带宽峰值，理想上界是：

$$
P_{\mathrm{roof}}=\min\bigl(P_{\mathrm{peak}},\ I\times BW_{\mathrm{peak}}\bigr).
$$

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 740px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：Roofline 带宽斜线、计算平台与转折点"><img width="740" height="324" src="../public/diagrams/roofline-compute-memory.svg" alt="Roofline 带宽斜线、计算平台与转折点" loading="lazy" /></button></div>
  <figcaption><div align="center">转折点等于计算峰值除以带宽，并不是计算强度的上限。</div></figcaption>
</figure>
</div>

若稠密峰值为 1,000 TFLOP/s，本例的带宽上界约 2,184 TFLOP/s，图上较低的是算力上界。但实际只有约 275 TFLOP/s，这不能证明算力已打满；还要看 Tensor Core 管线是否忙、warp 是否可发射、数据是否在等更近的缓存或同步。

### 不达屋顶时看哪些计数器？

在 Nsight Compute 的 Occupancy 看实际驻留 warp 相对上限，在 Scheduler Statistics 看每周期可发射的 warp 和指令发射是否经常空着。若发射槽经常空，再用 Warp State Statistics 追数据依赖、同步或管线等待；如果发射顺畅，单一 stall 占比高不一定是瓶颈。Tensor Core 管线活动率用于判断管线有没有被使用，**不等于**算出来的 TFLOP/s。指标名称和可用计数器依 GPU 与工具版本而变，先用 `ncu --query-metrics` 或工具界面核对。

## 2. 训练：一步实际处理了多少有效工作？

### 每步耗时与有效 token 吞吐

用相邻优化器更新间的稳态墙钟时间统计完整步；保留数据等待、前后向、梯度累积、通信和优化器开销，不取单个 rank 的局部前向时间。连续多步用总计数除以总时间，不从单步吞吐做算术平均。

- **有效 token 吞吐** = 实际非 padding token 数 ÷ 计时窗口（秒）。只想衡量监督工作量时，可另报 **loss mask 有效 token/s**；未参与 loss 的 prompt 仍可能执行前后向，两个数字不能互换。多卡按 DP 的独立样本汇总，同一个 token 不因 TP、PP 或 CP 切分重复计数。
- 例如 2,000 个非 padding token 用 2 s 训练，吞吐为 1,000 token/s；若其中 1,200 个参与 loss，则监督 token 吞吐为 600 token/s。比较时同时保留序列长度分布、padding/packing、有效全局批大小和梯度累积设置。

### MFU 与 HFU

MFU（Model FLOPs Utilization）用理论上的模型训练计算量衡量实测速率：一步的模型 FLOPs ÷（该步实测耗时 × 所有参与设备的峰值 FLOP/s 之和）。

$$
\mathrm{MFU}
=
\frac{F_{\mathrm{step}}}{T_{\mathrm{step}}\,P_{\mathrm{peak}}}
$$

这里 $F_{\mathrm{step}}$ 是一步模型前向和反向 FLOPs 的估算，$T_{\mathrm{step}}$ 是实测步耗时（秒），$P_{\mathrm{peak}}$ 是参与设备按所用精度计算的峰值 FLOP/s 之和。例如 8 张同型号 GPU，每张按所选精度的稠密峰值 **1,000 TFLOP/s** 计。一步的模型训练计算量估算为 **16,000 TFLOP**，实测该步耗时 **5 秒**，那么：

$$
\mathrm{MFU} = \frac{16\,000}{5 \times 8 \times 1\,000}=40\%
$$

分子从模型结构和这一批的实际长度估算，而不是从利用率百分比倒推。对 MoE 按每个 token 激活的专家计算，不能把未激活的专家也算进去；长序列要单独处理注意力随长度增加的工作量。比较时注明 FLOPs 估算口径、padding 是否计入和峰值精度（如 BF16 稠密峰值）。采用 [PaLM 的统计口径](https://jmlr.org/papers/volume24/22-1144/22-1144.pdf)时，激活重算不加到 MFU 分子，计入的是 HFU（Hardware FLOPs Utilization）。例如再执行了 2,000 TFLOP 的重算，在上述同一步时间内，HFU 为 45%；这不表示有效训练更快。HFU 也不是 Profiler 的 Tensor Core 活动率。通信、等待和重算都会让实际训练耗时变化，Dense 和 MoE 都没有统一的 MFU 达标线。

### 训练：扩展线性度和有效训练时间 {#_5-训练-扩展线性度和有效训练时间}

- **扩展线性度** = 扩容后的总吞吐 ÷（基线总吞吐 × 资源倍数）。2 台扩到 8 台，资源倍数是 4；吞吐涨到原来的 3.2 倍，线性度是 80%。通信和负载不均会影响读数，比较时要说明是保持全局批大小，还是随资源增加全局批大小。
- **有效训练时间占比** = 实际推进训练的时间 ÷ 总计时窗口。100 小时里有效推进 90 小时，就是 90%。要说明故障重做、评估及保存 Checkpoint 的时间怎么归类。
- **峰值显存**：在相同稳态窗口重置框架峰值统计，取各 rank 的 peak allocated、peak reserved，再分别取最大值（GiB）。allocated 是框架分配器统计的活跃分配，reserved 包含分配器缓存；其他进程和框架分配器之外的用量要看设备统计，不能和这两个数字直接混比。

## 3. 推理：TTFT 和 TPOT 分别从哪里开始计时？

### TTFT：首 token 延迟

**定义与计算。** TTFT（Time to First Token）= 客户端收到首个输出 token 的时刻 − 发出请求的时刻。例如发出请求 0.4 秒后收到首 token，TTFT 就是 400 ms。

**什么会改变读数。** 客户端的 TTFT 可包含网络、排队、预处理和 Prefill。输入变长、队列变长或前缀缓存命中情况变化，读数都可能改变。和服务端数据对比时，先核对起止事件：引擎开始处理请求、产出首 token，不等于客户端发出请求、收到首个有效输出。首个空包不算首 token。

### TPOT：首 token 之后的平均输出间隔

**定义与计算。** TPOT（Time per Output Token）按请求计算：从收到首 token 到收到最后一个输出 token 的时间，除以首 token 之后的间隔数。总共输出 $N_{\mathrm{out}}$ 个 token 就有 $N_{\mathrm{out}}-1$ 个间隔：

$$
\mathrm{TPOT}
=
\frac{T_{\mathrm{end}}-\mathrm{TTFT}}{N_{\mathrm{out}}-1}
$$

$T_{\mathrm{end}}$ 是从同一个发请求起点到收到末个输出 token 的耗时，不含其后的结束标记或连接关闭。第 1 个 token 在 0.4 秒到，第 11 个在 1.2 秒到，TPOT = 800 ms ÷ 10 = **80 ms/token**。只输出一个 token 时没有可算的间隔。

<div align="center" class="asb-figure-wrap" id="request-timing-figure">
<figure class="asb-figure" style="--asb-figure-width: 640px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大插图：客户端请求、首 token 与第 11 个 token 的计时区间"><img width="640" height="306" src="../public/diagrams/llm-metrics-request-timeline.svg" alt="客户端请求、首 token 与第 11 个 token 的计时区间" loading="lazy" /></button></div>
  <figcaption><div align="center">图 1：首 token 在 400 ms 处到达，第 11 个 token 在 1,200 ms 处到达。TPOT 的分母是首个输出之后的 10 个间隔；中间各点仅示意，不是实测。</div></figcaption>
</figure>
</div>

**什么会改变读数。** 并发、上下文长度、批处理和调度会改变输出间隔。TPOT 是平均值，可能掩盖中途停顿；若一个流式回包携带多个 token，也不能把回包间隔当成逐 token 的间隔。比较压测结果时注明输出长度分布、并发或到达率，以及报的是均值还是分位数。

### ITL、端到端尾延迟与吞吐

- **ITL**（Inter-Token Latency）：相邻两个输出 token 的到达时间差。收集所有可观测间隔，取 P50、P99，能暴露平均 TPOT 看不出的停顿。流式接口若一个回包带多个 token，就如实标注测的是回包间隔；只有拿到逐 token 时间戳，才能报逐 token ITL。单 token 请求没有此指标。
- **端到端延迟**：从发出请求到该请求完成。按请求分别计时，再对成功请求的耗时取 P50/P99，同时报失败/超时率。若接口以收到末个 token 为完成，需明示；若选择收到流结束信号为完成，端到端延迟可以大于上述 $T_{\mathrm{end}}$。
- **单请求输出速度（首 token 之后）** = $(N_{\mathrm{out}}-1)/(T_{\mathrm{end}}-\mathrm{TTFT})$。从客户端拿首、末 token 的时间与最终输出计数；对同一请求，它就是以秒计的 TPOT 的倒数。沿用上面的 11 个 token：10 ÷ 0.8 = **12.5 token/s**。比较多请求时，注明是逐请求算速度后取分位数，还是把全部间隔数与时长分别求和，不能直接用平均 TPOT 的倒数代替前者。
- **服务总输出吞吐** = 所有请求在同一测量窗口内输出的 token 数之和 ÷ 窗口墙钟时间。例如 10 秒内并发请求共输出 3,000 个 token，就是 **300 token/s**；不能拿各请求耗时相加当分母。**总 token 吞吐**另计入输入 token，不等于实际重算量。报告窗口、失败请求口径和并发或到达率。
- **[SLO goodput](https://docs.vllm.ai/en/stable/cli/bench/serve/)**（SLO 即服务目标）= 同时满足所有服务目标的成功请求数 ÷ 同一时长。例：10 s 完成 100 个请求，85 个同时满足首 token ≤ 500 ms、TPOT ≤ 80 ms/token，那么请求吞吐为 10 req/s，goodput 为 8.5 req/s。明确单 token 请求如何参与含 TPOT 的 SLO，不能把两个各自满足阈值的请求比例相乘。

提高请求到达率时，ITL 可以先变长，TTFT 到接近饱和才陡升。压测不能只看单一指标：同一个压测点要同时读首 token 延迟、输出间隔和实际吞吐，再用请求目标判断可承受的负载。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 820px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：请求速率变化下的 TTFT、NTPOT 和 ITL"><picture data-full-figure><source media="(max-width: 640px)" srcset="../public/images/figures/inference-perf-latency-qps-mobile.png" width="733" height="1587" /><img width="2100" height="600" src="../public/images/figures/inference-perf-latency-qps.png" alt="三张原图分别对照所设请求速率与平均 TTFT、标准化每输出 token 时间、平均 ITL；ITL 先缓升，TTFT 在高负载处陡升" loading="lazy" /></picture></button></div>
  <figcaption><div align="center">图 2：横轴是压测设定的请求速率，不是服务实际完成率。左图是平均 TTFT，右图是平均 ITL；中图是 Inference Perf 的 NTPOT，不是前文定义的 TPOT。本次对照使用 Llama 3.1 8B、H100 和 vLLM 0.11.0，不把图中转折点当成通用容量。<a href="https://doi.org/10.21105/joss.10314">Chandrasekar 等，Inference Perf</a>，<a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>。</div></figcaption>
</figure>
</div>

### 投机解码加速多少，怎么测？

开关投机的 A/B 使用相同目标模型、硬件、请求集、采样参数和并发；说明输出长度和前缀缓存是否对齐。**看一条请求生成有多快**，报单请求输出速度或 TPOT；**看这套服务能多接多少负载**，报总输出吞吐和延迟目标下的 goodput。TTFT 单列，只统计客户端最终收到的输出，不把被拒绝、未验证的草稿或内部回滚计入。比如同样是首 token 之后的 300 个输出，6 秒降到 4 秒，速度是 50 → 75 token/s，即 **1.5×**，而耗时下降约 **33%**。

若要定位原因，再读引擎计数：**草稿接受率** = 接受的草稿 token 数 ÷ 实际提出的草稿 token 数（注明裁剪后是否仅以送验候选为分母）；**平均通过的草稿长度** = 接受的草稿 token 数 ÷ 验证轮数。[vLLM 的 `mean_acceptance_length`](https://docs.vllm.ai/en/latest/features/speculative_decoding/acceptance_metrics/#response-fields) 在这项比值上再加 1，计入每轮目标模型补出的 token。若统计最终发给用户的 token，还要注明停止条件的截断如何计入。这些解释为什么变快，不是速度本身。见[投机解码的分类与实测](./speculative-decoding-guide.md)。

## 4. 推理：怎样估算一次 Decode 迭代的耗时？

Decode 迭代耗时是引擎完成一轮调度批次的时间。若只测 GPU 前向，用 GPU 事件记录这一轮的开始和结束；若测整个迭代，则注明是否包含调度和采样。它不是单请求的 TPOT：请求可能跳过一轮调度，投机解码还可能在一轮提交多个 token。

计算受限时，可用本轮 FLOPs ÷ 同类形状的有效 FLOP/s 粗估。比如 2 TFLOP ÷ 200 TFLOP/s = 10 ms。访存受限时，看同一内存层级的实际搬运字节数 ÷ 有效带宽。批大小、上下文长度和投机验证实际处理的位置数都会改变工作量；估算值不等同于实测结果。

## 5. 怎么让两次测试可比？

先固定硬件、软件版本、精度和配置，再确定预热与计时窗口。算子测试固定张量形状、布局及缓存状态；训练固定模型、序列长度分布和有效全局批大小；服务压测使用相同的请求集、并发或到达率、输出长度、缓存与投机配置。吞吐用总工作量除以总时长，分位数从单条记录算，不把各卡或各轮的 P99 再求平均。至少保留原始时间、计数和失败数，方便定位两个数字为什么不同。用 vLLM 压测时，可加 `--percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,99 --goodput ttft:500 tpot:80`。
