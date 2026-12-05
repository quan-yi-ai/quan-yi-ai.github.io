---
title: SGLang 服务启动日志详解：从权重加载到 CUDA Graph 与 KV Cache
description: 以 Qwen3-0.6B 在 RTX 5090 上的一次 SGLang 启动记录为例，分析模型加载、KV Cache 分配、Graph 捕获、调度器初始化与离线加载故障。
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
  <h1 id="sglang-startup-logs" tabindex="-1">SGLang 服务启动日志详解：从权重加载到 CUDA Graph 与 KV Cache</h1>
  <p class="asb-story-subtitle"><strong>用一份真实启动日志理解推理服务的资源与执行初始化</strong></p>
</div>

SGLang 加载权重之后，还要为请求分配 KV Cache、捕获 CUDA Graph 并启动调度器。下面沿 2026 年 9 月 8 日的一份单卡日志，看这些步骤怎样反映在启动时间和显存占用上。环境是 <strong>RTX 5090（32 GB）</strong> 和 <strong>Qwen/Qwen3-0.6B</strong>。

```bash
sglang serve --model-path Qwen/Qwen3-0.6B \
  --host 0.0.0.0 --port 30000
```

下文的耗时与显存数字以这次运行的设备、模型和软件配置为准。

## 一、从启动过程看 SGLang 的主要工作

下面按日志走一遍启动过程：先确认生效配置，再看权重和 KV Cache 各用了多少显存，最后区分 Graph 捕获完成、HTTP 开始监听以及首条请求真正跑通。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure asb-figure--cover" style="--asb-figure-width: 730px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大 SGLang 启动阶段图"><img width="730" height="437" src="../public/diagrams/sglang-startup-stages.svg" alt="SGLang 配置、Distributed、权重、KV Cache、CUDA Graph 和 HTTP 服务初始化" /></button></div>
  <figcaption><div align="center">启动阶段之间存在依赖，但细节和顺序受版本、执行后端与功能开关影响。</div></figcaption>
</figure>
</div>

可以粗略将运行时职责分为三部分：Tokenizer Manager 接收请求并把输入转成 token；Scheduler 负责请求调度和组批，再交给执行侧运行模型；Detokenizer Manager 把生成的 token 转回文本。并不是每个日志行都能直接对应一个独立的 OS 进程或一个固定组件。

## 二、参数解析：实际运行配置比命令行更重要

日志一开始显示：

```text
[20:51:24] Attention backend not specified.
             Use flashinfer backend by default.
[20:51:25] server_args={'model_path': 'Qwen/Qwen3-0.6B', ...}
```

这里有两个重要信息。首先，未指定 Attention Backend 时，当时版本和环境选择了 FlashInfer；<strong>这不是所有 GPU、模型或新版 SGLang 都必然选择 FlashInfer 的保证</strong>。其次，`server_args` 记录最终生效的配置，应该比“我以为命令行参数是什么”更值得信任。

本次日志中有以下参数：

<table align="center">
<thead>
<tr><th scope="col">参数</th><th scope="col">日志值与含义</th></tr>
</thead>
<tbody>
<tr><th scope="row"><code>mem_fraction_static</code></th><td><code>0.874</code><br />约束模型权重与 KV Cache 池的总显存预算</td></tr>
<tr><th scope="row"><code>context_len</code></th><td><code>40960</code><br />模型配置与运行时约束下的上下文长度</td></tr>
<tr><th scope="row"><code>chunked_prefill_size</code></th><td><code>2048</code><br />Chunked Prefill 切分规模</td></tr>
<tr><th scope="row"><code>max_running_requests</code></th><td><code>3001</code><br />调度层的配置上限，不等于 GPU 真能同时容纳这么多长请求</td></tr>
<tr><th scope="row"><code>schedule_policy</code></th><td><code>fcfs</code><br />FCFS（First Come, First Served，先到先服务）是一种请求调度策略。</td></tr>
</tbody>
</table>

启动时还检测到了模型对应的 Reasoning / Tool Parser 配置，使后续服务能够处理适当的生成与解析语义。

## 三、Distributed 初始化和权重加载

日志中的分布式初始化片段：

```text
[20:51:33] Init torch distributed begin.
[20:51:33] Init torch distributed ends.
             elapsed=0.11 s, mem usage=0.08 GB
```

即使单卡部署，运行时也可能沿统一的分布式初始化路径准备相关通信与执行组件。这并不意味着单卡必须发生跨 GPU AllReduce，而是说明软件将单卡视为可扩展分布式运行时的一种配置。

模型权重阶段的日志显示：

```text
[20:51:34] Load weight begin. avail mem=30.71 GB
[20:51:34] Found local HF snapshot ... skipping download.
[20:51:34] Load weight end. elapsed=0.34 s,
             type=Qwen3ForCausalLM,
             avail mem=29.53 GB, mem usage=1.18 GB.
```

在该次运行中，权重加载阶段约 <strong>0.34 秒</strong>，记录的显存变化与 0.6B 参数规模和 BF16 存储量级相符。但不能把它直接解释成“任意 0.6B 模型都能在 0.34 秒内加载”：本地 Snapshot、文件格式、权重切片、磁盘缓存和初始化逻辑都会影响耗时。

本次还有 `Parameter lm_head.weight not found in params_dict` 相关日志，服务仍继续运行。在共享输出层/Embedding 权重的模型上，这可能是预期行为；<strong>遇到相同文本应当结合模型结构和后续权重校验判断</strong>，不能把这一告警一概视为永远可忽略。

## 四、KV Cache 分配：为什么它比模型权重更占显存？

先把权重与 KV Cache 分开看。权重随模型加载，KV Cache 则由运行时按显存预算预留，用于保存请求的历史信息。这次启动的分配日志如下：

```text
[20:51:35] KV Cache is allocated.
             dtype: torch.bfloat16, #tokens: 240120,
             K size: 12.82 GB, V size: 12.82 GB
[20:51:35] Memory pool end. avail mem=3.36 GB
```

也就是说，日志记录的 K 与 V Cache 各约 <strong>12.82 GB</strong>，合计约 <strong>25.64 GB</strong>；与权重的 1.18 GB 相比，KV Cache 占了明显更大的显存比例。用[模型配置](https://huggingface.co/Qwen/Qwen3-0.6B/blob/167b8104f88905a951069f5f95f9776908da5f68/config.json)也能核对这个量级：28 层、每层 8 个 KV 头、每头 128 个元素、BF16 每元素 2 字节。每个 token 的 K 或 V 都约占 56 KiB，乘上 240,120 个槽位，K、V 各约 12.82 GiB，吻合日志中标成 `GB` 的数值。这只是 KV 数据的估算，不包括显存池外的临时缓冲。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure asb-figure--cover" style="--asb-figure-width: 630px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大 SGLang 显存账本"><img width="630" height="279" src="../public/diagrams/sglang-gpu-budget.svg" alt="日志中模型权重、KV Cache K/V 和其他显存资源的占用关系" loading="lazy" /></button></div>
  <figcaption><div align="center">数字来自这次 RTX 5090 启动记录，不是 SGLang 通用的显存划分比例。</div></figcaption>
</figure>
</div>

### 240120 个 Token 等于 240120 个并发请求吗？

`#tokens: 240120` 记录的是 KV Cache 可容纳的 token 数。比如请求的历史有上千个 token，就会占用相应的缓存位置；共享前缀时，一部分位置又可以被多个请求复用。实际并发还要看请求长度、调度上限和运行所需的显存。

同理，`max_running_requests=3001` 是调度配置上限，不等于 3001 条请求都能在内存和算力条件下同时执行。

`mem_fraction_static` 也不是一个能把静态显存精确拆成全部项目的万能公式。想核算真实显存预算，需要同时测量权重、KV Pool、CUDA Graph Workspace、运行时其他 Buffer 与剩余显存。

## 五、CUDA Graph Capture：为什么启动时要运行很多遍模型？

日志中的 Graph Capture 片段：

```text
[20:51:36] Capture target prefill CUDA graph begin.
             backend=breakable, num_tokens=[4, 8, ..., 2048]
[20:51:39] Capture target prefill CUDA graph end.
             elapsed=3.81 s

[20:51:39] Capture target decode CUDA graph begin.
             backend=full, num_tokens_per_req=1,
             bs=[1, 2, 4, 8, 12, 16, 24]
[20:51:40] Capture target decode CUDA graph end.
             elapsed=0.82 s
```

CUDA Graph 允许将适用的 GPU 调用序列捕获后重复 Replay，从而减少重复启动大量 Kernel 的 CPU 提交开销。特别是在短序列 Decode 或小 Batch 下，这类开销有可能占据较大比例。

本次配置对 Prefill 捕获了多档 Token Shape，对 Decode 捕获了多档 Batch Size。<strong>具体形状列表是该运行的配置结果</strong>；不同版本、模型、显存预算与执行模式可能采用不同的 Graph 策略。

CUDA Graph 的重要限制包括设备地址稳定、可捕获操作集合、Buffer 生命周期和某些动态形状问题。Graph Capture 成功也不能直接推出推理吞吐提升了固定倍数，需要在相同真实负载上比较 Graph On/Off。

## 六、Scheduler、Radix Cache 与启动就绪

完成缓存和 Graph 初始化后，日志包含：

```text
max_total_num_tokens=240120,
chunked_prefill_size=2048,
max_prefill_tokens=16384,
max_running_requests=3001
Init Unified Radix Cache...
```

`max_total_num_tokens` 与上文 KV Cache 容量对应，是调度资源预算的重要依据。Radix / Prefix Cache 管理可复用的历史 KV 前缀，让具有相同前缀的后续请求有机会避免重复计算；但命中率取决于真实请求分布，不能仅凭打开 Cache 就保证加速。

HTTP 服务随后开始监听并完成启动检查：

```text
[20:51:41] Uvicorn running on http://0.0.0.0:30000
[20:51:42] GET /model_info ... 200 OK
[20:51:42] POST /generate ... 200 OK
[20:51:42] The server is fired up and ready to roll!
```

这里最有价值的是把<strong>端口已经监听</strong>与<strong>模型请求真的能够被服务处理</strong>区分开。前者只说明 Web Server 启动，后者还需要模型执行和必要的调度初始化成功。部分启动脚本会进行内部预热或探活请求，具体做法依赖版本。

## 七、Hugging Face 网络错误为何会拖慢冷启动？

上面是一条成功启动的路径。若服务卡在加载权重之前，先确认它是在等网络响应，还是在等本地模型文件。

这份材料记录了一个典型的环境问题：模型权重已经位于本地缓存，但 Model ID 仍触发远端配置探测或缓存元数据请求。在网络不可达时，某些可选请求失败可以被跳过，某些带重试的 HEAD 请求则可能明显延长启动时间。

本次排查采用了：

```bash
export HF_HUB_OFFLINE=1
```

在缓存文件完整的情况下，Hugging Face 离线模式可以阻止部分远程 Hub 查询，使加载逻辑直接使用本地资源。但<strong>如果缺少必要的权重文件、Tokenizer 或配置，离线模式不能补下载，启动会失败</strong>。因此它适用于已有完整本地模型资源、网络访问不稳定的场景，不是所有启动故障的通用解决方案。

另一种方式是使用真实存在的本地模型目录作为 `--model-path`，并确认相关子文件完整。

## 八、看到这些日志时，应该怎么判断？

<table align="center">
<thead>
<tr><th scope="col">日志现象</th><th scope="col">判断方法</th></tr>
</thead>
<tbody>
<tr><th scope="row">Attention Backend 自动选择</th><td><strong>先查：</strong>实际设备与后端支持。<br /><strong>不能据此断定：</strong>所有版本都使用相同 Backend。</td></tr>
<tr><th scope="row"><code>lm_head.weight</code> 缺失提示</th><td><strong>先查：</strong>是否 Shared / Tied Weights。<br /><strong>不能据此断定：</strong>任何缺失权重都可忽略。</td></tr>
<tr><th scope="row">KV Cache 容量较大</th><td><strong>先查：</strong>KV Token 数、剩余显存。<br /><strong>不能据此断定：</strong>请求并发数必然等于 Cache Token 数。</td></tr>
<tr><th scope="row">CUDA Graph Capture 较慢</th><td><strong>先查：</strong>Captured Shapes / Warmup 配置。<br /><strong>不能据此断定：</strong>所有模型启动都会同样慢。</td></tr>
<tr><th scope="row">HF 网络请求超时</th><td><strong>先查：</strong>本地缓存完整性和离线配置。<br /><strong>不能据此断定：</strong>模型本体一定损坏。</td></tr>
<tr><th scope="row">HTTP Server 已监听</th><td><strong>先查：</strong>模型执行健康检查。<br /><strong>不能据此断定：</strong>服务已经能正确处理所有推理请求。</td></tr>
</tbody>
</table>

## 九、总结：把日志当作资源与状态转换的证据

一份启动日志可以揭示推理服务的配置、硬件资源预算、模型权重、KV Cache、Graph Capture、调度与 HTTP 服务的不同生命周期。但每个字段都需要放在<strong>具体版本、模型、硬件和时间范围</strong>内解释。

这个案例最有代表性的观察是：<strong>0.6B 模型的权重不是占用最多显存的部分，KV Cache 才是主要资源；Graph Capture 则是一项可能显著影响冷启动时间的准备工作。</strong> 排查启动慢时，按时间戳拆开权重加载、Graph 捕获和网络等待；排查并发不足时，优先检查 KV token 预算和调度限制。

## 参考资料

[SGLang 官方项目](https://github.com/sgl-project/sglang) · [SGLang 文档](https://docs.sglang.ai/) · [Hugging Face Hub 环境变量](https://huggingface.co/docs/huggingface_hub/en/package_reference/environment_variables) · [CUDA Graph](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#cuda-graphs)

日志数值与启动耗时来自一次指定环境的实际记录，属于示例而非跨硬件的性能承诺。不同 SGLang 版本的模块名、CUDA Graph 策略和启动阶段顺序可能发生变化。
