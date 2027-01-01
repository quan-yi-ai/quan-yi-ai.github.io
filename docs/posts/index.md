# 技术文章

[按标签浏览](./tags.md)

按主题整理人工智能系统、推理服务和工程实践的文章。

## 训练框架与系统

- <strong>[Megatron 模型接入与分布式训练](./megatron-distributed-training.md)</strong> — 从 Hugging Face 模型接入，走到两机 16 卡分工和一次完整的训练更新。
- <strong>[大模型训练与推理的调优和容错](./llm-training-serving-reliability.md)</strong> — 扩展效率、调优、异步 Checkpoint、服务观测与故障恢复。

## 注意力与模型架构

- <strong>[Flow Matching 原理与训练推理应用](./flow-matching.md)</strong> — 用同一个例子讲清 CFM 如何构造速度标签、ODE 如何生成样本，以及 π₀ 怎样生成连续动作。
- <strong>[Pre-Norm 与 Post-Norm：归一化放在哪里，为什么影响 Transformer 训练？](./transformer-pre-post-norm.md)</strong> — 沿同一个残差子层解释两种归一化位置，以及它们如何影响梯度和 warmup。
- <strong>[注意力机制：从多头注意力到线性、稀疏与混合架构](./attention-mechanisms-guide.md)</strong> — 从头共享、稀疏读取和固定状态理解不同注意力设计。
- <strong>[线性注意力的原理与优化思路：以 GDN 和 KDA 为例](./linear-attention-gdn-kda.md)</strong> — 从固定大小的状态矩阵到门控、分块推导与算子优化。
- <strong>[从 GLM-5.4 看 Loop Transformer：模型架构与训练推理系统的变化](./loop-transformer.md)</strong> — 讨论循环层如何影响参数共享、推理缓存、训练和后训练。
- <strong>[混合注意力架构：GLM、Kimi、DeepSeek 和 Qwen 怎样保留长上下文](./hybrid-attention-architecture.md)</strong> — 对比线性、稀疏与全量注意力的层间组合。

## RL 后训练与数据系统

- <strong>[RL 训推一致性的两种路径：0 diff VS TIS+SC](./rl-train-inference-consistency.md)</strong> — 同版本数值对齐、异步策略滞后与样本更新校正。

- <strong>[Ray 分布式计算与大模型后训练](./ray-forward-2026.md)</strong> — 从 Ray 与 KubeRay 的分工，看到 ASystem 的训推调度、权重同步和容错。

- <strong>[Online／Offline 与 On-policy／Off-policy](./online-offline-on-policy-off-policy.md)</strong> — 用同一道数学题和 v10、v12 两版策略，分清数据何时采、由谁采，以及异步后训练为什么允许策略滞后。
- <strong>[Async Rollout：DeepSeek-V4.1-Flash 如何处理长尾轨迹？](./deepseek-v41-flash-async-rollout.md)</strong> — 用分组采样示例拆解任务补位、跨轮次续跑与权重切换。
- <strong>[Forward KL 和 Reverse KL：从一枚硬币到 VAE 与策略优化](./forward-reverse-kl.md)</strong> — 用同一套记号分清 VAE 和策略优化里的 KL 比较方向。
- <strong>[RLinf：从 Runner、WorkerGroup 到 Agentic RL 执行链路](./rlinf-architecture.md)</strong> — 分布式调度、Channel、Hybrid Engine 与权重同步。
- <strong>[Agentic RL Infrastructure：从单轮 Rollout 到多轮环境交互](./agentic-rl-infrastructure.md)</strong> — 工具调用、轨迹长尾、异步采样和 Staleness。
- <strong>[大模型 RL 后训练框架：算法数据流与系统架构](./rl-posttraining-frameworks.md)</strong> — PPO/GRPO、Rollout、Advantage、同步与异步权重更新。
- <strong>[TransferQueue：RL 训推分离中的样本读写](./transferqueue.md)</strong> — RL 训推分离、样本字段状态、DataFlow 与存储后端。
- <strong>[TransferQueue 重构：为什么用 Rust 而不是 C++？](./transferqueue-python-cpp-rust.md)</strong> — 对照 Python、C++、Rust 的 Controller 方案，区分语言、数据结构与协议带来的收益。

## 推理服务与性能评测

- <strong>[vLLM Ascend 架构与推理性能优化](./vllm-ascend-inference-optimization.md)</strong> — 优化从两个问题入手：目标并发放不放得下，放得下之后又在哪里等。
- <strong>[vLLM-Omni：三类 Stage 与多阶段推理](./vllm-omni-multistage-inference.md)</strong> — 从 Qwen3-Omni、BAGEL、Cosmos 和 MiniCPM-o 4.5 看 Stage 编排、分块交接、KV Cache 和全双工会话。
- <strong>[AI Infra 性能建模：硬件与算子、通信、训练、推理、RL 后训练与集群调度](./ai-infra-performance-modeling.md)</strong> — 用公式和算例讲清 AI Infra 里的取舍：如何选硬件、分块和隐藏通信，如何分配训练与推理资源，以及多久存一次 Checkpoint。
- <strong>[MFlashKV 中的 Co-design](./mflashkv.md)</strong> — MiniMax M4 如何提前两层选块、对齐 4 KiB KV 页，并用 GPU 发起的异步 I/O 把读盘与解码计算重叠。
- <strong>[大模型性能指标](./llm-performance-metrics.md)</strong> — 训练与推理指标的定义、计算方法和影响因素。
- <strong>[vLLM V1 的请求调度与执行](./vllm-v1-request-lifecycle.md)</strong> — 沿请求解释前端、连续批处理、缓存、GPU Worker 和流式输出。
- <strong>[自回归模型与 DiT 的推理机制](./ar-dit-omni-inference.md)</strong> — 对照生成、掩码、瓶颈与并行，再看 Qwen3-Omni 的流式语音优化。
- <strong>[从 Prefill、Decode 到 KV Cache：vLLM 和 SGLang 怎么复用前缀？](./prefill-decode-kv-cache.md)</strong> — 从 PD 分离和延迟指标，到块表、前缀哈希与 Radix Tree。
- <strong>[EPLB：MoE 推理怎样把热门专家的负载摊到多张卡？](./eplb-expert-parallel-load-balancing.md)</strong> — 从两卡算例看专家复制，再对照 vLLM 和 SGLang 的初始化、前向和重平衡。
- <strong>[DeepSeek-V4.1-Flash 把 KV Cache 压到了哪里？](./deepseek-v41-flash-kv-cache.md)</strong> — 拆解 CED、CSA2 与滑窗状态恢复各自解决的问题。
- <strong>[完全一样的输入，为什么 temperature=0 仍可能生成不同结果？](./temperature-greedy-decoding.md)</strong> — 从批处理形状、浮点归约和 argmax 解释线上差异。
- <strong>[SGLang 服务启动日志详解：从权重加载到 CUDA Graph 与 KV Cache](./sglang-startup-log-analysis.md)</strong> — 基于一次真实单卡启动记录，拆解权重、KV Pool、Graph 与离线加载排障。
- <strong>[投机解码如何加速 LLM 生成？](./speculative-decoding-guide.md)</strong> — 从 Draft / Verify 和采样一致性，到草稿 KV 分组、自适应验证与性能实测。
- <strong>[多模态文生图性能基准：如何测量 AR、DiT 与 VAE？](./multimodal-generation-benchmark.md)</strong> — 分阶段 Profiler、负载 Sweep、端到端延迟与可复现 A/B 测试。
- <strong>[MiniCPM-o 4.5：多模态语音推理的三阶段架构与性能边界](./minicpmo-45-omni-inference.md)</strong> — Thinker、Talker、Code2Wav、vLLM-Omni 与 NPU。

## GPU 显存、并行与数值验证

- <strong>[GEMM 性能分析与优化](./gemm-performance-analysis.md)</strong> — 从矩阵形状推导计算量、访存量和 Roofline，再看分块、数据复用与搬运计算重叠。
- <strong>[NVIDIA GPU 架构详解](./nvidia-gpu-architecture.md)</strong> — GPU 芯片、L2、SM 与 Warp 调度，以及 Tensor Core 指令和累加存储的演进。
- <strong>[华为昇腾 NPU 架构详解](./huawei-ascend-npu-architecture.md)</strong> — 昇腾 910 系列封装、950 的 Cube 与 Vector 数据通路，以及 960 路线图与 NVIDIA 规格对照。
- <strong>[GPU 服务器与集群互连](./gpu-server-interconnect.md)</strong> — NUMA、PCIe、NVLink、RDMA、网络拓扑与 TP8 通信算例。
- <strong>[GPU 互联与 RDMA 通信基础](./gpu-interconnect-rdma.md)</strong> — 从节点拓扑、设备端 RDMA 到 DeepEP 分层转发与两级 Token 去重。
- <strong>[DRAM 的组织与访存机制](./dram-hbm-roofline.md)</strong> — 从 Channel、Rank 到 Bank，解释行冲突、Bank 交织与 HBM 的通道并行。

- <strong>[MoE 并行：TP、EP、DP+EP 与 DeepEP](./moe-tp-ep-deepep.md)</strong> — 从共享专家和权重放置，到 dispatch、combine 与缓冲布局。
- <strong>[NCCL 集合通信与算法选择](./nccl-allreduce-communication.md)</strong> — 分清通信算法、协议、互连和单边操作。
- <strong>[Online Softmax 与分组量化的分块累积原理](./online-softmax-group-quantization.md)</strong> — 用分块示意图和手算解释这两种方法怎样减少等待。
- <strong>[GPU 显存管理：从 PyTorch 显存分配到 RL 训推共卡](./gpu-memory-full-stack.md)</strong> — PyTorch 显存分配、TMS、SGLang/vLLM 与 slime/verl 的显存管理调用链。
- <strong>[RL 训练状态卸载：从 TMS 到 Selective CPU Offload](./gpu-memory-vmm-tms-offload.md)</strong> — Megatron Flat Buffer、优化器状态、CPU View 与恢复正确性。
- <strong>[Transformer 的多维并行与跨卡通信](./transformer-parallel-attention.md)</strong> — Transformer 多维并行、Attention 与跨 GPU 通信。
- <strong>[RL-Kernel：MoE Router 的训推数值一致性如何验证？](./rlkernel-moe-router-consistency.md)</strong> — 确定性、Batch 不变性、CPU Oracle 与跨引擎首差分定位。

## 编译与分布式执行

- <strong>[PyTorch 编译器：torch.compile 做了什么](./pytorch-compiler-illustrated.md)</strong> — FX Graph、Guard、AOTAutograd、融合与 CUDA Graph。
- <strong>[Ray 分布式执行：任务调度、对象管理与 vLLM 推理](./ray-distributed-framework.md)</strong> — Task、Actor、ObjectRef、Raylet、GCS 与 vLLM。

## 语言基础

- <strong>[Python 并发模型：从 asyncio、GIL 到多进程](./python-concurrency-runtime.md)</strong> — 协程、线程、TaskGroup 与独立进程的并发边界。
- <strong>[Python 函数对象与资源协议：闭包、装饰器、生成器和 with](./python-functions-context.md)</strong> — 词法环境、延迟执行与资源收尾。

## Robotic

- <strong>[Diffusion Policy 与机器人动作生成](./diffusion-policy.md)</strong> — 用机械臂放杯子的例子讲清动作如何训练、生成和执行。
- <strong>[SuperMimic](./supermimic.md)</strong> — 从单卡三小时的实验结果，看可微世界模型如何训练人形机器人的动作跟踪控制器。
