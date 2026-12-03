# 技术文章

按主题整理人工智能系统、推理服务和工程实践的文章。

## RL 后训练与数据系统

- <strong>[RLinf：从 Runner、WorkerGroup 到 Agentic RL 执行链路](/posts/rlinf-architecture)</strong> — 分布式调度、Channel、Hybrid Engine 与权重同步。
- <strong>[Agentic RL Infrastructure：从单轮 Rollout 到多轮环境交互](/posts/agentic-rl-infrastructure)</strong> — 工具调用、轨迹长尾、异步采样和 Staleness。
- <strong>[大模型 RL 后训练框架：算法数据流与系统架构](/posts/rl-posttraining-frameworks)</strong> — PPO/GRPO、Rollout、Advantage、同步与异步权重更新。
- <strong>[TransferQueue](/posts/transferqueue)</strong> — RL 训推分离、样本字段状态、DataFlow 与存储后端。
- <strong>[从 TransferQueue 重构理解 Python、C++ 与 Rust](/posts/transferqueue-python-cpp-rust)</strong> — Rust Controller、PyO3 与传输层重构。

## 推理服务与性能评测

- <strong>[SGLang 服务启动日志详解：从权重加载到 CUDA Graph 与 KV Cache](/posts/sglang-startup-log-analysis)</strong> — 基于一次真实单卡启动记录，拆解权重、KV Pool、Graph 与离线加载排障。
- <strong>[投机解码：从无损验证到 EAGLE、MTP 与并行草稿](/posts/speculative-decoding-guide)</strong> — 接受/拒绝采样、草稿器设计和性能模型。
- <strong>[多模态文生图性能基准：如何测量 AR、DiT 与 VAE？](/posts/multimodal-generation-benchmark)</strong> — 分阶段 Profiler、负载 Sweep、端到端延迟与可复现 A/B 测试。
- <strong>[MiniCPM-o 4.5：多模态语音推理的三阶段架构与性能边界](/posts/minicpmo-45-omni-inference)</strong> — Thinker、Talker、Code2Wav、vLLM-Omni 与 NPU。

## GPU 显存、并行与数值验证

- <strong>[GPU 显存管理全栈导读：从 PyTorch 到推理框架与 RL 训练](/posts/gpu-memory-full-stack)</strong> — PyTorch 分配器、TMS、SGLang/vLLM 与 slime/verl 的显存管理调用链。
- <strong>[RL 训练状态卸载：从 TMS 到 Selective CPU Offload](/posts/gpu-memory-vmm-tms-offload)</strong> — Megatron Flat Buffer、优化器状态、CPU View 与恢复正确性。
- <strong>[并行方式](/posts/transformer-parallel-attention)</strong> — Transformer 多维并行、Attention 与跨 GPU 通信。
- <strong>[RL-Kernel：MoE Router 的训推数值一致性如何验证？](/posts/rlkernel-moe-router-consistency)</strong> — 确定性、Batch 不变性、CPU Oracle 与跨引擎首差分定位。

## 编译、分布式执行与语言基础

- <strong>[图解 PyTorch 编译器：从 Dynamo 到 Inductor 与 Triton](/posts/pytorch-compiler-illustrated)</strong> — FX Graph、Guard、AOTAutograd、融合与 CUDA Graph。
- <strong>[Ray分布式计算框架](/posts/ray-distributed-framework)</strong> — Task、Actor、ObjectRef、Raylet、GCS 与 vLLM。
- <strong>[Python 并发模型：从 asyncio、GIL 到多进程](/posts/python-concurrency-runtime)</strong> — 协程、线程、TaskGroup 与独立进程的并发边界。
- <strong>[Python 函数对象与资源协议：闭包、装饰器、生成器和 with](/posts/python-functions-context)</strong> — 词法环境、延迟执行与资源收尾。

## 探索领域

- [AI & Machine Learning](/posts/ai)
- [Systems & Computing](/posts/systems)
- [Engineering](/posts/engineering)
- [Research & Notes](/posts/research)
