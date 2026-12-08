# Systems & Computing

计算架构、GPU、分布式系统与系统优化。

## 文章

- [GPU 显存管理：从 PyTorch 分配器到 RL 训推共卡](./gpu-memory-full-stack.md) — 从底层分配器到推理引擎和 RL 框架的分层调用链。
- [RL 训练状态卸载：从 TMS 到 Selective CPU Offload](./gpu-memory-vmm-tms-offload.md) — 训练状态选择性保存、共享存储与恢复验证。
- [TransferQueue：RL 训推分离中的样本读写](./transferqueue.md) — RL 数据系统的控制面、存储后端与异步样本调度。
- [从 TransferQueue 重构理解 Python、C++ 与 Rust](./transferqueue-python-cpp-rust.md) — Python/Rust 控制面重构、PayloadTransfer 和性能边界。
- [Transformer 的多维并行与跨卡通信](./transformer-parallel-attention.md) — 从计算公式、张量形状到分布式并行、Attention 实现与 NCCL 通信。
