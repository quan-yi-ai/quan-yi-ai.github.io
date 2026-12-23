---
title: TransferQueue 重构：为什么用 Rust 而不是 C++？
description: 以 TransferQueue v0.2.0 为例，区分原生后端的提速与 Rust 相对 C++ 的内存安全取舍。
sidebar: false
aside: right
outline: [2, 2]
pageClass: asb-reading
editLink: false
lastUpdated: false
tags: [training]
---

<div class="asb-story-header">
  <div class="asb-story-breadcrumb"><a href="./index.md">← 返回文章列表</a></div>
  <h1 id="从transferqueue重构理解python-cpp-rust" tabindex="-1">TransferQueue 重构：为什么用 Rust 而不是 C++？</h1>
</div>

[TransferQueue 的重构提案](https://github.com/Ascend/TransferQueue/issues/220)把查询样本状态的代码从 Python 挪进 Rust。**C++ 也能做这件事，所以要分开问：哪些改动让查询变快，Rust 又能减少哪类错误？**

**TransferQueue 是 RL 后训练中用来交接样本的数据系统。** 比如用问答训练模型：Rollout（采样进程）生成回答，Reward（打分进程）给回答补上分数，Trainer（训练进程）拿回答和分数更新模型。这三步可以由不同进程完成：回答和分数分别写入 TransferQueue，训练端等所需字段齐了，再取走可用样本。TransferQueue 不生成回答、不打分，也不负责同步新权重。

这次用 Rust 重写的是 **Controller**：它回答「哪些样本已经写齐、这次该取哪一批」，不负责传输实际的 Tensor。C++ 同样能实现这一层。两者的区别在于，安全 Rust 可以在编译期拦下一部分内存安全错误；项目公布的性能数据则只对比了 Python 和 Rust，没有同条件的 C++ Controller 跑分。

## 一　TransferQueue 的控制面与数据面

Metadata 和 Payload 说的是**传什么**；控制面和数据面说的是**走哪条路径**。以一条编号为 42 的样本为例：

- **Metadata（元数据）**：描述数据的信息，比如样本编号是 42、回答和分数两个字段都已就绪。Trainer 走**控制面**，发 `GET_META` 向 Controller 查可用批次。Controller 返回样本索引和字段描述；如果还没有满足采样条件的批次，就立即返回空 `BatchMeta`，由调用方决定是否重试。
- **Payload（实际数据）**：样本 42 的回答 token 和分数本身。拿到索引后，Trainer 再走**数据面**，从存储端把这些字段值取回来。

<p id="zeromq"><strong>ZeroMQ（ZMQ）</strong>是进程之间收发消息的通信库。在控制面，它传送 Controller 的请求和回复；<strong>MessagePack</strong> 则把回复里的元数据编码成字节。</p>

<table align="center">
<thead>
<tr>
<th scope="col">路径</th>
<th scope="col">传什么</th>
<th scope="col">v0.2.0 怎么走</th>
</tr>
</thead>
<tbody>
<tr>
<th scope="row" style="white-space: nowrap">控制面</th>
<td>就绪状态、样本索引、批次元数据</td>
<td>客户端通过 ZMQ 请求 Controller</td>
</tr>
<tr>
<th scope="row" style="white-space: nowrap">数据面</th>
<td>Tensor、字符串等实际字段值</td>
<td>客户端从选定的存储后端取数据</td>
</tr>
</tbody>
</table>

图右侧的 SimpleStorage 在 v0.2.0 已经把传输抽成独立接口（`PayloadTransfer`），默认仍用 ZeroMQ。发布说明里的 RDMA 加速属于另一个存储后端 MooncakeStore。两者怎么存取样本，见 [SimpleStorage 与 MooncakeStore](./transferqueue.md#五、存储后端-simplestorage-与-mooncakestore)。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure asb-figure--cover" style="--asb-figure-width: 790px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大 TransferQueue 架构图"><img width="790" height="367" src="../public/diagrams/transferqueue-rearchitecture.svg" alt="TransferQueue v0.2.0 的可选 Rust Controller 和 SimpleStorage 数据面" /></button></div>
  <figcaption><div align="center">图中画的是启用 Rust 后端的情况。Ray 负责发现和启动 Actor，Rust 引擎就在这个 Actor 进程里。</div></figcaption>
</figure>
</div>

## 二　为什么把 Controller 的热路径移出 Python？

训练端轮询就绪状态时，生产端也在发就绪通知。旧 Python Controller 的请求循环既要回复查询，也要处理这些通知。在启用了全局解释器锁（GIL）的 CPython 中，异步能重叠网络等待，却不会让这些 Python 状态检查自动并行。旧实现还要在覆盖整个索引跨度的状态表里找样本，即使跨度很大、实际只有少数位置有数据，也要扫描较大的范围。请求频率和每次查询成本叠在一起，最后排队的是同一个 Controller。

这次不只是换语言。**请求行为变了**：批次没齐时，v0.2.0 立即返回空结果，不让取样请求在 Controller 里等，也不挡住随后到来的就绪通知。这是版本层面的改动，不是 Rust 后端独有。

**查找方式也变了**：Rust 后端把分散的活跃样本编号映射到紧凑的内部槽位（Dense Row）。比如样本 42 和 4096 可以对应槽位 0 和 1，不需要为中间所有编号留位置。再用位图找出所需字段都已就绪的样本，排除当前任务已消费的项。这样查状态主要看活跃槽位，而不是扫整个编号跨度。

Python 和 Ray 还保留应用接口与进程编排，Rust 通过 PyO3 接管同一进程内的请求循环，不用每次请求都回到 Python。查看[正式版请求循环](https://github.com/Ascend/TransferQueue/blob/v0.2.0/crates/controller/src/transport.rs#L130-L176)会发现，单个应用层请求线程仍逐个处理和编码回复；提速并不是因为多个 Controller worker 同时处理请求。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 760px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：稀疏 Global Index 到 Dense Row 和就绪消费位图的对应关系"><img width="760" height="421" src="../public/diagrams/controller-dense-row-bitset.svg" alt="稀疏 Global Index 到 Dense Row 和就绪消费位图的对应关系" loading="lazy" /></button></div>
  <figcaption><div align="center">逻辑索引与状态槽位分开后，可以围绕活跃 Row 维护位图；候选样本还要排除当前任务已消费的项。</div></figcaption>
</figure>
</div>

Rust 是 [v0.2.0 的可选后端](https://github.com/Ascend/TransferQueue/releases/tag/v0.2.0)，默认仍是 Python。可用 `tq.init({"controller": {"backend": "rust"}})` 启用。这个版本只用内置 FIFO 采样；若配置了 Python 自定义采样器，启用 Rust 时会提示并改用 FIFO，不会退回 Python 执行自定义逻辑。

## 三　Rust 和 C++ 的区别在哪里？

**先把槽位映射、样本筛选规则和请求处理方式固定，再比较 Rust 和 C++。** 两种语言都能实现上面这些改动；少扫空槽带来的收益不依赖 Rust。C++ 也可以用 pybind11 接进 Python，在不访问 Python 对象的原生代码里释放 GIL。所以，能接 Python、能绕开 GIL，都不是只能选 Rust 的理由。

### 单线程：手里的引用还能用吗？

先拿到容器第一个元素的引用，再往容器尾部插入一个元素，最后使用旧引用。C++ 的 `std::vector::push_back` 如果触发扩容，会使旧元素引用失效；程序通常仍能编译。安全 Rust 里，`Vec::push` 需要独占借用容器。如果后面还要用原来的元素引用，编译器会发现两个借用重叠，直接拒绝，不需要猜这次会不会真的扩容。[Rust 官方示例](https://doc.rust-lang.org/book/ch08-01-vectors.html#reading-elements-of-vectors)

### 跨线程：谁负责保活，谁可以改？

假设已经拿到回复用的字节，这时原来的分区被清理。只要回复仍通过 `Arc<[u8]>` 持有这块字节缓冲区，删掉分区并不会让那段共享字节提前释放；如果多个线程还要修改共享状态，则需要用锁等同步机制，而不是只加一个 `Arc`。C++ 可以用 `shared_ptr` 和锁实现同样的设计；区别在于，**安全 Rust 会检查引用能活多久、数据能不能跨线程传递或共享，C++ 通常把这部分正确性留给实现、审查和测试。**

这能减少一类维护成本，但不等于编译器能找出死锁、业务时序错误，或替你保证 `unsafe` 与跨语言接口的正确性。如果团队已有可靠的 C++ 组件和维护经验，选 C++ 也说得通。

## 四　性能数据能说明什么？

**项目压测：旧 Python Controller 对比重构后的 Rust Controller。** 在单 Controller、128 个连接、4,096 个活跃样本、16 个字段的混合元数据请求压测中（Controller 固定到 4 个 CPU 核），索引跨度为 4,096 时吞吐是 1,917 → 65,819 req/s（34.3×）；跨度增到 262,144 时是 158 → 66,786 req/s（约 420 倍）。这个对照同时换了请求循环、状态布局和编码，不能拆出每项的收益。原生 MessagePack 也是 v0.2.0 的协议更新，不应归因于 Rust 本身。这组请求测的是元数据 RPC，不是 Tensor 传输或训练吞吐。Python 后端随后也优化了状态查询，不能把这组数当成新版 Python 与 Rust 的新对照。另一次测试将连接数增到 1,024，Rust 的请求 P99 是 18.6 ms（稠密）和 17.9 ms（稀疏）；这些延迟不对应上面约 420 倍的吞吐对比。

**我们的小实验：同一段扫描逻辑，分别用三种语言写。** 同一个 AMD EPYC 9V74 的一个逻辑核，固定 4,096 条样本，从同样的位置找前 32 条就绪记录。把有效状态分散到稀疏表，或者压进紧凑表，返回的逻辑行相同。下表为 7 轮中位数，单位 **µs/查询**，使用 CPython 3.12.16、GCC 14.2.0（`-O3`）和 rustc 1.86.0（`-C opt-level=3`），不计建表与进程启动时间。[源码和逐轮数据](https://github.com/quan-yi-ai/quan-yi-ai.github.io/tree/main/examples/transferqueue-metadata-scan)

<table align="center">
<thead>
<tr><th scope="col">语言</th><th scope="col">紧凑表（4,096 槽）</th><th scope="col">稀疏表（262,144 槽）</th></tr>
</thead>
<tbody>
<tr><th scope="row" style="white-space: nowrap">Python</th><td>4.32</td><td>178.12</td></tr>
<tr><th scope="row" style="white-space: nowrap">C++</th><td>0.0294</td><td>1.46</td></tr>
<tr><th scope="row" style="white-space: nowrap">Rust</th><td>0.0374</td><td>2.39</td></tr>
</tbody>
</table>

压紧状态表让三种实现都变快；本例里 C++ 两列都比 Rust 快。这不是完整 Controller 压测，只说明 **C++ 完全能把同样的单线程扫描跑快**。原生重构的吞吐收益是一回事，选 Rust 来减少一类内存安全风险是另一回事。


## 五　vLLM 和 SGLang 的 Rust 重构

同样的思路也出现在推理框架中。随着 GPU 的计算速度提高，请求并发增大，HTTP 请求处理、Tokenization（分词）、序列化和流式输出等 Host 侧任务可能先达到瓶颈，导致请求不能及时送到推理引擎。

- **vLLM**：提供 Rust 前端作为 Python API Server 的替代实现，包括 HTTP 请求处理、对话模板渲染、Tokenization 和 Detokenization（反分词）、流式返回。原来受 GIL 和事件循环限制的部分工作可以由多个原生线程分担，减少依赖多个 Python API Server 进程的开销。[Rust 前端 RFC](https://github.com/vllm-project/vllm/issues/40846)
- **SGLang**：除了已经使用 Rust 的 Router（请求路由），也在推进非 GPU 进程的 Rust 改造。新的前端负责网络收发、请求生命周期管理、分词和反分词、向 Scheduler 递交请求等，采用原生线程及消息通道组织并发。这一轮保留了现有 Python Scheduler 和 GPU Worker 框架；Rust 前端目前仍是实验性可选方案。[Rust 迁移 RFC](https://github.com/sgl-project/sglang/issues/23206)

与 TransferQueue 相比，三者优化的并不是同一条路径：TransferQueue Controller 处理的是样本就绪状态和批次查询，vLLM、SGLang 的 Rust 前端处理的是推理请求的接入和返回。它们都在将高频 CPU 热路径从 Python 移到原生代码中，减少 GIL 竞争与运行时开销。这不等于重写 GPU 算子，也不等于引擎内部的算子下发、同步等 Host 开销已经消除；是否提高整体吞吐，取决于这条路径原来是否限制了系统性能。

