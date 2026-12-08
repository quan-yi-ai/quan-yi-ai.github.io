---
title: TransferQueue 为什么用 Rust，而不是 C++？
description: 从 TransferQueue 的 Rust Controller RFC 出发，拆解 Python 热路径、C++ 的等价方案、Rust 的工程取舍，以及后来优化过的 Python 基线。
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
  <h1 id="从transferqueue重构理解python-cpp-rust" tabindex="-1">TransferQueue 为什么用 Rust，而不是 C++？</h1>
  <p class="asb-story-subtitle"><strong>从一个 Controller RFC，看 Python、C++ 和 Rust 的工程取舍</strong></p>
</div>

第一次看到 [TransferQueue 的 Rust Controller RFC](https://github.com/Ascend/TransferQueue/issues/220)，我先想到的是：**既然要把热点从 Python 挪出来，为什么不用 C++？** C++ 本来就能控制内存布局、调度原生线程，也能接 ZeroMQ 和 Python。对这个 Controller 来说，C++ 和 Rust 都能直接实现位图、索引和二进制编解码；没有理由仅凭语言认定 C++ 会慢。

要回答这个问题，先跟一条请求走。Trainer 想取一批已打分的回答，先发 `GET_META` 查哪些样本已就绪，再到存储后端取 Tensor。**这次重写的是查索引、更新状态和回 RPC 的 Controller，不是搬 Tensor 的存储引擎。** 下文把两件事分开：原 Python 路径为什么慢，以及如果做成同样的原生模块，Rust 和 C++ 的真正差别是什么。后来 Python Controller 本身也有优化，这让区分两类收益更重要。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure asb-figure--cover" style="--asb-figure-width: 790px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大 TransferQueue 架构图"><img width="790" height="367" src="../public/diagrams/transferqueue-rearchitecture.svg" alt="TransferQueue 控制面与数据面两条重构路线的架构图" /></button></div>
  <figcaption><div align="center">同一条数据管道中，控制元数据的流转与 Tensor Payload 的传输不是同一件事。</div></figcaption>
</figure>
</div>

这个 Rust 后端已进入 [v0.2.0 正式版](https://github.com/Ascend/TransferQueue/releases/tag/v0.2.0)。Python / Ray 仍负责外围编排，预构建 Linux wheel（x86_64、aarch64）自带 Rust 扩展，不用装 Rust 工具链；但 **Python 仍是库默认后端**。要切换可用 `tq.init({"controller": {"backend": "rust"}})` 或 `TQ_CONTROLLER_BACKEND=rust`。本版 Rust 使用内置 FIFO，依赖自定义 Sampler 时应先确认兼容性。控制面非阻塞、MessagePack 的升级影响及样本数据怎么交付，见[《TransferQueue：RL 训推分离中的样本读写》](./transferqueue.md)。

## 一　TransferQueue 的控制面与数据面

系统里有两类容易混淆的流量：

<table align="center">
<thead>
<tr>
<th>路径</th>
<th>传递什么</th>
<th>关注什么</th>
</tr>
</thead>
<tbody>
<tr>
<td>控制面（Controller）</td>
<td>样本就绪状态、索引、批次元数据、消费状态、KV 元数据请求等</td>
<td>高频 RPC、状态更新、并发调度、编码和尾延迟</td>
</tr>
<tr>
<td>数据面（Storage）</td>
<td>Tensor、字符串等实际字段值</td>
<td>传输吞吐、内存布局、缓冲区生命周期、跨节点复制</td>
</tr>
</tbody>
</table>

按照 [Rust Controller RFC #220](https://github.com/Ascend/TransferQueue/issues/220) 的描述，Ray 的主要作用是启动、发现和配置 Controller Actor；Controller 客户端与存储组件取得 Endpoint 后，运行时的元数据 RPC 可以直接经 ZMQ 通信。存储后端则在另一条路径上移动实际 Payload。

因此，<strong>用 Rust 重写 Controller 不等于使用 RDMA 传 Tensor</strong>，而给 SimpleStorage 增加可插拔传输接口，也不等于让 Controller 自动获得更高并发。

## 二　Python Controller 的性能瓶颈

性能分析的起点是定位<strong>高频请求实际经过的执行路径</strong>，而非仅根据语言判断效率。

回到 RFC 对比的旧 Python 实现。Trainer 发出 `GET_META` 时，Reward 可能还没写完。拿不到完整 Batch 的消费者会继续轮询，于是同一个等待期会产生多次请求。GET_META、NOTIFY_DATA_UPDATE 和 KV 相关 RPC 又共用 Python 的请求循环。事件循环能重叠 I/O 等待，却不会让这些 CPU 密集的处理并行；GIL 是其中一个约束。

请求进入处理逻辑后，Controller 还要在按索引跨度分配的稀疏 `torch.int8` Tensor 上查找就绪状态。某些检查先构造临时 Mask，再扫描较大的范围。选出样本不等于处理完：部分 `BatchMeta`、dtype 等元数据还要走 Python 侧的序列化路径才能回复 Trainer。这样一来，负担既可能是同一批数据被频繁查询，也可能是每次查询本身处理得太慢。

这说明潜在收益至少有三部分：<strong>执行模型、数据结构、线协议</strong>。即使不换语言，优化索引表示和轮询策略也可能带来收益；即使换成 C++ 或 Rust，若仍保留昂贵的扫描与锁竞争，也不能保证高吞吐。

## 三　Rust Controller 的热路径重构

[PR #221](https://github.com/Ascend/TransferQueue/pull/221) 和 [PR #223](https://github.com/Ascend/TransferQueue/pull/223) 分别涉及元数据线协议和 Rust Controller 的实现方向。

### Python Actor Shell 与 Rust 引擎的职责

方案没有要求把整个 RL 框架改写成 Rust。Ray Actor 仍承担启动、发现和配置等工作；Rust 引擎通过 PyO3 集成在同一个 Actor 进程内，处理高频 ZMQ 元数据请求。

这里的分工是：

- <strong>Python / Ray：</strong> 与现有 RL 框架集成，保留成熟的调度和应用 API。
- <strong>Rust：</strong> 负责对 CPU 热路径更敏感的原生请求循环、协议处理与状态索引。
- <strong>PyO3：</strong> 在两套运行时之间明确生命周期和数据调用边界；必要时调用 Python 侧能力。

这种设计不是“完全摆脱 Python”，而是<strong>把最频繁的工作放在更合适的执行环境中</strong>。自定义 Python Sampler 等能力仍需要考虑 GIL 和回调开销。截至 2026 年 12 月 8 日，主线的 Rust 路径仍用内建的插入顺序 FIFO；传入自定义 Sampler 配置会告警并使用内建实现。RFC 设想的 Python Sampler 回调不能当成当前已交付的能力。[当前配置与实现](https://github.com/Ascend/TransferQueue/blob/main/transfer_queue/interface.py#L182-L227)

### Dense Row、Bitset 与并发请求处理

RFC 和 PR 描述的 Rust 实现将活跃样本映射到较稠密的本地 Row，并以 u64 Bitset 维护状态。与按最大索引跨度扫描 Tensor 相比，位图操作可以利用按机器字批量处理的方式，并减少索引稀疏度对工作量的影响。

下面只用三个活跃样本说明映射。位图按 row 0、1、2 展开，不表示机器字的高低位顺序；真实实现还会合并本次请求需要的多个字段状态。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 760px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：稀疏 Global Index 到 Dense Row 和就绪消费位图的对应关系"><img width="760" height="421" src="../public/diagrams/controller-dense-row-bitset.svg" alt="稀疏 Global Index 到 Dense Row 和就绪消费位图的对应关系" loading="lazy" /></button></div>
  <figcaption><div align="center">逻辑索引与状态槽位分开后，可以围绕活跃 Row 维护位图；候选样本还要排除当前任务已消费的项。</div></figcaption>
</figure>
</div>

还要区分 RFC 的并发设计和实际合入的实现。RFC 提议用多个 worker 并行编解码；但 [PR #223 合入的代码](https://github.com/Ascend/TransferQueue/blob/72f9672232c6/crates/controller/src/engine.rs#L40-L55) 启动的是一个应用层 ZMQ 请求线程。[v0.2.0 的请求循环](https://github.com/Ascend/TransferQueue/blob/v0.2.0/crates/controller/src/transport.rs#L130-L176) 仍在这个线程里逐个处理和编码回复，Controller 状态由互斥锁保护。ZMQ 的 I/O 线程不等于多个 Controller 请求线程。**移出 Python 热路径，不等于多个 RPC 在多核上同时处理。**

下一节测的是原生请求循环、状态表示和编解码一起改动后的结果，不能把收益全归因于 Rust，更不能归因于 RFC 提议的并行 worker 池。

## 四　Controller 性能测试与结果分析

[PR #223](https://github.com/Ascend/TransferQueue/pull/223) 已于 2026 年 11 月 25 日合入（提交 `72f9672232c6`），Rust Controller 仍为显式启用的可选后端。其描述提供了 Controller-only ZMQ Metadata RPC 的测试结果。下面取报告中 128 个连接、混合请求的闭环测试：每条连接同时最多有 1 个未完成的 RPC，收到结果再发送下一个。

<table align="center">
<thead>
<tr><th scope="col">索引跨度</th><th scope="col">吞吐（Python → Rust）</th></tr>
</thead>
<tbody>
<tr><th scope="row">稠密：4,096</th><td>1,917 → 65,819 req/s<br /><strong>报告比值：34.3×</strong></td></tr>
<tr><th scope="row">稀疏：262,144</th><td>158 → 66,786 req/s<br /><strong>报告比值：421.6×</strong></td></tr>
</tbody>
</table>

该测试使用 Xeon 6986P-C，将 Controller 固定到 4 个物理核，8 个负载进程放在同一 NUMA 节点的另外 8 个核上；活跃样本为 4,096、字段为 16、Batch Size 为 32，预热 10 秒后测量 30 秒。

[v0.2.0 发布说明](https://github.com/Ascend/TransferQueue/releases/tag/v0.2.0) 沿用了这组数。最高 **421.6×** 对应上表的 **128 连接、稀疏索引**，并不是 1,024 并发的那一行。1,024 连接看的是另一组指标：Rust 的 RPC P99 在稠密、稀疏负载下分别为 **18.6 ms、17.9 ms**，即 99% 的请求端到端 RPC 延迟不超过各自的门槛。这些都来自单 Controller 压测，**不是独立复测，不包括搬 Tensor，也不等于万卡端到端训练加速**。

稀疏索引场景的吞吐差异更为明显。根据实现说明，Python 路径的某些扫描成本依赖索引跨度，而 Rust 的 Dense Row 与 Bitset 设计更接近按活跃分区规模处理。因而这里比较的不只是语言性能，也包括<strong>算法和状态结构的复杂度差异</strong>。

### Python 也在优化，旧跑分不能代表今天的差距

后来合入的 [PR #245](https://github.com/Ascend/TransferQueue/pull/245) 让 Python 查询直接取所需的行和列，避免先复制大范围状态。该 PR 的本地 ZMQ 测试里，64 条高索引样本的生产状态查询从 **2.110 ms 降到 0.381 ms**；4,096 行的稠密查询则几乎没变。[PR #246](https://github.com/Ascend/TransferQueue/pull/246) 又移除了消费标记时重复的索引构造，并减少 `BatchMeta` 打包时的临时对象。

这两项都没换语言。它们不能和上面的 34.3×、421.6× 直接相除：请求类型、负载和计时口径都不同。**发布表列的是那一组旧基线与 Rust 实现的整体差距，不能当作升级后的 Python 对 Rust 的新对照。** [v0.2.0 库默认配置](https://github.com/Ascend/TransferQueue/blob/v0.2.0/transfer_queue/config.yaml)仍是 Python；[跨节点压测脚本](https://github.com/Ascend/TransferQueue/pull/251)可选择后端，并默认选 Rust。压测脚本的默认值不是库的默认值。

### 小实验：固定查询逻辑，只换语言或布局

官方的 421.6× 同时换了请求循环、状态结构和编解码。为了拆开看，我在同一颗 CPU 的一个逻辑核上，写了三个等价的**单线程查找循环**：从给定起点按顺序找前 32 条就绪记录。固定 4,096 条样本、相同的就绪状态和查询起点；只改变实现语言，或把状态表从「每 64 个槽才有一条有效样本」压紧为连续 4,096 个槽。压紧前后都返回相同的逻辑行，六种组合的校验和一致。

每格为 7 轮中位数，单位 **µs/查询，越小越好**。AMD EPYC 9V74，CPython 3.12.16、GCC 14.2.0 `-O3`、rustc 1.86.0 `-C opt-level=3`。计时不含进程启动、建表或编译。[三个版本的源码与逐轮结果](https://github.com/quan-yi-ai/quan-yi-ai.github.io/tree/main/examples/transferqueue-metadata-scan)

| 实现 | 紧凑表：4,096 槽 | 稀疏表：262,144 槽 |
| --- | ---: | ---: |
| 纯 Python | 4.32 | 178.12 |
| C++ | 0.0294 | 1.46 |
| Rust | 0.0374 | 2.39 |

横着读，是**布局**：三种语言都能靠压紧状态表减少空槽扫描。竖着读，是**执行方式**：同布局下，两个原生循环都明显快于纯 CPython 逐项执行；而且在这个小实验里 **C++ 两列都比 Rust 快**。这是这两份编译实现的结果，不是所有场景的语言排名。

这个实验没有多线程、ZMQ、MessagePack、Ray 或 Tensor 传输，也没有复现项目实际的位图、并发采样和元数据编码。因此它不测 GIL 竞争、不比较两种原生 Controller 的吞吐，更不能和官方 421.6× 直接相乘或相除。如果把扫描交给 NumPy 或 PyTorch 的原生算子，那也不是此处的纯 Python 循环。

## 五　Python、C++ 与 Rust 的系统选型

回到开头的 `GET_META`：Trainer 只想知道一批样本是否就绪，这次请求不需要把 Tensor 搬进 Controller。选型要分成两步：**先判断这段逻辑要不要移出 Python，再判断原生模块用 Rust 还是 C++。** 后一个问题不能用前一个问题的跑分来回答。

### 为什么不全用 Python？

<strong>Python 的长处是把系统接起来。</strong> Ray Actor 的部署和发现、训练侧的调用、配置和调试都能沿用现有生态。NumPy、PyTorch 等库的大块计算本来也可以在原生代码里执行，所以「用 Python」不等于「每一步都在解释器里算」。

这里的问题是高频 RPC 一次只处理少量元数据，每次却都要经过 Python 请求循环、对象处理、状态检查和回复编码。在 PR 使用的普通 CPython 配置下，同一进程的 Python 线程不能靠加线程并行执行这些 Python 字节码；`asyncio` 能重叠 I/O 等待，不会替状态扫描并行计算。先改轮询、状态表示和编码仍然有价值；把整个高频路径放进原生模块，则能避免在每次 RPC 上反复跨回 Python。这个判断针对该实现，不适用于所有 Python 运行时。[CPython 的 Free-threading 说明](https://docs.python.org/3/howto/free-threading-python.html)

### 为什么不改成 Python 多进程？

[Python 多进程](./python-concurrency-runtime.md)可以让独立 CPU 任务并行，但 Controller 不只是一个计算函数。比如一个 worker 收到字段就绪通知，另一个 worker 正在判断同一 Partition 哪些样本可取，它们必须看到一致的状态，不能各自复制一份后随意更新。多进程方案仍可做，但要设计进程间通信、共享内存与同步，或把 Partition 按进程分片并处理跨分片请求。

RFC 中恰好有人提出「一个 Partition 配一个 Python 进程」。[作者给出的理由](https://github.com/Ascend/TransferQueue/issues/220#issuecomment-7210112401)是：每个进程要管理自己的 ZMQ 上下文和 socket，还要把请求路由到正确的分区；实际同时活跃的分区通常不多，收益未必抵得上复杂度。这是在解释为什么没走 Python 多进程，不是为什么不用 C++。

[Ray Actor](./ray-distributed-framework.md)解决的是进程的部署、发现和调用，不会自动把这个 Actor 内的元数据循环拆到多核。该 RFC 选择在原 Actor **进程内**替换请求引擎，让状态不额外跨进程；已有的客户端 ZMQ 通信仍然存在。C++ 也能做出同样的进程内设计。

### C++ 和 Rust 都能跑这条路径，差别在哪？

<table align="center">
<thead>
<tr><th scope="col">语言</th><th scope="col">优势与代价</th></tr>
</thead>
<tbody>
<tr><th scope="row">Python</th><td>编排和迭代快，容易接 Ray、PyTorch；高频小请求要警惕解释器、对象和序列化的固定开销。</td></tr>
<tr><th scope="row">C++</th><td>原生性能、数据布局控制强，容易复用已有 C++ / CUDA / 通信库；用 RAII 和智能指针管理资源，但共享对象的生命周期和同步仍需代码、审查和测试保证。</td></tr>
<tr><th scope="row">Rust</th><td>同样能直接操作紧凑数据、运行原生并发；Safe Rust 把借用、生命周期和线程间共享的部分约束交给编译器检查。代价是共享状态设计、学习成本、Rust 工具链和跨语言打包。</td></tr>
</tbody>
</table>

如果用 C++，同样能在 Ray Actor 里通过 [pybind11](https://pybind11.readthedocs.io/en/stable/advanced/misc.html#global-interpreter-lock-gil) 嵌入模块，让不碰 Python 对象的原生路径脱离 GIL；Dense Row、位图和 MessagePack 也都能照样实现。<strong>绕开 GIL、使用紧凑数据结构，都不是 Rust 独有的能力。</strong>

即使只比较性能，C++ 也不是退而求其次。两者都编译为机器码，都能用连续内存、位操作和 SIMD。比如每次用一个 64 位机器字筛 64 个候选位，C++ 的 `uint64_t` 和 Rust 的 `u64` 都能表达同样的操作。这个请求最终跑多快，更值得看实际扫描了多少内存、分配和复制了几次、线程等锁多久，而不是仅看语言。已有 C++、CUDA 或通信库需要复用时，C++ 的集成成本也可能更低。

更具体地说，假设一边在编码 `GET_META` 的回复，另一边要清理 Partition。回复如果还借着 Partition 里的内存，清理时就不能先把它回收。C++ 可以用 RAII、`shared_ptr` 或复制出独立缓冲，把这条规则落实下来；Rust 则可以让借用的生命周期受编译器约束，或把要跨线程共享的不可变字节放进 `Arc<[u8]>`。PR 确实用后者表示了一部分 MessagePack 元数据。这个例子说明的是所有权怎么表达，不是说 Rust 自动保证清理和读取的业务顺序正确。锁竞争、死锁、请求顺序、FFI 与 `unsafe` 边界仍须验证。[Rust 的 Send 与 Sync](https://doc.rust-lang.org/book/ch16-04-extensible-concurrency-sync-and-send.html)

### 放回 TransferQueue：为什么这个模块适合 Rust？

<strong>公开材料能确认的是实现取舍，不是团队淘汰 C++ 的全部理由。</strong> [RFC #220](https://github.com/Ascend/TransferQueue/issues/220) 提出保留 Python/Ray 外壳，用 PyO3 把 Rust 元数据引擎放进同一进程；[合入的 PR #223](https://github.com/Ascend/TransferQueue/pull/223) 用原生代码处理 ZMQ、位图状态和编解码，并为 Linux 构建预编译的 `abi3` wheel。项目公开对比是原 Python Controller 与重构后的 Rust Controller，没有同条件的原生 C++ Controller 对照。上面的小实验能回答「C++ 能不能把同样一段循环跑快」，不能回答「团队为什么没选 C++」。

从这个模块的职责看，**Rust 的吸引力是能把高频原生处理和共享状态的所有权规则放在同一个小模块里，而不用重写 Python 调度层。** 如果团队已有可复用的 C++ Controller、依赖大量现成 C++ 库，或主要维护者更熟悉 C++，选择 C++ 也合理。这里值得借鉴的是拆分边界，而不是「遇到性能问题就换成 Rust」。要比较两种原生实现的性能，至少应固定协议、数据结构、线程模型和负载，再测吞吐、P99 与资源开销。

## 六　数据面抽象与 PayloadTransfer

回到开头的例子：控制面告诉 Trainer 哪些样本可用，训练进程接下来还要取回实际的 Tensor。

另一个方向见 [RFC #208](https://github.com/Ascend/TransferQueue/issues/208) 与 [PR #214](https://github.com/Ascend/TransferQueue/pull/214)。它们关注 SimpleStorage 的 PUT / GET / UPDATE 如何不依赖某个固定网络后端。

合入的实现引入 <strong>PayloadTransfer</strong>，使 Manager 继续负责路由与结果组装，StorageUnit 继续负责字段读取、解析和写入，而传输适配器负责连接、消息协议、数据搬运与完成语义。

抽象之所以重要，是因为 ZMQ、UCX、NIXL 或 RDMA 相关方案的差别不只是更换一个 Socket：它们可能使用不同的 Buffer 注册、内存区域描述、直接写入最终输出、请求完成确认和失败恢复机制。

例如 GET 时，若接收方已经知道 Tensor 的布局并预先分配最终输出 Buffer，支持 Direct Placement 的后端可能直接填充指定 Span；但前提是要正确处理 <strong>dtype / shape 校验、内存所有权、Buffer 生命周期、异步完成和失败后的重试</strong>。接口不清晰，低层通信再快也可能造成数据覆盖或过早释放。

PR #214 引入的抽象已随 v0.2.0 交付，SimpleStorage 默认仍走 ZMQ；**UCX、NIXL 或 RDMA 在这里是后续可接入的方向，不是本版随包交付的 SimpleStorage 传输后端。** 本版已发布的 RDMA BufferPool 优化对应 MooncakeStore，不能把那组吞吐提升归到 `PayloadTransfer` 或 Rust Controller 上。

## 七　总结：控制面与数据面的架构取舍

TransferQueue 的这两条路线形成了一个有用的对照：

- <strong>控制面重构</strong>：高频请求集中在 Python 热路径，问题涉及串行处理、编解码和稀疏状态结构。解决思路是 Rust 引擎与数据结构、协议共同重构。
- <strong>数据面解耦</strong>：业务逻辑绑定既有 ZMQ 通信路径，问题是后续扩展不同传输后端困难。解决思路是先定义可替换的接口，再在可靠的内存与完成语义下实现不同后端。

基础设施性能问题可以沿以下顺序分析：先定位<strong>控制面还是数据面</strong>，再判断瓶颈来自<strong>算法复杂度、数据表示、运行时并发还是通信带宽</strong>，最后才决定用 Python、C++、Rust 或新的网络后端。

对 RL 后训练基础设施而言，真正重要的是让高频调度、样本状态管理与大规模 Payload 传输各自有清晰的所有权和扩展边界。

## 参考与进一步阅读

- [TransferQueue 项目](https://github.com/Ascend/TransferQueue)
- [RFC #220：并发 Rust Controller](https://github.com/Ascend/TransferQueue/issues/220)
- [PR #221：Native MessagePack Metadata](https://github.com/Ascend/TransferQueue/pull/221)
- [PR #223：Rust Controller](https://github.com/Ascend/TransferQueue/pull/223)
- [RFC #208：PayloadTransfer 接口](https://github.com/Ascend/TransferQueue/issues/208)
- [PR #214：SimpleStorage 传输层抽象](https://github.com/Ascend/TransferQueue/pull/214)

Controller RPC 的数字来自项目报告；本文独立运行的是上面的三语言扫描小实验，没有复测完整 Controller。
