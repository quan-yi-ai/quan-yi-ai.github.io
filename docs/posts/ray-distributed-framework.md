---
title: Ray 分布式执行：任务调度、对象管理与 vLLM 推理
description: 从 Task、Actor、ObjectRef 到 Raylet、GCS、Object Store，再到 Ray + vLLM 的分布式推理与故障排查。
sidebar: false
aside: right
outline: [2, 2]
pageClass: asb-reading
editLink: false
lastUpdated: false
tags: [inference, training]
---

<div class="asb-story-header">
  <div class="asb-story-breadcrumb"><a href="./index.md">← 返回文章列表</a></div>
  <h1 id="ray分布式计算框架" tabindex="-1">Ray 分布式执行：任务调度、对象管理与 vLLM 推理</h1>
  <p class="asb-story-subtitle"><strong>从 Task、Actor、ObjectRef 到分布式推理资源编排</strong></p>
  <p class="asb-story-deck">将一个 Python 函数放到多台机器上执行，除了远程调用，还需要决定任务在哪里运行、结果在哪里保存、依赖如何传递，以及 Worker 失败以后怎样恢复。沿一组真实代码追踪 Ray 的分布式执行机制。</p>
</div>

Ray 的分布式执行模型以三个基础概念为核心：<strong>Task</strong> 负责一次性远程计算，<strong>Actor</strong> 提供持久状态，<strong>ObjectRef</strong> 表示结果引用与数据依赖。理解这三者之后，才能解释 Raylet、GCS、Object Store 和 Ray 在 vLLM 分布式推理中的作用。

## 一、Ray Core：Task、Actor 与 ObjectRef

### Task：无状态远程任务

```python
import ray

ray.init()

@ray.remote
def square(x):
    return x * x

refs = [square.remote(i) for i in range(4)]
print(ray.get(refs))  # [0, 1, 4, 9]
```

`square.remote(i)` 返回的是一个 <strong>ObjectRef</strong>，而不是函数执行结果，也不是普通任务 ID。Driver 可以先提交多个独立的 Task，再用 `ray.get` 等待结果。这类任务适合数据预处理、独立评估或仿真。远程执行不保证一定与串行运行相比更快；细粒度任务还要考虑调度、序列化和对象传输成本。

### Actor：有状态的远程执行单元

```python
@ray.remote
class Counter:
    def __init__(self):
        self.value = 0

    def inc(self):
        self.value += 1
        return self.value

counter = Counter.remote()
print(ray.get(counter.inc.remote()))  # 1
print(ray.get(counter.inc.remote()))  # 2
```

Actor 通过远程方法操作自己的状态，适合模型 Worker、持续运行的服务或参数状态。<strong>状态持续存在不等于每个方法都可以并发执行</strong>：普通 Actor、异步 Actor 和并发组的执行语义不一样。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure asb-figure--cover" style="--asb-figure-width: 630px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大 Ray Task Actor 生命周期图"><img width="630" height="325" src="../public/diagrams/ray-task-actor.svg" alt="Ray Task 一次执行与 Actor 有状态进程对比" /></button></div>
  <figcaption><div align="center">Task 与 Actor：一次性远程执行与持续维护状态的远程进程。</div></figcaption>
</figure>
</div>

### ObjectRef 与任务依赖

```python
@ray.remote
def produce():
    return [1, 2, 3]

@ray.remote
def consume(values):
    return sum(values)

ref_a = produce.remote()
ref_b = consume.remote(ref_a)
print(ray.get(ref_b))  # 6
```

顶层传入的 `ObjectRef` 可以建立执行依赖，消费者无需先在 Driver 上获取生产者的数据。Ray 会在依赖就绪后安排执行。在需要逐步获取完成结果时，`ray.wait(refs, num_returns=1)` 返回就绪与未就绪的 <strong>引用列表</strong>，不是直接返回数据对象。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure asb-figure--cover" style="--asb-figure-width: 670px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大 Ray ObjectRef 数据依赖图"><img width="670" height="345" src="../public/diagrams/ray-object-dag.svg" alt="Ray 的任务数据依赖和 Object Store" loading="lazy" /></button></div>
  <figcaption><div align="center">传递 ObjectRef 描述依赖，真正的对象值可在其他 Worker 或节点上。</div></figcaption>
</figure>
</div>

动态任务图既可以描述对象依赖，也可以记录任务调用关系和 Actor 状态顺序。三类边应分开理解：

<table align="center">
<thead>
<tr>
<th>图中关系</th>
<th>表示什么</th>
</tr>
</thead>
<tbody>
<tr>
<td>数据边（Data Edge）</td>
<td>生产者生成对象，消费者读取该对象</td>
</tr>
<tr>
<td>控制边（Control Edge）</td>
<td>一个远程调用派生或提交另一个调用</td>
</tr>
<tr>
<td>有状态边（Stateful Edge）</td>
<td>同一个 Actor 连续方法调用间的状态依赖</td>
</tr>
</tbody>
</table>

数据对象、远程函数调用和 Actor 方法调用构成这种逻辑图的节点。Actor 方法的真实并发与顺序仍由 Actor 类型和配置决定，不能从示意关系推出所有调用都必须串行。

## 二、Ray 集群架构与分布式任务调度

沿用上节的远程任务：提交调用以后，Ray 要先确认依赖和资源是否就绪，再安排 Worker 执行。如果结果留在另一个节点，还要把数据送到消费者所在的位置。下面按这些工作看 Driver、Raylet、GCS 和对象存储的分工。

<table align="center">
<thead>
<tr>
<th>组件</th>
<th>主要负责</th>
<th>不应该误解成</th>
</tr>
</thead>
<tbody>
<tr>
<td>Driver</td>
<td>创建 Actor、提交任务、运行上层业务逻辑</td>
<td>执行所有远程计算的中央进程</td>
</tr>
<tr>
<td>Worker</td>
<td>执行 Task 或 Actor 方法</td>
<td>永远具有相同的生命周期</td>
</tr>
<tr>
<td>Raylet</td>
<td>本节点资源、Worker 管理和调度协作</td>
<td>只接受中央调度器指令的被动执行器</td>
</tr>
<tr>
<td>GCS（Global Control Service）</td>
<td>节点、Actor、Placement Group 等集群级元数据</td>
<td>存放所有对象和 Tensor 的数据存储</td>
</tr>
<tr>
<td>Object Store</td>
<td>缓存和共享部分 Ray 对象</td>
<td>GCS 元数据服务</td>
</tr>
</tbody>
</table>

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure asb-figure--cover" style="--asb-figure-width: 760px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大 Ray GCS Raylet Object Store 架构图"><img width="760" height="392" src="../public/diagrams/ray-cluster-architecture.svg" alt="Ray 集群控制面、Raylet、Worker 与对象存储的关系" loading="lazy" /></button></div>
  <figcaption><div align="center">控制元数据、任务调度与实际对象传输属于不同层面。</div></figcaption>
</figure>
</div>

### 节点级调度与资源放置

Head 节点提供关键控制服务，但 Ray 的调度涉及节点级资源管理、对象依赖和放置约束，并不是每次 Task 都由一个中央服务逐一挑选最优机器。

实际阅读任务调度时，更值得依次考虑：<strong>资源够不够、ObjectRef 依赖是否就绪、数据在哪个节点、Actor 是否有明确的放置约束</strong>。CPU/GPU 资源规格、Placement Group 和节点可用性都可能影响调度结果。

Ray 对资源的分配和执行地点的决定，不等于它同时负责业务框架内部的 GPU Kernel 或 NCCL 数据传输。


任务放在哪和结果放在哪是两回事。接下来沿 `produce → consume` 看对象的生命周期，以及节点失败会影响哪一环。

## 三、对象生命周期与故障恢复

Ray 将对象引用与对象值分别管理。结果可能存在 Object Store 中，需要它的 Worker 可能通过本地访问或跨节点传输取得对象。对象的生命周期还会受引用计数、内存使用和系统配置影响。

故障恢复可分为三个层面：

- Task 出错：能否重试取决于配置、失败类型以及任务是否包含外部副作用；重试可能导致外部操作重复执行。
- Actor 进程故障：可配置重启与方法重试，但进程内业务状态不会在所有场景下自动恢复；需要显式持久化或重建。
- 对象或节点丢失：某些情况下可尝试重建对象，但并非一切对象都可以恢复，特别是有外部输入或不可重放副作用的计算。

GCS 主要管理集群级控制信息，而非保存全部对象数据或提供对所有 Actor 状态的自动回放。任务重试、对象重建与 Actor 状态恢复具有不同的机制和约束，实际行为还受任务所有权、系统配置与 Ray 版本影响。

## 四、Ray 与 vLLM 的分布式推理架构

在多 GPU 推理场景中，需要区分分布式资源管理与模型执行两类职责。

<strong>Ray 管理 Worker 的分布式创建与资源放置；vLLM 负责模型加载、执行引擎、TP/PP 策略和所需 GPU 通信的初始化。</strong> GCS 并不参与执行模型的 NCCL AllReduce。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure asb-figure--cover" style="--asb-figure-width: 690px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大 Ray vLLM 资源管理示意"><img width="690" height="356" src="../public/diagrams/ray-vllm-boundary.svg" alt="Ray 负责 GPU Worker 放置，vLLM 负责模型执行和 NCCL 通信" loading="lazy" /></button></div>
  <figcaption><div align="center">Ray 解决 Worker 放在哪里，vLLM 解决 GPU Worker 如何协作计算。</div></figcaption>
</figure>
</div>

### 双节点张量并行部署示例

设 Node A 和 Node B 各有一张 GPU，先使其加入同一个 Ray 集群，再让 vLLM 采用 Ray Executor 与两卡 TP：

```bash
# Node A
ray start --head --port=6379

# Node B：用 Head 的真实地址替换占位符
ray start --address="<HEAD_IP>:6379"

# 在能够连接 Ray 集群、访问模型的环境中
vllm serve "<MODEL_PATH>" \
  --tensor-parallel-size 2 \
  --distributed-executor-backend ray
```

该示例用于说明资源与执行后端的配置关系，不包含完整的集群部署准备步骤。分布式部署还要保证版本兼容、模型文件访问、GPU/NIC 设备可见性、网络与通信库配置。

启动流程可以拆成三段：

1. <strong>Ray 集群资源检查</strong>：节点是否加入、两张 GPU 是否能被调度，Placement Group 是否能满足资源预留。
2. <strong>vLLM Worker 初始化</strong>：Worker Actor 是否正确创建，模型权重分片与运行时是否准备好。
3. <strong>GPU 通信与实际推理</strong>：NCCL 等通信库能否完成初始化，TP Worker 是否能够执行真正的计算。

Ray Actor 启动成功，不等于 NCCL 一定可用。vLLM 也存在不使用 Ray 的其他执行后端，选择依赖部署规模和条件。

## 五、Ray Dashboard 与分布式故障排查

Ray Dashboard 提供 Cluster、Jobs、Actors、Metrics、Logs 等观察入口。排查分布式问题时，应先根据故障现象确定所在层级，再选择相应的日志、资源状态或性能指标。

<table align="center">
<thead>
<tr>
<th>故障现象</th>
<th>首先观察</th>
<th>后续排查</th>
</tr>
</thead>
<tbody>
<tr>
<td>Worker 节点未加入</td>
<td>Cluster / 节点状态</td>
<td>网络、Head 地址、Ray 版本与启动日志</td>
</tr>
<tr>
<td>请求 GPU 后始终 Pending</td>
<td>Cluster 资源、Placement Group</td>
<td>资源总量及放置约束</td>
</tr>
<tr>
<td>Actor 创建或运行失败</td>
<td>Actors + Logs</td>
<td>Actor 异常栈、模型加载与环境</td>
</tr>
<tr>
<td>推理吞吐低，GPU 利用率低</td>
<td>Metrics + 业务指标</td>
<td>负载、等待、并行策略及内核</td>
</tr>
<tr>
<td>跨节点 GPU 通信失败</td>
<td>Logs、节点网络状态</td>
<td>NCCL、网络设备和端口</td>
</tr>
<tr>
<td>Ray 控制服务异常</td>
<td>Ray 系统日志</td>
<td>GCS、Dashboard / Agent 与节点服务</td>
</tr>
</tbody>
</table>

### vLLM Worker 启动异常的排查流程

假设 vLLM 使用 Ray Executor 启动后一直没有进入服务就绪状态。

先确认 <strong>Ray 是否能发现足够的 GPU</strong>。如果资源不够，检查节点、Placement Group、资源占用。如果 GPU 资源已经预留，再检查 Worker Actor 的生命周期；Actor 启动失败应重点查看其日志。如果 Actor 已运行，但停在模型初始化或集合通信阶段，再分析 vLLM 和 NCCL 的日志。

这样可以将资源调度、Actor 生命周期和模型初始化问题分别定位。Dashboard 的具体入口和可用指标会因版本以及监控部署而变化。

## 六、Ray 在 RL 基础设施中的职责边界

在 RL 后训练中，Rollout、Reward 和 Trainer 可以由 Ray Task 或 Actor 运行，但它们之间的样本何时就绪、Microbatch 如何组织、哪个版本的策略允许消费哪些数据，并不会仅靠 Ray 的远程调用自动解决。

类似地，Ray 的 Object Store 与专门的样本数据管理、KV/模型权重传输也不是可以互相替代的工具。

可以用四个问题划定职责：

1. <strong>算力资源在哪里？</strong> Ray 等运行时负责节点/Worker 管理与资源放置。
2. <strong>计算怎么执行？</strong> 训练或推理框架负责模型计算与具体的并行实现。
3. <strong>数据存在哪里？</strong> 对象存储、样本存储和模型参数存储各有所有权。
4. <strong>业务什么时候能消费数据？</strong> 这属于算法、数据就绪与上层调度语义。

如果明确了这几条边界，就更容易判断究竟是调度开销、对象传输、GPU 通信还是训练/推理算法造成的性能问题。

### 用一批 rollout 样本看三条边界

- **资源放置。** 上层先声明训练和生成分别需要哪些资源。Ray 的 Placement Group 可以成组预留资源，并按配置尽量或严格共置、分散。GPU 资源声明解决的是能在哪运行，不会自动为你创建 NCCL 通信组、决定 TP 大小或限制显存占用。
- **数据依赖。** 一个生成任务返回 ObjectRef，后续 Ray 任务可以直接接收这个引用作为参数，不必让 Driver 先把结果取到本地再传。数据不在本节点时，仍可能发生传输；ObjectRef 也不等于 KV Cache、分布式张量或模型权重的传输协议。
- **状态与顺序。** Actor 能把引擎或配置留在进程内，但不会自动保证多个 Actor 的权重版本一致。何时发布权重、样本属于哪个策略版本、训练端什么时候可以消费，仍由上层框架定义。一个远程调用完成，不等于所有角色都已经就绪。

在 [verl 的例子](./rl-posttraining-frameworks.md#verl-batch-flow)里，Ray 主要回答「角色放在哪、调用怎么发」，Trainer 则决定「下一步该生成、打分，还是更新策略」。资源成组预留的细节可查 [Ray Placement Groups](https://docs.ray.io/en/latest/ray-core/scheduling/placement-group.html)。

## 七、总结：Ray 的执行模型与系统边界

读懂 Ray 的一条主线是：

<strong>Driver 提交 Task / 创建 Actor → ObjectRef 连接依赖 → Raylet 协作调度，GCS 管理集群控制信息 → Worker 执行计算。小结果可以随消息内联传递，其他对象可通过 Object Store 在本地共享或跨节点传输。</strong>

对应的工程问题也很具体：资源不足还是任务依赖没就绪？Actor 失败还是 GPU 通信失败？对象传输代价是否过大？故障恢复是否会重复外部副作用？

Ray 提供统一的分布式执行与资源管理抽象；模型计算、专用数据存储、GPU 集合通信和算法控制仍由相应的框架与组件承担。

## 附录：早期 Ray 的两级调度

早期 Ray 资料常将架构分为应用层（Driver、Worker、Actor）与系统层（调度、对象存储、控制元数据）。其中“Local Scheduler → Global Scheduler”的两级调度图，描述的是早期设计；不能将它直接作为当前 Ray 每次提交任务的执行路径。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 630px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：早期 Ray 应用层系统层和全局控制存储架构"><img width="630" height="326" src="../public/images/figures/ray-distributed-framework-03.png" alt="早期 Ray 应用层系统层和全局控制存储架构" loading="lazy" /></button></div>
  <figcaption><div align="center">早期架构中的 Global Scheduler、Local Scheduler、Object Store 与 GCS。图中署名：CSDN @zhaojiew10。</div></figcaption>
</figure>
</div>

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 670px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：早期 Ray 任务提交调度与负载信息传播"><img width="670" height="311" src="../public/images/figures/ray-distributed-framework-04.png" alt="早期 Ray 任务提交调度与负载信息传播" loading="lazy" /></button></div>
  <figcaption><div align="center">黑色为任务提交、蓝色为调度、红色为负载信息；属于早期两级调度模型。图中署名：CSDN @zhaojiew10。</div></figcaption>
</figure>
</div>

下面以 a 在 N1、b 在 N2 为例，展示远程加法涉及的任务放置、依赖对象定位、跨节点传输和结果返回。图中的全局调度及 GCS 对象表细节同样属于早期模型；现代实现应按 Raylet 调度、对象所有权与当前对象传输协议阅读。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 710px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：早期 Ray 跨节点 add remote 和 ray get 示例"><img width="710" height="330" src="../public/images/figures/ray-distributed-framework-05.png" alt="早期 Ray 跨节点 add remote 和 ray get 示例" loading="lazy" /></button></div>
  <figcaption><div align="center">远程计算还涉及数据依赖与对象传输。图中署名：CSDN @zhaojiew10；当前调度机制参见 <a href="https://docs.ray.io/en/latest/ray-core/scheduling/index.html">Ray Scheduling</a>。</div></figcaption>
</figure>
</div>

## 参考资料与延伸阅读

[Ray Core 官方入门](https://docs.ray.io/en/latest/ray-core/walkthrough.html) · [Ray Tasks](https://docs.ray.io/en/latest/ray-core/tasks.html) · [Ray Actors](https://docs.ray.io/en/latest/ray-core/actors.html) · [Ray Objects](https://docs.ray.io/en/latest/ray-core/objects.html)

[Ray Scheduling](https://docs.ray.io/en/latest/ray-core/scheduling/index.html) · [Ray Fault Tolerance](https://docs.ray.io/en/latest/ray-core/fault-tolerance/index.html) · [Ray Dashboard](https://docs.ray.io/en/latest/ray-observability/getting-started.html)

[vLLM Distributed Serving](https://docs.vllm.ai/en/latest/serving/distributed_serving/) · [Ray GitHub](https://github.com/ray-project/ray) · [vLLM GitHub](https://github.com/vllm-project/vllm)

任务依赖图与资源拓扑需要分别分析，性能瓶颈则需通过运行时指标定位。部署命令、Actor 调度细节和故障恢复能力需结合实际的 Ray / vLLM 版本与环境检查。
