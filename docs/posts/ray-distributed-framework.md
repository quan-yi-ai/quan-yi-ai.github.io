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
</div>

把四个平方计算发给 Ray，每次提交都会得到一个 <strong>ObjectRef</strong>。你可以像第一个例子那样等待结果，也可以像后面的 <code>produce → consume</code> 那样把引用直接交给下游 <strong>Task</strong>。如果多次调用必须更新同一个远端计数器，就改用能在调用之间保留状态的 <strong>Actor</strong>。先在代码里看清这三件事，再追踪集群怎样放置任务、传递结果，以及 vLLM 为什么用 Actor 管理长驻的推理 Worker。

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

上例把 `ref_a` 作为顶层参数传给 `consume`。Ray 等数据可用后才运行消费者，`consume` 收到的是列表 `[1, 2, 3]`，Driver 不必先取回它。如果改成传 `[ref_a]`，列表里的引用不会被自动解包；消费者会收到包含 ObjectRef 的列表。在需要逐步收结果时，`ray.wait(refs, num_returns=1)` 返回就绪、未就绪两组引用，不直接返回对象值。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure asb-figure--cover" style="--asb-figure-width: 670px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大 Ray ObjectRef 数据依赖图"><img width="670" height="345" src="../public/diagrams/ray-object-dag.svg" alt="Ray 的任务数据依赖和 Object Store" loading="lazy" /></button></div>
  <figcaption><div align="center">传递 ObjectRef 描述依赖，真正的对象值可在其他 Worker 或节点上。</div></figcaption>
</figure>
</div>

为了读懂上面的例子，可以画一张逻辑图来区分三类关系。它们不是三种可互换的调度依赖：例如对象未就绪会阻止顶层消费者运行，但提交另一个调用不代表需要等它执行完。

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

Ray 决定任务可以在哪个节点运行，框架里的 GPU kernel 和 NCCL 传输则由模型执行方负责。任务放在哪和结果放在哪也是两回事：沿上文的 `produce → consume`，接着看对象为什么会保留，以及故障后哪些状态能找回。

## 三、对象生命周期与故障恢复

Ray 将对象引用与对象值分别管理。结果可能存在 Object Store 中，需要它的 Worker 可能通过本地访问或跨节点传输取得对象。对象的生命周期还会受引用计数、内存使用和系统配置影响。

还是上面的 `produce → consume`。假设 `produce` 返回足够大的结果，值单独放在另一个节点的 Object Store 中。调用 `produce.remote()` 的 Driver 是 `ref_a` 的所有者，生成值的 Worker 不一定与它在同一台机器。

- **只丢了值，Driver 还活着**：先找其他节点的副本；没有副本时，若 Ray 仍保留任务依赖且允许重试，可以重跑 `produce`，再将重建的结果交给 `consume`。把输入改成直接通过 `ray.put()` 放进集群、又无剩余副本的对象，就没有生成 Task 可以重跑。
- **Driver 本身退出**：即使另一个 Worker 还持有 `ref_a`，也不能靠重跑 `produce` 接管原引用；这个 Worker 再取值会收到 `OwnerDiedError`。[Ray 的对象故障恢复说明](https://docs.ray.io/en/latest/core/fault-tolerance/objects.html)

排查时先分清坏的是一次调用、一个有状态进程，还是已生成的结果：

- **Task 调用失败**：是否重试看配置和失败类型。若任务已经写过外部系统，重试可能重复这项操作；应用需要另外保证幂等或去重。
- **Actor 进程故障**：可配置重启与方法重试，但进程内业务状态不会在所有场景下自动恢复；需要显式持久化或重建。
- **对象不可用**：先区分值与所有者是否分别还在。要靠重执行恢复，生产任务还必须能重放；有外部输入或副作用时，不能把重跑等同于取回原结果。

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

# 回到 Node A，确认两台机器和两张 GPU 已加入
ray status

# 在这个 Ray 集群中只启动一个 vLLM 服务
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

延续上面的双节点部署：服务没就绪，可能是第二张 GPU 没被 Ray 发现，也可能是 Actor 已经运行，却在等 vLLM 或 NCCL 初始化。前者先看 Cluster 资源，后者先看 Actors 和进程日志。Ray Dashboard 的 Cluster、Jobs、Actors、Metrics、Logs 各看一层，下面按故障现象归纳排查入口。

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
<td>集群资源、放置组</td>
<td>资源总量及放置约束</td>
</tr>
<tr>
<td>Actor 创建或运行失败</td>
<td>Actor 日志</td>
<td>Actor 异常栈、模型加载与环境</td>
</tr>
<tr>
<td>推理吞吐低，GPU 利用率低</td>
<td>系统与业务指标</td>
<td>负载、等待、并行策略及内核</td>
</tr>
<tr>
<td>跨节点 GPU 通信失败</td>
<td>日志与节点网络状态</td>
<td>NCCL、网络设备和端口</td>
</tr>
<tr>
<td>Ray 控制服务异常</td>
<td>Ray 系统日志</td>
<td>GCS、Dashboard Agent、节点服务</td>
</tr>
</tbody>
</table>

### vLLM Worker 启动异常的排查流程

假设 vLLM 使用 Ray Executor 启动后一直没有进入服务就绪状态。

先确认 <strong>Ray 是否能发现足够的 GPU</strong>。如果资源不够，检查节点、Placement Group、资源占用。如果 GPU 资源已经预留，再检查 Worker Actor 的生命周期；Actor 启动失败应重点查看其日志。如果 Actor 已运行，但停在模型初始化或集合通信阶段，再分析 vLLM 和 NCCL 的日志。

这样可以将资源调度、Actor 生命周期和模型初始化问题分别定位。Dashboard 的具体入口和可用指标会因版本以及监控部署而变化。

## 六、Ray 在 RL 基础设施中的职责边界

回到开头 `produce → consume` 的写法，把两个远程函数换成 Rollout 和 Reward：前者占一张 GPU，产出一批回答；后者收到结果引用，就能在数据就绪后打分。换成真实训练，还有个问题 Ray 不知道：哪几条回答属于同一组、是否来自 Trainer 允许的策略版本。这要用训练框架的规则来判。

### 用一批 rollout 样本看三条边界

Rollout 要先拿到 GPU 才能启动。Ray 可以按框架的 Placement Group 成组预留资源；它不会替你决定 TP 大小、建立 NCCL 通信组，或者限制一个 Actor 的显存用量。

Rollout 实际生成后，可以把 ObjectRef 直接交给 Reward，不必由 Driver 把回答取到本地再转发。引用连接了数据依赖，实际数据跨节点时仍可能需要搬运。这个机制也不是模型权重、KV Cache 或专用样本存储的传输协议。

Reward 完成后，Trainer 是否能用它，取决于组内其他回答、所需字段和策略版本。Ray Actor 可以保存模型状态，但何时发布新权重、哪些旧版本样本还能训练，仍由上层框架决定。

在 [verl 的例子](./rl-posttraining-frameworks.md#verl-batch-flow)里，Ray 主要回答「角色放在哪、调用怎么发」，Trainer 则决定「下一步该生成、打分，还是更新策略」。资源成组预留的细节可查 [Ray Placement Groups](https://docs.ray.io/en/latest/ray-core/scheduling/placement-group.html)。

<div id="七、总结-ray-的执行模型与系统边界" aria-hidden="true"></div>

## 附录：早期 Ray 的两级调度

下面不是现在的 Ray 任务路径。只想知道今天一个 Task 怎么被放到 Worker，上面的 Raylet、对象依赖和资源放置已经够用。

<details>
<summary>历史资料：早期两级调度的三张图</summary>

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

</details>

## 参考资料与延伸阅读

[Ray Core 官方入门](https://docs.ray.io/en/latest/ray-core/walkthrough.html) · [Ray Tasks](https://docs.ray.io/en/latest/ray-core/tasks.html) · [Ray Actors](https://docs.ray.io/en/latest/ray-core/actors.html) · [Ray Objects](https://docs.ray.io/en/latest/ray-core/objects.html)

[Ray Fault Tolerance](https://docs.ray.io/en/latest/ray-core/fault-tolerance/index.html) · [Ray Dashboard](https://docs.ray.io/en/latest/ray-observability/getting-started.html)

[vLLM Distributed Serving](https://docs.vllm.ai/en/latest/serving/distributed_serving/) · [Ray GitHub](https://github.com/ray-project/ray) · [vLLM GitHub](https://github.com/vllm-project/vllm)

