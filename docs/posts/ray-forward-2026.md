---
title: Ray 分布式计算与大模型后训练
description: 从 Python 多进程和 KubeRay，讲到 Ray 3.0 前瞻以及 ASystem 的大模型强化学习后训练。
sidebar: false
aside: right
outline: [2, 3]
pageClass: asb-reading
editLink: false
lastUpdated: false
tags: [training, agentic]
---

<div class="asb-story-header">
  <div class="asb-story-breadcrumb"><a href="./index.md">← 返回文章列表</a></div>
  <h1 id="ray-forward-2026" tabindex="-1">Ray 分布式计算与大模型后训练</h1>
</div>

最近看了 Ray Forward 2026 的分享，把学到的知识和感兴趣的东西记在这里。

## Ray 的分布式执行是靠 Python 的 multiprocessing 吗？

之前看 Python 的时候，我们碰到过 GIL。在启用 GIL 的 CPython 里，同一个解释器里的两个线程不能同时执行 Python 字节码。一个办法就是用 `multiprocessing`：开两个进程，各有各的解释器和 GIL，有空闲的核就能同时算。

所以我今天看到 Ray，就想起了这个问题。我印象里 Ray 是用 Python 写的，可它又是个分布式计算框架，那它底层也是用 `multiprocessing` 吗？

猜对了一半。Ray 的确是把 Python 任务放到不同进程里跑，但这些进程不是 `multiprocessing.Pool` 拉起来的。Python 是我们和 Ray 打交道的接口。每个 Ray 节点在加入集群时，就会启动一个 C++ 写的 `raylet`，留在那儿管理 worker。比如两台机器各有 8 张卡，每台跑一个 Ray 节点，那就是两个 `raylet`，不是十六个。

比如我在机器 A 上调用 `f.remote(x)`。这只是提交任务，A 不用等 `f` 算完，就先拿到了一个结果引用，也就是 `ObjectRef`。假设 Ray 根据可用资源和数据位置，把任务安排到了机器 B。B 上的 `raylet` 会找一个空闲的 Python worker，没有就启动一个。要是 `x` 来自另一个任务，等那个结果准备好，B 上的 worker 再执行 `f`。

我在 A 上要用结果，就调 `ray.get(ref)` 等它算完。如果只是想让下一个任务接着算，直接把引用传过去就行，不用先把结果搬回 A。

至于同一个 Actor 里的 `async`，那是另一回事。一个方法等 I/O 时，可以先让另一个方法跑一会儿；要是两个方法都在做纯 Python 计算，这样还是没绕过 GIL。

### 什么是 KubeRay？

这次分享提到了 KubeRay。它是 Kubernetes 上负责部署和管理 Ray 集群的控制器。要弄清它管什么，得先看 Kubernetes 管哪一层。

Kubernetes 用来在多台机器上部署和管理容器化程序。比如一个推理服务需要三个副本，每个副本要一张 GPU，Kubernetes 会根据资源把副本安排到合适的机器上。如果副本丢了，相应的控制器会尝试补齐。

Kubernetes 调度的单位是 Pod，不是单个容器。一个 Pod 可以装一个或多个一起运行的容器，由 Kubernetes 放到一台机器上。普通 Linux 容器共享宿主机内核，不等于一台虚拟机。

KubeRay 按配置创建 Ray 的 head Pod 和 worker Pod。每个 Pod 对应一个 Ray 节点，各有一个 `raylet`，即使两个 Pod 落在同一台机器上也是如此。集群启动之后，Kubernetes 管 Pod 放在哪台机器上，Ray 管 Task 或 Actor 交给哪个 Ray 节点。Ray 也能直接部署在机器上，并不依赖 Kubernetes。

如果一个 GPU Actor 迟迟没启动，先看 worker Pod 有没有被 Kubernetes 放到机器上。Pod 已启动、Ray 也认到了这个节点，再查 Ray 那一层的 GPU 和其他资源是否满足要求。

Pod 补回来也不等于训练恢复了。能不能从上一步继续，还要看训练状态能否恢复、通信组能否重建。

## Ray 3.0 前瞻

### Ray 近几年用在哪些地方

近几年 Ray 用得比较多的有三个方向：

1. **大模型强化学习后训练（RL 后训练）**。这里不只有训练，还包括推理采样（inference）、沙箱（sandbox）和智能体（agents）。这几部分都有各自的分布式和规模化需求，故障处理方式和硬件要求也不一样。把它们放在一起跑，就有大量的任务调度和数据流转。

2. **多模态数据处理**。

3. **机器人（Robotics）相关的计算和数据处理**。

### Next Ray：Ray 3.0 想做什么

1. 支持 **10 万节点以上的数据中心规模负载**。这是目标，不是已经验证的集群规模。

2. 面向智能体（Agent）和 Agentic 应用来设计。

3. 保证系统的正确性，同时让使用者能理解系统的行为。

### Ray 3.0 为什么要改？以故障处理为例

这次分享从三个方面解释 Ray 3.0 为什么要改：

- 故障处理（Failure Handling）

- 自动扩缩容（Autoscaling）

- 调度（Scheduling）

拿故障处理来说，希望 Ray 先发现哪个节点出了问题，再把故障信息告诉应用。至于是重启一个进程、重建一组进程，还是少一个进程接着跑，要看应用手上有什么状态、哪些工作能单独重做。同样是一个节点挂了，下面三个场景的处理方式就不一样：

- **Ray Serve** 要尽量维持服务延迟。还有健康副本时，后续请求可以先交给已有的健康副本，不用等替补副本启动。

- **分布式训练**通常要等整个 worker 组都健康才能继续。比如同步训练里掉了一个 rank，常见做法是重建整组 worker，从同一个完整的 checkpoint 恢复。

- **Ray Data** 想尽快跑完整个作业。数据块丢了，重算生成这个块所需的任务就行，不用把整个作业重跑一遍。

拿 Ray Data 的对象重建来说：如果 Ray Core 在后台重跑丢失数据的生产任务，而 Ray Data 仍把它们记为已完成，就会照常继续提交新任务。重算和新任务挤在一起，数据可能频繁溢写到磁盘，甚至耗尽内存。关键不在该不该重跑，而在于调度器要知道这批重算也在占资源。

<figure class="asb-figure asb-figure--cover" style="--asb-figure-width: 800px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：不同应用的容错要求"><img width="1096" height="672" loading="lazy" src="../public/images/figures/ray-forward-2026/01.png" alt="不同应用的容错要求" /></button></div>
  <figcaption style="position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%);white-space:nowrap">不同应用的容错要求</figcaption>
</figure>

<figure class="asb-figure asb-figure--cover" style="--asb-figure-width: 800px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：内置的恢复不经过应用"><img width="1096" height="672" loading="lazy" src="../public/images/figures/ray-forward-2026/02.png" alt="内置的恢复不经过应用" /></button></div>
  <figcaption style="position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%);white-space:nowrap">内置的恢复不经过应用</figcaption>
</figure>

<figure class="asb-figure asb-figure--cover" style="--asb-figure-width: 800px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：策略应由应用决定"><img width="1096" height="672" loading="lazy" src="../public/images/figures/ray-forward-2026/03.png" alt="策略应由应用决定" /></button></div>
  <figcaption style="position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%);white-space:nowrap">策略应由应用决定</figcaption>
</figure>

### Ray 3.0 怎么改：控制面和数据面

大规模训练需要尽快拉起大量 Actor。集群规模上去以后，控制面要处理两类协调开销：

1. **一个 Actor，两方都在管。** Owner 掌握 Actor 的引用计数；GCS（Global Control Service，全局控制服务）管理 Actor 的创建、重启和销毁。创建 Actor 要在两边来回协调，规模上去后，GCS 的集中处理和这些通信就可能卡住批量启动。

2. **每个节点都要知道哪里还有资源。** 以资源更新经 GCS 汇总再传播的路径为例，节点越多，要维护的资源视图就越多。这里说的是这条路径在扩大规模时的开销，不代表所有版本的调度都走同一条路径。

<figure class="asb-figure asb-figure--cover" style="--asb-figure-width: 800px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：一个 Actor，两方在管"><img width="1096" height="672" loading="lazy" src="../public/images/figures/ray-forward-2026/04.png" alt="一个 Actor，两方在管" /></button></div>
  <figcaption style="position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%);white-space:nowrap">一个 Actor，两方在管</figcaption>
</figure>

Actor 启动和资源视图属于**控制面**；训练数据、对象和张量怎么走属于**数据面**。Ray Core 2.x 默认用节点上的 Object Store 共享和传输对象；Ray 3.0 的设计方向是把传输方式做成可插拔，让应用按场景选择共享内存或 RDMA 等路径。这里区分的是现有默认路径与设计方向，不是说 3.0 已经全面替换 Object Store。

<figure class="asb-figure asb-figure--cover" style="--asb-figure-width: 800px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：Ray Core 3.0 数据面设计方向"><img width="1096" height="672" loading="lazy" src="../public/images/figures/ray-forward-2026/05.png" alt="Ray Core 3.0 数据面设计方向" /></button></div>
  <figcaption style="position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%);white-space:nowrap">Ray Core 3.0 数据面设计方向</figcaption>
</figure>

## ASystem：把 Ray 用到大模型后训练

到了大模型后训练，这个分工就能落到具体问题上：采样和训练都要用 GPU，采得快的卡先空了出来，采得慢的卡还不能停。这时候该不该先用一部分卡开训？

### 为什么后训练比预训练难调度

预训练和 SFT 的样本事先就有，训练进程通常按相对稳定的节奏做计算和同步。强化学习后训练则要先用当前策略去采样。进入 Agentic RL 以后，一条轨迹还可能多次调用工具、等待沙箱返回，再继续生成。谁先做完、谁最后做完，光看输入长度就很难判断。

一次典型的强化学习迭代，顺序是：**读问题 → 并行采样 → 交互与打分 → 参考模型前向（如目标需要）→ 算优势并组批 → 更新策略 → 把新权重交回推理端。** 这些环节不是同一种负载：采样要调度变长请求、保留 KV；环境要管理会话和执行失败；打分可能等外部服务；训练要让一组 rank 一起参与集合通信；训练完还要同步权重。先结束采样的卡不一定能立刻开始训练，这就是后面 Pacemaker 想解决的等待。

<figure class="asb-figure asb-figure--cover" style="--asb-figure-width: 800px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：后训练的计算模式"><img width="1096" height="672" loading="lazy" src="../public/images/figures/ray-forward-2026/06.png" alt="后训练的计算模式" /></button></div>
  <figcaption style="position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%);white-space:nowrap">后训练的计算模式</figcaption>
</figure>

<figure class="asb-figure asb-figure--cover" style="--asb-figure-width: 800px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：一次 RL 迭代的七个步骤"><img width="1096" height="672" loading="lazy" src="../public/images/figures/ray-forward-2026/07.png" alt="一次 RL 迭代的七个步骤" /></button></div>
  <figcaption style="position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%);white-space:nowrap">一次 RL 迭代的七个步骤</figcaption>
</figure>

<figure class="asb-figure asb-figure--cover" style="--asb-figure-width: 800px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：预训练与后训练的调度差异"><img width="1096" height="672" loading="lazy" src="../public/images/figures/ray-forward-2026/08.png" alt="预训练与后训练的调度差异" /></button></div>
  <figcaption style="position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%);white-space:nowrap">预训练与后训练的调度差异</figcaption>
</figure>

### Ray 管进程和资源，训练引擎管计算

ASystem 用 **一个 rank 对应一个常驻 Ray Actor**。Driver 调用一组 Actor，各 rank 在自己的进程里保留模型分片、CUDA Context 和通信组；训练 worker 会有优化器状态，推理 worker 会维护 KV Cache。Actor 提供初始化、前向、训练或卸载等接口。实际的 GPU 计算和集合通信仍由引擎、算子和 NCCL 完成，不是 Ray 替它们做矩阵乘或传梯度。

比如 32 张卡做 **TP4 × PP2 × DP4**：一个模型副本由两个流水线阶段组成，每个阶段用四张卡，所以一个副本要八张卡，总共四个副本。可以用 Placement Group 预留四个 8-GPU bundle，资源齐了再启动各 rank。每个 bundle 要在同一个 Ray 节点上放得下；四个 8-GPU bundle 不是拿八台 4 卡机器就能凑出来。这里要分清：`PACK` 只决定 bundle 尽量怎么摆，**不会自动识别 NVLink 拓扑、给 rank 编号，或建好 TP/PP/DP 的 NCCL 通信组**。这些是 ASystem 和训练引擎接着做的事。

再往上一层，ASystem 把这些 Actor 组织成 Worker Group，对外给一个 `DistributedModel` 接口。Driver 调用一次 `policy.forward(batch)` 或 `policy.train(batch)`，组内的 rank 按各自分片和通信组执行。图上另一个例子是 TP8 × PP4 × DP16，一共 512 个 rank，但上层算法不用手写对这 512 个进程的循环调用。

<figure class="asb-figure asb-figure--cover" style="--asb-figure-width: 800px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：为什么是 Ray"><img width="1096" height="672" loading="lazy" src="../public/images/figures/ray-forward-2026/09.png" alt="为什么是 Ray" /></button></div>
  <figcaption style="position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%);white-space:nowrap">为什么是 Ray</figcaption>
</figure>

<figure class="asb-figure asb-figure--cover" style="--asb-figure-width: 800px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：分布式模型执行的几个基本概念"><img width="1096" height="672" loading="lazy" src="../public/images/figures/ray-forward-2026/10.png" alt="分布式模型执行的几个基本概念" /></button></div>
  <figcaption style="position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%);white-space:nowrap">分布式模型执行的几个基本概念</figcaption>
</figure>

<figure class="asb-figure asb-figure--cover" style="--asb-figure-width: 800px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：系统概念与 Ray 原语的映射"><img width="1096" height="672" loading="lazy" src="../public/images/figures/ray-forward-2026/11.png" alt="系统概念与 Ray 原语的映射" /></button></div>
  <figcaption style="position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%);white-space:nowrap">系统概念与 Ray 原语的映射</figcaption>
</figure>

<figure class="asb-figure asb-figure--cover" style="--asb-figure-width: 800px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：从 Rank 到 Ray Actor"><img width="1096" height="672" loading="lazy" src="../public/images/figures/ray-forward-2026/12.png" alt="从 Rank 到 Ray Actor" /></button></div>
  <figcaption style="position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%);white-space:nowrap">从 Rank 到 Ray Actor</figcaption>
</figure>

<figure class="asb-figure asb-figure--cover" style="--asb-figure-width: 800px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：从并行组到 Placement Group"><img width="1096" height="672" loading="lazy" src="../public/images/figures/ray-forward-2026/13.png" alt="从并行组到 Placement Group" /></button></div>
  <figcaption style="position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%);white-space:nowrap">从并行组到 Placement Group</figcaption>
</figure>

<figure class="asb-figure asb-figure--cover" style="--asb-figure-width: 800px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：从 Worker Group 到分布式模型对象"><img width="1096" height="672" loading="lazy" src="../public/images/figures/ray-forward-2026/14.png" alt="从 Worker Group 到分布式模型对象" /></button></div>
  <figcaption style="position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%);white-space:nowrap">从 Worker Group 到分布式模型对象</figcaption>
</figure>

### 一次迭代里，什么经过 Controller，什么不经过

ASystem 用 **Single Controller + SPMD**：一个 Controller 决定什么时候采样、什么时候训练、当前是哪一步和哪个策略版本；每个 Worker Group 内的 rank 运行同一套程序，按自己的 rank 处理相应分片。Hybrid Runtime 把 ATrain 训练、AInfer 推理、奖励和参考模型这四种角色放到统一接口下。统一接口不等于四种负载都在同一张卡上同时执行。

- **控制流**：Controller 发阶段指令、跟踪 step 和策略版本，不接收每条轨迹的完整张量再转发。

- **数据流**：Rollout 产出轨迹和采样时的 logprob，Reward 打分，Trainer 消费组好的样本。小对象和依赖可以用 ObjectRef 表达，大张量走专门的数据通路。

- **权重流**：训练和推理可能按不同方式切分同一个模型。Awex 根据两侧分片布局计算「训练侧哪一片该发给推理侧哪个 rank」，再传输并应用。AState 是可选的传输后端之一，不是唯一数据通路。Awex 仓库另有一项 1 万亿参数、FP8 的实验：其表中 NCCL 传输为 20 秒，RDMA 为 6 秒。这是**权重传输**，不是一次 RL 迭代的用时。

<figure class="asb-figure asb-figure--cover" style="--asb-figure-width: 800px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：ASystem 系统架构"><img width="1096" height="672" loading="lazy" src="../public/images/figures/ray-forward-2026/15.png" alt="ASystem 系统架构" /></button></div>
  <figcaption style="position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%);white-space:nowrap">ASystem 系统架构</figcaption>
</figure>

<figure class="asb-figure asb-figure--cover" style="--asb-figure-width: 800px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：Single Controller + SPMD"><img width="1096" height="672" loading="lazy" src="../public/images/figures/ray-forward-2026/16.png" alt="Single Controller + SPMD" /></button></div>
  <figcaption style="position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%);white-space:nowrap">Single Controller + SPMD</figcaption>
</figure>

<figure class="asb-figure asb-figure--cover" style="--asb-figure-width: 800px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：Hybrid Runtime 的四类 Worker"><img width="1096" height="672" loading="lazy" src="../public/images/figures/ray-forward-2026/17.png" alt="Hybrid Runtime 的四类 Worker" /></button></div>
  <figcaption style="position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%);white-space:nowrap">Hybrid Runtime 的四类 Worker</figcaption>
</figure>

<figure class="asb-figure asb-figure--cover" style="--asb-figure-width: 800px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：一次迭代中的控制流、数据流和权重流"><img width="1096" height="672" loading="lazy" src="../public/images/figures/ray-forward-2026/18.png" alt="一次迭代中的控制流、数据流和权重流" /></button></div>
  <figcaption style="position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%);white-space:nowrap">一次迭代中的控制流、数据流和权重流</figcaption>
</figure>

### Pacemaker：先训已经收齐的组，剩下的卡继续收尾

分时共卡是「先全员采样，长尾结束后再全员训练」。固定分池能让某些采样和训练重叠，但两边的 GPU 数量不随这一轮的进度改变。Pacemaker 则把 GPU 分成**常驻池和弹性池**：开始时两池都采样；有足够多完整组后，弹性池转去训练，常驻池继续把还没完成的长尾轨迹跑完。等剩余组也齐了，训练侧再处理这些组。两段前向和反向使用同一版本的训练参数，累加梯度后按全批有效 token 数归一化，只做一次优化器更新。提前开训不等于提前更新权重，也不代表跨步预取的样本都来自同一策略版本。

这里看的是**完整的 GRPO 采样组**，不是谁先吐出更多 token。比如每题要 8 条轨迹：同样完成了 56 条，可能是 7 组都各有 8 条，已经能训练；也可能是 8 组都只有 7 条，没有一组齐。Pacemaker 的请求准入和采样优先级也围绕这个目标：按实际 KV 占用为跨步预取的新请求设置门槛，并优先推进更接近完成的组。

什么时候拨卡？Pacemaker 的默认配置是 **50% 的组就绪后开始判断，最晚在 75% 时切换**。中间比较的是「切换开销 + 首段训练耗时」和「剩余采样时间」：当前者预计能覆盖后者，就可以先用已经收齐的组开训。64 张 H200 的 L3 示例里，与未启用 L3 动态切换的配置相比，动态切换把**切换后训练端还在等的平均时间**从 19.1 秒降到 5.6 秒。另一项 200 步的 SWE-Agent 对照里，相比开启跨步采样的共卡 veRL，端到端耗时从 46.4 小时降到 35.4 小时（约 23.7%），两项最终评测分数接近。两个数字衡量的不是同一件事。

<figure class="asb-figure asb-figure--cover" style="--asb-figure-width: 800px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：ASystem 的训推调度与模型更新"><img width="1096" height="672" loading="lazy" src="../public/images/figures/ray-forward-2026/19.png" alt="ASystem 的训推调度与模型更新" /></button></div>
  <figcaption style="position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%);white-space:nowrap">ASystem 的训推调度与模型更新</figcaption>
</figure>

<figure class="asb-figure asb-figure--cover" style="--asb-figure-width: 800px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：训练和采样如何分配同一批 GPU"><img width="1096" height="672" loading="lazy" src="../public/images/figures/ray-forward-2026/20.png" alt="训练和采样如何分配同一批 GPU" /></button></div>
  <figcaption style="position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%);white-space:nowrap">训练和采样如何分配同一批 GPU</figcaption>
</figure>

<figure class="asb-figure asb-figure--cover" style="--asb-figure-width: 800px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：Pacemaker 如何选择切换时机"><img width="1096" height="672" loading="lazy" src="../public/images/figures/ray-forward-2026/21.png" alt="Pacemaker 如何选择切换时机" /></button></div>
  <figcaption style="position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%);white-space:nowrap">Pacemaker 如何选择切换时机</figcaption>
</figure>

### 训练侧还有两个不同的瓶颈

**HARTS 减少重复计算。** 同一道题的多条轨迹往往共享长前缀。如果训练时把每条轨迹完全展开，共享部分就会被反复计算。HARTS 按前缀组织轨迹，在训练中复用共享部分，并保留分支间可反向传播的状态依赖。这不同于推理时直接复用 KV Cache。

**RoutePack 减少 rank 之间的等待。** MoE 按路由分发 token 后，有的 rank 比别的 rank 更忙；即使总 token 数差不多，各 micro-batch 的工作量也可能不一样。RoutePack 根据历史路由估算负载，先调整专家的物理放置，再对完整轨迹组批。它不改变路由器选中的逻辑 Top-K 专家。

### 多机 Scale Out 与超节点内 Scale Up

多机的 ASystem-PRO 可以分别扩训练池和推理池，靠 Ray 跨节点放置进程，用 Awex 在两端交换权重分片。面向单机或超节点的 ASystem-lite（AReno）则用同一套引擎、同一组 GPU 切换训练和采样，在本地更新参数，不必走前面的**跨池权重同步**路径。这个方案还把同引擎、同算子路径和固定规约顺序作为追求训推数值一致性的手段；不能反过来说，只要共卡或共用一个引擎，所有配置就自然是 0 diff。

<figure class="asb-figure asb-figure--cover" style="--asb-figure-width: 800px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：从多机 Scale Out 到单机 Scale Up"><img width="1096" height="672" loading="lazy" src="../public/images/figures/ray-forward-2026/22.png" alt="从多机 Scale Out 到单机 Scale Up" /></button></div>
  <figcaption style="position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%);white-space:nowrap">从多机 Scale Out 到单机 Scale Up</figcaption>
</figure>

### 故障后怎么继续训练，而不只是拉起进程

前面提到，同步训练掉一个 rank，不能让剩下的 rank 沿用原来的通信组继续跑。ASystem 把处理路径分成四层：**请求级**重试并对重复结果去重；**Actor 级**替换进程、重载模型和进程状态；**Worker Group 级**协调 rank 和资源、重建受影响的 NCCL 通信组；局部恢复不够时，再做**应用级**恢复，从 checkpoint 对齐训练 step 和策略权重版本。能不能从当前步继续，要看应用能否恢复这一致状态，不是看 Actor 是否重新上线。

<figure class="asb-figure asb-figure--cover" style="--asb-figure-width: 800px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：千卡规模下的容错"><img width="1096" height="672" loading="lazy" src="../public/images/figures/ray-forward-2026/23.png" alt="千卡规模下的容错" /></button></div>
  <figcaption style="position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%);white-space:nowrap">千卡规模下的容错</figcaption>
</figure>

**Ray 负责放置任务和进程；ASystem 负责决定什么时候从采样切到训练、哪些样本可以用、何时切换权重，以及故障后从哪一步接着跑。**

<figure class="asb-figure asb-figure--cover" style="--asb-figure-width: 800px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：五条生产经验"><img width="1096" height="672" loading="lazy" src="../public/images/figures/ray-forward-2026/24.png" alt="五条生产经验" /></button></div>
  <figcaption style="position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%);white-space:nowrap">五条生产经验</figcaption>
</figure>

## 参考资料

配图来自 Ray Forward 2026 分享。

[Ray Forward 2026 回放](https://www.bilibili.com/video/BV1MyUpzHE89/)

[Ray WorkerPool 源码](https://github.com/ray-project/ray/blob/master/src/ray/raylet/worker_pool.cc) · [KubeRay 官方文档](https://docs.ray.io/en/latest/kuberay/getting-started/index.html)

[Ray Data 容错](https://docs.ray.io/en/latest/data/fault-tolerance.html) · [GCS](https://docs.ray.io/en/latest/core/fault-tolerance/gcs.html) · [Placement Group](https://docs.ray.io/en/latest/core/scheduling/placement-group.html)

[Pacemaker](https://arxiv.org/html/2611.37166v1) · [Awex](https://github.com/inclusionAI/Awex#performance-benchmarks) · [HARTS](https://arxiv.org/abs/2608.28158) · [RoutePack](https://arxiv.org/abs/2608.12146) · [AReno](https://github.com/inclusionAI/AReno)
