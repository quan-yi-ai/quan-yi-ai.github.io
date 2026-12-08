---
title: RLinf：从 Runner、WorkerGroup 到 Agentic RL 执行链路
description: 沿着 RLinf 的配置、Cluster、Placement、WorkerGroup、Channel、Runner 和 Hybrid Engine，理解 RL 分布式后训练基础设施的职责划分。
sidebar: false
aside: right
outline: [2, 2]
pageClass: asb-reading
editLink: false
lastUpdated: false
tags: [training, agentic]
---

<div class="asb-story-header">
  <div class="asb-story-breadcrumb"><a href="./index.md">← 返回文章列表</a></div>
  <h1 id="rlinf-architecture" tabindex="-1">RLinf：从 Runner、WorkerGroup 到 Agentic RL 执行链路</h1>
</div>

把 Search-R1 的 Rollout 和 Trainer 放到不同 GPU 上之后，一个最实际的问题就来了：搜索 Agent 还在等工具返回，Trainer 手里却可能已经有别的轨迹可用。谁决定先跑哪一批、轨迹怎么交过去、下一条轨迹何时用上刚更新的权重？这三个问题得分别看。

沿 [RLinf 源码](https://github.com/RLinf/RLinf) 走一遍：先找 Runner 和 WorkerGroup，弄清训练和生成分别在哪跑；再顺着 Channel 看轨迹；最后看权重同步。本文用 Search-R1 串起这条路，其他任务只在行为不同时拿来对照。

## 一、RLinf 的分层模型

搜索开始前，ComponentPlacement 先决定 Actor 和 Rollout 分别在哪组 GPU 上跑，WorkerGroup 再把进程拉起来。运行起来后，Runner 推进训练循环，轨迹则经 Channel 交给训练侧。要查某个阶段为什么一直没跑，先分清是进程没有启动、这一批没就绪，还是样本没有交过去。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure asb-figure--cover" style="--asb-figure-width: 760px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大 RLinf 整体架构"><img width="760" height="475" src="../public/diagrams/rlinf-architecture.svg" alt="从 YAML、Runner、WorkerGroup、Channel 到模型计算后端的架构示意" /></button></div>
  <figcaption><div align="center">配置定义资源和任务，Runner 组织执行阶段，WorkerGroup 与 Channel 承载分布式计算及数据路径。</div></figcaption>
</figure>
</div>

下表可以拿来反查：遇到资源放置、轨迹交接或权重切换的问题，先定位到对应哪一层。

<table align="center">
<thead>
<tr>
<th>层次</th>
<th>代表组件</th>
<th>核心问题</th>
</tr>
</thead>
<tbody>
<tr>
<td>任务配置</td>
<td>

Hydra YAML、`rlinf/config.py`

</td>
<td>这一任务允许哪些算法、模型和部署组合？</td>
</tr>
<tr>
<td>生命周期控制</td>
<td>Runner</td>
<td>何时启动 Rollout、何时计算 Reward、何时更新 Actor？</td>
</tr>
<tr>
<td>执行与放置</td>
<td>Cluster、Placement、WorkerGroup</td>
<td>哪些 Worker 在哪些 GPU / 节点运行？</td>
</tr>
<tr>
<td>数据和计算</td>
<td>Channel、Actor、Rollout、Hybrid Engine</td>
<td>Trajectory 怎样传输？训练权重怎样更新到推理端？</td>
</tr>
</tbody>
</table>

不要把每层都归结为 Ray 的功能。Ray 负责部分分布式执行与资源管理，而 RLinf 自己定义了 RL 任务生命周期、Batch Schema、Channel 和后端适配语义。

## 二、从配置到 Worker 启动

先回到 Search-R1 作业启动的时候。搜索请求还没发出，系统先要把任务配方变成一组能运行的进程：这次用什么训练和推理后端，各角色分到哪些 GPU，又由谁启动。配置、Placement 和 WorkerGroup 分别接住其中一段。

### 配置层不只是保存超参数

一次运行通常从 `examples/` 下的脚本与 Hydra YAML 开始，经由 `rlinf/config.py` 完成默认值补全、参数推导和兼容性校验。常见配置域包含 `cluster`、`runner`、`algorithm`、`actor`、`rollout`、`inference`、`reward`、`env`、`agentloop` 等。

源码入口：[rlinf/config.py](https://github.com/RLinf/RLinf/blob/main/rlinf/config.py)。

对于分布式系统来说，配置校验是一条重要的正确性边界。例如一个后端可能不支持某种模型切分；仅修改 Worker 代码无法保证这个组合被允许启动，还需要回到配置层检查资源和算法约束。

### Cluster 与 ComponentPlacement

`Cluster` 负责和 Ray 运行时、节点信息以及硬件资源衔接；`ComponentPlacement` 则将逻辑角色映射到实际资源。这个 Search-R1 例子先选的是训推分卡。共用会带来切换成本，分开则要在两组设备之间交接数据与权重。源码配置展开为下面几类：

- <strong>COLLOCATED</strong>：不同阶段可以复用相同 GPU，在显存管理和执行切换上承担额外约束。
- <strong>DISAGGREGATED</strong>：训练和 Rollout 可分离部署，便于独立扩展，但需要处理数据传输与参数同步。
- <strong>HYBRID</strong>：允许不同组件使用部分重叠的设备集合；环境 Worker 的异构放置是另一个维度，不由这个名称直接决定。
- <strong>AUTO</strong>：支持该模式的任务按配置推导放置与后续调度；不是任意资源组合的自动兜底。不同任务不一定开放同一组模式。

这些名称代表部署策略，而不是“哪个一定更快”的结论。比较它们需要测量 Rollout 等待、模型切换、通信与 GPU 利用率。

### Worker 与 WorkerGroup

一个 Worker 可以代表 FSDP Rank、Rollout Engine、Env 实例或 Reward 计算单元。决定好去哪运行之后，才轮到 WorkerGroup 把同类执行单元建起来。它管理 Worker 的创建、初始化、执行与停止，常见生命周期可以概括为：

`create_group()` → `launch()`（计算放置并创建远程 Worker）→ Runner 初始化角色 → 执行任务 → 释放资源。这里描述分工，不把初始化和销毁当成适用于所有 Runner 的公共方法名。

这条抽象解决的是<strong>分布式计算实体如何被管理</strong>，而不是一个 Trajectory 应包含哪些字段。

## 三、Channel：为什么数据路径不能只靠调用顺序？

一条 Search-R1 轨迹生成并不等于一次参数更新。Rollout 的工作单位可以是一条轨迹，Actor 的工作单位却是一批可训练的样本。中间需要把数据交出去，而且没必要让发出数据的 Worker 逐个知道训练进程的地址。

RLinf 的 `Channel` 提供数据写入、读取和路由等机制，通过 Key 路由生产与消费，并可配置异步操作或队列容量。默认 `maxsize=0` 表示不设队列长度上限；需要限制积压时，不能只假定 Channel 自带有界背压。具体 API 与行为参见 [Channel 源码](https://github.com/RLinf/RLinf/blob/main/rlinf/scheduler/channel/channel.py)。

<strong>重要的是，Channel 解耦了进程通信，但并没有消除数据契约。</strong> Rollout 产生的 trajectory、token masks、logprobs、reward、group mapping 必须与 Actor / 算法实现的输入 Schema 一致，否则即使通信成功也可能得到错误的 Loss。

在[文档所示的异步 Search-R1 路径](https://rlinf.readthedocs.io/en/latest/rst_source/guides/async_agentic.html#how-it-fits-together)里，Buffer Worker 通过 `dataloader_channel` 向 Agent Loop 派发 prompt，组完成后再经 `agent_output_channel` 收回结果。假如 Actor 需要两组，最早完成的 A、B 已经到齐，它就能先用这两组更新，不必等仍在搜索的 C。启用 Session Server 时，Buffer Worker 收到的是组元数据；训练侧 Actor 另外拉取实际轨迹。

## 四、同一套分布式底座如何支撑三类任务？

### Reasoning：以 GRPO 为例

主线是 Dataset Prompt → Rollout → Reward → Advantage 与 Actor 更新 → 向 Rollout 侧同步权重。行为 Logprob 对应采样动作及其策略版本；使用参考策略约束时还需参考 Logprob。两者都是训练输入，不一定在奖励之后串行计算。

对应的源码阅读入口：[ReasoningRunner](https://github.com/RLinf/RLinf/blob/main/rlinf/runners/reasoning_runner.py)。

要注意 Rollout 时使用的策略版本、训练阶段计算的 Logprobs、优势估计和权重同步并不是可以任意互换顺序的步骤。同步与异步配置改变数据的可用时间，也可能改变算法允许的策略滞后。

### Search-R1：多轮 Agent 的动态轨迹

多轮 Agent 训练不是简单地把一个 Prompt 的 Response 长度延长。一个模型可能生成 Tool Call，环境返回观察结果，模型再继续生成，直到满足终止条件。轨迹的 Turn 数和 Token 长度都是动态的。

AgentLoop 需要保留 Tool Observation、动作、Token Mask、轨迹边界及 Group 关系。对这种可变形状的 Batch，动态 Packing 与 Loss Mask 直接影响训练正确性。可从 [Search-R1 训练入口](https://github.com/RLinf/RLinf/blob/a2d25716dbe1237535b666e80de29bc31c59516e/examples/agent/searchr1/train.py) 开始：先看搜索工具如何作为独立 Worker 启动，再看同步和异步配置如何选择 Runner。该快照里，异步路径另外启动 Rollout Buffer Worker 来管理数据加载和准入额度。

### Embodied：环境成为独立执行单元

具身 RL 的数据单位通常是 Trajectory：Environment Observation → Policy Action → Environment Step → Reward / Advantage → Actor 或 Critic Update。

环境可以来自模拟器，也可能涉及真实设备与外部硬件。工程上应把真实机器人 API、动作时序与安全约束视为不同于普通文本 Rollout 的边界；本文不依赖真实硬件，也不声称所有配置可以替代真实环境测试。

## 五、Hybrid Engine：训练与推理如何交换参数？

继续跟那条还没结束的轨迹：Actor 用 A、B 做完更新，要把新权重发给 Rollout。刚才经过 Channel 的是样本，现在要交接的是模型参数。即使两边运行同一个模型，如果训练和推理的并行布局不同，也得对齐参数名、形状、分片和目标 rank。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure asb-figure--cover" style="--asb-figure-width: 710px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大 RLinf 权重同步数据流"><img width="710" height="436" src="../public/diagrams/rlinf-weight-sync.svg" alt="RLinf 训练权重分片、转换、Rollout Engine 更新的流程" loading="lazy" /></button></div>
  <figcaption><div align="center">权重同步的核心不是发起一次复制，而是跨训练与推理数据布局正确映射、传输和应用模型版本。</div></figcaption>
</figure>
</div>

新权重传过去，那条在途请求怎么接着生成？在[异步分卡的 SGLang server 路径](https://rlinf.readthedocs.io/en/latest/rst_source/guides/async_agentic.html#weight-sync-during-generation)中，默认的 `retract` 把在途请求退回队列：保留已生成 token，清掉旧权重下的 KV；更新完成后，用新权重重新 prefill 保留下来的前缀。旧 token 仍是旧策略采出来的，重算 KV 不会改写当时的行为 logprob。

该路径也可以用别的暂停方式：`in_place` 保留旧 KV 并用新权重接着生成；`drain` 等在途请求结束再更新。两者分别付出缓存一致性与等待时间的取舍。这里说的是这条 SGLang 路径，不代表其他后端或共卡配置也这样做。

## 六、阅读和扩展 RLinf 的建议路径

如果目标是实现某项 RL Infra 功能，从<strong>实际入口脚本</strong>向内追踪，往往比先读遍全部目录更有效。

1. 在 `examples/` 中确定对应任务及 YAML，识别配置和硬件资源假设。
2. 阅读 [Runner](https://github.com/RLinf/RLinf/tree/main/rlinf/runners) 的 `run()`，找出训练 step 的实际阶段顺序。
3. 确认 Runner 创建了哪些 WorkerGroup，以及它们的 Rank 与 Placement。
4. 沿 [Channel](https://github.com/RLinf/RLinf/tree/main/rlinf/scheduler/channel) 检查生产、读取、Batch Schema 与背压行为。
5. 进入 [Actor / Rollout Worker](https://github.com/RLinf/RLinf/tree/main/rlinf/workers)，核对 Logprob、Loss、Optimizer 和模型版本。
6. 最后再追踪 [Hybrid Engine](https://github.com/RLinf/RLinf/tree/main/rlinf/hybrid_engines) 的权重格式和传输细节。

对于仓库外的新算法或后端，还需要确认插件/注册模块是否在每个 Ray Worker 进程中被导入。Driver 中已经注册的 Python 对象，并不会自动传播为所有独立进程的模块状态。

## 七、总结：RLinf 的真正系统边界

回到 A、B、C：C 还在等搜索时，Actor 可以先用已经完整的 A、B。C 完成以后还要过样本准入；如果它正在生成时撞上换权重，旧 KV 怎么处理，要看推理端的暂停方式。排障先判断在等的是组就绪、样本交付还是 Rollout 恢复，三种等待不能靠调同一个参数来解决。

## 参考源码

[RLinf GitHub](https://github.com/RLinf/RLinf) · [rlinf/config.py](https://github.com/RLinf/RLinf/blob/main/rlinf/config.py) · [Reasoning Runner](https://github.com/RLinf/RLinf/blob/main/rlinf/runners/reasoning_runner.py) · [Channel](https://github.com/RLinf/RLinf/blob/main/rlinf/scheduler/channel/channel.py) · [Worker](https://github.com/RLinf/RLinf/tree/main/rlinf/workers) · [Hybrid Engine](https://github.com/RLinf/RLinf/tree/main/rlinf/hybrid_engines)

本文按公开源码及配置概念总结架构，不包含特定 GPU 集群的性能测量。各模块的注册、部署和运行时行为须以所选 RLinf 版本为准。
