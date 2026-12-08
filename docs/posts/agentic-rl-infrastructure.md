---
title: Agentic RL Infrastructure：从单轮 Rollout 到多轮环境交互
description: 从 RLHF、RLVR 到 Agentic RL，讨论轨迹长尾、Tool Loop、异步采样、策略版本与训推分离的基础设施挑战。
sidebar: false
aside: right
outline: [2, 2]
pageClass: asb-reading
editLink: false
lastUpdated: false
tags: [agentic, training]
---

<div class="asb-story-header">
  <div class="asb-story-breadcrumb"><a href="./index.md">← 返回文章列表</a></div>
  <h1 id="agentic-rl-infrastructure" tabindex="-1">Agentic RL Infrastructure：从单轮 Rollout 到多轮环境交互</h1>
  <p class="asb-story-subtitle"><strong>动态轨迹、长尾等待与策略版本滞后如何改变后训练系统</strong></p>
  <p class="asb-story-deck">在多轮 Agent 强化学习中，模型需要反复选择动作、调用工具、读取环境反馈并继续生成。一次 Rollout 的长度不再固定，这改变了 Batch 组织、GPU 利用率、样本就绪条件和模型版本同步的工程权衡。</p>
</div>

以一个需要查资料的任务为例：模型发出搜索请求，读到结果后再决定下一步动作，最后给出答案。训练时，动作、工具反馈和终止状态共同构成一条轨迹（Trajectory）。即使这些任务同时发出，也会因工具响应和生成长度不同而先后结束。

<span id="一、从-rlhf-rlvr-过渡到-agentic-rl" aria-hidden="true"></span>

## 一、交互过程与奖励来源

先分清两个问题：轨迹怎样生成，奖励从哪里来。Agentic RL 关注多步交互如何展开；RLHF 借助人类反馈，RLVR 使用可验证的奖励信号。一次多轮搜索任务既可以用规则核验最终答案，也可以用人类偏好评价回答。

Agentic RL 更突出的是<strong>策略与外部环境的交互过程</strong>：模型动作影响未来观察，轨迹长度和执行耗时随环境变化。奖励既可能来自最终任务成功，也可能包含工具调用成本、阶段性检查和其他约束。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure asb-figure--cover" style="--asb-figure-width: 670px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大 Agentic RL 多轮工具交互图"><img width="670" height="422" src="../public/diagrams/agentic-tool-loop.svg" alt="Agentic RL Prompt Policy Tool Environment Trajectory Reward 数据流" /></button></div>
  <figcaption><div align="center">Tool Call 形成新的环境观察，再次改变模型输入；轨迹由多个 Turn 组成。</div></figcaption>
</figure>
</div>

### 一次工具调用里，Harness、Router 和 ReAct 各管什么？

沿用查资料的例子。**Harness** 接收请求，管理会话状态、可用工具、权限和执行预算，最后汇总结果。如果系统设了独立的 **Router**，它可以把两个互不依赖的检索交给不同的 **Worker** 并行做，也可以等检索完成再安排核验。Router 决定任务交给谁；拆解任务不一定由它承担，也不是每套系统都需要独立 Router。

固定查询可以直接调用 API；如果下一步取决于检索结果，Worker 可以用 **ReAct**：根据已有信息选动作，调用工具，读回观察，再决定继续还是结束。上图的 Policy → Tool → Observation 就是这一循环；权限、重试预算和停止条件仍由运行时约束。这里的业务 Worker 不等于 [Ray 的执行 Worker](./ray-distributed-framework.md)，也不等于 [RL 中接受更新的 Actor](./rl-posttraining-frameworks.md#verl-batch-flow)。[ReAct 论文](https://arxiv.org/abs/2210.03629)

## 二、Agent Trajectory 必须保留哪些信息？

一条 Agent 轨迹通常涉及：

<table align="center">
<thead>
<tr>
<th>数据</th>
<th>作用</th>
</tr>
</thead>
<tbody>
<tr>
<td>Prompt / Initial Observation</td>
<td>初始任务和上下文</td>
</tr>
<tr>
<td>Action / Tool Call</td>
<td>策略做出的可执行决策</td>
</tr>
<tr>
<td>Tool Result / Next Observation</td>
<td>环境反馈</td>
</tr>
<tr>
<td>Token / Turn Boundary</td>
<td>将多个轮次映射回模型输入输出</td>
</tr>
<tr>
<td>Old Policy Logprob</td>
<td>训练时与当前策略进行对照</td>
</tr>
<tr>
<td>Reward / Terminal State</td>
<td>判断任务收益和终止条件</td>
</tr>
<tr>
<td>Action / Loss Mask</td>
<td>记录哪些位置参与策略损失；工具观察可以进入上下文，但不算策略动作</td>
</tr>
<tr>
<td>Attention Mask</td>
<td>标记有效上下文位置、排除 Padding；因果可见性还受 causal mask 约束。不能替代 Loss Mask</td>
</tr>
</tbody>
</table>

这里最重要的是<strong>数据所有权和 Loss Mask</strong>。例如工具返回的网页文本可能是模型下一轮推理的输入，但并不是策略自己采样出的 Action Token。如果不区分两者，就可能在优化时把环境观察错误地当成模型动作。

## 三、长尾轨迹为何会制造 Rollout Bubble？

设一个 Global Batch 中有若干 Agent 轨迹，大部分在几秒内完成，少数因为多轮搜索或环境等待持续很久。如果 Trainer 必须等待整批全部完成才能开始下一阶段，完成较早的轨迹就会占据缓冲区，而训练 GPU 可能空闲。

这种现象可以从两个层次分析：

<strong>计算长尾</strong>：有的轨迹需要生成更多 token，或在每次工具调用后回到模型继续解码。这些轨迹会占用更多推理批次。

<strong>环境长尾</strong>：工具 API、搜索服务或外部模拟环境的等待时间与 GPU Decode 无关；并发不足或框架同步等待整批时，这些等待可能使 GPU 空闲。

简单增大 Batch 可能提高 GPU 推理效率，也可能放大整批等待时间。解决方案需要在吞吐、实时交付与训练稳定性间取舍。

## 四、从全批同步到流式异步

回到开头的检索任务：别的轨迹已经拿到工具结果，这条还在等回包。先要决定 Trainer 是否必须为它停下来；如果不用整轮等，又得定义什么样的数据现在就能交。最后才是资源问题：生成与训练能不能在不同设备上同时推进。这三项选择可以组合，不是三种互斥框架。

- <strong>同步迭代</strong>：Rollout 收集足够的本轮样本后训练，再完成权重更新进入下一轮。数据版本边界较清楚，但可能受慢轨迹影响。
- <strong>部分/流式 Rollout</strong>：完整轨迹或满足训练条件的子任务完成后即可交付消费者，让 Trainer 更早获得可用数据。未结束的轨迹片段还需要算法明确截断、续接、回报与 bootstrap 语义，不能只因片段已经到达就直接训练。
- <strong>训推分离的异步运行</strong>：Rollout 和 Trainer 使用独立资源，并由数据系统、任务编排与权重同步机制协调各自速度。

流式数据交付并不自动解决长尾。对于一个 GRPO Group，如果训练算法要求同 Prompt 的多个 Response 一起计算组内优势，那么单条轨迹先完成不代表 Group 已经可以直接用于训练。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 720px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：两组 Prompt Response 的轨迹完成状态与 Group 就绪判断"><img width="720" height="386" src="../public/diagrams/agentic-group-readiness.svg" alt="两组 Prompt Response 的轨迹完成状态与 Group 就绪判断" loading="lazy" /></button></div>
  <figcaption><div align="center">P0 仍缺一个 Response，P1 已完整。Group 齐备之后，还需经过策略版本、窗口和采样规则的准入判断。</div></figcaption>
</figure>
</div>

### Windowed FIFO：允许窗口内先完成先消费

严格 FIFO 会被队头的慢轨迹阻塞；完全贪心地取所有已完成轨迹，则容易让早期训练批次偏向较短、较快结束的任务；任务难度是否也偏移取决于实际数据。[MiniMax-M2 技术报告 §6.2.4](https://arxiv.org/html/2605.26494v2#S6.SS2.SSS4)提出 Windowed FIFO：只在生成队列的一个滑动窗口内取已完成轨迹，窗口外的轨迹即使完成也暂不消费；最老的未消费轨迹推进后，窗口才能向右移动。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 740px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：严格 FIFO 贪心调度和 Windowed FIFO 的轨迹消费对比"><img width="740" height="418" src="../public/images/figures/agentic-rl-infrastructure-01.png" alt="严格 FIFO 贪心调度和 Windowed FIFO 的轨迹消费对比" loading="lazy" /></button></div>
  <figcaption><div align="center">窗口内可乱序消费，窗口外仍受顺序边界约束。图解署名：青稞 AI；机制来源：<a href="https://arxiv.org/html/2605.26494v2#S6.SS2.SSS4">MiniMax-M2 / Forge</a>。</div></figcaption>
</figure>
</div>

图中 `W=4`、`batch=8` 只用于示意。技术报告给出的另一种示例是 `W=0.3N`，其中 `N` 为生成队列的长度，不是任意系统的固定最优比例。窗口约束的是消费顺序，不能单凭窗口大小判断样本有多旧。样本版本还取决于采样并发、权重更新频率和训练 Batch 的准入规则。

### 策略版本与 Staleness

异步系统里，Rollout 生成样本时使用的策略 $\pi_{\theta_v}$ 可能落后于当前 Trainer 策略 $\pi_{\theta_{v+k}}$。这里用版本差 $k$ 衡量策略版本滞后（policy staleness）。版本差大值得检查，但不能只凭它推断分布偏移量：重要性采样比值取决于新旧策略对实际采样动作给出的概率。

因此，系统需要明确记录生成版本、模型权重更新时间、样本允许的最大 Staleness，以及必要时的丢弃、重采样或算法修正策略。不能仅通过“所有 Worker 已经收到新权重”判断历史 Buffer 中的数据可无条件用于训练。

## 五、Agentic RL 对系统组件提出什么要求？

沿那条等待回包的轨迹继续看。工具超时首先要由 Agent Loop 处理，不代表这个 Group 已经满足训练要求；即使组收齐，Trainer 还要核对动作位置和生成版本。把这些交接分别交给合适的组件，才能知道发生阻塞时该看哪里。

<table align="center">
<thead>
<tr>
<th>组件</th>
<th>从单轮文本 RL 延伸到 Agentic RL 后的主要问题</th>
</tr>
</thead>
<tbody>
<tr>
<td>Rollout Engine</td>
<td>动态 Turn、变长生成、Context 维护</td>
</tr>
<tr>
<td>Agent Loop</td>
<td>Tool Call 解析、环境状态、错误/超时处理</td>
</tr>
<tr>
<td>Data Layer</td>
<td>轨迹字段、Group 完整性、部分就绪、背压</td>
</tr>
<tr>
<td>Reward</td>
<td>最终奖励与过程反馈的时间对齐</td>
</tr>
<tr>
<td>Trainer</td>
<td>变长 Packing、Action Mask、策略版本约束</td>
</tr>
<tr>
<td>Weight Sync</td>
<td>更新策略与正在运行的 Rollout 的隔离</td>
</tr>
<tr>
<td>Scheduler</td>
<td>推理 GPU、Tool API 与环境 Worker 的资源协调</td>
</tr>
</tbody>
</table>

这是为什么 Agentic RL Infra 不只是“给一个 RL 框架加上工具调用 API”。系统还需要明确某个 Trajectory 何时完整、哪些字段可以被消费、数据在失败和重试后如何保持一致。

## 六、可验证的性能指标与工程权衡

如果搜索回包仍然很慢，即使 Decode tokens/s 涨了，训练也未必更早开始。先问一条轨迹何时完成、它所在的 Group 何时就绪，再问样本进 Trainer 时用的策略版本还差几次更新。为了区分是工具、GPU、数据交付还是权重刷新拖住了这条链路，可以记录：

1. 端到端成功完成的 Trajectory/s，而不仅是 Decode Tokens/s。
2. Rollout p50/p95/p99 完成时间和 Tool Wait 占比。
3. Trainer 空闲等待时间，以及可训练 Group 的就绪速度。
4. 训练数据 Staleness 分布，尤其是长尾轨迹的版本差。
5. Tool / Env 重试、超时和失败后轨迹回收的正确性。
6. 权重同步带来的 Rollout 暂停或资源占用。

任何声称“异步必然提高吞吐”的结论，都需要把新增通信开销、策略版本滞后和算法正确性放进同一次评估。

## 七、总结：从轨迹就绪看系统分工

回到开头的多轮搜索任务：工具反馈是下一轮推理的输入，哪些 token 参与损失计算由算法决定。运行时可以在工具等待期间推进别的轨迹；数据系统负责记录轨迹与策略版本；训练端的调度和算法共同决定哪些已就绪的样本可以消费。

优化长尾时，要一起观察轨迹完成速度和样本版本差。空闲时间减少以后，训练端仍需要有足够多符合版本约束的样本。

## 延伸资料

[verl](https://github.com/volcengine/verl) · [AReaL](https://github.com/inclusionAI/AReaL) · [RLinf](https://github.com/RLinf/RLinf) · [PPO 原论文](https://arxiv.org/abs/1707.06347)

本文为系统机制分析，并非特定厂商实现的性能报告。“同步、部分异步、分离”等术语的具体语义取决于对应框架版本。
