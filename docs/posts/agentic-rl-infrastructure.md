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
</div>

两道需要查资料的题 P0、P1 同时发出去，每道题各生成多条轨迹，同题的轨迹算一组。P0 有一条还在等搜索工具，P1 已经全部完成。要是训练端（Trainer）规定整批到齐才更新，P1 也只能等；允许就绪的组先走，就还得判断它们是不是用太旧的策略采出来的。

为什么工具慢一次能拖住训练？先沿一条搜索轨迹看：模型决定搜什么，读取工具结果，再决定继续搜还是给出答案。训练要还原模型实际看到了什么、做了哪个动作，才知道哪些 token 应该进入损失。

<div id="一、从-rlhf-rlvr-过渡到-agentic-rl" aria-hidden="true"></div>

## 一、交互过程与奖励来源

P0 有条轨迹要核对一个默认参数：模型写出查询，工具返回文档片段，模型再决定要不要查源码。返回内容会改变下一步，同一个 prompt 的不同轨迹也可能跑出不同的轮数。

任务结束后，可以用规则核验答案，也可以让人比较回答。前者是可验证奖励的一种来源，后者可以用于基于人类反馈的训练。是否与工具反复交互、由谁给奖励，是两回事。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure asb-figure--cover" style="--asb-figure-width: 670px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大 Agentic RL 多轮工具交互图"><img width="670" height="422" src="../public/diagrams/agentic-tool-loop.svg" alt="Agentic RL Prompt Policy Tool Environment Trajectory Reward 数据流" /></button></div>
  <figcaption><div align="center">Tool Call 形成新的环境观察，再次改变模型输入；轨迹由多个 Turn 组成。</div></figcaption>
</figure>
</div>

### 一次工具调用里，Harness、Router 和 ReAct 各管什么？

<details>
<summary>延伸：运行时如何安排一次搜索</summary>

沿用查资料的例子。**Harness** 接收请求，管理会话状态、可用工具、权限和执行预算，最后汇总结果。如果系统设了独立的 **Router**，它可以把两个互不依赖的检索交给不同的 **Worker** 并行做，也可以等检索完成再安排核验。Router 决定任务交给谁；拆解任务不一定由它承担，也不是每套系统都需要独立 Router。

固定查询可以直接调用 API；如果下一步取决于检索结果，Worker 可以用 **ReAct**：把推理步骤、工具动作和返回观察交替放进同一条轨迹，再决定下一步。上图的 Policy → Tool → Observation 就是这一循环；权限、重试预算和停止条件仍由运行时约束。这里的业务 Worker 不等于 [Ray 的执行 Worker](./ray-distributed-framework.md)，也不等于 [RL 中接受更新的 Actor](./rl-posttraining-frameworks.md#verl-batch-flow)。[ReAct 论文](https://arxiv.org/abs/2210.03629)

</details>

## 二、Agent Trajectory 必须保留哪些信息？

P0 里，模型写的查询和最终回答是策略采样的 token。工具返回的文档片段也必须留在上下文里，否则下一轮生成对不上；但文档不是模型写的，不能算进策略损失。**模型看得到的位置，比策略需要为之负责的位置多。**

交给 Trainer 时需要留住这些信息：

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
<td>Rollout 行为 logprob</td>
<td>采样时实际使用的策略对动作给出的对数概率，供概率比等计算使用</td>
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

假设 P0 的搜索词里有 `database`。用一个简化的分词例子：模型依次采出了 `[data][base]`，但把字符串 `database` 重新分词，可能只得到 `[database]`。工具看到的是同一个词，Trainer 看到的却是另一个动作：原来的两条采样 logprob 没法和新序列对齐。即使 token 数恰好没变，只要前缀被聊天模板改写，算出的也是另一个上下文里的概率。

**TITO（Token-In, Token-Out）** 要求以 Rollout 实际收到的输入 token ID 和实际采样的输出 token ID 为准。Harness 可以把输出解码成文本来调用工具，但训练不能靠文本反推已经采过的 token。新增的工具结果照常编码，作为下一轮的上下文，不计入策略损失。如果 Harness 压缩或改写了历史，就记录改写后那次调用实际看到的前缀，别把前后两轮硬拼成一条从未被模型看到的序列。

TITO 对齐的是**同一个前缀下的同一个动作**，这样 Trainer 的当前策略 logprob 才能和采样时的行为 logprob 构成有意义的概率比。两者不要求数值相等：策略更新本来就可能改变概率；即使固定权重，精度、算子或 MoE 路由造成的差异也要另行验证。[TITO 技术说明](https://huggingface.co/blog/huggingface/tito)

## 三、长尾轨迹为何会制造 Rollout Bubble？

P1 已经收齐，P0 还差一次搜索回包。如果这个训练步必须等两组都齐，Trainer 的 GPU 只能等。推理 GPU 却不一定闲着：它还可以解码别的请求，只有其他请求也等工具、没有 token 可推进时，这份等待才会传到推理 GPU。

看最慢的轨迹卡在哪里。如果它在等搜索 API，Decode 提速也不会让回包变快；如果它已经收到结果，只是还要生成很长的回答，才要优先查模型侧。加大采样批量能让推理更容易组批，但整批同步时，只要新增一条更慢的轨迹，训练反而可能更晚开工。

## 四、从全批同步到流式异步

P0 先完成的回答可以写入缓冲区，但在这个 GRPO 例子里，各条回答必须凑齐才能做组内比较。**能先交接的是完整的 P1，不是从 P0 随便截一段。** 若算法允许未完成的片段，还得规定在哪截断、怎么续接、回报怎么算，以及是否用后续价值估计。

让完整的 P1 先进入候选队列，和把 Rollout、Trainer 放到不同设备，是两个独立决定。只分卡不会自动取消整批等待；只让结果提前入队，也不保证采样和训练同时跑。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 720px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：两组 Prompt Response 的轨迹完成状态与 Group 就绪判断"><img width="720" height="386" src="../public/diagrams/agentic-group-readiness.svg" alt="两组 Prompt Response 的轨迹完成状态与 Group 就绪判断" loading="lazy" /></button></div>
  <figcaption><div align="center">P0 仍缺一个 Response，P1 已完整。Group 齐备之后，还需经过策略版本、窗口和采样规则的准入判断。</div></figcaption>
</figure>
</div>

### Windowed FIFO：允许窗口内先完成先消费

严格 FIFO 会被队头的慢轨迹阻塞；完全贪心地取所有已完成轨迹，则容易让早期训练批次偏向较短、较快结束的任务；任务难度是否也偏移取决于实际数据。[MiniMax-M2 技术报告 §6.2.4](https://arxiv.org/html/2605.26494v2#S6.SS2.SSS4)提出 Windowed FIFO：以生成队列的当前队首为窗口左端，只取窗口里已完成的轨迹。较早的槽被取走后，队首才继续前进；窗口外即使完成，也不能越过这个界限。

这个例子的队列槽放的是单条轨迹，不是上一节按题划分的 Group。假设窗口只覆盖队首四条轨迹：第一条还在等搜索，第二、四条已完成，第五条也完成了。第二、四条可以先取，第五条仍在窗口外；等队首可以移除，窗口才向右移。若 Trainer 要求按题成组，窗口内单条可取并不等于整组可以更新。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 740px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：严格 FIFO 贪心调度和 Windowed FIFO 的轨迹消费对比"><img width="740" height="418" src="../public/images/figures/agentic-rl-infrastructure-01.png" alt="严格 FIFO 贪心调度和 Windowed FIFO 的轨迹消费对比" loading="lazy" /></button></div>
  <figcaption><div align="center">窗口内可以先取先完成的轨迹，窗口外要等队首前进。图解：青稞 AI；机制见上文 MiniMax-M2 / Forge。</div></figcaption>
</figure>
</div>

图中 `W=4`、`batch=8` 只用于示意。技术报告给出的另一种示例是 `W=0.3N`，其中 `N` 为生成队列的长度，不是任意系统的固定最优比例。窗口约束的是消费顺序，不能单凭窗口大小判断样本有多旧。样本版本还取决于采样并发、权重更新频率和训练 Batch 的准入规则。

### 策略版本与 Staleness

假设 P0 和 P1 都用 v10 采样。P1 可能先进入训练，P0 终于收齐时 Trainer 已经到了 v12。现在 P0 完整了，却落后当前策略两版。这个版本差 $k=2$ 是策略滞后（policy staleness）的一种度量，不等于分布偏移量；重要性采样仍得看新旧策略对实际采样动作给了多少概率。

交接数据时要留住采样版本和行为 logprob。把 v12 权重发给 Rollout 不会改写缓冲区里 v10 的回答；旧样本是丢弃、重采还是做算法修正，由训练配置决定。

## 五、Agentic RL 对系统组件提出什么要求？

P0 的搜索超时了，先由 Agent Loop 按预算决定重试还是结束。Scheduler 可以在等待期间让别的轨迹继续生成；搜索回包后，Rollout Engine 要接回原来那条请求的上下文。Reward 最后给出的分数也要和真正完成的轨迹对上。

P1 写齐后，数据层交付的是带组号、动作位置和策略版本的一组样本。如果开始积压，先分清是许多组缺最后一条，还是完整组已经比 Trainer 消耗得更快；后者才要查消费速度和背压。Trainer 拼接变长序列时还得保住 Loss Mask，不然会把工具文本当作动作来优化。

训练完的新权重走独立的同步路径。是否暂停在途生成、何时启用新版本，由后端和配置决定。单凭「权重传完」不能给所有在途轨迹贴同一个新版本。

## 六、可验证的性能指标与工程权衡

如果 P0 还是拖住训练开工，先记两个时间：工具等了多久、整条轨迹何时完成。记录同一条轨迹的工具等待、模型生成和排队时间，再去看总耗时 p95／p99 那批轨迹究竟卡在哪一段。各阶段分开算出的 p99 不能直接相加，也不能仅凭两张分布图确认慢的是同一批请求。遇到重试和超时，要先核对哪些轨迹真的成功结束。

再跟到 Trainer：每秒收到多少**完整且通过准入的组**？等数据空闲了多久？如果成功轨迹变多，而组就绪没有变快，回查卡住各组的最后几条。如果开工更早却用了更多旧样本，再看策略版本差。最后把跨设备交付和权重同步造成的暂停加回对照，才能判断异步省下的等待有没有转移到别处。

<div id="七、总结-从轨迹就绪看系统分工" aria-hidden="true"></div>

## 延伸资料

[verl](https://github.com/volcengine/verl) · [AReaL](https://github.com/inclusionAI/AReaL) · [RLinf](https://github.com/RLinf/RLinf) · [PPO 原论文](https://arxiv.org/abs/1707.06347)

本文为系统机制分析，并非特定厂商实现的性能报告。“同步、部分异步、分离”等术语的具体语义取决于对应框架版本。
