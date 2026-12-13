---
title: "Async Rollout：DeepSeek-V4.1-Flash 如何处理长尾轨迹？"
description: "用分组采样示例拆解任务补位、跨轮次续跑与权重切换。"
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
  <h1 id="deepseek-v41-flash-async-rollout" tabindex="-1">Async Rollout：DeepSeek-V4.1-Flash 如何处理长尾轨迹？</h1>
  <p class="asb-story-subtitle"><strong>用分组采样示例拆解任务补位、跨轮次续跑与权重切换。</strong></p>
</div>

八个生成槽里已经空出了四个，但 A、B 两道题都没收齐：每题采四条，各只做完两条。GRPO 要把同一道题的回答放在一组比较奖励。下一题 C 也要四个槽，现在能不能派发？如果要求先等 A 或 B 整组做完，这四个槽就只能闲着；可让 C 先跑，并不意味着 A 或 B 的两条结果可以先拿去训练。

DeepSeek-V4.1-Flash 让 Rollout 和训练在同一批卡上分时执行。生成阶段按完成的样本补发任务；训练数据凑齐，就可以暂停仍在生成的轨迹，更新权重后再继续。异步的是轨迹的生成、收集和消费边界，训练和推理并不在同一张卡上同时运行。[技术报告，第 5.2 节](https://arxiv.org/html/2609.19969v1#S5.SS2)

## 1. 以样本归还槽位，以 prompt 派发新组

用编号把刚才的空档画清楚。系统一开始发出 A1–A4 和 B1–B4；A1、A2、B1、B2 完成后，归还四个槽。A3、A4、B3、B4 仍在运行。下面看对同一张槽位表，三种补发条件分别会怎么决定 C 的去留。

<table align="center">
<thead>
<tr>
<th>调度方式</th>
<th>触发下一次派发的条件</th>
<th>此时能派发 C 吗？</th>
</tr>
</thead>
<tbody>
<tr>
<td>按训练批次补发</td>
<td>训练迭代边界，再补一批</td>
<td>依赖训练边界</td>
</tr>
<tr>
<td>按 prompt 补发</td>
<td>一个 GRPO 组的所有样本完成</td>
<td>还需要等 A 或 B 整组结束</td>
</tr>
<tr>
<td>按样本完成补发</td>
<td>新完成的样本数达到 C 的组大小</td>
<td>可以，两组各释放 2 个槽位</td>
</tr>
</tbody>
</table>

这种方式叫按样本补发（sample-level dispatch）：**按完成的样本计数，每次仍派发下一题的一整组样本。**

例子里 4 个完成事件来自两个组，已经达到了 C 的派发条件。实际能否马上运行，还取决于当前生成阶段是否已被训练抢占，以及资源和数据集配额。A、B 的结果各自归组，C 作为新组派发。由此分开了两个边界：补推理并发可以跨组计数，训练聚合仍遵循自己的组与批次约束。论文还披露，批次级方式遇到了训练指标振荡，prompt 级方式容易等待组内长尾。[技术报告，第 5.2.1 节](https://arxiv.org/html/2609.19969v1#S5.SS2.SSS1)

## 2. 一条轨迹怎样跨两次模型权重

继续跟踪尚未结束的 A4。假设它已经用策略版本 12 生成了 100 个 token，而其他已完成的组已经凑够本轮训练数据。训练现在可以开始，A4 暂停并保留当前进度。

<div align="center" class="asb-figure-wrap" id="rollout-resume-figure">
<figure class="asb-figure" style="--asb-figure-width: 640px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大插图：A4 在策略 12 生成到 token 100，训练后用策略 13 从 token 101 续跑"><img width="640" height="354" src="../public/diagrams/deepseek-v41-async-rollout-resume.svg" alt="A4 在策略 12 生成到 token 100，训练后用策略 13 从 token 101 续跑" loading="lazy" /></button></div>
  <figcaption><div align="center">图 1：A4 在 token 边界暂停。Trainer 用其他已收齐的样本更新权重；Rollout 拿到版本 13 后复用旧状态继续生成，轨迹完成后再释放生成资源。</div></figcaption>
</figure>
</div>

这里节省的是两段不同的等待。训练不用等 A4 生成完；轮到 A4 续跑时，它也不用把已生成的前缀重新计算一遍（prefill）。已生成的 token 不变；被复用的是版本 12 计算出的前缀 KV。换成版本 13 重新计算同样 token 的 KV，既多一轮 prefill，也可能得到不同状态。因此，续跑会衔接两版模型的计算状态。

对于 MoE，论文还用 *concatenated routing replay* 处理跨 checkpoint 的样本：如果前 100 个生成位置和后续位置分别产生两段路由记录，训练就按 token 的顺序拼接并回放两段路由记录。它能保留生成时的专家选择，不能把旧轨迹变成用当前策略新采的样本，也不能据此推断训练和生成的 logprob 相同。接下来要单独处理跨版本样本带来的行为分布差异。[技术报告，第 5.2.1、5.2.3 节](https://arxiv.org/html/2609.19969v1#S5.SS2)

## 3. 短样本先到与旧策略样本积压

完成顺序进入调度和训练之后，会产生两类偏差。

<table align="center">
<thead>
<tr>
<th>问题</th>
<th>在这个例子中的表现</th>
<th>技术报告披露的处理</th>
</tr>
</thead>
<tbody>
<tr>
<td>长度偏差</td>
<td>早期训练批可能优先收进短样本，长样本仍在滚动生成</td>
<td>按数据集限制并发，调节进入训练的数据构成。允许丢弃早期返回的部分短样本，避免训练刚开始时过度偏向短序列</td>
</tr>
<tr>
<td>Off-policy</td>
<td>如果 A4 结束后用版本 13 计算这条轨迹的训练损失，前 100 个位置已来自上一版；若推迟到版本 14，后半段也已落后一版</td>
<td>用准入和等待条件约束 off-policy 比例，对过旧 token 做 loss mask</td>
</tr>
</tbody>
</table>

只记一条样本的结束版本，会把 A4 整条轨迹标成版本 13，并丢掉前 100 个位置的行为版本。实现上可以按连续段记录版本及 token 区间。设训练使用的策略版本为 $u$，第 $t$ 个生成位置的行为版本为 $v_t$。如果每次更新都让版本号加一，$u-v_t$ 就表示参数版本差。A4 后半段虽由版本 13 生成，却仍读取旧 KV；这个数只标记生成该 token 时使用的权重版本，不能说明它和从头用版本 13 重算的策略分布一致。如果用 token mask，位置匹配还要与已有的 padding mask 和生成位置 mask 对齐。这里的版本差和字段设计属于工程示例，论文没有给出具体阈值或完整比率公式。[技术报告，第 5.2.2 节](https://arxiv.org/html/2609.19969v1#S5.SS2.SSS2)

<div id="_4-调度器、推理引擎和-trainer-怎样交接" aria-hidden="true"></div>

## 4. 调度器、推理引擎和 Trainer 怎样交接（实现示例）

下面是把报告里的约束落实到系统接口的一种做法，不是 DeepSeek 的内部实现。

按公开设计实现，可以让 Dispatcher 维护样本额度和分数据集配额，让推理引擎管理 token 边界与在途 KV，让 Trainer 管理可训练组与版本发布。这三个组件需要对一次切换的边界达成一致。

1. **完成事件与组装。** 以样本 ID 幂等地登记完成事件，释放一次并发额度。把结果归到原 GRPO 组。训练器按既定规则接收可训练数据，调度器则用聚合的空余槽位补发下一组。
2. **暂停与确认。** 训练批就绪后停止推进本轮生成，等在途请求到达可恢复边界。挂起请求保留自己的槽位与状态归属。记录 token 位置、对应版本段和路由片段边界。
3. **权重切换与续跑。** 引擎确认上一阶段已停止使用将被覆盖的权重，完成本次更新后再允许生成。恢复后，首个新 token 和日志都应指向新版本。如果权重更新失败，暂停态应保留到恢复一致版本或交给明确的失败处理流程。
4. **样本结束与回收。** 完成样本的训练产物交给消费侧，KV 生命周期按请求结束。对于组里还没跑完的样本，继续保留必要的生成状态。若 KV 总量限制先于槽位数量触发，准入还需要考虑显存预算。

这些步骤是面向工程落地的接口与状态约束。公开的 SGLang RL 文档提供了 pause → update weights → continue 的服务端接口，可用来理解其中的引擎交接。DeepSeek 的内部队列、缓冲区实现和权重传输协议没有在 §5.2 给出。AReaL 可作另一种工程对照，其论文描述的是 rollout 与训练 worker 解耦、持续生成的路线。[SGLang for RL Systems](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/sglang_for_rl.mdx) · [AReaL 论文](https://arxiv.org/abs/2505.24298)

## 5. 怎样验证这套调度减少了长尾等待？

从 A1–A4、B1–B4 的例子起步，用固定的完成顺序验证 C 是否在 A、B 任一整组完成前获准启动。之后让 A4 跨一次权重更新，检查 token、版本和路由片段边界是否对齐，再逐步引入不同长度与工具等待时延。

<table align="center">
<thead>
<tr>
<th>检验对象</th>
<th>指标</th>
</tr>
</thead>
<tbody>
<tr>
<td>调度是否吃掉长尾空档</td>
<td>在途槽位占用率、端到端完成样本数、训练等待时间</td>
</tr>
<tr>
<td>暂停与恢复花了多少</td>
<td>抢占到暂停确认的时延、权重切换耗时、恢复后的首次出 token 时延、重算的 prefill tokens</td>
</tr>
<tr>
<td>训练数据有没有偏</td>
<td>按数据集和训练阶段统计轨迹长度分布、版本差、被 mask 的 token 比例</td>
</tr>
<tr>
<td>实现是否守住状态边界</td>
<td>每个样本只登记完成一次，路由与 token 位置一致；权重切换失败时，不用仅更新了一部分的权重生成新 token</td>
</tr>
</tbody>
</table>

比较同步与异步调度时，固定设备、任务组成与训练批次约束，同时报告系统吞吐和训练样本分布。补得上并发只是第一步。系统还要能在轨迹跨越更新时知道每段数据如何生成，并控制这些旧数据对训练的影响。
