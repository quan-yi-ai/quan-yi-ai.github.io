---
title: RL-Kernel：MoE Router 的训推数值一致性如何验证？
description: 从 RL 后训练中的 Logprob 偏差出发，设计 MoE Router 的确定性、布局不变性、参考实现与跨引擎验证路径。
sidebar: false
aside: right
outline: [2, 2]
pageClass: asb-reading
editLink: false
lastUpdated: false
tags: [operators, training, inference]
---

<div class="asb-story-header">
  <div class="asb-story-breadcrumb"><a href="./index.md">← 返回文章列表</a></div>
  <h1 id="rlkernel-consistency" tabindex="-1">RL-Kernel：MoE Router 的训推数值一致性如何验证？</h1>
  <p class="asb-story-subtitle"><strong>从 Token 路由差异到逐层可定位的跨引擎验证</strong></p>
</div>

用同一份权重和同一组 token 对照训练引擎与推理引擎。如果第 K 名和第 K+1 名的专家得分接近，微小的数值差异就可能让选中的专家换一个，随后影响模型输出和 logprob。等差异传到策略损失，再反查是哪一个 token 开始走错路由，就难得多。

[RL-Kernel](https://github.com/RL-Align/RL-Kernel) 关注算子在训推两端的一致性。本文先明确要比较的路由分数、选中专家与组合权重，再用重跑、批次布局变更、参考实现和跨引擎对照逐层定位差异。以 [PR #481](https://github.com/RL-Align/RL-Kernel/pull/481) 为例，验证工具和跨引擎记录的比较能力已合入；该 PR 的验证记录明确标注正式 L3b 证据待补，不能把工具合入等同于生产训推对拍已经通过。

## 一、MoE Router 为什么是敏感节点？

典型 MoE 层首先依据 Router Score 为每个 Token 选择 Top-K Expert，再执行 Expert FFN 并组合输出。

以使用 Softmax 的配置为例。设 $z_e$ 是专家 $e$ 的路由 logit，分母对候选专家求和：

$$
p_e=\frac{\exp(z_e)}{\sum_j\exp(z_j)}
$$

再选择 Top-K Expert。具体模型还可能使用 Sigmoid、Group-Limited Routing、Bias 等不同变体，因此不能把 Softmax Top-K 视为所有 MoE 的统一公式。

当两个 Expert 的分数非常接近时，浮点误差、Reduce 顺序、Tie-Breaking 或 Tensor Layout 的变化都可能导致 Top-K 选择改变。选中 Expert 的变化会进一步改变该层的 FFN 输出，即使差异最初只有几个 ULP。

以两个专家的 Top-1 选择为例，微小分数偏移就可能跨过排序边界。图中没有出现完全相等的分数，因此它说明的是近似值的排序敏感性，不是精确平分时的 Tie-Breaking。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 670px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：近似分数跨过 Top-1 边界，导致 Expert ID 改变"><img width="670" height="353" src="../public/diagrams/moe-routing-boundary.svg" alt="近似分数跨过 Top-1 边界，导致 Expert ID 改变" loading="lazy" /></button></div>
  <figcaption><div align="center">分数的最大绝对差只有 0.0002，Top-1 却选择了不同专家。数值容差与离散选择需要分别检查。</div></figcaption>
</figure>
</div>

## 二、为什么跨引擎会产生差异？

继续看开头第 K 名和第 K+1 名接近的 token。先要确认训练和推理对的是同一个位置；Packing 一变，位置没对齐，就会把两个 token 的差异误判成路由不一致。位置正确之后，才看分数是在哪一步产生偏移、Top-K 选没选到同一个专家，以及 Combine 时用没用对应的权重。下面按这一条路径归纳常见差异：

<table align="center">
<thead>
<tr>
<th>层次</th>
<th>变化来源</th>
<th>可能导致的结果</th>
</tr>
</thead>
<tbody>
<tr>
<td>输入布局</td>
<td>Padding、Packing、Token 排列</td>
<td>有效 Token 可能对错位置；即使有效 Token 相同，批次形状也可能改变计算路径</td>
</tr>
<tr>
<td>浮点实现</td>
<td>FP32 / BF16 / FP16、Reduction 顺序</td>
<td>Score 在近似值范围内偏移</td>
</tr>
<tr>
<td>Kernel 调度</td>
<td>Block Size、Warp、设备架构</td>
<td>非结合浮点运算的结果变化</td>
</tr>
<tr>
<td>Top-K</td>
<td>排序算法、稳定性和 Tie-Breaking</td>
<td>Expert ID 或顺序变化</td>
</tr>
<tr>
<td>Expert Combine</td>
<td>Weighted Sum、累加次序</td>
<td>组合后的输出可能不同，差异也可能传到梯度</td>
</tr>
<tr>
<td>框架语义</td>
<td>训练和推理的附加 Bias / Mask</td>
<td>业务逻辑不一致</td>
</tr>
</tbody>
</table>

要判断某种差异是否属于 Bug，必须先定义“相同输入与配置”的约束。不同数据精度、不同 Router 语义却要求 Bitwise Equality，本身就不构成合理的测试目标。

## 三、由浅入深的四层验证

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure asb-figure--cover" style="--asb-figure-width: 730px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大 MoE Router 训推验证分层图"><img width="730" height="441" src="../public/diagrams/rlkernel-verification.svg" alt="确定性重放、Batch 不变性、CPU 参考实现和跨引擎一致性四层验证" /></button></div>
  <figcaption><div align="center">从单实现稳定性开始，逐步增加对输入布局、参考语义和跨引擎环境的约束。</div></figcaption>
</figure>
</div>

### L1：同配置重复执行

固定权重、输入、随机种子和设备配置，多次执行相同 Router，记录 Expert IDs、Score、Top-K Order 等结果的摘要或逐元素比对。

L1 的目的是先排除<strong>同一个实现自身不稳定</strong>。如果不同次运行都不一致，直接定位跨引擎差异会很困难。

### L2：Batch / Packing / Padding 不变性

将同一组有效 Token 放入不同 Batch Size、Padding 或 Packing 方案中，比较有效 Token 的 Router 结果。在理论语义不依赖相邻 Token 的 Router 上，改变 Batch 组织不应改变有效 Token 的路由选择；如果模型显式依赖 Batch 统计、Token Group 或其他输入上下文，则需要重新定义测试约束。

例如测试时应保留原始样本身份、Token 在样本内的位置与 Packed Position 的映射（词表 Token ID 本身不能唯一标识一次出现），避免把“比较错了位置”误判为数值漂移。

### L3a：GPU 实现与 CPU Oracle

为 Router 的关键路径构造一个尽可能明确的参考实现（Oracle），确定 Dtype、累加精度、Tie-Breaking、Top-K Order 和输出格式。专家 ID 及契约要求的顺序按离散规则比较；分数和组合权重按各自的精度契约选择位级比较或容差比较，两者不能混用结论。

对于复杂 GPU Kernel，如果 Oracle 的浮点舍入语义不同，单纯拿默认 PyTorch CPU Softmax 与 GPU FP16 Kernel 要求 Bitwise Equality 可能并不合理。需要先建立真正对应的参考数值规范。

### L3b：训练与推理引擎对照

在参数、输入、Router 配置与数据布局对齐后，再逐层比较训练与推理引擎的记录。比如一侧来自 Megatron，另一侧来自推理或 Rollout 后端；比较逻辑不替代对实际后端的接入和采集验证。应从首个发生分歧的层、Token、Expert 和算子阶段定位，而不只报告最终 Loss 的相对误差。

最终输出差异只能说明执行结果不同，不能定位差异最早出现的层或解释原因。<strong>首差分定位</strong>有助于确定最早在哪一层改变了路由选择。

## 四、首差分定位需要记录什么？

一个可重复的差异报告至少包含：

- 框架、Git Commit、GPU/驱动、Dtype 和 Parallel Configuration。
- 输入 Token 与 Layer / Expert ID 映射。
- Router logits、用于排序的分数、Top-K 专家 ID 与顺序，以及按专家 ID 对齐后的组合权重。
- 两个实现之间首个不相同的数值或 Token 位置。
- 输入 Batch / Packing / Padding、Mask 和路由配置。
- 对应的最小复现脚本及预期不变性。

对“路由完全相同、Score 略有误差”和“Top-K 选择发生变化”，应记录不同的严重程度。后者改变计算路径，往往比单纯的微小 Score 漂移更需要进一步调查。

## 五、负向测试与回归测试

为了验证测试框架真的能发现问题，可以故意引入可控的错误：例如只交换两个 Top-K Expert ID 而不重排对应权重、违反约定的 Tie-Breaking、向特定 Expert Score 注入偏差、改变输入 Token Map 或禁用预期的 Mask。

若 Expert ID 与对应权重一起重排，且合并语义允许这种置换，就不能仅凭顺序变化判定错误。

负向测试必须同时能回答“为什么失败”以及“第一处失败是什么”。但测试故障注入应限定在隔离环境中，不应进入生产训练或推理计算路径。

对真实的数值一致性问题，还应该保存有代表性的 Near-Tie Router 输入与极端 Dtype 情况，使修复以后有稳定的回归样本。

## 六、一致性与性能不能用同一个指标评价

逐比特一致可能要求更严格的运算顺序、精度或确定性 Kernel，有时会改变性能特征；而启用不同的 FP8/BF16 路径，也可能使完全位级相等不再是适当的测试目标。

因此必须区分：

<strong>Correctness Contract</strong>：哪些输出必须严格相等，哪些允许数值容差，哪些只要求相同的 Expert ID？

<strong>Performance Contract</strong>：在该 Correctness Contract 下，Kernel Latency、吞吐、显存和尾延迟是否达到目标？

如果一套验证只追求性能而未定义正确性契约，结果没有足够解释力；反之，脱离合理数值语义的 Bitwise 测试也可能错误地拒绝合法实现。

## 七、总结

MoE Router 一致性问题的核心是<strong>把模糊的训练/推理漂移变成可复现的最小差异</strong>。从同配置重放、Batch 布局不变性、参考数值实现到跨引擎对照，测试逐层增加约束，直到能够定位首个错误算子或 Token。

这类基础设施的价值不只是多一份单元测试，而是帮助不同计算引擎明确共享的路由语义及其可验证边界。

## 参考资料

[RL-Kernel 开源仓库](https://github.com/RL-Align/RL-Kernel) · [Megatron-LM](https://github.com/NVIDIA/Megatron-LM) · [vLLM](https://github.com/vllm-project/vllm) · [PyTorch 数值精度说明](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html)

本文围绕 MoE Router 的可验证正确性契约讨论设计方法，具体测试覆盖和实际性能应以项目公开实现与实测结果为准。
