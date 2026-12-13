---
title: "完全一样的输入，为什么 temperature=0 仍可能生成不同结果？"
description: "从批处理形状、浮点归约和 argmax 解释线上差异。"
sidebar: false
aside: right
outline: [2, 2]
pageClass: asb-reading
editLink: false
lastUpdated: false
tags: [inference]
---

<div class="asb-story-header">
  <div class="asb-story-breadcrumb"><a href="./index.md">← 返回文章列表</a></div>
  <h1 id="temperature-greedy-decoding" tabindex="-1">完全一样的输入，为什么 temperature=0 仍可能生成不同结果？</h1>
  <p class="asb-story-subtitle"><strong>从批处理形状、浮点归约和 argmax 解释线上差异。</strong></p>
</div>

模型权重、输入 token IDs 和解码参数完全相同，两次都设 `temperature=0`，首个输出 token 为什么还可能不同？

在在线推理中，**同一请求可以被编入不同的 batch**。如果 batch 形状变化使算子换了归约方式，浮点舍入就可能改变 logits。当两个候选分数足够接近时，`argmax` 选出的 token 也可能随之改变。这条路径不依赖随机抽样，固定 seed 不能消除它。

## 1. `temperature` 决定怎样选 token

模型先算出各个候选 token 的分数，也就是 logits。当 `temperature` 为正值 $T$ 时，抽样概率由缩放后的 logits 决定：

$$
p_i(T)=\frac{\exp(z_i/T)}{\sum_j \exp(z_j/T)}.
$$

$T$ 越小，概率越集中在高分候选上。以 logits 为 2、1、0 的三个候选为例，$T=0.5$ 时第一名的概率约为 86.7%，$T=2$ 时约为 50.6%。这里假设不使用 top-k、top-p 等抽样过滤。

以 vLLM 为例，`temperature=0` 走贪心分支，直接对处理后的 logits 执行 `argmax`。只要两次得分最高的是同一个候选，就会选出同一个 token。如果最高分并列，则由实现的并列处理规则决定。

## 2. 连续批处理改变了什么？

连续批处理会在每轮重新决定哪些请求一起执行。第一次处理 A 时，可能只有 A 就绪。第二次处理同一个 A 时，可能还有 B 一起就绪。服务端看到的整体 batch 形状由 A 和 B 共同决定，A 的输入仍然相同。

以 Prefill 阶段的一次线性投影 $XW$ 为例。A 有 8 个 token，每个 token 的隐藏向量有 $K$ 个元素。假设这一步把本轮参与计算的 token 拼进一张矩阵，且暂不考虑 padding：

<table align="center">
<thead>
<tr>
<th>这一轮的投影输入</th>
<th>X 的形状</th>
</tr>
</thead>
<tbody>
<tr>
<td>只有 A 的 8 个 token</td>
<td>8 × K</td>
</tr>
<tr>
<td>A 的 8 个 token 和 B 的 120 个 token</td>
<td>128 × K</td>
</tr>
</tbody>
</table>

即使 A 的 8 行输入逐位相同，投影结果也可能不同。B 的行不会参与 A 的点积，但加入 B 后，整次矩阵乘法的形状发生了变化。首个生成 token 通常从 prefill 末尾取 logits，因此 prefill 阶段的数值差异就可能影响首个 token。

### 为什么矩阵形状会影响 A 的点积？

计算 A 的一个输出元素时，要把沿 $K$ 维的乘积加起来。如果矩阵形状较小、可并行的输出块偏少，某些 kernel 会启用 **Split-K**，让多个线程块各算一段 $K$，再合并部分和。形状变化是否触发 Split-K，取决于具体实现。

浮点加法的分组不同，舍入结果就可能不同。下面保留相同的三项与顺序，只调整括号：

```python
a, b, c = 2.0 ** 54, -(2.0 ** 54), 1.0

print((a + b) + c)  # 1.0
print(a + (b + c))  # 0.0
```

左式先抵消 $a+b$，还能保留 $c$。右式先算 $b+c$，$c$ 已在舍入时丢失。这个例子用来说明分组如何影响浮点计算。如果两个 batch 下 A 的归约方式一致，这条机制就不会造成 A 的数值差异。

## 3. Logits 变了，为什么首个 token 会变？

回到请求 A。假设它的首个输出位置有两个最高分候选 $x$ 和 $y$。下表是说明排序怎样翻转的示意数字，不是 BF16 或实测 logits：

<table align="center">
<thead>
<tr>
<th>执行</th>
<th align="right">候选 x</th>
<th align="right">候选 y</th>
<th>贪心结果</th>
</tr>
</thead>
<tbody>
<tr>
<td>第一次</td>
<td align="right">4.2511</td>
<td align="right">4.2510</td>
<td>x</td>
</tr>
<tr>
<td>第二次</td>
<td align="right">4.2509</td>
<td align="right">4.2510</td>
<td>y</td>
</tr>
</tbody>
</table>

两次都选了分数最高的候选。这里换的是 logits 的第一名，差异在任何生成 token 被拼回上下文之前就已出现。如果所有候选的分数变化都不超过 $\varepsilon$，而原先第一名领先第二名超过 $2\varepsilon$，第一名就不会换：领先者最多降 $\varepsilon$，其他候选最多升 $\varepsilon$。

## 4. 怎样验证与复现？

固定模型权重、输入 token IDs、解码参数和推理后端。先让目标请求单独重复运行，再分别改变同批请求数量、序列长度或目标请求在批中的位置。在两次输出首次不同的位置，用**同一段前缀**比较 logits、前两名的分数差和实际 batch 形状。若在固定 batch 中也有差异，就不能只归因于动态批处理；还要检查后端是否使用非确定性算子；如果最大分数并列，也要核对 argmax 的 tie-breaking 规则是否保持一致。并列本身不意味着结果会随机变。只比较最终文本，很难定位差异来自哪里。

**Batch Invariance** 要求同一请求的计算结果在支持的 batch 变化下保持一致。它不仅约束同批还有哪些请求，也涉及同一序列怎么被切成不同的 Prefill chunk。[Thinking Machines Lab 的实验](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)用 Qwen3-235B-A22B-Instruct-2507 对同一 prompt 做了 1,000 次 `temperature=0` 生成，每次生成 1,000 个 token。普通路径得到 80 种输出，第一次分歧在第 103 个生成 token；启用其实验中的 batch-invariant kernels 后，1,000 次输出完全相同。前面的首 token 算例用来说明机制，不是这个实测的分歧位置。该实验也不等于跨 GPU、软件版本或后端都能逐位复现。

排查时先找首个不同的 token，再沿着同一前缀回看实际 batch、算子和 logits。这样才能区分采样参数、数值差异与一次分歧引发的后续变化。
