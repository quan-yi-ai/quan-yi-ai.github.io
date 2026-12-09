---
title: "Pre-Norm 与 Post-Norm：归一化放在哪里，为什么影响 Transformer 训练？"
description: "沿同一条残差路径，对比 LayerNorm 放在子层之前与残差相加之后，如何改变梯度传播和训练初期的稳定性。"
tags: [training, model-architecture]
sidebar: false
aside: right
outline: [2, 2]
pageClass: asb-reading
editLink: false
lastUpdated: false
---

<div class="asb-story-header">
  <div class="asb-story-breadcrumb"><a href="./index.md">← 返回文章列表</a></div>
  <h1 id="transformer-pre-post-norm" tabindex="-1">Pre-Norm 与 Post-Norm：归一化放在哪里，为什么影响 Transformer 训练？</h1>
  <p class="asb-story-subtitle"><strong>沿同一条残差路径，看归一化的位置如何改变梯度传播</strong></p>
</div>

为什么仅仅挪动 LayerNorm，就会影响 Transformer 训练刚开始时的稳定性？把它放在 Attention 或 FFN 之前，残差梯度就有一条不经过归一化的直通路径；放在残差相加之后，这条路径也必须经过归一化。

## 1. 先看一条残差：Norm 放在哪里？

设输入为 $x$，$F$ 是 Attention 或 FFN，$\mathrm{Norm}$ 在这里指 LayerNorm。一个 Transformer 层通常含 Attention 和 FFN 两个子层，两者各有一条残差连接。这里先只看其中一个。

$$
\begin{aligned}
y_{\mathrm{pre}} &= x + F(\mathrm{Norm}(x)), \\
y_{\mathrm{post}} &= \mathrm{Norm}(x+F(x)).
\end{aligned}
$$

- **Pre-Norm**：只归一化送进 $F$ 的那份输入，另一份 $x$ 原样绕过计算分支。
- **Post-Norm**：先计算 $F(x)$ 并加回 $x$，再归一化整个输出，因此直通的 $x$ 也经过归一化。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure asb-figure--source" style="--asb-figure-width: 440px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：Post-Norm 与 Pre-Norm 的完整 Transformer 层对照图"><img width="828" height="772" src="../public/images/figures/paper-originals/norm-fig1.png" alt="Post-Norm 与 Pre-Norm 的完整 Transformer 层对照图" loading="lazy" /></button></div>
  <figcaption><div align="center">左图是 Post-Norm：每次残差相加后做 LayerNorm。右图是 Pre-Norm：LayerNorm 只在进入 Attention 或 FFN 的分支上。 图源：<a href="https://proceedings.mlr.press/v119/xiong20b.html">Xiong 等人的论文图 1</a>。</div></figcaption>
</figure>
</div>

有个简单的检验：假设这一子层的计算分支暂时输出零。Pre-Norm 的输出就是 $x$，这层相当于没改它；Post-Norm 的输出仍是 $\mathrm{Norm}(x)$。所以两者虽都有残差，**只有 Pre-Norm 在这一子层保留了未经归一化的恒等通路**。

## 2. 为什么这会影响梯度？

反向传播时，从损失传回来的梯度要沿前向的路径倒着走。在 Pre-Norm 中，过加法节点后，有一份梯度直接回到 $x$，另一份经过 $F$ 和 Norm 再回去，两份相加。Post-Norm 中，梯度必须先经过 Norm 的反向，再分到两条支路；残差虽然绕过了 $F$，却绕不过 Norm。

用雅可比矩阵（表示输出对输入的局部变化率）写出来：

$$
\begin{aligned}
J_{\text{Pre}} &= I + J_F J_{\mathrm{Norm}}, \\
J_{\text{Post}} &= J_{\mathrm{Norm}}(I+J_F).
\end{aligned}
$$

这里的 $I$ 是恒等映射。Pre-Norm 的 $J_F$ 在归一化后的输入处求值；Post-Norm 的 $J_{\mathrm{Norm}}$ 则在残差相加后的结果处求值。Pre-Norm 多层堆叠时，层间反传仍有一条由这些恒等项连起的路径，不必每一层都乘过归一化的雅可比。它不保证梯度总量不变，因为计算分支的梯度也会参与相加。Post-Norm 也不是一定让梯度变小：不同层、不同方向上的梯度变化并不一样。

## 3. 稳定性体现在哪里，和 warmup 有什么关系？

Xiong 等人在论文所分析的初始化条件下发现，原始 Post-LN 的参数梯度在**靠近输出的层**偏大，而 Pre-LN 的初始化梯度更平稳。训练刚开始就用较大的学习率，偏大的梯度容易引起过大的更新。学习率 warmup 是先用较小的学习率，再逐步升高，给训练初期的更新留出余量。论文在其部分实验设置中去掉了 Pre-LN 的 warmup，仍取得了可比的结果。

这不等于 **Pre-Norm 永远不用 warmup，或 Post-Norm 一定训不稳**。梯度尺度还受深度、初始化、残差缩放和学习率影响。比如 DeepNorm 保留了在残差相加之后做 LayerNorm 的布局，但调整了残差缩放与初始化，也能稳定训练很深的模型。反过来，Pre-Norm 常在整串 Transformer 层之后再做一次最终归一化，这不改变每个子层的残差路径仍绕过该子层的 Norm。

## 4. 看实现或做实验，先核对什么？

想在同一个模型上比较两种布局，至少要记清初始化、残差缩放和学习率曲线。除了看 loss，还可以记录训练起步阶段各层的梯度范数，看看是普遍不稳，还是某些层明显偏大。只改 Norm 位置但沿用另一种布局调好的超参数，可以比较这一次改动的效果，却不能证明哪种布局在各自调好后一定更强。

所以看代码时，先别数模型里有几个 Norm。**先找残差的加号，再看 Norm 在加号的哪边。** 在论文分析的初始化条件下，这条直通路径有助于解释 Pre-Norm 训练初期为什么更稳定；它不代表训练完成后的模型效果一定更好。

## 参考资料

- [Xiong 等，On Layer Normalization in the Transformer Architecture，ICML 2020](https://proceedings.mlr.press/v119/xiong20b.html)
- [Wang 等，DeepNet: Scaling Transformers to 1,000 Layers](https://arxiv.org/abs/2203.00555)
