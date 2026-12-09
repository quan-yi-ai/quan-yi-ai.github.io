---
title: Diffusion Policy 与机器人动作生成
description: 从机械臂放杯子的例子，讲清 Diffusion Policy 如何用扩散模型生成并执行动作，以及它和 DDPM、Flow Matching 的关系。
tags: [robotic]
sidebar: false
aside: right
outline: [2, 3]
pageClass: asb-reading
editLink: false
lastUpdated: false
---

# Diffusion Policy 与机器人动作生成

同一只杯子，同一张托盘，机械臂可能从左绕过去，也可能从右绕过去。Diffusion Policy 是一种机器人控制策略：给定当前画面和机器人状态，用条件扩散生成接下来一段控制指令，而不是把多种可行动作直接平均成一条。它的[原论文](https://arxiv.org/abs/2303.04137)用 DDPM 生成的是动作序列，不是图像。

## Diffusion Policy、DPM 和 DDPM 有什么关系？

- **扩散模型（Diffusion Model）**：先定义怎样给数据加噪，再学习怎样从噪声生成数据。
- **DPM（Diffusion Probabilistic Model，扩散概率模型）**：这里是一个模型类别，既包含预设的加噪过程，也包含学出来的反向去噪过程。
- **DDPM（Denoising Diffusion Probabilistic Models，去噪扩散概率模型）**：DPM 的一种具体实现。训练时按预设规则给数据加噪，网络学习预测加进去的噪声；生成时才从纯噪声出发，反复用预测结果去噪。[DDPM 原论文](https://arxiv.org/abs/2006.11239)
- **Diffusion Policy**：给定机器人观测，用扩散模型生成一段动作，再执行其中一部分。原版用 DDPM 生成动作，但 DDPM 本身不规定怎样使用机器人观测或怎样执行动作。
- **DPM-Solver**：用于扩散采样的数值求解器，不是另一种机器人策略。[DPM-Solver 原论文](https://arxiv.org/abs/2206.00927)

这几个词有两层关系。**扩散模型是大类，DPM 是其中的概率建模路线，DDPM 是 DPM 的一种具体做法**，自己就包含加噪和去噪。**Diffusion Policy 是怎么用这类模型控制机器人**：原版用 DDPM 根据观测生成一段动作，再执行其中几步。DPM-Solver 则只管采样怎么算，可以用在适配的扩散模型上；它不决定生成的是图像还是机器人动作，也不是原版 Diffusion Policy 的必需组件。

## 一段动作怎么学、怎么生成、怎么执行？

还是把杯子放到托盘上。假设控制一步需要 7 个数，预测未来 8 步，就要生成一块 `8 × 7` 的动作序列。这是示意尺寸，不是论文的固定配置。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure asb-figure--source" style="--asb-figure-width: 780px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：Diffusion Policy 的观测输入、动作序列及两种去噪网络"><img width="1776" height="523" src="../public/images/figures/paper-originals/dp-fig2.png" alt="Diffusion Policy 的观测输入、动作序列及两种去噪网络" loading="lazy" /></button></div>
  <figcaption><div align="center">先看左侧：机器人用最近的观测生成一段动作，再随新观测更新计划。右侧是两种去噪网络，分别用 CNN 和 Transformer。 图源：<a href="https://arxiv.org/html/2303.04137v5#S1.F2">Diffusion Policy 论文图 2</a>。</div></figcaption>
</figure>
</div>

**训练**：从示范取出当时的画面、机器人状态和接下来的真实动作。给整块动作加上已知噪声，让网络根据观测、带噪动作和噪声等级，预测加进去的噪声；预测不准就更新网络权重。

**生成**：没有示范动作可看。从随机噪声块开始，网络反复预测噪声，采样器每次更新整块候选动作。去噪迭代不是机器人执行动作。

**执行**：先执行生成序列的前几步，再用新观测预测下一段。这叫滚动时域控制，能让策略根据执行后实际发生的变化重新判断。

论文基于 DDPM，部分真机实验改用 DDIM 减少生成时的去噪迭代。它减少的是生成一段动作时模型要算几次，不是机械臂每秒执行多少个控制指令。[Diffusion Policy 期刊版](https://journals.sagepub.com/doi/10.1177/02783649241273668)

## 换成 Flow Matching，哪一步变了？

还是同一块 `8 × 7` 的动作。原版 Diffusion Policy 学预测噪声，采样器据此去噪；[Flow Matching](./flow-matching.md) 学的是候选动作在生成过程中应该怎样变化，ODE 求解器据此推进。换的是**训练标签和生成规则**，不是机器人的控制节拍。[π₀](https://www.pi.website/download/pi0.pdf)就是用 Conditional Flow Matching 生成连续动作的例子。
