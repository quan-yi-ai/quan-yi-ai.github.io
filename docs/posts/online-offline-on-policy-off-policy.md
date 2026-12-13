---
title: Online／Offline 与 On-policy／Off-policy
description: 用同一道数学题和 v10、v12 两版策略，分清数据何时采、由谁采，以及异步后训练为什么允许策略滞后。
tags: [training, agentic]
sidebar: false
aside: right
outline: [2, 3]
pageClass: asb-reading
editLink: false
lastUpdated: false
---

# Online／Offline 与 On-policy／Off-policy

Rollout 一直在采新轨迹，但 Trainer 已经更新到 v12，队列里拿到的却是 v10 生成的轨迹。这仍然是 **Online RL**。判断时分开问：训练期间还采不采新轨迹？实际采出这批轨迹的行为策略，和想优化的目标策略，是不是同一个？

## Online 和 Offline 看训练期间是否采新数据

- **Online RL**：边训练边让策略和环境交互，拿到新的轨迹再继续学。
- **Offline RL**：在事先收集的固定数据上学习，训练期间不与环境交互来补充数据。

拿开头的 rollout 来看：如果更新时还有 worker 在跑新轨迹，即使 Trainer 这一步拿到的是 v10 的旧轨迹，整个训练仍然是 online RL。如果训练开始前就把轨迹收集好了，之后只在这批固定数据上更新，那就是 offline RL。区别是训练期间有没有继续采集，不是手上这批轨迹有多旧。

## On-policy 和 Off-policy 看行为策略与目标策略

- **行为策略（behavior policy）**：实际用来采样的策略，决定采集轨迹时每个动作以什么概率被选中。
- **目标策略（target policy）**：当前想评估或改进的策略。
- **On-policy**：用目标策略自己采出的数据评估或改进它，即行为策略与目标策略相同。
- **Off-policy**：允许用与目标策略不同的行为策略采出的数据，评估或改进目标策略。

比如，让模型做同一道数学题，训练端都用同一条规则给答案打分，要更新的都是 v12。

- **On-policy**：让 v12 自己生成解题过程，再用这批轨迹更新 v12。
- **Off-policy**：拿 v10 生成的解题过程，用能处理这类数据的算法更新 v12。v10 只负责产生轨迹，不负责给 v12 打分或示范标准答案。

同样是更新 v12、同样是按答案打分，变的是轨迹由谁生成。v10 和 v12 只是例子：即使权重版本相同，不同的 temperature、top-p 等设置也可能改变实际采样概率。判断时要比较行为分布，而不只是版本号。

<table class="policy-data-table" align="center">
  <thead><tr><th scope="col">情形</th><th scope="col">采新数据？</th><th scope="col">两种策略的关系</th></tr></thead>
  <tbody>
    <tr><th scope="row">同步采样后更新</th><td>是</td><td>更新开始前是同一策略。</td></tr>
    <tr><th scope="row">异步读取旧轨迹</th><td>是</td><td>行为策略 v10，目标策略 v12。</td></tr>
    <tr><th scope="row">只用固定数据</th><td>否</td><td>开始可能相同；目标策略更新后，数据仍来自旧策略。</td></tr>
  </tbody>
</table>

## PPO 为什么能在同一批数据上更新几轮？

PPO 通常被归为 on-policy：每轮先用当前策略采一批，让它成为这批数据的行为策略；随后固定它的动作概率作为 PPO 概率比的分母，用待更新的当前策略概率作分子，对同一批样本做有限轮更新，再重新采样。更新过程中，目标策略确实会逐渐偏离这批数据的行为策略，但这不等于 PPO 可以任意消费旧轨迹，也不能用「第几个 mini-batch」划线。训推分离时，推理侧实际使用的行为策略概率，可能与训练侧按旧权重重算的概率不同；是否校正，要看具体实现。[PPO 论文](https://arxiv.org/abs/1707.06347) · [verl 的 Rollout Correction](https://verl.readthedocs.io/en/latest/algo/rollout_corr.html)

## 异步后训练为什么允许策略滞后？

如果要求每一批轨迹都由 Trainer 当时的最新策略生成，就得等权重同步，再等这一批 rollout 完成。尤其是有长尾任务时，Trainer 可能一直在等最后几条轨迹。异步后训练允许 rollout 和训练同时进行：当 v10 还在生成轨迹时，Trainer 可以先用已就绪的数据更新到 v12。少等了，单位时间内能处理的样本就有机会更多。

代价是 **策略滞后（policy staleness）**：v10 的轨迹到达时，v12 已经不一定会以相同概率作出那些动作。这与同步 PPO 的批内复用不同：同步 PPO 在开始更新时可以对齐，异步样本在更新开始前就可能已经是 off-policy。滞后太大，旧轨迹就更难代表当前策略，更新也可能不稳定。比如 [AReaL](https://arxiv.org/abs/2505.24298) 会控制滞后程度，并把实际采样的行为策略与 PPO 的近端参考策略分开：前者用于重要性加权，后者用于裁剪更新。能处理滞后不代表任意旧数据都合适。

<style>
.VPDoc .vp-doc table.policy-data-table {
  float: none;
  margin-inline: auto;
}
.VPDoc .vp-doc table.policy-data-table th:nth-child(2),
.VPDoc .vp-doc table.policy-data-table td:nth-child(2) {
  white-space: nowrap;
}
.VPDoc .vp-doc table.policy-data-table td:nth-child(2) {
  text-align: center;
}
</style>
