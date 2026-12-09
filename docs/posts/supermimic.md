---
title: SuperMimic
description: 单张 H100 训练三小时，SuperMimic 如何用世界模型降低人形机器人动作跟踪的训练成本。
tags: [robotic]
sidebar: false
aside: right
outline: [2, 3]
pageClass: asb-reading
editLink: false
lastUpdated: false
---

# SuperMimic

**一张 H100 训练 3 小时，SuperMimic 就在约 13 万段动作的[同一套仿真评测](https://arxiv.org/abs/2610.28480)中超过了 SONIC：平均动作跟踪得分更高，失败片段从 179 段降到 25 段。** [SONIC](https://research.nvidia.com/labs/dair/publication/sonic2026/) 是 NVIDIA 训练的一套人形机器人全身控制策略，任务也是让机器人跟上一段给定动作。用来对照的是它的公开模型，原先用了 128 张 L40 训练 7 天。两边训练条件不同，不能把时间差直接当成同配置加速。

SuperMimic 为什么能用更少的训练预算学会跟踪动作？它除了训练控制器，还额外学了一个模型。**控制器学的是「该发什么关节指令」；额外学到的模型则预测「指令发出去后，身体会怎么变」。** 比如机器人迈步时已经向右歪：控制器要决定下一步怎么调整关节；模型接收此刻的身体状态和这条关节指令，预测下一刻身体是更歪了，还是开始回正。这个模型叫世界模型。它在训练时用来推演动作的后果；上机后，实际发指令的仍是控制器。

## 1. 给了参考动作，为什么还得学控制？

参考动作告诉 Unitree G1「身体应该怎么动」，但不告诉它「为了不摔，这一步各关节该怎么发力」。同样一段迈步，身体倾角或脚底摩擦一变，照抄目标姿态也可能摔倒。因此，跟踪策略每一步都要看当前身体状态和动作参考，再输出关节目标，由底层控制器执行。

训练参考来自动作捕捉，先映射到 G1 的骨架，再剔除依赖外部物体或明显不可行的片段。走路、侧滚、跳跃各有各的目标，但身体的惯性、关节和接触规律是同一套。SuperMimic 就是利用这一点：**不用为每种动作重新学一遍动力学。**

## 2. 世界模型怎么帮助训练跟踪控制器？

### 先学动作的后果，再更新策略

1. **用仿真器收集结果。** 让当前策略跟踪动作，记录身体状态、实际执行的动作和下一步发生了什么。仿真器提供数据，不提供梯度。

2. **学一个可微世界模型。** 给模型一个起始状态和接下来的动作，让它连续预测 8 步，再对照记录校正。这样学到的是「做了这个动作，身体下一步怎么变」，不是「参考动作里下一帧长什么样」。

3. **在模型里试走，再调整策略。** 从已记录的状态出发，让策略出动作、模型预测后果，默认向前推演 32 步。更新策略时冻结世界模型的参数，但梯度仍能穿过它传回动作。策略更新后，再回到物理仿真器采新数据。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 720px">
<div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：仿真采样、拟合世界模型和训练控制器的数据流"><img width="720" height="238" src="../public/diagrams/supermimic/original-training-loop.png" alt="仿真采样、拟合世界模型和训练控制器的数据流" loading="lazy" /></button></div>
<figcaption><strong>图 1｜SuperMimic 的训练闭环。</strong> 仿真器收集动作和结果；世界模型学习预测身体怎么变，训练控制器时再沿预测轨迹反传回报。 原图：<a href="https://arxiv.org/abs/2610.28480">Liao 等，SuperMimic</a>。</figcaption>
</figure>
</div>

### 知道动作后果，怎么调整控制器？

回到刚才那一步。策略发出关节目标，模型预测落地后身体会往哪儿倾；下一步，策略再根据这个预测状态决定怎么调整。重复几步，就能看到这次落脚是让后续更稳，还是把偏差越放越大。

区别在于，世界模型可微，训练时能沿着这串预测反过来算：**当前动作稍微改一点，后续的跟踪回报会往哪个方向变？** 这给了策略更新方向，不用只靠比较试过的轨迹来估计。不过，这只是学到的模型给出的梯度，不是 MuJoCo 或真实机器人的精确梯度。

32 步看不到的后果，由 Critic 在短轨迹末端估计长期价值。于是策略不会只盯着这一刻像不像，也不用每次为了看远一点就反传一条很长的轨迹。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 720px">
<div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：单步推演速度与达到目标回报所需推演步数的两组对照"><img width="720" height="192" src="../public/diagrams/supermimic/original-training-efficiency.png" alt="单步推演速度与达到目标回报所需推演步数的两组对照" loading="lazy" /></button></div>
<figcaption><strong>图 2｜训练时间省在两处。</strong> 一组对照比较单步推演速度，另一组比较达到目标回报需要的推演步数；两者不能相乘当作端到端提速。 原图：<a href="https://arxiv.org/abs/2610.28480">Liao 等，SuperMimic</a>。</figcaption>
</figure>
</div>

训练省在两处。其一，常用的并行规模下，世界模型的**单步推演**比 MuJoCo Warp 快 10 倍以上。其二，在一组 LAFAN1 对照中，两边都用世界模型，SuperMimic 达到 PPO-WM 最佳训练回报所用的**想象步数**约为其 1/64。这是两组不同的实验，不能相乘当成端到端加速。

## 3. 单卡三小时和双卡零失败，各说明什么？

<div style="max-width:100%; overflow-x:auto;">
<table style="display:table;width:100%;max-width:440px;margin:1rem auto;">
<colgroup><col style="width:51%"><col style="width:25.5%"><col style="width:23.5%"></colgroup>
<thead><tr><th scope="col" style="padding:8px 9px">配置</th><th scope="col" style="padding:8px 9px;text-align:right;white-space:nowrap">GPU 小时</th><th scope="col" style="padding:8px 9px;text-align:right;white-space:nowrap">失败片段</th></tr></thead>
<tbody>
<tr><th scope="row" style="padding:8px 9px;white-space:nowrap">SONIC · 128 L40</th><td style="padding:8px 9px;text-align:right;white-space:nowrap">21,504</td><td style="padding:8px 9px;text-align:right">179</td></tr>
<tr><th scope="row" style="padding:8px 9px;white-space:nowrap">SuperMimic · 1 H100</th><td style="padding:8px 9px;text-align:right">3</td><td style="padding:8px 9px;text-align:right">25</td></tr>
<tr><th scope="row" style="padding:8px 9px;white-space:nowrap">SuperMimic · 2 H100</th><td style="padding:8px 9px;text-align:right">19.6</td><td style="padding:8px 9px;text-align:right">0</td></tr>
</tbody>
</table>
</div>

表里列的是训练成本和约 13 万段动作的[仿真评测](https://arxiv.org/abs/2610.28480)中未通过的片段数。单张 H100 训练 3 小时，平均跟踪回报已超过 SONIC 公开 Checkpoint；但双方硬件和训练数据量不同，不能把 GPU 小时的比值当同条件加速。双卡的「0」也只适用于该评测的动作子集、确定性仿真和失败判据。更接近同条件的 LAFAN1 对照是：SuperMimic 单卡约 1.2 小时达到 0.82 的评测回报，PPO-Sim 在给定的 18 小时内没达到。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 720px">
<div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：跟踪回报、随动作库规模变化的训练开销和预测误差"><img width="720" height="228" src="../public/diagrams/supermimic/original-scaling-results.png" alt="跟踪回报、随动作库规模变化的训练开销和预测误差" loading="lazy" /></button></div>
<figcaption><strong>图 3｜跟踪回报与训练成本。</strong> 动作库扩大时，图中分别对照训练回报、达到目标回报的训练开销和模型预测误差。 原图：<a href="https://arxiv.org/abs/2610.28480">Liao 等，SuperMimic</a>。</figcaption>
</figure>
</div>

真机试了另一件事：在仿真里学会跟踪的同一套策略，能不能放到 G1 上跑。论文展示了跳步、侧滚和翻转；上机的是控制策略，训练用的世界模型不参与在线推演。演示证明这些动作能迁移，不等于整个动作库都在真机上试过。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 720px">
<div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：Unitree G1 真机跟踪跳步、侧滚和翻转动作"><img width="720" height="429" src="../public/diagrams/supermimic/original-g1-motions.png" alt="Unitree G1 真机跟踪跳步、侧滚和翻转动作" loading="lazy" /></button></div>
<figcaption><strong>图 4｜Unitree G1 真机动作跟踪。</strong> 图中展示跳步、侧滚和翻转，不代表整个动作库的真机表现。 原图：<a href="https://arxiv.org/abs/2610.28480">Liao 等，SuperMimic</a>。</figcaption>
</figure>
</div>

## 4. SuperMimic 和 π 系列各自在学什么？

如果给 G1 一段迈步参考，SuperMimic 学的是怎样把这一步走稳。如果只说「把桌子收拾一下」，机器人还要从画面和指令判断先做什么，再生成动作。这是 Physical Intelligence 的 π 系列（视觉—语言—动作模型，VLA）处理的问题。**一个从已知动作参考学跟踪，一个从任务条件生成动作；两者没有共同的成功率榜单。**

[π₀](https://www.pi.website/blog/pi0) 用 Flow Matching 生成连续动作片段；[π₀.₅](https://www.pi.website/blog/pi05) 用跨机器人及图文数据改善陌生环境下的泛化；[π₀.₆ 与 π*₀.₆](https://www.pi.website/blog/pistar06) 分别给出了监督学习基础版、以及通过执行经验学习的 RECAP 版本。[π₀.₇](https://www.pi.website/blog/pi07) 又展示了按新指令重新组合已有技能。

两边都从经验学习，但策略得到的反馈不一样。π*₀.₆ 先从采到的轨迹估计哪些动作更有利，再训练 VLA 偏向这些动作。SuperMimic 则用仿真数据学出可微动力学，再把回报梯度穿过预测的身体状态传回策略。π₀ 的 Flow Matching 生成的是动作片段，不是用来预测「做了这个动作以后，身体会怎样」的世界模型。

因此，SuperMimic 的结论不在于它会自己挑动作，而在于**同一身体的动力学可以跨动作复用，学会跟踪不必把所有试错都留给物理仿真器**。论文的平地跟踪实验并不回答复杂地形、物体交互或长程任务的问题。
