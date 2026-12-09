---
title: Flow Matching 原理与训练推理应用
description: 用同一个例子讲清 CFM 如何构造速度标签、ODE 如何生成样本，以及 π₀ 怎样生成连续动作。
tags: [training, inference]
sidebar: false
aside: right
outline: [2, 3]
pageClass: asb-reading
editLink: false
lastUpdated: false
---

# Flow Matching 原理与训练推理应用

**Flow Matching（流匹配）是一种训练连续生成模型的方法。** 原论文的定义是：先指定把噪声分布连到数据分布的概率路径，再用回归学习推进这些分布的速度场，不用在每次训练时求解整条生成轨迹。推理时才从噪声出发，用常微分方程（ODE）的求解器沿学到的速度场走，生成一个数据样本。这里的「速度」是生成状态如何随时间变，不是物体的运动速度。[Flow Matching 原论文](https://arxiv.org/abs/2210.02747)

从 0 走到 4，从 2 走到 −2，两条直线在 `t=0.25` 都经过位置 1，速度标签却分别是 +4 和 −4。如果模型只看到当前位置和时刻，它该预测哪个速度？用这个例子看 Flow Matching：训练时怎样从样本构造速度标签，推理时又怎样沿学到的速度场把噪声一步步变成数据。

## 1 从噪声分布到数据分布

设噪声为 `X₀`，真实数据为 `X₁`。我们希望在 `t=0` 时能直接采样，在 `t=1` 时得到目标数据。在这里，`t` 表示生成过程的进度，不是音频的播放时间，也不是序列中的 token 位置。

速度场 `v(x,t)` 为时刻 `t`、位置 `x` 指定一个速度。单个样本沿这个速度走，满足下面的 ODE；许多独立噪声样本各自走，形成随时间变化的概率密度 `pₜ`。

$$
\begin{aligned}
\frac{dx_t}{dt} &= v(x_t,t),\\
\partial_t p_t(x) &= -\nabla\cdot\!\big(p_t(x)v(x,t)\big).
\end{aligned}
$$

第二式是连续性方程。密度乘速度得到概率流；固定区域内的概率质量变化等于流入减流出。**ODE 描述单个样本怎么走，连续性方程描述整群样本的分布怎么变。** Flow Matching 学的是能实现这种分布变化的速度场。

## 2 Conditional Flow Matching 构造速度标签

直接回归整体速度场有个难点：我们没有中间位置的正确速度标签。CFM 的做法是先按数据样本构造容易计算的**条件概率路径**，再把这些路径上的速度当监督信号。以一个常用的直线插值方案为例：抽噪声起点 `x₀` 和数据终点 `x₁`，再抽 `t`。中间位置和速度都能直接算出来。

$$
\begin{aligned}
x_t &= (1-t)x_0+t x_1,\\
\frac{dx_t}{dt} &= x_1-x_0,\\
\mathcal L_{\rm CFM}(\theta)
&=\mathbb E_{X_0,X_1,t}\!\left[\big\|v_\theta(X_t,t)-(X_1-X_0)\big\|_2^2\right].
\end{aligned}
$$

构造这条训练路径时，训练代码知道两个端点，并用它们算中间位置和速度。在这个无外部条件的例子里，网络只收到 `xₜ` 和 `t`，不额外接收端点。回到开头的两条直线：标签由两个端点相减，等于 `4−0=+4` 和 `−2−2=−4`，但网络看到的输入一样。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 640px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：条件路径与速度标签"><img width="640" height="320" src="../public/diagrams/flow-matching/conditional-paths.svg" alt="条件路径与速度标签" loading="lazy" /></button></div>
  <figcaption>图 1：两条训练路径在同一时刻经过同一位置，但各自的速度标签不同。</figcaption>
</figure>
</div>

平方误差下，给定同一输入的最优输出是速度标签的**条件平均**。在这个示意例子里，两种标签若等概率，最优输出就是 0。实际的条件权重会随时刻和位置变化，因此整体速度场不必是常量，生成轨迹也不必是直线。

$$
v^*(x,t)=\mathbb E\!\left[X_1-X_0\mid X_t=x,\ t\right].
$$

可以把 **FM** 理解为回归整体速度场的目标，把 **CFM** 理解为用易构造的条件路径实现该目标的训练方法。直线插值只是其中一种路径。训练也不必先数值积分一整条轨迹才能得到标签；推理没有数据终点，仍要用学到的速度场求解 ODE。[Flow Matching 原论文，第 3–4 节](https://arxiv.org/html/2210.02747)

## 3 用欧拉法求解 ODE

知道现在的速度，并不等于知道下一时刻的位置。精确位移需要把这一小段里的速度累积起来；但走到中途之前，模型只给了我们**当前时刻、当前位置的瞬时速度**。

**显式欧拉法（Forward Euler）** 是一种把连续 ODE 按时间切成小步来求近似解的方法。它用一个简单的近似：在这一步里，先把速度当成起点的速度。就像沿着曲线在起点的切线走一小段，走完再在新位置重新算速度。这样，位移就能用「当前速度 × 步长」估计，得到下面的更新式。

$$
x_{t+\Delta t}\approx x_t+\Delta t\,v_\theta(x_t,t).
$$

例如设玩具速度场为 `v(x,t)=6−8t`，从 `x₀=0` 出发。一步 Euler 用起始速度 6 跨完整段，近似终点为 6。两步 Euler 先用速度 6 走半步到 3，再用 `t=0.5` 的速度 2 走半步到 4。精确终点是把速度积分得到的 2。两个近似结果都不是精确值，但两步更接近它。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 640px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：一步与两步 Euler"><img width="640" height="320" src="../public/diagrams/flow-matching/euler-steps.svg" alt="一步与两步 Euler" loading="lazy" /></button></div>
  <figcaption>图 2：同一个速度场，一步和两步 Euler 在不同时间重新估计速度。</figcaption>
</figure>
</div>

**细分步长改善的是数值积分，不是网络每次预测得更准。** 在普通 Euler 循环中，每步需要一次速度网络前向；减少步数能省计算，却让每次预测覆盖更长的区间。其他求解器每步可能评估网络多次，比较推理成本时应看实际前向次数，而不是只看步数。

## 4 ODE、SDE 与扩散模型

- **ODE（Ordinary Differential Equation，常微分方程）**：描述状态沿时间怎样变化。「常」指这里对时间这个自变量求导，不是说速度恒定。在前面的 ODE 里，固定初始状态、条件和求解方法，就会走同一条路径。
- **SDE（Stochastic Differential Equation，随机微分方程）**：在确定性的变化趋势（漂移）之外加入随机扰动；同一个起点，抽到不同噪声就可能走出不同路径。

比如一团点都以同样的速度往右走，只会整体平移；如果每一步还给各点独立的随机扰动，点群会一边右移、一边散开。下式是一维示意：`ΔW` 是布朗运动在一个离散区间的增量，均值为 0、方差为 `Δt`，可以用标准正态样本乘 `√Δt` 来生成。

$$
\begin{aligned}
dx_t &= b(x_t,t)\,dt+g(t)\,dW_t,\\
\Delta W &= W_{t+\Delta t}-W_t,\\
         &= \sqrt{\Delta t}\,\varepsilon,\quad \varepsilon\sim\mathcal N(0,1),\\
x_{t+\Delta t} &\approx x_t+b(x_t,t)\Delta t\\
 &\quad +g(t)\sqrt{\Delta t}\,\varepsilon .
\end{aligned}
$$

标准 Flow Matching 直接学 ODE 的速度场。常见的扩散模型可以用反向 SDE 采样，也可以构造相应的 probability-flow ODE。后者会调整速度场，而不是原样保留漂移、简单删掉噪声。这样两者的单条轨迹可以不同，但各时刻的边缘分布可以相同。另一方面，Flow Matching 也能选择扩散对应的概率路径。**因此「用哪种训练目标」和「用哪种动力学采样」不能混成一个问题。** [Score-SDE 原论文](https://arxiv.org/abs/2011.13456) · [Flow Matching 原论文，第 4 节](https://arxiv.org/html/2210.02747)

## 5 训练时学什么，推理时怎么算

**训练时，知道目标，直接造标签**：沿用 `0 → 4` 的直线例子。`4` 是一条真实训练数据，`0` 是抽到的噪声。抽到 `t=0.25`，直接算出中间状态 `1`，这条线给出的速度标签是 `+4`。把 `(状态 1, 时刻 0.25)` 喂给网络；如果它预测 `+2`，就用预测与标签的平方误差更新权重。因为中间点和斜率都能直接算，不必让网络从 `0` 一步步走到 `1`。换不同数据、噪声和时刻反复训练，网络学到的是共享速度场。

**推理时，不知道目标，只能逐步推进**：从噪声开始，输入当前状态、时刻和可用条件，网络给出当前速度。以欧拉法为例，求解器走一小步后，再用新状态和新时刻预测下一步。推理不更新网络权重，变的是候选样本；最后一个状态才是生成结果。下式用 $c$ 表示可选的外部条件，例如相机画面和任务指令，不是训练时用来构造路径的数据终点。

$$
\begin{aligned}
v_k &= v_\theta(x_k,t_k,c),\\
x_{k+1} &= x_k+(t_{k+1}-t_k)\,v_k .
\end{aligned}
$$

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 690px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：Flow Matching 推理循环"><picture><source media="(max-width: 600px)" srcset="/diagrams/flow-matching/sampling-loop-mobile.png" width="310" height="340" /><img width="690" height="122" src="../public/diagrams/flow-matching/sampling-loop.png" alt="Flow Matching 推理循环" loading="lazy" /></picture></button></div>
  <figcaption>图 3：每轮更新的是当前生成状态和时刻。外部条件若有，仍传给速度网络；中间迭代不等于模型重新训练。</figcaption>
</figure>
</div>

**动作生成以 π₀ 为例**：相机画面、任务指令和机器人状态是外部条件，训练和推理都有；示范里的未来动作是训练目标，推理时看不到。假设预测未来 8 步、每步有 7 个控制量，求解器每次推进的都是整块 `8 × 7` 候选动作。ODE 的一步不是机器人控制的一步，生成完才把动作交给机器人执行。对照原版 Diffusion Policy 怎么生成同类动作，见[Diffusion Policy 原论文](https://arxiv.org/abs/2303.04137)。[π₀ 论文](https://www.physicalintelligence.company/download/pi0.pdf)

**少走几步会省什么？** 固定生成区间，普通欧拉法从 10 步改成 3 步，速度网络的前向也从 10 次减到 3 次。这里省掉的是重复前向；条件编码、数据搬运和输出解码不会按同样比例缩短。

加步通常能更精细地求解学到的 ODE，但速度场不一定完全准确，生成质量不保证更高。比较步数时，固定模型、数据和运行配置，同时看网络前向次数、端到端延迟和任务质量。机器人可以看动作成功率，语音可以看可懂度和流式衔接。
