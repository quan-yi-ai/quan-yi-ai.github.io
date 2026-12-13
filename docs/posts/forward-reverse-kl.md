---
title: "Forward KL 和 Reverse KL：从一枚硬币到 VAE 与策略优化"
description: "用同一套记号分清 VAE 和策略优化里的 KL 比较方向。"
sidebar: false
aside: right
outline: [2, 2]
pageClass: asb-reading
editLink: false
lastUpdated: false
tags: [training]
---

<div class="asb-story-header">
  <div class="asb-story-breadcrumb"><a href="./index.md">← 返回文章列表</a></div>
  <h1 id="forward-reverse-kl" tabindex="-1">Forward KL 和 Reverse KL：从一枚硬币到 VAE 与策略优化</h1>
  <p class="asb-story-subtitle"><strong>用同一套记号分清 VAE 和策略优化里的 KL 比较方向。</strong></p>
</div>

同一对概率分布，换一个顺序，KL 散度就可能变。原因不是加减号反了，而是**换了用来取平均的分布**。这个区别既决定模型更怕漏掉什么，也能解释为什么 VAE、PPO 和 RLHF 的公式看着相似，实际管的却不是同一件事。

## 1. 从硬币开始：到底按谁的概率算？

假设真实硬币的正反面概率是 $P=(0.6,0.4)$，而我们的模型猜它是均匀硬币 $Q=(0.5,0.5)$。用自然对数，两个方向分别是：

$$
\begin{aligned}
&D_{\mathrm{KL}}(P\Vert Q) \\
&=0.6\log\frac{0.6}{0.5}+0.4\log\frac{0.4}{0.5} \\
&\approx 0.02014, \\
&D_{\mathrm{KL}}(Q\Vert P) \\
&=0.5\log\frac{0.5}{0.6}+0.5\log\frac{0.5}{0.4} \\
&\approx 0.02041.
\end{aligned}
$$

第一个方向按真实硬币的频率算；反过来则按模型猜测的频率算。第一个方向也可以理解为：结果实际来自 $P$，却按 $Q$ 编码，相比按 $P$ 编码平均多付出多少代价。这里的单位是 nat；用底数为 2 的对数则是 bit。

离散时对事件求和；连续时把概率质量换成密度，再积分：

$$
\begin{aligned}
&D_{\mathrm{KL}}(P\Vert Q) \\
&=\sum_x P(x)\log\frac{P(x)}{Q(x)}, \\
&D_{\mathrm{KL}}(P\Vert Q) \\
&=\int p(x)\log\frac{p(x)}{q(x)}\thinspace \mathrm{d}x.
\end{aligned}
$$

单项的对数比可以为负，但**整体 KL 非负**；等于零当且仅当两个分布相同（连续时几乎处处相同）。如果左边有一部分概率落在右边完全不给概率的区域，这个方向的 KL 就是正无穷。KL 通常不对称，也不是几何距离。

## 2. Forward 和 Reverse：一个更怕漏，一个更怕乱放

回到开头那个问题：把目标放在左边还是右边，分别会让模型更怕哪一类错误？固定命名：$P$ 是目标，$Q$ 是要优化的模型。Forward KL 指 $D_{\mathrm{KL}}(P\Vert Q)$；Reverse KL 指 $D_{\mathrm{KL}}(Q\Vert P)$。两个名字取决于先约定谁是目标，与前向和反向传播无关。

| 方向 | 按谁加权 | 对模型最直接的压力 |
| --- | --- | --- |
| Forward KL：KL(P ∥ Q) | 目标 P | 目标有概率的地方，模型不要漏掉 |
| Reverse KL：KL(Q ∥ P) | 模型 Q | 模型放了概率的地方，目标不要接近零 |

“没有直接惩罚”不等于“完全没代价”。例如 $P=(0.5,0.5,0)$，$Q=(0.4,0.4,0.2)$。第三项对 Forward KL 没有直接贡献，但分走了前两个事件的概率，导致 Forward KL 仍是 $\log(1.25)\approx0.2231$。Reverse KL 则直接遇到 $0.2\log(0.2/0)$，结果是无穷。反过来，若 $Q=(1,0,0)$，Forward KL 是无穷，而 Reverse KL 是 $\log 2$，不是零。

这解释了常见的**模式覆盖**和**模式寻找**：当目标有两个相距很远的峰，而模型只能学一个高斯时，Forward KL 往往把高斯拉宽以覆盖两峰；Reverse KL 可能选其中一峰，避免给两峰之间的低密度区域分配太多概率。这是模型表达受限时的典型现象，不是说 Reverse KL 必然丢峰。如果模型能精确表示 $P$，两个方向的最优解都是 $Q=P$。

固定目标 $P$ 时，Forward KL 的第一项 $\mathbb{E}_P[\log P(x)]$ 不依赖模型，所以最小化它等价于最小化 $\mathbb{E}_P[-\log Q(x)]$。用真实样本近似这个期望，就是熟悉的最大似然训练。下面的 VAE 要额外区分：目标是**数据分布**，还是**某个样本的潜变量后验**？

## 3. VAE：代码里的先验项，不是推导里的后验误差

变分自编码器（VAE）是一个生成模型。给定观测 $x$，编码器给出潜变量的近似后验 $q_\phi(z\mid x)$；解码器用 $p_\theta(x\mid z)$ 描述给定 $z$ 时如何生成数据。训练时从编码器分布采样以重构；无条件生成时，通常从先验 $p(z)$ 采样再解码。

要区分三个分布：

- $q_\phi(z\mid x)$：编码器给出的近似后验。
- $p_\theta(z\mid x)$：当前生成模型根据观测推出的真实后验，通常难以直接计算。
- $p(z)$：生成模型的先验，常取标准正态，不依赖当前观测。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 600px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大图片：两行的左项都为编码器的近似后验。右项为真实后验时，KL 等于对数似然减去 ELBO；右项为先验时，KL 为损失中的正则项。"><img width="640" height="286" src="../public/diagrams/forward-reverse-kl/vae-two-kl.svg" alt="两行的左项都为编码器的近似后验。右项为真实后验时，KL 等于对数似然减去 ELBO；右项为先验时，KL 为损失中的正则项。" loading="lazy" /></button></div>
  <figcaption><div align="center">图 1：同一个近似后验，换右边的分布，就换了这项 KL 的含义。</div></figcaption>
</figure>
</div>

### 3.1 为什么说变分推断用 Reverse KL？

把 $p_\theta(z\mid x)$ 当目标，$q_\phi(z\mid x)$ 当模型。记证据下界（ELBO）为近似后验下联合对数概率与近似后验对数概率之差的期望。再用贝叶斯公式 $p_\theta(z\mid x)=p_\theta(x,z)/p_\theta(x)$ 展开 KL：

$$
\begin{aligned}
&D_{\mathrm{KL}}(q_\phi(z\mid x)\Vert p_\theta(z\mid x)) \\
&=\mathbb E_{q_\phi}[\log q_\phi(z\mid x)] \\
&\quad-\mathbb E_{q_\phi}[\log p_\theta(x,z)] \\
&\quad+\log p_\theta(x) \\
&=\log p_\theta(x)-\mathrm{ELBO}(x).
\end{aligned}
$$

固定生成模型参数 $\theta$ 时，$\log p_\theta(x)$ 不随编码器变。最大化 ELBO 就等价于让近似后验按 **Reverse KL** 靠近真实后验。这个方向还有一个计算上的好处：期望可以从已知的编码器 $q_\phi$ 采样，难算的 $p_\theta(x)$ 则留在 ELBO 之外；反过来，后验的 Forward KL 会要求按难以计算的真实后验取平均。训练时也会更新 $\theta$，此时不能把整个训练过程简化成只最小化这个后验差距。

### 3.2 为什么代码算的是另一个 KL？

把联合分布拆成 $p_\theta(x,z)=p(z)p_\theta(x\mid z)$，负 ELBO 变成：

$$
\begin{aligned}
&\mathcal L_{\mathrm{VAE}}(x) \\
&=-\mathbb E_{z\sim q_\phi(z\mid x)}[\log p_\theta(x\mid z)] \\
&\quad+D_{\mathrm{KL}}(q_\phi(z\mid x)\Vert p(z)).
\end{aligned}
$$

第一项负责重构，第二项约束编码器分布不要任意偏离先验。它确实是损失里直接计算的 KL，但**不要把它标成 Forward KL**：如果把先验当参照，模型在左、先验在右，按前面的约定仍是 Reverse 方向。更清楚的叫法是「先验正则项」；和上段的「后验差距」分开记。两条公式可以同时成立，不是两个相反的 KL 在同时优化。

实现里常把各个潜变量的 KL 加起来。为什么能直接加？固定观测 $x$，当近似后验和先验都能各自写成独立分量的乘积，联合 KL 就能按下面的方式逐维相加。这里 $P,Q$ 只是要对比的两个分布：

$$
\begin{aligned}
&D_{\mathrm{KL}}(P_1P_2\Vert Q_1Q_2) \\
&=D_{\mathrm{KL}}(P_1\Vert Q_1) \\
&\quad+D_{\mathrm{KL}}(P_2\Vert Q_2).
\end{aligned}
$$

如果变量有关联，要用**条件**分布做链式分解，而不是把边缘分布逐维相加：

$$
\begin{aligned}
&D_{\mathrm{KL}}(P_{XY}\Vert Q_{XY}) \\
&=D_{\mathrm{KL}}(P_X\Vert Q_X) \\
&\quad+\mathbb E_{x\sim P_X}
\big[D_{\mathrm{KL}}(P_{Y\mid x}\Vert Q_{Y\mid x})\big].
\end{aligned}
$$

例如编码器用对角高斯，第 $i$ 维均值为 $\mu_i$、标准差为 $\sigma_i$，先验为标准正态，则可以直接算：

$$
\begin{aligned}
&D_{\mathrm{KL}}(q_\phi(z\mid x)\Vert p(z)) \\
&=\tfrac12\sum_i\big(\mu_i^2+\sigma_i^2-1-\log\sigma_i^2\big).
\end{aligned}
$$

只看一维：若编码器给出的均值从 0 移到 1，标准差仍为 1，先验项就从 0 增到 0.5 nat。变大的是偏离先验的代价，不是这个样本的重构误差。

还有一个不同层面的说法：如果直接在数据空间做最大似然，目标对应从真实数据到生成边缘分布的 Forward KL，即 $D_{\mathrm{KL}}(p_{\mathrm{data}}(x)\Vert p_\theta(x))$（在相应期望与熵存在时）。VAE 优化的是 ELBO：对每个样本，它都是该样本对数似然 $\log p_\theta(x)$ 的下界。**数据空间的 $x$ 和后验推断中的 $z$ 不是同一个比较对象。** [VAE 原论文，第 2.2 节](https://arxiv.org/pdf/1312.6114#page=3)

## 4. RL 里常见的两种 KL：更新有多大，与参考偏多远

在同一个状态 $s$，策略给的是动作概率 $\pi(a\mid s)$；在 LLM 里，$s$ 可以看成 prompt 加当前前缀，$a$ 是下一个 token。要先认清三份策略：

- $\pi_{\mathrm{old}}$（旧策略）：采集当前这批数据；下一轮采样时可以刷新。
- $\pi_\theta$（当前策略）：正在训练，会更新。
- $\pi_{\mathrm{ref}}$（参考策略）：固定的比较对象，例如冻结的 SFT 模型，不随采样刷新。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 600px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大图片：TRPO 或 PPO 的 KL 惩罚版中，旧策略在左，当前策略在右；RLHF 参考约束中，当前策略在左，冻结的参考模型在右。"><img width="640" height="286" src="../public/diagrams/forward-reverse-kl/rl-two-kl.svg" alt="TRPO 或 PPO 的 KL 惩罚版中，旧策略在左，当前策略在右；RLHF 参考约束中，当前策略在左，冻结的参考模型在右。" loading="lazy" /></button></div>
  <figcaption><div align="center">图 2：旧策略随采样批次刷新，固定参考不随采样更新。</div></figcaption>
</figure>
</div>

### 4.1 TRPO 和 PPO 的更新控制：旧策略对当前策略

TRPO 实际求解时用平均 KL 近似理论分析里的最大状态 KL。在旧策略访问的状态分布 $\rho_{\mathrm{old}}$ 下，平均 KL 不能超过阈值 $\delta$：

$$
\begin{aligned}
&\mathbb E_{s\sim\rho_{\mathrm{old}}}\Biggl[ \\
&\quad\sum_a \pi_{\mathrm{old}}(a\mid s) \\
&\qquad{}\cdot\log\frac{\pi_{\mathrm{old}}(a\mid s)}{\pi_\theta(a\mid s)} \\
&\Biggr]\leq\delta.
\end{aligned}
$$

外层的状态由旧策略访问到的状态分布加权，内层的动作也由旧策略加权。这回答的是：「**相对采样时的策略，这一步走了多远？**」把旧策略作为这次更新的参照，它是 Forward 方向。原始 PPO 的 KL-penalty 版本用相同方向做软惩罚；PPO-Clip 则在代理目标中裁剪比率 $r_t=\pi_\theta(a_t\mid s_t)/\pi_{\mathrm{old}}(a_t\mid s_t)$，不是把 KL 硬约束写进 loss，也不保证 KL 低于某个阈值。

也可以定义 $\mathbb{E}_{s\sim\rho_{\mathrm{old}}}[D_{\mathrm{KL}}(\pi_\theta(\cdot\mid s)\Vert \pi_{\mathrm{old}}(\cdot\mid s))]$。这确实是**相对于旧策略的 Reverse KL**，但不是 TRPO 论文上面那条公式。这里换的是内层的动作权重，外层仍可使用同一批旧状态。只用旧策略采到的动作、直接平均 $\log(\pi_\theta/\pi_{\mathrm{old}})$，得到的是负的旧对新 KL 的估计，不是新的对旧 KL。要估后者，需按新策略对动作加权。可以枚举动作；也可以在旧策略覆盖新策略支撑集时，用新旧概率比给旧样本加权。如果旧策略对某个新策略会选的动作赋零概率，枚举可看到该方向的 KL 为无穷，光靠旧样本则看不到这个动作。[TRPO 原论文，第 4 节](https://arxiv.org/pdf/1502.05477#page=4) · [PPO 原论文，第 3–4 节](https://arxiv.org/pdf/1707.06347#page=3)

### 4.2 RLHF 的参考约束：当前策略对固定参考

以 InstructGPT 为例，给定 prompt $x$，用当前策略生成回答 $y$，再用系数 $\beta$ 控制从奖励里扣掉的惩罚：

$$
\beta\log\frac{\pi_\theta(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}.
$$

单个回答的这项对数比可以为负。用生成这些回答的策略概率计算分子，并对这个策略的回答取期望，才得到 $\beta D_{\mathrm{KL}}(\pi_\theta(\cdot\mid x)\Vert \pi_{\mathrm{ref}}(\cdot\mid x))$。对自回归模型，回答级对数比是各 token 对数比之和；各步的前缀来自生成回答的 Rollout 策略。若拿旧 Rollout 的动作、直接换成 Trainer 最新概率来算，简单平均就不再是上式 KL 的同分布估计。它回答的是：「**为了拿更高奖励，模型已经偏离固定参考多远？**」把参考作为目标，就是 Reverse 方向。

旧策略和参考策略不必相同。同一轮训练可以用旧策略做 PPO 比率，同时用冻结参考做 KL 奖励惩罚。第一轮它们可能由同一个模型初始化，几轮之后通常就不是同一份权重了。参考项的方向也不是所有 RL 算法必须遵守的规则，这里说的是这个 RLHF 目标。[InstructGPT 原论文，第 3.5 节](https://arxiv.org/pdf/2203.02155#page=9)

### 4.3 同一个前缀，把两条式子算一遍

沿用硬币的两种概率，令旧策略是 $(0.6,0.4)$、当前策略是 $(0.5,0.5)$。再设冻结参考是 $(0.8,0.2)$。在**这个固定前缀**，只有两个候选动作：

| 要问的问题 | KL 的方向（左侧 ∥ 右侧） | 结果（nat） |
| --- | --- | --- |
| 这一步更新有多大？ | 旧策略 ∥ 当前策略 | 0.02014 |
| 如果把同一对策略掉头？ | 当前策略 ∥ 旧策略 | 0.02041 |
| 当前策略离固定参考多远？ | 当前策略 ∥ 参考策略 | 0.22314 |

第一、二行才是**同一对分布换方向**；第一、三行是**两种用途，比较对象也不同**。这正是读训练代码时最容易混淆的地方。若日志里还出现 approximate KL 或采样估计式，先核对其采样策略和对数比，别只凭字段名判断它在跟旧策略还是参考模型比较。

## 5. 蒸馏里的两个方向，又是哪一对？

固定同一个前缀 $s$，把 teacher 当目标、student 当被训练模型：Forward 就是 $D_{\mathrm{KL}}(p_{\mathrm{teacher}}(\cdot\mid s)\Vert p_{\mathrm{student}}(\cdot\mid s))$，Reverse 就把这两个分布对调。在 on-policy distillation 里，前缀可以由 student 生成，但**前缀由谁生成**和**固定前缀下 token KL 按谁的分布计算**是两个独立选择。用 student 的前缀，依然可以在该前缀计算 Forward KL。[On-policy Distillation，第 2–3 节](https://arxiv.org/html/2306.13649#S2)

遇到任何一条 KL 公式，可以按这个顺序读：**先看比较的是 $x$、$z$、动作还是 token，再看右边是谁，最后看左边是谁在加权。** 把这三个问题答出来，比先背「这个算法用 Forward 或 Reverse」更不容易弄反。
