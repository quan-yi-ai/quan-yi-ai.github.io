---
title: "RL 训推一致性的两种路径：0 diff VS TIS+SC"
description: 从同版本数值差异和异步策略滞后出发，理解 0 diff、截断重要性采样（TIS）与得分中心化（SC）。
sidebar: false
aside: right
outline: [2, 3]
pageClass: asb-reading
editLink: false
lastUpdated: false
tags: [training, inference]
---

<div class="asb-story-header">
  <div class="asb-story-breadcrumb"><a href="./index.md">← 返回文章列表</a></div>
  <h1 id="rl-train-inference-consistency" tabindex="-1">RL 训推一致性的两种路径：0 diff VS TIS+SC</h1>
</div>

## 1. 同一个 token，两边为什么打分不一样

在 RL 后训练里，采样端（rollout）生成回复，训练端（trainer）用这些回复更新策略。即使两边拿到同一版权重，算子、精度或浮点归约顺序不同，也可能给同一个 token 算出不同的对数概率（logprob）。处理这类差异，可以从系统端和训练算法端分别入手。

- **0 diff（零差异）**：同一版权重、同一个前缀、同一套打分规则，两端各自重算同一个 token 的 logprob，结果逐位一致。这里的 0 是真的没有位差，不是「差得足够小」，也不是把采样端记录直接复制给训练端。

- **TIS（Truncated Importance Sampling，截断重要性采样）**：先用「当前策略给这个 token 的概率 ÷ 当时实际采样的概率」算权重，再给过大的权重设上限，避免少数 token 主导更新。

- **SC（Score Centering，得分中心化）**：这里的 score 是 token 对数概率对模型参数的梯度，不是奖励。SC 减去它在采样策略下的平均值，去掉即使动作都没有好坏差别也可能出现的更新方向。

- **TIS+SC**：给采到的 token 用截断后的权重，同时用**同样的截断规则**计算加权梯度的平均值，再把这个平均值扣掉。TIS 管单个样本的权重别太大，SC 管加权后仍然存在的平均漂移。

**为什么是两条路径？** 0 diff 改的是概率怎么计算，目标是让同版本的训推结果对齐；TIS+SC 不要求先把两端算成一样，而是改已有样本怎么参与训练。两者可以一起用：例如异步训练里，就算同版本已经做到 0 diff，旧权重采的样本和当前策略之间仍可能有差异。

| 路径 | 改哪里 | 能处理什么 | 不能替你做什么 |
|---|---|---|---|
| 0 diff | rollout 和 trainer 的执行路径 | 同权重、同前缀、同语义下，独立复算对齐 | 消除异步权重滞后 |
| TIS+SC | trainer 的策略 loss | 限制过大比值，扣除加权梯度的期望漂移 | 修复错 mask、坏 cache 等系统 bug，或保证训练一定稳定 |

### 同版本计算差异和权重滞后

固定前缀 h 和实际采到的动作 token y。$q_{\mathrm{roll}}$ 是 rollout 实际使用的行为分布；$p_{\mathrm{sync}}$ 是训练端拿 rollout 那一版权重独立复算的分布；$p_{\mathrm{cur}}$ 是当前训练权重的分布。三者都在同一个 h 下给 y 打分，并采用相同的概率语义；若采样做了温度或 Top-k/Top-p 等变换，应先对齐这些规则。下式第一项比较同一版权重在两端的计算差异，第二项固定训练端，只比较权重版本变化。

$$
\log\frac{p_{\mathrm{cur}}(y\mid h)}{q_{\mathrm{roll}}(y\mid h)}
=
\underbrace{\log p_{\mathrm{sync}}(y\mid h)-\log q_{\mathrm{roll}}(y\mid h)}_{\text{same-version mismatch}}
+
\underbrace{\log p_{\mathrm{cur}}(y\mid h)-\log p_{\mathrm{sync}}(y\mid h)}_{\text{weight lag}}
$$

例如 B 批是 v10 采的、v11 才训练。即使 v10 在两端 bitwise 一致，v11 对同一 token 的分数仍可不同。**0 diff 不等于异步变成 on-policy，也不能用 v11 的 logprob 覆盖当初 v10 记录。** $p_{\mathrm{sync}}$ 用来隔离两种差异，正常计算总比值不必每步跑三次。这里的行为策略也不是 GRPO 用来约束模型的冻结参考策略。若温度、Top-k/Top-p、语法或工具约束改变了实际采样分布，比较前先统一口径：模型原始概率和实际动作概率不是一回事。

## 2. 路径一：0 diff，对齐两端的计算

实现上要对齐的不只有算子：浮点累加与归约顺序、批形状和并行切分、Attention mask 与位置、KV Cache、MoE 路由及 tie-break、logprob 的归一化与精度都可能改变结果。可以先验采样端在重复运行、改变 batch 组成后能否保持相同输出，再比较采样端 decode 与本端复算，最后拿同版权重的两端结果逐 token 对拍；梯度和参数更新还需独立验证。复用 rollout 的 logprob 当 trainer 结果，不能证明两端独立一致。

以浮点加法为例，在 FP32 下，(10⁸ − 10⁸) + 1 得到 1，而 10⁸ + (−10⁸ + 1) 可能得到 0，因为较小的 1 在中间计算时被舍入。推理端小 batch 与训练端大 batch 可能选择不同的 GEMM、Attention kernel 或归约树，即使计算的数学表达式和权重一样，舍入顺序也可能不同。Batch-invariant kernel 要尽量让同一样本的计算不受其他样本的 batch 排布影响；跨训练、推理后端还要对齐整条前向路径。

<figure class="asb-figure asb-figure--cover" style="--asb-figure-width: 720px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：同版本 0 diff 与跨版本策略滞后"><img width="720" height="408" loading="lazy" src="../public/images/figures/rl-train-inference-consistency/01.svg" alt="同版本 0 diff 与跨版本策略滞后" /></button></div>
  <figcaption><strong>图 1. 示意图。</strong> 同版本验证数值差异；跨版本比较包含策略滞后。</figcaption>
</figure>

RL-Kernel 报告了 Qwen3-8B Dense、vime + vLLM + Megatron 的 200 步端到端 LogP 一致性，但不等于所有 MoE、设备和并行配置都零差异。[MoE 路由验证 PR #481](https://github.com/RL-Align/RL-Kernel/pull/481)提供了重复运行、样本排布扰动、独立参考、双引擎比较和多 rank 产物的验证基础设施，并不是已经实现整条 MoE 后训练链路的 0 diff。Tinker 的 KL0 报告也展示了这种一致性作为回归检查的价值。

## 3. 路径二：TIS+SC，修正样本的更新

### TIS：限制极端权重

下面只看固定前缀 h。记 p 为当前 trainer 分布，q 为实际行为分布，v 是词表里的候选 token，g(v) 是 trainer 的 score，即该 token 对数概率关于参数 θ 的梯度。A 是这条样本交给策略更新的优势值，C 为 TIS 上限。

$$
g(v)=\nabla_\theta\log p(v\mid h),\qquad
r(v)=\frac{p(v\mid h)}{q(v\mid h)}
=\exp\!\big(\log p(v\mid h)-\log q(v\mid h)\big),
\qquad w(v)=\min(r(v),C).
$$

完整的**单步**比例能在固定 h 下把 q 对动作的求和改成 p 的求和，前提是 p 有质量的位置 q 也覆盖。TIS（Truncated Importance Sampling）截住过大的比例；本文沿用原论文的上截断写法，不把它和区间外丢弃的 MIS、按优势正负取保守目标的 PPO clip 混用。TIS 压住单 token 的极端贡献，但引入截断偏差，也没有校正历史前缀和后续轨迹的分布。

#### 解耦 PPO 的两个概率比

有时 TIS 直接用当前 trainer / 实际 rollout 的概率比，如上面的单步加权示例；**解耦 PPO**（Decoupled PPO）则另设一份固定的训练侧近端策略 old，把两件事分别处理。对同一个前缀和 token：$p_{\mathrm{cur}}$ 是当前训练策略的概率，$p_{\mathrm{old}}$ 是近端策略的概率，$q_{\mathrm{roll}}$ 是采样时实际的行为概率，C 是上限。

$$
r_{\mathrm{corr}}=\frac{p_{\mathrm{old}}}{q_{\mathrm{roll}}},
\qquad
r_{\mathrm{PPO}}=\frac{p_{\mathrm{cur}}}{p_{\mathrm{old}}}.
$$

第一个比值给从 rollout 来的样本重加权，可以用 TIS 截上限（取 $\min(r_{\mathrm{corr}},C)$）；第二个比值进入 PPO 的裁剪目标，约束当前策略相对近端策略的更新。两者原始乘积是 $p_{\mathrm{cur}}/q_{\mathrm{roll}}$，但各自截断或进入 PPO 目标后，不能合并成一次裁剪。若 old 在训练侧用 rollout 同版权重重算，第一个比值主要隔离同版本训推差异；若 old 的权重比 rollout 新，它也包含一部分版本差。只有当 old 与行为策略的**分布**一致时，第一个比值才是 1。这个 old 不是 RLHF 的冻结参考模型。

如果把整条回复当作一个样本，换测度用的是全部策略动作 token 的比值乘积。前提是固定提示、相同环境转移机制，且行为策略覆盖目标策略；工具返回、提示和 padding 不算策略动作。整轨迹 IS 在这些条件下可恢复目标期望，但长序列的比值乘积容易有很大的方差。工程上一般先在 log 空间累加；把乘积开回复长度 T 次方是长度归一化代理，不再是原来的整轨迹概率比。

### SC：扣掉与动作好坏无关的漂移

对 p 自己的动作分布，所有候选的平均 score 为零：对概率总和 1 求梯度即可得到。用 q 来取平均时，这一项通常不为零。最容易看出来的反例是：在固定前缀，把所有动作的优势都设成同一个常数，朴素 off-policy 更新的期望却还能把策略往一个方向推。SC（Score Centering）减掉的就是这个条件平均。它不是把整批 reward 或 advantage 减均值，也不是让两端的概率变相等。 这一方法由 Together AI 的 Martin Marek 和 Max Ryabinin 在 [Score Centering 论文（§4、附录 A.2）](https://arxiv.org/html/2609.20807v1)中提出。

$$
m_w(h)=\sum_v q(v\mid h)\,w(v)\,g(v),
\qquad
\widehat G=A\,[\,w(y)g(y)-m_w(h)\,].
$$

这一式把几种做法放在了一起：w=1 是 SC；w=min(r,C) 是 TIS+SC；w=r 且满足覆盖条件时，中心恰好为 0，因为 qw=p。**TIS+SC 要对截断后的加权 score 求均值**，不是只截样本项，却还减未加权中心，也不是把整个普通 SC 乘上本次采到的比例。精确中心只保证固定前缀下常数分量的期望更新为零；真实 A 会受动作和后续回报影响，仍有协方差信号，也仍有 off-policy 偏差。

写成最小化的单 token surrogate loss，sg 表示 stop-gradient。A、采样权重及中心系数固定，只对 trainer logprob 反传：

$$
\mathcal L=-\operatorname{sg}(A)
\left[
\operatorname{sg}\!\big(w(y)\big)\log p(y\mid h)
-\sum_v\operatorname{sg}\!\big(q(v\mid h)w(v)\big)\log p(v\mid h)
\right].
$$

两个候选的算例：p=(0.8,0.2)，q=(0.2,0.8)，只看第一个 logit 的梯度。两个 score 分别是 0.2 和 −0.8；原始比值是 4 和 0.25。上限 C=2 时，TIS 的加权平均 score 是 0.2×2×0.2 + 0.8×0.25×(−0.8)=−0.08。加 SC 后，被采到的两种梯度贡献（A=1）变成 0.48 和 −0.12，按 q 加权正好为 0。**截断没有找回完整比例，但中心化去掉了截断后残留的常数漂移。**

<figure class="asb-figure asb-figure--cover" style="--asb-figure-width: 740px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：TIS+SC 两候选 token 算例：加权 Score 及中心化"><img width="740" height="385" loading="lazy" src="../public/images/figures/rl-train-inference-consistency/02.svg" alt="TIS+SC 两候选 token 算例：加权 Score 及中心化" /></button></div>
  <figcaption><strong>图 2. 示意图。</strong> 截断重要性权重与加权 score 中心化的两候选 token 算例。</figcaption>
</figure>

普通 TIS+SC 在固定前缀就能确定每个候选的权重；如果一整条回复共用一个由序列概率比算出来的权重，后面的 token 还会改变前面 token 的权重，这时才有 SeqSC。仅仅共用一个回复奖励不需要改成 SeqSC。尾部近似、两 token 对照和可选停止推导见附录。

## 4. 对速度、稳定性和学习质量分别有什么影响

### 先把三种收益分开

**速度**看墙钟时间：到同一评测分数用了多久。**稳定性**看多次运行中是否崩溃、奖励是否骤降。**学习质量**用同一 rollout 预算、同一评测协议和生成预算比较留出集分数。只看训练 reward、梯度范数或训推 KL，不能替代能力评测。

**已有实验**：下表列出各研究实际比较的算法、模型或设置以及能支持的结论。

| 实验与条件 | 观察到的结果 | 能说明什么 |
|---|---|---|
| [slime](https://github.com/zhaochenyang20/Awesome-ML-SYS-Tutorial/blob/main/rlhf/slime/mismatch/blog-cn.md#实验)：Qwen3-4B 长跑、Qwen3-30B-A3B 续训 | 4B 约 600 步后 KL 上升，但训练和评估奖励未随之下降；30B 单用 TIS 的配置崩溃，部分 TIS/MIS 组合未崩溃 | KL 并不直接等于学习质量；修正配方影响稳定性 |
| [TIS 原论文](https://www.opt-ml.org/papers/2025/paper116.pdf#page=3)：Qwen2.5-32B，DAPO，AIME 2024 | 加入 TIS 后，报告的 AIME 评测提高 | 在该训练预算下，校正可以改变学到的效果，不只是速度 |
| [Tinker](https://thinkingmachines.ai/news/zero-train-inference-mismatch/#non-zero-kl-cases)：异步 RL | 官方报告 bitwise 对齐相较默认非 KL0 基线相当或更好；公开的两组平均 KL 图是同步实验 | 同版本对齐有价值；异步对照细节不足，不能声称两个方案最终质量相同 |
| [REINFORCE Zero](https://nvlabs.github.io/REINFORCE-Zero/)：DeepSeek-R1-Distill-Qwen-1.5B，未截断 token IS | 对齐方案在标称 lag 2、8 下运行 20,000 次更新；普通算子 Async IS 的 KL 上升约 83.33 倍。lag 8 实测均值约 10.5 次更新，长回复可达 36–38 次 | 内核数值对齐有助于该设置下的异步 IS 稳定性；非 TIS+SC 对照 |
| Score Centering 原论文 §5.3：Qwen3-0.6B，Countdown，采样端每 64 步刷新 | SC 搭配 TIS/MIS 优于 SC 单独使用 | 严重滞后时，中心化之外的重加权也很重要 |
| [Drift and Distance](https://arxiv.org/html/2612.21267v1#S5.SS2)：高滞后、小 batch，三组设置各 3 个 seed | SC、TIS+SC、MIS+SC 分别有 7/9、5/9、7/9 次不稳定 | 加权中心化不保证所有设置稳定；降低学习率、滞后或增加 batch 可改善相应设置 |

这些结果不能拼成 0 diff 对 TIS+SC 的直接 A/B，也不能据此确定两个方案在无限训练预算下的能力上限。尤其 Drift and Distance 的不稳定定义是运行期间奖励降到初始值一半以下，不等于全部崩溃；其三组小 batch 设置使用 SGD，不能直接迁移为 AdamW 的通用稳定阈值。

### 怎样做有效的对照

先冻结快照，做同一轨迹、同一前缀的 A/B：采样实际记录、本端重算、trainer 重算；看首个不同 token、原始位差和 logprob 差分尾部，同时看 batch、cache、路由及发布版本。发现错 token、错 mask、错权重或坏 cache，先修系统，不用 TIS 把 bug 当作正常噪声压住。

再做异步训练对照：在未截断 IS 下比较 0 diff 开与关，在 TIS+SC 下也比较开与关。固定模型、任务、batch、学习率、采样语义等条件，多跑几个随机种子，对比实际滞后分布、ratio 和截断比例、KL 的方向与度量口径、奖励、留出集评测及达到同等效果所需的墙钟时间。对齐内核会改变吞吐，也可能因此改变实际滞后；所以分开做匹配实际滞后的对照和按各方案真实速度运行的对照，分别看训练效果与系统成本。

同版本对拍可以保留为正确性验收，不必把生产配置和验收配置绑在一起。生产是否启用 0 diff，要看相同任务上的学习效果和成本；只要使用跨版本样本，两条路径都需要正确记录行为 logprob 和权重版本。

## 附录：TIS+SC 的实现与延伸

### A. 用 Top-k logprob 近似中心

TIS 只要真实采到的 token 的 q；SC 的中心需要其他候选 token 上的 q。Marek 与 Ryabinin 的实现记录 sampler 的 Top-k token ID 和 logprob，再把 trainer 尾部按两端剩余概率质量缩放来近似 q；被采中 token 即使不在 Top-k 内，也单独保留其真实 q。设 H 是记录的候选集合，s 是 sampler 尾部质量除以 trainer 尾部质量，f 是权重函数，d 是按尾部模型折回词表头部求和时的系数，则中心可缩成头部求和：

$$
s=\frac{1-\sum_{v\in H}q_v}{1-\sum_{v\in H}p_v},
\qquad
d=s\,f(1/s),\qquad
\widehat m_w=\sum_{v\in H}\big(q_v f(p_v/q_v)-d p_v\big)g(v).
$$

这是对尾部建模后的中心，不是对真实完整 q 的普遍精确解；还需处理尾部质量为零等边界。RSC 的作者也报告了 Top-k 近似可能失效，并比较了用额外动作样本作 Monte Carlo 中心估计的方案。RSC §5.2 对此有进一步讨论。

### B. SeqSC：给整条回复一个权重之后

普通 SC 从一个固定前缀出发：如果权重只由当前 token 决定，知道候选 token 就知道它的权重，不必看下文。可是在 RL 后训练中，奖励经常要等整条回复或一次工具交互结束才知道。有些算法也给整条回复一个共享的修正权重。如果共用的是**奖励**，并不必然要用 SeqSC；真正改变中心化的是共用一个**由整条回复的概率比决定的权重**。

#### 先分清逐 token 截断和整条截断

拿同一条两 token 回复来看：第一步的概率比是 3，第二步是 0.5，上限是 2。**token TIS** 给两个位置的权重分别是 2、0.5；**Seq-TIS** 先把概率比相乘，再截断，两个位置共享 1.5。如果第一步不变、第二步的比值换成 1，那么 Seq-TIS 给第一步的权重也变成 2；但 token TIS 下第一步仍是 2。也就是说，序列权重会让后面的 token 改变前面 token 的更新幅度。

#### 同一个前缀，候选 token 的后续权重不同

还是看这条两 token 回复。第一步选了某个 token 后，第二步如果走到不同分支，给第一步的共享权重也可能不同。为了算第一步的中心，不能把**实际这条回复**的 1.5 乘到所有候选上：那相当于说，不管第一步换哪个词，后面都会拿到同样的权重。SeqSC 按候选分别算这个期望。

设 $h_t$ 是第 t 步历史，$q_t(v)$ 是该处的行为概率，$g_t(v)$ 是 trainer 的 score，$Y_t$ 是实际采到的 token，$w_t$ 是这一位置最终用的权重，T 是回复长度。 **序列级得分中心化（Sequence-Level Score Centering，SeqSC）** 要算的是：如果这一步先选 v，接着按行为策略生成完，当前 token 平均会分到多大的权重？这个平均就是 $W_t(v)$。中心要扣的是它与各候选 score 的乘积之和：

$$
W_t(v)=\mathbb E_q[w_t\mid h_t,Y_t=v],
\qquad
c_t=\sum_v q_t(v)W_t(v)g_t(v),
\qquad
\widehat G_{\rm SeqSC}=A\sum_{t=1}^{T}[w_tg_t(Y_t)-c_t].
$$

#### 不枚举后续：用前缀累计比值来算中心

下式中 $r_t(v)$ 是当前候选的概率比，u 遍历候选词表；指数 a 决定累计比例的尺度，a=1 对应原比例尺度。令初值 $M_0=1$，并把每步因子归一到在行为分布下的条件均值为 1。τ 是首次越过预设边界的位置；如果没越界，就累计到回复末尾。由于后续因子的条件均值是 1，按论文的规则停止后，可以从当前前缀写出候选的期望权重。

$$
f_t(v)=\frac{r_t(v)^a}{\sum_u q_t(u)r_t(u)^a},\qquad
M_t=M_{t-1}f_t(Y_t),\qquad
M_{\rm stop}=M_{\min(\tau,T)}.
$$

- **Stop-and-clip（越界后冻结权重）**：每个位置实际用停止值。对一个候选 token 来说，如果之前还没越界，它的条件期望权重就是前缀累计值乘这个候选的因子；如果之前已经停了，候选拿到的就是同一个冻结值。这不等于在回复末尾做一次 min(R,C)。论文的 Seq-TIS/TOPR 实现还限制单步跃升，并加回截去的条件均值，使每步因子仍平均为 1。

- **Stop-and-mask（越界后屏蔽后缀）**：从首次越界位置开始，实际样本的权重为 0。但在该位置，别的候选还可能不越界，所以该位置的中心可以不为 0。只有过了越界位置，样本项和中心才都为 0。

这里的扫描是在 loss 内对已生成轨迹进行，不是到阈值就让 rollout 停止生成。精确性是固定条件下消除期望漂移，不是恢复完整 on-policy 梯度；只记录 Top-k 时，实际算出的中心仍是近似。[SeqSC 论文 §3–4](https://arxiv.org/html/2612.02448v1#S4)。

### C. RSC：限制当前策略离行为策略有多远

RSC（Regularized Score Centering）保留 SC，可选搭配 TIS，再加入当前 trainer 相对于**行为策略**的逐前缀反向 KL。用最小化 loss 的记号，基础 loss 是 SC 或 TIS+SC，β 为正则强度，历史取自行为数据：

$$
\mathcal L_{\rm RSC}=\mathcal L_{\rm base}
+\beta\,\mathbb E_{h\sim q}\!\left[D_{\rm KL}\big(p(\cdot\mid h)\|q(\cdot\mid h)\big)\right],
\qquad
D_{\rm KL}(p\|q)=\sum_v p_v\log(p_v/q_v).
$$

它约束当前策略不要离生成这批数据的策略太远，不是对固定 SFT 参考模型的 KL，也不是同版本数值排查指标。如果实际采样做硬掩码，p、q 的支持集必须单独说明：p 在 q=0 的位置有质量时，这个反向 KL 不有限，直接拿原始概率和掩码后概率套式子会变义。[RSC §3](https://arxiv.org/html/2611.21791v1#S3)。


