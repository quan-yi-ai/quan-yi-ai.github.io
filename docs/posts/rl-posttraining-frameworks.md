---
title: 大模型 RL 后训练框架：算法数据流与系统架构
description: 对比 PPO 与 GRPO 的计算流程，从 Rollout、Reward、Logprob、Advantage、Loss 到权重同步理解 RL 后训练框架的系统职责。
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
  <h1 id="rl-posttraining-frameworks" tabindex="-1">大模型 RL 后训练框架：算法数据流与系统架构</h1>
  <p class="asb-story-subtitle"><strong>从 PPO / GRPO 的共性数据路径理解训推解耦与权重同步</strong></p>
</div>

同一道能自动判分的算术题，当前策略采了四条回答 A、B、C、D，得分是 1、0、1、0。Trainer 不只要知道谁答对，还要拿到回答的 token、模型实际生成的位置，以及采样时的策略信息。用这四条回答走完一次更新，就能看出 GRPO 和 PPO 共用什么数据，又在哪一步分开。

## 一、从一次后训练迭代出发

Rollout 先把四条回答交出来。验证器看题目和回答就能评分，Trainer 却不能只收四个分数：它得把奖励对应到原样本，保留同题的组 ID、采样策略版本和有效输出位置，才能找到该对哪些 token 算损失。

<strong>Prompt → Rollout（含行为版本、Logprobs 和 Mask）→ 奖励与优势估计 → 策略更新 → 发布权重 → 后续采样。</strong>

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure asb-figure--cover" style="--asb-figure-width: 700px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大 RL 后训练迭代数据链路"><img width="700" height="416" src="../public/diagrams/rl-posttraining-flow.svg" alt="RL 后训练中 Prompt、Rollout、Reward、Advantage、Update 数据路径" /></button></div>
  <figcaption><div align="center">无论采用何种具体策略优化算法，都需要明确各阶段输入输出与数据所有权。</div></figcaption>
</figure>
</div>

Rollout 侧的目标是生成轨迹；Trainer 侧的目标是根据选定的目标函数计算梯度。这两类工作负载的最优 Batch、显存使用和并行布局未必相同，因此会自然引出<strong>共置（Colocated）</strong>与<strong>分离（Disaggregated）</strong>两种部署方式。

## 二、PPO 与 GRPO：相同数据路径，不同估计方式

### PPO：Actor / Critic 的典型分工

PPO 在常见 Actor-Critic 实现中，利用价值函数估计和 GAE 得到 Advantage，并用裁剪替代目标（Clipped Surrogate Objective）限制概率比偏离旧策略时继续带来的优化收益；这不等于给参数更新幅度设硬上限。训练中可能需要 Actor、Critic、Reference Policy 和 Reward Model，但实际组件数量取决于具体实现与任务配方。

对一个采样轨迹，关键字段可包括：

<table align="center">
<thead>
<tr>
<th>字段</th>
<th>可能的生产者</th>
<th>主要用途</th>
</tr>
</thead>
<tbody>
<tr>
<td>Prompt / Response</td>
<td>Dataset / Rollout</td>
<td>标识生成轨迹</td>
</tr>
<tr>
<td>Old Logprob</td>
<td>Rollout 或训练侧重算</td>
<td>构造 PPO 中当前策略与旧策略的概率比</td>
</tr>
<tr>
<td>Reward</td>
<td>规则、奖励模型或环境</td>
<td>计算回报</td>
</tr>
<tr>
<td>Value</td>
<td>Critic</td>
<td>估计优势与价值损失</td>
</tr>
<tr>
<td>Advantage / Return</td>
<td>算法层</td>
<td>Advantage 用于策略损失；Return 可作为价值学习的目标</td>
</tr>
<tr>
<td>Loss Mask</td>
<td>数据处理 / 训练侧</td>
<td>排除无效或 Padding Token</td>
</tr>
</tbody>
</table>

例如 PPO 的重要性采样比例可以写作

$$
r_t(\theta)=\frac{\pi_\theta(a_t\mid s_t)}
{\pi_{\mathrm{old}}(a_t\mid s_t)}
$$

式中，$s_t$ 是采样前的状态，$a_t$ 是采到的动作；分子取当前策略给这个动作的概率。在标准 PPO 设定下，生成这批样本的旧策略也是分母所用的策略。例如同一个动作的概率从 0.20 变为 0.24，比值就是 1.2。

行为 logprob 是采样时实际选中的 token 的对数概率。训推分离时，Trainer 也可能用旧权重对同一序列重算 old logprob。即使权重版本相同，两列也可能因为后端或采样变换的口径而不同。分别保留时，要写清概率比用哪一列、是否另做 rollout correction。Reference logprob 来自参照策略，不能替代它们。

### GRPO：组内相对奖励替代 Critic 的价值基线

GRPO 针对相同 Prompt 采样多个 Response，并通过组内奖励分布构造相对优势。常见形式可以写为：

$$
A_i=\frac{R_i-\mathrm{mean}(R_1,\ldots,R_G)}
{\mathrm{std}(R_1,\ldots,R_G)+\epsilon}
$$

式中，$G$ 是同一 Prompt 的回答数，$R_i$ 是第 $i$ 条回答的奖励，$\epsilon$ 用于避免分母为零。

回到 A、B、C、D：四个奖励的均值是 0.5。A、C 比本组均值高，优势为正；B、D 比均值低，优势为负。同题的平均表现已经是基线，不必另训一个 Critic 来预测价值。上式只是常见归一化形式，标准差、Clip、KL、token 或 sequence 层的归一化要看训练配方。

对数据系统来说，可以改变这四条回答的存放顺序，但不能把 A、B 拿去和另一道题的回答一起算组内均值。

### PPO 与 GRPO 的系统差异

<table align="center">
<thead>
<tr>
<th>问题</th>
<th>典型 PPO</th>
<th>典型 GRPO</th>
</tr>
</thead>
<tbody>
<tr>
<td>Advantage 来源</td>
<td>Value / GAE</td>
<td>同 Prompt 多 Response 的相对 Reward</td>
</tr>
<tr>
<td>Critic</td>
<td>通常需要</td>
<td>典型设计不需要</td>
</tr>
<tr>
<td>Rollout 采样</td>
<td>轨迹与时间步</td>
<td>强调同 Prompt 的 Group</td>
</tr>
<tr>
<td>样本元数据</td>
<td>Old Policy、Value、Mask</td>
<td>Prompt Group、Reward、Mask、Logprobs</td>
</tr>
<tr>
<td>系统重点</td>
<td>Actor/Critic 协作</td>
<td>组完整性、变长序列与 Batch Packing</td>
</tr>
</tbody>
</table>

这只是常见配置对照，不代表每个框架的所有算法变体都严格遵循这一张表。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 700px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：PPO 与 GRPO 按同一逻辑步骤排列的流程对照"><img width="700" height="611" src="../public/images/figures/rl-posttraining-frameworks-01.png" alt="PPO 与 GRPO 按同一逻辑步骤排列的流程对照" loading="lazy" /></button></div>
  <figcaption><div align="center">蓝色表示共享系统职责，橙色表示典型算法差异；虚线体现可选 Reference 路径与不同循环。</div></figcaption>
</figure>
</div>

图中的“一条 Response / Prompt”只是 PPO 的一个采样配置示例，PPO 同样允许每个 Prompt 采多个 Response。若训练端重算旧策略概率，仍需明确所用权重版本和推理后端是否与生成时一致。Reward 可以来自规则或环境，不要求独立奖励模型；KL、Reference 与组内标准化也由具体配方决定。

<table align="center">
<thead>
<tr>
<th>流程步骤</th>
<th>典型 PPO</th>
<th>典型 GRPO</th>
</tr>
</thead>
<tbody>
<tr>
<td>Prompt 与采样</td>
<td>从任务分布采轨迹，可每 Prompt 多条</td>
<td>同 Prompt 采一组 Response</td>
</tr>
<tr>
<td>Reward</td>
<td>逐轨迹、逐 Token 或环境反馈</td>
<td>用组内奖励构造相对优势</td>
</tr>
<tr>
<td>Old Logprob</td>
<td>用于新旧概率比；必要时另存行为概率</td>
<td>同样区分采样侧与训练侧所用概率</td>
</tr>
<tr>
<td>Reference Logprob</td>
<td>使用相关 KL 项时需要</td>
<td>使用相关 KL 项时需要</td>
</tr>
<tr>
<td>Value / Advantage</td>
<td>Critic 估值与 GAE 等方法</td>
<td>典型设计以组内奖励替代 Critic</td>
</tr>
<tr>
<td>Loss / 更新对象</td>
<td>Actor + Critic</td>
<td>Actor</td>
</tr>
<tr>
<td>权重同步</td>
<td>按迭代与异步约束更新 Rollout</td>
<td>同样需要版本管理</td>
</tr>
</tbody>
</table>

## 三、为何要区分两个循环？

训练程序中常见两个逻辑循环。

<strong>外层数据循环</strong>：获取 Prompt、生成新轨迹、计算 Reward、完成训练并推进下一轮采样。是否每次必须立刻同步最新 Actor 权重取决于同步/异步策略。

<strong>内层更新循环</strong>：基于当前已经采集的 Experience，按 Mini-batch 和 Epoch 执行一次或多次参数更新。PPO 的多次 Epoch、重要性采样比例和允许的 Policy Drift 会约束这一层。

如果使用异步 Rollout，则可能在 Trainer 更新时继续生成轨迹，外层循环不再具有完全串行的同步边界。这时需要明确 <strong>Staleness、生成策略版本、参数刷新时机和旧数据回收</strong>。

## 四、共置与分离：什么时候适合？

<table align="center">
<thead>
<tr>
<th>维度</th>
<th>Colocated</th>
<th>Disaggregated</th>
</tr>
</thead>
<tbody>
<tr>
<td>资源使用</td>
<td>训练/推理可复用相同 GPU</td>
<td>可以按阶段独立配置 GPU</td>
</tr>
<tr>
<td>显存管理</td>
<td>常需切换模型状态、Offload/Onload</td>
<td>组件内存驻留可以更独立</td>
</tr>
<tr>
<td>模型布局</td>
<td>可能涉及训推 Resharding</td>
<td>需要跨资源的权重更新</td>
</tr>
<tr>
<td>数据路径</td>
<td>部分情况下本机可达</td>
<td>明确存在跨进程/跨节点传输</td>
</tr>
<tr>
<td>端到端效率</td>
<td>取决于切换与空闲开销</td>
<td>取决于资源利用率和传输同步</td>
</tr>
</tbody>
</table>

分离不是天然更高效；共置也不是“简单版的错误方案”。选择需要结合 Model Size、Rollout/Update 耗时比例、硬件拓扑和允许的异步程度。

## 五、常见开源框架的架构取舍

前一节区分了训练和生成用哪组设备。真正落进一个框架，还得知道一批数据如何依次生成、打分和更新，以及各环节怎样交接。先跟 verl 的一批样本走一遍，再用这些边界比较其他框架。

### 以 verl 为例：追踪一批样本 {#verl-batch-flow}

把四条回答放进 verl 的 HybridFlow 路径里看：Trainer 决定下一步，Worker 在各自的后端执行计算。Ray 帮忙放置资源和发远程调用，Hydra 组装配置；两者都不负责算优势。逻辑角色也不等于独立进程或独占一张卡。

1. **Rollout 生成 A 到 D。** 四条回答长度可能不同。为了组批补进去的 padding 不是模型采出的动作，不能计入响应损失。样本要留住有效位置和采样版本。
2. **评分并补齐训练字段。** 验证器得到 1、0、1、0。若配置还需要 Reference KL 或蒸馏，相应角色另给监督信号，不能把参考概率当作本次采样的行为概率。
3. **在完整组上算优势，再更新 Actor。** A、C 和 B、D 分别高于或低于组均值。Trainer 将这些结果与各自的有效响应位置对齐，Actor Worker 才算损失和梯度。何时把新权重交给下一轮 Rollout，要看同步还是异步调度。

所以「训推共卡还是分卡」回答的是**用哪组 GPU**；「同步还是异步」回答的是**生成与更新之间何时等待、怎样管理策略版本**。例如分卡后仍然可以等一整批样本生成完再训练。Ray 的角色放置与数据传输见 [Ray 分布式执行](./ray-distributed-framework.md)。

### WorkerGroup 怎样把一批数据送到正确的 rank？

把 A 到 D 和另一道题的四条回答放到同一训练 batch。下面只演示分发：假设两组优势已经各自算好，有两个 DP 副本，每个副本包含两个 TP rank。**Dispatch** 先按 DP 把样本分成两份，各副本处理 4 条；副本内部再按所用后端和注册协议提供对应输入。不能因为总共 4 个 rank，就给每个 rank 任意分 2 条。**Execute** 决定哪些 rank 真正调用方法，需要一起进 collective 的 rank 都要参与。**Collect** 按协议收回并拼接各 DP 副本的结果，不把同一副本内重复的输出再拼一次。

这三步处理的是**样本批次**，不是训推之间的**模型权重重分片**。有些旧版本会把共置的角色封装在同一个远程 Worker 对象里，并用装饰器声明分发与收集方式；具体类名和批次载体应以所读版本为准。[verl Single Controller](https://verl.readthedocs.io/en/latest/single_controller.html)

跟完这个批次，再比较开源实现就有了可查的边界。<a href="https://github.com/verl-project/verl">verl</a>、<a href="https://github.com/inclusionAI/AReaL">AReaL</a>、<a href="https://github.com/THUDM/slime">slime</a>、<a href="https://github.com/RLinf/RLinf">RLinf</a> 都处理生成、训练与编排，Relax 与 UniRL 也覆盖不同的后训练场景。与其按框架名排高低，不如拿实际任务核对五个问题：

1. <strong>算法层</strong>：支持哪些 Advantage / Policy Loss，能否扩展 Agentic 或环境反馈？
2. <strong>训练层</strong>：采用 FSDP、Megatron 或其他后端？Checkpoint、TP/PP/EP 如何表达？
3. <strong>生成层</strong>：支持哪些推理后端？Token Generation / Tool Loop 与 Training 如何交接？
4. <strong>执行层</strong>：通过哪些调度机制管理资源、异步队列与 Backpressure？
5. <strong>一致性层</strong>：权重怎样同步、策略版本怎样标记、训推计算的 Logprob 是否可比？

由于这些项目持续演进，不能从一次旧版本阅读推断某框架“永远只支持某后端”或“总是最完整”。实际选型需要检查对应 Release、配置与已合并的源码。

## 六、在线、离线与 Agentic RL 的边界

<strong>Online RL</strong> 通常在训练过程中持续产生与当前或近期策略有关的数据；<strong>Offline RL</strong> 则从已收集的数据中学习，通常不会为每次更新实时执行新的 Policy Rollout。二者的采样分布与策略评估问题不同。

离线 DPO 接收事先收集的优劣回答对，用参考策略构造偏好目标。PPO 和 GRPO 的在线路径则先让策略生成新样本，再根据奖励构造更新信号。

Agentic RL 描述的是策略怎样与环境交互，与在线或离线是不同维度。以在线多轮采样为例，工具调用、环境状态和可变轮数会带来更明显的长尾。数据系统不能只传一个最终回答，还要保留轨迹与状态边界，供损失计算和采样策略使用。

### PPO、GRPO 与离线 DPO 的流程对照

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 760px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：在线 PPO GRPO 与离线 DPO 的训练流程对照"><img width="760" height="514" src="../public/images/figures/rl-posttraining-frameworks-03.png" alt="在线 PPO GRPO 与离线 DPO 的训练流程对照" loading="lazy" /></button></div>
  <figcaption><div align="center">典型在线 RL 会生成新轨迹；离线 DPO 使用已有偏好对，在给定参考策略下优化偏好目标。</div></figcaption>
</figure>
</div>

图中 DPO 的“不生成”指训练更新不调用在线 Rollout，偏好数据仍需要在此前收集。Reference Logprob 可以预计算，部分变体也采用不同参考构造；它与 PPO 的行为策略 Old Logprob 承担不同角色。

### 先区分在线采样与更新目标

用策略生成答案、筛出通过规则的轨迹，再把它们当目标序列做交叉熵，是 **rejection sampling 后接 SFT**。数据由模型生成，不会自动把 SFT 变成 RL；RL 用奖励或优势调节动作概率，也不要求奖励本身一定有负值。

Online 和 on-policy 不是同一条轴。Online 问训练期间是否继续采集交互；on-policy 问所用样本是否来自正在估计和更新的策略。异步训练可以是在线的，同时消费旧权重产生的轨迹。典型 PPO 用固定旧策略采一批，再对这批数据做有限轮更新；这不意味着存在「只有第一个 mini-batch 才算 on-policy」的通用分界。[verl Rollout Correction](https://verl.readthedocs.io/en/latest/algo/rollout_corr.html)

### 用两个问题区分 on-policy 蒸馏与 RL

第一问是**轨迹由谁生成**。OPD 的关键是让学生先走自己的轨迹，而不是拿教师预先生成的答案直接学习。第二问是**训练信号从哪里来**。RL 可以只在回合结束给分，也可以用步骤级奖励。On-policy distillation（OPD）则让学生先生成，再让教师在学生实际走过的前缀上提供 token 级监督。教师不必在参数量上比学生大，监督的形式也不必是完整 logits。

这两问彼此独立。固定答案做监督学习，不等于在用教师的概率分布做蒸馏；有 token 级信号，也不等于一定在做 OPD。

### 扩展到扩散模型：保留数据主干，改变优化目标

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 820px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：FlowGRPO Flow-DPO DiffusionNFT 与 Diffusion-DPO 流程对照"><img width="820" height="462" src="../public/images/figures/rl-posttraining-frameworks-04.png" alt="FlowGRPO Flow-DPO DiffusionNFT 与 Diffusion-DPO 流程对照" loading="lazy" /></button></div>
  <figcaption><div align="center">扩散模型后训练的概念对照：在线采样、奖励、比值或重构目标与离线偏好优化。图中名称 Flow-DPO 指该图的在线方法，不能与离线 Diffusion-DPO 混同。</div></figcaption>
</figure>
</div>

前面用离散 token 解释了概率比和训练信号。换成图像或视频后，一条生成轨迹的每一步会更新连续状态，不能再直接套用 token 的概率比。对扩散模型，一条轨迹可以由逐步去噪得到；对 Flow 模型，则可沿学习到的速度场逐步积分。使用策略比值的方法需要明确随机采样过程及其转移概率；采用 ratio-free 重构目标的方法则改变损失与旧模型/EMA 的用途。离线偏好优化消费已收集的优劣样本对，不执行同样的在线奖励采集循环。

这些方法可以复用 Prompt 分发、样本交付和参数更新的系统能力，但训练端的时间步抽样、噪声构造、Logprob 或重构损失不同。图中的固定归一化、KL 和 Loss 写法是特定配方的概念表示，算法与具体定义参见 [Flow-GRPO](https://arxiv.org/abs/2505.05470)、[DiffusionNFT](https://arxiv.org/abs/2509.16117) 与 [Diffusion-DPO](https://arxiv.org/abs/2311.12908)。

## 七、总结：先画数据流，再选择训练框架

判断一个 RL 框架是否适合目标任务，应该首先明确<strong>轨迹字段、Policy Version、数据就绪条件和训练/推理资源布局</strong>，再检查算法和执行后端的扩展能力。

同一个 GRPO 公式可以运行于不同的架构中，但不同架构会引入完全不同的工程代价：Batch 等待、模型状态切换、权重传输、数据复制与异步样本陈旧度。这些代价决定了 RL Infra 的真实优化空间。

## 参考资料

[PPO 论文](https://arxiv.org/abs/1707.06347) · [DeepSeekMath / GRPO](https://arxiv.org/abs/2402.03300) · [verl](https://github.com/verl-project/verl) · [AReaL](https://github.com/inclusionAI/AReaL) · [slime](https://github.com/THUDM/slime) · [RLinf](https://github.com/RLinf/RLinf)

- [verl HybridFlow 编程指南](https://verl.readthedocs.io/en/latest/hybrid_flow.html) · [verl 主训练循环](https://github.com/verl-project/verl/blob/main/verl/trainer/ppo/ray_trainer.py)

文中比较的是典型算法与架构机制，不代表对最新项目功能的穷尽性排名或任何一组硬件上的 Benchmark。
