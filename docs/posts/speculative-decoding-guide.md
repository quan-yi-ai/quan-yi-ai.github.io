---
title: 投机解码：从无损验证到 EAGLE、MTP 与并行草稿
description: 从 CPU 投机执行理解草稿和验证，比较学习型草稿器与无额外草稿器方案，再看接受长度、Draft 与 Verify 重叠和在线更新。
sidebar: false
aside: right
outline: [2, 2]
pageClass: asb-reading
editLink: false
lastUpdated: false
---

<div class="asb-story-header">
  <div class="asb-story-breadcrumb"><a href="./index.md">← 返回文章列表</a></div>
  <h1 id="speculative-decoding" tabindex="-1">投机解码：从无损验证到 EAGLE、MTP 与并行草稿</h1>
  <p class="asb-story-subtitle"><strong>加速自回归解码，为什么不一定改变目标模型的输出分布？</strong></p>
  <p class="asb-story-deck">用便宜的方法先猜几步，再由目标模型决定能提交多少。草稿质量、起草成本和等待时间共同决定是否加速。</p>
</div>

CPU 遇到尚未解析的条件分支时，可以先预测方向，沿预测路径提前执行指令。分支结果出来后，正确路径上的指令可以提交，错误路径上的工作作废。预测的价值在于把原本要等待的工作提前做。

LLM 有类似的等待。普通自回归解码要先确定当前 token，才能计算下一个 token 的分布。投机解码先猜一段候选，再让目标模型批量给各位置打分，从当前前缀开始逐个决定能提交到哪里。随机采样还需要特殊的接受与校正规则，以保持目标模型的输出分布。

<figure class="asb-figure asb-figure--cover">
  <button class="asb-zoom-trigger" type="button" aria-label="放大：CPU 分支投机与 LLM 投机解码流程对照"><img width="960" height="352" src="../public/diagrams/speculative-cpu-analogy.svg" alt="CPU 分支投机与 LLM 投机解码流程对照" loading="lazy" /></button>
  <figcaption>两者都先提议、再验证。CPU 依据实际分支结果提交指令，LLM 则按目标模型的解码规则提交 token。</figcaption>
</figure>

## 一、草稿与验证：加速的基本结构

设目标模型的下一个 token 分布为 $p(\cdot)$，草稿来源给出的候选分布为 $q(\cdot)$。Draft 先提出候选，Target 根据每个候选前缀计算相应位置的目标分布，验证规则再决定哪些 token 可以提交、何时需要校正。草稿可以来自小模型，也可以来自匹配历史文本等方法。下一节的证明以能取得实际提议分布的经典随机采样为例。

<figure class="asb-figure asb-figure--cover">
  <button class="asb-zoom-trigger" type="button" aria-label="放大投机解码 Draft Verify 流程"><img width="960" height="600" src="../public/diagrams/speculative-verify.svg" alt="轻量 Draft 提议 Token，目标模型并行验证并决定接受或拒绝" /></button>
  <figcaption>草稿 Token 是候选，不是直接交付给用户的输出；验证规则决定最终概率语义。</figcaption>
</figure>

<strong>接受/拒绝与校正采样规则决定无损性。</strong>更接近目标模型的草稿通常能延长连续接受的前缀，让每次目标模型调用提交更多 token。

## 二、无损性：为什么 Draft 分布不同也能保持目标分布？

以标准随机采样的一个候选 Token $x\sim q$ 为例，经典 Speculative Sampling 会以


$$

a(x)=\min\left(1,\frac{p(x)}{q(x)}\right)
$$

的概率接受候选。当拒绝时，从适当归一化的剩余概率质量中重新采样：


$$

r(x)\propto\max(p(x)-q(x),0)
$$

令 $\rho$ 为拒绝概率，$[u]_+=\max(u,0)$，则

$$

\rho=1-\sum_x\min(p(x),q(x))=\sum_x[p(x)-q(x)]_+.
$$

当 $\rho\gt0$ 时，校正分布为 $r(x)=[p(x)-q(x)]_+/\rho$。最终输出 $x$ 的概率因此为

$$

q(x)a(x)+\rho r(x)=\min(p(x),q(x))+[p(x)-q(x)]_+=p(x).
$$

若 $p=q$，拒绝概率为零，不会执行校正采样。候选只会从 $q(x)\gt0$ 的位置产生，因此接受率中的除法只需在这些位置计算。这个结论针对保持分布的验证算法；仅仅并行计算目标模型的分数，还不足以证明无损。


<figure class="asb-figure">
  <button class="asb-zoom-trigger" type="button" aria-label="放大：接受拒绝采样保持目标分布的手写推导"><img width="1536" height="2048" src="../public/images/figures/speculative-decoding-guide-01.jpg" alt="接受拒绝采样保持目标分布的手写推导" loading="lazy" /></button>
  <figcaption>单 Token 的接受质量为 min(p(t), q(t))，拒绝后的校正路径补回 max(0, p(t)−q(t))。</figcaption>
</figure>

多 token 验证沿候选前缀依次决定接受情况：首个拒绝位置输出校正 token，后续草稿作废；全部候选被接受时，可以再从目标分布产生一个额外 token。验证模型虽然同时计算了多个位置，但较后位置的分数以对应草稿前缀为条件，所以不能跳过中间拒绝的位置继续提交。

保持分布也不要求在相同随机种子下逐 token 输出同一序列，因为随机数的消费顺序可能变化。Greedy 对齐与随机采样的分布保持应分别验证。

这个结论有几个前提：目标与草稿分布使用兼容的 Token / Vocabulary 语义，验证时能取得相应的概率信息，并按照正确的剩余质量分布采样。不能将简单的 “Draft 与 Target Argmax 相同就接受，否则替换” 直接当作任意随机采样配置下的无损算法。

在 Greedy Decoding 情况下，可以用与目标模型 Greedy Token 的匹配来验证候选，但这属于不同于随机采样校正的执行语义。

## 三、接受率和起草成本怎样决定速度？

假设一次 Draft 提议 $\gamma$ 个 Token，每轮平均最终提交的 Token 数为 $A$，草稿成本为 $T_d$，目标验证成本为 $T_v$。可以用一个极简模型分析：


$$

\text{Effective Throughput}\approx\frac{A}{T_d+T_v+T_{\mathrm{overhead}}}
$$

公式的分子是每轮平均提交给输出的 token 数。它包含已接受的草稿，也包含拒绝后采到的替代 token，或草稿全部通过时额外生成的目标 token。按这里的标准链式流程，一轮最多提交草稿长度加一，提前终止时可能更少。

若单 token 普通解码耗时为 T_base，则每 token 平均耗时约为 (T_d+T_v+T_overhead)/A，加速比约为 A T_base/(T_d+T_v+T_overhead)。例如基线为 10 ms/token，一轮草稿、验证和管理共耗时 15 ms、提交 3 个 token，则约为 5 ms/token。这是成本模型示例。

<figure class="asb-figure asb-figure--cover">
  <button class="asb-zoom-trigger" type="button" aria-label="放大投机解码性能取舍图"><img width="960" height="620" src="../public/diagrams/speculative-tradeoff.svg" alt="Draft 长度、接受长度、目标验证成本与实际加速收益关系" loading="lazy" /></button>
  <figcaption>Draft 成本、接受长度与目标验证成本共同决定收益，不能只根据接受率比较方法。</figcaption>
</figure>

增加草稿器的容量可以提高它拟合目标分布的能力，但也可能增加每轮的计算、访存和显存占用；对逐 token 起草的模型，这个成本会在多个起草步上累积。训练目标、目标模型特征和服务请求分布也会影响草稿质量。

假设在同一部署条件下，小草稿器每轮起草 2 ms，验证与管理 8 ms，平均提交 2 个 token，成本是 5 ms/token。换大草稿器后，平均能提交 3 个 token，但起草增到 8 ms，总成本变为约 5.33 ms/token。**目标是降低每个最终提交 token 的耗时，接受率只是其中一个因素。**这组数字只说明成本关系。

草稿长度也有同样的取舍。越靠后的候选，要在前面的候选都通过后才有提交机会。加长草稿会增加起草和验证工作，是否值得取决于新增位置的通过概率以及当前 batch 的验证成本。

## 四、草稿来源怎么分？

可以按**是否使用额外学习得到的草稿器**分成两类。两类都要提出候选，所以常说的「无草稿」这里具体指「无额外草稿器」。是否独立加载一份模型，也是另一个问题：挂在目标模型上的预测头仍然是草稿器。

| 大类 | 方案 | 候选从哪里来 |
| --- | --- | --- |
| 有学习型草稿器 | 独立 Draft Model | 用一份较小的自回归模型逐 token 起草 |
| 有学习型草稿器 | Medusa、MTP | 用接在目标模型上的预测头或预测模块起草 |
| 有学习型草稿器 | EAGLE 系列 | 轻量网络利用目标模型特征提出后续候选 |
| 有学习型草稿器 | DFlash、DSpark | 一次主干前向提出一块候选，DSpark 再加入轻量位置依赖与验证预算控制 |
| 无额外草稿器 | N-gram、后缀匹配 | 从已有文本检索相似片段，取其后续 token |
| 无额外草稿器 | Draft & Verify、Lookahead | 复用目标模型的跳层路径或迭代计算来构造候选 |

第二条轴是**草稿位置怎样计算**。独立小模型和原始 EAGLE 可以逐步起草；DFlash 将多个候选位置放进一次草稿前向；DSpark 将并行主干和轻量顺序修正组合起来。按草稿来源分组后，再用这条轴解释为什么方法的起草成本不同。

### 无额外草稿器：文本复用与目标模型复用

N-gram 和后缀匹配从已有文本找候选。上下文里有重复代码、固定模板或复述任务时，命中机会更高。遇到新内容，能检索到的候选可能很短。

[Draft & Verify](https://arxiv.org/abs/2309.08168)用同一目标模型跳过部分层来起草，再用完整模型验证。[Lookahead](https://arxiv.org/abs/2402.02057)通过目标模型的 Jacobi 迭代构造和验证候选。两者都省掉了单独训练的草稿网络，但仍然要执行模型计算。

### Medusa：共享上下文，多头预测

Medusa 在共享隐藏状态上增加多个未来位置预测头。各头共享上下文，但预测较远位置时没有像自回归草稿那样显式消费刚采样的前一候选。例如上下文允许“of course”或“no problem”时，独立位置预测可能组合出不协调的续写。

候选按选定树形组织，而不必穷举全部笛卡尔积。Tree Attention 让每个节点只读取自己的祖先；验证后提交满足规则的连续前缀。Medusa 的 typical acceptance 属于另一种接受策略，生成质量相近与严格保持随机采样分布需要分别讨论。参见[Medusa 论文](https://arxiv.org/abs/2401.10774)。


<figure class="asb-figure">
  <button class="asb-zoom-trigger" type="button" aria-label="放大：Medusa 共享主干隐藏状态和多个预测头"><img width="748" height="616" src="../public/images/figures/speculative-decoding-guide-02.png" alt="Medusa 共享主干隐藏状态和多个预测头" loading="lazy" /></button>
  <figcaption>Medusa 多头预测与候选组合。来源：<a href="https://github.com/FasterDecoding/Medusa">Medusa 项目</a>。</figcaption>
</figure>

### MTP：把前一预测深度的表示接入下一深度

MTP 是多 token 预测这一类目标与结构的统称。以 [DeepSeek-V3](https://arxiv.org/html/2412.19437v2#S2.SS2)为例，主干位置 i 的表示预测 t_(i+1)，第 k 个额外模块组合上一深度表示和 t_(i+k) 的嵌入，预测 t_(i+k+1)：

$$

z_i^k=M_k[\mathrm{RMSNorm}(h_i^{k-1});\mathrm{RMSNorm}(\mathrm{Emb}(t_{i+k}))],
\qquad h^k=\mathrm{TRM}_k(z^k).
$$


<figure class="asb-figure">
  <button class="asb-zoom-trigger" type="button" aria-label="放大：DeepSeek-V3 MTP 模块的深度与 Token 索引"><img width="960" height="590" src="../public/diagrams/speculative-mtp-depth.svg" alt="DeepSeek-V3 MTP 模块的深度与 Token 索引" loading="lazy" /></button>
  <figcaption>固定位置 i，额外预测深度 k 将目标推进到 t_(i+k+1)。依据 <a href="https://arxiv.org/html/2412.19437v2#S2.SS2">DeepSeek-V3 §2.2</a>。</figcaption>
</figure>

嵌入与输出头和主模型共享。训练使用真实序列，起草时使用候选，因此可能存在分布偏移；影响大小要结合训练方法与实际接受长度衡量。较长草稿还受模块容量、顺序执行成本和验证预算制约，不存在通用的固定长度上限。

### EAGLE：带 token 条件的特征预测

原始 [EAGLE](https://arxiv.org/abs/2401.15077)通过轻量模块预测目标模型特征，并结合向前错开一步的 token 信息缓解特征预测的不确定性。描述输入层和 decoder 层时需要限定到具体版本；后续版本对特征选择、训练和候选构造有变化。

它的取舍是以轻量的顺序草稿计算换取更好的条件依赖。更长候选需要更多草稿工作，但延迟还受树形结构、批处理和硬件影响。


<figure class="asb-figure">
  <button class="asb-zoom-trigger" type="button" aria-label="放大：EAGLE 论文比较四种草稿生成机制"><img width="1624" height="734" src="../public/images/figures/speculative-decoding-guide-04.png" alt="EAGLE 论文比较四种草稿生成机制" loading="lazy" /></button>
  <figcaption>Speculative Sampling、Lookahead、Medusa 与原始 EAGLE 的机制对照。图中附带的 Lookahead 注释应结合前文的 Jacobi 迭代理解；它仍运行目标网络。来源：<a href="https://arxiv.org/html/2401.15077v3#S3">EAGLE 原论文</a>。</figcaption>
</figure>

以已确认前缀“I love”为例：目标模型已有末尾特征并采样出 cats，EAGLE 将 cats 的嵌入与上一位置特征对齐，预测 cats 所在位置的特征，再提出 eat。条件 Token 与特征错开一步，才能把实际采样分支的信息传给草稿器。

<figure class="asb-figure">
  <button class="asb-zoom-trigger" type="button" aria-label="放大：EAGLE 偏移 Token 与预测特征的对应关系"><img width="960" height="600" src="../public/diagrams/speculative-eagle-shift.svg" alt="EAGLE 偏移 Token 与预测特征的对应关系" loading="lazy" /></button>
  <figcaption>原始 EAGLE 的偏移条件与两步草稿示例；一条分支只展示索引关系，实际实现可生成树形候选。</figcaption>
</figure>

### DFlash / DSpark：并行主干与轻量位置依赖

[DFlash](https://docs.vllm.ai/projects/speculators/en/latest/user_guide/algorithms/dflash/)以目标隐藏状态和 mask 位置为条件，一次草稿前向预测候选块。草稿器内部允许非因果注意力，目标验证仍遵循自己的因果语义。mask 占位符不等于已经得到前一位置的真实候选值，块内位置相关性仍是重要问题。

[DSpark](https://docs.vllm.ai/projects/speculators/en/latest/user_guide/algorithms/dspark/)增加低秩 Markov 修正和接受概率预测头，将前一候选的身份加入后续位置，并为验证长度提供信号。神经网络主干并行起草，位置修正仍可能带有轻量顺序依赖。自适应验证预算也已有 [Sequoia](https://arxiv.org/abs/2402.12374)等先前工作；不同方法的价值应结合自身机制分析。


<figure class="asb-figure">
  <button class="asb-zoom-trigger" type="button" aria-label="放大：DSpark 并行块串行修正与前缀调度"><img width="1624" height="1172" src="../public/images/figures/speculative-decoding-guide-06.png" alt="DSpark 并行块串行修正与前缀调度" loading="lazy" /></button>
  <figcaption>并行块提供初始 Logits，轻量顺序修正建立位置依赖，调度器选择送入目标模型的候选前缀。来源：<a href="https://docs.vllm.ai/projects/speculators/en/latest/user_guide/algorithms/dspark/">DSpark / Speculators</a>。</figcaption>
</figure>

## 五、工程实现还必须处理哪些问题？

即使验证算法在数学上保持无损，生产实现仍可能因为执行细节出现问题。

<strong>KV Cache 按已确认前缀提交。</strong> 对普通因果 KV Cache，保留与最终前缀匹配的条目，回滚首个被拒绝的位置及其后缀。校正 token 的 KV 按最终确定的前缀继续计算。

<strong>Sampling 参数一致性。</strong> Temperature、Top-p、Top-k 等设置改变目标分布。如果 Draft 与 Verify 对最终目标分布的解释不一致，不能直接沿用最简单的无损证明。

<strong>Batch 与动态请求。</strong> 高吞吐服务中，多个请求可能处于不同的 Draft/Verify 步数，调度、内存预留与 Kernel Launch 需要按请求状态管理。

<strong>准确统计性能。</strong> 除 Draft Acceptance Rate，还应测量 Accepted Tokens per Target Forward、Draft Latency、Verification Latency、吞吐与尾延迟，以及显存峰值。

## 六、什么时候投机解码会失效或收益很小？

| 现象 | 可能原因 |
| --- | --- |
| 接受率很高但整体不快 | 草稿网络开销过高，或额外的调度/验证开销占主导 |
| Draft 长度增加却更慢 | 提议成本上升，后续位置拒绝率高 |
| 高 QPS 下收益下降 | Target Batch 已充分利用 GPU，验证不再足够便宜 |
| 输出与目标采样分布不符 | 校正采样或 Sampling 参数处理不正确 |
| 内存占用明显增加 | 多候选 KV、验证 Workspace 与图缓存开销 |

因此，投机解码并不属于“开启后总会加速”的通用开关。真正适用的场景要通过目标模型、硬件、请求长度、QPS 和 Sampling 设置的组合 Benchmark 决定。

## 七、发展方向：降低起草成本、重叠阶段与在线适配

### 并行起草与自适应验证

DFlash 将多位置预测放进一次草稿前向，减少的是 Draft 内部的串行计算。DSpark 在并行主干上增加轻量的顺序修正，同时根据前缀通过概率和服务负载决定送多少候选去验证。这条路线把两种成本分别处理：草稿侧减少前向次数，验证侧少算低收益候选。

### 重叠 Draft 和 Verify，减少等待空泡

经典单请求流程通常是 **Draft 完成候选块 → Target 验证 → 提交前缀 → 下一轮 Draft**。这里的串行依赖发生在两阶段之间：Target 需要候选才能打分，下一轮 Draft 又需要知道实际提交的前缀。Target 可以一次打分多个候选位置，多个请求也可被调度在不同阶段；单请求仍要等这一轮的结果。

<figure class="asb-figure asb-figure--cover">
  <button class="asb-zoom-trigger" type="button" aria-label="放大：传统串行 Draft Verify 与跨阶段重叠时序对比"><img width="960" height="484" src="../public/diagrams/speculative-draft-verify-overlap.svg" alt="传统串行 Draft Verify 与跨阶段重叠时序对比" loading="lazy" /></button>
  <figcaption>下图用乐观续起草说明阶段重叠。若已校验前缀与续起草所用前缀不同，后续草稿作废。时间块仅用于表示依赖。</figcaption>
</figure>

[PEARL](https://arxiv.org/abs/2408.11850)利用了两个可以提前执行的位置：

- **Pre-verify**：目标模型从已确认前缀先算出下一个 token 的分布，与草稿生成同时进行。首个候选一到就能验证，拒绝时可尽早结束这段起草。
- **Post-verify**：目标模型校验当前块时，草稿器暂按当前块全部通过的前缀继续起草。若前缀成立，后续候选可以接着验证。若出现拒绝，就作废受影响的草稿。PEARL 在续起草的路径上把末尾目标 logits 用于验证下一候选，省去经典流程在全接受时立即插入的额外 token。

[PipeSpec](https://arxiv.org/abs/2505.01572)把类似的思想扩展到多级流水。评估重叠收益要看阶段是否有可并行资源、状态协调成本，以及猜错前缀后浪费多少计算。空泡能缩短多少，取决于可重叠的工作量与实际通过情况。

### 在线更新草稿器，KV Cache 怎样交接？

[Online Speculative Decoding](https://proceedings.mlr.press/v235/liu24y.html)使用线上请求和目标模型反馈，通过知识蒸馏持续更新草稿模型，使它更适应实际请求分布。这给出了提高接受长度的另一种途径：保持草稿器的参数规模，通过适配提高预测质量。

推理服务接入权重更新时，要分别处理两种缓存变化：

| 事件 | 要重新处理哪些状态 |
| --- | --- |
| 目标模型拒绝候选 | 回滚不再属于已确认前缀的 Draft / Target 候选状态，保留匹配的前缀 |
| 草稿器切换权重版本 | 若更新影响生成 KV 的投影或上游隐藏状态，对应旧草稿 KV 不能直接当成新版本的 KV。通常从已确认前缀重算，或让在途请求继续用旧版本 |
| 只更新输出头 | 如果生成各层 KV 的路径都没变，之前的草稿 KV 仍可复用。新的候选分布按新头重新计算 |

如果只更新草稿器，目标模型的权重和实际前缀都没变，已确认的目标 KV 可以继续用。验证时还要使用**起草时实际的提议分布**，避免用新版本概率替换旧草稿生成时的概率。按请求固定草稿版本，或在轮次边界切换并重建受影响的草稿状态，都可以作为实现方案。权重同步与重建缓存的开销也应计入线上收益。

## 八、总结

先确定草稿从哪里来，再测每轮接受多少、起草与校验各花多久、两阶段能重叠多少。对线上服务，最终应在相同硬件与负载下比较每 token 时延、吞吐和显存开销。

## 参考资料

[Speculative Decoding 原始论文](https://arxiv.org/abs/2211.17192) · [vLLM Speculative Decoding](https://docs.vllm.ai/en/stable/features/speculative_decoding/) · [Speculators Algorithms](https://docs.vllm.ai/projects/speculators/en/latest/user_guide/algorithms/) · [DSpark](https://arxiv.org/abs/2607.05147) · [EAGLE](https://arxiv.org/abs/2401.15077)

[PEARL](https://arxiv.org/abs/2408.11850) · [PipeSpec](https://arxiv.org/abs/2505.01572) · [Online Speculative Decoding](https://proceedings.mlr.press/v235/liu24y.html) · [CPU 投机执行机制](https://cdrdv2-public.intel.com/758913/Hardware-Features-Behavior-Speculative-Execution-758913-0200-20260120.pdf)

各方法的采样语义由对应验证算法决定，性能则需在相同模型、硬件与负载下比较。
