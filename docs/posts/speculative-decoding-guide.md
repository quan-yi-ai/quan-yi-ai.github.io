---
title: 投机解码如何加速 LLM 生成？
description: 解释投机解码怎样批量验证候选 token、保持目标分布，以及草稿器的分类、阶段重叠和在线更新。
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
  <h1 id="speculative-decoding" tabindex="-1">投机解码如何加速 LLM 生成？</h1>
</div>

LLM 每生成一个 token，都要等上一步的结果。如果先猜出接下来几个 token，能不能一次检查多个位置，少跑几次目标模型？

这个思路可以类比 CPU 的分支预测：先沿预测的方向执行，等真实结果出来，再决定哪些工作能提交。换到 LLM，**猜的是接下来几个 token，负责检查的是目标模型**。这就是投机解码（Speculative Decoding）：先提出候选（Draft），再由目标模型批量验证（Verify），最后只提交通过验证的连续前缀，并在需要时校正。

## 一、一次目标模型前向，怎样验证多个 token？

假设当前已确认的前缀是 $P$，草稿提出 A、B、C。有了草稿，目标模型就能在一次带因果 mask 的前向中算出验证这三个位置所需的分布。验证 A 时只看 $P$，验证 B 时看 $P+\mathrm{A}$，验证 C 时看 $P+\mathrm{AB}$。

**分数可以一起算，提交必须从左到右。** 如果 A 通过、B 被拒绝，就提交 A，然后在 B 的位置生成校正 token。验证 C 用的是包含 B 的前缀，前缀已经改变，所以 C 和它之后的草稿一起作废。若 A、B、C 全部通过，标准流程还可以从目标模型在 $P+\mathrm{ABC}$ 下得到的分布再抽一个 token。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure asb-figure--cover" style="--asb-figure-width: 680px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大投机解码 Draft Verify 流程"><img width="680" height="425" src="../public/diagrams/speculative-verify.svg" alt="轻量 Draft 提议 Token，目标模型并行验证并决定接受或拒绝" /></button></div>
  <figcaption><div align="center">目标模型批量计算候选位置的分数，验证仍按顺序决定可以提交的前缀。</div></figcaption>
</figure>
</div>

加速来自减少目标模型的串行前向次数。尤其在小 batch 下，如果一次验证几个候选的成本低于逐个运行目标模型，而且能接受足够长的前缀，这笔额外的起草开销就有机会省回来。下一节先回答：**草稿可以来自另一个分布，提交的结果还能和目标模型一致吗？**

## 二、为什么换了草稿，输出分布还能保持一致？

如果目标策略是贪心解码，就逐个比较候选和目标模型在当前前缀下的 argmax。一旦不一致，提交目标模型选出的 token，并丢掉后续草稿。

随机采样时，验证要回答的是概率问题。对**同一个已确认前缀**，设目标模型的下一 token 分布为 $p$，草稿的提议分布为 $q$。经典 Speculative Sampling 先从 $q$ 抽一个候选 $x$，再以如下概率接受：

$$
a(x)=\min\left(1,\frac{p(x)}{q(x)}\right),\qquad q(x)>0.
$$

草稿提出 $x$ 的概率是 $q(x)$，乘上接受概率，就留下 $\min(p(x),q(x))$ 的概率质量。若 $q$ 给某个 token 的概率太小，接受路径就补不满它在 $p$ 中应有的份额。**拒绝后的校正抽样，专门把这些没填满的份额补回来。**

记 $[u]_+=\max(u,0)$，总拒绝概率为 $\rho$。仅在 $\rho>0$ 时需要构造校正分布 $r$：

$$
\rho=1-\sum_x\min(p(x),q(x))=\sum_x[p(x)-q(x)]_+,
\qquad r(x)=\frac{[p(x)-q(x)]_+}{\rho}.
$$

当 $\rho>0$ 时，最终输出 $x$ 的总概率为

$$
q(x)a(x)+\rho r(x)=\min(p(x),q(x))+[p(x)-q(x)]_+=p(x).
$$

当 $q(x)=0$ 时，接受路径对这个 $x$ 的贡献为零，公式中的 $p(x)/q(x)$ 无需计算。若 $p=q$，所有候选都通过，无需校正。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 400px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：接受拒绝采样保持目标分布的手写推导"><img width="400" height="533" src="../public/images/figures/speculative-decoding-guide-01.jpg" alt="接受拒绝采样保持目标分布的手写推导" loading="lazy" /></button></div>
  <figcaption><div align="center">单 Token 的接受质量为 min(p(t), q(t))，拒绝后的校正路径补回 max(0, p(t)−q(t))。</div></figcaption>
</figure>
</div>

把这条规则用于每一步，就得到与目标模型相同的条件分布。实现需要拿到草稿**实际使用**的 $q$，并让 $p$ 与所配置的目标采样策略一致。即使分布一致，同一个 seed 下的文本仍可能不同，因为随机数的使用顺序可以变化。

## 三、草稿更准，为什么还可能更慢？

**为什么一次验证多个位置，可能比逐个跑便宜？** 低 batch 的普通 Decode 中，目标模型的线性层每一步要读权重，却只处理少量新位置。验证时，候选位置的输入已经摆好，同一轮的矩阵乘法能让更多位置复用权重。这样，每读取一字节数据可能完成更多计算，也就是提高了计算访存比。小模型起草也可能因为每步读取的权重更少而比较便宜；但 Draft 并没有免掉访存，一些草稿器仍要串行生成候选。

这里要区分**算过的候选**和**真正提交的 token**。批量验证多算了位置，可能还要读更多 KV、做更多注意力计算；被拒绝的位置不产生可用输出。所以下面的比较以每个提交 token 的成本为准。高并发下如果普通 Decode 已经把 GPU 用得很满，或者草稿通过率偏低，验证的额外工作也可能拖低总吞吐。

对串行执行的一轮，记 $A$ 为平均提交的 token 数， $T_d$ 和 $T_v$ 分别为起草和验证耗时， $T_{\mathrm{overhead}}$ 为本轮的管理开销。平均每个提交 token 的耗时约为

$$
\frac{T_d+T_v+T_{\mathrm{overhead}}}{A}.
$$

$A$ 包括接受的草稿 token，以及本轮实际输出的校正 token 或全接受时额外采出的目标 token。比较一大一小两个草稿器，假设两者每轮的验证与管理开销合计均为 8 ms：

<table align="center">
<thead>
<tr>
<th>草稿器</th>
<th align="right">起草耗时</th>
<th align="right">平均提交 token 数</th>
<th align="right">每个提交 token 的耗时</th>
</tr>
</thead>
<tbody>
<tr>
<td>小草稿器</td>
<td align="right">2 ms</td>
<td align="right">2</td>
<td align="right">5.00 ms</td>
</tr>
<tr>
<td>大草稿器</td>
<td align="right">8 ms</td>
<td align="right">3</td>
<td align="right">5.33 ms</td>
</tr>
</tbody>
</table>

大草稿器每轮多交付一个 token，耗时却涨得更多。**草稿器规模和长度都要按提交成本来选。** 参数更多可能提高预测质量，也会增加计算与访存。加长草稿同样会增加工作量，越靠后的候选越依赖之前的位置全部通过。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure asb-figure--cover" style="--asb-figure-width: 700px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大投机解码性能取舍图"><img width="700" height="452" src="../public/diagrams/speculative-tradeoff.svg" alt="Draft 长度、接受长度、目标验证成本与实际加速收益关系" loading="lazy" /></button></div>
  <figcaption><div align="center">Draft 成本、接受长度与目标验证成本共同决定收益，不能只根据接受率比较方法。</div></figcaption>
</figure>
</div>

草稿器的设计就在改变这个比值：从哪里拿候选、一次能提出多少，以及为这些候选要付多少起草成本。

## 四、草稿来源怎么分？

按**候选是否来自专门学习的草稿器**，可以分成两类。一类使用独立小模型或附加在目标模型上的预测模块。另一类直接复用文本或目标模型已有的计算路径。两类都要提出候选，所以下面用「无额外草稿器」指代后一类。

<table align="center">
<thead>
<tr>
<th>大类</th>
<th>方案</th>
<th>候选从哪里来</th>
</tr>
</thead>
<tbody>
<tr>
<td>有学习型草稿器</td>
<td>独立 Draft Model</td>
<td>用一份较小的自回归模型逐 token 起草</td>
</tr>
<tr>
<td>有学习型草稿器</td>
<td>Medusa、MTP</td>
<td>用接在目标模型上的预测头或预测模块起草</td>
</tr>
<tr>
<td>有学习型草稿器</td>
<td>EAGLE 系列</td>
<td>轻量网络利用目标模型特征提出后续候选</td>
</tr>
<tr>
<td>有学习型草稿器</td>
<td>DFlash、DSpark</td>
<td>一次主干前向提出一块候选，DSpark 再加入轻量位置依赖与验证预算控制</td>
</tr>
<tr>
<td>无额外草稿器</td>
<td>N-gram、后缀匹配</td>
<td>从已有文本检索相似片段，取其后续 token</td>
</tr>
<tr>
<td>无额外草稿器</td>
<td>

Draft & Verify、Lookahead

</td>
<td>复用目标模型的跳层路径或迭代计算来构造候选</td>
</tr>
</tbody>
</table>

按来源分组之后，还可以问**草稿是逐步生成，还是一次提出多个位置**。这个区别决定了起草要等几次前向。下面先看不需要额外草稿器的两种做法，再看学习型草稿器怎样处理位置之间的依赖。

### 无额外草稿器：文本复用与目标模型复用

N-gram 和后缀匹配从已有文本找候选。上下文里有重复代码、固定模板或复述任务时，命中机会更高。遇到新内容，能检索到的候选可能很短。

[Draft & Verify](https://arxiv.org/abs/2309.08168)用同一目标模型跳过部分层来起草，再用完整模型验证。[Lookahead](https://arxiv.org/abs/2402.02057)通过目标模型的 Jacobi 迭代构造和验证候选。两者都省掉了单独训练的草稿网络，但仍然要执行模型计算。

### Medusa：共享上下文，多头预测

Medusa 在共享隐藏状态上增加多个未来位置预测头。各头共享上下文，但预测较远位置时没有像自回归草稿那样显式消费刚采样的前一候选。例如上下文允许“of course”或“no problem”时，独立位置预测可能组合出不协调的续写。

候选会组织成一棵经过筛选的树。验证时，Tree Attention 让每个节点只读取自己的祖先，避免混用不同分支的上文。Medusa 的 typical acceptance 有自己的接受策略，不能直接套用第二节的分布保持证明。[Medusa 论文](https://arxiv.org/abs/2401.10774)

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 590px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：Medusa 共享主干隐藏状态和多个预测头"><img width="590" height="486" src="../public/images/figures/speculative-decoding-guide-02.png" alt="Medusa 共享主干隐藏状态和多个预测头" loading="lazy" /></button></div>
  <figcaption><div align="center">Medusa 多头预测与候选组合。来源：<a href="https://github.com/FasterDecoding/Medusa">Medusa 项目</a>。</div></figcaption>
</figure>
</div>

### MTP：把前一预测深度的表示接入下一深度

Medusa 的多个头共享同一个上下文。DeepSeek-V3 的 MTP 则把预测模块依次接起来。主干在位置 $i$ 预测 $t_{i+1}$，第 $k$ 个模块再将上一预测深度的表示与 $t_{i+k}$ 的嵌入合在一起，预测 $t_{i+k+1}$。[DeepSeek-V3 §2.2](https://arxiv.org/html/2412.19437v2#S2.SS2)

$$
z_i^k=M_k[\mathrm{RMSNorm}(h_i^{k-1});\mathrm{RMSNorm}(\mathrm{Emb}(t_{i+k}))],
\qquad h^k=\mathrm{TRM}_k(z^k).
$$

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 710px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：DeepSeek-V3 MTP 模块的深度与 Token 索引"><img width="710" height="436" src="../public/diagrams/speculative-mtp-depth.svg" alt="DeepSeek-V3 MTP 模块的深度与 Token 索引" loading="lazy" /></button></div>
  <figcaption><div align="center">固定位置 i，额外预测深度 k 将目标推进到 t_(i+k+1)。依据 <a href="https://arxiv.org/html/2412.19437v2#S2.SS2">DeepSeek-V3 §2.2</a>。</div></figcaption>
</figure>
</div>

MTP 模块与主模型共享嵌入和输出头。训练时接入的是真实 token，起草时接入的是候选 token。草稿越长，越多位置会依赖先前的预测，接受长度和额外计算需要一起测量。

### EAGLE：带 token 条件的特征预测

原始 EAGLE 的轻量模块在目标模型的特征空间里往前预测。只知道上一位置的特征时，下一个 token 仍可能走向不同分支。EAGLE 把已经选中的 token 也传给草稿器，让预测沿实际选中的分支继续。[EAGLE 论文](https://arxiv.org/abs/2401.15077)

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 800px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：EAGLE 论文比较四种草稿生成机制"><img width="800" height="362" src="../public/images/figures/speculative-decoding-guide-04.png" alt="EAGLE 论文比较四种草稿生成机制" loading="lazy" /></button></div>
  <figcaption><div align="center">Speculative Sampling、Lookahead、Medusa 与原始 EAGLE 的机制对照。图中附带的 Lookahead 注释应结合前文的 Jacobi 迭代理解；它仍运行目标网络。来源：<a href="https://arxiv.org/html/2401.15077v3#S3">EAGLE 原论文</a>。</div></figcaption>
</figure>
</div>

例如已确认前缀是「I love」，目标模型下一步采样出 cats。草稿器拿到 love 对应的特征和已经选中的 cats，预测 cats 对应的特征，再提出后续候选 eat。这样，草稿器即使没有目标模型算出的 cats 特征，也知道续写应当沿 cats 这条分支走。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 700px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：EAGLE 偏移 Token 与预测特征的对应关系"><img width="700" height="438" src="../public/diagrams/speculative-eagle-shift.svg" alt="EAGLE 偏移 Token 与预测特征的对应关系" loading="lazy" /></button></div>
  <figcaption><div align="center">原始 EAGLE 的偏移条件与两步草稿示例；一条分支只展示索引关系，实际实现可生成树形候选。</div></figcaption>
</figure>
</div>

### DFlash / DSpark：并行主干与轻量位置依赖

顺序起草每多猜一个位置，通常要多走一步。DFlash 把多个待预测位置放进同一次草稿前向，依靠目标模型特征一次产出一个候选块。起草快了，但某个位置得分时，前一个位置具体会选出哪个 token 还没确定，块内衔接可能变差。[DFlash](https://docs.vllm.ai/projects/speculators/en/latest/user_guide/algorithms/dflash/)

DSpark 保留并行草稿主干，再用较轻的低秩 Markov 模块按前一个候选修正后一个位置。它还预测候选被接受的概率，让调度器决定要验证多长的前缀。[DSpark](https://docs.vllm.ai/projects/speculators/en/latest/user_guide/algorithms/dspark/)

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 760px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：DSpark 并行块串行修正与前缀调度"><img width="760" height="548" src="../public/images/figures/speculative-decoding-guide-06.png" alt="DSpark 并行块串行修正与前缀调度" loading="lazy" /></button></div>
  <figcaption><div align="center">并行块提供初始 Logits，轻量顺序修正建立位置依赖，调度器选择送入目标模型的候选前缀。来源：<a href="https://docs.vllm.ai/projects/speculators/en/latest/user_guide/algorithms/dspark/">DSpark / Speculators</a>。</div></figcaption>
</figure>
</div>

## 五、上线时怎么验证正确性和收益？

先确认结果语义，再比较性能。对贪心，逐 token 对照目标模型的输出。对随机采样，检查验证实际使用的目标分布与草稿分布，并对照普通解码的输出分布。前缀被改写时，Draft 和 Target 都要回滚受影响的候选 KV，只保留最终序列仍能使用的部分。

比较性能时，固定目标模型、硬件、解码参数和负载，先看每次目标前向平均提交多少 token，再拆起草耗时、验证耗时、吞吐、尾延迟和显存峰值：

<table align="center">
<thead>
<tr>
<th>观察结果</th>
<th>优先检查</th>
</tr>
</thead>
<tbody>
<tr>
<td>接受率高，生成仍慢</td>
<td>草稿网络或调度开销是否过高</td>
</tr>
<tr>
<td>草稿变长，收益下降</td>
<td>后段候选能否通过，以及验证是否算了太多最终会丢弃的位置</td>
</tr>
<tr>
<td>QPS 升高，收益下降</td>
<td>普通解码是否已充分利用 GPU，以及验证候选是否挤占了 batch 容量</td>
</tr>
<tr>
<td>显存增加明显</td>
<td>草稿缓存、候选 KV、验证工作区和 CUDA Graph 缓冲区</td>
</tr>
</tbody>
</table>

如果接受长度已经够用，继续加大草稿器未必划算。可以优先减少低收益验证，或者让起草和校验少等一会儿。

## 六、发展方向：少做无用验证、重叠执行与在线适配

### 按通过概率选择验证长度

并行草稿器可以很快提出一大块候选，但候选越多，验证可能浪费的工作也越多。Sequoia 已探索按硬件条件分配验证预算。DSpark 进一步根据候选前缀的预计通过概率和引擎负载调节验证长度，避免把相同预算分给难度不同的请求。[Sequoia](https://arxiv.org/abs/2402.12374) · [DSpark](https://arxiv.org/abs/2607.05147)

### 重叠 Draft 和 Verify，减少等待空泡

对单条请求，传统流程是 **起草候选块 → 验证并提交 → 下一轮起草**。目标模型要等当前候选，下一轮起草又要等已确认的前缀。DFlash 缩短的是起草阶段本身，下面的做法减少的是两个阶段之间的等待。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure asb-figure--cover" style="--asb-figure-width: 780px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：传统串行 Draft Verify 与跨阶段重叠时序对比"><img width="780" height="393" src="../public/diagrams/speculative-draft-verify-overlap.svg" alt="传统串行 Draft Verify 与跨阶段重叠时序对比" loading="lazy" /></button></div>
  <figcaption><div align="center">目标验证当前草稿时，草稿器按候选前缀继续生成。只有该前缀通过验证，后续草稿才可复用。</div></figcaption>
</figure>
</div>

[PEARL](https://arxiv.org/abs/2408.11850)利用了两个可以提前执行的位置：

- **Pre-verify**：目标模型从已确认前缀先算出下一个 token 的分布，与草稿生成同时进行。首个候选一到就能验证，拒绝时可尽早结束这段起草。
- **Post-verify**：目标模型校验当前块时，草稿器暂按当前块全部通过的前缀继续起草。若前缀成立，后续候选可以接着验证。若出现拒绝，就作废受影响的草稿。PEARL 在续起草的路径上把末尾目标 logits 用于验证下一候选，省去经典流程在全接受时立即插入的额外 token。

[PipeSpec](https://arxiv.org/abs/2505.01572)把类似的思想扩展到多级流水。评估重叠收益要看阶段是否有可并行资源、状态协调成本，以及猜错前缀后浪费多少计算。空泡能缩短多少，取决于可重叠的工作量与实际通过情况。

### 在线更新草稿器，KV Cache 怎样交接？

[Online Speculative Decoding](https://proceedings.mlr.press/v235/liu24y.html)使用线上请求和目标模型反馈，通过知识蒸馏持续更新草稿模型，使它更适应实际请求分布。这给出了提高接受长度的另一种途径：保持草稿器的参数规模，通过适配提高预测质量。

权重切换和候选被拒绝都会影响 KV Cache。各自影响的状态如下。

<table align="center">
<thead>
<tr>
<th>事件</th>
<th>要重新处理哪些状态</th>
</tr>
</thead>
<tbody>
<tr>
<td>目标模型拒绝候选</td>
<td>回滚不再属于已确认前缀的 Draft / Target 候选状态，保留匹配的前缀</td>
</tr>
<tr>
<td>草稿器切换权重版本</td>
<td>若更新影响生成 KV 的投影或上游隐藏状态，对应旧草稿 KV 不能直接当成新版本的 KV。通常从已确认前缀重算，或让在途请求继续用旧版本</td>
</tr>
<tr>
<td>只更新输出头</td>
<td>如果生成各层 KV 的路径都没变，之前的草稿 KV 仍可复用。新的候选分布按新头重新计算</td>
</tr>
</tbody>
</table>

只更新草稿器时，目标模型权重和已确认前缀仍相同，目标 KV 可以继续复用。尚未验证的候选仍要使用它**被提出时的实际分布**。工程上可以为在途请求固定版本，也可以在一轮结束后切换版本，再重建受影响的缓存。评估在线更新时，把权重同步与缓存重建的耗时一起算进去。

## 七、总结

回到开头的问题：投机解码把原先逐 token 运行的多次目标前向，换成一次批量验证。能否加速，取决于多提交的 token 所省下的时间，能不能抵消额外的起草、验证和等待成本。对线上服务，用相同负载下的生成时延、吞吐和显存开销判断收益。

## 参考资料

[Speculative Decoding 原始论文](https://proceedings.mlr.press/v202/leviathan23a.html) · [vLLM Speculative Decoding](https://docs.vllm.ai/en/stable/features/speculative_decoding/) · [Speculators Algorithms](https://docs.vllm.ai/projects/speculators/en/latest/user_guide/algorithms/) · [DSpark](https://arxiv.org/abs/2607.05147) · [EAGLE](https://arxiv.org/abs/2401.15077)

[PEARL](https://arxiv.org/abs/2408.11850) · [PipeSpec](https://arxiv.org/abs/2505.01572) · [Online Speculative Decoding](https://proceedings.mlr.press/v235/liu24y.html) · [CPU 投机执行机制](https://cdrdv2-public.intel.com/758913/Hardware-Features-Behavior-Speculative-Execution-758913-0200-20260120.pdf)
