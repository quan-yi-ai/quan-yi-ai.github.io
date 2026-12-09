---
title: "混合注意力架构：GLM、Kimi、DeepSeek 和 Qwen 怎样保留长上下文"
description: "对比线性、稀疏与全量注意力的层间组合。"
sidebar: false
aside: right
outline: [2, 2]
pageClass: asb-reading
editLink: false
lastUpdated: false
tags: [model-architecture, inference]
---

<div class="asb-story-header">
  <div class="asb-story-breadcrumb"><a href="./index.md">← 返回文章列表</a></div>
  <h1 id="hybrid-attention-architecture" tabindex="-1">混合注意力架构：GLM、Kimi、DeepSeek 和 Qwen 怎样保留长上下文</h1>
  <p class="asb-story-subtitle"><strong>对比线性、稀疏与全量注意力的层间组合。</strong></p>
</div>

一个代码 Agent 读过几十份文件，后来要找回早前的一条配置。注意力还能按原位置去读吗？有的层保存每个历史 token 的 Key 和 Value（KV），有的层只留按块压缩的摘要，还有的层只更新一块固定大小的状态。把这些层搭配起来，既能控制缓存和读取量，也能在部分层保留按位置检索的能力。

## 1. 基础知识与缩写

假设上面的输入共有 8,192 个 token，先对照三种缓存方式。第一种做法是**只压检索目录，不压真正的 KV**：每四个位置用一个代表打分，就有 2,048 个候选块。取其中 512 个块，再展开读原位置，注意力最多读 2,048 个位置的 KV。目录变小了，主缓存仍按原位置存放。

第二种做法是**主 KV 本身也压缩**。DeepSeek-V4 的压缩稀疏注意力（CSA）每四个 token 只留一条压缩 KV，仍有约 2,048 条候选，但选出的 512 项直接参与注意力，不用展开。高倍率压缩注意力（HCA）压得更密：每 128 个 token 汇成一条，远端约有 64 个摘要条目；读取时不再挑 Top-K，而是读当前可见的压缩项。

第三种做法不保留历史条目表，而用每个新 token 更新同一块固定大小的状态。早期配置仍可能影响输出，却不能按原位置取 KV。以上只数单层、单请求的条目，不计局部窗口、部分块和地址元数据。算显存和计算量，还得看表示宽度、精度和索引的工作量。

<table align="center">
<thead><tr><th scope="col">机制与例子</th><th scope="col">存什么，怎样读</th></tr></thead>
<tbody>
<tr><td><strong>MHA</strong><br />Multi-Head Attention<br />理解 GQA、MQA 与 MLA 的基线</td><td><strong>缓存：</strong>每个 KV 头按 token 留缓存，大小随上下文线性增长。<br /><strong>读取：</strong>各 Query 头有对应的 K/V 头。密集因果形式在每一步读全部可见历史。</td></tr>
<tr><td><strong>GQA / MQA</strong><br />Grouped-Query Attention / Multi-Query Attention<br />减少每 token 的缓存和访存</td><td><strong>缓存：</strong>仍按 token 增长，KV 头更少。MQA 共享单个 KV 头。<br /><strong>读取：</strong>多个 Query 头共享一组 K/V。共享头的方式可与稠密或稀疏选择组合。</td></tr>
<tr><td><strong>SWA</strong><br />Sliding Window Attention<br />DeepSeek-V4 等模型的局部近期信息分支</td><td><strong>缓存：</strong>单独只保留最近固定窗口时，活跃 KV 随窗口而定。<br /><strong>读取：</strong>每个 Query 读取最近的可见位置。</td></tr>
<tr><td><strong>GDN</strong><br />Gated DeltaNet<br />Qwen3.8-Flash-Next 的主力层</td><td><strong>缓存：</strong>保留固定大小的循环状态。<br /><strong>更新：</strong>遗忘门控制旧状态保留量，Delta 更新根据当前键的预测误差改写状态。</td></tr>
<tr><td><strong>KDA</strong><br />Kimi Delta Attention<br />Kimi K3、GLM-5.3-Flash 的主力层</td><td><strong>缓存：</strong>保留固定大小的循环状态。<br /><strong>更新：</strong>在 GDN 的基础上把遗忘控制细化到 key 通道，不同通道可采用不同的衰减。</td></tr>
<tr><td><strong>DSA</strong><br />DeepSeek Sparse Attention<br />DeepSeek-V3.2 的稀疏层，GLM-5.3-Flash 采用带 IndexPool 的变体</td><td><strong>缓存：</strong>主 KV 仍按历史位置保留，随序列增长。<br /><strong>读取：</strong>经典 DSA 用 Lightning Indexer 为可见位置打分，再选 Top-K 供注意力计算读取。DeepSeek-V3.2 将它建立在 MLA 上。</td></tr>
<tr><td><strong>Gated MLA</strong><br />Gated Multi-head Latent Attention<br />Kimi K3 的稠密全局层，为保留的位置提供全局访问</td><td><strong>缓存：</strong>每 token 留低秩 latent 及实现所需的附加 key 分量，仍随序列增长。<br /><strong>读取：</strong>在 MLA 输出路径加入依赖输入的 sigmoid 门。部分实现可在 decode 将投影吸收进 Query 与输出，直接读压缩缓存。</td></tr>
<tr><td><strong>CSA</strong><br />Compressed Sparse Attention<br />DeepSeek-V4 的历史检索层</td><td><strong>缓存：</strong>全局缓存约每 4 个 token 留一项，另有最近窗口。<br /><strong>读取：</strong>先压缩主 KV，再用 Lightning Indexer 从压缩条目选 Top-K，注意力读被选中的压缩 KV 和局部窗口 KV。</td></tr>
<tr><td><strong>HCA</strong><br />Heavily Compressed Attention<br />DeepSeek-V4 的粗粒度全局上下文汇总</td><td><strong>缓存：</strong>全局缓存约每 128 个 token 留一项，另有最近窗口。<br /><strong>读取：</strong>在可见的压缩条目上做稠密注意力，配合未压缩局部窗口。</td></tr>
<tr><td><strong>QSA</strong><br />Qwen Sparse Attention<br />Qwen3.8-Flash-Next 的稀疏全局层</td><td><strong>缓存：</strong>主 KV 按 token 保留，索引器只为块留池化表示。<br /><strong>读取：</strong>池化投影后的索引 key，在块级打分选块，再展开为计算注意力时要读的 token 位置。</td></tr>
</tbody>
</table>

读这张表要分开数「存了多少」和「这一轮读了多少」。有些层保留各位置的 KV，每步只读选中的位置；GDN、KDA 则以固定形状更新状态，长度为 $L$ 的序列共更新 $L$ 次。 [Gated DeltaNet](https://arxiv.org/abs/2412.06464) · [Kimi Linear](https://arxiv.org/abs/2510.26692) · [DeepSeek-V3.2](https://arxiv.org/abs/2512.02556) · [DeepSeek-V4 §2.3](https://arxiv.org/html/2606.19348v1#S2.SS3)

## 2. 四家怎么交错，缓存成本又落到哪里

如果全模型都为每个历史位置留条目，缓存会在每层增长；如果每层都只留固定状态，又没有一层能按原位置查询。各家模型采取不同的交错方式，在两项成本间取舍。
<table align="center">
<thead><tr><th scope="col">模型与残差流</th><th scope="col">注意力主干</th></tr></thead>
<tbody>
<tr><td><strong>GLM-5.3-Flash</strong><br />mHC</td><td>45 层，34 KDA + 11 DSA。<br />11 组「3 KDA + 1 DSA」，末尾再接 1 KDA。</td></tr>
<tr><td><strong>Kimi K3</strong><br />Block AttnRes</td><td>93 层，69 KDA + 24 Gated MLA。<br />每四层一个 Gated MLA，最后一层也是 Gated MLA。按配置的 1-based 编号是第 4、8、…、92、93 层。</td></tr>
<tr><td><strong>DeepSeek-V4-Pro</strong><br />mHC</td><td>61 层，30 CSA + 31 HCA。<br />开头 2 个 HCA，后面从 CSA 开始交替。CSA Top-K 为 1,024。</td></tr>
<tr><td><strong>DeepSeek-V4-Flash</strong><br />mHC</td><td>43 层，21 CSA + 20 HCA + 2 纯 SWA。<br />开头 2 个纯 SWA，后面从 CSA 开始交替。CSA Top-K 为 512。</td></tr>
<tr><td><strong>Qwen3.8-Flash-Next</strong><br />GR（Gated Residual）</td><td>48 层，36 GDN + 12 QSA。<br />12 组「3 GDN + 1 QSA」。</td></tr>
</tbody>
</table>

以上是语言主干。不计额外的多 token 预测层（MTP）。Top-K 在此指被 CSA 选中的**压缩条目**数，局部滑窗单独计入。[GLM 配置](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/main/config.json) · [Kimi K3 配置](https://huggingface.co/moonshotai/Kimi-K3/blob/main/config.json) · [V4-Pro 配置](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/main/config.json) · [V4-Flash 配置](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/config.json) · [Qwen 模型卡](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)

GLM、Kimi 和 Qwen 用较多循环层处理序列，只在部分层保留随上下文增长的 KV。三个模型的区别同时落在全局层上：GLM 选出一部分历史位置，Kimi K3 的 Gated MLA 可覆盖全部可见位置，Qwen 先选 micro-block 再展开。DeepSeek-V4 走另一条路线：在 CSA 和 HCA 层都保留沿序列增长的压缩历史，用两种倍率和读取策略承担不同任务。它的局部窗口保留近期细节。

<div id="kimi-k3-paper-architecture" class="asb-figure-wrap" align="center">
<figure class="asb-figure asb-figure--source" style="--asb-figure-width: 740px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：Kimi K3 论文原图：每个块含三层 KDA 和一层 Gated MLA"><img width="1619" height="1340" src="../public/images/figures/kimi-k3-paper-fig2.png" alt="Kimi K3 论文原图：每个块含三层 KDA 和一层 Gated MLA" loading="lazy" /></button></div>
  <figcaption><div align="center">看右侧虚线框里的 3× 和 1×：每组先过三层 KDA，再过一层能看完整可见历史的 Gated MLA。这是模型在层与层之间混用两类注意力。 图源：<a href="https://arxiv.org/html/2607.24653v2#S2.F2">Kimi K3 技术报告图 2</a>。</div></figcaption>
</figure>
</div>

单请求的注意力缓存可粗略理解为**循环层固定状态之和 + 全局层保留的条目数乘以每条字节数 + 局部窗口与索引器缓存**。由此可以看出，交错比例相同，整体显存也可能因为 latent 宽度、精度、索引缓存和每层状态尺寸而不同。

## 3. 先问压缩了什么，再比较 IndexPool、QSA 与 CSA

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 720px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大池化索引与压缩主 KV 的对比图"><img width="800" height="284" src="../public/diagrams/hybrid-attention-pooling-vs-compression.svg" alt="池化索引选块后展开读取位置级 KV；CSA 先压缩 KV，再筛选和直接读取压缩条目" loading="lazy" /></button></div>
  <figcaption><div align="center">IndexPool 与 QSA 压缩的是索引；CSA 压缩的是注意力实际读取的 KV。</div></figcaption>
</figure>
</div>

**GLM-5.3-Flash 的 IndexPool** 对每四个索引 key 做学习型加权池化，把完整块变成一份打分代表。选出块后，再展开其 token 位置，计算注意力时读取这些位置的主 KV。配置的 2,048 个 token 预算，对应 512 个完整池的预算，尾部处理另有配置。这里降低的是索引候选的数量。入选块内的多个位置仍可分别读取。[智谱技术博客](https://z.ai/blog/glm-5.3-flash) · [GLM 配置](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/main/config.json)

**Qwen3.8-Flash-Next 的 QSA** 也在 micro-block 粒度筛选。公开的 SGLang 路径先用 FP32 对组内索引 key 求均值，再做块级 Top-K，最后把逻辑块编号展开为 token 编号。平均池化作用于已经投影的索引 key，索引器的其他投影仍可学习。[Qwen 模型卡](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) · [SGLang QSA 池化和索引展开](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/attention/qsa/kernel.py)

**DeepSeek-V4 的 CSA** 在写缓存时就压缩主 KV，再给压缩条目打分。注意力计算拿到的 ID 指向压缩 KV，远端块里的原始位置不会随该 ID 展开。CSA 的压缩器可使用有重叠的来源窗口，四倍是条目数的比例。**HCA** 则用更高倍率的无重叠压缩，并让 Query 读全部可见压缩条目。两者都额外读取近期滑窗分支。[DeepSeek-V4 §2.3](https://arxiv.org/html/2606.19348v1#S2.SS3)

<div id="deepseek-v4-paper-csa" class="asb-figure-wrap" align="center">
<figure class="asb-figure asb-figure--source" style="--asb-figure-width: 760px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：DeepSeek-V4 论文原图：CSA 压缩主 KV 后筛选，再与未压缩的近端 KV 一起读取"><img width="2455" height="1205" src="../public/images/figures/deepseek-v4-paper-fig3-csa.svg" alt="DeepSeek-V4 论文原图：CSA 压缩主 KV 后筛选，再与未压缩的近端 KV 一起读取" loading="lazy" /></button></div>
  <figcaption><div align="center">沿主 KV 那条线看：先压缩，再从压缩条目里选 Top-K；入选条目不展开。近期 KV 走单独的滑窗支路。 图源：<a href="https://arxiv.org/html/2606.19348v1#S2.F3">DeepSeek-V4 技术报告图 3</a>。</div></figcaption>
</figure>
</div>

沿用 8,192-token 的算例：只为比较读取对象，假设索引每四个位置分一块、三种机制都选 512 项，不代指各模型的实际配置。IndexPool 或 QSA 的 512 个块 ID 要展开，最多读 2,048 个位置的主 KV；CSA 的 512 个 ID 直接指向 512 个压缩 KV 条目，另算局部窗口。做实际测试时，分别量「索引给多少候选打分」和「Attention 读了多少 KV 字节」，才能判断开销在哪一步。

即使 Top-K 固定，只要索引器仍扫描全部可见候选，开销就会随历史增长。完整 token 表示在块入选后才被读取；比较召回或速度时，要统一测试条件，再看候选覆盖、索引粒度和实际读取的表示。

## 4. 残差流沿模型深度传信息

找到早前那条配置，只回答了「这一层从历史序列读到了什么」。读出的信息还得随当前 token 的表示传到下一层。模型表里的 mHC、Block AttnRes 和 GR 处理的是这条跨层路径，不是另一种 KV 检索。Block AttnRes 虽然带有 Attention 一词，聚合的也是前面层块的表示，不是历史 token。

<table align="center">
<thead>
<tr>
<th>结构</th>
<th>跨层怎样传递</th>
</tr>
</thead>
<tbody>
<tr>
<td>普通残差</td>
<td>把子层输出加回单条残差流，形如 x + F(x)</td>
</tr>
<tr>
<td>HC / mHC</td>
<td>将残差流扩成多条。mHC 约束残差混合矩阵为双重随机矩阵，即条目非负且每行、每列分别和为 1，控制深度上的信号传播</td>
</tr>
<tr>
<td>Block AttnRes</td>
<td>块内累积残差表示，对可用的先前层块表示做输入相关的 softmax 加权，减少逐层保存和跨阶段传输的开销</td>
</tr>
<tr>
<td>GR</td>
<td>Qwen 将残差流扩为多条分支。读入时用数据相关的逐元素门，写回时用每分支一个标量门。Flash-Next 的公开实现使用 4 条流</td>
</tr>
</tbody>
</table>

这条轴可以与不同序列注意力组合。DeepSeek-V4 与 GLM-5.3-Flash 同样采用 mHC，长历史的保存与访问仍有各自的设计。[mHC 论文](https://arxiv.org/abs/2512.24880) · [Attention Residuals 论文](https://arxiv.org/abs/2603.15031) · [Qwen 模型卡](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) · [NeMo 实现说明](https://docs.nvidia.com/nemo/automodel/latest/model-coverage/large-language-models/qwen/Qwen3.8-Flash-Next)

## 5. 接到推理框架时要核对什么

回到推理端，先沿着一个新 token 的请求状态，追到 Attention 真正读取的数据。再对照下面三项检查，才能看出省掉的缓存或读取有没有被索引和搬运开销抵消。

- **状态怎么存。** GDN/KDA 要维护每请求的固定形状状态，按位置检索的层则要维护可索引的 KV 条目。做前缀复用或投机解码时，检查状态保存、恢复和提交边界。
- **地址怎么算。** 索引流水可能需要同时维护压缩块编号、逻辑 token 位置和物理 KV 页地址。对照 IndexPool、QSA 与 CSA 分别跟到 attention kernel 真正读取的缓存。
- **瓶颈在哪里。** 分开测 prefill 与 decode，记录 KV 字节数、索引候选数、实际读取条目数和各阶段耗时。仅看 Top-K 或交错比例很难判断整条路径的性能。

DeepSeek-V4.1-Flash 又把 DeepSeek-V4 的 CSA 推进一步。CSA2 将主 KV、索引器 K 和 Top-K 索引的跨层复用解耦。沿着前面的区分看，缓存可以复用，筛选结果却不一定要复用。Reindex 可以读取同一份缓存，同时为当前层重新筛选位置。[DeepSeek-V4.1-Flash §2.3](https://arxiv.org/html/2609.19969v1#S2.SS3)

回到开头的跨文件配置：只有保留位置级 KV 的层才可能按原位置读它；如果该层还要先筛选，配置所在的位置或块得入选才会被读取。判断长上下文代价时，则要把保存状态、筛选位置和实际读取三步分开看。
