---
title: "混合注意力架构：GLM、Kimi、DeepSeek 和 Qwen 怎样保留长上下文"
description: "同一段历史，不同层究竟存什么、读什么？"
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
  <p class="asb-story-subtitle"><strong>同一段历史，不同层究竟存什么、读什么？</strong></p>
</div>

这里主要看按层混合的注意力：不同层采用不同机制。有些层还在层内同时读取两类历史，例如 DeepSeek-V4 的压缩条目和近期窗口。比较这些机制，先看两个问题：历史信息存成什么？生成下一个 token 时，又读其中的哪些内容？比如，有的层保留每个历史位置的 KV，但每次只读选中的一小部分。

<div id="_1-基础知识与缩写" aria-hidden="true"></div>

## 1. 先分清三种存法

- **按位置存。** KV 是供注意力后续读取的键和值。缓存按位置保留：可以存完整的键值，也可以只存每个位置的压缩表示。查找时可以读完整可见历史、只读近期窗口，或先筛选再读。
- **按块压缩存。** 一组相邻位置合成一个条目。查询能读到这块的压缩表示，但不会把它展开回原来的逐 token KV。
- **只留固定大小的状态。** 新 token 用来更新已有状态，不再为它单独追加一个 KV 条目。历史仍能影响输出，但不能从这份状态里按位置取回某条 KV。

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

## 2. 四家怎么交错，缓存成本又落到哪里

Kimi K3 的常规组合是三层 KDA（Kimi Delta Attention）加一层 Gated MLA，末尾还多一层 Gated MLA。KDA 用固定大小的状态保存历史；Gated MLA 逐位置保留压缩表示，并读取完整的可见历史。交错使用后，只有一部分层需要保留随上下文增长的 KV。

<div id="kimi-k3-paper-architecture" class="asb-figure-wrap" align="center">
<figure class="asb-figure asb-figure--source" style="--asb-figure-width: 740px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：Kimi K3 论文原图：每个块含三层 KDA 和一层 Gated MLA"><img width="1619" height="1340" src="../public/images/figures/kimi-k3-paper-fig2.png" alt="Kimi K3 论文原图：每个块含三层 KDA 和一层 Gated MLA" loading="lazy" /></button></div>
  <figcaption><div align="center">看右侧虚线框里的 3× 和 1×：每组先过三层 KDA，再过一层能看完整可见历史的 Gated MLA。这是模型在层与层之间混用两类注意力。<a href="https://arxiv.org/html/2607.24653v2#S2.F2">Kimi K3 原图</a></div></figcaption>
</figure>
</div>

GLM-5.3-Flash 和 Qwen3.8-Flash-Next 也让多数层维护固定状态，但其余注意力层要先筛选历史，再读取入选的 KV。DeepSeek-V4 的组合不同：CSA 和 HCA 都按块压缩历史，CSA 从压缩条目中选得分最高的若干项（Top-K），HCA 则读取全部可见的压缩条目。两种机制都另保留近期窗口。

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

表里只数语言主干，不计额外的多 token 预测层（MTP）。DeepSeek 的 CSA Top-K 数的是压缩后的条目，局部滑窗另算。

<details>
<summary>展开：模型配置与层数来源</summary>

[GLM 配置](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/main/config.json) · [Kimi K3 配置](https://huggingface.co/moonshotai/Kimi-K3/blob/main/config.json) · [V4-Pro 配置](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/main/config.json) · [V4-Flash 配置](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/config.json) · [Qwen 模型卡](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)

</details>



## 3. 先问压缩了什么，再比较 IndexPool、QSA 与 CSA

假设有 8,192 个历史 token。为方便比较，令两种做法都按四个位置的粒度组织历史、都选 512 项，假设池化索引的块不重叠。这里只对齐选择粒度和数量，不是三款模型的实际配置。

| 设计 | 选出的 512 项是什么？ | 注意力实际读什么？ |
| --- | --- | --- |
| GLM 的 IndexPool、Qwen 的 QSA | 512 个块编号 | 展开后最多读 2,048 个原位置的 KV |
| DeepSeek 的 CSA | 512 个压缩 KV 的编号 | 直接读 512 个压缩条目，不展开 |

不计近期滑窗、未满块和元数据。这里比的是读入的**条目**，不是字节和延迟；每条表示的宽度、精度不同，不能按条目数直接换算性能。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 720px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大池化索引与压缩主 KV 的对比图"><img width="800" height="284" src="../public/diagrams/hybrid-attention-pooling-vs-compression.svg" alt="池化索引选块后展开读取位置级 KV；CSA 先压缩 KV，再筛选和直接读取压缩条目" loading="lazy" /></button></div>
  <figcaption><div align="center">IndexPool 与 QSA 压缩的是索引；CSA 压缩的是注意力实际读取的 KV。</div></figcaption>
</figure>
</div>

<div id="deepseek-v4-paper-csa" class="asb-figure-wrap" align="center">
<figure class="asb-figure asb-figure--source" style="--asb-figure-width: 760px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：DeepSeek-V4 论文原图：CSA 压缩主 KV 后筛选，再与未压缩的近端 KV 一起读取"><img width="2455" height="1205" src="../public/images/figures/deepseek-v4-paper-fig3-csa.svg" alt="DeepSeek-V4 论文原图：CSA 压缩主 KV 后筛选，再与未压缩的近端 KV 一起读取" loading="lazy" /></button></div>
  <figcaption><div align="center">沿主 KV 那条线看：先压缩，再从压缩条目里选 Top-K；入选条目不展开。近期 KV 走单独的滑窗支路。<a href="https://arxiv.org/html/2606.19348v1#S2.F3">DeepSeek-V4 CSA 原图</a></div></figcaption>
</figure>
</div>

HCA 则以约 128 个 token 对应一个压缩条目的粒度存放远处历史；按 8,192 个位置粗算约 64 个压缩条目，读所有可见条目，不再做 Top-K。近期的未压缩 KV 仍走滑窗支路。

<details>
<summary>展开：IndexPool、QSA 与 CSA 的实现细节</summary>

- **IndexPool**：GLM-5.3-Flash 学习用加权池化把四个索引 key 合成一个打分代表。其 2,048 个 token 的检索预算约对应 512 个完整块；尾部处理另有配置。[智谱技术说明](https://z.ai/blog/glm-5.3-flash)
- **QSA**：公开的 SGLang 路径对投影后的组内索引 key 用 FP32 求均值，再选块、展开为真实 token 位置。池化本身是取均值，不代表索引投影不能学习。[SGLang 实现](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/attention/qsa/kernel.py)
- **CSA**：四倍指主 KV 条目数的比例；压缩器可以用重叠来源窗口，不等于把原序列硬切成互不重叠的四格。HCA 使用更高倍率的无重叠压缩。[DeepSeek-V4 设计](https://arxiv.org/html/2606.19348v1#S2.SS3)

</details>



## 4. 残差流沿模型深度传信息

Kimi 架构图中的 Block AttnRes 处理的是同一个 token 怎样从前面几层取信息。它和本篇前几节讨论的注意力是两个维度：一个沿模型深度传递，另一个沿序列位置读取历史。GLM 和 DeepSeek 的 mHC、Qwen 的 GR 也属于前者。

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

<details>
<summary>展开：残差流来源</summary>

[mHC 论文](https://arxiv.org/abs/2512.24880) · [Attention Residuals 论文](https://arxiv.org/abs/2603.15031) · [NeMo 实现说明](https://docs.nvidia.com/nemo/automodel/latest/model-coverage/large-language-models/qwen/Qwen3.8-Flash-Next)

</details>



## 5. 接到推理框架时要核对什么

把第三节的算例落到推理开销上，至少要分开算三笔账：KV、索引和循环状态常驻多少字节；生成一个 token 实际读了多少字节；找出要读的位置花了多少时间。比如 Top-K 固定在 512，只限制入选项数，不限制索引器要扫描多少候选，也不保证两种机制最终读取同样多的 KV。压测时把索引与注意力的耗时分开，并区分 Prefill 和 Decode。

DeepSeek-V4.1-Flash 的 CSA2 还允许跨层复用：主 KV、索引器 K 和 Top-K 结果是三份不同的东西。Reindex 层沿用前序层留下的主 KV 和索引器 K，用本层的索引器 Q 重新打分、选 Top-K；Reuse 层则直接沿用前序层的 Top-K，不再打分。两种层都仍计算自己的主 Query 和近期窗口 KV。[DeepSeek-V4.1-Flash §2.3](https://arxiv.org/html/2609.19969v1#S2.SS3)
