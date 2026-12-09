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

一个代码 Agent 已经读了 8,192 个 token。等它要找回前面某个文件里的配置时，模型还留着那个位置的 KV 吗？答案取决于它现在经过哪一种层。有的层能按原位置读，有的只留一份块摘要，有的已经把历史写进了固定大小的状态。**混合注意力就是在一个模型里搭配这些层，而不是让每层都用同一种方式处理长历史。**

<div id="_1-基础知识与缩写" aria-hidden="true"></div>

## 1. 先分清三种存法

- **按位置存。** 每个位置保留一条 KV。可以全读，也可以先挑相关位置再读；少读不代表少存。
- **按块压缩存。** 一组相邻位置合成一个条目。查询能读到这块的压缩表示，但不会把它展开回原来的逐 token KV。
- **只留固定大小的状态。** 每读进一个新 token，就更新同一块状态。早前的配置仍可能影响输出，但没有一个 KV 槽位可以按位置取回。

下文的区别就看两件事：**历史保存成了什么，当前 Query 实际读了什么。**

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

先看 Kimi K3：大多数层用 KDA（Kimi Delta Attention）更新固定大小的状态，每三层 KDA 后安排一层 Gated MLA，让它能读完整的可见历史；最后一层也是 Gated MLA。两种层轮流工作，既不要求每层都留逐 token KV，也保留了直接访问长历史的层。

<div id="kimi-k3-paper-architecture" class="asb-figure-wrap" align="center">
<figure class="asb-figure asb-figure--source" style="--asb-figure-width: 740px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：Kimi K3 论文原图：每个块含三层 KDA 和一层 Gated MLA"><img width="1619" height="1340" src="../public/images/figures/kimi-k3-paper-fig2.png" alt="Kimi K3 论文原图：每个块含三层 KDA 和一层 Gated MLA" loading="lazy" /></button></div>
  <figcaption><div align="center">看右侧虚线框里的 3× 和 1×：每组先过三层 KDA，再过一层能看完整可见历史的 Gated MLA。这是模型在层与层之间混用两类注意力。 图源：<a href="https://arxiv.org/html/2607.24653v2#S2.F2">Kimi K3 技术报告图 2</a>。</div></figcaption>
</figure>
</div>

GLM-5.3-Flash 和 Qwen3.8-Flash-Next 也让大多数层更新固定大小的状态，但留出的全局层会先筛选历史，不像 Kimi 那样读完整可见历史。DeepSeek-V4 不靠线性层来替代逐位置缓存，而是交错使用两种按块压缩的注意力：CSA 压缩后再筛，HCA 压得更密、读全部可见压缩条目。两者都保留近期滑窗来读近处细节。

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

回到同一段 8,192-token 的历史。为了看清区别，先设每四个位置为一组，都选 512 项。这是统一口径的算例，不是三款模型都用同一配置。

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

以开头那条配置为例：在 GLM 和 Qwen 的流程里，块一旦入选，配置所在的位置仍能单独被读到；在 CSA 里，注意力读的是该块的压缩表示，没有一组原位置的 KV 可以再展开。

<div id="deepseek-v4-paper-csa" class="asb-figure-wrap" align="center">
<figure class="asb-figure asb-figure--source" style="--asb-figure-width: 760px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：DeepSeek-V4 论文原图：CSA 压缩主 KV 后筛选，再与未压缩的近端 KV 一起读取"><img width="2455" height="1205" src="../public/images/figures/deepseek-v4-paper-fig3-csa.svg" alt="DeepSeek-V4 论文原图：CSA 压缩主 KV 后筛选，再与未压缩的近端 KV 一起读取" loading="lazy" /></button></div>
  <figcaption><div align="center">沿主 KV 那条线看：先压缩，再从压缩条目里选 Top-K；入选条目不展开。近期 KV 走单独的滑窗支路。 图源：<a href="https://arxiv.org/html/2606.19348v1#S2.F3">DeepSeek-V4 技术报告图 3</a>。</div></figcaption>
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

Kimi 原图还有一类线把 Embedding 和前面几个层块的输出接回来，那是 Block AttnRes。它关注的是**同一个 token 怎样从前面的层读信息**，不是这层去读更早的历史 token。GLM 和 DeepSeek 的 mHC、Qwen 的 GR 也属于跨层传递的设计，不要拿它们来解释本节的 KV 缓存差别。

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

[mHC 论文](https://arxiv.org/abs/2512.24880) · [Attention Residuals 论文](https://arxiv.org/abs/2603.15031) · [Qwen 模型卡](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) · [NeMo 实现说明](https://docs.nvidia.com/nemo/automodel/latest/model-coverage/large-language-models/qwen/Qwen3.8-Flash-Next)

</details>



## 5. 接到推理框架时要核对什么

同一个 8,192-token 请求，先查**存了多少字节**：循环层的状态、全局层的历史条目、索引和局部窗口都要计入。再查**生成一个 token 时读了多少字节**。如果索引器仍要扫所有可见候选，Top-K 不变也不代表筛选开销不变。做压测时把索引和 Attention 的耗时分开，并分别看 Prefill 和 Decode，才能知道省的是存储、筛选，还是 KV 访存。

还有一个容易混的例子：DeepSeek-V4.1-Flash 的 CSA2 把主 KV、索引器 K 和 Top-K 结果的跨层复用分开。当前层可以复用已有 KV，同时重新选一遍位置。**复用的是要读的数据，还是决定读哪里的索引？** 这两个问题分开看，就不容易把两种收益算在一起。[DeepSeek-V4.1-Flash §2.3](https://arxiv.org/html/2609.19969v1#S2.SS3)
