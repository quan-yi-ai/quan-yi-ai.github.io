---
title: "DeepSeek-V4.1-Flash 把 KV Cache 压到了哪里？"
description: "拆解 CED、CSA2 与滑窗状态恢复各自解决的问题。"
sidebar: false
aside: right
outline: [2, 2]
pageClass: asb-reading
editLink: false
lastUpdated: false
tags: [inference, model-architecture]
---

<div class="asb-story-header">
  <div class="asb-story-breadcrumb"><a href="./index.md">← 返回文章列表</a></div>
  <h1 id="deepseek-v41-flash-kv-cache" tabindex="-1">DeepSeek-V4.1-Flash 把 KV Cache 压到了哪里？</h1>
  <p class="asb-story-subtitle"><strong>拆解 CED、CSA2 与滑窗状态恢复各自解决的问题。</strong></p>
</div>

一个代码 Agent 每次调用工具，都会把工具结果加回对话。某些回合只生成很短的调用指令，却要读入很长的日志或文件内容。到了下一轮，只有能命中前缀缓存的部分才可能跳过一部分计算。于是，同一个 Agent 会同时给推理系统带来三种压力：新输入的 prefill、活跃上下文的 HBM 占用，以及跨请求保留前缀的存储和传输。

DeepSeek-V4.1-Flash 从这三个位置分别下手。Causal Encoder–Decoder（CED）改变谁负责计算全局 KV。Compressed Sparse Attention 2（CSA2）改变哪些层持有 KV、哪些层重新查索引。SWA Bounded Replay 则改变前缀缓存缺少局部状态时的恢复方式。可以用一个贯穿全文的问题来理解它们：**一个已经处理过的 token，下一次请求还需要为它保留什么、重新算什么？**

<div align="center" class="asb-figure-wrap" id="kv-cache-figure">
<figure class="asb-figure" style="--asb-figure-width: 640px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大插图：V4.1 Flash 的 Prefill 分工、跨层 KV 与索引复用、局部状态回放"><img width="640" height="465" src="../public/diagrams/deepseek-v41-kv-cache-three-paths.svg" alt="V4.1 Flash 的 Prefill 分工、跨层 KV 与索引复用、局部状态回放" loading="lazy" /></button></div>
  <figcaption><div align="center">图 1：三种机制解决的是不同问题。上半图是 CED 的 Prefill 分工；中间用一组层示意 CSA2 的复用；底部画的是全局 KV 命中但 Encoder 局部状态缺失时的回放。</div></figcaption>
</figure>
</div>

## 1. CED 让 Decoder 在 prefill 时只处理末尾窗口

普通 decoder-only Transformer 的每层从该层的输入隐藏状态投影出自己的注意力 KV。为了得到较深层的 KV，输入 token 必须依次通过此前各层。若输入远长于输出，这笔计算主要发生在 prefill。

V4.1-Flash 把 40 层 backbone 分为前 20 层因果 Encoder 和后 20 层 Decoder。需要生成全局缓存的 Decoder 层，直接从 **Encoder 最后一层**的隐藏状态投影出本层的 KV 条目和压缩系数。这样，prompt 的大部分位置只需完成 Encoder 前向，就能为 Decoder 准备全局 KV。

Decoder 的局部滑窗（SWA）有另外一条依赖。每层局部 KV 仍来自该层自己的隐藏状态。为使 Decode 能读到 prompt 末尾的滑窗历史，引擎还需让末尾窗口经过 Decoder。这也解释了论文的参数口径：**整个 backbone 约 552B，prefill 约 8B 激活参数，decode 约 16B 激活参数**。长输入的大部分位置只跑 Encoder，短窗口还有 Decoder 补算。8B/16B 描述激活参数规模，实际时延还受上下文长度、缓存命中、硬件和调度影响。[技术报告，第 2.2 节](https://arxiv.org/html/2609.19969v1#S2.SS2)

## 2. CSA2 可以复用 KV，也可以单独复用索引

全局注意力包含两个问题。其一是“有哪些 KV 可读”，其二是“这个 Query 读其中哪些位置”。压缩器把若干位置映射到较少的主 KV 条目，索引器再对候选条目打分。每层注意力读取挑出的主 KV，以及该层自己的局部 SWA KV。

<table align="center">
<thead>
<tr>
<th>CSA2 层模式</th>
<th>主 KV 和索引器的 K</th>
<th>该层使用的 Top-K 索引</th>
</tr>
</thead>
<tbody>
<tr>
<td>Full</td>
<td>生成主 KV，从主 KV 投影出索引器的 K</td>
<td>本层打分并选取</td>
</tr>
<tr>
<td>Reindex</td>
<td>复用前面最近一组主 KV 及对应索引器 K</td>
<td>用本层的索引器 Query 重新打分</td>
</tr>
<tr>
<td>Reuse</td>
<td>复用前面最近一组主 KV</td>
<td>沿用针对这组 KV 最近算出的索引</td>
</tr>
</tbody>
</table>

这张表能解释两类节省：多层共用主 KV 时少存缓存，共用 Top-K 索引时少跑索引器。Reindex 保留第一项节省，也允许不同层对同一组 KV 选择不同位置。三种模式的注意力 Query 和本地 SWA KV 仍由各层计算。

Decoder 另有一层候选裁剪。第一个 Full 层对可见条目打分，还用块内最大分数挑出候选块。报告的配置是最多 2,048 个块、每块 8 个位置，即候选池最多 16,384 个位置。后续 Reindex 层只在这个候选池里重新打分，再选出供注意力读取的最多 512 个主 KV 条目。<strong>16,384 是候选数上限，不是 Attention 最终读取的条目数。</strong>在候选池大小固定时，后续索引层每个 Query 的打分量有上界，首个 Full 层仍会遍历全体可见候选。[技术报告，第 2.3 节及图 4、图 5](https://arxiv.org/html/2609.19969v1#S2.SS3)

## 3. SWA Bounded Replay 用短窗口换长期存储

设请求带回一个很长的旧前缀，并追加新工具结果。若全局 KV 命中，而 Encoder 的局部 SWA KV 已被回收，系统仍需要局部状态才能处理新后缀。单层窗口虽短，多层滑窗的依赖会向更早的位置传播。要完全重建末尾的状态，回放范围可能随层数扩大。

Bounded Replay 把回放限制在最近一个窗口，并把窗口之前的 SWA 依赖截断。这样恢复的是近似状态，Encoder 在不同缓存命中边界下算出的后缀状态也可能略有差异。报告描述了两条回放路径。

<table align="center">
<thead><tr><th scope="col">路径</th><th scope="col">触发、输入与产物</th></tr></thead>
<tbody>
<tr><td>Encoder SWA</td><td><strong>触发：</strong>命中全局前缀缓存，但缺少对应 Encoder SWA 状态<br /><strong>回放内容：</strong>旧前缀末尾的窗口，结合未缓存的新后缀<br /><strong>用途：</strong>用缓存中的旧全局 KV，重建局部状态并计算新后缀</td></tr>
<tr><td>Decoder SWA</td><td><strong>触发：</strong>每次 prefill 准备转入 decode 时<br /><strong>回放内容：</strong>prompt 最后的窗口，将对应 Encoder 输出送入 Decoder<br /><strong>用途：</strong>生成 decode 要用的 Decoder 局部 KV</td></tr>
</tbody>
</table>

服务端由此可以让全局前缀 KV 长期留在持久化缓存，把 Encoder SWA KV 放进保留时间较短的主机内存池。Decoder 的 SWA 状态为本次生成重新准备。报告还把 Decoder Bounded Replay 引入后训练，使模型能适应部署时的局部依赖截断。[技术报告，第 3.2 节](https://arxiv.org/html/2609.19969v1#S3.SS2)

## 4. 890 字节、四分之一和八分之一各算的是什么

<table align="center">
<thead>
<tr>
<th>报告口径</th>
<th>V4.1-Flash 的结果</th>
<th>对部署意味着什么</th>
</tr>
</thead>
<tbody>
<tr>
<td>全局 KV 在 HBM 中的体积</td>
<td>每 token 890 字节，约为 V4-Flash 的四分之一</td>
<td>跨层复用和 FP4 降低活跃全局缓存的显存开销</td>
</tr>
<tr>
<td>持久化前缀缓存的体积</td>
<td>约为 V4-Flash 的八分之一</td>
<td>在压低全局 KV 开销的同时，局部 SWA KV 也移出了持久化缓存</td>
</tr>
<tr>
<td>单 token Decode FLOPs</td>
<td>报告中从 4K 扩到 1M，上升约 25%</td>
<td>这是报告按精度加权的算量估计。延迟还要考虑缓存读写和并行通信</td>
</tr>
</tbody>
</table>

以 100 万 token 为例，按 890 字节/token 估算，全局 KV 约为 890 MB（十进制）。这是全局 KV 的量级估算。要换算每张卡的预算，还得看全局 KV 怎样在设备之间切分或复制，再计入局部 KV、分配粒度和其他运行时缓冲。读缓存压缩数字时，先确定比较对象是活跃 HBM 中的全局 KV，还是跨请求保留在 SSD 或主机内存中的持久化前缀。[技术报告，引言与图 2](https://arxiv.org/html/2609.19969v1#S1)

## 5. 从模型结构读到算子接口

CED 改了张量的生产者，CSA2 让跨层缓存与索引变成可复用对象，SWA Replay 又让缓存命中路径和缺失路径不同。落到推理框架，需要把共享全局 KV、索引池和每层局部 KV 的生命周期分别记录。落到算子，需要检查每种 CSA2 模式究竟读哪些张量，再判断 Q 投影、Attention 或输出投影之间有哪些中间结果可以融合。

DeepGEMM 的公开更新提供了 `v41f_qkv_lora` 和 `v41f_wv_o_proj` 等实验解码算子，可以用来核对模型与算子交接的张量。评估性能时，将缓存压缩、算子融合和回放分开测：分别看常驻空间、中间读写和额外计算，不能把三者的收益混算成一个数字。[DeepGEMM PR #525](https://github.com/deepseek-ai/DeepGEMM/pull/525)

回到开头的代码 Agent：下一轮主要复用命中前缀的全局 KV；如果局部滑窗状态没保住，可以用短窗口补算，新增的工具结果则仍需处理。这里省掉的是部分缓存空间和重复计算，不是跳过整个前缀及其后的所有工作。
