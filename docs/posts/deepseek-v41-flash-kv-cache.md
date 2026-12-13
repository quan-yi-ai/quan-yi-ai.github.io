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
</div>

代码 Agent 只生成了一行查询，工具却回了一大段日志。下一轮请求带着旧对话和新日志一起进来：新日志得做 Prefill，旧前缀如果命中就有机会少算。不过，命中全局缓存不等于每层滑窗所需的局部状态也还在。要接着生成，究竟得保留什么，又得重算什么？

DeepSeek-V4.1-Flash 在三处省开销。处理长输入时，大部分位置只跑前半部分，后半部分仍能拿到全局 KV（CED）；生成时，让多层共用压缩后的全局 KV，有的层连选中的索引也沿用（CSA2）；下次前缀命中、局部状态却缺失时，只回放最近一段补齐，不把滑窗状态全留在持久化缓存里（SWA Bounded Replay）。这三步分别改的是计算路径、缓存体积和恢复方式。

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

全局注意力包含两个问题。其一是“有哪些 KV 可读”，其二是“这个 Query 读其中哪些位置”。压缩器把若干位置映射到较少的主 KV 条目，索引器再对候选条目打分。每层注意力读取挑出的主 KV，以及该层自己的局部 SWA KV。与 V4 的 CSA 相比，CSA2 取消了相邻压缩条目的输入重叠；索引器的 K 也直接从主 KV 投影，不再走独立的压缩路径。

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

多层共用主 KV 和索引器 K，省的是缓存；沿用 Top-K 索引，省的是再次打分。Reindex 只省第一项，因此不同层仍能从同一组 KV 选出不同位置。这三种模式的注意力 Query 和本地 SWA KV 仍由各层计算。

[实际层配置](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS1)里，Encoder 的前 2 层只用 SWA，其余 18 层以 6 层为一组，每组由一个 Full 层生成按序列 2:1 压缩的 KV。Decoder 的 20 层没有沿序列压缩这条全局路径（压缩率 m=1），由首层的 Full 生成全局 KV，再跨层复用；其中四层重新打分，其余复用已有选择。这一侧节省缓存主要靠跨层共享和低精度存储，不能理解为每层都把多个 token 压成一个。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure asb-figure--source" style="--asb-figure-width: 820px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：DeepSeek CSA2 三种模式：Full、Reindex、Reuse"><img width="1832" height="620" src="../public/images/figures/paper-originals/dsk-fig4.png" alt="DeepSeek CSA2 三种模式：Full、Reindex、Reuse" loading="lazy" /></button></div>
  <figcaption><div align="center">图 2：从图下方的三项输入看差别：Reindex 复用主 KV 和索引器 K，自己算 Top-K；Reuse 连 Top-K 一起沿用。 <a style="display:inline" href="https://arxiv.org/html/2609.19969v1#S2.F4">DeepSeek-V4.1-Flash</a>。</div></figcaption>
</figure>
</div>

Decoder 另有一层候选裁剪。第一个 Full 层对可见条目打分，还用块内最大分数挑出候选块。这份候选池按 Query 生成，最多纳入 2,048 个块，每块 8 个位置，上限为 16,384 个位置。后续 Reindex 层只在这个候选池里重新打分，再选出供注意力读取的最多 512 个主 KV 条目。<strong>16,384 是候选数上限，不是 Attention 最终读取的条目数。</strong>在候选池大小固定时，后续索引层每个 Query 的打分量有上界，首个 Full 层仍会遍历全体可见候选。[技术报告，第 2.3 节及图 4、图 5](https://arxiv.org/html/2609.19969v1#S2.SS3)

## 3. SWA Bounded Replay 用短窗口换长期存储

设请求带回一个很长的旧前缀，并追加新工具结果。若全局 KV 命中，而 Encoder 的局部 SWA KV 已被回收，系统仍需要局部状态才能处理新后缀。单层窗口虽短，多层滑窗的依赖会向更早的位置传播。要完全重建末尾的状态，回放范围可能随层数扩大。

Bounded Replay 把回放限制在最近一个窗口，并把窗口之前的 SWA 依赖截断。这样恢复的是近似状态，Encoder 在不同缓存命中边界下算出的后缀状态也可能略有差异。两侧回放的触发条件不同：Encoder 只有缺状态才补算，Decoder 每次 Prefill 都要准备自己的局部 KV。

<table align="center">
<thead><tr><th scope="col">路径</th><th scope="col">触发、输入与产物</th></tr></thead>
<tbody>
<tr><td>Encoder SWA</td><td><strong>触发：</strong>命中全局前缀缓存，但缺少对应 Encoder SWA 状态<br /><strong>回放内容：</strong>旧前缀末尾的窗口，结合未缓存的新后缀<br /><strong>用途：</strong>旧窗口只重建局部 KV，复用且不覆盖已有的全局 KV；新后缀同时生成全局和局部 KV</td></tr>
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
<td>主 KV 加索引器 K 合计每 token 890 字节，约为 V4-Flash 的四分之一</td>
<td>跨层复用和 FP4 降低活跃全局缓存的显存开销</td>
</tr>
<tr>
<td>持久化前缀缓存的体积</td>
<td>约为 V4-Flash 的八分之一</td>
<td>旧版持久化缓存中 SWA 约占一半。剩下的全局 KV 进一步压到原体积约四分之一，两项合起来约八分之一</td>
</tr>
<tr>
<td>单 token Decode FLOPs</td>
<td>报告中从 4K 扩到 1M，上升约 25%</td>
<td>按 BF16、FP8、FP4 分别赋权 1、0.5、0.25，算的是等效工作量，不是时延</td>
</tr>
</tbody>
</table>

以 100 万 token 为例，按 890 字节/token 估算，全局 KV 约为 890 MB（十进制）。这是全局 KV 的量级估算。要换算每张卡的预算，还得看全局 KV 怎样在设备之间切分或复制，再计入局部 KV、分配粒度和其他运行时缓冲。读缓存压缩数字时，先确定比较对象是活跃 HBM 中的全局 KV，还是跨请求保留在 SSD 或主机内存中的持久化前缀。[技术报告，引言与图 2](https://arxiv.org/html/2609.19969v1#S1)

## 5. 从模型结构读到算子接口

CED 改了张量的生产者，CSA2 让跨层缓存与索引变成可复用对象，SWA Replay 又让缓存命中路径和缺失路径不同。落到推理框架，需要把共享全局 KV、索引池和每层局部 KV 的生命周期分别记录。落到算子，需要检查每种 CSA2 模式究竟读哪些张量，再判断 Q 投影、Attention 或输出投影之间有哪些中间结果可以融合。

DeepGEMM 的公开更新提供了 `v41f_qkv_lora` 和 `v41f_wv_o_proj` 等实验解码算子，可以用来核对模型与算子交接的张量。这里的融合减少的是算子之间读写中间张量的开销；常驻 KV 的体积仍由模型布局决定。[DeepGEMM PR #525](https://github.com/deepseek-ai/DeepGEMM/pull/525)

回到开头的代码 Agent：下一轮主要复用命中前缀的全局 KV；如果局部滑窗状态没保住，可以用短窗口补算，新增的工具结果则仍需处理。这里省掉的是部分缓存空间和重复计算，不是跳过整个前缀及其后的所有工作。
