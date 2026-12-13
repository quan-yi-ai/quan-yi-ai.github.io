---
title: MFlashKV 中的 Co-design
description: MiniMax M4 如何提前两层选块、对齐 4 KiB KV 页，并用 GPU 发起的异步 I/O 把读盘与解码计算重叠。
sidebar: false
aside: right
outline: [2, 3]
pageClass: asb-reading
editLink: false
lastUpdated: false
tags: [inference, model-architecture, hardware-communication]
---

<div class="asb-story-header">
  <div class="asb-story-breadcrumb"><a href="./index.md">← 返回文章列表</a></div>
  <h1 id="mflashkv" tabindex="-1">MFlashKV 中的 Co-design</h1>
</div>

多轮工具调用期间，生成可以暂停，历史 KV 仍需保留；否则恢复解码时就要重算前缀。KV 超出显存容量后，问题是如何卸载到 SSD，同时不把读盘延迟放进解码关键路径。

对于从 SSD 取 KV 的层，MFlashKV 让模型提前两层选好注意力要用的块，并让每个块正好占 4 KiB。GPU 计算中间层时，推理框架只从 SSD 读回显存里没有的块。这就是模型与存储的协同设计（model–storage co-design）。

## 1. 多轮生成中的 KV 容量压力

每次工具返回的内容都会接进上下文，留下更多 KV。单个请求停下来等结果时，其他请求还在生成；并发一高，显存就要同时容纳正在用的和暂时用不到的历史。

<figure class="asb-figure" style="--asb-figure-width: 550px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：KV 容量与解码速度的取舍"><img width="1314" height="664" src="../public/images/figures/mflashkv/figure-01.png" alt="KV 容量与解码速度的取舍" loading="lazy" /></button></div>
  <figcaption><div align="center"><strong>图 1｜KV 容量与解码速度的取舍。</strong> 横轴是不同存储层能容纳的 KV 规模，纵轴是相对的单 token 生成速度。这张图展示的是设计目标，不是实测结果。 <span>（配图：MiniMax《MFlashKV》，arXiv:2612.09588）</span></div></figcaption>
</figure>

M4 的稀疏注意力将历史按 16 个 token 分块，Indexer 的块选择参数为 `k=128`。MFlashKV 把 sink blocks（注意力汇点对应的 KV 块）和 local blocks（当前解码位置附近的 KV 块）固定留在 HBM；只有入选且未命中 HBM 的历史块才需要读 SSD。稀疏选择改变的是本次的读取范围，不会因为某块这次没入选就删除其 KV。

## 2. 按需读盘的延迟

冷 KV 放到 SSD 后，显存腾出来了，但注意力用到的块得先搬回来。就算只缺几页，这一层也得等最后一页到齐。远端 SSD 比本地盘多一次网络往返，所以更难赶上。

如果等到目标层选完块才发起读取，该层的注意力就得等 SSD。要把读盘和计算重叠，框架得更早知道目标层会用哪些块。

提前取得块号也不等于整段时间都能用来读盘：Indexer 和缓存规划先运行，I/O 引擎拿到去重后的缺块列表后才能提交读取。

一种办法是拿较早那层的中间结果猜一批块，先发读请求；真正到了目标层，再重新选一次，缺什么补什么。猜对也省不掉第二遍选块，猜漏还得等补读。直接把猜出来的块当作最终结果也不行：未经适配的索引器会漏掉长文本检索所需的内容。

<figure class="asb-figure" style="--asb-figure-width: 660px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：提前选块的漏选比例和检索得分"><img width="1304" height="688" src="../public/images/figures/mflashkv/figure-05.png" alt="提前选块的漏选比例和检索得分" loading="lazy" /></button></div>
  <figcaption><div align="center"><strong>图 5｜对照漏选比例与检索得分。</strong> 左图横轴是相对目标层原本选块的漏选比例，纵轴是累计层占比；右图是未经训练直接使用这些块的检索得分。粉色 2-M 取的是目标层前两层进入 MoE 前的状态。</div></figcaption>
</figure>

MFlashKV 改了 Indexer 的输入：目标层直接用提前选出的块，不再选第二遍。

## 3. 提前两层选块

以第 32 层为例：它的 Indexer 读取第 30 层注意力之后、MoE 之前的残差，选出第 32 层实际使用的 Top‑K 块。框架拿这份结果查缓存、预取缺块。第 32 层不再重算选块，注意力计算仍使用本层的 Q 和 KV。

<figure class="asb-figure" style="--asb-figure-width: 680px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：选块、取回与注意力的时间线"><img width="1517" height="382" src="../public/images/figures/mflashkv/figure-08.png" alt="选块、取回与注意力的时间线" loading="lazy" /></button></div>
  <figcaption><div align="center"><strong>图 8｜第 32 层的预取时间线。</strong> 第 30 层做完注意力后，Indexer 和缓存规划与这一层的 MoE 重叠。第 31 层计算时，SSD 读取第 32 层要用的 KV。第 32 层开始计算注意力时，如果还有块没取回，就得等。总共可用的是第 30 层的 MoE 加第 31 层整层的计算时间，不是两整层。</div></figcaption>
</figure>

Indexer 改用前两层的输入后，要用注意力权重监督它的打分。索引分支的辅助损失只更新该分支，不向主干或共享 RMSNorm 参数反传梯度。第 0、1 层没有前瞻来源，仍用本层输入选块，KV 留在 HBM。第 2–5 层虽然能提前选块，但取的是前四个稠密层的残差，没有专家并行的 All-to-All 通信供 Indexer 重叠；第 2–4 层的读盘窗口也更短，因为中间隔的还是一个稠密层。

## 4. FP4 索引与 4 KiB KV 布局

沿序列做池化的是 Indexer 的键，不是注意力读取的 KV。四个相邻索引键合成一个，扫描项数变为原来的四分之一。直接平均会削弱少数高相关键，Softmax Pool 用学习到的权重保留这些信号。

<figure class="asb-figure" style="--asb-figure-width: 720px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：FP4 索引与 FP8 KV 的不同用途"><img width="1517" height="606" src="../public/images/figures/mflashkv/figure-09.png" alt="FP4 索引与 FP8 KV 的不同用途" loading="lazy" /></button></div>
  <figcaption><div align="center"><strong>图 9｜索引键和 KV 的存储布局。</strong> 上半是显存中用于选块的索引，下半是注意力使用的 KV。两处的 4,096 B 含义不同：上面是压缩前的 FP16 索引，下面是实际读入的 FP8 KV。</div></figcaption>
</figure>

**上半图：先把四个索引键变成一个。** 每块 16 个键，分成四组。每层学习一个打分向量（探针），它与组内四个键分别做缩放点积；再用 Softmax 把四个分数变成加起来为 1 的权重，按这些权重合成一个代表键。这样每块只需扫描四个代表键。

每个代表键有 128 维，FP4 每维半字节，再加 8 B 缩放数据，合计 72 B。一个块从原来的 **16 × 128 × 2 B（FP16）= 4,096 B**，缩到 **4 × 72 B = 288 B**。选块时，索引器用当前 token 生成的 16 个索引查询头，与这四个代表键两两打分，取 64 个分数中的最大值作为块分数。这里的 Softmax 用来合成索引键，不是注意力计算的归一化。

**下半图：16 个 token 占一页。** 注意力层为每个 token 存一个 256 维共享向量：K 用全 256 维（前 64 维使用旋转位置编码 RoPE），V 直接复用后 192 维，不另存一份。FP8 每维 1 B，16 × 256 × 1 B = 4,096 B，正好 4 KiB。一个模型块对应一个显存槽，也正好对应一次 4 KiB 读取，同一个缺失的块不会重复发读请求。这是 MFlashKV 的对齐设计，不是所有 NVMe 盘都只支持 4 KiB 读取。

## 5. 显存缓存与预热

<figure class="asb-figure" style="--asb-figure-width: 735px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：选块、查缓存、读盘与注意力的路径"><img width="1517" height="455" src="../public/images/figures/mflashkv/figure-06.png" alt="选块、查缓存、读盘与注意力的路径" loading="lazy" /></button></div>
  <figcaption><div align="center"><strong>图 6｜远端 SSD 的读请求和数据怎么走。</strong> 左边是推理 GPU，右边是 SSD 池，两块网卡（NIC）分别连着推理节点和存储节点。</div></figcaption>
</figure>

**GPU 先确定缺的是哪块。** 索引器选出 1、4、6。缓存规划器在 GPU 显存（HBM）查到 1 和 6，只为块 4 分配显存并发起读取。索引和常用块都在左边，命中块不走网卡。

**命令从左往右。** GPU 的 I/O 引擎驱动本地网卡，通过网络和存储端网卡把命令写到 NVMe 提交队列，再通知 SSD 控制器取命令。SSD 把第 4 块写到右侧的暂存槽，然后在完成队列登记。右边的暂存区只暂存正在读取的数据，整段历史仍在盘上。

**数据从右往左。** GPU 确认完成后，通过两端网卡把暂存的 4 KiB 页取回预留的 HBM 槽；块 4 到了之后，注意力才能读 1、4、6。发命令和搬数据都不需要 CPU 逐笔处理，但仍要经过网卡、SSD 控制器和暂存区。

每张解码 GPU 用共享 LRU 缓存历史块；固定驻留的 sink blocks 和 local blocks 不参与淘汰。local blocks 包括尚未填满的 tail block（序列尾块），新 token 的 KV 继续追加到这个块里，凑成完整块后才可写回 SSD。Prefill 结束时，从本轮新计算的 token 中取最后至多 512 个查询，将它们选过的历史块取并集，按每层的预热配额送到 Decode 侧。这样做不需要为已命中的前缀重跑选块，新输入不足 512 个 token 时只用已有结果。

<figure class="asb-figure" style="--asb-figure-width: 660px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：缓存预热策略与解码命中率"><img width="1404" height="636" src="../public/images/figures/mflashkv/figure-11.png" alt="缓存预热策略与解码命中率" loading="lazy" /></button></div>
  <figcaption><div align="center"><strong>图 11｜Prefill 预热如何影响 Decode 命中率。</strong> 右图的 <code>x=64</code> 是实验取点，预热用的是最后 64 个 Prefill 查询选中的块的并集；<code>16K</code> 是直接拿最近 16K 个 token 的 KV。搬的数据量接近，前者首步命中率更高。左图显示，生成多步后，解码侧逐步积累起自己的缓存，预热策略之间的差距随之缩小。</div></figcaption>
</figure>

工具调用暂停生成时，已经写回的历史 KV 不必继续占用显存。工具结果返回、开启新一轮时，Prefill 侧先从 SSD 把命中的前缀 KV 和压缩索引载入 HBM，再计算新增输入。进入 Decode 后，不搬完整历史，只按层取回缺块。

## 6. GPU 发起的异步读盘

SSD 可以用直接内存访问（DMA）自行把数据写进缓冲区，但常规路径里，仍由 CPU 往提交队列写命令、更新门铃寄存器通知 SSD，再处理完成记录。每次只读 4 KiB、请求又很多，这些每笔命令都要付的开销就容易累积。MFlashKV 改由 GPU 驱动网卡，用远程直接内存访问（RDMA）向存储节点写命令、取数据，把两端 CPU 都移出每笔读请求的路径。

<figure class="asb-figure" style="--asb-figure-width: 740px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：GPU 与远端 SSD 的异步取回流程"><img width="1517" height="798" src="../public/images/figures/mflashkv/figure-12.png" alt="GPU 与远端 SSD 的异步取回流程" loading="lazy" /></button></div>
  <figcaption><div align="center"><strong>图 12｜提交、盘内读取、取回是三段。</strong> <code>issue</code>：GPU 驱动本地网卡，经单边 RDMA 写远端提交队列（SQ），用读回和顺序约束确保命令先可见，再写门铃。SSD 自己取命令，把页写入存储端暂存槽，再登记完成队列（CQ）。这段时间 GPU 可以去算第 31 层，不用一直轮询。<code>finish</code>：第 32 层用数据前，GPU 经 RDMA 取回完成记录和数据，把页送到预留的显存槽；等所有读都确认完成才放行。CPU 不参与每笔 I/O，初始化、资源注册与恢复仍由 CPU 负责。</div></figcaption>
</figure>

把多条命令一次写进同一提交队列，只需更新一次门铃。单块远端 SSD 的 4 KiB 随机读测试中，64 条命令批量完成的中位耗时约 137 µs，单条约 66 µs。137 ÷ 64 ≈ 2.1 µs 是按页摊下来的整批开销，并不是一条读请求 2.1 µs 就能完成。[随机读对照](https://arxiv.org/html/2612.09588v1#S3.T1)

### 读盘细节：队列深度、盘内并行与跨节点拓扑

**先分清读大小、批大小与队列深度。** 在这里，每条命令读 4 KiB；批大小是一轮交给 I/O 引擎的命令数；队列深度（Queue Depth，QD）是提交端允许同时在途的命令数。图 3 的 `QD128 per job` 表示每个压测作业可以维持约 128 条在途命令；若同一块盘上有 4 个作业，提交侧合计上限约 512 条，不表示 SSD 同时执行 512 次 NAND 读取，也不保证软件每刻都把队列填满。[fio 的 iodepth 定义](https://fio.readthedocs.io/en/latest/fio_doc.html#i-o-depth)

**SSD 控制器如何并行处理请求。** SSD 控制器先从 NVMe 提交队列取命令，再通过闪存转换层（FTL）把逻辑地址映射到物理位置。不同 NAND 通道可以并行，同通道的不同裸片可以交错工作；挤在同一资源上的请求还是得排队。有多条提交队列时，轮询仲裁就是让控制器轮着从不同队列取命令，盘内如何安排通道和裸片则由固件决定。[NVMe 规范](https://nvmexpress.org/specification/nvm-express-base-specification/) · [SSD 内部并行研究](https://www-users.cselabs.umn.edu/classes/Fall-2018/csci8211/files/SSD/SSD%20Multi-Channel%20Parallelism.pdf)

<figure class="asb-figure" style="--asb-figure-width: 660px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：作业数、读取吞吐与 CPU 用量"><img width="1336" height="664" src="../public/images/figures/mflashkv/figure-03.png" alt="作业数、读取吞吐与 CPU 用量" loading="lazy" /></button></div>
  <figcaption><div align="center"><strong>图 3｜每个作业的 QD 固定为 128。</strong> 右图橙线是启用中断合并后的读取吞吐，柱子是等效 CPU 核数。每盘从四个作业加到八个时，橙线几乎不动，柱子仍在涨。</div></figcaption>
</figure>

这组测试用的是 8 块本地 SSD，读的是 4 KiB 随机页。从每盘四个作业加到八个时，读取吞吐已经饱和，整机用于这项测试的 CPU 占用却从 27.8 个等效核升到 42.4。

**前台读和后台写回分开排队。** 写回走低优先级队列，并限制在途数量，减少对解码读请求的影响。这是提交侧的优先级，盘内通道仍由 SSD 固件调度。

<figure class="asb-figure" style="--asb-figure-width: 810px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：网卡与 SSD 的两种 PCIe 拓扑"><picture data-full-figure><source media="(max-width: 640px)" srcset="../public/images/figures/mflashkv/figure-18-enlarged.png" width="1060" height="1516" /><img width="1517" height="535" src="../public/images/figures/mflashkv/figure-18.png" alt="网卡与 SSD 的两种 PCIe 拓扑" loading="lazy" /></picture></button></div>
  <figcaption><div align="center"><strong>图 18｜一台八卡服务器的两种接盘方式。</strong> (a) 和 (b) 对照的是机箱内部的 PCIe 路径，最下方把 (b) 的一组单独展开。</div></figcaption>
</figure>

**(a) 盘接在主机的存储分支。** GPU 0–7 各有配对网卡，8 块 SSD 集中接在另一条存储分支。配对网卡访问这些盘时，要从 GPU 侧的 PCIe 分支上去，经过 CPU 的 PCIe 根端口，再下到存储交换机和 SSD。这里是流量经过根端口，不是 CPU 核亲自搬数据。

**(b) 盘接到 GPU 的配对网卡侧。** 图中每组把最多四块 PCIe ×4 SSD 接到网卡侧的 PCIe 交换机。顺着橙线看，数据从 SSD 进入网卡板上的 PCIe 交换机，再经服务器的 PCIe 交换机送到配对 GPU 的显存；启用设备间直连（P2P）后，不用绕回 CPU 根端口。八组在背板和通道数够用时最多能接 32 块盘。这是部署提案。

图 6 讲的是跨节点读取，图 18 讲的是一台机器内部的 PCIe 布线。PCIe 直连能少走 CPU 根端口，但不代表图 6 的跨节点读取能跳过暂存区。

## 7. 预取效果与解码开销

图 15 固定同一批请求和 Attention 最终使用的 KV 块，比较在何时选块、何时读盘。Janus 是两遍选块的对照：猜中的块可以先读，但猜错的块可能白读，漏掉的还要补读，因此实际读盘量不一定相同。

<figure class="asb-figure" style="--asb-figure-width: 790px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：不同预取调度的解码耗时"><img width="1880" height="372" src="../public/images/figures/mflashkv/figure-15.png" alt="不同预取调度的解码耗时" loading="lazy" /></button></div>
  <figcaption><div align="center"><strong>图 15｜只提前选块，以及同时提前读盘的对比。</strong> 中图是每请求、每卸载层 8K token 配额下的解码步耗时。右图单独画出未被计算覆盖的读盘等待。</div></figcaption>
</figure>

在 8K 配额下，从只提前选块改为同时提前读盘，解码步的中位耗时从 128.6 ms 降到 84.5 ms，其中等待读盘的时间从 37.62 降到 0.86 ms/步。这里每个 Decode rank 固定 64 个请求，共运行 512 个解码步，每步接受 4 个 token。右图量的是 GPU 有多少时间在等数据，SSD 自身的读取延迟不在这张图里。[预取调度对照](https://arxiv.org/html/2612.09588v1#S8.SS3)

端到端测试另看容量。以多轮工具会话为负载，768 个并发会话的历史 KV 还能装进 HBM，MFlashKV 和全 HBM 的输出吞吐分别是 38.5K 和 38.8K token/s。加到 1,152 个会话后，全 HBM 开始淘汰旧 KV，下一轮重算前缀压满了 Prefill。SSD 还能保留这些前缀，两者的吞吐分别是 47.6K 和 2.1K token/s。这组对比量到的是前缀重算对服务容量的影响。[端到端对照](https://arxiv.org/html/2612.09588v1#S8.SS2)

对照组用的是 SGLang 的 HiCache，它在下一轮开始前把主机内存里的前缀装回显存；MFlashKV 则在解码时逐层从 SSD 读取显存里没有的 KV 块。两者既换了存储层，也换了数据取回的方式。另一个更接近的对照保留相同的前瞻与缓存策略，改用节点本地的锁页 DRAM 和 GPU 拷贝。数据路径也变了，不能把差异全归给存储介质。[对照设置](https://arxiv.org/html/2612.09588v1#S8.SS1)

把索引器直接前移，会损害长文本检索。前移和池化之后还要继续训练，检索表现才回到接近改动前的水平。图 15 能说明等待少了多少，不能回答选块变化是否影响检索质量。[质量对照](https://arxiv.org/html/2612.09588v1#S8.SS4)

## 8. MFlashKV 的完整优化流程

1. **HBM–SSD 分层。** SSD 池保留历史 KV；活跃请求的压缩索引、固定驻留块和热点 KV 留在 HBM。未写满的尾块继续在 HBM 追加。
2. **两层前瞻。** 需要从 SSD 取 KV 的目标层，其 Indexer 从前两层的 MoE 前残差计算最终 Top‑K，目标层不再重算选块，也没有预测遗漏带来的补读。
3. **压缩索引。** Softmax Pool 将四个索引键合成一个，FP4 再缩小每个键。压缩的是选块索引，不是注意力实际读取的 KV。
4. **KV 块按页对齐。** 每个 token 的共享 KV 用 FP8 存为 256 B；16 个 token 对应一个 4 KiB 页，同一个缺失的块只读一次。
5. **共享 LRU 与 Prefill 预热。** 每张解码 GPU 跨请求、跨层复用 HBM 池，用 Prefill 尾部的 Top‑K 结果预热，提交前对未命中的块去重。
6. **GPU 发起异步 RDMA–NVMe I/O。** `issue` 批量提交读请求，SSD 读取与中间层计算重叠；`finish` 在目标层开始注意力前，将完成的页取回 HBM。

预取有没有藏住读盘延迟，看最后一个缺块能否在目标层开始算 Attention 前到达 HBM。来不及就等，Attention 不会丢掉已选中的块。
