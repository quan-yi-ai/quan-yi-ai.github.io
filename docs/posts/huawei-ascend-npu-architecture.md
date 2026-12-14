---
title: "华为昇腾 NPU 架构详解"
description: "沿昇腾 910、910B、910C 与 950 的计算和访存路径解读 NPU 架构，并比较 960 路线图与 NVIDIA 单卡规格。"
tags: [hardware-communication, operators]
sidebar: false
aside: right
outline: [2, 4]
pageClass: asb-reading
editLink: false
lastUpdated: false
---

<div class="asb-story-header">
  <div class="asb-story-breadcrumb"><a href="./index.md">← 返回文章列表</a></div>
  <h1 id="huawei-ascend-npu-architecture" tabindex="-1">华为昇腾 NPU 架构详解</h1>
</div>

Atlas A2 上的昇腾 910B 可以作为理解后续架构的起点。以 910B2 为例，Cube 和 Vector 都在同一颗计算裸片上，这颗裸片连接 64 GB HBM。到了 Atlas A3 的 910C，两颗计算裸片装进同一个封装，各自连接 64 GB HBM。规格表里的 128 GB 是两边合计；如果一个算子只跑在其中一颗裸片上，估算访存性能时就不能直接用整个封装的带宽。到了 950，数据搬运的变化进一步延伸到 AI Core 内部：Cube 算完一个 tile 后，可以通过新增的片上路径把结果交给 Vector，不必先写回全局内存再读回来。

## 1. 昇腾 910 系列的芯片封装

2019 年发布的初代 910 把一颗计算裸片、一颗 I/O 裸片和四组 HBM2 放在同一封装里。计算裸片上有 32 个 Ascend-Max Core、16 个 Arm CPU 核，以及视觉预处理单元和末级缓存（LLC）；网状片上互联（NoC）把这些部件连起来。每个 Ascend-Max Core 内有 1 个 Cube 和 1 个 Vector，因此一颗计算裸片共有 32 个 Cube 和 32 个 Vector。四组 HBM2 在计算裸片之外，合计带宽为 1.2 TB/s。256 TFLOPS FP16、512 TOPS INT8 和发布时给出的最大 310 W，都只对应初代 910。[华为研究刊物](https://www-file.huawei.com/admin/asset/v1/pro/view/6ca306adab0a4852bacffce25f5573ec.pdf#page=114) · [华为 2019 年报](https://www-file.huawei.com/-/media/corporate/pdf/annual-report/annual_report_2019_cn.pdf?la=zh#page=36)

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 760px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：初代昇腾 910 SoC"><img width="760" height="387" src="../public/images/figures/huawei-ascend-npu-architecture/ascend-910-soc.png" alt="初代昇腾 910 SoC" loading="lazy" /></button></div>
  <figcaption><strong>图 1｜初代 910 的 SoC 结构。</strong> Ascend-Max Core 经片上互联访问 AI LLC 和内存控制器；图四周的 HBM 位于同一封装里，但不在计算裸片上。 <a href="https://www-file.huawei.com/admin/asset/v1/pro/view/6ca306adab0a4852bacffce25f5573ec.pdf#page=114">华为架构资料</a></figcaption>
</figure>
</div>

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 488px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：初代昇腾 910 封装布局"><img width="488" height="525" src="../public/images/figures/huawei-ascend-npu-architecture/ascend-910-package.png" alt="初代昇腾 910 封装布局" loading="lazy" /></button></div>
  <figcaption><strong>图 2｜初代 910 的封装布局。</strong> 中间是计算 Chiplet，上方是 I/O Chiplet，HBM 分布在两侧。图中的 Dummy 不是计算单元。 <a href="https://www-file.huawei.com/admin/asset/v1/pro/view/6ca306adab0a4852bacffce25f5573ec.pdf#page=114">华为架构资料</a></figcaption>
</figure>
</div>

### 910B 与 910C：从单裸片到双裸片

Atlas A2 的 910B 与 Atlas A3 的 910C，核内架构和芯片封装要分开看。两者在 [CANN 型号表](https://www.hiascend.com/en-sg/document/detail/en/AscendFAQ/ProduTech/productform/hardwaredesc_0001.html)里的 NPU 架构编号都是 2201。以 [910B2](https://arxiv.org/html/2604.03298v2#S6) 为例，一颗计算裸片有 24 个 Cube、48 个 Vector，配 64 GB HBM。910C 封装里的每颗裸片，在这三项规格上和这个 910B2 配置相同；不同的是，910C 在一个封装里放了两颗计算裸片，并加入了裸片间互联。规格相同不等于裸片设计完全相同。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 880px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：昇腾 910C 双计算裸片与内存互联"><img width="880" height="515" src="../public/images/figures/huawei-ascend-npu-architecture/ascend-910c-dual-die.png" alt="昇腾 910C 双计算裸片与内存互联" loading="lazy" /></button></div>
  <figcaption><strong>图 3｜一颗 910C 的封装内部。</strong> 图里左右两块都标成「Ascend 910C Die」，是同一颗 910C 内的两颗计算裸片，并不是左右各一颗 910B 芯片。这张图也不能用来判断每颗裸片是不是直接沿用了 910B 的设计。两边各连 64 GB HBM，本地带宽各为 1.6 TB/s；中间是封装内互联，单向 270 GB/s。上方灵衢标的是每颗裸片单向 196 GB/s，两颗合计 392 GB/s；别把它和图中央单向 270 GB/s 的裸片间互联加在一起。下方 RDMA 也是封装对外的路径。<a href="https://arxiv.org/html/2506.12708v2#S3.F3">华为 CloudMatrix384 报告，图 3</a>（CC BY 4.0）</figcaption>
</figure>
</div>

CloudMatrix384 的一颗 910C 共计 48 个 Cube、96 个 Vector 和 128 GB HBM。两颗裸片各读本地 HBM 时，带宽合计最高为 3.2 TB/s；如果只有一颗裸片在工作，就不能用这个总带宽估它的访存时间。如果两颗都参与，还得看输入或中间结果是否要跨裸片搬运。

## 2. AI Core 内部的计算与搬运

以矩阵乘加为例，输入 tile 先放进 L0A 和 L0B，Cube 计算后把累加结果留在 L0C。如果后面还有激活、归约或类型转换，通常由 Vector 处理，数据放在统一缓冲区（片上 UB）里。Scalar 负责地址、循环和指令控制。搬运由 MTE 完成，包括全局内存（GM）与片上缓冲区之间、以及指定缓冲区之间的数据传输；Cube 的输出则可经 FixPipe 转换格式或量化，再写到支持的位置。L1 Buffer 和片上 UB 是算子显式组织数据的缓冲区，L2 Cache 则不靠算子以同样的方式管理。[CANN 硬件架构](https://www.hiascend.com/doc_center/source/zh/canncommercial/80RC3/developmentguide/opdevg/Ascendcopdevg/atlas_ascendc_10_0008.html)

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 668px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：CANN 分离式 AI Core"><img width="668" height="653" src="../public/images/figures/huawei-ascend-npu-architecture/cann-220x-ai-core.png" alt="CANN 分离式 AI Core" loading="lazy" /></button></div>
  <figcaption><strong>图 4｜910B 和 910C 的 220x AI Core 数据通路。</strong> 上半部分按 GM → L1 → L0A/L0B → Cube → L0C 追；下半部分按 GM → 片上 UB → Vector 追。图中 AIC、AIV 分别有自己的 Scalar 和代码段。这张 CANN 图只画核内的数据通路，不区分 910B 单计算裸片与 910C 双计算裸片。 <a href="https://www.hiascend.com/doc_center/source/zh/canncommercial/80RC3/developmentguide/opdevg/Ascendcopdevg/atlas_ascendc_10_0008.html">CANN 硬件架构</a></figcaption>
</figure>
</div>

把矩阵乘法接上逐元素激活，Cube 算完一个 tile 后，Vector 要拿到这个 tile 才能继续。在 910B 和 910C 的 220x 上，典型的交接方式是 FixPipe 先写回 GM，AIV 再把结果搬进片上 UB。流水和 Double Buffer 可以让不同 tile 的搬运和计算并行，但同一个 tile 必须先写完，Vector 才能读。这里的 UB 是 Unified Buffer；到了卡间互联，UB 指的是灵衢 UnifiedBus。

这条写回再读入的路径，是下一节用来对照 950 的基线。两代都要等 tile 计算完成，区别在于交接时是否还要绕经全局内存。

## 3. 昇腾 950 的片上数据通路

先沿用上一节的 GEMM 加激活。950 仍把 Cube 和 Vector 分开，但在它们之间增加了片上路径。与此同时，950PR 和 950DT 用同一种计算裸片，配不同的内存：PR 的 HiBL 1.0 面向 Prefill 和推荐；DT 的 HiZQ 2.0 面向 Decode 和训练。两款都增加了低精度矩阵格式和向量计算能力，也支持 SIMD 与 SIMT。SIMT 经 DCache 访问 GM，外部访存事务按 128 B 进行；片上地址对齐另有要求，例如 UB、L1 是 32 B，L0A、L0B 是 512 B。[华为 950 芯片披露](https://www.huawei.com/cn/news/2025/9/hc-xu-keynote-speech)

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 842px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：CANN 351x AIC 与 AIV"><img width="842" height="771" src="../public/images/figures/huawei-ascend-npu-architecture/cann-351x-ai-core.png" alt="CANN 351x AIC 与 AIV" loading="lazy" /></button></div>
  <figcaption><strong>图 5｜CANN 351x 的 AIC/AIV 数据通路。</strong> 上半是 AIC：L0C 经 FixPipe 可以往下送到 AIV 的片上 UB；下半是 AIV：SIMD 和 SIMT 有各自的寄存器路径。图中央的 SSBuffer 用于核间通信。 <a href="https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/900/programug/Ascendcopdevg/atlas_ascendc_10_00065.html">CANN 硬件架构</a></figcaption>
</figure>
</div>

950PR 和 950DT 对应的 CANN 架构版本是 3510，AIC 和 AIV 的配比为 1:2。相对 220x，除了片上 UB 与 L1 之间增加通路，L0C 的结果也能经 FixPipe 直接进入 AIV 的 UB。于是，同一个 GEMM 结果可以不经 GM 就交给 Vector 做激活。拿一个 128 × 128 的 BF16 tile 算，写一次、再读一次是 **2 × 128 × 128 × 2 B = 64 KiB** 的逻辑访存。省掉的正是这两趟搬运；实际少读写多少 HBM，还要看缓存命中和数据布局。[CANN 351x 硬件架构](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/900/programug/Ascendcopdevg/atlas_ascendc_10_00065.html)

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 860px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：昇腾 950 芯片封装与数据通路"><img width="860" height="408" src="../public/images/figures/huawei-ascend-npu-architecture/ascend-950-package.png" alt="昇腾 950 芯片封装与数据通路" loading="lazy" /></button></div>
  <figcaption><strong>图 6｜昇腾 950 的封装。</strong> 中间两块是 AI die，包含 AI Core、L2 和内存控制器；最外侧是两块 I/O die，负责 PCIe 和灵衢等对外接口。计算侧经 Memory Interface 访问本地封装内存，die 之间用 D2D Clink 相连。白皮书将它们作为统一内存访问的整体描述；950PR 封装 8 个内存模块，950DT 封装 4 个。图 5 讲的是单个 AI Core 里的数据通路，图 6 则把它放回整颗芯片。<a href="https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf#page=12">华为《昇腾 950 NPU 架构白皮书》图 3-1</a></figcaption>
</figure>
</div>

## 4. 已公开的硬件规格

同一个带宽数字，可能是在说片上内存、裸片间互联，也可能是在说卡间通信。先用这张表查公开规格，下面再按算力、内存和卡间互联分别与 NVIDIA 对照。

| 对象与口径 | 计算峰值 | 内存规格 | 互联或功耗 |
| --- | --- | --- | --- |
| 初代 Ascend 910，单芯片 | FP16 256 TFLOPS；INT8 512 TOPS | 4 组 HBM2，合计 1.2 TB/s | 最大 310 W，按发布口径 |
| [Atlas 800T A3](https://e.huawei.com/cn/products/computing/ascend/atlas-800t-a3)，8 模组 910C 服务器 | 整机 FP16 最高约 6.0 PFLOPS | 单模组 128 GB，整机 1,024 GB；单模组 3.2 TB/s 是两颗裸片的本地带宽合计 | 模组对外互联双向 784 GB/s；不是封装内的裸片间互联 |
| [Atlas 350](https://www.hiascend.com/zh/hardware/accelerator-card)，单张 950PR PCIe 卡 | FP16/BF16 425 TFLOPS；mxFP8/HiF8 804 TFLOPS；mxFP4 1,561 TFLOPS | 112 GB HBM，1.4 TB/s，支持 ECC | 2 卡直连每卡双向 424 GB/s；4 卡全互连每卡双向 318 GB/s；板卡 ≤600 W |
| Ascend 950PR，单芯片最高配置 | Cube：FP16/BF16 432；FP8 类 865；MXFP4 1,730 TFLOPS | 最高 128 GB、1.6 TB/s | 灵衢芯片接口合计双向 2,016 GB/s |
| Ascend 950DT，单芯片最高配置 | Cube：FP16/BF16 486；FP8 类 973；MXFP4 1,946 TFLOPS | 最高 144 GB、4.0 TB/s | 灵衢芯片接口合计双向 2,016 GB/s |

白皮书的 **2,016 GB/s** 是 950 芯片对外灵衢接口的双向总值，出框速率还受光模块限制。Atlas 350 的 **424 GB/s** 则是两张板卡直连时每张卡的双向带宽；四卡全互联降到每卡 318 GB/s。做 Roofline 用实际配置的本地 HBM 带宽；估 All-to-All 用实际端口、拓扑和有效链路带宽。

华为在 2026 年公布昇腾 950 超节点已规模商用，并展示过 **1,024 卡**的实机配置。这个状态不能反推出每个 950DT 板卡 SKU 都已出货，也不应把超节点的全局统一寻址空间记成每卡 HBM。[Atlas 950 实机公告](https://www.huawei.com/cn/news/2026/7/atlas-950-superpod)

950PR 和 950DT 的 Cube→Vector 片上通路相同，区别主要在内存。按最高配置，DT 的内存带宽是 PR 的 2.5 倍；如果算子的瓶颈是读权重或 KV，这项差别比矩阵峰值更值得先看。

## 5. 昇腾 960 的路线图

华为在 2026 年全联接大会公布：**960DT 计划 2027 年第一季度就绪，960PR 计划第三季度就绪**。两款的 FP8 峰值目标都是 2 PFLOPS，但 **960PR 的 FP4 是 960DT 的 2 倍（8 对 4 PFLOPS），960DT 的内存带宽是 960PR 的 4 倍（9.6 对 2.4 TB/s）**。这是芯片路线图，不能当成交付日期或量产板卡规格。[华为大会新闻稿](https://www.huawei.com/cn/news/2026/9/hc-wang-keynote) · [现场路线图照片](https://cdn3.ldstatic.com/original/4X/5/e/4/5e40b7b1ee0aad107114aaa30d3c3e0cbb3ffc56.jpeg)

同期发布的 **Atlas 960E SuperPoD** 是系统，使用灵衢和 Hi-ONE（NPO，近封装光学）连接最多 **4,096 颗 NPU**，公布的整套系统规格是最高 **FP8 8 EFLOPS、FP4 16 EFLOPS，HBM 容量 1 PB**，均为整套超节点的指标。在能核实的华为公开材料里，未见可与 351x 图逐项对照的 960 核内数据通路图。[Atlas 960E 超节点发布](https://www.huawei.com/en/news/2026/9/hc-ascend960-supernode)

## 6. 与 NVIDIA 的规格参照

### 单卡看具体指标

#### 理论算力

表中统一用 **PFLOPS**。矩阵算力优先对比华为 **Cube** 与 NVIDIA **非稀疏 Tensor Core**。Hopper 的官方稀疏峰值按其口径折半；B200 的 FP16、FP8 用 HGX 八卡稀疏峰值折半再除以 8，FP4 用官方非稀疏值除以 8。Atlas 800T A3 的单处理器数值按官方八处理器整机峰值折算，Atlas 350 为板卡标称值。960 两行是发布会目标，未按 950 白皮书的方式拆分计算单元。

| 型号 | FP16 / BF16 | FP8 类 | FP4 类 |
| --- | --- | --- | --- |
| 初代 Ascend 910 | 0.256（FP16） | 未列 | 未列 |
| 910C（Atlas 800T A3，按整机折算） | 约 0.75（FP16） | 未列 | 未列 |
| Atlas 350（950PR 板卡标称） | 0.425 | 0.804（mxFP8 / HiF8） | 1.561（mxFP4） |
| Ascend 950PR（Cube 最高） | 0.432 | 0.865（HiF8 / MXFP8 / FP8） | 1.730（MXFP4） |
| Ascend 950DT（Cube 最高） | 0.486 | 0.973（HiF8 / MXFP8 / FP8） | 1.946（MXFP4） |
| Ascend 960DT（路线图） | 未列 | 2（FP8） | 4（FP4） |
| Ascend 960PR（路线图） | 未列 | 2（FP8） | 8（FP4） |
| A100 80 GB SXM | 0.312 | 不支持 | 不支持 |
| H100 / H200 SXM | 约 0.99 | 约 1.98（FP8） | 不支持原生 FP4 Tensor Core |
| B200 SXM | 2.25 | 4.5（FP8） | 9（NVFP4） |

950DT 最高配置的 **FP16/BF16 和 FP8 矩阵峰值分别约为 H100 / H200 SXM 的 49%**。华为另列的 DT **Cube + Vector** 合计值是 0.547、1.034、2.007 PFLOPS，不拿它们和只统计 Tensor Core 的峰值相比。Atlas 350 标称值与白皮书中一款 PR 配置的 Cube + Vector 总值相同，板卡页未单独拆分。MXFP4 和 NVFP4 也只宜比较标称数量级；模型精度与实际吞吐需要分别实测。[昇腾 950 架构白皮书 表 3-1](https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf#page=13) · [A100](https://www.nvidia.com/en-us/data-center/a100/) · [H100](https://www.nvidia.com/en-us/data-center/h100/#specifications) · [H200](https://www.nvidia.com/en-us/data-center/h200/) · [NVIDIA HGX](https://www.nvidia.com/en-us/data-center/hgx/)

#### 设备内存与卡间互联

做 Decode 时，读取模型权重和 KV 靠的是本地 HBM 带宽。到了张量并行的集合通信，或 MoE 要把 token 发给其他卡上的专家时，才轮到卡间链路决定数据能多快送到。两个指标都以 GB/s 或 TB/s 表示，衡量的不是同一趟搬运。

| 型号 | 设备内存（容量与类型） | 内存带宽 | 卡间互联标称值 |
| --- | --- | --- | --- |
| 初代 Ascend 910 | 4 组 HBM2 | 1.2 TB/s | 未列同口径值 |
| 910B2（Atlas A2，本文引用配置） | 64 GB HBM（代际未注明） | 未列同配置标称值 | 未列同口径值 |
| 910C（CloudMatrix384 双裸片封装） | 128 GB HBM（每裸片 64 GB，代际未注明） | 3.2 TB/s 合计 | 封装对外灵衢 392 GB/s 单向；非裸片间互联 |
| Atlas 350（950PR） | 112 GB HBM | 1.4 TB/s | 灵衢双向 318 GB/s（四卡）、424 GB/s（两卡） |
| Ascend 950PR（芯片最高配置） | 128 GB HiBL 1.0 | 1.6 TB/s | 芯片灵衢接口合计双向 2,016 GB/s |
| Ascend 950DT（芯片最高配置） | 144 GB HiZQ 2.0 | 4.0 TB/s | 芯片灵衢接口合计双向 2,016 GB/s |
| Ascend 960DT（路线图） | 288 GB HBM（代际未注明） | 9.6 TB/s | 不直接比：路线图未交代方向及汇总口径 |
| Ascend 960PR（路线图） | 192 GB（内存型号未注明） | 2.4 TB/s | 不直接比：路线图未交代方向及汇总口径 |
| A100 80 GB SXM | 80 GB HBM2e | 2.039 TB/s | NVLink 600 GB/s |
| H100 SXM | 80 GB HBM3 | 3.35 TB/s | NVLink 900 GB/s |
| H200 SXM | 141 GB HBM3e | 4.8 TB/s | NVLink 900 GB/s |
| B200 SXM | 180 GB HBM3e | 最高 8.0 TB/s | NVLink 1.8 TB/s |
| B300 SXM（HGX B300） | 288 GB HBM3e | 最高 8.0 TB/s | NVLink 1.8 TB/s |
| Rubin（Vera Rubin NVL72，单 GPU） | 288 GB HBM4 | 19.2 TB/s | NVLink 3.0 TB/s |

**以 950DT 为例：** HBM 容量与 H200 接近，带宽比 H200 低约 17%，约为 B200 标称上限的一半。卡间互联列分别采用芯片接口、板卡拓扑或每 GPU NVLink 的标称值。比 All-to-All 时还要对齐拓扑、方向和消息大小。[昇腾 950 架构白皮书 表 3-1](https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf#page=14) · [NVIDIA HGX 硬件规格](https://docs.nvidia.com/reference-architectures/hgx-ai-factory-h100-h200-b200/components) · [A100 80 GB 规格](https://www.nvidia.com/en-us/data-center/a100/) · [华为 HiBL 与 HiZQ 说明](https://www.huawei.com/cn/news/2025/9/hc-xu-keynote-speech)

按已公布的规格，**960DT 的 2 PFLOPS FP8 目标接近 H200 的约 1.98 PFLOPS 非稀疏峰值**。960DT 的 9.6 TB/s 内存带宽目标比 B200、B300 的 HGX 标称上限高 20%，是 NVL72 配置下单颗 Rubin 的一半。Rubin 架构资料另给出最高 22 TB/s，表中采用 NVL72 产品页的单 GPU 数值。960DT 仍是路线图规格，不能据此推算同一模型的实际吞吐。[NVIDIA HGX B300](https://docs.nvidia.com/reference-architectures/hgx-ai-factory/components#nvidia-hgx-b300-baseboard) · [Vera Rubin NVL72](https://www.nvidia.com/en-gb/data-center/vera-rubin-nvl72/) · [Rubin 架构](https://developer.nvidia.com/blog/inside-nvidia-rubin-gpu-architecture-powering-the-era-of-agentic-ai)

#### HBM 代际与昇腾 950 的两种内存

表里的带宽是整颗加速器的内存带宽。要看它是怎么来的，可以先算单堆栈：数据位宽 × 每个数据引脚的速率 ÷ 8。整颗芯片还要看接了几个堆栈，以及内存控制器实际把接口跑在什么速率。

**HBM2e、HBM3、HBM3e、HBM4 的主要区别**可以沿着位宽和引脚速率来看。HBM2e 到 HBM3，单堆栈的数据位宽仍是 1,024 位，但 HBM3 把通道从 8 个拆成 16 个，并提高了每引脚速率。以 SK hynix 的产品为例，HBM2e 的 3.6 Gb/s 对应单堆栈约 460 GB/s，HBM3 的 6.4 Gb/s 对应约 819 GB/s。HBM3e 保留 1,024 位接口，继续提速，美光的产品达到每堆栈 1.2 TB/s 以上。HBM4 则把接口拓宽到 2,048 位，即使引脚速率相同，单堆栈理论带宽也可以翻倍。这些是单堆栈的规格示例，不能和表里的整颗芯片带宽直接比较。[SK hynix：HBM2e 与 HBM3](https://news.skhynix.com/en/the-story-of-sk-hynixs-hbm-development/) · [美光 HBM3e](https://www.micron.com/products/memory/hbm/hbm3e) · [美光 HBM4](https://sg.micron.com/products/memory/hbm/hbm4)

**HiBL 1.0 和 HiZQ 2.0** 是华为为昇腾 950 公布的两种自研高带宽内存方案，不是 HBM 标准代际的别名。950PR 用 HiBL 1.0，在 Prefill 和推荐场景里更重视内存成本，芯片最高配置是 128 GB、1.6 TB/s；950DT 用 HiZQ 2.0，在 Decode 和训练中更重视供数速度，最高配置是 144 GB、4.0 TB/s。比如读权重和 KV 卡在显存带宽时，DT 多出来的带宽比多出来的容量更直接。不能反过来根据 1.6 或 4.0 TB/s，就把其中一款归到 HBM2e、HBM3e 或 HBM4。

### 华为发布会上对标的是整套系统

华为在 **2025 年全联接大会**上用当时规划的 **8,192 卡 Atlas 950 SuperPoD** 对比 NVIDIA **NVL144**，并把 **NVL576** 列作另一参照。NVIDIA 后续把 NVL144 和 NVL576 都列为 **Vera Rubin Ultra** 的 NVLink 扩展选项。华为会上所说的倍数是不同规模系统的总规格对照，不是同卡数、同模型的基准，更不是一颗 950DT 对一颗 Rubin。后面展示的 1,024 卡 950 实机、公布的 4,096 卡 960E，也都要按各自配置读。[华为 2025 年发布会](https://www.huawei.com/cn/news/2025/9/hc-xu-keynote-speech) · [NVIDIA Rubin Ultra 系统说明](https://developer.nvidia.com/blog/nvidia-vera-rubin-pod-seven-chips-five-rack-scale-systems-one-ai-supercomputer)
