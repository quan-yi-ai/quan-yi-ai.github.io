---
title: GPU 显存管理：从 PyTorch 显存分配到 RL 训推共卡
description: 从 RL 训推共卡的显存交接出发，区分 PyTorch 缓存、CUDA VMM 映射和数据内容。
sidebar: false
aside: right
outline: [2, 3]
pageClass: asb-reading
editLink: false
lastUpdated: false
tags: [inference, training]
---

<div class="asb-story-header">
  <div class="asb-story-breadcrumb"><a href="./index.md">← 返回文章列表</a></div>
</div>

<div id="rl-训推共卡的显存复用机制" aria-hidden="true"></div>

# GPU 显存管理：从 PyTorch 显存分配到 RL 训推共卡

后训练中，采样和训练可以轮流使用同一批 GPU。采样结束时，推理引擎的权重和 KV Cache 仍占着显存，训练进程却需要空间存放激活、梯度和优化器状态。**怎样把显存交给训练进程，又能在下一轮采样时复用已经捕获的 CUDA Graph？**

CUDA Graph 重放时会沿用捕获时记录的指针。借助 CUDA 虚拟内存管理（VMM），推理引擎可以保留这些虚拟地址，在训练期间解除映射、释放物理显存。训练结束后，引擎再把物理显存映射到原地址，写入新权重，并为下一批请求准备 KV Cache。

<div id="零、核心结论" aria-hidden="true"></div>

这套方法有两个前提。需要释放的显存必须在分配时就纳入管理，切换前还要等所有访问这些地址的 GPU 操作完成。先从 PyTorch 的显存缓存看起。

<div id="一、整体调用链" aria-hidden="true"></div>

<div id="一、四层各管什么" aria-hidden="true"></div>

## 一、从 PyTorch 到 RL 框架，谁负责显存交接？

假设一轮采样结束，推理引擎还保留着权重 Tensor，准备下一轮继续使用。PyTorch 看到的是仍在使用的存储，无法从中判断训练即将开始，也不知道哪些数据可以丢弃。要让训练进程用上这部分显存，需要四层配合。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 530px">
  <button class="asb-zoom-trigger" type="button" aria-label="放大：显存管理的四层职责"><img width="530" height="335" src="../public/images/gpu-memory-full-stack/overall-stack.svg" alt="显存管理的四层职责" loading="lazy" /></button>
  <figcaption><div align="center">图 1　RL 框架决定何时切换，推理引擎选择要释放的缓冲区，内存池管理分配，CUDA VMM 负责地址映射。</div></figcaption>
</figure>
</div>

<div id="二、pytorch-显存底层" aria-hidden="true"></div>

## 二、PyTorch 怎样分配和回收显存

删除一个 CUDA Tensor 后，为什么`nvidia-smi` 显示的显存占用没有下降？

有时，其他 Tensor 还在使用同一份存储。有时，这块显存已经空闲，PyTorch 仍把它留在缓存池中，供后续分配复用。

`torch.cuda.empty_cache()` 只能将缓存中符合释放条件的显存归还给 CUDA。要判断它有没有用，先看谁还在使用这块显存。

<div id="_2-0-从一个-tensor-开始" aria-hidden="true"></div>

<div id="_2-0-为什么删掉-x-y-还占着显存" aria-hidden="true"></div>

### 2.1 两个 Tensor 怎样共享一份存储？

```python
import torch

x = torch.empty((1024, 1024), device="cuda", dtype=torch.float32)
y = x.view(-1)
```

`torch.empty` 为 `x` 分配了 1024 × 1024 个 32 位浮点数的存储空间，共 4 MiB，初始数值未指定。`view(-1)` 把二维的 `x` 展成一维的 `y`。两个 Tensor 的形状不同，底层的字节存储（Storage）却是同一份，因此这一步无需再申请 4 MiB 显存。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 540px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：Tensor Storage 虚拟地址和物理显存的对应关系"><img width="540" height="299" src="../public/diagrams/gpu-tensor-storage.svg" alt="Tensor 元数据、共享 Storage、虚拟地址和物理显存的关系" loading="lazy" /></button></div>
  <figcaption><div align="center">图 2　执行 <code>del x</code> 只会删除变量 x，仍能通过 y 读写原来的 4 MiB 数据。</div></figcaption>
</figure>
</div>

<table align="center">
<thead>
<tr>
<th>层次</th>
<th>描述什么</th>
<th>在这个例子中意味着什么</th>
</tr>
</thead>
<tbody>
<tr>
<td>Tensor</td>
<td>形状、步幅和数据类型</td>
<td>x 和 y 用不同形状访问同一组元素</td>
</tr>
<tr>
<td>Storage</td>
<td>多个 Tensor 可以共享的底层字节存储</td>
<td>只要 y 还引用它，删除 x 就不会释放这份存储</td>
</tr>
<tr>
<td>虚拟地址</td>
<td>Kernel 用来访问设备内存的地址</td>
<td>两个视图都从同一地址开始访问</td>
</tr>
<tr>
<td>物理显存</td>
<td>实际承载字节的设备资源</td>
<td>解除映射并释放所有相关引用后，物理显存可以另作他用</td>
</tr>
<tr>
<td>数据内容</td>
<td>权重、缓存或中间结果</td>
<td>即使恢复了原地址，仍需确认里面的数据是否有效</td>
</tr>
</tbody>
</table>

如果再执行 `del y`，并且没有其他引用或未完成的访问，这 4 MiB 就可以复用了。PyTorch 通常会缓存空闲显存，减少反复调用 `cudaMalloc` 和 `cudaFree` 的开销。能否把这 4 MiB 单独归还给 CUDA，还要看它和其他 Tensor 共用了多大的一段显存。

<div id="_2-1-三层对象-tensor-→-storage-→-block-segment" aria-hidden="true"></div>

### 2.2 Segment 和 Block 有什么区别？

下面以 PyTorch 原生 CUDA 内存池为例，假设未启用 `expandable_segments`。在这种配置下，一次 `cudaMalloc` 申请的整段显存称为 Segment。PyTorch 可以把它切成多个 Block，分别满足不同的分配请求。可扩展段和其他后端的回收方式、统计口径可能不同。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 580px">
  <button class="asb-zoom-trigger" type="button" aria-label="放大：Tensor / Storage / Block 与 Segment 结构"><img width="580" height="229" src="../public/images/gpu-memory-full-stack/block-segment.svg" alt="Tensor / Storage / Block 与 Segment 结构" loading="lazy" /></button>
  <figcaption><div align="center">图 3　Storage 使用其中一个 Block。即使这个 Block 已经空闲，同一段内的其他 Block 仍可能在使用。</div></figcaption>
</figure>
</div>

在 `CUDACachingAllocator.cpp` 中，`Block` 记录地址、大小、所属 CUDA 流、分配状态和待完成的事件数量，并通过相邻块指针记录切分关系。相邻的空闲块满足合并条件时，可以重新组成较大的块。

PyTorch 还会按请求大小区分内存池。默认配置下，大小不超过 1 MiB 的请求使用小块池，以减少小请求对大块显存的切分。

#### 2.2.1 expandable_segments 如何减少显存碎片？

普通 Segment 的大小在 `cudaMalloc` 时就确定了，后续不能原地扩展。当推理的 batch size 或序列长度不断变化时，Tensor 的分配大小也随之变化。较小的请求复用旧 Segment 后，可能在每个段的末尾留下不足以满足大请求的空闲 Block。

假设同一 CUDA 流上的大块池原先为两个 20 MiB 请求分别申请过一个 Segment，释放 Tensor 后仍缓存着这两段。两次 12 MiB 的新分配分别复用这两个段，每段剩余 8 MiB。此时又来一个 16 MiB 的请求：虽然池中共有 16 MiB 空闲，但它们位于两个不同的 Segment，不能合成一个连续 Block。如果驱动没有额外可用显存，且两段内的 12 MiB 仍被占用，就可能发生 OOM。

启用 `expandable_segments` 后，分配器尝试在同一设备、同一流和对应内存池中使用可以增长的 Segment，把分配集中到连续的虚拟地址区间。假设之前的两次 20 MiB 请求都来自同一个可扩展段，释放后物理页仍留在缓存池中，再重新分配两个 12 MiB Block，剩余的 16 MiB 就可以是连续的，足以满足第三个请求。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 600px">
  <button class="asb-zoom-trigger" type="button" aria-label="放大：普通段与可扩展段的显存碎片对比"><img width="600" height="364" src="../public/images/gpu-memory-full-stack/expandable-segments.svg" alt="普通段的两块8 MiB空闲空间不能跨段合并；可扩展段在同样两个12 MiB分配后剩余连续16 MiB，可满足新请求" loading="lazy" /></button>
  <figcaption><div align="center">固定段与可扩展段的分配示意。色块宽度按容量绘制；比较的是两种模式各自运行同一组分配请求后的状态，并非对已有 Tensor 进行搬移。</div></figcaption>
</figure>
</div>

实现上利用了 CUDA Virtual Memory Management（VMM，虚拟内存管理），将虚拟地址和物理显存分开管理：

- `cuMemAddressReserve`：预留一大片连续的虚拟地址，此时不必占用同等大小的物理显存。
- `cuMemCreate`：按实际需要分配物理显存页。
- `cuMemMap` 和 `cuMemSetAccess`：把物理页映射到虚拟地址并设置访问权限。Segment 空间不足时，可以继续映射后续页面，无需搬移原有 Tensor。
- `cuMemUnmap` 和 `cuMemRelease`：在满足安全回收条件时，解除完全空闲的物理页映射并归还物理显存，虚拟地址范围可以继续保留。

例如在启动 Python 进程前设置：

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python train.py
```

这是 PyTorch 原生 CUDA caching allocator 的实验性配置，主要缓解分配大小变化造成的段间碎片，并不保证消除段内碎片。如果长生命周期 Tensor 将空闲部分隔开，或者物理页仍有活跃分配，就不能随意合并或回收。映射和解除映射也会产生开销。它并不是将活跃 Tensor 自动搬移、压紧的内存整理算法，也不是 torch_memory_saver 那样主动暂停模型状态的功能。具体机制可见 [PyTorch CUDACachingAllocator 中的 Expandable Segments 说明](https://github.com/pytorch/pytorch/blob/main/c10/cuda/CUDACachingAllocator.cpp)。

<div id="_2-2-分配路径-优先复用缓存-不足时才向驱动申请" aria-hidden="true"></div>

### 2.3 新的分配请求怎样复用缓存？

假设下一次前向计算又需要 4 MiB。PyTorch 会在对应的池中查找同一 CUDA 流上可用的块，优先选择能够满足请求的最小块。若命中刚才释放的块，就可以直接复用。若找到的是更大的块，还可以按切分规则把剩余部分留给其他请求。

找不到合适的块时，PyTorch 才需要申请新的显存段。申请失败时，它会尝试释放符合条件的缓存段并重试。如果仍无法满足请求，就会报告显存不足（OOM）。

这也解释了为什么 [PyTorch 的两项显存统计](https://docs.pytorch.org/docs/stable/notes/cuda#memory-management) 可能相差很大。

- **`memory_allocated()`** 统计当前由 Tensor 占用的显存。
- **`memory_reserved()`** 统计 PyTorch 内存池管理的显存总量，其中也包括留待复用的空闲块。

<div id="_2-3-释放与-empty-cache-两种「释放」" aria-hidden="true"></div>

### 2.4 empty_cache() 能归还多少显存？

沿用第 2.1 节的例子，`x` 是一个占用 4 MiB 的二维 Tensor，`y = x.view(-1)` 把它展成一维。**`x` 和 `y` 共享同一份存储**，所以创建 `y` 不会再占用 4 MiB 显存。

现在再创建一个独立的 Tensor `z`，占用 6 MiB。假设这两块存储来自同一个 20 MiB 的普通显存段，那么三个 Tensor 合计占用 4 + 6 = 10 MiB，段内还剩 10 MiB 空闲。

下表只统计这一个段。假设没有其他引用，相关 GPU 操作均已完成，期间也没有新的分配请求。`allocated` 表示 Tensor 正在使用的显存，`reserved` 表示 PyTorch 内存池持有的显存总量。

<table align="center">
<thead><tr><th>依次执行</th><th>allocated</th><th>reserved</th></tr></thead>
<tbody>
<tr><td>创建 x、y、z 后</td><td>10 MiB</td><td>20 MiB</td></tr>
<tr><td><code>del x</code></td><td>10 MiB</td><td>20 MiB</td></tr>
<tr><td><code>del y</code></td><td>6 MiB</td><td>20 MiB</td></tr>
<tr><td><code>empty_cache()</code></td><td>6 MiB</td><td>20 MiB</td></tr>
<tr><td><code>del z</code></td><td>0 MiB</td><td>20 MiB</td></tr>
<tr><td><code>empty_cache()</code></td><td>0 MiB</td><td>0 MiB</td></tr>
</tbody>
</table>

执行 `del x` 后，`y` 仍然引用原来的 4 MiB，所以 `allocated` 保持在 10 MiB。等到执行 `del y`，这 4 MiB 才能被复用，`allocated` 随之降到 6 MiB。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 500px">
  <button class="asb-zoom-trigger" type="button" aria-label="放大：20 MiB 显存段的释放过程"><img width="500" height="394" src="../public/diagrams/gpu-cache-segment-release.svg" alt="x 和 y 共享 4 MiB，z 占用 6 MiB。删除 y 后，z 两侧分别有 4 MiB 和 10 MiB 空闲。删除 z 后整段才可归还。" loading="lazy" /></button>
  <figcaption><div align="center">图 3a　显存块变化示意。每一行代表同一个显存段在不同时间的状态，色块宽度与容量成正比。</div></figcaption>
</figure>
</div>

第一次调用 `empty_cache()` 时，`z` 两侧分别有 4 MiB 和 10 MiB 空闲。PyTorch 可以把这 14 MiB 分给后续请求，但普通显存段只能整段归还。只要 `z` 还占着中间的 6 MiB，`reserved` 就仍是 20 MiB。

执行 `del z` 后，整段显存都已空闲。此时 `allocated` 已经降到 0，`reserved` 仍是 20 MiB。第二次调用 `empty_cache()`，PyTorch 才把整段归还给 CUDA，`reserved` 也随之降到 0。

因此，`reserved - allocated` 不能直接用来估算另一个进程能接手多少显存。`nvidia-smi` 还会统计 CUDA 上下文和 NCCL 等在 PyTorch 内存池之外占用的显存。

<details>
<summary>查看 empty_cache() 的调用路径和排查指标</summary>

```python
def empty_cache():                 # memory.py
    if is_initialized():
        torch._C._cuda_emptyCache()   # → THCPModule_emptyCache
                                      # → CUDACachingAllocator::emptyCache
```

Python 入口经 `THCPModule_emptyCache` 进入 C++。普通段的回收路径可简写为 `emptyCache → release_cached_blocks → release_blocks → cudaFree`。

排查时可以在 `torch.cuda.memory_stats()` 中检查 `active_bytes.all.current` 和 `inactive_split_bytes.all.current`。前者包括仍在使用和等待安全回收的块，后者可以帮助识别因切分而暂时无法归还的空闲显存。

</details>

<div id="_2-4-stream-语义-地址复用为何需要同步" aria-hidden="true"></div>

### 2.5 跨 CUDA 流使用同一块显存，要等谁完成？

前面的算例假设 GPU 已经完成了所有访问。以图 4 中的 Tensor `X` 为例，Python 执行到 `del X` 时，另一个 CUDA 流上的计算可能还在读取它。假设流 P 写入数据，流 C 读取数据，这时要分别满足两个条件。

1. **读之前要等写完。** 在流 P 提交写操作后，调用 `C.wait_stream(P)`，再向流 C 提交读操作。这样流 C 就能读到流 P 写入的结果。
2. **复用之前要等读完。** 如果这块存储由流 P 分配，可以用 `X.record_stream(C)` 登记流 C 的使用情况。PyTorch 回收时会借助 CUDA 事件判断流 C 是否已经完成访问。调用方也可以显式同步，并自行管理存储的生命周期。

`record_stream` 只解决第二个问题。即使它延迟了显存复用，流 C 仍可能因为没有等待流 P 而读到错误的数据。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 760px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：跨 Stream 数据等待与 Tensor 存储生命周期的两条约束"><img width="760" height="394" src="../public/diagrams/gpu-stream-lifetime.svg" alt="跨 Stream 数据等待与 Tensor 存储生命周期的两条约束" loading="lazy" /></button></div>
  <figcaption><div align="center">图 4　沿时间线分别看流 C 最早何时能读，以及流 P 最早何时能复用这块显存。</div></figcaption>
</figure>
</div>

<div id="_2-5-释放后重新分配-为何不能依赖原地址" aria-hidden="true"></div>

### 2.6 为什么重新分配可能影响 CUDA Graph？

以矩阵乘法 `x @ w` 为例，假设 `x` 是输入，`w` 是权重。CUDA Graph 记录了当时传给计算内核的指针。重放时，GPU 访问的是这些地址。把 Python 变量 `w` 重新绑定到另一个 Tensor，并不会自动修改图中的指针。

PyTorch 用图私有内存池维持捕获期间相关分配的生命周期。对于捕获前就已存在的权重，调用方还要保证图所访问的地址有效。如果先销毁权重存储，再申请相同大小的 Tensor，原地址可能已经被其他请求占用。即使两次形状完全相同，也无法保证原图能安全重放。

<div id="_2-6-可插拔分配器-官方的三个接入组件-tms-vllm-的接入点" aria-hidden="true"></div>

<div id="_2-6-哪些分配能交给外部内存池" aria-hidden="true"></div>

### 2.7 怎样指定哪些显存可以暂停使用？

推理引擎可以在加载权重和创建 KV Cache 时，分别指定内存池。这样，切换到训练阶段时，就能找到对应的分配，同时保留其他仍需使用的缓冲区。

<details>
<summary>查看 PyTorch 自定义显存分配接口</summary>

```text
CUDAPluggableAllocator  以外部 malloc/free 函数指针替换分配实现
MemPool                 独立的显存池，可指定分配和释放函数
use_mem_pool(pool)      当前线程中走相应 PyTorch 分配路径的请求进入这个 pool
```
`torch.cuda.use_mem_pool` 只影响当前线程中经过相应 PyTorch 分配路径的请求。`torch_memory_saver`（下文简称 TMS）的 `torch` 模式和 vLLM 的 `use_memory_pool()` 都用到了这一机制。

</details>

## 三、torch_memory_saver 怎样保留地址并归还显存

训练开始前，推理引擎希望保留权重 Tensor 和 CUDA Graph，同时把物理显存交给训练进程。TMS 在 NVIDIA GPU 上通过 CUDA VMM 实现这一点。它把虚拟地址和物理显存分开管理，允许二者的生命周期不同。

<div id="_3-0-为什么采用-cuda-vmm-而非-del-重新-alloc" aria-hidden="true"></div>

<div id="_3-0-为什么不删除后重新分配" aria-hidden="true"></div>

[CUDA VMM 接口](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__VA.html) 提供了下列操作。沿着同一个权重缓冲区看，暂停时需要解除映射，只有彻底销毁缓冲区时才需要释放虚拟地址。

<table align="center">
<thead>
<tr>
<th>VMM 操作</th>
<th>资源变化</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>cuMemAddressReserve</code></td>
<td>预留虚拟地址范围，此时还不能通过它读写数据</td>
</tr>
<tr>
<td><code>cuMemCreate</code></td>
<td>按设备要求分配物理显存，返回用于管理它的句柄</td>
</tr>
<tr>
<td>

`cuMemMap` + `cuMemSetAccess`

</td>
<td>建立映射，并配置设备访问权限</td>
</tr>
<tr>
<td>

`cuMemUnmap` + `cuMemRelease`

</td>
<td>解除映射并释放句柄引用；实际回收还取决于其他映射与引用</td>
</tr>
<tr>
<td><code>cuMemAddressFree</code></td>
<td>在地址不再需要时释放预留范围</td>
</tr>
</tbody>
</table>

一块权重缓冲区可以在多轮训练中一直使用同一段虚拟地址。每轮采样结束后，TMS 解除映射，保留这段地址。此时即便 Tensor 仍存在，GPU 也不能读写它。

<div id="_3-1-状态机与数据结构" aria-hidden="true"></div>

### 3.1 怎样判断一块显存能否访问？

TMS 用 `ACTIVE` 表示已建立映射，用 `PAUSED` 表示仅保留了虚拟地址。状态描述的是映射是否存在。即使已经恢复到 `ACTIVE`，引擎仍需确认权重版本和数据内容。下图假设 TMS 独占这块物理分配。

<details>
<summary>查源码：TMS 怎样记录一块分配</summary>

TMS 在 `core.h` 中用 `AllocationMetadata` 记录一次受管分配。这里跟踪的是底层映射，一次这样的分配可能供上层内存池中的多个 Block 使用。

```cpp
struct AllocationMetadata {
    size_t raw_size;          // 用户请求的字节数
    CUdevice device;
    std::string tag;          // weights / kv_cache ... 供分组 pause/resume
    AllocationState state;    // ACTIVE 或 PAUSED
    bool enable_cpu_backup;   CpuBackupSlot cpu_backup;   // 可选 CPU 备份
    bool enable_disk_backup;  DiskBackupSlot disk;
    size_t allocation_size;   // 对齐到 VMM 粒度后的真实大小
    CUmemGenericAllocationHandle allocHandle;  // 当前物理句柄（resume 后会更新）
};
```

</details>

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 600px">
  <button class="asb-zoom-trigger" type="button" aria-label="放大：TMS 状态机：ACTIVE 与 PAUSED 之间切换"><img width="600" height="205" src="../public/images/gpu-memory-full-stack/tms-state-machine.svg" alt="TMS 状态机：ACTIVE 与 PAUSED 之间切换" loading="lazy" /></button>
  <figcaption><div align="center">图 5　两个状态共用同一段虚拟地址。重复暂停已经暂停的分配会触发状态检查。</div></figcaption>
</figure>
</div>

<div id="_3-2-malloc-一次分配做了三件事" aria-hidden="true"></div>

### 3.2 首次分配时，TMS 怎样建立映射？

[TorchMemorySaver::malloc](https://github.com/fzyzcjy/torch_memory_saver/blob/f67956841b39ffc1ab3103f23a717d7fcdc36222/csrc/core.cpp) 先按设备要求对齐分配大小，再申请物理显存和虚拟地址。下面的简化代码省略了错误处理。

```cpp
// 1) 建物理显存句柄（按 VMM 粒度对齐后的 allocation_size）
cu_mem_create(&allocHandle, allocation_size, device);
// 2) 预留一段虚拟地址（返回给上层当 data_ptr 用）
cuMemAddressReserve((CUdeviceptr*)ptr, reserve_size, 0, 0, 0);
// 3) 绑定 + 赋权限
cuMemMap((CUdeviceptr)*ptr, allocation_size, 0, allocHandle, 0);
cu_mem_set_access(*ptr, allocation_size, device);
// 4) 按地址记录分配大小、标签、状态和物理句柄
```

如果设置了 `set_memory_margin_bytes`，TMS 会通过 `cudaMemGetInfo` 查询剩余显存。若对齐后的分配大小加上预留量超过可用显存，本次请求会提前返回 OOM。这个检查只约束当次分配。训练进程在此后仍可能占用更多显存，导致推理恢复时申请失败。

<div id="_3-3-pause-释放物理-保留虚拟地址" aria-hidden="true"></div>

### 3.3 pause 怎样释放物理显存？

引擎可以给权重和 KV Cache 分别打上 `weights` 和 `kv_cache` 标签。停止相关访问后，`TorchMemorySaver::pause(tag)` 遍历匹配的分配。对处于 `ACTIVE` 状态的缓冲区，是否先备份取决于后面还需不需要原有内容。

```cpp
if (metadata.enable_cpu_backup)  cpu_backuper::offload(ptr, raw_size, cpu_backup); // D2H 拷贝
else if (metadata.enable_disk_backup) disk_backend_.offload(...);
cuMemUnmap((CUdeviceptr)ptr, allocation_size);  // 解除映射
cuMemRelease(allocHandle);                     // 释放当前句柄引用
metadata.state = PAUSED;
```

这条路径没有调用 `cuMemAddressFree`，原地址仍由当前进程保留。物理显存则要等最后一个映射和句柄引用都释放后才能回收。此时 PyTorch 仍可能记录着原来的 Tensor 和内存池，因此仅看 `allocated` 或 `reserved` 容易低估实际释放量。

如果下一轮会完整写入新权重，可以省去旧权重的备份。已结束请求的 KV Cache 也可以丢弃，但要同时清除旧索引。若请求还要从中断处继续生成，引擎就得保留所需的历史 KV，或根据已有 token 重新计算。

<div id="_3-4-resume-物理是全新的-地址是旧的" aria-hidden="true"></div>

### 3.4 resume 恢复了地址，数据从哪里来？

对处于 `PAUSED` 状态的缓冲区，`TorchMemorySaver::resume(tag)` 重新申请物理显存，再将它映射到原来的 `ptr`。

```cpp
CUmemGenericAllocationHandle newAllocHandle;
cu_mem_create(&newAllocHandle, allocation_size, device); // 全新物理句柄
cuMemMap((CUdeviceptr)ptr, allocation_size, 0, newAllocHandle, 0);
cu_mem_set_access(ptr, allocation_size, device);
if (enable_cpu_backup) {
    cpu_backuper::onload(ptr, raw_size, device, cpu_backup);   // H2D 拷回
    if (!retain_cpu_backup) cpu_backuper::release(cpu_backup); // 默认释放 CPU 备份
}
// 使用磁盘备份时，从文件读回数据
metadata.state = ACTIVE;
metadata.allocHandle = newAllocHandle;  // 句柄换了，但 ptr 没换
```

这里更新的是物理分配句柄 `allocHandle`，CUDA Graph 记录的 `ptr` 保持不变。开启备份时，TMS 会把原数据复制回来。没有备份时，新映射的内存既不保证保留旧值，也不保证为零，必须先写入有效数据才能读取。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 720px">
  <button class="asb-zoom-trigger" type="button" aria-label="放大：pause / resume 时序"><img width="720" height="540" src="../public/images/gpu-memory-full-stack/pause-resume-sequence.svg" alt="pause / resume 时序" loading="lazy" /></button>
  <figcaption><div align="center">图 6　备份在解除映射前完成，数据回填要等映射和访问权限恢复后才能开始。</div></figcaption>
</figure>
</div>

<div id="_3-5-pause-前为何必须先-synchronize" aria-hidden="true"></div>

<div id="_3-5-解除映射前怎样保证没有访问" aria-hidden="true"></div>

### 3.5 解除映射前，怎样确认 GPU 已经用完这块显存？

Python 返回时，GPU 可能还没开始执行刚刚提交的内核。如果此时解除映射，排队中的内核稍后就会访问无效地址。

因此，引擎要先停止提交依赖这块显存的新任务。[TMS 的 pause 实现](https://github.com/fzyzcjy/torch_memory_saver/blob/f67956841b39ffc1ab3103f23a717d7fcdc36222/torch_memory_saver/entrypoint.py) 会根据标签找出涉及的设备，逐个等待已提交的工作完成，再调用 C++ 的 `tms_pause`。只做设备同步却允许其他线程继续提交任务，仍然可能发生竞争。

<div id="_3-6-cpu-backup-pinned-vs-mmap" aria-hidden="true"></div>

### 3.6 需要保留旧值时，备份放在哪里？

如果下一次仍要使用相同的权重，可以把它们暂存到主机内存。锁页内存便于 GPU 直接传输，但会占用操作系统不能换出的物理内存。普通可分页内存更灵活，传输时间可能受内存压力影响。主机内存也紧张时，还可以把数据写到磁盘，代价是每轮都要额外等待文件读写。

<details>
<summary>查阅：锁页内存、mmap、磁盘备份及验证代码</summary>

文件：`csrc/cpu_backup.h`

暂停时通过 `cudaMemcpy` 将数据从设备复制到主机，恢复时反向复制。两种 CPU 备份方式的差别在于主机缓冲区如何分配。

- **PINNED** 使用 `cudaMallocHost` 分配锁页内存。
- **MMAP** 使用匿名映射申请可分页内存，页面是否驻留取决于操作系统和交换空间配置。

如果每轮都要备份同一块权重，设置 `retain_cpu_backup=True` 可以在恢复后保留主机缓冲区，省去下一次分配的开销。下一轮暂停仍需复制当时的数据。

启用 CPU backup 的最小用法如下；运行环境需先完成所选 Hook 模式的配置：

```python
import torch
from torch_memory_saver import torch_memory_saver

with torch_memory_saver.region(enable_cpu_backup=True):
    weights = torch.full((1024,), 42, device="cuda")

torch_memory_saver.pause()
# pause 期间不读取 weights，也不 replay 访问它的 Graph
torch_memory_saver.resume()
assert weights[0].item() == 42
```

[磁盘备份](https://github.com/fzyzcjy/torch_memory_saver/blob/f67956841b39ffc1ab3103f23a717d7fcdc36222/csrc/disk_backend.cpp) 通过 `enable_disk_backup=True` 开启，与 CPU 备份互斥。CUDA 路径通过主机缓冲区分块中转，依次经过 GPU、主机内存和文件系统，恢复时反向传输。若目的是减少主机内存占用，应避免把备份目录放在内存文件系统 tmpfs 上。

</details>

<div id="_3-7-free-与-pause-的区别" aria-hidden="true"></div>

### 3.7 什么时候调用 free？

下一轮还要复用这块缓冲区时，调用 `pause` 保留地址和元数据。只有确定后续计算和图重放都不再引用这个地址时，才适合调用 `free`。

如果分配仍处于 `ACTIVE` 状态，TMS 需要先解除映射并释放物理句柄。如果已经处于 `PAUSED` 状态，这一步已经完成。两种情况下都要释放预留的虚拟地址、清理备份和元数据。此后原地址可能被其他分配占用。

<div id="_3-8-两个常见陷阱" aria-hidden="true"></div>

### 3.8 哪些配置会影响暂停和恢复？

- **可扩展段。** 所引版本的 TMS 会在初始化时检查 `expandable_segments:True`，检测到后拒绝启用。虽然两者都使用 VMM，但各自需要管理映射和释放时机，能否共用取决于具体实现。
- **NCCL 缓冲区注册。** 如果 NCCL 曾为 CUDA Graph 注册过这块用户缓冲区，更换物理页后，原来的注册信息可能失效。需要结合 NCCL 版本和注册路径检查，必要时将该缓冲区移出 TMS 管理范围。只有涉及对应注册机制时，才值得检查 `NCCL_GRAPH_REGISTER` 的设置。

<div id="_3-9-torch-模式如何挂接到-pytorch" aria-hidden="true"></div>

### 3.9 torch 模式怎样接管指定内存池？

文件：`torch_memory_saver/torch_memory_saver/hooks/mode_torch.py`

```python
self.allocator = CUDAPluggableAllocator(
    self.get_path_binary(), "tms_torch_malloc", "tms_torch_free")
```
上面的代码把 PyTorch 的分配和释放回调绑定到 TMS 的 C++ 函数。`region()` 通过 `use_mem_pool` 选择相应的内存池。只有当前线程中经过这条路径的新分配才会纳入管理。进入 `region()` 之前就已创建的 Tensor，不会因为在作用域内使用了一次就变得可以暂停。

<div id="_3-10-preload-与-torch-模式-接入范围不同" aria-hidden="true"></div>

### 3.10 preload 和 torch 模式分别能接管哪些分配？

两种模式的区别在于从哪里接收分配请求。`torch` 模式通过 PyTorch 选择内存池，`preload` 模式则通过动态链接器拦截受支持的分配和释放函数。

<table align="center" class="memory-compare">
<thead><tr><th scope="col">接入方式</th><th scope="col">分配怎样进入 TMS</th></tr></thead>
<tbody>
<tr><th scope="row">Preload</th><td>预加载动态库，拦截受支持的分配/释放符号。核对实际调用是否经过这些符号，以及区域标记和后端兼容性。</td></tr>
<tr><th scope="row">torch 模式</th><td>通过 <code>CUDAPluggableAllocator</code> 和 <code>MemPool</code> 接入。核对分配是否发生在相应线程和内存池的作用域内。</td></tr>
</tbody>
</table>

使用 `preload` 时，需要在进程启动时通过 `LD_PRELOAD` 加载动态库。进程启动后再设置 `hook_mode="preload"` 无法补装此前缺失的拦截逻辑。`TMS_INIT_ENABLE=1` 可以让匹配的请求默认进入受管路径，但绕过这些函数的分配仍由原来的组件管理。

<div id="_3-11-cuda-graph-的显存也能让出来吗" aria-hidden="true"></div>

### 3.11 图捕获期间分配的显存也能暂停使用吗？

回到矩阵乘法 `x @ w`。输入 `x` 和权重 `w` 在捕获前就已存在，矩阵乘法的输出和临时缓冲区则可能在捕获期间才分配。两类地址都可能被图记录，但需要分别管理。

如果希望暂停捕获前就已存在的缓冲区，需要在分配时就选好内存池。对捕获期间的分配，PyTorch 默认使用图私有池。所引版本的 TMS 要求使用 `preload`，再通过 `torch_memory_saver.cuda_graph(graph, tag="graph")` 管理捕获期间符合条件的分配。重放前需要恢复相关映射，把新输入写到原输入缓冲区，并确认权重已经就绪。若图中包含 NCCL 通信，还要检查用户缓冲区的注册状态。

<div id="四、推理框架如何使用它-sglang-vllm" aria-hidden="true"></div>

## 四、SGLang 和 vLLM 怎样区分权重与 KV Cache？

同一轮采样结束后，权重可能要保留到下一轮，已经完成的请求却不再需要历史 KV。推理引擎在分配时给两类缓冲区打上不同的标签，休眠时就能分别决定哪些显存要释放、哪些内容要备份。

<div id="_4-0-两条路线概览" aria-hidden="true"></div>

SGLang 可以通过适配器调用 TMS。vLLM 的 CuMem 后端则自行管理内存池和映射。两条路径都使用 CUDA VMM，但标签在两个接口里的含义不同。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 640px">
  <button class="asb-zoom-trigger" type="button" aria-label="放大：SGLang 与 vLLM 两条路线汇流到 CUDA VMM"><img width="640" height="234" src="../public/images/gpu-memory-full-stack/engine-two-routes.svg" alt="SGLang 与 vLLM 两条路线汇流到 CUDA VMM" loading="lazy" /></button>
  <figcaption><div align="center">图 7　沿两条路径追踪同一项操作，SGLang 通过 TMS 暂停分配，vLLM 通过 CuMem 管理映射。</div></figcaption>
</figure>
</div>

<div id="_4-1-sglang-adapter-一对一转调-tms" aria-hidden="true"></div>

### 4.1 SGLang 怎样按标签暂停分配？

创建 KV Cache 时，SGLang 将对应的分配放在标签为 `kv_cache` 的区域里。收到释放请求时，[SGLang 适配器](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/utils/torch_memory_saver_adapter.py) 把同一个标签传给 TMS，后者便能找到这批分配。以下代码省略了其他接口。

```python
# 启用时使用 TMS，关闭时使用空实现
adapter = TorchMemorySaverAdapter.create(enable=server_args.enable_memory_saver)

class _TorchMemorySaverAdapterReal(TorchMemorySaverAdapter):
    def region(self, tag, enable_cpu_backup=False):
        return _memory_saver.region(tag=tag, enable_cpu_backup=enable_cpu_backup)
    def pause(self, tag):   return _memory_saver.pause(tag=tag)
    def resume(self, tag):  return _memory_saver.resume(tag=tag)
```

因此，启用显存管理后，服务端可以通过 `release_memory_occupation` 和 `resume_memory_occupation` 分别暂停、恢复指定区域。未启用时，调用方使用相同的接口，空实现会跳过相应操作。

<div id="_4-2-vllm-cumemallocator-如何休眠和恢复" aria-hidden="true"></div>

### 4.2 vLLM 怎样备份和恢复权重？

[vLLM 的 CuMemAllocator](https://github.com/vllm-project/vllm/blob/955f85be04b6250d26e6915e26bdf6720fbc8258/vllm/device_allocator/cumem.py) 用地址索引每块受管显存。休眠时，它逐块检查标签是否在 `offload_tags` 中，以决定是否把原数据复制到 CPU。若启用了可扩展 KV Cache，Worker 还会单独管理这部分缓存的物理存储。下面只展示 CuMem 后端的主要分支。

```python
with allocator.use_memory_pool(tag="weights"):   # 相当于 TMS 的 region
    load_weights(...)                              # 这些分配被记入 pointer_to_data[ptr]

def sleep(self, offload_tags=..., discardable=()):   # 简化：略去 discardable 等分支
    for ptr, data in self.pointer_to_data.items():
        offload = data.tag in offload_tags          # 该 tag 是否需要备份
        self._put_to_sleep(ptr, data, offload)       # offload 则 D2H 拷贝，否则直接丢弃
        # _put_to_sleep 内部最终调用 _unmap_and_release(handle) → cuMemUnmap + release

def wake_up(self, tags=None):                        # 相当于 resume
    for ptr, data in self.pointer_to_data.items():
        if data.is_asleep and (
            tags is None or data.tag in tags or data.tag not in DEFERRABLE_TAGS
        ):
            self._create_and_map(data.handle)        # 将物理页映射回原地址
            if data.cpu_backup_tensor is not None:
                self._copy(data.cpu_backup_tensor.data_ptr(), ptr, data.handle[1])  # H2D
```

这段代码中，`sleep` 决定哪些内容需要备份，`wake_up` 决定哪些映射需要立即恢复。对于标记为可丢弃的参数，调用方必须在读取前重新写入有效值。

另有两个实现细节会影响接入。在释放回调 `_python_free_callback` 中，vLLM 先等待设备完成工作，再解除映射。进入 `use_memory_pool` 时，若原先启用了 `expandable_segments`，所引版本会临时关闭它。

<div id="_4-3-tms-vs-vllm-cumem-对照" aria-hidden="true"></div>

### 4.3 同样传入 weights，两个接口各做什么？

给 TMS 的 `pause` 传入 `weights`，表示只暂停标记为权重的分配。给 vLLM 的 `sleep` 传入 `offload_tags=("weights",)`，表示休眠时要备份权重。即使 KV Cache 不在这个列表里，vLLM 仍可以释放它的显存。

<details>
<summary>查阅：TMS 与 vLLM 的接口对照</summary>

- **分组。** TMS 用 `region(tag)`，vLLM 用 `use_memory_pool(tag)`。两者分别通过 `AllocationMetadata` 和 `pointer_to_data` 保存分配信息。
- **备份。** TMS 可以在创建区域时设置 `enable_cpu_backup`。vLLM 在休眠时通过 `offload_tags` 选择要备份的标签，并用 `discardable` 标记之后会被重写的地址。
- **恢复。** TMS 的 `resume(tag)` 按标签恢复。所引 vLLM 版本的 `wake_up(tags)` 只允许延后恢复 `weights` 和 `kv_cache`，其他标签的休眠分配仍会被唤醒。

</details>

<div id="五、rl-训练框架的编排-slime-verl" aria-hidden="true"></div>

## 五、slime 和 verl 怎样安排训推共卡？

<div id="_5-0-为什么-rl-需要-pause-resume-colocate-共享-gpu" aria-hidden="true"></div>

同一批 GPU 上，采样阶段需要推理权重、KV Cache 和工作区，训练阶段需要空间存放激活、梯度和优化器状态。两边的峰值如果出现在不同时间，就可以轮流使用同一部分显存。推理引擎知道怎样释放缓冲区，训练框架则知道何时停止采样、何时完成参数更新。

<div id="_5-1-colocate-一轮的时序" aria-hidden="true"></div>

### 5.1 一轮采样和训练怎样交接？

假设训练时需要同时释放推理权重和 KV Cache。采样结束后，框架先停止生成，等待相关访问完成，再让引擎释放这两部分显存。训练结束后，框架先为新权重准备存储，完成参数同步，最后才为下一轮采样恢复 KV Cache。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 720px">
  <button class="asb-zoom-trigger" type="button" aria-label="放大：colocate 一轮的显存轮换时序"><img width="720" height="440" src="../public/images/gpu-memory-full-stack/colocate-loop.svg" alt="colocate 一轮的显存轮换时序" loading="lazy" /></button>
  <figcaption><div align="center">图 8　注意权重更新阶段，训练侧的参数和推理侧的权重缓冲区可能同时占用显存。</div></figcaption>
</figure>
</div>

<div id="_5-2-slime" aria-hidden="true"></div>

### 5.2 slime 怎样让推理服务释放显存？

[slime](https://github.com/THUDM/slime) 的采样管理器先暂停健康检查，再通知各个推理服务释放显存。下面摘出三个组件的相关操作，分别展示服务管理、训练进程组的远程调用和 SGLang 的 HTTP 请求。它们由框架编排，不能按代码排列顺序理解为同一次函数调用。

```python
# slime/slime/ray/rollout.py —— rollout 管理器级
def offload(self):            # 暂停健康检查，再请求各服务释放显存
    self.health_monitoring_pause()
    for srv in self.servers.values():
        srv.offload()

# 训练进程组通过 Ray 远程调用各个 Worker
def onload(self):  return ray.get([a.wake_up.remote() for a in self._actor_handlers])
def offload(self): return ray.get([a.sleep.remote()  for a in self._actor_handlers])

# slime/slime/backends/sglang_utils/sglang_engine.py —— 落到 SGLang HTTP 接口
def release_memory_occupation(self):            # 先 flush_cache 再请求释放
    self.flush_cache()
    return self._make_request("release_memory_occupation")
def resume_memory_occupation(self, tags=None):  # tags: weights / kv_cache
    return self._make_request("resume_memory_occupation", {"tags": tags})
```

<div id="训练-tensor-都移走了-为什么还有-nccl-显存" aria-hidden="true"></div>

#### 训练状态已经卸载，为什么 NCCL 仍占用显存？

前面讨论过 NCCL 注册的应用缓冲区。除此之外，通信器自身也会申请显存。即使训练参数已经移到 CPU，通信器仍可能保留这部分资源。[slime 的早期实现](https://thudm.github.io/slime/zh/blogs/release_v0.1.0.html) 在进入采样阶段前释放相关通信组的资源，恢复训练时再重建通信组。

[NCCL 2.29.7 的通信器接口](https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2297/user-guide/docs/api/comms.html#ncclcommsuspend) 还提供了暂停通信器的方式。先用 `ncclCommMemStats` 区分可暂停与常驻显存。参与通信的各个 rank 停止提交新操作，等待在途通信完成后，再通过 `ncclCommSuspend(..., NCCL_SUSPEND_MEM)` 释放动态分配。只有 `ncclCommResume` 成功后才能继续通信。部分常驻显存仍会保留，PyTorch 能否调用这些接口还取决于构建方式、运行时版本和进程拓扑。

<div id="_5-3-verl-用-sleep-level-决定-tag" aria-hidden="true"></div>

### 5.3 verl 怎样决定 SGLang 要释放哪些显存？

在 [verl 的 SGLang 适配代码](https://github.com/verl-project/verl/blob/8612d0292c38dbe7b104a8c783594f5c57119fa7/verl/workers/rollout/sglang_rollout/sglang_rollout.py) 中，只有启用了 `free_cache_engine`，张量并行组的主进程才会发出释放请求。在保留基础权重的 LoRA 配置下，`sleep_level=1`，只释放 KV Cache。需要重新同步基础权重时，`sleep_level=2`，权重也会一并释放。

这段代码还展示了 [共卡训练器](https://github.com/verl-project/verl/blob/8612d0292c38dbe7b104a8c783594f5c57119fa7/verl/trainer/ppo/v1/trainer_colocate_async.py) 在采样结束和训练步结束时分别执行的操作。为便于对照，省略了初始化、计时和性能分析代码。

```python
# verl/verl/workers/rollout/sglang_rollout/sglang_rollout.py
async def release(self):
    if not (self._is_server_tp_leader() and self.config.free_cache_engine):
        return
    tags = ["kv_cache"] if self.sleep_level == 1 else ["kv_cache", "weights"]
    await self._engine.release_memory_occupation(tags=tags)

# 共卡训练器的两个回调
def on_sample_end(self):
    self.checkpoint_manager.abort_replicas()
    self.checkpoint_manager.sleep_replicas()

def on_step_end(self):
    self.checkpoint_manager.update_weights(self.global_steps)
    self.checkpoint_manager.resume_generation_replicas()
```

采样结束时，训练器先中止未完成的请求，再让推理副本休眠。训练步结束时，训练器先更新权重，等更新完成后才允许推理副本继续生成。

<div id="_5-4-tag-相似-sleep-level-不应跨引擎套用" aria-hidden="true"></div>

### 5.4 为什么相同的休眠级别会释放不同的显存？

以第一级休眠为例。上面的 verl / SGLang 路径让基础权重留在 GPU 上，恢复时只需为 KV Cache 重新准备空间。vLLM 原生 CuMem 路径会将权重备份到 CPU，并解除对应的 GPU 映射。两者在恢复阶段需要搬运的数据量因此不同。

<table align="center" class="memory-compare">
<thead><tr><th scope="col">路径与级别</th><th scope="col">释放与恢复</th></tr></thead>
<tbody>
<tr><th scope="row">verl / SGLang<br /><code>sleep_level=1</code></th><td><strong>释放：</strong>只释放 KV Cache，基础权重保留在 GPU 上。<br /><strong>恢复：</strong>恢复 KV Cache，不重复唤醒未暂停的权重。</td></tr>
<tr><th scope="row">verl / SGLang<br /><code>sleep_level=2</code></th><td><strong>释放：</strong>权重与 KV Cache 都释放。<br /><strong>恢复：</strong>先恢复权重存储并更新权重；训练侧清理相关资源后，再恢复 KV Cache。</td></tr>
<tr><th scope="row">vLLM 原生<br /><code>sleep(level=1)</code></th><td><strong>释放：</strong>权重备份到 CPU 并释放受管 GPU 存储，旧 KV 丢弃。<br /><strong>恢复：</strong>唤醒时恢复权重内容，重建 KV。</td></tr>
<tr><th scope="row">vLLM 原生<br /><code>sleep(level=2)</code></th><td><strong>释放：</strong>丢弃会被后续更新重写的参数和旧 KV；该版本会保留仍需使用的非参数状态，也可指定要保留的参数。<br /><strong>恢复：</strong>先唤醒权重存储，重新加载或更新权重，再唤醒 KV Cache。</td></tr>
</tbody>
</table>

[vLLM Worker](https://github.com/vllm-project/vllm/blob/955f85be04b6250d26e6915e26bdf6720fbc8258/vllm/v1/worker/gpu_worker.py#L338-L384) 在第二级休眠时根据参数底层的 Storage 判断哪些内容可以丢弃。回想第 2 节的 `x` 和 `y`，多个 Tensor 可以共享存储。只要同一块分配中仍有数据需要保留，就不能仅凭一个参数名丢弃整块内容。

<div id="_5-5-训练侧-释放哪些状态-是另一个决策层" aria-hidden="true"></div>

### 5.5 切回采样时，训练侧要保留哪些状态？

训练结束后，即使梯度已经用完，下一次更新仍需要模型参数、FP32 主权重（若有）和 Adam 的一阶、二阶矩估计。要给推理腾出显存，需要逐项判断这些数据能否重建。

- 后续更新依赖的状态需要保留，或先备份到 CPU 等存储介质。
- 已经用完的梯度和可重新申请的工作区，在确认没有后续访问后可以释放。
- 多个参数共享连续缓冲区（Flat Buffer）时，要一起检查所有视图。缓存中保留的自动求导图也可能继续引用底层存储。

训练框架决定保留、卸载或重建哪些状态，TMS 执行受管显存的暂停和恢复。以 Relax 的 Megatron 路径为例，具体做法见[训练状态卸载](./gpu-memory-vmm-tms-offload.md)。

<div id="六、端到端-一次-release-resume-走完全程" aria-hidden="true"></div>

## 六、为什么恢复了权重显存，还不能开始 Rollout？

假设推理引擎用第 10 版权重完成采样，Actor 训练后得到第 11 版。沿用 verl 和 SGLang 共卡的例子，开启 `free_cache_engine`，采用 `sleep_level=2` 和 `naive` 权重同步路径。下一轮采样要使用第 11 版，恢复过程如下。

<table align="center">
<thead><tr><th scope="col">阶段</th><th scope="col">虚拟地址与物理显存</th><th scope="col">推理数据能否使用</th></tr></thead>
<tbody>
<tr><th scope="row">暂停后</th><td>生成先停止；权重和 KV 的虚拟地址仍预留，物理映射已解除。</td><td>不能读这段缓冲。</td></tr>
<tr><th scope="row">权重区刚映射</th><td>SGLang 把权重区的新物理页映射到原虚拟地址。</td><td>地址可访问，但还没有本轮训练后的权重。</td></tr>
<tr><th scope="row">权重写完</th><td>仍用刚恢复的映射。</td><td>verl 已写入训练后的权重；KV 缓冲尚未恢复，不能开始生成。</td></tr>
<tr><th scope="row">KV 区恢复</th><td>KV 缓冲也重新具备物理存储。</td><td>可以开始新一轮 Rollout；每条请求重新写入有效 KV，不沿用旧缓存。</td></tr>
</tbody>
</table>

沿着 [verl 的权重同步代码](https://github.com/verl-project/verl/blob/8612d0292c38dbe7b104a8c783594f5c57119fa7/verl/workers/engine_workers.py) 可以看到，恢复权重存储和写入新参数是两次独立操作。即使从备份中完整恢复了第 10 版参数，地址和数值都与暂停前一致，也必须等第 11 版写入完成。否则新请求仍会使用旧策略。

<details>
<summary>查源码：从框架到 CUDA VMM 的调用路径</summary>

```text
训练前：verl 停采样
  → SGLang release_memory_occupation
  → TMS pause：cuMemUnmap + cuMemRelease

训练后：verl 恢复 rollout 的权重区
  → SGLang resume_memory_occupation
  → TMS resume：cuMemCreate + cuMemMap 回原地址 + cuMemSetAccess
  → 返回 verl，由权重同步写入新参数
  → 恢复 KV Cache 的存储，允许继续生成
```

vLLM 原生路径调用 `sleep` 和 `wake_up`，并不经 SGLang 的 HTTP 接口。

</details>

<div id="八、怎样验证显存轮换有效" aria-hidden="true"></div>

<div id="七、用哪些指标验证显存轮换" aria-hidden="true"></div>

## 七、怎样验证显存交接是否有效？

先用相同输入对照恢复后的模型与直接加载新权重的模型，确认两者使用相同版本，并在相同的数值精度下比较输出。再固定模型、并行配置、批量大小、序列长度、CUDA Graph 设置和权重同步方式，比较启用卸载前后的峰值与耗时。如果不卸载时已经无法运行，应另选能完整执行的基线并说明配置差异。

<table align="center">
<thead>
<tr>
<th>检查项</th>
<th>观察点</th>
</tr>
</thead>
<tbody>
<tr>
<td>地址与内容</td>
<td>受管 Tensor 的地址是否稳定；备份区是否恢复旧值；无备份区是否先写入再读取</td>
</tr>
<tr>
<td>设备显存</td>
<td>分别观察 allocated、reserved 与设备级占用，记录 rollout、训练和权重更新的峰值</td>
</tr>
<tr>
<td>主机内存</td>
<td>CPU backup 的 RSS、Pinned RAM，以及多轮循环后是否持续增长</td>
</tr>
<tr>
<td>切换时间</td>
<td>分开测量 Sleep、Wake、同步和权重更新；异步 API 返回时间不等于 GPU 工作完成时间</td>
</tr>
<tr>
<td>端到端结果</td>
<td>在相同训练工作量下比较 step 时间、生成吞吐和训练结果；不能只凭显存下降推断吞吐提高</td>
</tr>
</tbody>
</table>

尤其要记录权重更新时的瞬时峰值。此时训练侧可能仍保留参数，推理侧已经恢复权重存储，如果 KV Cache 也提前恢复，三者就会同时占用显存。可以在同一负载下对比两种顺序，分别记录峰值和整步耗时，判断推迟恢复 KV Cache 能节省多少空间、增加多少等待。

<div id="七、分层锚点-仓库内相对路径" aria-hidden="true"></div>

<div id="参考资料" aria-hidden="true"></div>

## 附录：源码索引

PyTorch
- `pytorch/torch/cuda/memory.py` — empty_cache / memory_stats / memory_snapshot
- `pytorch/c10/cuda/CUDACachingAllocator.h` — CUDAAllocator 接口
- `pytorch/c10/cuda/CUDACachingAllocator.cpp` — Block / alloc_block / emptyCache / release_blocks
- `pytorch/torch/csrc/cuda/Module.cpp` — Python↔C++ 绑定

torch_memory_saver
- `torch_memory_saver/torch_memory_saver/entrypoint.py` — region / pause / resume / disable
- `torch_memory_saver/torch_memory_saver/hooks/mode_torch.py` — 绑定 pluggable allocator
- `csrc/core.cpp` — malloc / pause / resume / free
- `csrc/core.h` — AllocationMetadata

推理框架
- `sglang/python/sglang/srt/utils/torch_memory_saver_adapter.py`
- `vllm/vllm/device_allocator/cumem.py`

RL 训练框架
- `slime/slime/ray/rollout.py` · `slime/slime/ray/actor_group.py` · `slime/slime/backends/sglang_utils/sglang_engine.py`
- `verl/verl/trainer/ppo/v1/trainer_base.py` · `verl/verl/trainer/ppo/v1/trainer_colocate_async.py`
- `verl/verl/workers/engine_workers.py` · `verl/verl/workers/rollout/sglang_rollout/sglang_rollout.py`

> 以上路径用于定位相关实现，正文中的代码片段已省略部分分支。使用其他版本时，请核对对应函数和配置。

<style>
.VPDoc .vp-doc:has(#rl-训推共卡的显存复用机制) :is(h1, h2, h3, h4) {
  text-wrap: balance;
}
@media (max-width: 640px) {
  .VPDoc:has(.asb-story-header) .vp-doc .memory-compare :is(th, td) {
    padding: 8px 6px;
  }
  .VPDoc .vp-doc .memory-compare th[scope="row"] {
    white-space: nowrap;
  }
}
</style>
