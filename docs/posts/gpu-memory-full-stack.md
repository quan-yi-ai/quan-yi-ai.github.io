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

后训练的一轮采样（Rollout）结束后，推理权重和 KV Cache 还占着显存。下一步训练进程要用同一批 GPU 更新策略模型（Actor）：**能不能先把这部分显存让出来，训练完又接着用原来的 CUDA Graph？**

可以，但前提是这些分配走的是支持暂停和恢复的路径。这里要分清三件事：**地址还在不在、物理显存还占不占、里面的数据还对不对。** CUDA 虚拟内存管理（VMM）可以保留 Graph 记录的虚拟地址，暂时解除它与物理显存的映射。推理恢复时再把物理页映射回去；新权重仍要写入，旧 KV Cache 也不能当成新策略的缓存接着用。

<div id="零、核心结论" aria-hidden="true"></div>

要看清这三件事，先看一个更小的现象：删掉一个 CUDA Tensor，为什么有时 `nvidia-smi` 的数字一点没变？这和“把物理显存让给另一个阶段”不是同一件事。

<div id="一、整体调用链" aria-hidden="true"></div>

## 一、四层各管什么

排查时，先问卡在了哪一步。删了 Tensor 但显存没降，先查引用和缓存池；推理恢复后读到错误数据，则要查映射是否恢复、有效权重是否写入。两种故障看起来都和显存有关，但不该去同一层找原因。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 530px">
  <button class="asb-zoom-trigger" type="button" aria-label="放大：显存管理的四层职责"><img width="530" height="335" src="../public/images/gpu-memory-full-stack/overall-stack.svg" alt="显存管理的四层职责" loading="lazy" /></button>
  <figcaption><div align="center">图 1：PyTorch 分配器回答空闲块怎样复用，CUDA VMM 回答虚拟地址怎样映射物理显存。推理引擎决定释放哪些缓冲，RL 框架决定何时交接。</div></figcaption>
</figure>
</div>


<div id="二、pytorch-显存底层" aria-hidden="true"></div>

## 二、PyTorch 怎样分配和回收显存

`empty_cache()` 不能帮还活着的 Tensor 腾地方。就算最后一个 Tensor 引用已经释放，PyTorch 也可能把空闲块留给下次分配；这才是清缓存能处理的情况。下面先以 PyTorch 原生缓存分配器的普通段为例（不启用 `expandable_segments`）；可扩展段和其他后端的分配、回收和统计行为可能不同。

<div id="_2-0-从一个-tensor-开始" aria-hidden="true"></div>

### 2.0 为什么删掉 x，y 还占着显存？

```python
import torch

x = torch.empty((1024, 1024), device="cuda", dtype=torch.float32)
y = x.view(-1)
```

`x` 与 `y` 是不同的 Tensor 对象，却共享 Storage。`torch.empty` 需要分配存储，只是不初始化数值；`del x` 后，`y` 仍可能让底层存储继续存活。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 540px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：Tensor Storage 虚拟地址和物理显存的对应关系"><img width="540" height="299" src="../public/diagrams/gpu-tensor-storage.svg" alt="Tensor 元数据、共享 Storage、虚拟地址和物理显存的关系" loading="lazy" /></button></div>
  <figcaption><div align="center">图 2：x 和 y 是两个 Tensor，但可以共享一份 Storage。删除 x 后，只要 y 还在，这份 Storage 就不能释放。</div></figcaption>
</figure>
</div>

<table align="center">
<thead>
<tr>
<th>层次</th>
<th>描述什么</th>
<th>不能由它单独推出什么</th>
</tr>
</thead>
<tbody>
<tr>
<td>Tensor</td>
<td>Shape、Stride、Dtype 与访问视图</td>
<td>一个 Tensor 对应一块独占物理显存</td>
</tr>
<tr>
<td>Storage</td>
<td>多个 Tensor 可以共享的底层字节存储</td>
<td>删除其中一个 View 就会释放存储</td>
</tr>
<tr>
<td>虚拟地址</td>
<td>Kernel 用来访问设备内存的地址</td>
<td>该地址始终映射着物理显存</td>
</tr>
<tr>
<td>物理显存</td>
<td>实际承载字节的设备资源</td>
<td>重新映射后仍含有原来的数值</td>
</tr>
<tr>
<td>数据内容</td>
<td>权重、缓存或中间结果</td>
<td>保留地址就自动保留内容</td>
</tr>
</tbody>
</table>

缓存池存在的原因很实际：每次前向都会反复申请和释放临时 Tensor。与其每次去找 CUDA 驱动，PyTorch 原生分配器会大块申请、小块复用。一个 Tensor 不再使用的块，可以先留在池里给下一个 Tensor，而不是马上归还设备。[PyTorch 的显存管理说明](https://docs.pytorch.org/docs/stable/notes/cuda#memory-management)

### 2.1 三层对象：Tensor → Storage → Block/Segment
实现：`pytorch/c10/cuda/CUDACachingAllocator.cpp`

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 580px">
  <button class="asb-zoom-trigger" type="button" aria-label="放大：Tensor / Storage / Block 与 Segment 结构"><img width="580" height="229" src="../public/images/gpu-memory-full-stack/block-segment.svg" alt="Tensor / Storage / Block 与 Segment 结构" loading="lazy" /></button>
  <figcaption><div align="center">图 3：Tensor 引用 Storage；缓存分配器则用 Block 和 Segment 记录显存的占用与复用。</div></figcaption>
</figure>
</div>

- `struct Block`：一块显存的记账单元，含 `ptr / size / stream / allocated / prev / next / event_count`。
- 一次 `cudaMalloc` 得到一个 <strong>segment</strong>，可被切成多个相邻 Block（split）；释放时相邻 free block 合并（merge）。
- 普通段按请求大小分池：小请求的阈值是 1 MiB。分池减少大块被小请求切碎的机会。

### 2.2 分配路径：优先复用缓存，不足时才向驱动申请
```text
allocate → DeviceCachingAllocator::malloc
   → 在 pool 中以 best-fit 查找足够大的 free block
   → 命中则（必要时）split 后返回；未命中 →
   → alloc_block → cudaMallocMaybeCapturing → cudaMalloc  (真正向驱动申请)
   → 仍失败 → 释放缓存 block + 同步 event + 重试 → 再失败则 OOM
```
关键点：<strong>命中缓存池时不需要向驱动重新分配</strong>，只是从内存池中取用一个 block。这解释了为什么
`memory_reserved`（内存池持有的总量）可能明显大于 `memory_allocated`（Tensor 实占）；两者差距取决于负载和缓存状态，并非总会很大。

### 2.3 释放与 empty_cache：两种「释放」
实现：`torch.cuda.empty_cache()` → `THCPModule_emptyCache` → `CUDACachingAllocator::emptyCache`

```python
def empty_cache():                 # memory.py
    if is_initialized():
        torch._C._cuda_emptyCache()   # → THCPModule_emptyCache
                                      # → CUDACachingAllocator::emptyCache
```

- 最后的存储引用被释放后，分配器才开始回收对应 block；如仍有其他 stream 使用它，还需要等待相关事件。单独 `del tensor` 不保证触发这一过程。
- `empty_cache()`：把内存池中<strong>完全空闲</strong>的 segment 真正 `cudaFree` 归还驱动，`reserved` 才下降。
  调用链：`emptyCache → release_cached_blocks → release_blocks → cudaFree`。
- 它<strong>不会</strong>回收仍被 Tensor 引用的 block，其他 stream 仍在使用的 block 也必须先满足同步条件。

回到前面的 `x` 和它的视图 `y`。假设没有其他存储引用，也没有尚未完成的异步访问：

1. `del x` 后 `y` 还在，Storage 没有释放。
2. `del y` 后，`memory_allocated()` 可以下降，因为这块存储不再被 Tensor 使用；`memory_reserved()` 不一定下降，因为分配器可能仍持有它。
3. 调用 `empty_cache()` 后，只有可归还的空闲部分才会退出缓存池。被存活块占住的 Segment 不能整段退还。

`allocated`、`reserved` 是 **PyTorch 分配器**的两本账；`nvidia-smi` 显示的设备级占用还可能包含 CUDA 上下文、NCCL 等其他分配。不要把 `reserved - allocated` 当成一定能释放的显存。进一步排查时，`active_bytes` 可帮助识别仍在使用或等待安全回收的块，`inactive_split_bytes` 则记录切分后暂不可整段归还的空闲块。

### 2.4 stream 语义：地址复用为何需要同步
Block 记录创建它的 `stream`，默认只能在<strong>同一 stream</strong> 上复用。若要在其他 stream 上使用某 tensor，
可以调用 `tensor.record_stream(s)` 登记，或由调用者显式管理安全的 stream 同步与存储生命周期。登记后，分配器借助 CUDA event（`event_count`）确认该 stream
使用完毕后才会复用这块显存。否则可能出现「显存已被复用、旧 kernel 仍在读取」的数据竞争。`record_stream` 负责避免过早复用，不负责建立生产者与消费者的数据依赖；跨 stream 读取前还需适当的 `wait_stream` / event 同步。
这和 pause 解除映射前要等访问完成是同一个道理：<strong>异步执行下，回收显存前必须确认不再有人使用</strong>。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 760px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：跨 Stream 数据等待与 Tensor 存储生命周期的两条约束"><img width="760" height="394" src="../public/diagrams/gpu-stream-lifetime.svg" alt="跨 Stream 数据等待与 Tensor 存储生命周期的两条约束" loading="lazy" /></button></div>
  <figcaption><div align="center">图 4：等待生产者保证读到正确数据；登记消费 Stream 或显式管理生命周期，避免仍被使用的数据遭到不安全复用。</div></figcaption>
</figure>
</div>

### 2.5 释放后重新分配，为何不能依赖原地址

普通存活 Tensor 的地址不会因为缓存池 split/merge 就被随意移动。问题出在<strong>销毁存储再重新分配</strong>：原来的 block 可能被其他请求占用，segment 也可能被归还驱动，因此新分配不能保证得到原 `ptr`。

PyTorch 自身支持 CUDA Graph：捕获期间会使用 graph-private memory pool 管理相关分配，维持 replay 所需的地址生命周期。TMS 解决的是进一步的需求——在保留受管虚拟地址的同时，暂时释放背后的物理显存，而非替代 PyTorch 的 Graph 支持。

<div id="_2-6-可插拔分配器-官方的三个接入组件-tms-vllm-的接入点" aria-hidden="true"></div>

### 2.6 哪些分配能交给外部内存池？
能暂停哪些内存，取决于它们分配时有没有进入受管的内存池；不是进程里的所有 CUDA 内存都受管。

<details>
<summary>查阅：PyTorch 分配器接口</summary>

```text
CUDAPluggableAllocator  以外部 malloc/free 函数指针替换分配实现
MemPool                 一个独立的 block 池，可绑定自定义分配器
use_mem_pool(pool)      当前线程中走相应 PyTorch 分配路径的请求进入这个 pool
```
`use_mem_pool` 让第三方能接管当前线程作用域内经过相应 PyTorch 分配路径的请求，而非全局替换所有 CUDA 分配。
torch_memory_saver 的 `region()` 和 vLLM 的 `use_memory_pool()` 都会用到这组机制；TMS 的 preload 模式还会在进程启动时接入 CUDA 分配符号，覆盖范围见 3.10。

</details>


## 三、torch_memory_saver 怎样保留地址并归还显存

回到那块 rollout 权重的存储。训练时希望让出物理显存，但如果推理 CUDA Graph 已经捕获过这块缓冲的地址，就不能任由重新分配换一个地址。TMS 管的是这一层：暂停时解除受管分配的映射，恢复时再把物理页映射到原虚拟地址。它不决定下一轮应该用哪一版权重。下面只看 NVIDIA CUDA 路径。读 VMM 接口时可以先看 3.1 的两态图：`ACTIVE` 有物理映射，`PAUSED` 保留地址但没有映射。它们只表示地址能不能访问，不表示权重是否已更新。

<div id="_3-0-为什么采用-cuda-vmm-而非-del-重新-alloc" aria-hidden="true"></div>

### 3.0 为什么不删除后重新分配

一种朴素做法是「pause 时 `del tensor`、resume 时重新 `torch.empty`」，但它存在一个致命问题：
<strong>重新分配不能保证拿回原虚拟地址</strong>。而启用 <strong>CUDA Graph</strong> 的推理引擎在 decode 阶段会复用捕获的执行图，
图节点记录的是捕获时传给 kernel 的显存虚拟地址；普通 replay 不会重新求值 Python 变量。这里讨论的是不显式修改图节点的重放。
Graph replay 仍会访问捕获时记录的地址。如果想让它使用一块新 Tensor，仅重新绑定 Python 变量不够；旧地址若已失效，重放可能访问错误或非法的地址。

CUDA VMM 的价值就在这里：它把一次分配拆成两种相互独立的资源——

- <strong>虚拟地址</strong>（VA range）：由 `cuMemAddressReserve` 保留，是进程地址空间里的一段编号。
- <strong>物理显存</strong>（physical handle）：由 `cuMemCreate` 创建，是 GPU 上真正的页。
- <strong>映射</strong>：`cuMemMap` 把前者绑到后者，`cuMemSetAccess` 赋读写权限。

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
<td>保留一段虚拟地址，此时不代表已有物理 backing</td>
</tr>
<tr>
<td><code>cuMemCreate</code></td>
<td>按设备与粒度要求创建物理资源句柄</td>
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

于是 pause 可以只回收<strong>物理显存</strong>、保留<strong>虚拟地址</strong>；resume 时物理页是全新的，
但重新映射回<strong>同一段虚拟地址</strong>。对上层（PyTorch allocator、tensor、CUDA Graph）来说，
`data_ptr()` 可以保持不变。但 pause 期间不得访问未映射地址，resume 后还需恢复或重建内容，才能继续计算。

### 3.1 状态机与数据结构

对一块尚未释放的受管分配，`ACTIVE` 表示目前有物理映射，`PAUSED` 表示映射已解除。该版本在状态不符合操作要求时会直接报错退出。

<details>
<summary>查源码：TMS 怎样记录一块分配</summary>

每块 TMS 管理的分配在 `core.h` 的 `AllocationMetadata` 里记账（相当于 PyTorch 的 `Block`）：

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
  <figcaption><div align="center">图 5：暂停先解除映射；没有其他映射与句柄引用时，物理分配才会回收。恢复时重新把物理显存映射到原地址。</div></figcaption>
</figure>
</div>

### 3.2 malloc：一次分配做了三件事
文件：`csrc/core.cpp` · `TorchMemorySaver::malloc`

```cpp
// 1) 建物理显存句柄（按 VMM 粒度对齐后的 allocation_size）
cu_mem_create(&allocHandle, allocation_size, device);
// 2) 预留一段虚拟地址（返回给上层当 data_ptr 用）
cuMemAddressReserve((CUdeviceptr*)ptr, reserve_size, 0, 0, 0);
// 3) 绑定 + 赋权限
cuMemMap((CUdeviceptr)*ptr, allocation_size, 0, allocHandle, 0);
cu_mem_set_access(*ptr, allocation_size, device);
// 4) 记账：ptr → AllocationMetadata{..., ACTIVE, allocHandle}
```

注意 `set_memory_margin_bytes` 这个 OOM 护栏：若设置了 margin，malloc 前会先 `cudaMemGetInfo`，
当按粒度对齐后的物理分配大小加上 margin 超过空闲显存时，主动返回 OOM。它限制初次分配挤占预留空间，但不能保证以后 resume 时一定有足够显存；其他阶段和进程仍可能消耗资源。

### 3.3 pause：释放物理，保留虚拟地址
`TorchMemorySaver::pause(tag)` 遍历 metadata，对 tag 匹配且处于 ACTIVE 的分配：

```cpp
if (metadata.enable_cpu_backup)  cpu_backuper::offload(ptr, raw_size, cpu_backup); // D2H 拷贝
else if (metadata.enable_disk_backup) disk_backend_.offload(...);
cuMemUnmap((CUdeviceptr)ptr, allocation_size);  // 解除映射
cuMemRelease(allocHandle);                        // 归还物理显存 → 设备显存占用可下降
metadata.state = PAUSED;
```

关键点：
- <strong>只 Unmap + Release 物理句柄，没动虚拟地址</strong>。那段 VA 仍被本进程保留着，别的分配不会占用它——这正是 resume 能映射回原地址的前提。
- 解除映射并释放句柄后，物理分配要等最后一处映射和句柄引用都消失才会回收。对 TMS 独占的受管分配，设备级占用通常会下降，但它不是 PyTorch 的 `allocated` 或 `reserved`，也不能靠单个计数器判断回收了多少。
- 未启用 CPU 或磁盘备份时，pause <strong>直接丢弃数据</strong>。对本轮已结束且缓存索引同时失效的 KV cache，可以丢弃并在后续请求中重建；仍在继续的请求若依赖这些历史 KV，则不能直接丢弃；对权重则需开启 CPU backup，或在 resume 后通过 `update_weights` 重新写入。

### 3.4 resume：物理是全新的，地址是旧的
`TorchMemorySaver::resume(tag)` 对 PAUSED 的分配：

```cpp
CUmemGenericAllocationHandle newAllocHandle;
cu_mem_create(&newAllocHandle, allocation_size, device); // 全新物理句柄
cuMemMap((CUdeviceptr)ptr, allocation_size, 0, newAllocHandle, 0); // 映射回【原】ptr
cu_mem_set_access(ptr, allocation_size, device);
if (enable_cpu_backup) {
    cpu_backuper::onload(ptr, raw_size, device, cpu_backup);   // H2D 拷回
    if (!retain_cpu_backup) cpu_backuper::release(cpu_backup); // 默认释放 CPU 备份
}
// 若启用磁盘备份，则从文件读回；细节见 3.6。
metadata.state = ACTIVE;
metadata.allocHandle = newAllocHandle;  // 句柄换了，但 ptr 没换
```

这里有一个容易忽略的细节：**`allocHandle` 变了，`ptr` 没变**。物理页是重新申请的，
不要求是 pause 前的同一组物理页；映射回原虚拟地址后，Tensor 的地址可以保持不变，但数据与通信注册等资源仍需单独处理。
在本文讨论的 CUDA 路径中，无备份缓冲即使映射回原地址，也不保证保留旧值或被清零。下一次读取前，要先写入有效权重或重建缓存。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 720px">
  <button class="asb-zoom-trigger" type="button" aria-label="放大：pause / resume 时序"><img width="720" height="540" src="../public/images/gpu-memory-full-stack/pause-resume-sequence.svg" alt="pause / resume 时序" loading="lazy" /></button>
  <figcaption><div align="center">图 6：暂停时解除映射并保留虚拟地址，恢复时把新的物理显存映射回同一地址；数据是否需要回填取决于备份策略。</div></figcaption>
</figure>
</div>

<div id="_3-5-pause-前为何必须先-synchronize" aria-hidden="true"></div>

### 3.5 解除映射前怎样保证没有访问
文件：`torch_memory_saver/torch_memory_saver/entrypoint.py` · `pause()`

解除映射前，调用方要先停止提交会访问这块内存的新工作，再确认在途访问已经完成。否则，排队的 Kernel 可能在映射解除后才开始访问旧地址。

本文核对的 TMS 实现会先按 tag 找到受影响设备，再逐设备同步，之后才调用 C++ `tms_pause`。逐设备同步是这条实现路径的选择；不可省略的是访问安全条件，而不是某一个同步 API。

恢复时则有相反方向的依赖：先建立映射与访问权限，再恢复备份或写入新权重，最后才允许计算读取。对于无备份的 KV cache，应由引擎同时清除旧缓存索引和有效性元数据，避免把新物理页误当成已有 token 的缓存。

### 3.6 CPU backup：pinned vs mmap
训练后若会写入新权重，恢复旧权重就不是目标。只有还需要旧值、又要暂时归还物理页时，才需要备份。先定清这一点，再比较放在什么介质上。

<details>
<summary>查阅：锁页内存、mmap、磁盘备份及验证代码</summary>

文件：`csrc/cpu_backup.h`

- `offload` = `cudaMemcpy(DeviceToHost)`，`onload` = `cudaMemcpy(HostToDevice)`。
- 两种后端：`PINNED`（`cudaMallocHost`，DMA 快但占不可换出的锁页内存）与
  `MMAP`（匿名 mmap 的 pageable 内存，驻留与换页受 OS 和 swap 配置影响；内容仍须保留，H2D 后需要相应同步）。
- `retain_cpu_backup=True` 时 resume 不释放 CPU 备份，省去下次 pause 的再分配——
  典型用于权重这种每轮都要 offload/onload 的固定缓冲。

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

在本文核对的 TMS 版本中，还能用 `enable_disk_backup=True` 将指定区域备份到文件。CPU 备份与磁盘备份互斥，不启用备份时则丢弃旧值。CUDA 路径通过主机中转缓冲分块搬运，数据依次经过 GPU、主机内存、文件系统，恢复时反向搬运，不是 GPU 直读 SSD。若目的是省主机内存，不要把备份目录放在 tmpfs；选择磁盘前也要把文件 I/O 算进每轮切换时间。

</details>

### 3.7 free 与 pause 的区别
```text
pause        : Unmap + Release；保留 VA 与元数据，状态变为 PAUSED
free(ACTIVE) : Unmap + Release，再归还 VA
free(PAUSED) : 已无物理映射，只归还 VA
```
两条 free 路径都会删除元数据、同步设备并释放相应备份。与 pause 不同，free 后这段地址不再为原 Tensor 保留。

### 3.8 两个常见陷阱
- <strong>expandable_segments 冲突</strong>：若设置了 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`，
  `entrypoint.py` 的 `_sanity_checks()` 会直接报错并禁用 TMS。这是所核对实现的接入和资源所有权限制；expandable segments 也使用 VMM，并不代表两种 VMM 用法在原理上必然不兼容。
- <strong>NCCL CUDA Graph 注册失效</strong>：TMS 在 pause/resume 时更换了物理 backing，若该 buffer 曾被 NCCL
  以 graph user-buffer 形式注册，相关注册可能需要重新处理，具体取决于 NCCL 版本与注册路径。排查时可检查 `NCCL_GRAPH_REGISTER=0` 是否适用，或避免把相关通信 buffer 纳入 TMS region；它不是所有通信内存问题的通用开关。

### 3.9 torch 模式如何挂接到 PyTorch
文件：`torch_memory_saver/torch_memory_saver/hooks/mode_torch.py`

```python
self.allocator = CUDAPluggableAllocator(
    self.get_path_binary(), "tms_torch_malloc", "tms_torch_free")
```
把 PyTorch 的可插拔 allocator 绑定到 TMS 的 C++ `tms_torch_malloc/free`。
再配合 `entrypoint.py` 里 `region()` 用 `use_mem_pool` 包住分配，
<strong>只有 region 作用域内的 tensor</strong> 才走进 TMS 的 VMM 分配、从而变得可 pause；
region 外的 tensor 仍走 PyTorch 默认分配器。这也解释了为何需要 MemPool 这一层：
本场景选择作用域接管，以免把不希望暂停的分配纳入管理；全局替换是另一种覆盖范围不同的设计。

### 3.10 Preload 与 torch 模式：接入范围不同

TMS 是第三方库，CUDA VMM 才是 NVIDIA 提供的底层接口。`LD_PRELOAD` 是动态链接器的符号拦截机制，不是一种 GPU 内存类型。

<table align="center" class="memory-compare">
<thead><tr><th scope="col">接入方式</th><th scope="col">分配怎样进入 TMS</th></tr></thead>
<tbody>
<tr><th scope="row">Preload</th><td>预加载动态库，拦截受支持的分配/释放符号。核对实际调用是否经过这些符号，以及区域标记和后端兼容性。</td></tr>
<tr><th scope="row">torch 模式</th><td>通过 <code>CUDAPluggableAllocator</code> 和 <code>MemPool</code> 接入。核对分配是否发生在相应线程和内存池的作用域内。</td></tr>
</tbody>
</table>

两种方式最终都要正确跟踪分配的所有权。对 preload，必须在启动目标进程时加载对应动态库；只在 Python 中设置 `hook_mode="preload"` 不会补装已错过的 Hook。设置 `TMS_INIT_ENABLE=1` 可以让匹配的分配默认进入受管路径，不是把进程里的所有显存都变成可暂停。绕过这些符号的分配，仍需找实际分配方处理。

### 3.11 CUDA Graph 的显存也能让出来吗？

先区分两类地址：**捕获前就已存在的静态输入、权重和缓存**，与**捕获期间由计算分配的输出和中间缓冲**。例如 `x @ w` 被捕获后，重放执行的是已录入的 GPU 工作，不会重新执行 Python 里的矩阵乘或为这段调用重新选 kernel。因此新输入应写到原静态输入缓冲；仅仅把 Python 变量 `x` 绑定到另一个 Tensor，不会更新图里的地址。

普通的 `torch.cuda.graph()` 通过图私有池维持捕获分配的生命周期，不等于这些分配会随 TMS 一起暂停。在本文核对的版本中，`torch_memory_saver.cuda_graph(graph, tag="graph")` 要求 **preload**，让捕获期间符合条件的分配进入 TMS 管理。捕获前已存在的缓冲需要分别管理，不会因为加了这一层包装就自动归入 `graph` 标签。恢复后必须等映射、输入和权重都准备好，再重放；如果图里还有 NCCL，另外检查 3.8 的通信缓冲注册问题。


## 四、推理框架如何使用它（SGLang / vLLM）

同样是恢复映射，权重区接下来要等新参数写入，KV 区则要为下一轮请求重新准备。分配器不知道哪块是哪块，引擎在分配时就得区分它们。开头的 SGLang 路径用 `release/resume_memory_occupation` 把标签传给 TMS；vLLM 用 `sleep/wake_up` 走自己的分配器。底层都用 CUDA VMM，但标记、备份和恢复策略不能互套。

### 4.0 两条路线概览

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 640px">
  <button class="asb-zoom-trigger" type="button" aria-label="放大：SGLang 与 vLLM 两条路线汇流到 CUDA VMM"><img width="640" height="234" src="../public/images/gpu-memory-full-stack/engine-two-routes.svg" alt="SGLang 与 vLLM 两条路线汇流到 CUDA VMM" loading="lazy" /></button>
  <figcaption><div align="center">图 7：SGLang 和 vLLM 的分配器接入路径不同，底层都使用 CUDA VMM 管理映射。</div></figcaption>
</figure>
</div>

### 4.1 SGLang：adapter 一对一转调 TMS
文件：`sglang/python/sglang/srt/utils/torch_memory_saver_adapter.py`

当推理引擎收到 release 请求时，TMS 能认出 KV 区，是因为分配时这段存储已经被放进 `kv_cache` 标签的 region；权重可放在另一个 region。下面的 adapter 把标签一路传给实际分配器。
```python
# 工厂：enable_memory_saver=True → Real，否则 Noop（所有方法空转）
adapter = TorchMemorySaverAdapter.create(enable=server_args.enable_memory_saver)

class _TorchMemorySaverAdapterReal(TorchMemorySaverAdapter):
    def region(self, tag, enable_cpu_backup=False):
        return _memory_saver.region(tag=tag, enable_cpu_backup=enable_cpu_backup)
    def pause(self, tag):   return _memory_saver.pause(tag=tag)
    def resume(self, tag):  return _memory_saver.resume(tag=tag)
```

这个 adapter 也解释了调用侧为何不用各写一条启用和禁用的路径。没启用时用空实现；启用时，HTTP `release_memory_occupation` 和 `resume_memory_occupation` 请求最终按标签进入 `pause` 或 `resume`。

### 4.2 vLLM：CuMemAllocator 如何休眠和恢复
文件：`vllm/vllm/device_allocator/cumem.py`

这里看所引版本的默认 CuMem 后端，其他 Sleep Mode 后端不一定走这个分配器。CuMemAllocator 管理它自己内存池的分配；如果启用了可扩展 KV Cache，Worker 还会单独释放这个缓存的物理存储、保留虚拟地址。它和 TMS 都用 VMM 分开管理虚拟地址与物理显存，但暂停范围和备份策略不同。下面是省略部分分支的示意：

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

这两条实现可以对照底层机制，但不能把一个库的参数直接套到另一个库上：
- `_python_free_callback` 在 `cuMemUnmap` 前调用 `torch.accelerator.synchronize(...)`——
  与 pause 前等待在途访问完成是同一个约束；此处代码用设备同步保证安全。
- `use_memory_pool` 会临时关闭 `expandable_segments`（pytorch#147851）——
  在该版本中，仅当配置开启时临时关闭。这里和 TMS 一样需要把自定义分配路径的接管范围说明清楚，不能据此认定所有后端都会冲突。
- `sleep` 分为 <strong>offload（CPU 备份）</strong> 与 <strong>discard（直接丢弃）</strong>，对应 TMS 的 `enable_cpu_backup` 开关。

### 4.3 TMS vs vLLM cumem 对照

别把两个引擎里的 tag 当同一个开关：TMS 的 `pause(tag)` 指暂停哪组分配，vLLM 的 `offload_tags` 说的是休眠时哪组数据需要备份。

<details>
<summary>查阅：TMS 与 vLLM 的接口对照</summary>

- `region(tag)` ←→ `use_memory_pool(tag)`：划定可释放区域并打 tag
- 两者都能释放受管分配对应的物理显存，同时保留虚拟地址。TMS 的 `pause(tag)` 按标签选择暂停范围；vLLM 的 `offload_tags` 选择休眠时哪些分配需要 CPU 备份，不是暂停范围。`discardable` 则单独标记唤醒后由调用方重写的地址。
- `resume(tag)` 和 `wake_up(tags)` 都会把物理页映射回原地址。此版 vLLM 仅允许 `weights` 和 `kv_cache` 按 `tags` 延后唤醒；其他标签仍会唤醒。
- `enable_cpu_backup` ←→ offload vs discard：数据是否备份到 CPU
- `AllocationMetadata`（C++ map）←→ `pointer_to_data`（Python dict）：记账结构
- 底层都是 `cuMemCreate / cuMemMap / cuMemUnmap / cuMemRelease`

</details>


## 五、RL 训练框架的编排（slime / verl）

SGLang 知道 `weights` 和 `kv_cache` 是哪两组分配，却不知道 Actor 的更新什么时候结束。verl 把停采样和释放放在本轮采样收尾，把权重同步和恢复生成放在训练更新之后。下面先看两边为何争用显存，再对照 slime、verl 如何在迭代里接管这几个动作。

### 5.0 为什么 RL 需要 pause/resume：colocate 共享 GPU

训练和 rollout 轮用同一批 GPU 时，不同阶段要给不同对象留空间：
- rollout 阶段：推理引擎使用权重、KV cache 与工作区；训练侧是否仍驻留参数和优化器状态，取决于卸载策略。
- train 阶段：需要将显存让给训练的激活、梯度与优化器状态。

显存不足以让两边同时驻留时，可以按阶段释放受管显存，而不是每轮销毁再重启引擎。下图用同时释放推理权重与 KV Cache 的配置举例；不代表每种配置都会释放这两类数据。

### 5.1 colocate 一轮的时序

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 720px">
  <button class="asb-zoom-trigger" type="button" aria-label="放大：colocate 一轮的显存轮换时序"><img width="720" height="440" src="../public/images/gpu-memory-full-stack/colocate-loop.svg" alt="colocate 一轮的显存轮换时序" loading="lazy" /></button>
  <figcaption><div align="center">图 8：共卡轮换涉及训练状态、推理权重和 KV Cache；恢复时按下一阶段的依赖顺序分配。</div></figcaption>
</figure>
</div>

### 5.2 slime

slime 在 rollout 管理器层面切换推理服务：先暂停相关健康检查，再要求各 server 释放；下一轮 rollout 前再恢复。注意调用对象是 serving worker，不是训练侧的所有资源。

```python
# slime/slime/ray/rollout.py —— rollout 管理器级
def offload(self):            # 训练前：暂停健康检查 + 让每个 server 释放显存
    self.health_monitoring_pause()
    for srv in self.servers.values(): srv.offload()

# slime/slime/ray/actor_group.py —— actor 级（Ray remote）
def onload(self):  return ray.get([a.wake_up.remote() for a in self._actor_handlers])
def offload(self): return ray.get([a.sleep.remote()  for a in self._actor_handlers])

# slime/slime/backends/sglang_utils/sglang_engine.py —— 落到 SGLang HTTP 接口
def release_memory_occupation(self):            # 先 flush_cache 再请求释放
    self.flush_cache(); return self._make_request("release_memory_occupation")
def resume_memory_occupation(self, tags=None):  # tags: weights / kv_cache
    return self._make_request("resume_memory_occupation", {"tags": tags})
```

#### 训练 Tensor 都移走了，为什么还有 NCCL 显存？

先分清两笔账：3.8 讨论的是 **应用缓冲**换了物理页后，NCCL 的注册可能失效；这里留下的是 **通信器自己持有的显存**，不应假定 TMS 会代为释放。slime 的早期做法是把训练侧相关通信组纳入可重建的生命周期，让它们在进入 rollout 前释放资源，恢复训练时再建组。

NCCL 2.29.7 已提供另一条路径：用 `ncclCommMemStats` 区分可暂停与常驻显存，等在途通信结束后，用 `ncclCommSuspend(..., NCCL_SUSPEND_MEM)` 释放通信器的动态 GPU 分配，`ncclCommResume` 成功后再发通信。训练侧参与 rank 要在同一交接点停止提交工作；暂停不是销毁通信器，也不保证释放所有显存。是否能从 PyTorch 调到这条路径，要看所用构建、运行时 NCCL 版本和进程拓扑，不能把私有后端接口当成所有版本通用的调用。

### 5.3 verl（用 sleep_level 决定 tag）
```python
# verl/verl/workers/rollout/sglang_rollout/sglang_rollout.py
async def release(self):
    if not (self._is_server_tp_leader() and self.config.free_cache_engine):
        return
    tags = ["kv_cache"] if self.sleep_level == 1 else ["kv_cache", "weights"]
    await self._engine.release_memory_occupation(tags=tags)

# verl/verl/trainer/ppo/v1/trainer_colocate_async.py —— 生命周期钩子即编排点
def on_sample_end(self):  self.checkpoint_manager.abort_replicas(); ... sleep_replicas()
def on_step_end(self):    self.checkpoint_manager.update_weights(...); resume_generation_replicas()
```

`engine_workers.py` 中有一处<strong>必须知道的跨引擎差异</strong>（直接影响 resume 逻辑）：
- <strong>SGLang</strong> 的 `sleep_level=1`：在本文 verl 的 LoRA adapter 保留 base weights 路径中，启用 `free_cache_engine` 后，TP 组 leader 只释放 KV Cache，不释放权重。恢复时<strong>不应</strong>再 resume weights。
- <strong>vLLM</strong> 的 level-1 sleep：默认 CuMem 后端也会解除权重的 GPU 映射，旧值另存 CPU；用之前要唤醒。

### 5.4 tag 相似，sleep level 不应跨引擎套用

`weights` 与 `kv_cache` 的生命周期不同：权重需要恢复旧值或接收训练后的新值；KV cache 在本轮生成结束并失效后通常可以重建。tag 让引擎按语义选择释放与恢复的对象，level 则是各引擎或适配器自己的策略约定。下表两条 verl / SGLang 路径都以启用 `free_cache_engine`、由 TP 组 leader 发起释放为前提；level 本身不是开关。

<table align="center" class="memory-compare">
<thead><tr><th scope="col">路径与级别</th><th scope="col">释放与恢复</th></tr></thead>
<tbody>
<tr><th scope="row">verl / SGLang<br /><code>sleep_level=1</code></th><td><strong>释放：</strong>仅释放 KV Cache，权重不走此次 release。<br /><strong>恢复：</strong>恢复 KV Cache，不重复唤醒未暂停的权重。</td></tr>
<tr><th scope="row">verl / SGLang<br /><code>sleep_level=2</code></th><td><strong>释放：</strong>权重与 KV Cache 都释放。<br /><strong>恢复：</strong>先恢复权重存储并更新权重；训练侧清理相关资源后，再恢复 KV Cache。</td></tr>
<tr><th scope="row">vLLM 原生<br /><code>sleep(level=1)</code></th><td><strong>释放：</strong>权重备份到 CPU 并释放受管 GPU 存储，旧 KV 丢弃。<br /><strong>恢复：</strong>唤醒时恢复权重内容，重建 KV。</td></tr>
<tr><th scope="row">vLLM 原生<br /><code>sleep(level=2)</code></th><td><strong>释放：</strong>丢弃会被后续更新重写的参数和旧 KV；该版本会保留仍需使用的非参数状态，也可指定要保留的参数。<br /><strong>恢复：</strong>先唤醒权重存储，重新加载或更新权重，再唤醒 KV Cache。</td></tr>
</tbody>
</table>

[该版本的 Worker 实现](https://github.com/vllm-project/vllm/blob/955f85be04b6250d26e6915e26bdf6720fbc8258/vllm/v1/worker/gpu_worker.py#L338-L384)在 level 2 按参数底层 Storage 计算可丢弃集合；共享同一分配的其他内容仍需保留时，不能只看参数名判断整个分配都可扔。因此，“level 1 只释放 KV cache”只能用于上表对应的适配路径，不能作为全局定义。

### 5.5 训练侧：释放哪些状态，是另一个决策层

推理引擎交出显存，并不等于训练状态也自动消失。Trainer 仍可能持有参数、FP32 master weights、Adam moments 和梯度缓冲。

- 必须跨阶段保存的状态，需备份或由其他持久副本恢复。
- 已完成消费的梯度和可重算工作区，可在安全边界丢弃并重建。
- 若存在共享 Flat Buffer 或携带 Autograd Graph 的缓存引用，必须按存储所有权与依赖关系处理。

TMS 提供受管分配的暂停能力，Selective Offload 则在训练层选择保存什么。两者并非同一层的互斥概念。具体实现见[训练状态卸载专题](./gpu-memory-vmm-tms-offload.md)。


<div id="六、端到端-一次-release-resume-走完全程" aria-hidden="true"></div>

## 六、为什么恢复了权重显存，还不能开始 Rollout？

以本文所引的 verl + SGLang 共卡路径为例：启用 `free_cache_engine`、采用 `sleep_level=2`，走 `naive` 权重同步分支。从停止采样到恢复生成，对照权重和 KV 两块受管缓冲的状态：

<table align="center">
<thead><tr><th scope="col">阶段</th><th scope="col">虚拟地址与物理显存</th><th scope="col">推理数据能否使用</th></tr></thead>
<tbody>
<tr><th scope="row">暂停后</th><td>生成先停止；权重和 KV 的虚拟地址仍预留，物理映射已解除。</td><td>不能读这段缓冲。</td></tr>
<tr><th scope="row">权重区刚映射</th><td>SGLang 把权重区的新物理页映射到原虚拟地址。</td><td>地址可访问，但还没有本轮训练后的权重。</td></tr>
<tr><th scope="row">权重写完</th><td>仍用刚恢复的映射。</td><td>verl 已写入训练后的权重；KV 缓冲尚未恢复，不能开始生成。</td></tr>
<tr><th scope="row">KV 区恢复</th><td>KV 缓冲也重新具备物理存储。</td><td>可以开始新一轮 Rollout；每条请求重新写入有效 KV，不沿用旧缓存。</td></tr>
</tbody>
</table>

[verl 的实际权重同步顺序](https://github.com/verl-project/verl/blob/8612d0292c38dbe7b104a8c783594f5c57119fa7/verl/workers/engine_workers.py)里，这几步分别由不同调用完成。框架负责顺序，TMS 负责存储映射；两者不能互相替代。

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

## 七、用哪些指标验证显存轮换

先确认正确性，再比较性能。固定模型、并行配置、batch/序列长度、Graph 设置与权重同步方式，对比不卸载和目标卸载策略。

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

尤其应观察<strong>权重更新期间</strong>的瞬时峰值。先唤醒权重、完成更新，再申请 KV cache，可以避免过早恢复全部推理资源；但收益仍要由具体负载验证。

<div id="七、分层锚点-仓库内相对路径" aria-hidden="true"></div>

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

> 调用片段为简化示意。带版本的实现见下方链接；未固定版本的路径以函数名定位，不应当作稳定 API。

## 参考资料

- [PyTorch CUDA 显存管理、Stream 与 CUDA Graph](https://docs.pytorch.org/docs/stable/notes/cuda)：缓存池、`record_stream`、graph-private pool 与 replay 约束。
- [NVIDIA CUDA Driver VMM API](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__VA.html)：地址预留、物理分配、映射与访问权限。
- [TMS entrypoint.py](https://github.com/fzyzcjy/torch_memory_saver/blob/f67956841b39ffc1ab3103f23a717d7fcdc36222/torch_memory_saver/entrypoint.py) 与 [core.cpp](https://github.com/fzyzcjy/torch_memory_saver/blob/f67956841b39ffc1ab3103f23a717d7fcdc36222/csrc/core.cpp) 与 [磁盘备份实现](https://github.com/fzyzcjy/torch_memory_saver/blob/f67956841b39ffc1ab3103f23a717d7fcdc36222/csrc/disk_backend.cpp)：本文 CUDA pause/resume、Graph 接入与备份路径的实现依据。
- [NCCL 2.29.7 通信器管理接口](https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2297/user-guide/docs/api/comms.html#ncclcommsuspend) 与 [slime v0.1.0 的训练卸载说明](https://thudm.github.io/slime/zh/blogs/release_v0.1.0.html)：通信器显存的两种处理方式。
- [vLLM CuMemAllocator](https://github.com/vllm-project/vllm/blob/955f85be04b6250d26e6915e26bdf6720fbc8258/vllm/device_allocator/cumem.py)：另一条 VMM 路线及原生 sleep level 语义。
- [verl SGLang rollout](https://github.com/verl-project/verl/blob/8612d0292c38dbe7b104a8c783594f5c57119fa7/verl/workers/rollout/sglang_rollout/sglang_rollout.py)与 [colocate async trainer](https://github.com/verl-project/verl/blob/8612d0292c38dbe7b104a8c783594f5c57119fa7/verl/trainer/ppo/v1/trainer_colocate_async.py)：核对 tag、LoRA base weights 保留分支和阶段钩子。
- [SGLang adapter](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/utils/torch_memory_saver_adapter.py) 与 [slime](https://github.com/THUDM/slime)：结合对应路径追踪引擎接入与编排。

<style>
@media (max-width: 640px) {
  .VPDoc:has(.asb-story-header) .vp-doc .memory-compare :is(th, td) {
    padding: 8px 6px;
  }
  .VPDoc .vp-doc .memory-compare th[scope="row"] {
    white-space: nowrap;
  }
}
</style>
