---
title: RL 训练状态卸载：从 TMS 到 Selective CPU Offload
description: 围绕 Megatron Flat Buffer、优化器状态、CPU View 与 Dispatcher，分析 TMS 和 Selective CPU Offload 的恢复语义及正确性验证。
sidebar: false
aside: right
outline: [2, 3]
pageClass: asb-reading
editLink: false
lastUpdated: false
tags: [training]
---

<div class="asb-story-header">
  <div class="asb-story-breadcrumb"><a href="./index.md">← 返回文章列表</a></div>
  <h1 id="gpu-memory-management" tabindex="-1">RL 训练状态卸载：从 TMS 到 Selective CPU Offload</h1>
</div>

Actor 刚做完一次优化器更新，下一轮 Rollout 要用同一批 GPU。眼下有三样东西占着显存：更新后的模型参数、Adam 记下的动量和二阶矩，以及刚用过的梯度。前两样还要用，第三样在确认更新已消费完、没有在途读写后，可以不搬到 CPU，等下次训练再分配。**同样是腾显存，为什么这三样东西不能一起扔、也不必一起搬？**

下面看 Relax 的 Megatron 实现：Actor 睡着时，新权重仍要能同步给推理；醒来时，训练要能从原来的优化器状态接着走。至于推理侧怎么省出显存，另见[GPU 显存管理：从 PyTorch 分配器到 RL 训推共卡](./gpu-memory-full-stack.md)。

<div id="三、训推共置为什么需要-sleep-wake" aria-hidden="true"></div>

## 一、训推共置为什么需要 Sleep / Wake？

Rollout 需要推理权重、KV Cache 和工作区，训练又要放激活、梯度与优化器状态。显存不够两边同时驻留时，让 Actor 在安全的迭代边界睡下，比每轮销毁训练进程再启动更直接。但睡下不等于什么都不用了：Rollout 要接收刚更新的参数，下一次训练要恢复 FP32 Master Weights（如果配置中有）和 Adam 的历史状态。

梯度的要求不同。只要本轮梯度已经被优化器消费，累积窗口已经结束，并且后面没有仍依赖它的读写，旧值就不用跨阶段保留。反过来，有些 Dispatcher Cache 不值得备份，仍需要主动清除引用：否则它会把已经不用的计算图和激活继续留在显存里。**旧值要不要保存，与现在能不能释放，是两个判断。**

<div id="一、先确定卸载需要保留什么" aria-hidden="true"></div>

## 二、先确定卸载需要保留什么

<table align="center">
<thead>
<tr>
<th>问题</th>
<th>TMS 的 VMM 路径</th>
<th>Selective CPU Offload</th>
</tr>
</thead>
<tbody>
<tr>
<td>如何释放设备资源</td>
<td>暂时解除受管分配的物理映射</td>
<td>按训练语义搬移状态，释放相应存储</td>
</tr>
<tr>
<td>如何处理地址</td>
<td>保留受管虚拟地址，恢复时重新映射</td>
<td>不承诺重新分配后获得原设备地址</td>
</tr>
<tr>
<td>如何保留内容</td>
<td>根据 region 的 CPU backup 等配置保存</td>
<td>显式保存参数和优化器状态，丢弃可重建内容</td>
</tr>
<tr>
<td>谁判断哪些状态必须保存</td>
<td>上层选择 region、tag 与备份策略</td>
<td>训练框架依据 Buffer 与优化器语义选择</td>
</tr>
</tbody>
</table>

TMS 是第三方库，CUDA VMM 是底层接口。两者提供的地址管理能力，不会自动判断一个梯度是否已被消费，也不会替训练循环选择正确的暂停时刻。

<div id="二、sleep-wake-必须位于安全边界" aria-hidden="true"></div>

## 三、Sleep/Wake 必须位于安全边界

卸载前需要停止新的访问，并完成当前依赖这些存储的计算与通信；恢复后需要确保映射、拷贝与必要的状态重建完成，再允许下一阶段读取。

即使 TMS 维持了 `data_ptr()`，没有备份的数据仍需要重新生成；Selective 路径若改变了设备地址，则必须检查训练 CUDA Graph、通信注册和其他持有旧指针的组件。下面的 Storage 操作以 Relax 的 Megatron 集成为案例，依赖其 Buffer 所有权与阶段边界，不能直接套用到任意 Tensor。

## 四、Selective CPU Offload：由训练语义选择保留状态

Relax 的 [Selective CPU Offload PR #85](https://github.com/redai-studio/Relax/pull/85) 提供了理解该问题的工程案例（[代码快照](https://github.com/redai-studio/Relax/blob/2b11c80d57cb283f6e968f9d892bee420d54dc01/relax/backends/megatron/weight_update/train_offload.py)）：不只在底层追踪哪些字节被分配，还尝试根据 Megatron 训练状态的语义，选择需要备份和可以重建的 Buffer。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure asb-figure--cover" style="--asb-figure-width: 700px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大 Selective CPU Offload 数据路径"><img width="700" height="514" src="../public/diagrams/gpu-selective-offload.svg" alt="Selective Offload 将必须保留的状态备份到 CPU，并释放可重建状态" loading="lazy" /></button></div>
  <figcaption><div align="center">选择性卸载强调“保存什么、丢弃什么、什么时候能重新分配”，而不只是让显存占用下降。</div></figcaption>
</figure>
</div>

<table align="center">
<thead>
<tr>
<th>状态</th>
<th>Sleep 阶段</th>
<th>Wake 阶段</th>
</tr>
</thead>
<tbody>
<tr>
<td>Param Flat Buffer</td>
<td>复制到 CPU，释放/缩小对应 GPU Storage</td>
<td>重建 GPU Storage 并拷回</td>
</tr>
<tr>
<td>FP32 Master Parameters</td>
<td>保存优化器需要的精度状态</td>
<td>搬回训练设备</td>
</tr>
<tr>
<td>Adam Moments</td>
<td>保存历史统计</td>
<td>搬回设备供下一次更新</td>
</tr>
<tr>
<td>已消费的 Grad Buffer</td>
<td>可以释放旧值</td>
<td>重新分配并清零</td>
</tr>
<tr>
<td>持有旧 Graph 的临时 Cache</td>
<td>清理引用</td>
<td>按需重建</td>
</tr>
</tbody>
</table>

该表表示案例中可采用的处理策略，而不是所有 Megatron 训练步骤都能在任意时刻安全卸载梯度。<strong>梯度累积未结束时随意释放 Gradient Buffer 会破坏训练正确性。</strong>

### 为什么要特别处理 Flat Buffer？

Megatron 的多个 Parameter 可能通过 View 共享一个连续 Param Buffer 的 Storage。如果逐个重绑 `param.data`，可能破坏原有的 Shard/Flat Buffer 假设。更稳定的处理策略是以共享底层存储为单位执行备份与恢复，并同时维护每个参数在连续缓冲区中的偏移。

从概念上说，卸载步骤为：

```python
# 结构性伪代码：不代表可直接用于通用 Tensor
cpu_backup.copy_(flat_param_buffer)
saved_size = flat_param_buffer.untyped_storage().nbytes()
# 在满足所有权和同步条件后释放/调整设备存储
```

恢复时也必须把值送回正确的存储位置，并确保任何异步 H2D 已完成。仅保存一个 CPU View 的指针，并不能让所有已被清空的设备 Tensor 自动恢复正常。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 700px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：Flat Buffer 和 CPU 参数视图的对应关系"><img width="700" height="328" src="../public/diagrams/gpu-flat-buffer-views.svg" alt="多个 Parameter 共享 GPU Flat Buffer，CPU backup 中的对应切片提供卸载期间的参数视图" loading="lazy" /></button></div>
  <figcaption><div align="center">备份按 Flat Buffer 复制，参数视图通过相同偏移关联 CPU 切片；恢复时保持参数与共享存储的关系。</div></figcaption>
</figure>
</div>

### Pinned Memory 与同步代价

Pinned Host Memory 可在适用的设备和数据路径上改善 H2D/D2H 传输行为，但它有主机内存占用与锁页成本；`non_blocking=True` 的调用语义也不等于数据已经抵达 GPU。必须通过事件或合适的同步机制确保后续计算不会使用未完成的拷贝。

### CPU View 如何参与权重同步

回到刚才的更新：Actor 已把新参数备份到 CPU，GPU 上的参数 Storage 已缩为零，但 Rollout 还要接收新权重。权重同步不能读空的 GPU Storage，也不必为此先把 Actor 的整套训练状态搬回 GPU。这个 Relax 路径改为读取 CPU 备份的 View；下面的 `storage().size() == 0` 只是该实现的分支条件，不适用于任意 Tensor。

```python
param._relax_cpu_offload_data = cpu_data[start:end].view(param.shape)
 
# weight_update/common.py
if (getattr(x, "_relax_cpu_offload_data", None) is not None
        and x.storage().size() == 0):
    return x._relax_cpu_offload_data
```

参数对象可能仍被权重同步代码使用，但其 GPU Storage 已缩为零。额外的 CPU View 让同步逻辑能够在 Sleep 期间从备份读取有效参数。View 与 cpu_data 共享内存，下一轮 Offload 会覆盖这块 CPU 缓冲区，因此 Reload 时必须及时删除旧 View，避免跨周期读到过期数据。

### Reload 的参数与梯度恢复

```python
buffer.grad_data.storage().resize_(buffer.grad_data_size)
buffer.grad_data.zero_()
 
buffer.param_data.storage().resize_(buffer.param_data_size)
buffer.param_data.copy_(buffer.param_data.cpu_data,
                       non_blocking=_NON_BLOCKING)
# 删除临时 CPU 视图；如使用异步 H2D，返回前做必要同步
```

恢复参数时要把数据拷回设备。若已完成梯度消费且不处于梯度累积中，梯度缓冲区只需重新分配并清零。持久复用 CPU 备份可避免反复分配，但备份会继续占用主机内存。

### Dispatcher 引用与显存回收

DeepEP/HybridEP Dispatcher 缓存中的 token_probs、dispatched_probs 等 Tensor 可能携带 grad_fn，进而引用 Autograd Graph 和 Activation。若只是释放 Gradient Buffer，这些 Python 引用仍可能阻止显存回收。PR 遍历当前、保存的训练和推理 dispatcher，以及关联通信管理器，清理已知缓存字段。

### 优化器已有 CPU Offload 时，避免重复管理

案例中的 `_skip_optimizer` 检查 Megatron 的 `optimizer_cpu_offload`。若 HybridDeviceOptimizer 已经负责 CPU/GPU 放置，Selective 策略仍处理模型 Flat Buffer，但跳过手动搬移优化器状态，避免破坏优化器自身的设备与调度约束。

普通路径则遍历分布式优化器（包括 ChainedOptimizer 中的子优化器），保存 FP32 master parameters，以及已经创建的 Adam `exp_avg`、`exp_avg_sq`。这些状态可能延迟初始化，因此验证必须覆盖第一次更新前后，而不能只测试模型刚加载时的卸载。

### Actor、策略选择与调用链

前面已经知道一个参数的值怎么备份到 CPU，也知道优化器状态该由谁保存。剩下的是 Actor 什么时候调用这些动作，以及同一个 Sleep/Wake 入口如何选中 TMS 或 Selective 路径。
```python
# relax/backends/megatron/actor.py
self._train_state_offloader = MegatronTrainStateOffloader(
    self.model, self.optimizer, args
)
 
# sleep()
self._train_state_offloader.offload()
# wake_up()
self._train_state_offloader.reload()
# update_weights()
with self._train_state_offloader.disable_during_update():
    self.weight_updater.update_weights()
```

Facade 根据 --offload-train、--selective-offload 和 TMS 的 LD_PRELOAD 状态选择策略。TMS 策略委托 pause/resume，并在权重更新期间临时 disable Hook；Selective 策略直接控制状态搬移，更新期间使用 nullcontext。

以下伪代码只展示启用训练卸载后的策略选择。

```python
if offload_train and not selective_offload and tms_hook_preloaded:
    strategy = TMS()
else:
    strategy = Selective()
```

实际代码还有 TMS 初始化失败时的 warning/fallback，以及 offload_train=False 时的 no-op。启动器在 --selective-offload 下不再为训练 Actor 配置 TMS 的 LD_PRELOAD。

## 五、TMS 与 Selective Offload 各有什么限制？

恢复顺序做对了，还要看上游和下游各依赖什么。**TMS 保得住受管地址，但没有备份就保不住旧值**；分配没经过它的 Hook，也不会自动纳入暂停。**Selective 可以把状态的值拷回，但不承诺设备地址没变**；若 CUDA Graph 或通信注册仍拿着旧地址，就得单独核验。另一方面，按共享 Flat Buffer 恢复需要核对各参数的 View；长期留着 CPU 备份也要为 RAM 峰值留余量。

特别需要注意 `expandable_segments`：它可能使用 CUDA 虚拟内存相关机制缓解动态形状下的碎片问题；某些 TMS 预加载 Hook 与这种分配路径的组合存在兼容限制。<strong>这不是“VMM 与 expandable_segments 在原理上不兼容”</strong>，而是特定实现对分配路径追踪与资源所有权的支持问题。

## 六、沿调用链验证正确性与性能

源码阅读顺序可以从 Actor 的 `sleep()` / `wake_up()` 开始，进入 TrainStateOffloader 的 `offload()` / `reload()`，再追到 Param/Grad Buffer、优化器状态和权重同步的 CPU Backup 分支。这样先看阶段边界，再看具体字节如何搬移。

### 正确性：单轮恢复不够，还要连续训练

<table align="center">
<thead>
<tr>
<th>验证点</th>
<th>对照方式</th>
<th>能发现的问题</th>
</tr>
</thead>
<tbody>
<tr>
<td>参数与优化器旧值</td>
<td>offload 前保存小规模参考，reload 后逐项对比</td>
<td>参数恢复但 master weights 或 Adam 状态丢失</td>
</tr>
<tr>
<td>Buffer 别名关系</td>
<td>检查参数 View 的偏移、形状与共享存储关系</td>
<td>数值暂时相同，但后续更新写入错误位置</td>
</tr>
<tr>
<td>梯度生命周期</td>
<td>在完成 optimizer step、允许清零的边界执行卸载</td>
<td>梯度累积尚未结束就丢弃数据</td>
</tr>
<tr>
<td>Sleep 期间的权重读取</td>
<td>从 CPU View 读取并与参考参数比较</td>
<td>读到零 Storage 或上一轮备份</td>
</tr>
<tr>
<td>多轮恢复</td>
<td>固定输入和随机状态，对比不卸载与卸载后的连续更新</td>
<td>第二轮起 CPU View 过期、状态漂移或持续泄漏</td>
</tr>
<tr>
<td>异步执行与通信</td>
<td>覆盖实际 H2D/D2H、通信和 Graph 配置</td>
<td>拷贝未完成就读取，或组件仍持有旧地址</td>
</tr>
</tbody>
</table>

比较训练结果时采用适合精度与算子的误差标准；存在随机性或非确定性算子时，不应把位级一致作为所有配置的通用要求。

### 性能：观察完整周期和资源峰值

固定模型、并行度、batch、序列长度、生成数量和权重同步方式，分别记录显存释放量、Sleep/Wake 时间、CPU RAM/Pinned RAM 占用、权重更新峰值以及端到端 step 时间。

对于备份总量为 B 的状态，仅传输时间就受 D2H 与 H2D 有效带宽限制；此外还有同步、分配与缓存清理成本。Selective 的潜在收益来自少搬可重建数据，是否胜出取决于实际状态组成与主机设备链路，不能从“释放更多显存”直接推断。

Pinned backup 的持久复用可减少反复分配和锁页成本，也会长期占用主机内存。还应检查多轮循环的 RSS 是否稳定，以及权重更新和下一阶段加载是否造成瞬时峰值。单次 API 的返回时间、`memory_reserved()` 或 `nvidia-smi` 截图，都不足以单独证明方案更快。

## 七、把机制与训练语义接起来

检验一次 Sleep/Wake 有没有做对，可以盯三件事：Rollout 同步到的是不是这轮刚更新的参数；Actor 醒来之后，能不能用上原来的优化器历史；新一轮梯度从清零的缓冲开始之前，上一轮的梯度是否真的用完。三件事都满足，少搬梯度才是优化。

## 参考资料

[NVIDIA CUDA Driver VMM API](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__VA.html) · [PyTorch CUDA Memory Management](https://docs.pytorch.org/docs/stable/notes/cuda.html#memory-management) · [Torch Memory Saver](https://github.com/fzyzcjy/torch_memory_saver) · [Relax Selective CPU Offload PR #85](https://github.com/redai-studio/Relax/pull/85)

代码片段对应 Relax PR #85 的卸载路径；API 与后端策略按所使用的版本选择。
