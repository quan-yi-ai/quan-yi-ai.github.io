---
title: 图解 PyTorch 编译器：从 Dynamo 到 Inductor 与 Triton
description: 通过算子融合、FX Graph、Guards、AOTAutograd、Inductor 调度与 CUDA Graphs，理解 torch.compile 的整个编译与执行过程。
sidebar: false
aside: right
outline: [2, 2]
pageClass: asb-reading
editLink: false
lastUpdated: false
tags: [operators, training]
---

<div class="asb-story-header">
  <div class="asb-story-breadcrumb"><a href="./index.md">← 返回文章列表</a></div>
  <h1 id="pytorch-compiler" tabindex="-1">图解 PyTorch 编译器：从 Dynamo 到 Inductor 与 Triton</h1>
  <p class="asb-story-subtitle"><strong>torch.compile 如何从 Python 程序生成更少、更高效的 GPU Kernel？</strong></p>
  <p class="asb-story-deck">在 Eager Mode 下，模型里的逐元素操作往往变成很多独立 Kernel。torch.compile 尝试捕获可编译区域，把算子关系转成图，再针对具体 Shape 与硬件生成代码。它既可能减少内存访问和 Launch 开销，也可能引入冷启动、Guard 和重新编译成本。</p>
</div>

以连续的乘法、加法和 ReLU 为例。Eager 模式可能分别提交三次 GPU 任务，并将中间张量写回显存。`torch.compile()` 会尝试先捕获这段计算，再让后端判断能否合并执行。沿着这条路径，还可以看到训练的前向和反向怎样交给编译器处理。

下文用短代码演示 Eager 的开销，再沿图捕获、Guard、反向图和代码生成追踪这个例子。首次编译、重新编译和运行时性能分别由不同环节决定。

## 一、Eager Mode 的开销从哪里产生？

考虑一个简单的逐元素表达式。这里的乘法是每个元素乘以标量 2，不是矩阵乘法：

$$
Y=\mathrm{ReLU}(2X+1).
$$

普通 Eager 执行可能在 GPU 上分别发起乘法、加法和 ReLU 计算，并为中间结果分配或写回 Tensor。对于计算量很小的 Pointwise 操作，Kernel Launch 与中间数据的 HBM 读写可能比实际算术更值得优化。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure asb-figure--cover" style="--asb-figure-width: 680px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大 PyTorch 算子融合示意"><img width="680" height="418" src="../public/diagrams/compiler-fusion.svg" alt="Eager 多算子与融合 Kernel 的内存访问路径" loading="lazy" /></button></div>
  <figcaption><div align="center">融合允许中间计算在一个 Kernel 中完成，避免部分中间 Tensor 的物化和额外 Launch。</div></figcaption>
</figure>
</div>

但并不是所有操作都能无条件融合。涉及不同数据依赖、特殊 Reduction、外部副作用、同步或资源约束的算子可能需要独立执行。编译器必须保证计算语义与可接受的数值误差边界。

## 二、torch.compile 的整体流水线

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure asb-figure--cover" style="--asb-figure-width: 680px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大 PyTorch 编译器全流程"><img width="680" height="524" src="../public/diagrams/compiler-stack.svg" alt="TorchDynamo、AOTAutograd、Inductor 和 Triton 之间的关系" loading="lazy" /></button></div>
  <figcaption><div align="center">Dynamo 负责捕获可编译区域；AOTAutograd 处理训练所需计算图；Inductor 执行优化与目标代码生成。</div></figcaption>
</figure>
</div>

一个简化的入口如下：

```python
import torch

@torch.compile
def fn(x):
    return torch.relu(x * 2 + 1)

x = torch.randn(1024, device="cuda")
y = fn(x)
```

第一次调用可能触发图捕获和编译。后续调用通过 Guard 检查时，可以复用的是<strong>编译后的执行路径</strong>，不是上次算出来的张量；输入值变了，依然会按新值计算。默认用 Inductor，GPU 路径可能生成 Triton 代码，也可能调用已有算子。

## 三、TorchDynamo：在 Python 执行边界捕获图

[TorchDynamo](https://docs.pytorch.org/docs/main/user_guide/torch_compiler/torch.compiler_dynamo_overview.html) 使用 CPython Frame Evaluation 机制及字节码分析，识别能够转换为 FX Graph 的 PyTorch 操作。它尝试在保持 Python 运行语义的前提下抽取图，而不是把任意 Python 程序直接翻译为 GPU 机器码。

### 为什么 Dynamo 可以“不执行真正的大矩阵乘”也获得计算图？

图捕获过程中会使用表示 Shape、Dtype 等元信息的代理或 Fake Tensor 机制来推理计算关系；在合适的路径上，无需先对真实大型 Tensor 完成全部 GPU 运算即可描述图结构。

但是<strong>并不是所有 Python 分支、外部 I/O 和自定义副作用都能安全捕获</strong>。遇到不支持的操作时，默认策略可能发生 Graph Break，先编译已捕获区域，再回到 Eager 执行相应 Python 代码。

### Graph Break 并不等于整个程序编译失败

Graph Break 会打断融合范围，并使多个编译图之间存在 Python 调用开销。因此它可能损害性能，但不必然影响结果正确性。

`fullgraph=True` 要求所执行的路径能被捕获成一张图，遇到 Graph Break 则报错。它适合用来定位断图，但一次成功不等于输入走到其他分支时也能成功；是否长期启用，要结合模型控制流和覆盖到的输入。

## 四、Guards 与 Recompilation：同一个函数为何编译多次？

一个编译版本通常依赖某些假设：输入 Tensor 的 Shape / Dtype、设备、模块属性或相关 Python 状态。<strong>Guard</strong> 会检查当前调用是否还满足这些假设。

假设一个函数第一次接收 `[32, 128]`，后续接收 `[64, 128]`。如果当前编译图是针对固定尺寸生成的，而动态 Shape 处理不能覆盖新输入，就可能触发另一轮捕获和编译。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 760px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：Guard 命中复用与未命中时重新捕获编译"><img width="760" height="421" src="../public/diagrams/compiler-guard-recompile.svg" alt="Guard 命中复用与未命中时重新捕获编译" loading="lazy" /></button></div>
  <figcaption><div align="center">已有编译版本都不适用时，才需要考虑新的捕获与编译；动态形状版本可能覆盖多个尺寸。</div></figcaption>
</figure>
</div>

这意味着动态请求较多的推理服务，需要同时关心：

- Guard 检查本身的开销。
- 因 Shape / Dtype / Python 状态变化导致的 Recompilation。
- 动态 Shape 支持范围与生成代码的泛化程度。
- 缓存是否被正确复用，以及是否触及编译结果数量或资源限制。

排查时可使用 `TORCH_LOGS=recompiles`、相关 Guard 日志和官方建议的分析工具，而不是只统计第一次调用的运行时间。

## 五、AOTAutograd：为什么训练图比推理图复杂？

训练不仅执行 Forward，还需要为 Backward 保存或重新计算某些中间状态。AOTAutograd 可以在编译过程中追踪并处理前向与反向计算图，为后端准备训练所需的计算图。这里先追踪前向和梯度计算，再决定反向需要从前向取得哪些值，或能不能在反向现场重算。

<strong>AOTAutograd 与“把编译产物打包部署”的 AOT Compile 不是同一个概念</strong>。后者属于额外的提前编译与部署工作流，具体 API 和稳定性取决于 PyTorch 版本。

回到开头的逐元素例子，反向计算需要知道哪些位置通过了 ReLU。编译器可以保留所需的中间信息，也可以在反向时重算。下面把例子扩展到矩阵乘和逐行求和，看看前反向图如何衔接。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 820px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：矩阵乘加法 ReLU 与逐行求和的前反向图"><img width="820" height="370" src="../public/images/figures/pytorch-compiler-illustrated-01.jpg" alt="矩阵乘加法 ReLU 与逐行求和的前反向图" loading="lazy" /></button></div>
  <figcaption><div align="center">矩阵乘、ReLU 和逐行求和的前反向对应关系：反向需要前向保存的输入与 ReLU 掩码。来源：<a href="https://www.bilibili.com/video/BV149h16QE7p">B 站 Cishoon《图解 PyTorch 编译器》</a>视频画面。</div></figcaption>
</figure>
</div>

### 联合图如何决定保存与重算

前向输出之外，反向还需要部分中间结果。AOTAutograd 可在联合图上使用分区策略，将计算切成前向与反向，并选择保存哪些值、重算哪些操作。最小割重计算分区器是其中一种实现，代价模型决定了内存和重计算之间的取舍。

图要交给后端之前，还可能需要把算子的行为表达得更清楚。例如张量和它的 view 共用存储，对 view 的一次原地写入也会影响后面读取原张量的代码。Functionalization 处理这类原地修改和别名语义；Decomposition 则把适合拆开的高层操作表达为基础算子的组合。未被后端直接生成的操作也可以通过受支持的外部算子路径执行。

## 六、TorchInductor：IR、融合与代码生成

在默认训练编译路径中，Dynamo 捕获的区域经 AOTAutograd 处理，拆分后的前向图和反向图再由 Inductor 编译。到了这一步，问题才变成怎样把图转成设备能高效执行的代码。Inductor 的主要工作包括识别算子读写关系、决定 Fusion Group、安排 Loop/Block 结构，以及为目标设备选择 Kernel 实现。

### Pointwise / Reduction 与 GEMM 不一定采用同一策略

回到最开始的 `ReLU(2X+1)`：如果后端把乘、加和 ReLU 放进可融合的计算路径，乘法和加法的结果就不必各写一次 HBM。对这一类逐元素操作，Inductor 可以通过组合表达式减少中间结果的读写；对 GEMM 等高计算密度算子，则可能使用针对硬件优化的模板或库实现，或执行 Autotune 搜索参数。

因此不能将“torch.compile 优化性能”简化为“所有算子都改写成 Triton”。实际生成路径可能涉及 Triton、C++/CPU、模板 Kernel 或外部数学库。

### Triton 的 Block 与 GPU 程序实例

Triton 允许开发者以 Block 为粒度描述索引和张量运算，编译器把这些程序实例映射到 GPU 执行资源上。有效的 Block Size 取决于并行度、寄存器、Shared Memory、访存模式和计算强度。

所谓“融合更多算子就一定更快”并不成立：更大的 Fusion Group 可能导致寄存器压力、Occupancy 下降或重复计算，最终必须依靠 Benchmark 验证。

### 编译缓存与 max-autotune

[编译缓存](https://docs.pytorch.org/tutorials/recipes/torch_compile_caching_tutorial.html)可以复用图、生成代码或调优结果等产物。进程内 Guard 命中和重启后的持久缓存命中是不同层次；跨进程复用还受软件版本、设备及缓存键约束。

`mode="max-autotune"` 会在适用路径上搜索并测量候选实现，例如矩阵乘模板配置，以增加编译成本换取稳态性能的机会。缓存可减少重复搜索，但具体收益仍由形状和硬件决定。

## 七、CUDA Graphs 与编译器的关系

CUDA Graph 可以降低重复 Kernel Launch 的 CPU 调度成本，但它和 Dynamo 捕获的 FX Graph 是<strong>两个不同层次的 Graph</strong>：

- FX Graph 记录可优化的 PyTorch 算子关系。
- CUDA Graph Capture / Replay 记录特定 CUDA 工作路径及相关设备地址和执行条件。

`torch.compile(mode="reduce-overhead")` 等配置可以在适用场景利用 CUDA Graph 降低 Overhead，但这不是普遍保证。动态 Shape、输入变异、控制流、Buffer 地址和部分不兼容操作都可能影响 Capture / Replay 的可行性。

像 vLLM 这类请求长度和批量大小持续变化的系统，会通过 Bucket、形状专门化或特定的 Graph 管理策略减少 Overhead，而不是假定任意请求都能复用同一张 Graph。

## 八、什么时候值得使用 torch.compile？

评估一个编译优化时，应分别记录：

<table align="center">
<thead>
<tr>
<th>指标</th>
<th>重要原因</th>
</tr>
</thead>
<tbody>
<tr>
<td>Cold Compile Time</td>
<td>首次编译可能远高于正常推理时间</td>
</tr>
<tr>
<td>Steady-State Latency</td>
<td>决定是否有真实运行时收益</td>
</tr>
<tr>
<td>Recompile / Guard Frequency</td>
<td>动态输入时影响吞吐与尾延迟</td>
</tr>
<tr>
<td>GPU Kernel 数和 Launch 开销</td>
<td>判断是否减少碎片化的小算子</td>
</tr>
<tr>
<td>Peak Memory / Workspace</td>
<td>编译模式和图捕获可能增加显存开销</td>
</tr>
<tr>
<td>Correctness / Numeric Drift</td>
<td>融合与算子重排可能影响浮点数值</td>
</tr>
</tbody>
</table>

测 GPU 稳态时，先预热，并等 GPU 完成才停止计时；直接在 Python 调用前后量 CPU 时间，可能只量到提交操作的时间。若 Eager 正常、编译后出现异常，可以依次比较 `backend="eager"`（Dynamo 捕获）、`backend="aot_eager"`（再经过 AOTAutograd）与 `backend="inductor"`（再经过 Inductor），缩小排查范围。

简单说，<strong>编译器的目标不是让一个模型“被编译过”，而是让相同工作负载在满足正确性约束下更高效地执行</strong>。

## 九、总结

理解 `torch.compile` 可以沿一条主线展开：<strong>Dynamo 捕获图 → Guard 决定复用条件 → AOTAutograd 处理训练图 → Inductor 决定融合与调度，生成 Triton 或 C++ 等目标代码，或调用已有算子实现 → 运行时在目标设备执行</strong>。

性能问题则需要反向排查：是 Graph Break 太多、Shape 触发反复编译、Kernel Launch 过于分散、Fusion 增大寄存器压力，还是 CUDA Graph 不适用？

## 参考资料

[PyTorch torch.compiler](https://docs.pytorch.org/docs/stable/torch.compiler.html) · [Dynamo Overview](https://docs.pytorch.org/docs/main/user_guide/torch_compiler/torch.compiler_dynamo_overview.html) · [Compiler Programming Model](https://docs.pytorch.org/docs/main/user_guide/torch_compiler/compile/programming_model.html) · [Graph Breaks](https://docs.pytorch.org/docs/main/user_guide/torch_compiler/compile/programming_model.graph_breaks_index.html) · [Reducing Compile Time](https://docs.pytorch.org/docs/main/user_guide/torch_compiler/compile/programming_model.reducing_compile_time.html) · [按后端隔离问题](https://docs.pytorch.org/docs/main/user_guide/torch_compiler/compile/programming_model.reporting_issues.html)


